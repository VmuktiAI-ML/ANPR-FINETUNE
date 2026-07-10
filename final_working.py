import re
import cv2
import os
import csv
import json
import logging
import threading
import traceback
import base64
import numpy as np
from datetime import datetime
from dotenv import load_dotenv
from ultralytics import YOLO
from paddleocr import PaddleOCR
from collections import Counter
from huggingface_hub import hf_hub_download
from fastapi import FastAPI, UploadFile, File, HTTPException, Request
from fastapi.responses import HTMLResponse, StreamingResponse, FileResponse
from pydantic import BaseModel
import uvicorn
from pymongo import MongoClient
from azure.storage.blob import BlobServiceClient
from plate_deblur import deblur_plate

load_dotenv()

# ── Logging ────────────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.WARNING,
    format="%(asctime)s [%(levelname)-8s] %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
log = logging.getLogger("anpr")
log.setLevel(logging.DEBUG)

# ── Configuration ──────────────────────────────────────────────────────────────
INPUT_VIDEO  = os.getenv("INPUT_VIDEO", "")
OUTPUT_VIDEO = os.getenv("OUTPUT_VIDEO", "output_anpr_final.mp4")
SAVE_DIR     = os.getenv("SAVE_DIR",    "plate_detections_final")
CROP_DIR     = os.getenv("CROP_DIR",    "plate_crops_final")
CSV_FILE     = os.getenv("CSV_FILE",    "detected_plates_final.csv")

HF_MODEL_ID   = os.getenv("HF_MODEL_ID",   "morsetechlab/yolov11-license-plate-detection")
HF_MODEL_FILE = os.getenv("HF_MODEL_FILE", "license-plate-finetune-v1l.pt")

OCR_REC_MODEL = os.getenv("OCR_REC_MODEL", "")
OCR_DET_MODEL = os.getenv("OCR_DET_MODEL", "")

# ── MongoDB ────────────────────────────────────────────────────────────────────
MONGO_URI             = os.getenv("MONGO_URI", "")
MONGO_COLLECTION_NAME = os.getenv("MONGO_COLLECTION_NAME", "anpr_feedback")

# ── Azure Blob Storage ─────────────────────────────────────────────────────────
AZURE_CONNECTION_STRING = os.getenv("AZURE_CONNECTION_STRING", "")
AZURE_CONTAINER_NAME    = os.getenv("AZURE_CONTAINER_NAME", "nvrdatashinobi")
AZURE_BLOB_PREFIX       = os.getenv("AZURE_BLOB_PREFIX", "live-record/frimages")
STATIC_IMAGE_URL        = f"https://{AZURE_CONTAINER_NAME}.blob.core.windows.net/{AZURE_CONTAINER_NAME}/{AZURE_BLOB_PREFIX}"

PLATE_CROP_LOCAL_DIR = os.getenv("PLATE_CROP_LOCAL_DIR", "plate_crop_feedback")

DISPLAY_LIVE      = False
LOOP_VIDEO        = False

YOLO_CONF         = 0.2
YOLO_IOU          = 0.5
ASPECT_MIN        = 0.5   # was 1.2: allow square/portrait two-wheeler plates
ASPECT_MAX        = 7.0
MAX_BOX_AREA_FRAC = 0.15
# ── Tuned for road cameras with fast-moving vehicles ──────────────────────────
OCR_VOTE_FRAMES   = 3     # was 5: commit after 3 readings so fast vehicles aren't dropped
CONFIRM_LOCK_CONF = 0.82  # stop re-running OCR once this confidence is reached
BLUR_THRESHOLD    = 15    # was 50: less strict — moving plates are naturally blurrier
STALE_FRAMES      = 45    # was 60: detect stale faster → stale-commit triggers sooner

os.makedirs(SAVE_DIR,             exist_ok=True)
os.makedirs(CROP_DIR,             exist_ok=True)
os.makedirs(PLATE_CROP_LOCAL_DIR, exist_ok=True)

# ── Shared State ───────────────────────────────────────────────────────────────
_lock  = threading.Lock()
_state = {
    'frame_rgb':    None,
    'recognized':   [],
    'unrecognized': [],
    'seen_unrec':   set(),
    'frame_count':  0,
    'total_frames': 0,
    'done':         False,
    'output_path':  None,
}

unique_plates   = set()
_feedback_state = {}   # plate_key → {type, label} — shared across all clients

# ── MongoDB init ───────────────────────────────────────────────────────────────
log.info("Initialising MongoDB client...")
try:
    _mongo_client = MongoClient(MONGO_URI, serverSelectionTimeoutMS=5000)
    _mongo_db     = _mongo_client['arcis']
    _mongo_col    = _mongo_db[MONGO_COLLECTION_NAME]
    log.info("MongoDB ready. collection=%s", MONGO_COLLECTION_NAME)
except Exception as _me:
    _mongo_client = _mongo_col = None
    log.error("MongoDB init FAILED: %s", _me)
    log.debug(traceback.format_exc())

# ── Azure init ─────────────────────────────────────────────────────────────────
log.info("Connecting to Azure Blob Storage...")
try:
    _blob_service = BlobServiceClient.from_connection_string(AZURE_CONNECTION_STRING)
    log.info("Azure BlobServiceClient created.")
except Exception as _ae:
    _blob_service = None
    log.error("Azure init FAILED: %s", _ae)
    log.debug(traceback.format_exc())


# ── Storage helpers ────────────────────────────────────────────────────────────
def _decode_b64_image(b64_str):
    try:
        if ',' in b64_str:
            b64_str = b64_str.split(',')[1]
        raw = base64.b64decode(b64_str)
        arr = np.frombuffer(raw, np.uint8)
        img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if img is None:
            log.error("_decode_b64_image: imdecode returned None")
        return img
    except Exception as e:
        log.error("_decode_b64_image FAILED: %s", e)
        return None


def _upload_to_azure(crop_bgr, blob_filename):
    if _blob_service is None:
        return ''
    try:
        _, buf      = cv2.imencode('.jpg', crop_bgr, [cv2.IMWRITE_JPEG_QUALITY, 90])
        blob_name   = f"{AZURE_BLOB_PREFIX}/{blob_filename}"
        blob_client = _blob_service.get_blob_client(container=AZURE_CONTAINER_NAME, blob=blob_name)
        blob_client.upload_blob(buf.tobytes(), overwrite=True)
        url = f"{STATIC_IMAGE_URL}/{blob_filename}"
        log.info("Azure upload OK: %s", url)
        return url
    except Exception as e:
        log.error("_upload_to_azure FAILED: %s", e)
        return ''


def _save_crop_locally(crop_bgr, label):
    ts       = datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    filename = f"{label}_{ts}.jpg"
    path     = os.path.join(PLATE_CROP_LOCAL_DIR, filename)
    ok       = cv2.imwrite(path, crop_bgr)
    if not ok:
        log.error("_save_crop_locally: imwrite failed for %s", path)
    return filename


# ── Model loading ──────────────────────────────────────────────────────────────
log.info("Downloading YOLO model: %s / %s", HF_MODEL_ID, HF_MODEL_FILE)
try:
    _model_path = hf_hub_download(repo_id=HF_MODEL_ID, filename=HF_MODEL_FILE)
    model = YOLO(_model_path).to('cuda')
    log.info("YOLO loaded OK: %s", _model_path)
except Exception as _yolo_err:
    log.critical("YOLO load FAILED: %s", _yolo_err)
    log.debug(traceback.format_exc())
    raise

log.info("Loading PaddleOCR...")
try:
    ocr = PaddleOCR(
        rec_model_dir=OCR_REC_MODEL,
        det_model_dir=OCR_DET_MODEL,
        use_angle_cls=True,
        lang='en',
        use_gpu=True,
        det_db_unclip_ratio=1.8,
        det_db_box_thresh=0.5,
        drop_score=0.7,
        rec_batch_num=1,
    )
    log.info("PaddleOCR loaded OK.")
except Exception as _ocr_err:
    log.critical("PaddleOCR load FAILED: %s", _ocr_err)
    log.debug(traceback.format_exc())
    raise


# ── OCR Character Correction ───────────────────────────────────────────────────
_DIGIT_FIXES = {'O': '0', 'I': '1', 'l': '1', 'S': '5', 'B': '8', 'G': '6', 'Z': '2'}
_ALPHA_FIXES = {'0': 'O', '1': 'I', '5': 'S', '8': 'B'}

def _apply_fixes(chars, start, end, fixes):
    for i in range(start, end):
        if chars[i] in fixes:
            chars[i] = fixes[chars[i]]

# D and O are both letters (not a digit/letter mix like the fixes above), so
# a fixed substitution table can't help — swapping is only safe to try, not
# to assume. We try both readings of each D/O in the state-code segment and
# let is_valid_plate() decide: if only one produces a real state code (e.g.
# raw "OL" isn't a state, but "DL" is), we recover it. If both are already
# valid — DD (Daman & Diu) vs OD (Odisha) is the one real collision — there
# is no way to tell which one OCR actually saw from the text alone, so the
# fewest-edits tiebreak below just keeps whatever OCR originally read.
_DO_CONFUSABLE = ('D', 'O')

def _do_toggle_variants(chars, start, end):
    positions = [i for i in range(start, end) if chars[i] in _DO_CONFUSABLE]
    if not positions:
        yield chars
        return
    for mask in range(1 << len(positions)):
        variant = list(chars)
        for bit, pos in enumerate(positions):
            if mask & (1 << bit):
                variant[pos] = 'O' if variant[pos] == 'D' else 'D'
        yield variant

def correct_plate_chars(text):
    t = text.upper().replace(' ', '').replace('-', '').replace('.', '')
    if len(t) < 5:
        return t
    n = len(t)

    # Bharat series: YY BH NNNN XX — fixed-length (10 chars), starts with 2 digits
    if n == 10 and t[0].isdigit() and t[1].isdigit():
        result = list(t)
        if result[2] == '8':
            result[2] = 'B'
        if result[3] in ('4', '1', 'I', 'l'):
            result[3] = 'H'
        _apply_fixes(result, 4, 8, _DIGIT_FIXES)
        _apply_fixes(result, 8, 10, _ALPHA_FIXES)
        return ''.join(result)

    # Standard: SS (2 letters) + NN (1-2 digit RTO) + AA (1-2 letter series) + NNNN (1-4 digit number).
    # Raw OCR text has no delimiters, so segment boundaries are ambiguous whenever
    # an OCR-confusable char (0/O, 1/I, 5/S, 8/B) sits near a boundary — e.g. "MH12A1234"
    # could split as rto=12/series=A1(->AI)/number=234 or rto=12/series=A/number=1234.
    # Try every plausible split and keep whichever produces a *valid* plate using the
    # fewest character corrections — the interpretation closest to the raw OCR text.
    remaining = n - 2
    best_candidate, best_edits = None, None
    fallback = None
    for rto_len in (2, 1):
        for series_len in (2, 1):
            number_len = remaining - rto_len - series_len
            if number_len < 1 or number_len > 4:
                continue
            result = list(t)
            s_start = 2 + rto_len
            n_start = s_start + series_len
            _apply_fixes(result, 0, 2, _ALPHA_FIXES)                 # state
            _apply_fixes(result, 2, s_start, _DIGIT_FIXES)           # RTO code
            _apply_fixes(result, s_start, n_start, _ALPHA_FIXES)     # series
            _apply_fixes(result, n_start, n, _DIGIT_FIXES)           # number

            for variant in _do_toggle_variants(result, 0, 2):        # state D/O disambiguation
                candidate = ''.join(variant)
                if fallback is None:
                    fallback = candidate
                if not is_valid_plate(candidate):
                    continue
                edits = sum(1 for a, b in zip(t, candidate) if a != b)
                if best_edits is None or edits < best_edits:
                    best_candidate, best_edits = candidate, edits
    return best_candidate if best_candidate is not None else (fallback if fallback is not None else t)


# ── Plate Validator ────────────────────────────────────────────────────────────
VALID_STATES = {
    'MH','PB','GJ','RJ','DL','AN','AP','AR','AS','BR','CH','CG','DD','GL',
    'GA','HR','HP','JK','JH','KA','KL','LA','LD','MP','MN','ML','MZ','NL',
    'OD','PY','SK','TN','TS','TR','UP','UK','WB','TG',
}

# SS NN[N] AA[A] NNNN — RTO code 1-2 digits, series 1-2 letters, number 1-4 digits
_STD_RE = re.compile(r'^[A-Z]{2}[0-9]{1,2}[A-Z]{1,2}[0-9]{1,4}$')
_BH_RE  = re.compile(r'^[0-9]{2}BH[0-9]{4}[A-Z]{2}$')

def is_valid_plate(text):
    if not text:
        return False
    if _BH_RE.match(text):
        return True
    return bool(_STD_RE.match(text) and text[:2] in VALID_STATES)


# SS[ -]NN[ -]AA[ -]NNNN — stricter standard-format check (2-digit RTO code,
# 4-digit number, optional single space/hyphen separator between segments).
_GFG_PLATE_RE = re.compile(r'^[A-Z]{2}[\s-]{0,1}[0-9]{2}[\s-]{0,1}[A-Z]{1,2}[\s-]{0,1}[0-9]{4}$')

def isValidVehicleNumberPlate(str):
    if str is None:
        return False
    return bool(re.search(_GFG_PLATE_RE, str))


def is_plate_accepted(text):
    """Final gate before an OCR reading is trusted: must satisfy the existing
    state/format validator, be exactly 10 characters, and match the stricter
    GFG-style plate regex — except BH-series plates, which are digit-first
    and so can never match that letter-first regex, but are already
    constrained to exactly 10 chars by _BH_RE."""
    if not text or len(text) != 10 or not is_valid_plate(text):
        return False
    return bool(_BH_RE.match(text)) or isValidVehicleNumberPlate(text)


# ── Image Preprocessing ────────────────────────────────────────────────────────
def make_pair(frame_rgb, crop_rgb, target_h=300):
    def resize_h(img, h):
        ratio = h / img.shape[0]
        return cv2.resize(img, (max(1, int(img.shape[1] * ratio)), h))
    left    = resize_h(frame_rgb, target_h)
    right   = resize_h(crop_rgb,  target_h)
    divider = np.full((target_h, 4, 3), (80, 80, 80), dtype=np.uint8)
    return np.concatenate([left, divider, right], axis=1)

def deskew_plate(crop):
    """Straighten a tilted plate crop using the min-area rect of its foreground pixels.
    PaddleOCR's recognizer assumes roughly horizontal text, so even a mild tilt
    (angled camera, off-axis two-wheeler plate) hurts accuracy."""
    if crop is None or crop.size == 0 or crop.shape[0] < 10 or crop.shape[1] < 10:
        return crop
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    _, mask = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    coords = cv2.findNonZero(mask)
    if coords is None or len(coords) < 20:
        return crop
    angle = cv2.minAreaRect(coords)[-1]
    if angle < -45:
        angle = 90 + angle
    # Only correct mild skew — a large angle usually means the mask picked up
    # background/noise rather than the actual plate characters.
    if abs(angle) < 1 or abs(angle) > 20:
        return crop
    h, w = crop.shape[:2]
    M = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
    return cv2.warpAffine(crop, M, (w, h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)

def _normalize_lighting(gray):
    """Contrast-stretch then gamma-correct dark/overexposed crops (shadows,
    night headlight glare) before CLAHE, which otherwise over/under-amplifies
    crops that start out too dark or too bright."""
    if int(gray.max()) - int(gray.min()) < 5:
        return gray  # near-flat crop (fog/glare wipeout) — nothing to stretch
    gray  = cv2.normalize(gray, None, 0, 255, cv2.NORM_MINMAX)
    mean  = gray.mean()
    gamma = 1.4 if mean < 90 else (0.75 if mean > 180 else 1.0)
    if gamma != 1.0:
        table = (np.linspace(0, 1, 256) ** (1.0 / gamma) * 255).astype(np.uint8)
        gray  = cv2.LUT(gray, table)
    return gray

def _sauvola_threshold(gray, window=25, k=0.2, r=128):
    """Local adaptive threshold — more robust than global Otsu when lighting
    is uneven across the plate (e.g. one half lit by headlights, other in shadow)."""
    gray_f  = gray.astype(np.float32)
    mean    = cv2.boxFilter(gray_f, ddepth=-1, ksize=(window, window))
    mean_sq = cv2.boxFilter(gray_f * gray_f, ddepth=-1, ksize=(window, window))
    std     = np.sqrt(np.maximum(mean_sq - mean * mean, 0))
    thresh  = mean * (1 + k * (std / r - 1))
    return np.where(gray_f > thresh, 255, 0).astype(np.uint8)

def preprocess_plate(crop):
    gray  = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    gray  = _normalize_lighting(gray)
    gray  = cv2.fastNlMeansDenoising(gray, h=10)
    clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(4, 4))
    gray  = clahe.apply(gray)
    scale = max(2, int(100 / max(gray.shape[0], 1)))
    gray  = cv2.resize(gray, (gray.shape[1] * scale, gray.shape[0] * scale), interpolation=cv2.INTER_LANCZOS4)
    kern  = np.array([[0, -1, 0], [-1, 5, -1], [0, -1, 0]])
    gray  = cv2.filter2D(gray, -1, kern)
    return cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)

def is_blurry(crop):
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    return cv2.Laplacian(gray, cv2.CV_64F).var() < BLUR_THRESHOLD

def get_plate_variants(crop):
    crop   = deskew_plate(crop)
    padded = cv2.copyMakeBorder(crop, 8, 8, 12, 12, cv2.BORDER_CONSTANT, value=(255, 255, 255))
    gray   = cv2.cvtColor(padded, cv2.COLOR_BGR2GRAY)
    gray   = _normalize_lighting(gray)
    gray   = cv2.fastNlMeansDenoising(gray, h=10)
    clahe  = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(4, 4))
    gray   = clahe.apply(gray)
    scale  = max(2, int(100 / max(gray.shape[0], 1)))
    gray   = cv2.resize(gray, (gray.shape[1] * scale, gray.shape[0] * scale), interpolation=cv2.INTER_LANCZOS4)
    kern   = np.array([[0, -1, 0], [-1, 5, -1], [0, -1, 0]])
    sharp  = cv2.filter2D(gray, -1, kern)
    _, otsu     = cv2.threshold(sharp, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    adaptive    = cv2.adaptiveThreshold(sharp, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 11, 2)
    inverted    = cv2.bitwise_not(otsu)
    k_morph     = cv2.getStructuringElement(cv2.MORPH_RECT, (2, 2))
    otsu_closed = cv2.morphologyEx(otsu, cv2.MORPH_CLOSE, k_morph)
    sauvola     = _sauvola_threshold(sharp)
    return [
        cv2.cvtColor(sharp,       cv2.COLOR_GRAY2BGR),
        cv2.cvtColor(otsu,        cv2.COLOR_GRAY2BGR),
        cv2.cvtColor(adaptive,    cv2.COLOR_GRAY2BGR),
        cv2.cvtColor(inverted,    cv2.COLOR_GRAY2BGR),
        cv2.cvtColor(otsu_closed, cv2.COLOR_GRAY2BGR),
        cv2.cvtColor(sauvola,     cv2.COLOR_GRAY2BGR),
    ]

def ocr_best_result(crop):
    # get_plate_variants() produces several competing filters (sharpen, Otsu,
    # adaptive threshold, inverted, Otsu+morph-close, Sauvola) — the raw-confidence
    # winner isn't necessarily the correct reading, since a filter can garble/invent
    # characters while still reporting high OCR confidence. Same guard principle as
    # deblur: prefer a variant whose reading is an accepted, valid plate over one
    # that's merely more confident but wrong; only fall back to raw confidence when
    # no variant produced an accepted plate at all.
    best_text, best_conf, best_accepted = '', 0.0, False
    for i, variant in enumerate(get_plate_variants(crop)):
        try:
            result = ocr.ocr(variant, cls=True)
            if not result or not result[0]:
                log.debug("OCR variant %d: no result", i)
                continue
            text, total_conf, count = '', 0.0, 0
            # Sort by top-Y so two-line plates (two-wheelers) join in correct order
            all_words = sorted(
                [w for line in result for w in line],
                key=lambda w: min(pt[1] for pt in w[0])
            )
            for word_info in all_words:
                text       += word_info[1][0]
                total_conf += word_info[1][1]
                count      += 1
            text     = text.strip().upper()
            avg_conf = total_conf / count if count > 0 else 0.0
            log.debug("OCR variant %d: text=%r conf=%.3f", i, text, avg_conf)
            if not text:
                continue
            accepted = is_plate_accepted(correct_plate_chars(text))
            if accepted and not best_accepted:
                best_conf, best_text, best_accepted = avg_conf, text, True
            elif accepted == best_accepted and avg_conf > best_conf:
                best_conf, best_text = avg_conf, text
        except Exception as _e:
            log.warning("OCR variant %d exception: %s", i, _e)
            continue
    return best_text, best_conf


def ocr_with_deblur_guard(crop, angle_hint=None):
    """OCR a plate crop, only trusting deblur when it actually helps.

    Deblurring can sharpen a plate into a cleaner read, but it can just as
    easily invent/garble characters on a crop that was already borderline —
    so instead of always swapping in the deblurred version, we OCR both and
    keep whichever produced the better (accepted, higher-confidence) result.
    Returns (crop_used, raw_text, ocr_conf).
    """
    if not is_blurry(crop):
        raw_text, conf = ocr_best_result(crop)
        return crop, raw_text, conf

    orig_text, orig_conf = ocr_best_result(crop)
    orig_ok = is_plate_accepted(correct_plate_chars(orig_text)) if orig_text else False

    deblurred          = deblur_plate(crop, angle_hint=angle_hint)
    deb_text, deb_conf = ocr_best_result(deblurred)
    deb_ok             = is_plate_accepted(correct_plate_chars(deb_text)) if deb_text else False

    if deb_ok and (not orig_ok or deb_conf >= orig_conf):
        return deblurred, deb_text, deb_conf
    if orig_ok:
        return crop, orig_text, orig_conf
    # Neither reading was accepted — fall back to whichever read something
    # at all, so downstream voting/logging still has the higher-confidence
    # (if unreliable) guess rather than nothing.
    if deb_conf > orig_conf:
        return deblurred, deb_text, deb_conf
    return crop, orig_text, orig_conf


# ── Drawing Helpers ────────────────────────────────────────────────────────────
def draw_hud_corners(img, box, color, thickness=3, length=30):
    x1, y1, x2, y2 = box
    for pt, dx, dy in [
        ((x1,y1),+length,+length), ((x2,y1),-length,+length),
        ((x1,y2),+length,-length), ((x2,y2),-length,-length),
    ]:
        px, py = pt
        cv2.line(img, pt, (px+dx, py),    color, thickness)
        cv2.line(img, pt, (px,    py+dy), color, thickness)

def draw_label_badge(img, x, y, text, color):
    font  = cv2.FONT_HERSHEY_DUPLEX
    scale, thick = 0.65, 1
    (tw, th), bl = cv2.getTextSize(text, font, scale, thick)
    pad  = 8
    bx1  = max(x, 0)
    by1  = max(y - th - bl - pad*2, 0)
    bx2, by2 = bx1 + tw + pad*2, by1 + th + bl + pad*2
    ov = img.copy()
    cv2.rectangle(ov, (bx1,by1), (bx2,by2), (15,15,15), -1)
    cv2.addWeighted(ov, 0.75, img, 0.25, 0, img)
    cv2.line(img, (bx1,by1), (bx1,by2), color, 3)
    cv2.putText(img, text, (bx1+pad, by2-pad), font, scale, (255,255,255), thick, cv2.LINE_AA)

def draw_dashboard(img, n_det, n_uniq, frame_no, total):
    h, w   = img.shape[:2]
    pw, ph = 390, 90
    px, py = w - pw - 15, 15
    ov = img.copy()
    cv2.rectangle(ov, (px,py), (px+pw,py+ph), (10,10,12), -1)
    cv2.addWeighted(ov, 0.82, img, 0.18, 0, img)
    accent = (0,255,150) if n_det > 0 else (160,160,160)
    cv2.line(img, (px,py),    (px,py+ph),    accent, 3)
    cv2.line(img, (px,py),    (px+pw,py),    accent, 2)
    cv2.line(img, (px,py+ph), (px+pw,py+ph), accent, 1)
    cv2.putText(img, "ANPR MONITOR [FINAL+RL]",         (px+12, py+26), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (255,255,255), 1, cv2.LINE_AA)
    cv2.putText(img, f"DETECTED: {n_det}   UNIQUE: {n_uniq}", (px+12, py+52), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (160,160,160), 1, cv2.LINE_AA)
    ts = datetime.now().strftime("%Y-%m-%d  %H:%M:%S")
    cv2.putText(img, ts, (px+12, py+76), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (100,200,255), 1, cv2.LINE_AA)
    bar_y = h - 8
    cv2.rectangle(img, (0,bar_y), (w,h), (30,30,30), -1)
    if total > 0:
        cv2.rectangle(img, (0,bar_y), (int(w*frame_no/total), h), accent, -1)


# ── CSV / Snapshot ─────────────────────────────────────────────────────────────
def append_to_csv(plate, track_id, frame_no, conf):
    with open(CSV_FILE, 'a', newline='', encoding='utf-8') as f:
        csv.writer(f).writerow([plate, datetime.now().strftime('%Y-%m-%d %H:%M:%S'), track_id, frame_no, f"{conf:.2f}"])

def save_snapshots(frame, crop, plate_text, track_id):
    ts   = datetime.now().strftime('%Y%m%d_%H%M%S')
    base = f"{plate_text}_{ts}_ID{track_id}"
    cv2.imwrite(os.path.join(SAVE_DIR, base + "_full.jpg"), frame)
    cv2.imwrite(os.path.join(CROP_DIR, base + "_crop.jpg"), crop)


# ── Single-Image Analysis ──────────────────────────────────────────────────────
def process_single_image(img_rgb):
    img_bgr    = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR)
    h, w       = img_bgr.shape[:2]
    frame_area = w * h
    log.info("process_single_image: %dx%d", w, h)

    results   = model.predict(img_bgr, conf=YOLO_CONF, iou=YOLO_IOU, verbose=False)
    annotated = img_bgr.copy()
    plates    = []

    if results and results[0].boxes is not None:
        for box in results[0].boxes:
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            conf_val = float(box.conf[0])
            bw, bh   = x2 - x1, y2 - y1
            if bw * bh > frame_area * MAX_BOX_AREA_FRAC:
                continue
            aspect = bw / bh if bh > 0 else 0
            if not (ASPECT_MIN <= aspect <= ASPECT_MAX):
                continue
            crop = img_bgr[y1:y2, x1:x2]
            if crop.size == 0:
                continue

            plate_text = None
            ocr_raw    = ''
            crop, raw_text, ocr_conf = ocr_with_deblur_guard(crop)
            log.debug("single_image box=(%d,%d,%d,%d) conf=%.2f raw=%r ocr_conf=%.2f",
                      x1, y1, x2, y2, conf_val, raw_text, ocr_conf)
            if raw_text:
                corrected = correct_plate_chars(raw_text)
                ocr_raw   = corrected
                if is_plate_accepted(corrected):
                    plate_text = corrected

            color = (0, 255, 120) if plate_text else (0, 80, 255)
            ov    = annotated.copy()
            cv2.rectangle(ov, (x1, y1), (x2, y2), color, -1)
            cv2.addWeighted(ov, 0.12, annotated, 0.88, 0, annotated)
            L = max(10, int(min(bw, bh) * 0.25))
            draw_hud_corners(annotated, (x1, y1, x2, y2), color, thickness=3, length=L)
            cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 1)
            label = plate_text if plate_text else (ocr_raw if ocr_raw else f"Plate [{conf_val:.2f}]")
            draw_label_badge(annotated, x1, y1, label, color)

            plates.append({
                'plate':      plate_text,
                'ocr_raw':    ocr_raw,
                'conf':       f"{conf_val:.2f}",
                'crop_rgb':   cv2.cvtColor(crop, cv2.COLOR_BGR2RGB),
                'recognized': plate_text is not None,
            })

    return cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB), plates


# ── Stale-Commit Helper ────────────────────────────────────────────────────────
# Called when a track goes stale (vehicle left frame). Saves the best plate
# reading accumulated so far — critical for fast-moving vehicles that leave
# before the normal voting threshold is reached.
def _try_stale_commit(tid, confirmed_plates, ocr_vote_pool, track_conf, last_frame_crop, frame_count):
    if tid in confirmed_plates:
        return  # already committed via normal path
    pool = ocr_vote_pool.get(tid)
    if not pool:
        return
    text_scores = {}
    text_counts = {}
    for txt, conf in pool:
        text_scores[txt] = text_scores.get(txt, 0.0) + conf
        text_counts[txt] = text_counts.get(txt, 0) + 1
    best_raw  = max(text_scores, key=text_scores.get)
    corrected = correct_plate_chars(best_raw)
    avg_conf  = text_scores[best_raw] / text_counts[best_raw]
    if not is_plate_accepted(corrected) or corrected in unique_plates:
        return
    unique_plates.add(corrected)
    last_data = last_frame_crop.get(tid)
    if not last_data:
        return
    snap, crop_saved = last_data
    save_snapshots(snap, crop_saved, corrected, tid)
    append_to_csv(corrected, tid, frame_count, track_conf.get(tid, 0.0))
    snap_rgb = cv2.cvtColor(snap, cv2.COLOR_BGR2RGB)
    crop_rgb = cv2.cvtColor(crop_saved, cv2.COLOR_BGR2RGB)
    ts_now   = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
    with _lock:
        _state['recognized'].append({
            'plate':     corrected,
            'timestamp': ts_now,
            'conf':      f"{avg_conf:.2f}",
            'track_id':  tid,
            'tag':       '[FAST]',
            'frame_rgb': snap_rgb,
            'crop_rgb':  crop_rgb,
        })
        # Remove from unrecognized since it's now confirmed
        _state['unrecognized'] = [e for e in _state['unrecognized'] if e.get('track_id') != tid]
        _state['seen_unrec'].discard(tid)
    log.info("PLATE [FAST-COMMIT]: %s  conf=%.2f  track=%s  pool_size=%d",
             corrected, avg_conf, tid, len(pool))


# ── Video Processing Thread ────────────────────────────────────────────────────
def process_video():
    global _processing
    try:
        _process_video_inner()
    except Exception as e:
        log.error("process_video CRASHED: %s", e)
        log.debug(traceback.format_exc())
        with _lock:
            _state['done'] = True
    finally:
        _processing = False


def _process_video_inner():
    log.info("process_video: starting input=%s", INPUT_VIDEO)
    cap = cv2.VideoCapture(INPUT_VIDEO)
    if not cap.isOpened():
        log.error("Cannot open: %s", INPUT_VIDEO)
        with _lock:
            _state['done'] = True
        return

    src_w   = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    src_h   = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    src_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total   = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    with _lock:
        _state['total_frames'] = total

    log.info("process_video: %dx%d @ %.1f fps  total=%d  output=%s",
             src_w, src_h, src_fps, total, OUTPUT_VIDEO)

    writer = cv2.VideoWriter(OUTPUT_VIDEO, cv2.VideoWriter_fourcc(*'mp4v'), src_fps, (src_w, src_h))

    with open(CSV_FILE, 'w', newline='', encoding='utf-8') as f:
        csv.writer(f).writerow(['plate','timestamp','track_id','frame_no','yolo_conf'])

    confirmed_plates = {}   # track_id → (plate_text, avg_conf)
    ocr_vote_pool    = {}
    box_history      = {}
    last_seen_frame  = {}
    track_conf       = {}
    last_frame_crop  = {}   # track_id → (frame_snapshot_bgr, crop_bgr) — best non-blurry crop seen
    last_center      = {}   # track_id → (cx, cy) — previous frame's box center, for motion-angle estimate
    current_dets     = []
    frame_count      = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            if LOOP_VIDEO:
                cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                continue
            break

        frame_count += 1

        # ── Stale track cleanup — commit best reading before dropping ──────────
        stale = [tid for tid, lf in last_seen_frame.items() if frame_count - lf > STALE_FRAMES]
        for tid in stale:
            _try_stale_commit(tid, confirmed_plates, ocr_vote_pool, track_conf, last_frame_crop, frame_count)
            confirmed_plates.pop(tid, None)
            ocr_vote_pool.pop(tid, None)
            box_history.pop(tid, None)
            last_seen_frame.pop(tid, None)
            track_conf.pop(tid, None)
            last_frame_crop.pop(tid, None)
            last_center.pop(tid, None)

        results    = model.track(frame, persist=True, verbose=False, conf=YOLO_CONF, iou=YOLO_IOU)
        new_dets   = []
        frame_area = src_w * src_h

        if results and results[0].boxes is not None:
            for box in results[0].boxes:
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                track_id = int(box.id[0]) if box.id is not None else None
                conf_val = float(box.conf[0])

                bw, bh   = x2 - x1, y2 - y1
                box_area = bw * bh

                if box_area > frame_area * MAX_BOX_AREA_FRAC:
                    continue
                aspect = bw / bh if bh > 0 else 0
                if not (ASPECT_MIN <= aspect <= ASPECT_MAX):
                    continue

                angle_hint = None
                if track_id is not None:
                    last_seen_frame[track_id] = frame_count
                    track_conf[track_id]      = conf_val
                    hist = box_history.setdefault(track_id, [])
                    hist.append(box_area)
                    box_history[track_id] = hist[-5:]
                    if len(hist) >= 3:
                        variance = max(hist) / min(hist) if min(hist) > 0 else 999
                        if variance > 2.0:
                            continue

                    # Motion-blur direction usually matches the vehicle's on-screen
                    # travel direction — use frame-to-frame center displacement as
                    # a PSF angle hint instead of always guessing near-horizontal.
                    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
                    prev_center = last_center.get(track_id)
                    if prev_center is not None:
                        dx, dy = cx - prev_center[0], cy - prev_center[1]
                        if (dx * dx + dy * dy) ** 0.5 >= 2:
                            angle_hint = float(np.degrees(np.arctan2(-dy, dx)))
                    last_center[track_id] = (cx, cy)

                entry           = confirmed_plates.get(track_id) if track_id is not None else None
                recognized      = entry[0] if entry else None
                recognized_conf = entry[1] if entry else 0.0
                locked          = recognized_conf >= CONFIRM_LOCK_CONF

                if not locked:
                    crop = frame[y1:y2, x1:x2]
                    ch, cw = crop.shape[:2]
                    # Relaxed size limit — includes two-wheeler portrait plates
                    if cw < 15 or ch < 6 or cw > 640 or ch > 400:
                        continue
                    crop, raw_text, ocr_conf = ocr_with_deblur_guard(crop, angle_hint=angle_hint)

                    if not raw_text:
                        new_dets.append({
                            'box':      (x1,y1,x2,y2),
                            'conf':     conf_val,
                            'label':    f"ID:{track_id} [blur]",
                            'color':    (80,80,80),
                            'crop_rgb': cv2.cvtColor(crop, cv2.COLOR_BGR2RGB),
                            'track_id': track_id,
                            'recognized': recognized,
                        })
                        continue

                    # Store best crop for this track (used by stale-commit)
                    if track_id is not None:
                        last_frame_crop[track_id] = (frame.copy(), crop.copy())

                    if raw_text and track_id is not None:
                        pool = ocr_vote_pool.setdefault(track_id, [])
                        pool.append((raw_text, ocr_conf))
                        ocr_vote_pool[track_id] = pool[-OCR_VOTE_FRAMES:]

                        # Start voting after 1 reading; commit when valid plate found
                        if len(pool) >= 1:
                            text_scores = {}
                            text_counts = {}
                            for txt, conf in pool:
                                text_scores[txt] = text_scores.get(txt, 0.0) + conf
                                text_counts[txt] = text_counts.get(txt, 0) + 1
                            best_raw  = max(text_scores, key=text_scores.get)
                            corrected = correct_plate_chars(best_raw)
                            avg_conf  = text_scores[best_raw] / text_counts[best_raw]

                            if is_plate_accepted(corrected) and avg_conf > recognized_conf:
                                old_recognized  = recognized
                                recognized      = corrected
                                recognized_conf = avg_conf
                                confirmed_plates[track_id] = (recognized, recognized_conf)
                                ts_now = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
                                tag    = '[UPGRADED]' if old_recognized else '[NEW]'
                                log.info("PLATE %s: %s  conf=%.2f  track=%s  frame=%d",
                                         tag, recognized, avg_conf, track_id, frame_count)

                                if recognized not in unique_plates:
                                    unique_plates.add(recognized)

                                    snap = frame.copy()
                                    draw_hud_corners(snap, (x1,y1,x2,y2), (0,255,120), thickness=4, length=40)
                                    ov = snap.copy()
                                    cv2.rectangle(ov, (x1,y1),(x2,y2),(0,255,120),-1)
                                    cv2.addWeighted(ov, 0.15, snap, 0.85, 0, snap)
                                    draw_label_badge(snap, x1, y1, recognized, (0,255,120))

                                    save_snapshots(snap, crop, recognized, track_id)
                                    append_to_csv(recognized, track_id, frame_count, conf_val)

                                    snap_rgb = cv2.cvtColor(snap, cv2.COLOR_BGR2RGB)
                                    crop_rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)

                                    with _lock:
                                        _state['recognized'].append({
                                            'plate':     recognized,
                                            'timestamp': ts_now,
                                            'conf':      f"{avg_conf:.2f}",
                                            'track_id':  track_id,
                                            'tag':       tag,
                                            'frame_rgb': snap_rgb,
                                            'crop_rgb':  crop_rgb,
                                        })
                                        # Remove from unrecognized now that plate is confirmed
                                        _state['unrecognized'] = [
                                            e for e in _state['unrecognized']
                                            if e.get('track_id') != track_id
                                        ]
                                        _state['seen_unrec'].discard(track_id)

                if recognized:
                    label = f"{recognized}  [{conf_val:.2f}]"
                    color = (0, 255, 0)
                elif track_id is not None and track_id in ocr_vote_pool:
                    pool  = ocr_vote_pool[track_id]
                    votes = len(pool)
                    if votes >= OCR_VOTE_FRAMES:
                        txt_scores = {}
                        for txt, c in pool:
                            txt_scores[txt] = txt_scores.get(txt, 0.0) + c
                        best_guess = correct_plate_chars(max(txt_scores, key=txt_scores.get))
                        label = f"~{best_guess}  [{conf_val:.2f}]"
                        color = (0, 165, 255)
                    else:
                        label = f"ID:{track_id} voting {votes}/{OCR_VOTE_FRAMES}"
                        color = (0, 200, 255)
                else:
                    label = f"ID:{track_id}  [{conf_val:.2f}]" if track_id else "Plate"
                    color = (0, 0, 255)

                crop_for_ui = frame[y1:y2, x1:x2]
                new_dets.append({
                    'box':        (x1,y1,x2,y2),
                    'conf':       conf_val,
                    'label':      label,
                    'color':      color,
                    'crop_rgb':   cv2.cvtColor(crop_for_ui, cv2.COLOR_BGR2RGB) if crop_for_ui.size > 0 else None,
                    'track_id':   track_id,
                    'recognized': recognized,
                })

        current_dets = new_dets

        for det in current_dets:
            x1,y1,x2,y2 = det['box']
            color, label = det['color'], det['label']
            ov = frame.copy()
            cv2.rectangle(ov, (x1,y1),(x2,y2), color, -1)
            cv2.addWeighted(ov, 0.12, frame, 0.88, 0, frame)
            L = max(10, int(min(x2-x1, y2-y1)*0.25))
            draw_hud_corners(frame, (x1,y1,x2,y2), color, thickness=3, length=L)
            cv2.rectangle(frame, (x1,y1),(x2,y2), color, 1)
            draw_label_badge(frame, x1, y1, label, color)

        draw_dashboard(frame, len(current_dets), len(unique_plates), frame_count, total)
        writer.write(frame)

        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        with _lock:
            _state['frame_rgb']   = frame_rgb
            _state['frame_count'] = frame_count
            for d in current_dets:
                tid = d.get('track_id')
                if d.get('crop_rgb') is None or tid is None:
                    continue
                label = d.get('label', '')
                has_real_ocr = label and not label.startswith(f'ID:{tid}')
                if tid not in _state['seen_unrec']:
                    _state['seen_unrec'].add(tid)
                    _state['unrecognized'].append({
                        'track_id':  tid,
                        'timestamp': datetime.now().strftime('%H:%M:%S'),
                        'crop_rgb':  d['crop_rgb'],
                        'frame_rgb': frame_rgb,
                        'conf':      f"{d['conf']:.2f}",
                        'ocr_text':  label,
                    })
                elif has_real_ocr:
                    for entry in _state['unrecognized']:
                        if entry.get('track_id') == tid:
                            prev = entry.get('ocr_text', '')
                            if not prev or prev.startswith(f'ID:{tid}'):
                                entry['ocr_text'] = label
                            break

    cap.release()
    writer.release()
    with _lock:
        _state['done']        = True
        _state['output_path'] = OUTPUT_VIDEO if os.path.exists(OUTPUT_VIDEO) else None
    log.info("process_video DONE. output=%s  unique_plates=%d  %s",
             OUTPUT_VIDEO, len(unique_plates), list(unique_plates))


# ── FastAPI ────────────────────────────────────────────────────────────────────
app         = FastAPI(title="ANPR Final Monitor")
_processing = False


def to_b64(rgb_img, max_w=320, max_h=200):
    h, w  = rgb_img.shape[:2]
    scale = min(max_w / w, max_h / h, 1.0)
    if scale < 1.0:
        rgb_img = cv2.resize(rgb_img, (int(w * scale), int(h * scale)))
    bgr = cv2.cvtColor(rgb_img, cv2.COLOR_RGB2BGR)
    _, buf = cv2.imencode('.jpg', bgr, [cv2.IMWRITE_JPEG_QUALITY, 80])
    return base64.b64encode(buf).decode()


# ── Request models ─────────────────────────────────────────────────────────────
class LikeRequest(BaseModel):
    plate:    str
    crop_b64: str

class DislikeRequest(BaseModel):
    plate:           str
    corrected_plate: str
    crop_b64:        str

class AnalyzeImageRequest(BaseModel):
    image_b64: str


# ── RL Feedback logic ──────────────────────────────────────────────────────────
def _do_like(plate_text: str, crop_b64: str):
    log.info("_do_like: plate=%r", plate_text)
    crop_bgr  = _decode_b64_image(crop_b64) if crop_b64 else None
    ts_str    = datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    blob_name = f"like_{plate_text}_{ts_str}.jpg"
    azure_url = ''
    if crop_bgr is not None:
        try:
            _save_crop_locally(crop_bgr, f"like_{plate_text}")
        except Exception as e:
            log.error("_do_like local save: %s", e)
        try:
            azure_url = _upload_to_azure(crop_bgr, blob_name)
        except Exception as e:
            log.error("_do_like azure: %s", e)
    if _mongo_col is not None:
        try:
            result = _mongo_col.insert_one({
                'number_plate_text':          plate_text,
                'number_plate_cropped_image': azure_url,
                'action':                     'like',
                'timestamp':                  datetime.now().isoformat(),
            })
            log.info("_do_like MongoDB OK _id=%s", result.inserted_id)
        except Exception as e:
            log.error("_do_like MongoDB: %s", e)
            raise
    else:
        log.error("_do_like: MongoDB not connected")
    with _lock:
        _feedback_state[plate_text] = {'type': 'liked', 'label': plate_text}
    return azure_url


def _do_dislike(corrected_plate: str, crop_b64: str, fb_key: str = ''):
    log.info("_do_dislike: corrected=%r", corrected_plate)
    crop_bgr  = _decode_b64_image(crop_b64) if crop_b64 else None
    ts_str    = datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    blob_name = f"dislike_{corrected_plate}_{ts_str}.jpg"
    azure_url = ''
    if crop_bgr is not None:
        try:
            _save_crop_locally(crop_bgr, f"dislike_{corrected_plate}")
        except Exception as e:
            log.error("_do_dislike local save: %s", e)
        try:
            azure_url = _upload_to_azure(crop_bgr, blob_name)
        except Exception as e:
            log.error("_do_dislike azure: %s", e)
    if _mongo_col is not None:
        try:
            result = _mongo_col.insert_one({
                'number_plate_corrected_text': corrected_plate,
                'number_plate_cropped_image':  azure_url,
                'action':                      'dislike',
                'timestamp':                   datetime.now().isoformat(),
            })
            log.info("_do_dislike MongoDB OK _id=%s", result.inserted_id)
        except Exception as e:
            log.error("_do_dislike MongoDB: %s", e)
            raise
    else:
        log.error("_do_dislike: MongoDB not connected")
    with _lock:
        _feedback_state[fb_key or corrected_plate] = {'type': 'corrected', 'label': corrected_plate}
    return azure_url


# ── API endpoints ──────────────────────────────────────────────────────────────
@app.get("/api/stats")
def api_stats():
    with _lock:
        fc    = _state['frame_count']
        total = _state['total_frames']
        nrec  = len(_state['recognized'])
        done  = _state['done']
    return {
        "frame_count":   fc,
        "total_frames":  total,
        "unique_plates": nrec,
        "done":          done,
        "processing":    _processing,
    }


@app.get("/api/recognized")
def api_recognized():
    with _lock:
        items = list(_state['recognized'])
    result = []
    for entry in reversed(items):
        result.append({
            "plate":          entry.get('plate', ''),
            "timestamp":      entry.get('timestamp', ''),
            "conf":           entry.get('conf', ''),
            "track_id":       entry.get('track_id', ''),
            "tag":            entry.get('tag', '[NEW]'),
            "frame_b64":      to_b64(entry['frame_rgb'], max_w=360, max_h=210) if entry.get('frame_rgb') is not None else '',
            "frame_full_b64": to_b64(entry['frame_rgb'], max_w=960, max_h=540) if entry.get('frame_rgb') is not None else '',
            "crop_b64":       to_b64(entry['crop_rgb'],  max_w=240, max_h=90)  if entry.get('crop_rgb')  is not None else '',
        })
    return result


@app.get("/api/unrecognized")
def api_unrecognized():
    with _lock:
        items = list(_state['unrecognized'])
    result = []
    for entry in reversed(items):
        result.append({
            "track_id":       entry.get('track_id', ''),
            "timestamp":      entry.get('timestamp', ''),
            "conf":           entry.get('conf', ''),
            "ocr_text":       entry.get('ocr_text', ''),
            "frame_b64":      to_b64(entry['frame_rgb'], max_w=360, max_h=210) if entry.get('frame_rgb') is not None else '',
            "frame_full_b64": to_b64(entry['frame_rgb'], max_w=960, max_h=540) if entry.get('frame_rgb') is not None else '',
            "crop_b64":       to_b64(entry['crop_rgb'],  max_w=240, max_h=90)  if entry.get('crop_rgb')  is not None else '',
        })
    return result


@app.post("/api/upload-video")
async def api_upload_video(file: UploadFile = File(...)):
    global INPUT_VIDEO, OUTPUT_VIDEO, _processing
    log.info("POST /api/upload-video filename=%r", file.filename)
    if _processing:
        raise HTTPException(status_code=400, detail="Already processing a video.")
    tmp_dir    = "/tmp/anpr_uploads"
    os.makedirs(tmp_dir, exist_ok=True)
    video_path = os.path.join(tmp_dir, file.filename)
    content    = await file.read()
    with open(video_path, "wb") as f:
        f.write(content)
    INPUT_VIDEO  = video_path
    base         = os.path.splitext(os.path.basename(video_path))[0]
    OUTPUT_VIDEO = os.path.join(
        os.path.dirname(os.path.abspath(__file__)),
        f"{base}_annotated_final.mp4"
    )
    with _lock:
        _state['recognized']   = []
        _state['unrecognized'] = []
        _state['seen_unrec']   = set()
        _state['frame_count']  = 0
        _state['total_frames'] = 0
        _state['done']         = False
        _state['frame_rgb']    = None
        _state['output_path']  = None
    unique_plates.clear()
    _processing = True
    threading.Thread(target=process_video, daemon=True).start()
    log.info("Processing thread started: %s", file.filename)
    return {"status": "ok", "message": f"Started: {file.filename}"}


@app.post("/api/analyze-image")
async def api_analyze_image(req: AnalyzeImageRequest):
    img_bgr = _decode_b64_image(req.image_b64)
    if img_bgr is None:
        raise HTTPException(status_code=400, detail="Could not decode image")
    img_rgb            = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    annotated_rgb, plates = process_single_image(img_rgb)
    plates_out = []
    for p in plates:
        plates_out.append({
            "plate":         p.get('plate', ''),
            "ocr_raw":       p.get('ocr_raw', ''),
            "conf":          p.get('conf', ''),
            "recognized":    p.get('recognized', False),
            "crop_b64":      to_b64(p['crop_rgb'], max_w=400, max_h=140) if p.get('crop_rgb') is not None else '',
            "crop_full_b64": to_b64(p['crop_rgb'], max_w=900, max_h=320) if p.get('crop_rgb') is not None else '',
        })
    return {
        "annotated_b64": to_b64(annotated_rgb, max_w=960, max_h=720),
        "plates":        plates_out,
    }


@app.get("/api/live-frame")
def api_live_frame():
    with _lock:
        frame = _state['frame_rgb']
    if frame is None:
        raise HTTPException(status_code=404, detail="No frame yet")
    bgr = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
    _, buf = cv2.imencode('.jpg', bgr, [cv2.IMWRITE_JPEG_QUALITY, 75])
    return StreamingResponse(iter([buf.tobytes()]), media_type="image/jpeg")


@app.get("/api/output-video")
def api_output_video():
    with _lock:
        done = _state['done']
        path = _state['output_path']
    if not done or not path or not os.path.exists(path):
        raise HTTPException(status_code=404, detail="Output video not ready")
    return FileResponse(path, media_type="video/mp4", filename=os.path.basename(path))


@app.post("/api/like")
def api_like(req: LikeRequest):
    try:
        _do_like(req.plate.strip(), req.crop_b64)
        return {"status": "ok", "message": f"Saved: {req.plate}"}
    except Exception as e:
        log.error("POST /api/like FAILED: %s", e)
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/api/dislike")
def api_dislike(req: DislikeRequest):
    try:
        _do_dislike(req.corrected_plate.strip(), req.crop_b64, fb_key=req.plate.strip())
        return {"status": "ok", "message": f"Corrected: {req.corrected_plate}"}
    except Exception as e:
        log.error("POST /api/dislike FAILED: %s", e)
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/api/feedback-state")
def api_feedback_state():
    with _lock:
        return dict(_feedback_state)


# ── HTML SPA ───────────────────────────────────────────────────────────────────
@app.get("/", response_class=HTMLResponse)
async def index():
    return _HTML_PAGE


_HTML_PAGE = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>ANPR Final Monitor</title>
<style>
*{box-sizing:border-box;margin:0;padding:0}
body{background:#0d0d1a;color:#cdd6f4;font-family:'Courier New',monospace;min-height:100vh}
::-webkit-scrollbar{width:6px;height:6px}
::-webkit-scrollbar-track{background:#0d0d1a}
::-webkit-scrollbar-thumb{background:#313244;border-radius:3px}
::-webkit-scrollbar-thumb:hover{background:#45475a}
.header{display:flex;align-items:center;justify-content:space-between;padding:18px 24px 14px;border-bottom:1px solid #1e1e2e;background:#0d0d1a;position:sticky;top:0;z-index:100}
.header-logo{display:flex;align-items:center;gap:12px}
.logo-icon{width:36px;height:36px;border-radius:8px;background:linear-gradient(135deg,#a6e3a1,#94e2d5);display:flex;align-items:center;justify-content:center;font-size:20px;font-weight:900;color:#1e1e2e;flex-shrink:0}
.logo-title{font-size:20px;font-weight:800;color:#cdd6f4;letter-spacing:.5px;line-height:1}
.logo-sub{font-size:10px;color:#45475a;margin-top:3px;letter-spacing:.4px}
.header-meta{text-align:right;font-size:10px;color:#45475a;line-height:1.9}
.header-meta span{color:#89b4fa}
.tab-bar{display:flex;border-bottom:2px solid #1e1e2e;padding:0 24px;background:#0d0d1a}
.tab-btn{background:none;border:none;border-bottom:2px solid transparent;margin-bottom:-2px;padding:13px 20px;color:#45475a;font-family:'Courier New',monospace;font-size:12px;font-weight:700;letter-spacing:.6px;text-transform:uppercase;cursor:pointer;transition:color .18s,border-color .18s}
.tab-btn:hover:not(.active){color:#cdd6f4;border-bottom-color:#45475a}
.tab-btn.active{color:#a6e3a1;border-bottom-color:#a6e3a1}
.tab-panel{display:none;padding:20px 24px}
.tab-panel.active{display:block}
.inner-tab-bar{display:flex;border-bottom:1px solid #1e1e2e;margin-bottom:16px}
.inner-tab-btn{background:none;border:none;border-bottom:2px solid transparent;margin-bottom:-1px;padding:10px 18px;color:#585b70;font-family:'Courier New',monospace;font-size:12px;cursor:pointer;transition:color .15s,border-color .15s}
.inner-tab-btn:hover:not(.active){color:#cdd6f4}
.inner-tab-btn.active{color:#89b4fa;border-bottom-color:#89b4fa}
.inner-panel{display:none}
.inner-panel.active{display:block}
.controls-row{display:flex;gap:16px;align-items:flex-start;margin-bottom:16px;flex-wrap:wrap}
.upload-area{flex:1;min-width:280px;border:1.5px dashed #313244;border-radius:12px;background:#181825;padding:22px;text-align:center;cursor:pointer;transition:border-color .2s,background .2s}
.upload-area:hover,.upload-area.drag{border-color:#89b4fa;background:#1a1a2e}
.upload-area input{display:none}
.upload-area-text{color:#585b70;font-size:12px;margin-top:6px}
.upload-area-name{color:#89b4fa;font-size:13px;font-weight:700;margin-top:4px;word-break:break-all}
.btn{border:none;border-radius:9px;font-family:'Courier New',monospace;font-weight:700;letter-spacing:.4px;cursor:pointer;transition:all .18s;padding:12px 24px;font-size:13px}
.btn-primary{background:linear-gradient(135deg,#a6e3a1,#94e2d5);color:#1e1e2e;box-shadow:0 2px 12px rgba(166,227,161,.25)}
.btn-primary:hover{opacity:.88;transform:translateY(-1px);box-shadow:0 5px 20px rgba(166,227,161,.35)}
.btn-primary:disabled{opacity:.4;cursor:not-allowed;transform:none}
.btn-secondary{background:#1e1e2e;color:#89b4fa;border:1px solid #313244}
.btn-secondary:hover{background:#313244;border-color:#89b4fa}
.status-box{flex:1;min-width:220px;background:#181825;border:1px solid #313244;border-radius:9px;padding:12px 16px;font-size:12px;color:#cdd6f4;min-height:54px;white-space:pre-wrap}
.stats-bar{display:flex;align-items:center;gap:20px;padding:10px 0 12px;flex-wrap:wrap;border-bottom:1px solid #1e1e2e;margin-bottom:14px}
.stats-dot{width:9px;height:9px;border-radius:50%;display:inline-block}
.stats-label{font-size:12px;color:#cdd6f4;font-weight:600}
.stats-val{color:#89dceb}
.stats-plates{color:#a6e3a1;font-weight:700;font-size:14px}
.progress-bar{flex:1;min-width:140px;height:4px;background:#313244;border-radius:2px;overflow:hidden}
.progress-fill{height:100%;background:linear-gradient(90deg,#a6e3a1,#89dceb);border-radius:2px;transition:width .5s ease}
.cards-grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(320px,1fr));gap:18px;padding:4px 0}
.anpr-card{background:linear-gradient(160deg,#1e1e2e 0%,#181825 100%);border-radius:14px;border:1px solid #313244;overflow:hidden;box-shadow:0 6px 24px rgba(0,0,0,.55);transition:transform .22s,border-color .22s,box-shadow .22s}
.anpr-card:hover{transform:translateY(-5px);border-color:#a6e3a1;box-shadow:0 14px 36px rgba(0,0,0,.65)}
.anpr-card.unrec:hover{border-color:#f38ba8}
.card-header{padding:12px 16px;display:flex;justify-content:space-between;align-items:center;border-bottom:2px solid #a6e3a1;background:rgba(10,10,20,.5)}
.card-header.unrec{border-bottom-color:#f38ba8}
.plate-num{font-size:18px;font-weight:800;color:#a6e3a1;letter-spacing:2.5px;text-shadow:0 0 14px rgba(166,227,161,.3)}
.plate-num.unrec{color:#f38ba8;text-shadow:0 0 14px rgba(243,139,168,.3)}
.conf-pill{background:rgba(49,50,68,.9);color:#fab387;font-size:11px;padding:4px 11px;border-radius:20px;border:1px solid rgba(250,179,135,.25);letter-spacing:.4px}
.tag-new{background:rgba(166,227,161,.15);color:#a6e3a1;font-size:10px;padding:2px 8px;border-radius:10px;border:1px solid rgba(166,227,161,.3);font-weight:700;letter-spacing:.5px}
.tag-upgraded{background:rgba(250,179,135,.15);color:#fab387;font-size:10px;padding:2px 8px;border-radius:10px;border:1px solid rgba(250,179,135,.3);font-weight:700;letter-spacing:.5px}
.tag-fast{background:rgba(137,220,235,.15);color:#89dceb;font-size:10px;padding:2px 8px;border-radius:10px;border:1px solid rgba(137,220,235,.3);font-weight:700;letter-spacing:.5px}
.frame-wrap{position:relative;overflow:hidden;cursor:zoom-in;background:#11111b}
.frame-wrap img{width:100%;display:block;object-fit:cover;max-height:200px;transition:transform .3s,opacity .2s}
.frame-wrap:hover img{transform:scale(1.03);opacity:.88}
.zoom-hint{position:absolute;inset:0;background:linear-gradient(to top,rgba(0,0,0,.6) 0%,transparent 45%);display:flex;align-items:flex-end;justify-content:center;padding-bottom:10px;opacity:0;transition:opacity .2s;pointer-events:none}
.frame-wrap:hover .zoom-hint{opacity:1}
.zoom-hint span{color:#cdd6f4;font-size:11px;background:rgba(0,0,0,.45);padding:3px 10px;border-radius:4px;border:1px solid rgba(255,255,255,.1)}
.card-footer{display:flex;align-items:center;gap:12px;padding:11px 14px;background:rgba(15,15,25,.65);border-top:1px solid rgba(49,50,68,.7)}
.crop-thumb{flex-shrink:0;border-radius:7px;overflow:hidden;border:1px solid #313244;cursor:zoom-in;transition:border-color .2s;height:56px}
.crop-thumb:hover{border-color:#cdd6f4}
.crop-thumb img{height:56px;display:block;object-fit:cover}
.meta{display:flex;flex-direction:column;gap:5px;min-width:0}
.meta-row{display:flex;gap:7px;align-items:baseline}
.meta-key{color:#45475a;font-size:9px;text-transform:uppercase;letter-spacing:.7px;width:28px;flex-shrink:0}
.meta-val{font-size:12px}
.ts-val{color:#89dceb}
.id-val{color:#cba6f7}
.card-actions{display:flex;gap:8px;padding:10px 14px;border-top:1px solid rgba(49,50,68,.5);background:rgba(10,10,20,.4)}
.action-btn{flex:1;padding:7px 0;border-radius:7px;border:none;font-family:'Courier New',monospace;font-size:12px;font-weight:700;cursor:pointer;transition:all .18s;letter-spacing:.3px}
.like-btn{background:rgba(166,227,161,.12);color:#a6e3a1;border:1px solid rgba(166,227,161,.25)}
.like-btn:hover:not(:disabled){background:rgba(166,227,161,.22);border-color:#a6e3a1}
.like-btn:disabled{opacity:.45;cursor:not-allowed}
.dislike-btn{background:rgba(243,139,168,.12);color:#f38ba8;border:1px solid rgba(243,139,168,.25)}
.dislike-btn:hover:not(:disabled){background:rgba(243,139,168,.22);border-color:#f38ba8}
.dislike-btn:disabled{opacity:.45;cursor:not-allowed}
.anpr-card.feedback-done{border-color:rgba(166,227,161,.4)!important}
.reviewed-badge{background:rgba(166,227,161,.15);color:#a6e3a1;font-size:9px;padding:2px 8px;border-radius:10px;border:1px solid rgba(166,227,161,.45);font-weight:700;letter-spacing:.4px;white-space:nowrap;flex-shrink:0}
.reviewed-badge.corrected{background:rgba(250,179,135,.15);color:#fab387;border-color:rgba(250,179,135,.45)}
.feedback-done-bar{display:flex;align-items:center;justify-content:center;gap:8px;padding:10px 14px;border-top:1px solid rgba(49,50,68,.5);background:rgba(10,10,20,.4);font-size:12px;font-weight:700;letter-spacing:.35px}
.empty-state{display:flex;flex-direction:column;align-items:center;justify-content:center;padding:64px 20px;color:#45475a;font-size:13px;gap:14px;letter-spacing:.3px}
.empty-icon{font-size:36px;opacity:.2}
.img-analysis-row{display:flex;gap:20px;flex-wrap:wrap}
.img-col{flex:1;min-width:280px}
.img-drop{border:1.5px dashed #313244;border-radius:12px;background:#181825;padding:0;overflow:hidden;cursor:pointer;transition:border-color .2s}
.img-drop:hover{border-color:#89b4fa}
.img-drop img{width:100%;max-height:400px;object-fit:contain;display:block;background:#11111b}
.img-placeholder{padding:48px 20px;text-align:center;color:#45475a;font-size:12px}
.img-drop input{display:none}
.divider{height:1px;background:#1e1e2e;margin:16px 0}
.download-bar{display:flex;align-items:center;gap:14px;padding:12px 0;margin-bottom:8px}
#toast{position:fixed;bottom:28px;right:28px;z-index:999998;background:#1e1e2e;border-radius:10px;padding:12px 20px;font-size:13px;box-shadow:0 8px 32px rgba(0,0,0,.7);opacity:0;transition:opacity .3s;pointer-events:none}
#toast.show{opacity:1}
</style>
</head>
<body>

<div class="header">
  <div class="header-logo">
    <div class="logo-icon">A</div>
    <div>
      <div class="logo-title">ANPR Final Monitor</div>
      <div class="logo-sub">AUTOMATIC NUMBER PLATE RECOGNITION + RL FEEDBACK</div>
    </div>
  </div>
  <div class="header-meta">
    <div>Detection &nbsp;·&nbsp; <span>morsetechlab/yolov11-license-plate-detection</span></div>
    <div>OCR &nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;·&nbsp; <span style="color:#cba6f7">PaddleOCR (custom)</span></div>
    <div>Feedback &nbsp;·&nbsp; <span style="color:#f38ba8">MongoDB + Azure Blob</span></div>
  </div>
</div>

<div class="tab-bar">
  <button class="tab-btn active" onclick="switchTab('video',this)">Video Processing</button>
  <button class="tab-btn" onclick="switchTab('image',this)">Image Analysis</button>
</div>

<!-- ── Video tab ── -->
<div id="tab-video" class="tab-panel active">

  <div class="controls-row">
    <label class="upload-area" id="upload-label">
      <input type="file" id="video-file" accept=".mp4,.avi,.flv,.mkv,.mov" onchange="onFileChosen(this)">
      <div style="font-size:28px;opacity:.4">&#127916;</div>
      <div class="upload-area-text">Drag & drop or click to upload a video</div>
      <div class="upload-area-name" id="chosen-name"></div>
    </label>
    <div style="display:flex;flex-direction:column;gap:10px;min-width:200px">
      <button class="btn btn-primary" id="start-btn" onclick="startProcessing()">Start Processing</button>
      <div class="status-box" id="status-box">Ready — upload a video and click Start</div>
    </div>
  </div>

  <div id="upload-progress-wrap" style="display:none;margin:0 0 12px">
    <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:6px">
      <span style="font-size:11px;color:#89b4fa;letter-spacing:.4px">UPLOADING VIDEO</span>
      <span style="font-size:11px;color:#89b4fa;font-weight:700"><span id="upload-pct">0</span>%</span>
    </div>
    <div class="progress-bar" style="height:6px">
      <div class="progress-fill" id="upload-progress-fill" style="width:0%;background:linear-gradient(90deg,#89b4fa,#cba6f7);transition:width .15s linear"></div>
    </div>
  </div>

  <div class="stats-bar">
    <span class="stats-dot" id="stats-dot" style="background:#45475a"></span>
    <span class="stats-label" id="stats-status">Idle</span>
    <span style="font-size:12px;color:#6c7086">Frame <span class="stats-val" id="stats-frame">0/0</span> (<span id="stats-pct">0</span>%)</span>
    <span style="font-size:12px;color:#6c7086">Unique Plates <span class="stats-plates" id="stats-plates">0</span></span>
    <div class="progress-bar"><div class="progress-fill" id="progress-fill" style="width:0%"></div></div>
  </div>

  <div class="download-bar" id="download-bar" style="display:none">
    <a class="btn btn-secondary" href="/api/output-video" download>&#11015; Download Annotated Video</a>
  </div>

  <div class="divider"></div>

  <div class="inner-tab-bar">
    <button class="inner-tab-btn active" onclick="switchInnerTab('rec',this)">Recognized Plates</button>
    <button class="inner-tab-btn" onclick="switchInnerTab('unrec',this)">Unrecognized Plates</button>
  </div>
  <div id="inner-rec" class="inner-panel active">
    <div class="empty-state"><div class="empty-icon">LP</div>No recognized plates yet...</div>
  </div>
  <div id="inner-unrec" class="inner-panel">
    <div class="empty-state"><div class="empty-icon">?</div>No unrecognized plates yet...</div>
  </div>

</div>

<!-- ── Image tab ── -->
<div id="tab-image" class="tab-panel">
  <p style="font-size:12px;color:#45475a;margin-bottom:16px">Upload an image &rarr; run detection + OCR &rarr; see detected plates below.</p>
  <div class="img-analysis-row">
    <div class="img-col">
      <label class="img-drop" id="img-drop-label">
        <input type="file" id="img-file" accept="image/*" onchange="onImgChosen(this)">
        <div class="img-placeholder" id="img-placeholder">
          <div style="font-size:32px;opacity:.3">&#128247;</div>
          <div style="margin-top:8px">Click or drag an image here</div>
        </div>
        <img id="img-preview" src="" alt="" style="display:none">
      </label>
      <button class="btn btn-primary" style="margin-top:12px;width:100%" onclick="analyzeImage()" id="analyze-btn">Analyze Plates</button>
      <button class="btn btn-secondary" style="margin-top:8px;width:100%;display:none" id="clear-img-btn" onclick="clearImage()">&#10005; Clear Image</button>
    </div>
    <div class="img-col">
      <div style="background:#11111b;border:1px solid #1e1e2e;border-radius:12px;overflow:hidden;min-height:200px;display:flex;align-items:center;justify-content:center">
        <img id="annotated-out" src="" alt="" style="max-width:100%;max-height:500px;display:none;object-fit:contain">
        <div id="annotated-placeholder" style="color:#45475a;font-size:12px;padding:32px">Detection result will appear here</div>
      </div>
    </div>
  </div>
  <div class="divider"></div>
  <div id="img-results">
    <div class="empty-state"><div class="empty-icon">IMG</div>Upload an image and click Analyze</div>
  </div>
</div>

<div id="toast"></div>

<script>
function showToast(msg, color) {
  var t = document.getElementById('toast');
  t.textContent = msg;
  t.style.color = color || '#a6e3a1';
  t.style.border = '1px solid ' + (color || '#a6e3a1');
  t.classList.add('show');
  clearTimeout(t._timer);
  t._timer = setTimeout(function(){ t.classList.remove('show'); }, 3000);
}

function escAttr(s) {
  return (s || '').replace(/&/g,'&amp;').replace(/"/g,'&quot;').replace(/</g,'&lt;').replace(/>/g,'&gt;');
}

function openLightbox(el) {
  var src = el.getAttribute('data-full') || '';
  if (!src) return;
  var o = document.createElement('div');
  o.style.cssText = 'position:fixed;top:0;left:0;width:100vw;height:100vh;background:rgba(0,0,0,.93);z-index:99999;display:flex;align-items:center;justify-content:center;cursor:zoom-out';
  var im = document.createElement('img');
  im.src = src;
  im.style.cssText = 'max-width:92vw;max-height:92vh;border-radius:10px;box-shadow:0 0 80px rgba(0,0,0,.95);cursor:default';
  im.onclick = function(e){ e.stopPropagation(); };
  var cl = document.createElement('div');
  cl.innerHTML = '&times;';
  cl.style.cssText = 'position:fixed;top:18px;right:24px;width:46px;height:46px;border-radius:50%;background:rgba(49,50,68,.9);border:1px solid rgba(205,214,244,.2);color:#cdd6f4;font-size:30px;display:flex;align-items:center;justify-content:center;cursor:pointer;z-index:100000;user-select:none';
  cl.onclick = function(e){ e.stopPropagation(); o.remove(); };
  o.onclick = function(){ o.remove(); };
  o.appendChild(cl); o.appendChild(im);
  document.body.appendChild(o);
  document.addEventListener('keydown', function ek(e){ if(e.key==='Escape'){ o.remove(); document.removeEventListener('keydown',ek); } });
}

function switchTab(name, btn) {
  document.querySelectorAll('.tab-btn').forEach(function(b){ b.classList.remove('active'); });
  document.querySelectorAll('.tab-panel').forEach(function(p){ p.classList.remove('active'); });
  btn.classList.add('active');
  document.getElementById('tab-' + name).classList.add('active');
}

function switchInnerTab(name, btn) {
  document.querySelectorAll('.inner-tab-btn').forEach(function(b){ b.classList.remove('active'); });
  document.querySelectorAll('.inner-panel').forEach(function(p){ p.classList.remove('active'); });
  btn.classList.add('active');
  document.getElementById('inner-' + name).classList.add('active');
}

var uploadLabel = document.getElementById('upload-label');
uploadLabel.addEventListener('dragover', function(e){ e.preventDefault(); uploadLabel.classList.add('drag'); });
uploadLabel.addEventListener('dragleave', function(){ uploadLabel.classList.remove('drag'); });
uploadLabel.addEventListener('drop', function(e){
  e.preventDefault(); uploadLabel.classList.remove('drag');
  var f = e.dataTransfer.files[0];
  if (f) { document.getElementById('video-file').files = e.dataTransfer.files; onFileChosen({files:[f]}); }
});

function onFileChosen(inp) {
  var f = inp.files[0];
  document.getElementById('chosen-name').textContent = f ? f.name : '';
}

function startProcessing() {
  var fileInp = document.getElementById('video-file');
  if (!fileInp.files.length) { showToast('Please select a video file first.', '#f38ba8'); return; }
  var btn          = document.getElementById('start-btn');
  var statusBox    = document.getElementById('status-box');
  var progressWrap = document.getElementById('upload-progress-wrap');
  var progressFill = document.getElementById('upload-progress-fill');
  var pctEl        = document.getElementById('upload-pct');

  btn.disabled = true;
  statusBox.textContent = 'Uploading...';
  progressFill.style.width = '0%';
  pctEl.textContent = '0';
  progressWrap.style.display = 'block';

  var fd = new FormData();
  fd.append('file', fileInp.files[0]);

  var xhr = new XMLHttpRequest();

  xhr.upload.onprogress = function(e) {
    if (e.lengthComputable) {
      var pct = Math.round(e.loaded / e.total * 100);
      progressFill.style.width = pct + '%';
      pctEl.textContent = pct;
      statusBox.textContent = 'Uploading... ' + pct + '%';
    }
  };

  xhr.onload = function() {
    progressWrap.style.display = 'none';
    try {
      var data = JSON.parse(xhr.responseText);
      if (xhr.status >= 200 && xhr.status < 300) {
        statusBox.textContent = data.message;
        showToast(data.message, '#a6e3a1');
      } else {
        statusBox.textContent = 'Error: ' + (data.detail || xhr.statusText);
        showToast(data.detail || 'Upload error', '#f38ba8');
        btn.disabled = false;
      }
    } catch(e) {
      statusBox.textContent = 'Upload failed';
      btn.disabled = false;
    }
  };

  xhr.onerror = function() {
    progressWrap.style.display = 'none';
    statusBox.textContent = 'Upload failed: network error';
    showToast('Network error', '#f38ba8');
    btn.disabled = false;
  };

  xhr.open('POST', '/api/upload-video');
  xhr.send(fd);
}

var _lastRecCount = -1, _lastUnrecCount = -1;
var _feedbackDone = {};      // local optimistic state for instant UI update
var _serverFeedback = {};    // server-persisted state — visible to all tabs/refreshes
var _serverFeedbackSig = '';

setInterval(async function() {
  try {
    var r0 = await fetch('/api/feedback-state');
    var fbState = await r0.json();
    var sig = JSON.stringify(fbState);
    if (sig !== _serverFeedbackSig) {
      _serverFeedbackSig = sig;
      _serverFeedback = fbState;
      _lastRecCount   = -1;
      _lastUnrecCount = -1;
    }
  } catch(e) {}

  try {
    var r = await fetch('/api/stats');
    var s = await r.json();
    var done = s.done;
    var pct  = s.total_frames > 0 ? (100 * s.frame_count / s.total_frames) : 0;
    document.getElementById('stats-dot').style.background    = done ? '#a6e3a1' : (s.processing ? '#fab387' : '#45475a');
    document.getElementById('stats-status').textContent      = done ? 'Completed' : (s.processing ? 'Processing' : 'Idle');
    document.getElementById('stats-frame').textContent       = s.frame_count + '/' + s.total_frames;
    document.getElementById('stats-pct').textContent         = pct.toFixed(1);
    document.getElementById('stats-plates').textContent      = s.unique_plates;
    document.getElementById('progress-fill').style.width     = pct.toFixed(1) + '%';
    document.getElementById('download-bar').style.display    = (done && s.unique_plates > 0) ? 'flex' : 'none';
    if (done) document.getElementById('start-btn').disabled = false;
  } catch(e) {}

  try {
    var r2 = await fetch('/api/recognized');
    var items = await r2.json();
    if (items.length !== _lastRecCount) {
      _lastRecCount = items.length;
      renderRecCards('inner-rec', items);
    }
  } catch(e) {}

  try {
    var r3 = await fetch('/api/unrecognized');
    var uitems = await r3.json();
    if (uitems.length !== _lastUnrecCount) {
      _lastUnrecCount = uitems.length;
      renderUnrecCards('inner-unrec', uitems);
    }
  } catch(e) {}
}, 1000);

function tagClass(tag) {
  if (tag === '[UPGRADED]') return 'tag-upgraded';
  if (tag === '[FAST]')     return 'tag-fast';
  return 'tag-new';
}

function renderRecCards(containerId, items) {
  var el = document.getElementById(containerId);
  if (!items.length) {
    el.innerHTML = '<div class="empty-state"><div class="empty-icon">LP</div>No recognized plates yet...</div>';
    return;
  }
  var html = '<div class="cards-grid">';
  items.forEach(function(item) {
    var frameSrc     = item.frame_b64     ? 'data:image/jpeg;base64,' + item.frame_b64     : '';
    var frameFullSrc = item.frame_full_b64 ? 'data:image/jpeg;base64,' + item.frame_full_b64 : '';
    var cropSrc      = item.crop_b64      ? 'data:image/jpeg;base64,' + item.crop_b64      : '';
    var tag          = item.tag || '[NEW]';
    var tagCls       = tagClass(tag);

    var fbKey  = item.plate || '';
    var fbDone = _feedbackDone[fbKey] || _serverFeedback[fbKey];

    var reviewedBadge = fbDone
      ? '<span class="reviewed-badge' + (fbDone.type === 'corrected' ? ' corrected' : '') + '">' +
        (fbDone.type === 'liked' ? '&#10003; LIKED' : '&#10003; FIXED&nbsp;&rarr;&nbsp;' + escAttr(fbDone.label)) +
        '</span>'
      : '';

    var frameHtml = frameSrc
      ? '<div class="frame-wrap" data-full="' + escAttr(frameFullSrc) + '" onclick="openLightbox(this)">' +
        '<img src="' + frameSrc + '" alt="">' +
        '<div class="zoom-hint"><span>click to enlarge</span></div></div>'
      : '<div style="height:100px;background:#11111b;display:flex;align-items:center;justify-content:center;color:#45475a;font-size:12px">No frame</div>';

    var cropHtml = cropSrc
      ? '<div class="crop-thumb" data-full="' + escAttr(cropSrc) + '" onclick="openLightbox(this)"><img src="' + cropSrc + '" alt=""></div>'
      : '';

    var actionsHtml = fbDone
      ? '<div class="feedback-done-bar">' +
          (fbDone.type === 'liked'
            ? '<span style="color:#a6e3a1">&#10003; Feedback saved — plate confirmed</span>'
            : '<span style="color:#fab387">&#10003; Correction submitted &nbsp;&rarr;&nbsp; <b>' + escAttr(fbDone.label) + '</b></span>'
          ) +
        '</div>'
      : '<div class="card-actions">' +
          '<button class="action-btn like-btn" data-plate="' + escAttr(fbKey) + '" data-crop="' + escAttr(cropSrc) + '" onclick="handleLike(this)">&#128077; Like</button>' +
          '<button class="action-btn dislike-btn" data-plate="' + escAttr(fbKey) + '" data-crop="' + escAttr(cropSrc) + '" onclick="handleDislike(this)">&#128078; Dislike</button>' +
        '</div>';

    html += '<div class="anpr-card' + (fbDone ? ' feedback-done' : '') + '">' +
      '<div class="card-header">' +
        '<span class="plate-num">' + (item.plate || '—') + '</span>' +
        '<div style="display:flex;gap:6px;align-items:center;flex-wrap:wrap;justify-content:flex-end">' +
          reviewedBadge +
          '<span class="' + tagCls + '">' + tag + '</span>' +
          '<span class="conf-pill">conf&nbsp;' + (item.conf || '–') + '</span>' +
        '</div>' +
      '</div>' +
      frameHtml +
      '<div class="card-footer">' +
        cropHtml +
        '<div class="meta">' +
          '<div class="meta-row"><span class="meta-key">Time</span><span class="meta-val ts-val">' + (item.timestamp||'–') + '</span></div>' +
          '<div class="meta-row"><span class="meta-key">ID</span><span class="meta-val id-val">' + (item.track_id||'–') + '</span></div>' +
        '</div>' +
      '</div>' +
      actionsHtml +
    '</div>';
  });
  html += '</div>';
  el.innerHTML = html;
}

function renderUnrecCards(containerId, items) {
  var el = document.getElementById(containerId);
  if (!items.length) {
    el.innerHTML = '<div class="empty-state"><div class="empty-icon">?</div>No unrecognized plates yet...</div>';
    return;
  }
  var html = '<div class="cards-grid">';
  items.forEach(function(item) {
    var frameSrc     = item.frame_b64     ? 'data:image/jpeg;base64,' + item.frame_b64     : '';
    var frameFullSrc = item.frame_full_b64 ? 'data:image/jpeg;base64,' + item.frame_full_b64 : '';
    var cropSrc      = item.crop_b64      ? 'data:image/jpeg;base64,' + item.crop_b64      : '';

    var fbKey  = 'unrec_' + item.track_id;
    var fbDone = _feedbackDone[fbKey] || _serverFeedback[fbKey];

    var reviewedBadge = fbDone
      ? '<span class="reviewed-badge corrected">&#10003; FIXED&nbsp;&rarr;&nbsp;' + escAttr(fbDone.label) + '</span>'
      : '';

    var rawOcr = (item.ocr_text || '').replace(/\s*\[[\d.]+\]\s*$/, '').replace(/^~/, '').trim();
    var ocrHtml = (rawOcr && rawOcr.indexOf('ID:') !== 0)
      ? '<div style="padding:6px 14px 2px;font-size:11px;color:#6c7086">OCR: <span style="color:#fab387;font-size:13px;letter-spacing:1.5px;font-weight:700">' + escAttr(rawOcr) + '</span></div>'
      : '';

    var frameHtml = frameSrc
      ? '<div class="frame-wrap" data-full="' + escAttr(frameFullSrc) + '" onclick="openLightbox(this)">' +
        '<img src="' + frameSrc + '" alt="">' +
        '<div class="zoom-hint"><span>click to enlarge</span></div></div>'
      : '<div style="height:100px;background:#11111b;display:flex;align-items:center;justify-content:center;color:#45475a;font-size:12px">No frame</div>';

    var cropHtml = cropSrc
      ? '<div class="crop-thumb" data-full="' + escAttr(cropSrc) + '" onclick="openLightbox(this)"><img src="' + cropSrc + '" alt=""></div>'
      : '';

    var actionsHtml = fbDone
      ? '<div class="feedback-done-bar"><span style="color:#fab387">&#10003; Correction submitted &nbsp;&rarr;&nbsp; <b>' + escAttr(fbDone.label) + '</b></span></div>'
      : '<div class="card-actions">' +
          '<button class="action-btn dislike-btn" data-plate="' + escAttr(fbKey) + '" data-crop="' + escAttr(cropSrc) + '" onclick="handleDislike(this)">&#128078; Submit Correction</button>' +
        '</div>';

    html += '<div class="anpr-card unrec' + (fbDone ? ' feedback-done' : '') + '">' +
      '<div class="card-header unrec">' +
        '<span class="plate-num unrec">' + (rawOcr && rawOcr.indexOf('ID:') !== 0 ? escAttr(rawOcr) : '— Unrecognized') + '</span>' +
        '<div style="display:flex;gap:6px;align-items:center">' +
          reviewedBadge +
          '<span class="conf-pill">conf&nbsp;' + (item.conf || '–') + '</span>' +
        '</div>' +
      '</div>' +
      frameHtml +
      ocrHtml +
      '<div class="card-footer">' +
        cropHtml +
        '<div class="meta">' +
          '<div class="meta-row"><span class="meta-key">Time</span><span class="meta-val ts-val">' + (item.timestamp||'–') + '</span></div>' +
          '<div class="meta-row"><span class="meta-key">ID</span><span class="meta-val id-val">' + (item.track_id||'–') + '</span></div>' +
        '</div>' +
      '</div>' +
      actionsHtml +
    '</div>';
  });
  html += '</div>';
  el.innerHTML = html;
}

async function handleLike(btn) {
  var plateText = btn.getAttribute('data-plate') || '';
  var cropB64   = btn.getAttribute('data-crop')  || '';
  btn.disabled  = true;
  btn.textContent = '...';
  try {
    var res = await fetch('/api/like', {
      method: 'POST',
      headers: {'Content-Type':'application/json'},
      body: JSON.stringify({plate: plateText, crop_b64: cropB64})
    });
    var data = await res.json();
    if (res.ok) {
      btn.textContent = '✓ Saved';
      _feedbackDone[plateText] = {type: 'liked', label: plateText};
      _lastRecCount = -1;
      showToast(data.message, '#a6e3a1');
    } else {
      btn.textContent = '👍 Like';
      btn.disabled = false;
      showToast(data.detail || 'Error', '#f38ba8');
    }
  } catch(e) {
    btn.textContent = '👍 Like';
    btn.disabled = false;
    showToast('Network error', '#f38ba8');
  }
}

function handleDislike(btn) {
  var plateText = btn.getAttribute('data-plate') || '';
  var cropB64   = btn.getAttribute('data-crop')  || '';
  var old = document.getElementById('dislike-modal');
  if (old) old.remove();

  var overlay = document.createElement('div');
  overlay.id = 'dislike-modal';
  overlay.style.cssText = 'position:fixed;top:0;left:0;width:100vw;height:100vh;background:rgba(0,0,0,.88);z-index:999999;display:flex;align-items:center;justify-content:center';

  var safe = plateText.replace(/[<>"]/g, '');
  overlay.innerHTML =
    '<div style="background:#1e1e2e;border-radius:16px;padding:28px;width:440px;max-width:90vw;border:1px solid #f38ba8;box-shadow:0 20px 60px rgba(0,0,0,.85)">' +
    '<div style="font-size:15px;font-weight:800;color:#f38ba8;margin-bottom:14px">Correct Plate Number</div>' +
    '<div style="font-size:11px;color:#6c7086;margin-bottom:12px">Detected: <span style="color:#fab387;font-size:14px;letter-spacing:2px">' + safe + '</span></div>' +
    (cropB64 ? '<img src="' + cropB64 + '" style="width:100%;max-height:90px;object-fit:contain;background:#11111b;border-radius:8px;margin-bottom:14px;border:1px solid #313244">' : '') +
    '<input id="dislike-input" type="text" placeholder="e.g. GJ05AB1234" ' +
    'style="width:100%;background:#181825;border:1px solid #313244;color:#cdd6f4;padding:12px;border-radius:8px;font-size:16px;letter-spacing:3px;text-transform:uppercase;box-sizing:border-box;outline:none;margin-bottom:16px">' +
    '<div style="display:flex;gap:12px">' +
    '<button id="dislike-submit" style="flex:1;background:linear-gradient(135deg,#f38ba8,#fab387);color:#1e1e2e;border:none;padding:12px;border-radius:8px;font-weight:800;cursor:pointer;font-size:13px">Submit</button>' +
    '<button id="dislike-cancel" style="flex:1;background:#313244;color:#cdd6f4;border:none;padding:12px;border-radius:8px;cursor:pointer">Cancel</button>' +
    '</div></div>';

  document.body.appendChild(overlay);

  var inp = document.getElementById('dislike-input');
  if (safe && safe !== 'unrecognized') { inp.value = safe; }
  setTimeout(function(){ inp.focus(); inp.select(); }, 80);
  inp.addEventListener('keydown', function(e){ if(e.key==='Enter') document.getElementById('dislike-submit').click(); });

  document.getElementById('dislike-cancel').onclick = function(){ overlay.remove(); };
  overlay.onclick = function(e){ if(e.target===overlay) overlay.remove(); };

  document.getElementById('dislike-submit').onclick = async function() {
    var corrected = document.getElementById('dislike-input').value.trim().toUpperCase();
    if (!corrected) { inp.style.borderColor='#f38ba8'; return; }
    overlay.remove();
    btn.disabled = true;
    btn.textContent = '...';
    try {
      var res = await fetch('/api/dislike', {
        method: 'POST',
        headers: {'Content-Type':'application/json'},
        body: JSON.stringify({plate: plateText, corrected_plate: corrected, crop_b64: cropB64})
      });
      var data = await res.json();
      if (res.ok) {
        btn.textContent = '✓ Corrected';
        _feedbackDone[plateText] = {type: 'corrected', label: corrected};
        _lastRecCount    = -1;
        _lastUnrecCount  = -1;
        showToast(data.message, '#a6e3a1');
      } else {
        btn.textContent = '👎 Dislike';
        btn.disabled = false;
        showToast(data.detail || 'Error', '#f38ba8');
      }
    } catch(e) {
      btn.textContent = '👎 Dislike';
      btn.disabled = false;
      showToast('Network error', '#f38ba8');
    }
  };
}

var _imgB64 = '';
var _imgFeedbackDone = {};
var _lastImgPlates   = [];

function onImgChosen(inp) {
  var f = inp.files[0];
  if (!f) return;
  var reader = new FileReader();
  reader.onload = function(e) {
    _imgB64 = e.target.result;
    var prev = document.getElementById('img-preview');
    prev.src = _imgB64;
    prev.style.display = 'block';
    document.getElementById('img-placeholder').style.display = 'none';
    document.getElementById('clear-img-btn').style.display = 'block';
  };
  reader.readAsDataURL(f);
}

function clearImage() {
  _imgB64 = '';
  _imgFeedbackDone = {};
  _lastImgPlates = [];
  var prev = document.getElementById('img-preview');
  prev.src = ''; prev.style.display = 'none';
  document.getElementById('img-placeholder').style.display = '';
  document.getElementById('img-file').value = '';
  document.getElementById('clear-img-btn').style.display = 'none';
  var out = document.getElementById('annotated-out');
  out.src = ''; out.style.display = 'none';
  document.getElementById('annotated-placeholder').style.display = '';
  document.getElementById('img-results').innerHTML =
    '<div class="empty-state"><div class="empty-icon">IMG</div>Upload an image and click Analyze</div>';
}

var imgDrop = document.getElementById('img-drop-label');
imgDrop.addEventListener('dragover', function(e){ e.preventDefault(); imgDrop.style.borderColor='#89b4fa'; });
imgDrop.addEventListener('dragleave', function(){ imgDrop.style.borderColor=''; });
imgDrop.addEventListener('drop', function(e){
  e.preventDefault(); imgDrop.style.borderColor='';
  var f = e.dataTransfer.files[0];
  if (f) { document.getElementById('img-file').files = e.dataTransfer.files; onImgChosen({files:[f]}); }
});
document.getElementById('img-preview').addEventListener('click', function(e){ e.preventDefault(); });

async function analyzeImage() {
  if (!_imgB64) { showToast('Please select an image first.', '#f38ba8'); return; }
  var btn = document.getElementById('analyze-btn');
  btn.disabled = true;
  btn.textContent = 'Analyzing...';
  _imgFeedbackDone = {};
  _lastImgPlates   = [];
  try {
    var res = await fetch('/api/analyze-image', {
      method: 'POST',
      headers: {'Content-Type':'application/json'},
      body: JSON.stringify({image_b64: _imgB64})
    });
    var data = await res.json();
    if (res.ok) {
      var out = document.getElementById('annotated-out');
      out.src = 'data:image/jpeg;base64,' + data.annotated_b64;
      out.style.display = 'block';
      document.getElementById('annotated-placeholder').style.display = 'none';
      _lastImgPlates = data.plates;
      renderImageResults(data.plates);
    } else {
      showToast(data.detail || 'Analysis failed', '#f38ba8');
    }
  } catch(e) {
    showToast('Error: ' + e, '#f38ba8');
  }
  btn.disabled = false;
  btn.textContent = 'Analyze Plates';
}

function renderImageResults(plates) {
  var el = document.getElementById('img-results');
  if (!plates.length) {
    el.innerHTML = '<div class="empty-state"><div class="empty-icon">?</div>No plates detected in this image</div>';
    return;
  }
  var n = plates.length, nrec = plates.filter(function(p){ return p.recognized; }).length;
  var html = '<div style="font-size:12px;color:#6c7086;margin-bottom:12px">Found <b style="color:#cdd6f4">' + n + '</b> plate' + (n!==1?'s':'') +
    ' &nbsp;·&nbsp; <b style="color:#a6e3a1">' + nrec + '</b> recognized &nbsp;·&nbsp; <b style="color:#f38ba8">' + (n-nrec) + '</b> unreadable</div>';
  html += '<div class="cards-grid" style="grid-template-columns:repeat(auto-fill,minmax(260px,1fr))">';
  plates.forEach(function(p, i) {
    var isRec   = p.recognized;
    var label   = isRec ? (p.plate||'') : 'Unreadable';
    var color   = isRec ? '#a6e3a1' : '#f38ba8';
    var cropSrc = p.crop_b64      ? 'data:image/jpeg;base64,' + p.crop_b64      : '';
    var fullSrc = p.crop_full_b64 ? 'data:image/jpeg;base64,' + p.crop_full_b64 : '';
    var fbKey   = 'img_' + i;
    var fbDone  = _imgFeedbackDone[fbKey];
    var reviewedBadge = fbDone
      ? '<span class="reviewed-badge' + (fbDone.type==='corrected'?' corrected':'') + '">' +
        (fbDone.type==='liked' ? '&#10003; LIKED' : '&#10003; FIXED&nbsp;&rarr;&nbsp;' + escAttr(fbDone.label)) + '</span>'
      : '';

    var actionsHtml = fbDone
      ? '<div class="feedback-done-bar">' +
          (fbDone.type==='liked'
            ? '<span style="color:#a6e3a1">&#10003; Feedback saved — plate confirmed</span>'
            : '<span style="color:#fab387">&#10003; Correction submitted &nbsp;&rarr;&nbsp; <b>' + escAttr(fbDone.label) + '</b></span>'
          ) + '</div>'
      : '<div class="card-actions">' +
          (isRec
            ? '<button class="action-btn like-btn" data-plate="' + escAttr(p.plate||'') + '" data-crop="' + escAttr(cropSrc) + '" data-fbkey="' + fbKey + '" onclick="handleImgLike(this)">&#128077; Like</button>'
            : '') +
          '<button class="action-btn dislike-btn" data-plate="' + escAttr(p.plate||label) + '" data-crop="' + escAttr(cropSrc) + '" data-fbkey="' + fbKey + '" onclick="handleImgDislike(this)">&#128078; ' + (isRec ? 'Dislike' : 'Submit Correction') + '</button>' +
        '</div>';

    html += '<div class="anpr-card' + (isRec?'':' unrec') + (fbDone?' feedback-done':'') + '" style="min-width:260px">' +
      '<div class="card-header' + (isRec?'':' unrec') + '">' +
        '<span class="plate-num' + (isRec?'':' unrec') + '" style="color:' + color + ';font-size:16px;letter-spacing:2px">' + label + '</span>' +
        '<div style="display:flex;gap:6px;align-items:center">' +
          reviewedBadge +
          '<span class="conf-pill" style="color:' + color + '">conf&nbsp;' + p.conf + '</span>' +
        '</div>' +
      '</div>' +
      (!isRec && p.ocr_raw ? '<div style="padding:6px 12px 0;font-size:11px;color:#6c7086">OCR: <span style="color:#fab387;font-size:13px;letter-spacing:1.5px">' + p.ocr_raw + '</span></div>' : '') +
      (!isRec && !p.ocr_raw ? '<div style="padding:6px 12px 0;font-size:11px;color:#45475a">No text extracted</div>' : '') +
      (cropSrc ? '<div style="padding:10px 12px"><div class="frame-wrap" style="border-radius:8px" data-full="' + escAttr(fullSrc) + '" onclick="openLightbox(this)">' +
        '<img src="' + cropSrc + '" style="max-height:90px;object-fit:contain;background:#11111b;width:100%"></div></div>' : '') +
      actionsHtml +
    '</div>';
  });
  html += '</div>';
  el.innerHTML = html;
}

async function handleImgLike(btn) {
  var plateText = btn.getAttribute('data-plate') || '';
  var cropB64   = btn.getAttribute('data-crop')  || '';
  var fbKey     = btn.getAttribute('data-fbkey') || '';
  btn.disabled  = true; btn.textContent = '...';
  try {
    var res = await fetch('/api/like', {
      method: 'POST', headers: {'Content-Type':'application/json'},
      body: JSON.stringify({plate: plateText, crop_b64: cropB64})
    });
    var data = await res.json();
    if (res.ok) {
      _imgFeedbackDone[fbKey] = {type: 'liked', label: plateText};
      renderImageResults(_lastImgPlates);
      showToast(data.message, '#a6e3a1');
    } else {
      btn.textContent = '👍 Like'; btn.disabled = false;
      showToast(data.detail || 'Error', '#f38ba8');
    }
  } catch(e) {
    btn.textContent = '👍 Like'; btn.disabled = false;
    showToast('Network error', '#f38ba8');
  }
}

function handleImgDislike(btn) {
  var plateText = btn.getAttribute('data-plate') || '';
  var cropB64   = btn.getAttribute('data-crop')  || '';
  var fbKey     = btn.getAttribute('data-fbkey') || '';
  var old = document.getElementById('dislike-modal');
  if (old) old.remove();

  var overlay = document.createElement('div');
  overlay.id = 'dislike-modal';
  overlay.style.cssText = 'position:fixed;top:0;left:0;width:100vw;height:100vh;background:rgba(0,0,0,.88);z-index:999999;display:flex;align-items:center;justify-content:center';
  var safe = plateText.replace(/[<>"]/g, '');
  overlay.innerHTML =
    '<div style="background:#1e1e2e;border-radius:16px;padding:28px;width:440px;max-width:90vw;border:1px solid #f38ba8;box-shadow:0 20px 60px rgba(0,0,0,.85)">' +
    '<div style="font-size:15px;font-weight:800;color:#f38ba8;margin-bottom:14px">Correct Plate Number</div>' +
    '<div style="font-size:11px;color:#6c7086;margin-bottom:12px">Detected: <span style="color:#fab387;font-size:14px;letter-spacing:2px">' + safe + '</span></div>' +
    (cropB64 ? '<img src="' + cropB64 + '" style="width:100%;max-height:90px;object-fit:contain;background:#11111b;border-radius:8px;margin-bottom:14px;border:1px solid #313244">' : '') +
    '<input id="dislike-input" type="text" placeholder="e.g. GJ05AB1234" ' +
    'style="width:100%;background:#181825;border:1px solid #313244;color:#cdd6f4;padding:12px;border-radius:8px;font-size:16px;letter-spacing:3px;text-transform:uppercase;box-sizing:border-box;outline:none;margin-bottom:16px">' +
    '<div style="display:flex;gap:12px">' +
    '<button id="dislike-submit" style="flex:1;background:linear-gradient(135deg,#f38ba8,#fab387);color:#1e1e2e;border:none;padding:12px;border-radius:8px;font-weight:800;cursor:pointer;font-size:13px">Submit</button>' +
    '<button id="dislike-cancel" style="flex:1;background:#313244;color:#cdd6f4;border:none;padding:12px;border-radius:8px;cursor:pointer">Cancel</button>' +
    '</div></div>';
  document.body.appendChild(overlay);

  var inp = document.getElementById('dislike-input');
  if (safe && safe !== 'Unreadable') { inp.value = safe; }
  setTimeout(function(){ inp.focus(); inp.select(); }, 80);
  inp.addEventListener('keydown', function(e){ if(e.key==='Enter') document.getElementById('dislike-submit').click(); });
  document.getElementById('dislike-cancel').onclick = function(){ overlay.remove(); };
  overlay.onclick = function(e){ if(e.target===overlay) overlay.remove(); };

  document.getElementById('dislike-submit').onclick = async function() {
    var corrected = document.getElementById('dislike-input').value.trim().toUpperCase();
    if (!corrected) { inp.style.borderColor='#f38ba8'; return; }
    overlay.remove();
    btn.disabled = true; btn.textContent = '...';
    try {
      var res = await fetch('/api/dislike', {
        method: 'POST', headers: {'Content-Type':'application/json'},
        body: JSON.stringify({plate: plateText, corrected_plate: corrected, crop_b64: cropB64})
      });
      var data = await res.json();
      if (res.ok) {
        _imgFeedbackDone[fbKey] = {type: 'corrected', label: corrected};
        renderImageResults(_lastImgPlates);
        showToast(data.message, '#a6e3a1');
      } else {
        btn.textContent = '👎 Dislike'; btn.disabled = false;
        showToast(data.detail || 'Error', '#f38ba8');
      }
    } catch(e) {
      btn.textContent = '👎 Dislike'; btn.disabled = false;
      showToast('Network error', '#f38ba8');
    }
  };
}
</script>
</body>
</html>"""


# ── Entry Point ────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    log.info("Starting ANPR Final server on http://0.0.0.0:7862")
    log.info("MongoDB : %s", "connected" if _mongo_col  is not None else "NOT CONNECTED")
    log.info("Azure   : %s", "ready"     if _blob_service is not None else "NOT CONNECTED")
    uvicorn.run(app, host="0.0.0.0", port=7863, log_level="warning")
