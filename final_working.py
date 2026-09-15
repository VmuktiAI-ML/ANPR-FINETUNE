import re
import cv2
import os
import csv
import json
import time
import logging
import threading
import traceback
import base64
import subprocess
import importlib.util
import numpy as np
import ollama
import torch
from torchvision import transforms as _tvtransforms
from PIL import Image
from datetime import datetime
from dotenv import load_dotenv
from ultralytics import YOLO
from paddleocr import PaddleOCR
from collections import Counter
from huggingface_hub import hf_hub_download
from safetensors.torch import load_file as _load_safetensors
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
MONGO_URI                  = os.getenv("MONGO_URI", "")
MONGO_COLLECTION_NAME      = os.getenv("MONGO_COLLECTION_NAME", "anpr")
MONGO_ANPR_COLLECTION_NAME = os.getenv("MONGO_ANPR_COLLECTION_NAME", "anpr")

CAMERA_ID = os.getenv("CAMERA_ID", "AMBICAM VSPL-135388-MJHUN")

# glm-ocr:latest is fast (~0.2s) but its own confidence field is unreliable and
# it can outright hallucinate — measured ~2/8 exact matches standalone. So it's
# never used to decide anything; it only runs *after* PaddleOCR has already
# committed a plate (passed OCR_VOTE_FRAMES votes + MIN_CONFIRM_CONF), purely
# as a logged cross-check of whether a second, independent model agrees.
GLM_OCR_MODEL = os.getenv("GLM_OCR_MODEL", "glm-ocr:latest")

# A second, narrower advisory cross-check: an MNIST-trained digit CNN that only
# re-checks individual DIGIT characters PaddleOCR itself was least confident
# about (see _reading_order/monkeypatched per-char confidence below), never
# whole plates and never letters. Same "advisory, gated" role as glm-ocr —
# it only overrides a single digit when it disagrees AND is itself confident.
MNIST_DIGIT_MODEL_ID = os.getenv("MNIST_DIGIT_MODEL_ID", "kenil-patel-183/mnist-cnn-digit-classifier")
DIGIT_RECHECK_CONF    = 0.90  # per-character PaddleOCR confidence below which we bother re-checking
DIGIT_CNN_MIN_CONF    = 0.90  # CNN's own softmax confidence required before trusting its override

# ── Azure Blob Storage ─────────────────────────────────────────────────────────
AZURE_CONNECTION_STRING = os.getenv("AZURE_CONNECTION_STRING", "")
AZURE_CONTAINER_NAME    = os.getenv("AZURE_CONTAINER_NAME", "nvrdatashinobi")
AZURE_BLOB_PREFIX       = os.getenv("AZURE_BLOB_PREFIX", "live-record/frimages")
STATIC_IMAGE_URL        = f"https://{AZURE_CONTAINER_NAME}.blob.core.windows.net/{AZURE_CONTAINER_NAME}/{AZURE_BLOB_PREFIX}"

PLATE_CROP_LOCAL_DIR = os.getenv("PLATE_CROP_LOCAL_DIR", "plate_crop_feedback")

DISPLAY_LIVE      = False
LOOP_VIDEO        = False

# Schemes accepted by /api/start-stream and treated as a continuous live feed
# (routed through the FFmpeg reader + reconnect logic) rather than a seekable
# file. http/https covers HTTP-FLV (e.g. "https://host/hdl/DVR/Cam-07.flv")
# and similar DVR/NVR web-playback URLs, which never end and can't be seeked —
# the same as RTMP/RTSP — even though they don't use a dedicated URL scheme.
LIVE_STREAM_SCHEMES = ("rtmp://", "rtmps://", "rtsp://", "http://", "https://")

YOLO_CONF         = 0.2
YOLO_IOU          = 0.5
ASPECT_MIN        = 0.5   # was 1.2: allow square/portrait two-wheeler plates
ASPECT_MAX        = 7.0
MAX_BOX_AREA_FRAC = 0.15
# ── Tuned for road cameras with fast-moving vehicles ──────────────────────────
OCR_VOTE_FRAMES   = 3     # was 5: commit after 3 readings so fast vehicles aren't dropped
CONFIRM_LOCK_CONF = 0.82  # stop re-running OCR once this confidence is reached
MIN_CONFIRM_CONF  = 0.55  # minimum average OCR confidence required before a reading
                          # can be confirmed at all — previously any positive confidence
                          # qualified (it only had to beat the previous 0.0), so a
                          # low-confidence coincidental misread could lock in as easily
                          # as a real plate.
BLUR_THRESHOLD    = 15  # was 50: less strict — moving plates are naturally blurrier
SHARP_WINDOW      = 30    # frames of sharpness history kept per track
SHARP_TOP_K       = 5     # only OCR a frame if its crop is among the K sharpest seen
                          # so far for this track — cuts down on wasting OCR/votes on
                          # blurry frames when a vehicle stays in view long enough to
                          # have sharper frames to choose from instead.
STALE_FRAMES      = 45    # was 60: detect stale faster → stale-commit triggers sooner

os.makedirs(SAVE_DIR,             exist_ok=True)
os.makedirs(CROP_DIR,             exist_ok=True)
os.makedirs(PLATE_CROP_LOCAL_DIR, exist_ok=True)

# ── Shared State ───────────────────────────────────────────────────────────────
_lock  = threading.Lock()
_state = {
    'frame_rgb':      None,
    'recognized':     [],
    'unrecognized':   [],
    'seen_unrec':     set(),
    'frame_count':    0,
    'total_frames':   0,
    'done':           False,
    'output_path':    None,
    'unique_plates':  set(),
}

_feedback_state = {}   # plate_key → {type, label} — shared across all clients

# ── OCR variant cache ──────────────────────────────────────────────────────────
_DEAD_VARIANT_STREAK  = 5
_variant_fail_streak  = {}   # (track_id, variant_idx) → consecutive empty-result count
_dead_variants        = {}   # track_id → set of variant indices to skip for that track

def _mark_variant_result(track_id, idx, got_text):
    if track_id is None:
        return
    key = (track_id, idx)
    if got_text:
        _variant_fail_streak.pop(key, None)
        return
    streak = _variant_fail_streak.get(key, 0) + 1
    _variant_fail_streak[key] = streak
    if streak >= _DEAD_VARIANT_STREAK:
        _dead_variants.setdefault(track_id, set()).add(idx)

# ── MongoDB init ───────────────────────────────────────────────────────────────
log.info("Initialising MongoDB client...")
try:
    _mongo_client   = MongoClient(MONGO_URI, serverSelectionTimeoutMS=5000)
    _mongo_db       = _mongo_client['arcis']
    _mongo_col      = _mongo_db[MONGO_COLLECTION_NAME]
    _mongo_anpr_col = _mongo_db[MONGO_ANPR_COLLECTION_NAME]
    log.info("MongoDB ready. collection=%s  anpr_collection=%s", MONGO_COLLECTION_NAME, MONGO_ANPR_COLLECTION_NAME)
except Exception as _me:
    _mongo_client = _mongo_col = _mongo_anpr_col = None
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


# ── Mongo storage helpers ──────────────────────────────────────────────────────
def _frame_to_b64(frame_bgr, quality=85):
    _, buf = cv2.imencode('.jpg', frame_bgr, [cv2.IMWRITE_JPEG_QUALITY, quality])
    return base64.b64encode(buf).decode()


_GLM_OCR_SCHEMA = {
    "type": "object",
    "properties": {
        "plate_text": {"type": "string"},
        "confidence": {"type": "number"},
    },
    "required": ["plate_text", "confidence"],
}

_GLM_OCR_PROMPT = (
    "This image is a tightly cropped photo of a single vehicle license plate. "
    "Read the plate's alphanumeric characters exactly as printed, left to right, "
    "with no spaces, dashes, or extra text. If unreadable, return an empty string "
    "for plate_text. Also return a confidence between 0 and 1."
)

def verify_plate_with_glm_ocr(plate_crop_bgr, committed_text):
    """Cross-check an already-committed PaddleOCR reading with glm-ocr:latest —
    a second, independent model that fails in different ways. Never used to
    gate or override a commit (its own confidence field is unreliable and it
    can hallucinate), only to log whether a second model agrees.
    Returns (glm_reading, verified) — verified is True/False, or None if the
    glm-ocr call itself failed (not the same as "disagreed")."""
    try:
        _, buf = cv2.imencode('.jpg', plate_crop_bgr, [cv2.IMWRITE_JPEG_QUALITY, 95])
        response = ollama.chat(
            model=GLM_OCR_MODEL,
            messages=[{'role': 'user', 'content': _GLM_OCR_PROMPT, 'images': [base64.b64encode(buf).decode()]}],
            format=_GLM_OCR_SCHEMA,
        )
        data = json.loads(response['message']['content'])
        raw_text    = str(data.get('plate_text', '')).strip().upper()
        glm_reading = correct_plate_chars(raw_text) if raw_text else ''
        verified    = glm_reading == committed_text
        log.debug("glm-ocr verify: reading=%r committed=%r verified=%s", glm_reading, committed_text, verified)
        return glm_reading, verified
    except Exception as e:
        log.warning("verify_plate_with_glm_ocr FAILED: %s", e)
        return '', None


def _print_doc_preview(doc):
    """Print the Mongo doc we're about to insert, with the base64 frame_image
    field summarized (it's tens of KB of text — printing it in full would
    flood the terminal)."""
    preview = dict(doc)
    img_b64 = preview.get('frame_image')
    if img_b64:
        preview['frame_image'] = f"<base64 jpeg, {len(img_b64)} chars>"
    print(f"[MONGO anpr] inserting: {json.dumps(preview, indent=2, default=str)}")


def store_plate_detection_mongo(plate_text, ocr_raw_text, annotated_frame_bgr, track_id, conf, tag,
                                 glm_reading='', glm_verified=None, original_plate=None, digit_fixes=None):
    if _mongo_anpr_col is None:
        log.error("store_plate_detection_mongo: MongoDB not connected")
        return
    try:
        doc = {
            'event_type':     'plate_detected',
            'plate':          plate_text,
            'ocr_raw':        ocr_raw_text,
            'camera_id':      CAMERA_ID,
            'track_id':       track_id,
            'conf':           f"{conf:.2f}",
            'tag':            tag,
            'glm_ocr_reading':       glm_reading,   # secondary cross-check via glm-ocr:latest
            'glm_ocr_verified':      glm_verified,  # True/False, or None if the glm-ocr call itself failed
            'corrected_by_glm_ocr':  tag == '[GLM-FIXED]',
            'cnn_digit_fixes':       digit_fixes or [],  # per-digit corrections from the MNIST CNN recheck
            'corrected_by_digit_cnn': bool(digit_fixes),
            'original_plate':        original_plate,  # PaddleOCR's first committed text, if any correction overrode it
            'frame_image':    _frame_to_b64(annotated_frame_bgr),
            'timestamp':      datetime.now().isoformat(),
        }
        _print_doc_preview(doc)
        result = _mongo_anpr_col.insert_one(doc)
        log.info("store_plate_detection_mongo OK _id=%s plate=%s", result.inserted_id, plate_text)
    except Exception as e:
        log.error("store_plate_detection_mongo FAILED: %s", e)


def _levenshtein(a, b):
    if a == b:
        return 0
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i] + [0] * len(b)
        for j, cb in enumerate(b, 1):
            cur[j] = min(prev[j] + 1, cur[j-1] + 1, prev[j-1] + (ca != cb))
        prev = cur
    return prev[-1]


def classify_digit_cnn(digit_crop_bgr):
    """Classify a single-digit crop with the MNIST CNN. Returns
    (predicted_digit_str, confidence), or (None, 0.0) if the model isn't
    loaded or the crop is unusable."""
    if _mnist_cnn is None or digit_crop_bgr is None or digit_crop_bgr.size == 0:
        return None, 0.0
    try:
        rgb    = cv2.cvtColor(digit_crop_bgr, cv2.COLOR_BGR2RGB)
        x      = _mnist_transform(Image.fromarray(rgb)).unsqueeze(0)
        with torch.no_grad():
            out = _mnist_cnn(pixel_values=x)
        logits = out['logits'] if isinstance(out, dict) else out.logits
        probs  = torch.softmax(logits, dim=-1)[0]
        pred   = int(probs.argmax().item())
        return str(pred), float(probs[pred].item())
    except Exception as e:
        log.warning("classify_digit_cnn FAILED: %s", e)
        return None, 0.0


def fix_low_confidence_digits(plate_crop_bgr, plate_text, char_confs):
    """Advisory re-check of individual DIGIT characters PaddleOCR itself was
    least confident about, using the MNIST digit CNN — never letters, never
    used to gate acceptance, only applied when the CNN disagrees with
    PaddleOCR AND is itself confident AND the resulting plate still validates.
    Returns (text, changes) — changes is a list of {index, old, new, cnn_conf}
    dicts, empty if nothing was (or could be) re-checked."""
    changes = []
    if (_mnist_cnn is None or not char_confs or plate_crop_bgr is None
            or plate_crop_bgr.size == 0 or len(char_confs) != len(plate_text)):
        return plate_text, changes

    crop = deskew_plate(plate_crop_bgr)
    h, w = crop.shape[:2]
    # Column-slicing only makes sense for a single text line — a two-line
    # (two-wheeler) crop can't be divided this way. Same aspect cutoff
    # get_plate_variants() already uses to distinguish the two cases.
    if h == 0 or w / h < 1.5:
        return plate_text, changes

    working = list(plate_text)
    n       = len(working)
    col_w   = w / n
    for i, ch in enumerate(working):
        if not ch.isdigit() or char_confs[i] >= DIGIT_RECHECK_CONF:
            continue
        x1 = max(0, int(i * col_w) - 2)
        x2 = min(w, int((i + 1) * col_w) + 2)
        pred, cnn_conf = classify_digit_cnn(crop[:, x1:x2])
        if pred is None or pred == ch or cnn_conf < DIGIT_CNN_MIN_CONF:
            continue
        candidate = working.copy()
        candidate[i] = pred
        if not is_plate_accepted(''.join(candidate)):
            continue
        working[i] = pred
        changes.append({'index': i, 'old': ch, 'new': pred, 'cnn_conf': round(cnn_conf, 3)})
        log.info("MNIST-CNN digit fix: position %d %s -> %s (conf=%.2f) in %s",
                 i, ch, pred, cnn_conf, plate_text)
    return ''.join(working), changes


def _handle_new_plate_ai(annotated_frame_bgr, plate_crop_bgr, plate_text, ocr_raw_text, box, track_id, conf, tag,
                          char_confs=None):
    """Runs the MNIST-CNN low-confidence-digit recheck, the glm-ocr
    cross-check, and the Mongo insert on a background thread so the
    video-processing loop is never blocked waiting on Ollama/torch."""
    def _worker():
        working_plate, digit_fixes = fix_low_confidence_digits(plate_crop_bgr, plate_text, char_confs)
        if digit_fixes:
            _apply_cnn_digit_correction(track_id, plate_text, working_plate, digit_fixes)

        glm_reading, glm_verified = verify_plate_with_glm_ocr(plate_crop_bgr, working_plate)

        final_plate, final_tag = working_plate, ('[CNN-FIXED]' if digit_fixes else tag)
        # Auto-apply glm-ocr's reading, but only for a "close" disagreement
        # (at most 2 characters different) — a small typo-level difference is
        # plausibly glm-ocr catching a genuine PaddleOCR misread, but a bigger
        # gap is more likely glm-ocr reading a different/hallucinated plate
        # entirely, where PaddleOCR's already-voted reading is the safer bet.
        if glm_verified is False and glm_reading and glm_reading != working_plate and is_plate_accepted(glm_reading):
            edits = _levenshtein(glm_reading, working_plate)
            if edits <= 3:
                _apply_glm_correction(track_id, working_plate, glm_reading)
                final_plate, final_tag = glm_reading, '[GLM-FIXED]'
            else:
                log.info("glm-ocr disagreement too large (%d chars), keeping PaddleOCR: %s vs %s",
                          edits, working_plate, glm_reading)

        original_plate = plate_text if final_plate != plate_text else None
        store_plate_detection_mongo(final_plate, ocr_raw_text, annotated_frame_bgr, track_id, conf, final_tag,
                                     glm_reading, glm_verified, original_plate, digit_fixes)
    threading.Thread(target=_worker, daemon=True).start()


def _apply_glm_correction(track_id, old_plate, new_plate):
    """Rewrites the just-committed recognized-plate entry in place so the
    frontend picks up glm-ocr's corrected reading instead of PaddleOCR's."""
    with _lock:
        for entry in reversed(_state['recognized']):
            if entry.get('track_id') == track_id and entry.get('plate') == old_plate:
                entry['plate']              = new_plate
                entry['tag']                = '[GLM-FIXED]'
                entry['glm_corrected_from'] = old_plate
                break
        _state['unique_plates'].add(new_plate)
    log.info("glm-ocr CORRECTED plate: %s -> %s  track=%s", old_plate, new_plate, track_id)


def _apply_cnn_digit_correction(track_id, old_plate, new_plate, changes):
    """Rewrites the just-committed recognized-plate entry in place so the
    frontend picks up the MNIST-CNN's digit correction instead of PaddleOCR's."""
    with _lock:
        for entry in reversed(_state['recognized']):
            if entry.get('track_id') == track_id and entry.get('plate') == old_plate:
                entry['plate']              = new_plate
                entry['tag']                = '[CNN-FIXED]'
                entry['cnn_corrected_from'] = old_plate
                break
        _state['unique_plates'].add(new_plate)
    log.info("MNIST-CNN CORRECTED plate: %s -> %s  track=%s  changes=%s", old_plate, new_plate, track_id, changes)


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
        text_recognition_model_dir=OCR_REC_MODEL,
        text_detection_model_dir=OCR_DET_MODEL,
        use_doc_orientation_classify=False,
        use_doc_unwarping=False,
        use_textline_orientation=True,
        device='gpu',
        text_det_unclip_ratio=1.8,
        text_det_box_thresh=0.35,  # was 0.5 — SHARP_TOP_K now filters noisy frames upstream,
                                    # so 0.5 was rejecting faint edges of genuine clean plates
        text_rec_score_thresh=0.5,  # was 0.7 — that silently discarded readings between 0.5-0.7
                                     # before MIN_CONFIRM_CONF/voting ever saw them; let voting decide
        text_recognition_batch_size=1,
    )
    log.info("PaddleOCR loaded OK.")
except Exception as _ocr_err:
    log.critical("PaddleOCR load FAILED: %s", _ocr_err)
    log.debug(traceback.format_exc())
    raise

# Separate, lazily-loaded PaddleOCR instance using PaddleOCR's *default*
# (non-fine-tuned) models — used ONLY for generic text OCR (e.g. a camera's
# date/time overlay), never for plates. The plate-specialized `ocr` engine
# above (loaded with OCR_REC_MODEL/OCR_DET_MODEL) is left completely
# untouched by this — no plate-reading code path is affected. This exists
# because that fine-tuned engine reads general scene text poorly (it was
# fine-tuned specifically on license-plate character sequences): verified
# against real footage, it read a clearly-legible "28-08-2025 10:30:22"
# overlay as garbage ("8082O25"), while the default model reads the same
# crop correctly at ~99.9% confidence with no preprocessing.
_generic_ocr = None
_generic_ocr_lock = threading.Lock()

def _get_generic_ocr():
    global _generic_ocr
    if _generic_ocr is None:
        with _generic_ocr_lock:
            if _generic_ocr is None:
                log.info("Loading generic PaddleOCR (default models) for overlay text...")
                _generic_ocr = PaddleOCR(
                    use_doc_orientation_classify=False,
                    use_doc_unwarping=False,
                    use_textline_orientation=True,
                    device='gpu',
                )
                log.info("Generic PaddleOCR loaded OK.")
    return _generic_ocr


# ── Per-character OCR confidence (monkeypatch) ─────────────────────────────────
# PaddleOCR's own recognizer (paddlex.inference.models.text_recognition) computes
# a confidence value for EVERY decoded character internally, then collapses it to
# a single mean before returning — that's the "conf_list" below, computed the
# same way the original decode() does, from the same (text_index, text_prob)
# args it was called with. We can't get this through the public API, and editing
# the installed package's source directly would be wiped by any reinstall/upgrade,
# so we wrap the method here instead — self-contained in our own code, and if a
# future PaddleOCR version changes this internal method's shape, the try/except
# just means the digit-recheck feature stops firing rather than the app crashing.
_last_char_confs = {'value': None}   # list of per-char confidence lists, one per decoded line

try:
    import paddlex.inference.models.text_recognition.processors as _px_rec_proc
    _orig_rec_decode = _px_rec_proc.BaseRecLabelDecode.decode

    def _patched_rec_decode(self, text_index, text_prob=None, is_remove_duplicate=False, return_word_box=False):
        result = _orig_rec_decode(self, text_index, text_prob, is_remove_duplicate, return_word_box)
        try:
            ignored_tokens = self.get_ignored_tokens()
            per_line = []
            for batch_idx in range(len(text_index)):
                selection = np.ones(len(text_index[batch_idx]), dtype=bool)
                if is_remove_duplicate:
                    selection[1:] = text_index[batch_idx][1:] != text_index[batch_idx][:-1]
                for ignored_token in ignored_tokens:
                    selection &= text_index[batch_idx] != ignored_token
                conf_list = text_prob[batch_idx][selection] if text_prob is not None else np.array([])
                per_line.append(conf_list.tolist())
            _last_char_confs['value'] = per_line
        except Exception:
            _last_char_confs['value'] = None
        return result

    _px_rec_proc.BaseRecLabelDecode.decode = _patched_rec_decode
    log.info("Per-character OCR confidence monkeypatch installed.")
except Exception as _patch_err:
    log.warning("Per-character OCR confidence monkeypatch FAILED (digit-recheck disabled): %s", _patch_err)


# ── MNIST digit CNN (advisory low-confidence-digit recheck) ───────────────────
# Loaded directly from the raw model files rather than via .from_pretrained() —
# this repo's custom model class is incompatible with newer `transformers`
# internals, and its shipped image processor never actually applies the
# normalization its own model card documents (dead `do_normalize` flag). So we
# build the architecture from its modeling.py and load weights ourselves, then
# preprocess with the documented recipe. Non-fatal if anything here fails —
# this is an advisory extra, not a required component like YOLO/PaddleOCR.
_mnist_cnn = None
_mnist_transform = _tvtransforms.Compose([
    _tvtransforms.Grayscale(),
    _tvtransforms.Resize((28, 28)),
    _tvtransforms.ToTensor(),
    _tvtransforms.Normalize((0.1307,), (0.3081,)),
])
try:
    log.info("Loading MNIST digit CNN: %s", MNIST_DIGIT_MODEL_ID)
    _mnist_modeling_path = hf_hub_download(MNIST_DIGIT_MODEL_ID, "modeling.py")
    _mnist_spec = importlib.util.spec_from_file_location("_mnist_cnn_modeling", _mnist_modeling_path)
    _mnist_modeling = importlib.util.module_from_spec(_mnist_spec)
    _mnist_spec.loader.exec_module(_mnist_modeling)
    _mnist_weights_path = hf_hub_download(MNIST_DIGIT_MODEL_ID, "model.safetensors")
    _mnist_cnn = _mnist_modeling.MnistCNN(_mnist_modeling.MnistCNNConfig())
    _mnist_cnn.load_state_dict(_load_safetensors(_mnist_weights_path))
    _mnist_cnn.eval()
    log.info("MNIST digit CNN loaded OK.")
except Exception as _mnist_err:
    _mnist_cnn = None
    log.warning("MNIST digit CNN load FAILED (digit-recheck disabled): %s", _mnist_err)
    log.debug(traceback.format_exc())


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
    if not positions or len(positions) > 3:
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
    'MH','PB','GJ','RJ','DL','AN','AP','AR','AS','BR','CH','CG','DD',
    'GA','HR','HP','JK','JH','KA','KL','LA','LD','MP','MN','ML','MZ','NL',
    'OD','OR','PY','SK','TN','TS','TR','UP','UK','UA','WB','TG',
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


def is_plate_accepted(text):
    """Final gate before an OCR reading is trusted: must satisfy the existing
    state/format validator and be exactly 10 characters."""
    if not text or len(text) != 10 or not is_valid_plate(text):
        return False
    return True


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

def perspective_correct_plate(crop):
    """Warp a tilted/keystoned plate to a front-view rectangle using the
    min-area rect of its foreground pixels. Complements deskew_plate(), which
    can only rotate — a pole-mounted camera's off-axis view trapezoid-squishes
    the plate in a way rotation alone can't undo. Returns None (rather than
    the original crop) when the mask doesn't look like a real plate, so the
    caller can skip adding a bad variant instead of duplicating a fallback."""
    if crop is None or crop.size == 0 or crop.shape[0] < 12 or crop.shape[1] < 20:
        return None
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    _, mask = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    k = cv2.getStructuringElement(cv2.MORPH_RECT, (9, 3))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k)   # merge chars into one blob
    coords = cv2.findNonZero(mask)
    if coords is None or len(coords) < 40:
        return None

    rect = cv2.minAreaRect(coords)
    (rw, rh) = rect[1]
    if rw < 10 or rh < 5:
        return None
    # reject if the blob doesn't fill enough of the crop (mask grabbed noise)
    if (rw * rh) < 0.25 * crop.shape[0] * crop.shape[1]:
        return None

    box = cv2.boxPoints(rect).astype(np.float32)
    # order corners: TL, TR, BR, BL
    s = box.sum(axis=1)
    d = np.diff(box, axis=1).ravel()
    src = np.array([box[np.argmin(s)], box[np.argmin(d)],
                    box[np.argmax(s)], box[np.argmax(d)]], dtype=np.float32)

    out_w, out_h = int(max(rw, rh)), int(min(rw, rh))
    if out_w < 20 or out_h < 8:
        return None
    dst = np.array([[0, 0], [out_w-1, 0], [out_w-1, out_h-1], [0, out_h-1]], dtype=np.float32)
    M = cv2.getPerspectiveTransform(src, dst)
    return cv2.warpPerspective(crop, M, (out_w, out_h), flags=cv2.INTER_CUBIC)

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

def denoise_for_detection(frame):
    """Light denoise pass before YOLO even runs — cuts sensor-noise false
    detections without softening edges enough to hurt plate legibility.
    Only used for the detector's input; crops for OCR still come from the
    original frame.

    Tried grayscale + CLAHE + unsharp-mask here instead (per a suggestion) —
    measured on a real frame it collapsed this YOLO model's plate-detection
    confidence from 0.244 to under 0.06 (well below YOLO_CONF=0.2), since the
    model was trained on normal color images and grayscale/heavy-CLAHE input
    is well outside that distribution. Reverted; that kind of enhancement is
    fine for the isolated plate crop before OCR (get_plate_variants already
    does that) but hurts the full-frame detector."""
    return cv2.bilateralFilter(frame, d=5, sigmaColor=35, sigmaSpace=35)

HQ_SHARPNESS_THRESHOLD = 100  # raw-crop Laplacian variance (same scale as BLUR_THRESHOLD/is_blurry)
                               # above this: crop is already crisp — tune against real footage

def get_plate_variants(crop):
    crop   = deskew_plate(crop)
    warped = perspective_correct_plate(crop)  # None if the crop doesn't look like a clean plate blob

    # Already-crisp crop: skip every filter (Otsu/median/mean/gaussian/bilateral/
    # sharpen) entirely and hand PaddleOCR the raw crop as-is — none of that
    # processing is needed on a clean image, and it costs 5 extra OCR calls.
    # The perspective-corrected version is still worth trying alongside it —
    # a sharp crop can still be keystoned by an off-axis camera, which
    # deskew_plate's rotation-only fix can't touch.
    raw_gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    if cv2.Laplacian(raw_gray, cv2.CV_64F).var() >= HQ_SHARPNESS_THRESHOLD:
        return [crop, warped] if warped is not None else [crop]

    padded = cv2.copyMakeBorder(crop, 8, 8, 12, 12, cv2.BORDER_CONSTANT, value=(255, 255, 255))
    gray   = cv2.cvtColor(padded, cv2.COLOR_BGR2GRAY)
    gray   = _normalize_lighting(gray)
    gray   = cv2.fastNlMeansDenoising(gray, h=10)
    clahe  = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(4, 4))
    gray   = clahe.apply(gray)
    # Two-line plates (two-wheelers) have aspect < 1.5 and need a taller target
    # height — scaling by the combined two-line height leaves each line too small.
    # Reverted a higher target (200/280) — it helped a digit misread in one offline
    # test but regressed state-code letter legibility (R read as G) on live frames;
    # over-upscaling blurs letter strokes more than it recovers digit detail.
    aspect   = gray.shape[1] / max(gray.shape[0], 1)
    target_h = 100 if aspect >= 1.5 else 160
    # Float scale landing exactly on target_h instead of truncating to an
    # integer multiplier — PaddleOCR resizes everything to a 32px-tall line
    # internally regardless, so what matters is that the image it downscales
    # from is smooth and correctly proportioned; integer-jump scaling (e.g. a
    # 60px crop truncating to 1x, then floored back up to the 2x minimum —
    # landing on 120px instead of the intended 100px) introduces resampling
    # artifacts that survive that final downscale.
    cur_h  = max(gray.shape[0], 1)
    scale  = max(2.0, target_h / cur_h)
    new_w  = max(1, int(round(gray.shape[1] * scale)))
    new_h  = max(1, int(round(cur_h * scale)))
    gray   = cv2.resize(gray, (new_w, new_h), interpolation=cv2.INTER_LANCZOS4)

    # Candidate variants: Otsu threshold, three denoise/blur options, a bilateral
    # (edge-preserving) filter, and an unsharp-mask sharpen. ocr_best_result()
    # OCRs all of them and keeps whichever produces the best (accepted, highest-
    # confidence) reading — no single one is assumed to win ahead of time.
    _, otsu   = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    median    = cv2.medianBlur(gray, 3)
    mean      = cv2.blur(gray, (3, 3))
    gaussian  = cv2.GaussianBlur(gray, (3, 3), 0)
    bilateral = cv2.bilateralFilter(gray, 5, 50, 50)
    kern      = np.array([[0, -1, 0], [-1, 5, -1], [0, -1, 0]])
    sharp     = cv2.filter2D(gray, -1, kern)

    # More variants, this time built on top of the sharpened image: adaptive
    # (local) threshold and Sauvola pick up detail that global Otsu misses
    # under uneven lighting (headlight glare on one half of the plate, shadow
    # on the other); the closed/inverted Otsu variants recover characters
    # broken up by noise. Extra variants are cheap here — PaddleOCR runs each
    # in well under 100ms, so trying more costs nothing next to the accuracy
    # they can recover on a hard crop.
    _, sharp_otsu = cv2.threshold(sharp, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    adaptive      = cv2.adaptiveThreshold(sharp, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 11, 2)
    inverted      = cv2.bitwise_not(sharp_otsu)
    k_morph       = cv2.getStructuringElement(cv2.MORPH_RECT, (2, 2))
    otsu_closed   = cv2.morphologyEx(sharp_otsu, cv2.MORPH_CLOSE, k_morph)
    sauvola       = _sauvola_threshold(sharp)

    variants = [
        cv2.cvtColor(otsu,        cv2.COLOR_GRAY2BGR),
        cv2.cvtColor(median,      cv2.COLOR_GRAY2BGR),
        cv2.cvtColor(mean,        cv2.COLOR_GRAY2BGR),
        cv2.cvtColor(gaussian,    cv2.COLOR_GRAY2BGR),
        cv2.cvtColor(bilateral,   cv2.COLOR_GRAY2BGR),
        cv2.cvtColor(sharp,       cv2.COLOR_GRAY2BGR),
        cv2.cvtColor(sharp_otsu,  cv2.COLOR_GRAY2BGR),
        cv2.cvtColor(adaptive,    cv2.COLOR_GRAY2BGR),
        cv2.cvtColor(inverted,    cv2.COLOR_GRAY2BGR),
        cv2.cvtColor(otsu_closed, cv2.COLOR_GRAY2BGR),
        cv2.cvtColor(sauvola,     cv2.COLOR_GRAY2BGR),
    ]
    if warped is not None:
        variants.append(warped)
    return variants

def _reading_order(rec_polys):
    """Order detected text boxes top-to-bottom by row, then left-to-right
    within each row — sorting by top-Y alone breaks as soon as two boxes'
    y-ranges overlap (a single line fragmented into two boxes, e.g. "GJ05"
    and "AB1234" side by side) since their relative order is then arbitrary."""
    n = len(rec_polys)
    def _top_bottom_left(idx):
        ys = [pt[1] for pt in rec_polys[idx]]
        xs = [pt[0] for pt in rec_polys[idx]]
        return min(ys), max(ys), min(xs)

    boxes = sorted(range(n), key=lambda idx: (_top_bottom_left(idx)[0], _top_bottom_left(idx)[2]))
    rows, cur, cur_bottom = [], [], None
    for idx in boxes:
        top, bottom, _ = _top_bottom_left(idx)
        if cur_bottom is None or top < cur_bottom - (bottom - top) * 0.4:
            cur.append(idx)
            cur_bottom = max(cur_bottom or bottom, bottom)
        else:
            rows.append(cur)
            cur, cur_bottom = [idx], bottom
    if cur:
        rows.append(cur)
    return [idx for row in rows for idx in sorted(row, key=lambda k: _top_bottom_left(k)[2])]


def _strip_with_confs(text, confs):
    """strip() a raw OCR string while keeping its per-character confidence
    list (if any) aligned to the surviving characters."""
    stripped = text.strip()
    if confs is None or len(confs) != len(text):
        return stripped, None
    if not stripped:
        return stripped, []
    start = text.index(stripped)
    return stripped, confs[start:start + len(stripped)]


def ocr_best_result(crop, track_id=None):
    # get_plate_variants() produces several competing filters (sharpen, Otsu,
    # adaptive threshold, inverted, Otsu+morph-close, Sauvola) — the raw-confidence
    # winner isn't necessarily the correct reading, since a filter can garble/invent
    # characters while still reporting high OCR confidence. Same guard principle as
    # deblur: prefer a variant whose reading is an accepted, valid plate over one
    # that's merely more confident but wrong; only fall back to raw confidence when
    # no variant produced an accepted plate at all.
    best_text, best_conf, best_accepted = '', 0.0, False
    best_char_confs = None
    dead = _dead_variants.get(track_id, ()) if track_id is not None else ()
    for i, variant in enumerate(get_plate_variants(crop)):
        if i in dead:
            continue
        try:
            result = ocr.ocr(variant)
            if not result or not result[0]:
                log.debug("OCR variant %d: no result", i)
                _mark_variant_result(track_id, i, got_text=False)
                continue
            r0         = result[0]
            rec_texts  = r0.get('rec_texts')  or []
            rec_scores = r0.get('rec_scores') or []
            rec_polys  = r0.get('rec_polys')  or []
            if not rec_texts:
                log.debug("OCR variant %d: no text", i)
                _mark_variant_result(track_id, i, got_text=False)
                continue
            # Row-then-column order so two-line plates (two-wheelers) join
            # correctly, and a single line fragmented into multiple boxes
            # doesn't come out shuffled.
            order = range(len(rec_texts))
            if len(rec_polys) == len(rec_texts):
                order = _reading_order(rec_polys)
            raw_joined = ''.join(rec_texts[idx] for idx in order)
            # Per-character confidence (from the monkeypatch above) is only
            # trustworthy when the whole reading came from a single detected
            # box — PaddleOCR runs recognition at batch size 1, so each
            # additional box overwrites the captured per-char confidence from
            # the previous one, making a multi-box reconstruction unreliable.
            char_confs = None
            conf_lines = _last_char_confs['value']
            if (len(rec_texts) == 1 and conf_lines and len(conf_lines) == 1
                    and len(conf_lines[0]) == len(raw_joined)):
                char_confs = conf_lines[0]
            text, char_confs = _strip_with_confs(raw_joined, char_confs)
            text     = text.upper()
            scores   = [rec_scores[idx] for idx in order if idx < len(rec_scores)]
            avg_conf = sum(scores) / len(scores) if scores else 0.0
            log.debug("OCR variant %d: text=%r conf=%.3f", i, text, avg_conf)
            if not text:
                _mark_variant_result(track_id, i, got_text=False)
                continue
            _mark_variant_result(track_id, i, got_text=True)
            accepted = is_plate_accepted(correct_plate_chars(text))
            if accepted and not best_accepted:
                best_conf, best_text, best_accepted, best_char_confs = avg_conf, text, True, char_confs
            elif accepted == best_accepted and avg_conf > best_conf:
                best_conf, best_text, best_char_confs = avg_conf, text, char_confs
        except Exception as _e:
            log.warning("OCR variant %d exception: %s", i, _e)
            _mark_variant_result(track_id, i, got_text=False)
            continue
    return best_text, best_conf, best_char_confs


def ocr_with_deblur_guard(crop, angle_hint=None, track_id=None):
    """OCR a plate crop, only trusting deblur when it actually helps.

    Deblurring can sharpen a plate into a cleaner read, but it can just as
    easily invent/garble characters on a crop that was already borderline —
    so instead of always swapping in the deblurred version, we OCR both and
    keep whichever produced the better (accepted, higher-confidence) result.
    Returns (crop_used, raw_text, ocr_conf, char_confs) — char_confs is the
    per-character confidence list aligned to raw_text, or None when it
    wasn't available (e.g. the reading came from more than one detected box).
    """
    if not is_blurry(crop):
        raw_text, conf, char_confs = ocr_best_result(crop, track_id=track_id)
        return crop, raw_text, conf, char_confs

    orig_text, orig_conf, orig_char_confs = ocr_best_result(crop, track_id=track_id)
    orig_ok = is_plate_accepted(correct_plate_chars(orig_text)) if orig_text else False

    deblurred = deblur_plate(crop, angle_hint=angle_hint)
    deb_text, deb_conf, deb_char_confs = ocr_best_result(deblurred, track_id=track_id)
    deb_ok    = is_plate_accepted(correct_plate_chars(deb_text)) if deb_text else False

    if deb_ok and (not orig_ok or deb_conf >= orig_conf):
        return deblurred, deb_text, deb_conf, deb_char_confs
    if orig_ok:
        return crop, orig_text, orig_conf, orig_char_confs
    # Neither reading was accepted — fall back to whichever read something
    # at all, so downstream voting/logging still has the higher-confidence
    # (if unreliable) guess rather than nothing.
    if deb_conf > orig_conf:
        return deblurred, deb_text, deb_conf, deb_char_confs
    return crop, orig_text, orig_conf, orig_char_confs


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

    results   = model.predict(denoise_for_detection(img_bgr), conf=YOLO_CONF, iou=YOLO_IOU, verbose=False)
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
            # Pad beyond YOLO's box for OCR — a tight/clipped box can shave off
            # a leading/trailing character that no unclip ratio can recover.
            pad_x = int(bw * 0.06)
            pad_y = int(bh * 0.12)
            crop  = img_bgr[max(0, y1-pad_y):min(h, y2+pad_y), max(0, x1-pad_x):min(w, x2+pad_x)]
            if crop.size == 0:
                continue

            plate_text = None
            ocr_raw    = ''
            crop, raw_text, ocr_conf, _char_confs = ocr_with_deblur_guard(crop)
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
                'ocr_conf':   f"{ocr_conf:.2f}",
                'crop_rgb':   cv2.cvtColor(crop, cv2.COLOR_BGR2RGB),
                'recognized': plate_text is not None,
            })

    return cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB), plates


def _pick_char_confs_for_text(pool, text):
    """Among vote-pool entries whose raw text matches, return the per-char
    confidence list from whichever had the highest individual OCR confidence —
    i.e. the "best" reading of that exact text, consistent with how the pool
    itself was voted on."""
    candidates = [(conf, cc) for txt, conf, cc in pool if txt == text and cc is not None]
    if not candidates:
        return None
    return max(candidates, key=lambda c: c[0])[1]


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
    for txt, conf, _cc in pool:
        text_scores[txt] = text_scores.get(txt, 0.0) + conf
        text_counts[txt] = text_counts.get(txt, 0) + 1
    best_raw   = max(text_scores, key=text_scores.get)
    corrected  = correct_plate_chars(best_raw)
    avg_conf   = text_scores[best_raw] / text_counts[best_raw]
    char_confs = _pick_char_confs_for_text(pool, best_raw)
    if not is_plate_accepted(corrected):
        return
    if avg_conf < MIN_CONFIRM_CONF:
        return
    with _lock:
        if corrected in _state['unique_plates']:
            return
        _state['unique_plates'].add(corrected)
    last_data = last_frame_crop.get(tid)
    if not last_data:
        return
    snap, crop_saved, _saved_conf, saved_box = last_data
    save_snapshots(snap, crop_saved, corrected, tid)
    append_to_csv(corrected, tid, frame_count, track_conf.get(tid, 0.0))
    snap_jpg = cv2.imencode('.jpg', snap,       [cv2.IMWRITE_JPEG_QUALITY, 80])[1].tobytes()
    crop_jpg = cv2.imencode('.jpg', crop_saved, [cv2.IMWRITE_JPEG_QUALITY, 80])[1].tobytes()
    ts_now   = datetime.now().strftime('%Y-%m-%d %H:%M:%S')

    annotated_snap = snap.copy()
    bx1, by1, bx2, by2 = saved_box
    ov = annotated_snap.copy()
    cv2.rectangle(ov, (bx1, by1), (bx2, by2), (0, 255, 120), -1)
    cv2.addWeighted(ov, 0.15, annotated_snap, 0.85, 0, annotated_snap)
    # Corner length must scale with the box's own size — a fixed 40px length
    # (bigger than a small plate box's full height) makes opposite corners
    # overlap and merge into a solid blob instead of a visible bounding box.
    L = max(10, int(min(bx2 - bx1, by2 - by1) * 0.25))
    draw_hud_corners(annotated_snap, saved_box, (0, 255, 120), thickness=3, length=L)
    draw_label_badge(annotated_snap, bx1, by1, corrected, (0, 255, 120))
    _handle_new_plate_ai(annotated_snap, crop_saved, corrected, best_raw, saved_box, tid, avg_conf, '[FAST]',
                         char_confs=char_confs)
    with _lock:
        _state['recognized'].append({
            'plate':     corrected,
            'timestamp': ts_now,
            'conf':      f"{avg_conf:.2f}",
            'track_id':  tid,
            'tag':       '[FAST]',
            'frame_jpg': snap_jpg,
            'crop_jpg':  crop_jpg,
        })
        # Remove from unrecognized since it's now confirmed
        _state['unrecognized'] = [e for e in _state['unrecognized'] if e.get('track_id') != tid]
        _state['seen_unrec'].discard(tid)
    log.info("PLATE [FAST-COMMIT]: %s  conf=%.2f  track=%s  pool_size=%d",
             corrected, avg_conf, tid, len(pool))


# ── FFmpeg-backed RTMP/RTSP reader ──────────────────────────────────────────────
class _FFmpegStreamReader:
    """Reads raw BGR24 frames straight from an ffmpeg subprocess instead of
    OpenCV's own FFmpeg binding. OpenCV's VideoCapture negotiates its own decode
    path for RTMP/RTSP and can silently drop/rescale frames under load; piping
    ffmpeg's raw decoded output ourselves keeps full source resolution/quality
    (verified against this camera's actual 1920x1080 stream) and matches the
    fidelity you'd get from `ffplay`/`ffprobe` on the same URL.

    Exposes the same surface _process_video_inner() already uses on a
    cv2.VideoCapture (isOpened/read/get/set/release) so no call site changes.
    """

    def __init__(self, url):
        self.url    = url
        self.width  = 0
        self.height = 0
        self.fps    = 30.0
        self._proc  = None
        self._frame_bytes  = 0
        self._opened       = False
        self._lock          = threading.Lock()
        self._latest_frame  = None
        self._frame_seq     = 0   # incremented by the reader thread on every new frame
        self._read_seq      = 0   # last seq handed back by read()
        self._reader_thread = None
        self._open()

    def _probe(self):
        cmd = [
            "ffprobe", "-v", "error", "-select_streams", "v:0",
            "-show_entries", "stream=width,height,r_frame_rate",
            "-of", "csv=p=0", self.url,
        ]
        out = subprocess.run(cmd, capture_output=True, text=True, timeout=15).stdout.strip()
        w_str, h_str, fps_str = out.split(',')
        num, _, den = fps_str.partition('/')
        fps = float(num) / float(den or 1) if num else 30.0
        return int(w_str), int(h_str), fps or 30.0

    def _open(self):
        try:
            self.width, self.height, self.fps = self._probe()
        except Exception as e:
            log.error("_FFmpegStreamReader: ffprobe failed for %s: %s", self.url, e)
            self._opened = False
            return
        self._frame_bytes = self.width * self.height * 3
        cmd = [
            "ffmpeg", "-loglevel", "error", "-i", self.url,
            "-f", "rawvideo", "-pix_fmt", "bgr24", "-an", "-sn", "-vsync", "0",
            "pipe:1",
        ]
        self._proc   = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
        self._opened = True
        self._reader_thread = threading.Thread(target=self._reader_loop, daemon=True)
        self._reader_thread.start()

    def isOpened(self):
        return self._opened and self._proc is not None and self._proc.poll() is None

    def _read_exact(self, n):
        buf = bytearray()
        while len(buf) < n:
            chunk = self._proc.stdout.read(n - len(buf))
            if not chunk:
                return None
            buf.extend(chunk)
        return bytes(buf)

    def _reader_loop(self):
        """Drains ffmpeg's stdout as fast as frames arrive, keeping only the
        most recent decoded frame. If our processing loop (YOLO/OCR/Mongo)
        ever falls behind the live 25fps feed, unread bytes must never pile
        up in the pipe — that backpressure stalls ffmpeg's own decoder and
        is what produced the occasional corrupted/glitchy frame, not an
        actual network drop. Older undelivered frames are dropped on purpose."""
        while self._proc is not None:
            try:
                raw = self._read_exact(self._frame_bytes)
            except (ValueError, OSError):
                break  # stdout closed out from under us by release() — stop quietly
            if raw is None:
                break
            # np.frombuffer() is read-only — the video loop draws on frames in
            # place (cv2.addWeighted/rectangle/putText with dst=frame), so it
            # needs a writable copy, not a view over the raw pipe bytes.
            frame = np.frombuffer(raw, np.uint8).reshape(self.height, self.width, 3).copy()
            with self._lock:
                self._latest_frame = frame
                self._frame_seq += 1
        with self._lock:
            self._opened = False

    def read(self):
        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline:
            with self._lock:
                if self._frame_seq != self._read_seq and self._latest_frame is not None:
                    self._read_seq = self._frame_seq
                    return True, self._latest_frame
                if not self._opened:
                    return False, None
            time.sleep(0.005)
        return False, None

    def get(self, prop_id):
        if prop_id == cv2.CAP_PROP_FRAME_WIDTH:
            return float(self.width)
        if prop_id == cv2.CAP_PROP_FRAME_HEIGHT:
            return float(self.height)
        if prop_id == cv2.CAP_PROP_FPS:
            return float(self.fps)
        return 0.0

    def set(self, prop_id, value):
        return False  # no-op: looping isn't meaningful for a live stream

    def release(self):
        self._opened = False
        proc, self._proc = self._proc, None   # signal the reader thread to stop
        if proc is not None:
            try:
                proc.stdout.close()
                proc.terminate()
                proc.wait(timeout=3)
            except Exception:
                proc.kill()
        if self._reader_thread is not None:
            self._reader_thread.join(timeout=3)
            self._reader_thread = None


def _open_capture(url):
    is_live = url.lower().startswith(LIVE_STREAM_SCHEMES)
    return _FFmpegStreamReader(url) if is_live else cv2.VideoCapture(url)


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


def _reconnect_stream(url, timeout_s=60, poll_interval=2.0):
    """Try to re-open a dropped RTMP/RTSP connection every poll_interval seconds
    until it succeeds, the timeout elapses, or a stop is requested. A dropped
    stream needs a brand-new reader — retrying reads on the old one never
    recovers once the connection itself is gone."""
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if _stop_event.is_set():
            return None
        new_cap = _open_capture(url)
        if new_cap.isOpened():
            ret, _ = new_cap.read()
            if ret:
                return new_cap
        new_cap.release()
        time.sleep(poll_interval)
    return None


def _process_video_inner():
    log.info("process_video: starting input=%s", INPUT_VIDEO)
    cap = _open_capture(INPUT_VIDEO)
    if not cap.isOpened():
        log.error("Cannot open: %s", INPUT_VIDEO)
        with _lock:
            _state['done'] = True
        return

    is_live = INPUT_VIDEO.lower().startswith(LIVE_STREAM_SCHEMES)

    src_w   = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    src_h   = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    src_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total   = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if total <= 0:
        total = 0  # live streams report a garbage or unknown frame count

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
    sharpness_history = {}  # track_id → recent (sharpness) scores, for the sharpest-crops gate below
    current_dets     = []
    frame_count      = 0

    consecutive_read_fails = 0
    QUICK_RETRY_LIMIT   = 40   # ~2s at the 0.05s spacing below — covers a single dropped frame
    RECONNECT_TIMEOUT_S = 60   # keep trying to re-establish a fully dropped connection for up to 1 minute

    while True:
        if _stop_event.is_set():
            log.info("process_video: stop requested at frame %d", frame_count)
            break

        ret, frame = cap.read()
        if not ret:
            if is_live:
                consecutive_read_fails += 1
                if consecutive_read_fails < QUICK_RETRY_LIMIT:
                    # Isolated frame drop — the same connection often recovers on its own.
                    time.sleep(0.05)
                    continue
                # Reads have failed for ~2s straight — the connection itself is likely
                # gone (camera offline, network drop). Release it and actively try to
                # reconnect for up to a minute before giving up on the stream.
                log.warning("process_video: stream reads failing, attempting reconnect (up to %ds)...", RECONNECT_TIMEOUT_S)
                with _lock:
                    _state['frame_rgb'] = None  # blank the live preview while disconnected
                cap.release()
                new_cap = _reconnect_stream(INPUT_VIDEO, timeout_s=RECONNECT_TIMEOUT_S)
                if new_cap is None:
                    if _stop_event.is_set():
                        log.info("process_video: stop requested during reconnect")
                    else:
                        log.error("process_video: could not reconnect within %ds, giving up", RECONNECT_TIMEOUT_S)
                    break
                cap = new_cap
                consecutive_read_fails = 0
                log.info("process_video: stream reconnected")
                continue
            if LOOP_VIDEO:
                cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                continue
            break
        consecutive_read_fails = 0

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
            sharpness_history.pop(tid, None)
            _dead_variants.pop(tid, None)
            for key in [k for k in _variant_fail_streak if k[0] == tid]:
                _variant_fail_streak.pop(key, None)

        det_frame  = denoise_for_detection(frame)
        results    = model.track(det_frame, persist=True, verbose=False, conf=YOLO_CONF, iou=YOLO_IOU, tracker="anpr_tracker.yaml")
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
                    # Pad the OCR crop beyond YOLO's box — a tight/clipped YOLO
                    # box can shave off a leading/trailing character, and no
                    # amount of unclip ratio inside PaddleOCR recovers pixels
                    # that were never in the crop. The original (unpadded) box
                    # is still what's drawn/stored everywhere else.
                    pad_x  = int(bw * 0.06)
                    pad_y  = int(bh * 0.12)
                    cx1    = max(0, x1 - pad_x)
                    cy1    = max(0, y1 - pad_y)
                    cx2    = min(frame.shape[1], x2 + pad_x)
                    cy2    = min(frame.shape[0], y2 + pad_y)
                    crop = frame[cy1:cy2, cx1:cx2]
                    ch, cw = crop.shape[:2]
                    # Relaxed size limit — includes two-wheeler portrait plates
                    if cw < 15 or ch < 6 or cw > 640 or ch > 400:
                        continue

                    # Only spend an OCR attempt on this frame if its crop is among the
                    # SHARP_TOP_K sharpest seen so far for this track (within the last
                    # SHARP_WINDOW frames) — a vehicle in view long enough accumulates
                    # both sharp and blurry frames, and OCR'ing/voting on the blurry
                    # ones only adds noise once sharper alternatives exist.
                    if track_id is not None:
                        sharpness = cv2.Laplacian(cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY), cv2.CV_64F).var()
                        hist = sharpness_history.setdefault(track_id, [])
                        hist.append(sharpness)
                        sharpness_history[track_id] = hist[-SHARP_WINDOW:]
                        hist = sharpness_history[track_id]
                        top_k_floor = sorted(hist, reverse=True)[:SHARP_TOP_K][-1]
                        if len(hist) > SHARP_TOP_K and sharpness < top_k_floor:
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

                    crop, raw_text, ocr_conf, char_confs = ocr_with_deblur_guard(crop, angle_hint=angle_hint, track_id=track_id)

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

                    # Store best crop for this track (used by stale-commit) — keep
                    # whichever frame produced the highest OCR confidence, not simply
                    # the most recent one (which is often the blurriest, as the car exits).
                    if track_id is not None:
                        prev = last_frame_crop.get(track_id)
                        if prev is None or ocr_conf > prev[2]:
                            last_frame_crop[track_id] = (frame.copy(), crop.copy(), ocr_conf, (x1, y1, x2, y2))

                    if raw_text and track_id is not None:
                        pool = ocr_vote_pool.setdefault(track_id, [])
                        pool.append((raw_text, ocr_conf, char_confs))
                        # Best readings often come mid-track (car closest to camera),
                        # not at the end — cap generously instead of a tight window;
                        # the confidence-weighted vote below already filters noise.
                        ocr_vote_pool[track_id] = pool[-20:]

                        # Require at least OCR_VOTE_FRAMES agreeing readings before
                        # locking a plate in — committing on a single reading let one
                        # misread (common on small/far plates) lock in permanently
                        # with no cross-frame confirmation. A vehicle that leaves frame
                        # before reaching this many readings still gets committed via
                        # the stale-commit ([FAST]) fallback below, using whatever
                        # votes it has — this only raises the bar for tracks that stick
                        # around long enough to actually be re-checked.
                        if len(pool) >= OCR_VOTE_FRAMES:
                            text_scores = {}
                            text_counts = {}
                            for txt, conf, _cc in pool:
                                text_scores[txt] = text_scores.get(txt, 0.0) + conf
                                text_counts[txt] = text_counts.get(txt, 0) + 1
                            best_raw   = max(text_scores, key=text_scores.get)
                            corrected  = correct_plate_chars(best_raw)
                            avg_conf   = text_scores[best_raw] / text_counts[best_raw]
                            picked_char_confs = _pick_char_confs_for_text(pool, best_raw)

                            if (is_plate_accepted(corrected) and avg_conf > recognized_conf
                                    and avg_conf >= MIN_CONFIRM_CONF):
                                old_recognized  = recognized
                                recognized      = corrected
                                recognized_conf = avg_conf
                                confirmed_plates[track_id] = (recognized, recognized_conf)
                                ts_now = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
                                tag    = '[UPGRADED]' if old_recognized else '[NEW]'
                                log.info("PLATE %s: %s  conf=%.2f  track=%s  frame=%d",
                                         tag, recognized, avg_conf, track_id, frame_count)

                                with _lock:
                                    is_new = recognized not in _state['unique_plates']
                                    if is_new:
                                        _state['unique_plates'].add(recognized)
                                if is_new:
                                    snap = frame.copy()
                                    # Corner length must scale with the box's own size — a fixed
                                    # 40px length (bigger than a small plate box's full height)
                                    # makes opposite corners overlap into a solid blob instead
                                    # of a visible bounding box.
                                    L = max(10, int(min(x2 - x1, y2 - y1) * 0.25))
                                    draw_hud_corners(snap, (x1,y1,x2,y2), (0,255,120), thickness=3, length=L)
                                    ov = snap.copy()
                                    cv2.rectangle(ov, (x1,y1),(x2,y2),(0,255,120),-1)
                                    cv2.addWeighted(ov, 0.15, snap, 0.85, 0, snap)
                                    draw_label_badge(snap, x1, y1, recognized, (0,255,120))

                                    save_snapshots(snap, crop, recognized, track_id)
                                    append_to_csv(recognized, track_id, frame_count, conf_val)
                                    _handle_new_plate_ai(snap, crop, recognized, best_raw, (x1,y1,x2,y2), track_id, avg_conf, tag,
                                                         char_confs=picked_char_confs)

                                    # Store JPEG bytes, not raw RGB arrays — these entries accumulate
                                    # for the whole video's runtime and raw frames would leak memory.
                                    snap_jpg = cv2.imencode('.jpg', snap, [cv2.IMWRITE_JPEG_QUALITY, 80])[1].tobytes()
                                    crop_jpg = cv2.imencode('.jpg', crop, [cv2.IMWRITE_JPEG_QUALITY, 80])[1].tobytes()

                                    with _lock:
                                        _state['recognized'].append({
                                            'plate':     recognized,
                                            'timestamp': ts_now,
                                            'conf':      f"{avg_conf:.2f}",
                                            'track_id':  track_id,
                                            'tag':       tag,
                                            'frame_jpg': snap_jpg,
                                            'crop_jpg':  crop_jpg,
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
                        for txt, c, _cc in pool:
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

        with _lock:
            n_unique = len(_state['unique_plates'])
        draw_dashboard(frame, len(current_dets), n_unique, frame_count, total)
        writer.write(frame)

        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        # 'frame_rgb' here is only the single live-preview frame (overwritten each
        # iteration, no accumulation) — entries appended into _state['unrecognized']
        # below are stored as JPEG bytes instead, since that list grows for the
        # whole video's runtime and raw RGB arrays there would leak memory.
        frame_jpg = cv2.imencode('.jpg', frame, [cv2.IMWRITE_JPEG_QUALITY, 80])[1].tobytes()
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
                    crop_bgr = cv2.cvtColor(d['crop_rgb'], cv2.COLOR_RGB2BGR)
                    crop_jpg = cv2.imencode('.jpg', crop_bgr, [cv2.IMWRITE_JPEG_QUALITY, 80])[1].tobytes()
                    _state['unrecognized'].append({
                        'track_id':  tid,
                        'timestamp': datetime.now().strftime('%H:%M:%S'),
                        'crop_jpg':  crop_jpg,
                        'frame_jpg': frame_jpg,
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
        final_plates = list(_state['unique_plates'])
    log.info("process_video DONE. output=%s  unique_plates=%d  %s",
             OUTPUT_VIDEO, len(final_plates), final_plates)


# ── FastAPI ────────────────────────────────────────────────────────────────────
app         = FastAPI(title="ANPR Final Monitor")
_processing = False
_stop_event = threading.Event()   # RTMP/RTSP streams never end on their own — this is how a user stops one


def to_b64(rgb_img, max_w=320, max_h=200):
    h, w  = rgb_img.shape[:2]
    scale = min(max_w / w, max_h / h, 1.0)
    if scale < 1.0:
        rgb_img = cv2.resize(rgb_img, (int(w * scale), int(h * scale)))
    bgr = cv2.cvtColor(rgb_img, cv2.COLOR_RGB2BGR)
    _, buf = cv2.imencode('.jpg', bgr, [cv2.IMWRITE_JPEG_QUALITY, 80])
    return base64.b64encode(buf).decode()


def jpg_to_b64(jpg_bytes, max_w=320, max_h=200):
    """Same as to_b64 but for stored JPEG bytes (_state['recognized']/['unrecognized']
    hold JPEG bytes, not raw arrays, to avoid retaining full-size frames in memory)."""
    if not jpg_bytes:
        return ''
    bgr = cv2.imdecode(np.frombuffer(jpg_bytes, np.uint8), cv2.IMREAD_COLOR)
    if bgr is None:
        return ''
    h, w  = bgr.shape[:2]
    scale = min(max_w / w, max_h / h, 1.0)
    if scale < 1.0:
        bgr = cv2.resize(bgr, (int(w * scale), int(h * scale)))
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

class ReadTextRequest(BaseModel):
    image_b64: str

class StreamRequest(BaseModel):
    url: str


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
            "glm_corrected_from": entry.get('glm_corrected_from', ''),
            "cnn_corrected_from": entry.get('cnn_corrected_from', ''),
            "frame_b64":      jpg_to_b64(entry.get('frame_jpg'), max_w=360, max_h=210),
            "frame_full_b64": jpg_to_b64(entry.get('frame_jpg'), max_w=960, max_h=540),
            "crop_b64":       jpg_to_b64(entry.get('crop_jpg'),  max_w=240, max_h=90),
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
            "frame_b64":      jpg_to_b64(entry.get('frame_jpg'), max_w=360, max_h=210),
            "frame_full_b64": jpg_to_b64(entry.get('frame_jpg'), max_w=960, max_h=540),
            "crop_b64":       jpg_to_b64(entry.get('crop_jpg'),  max_w=240, max_h=90),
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
        _state['recognized']    = []
        _state['unrecognized']  = []
        _state['seen_unrec']    = set()
        _state['frame_count']   = 0
        _state['total_frames']  = 0
        _state['done']          = False
        _state['frame_rgb']     = None
        _state['output_path']   = None
        _state['unique_plates'] = set()
    _stop_event.clear()
    _processing = True
    threading.Thread(target=process_video, daemon=True).start()
    log.info("Processing thread started: %s", file.filename)
    return {"status": "ok", "message": f"Started: {file.filename}"}


@app.post("/api/start-stream")
async def api_start_stream(req: StreamRequest):
    global INPUT_VIDEO, OUTPUT_VIDEO, _processing
    url = req.url.strip()
    log.info("POST /api/start-stream url=%r", url)
    if _processing:
        raise HTTPException(status_code=400, detail="Already processing a video.")
    proto = url.lower().split("://", 1)[0] if "://" in url else ""
    if not url.lower().startswith(LIVE_STREAM_SCHEMES):
        raise HTTPException(status_code=400,
                             detail="URL must start with rtmp://, rtmps://, rtsp://, http://, or https:// (e.g. an HTTP-FLV DVR URL)")
    INPUT_VIDEO  = url
    stamp        = datetime.now().strftime("%Y%m%d_%H%M%S")
    OUTPUT_VIDEO = os.path.join(
        os.path.dirname(os.path.abspath(__file__)),
        f"{proto}_{stamp}_annotated_final.mp4"
    )
    with _lock:
        _state['recognized']    = []
        _state['unrecognized']  = []
        _state['seen_unrec']    = set()
        _state['frame_count']   = 0
        _state['total_frames']  = 0
        _state['done']          = False
        _state['frame_rgb']     = None
        _state['output_path']   = None
        _state['unique_plates'] = set()
    _stop_event.clear()
    _processing = True
    threading.Thread(target=process_video, daemon=True).start()
    log.info("Processing thread started: %s", url)
    return {"status": "ok", "message": f"Started: {url}"}


@app.post("/api/stop-processing")
def api_stop_processing():
    if not _processing:
        raise HTTPException(status_code=400, detail="Nothing is processing.")
    _stop_event.set()
    log.info("Stop requested via /api/stop-processing")
    return {"status": "ok", "message": "Stop requested."}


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
            "ocr_conf":      p.get('ocr_conf', ''),
            "recognized":    p.get('recognized', False),
            "crop_b64":      to_b64(p['crop_rgb'], max_w=400, max_h=140) if p.get('crop_rgb') is not None else '',
            "crop_full_b64": to_b64(p['crop_rgb'], max_w=900, max_h=320) if p.get('crop_rgb') is not None else '',
        })
    ah, aw = annotated_rgb.shape[:2]
    return {
        "annotated_b64":      to_b64(annotated_rgb, max_w=960, max_h=720),
        # Full-resolution annotated frame (bounding boxes drawn, no downscale)
        # — max_w/max_h set to the image's own size so to_b64()'s scale-down
        # never triggers. Used by callers (e.g. anpr.py) that need to store
        # the evidence frame with the plate box visible, not just a preview.
        "annotated_full_b64": to_b64(annotated_rgb, max_w=aw, max_h=ah),
        "plates":             plates_out,
    }


@app.post("/api/read-text")
def api_read_text(req: ReadTextRequest):
    """Generic OCR pass (no YOLO plate detection) over an arbitrary crop —
    used by anpr.py to read a camera's burnt-in date/time overlay. Uses the
    separate default-model PaddleOCR instance, NOT the plate-fine-tuned `ocr`
    engine — see _get_generic_ocr() for why."""
    img_bgr = _decode_b64_image(req.image_b64)
    if img_bgr is None:
        raise HTTPException(status_code=400, detail="Could not decode image")
    try:
        result = _get_generic_ocr().ocr(img_bgr)
        text = ''
        if result and result[0]:
            rec_texts = result[0].get('rec_texts') or []
            text = ''.join(rec_texts).strip()
        return {"text": text}
    except Exception as e:
        log.error("api_read_text FAILED: %s", e)
        raise HTTPException(status_code=500, detail=str(e))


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
.tag-glm-fixed{background:rgba(203,166,247,.15);color:#cba6f7;font-size:10px;padding:2px 8px;border-radius:10px;border:1px solid rgba(203,166,247,.3);font-weight:700;letter-spacing:.5px}
.tag-cnn-fixed{background:rgba(137,180,250,.15);color:#89b4fa;font-size:10px;padding:2px 8px;border-radius:10px;border:1px solid rgba(137,180,250,.3);font-weight:700;letter-spacing:.5px}
.glm-correction-note{padding:6px 14px 0;font-size:11px;color:#6c7086}
.glm-correction-note b{color:#cba6f7}
.cnn-correction-note{padding:6px 14px 0;font-size:11px;color:#6c7086}
.cnn-correction-note b{color:#89b4fa}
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

  <div class="inner-tab-bar">
    <button class="inner-tab-btn active" id="src-tab-upload" onclick="switchSource('upload')">Video Upload</button>
    <button class="inner-tab-btn" id="src-tab-stream" onclick="switchSource('stream')">Live Stream (RTMP/RTSP/HTTP-FLV)</button>
  </div>

  <div class="controls-row" id="src-panel-upload">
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

  <div class="controls-row" id="src-panel-stream" style="display:none">
    <div class="upload-area" style="cursor:default;text-align:left">
      <div style="font-size:28px;opacity:.4;text-align:center">&#128225;</div>
      <div class="upload-area-text" style="margin:0 0 8px;text-align:center">Stream URL</div>
      <input type="text" id="stream-url" placeholder="rtmp://host:port/app/key  or  rtsp://host:port/stream  or  https://host/path/stream.flv"
             style="display:block;width:100%;background:#11111b;border:1px solid #313244;border-radius:6px;color:#cdd6f4;padding:9px 12px;font-family:'Courier New',monospace;font-size:12px">
    </div>
    <div style="display:flex;flex-direction:column;gap:10px;min-width:200px">
      <button class="btn btn-primary" id="start-btn-stream" onclick="startStreamProcessing()">Connect & Start</button>
      <div class="status-box" id="status-box-stream">Enter an rtmp://, rtsp://, or http(s):// (FLV) URL and click Connect</div>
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
    <button class="btn btn-secondary" id="stop-btn" onclick="stopProcessing()" style="display:none;padding:6px 14px">Stop</button>
  </div>

  <div id="live-preview-wrap" style="display:none;margin:0 0 16px">
    <div style="font-size:11px;color:#89b4fa;letter-spacing:.4px;margin-bottom:6px">LIVE OUTPUT</div>
    <div style="background:#11111b;border:1px solid #1e1e2e;border-radius:12px;overflow:hidden;display:flex;align-items:center;justify-content:center;min-height:120px">
      <img id="live-frame-img" src="" alt="live output" style="max-width:100%;max-height:480px;display:block">
    </div>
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

function switchSource(mode) {
  document.getElementById('src-tab-upload').classList.toggle('active', mode === 'upload');
  document.getElementById('src-tab-stream').classList.toggle('active', mode === 'stream');
  document.getElementById('src-panel-upload').style.display = mode === 'upload' ? 'flex' : 'none';
  document.getElementById('src-panel-stream').style.display = mode === 'stream' ? 'flex' : 'none';
}

async function startStreamProcessing() {
  var urlInp    = document.getElementById('stream-url');
  var url       = urlInp.value.trim();
  var btn       = document.getElementById('start-btn-stream');
  var statusBox = document.getElementById('status-box-stream');

  if (!url) { showToast('Please enter a stream URL first.', '#f38ba8'); return; }

  btn.disabled = true;
  statusBox.textContent = 'Connecting...';

  try {
    var r = await fetch('/api/start-stream', {
      method:  'POST',
      headers: {'Content-Type': 'application/json'},
      body:    JSON.stringify({url: url}),
    });
    var data = await r.json();
    if (r.ok) {
      statusBox.textContent = data.message;
      showToast(data.message, '#a6e3a1');
    } else {
      statusBox.textContent = 'Error: ' + (data.detail || r.statusText);
      showToast(data.detail || 'Failed to start stream', '#f38ba8');
      btn.disabled = false;
    }
  } catch(e) {
    statusBox.textContent = 'Connection failed: network error';
    showToast('Network error', '#f38ba8');
    btn.disabled = false;
  }
}

async function stopProcessing() {
  try {
    var r = await fetch('/api/stop-processing', {method: 'POST'});
    var data = await r.json();
    if (r.ok) {
      showToast(data.message, '#a6e3a1');
    } else {
      showToast(data.detail || 'Nothing to stop', '#f38ba8');
    }
  } catch(e) {
    showToast('Network error', '#f38ba8');
  }
}

var _liveFrameUrl = null;

async function pollLiveFrame() {
  try {
    var r = await fetch('/api/live-frame?_=' + Date.now());
    if (!r.ok) return;
    var blob = await r.blob();
    var next = URL.createObjectURL(blob);
    document.getElementById('live-frame-img').src = next;
    if (_liveFrameUrl) URL.revokeObjectURL(_liveFrameUrl);
    _liveFrameUrl = next;
  } catch(e) {}
}
setInterval(pollLiveFrame, 500);

var _lastRecSig = null, _lastUnrecSig = null;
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
      _lastRecSig   = null;
      _lastUnrecSig = null;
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
    document.getElementById('live-preview-wrap').style.display = s.processing ? 'block' : 'none';
    document.getElementById('stop-btn').style.display          = s.processing ? 'inline-block' : 'none';
    if (done || !s.processing) {
      document.getElementById('start-btn').disabled = false;
      document.getElementById('start-btn-stream').disabled = false;
    }
  } catch(e) {}

  try {
    var r2 = await fetch('/api/recognized');
    var items = await r2.json();
    // Signature over plate/tag/track_id (not just .length) — an async glm-ocr
    // correction rewrites an EXISTING entry's plate/tag without changing the
    // array length, so a length-only check would silently miss it.
    var recSig = items.map(function(it){ return it.plate + '|' + it.tag + '|' + it.track_id; }).join(',');
    if (recSig !== _lastRecSig) {
      _lastRecSig = recSig;
      renderRecCards('inner-rec', items);
    }
  } catch(e) {}

  try {
    var r3 = await fetch('/api/unrecognized');
    var uitems = await r3.json();
    var unrecSig = uitems.map(function(it){ return it.track_id + '|' + it.ocr_text; }).join(',');
    if (unrecSig !== _lastUnrecSig) {
      _lastUnrecSig = unrecSig;
      renderUnrecCards('inner-unrec', uitems);
    }
  } catch(e) {}
}, 1000);

function tagClass(tag) {
  if (tag === '[UPGRADED]')  return 'tag-upgraded';
  if (tag === '[FAST]')      return 'tag-fast';
  if (tag === '[GLM-FIXED]') return 'tag-glm-fixed';
  if (tag === '[CNN-FIXED]') return 'tag-cnn-fixed';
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

    var glmNoteHtml = (tag === '[GLM-FIXED]' && item.glm_corrected_from)
      ? '<div class="glm-correction-note">Corrected by glm-ocr: was <b>' + escAttr(item.glm_corrected_from) + '</b></div>'
      : '';

    var cnnNoteHtml = (tag === '[CNN-FIXED]' && item.cnn_corrected_from)
      ? '<div class="cnn-correction-note">Digit corrected by MNIST CNN: was <b>' + escAttr(item.cnn_corrected_from) + '</b></div>'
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
      glmNoteHtml +
      cnnNoteHtml +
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
      _lastRecSig = null;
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
        _lastRecSig   = null;
        _lastUnrecSig = null;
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
