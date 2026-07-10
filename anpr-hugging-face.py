import re
import cv2
import os
import csv
import threading
import base64
import numpy as np
from datetime import datetime
from ultralytics import YOLO
from paddleocr import PaddleOCR
from collections import Counter
from huggingface_hub import hf_hub_download
import gradio as gr

# ── Configuration ─────────────────────────────────────────────────────────────

INPUT_VIDEO  = "/home/vmukti/Exhibition-Stuff/ANPR/Videos/ATPL-404589-ARCIS_2026-04-18-13-45-08.mp4"
OUTPUT_VIDEO = "output_anpr_hf.mp4"
SAVE_DIR     = "plate_detections_hf"
CROP_DIR     = "plate_crops_hf"
CSV_FILE     = "detected_plates_hf.csv"

# HuggingFace model — available sizes: v1n v1s v1m v1l v1x
HF_MODEL_ID    = "morsetechlab/yolov11-license-plate-detection"
HF_MODEL_FILE  = "license-plate-finetune-v1l.pt"   # change to v1n/v1s/v1m/v1x as needed

OCR_REC_MODEL = "/home/vmukti/Downloads/sujal_vmukti/overspeeding/pp_rec_models/best"
OCR_DET_MODEL = "/home/vmukti/Downloads/sujal_vmukti/overspeeding/pp_det_models/e20"

DISPLAY_LIVE      = False
LOOP_VIDEO        = False

YOLO_CONF         = 0.3
YOLO_IOU          = 0.5
ASPECT_MIN        = 1.2
ASPECT_MAX        = 7.0
MAX_BOX_AREA_FRAC = 0.15
OCR_VOTE_FRAMES   = 4
CONFIRM_LOCK_CONF = 0.82
BLUR_THRESHOLD    = 50
STALE_FRAMES      = 60

os.makedirs(SAVE_DIR, exist_ok=True)
os.makedirs(CROP_DIR, exist_ok=True)

# ── Shared State (thread-safe) ────────────────────────────────────────────────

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

unique_plates = set()

# ── Models ────────────────────────────────────────────────────────────────────

print(f"Loading detection model from HuggingFace: {HF_MODEL_ID} / {HF_MODEL_FILE} ...")
# Downloads once and caches locally via huggingface_hub
_model_path = hf_hub_download(repo_id=HF_MODEL_ID, filename=HF_MODEL_FILE)
model = YOLO(_model_path).to('cuda')

print("Loading PaddleOCR...")
ocr = PaddleOCR(
    rec_model_dir=OCR_REC_MODEL,
    det_model_dir=OCR_DET_MODEL,
    use_angle_cls=True,
    lang='en',
    use_gpu=True,
    det_db_unclip_ratio=1.8,
    det_db_box_thresh=0.5,
    drop_score=0.4,
    rec_batch_num=1,
)

# ── OCR Character Correction ──────────────────────────────────────────────────

_DIGIT_FIXES = {'O': '0', 'I': '1', 'l': '1', 'S': '5', 'B': '8', 'G': '6', 'Z': '2'}
_ALPHA_FIXES = {'0': 'O', '1': 'I', '5': 'S', '8': 'B'}

def correct_plate_chars(text):
    t = text.upper().replace(' ', '').replace('-', '').replace('.', '')
    if len(t) < 6:
        return t
    result = list(t)

    # BH (Bharat) series plates start with 2 year-digits (e.g. 22, 23, 24).
    # Standard plates never start with digits, so this is an unambiguous check.
    if len(t) >= 10 and t[0].isdigit() and t[1].isdigit():
        # Position 2 must be 'B' — OCR often reads it as '8'
        if result[2] == '8':
            result[2] = 'B'
        # Position 3 must be 'H' — OCR can read it as '4', '1', or 'I'
        if result[3] in ('4', '1', 'I', 'l'):
            result[3] = 'H'
        # Positions 4-7 must be digits
        for i in range(4, min(8, len(result))):
            if result[i] in _DIGIT_FIXES:
                result[i] = _DIGIT_FIXES[result[i]]
        # Positions 8+ must be letters (1-2 alpha suffix)
        for i in range(8, len(result)):
            if result[i] in _ALPHA_FIXES:
                result[i] = _ALPHA_FIXES[result[i]]
        return ''.join(result)

    # Standard state plate corrections
    for i in range(min(2, len(result))):
        if result[i] in _ALPHA_FIXES:
            result[i] = _ALPHA_FIXES[result[i]]
    for i in range(2, min(4, len(result))):
        if result[i] in _DIGIT_FIXES:
            result[i] = _DIGIT_FIXES[result[i]]
    for i in range(max(0, len(result) - 4), len(result)):
        if result[i] in _DIGIT_FIXES:
            result[i] = _DIGIT_FIXES[result[i]]
    for i in range(4, max(4, len(result) - 4)):
        if result[i] in _ALPHA_FIXES:
            result[i] = _ALPHA_FIXES[result[i]]
    return ''.join(result)

# ── Plate Validator ───────────────────────────────────────────────────────────

VALID_STATES = {
    'MH','PB','GJ','RJ','AN','AP','AR','AS','BH','BR','CH','CG','DD','GL',
    'GA','HR','HP','JK','JH','KA','KL','LA','LD','MP','MN','ML','MZ','NL',
    'OD','PY','SK','TN','TS','TR','UP','UK','WB','TG',
}

# Standard plate:  AA 00 A{1-3} 0000  →  e.g. GJ05AB1234, WB38AL7539
# BH series plate: 00 BH 0000  AA    →  e.g. 22BH1234AA, 24BH9876AZ
_STD_RE = re.compile(r'^[A-Z]{2}[0-9]{2}[A-Z]{1,3}[0-9]{4}$')
_BH_RE  = re.compile(r'^[0-9]{2}BH[0-9]{4}[A-Z]{2}$')

def is_valid_plate(text):
    if not text:
        return False
    if _BH_RE.match(text):
        return True
    return bool(_STD_RE.match(text) and text[:2] in VALID_STATES)

# ── Pair Image Builder ────────────────────────────────────────────────────────

def make_pair(frame_rgb, crop_rgb, target_h=300):
    def resize_h(img, h):
        ratio = h / img.shape[0]
        return cv2.resize(img, (max(1, int(img.shape[1] * ratio)), h))

    left    = resize_h(frame_rgb, target_h)
    right   = resize_h(crop_rgb,  target_h)
    divider = np.full((target_h, 4, 3), (80, 80, 80), dtype=np.uint8)
    return np.concatenate([left, divider, right], axis=1)

# ── Image Preprocessing ───────────────────────────────────────────────────────

def preprocess_plate(crop):
    gray  = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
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
    """Return 5 preprocessed BGR variants of a plate crop for multi-strategy OCR."""
    padded = cv2.copyMakeBorder(crop, 8, 8, 12, 12, cv2.BORDER_CONSTANT, value=(255, 255, 255))
    gray   = cv2.cvtColor(padded, cv2.COLOR_BGR2GRAY)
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
    return [
        cv2.cvtColor(sharp,       cv2.COLOR_GRAY2BGR),
        cv2.cvtColor(otsu,        cv2.COLOR_GRAY2BGR),
        cv2.cvtColor(adaptive,    cv2.COLOR_GRAY2BGR),
        cv2.cvtColor(inverted,    cv2.COLOR_GRAY2BGR),
        cv2.cvtColor(otsu_closed, cv2.COLOR_GRAY2BGR),
    ]

def ocr_best_result(crop):
    """Run OCR on all variants, return (text, confidence) with highest avg confidence."""
    best_text, best_conf = '', 0.0
    for variant in get_plate_variants(crop):
        try:
            result = ocr.ocr(variant, cls=True)
            if not result or not result[0]:
                continue
            text, total_conf, count = '', 0.0, 0
            for line in result:
                for word_info in line:
                    text       += word_info[1][0]
                    total_conf += word_info[1][1]
                    count      += 1
            text     = text.strip().upper()
            avg_conf = total_conf / count if count > 0 else 0.0
            if text and avg_conf > best_conf:
                best_conf, best_text = avg_conf, text
        except Exception:
            continue
    return best_text, best_conf

# ── Drawing Helpers ───────────────────────────────────────────────────────────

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
    pw, ph = 370, 90
    px, py = w - pw - 15, 15
    ov = img.copy()
    cv2.rectangle(ov, (px,py), (px+pw,py+ph), (10,10,12), -1)
    cv2.addWeighted(ov, 0.82, img, 0.18, 0, img)
    accent = (0,255,150) if n_det > 0 else (160,160,160)
    cv2.line(img, (px,py),      (px,py+ph),    accent, 3)
    cv2.line(img, (px,py),      (px+pw,py),    accent, 2)
    cv2.line(img, (px,py+ph),   (px+pw,py+ph), accent, 1)
    cv2.putText(img, "ANPR MONITOR [HF]",      (px+12, py+26), cv2.FONT_HERSHEY_SIMPLEX, 0.6,  (255,255,255), 1, cv2.LINE_AA)
    cv2.putText(img, f"DETECTED: {n_det}   UNIQUE: {n_uniq}", (px+12, py+52), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (160,160,160), 1, cv2.LINE_AA)
    ts = datetime.now().strftime("%Y-%m-%d  %H:%M:%S")
    cv2.putText(img, ts,                       (px+12, py+76), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (100,200,255), 1, cv2.LINE_AA)
    bar_y = h - 8
    cv2.rectangle(img, (0,bar_y), (w,h), (30,30,30), -1)
    if total > 0:
        cv2.rectangle(img, (0,bar_y), (int(w*frame_no/total), h), accent, -1)

# ── CSV / Snapshot ────────────────────────────────────────────────────────────

def append_to_csv(plate, track_id, frame_no, conf):
    with open(CSV_FILE, 'a', newline='', encoding='utf-8') as f:
        csv.writer(f).writerow([plate, datetime.now().strftime('%Y-%m-%d %H:%M:%S'), track_id, frame_no, f"{conf:.2f}"])

def save_snapshots(frame, crop, plate_text, track_id):
    ts   = datetime.now().strftime('%Y%m%d_%H%M%S')
    base = f"{plate_text}_{ts}_ID{track_id}"
    cv2.imwrite(os.path.join(SAVE_DIR, base + "_full.jpg"), frame)
    cv2.imwrite(os.path.join(CROP_DIR, base + "_crop.jpg"), crop)

# ── Single-Image Analysis ─────────────────────────────────────────────────────

def process_single_image(img_rgb):
    """Detect + OCR plates in one image frame (numpy RGB array). No tracking/voting."""
    img_bgr   = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR)
    h, w      = img_bgr.shape[:2]
    frame_area = w * h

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
            if not is_blurry(crop):
                raw_text, _ = ocr_best_result(crop)
                if raw_text:
                    corrected = correct_plate_chars(raw_text)
                    ocr_raw   = corrected
                    if is_valid_plate(corrected):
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
                'ocr_raw':    ocr_raw,             # raw corrected OCR text (may fail validation)
                'conf':       f"{conf_val:.2f}",
                'crop_rgb':   cv2.cvtColor(crop, cv2.COLOR_BGR2RGB),
                'recognized': plate_text is not None,
            })

    return cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB), plates

# ── Processing Thread ─────────────────────────────────────────────────────────

def process_video():
    cap = cv2.VideoCapture(INPUT_VIDEO)
    if not cap.isOpened():
        print(f"Cannot open: {INPUT_VIDEO}")
        with _lock:
            _state['done'] = True
        return

    src_w   = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    src_h   = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    src_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total   = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    with _lock:
        _state['total_frames'] = total

    print(f"Input  : {INPUT_VIDEO}  {src_w}x{src_h} @ {src_fps:.1f} fps  ({total} frames)")

    writer = cv2.VideoWriter(OUTPUT_VIDEO, cv2.VideoWriter_fourcc(*'mp4v'), src_fps, (src_w, src_h))

    with open(CSV_FILE, 'w', newline='', encoding='utf-8') as f:
        csv.writer(f).writerow(['plate','timestamp','track_id','frame_no','yolo_conf'])

    confirmed_plates = {}
    ocr_vote_pool    = {}
    box_history      = {}
    last_seen_frame  = {}
    track_conf       = {}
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

        # Stale track cleanup
        stale = [tid for tid, lf in last_seen_frame.items() if frame_count - lf > STALE_FRAMES]
        for tid in stale:
            confirmed_plates.pop(tid, None)
            ocr_vote_pool.pop(tid, None)
            box_history.pop(tid, None)
            last_seen_frame.pop(tid, None)
            track_conf.pop(tid, None)

        # HuggingFace YOLO detection + tracking
        results  = model.track(frame, persist=True, verbose=False, conf=YOLO_CONF, iou=YOLO_IOU)
        new_dets = []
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

                entry           = confirmed_plates.get(track_id) if track_id is not None else None
                recognized      = entry[0] if entry else None
                recognized_conf = entry[1] if entry else 0.0
                locked          = recognized_conf >= CONFIRM_LOCK_CONF

                # OCR runs until plate is locked (high-confidence confirmed)
                if not locked and frame_count % 2 == 0:
                    crop = frame[y1:y2, x1:x2]
                    ch, cw = crop.shape[:2]
                    if cw < 20 or ch < 8 or cw > 300 or ch > 150:
                        continue
                    if is_blurry(crop):
                        new_dets.append({'box':(x1,y1,x2,y2),'conf':conf_val,
                                         'label':f"ID:{track_id} [blur]",'color':(80,80,80),
                                         'crop_rgb': cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)})
                        continue

                    raw_text, ocr_conf = ocr_best_result(crop)

                    if raw_text and track_id is not None:
                        pool = ocr_vote_pool.setdefault(track_id, [])
                        pool.append((raw_text, ocr_conf))
                        ocr_vote_pool[track_id] = pool[-OCR_VOTE_FRAMES:]

                        if len(pool) >= 2:
                            text_scores = {}
                            text_counts = {}
                            for txt, conf in pool:
                                text_scores[txt] = text_scores.get(txt, 0.0) + conf
                                text_counts[txt] = text_counts.get(txt, 0) + 1
                            best_raw  = max(text_scores, key=text_scores.get)
                            corrected = correct_plate_chars(best_raw)
                            avg_conf  = text_scores[best_raw] / text_counts[best_raw]

                            if is_valid_plate(corrected) and avg_conf > recognized_conf:
                                old_recognized  = recognized
                                recognized      = corrected
                                recognized_conf = avg_conf
                                confirmed_plates[track_id] = (recognized, recognized_conf)
                                ts_now = datetime.now().strftime('%Y-%m-%d %H:%M:%S')

                                if recognized != old_recognized:
                                    tag = '[UPGRADED]' if old_recognized else '[NEW]'
                                    print(f"\n  Plate: {recognized}  conf:{avg_conf:.2f}  track:{track_id}  {tag}")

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
                                            'frame_rgb': snap_rgb,
                                            'crop_rgb':  crop_rgb,
                                        })

                if recognized:
                    label = f"{recognized}  [{conf_val:.2f}]"
                    color = (0, 255, 0)
                elif track_id is not None and track_id in ocr_vote_pool:
                    votes = len(ocr_vote_pool[track_id])
                    label = f"ID:{track_id} voting {votes}/{OCR_VOTE_FRAMES}"
                    color = (0, 200, 255)
                else:
                    label = f"ID:{track_id}  [{conf_val:.2f}]" if track_id else "Plate"
                    color = (0, 0, 255)

                crop_for_ui = frame[y1:y2, x1:x2]
                new_dets.append({
                    'box':      (x1,y1,x2,y2),
                    'conf':     conf_val,
                    'label':    label,
                    'color':    color,
                    'crop_rgb': cv2.cvtColor(crop_for_ui, cv2.COLOR_BGR2RGB) if crop_for_ui.size > 0 else None,
                    'track_id': track_id,
                    'recognized': recognized,
                })

        current_dets = new_dets

        # Draw detections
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
                if (not d.get('recognized')
                        and d.get('crop_rgb') is not None
                        and tid is not None
                        and tid not in _state['seen_unrec']):
                    _state['seen_unrec'].add(tid)
                    _state['unrecognized'].append({
                        'track_id':  tid,
                        'timestamp': datetime.now().strftime('%H:%M:%S'),
                        'crop_rgb':  d['crop_rgb'],
                        'frame_rgb': frame_rgb,
                        'conf':      f"{d['conf']:.2f}",
                    })

    cap.release()
    writer.release()
    global _processing
    _processing = False
    with _lock:
        _state['done']        = True
        _state['output_path'] = OUTPUT_VIDEO if os.path.exists(OUTPUT_VIDEO) else None
    print(f"\nDone. Output: {OUTPUT_VIDEO}")
    print(f"Unique plates: {len(unique_plates)}")


# ── Gradio UI ─────────────────────────────────────────────────────────────────

def get_live_frame():
    with _lock:
        return _state['frame_rgb']

def get_stats():
    with _lock:
        fc    = _state['frame_count']
        total = _state['total_frames']
        nrec  = len(_state['recognized'])
        done  = _state['done']
    pct    = f"{100*fc/total:.1f}" if total > 0 else "0"
    status = "Completed" if done else "Processing"
    dot    = "#a6e3a1" if done else "#fab387"
    bar_w  = f"{100*fc/total:.1f}" if total > 0 else "0"
    return f"""
    <div style="padding:10px 0;display:flex;align-items:center;gap:24px;flex-wrap:wrap">
      <div style="display:flex;align-items:center;gap:8px">
        <span style="width:9px;height:9px;border-radius:50%;background:{dot};display:inline-block;box-shadow:0 0 6px {dot}"></span>
        <span style="font-family:monospace;font-size:12px;color:#cdd6f4;font-weight:600">{status}</span>
      </div>
      <span style="font-family:monospace;font-size:12px;color:#6c7086">
        Frame &nbsp;<span style="color:#89dceb">{fc}/{total}</span>
        &nbsp;({pct}%)
      </span>
      <span style="font-family:monospace;font-size:12px;color:#6c7086">
        Unique Plates &nbsp;<span style="color:#a6e3a1;font-weight:700;font-size:14px">{nrec}</span>
      </span>
      <div style="flex:1;min-width:140px;height:4px;background:#313244;border-radius:2px;overflow:hidden">
        <div style="height:100%;width:{bar_w}%;background:linear-gradient(90deg,#a6e3a1,#89dceb);border-radius:2px;transition:width .5s ease"></div>
      </div>
    </div>
    """

def to_b64(rgb_img, max_w=320, max_h=200):
    h, w  = rgb_img.shape[:2]
    scale = min(max_w / w, max_h / h, 1.0)
    if scale < 1.0:
        rgb_img = cv2.resize(rgb_img, (int(w * scale), int(h * scale)))
    bgr = cv2.cvtColor(rgb_img, cv2.COLOR_RGB2BGR)
    _, buf = cv2.imencode('.jpg', bgr, [cv2.IMWRITE_JPEG_QUALITY, 80])
    return base64.b64encode(buf).decode()

_CARD_STYLE = """
<style>
  .anpr-grid {
    display: grid;
    grid-template-columns: repeat(auto-fill, minmax(320px, 1fr));
    gap: 18px; padding: 18px; background: #0d0d1a;
  }
  .anpr-card {
    background: linear-gradient(160deg,#1e1e2e 0%,#181825 100%);
    border-radius: 14px; border: 1px solid #313244; overflow: hidden;
    box-shadow: 0 6px 24px rgba(0,0,0,0.55);
    transition: transform .22s ease, border-color .22s, box-shadow .22s;
  }
  .anpr-card:hover {
    transform: translateY(-5px);
    border-color: #a6e3a1;
    box-shadow: 0 14px 36px rgba(0,0,0,0.65), 0 0 0 1px rgba(166,227,161,0.2);
  }
  .anpr-card.unrec:hover {
    border-color: #f38ba8;
    box-shadow: 0 14px 36px rgba(0,0,0,0.65), 0 0 0 1px rgba(243,139,168,0.2);
  }
  .anpr-card-header {
    padding: 12px 16px;
    display: flex; justify-content: space-between; align-items: center;
    border-bottom: 2px solid #a6e3a1;
    background: rgba(10,10,20,0.5);
  }
  .anpr-card-header.unrec { border-bottom-color: #f38ba8; }
  .plate-num {
    font-size: 18px; font-weight: 800; color: #a6e3a1;
    letter-spacing: 2.5px; font-family: 'Courier New', monospace;
    text-shadow: 0 0 14px rgba(166,227,161,0.3);
  }
  .plate-num.unrec { color: #f38ba8; text-shadow: 0 0 14px rgba(243,139,168,0.3); }
  .conf-pill {
    background: rgba(49,50,68,0.9); color: #fab387;
    font-size: 11px; padding: 4px 11px; border-radius: 20px;
    font-family: monospace; border: 1px solid rgba(250,179,135,0.25);
    letter-spacing: 0.4px;
  }
  .frame-wrap {
    position: relative; overflow: hidden; cursor: zoom-in; background: #11111b;
  }
  .frame-wrap img {
    width: 100%; display: block; object-fit: cover; max-height: 200px;
    transition: transform .3s ease, opacity .2s;
  }
  .frame-wrap:hover img { transform: scale(1.03); opacity: 0.88; }
  .zoom-overlay {
    position: absolute; inset: 0;
    background: linear-gradient(to top, rgba(0,0,0,0.6) 0%, transparent 45%);
    display: flex; align-items: flex-end; justify-content: center;
    padding-bottom: 10px;
    opacity: 0; transition: opacity .2s; pointer-events: none;
  }
  .frame-wrap:hover .zoom-overlay { opacity: 1; }
  .zoom-hint-text {
    color: #cdd6f4; font-size: 11px; font-family: monospace;
    background: rgba(0,0,0,0.45); padding: 3px 10px;
    border-radius: 4px; backdrop-filter: blur(4px);
    border: 1px solid rgba(255,255,255,0.1);
  }
  .anpr-card-footer {
    display: flex; align-items: center; gap: 12px; padding: 11px 14px;
    background: rgba(15,15,25,0.65); border-top: 1px solid rgba(49,50,68,0.7);
  }
  .crop-wrap {
    flex-shrink: 0; border-radius: 7px; overflow: hidden;
    border: 1px solid #313244; cursor: zoom-in;
    transition: border-color .2s; height: 56px;
  }
  .crop-wrap:hover { border-color: #cdd6f4; }
  .crop-wrap img { height: 56px; display: block; object-fit: cover; }
  .anpr-meta { display: flex; flex-direction: column; gap: 5px; min-width: 0; }
  .meta-row { display: flex; gap: 7px; align-items: baseline; }
  .meta-key {
    color: #45475a; font-size: 9px; text-transform: uppercase;
    letter-spacing: 0.7px; font-family: monospace; width: 28px; flex-shrink: 0;
  }
  .meta-val { font-family: monospace; font-size: 12px; }
  .ts-val   { color: #89dceb; }
  .id-val   { color: #cba6f7; }
  .anpr-empty {
    display: flex; flex-direction: column; align-items: center; justify-content: center;
    padding: 64px 20px; color: #45475a; font-family: monospace; font-size: 13px;
    background: #0d0d1a; gap: 14px; letter-spacing: 0.3px;
  }
</style>
"""

# Inline onclick that creates a self-contained lightbox overlay.
# Works even when Gradio replaces innerHTML (no external JS dependency needed).
_ZOOM_JS = (
    "var s=this.getAttribute('data-full')||this.querySelector('img').src;"
    "var o=document.createElement('div');"
    "o.style.cssText='position:fixed;top:0;left:0;width:100vw;height:100vh;"
    "background:rgba(0,0,0,0.93);z-index:99999;display:flex;align-items:center;"
    "justify-content:center;cursor:zoom-out';"
    "var im=document.createElement('img');"
    "im.src=s;"
    "im.style.cssText='max-width:92vw;max-height:92vh;border-radius:10px;"
    "box-shadow:0 0 80px rgba(0,0,0,0.95);cursor:default';"
    "im.onclick=function(e){e.stopPropagation()};"
    "var cl=document.createElement('div');"
    "cl.innerHTML='&times;';"
    "cl.style.cssText='position:fixed;top:18px;right:24px;width:46px;height:46px;"
    "border-radius:50%;background:rgba(49,50,68,0.9);border:1px solid rgba(205,214,244,0.2);"
    "color:#cdd6f4;font-size:30px;display:flex;align-items:center;justify-content:center;"
    "cursor:pointer;z-index:100000;user-select:none;transition:background .15s';"
    "cl.onmouseenter=function(){this.style.background='rgba(243,139,168,0.35)';this.style.color='#fff'};"
    "cl.onmouseleave=function(){this.style.background='rgba(49,50,68,0.9)';this.style.color='#cdd6f4'};"
    "cl.onclick=function(e){e.stopPropagation();o.remove()};"
    "o.onclick=function(){o.remove()};"
    "o.appendChild(cl);o.appendChild(im);"
    "document.body.appendChild(o);"
    "var ek=function(e){if(e.key==='Escape'){o.remove();document.removeEventListener('keydown',ek)}};"
    "document.addEventListener('keydown',ek);"
)

_LIGHTBOX_JS = "() => {}"  # kept for gr.Blocks(js=) param; logic now lives in inline onclick

def _build_html_cards(items, is_recognized):
    if not items:
        msg = 'No recognized plates yet...' if is_recognized else 'No unrecognized plates yet...'
        return f'{_CARD_STYLE}<div class="anpr-empty"><div style="font-size:36px;opacity:.2">{"LP" if is_recognized else "?"}</div>{msg}</div>'

    unrec_cls   = '' if is_recognized else ' unrec'
    plate_color = '#a6e3a1' if is_recognized else '#f38ba8'

    cards = []
    for entry in reversed(items):
        frame_b64_thumb = to_b64(entry['frame_rgb'], max_w=360, max_h=210) if entry.get('frame_rgb') is not None else ''
        frame_b64_full  = to_b64(entry['frame_rgb'], max_w=960, max_h=540) if entry.get('frame_rgb') is not None else ''
        crop_b64        = to_b64(entry['crop_rgb'],  max_w=240, max_h=90)  if entry.get('crop_rgb')  is not None else ''

        thumb_src = f"data:image/jpeg;base64,{frame_b64_thumb}"
        full_src  = f"data:image/jpeg;base64,{frame_b64_full}"
        crop_src  = f"data:image/jpeg;base64,{crop_b64}"

        plate_label = entry.get('plate', '—') if is_recognized else '— Unrecognized'
        conf_val    = entry.get('conf', '–')
        ts_val      = entry.get('timestamp', '–')
        tid_val     = entry.get('track_id', '–')

        # Frame block — onclick creates self-contained lightbox (no external JS needed)
        if frame_b64_thumb:
            frame_html = (
                f'<div class="frame-wrap" data-full="{full_src}" onclick="{_ZOOM_JS}">'
                f'<img src="{thumb_src}">'
                f'<div class="zoom-overlay"><span class="zoom-hint-text">click to enlarge</span></div>'
                f'</div>'
            )
        else:
            frame_html = '<div style="height:120px;background:#11111b;display:flex;align-items:center;justify-content:center;color:#45475a;font-size:12px">No frame</div>'

        # Crop block — same inline lightbox
        if crop_b64:
            crop_html = (
                f'<div class="crop-wrap" data-full="{crop_src}" onclick="{_ZOOM_JS}">'
                f'<img src="{crop_src}">'
                f'</div>'
            )
        else:
            crop_html = ''

        cards.append(f'''
        <div class="anpr-card{unrec_cls}">
          <div class="anpr-card-header{unrec_cls}">
            <span class="plate-num{unrec_cls}" style="color:{plate_color}">{plate_label}</span>
            <span class="conf-pill">conf&nbsp;{conf_val}</span>
          </div>
          {frame_html}
          <div class="anpr-card-footer">
            {crop_html}
            <div class="anpr-meta">
              <div class="meta-row">
                <span class="meta-key">Time</span>
                <span class="meta-val ts-val">{ts_val}</span>
              </div>
              <div class="meta-row">
                <span class="meta-key">ID</span>
                <span class="meta-val id-val">{tid_val}</span>
              </div>
            </div>
          </div>
        </div>''')

    return f'{_CARD_STYLE}<div style="overflow-y:auto;max-height:700px"><div class="anpr-grid">{"".join(cards)}</div></div>'

def _build_image_results_html(plates):
    if not plates:
        return f'{_CARD_STYLE}<div class="anpr-empty"><div style="font-size:36px;opacity:.2">?</div>No plates detected in this image</div>'

    cards = []
    for p in plates:
        crop_b64      = to_b64(p['crop_rgb'], max_w=400, max_h=140) if p.get('crop_rgb') is not None else ''
        crop_full_b64 = to_b64(p['crop_rgb'], max_w=900, max_h=320) if p.get('crop_rgb') is not None else ''
        crop_src      = f"data:image/jpeg;base64,{crop_b64}"
        full_src      = f"data:image/jpeg;base64,{crop_full_b64}"

        is_rec      = p['recognized']
        ocr_raw     = p.get('ocr_raw', '')
        plate_label = p['plate'] if is_rec else 'Unreadable'
        plate_color = '#a6e3a1' if is_rec else '#f38ba8'
        accent      = '#a6e3a1' if is_rec else '#f38ba8'
        unrec_cls   = '' if is_rec else ' unrec'
        badge_bg    = 'rgba(166,227,161,0.12)' if is_rec else 'rgba(243,139,168,0.10)'

        # For unreadable plates: show the raw OCR text underneath
        ocr_line = ''
        if not is_rec and ocr_raw:
            ocr_line = (
                f'<div style="padding:6px 12px 0;font-family:monospace;font-size:11px;color:#6c7086">'
                f'OCR read: <span style="color:#fab387;letter-spacing:1.5px;font-size:13px;font-weight:700">{ocr_raw}</span>'
                f'</div>'
            )
        elif not is_rec:
            ocr_line = '<div style="padding:6px 12px 0;font-family:monospace;font-size:11px;color:#45475a">No text extracted (blurry or undetected)</div>'

        crop_html = (
            f'<div class="crop-wrap" style="height:90px;width:100%;border-radius:8px" '
            f'data-full="{full_src}" onclick="{_ZOOM_JS}">'
            f'<img src="{crop_src}" style="width:100%;height:90px;object-fit:contain;background:#11111b;border-radius:7px">'
            f'</div>'
        ) if crop_b64 else ''

        cards.append(f'''
        <div class="anpr-card{unrec_cls}" style="min-width:260px">
          <div class="anpr-card-header{unrec_cls}" style="background:{badge_bg}">
            <span class="plate-num{unrec_cls}" style="color:{plate_color};font-size:16px;letter-spacing:2px">{plate_label}</span>
            <span class="conf-pill" style="border-color:{accent}33;color:{accent}">conf&nbsp;{p["conf"]}</span>
          </div>
          {ocr_line}
          <div style="padding:10px 12px">{crop_html}</div>
        </div>''')

    n    = len(plates)
    nrec = sum(1 for p in plates if p['recognized'])
    summary = (
        f'<div style="padding:10px 18px 6px;font-family:monospace;font-size:12px;color:#6c7086">'
        f'Found <span style="color:#cdd6f4;font-weight:700">{n}</span> plate{"s" if n!=1 else ""}'
        f'&nbsp;&nbsp;·&nbsp;&nbsp;<span style="color:#a6e3a1;font-weight:700">{nrec}</span> recognized'
        f'&nbsp;&nbsp;·&nbsp;&nbsp;<span style="color:#f38ba8">{n-nrec}</span> unreadable</div>'
    )
    return f'{_CARD_STYLE}{summary}<div style="overflow-x:auto;padding:6px 12px 14px"><div class="anpr-grid" style="grid-template-columns:repeat(auto-fill,minmax(260px,1fr))">{chr(10).join(cards)}</div></div>'

def get_recognized_html():
    with _lock:
        items = list(_state['recognized'])
    return _build_html_cards(items, is_recognized=True)

def get_unrecognized_html():
    with _lock:
        items = list(_state['unrecognized'])
    return _build_html_cards(items, is_recognized=False)

def get_output_file():
    with _lock:
        done = _state['done']
        path = _state['output_path']
    if done and path and os.path.exists(path):
        return path
    return None

def get_video_btn_update():
    with _lock:
        done = _state['done']
        path = _state['output_path']
    if done and path and os.path.exists(path):
        return gr.update(visible=True)
    return gr.update(visible=False)

def analyze_image(img_rgb):
    _empty = f'{_CARD_STYLE}<div class="anpr-empty"><div style="font-size:36px;opacity:.2">IMG</div>Upload an image to analyze</div>'
    if img_rgb is None:
        return None, _empty
    annotated_rgb, plates = process_single_image(img_rgb)
    return annotated_rgb, _build_image_results_html(plates)


_processing = False

def start_processing(file_obj):
    global INPUT_VIDEO, OUTPUT_VIDEO, _processing
    if file_obj is None:
        return "Please upload a video file first."
    if _processing:
        return "Already processing a video. Please wait..."

    video_path = file_obj.name if hasattr(file_obj, 'name') else str(file_obj)
    INPUT_VIDEO = video_path

    base = os.path.splitext(os.path.basename(video_path))[0]
    OUTPUT_VIDEO = os.path.join(
        os.path.dirname(os.path.abspath(__file__)),
        f"{base}_annotated_hf.mp4"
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
    t = threading.Thread(target=process_video, daemon=True)
    t.start()
    return f"Started: {os.path.basename(video_path)}"


def build_ui():
    _CSS = """
/* ── Global ───────────────────────────────────────────────── */
body, .gradio-container, .main { background:#0d0d1a !important; }
.gradio-container { max-width:1440px !important; font-family:'Inter','Segoe UI',sans-serif !important; }
footer { display:none !important; }

/* ── Panel / block backgrounds ───────────────────────────── */
.gr-block, .gr-box, .block, .panel { background:#13131f !important; border:1px solid #1e1e2e !important; border-radius:12px !important; }

/* ── Labels ──────────────────────────────────────────────── */
label > span, .label-wrap span { color:#6c7086 !important; font-family:'Courier New',monospace !important; font-size:11px !important; letter-spacing:.5px !important; text-transform:uppercase !important; }

/* ── Text inputs ─────────────────────────────────────────── */
input[type=text], textarea, .gr-text-input { background:#181825 !important; border:1px solid #313244 !important; color:#cdd6f4 !important; border-radius:8px !important; font-family:'Courier New',monospace !important; }
input[type=text]:focus, textarea:focus { border-color:#89b4fa !important; box-shadow:0 0 0 3px rgba(137,180,250,.15) !important; }

/* ── File upload ─────────────────────────────────────────── */
.upload-container, [data-testid="file"], .file-preview { background:#181825 !important; border:1.5px dashed #313244 !important; border-radius:12px !important; transition:border-color .2s !important; }
.upload-container:hover, [data-testid="file"]:hover { border-color:#89b4fa !important; }

/* ── Image component ─────────────────────────────────────── */
.gr-image, [data-testid="image"] { background:#11111b !important; border:1px solid #1e1e2e !important; border-radius:12px !important; }

/* ── Video component ─────────────────────────────────────── */
video { border-radius:10px !important; }
.video-container { background:#11111b !important; border:1px solid #1e1e2e !important; border-radius:12px !important; }

/* ── Buttons ─────────────────────────────────────────────── */
.gr-button { border-radius:9px !important; font-family:'Courier New',monospace !important; font-weight:700 !important; letter-spacing:.4px !important; transition:all .18s !important; cursor:pointer !important; }
.gr-button-primary { background:linear-gradient(135deg,#a6e3a1 0%,#94e2d5 100%) !important; color:#1e1e2e !important; border:none !important; box-shadow:0 2px 12px rgba(166,227,161,.25) !important; }
.gr-button-primary:hover { opacity:.88 !important; transform:translateY(-1px) !important; box-shadow:0 5px 20px rgba(166,227,161,.35) !important; }
.gr-button-secondary { background:#1e1e2e !important; color:#89b4fa !important; border:1px solid #313244 !important; }
.gr-button-secondary:hover { background:#313244 !important; border-color:#89b4fa !important; }

/* ── Top-level tabs ──────────────────────────────────────── */
.tab-nav { background:#0d0d1a !important; border-bottom:2px solid #1e1e2e !important; padding:0 8px !important; margin-bottom:0 !important; }
.tab-nav button { font-family:'Courier New',monospace !important; font-size:12px !important; font-weight:700 !important; letter-spacing:.6px !important; text-transform:uppercase !important; color:#45475a !important; padding:13px 22px !important; border-radius:0 !important; border-bottom:2px solid transparent !important; margin-bottom:-2px !important; transition:color .18s,border-color .18s !important; background:transparent !important; }
.tab-nav button.selected { color:#a6e3a1 !important; border-bottom-color:#a6e3a1 !important; }
.tab-nav button:hover:not(.selected) { color:#cdd6f4 !important; border-bottom-color:#45475a !important; }

/* ── Inner result tabs ───────────────────────────────────── */
.tabs .tab-nav button { text-transform:none !important; font-size:12px !important; padding:10px 18px !important; color:#585b70 !important; }
.tabs .tab-nav button.selected { color:#89b4fa !important; border-bottom-color:#89b4fa !important; }

/* ── Scrollbar ───────────────────────────────────────────── */
::-webkit-scrollbar { width:6px; height:6px; }
::-webkit-scrollbar-track { background:#0d0d1a; }
::-webkit-scrollbar-thumb { background:#313244; border-radius:3px; }
::-webkit-scrollbar-thumb:hover { background:#45475a; }
"""

    _HEADER = """
<div style="display:flex;align-items:center;justify-content:space-between;padding:20px 4px 16px;border-bottom:1px solid #1e1e2e;margin-bottom:8px">
  <div>
    <div style="display:flex;align-items:center;gap:12px">
      <div style="width:36px;height:36px;border-radius:8px;background:linear-gradient(135deg,#a6e3a1,#94e2d5);display:flex;align-items:center;justify-content:center;font-size:20px;font-weight:900;color:#1e1e2e;font-family:monospace">A</div>
      <div>
        <div style="font-size:22px;font-weight:800;color:#cdd6f4;letter-spacing:.5px;font-family:'Courier New',monospace;line-height:1">ANPR Monitor</div>
        <div style="font-size:10px;color:#45475a;margin-top:3px;font-family:monospace;letter-spacing:.4px">AUTOMATIC NUMBER PLATE RECOGNITION</div>
      </div>
    </div>
  </div>
  <div style="text-align:right;font-family:monospace;font-size:10px;color:#313244;line-height:1.8">
    <div style="color:#45475a">Detection &nbsp;·&nbsp; <span style="color:#89b4fa">morsetechlab/yolov11-license-plate-detection</span></div>
    <div style="color:#45475a">OCR &nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;·&nbsp; <span style="color:#cba6f7">PaddleOCR (custom)</span></div>
  </div>
</div>
"""

    _EMPTY_REC   = f'{_CARD_STYLE}<div class="anpr-empty"><div style="font-size:40px;opacity:.15">LP</div>No recognized plates yet...</div>'
    _EMPTY_UNREC = f'{_CARD_STYLE}<div class="anpr-empty"><div style="font-size:40px;opacity:.15">?</div>No unrecognized plates yet...</div>'
    _EMPTY_IMG   = f'{_CARD_STYLE}<div class="anpr-empty"><div style="font-size:40px;opacity:.15">IMG</div>Upload an image and click Analyze</div>'

    with gr.Blocks(title="ANPR Monitor", css=_CSS, js=_LIGHTBOX_JS) as demo:

        gr.HTML(_HEADER)

        # ── Top-level mode tabs ───────────────────────────────────────────────
        with gr.Tabs():

            # ══════════════════════════════════════════════════════════════════
            # VIDEO MODE
            # ══════════════════════════════════════════════════════════════════
            with gr.Tab("Video Processing"):

                with gr.Row(equal_height=False):
                    # Left column — upload + controls
                    with gr.Column(scale=5):
                        file_upload = gr.File(
                            label="Upload Video File",
                            file_types=[".mp4", ".avi", ".flv", ".mkv", ".mov"],
                            file_count="single",
                        )
                    # Right column — action + status
                    with gr.Column(scale=3):
                        start_btn = gr.Button(
                            "Start Processing",
                            variant="primary",
                            size="lg",
                        )
                        upload_status = gr.Textbox(
                            label="Status",
                            interactive=False,
                            lines=3,
                            placeholder="Ready — upload a video and click Start",
                        )

                start_btn.click(fn=start_processing, inputs=file_upload, outputs=upload_status)

                # Stats bar
                stats_html = gr.HTML(
                    value='<div style="padding:10px 4px;color:#45475a;font-family:monospace;font-size:12px">Waiting for video...</div>'
                )

                # Output video — revealed only when done
                show_video_btn = gr.Button(
                    "Show Annotated Output Video",
                    variant="secondary",
                    visible=False,
                )
                with gr.Row(visible=False) as video_row:
                    download_video = gr.Video(
                        label="Annotated Output Video",
                        interactive=False,
                    )
                show_video_btn.click(fn=lambda: gr.update(visible=True), outputs=video_row)

                gr.HTML('<div style="height:1px;background:#1e1e2e;margin:16px 0 8px"></div>')

                # Results tabs
                with gr.Tabs():
                    with gr.Tab("Recognized Plates"):
                        rec_html = gr.HTML(value=_EMPTY_REC)
                    with gr.Tab("Unrecognized Plates"):
                        unrec_html = gr.HTML(value=_EMPTY_UNREC)

                # 1-second polling timer
                timer = gr.Timer(value=1.0)
                timer.tick(fn=get_stats,             outputs=stats_html)
                timer.tick(fn=get_recognized_html,   outputs=rec_html)
                timer.tick(fn=get_unrecognized_html, outputs=unrec_html)
                timer.tick(fn=get_output_file,       outputs=download_video)
                timer.tick(fn=get_video_btn_update,  outputs=show_video_btn)

            # ══════════════════════════════════════════════════════════════════
            # IMAGE MODE
            # ══════════════════════════════════════════════════════════════════
            with gr.Tab("Image Analysis"):

                gr.HTML(
                    '<div style="padding:10px 4px 14px;font-family:monospace;font-size:12px;color:#45475a">'
                    'Upload a single image → run detection + OCR → see detected plates below.'
                    '</div>'
                )

                with gr.Row(equal_height=False):
                    # Left — input
                    with gr.Column(scale=1):
                        img_upload = gr.Image(
                            label="Input Image",
                            type="numpy",
                            sources=["upload", "clipboard"],
                        )
                        analyze_btn = gr.Button(
                            "Analyze Plates",
                            variant="primary",
                            size="lg",
                        )

                    # Right — annotated output
                    with gr.Column(scale=1):
                        annotated_out = gr.Image(
                            label="Detection Result",
                            interactive=False,
                            type="numpy",
                        )

                gr.HTML('<div style="height:1px;background:#1e1e2e;margin:8px 0 12px"></div>')

                img_plates_html = gr.HTML(value=_EMPTY_IMG)

                analyze_btn.click(
                    fn=analyze_image,
                    inputs=img_upload,
                    outputs=[annotated_out, img_plates_html],
                )

    return demo


# ── Entry Point ───────────────────────────────────────────────────────────────

if __name__ == "__main__":
    ui = build_ui()
    ui.launch(server_name="0.0.0.0", server_port=7860, share=True)
