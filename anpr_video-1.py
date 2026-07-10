import cv2
import os
import csv
import numpy as np
from datetime import datetime
from dotenv import load_dotenv
from ultralytics import YOLO
from paddleocr import PaddleOCR
from collections import Counter

load_dotenv()

# ── Configuration ─────────────────────────────────────────────────────────────

INPUT_VIDEO  = os.getenv("INPUT_VIDEO", "")
OUTPUT_VIDEO = os.getenv("OUTPUT_VIDEO", "output_video1.mp4")
SAVE_DIR     = os.getenv("SAVE_DIR",    "plate_detections_v1")
CROP_DIR     = os.getenv("CROP_DIR",    "plate_crops_v1")
CSV_FILE     = os.getenv("CSV_FILE",    "detected_plates_v1.csv")

YOLO_MODEL    = os.getenv("YOLO_MODEL",    "best2.pt")
OCR_REC_MODEL = os.getenv("OCR_REC_MODEL", "")
OCR_DET_MODEL = os.getenv("OCR_DET_MODEL", "")

DISPLAY_LIVE      = os.getenv("DISPLAY_LIVE", "False").lower() == "true"
LOOP_VIDEO        = os.getenv("LOOP_VIDEO",   "False").lower() == "true"

YOLO_CONF         = float(os.getenv("YOLO_CONF",         "0.3"))
YOLO_IOU          = float(os.getenv("YOLO_IOU",          "0.5"))
ASPECT_MIN        = float(os.getenv("ASPECT_MIN",        "1.2"))
ASPECT_MAX        = float(os.getenv("ASPECT_MAX",        "7.0"))
MAX_BOX_AREA_FRAC = float(os.getenv("MAX_BOX_AREA_FRAC", "0.15"))
OCR_VOTE_FRAMES   = int(os.getenv("OCR_VOTE_FRAMES",     "5"))
BLUR_THRESHOLD    = int(os.getenv("BLUR_THRESHOLD",      "50"))
STALE_FRAMES      = int(os.getenv("STALE_FRAMES",        "90"))

os.makedirs(SAVE_DIR, exist_ok=True)
os.makedirs(CROP_DIR, exist_ok=True)

# ── Model Initialization ───────────────────────────────────────────────────────

print("Loading YOLO model...")
model = YOLO(YOLO_MODEL).to('cuda')

print("Loading PaddleOCR...")
ocr = PaddleOCR(
    rec_model_dir=OCR_REC_MODEL,
    det_model_dir=OCR_DET_MODEL,
    use_angle_cls=True,
    lang='en',
    use_gpu=True,
)

# ── Global State ──────────────────────────────────────────────────────────────

unique_plates = set()

# ── OCR Character Correction ──────────────────────────────────────────────────

# Common OCR misreads on number plates
_DIGIT_FIXES  = {'O': '0', 'I': '1', 'l': '1', 'S': '5', 'B': '8', 'G': '6', 'Z': '2'}
_ALPHA_FIXES  = {'0': 'O', '1': 'I', '5': 'S', '8': 'B'}

def correct_plate_chars(text):
    """
    Indian plates follow: SS DD AA NNNN
    (2 alpha state) (2 digit RTO) (1-3 alpha series) (4 digit number)
    Apply digit/alpha fixes based on expected position.
    """
    t = text.upper().replace(' ', '').replace('-', '').replace('.', '')
    if len(t) < 6:
        return text.upper()

    result = list(t)
    # positions 0-1: state code → must be alpha
    for i in range(min(2, len(result))):
        if result[i] in _ALPHA_FIXES:
            result[i] = _ALPHA_FIXES[result[i]]
    # positions 2-3: RTO district → must be digits
    for i in range(2, min(4, len(result))):
        if result[i] in _DIGIT_FIXES:
            result[i] = _DIGIT_FIXES[result[i]]
    # last 4 chars: serial number → must be digits
    for i in range(max(0, len(result) - 4), len(result)):
        if result[i] in _DIGIT_FIXES:
            result[i] = _DIGIT_FIXES[result[i]]
    # middle section (series letters): must be alpha
    for i in range(4, max(4, len(result) - 4)):
        if result[i] in _ALPHA_FIXES:
            result[i] = _ALPHA_FIXES[result[i]]

    return ''.join(result)


# ── Plate Format Validator ────────────────────────────────────────────────────

VALID_STATES = {
    'MH','PB','GJ','RJ','AN','AP','AR','AS','BH','BR','CH','CG','DD','GL',
    'GA','HR','HP','JK','JH','KA','KL','LA','LD','MP','MN','ML','MZ','NL',
    'OD','PY','SK','TN','TS','TR','UP','UK','WB','TG',
}

def is_valid_plate(text):
    if not text:
        return False
    num_alpha    = sum(c.isalpha() for c in text)
    num_digit    = sum(c.isdigit() for c in text)
    num_dash_dot = text.count('-') + text.count('.')
    return (
        10 <= len(text) <= 14
        and text[:2] in VALID_STATES
        and num_alpha >= 4
        and num_digit >= 6
        and num_alpha + num_digit + num_dash_dot == len(text)
    )


# ── Image Preprocessing for OCR ───────────────────────────────────────────────

def preprocess_plate(crop):
    """Enhance plate crop: grayscale → CLAHE → 2x upscale → sharpen."""
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)

    # Contrast Limited Adaptive Histogram Equalization
    clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(4, 4))
    gray  = clahe.apply(gray)

    # Upscale 2x for better OCR
    gray = cv2.resize(gray, (gray.shape[1] * 2, gray.shape[0] * 2),
                      interpolation=cv2.INTER_CUBIC)

    # Sharpening kernel
    kernel = np.array([[0, -1, 0], [-1, 5, -1], [0, -1, 0]])
    gray   = cv2.filter2D(gray, -1, kernel)

    # Convert back to BGR for PaddleOCR
    return cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)


def is_blurry(crop, threshold=BLUR_THRESHOLD):
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    return cv2.Laplacian(gray, cv2.CV_64F).var() < threshold


# ── Drawing Helpers ───────────────────────────────────────────────────────────

def draw_hud_corners(img, box, color, thickness=3, length=30):
    x1, y1, x2, y2 = box
    for pt, dx, dy in [
        ((x1, y1), +length, +length),
        ((x2, y1), -length, +length),
        ((x1, y2), +length, -length),
        ((x2, y2), -length, -length),
    ]:
        px, py = pt
        cv2.line(img, pt, (px + dx, py),      color, thickness)
        cv2.line(img, pt, (px,      py + dy), color, thickness)


def draw_label_badge(img, x, y, text, color):
    font  = cv2.FONT_HERSHEY_DUPLEX
    scale = 0.65
    thick = 1
    (tw, th), bl = cv2.getTextSize(text, font, scale, thick)
    pad  = 8
    bx1  = max(x, 0)
    by1  = max(y - th - bl - pad * 2, 0)
    bx2  = bx1 + tw + pad * 2
    by2  = by1 + th + bl + pad * 2

    overlay = img.copy()
    cv2.rectangle(overlay, (bx1, by1), (bx2, by2), (15, 15, 15), -1)
    cv2.addWeighted(overlay, 0.75, img, 0.25, 0, img)
    cv2.line(img, (bx1, by1), (bx1, by2), color, 3)
    cv2.putText(img, text, (bx1 + pad, by2 - pad),
                font, scale, (255, 255, 255), thick, cv2.LINE_AA)


def draw_dashboard(img, n_detected, n_unique, frame_no, total_frames):
    h, w   = img.shape[:2]
    pw, ph = 370, 90
    px, py = w - pw - 15, 15

    overlay = img.copy()
    cv2.rectangle(overlay, (px, py), (px + pw, py + ph), (10, 10, 12), -1)
    cv2.addWeighted(overlay, 0.82, img, 0.18, 0, img)

    accent = (0, 255, 150) if n_detected > 0 else (160, 160, 160)
    cv2.line(img, (px, py),      (px, py + ph),      accent, 3)
    cv2.line(img, (px, py),      (px + pw, py),       accent, 2)
    cv2.line(img, (px, py + ph), (px + pw, py + ph),  accent, 1)

    cv2.putText(img, "ANPR MONITOR",
                (px + 12, py + 26), cv2.FONT_HERSHEY_SIMPLEX,
                0.6, (255, 255, 255), 1, cv2.LINE_AA)
    cv2.putText(img, f"DETECTED: {n_detected}   UNIQUE: {n_unique}",
                (px + 12, py + 52), cv2.FONT_HERSHEY_SIMPLEX,
                0.42, (160, 160, 160), 1, cv2.LINE_AA)

    # Timestamp overlay
    ts = datetime.now().strftime("%Y-%m-%d  %H:%M:%S")
    cv2.putText(img, ts,
                (px + 12, py + 76), cv2.FONT_HERSHEY_SIMPLEX,
                0.38, (100, 200, 255), 1, cv2.LINE_AA)

    # Progress bar at very bottom
    bar_y = h - 8
    cv2.rectangle(img, (0, bar_y), (w, h), (30, 30, 30), -1)
    if total_frames > 0:
        filled = int(w * frame_no / total_frames)
        cv2.rectangle(img, (0, bar_y), (filled, h), accent, -1)


# ── CSV / Snapshot Helpers ────────────────────────────────────────────────────

def append_to_csv(plate, track_id, frame_no, conf):
    with open(CSV_FILE, 'a', newline='', encoding='utf-8') as f:
        csv.writer(f).writerow([
            plate,
            datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
            track_id,
            frame_no,
            f"{conf:.2f}",
        ])


def save_snapshots(frame, crop, plate_text, track_id):
    ts       = datetime.now().strftime('%Y%m%d_%H%M%S')
    base     = f"{plate_text}_{ts}_ID{track_id}"
    cv2.imwrite(os.path.join(SAVE_DIR, base + "_full.jpg"), frame)
    cv2.imwrite(os.path.join(CROP_DIR, base + "_crop.jpg"), crop)
    print(f"  Saved  {base}")


# ── Main Processing ───────────────────────────────────────────────────────────

def run():
    cap = cv2.VideoCapture(INPUT_VIDEO)
    if not cap.isOpened():
        print(f"Cannot open: {INPUT_VIDEO}")
        return

    src_w   = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    src_h   = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    src_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total   = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    print(f"Input  : {INPUT_VIDEO}  {src_w}x{src_h} @ {src_fps:.1f} fps  ({total} frames)")

    writer = cv2.VideoWriter(
        OUTPUT_VIDEO,
        cv2.VideoWriter_fourcc(*'mp4v'),
        src_fps,
        (src_w, src_h),
    )
    print(f"Output : {OUTPUT_VIDEO}\n")

    # Write CSV header
    with open(CSV_FILE, 'w', newline='', encoding='utf-8') as f:
        csv.writer(f).writerow(['plate', 'timestamp', 'track_id', 'frame_no', 'yolo_conf'])

    # ── Per-session state ─────────────────────────────────────────────────────
    confirmed_plates  = {}   # track_id → confirmed plate text
    ocr_vote_pool     = {}   # track_id → list of raw OCR strings (for voting)
    box_history       = {}   # track_id → list of recent box areas
    last_seen_frame   = {}   # track_id → last frame it appeared in
    track_conf        = {}   # track_id → YOLO confidence
    current_dets      = []
    frame_count       = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            if LOOP_VIDEO:
                cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                continue
            break

        frame_count += 1
        if frame_count % 100 == 0:
            print(f"  Frame {frame_count}/{total}  unique: {len(unique_plates)}")

        # ── Stale track cleanup ───────────────────────────────────────────────
        stale = [tid for tid, lf in last_seen_frame.items()
                 if frame_count - lf > STALE_FRAMES]
        for tid in stale:
            confirmed_plates.pop(tid, None)
            ocr_vote_pool.pop(tid, None)
            box_history.pop(tid, None)
            last_seen_frame.pop(tid, None)
            track_conf.pop(tid, None)

        # ── YOLO on EVERY frame ───────────────────────────────────────────────
        results  = model.track(frame, persist=True, verbose=False,
                               conf=YOLO_CONF, iou=YOLO_IOU)
        new_dets = []

        if results and results[0].boxes is not None:
            frame_area = src_w * src_h

            for box in results[0].boxes:
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                track_id = int(box.id[0]) if box.id is not None else None
                conf_val = float(box.conf[0])

                bw, bh   = x2 - x1, y2 - y1
                box_area = bw * bh

                # ── Geometric filters ─────────────────────────────────────────
                if box_area > frame_area * MAX_BOX_AREA_FRAC:
                    continue
                aspect = bw / bh if bh > 0 else 0
                if not (ASPECT_MIN <= aspect <= ASPECT_MAX):
                    continue

                # ── Stability filter ──────────────────────────────────────────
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

                recognized = confirmed_plates.get(track_id) if track_id is not None else None

                # ── OCR (every 3rd frame only) ────────────────────────────────
                if recognized is None and frame_count % 3 == 0:
                    crop = frame[y1:y2, x1:x2]
                    ch, cw = crop.shape[:2]

                    if cw < 20 or ch < 8:        # too small to read
                        continue
                    if cw > 500 or ch > 250:      # unrealistically large
                        continue
                    if is_blurry(crop):           # too blurry → skip
                        new_dets.append({
                            'box': (x1, y1, x2, y2), 'conf': conf_val,
                            'label': f"ID:{track_id} [blur]",
                            'color': (80, 80, 80),
                        })
                        continue

                    # Preprocess: CLAHE + upscale + sharpen
                    enhanced = preprocess_plate(crop)

                    raw_text = ''
                    ocr_result = ocr.ocr(enhanced, cls=True)
                    if ocr_result and ocr_result[0]:
                        for line in ocr_result:
                            for word_info in line:
                                raw_text += word_info[1][0]

                    raw_text = raw_text.strip().upper()

                    if raw_text and track_id is not None:
                        # Accumulate votes
                        pool = ocr_vote_pool.setdefault(track_id, [])
                        pool.append(raw_text)
                        ocr_vote_pool[track_id] = pool[-OCR_VOTE_FRAMES:]

                        # Once we have enough votes, pick the most common result
                        if len(pool) >= 2:
                            best_raw, _ = Counter(pool).most_common(1)[0]
                            corrected   = correct_plate_chars(best_raw)

                            if is_valid_plate(corrected):
                                recognized = corrected
                                confirmed_plates[track_id] = recognized
                                print(f"\n  Plate: {recognized}  conf:{conf_val:.2f}  track:{track_id}")

                                if recognized not in unique_plates:
                                    unique_plates.add(recognized)

                                    # Annotated full-frame snapshot
                                    snap = frame.copy()
                                    draw_hud_corners(snap, (x1, y1, x2, y2),
                                                     (0, 255, 120), thickness=4, length=40)
                                    ov = snap.copy()
                                    cv2.rectangle(ov, (x1, y1), (x2, y2), (0, 255, 120), -1)
                                    cv2.addWeighted(ov, 0.15, snap, 0.85, 0, snap)
                                    draw_label_badge(snap, x1, y1, recognized, (0, 255, 120))

                                    save_snapshots(snap, crop, recognized, track_id)
                                    append_to_csv(recognized, track_id, frame_count, conf_val)

                # ── Build detection entry ─────────────────────────────────────
                if recognized:
                    label = f"{recognized}  [{conf_val:.2f}]"
                    color = (0, 255, 0)        # green = confirmed
                elif track_id is not None and track_id in ocr_vote_pool:
                    votes = len(ocr_vote_pool[track_id])
                    label = f"ID:{track_id} voting {votes}/{OCR_VOTE_FRAMES}"
                    color = (0, 200, 255)      # yellow = accumulating votes
                else:
                    label = f"ID:{track_id}  [{conf_val:.2f}]" if track_id else "Plate"
                    color = (0, 0, 255)        # red = searching

                new_dets.append({
                    'box': (x1, y1, x2, y2),
                    'conf': conf_val,
                    'label': label,
                    'color': color,
                })

        current_dets = new_dets

        # ── Draw all detections on every frame ────────────────────────────────
        for det in current_dets:
            x1, y1, x2, y2 = det['box']
            color = det['color']
            label = det['label']

            ov = frame.copy()
            cv2.rectangle(ov, (x1, y1), (x2, y2), color, -1)
            cv2.addWeighted(ov, 0.12, frame, 0.88, 0, frame)

            L = max(10, int(min(x2 - x1, y2 - y1) * 0.25))
            draw_hud_corners(frame, (x1, y1, x2, y2), color, thickness=3, length=L)
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 1)
            draw_label_badge(frame, x1, y1, label, color)

        # ── Dashboard + progress bar ──────────────────────────────────────────
        draw_dashboard(frame, len(current_dets), len(unique_plates), frame_count, total)

        writer.write(frame)

        if DISPLAY_LIVE:
            cv2.imshow("ANPR v1", frame)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                print("Stopped by user.")
                break

    cap.release()
    writer.release()
    if DISPLAY_LIVE:
        cv2.destroyAllWindows()

    print(f"\nDone.")
    print(f"Output video : {OUTPUT_VIDEO}")
    print(f"Snapshots    : {SAVE_DIR}/  and  {CROP_DIR}/")
    print(f"CSV log      : {CSV_FILE}")
    print(f"Unique plates detected: {len(unique_plates)}")
    for p in sorted(unique_plates):
        print(f"  {p}")


if __name__ == "__main__":
    run()
