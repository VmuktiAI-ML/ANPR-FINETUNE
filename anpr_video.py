import cv2
import os
import csv
from datetime import datetime
from dotenv import load_dotenv
from ultralytics import YOLO
from paddleocr import PaddleOCR

load_dotenv()

# ── Configuration ─────────────────────────────────────────────────────────────

INPUT_VIDEO  = os.getenv("INPUT_VIDEO",  "")
OUTPUT_VIDEO = os.getenv("OUTPUT_VIDEO", "output_anpr.mp4")
SAVE_DIR     = os.getenv("SAVE_DIR",     "plate_detections-1")
CSV_FILE     = os.getenv("CSV_FILE",     "detected_plates.csv")

YOLO_MODEL    = os.getenv("YOLO_MODEL",    "best2.pt")
OCR_REC_MODEL = os.getenv("OCR_REC_MODEL", "")
OCR_DET_MODEL = os.getenv("OCR_DET_MODEL", "")

DISPLAY_LIVE  = os.getenv("DISPLAY_LIVE", "False").lower() == "true"
LOOP_VIDEO    = os.getenv("LOOP_VIDEO",   "False").lower() == "true"

os.makedirs(SAVE_DIR, exist_ok=True)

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

# ── State ─────────────────────────────────────────────────────────────────────

unique_plates = set()

# ── Helpers ───────────────────────────────────────────────────────────────────

def contains_license_plate_format(text):
    if not text:
        return False
    num_alpha     = sum(c.isalpha() for c in text)
    num_digit     = sum(c.isdigit() for c in text)
    num_dash_dot  = text.count('-') + text.count('.')
    valid_states  = {
        'MH','PB','GJ','RJ','AN','AP','AR','AS','BH','BR','CH','CG','DD','GL',
        'GA','HR','HP','JK','JH','KA','KL','LA','LD','MP','MN','ML','MZ','NL',
        'OD','PY','SK','TN','TS','TR','UP','UK','WB','TG',
    }
    return (
        10 <= len(text) <= 14
        and text[:2] in valid_states
        and num_alpha >= 4
        and num_digit >= 6
        and num_alpha + num_digit + num_dash_dot == len(text)
    )


def draw_hud_corners(img, box, color, thickness=3, length=30):
    x1, y1, x2, y2 = box
    for pt, dx, dy in [
        ((x1, y1), +length, +length),
        ((x2, y1), -length, +length),
        ((x1, y2), +length, -length),
        ((x2, y2), -length, -length),
    ]:
        px, py = pt
        cv2.line(img, pt, (px + dx, py),        color, thickness)
        cv2.line(img, pt, (px,      py + dy),   color, thickness)


def draw_label_badge(img, x, y, text, color):
    font  = cv2.FONT_HERSHEY_DUPLEX
    scale = 0.7
    thick = 1
    (tw, th), bl = cv2.getTextSize(text, font, scale, thick)
    pad = 8
    bx1, by1 = x,             y - th - bl - pad * 2
    bx2, by2 = x + tw + pad * 2, y
    # clamp so badge stays inside frame
    bx1 = max(bx1, 0)
    by1 = max(by1, 0)

    overlay = img.copy()
    cv2.rectangle(overlay, (bx1, by1), (bx2, by2), (15, 15, 15), -1)
    cv2.addWeighted(overlay, 0.75, img, 0.25, 0, img)

    cv2.line(img, (bx1, by1), (bx1, by2), color, 3)
    cv2.putText(img, text, (bx1 + pad, by2 - pad),
                font, scale, (255, 255, 255), thick, cv2.LINE_AA)


def draw_dashboard(img, n_detected, n_unique):
    h, w = img.shape[:2]
    pw, ph = 340, 72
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
                (px + 12, py + 55), cv2.FONT_HERSHEY_SIMPLEX,
                0.42, (160, 160, 160), 1, cv2.LINE_AA)


def save_plate_snapshot(frame, plate_text, track_id):
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    filename  = f"{plate_text}_{timestamp}_ID{track_id}.jpg"
    path      = os.path.join(SAVE_DIR, filename)
    cv2.imwrite(path, frame)
    print(f"  Saved snapshot → {path}")


def append_to_csv(text):
    with open(CSV_FILE, 'a', newline='', encoding='utf-8') as f:
        csv.writer(f).writerow([text, datetime.now().strftime('%Y-%m-%d %H:%M:%S')])


# ── Main Processing ───────────────────────────────────────────────────────────

def run():
    cap = cv2.VideoCapture(INPUT_VIDEO)
    if not cap.isOpened():
        print(f"Cannot open video: {INPUT_VIDEO}")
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
    print(f"Output : {OUTPUT_VIDEO}")

    # per-session tracking state
    tracked_plates  = {}   # track_id → confirmed plate text
    box_history     = {}   # track_id → list of recent box areas (stability)
    current_dets    = []   # detections to draw on every frame
    frame_count     = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            if LOOP_VIDEO:
                cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                continue
            break

        frame_count += 1
        if frame_count % 50 == 0:
            print(f"  Frame {frame_count}/{total}  unique plates so far: {len(unique_plates)}")

        # ── YOLO detection every 3rd frame ────────────────────────────────────
        if frame_count % 3 == 0:
            results = model.track(frame, persist=True, verbose=False, conf=0.3, iou=0.5)
            new_dets = []

            if results and results[0].boxes is not None:
                frame_area = frame.shape[0] * frame.shape[1]

                for box in results[0].boxes:
                    x1, y1, x2, y2 = map(int, box.xyxy[0])
                    track_id = int(box.id[0]) if box.id is not None else None

                    bw, bh   = x2 - x1, y2 - y1
                    box_area = bw * bh

                    # ── Filters ───────────────────────────────────────────────
                    if box_area > frame_area * 0.15:
                        continue

                    aspect = bw / bh if bh > 0 else 0
                    if not (1.5 <= aspect <= 6.0):
                        continue

                    # stability: skip if size varies wildly over last 5 frames
                    if track_id is not None:
                        hist = box_history.setdefault(track_id, [])
                        hist.append(box_area)
                        box_history[track_id] = hist[-5:]
                        if len(hist) >= 3:
                            variance = max(hist) / min(hist) if min(hist) > 0 else 999
                            if variance > 2.0:
                                continue

                    # ── OCR ───────────────────────────────────────────────────
                    recognized = tracked_plates.get(track_id) if track_id is not None else None

                    if recognized is None:
                        crop = frame[y1:y2, x1:x2]
                        ch, cw = crop.shape[:2]

                        if cw > 400 or ch > 200:
                            new_dets.append({
                                'box': (x1, y1, x2, y2),
                                'label': f"ID:{track_id} (too large)",
                                'color': (0, 165, 255),
                            })
                            continue

                        raw_text = ''
                        ocr_result = ocr.ocr(crop, cls=True)
                        if ocr_result and ocr_result[0]:
                            for line in ocr_result:
                                for word_info in line:
                                    raw_text += word_info[1][0]

                        raw_text = raw_text.strip().upper()

                        if contains_license_plate_format(raw_text):
                            recognized = raw_text
                            if track_id is not None:
                                tracked_plates[track_id] = recognized

                            print(f"\n  Plate: {recognized}  (track {track_id})")

                            if recognized not in unique_plates:
                                unique_plates.add(recognized)

                                # annotated snapshot
                                snap = frame.copy()
                                draw_hud_corners(snap, (x1, y1, x2, y2), (0, 255, 120), thickness=4, length=40)
                                ov = snap.copy()
                                cv2.rectangle(ov, (x1, y1), (x2, y2), (0, 255, 120), -1)
                                cv2.addWeighted(ov, 0.15, snap, 0.85, 0, snap)
                                draw_label_badge(snap, x1, y1, recognized, (0, 255, 120))
                                save_plate_snapshot(snap, recognized, track_id)
                                append_to_csv(recognized)

                    # ── Build detection entry ─────────────────────────────────
                    if recognized:
                        label = f"{recognized} (ID:{track_id})" if track_id is not None else recognized
                        color = (0, 255, 0)        # green = confirmed
                    else:
                        label = f"ID:{track_id}" if track_id is not None else "Plate"
                        color = (0, 0, 255)        # red = searching

                    new_dets.append({'box': (x1, y1, x2, y2), 'label': label, 'color': color})

            current_dets = new_dets

        # ── Draw all detections on every frame ────────────────────────────────
        for det in current_dets:
            x1, y1, x2, y2 = det['box']
            color = det['color']
            label = det['label']

            # transparent fill
            ov = frame.copy()
            cv2.rectangle(ov, (x1, y1), (x2, y2), color, -1)
            cv2.addWeighted(ov, 0.12, frame, 0.88, 0, frame)

            # HUD corners
            L = max(10, int(min(x2 - x1, y2 - y1) * 0.25))
            draw_hud_corners(frame, (x1, y1, x2, y2), color, thickness=3, length=L)
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 1)

            # label badge
            draw_label_badge(frame, x1, y1, label, color)

        # ── Dashboard ─────────────────────────────────────────────────────────
        draw_dashboard(frame, len(current_dets), len(unique_plates))

        # ── Write to output video ─────────────────────────────────────────────
        writer.write(frame)

        # ── Live preview ──────────────────────────────────────────────────────
        if DISPLAY_LIVE:
            cv2.imshow("ANPR", frame)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                print("Stopped by user.")
                break

    cap.release()
    writer.release()
    if DISPLAY_LIVE:
        cv2.destroyAllWindows()

    print(f"\nDone. Output saved to: {OUTPUT_VIDEO}")
    print(f"Total unique plates detected: {len(unique_plates)}")
    for p in sorted(unique_plates):
        print(f"  {p}")


if __name__ == "__main__":
    run()
