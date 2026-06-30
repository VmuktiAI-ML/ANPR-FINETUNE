import cv2
import os
import csv
import threading
import base64
import numpy as np
from datetime import datetime
from dotenv import load_dotenv
from ultralytics import YOLO
from paddleocr import PaddleOCR
from collections import Counter
import gradio as gr

load_dotenv()

# ── Configuration ─────────────────────────────────────────────────────────────

INPUT_VIDEO  = os.getenv("INPUT_VIDEO",  "")
OUTPUT_VIDEO = os.getenv("OUTPUT_VIDEO", "output_anpr_v3.mp4")
SAVE_DIR     = os.getenv("SAVE_DIR",     "plate_detections_v2")
CROP_DIR     = os.getenv("CROP_DIR",     "plate_crops_v2")
CSV_FILE     = os.getenv("CSV_FILE",     "detected_plates_v2.csv")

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
    'output_path':  None,   # path to the annotated output video once ready
}

unique_plates = set()

# ── Models ────────────────────────────────────────────────────────────────────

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

# ── OCR Character Correction ──────────────────────────────────────────────────

_DIGIT_FIXES = {'O': '0', 'I': '1', 'l': '1', 'S': '5', 'B': '8', 'G': '6', 'Z': '2'}
_ALPHA_FIXES = {'0': 'O', '1': 'I', '5': 'S', '8': 'B'}

def correct_plate_chars(text):
    t = text.upper().replace(' ', '').replace('-', '').replace('.', '')
    if len(t) < 6:
        return t
    result = list(t)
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

def is_valid_plate(text):
    if not text:
        return False
    na = sum(c.isalpha() for c in text)
    nd = sum(c.isdigit() for c in text)
    nx = text.count('-') + text.count('.')
    return (
        10 <= len(text) <= 14
        and text[:2] in VALID_STATES
        and na >= 4 and nd >= 6
        and na + nd + nx == len(text)
    )

# ── Pair Image Builder ───────────────────────────────────────────────────────

def make_pair(frame_rgb, crop_rgb, target_h=300):
    """Combine full frame and crop side-by-side into one image."""
    def resize_h(img, h):
        ratio = h / img.shape[0]
        return cv2.resize(img, (max(1, int(img.shape[1] * ratio)), h))

    left  = resize_h(frame_rgb, target_h)
    right = resize_h(crop_rgb,  target_h)

    # divider strip
    divider = np.full((target_h, 4, 3), (80, 80, 80), dtype=np.uint8)
    return np.concatenate([left, divider, right], axis=1)


# ── Image Preprocessing ───────────────────────────────────────────────────────

def preprocess_plate(crop):
    gray  = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(4, 4))
    gray  = clahe.apply(gray)
    gray  = cv2.resize(gray, (gray.shape[1] * 2, gray.shape[0] * 2), interpolation=cv2.INTER_CUBIC)
    kern  = np.array([[0, -1, 0], [-1, 5, -1], [0, -1, 0]])
    gray  = cv2.filter2D(gray, -1, kern)
    return cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)

def is_blurry(crop):
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    return cv2.Laplacian(gray, cv2.CV_64F).var() < BLUR_THRESHOLD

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
    cv2.putText(img, "ANPR MONITOR",         (px+12, py+26), cv2.FONT_HERSHEY_SIMPLEX, 0.6,  (255,255,255), 1, cv2.LINE_AA)
    cv2.putText(img, f"DETECTED: {n_det}   UNIQUE: {n_uniq}", (px+12, py+52), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (160,160,160), 1, cv2.LINE_AA)
    ts = datetime.now().strftime("%Y-%m-%d  %H:%M:%S")
    cv2.putText(img, ts,                     (px+12, py+76), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (100,200,255), 1, cv2.LINE_AA)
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

        # YOLO every frame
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

                recognized = confirmed_plates.get(track_id) if track_id is not None else None

                # OCR every 3rd frame
                if recognized is None and frame_count % 3 == 0:
                    crop = frame[y1:y2, x1:x2]
                    ch, cw = crop.shape[:2]
                    if cw < 20 or ch < 8 or cw > 300 or ch > 150:
                        continue
                    if is_blurry(crop):
                        new_dets.append({'box':(x1,y1,x2,y2),'conf':conf_val,
                                         'label':f"ID:{track_id} [blur]",'color':(80,80,80),
                                         'crop_rgb': cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)})
                        continue

                    enhanced = preprocess_plate(crop)
                    raw_text = ''
                    ocr_result = ocr.ocr(enhanced, cls=True)
                    if ocr_result and ocr_result[0]:
                        for line in ocr_result:
                            for word_info in line:
                                raw_text += word_info[1][0]
                    raw_text = raw_text.strip().upper()

                    if raw_text and track_id is not None:
                        pool = ocr_vote_pool.setdefault(track_id, [])
                        pool.append(raw_text)
                        ocr_vote_pool[track_id] = pool[-OCR_VOTE_FRAMES:]

                        if len(pool) >= 2:
                            best_raw, _ = Counter(pool).most_common(1)[0]
                            corrected   = correct_plate_chars(best_raw)

                            if is_valid_plate(corrected):
                                recognized = corrected
                                confirmed_plates[track_id] = recognized
                                ts_now = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
                                print(f"\n  Plate: {recognized}  conf:{conf_val:.2f}  track:{track_id}")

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
                                            'conf':      f"{conf_val:.2f}",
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

        # Push latest frame to shared state; accumulate new unrecognized detections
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
                        'frame_rgb': frame_rgb,   # full annotated frame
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
    pct = f"{100*fc/total:.1f}%" if total > 0 else "–"
    status = "Completed" if done else "Processing..."
    return f"**Status:** {status} &nbsp;|&nbsp; **Frame:** {fc}/{total} ({pct}) &nbsp;|&nbsp; **Unique Plates:** {nrec}"

def to_b64(rgb_img, max_w=320, max_h=200):
    """Resize and encode RGB numpy image to base64 JPEG string."""
    h, w = rgb_img.shape[:2]
    scale = min(max_w / w, max_h / h, 1.0)
    if scale < 1.0:
        rgb_img = cv2.resize(rgb_img, (int(w * scale), int(h * scale)))
    bgr = cv2.cvtColor(rgb_img, cv2.COLOR_RGB2BGR)
    _, buf = cv2.imencode('.jpg', bgr, [cv2.IMWRITE_JPEG_QUALITY, 80])
    return base64.b64encode(buf).decode()

_TABLE_STYLE = """
<style>
  .anpr-table { border-collapse: collapse; width: 100%; font-family: monospace; font-size: 13px; }
  .anpr-table th { background: #1e1e2e; color: #cdd6f4; padding: 8px 12px; text-align: left; position: sticky; top: 0; z-index: 1; }
  .anpr-table td { padding: 6px 10px; border-bottom: 1px solid #313244; vertical-align: middle; }
  .anpr-table tr:nth-child(even) { background: #181825; }
  .anpr-table tr:nth-child(odd)  { background: #1e1e2e; }
  .anpr-table img { border-radius: 4px; display: block; }
  .plate-text { font-size: 15px; font-weight: bold; color: #a6e3a1; letter-spacing: 1px; }
  .ts-text    { color: #89dceb; }
  .id-text    { color: #f38ba8; }
  .conf-text  { color: #fab387; }
  .anpr-zoom-btn {
    position: absolute; top: 5px; right: 5px;
    background: rgba(0,0,0,0.65); border: 1px solid rgba(255,255,255,0.2);
    color: #fff; border-radius: 4px; padding: 3px 7px;
    font-size: 15px; cursor: pointer; line-height: 1.4; z-index: 2;
  }
  .anpr-zoom-btn:hover { background: rgba(255,255,255,0.25); }
</style>
"""

# Runs once on page load via gr.Blocks(js=...) — the only reliable way to
# execute JS in Gradio (innerHTML-injected <script> tags never execute).
_LIGHTBOX_JS = """
() => {
  if (window._anprLbReady) return;
  window._anprLbReady = true;

  var lb = document.createElement('div');
  lb.style.cssText = 'display:none;position:fixed;top:0;left:0;width:100vw;height:100vh;'
    + 'background:rgba(0,0,0,0.88);z-index:99999;align-items:center;justify-content:center;cursor:zoom-out';

  var closeBtn = document.createElement('span');
  closeBtn.textContent = '×';
  closeBtn.style.cssText = 'position:fixed;top:16px;right:26px;color:#fff;font-size:42px;'
    + 'font-weight:bold;cursor:pointer;z-index:100000;line-height:1;user-select:none';
  closeBtn.onmouseenter = function(){ this.style.color='#f38ba8'; };
  closeBtn.onmouseleave = function(){ this.style.color='#fff'; };

  var lbImg = document.createElement('img');
  lbImg.style.cssText = 'max-width:92vw;max-height:92vh;border-radius:6px;'
    + 'box-shadow:0 0 40px rgba(0,0,0,0.8);cursor:default';

  lb.appendChild(closeBtn);
  lb.appendChild(lbImg);
  document.body.appendChild(lb);

  function closeLb() { lb.style.display = 'none'; lbImg.src = ''; }
  closeBtn.onclick = function(e) { e.stopPropagation(); closeLb(); };
  lb.onclick       = closeLb;
  lbImg.onclick    = function(e) { e.stopPropagation(); };
  document.addEventListener('keydown', function(e){ if (e.key==='Escape') closeLb(); });

  document.addEventListener('click', function(e) {
    var btn = e.target.closest && e.target.closest('.anpr-zoom-btn');
    if (btn) {
      lbImg.src = btn.getAttribute('data-src');
      lb.style.display = 'flex';
    }
  });
}
"""

def _build_html_table(items, is_recognized):
    rows = []
    for entry in reversed(items):   # newest first
        frame_b64 = to_b64(entry['frame_rgb'], max_w=320, max_h=180) if entry.get('frame_rgb') is not None else ''
        crop_b64  = to_b64(entry['crop_rgb'],  max_w=160, max_h=80)  if entry.get('crop_rgb')  is not None else ''
        frame_src = f"data:image/jpeg;base64,{frame_b64}"
        crop_src  = f"data:image/jpeg;base64,{crop_b64}"
        frame_img = (
            f'<div style="position:relative;display:inline-block">'
            f'<img src="{frame_src}" style="max-width:320px;max-height:180px;display:block">'
            f'<button class="anpr-zoom-btn" data-src="{frame_src}" title="Maximize">&#x26F6;</button>'
            f'</div>'
        ) if frame_b64 else '–'
        crop_img = f'<img src="{crop_src}" style="max-width:160px;max-height:80px">' if crop_b64 else '–'

        if is_recognized:
            plate = f'<span class="plate-text">{entry["plate"]}</span>'
            conf  = f'<span class="conf-text">{entry["conf"]}</span>'
        else:
            plate = f'<span class="plate-text">—</span>'
            conf  = f'<span class="conf-text">{entry.get("conf","–")}</span>'

        ts  = f'<span class="ts-text">{entry["timestamp"]}</span>'
        tid = f'<span class="id-text">{entry["track_id"]}</span>'
        rows.append(f'<tr><td>{frame_img}</td><td>{crop_img}</td><td>{plate}</td><td>{ts}</td><td>{tid}</td><td>{conf}</td></tr>')

    header = '<tr><th>Annotated Frame</th><th>Plate Crop</th><th>Plate</th><th>Timestamp</th><th>Track ID</th><th>Conf</th></tr>'
    body   = '\n'.join(rows) if rows else '<tr><td colspan="6" style="color:#888;padding:20px">No detections yet...</td></tr>'
    return f'{_TABLE_STYLE}<div style="overflow-y:auto;max-height:600px"><table class="anpr-table">{header}{body}</table></div>'

def get_recognized_html():
    with _lock:
        items = list(_state['recognized'])
    return _build_html_table(items, is_recognized=True)

def get_unrecognized_html():
    with _lock:
        items = list(_state['unrecognized'])
    return _build_html_table(items, is_recognized=False)

def get_output_file():
    with _lock:
        done = _state['done']
        path = _state['output_path']
    if done and path and os.path.exists(path):
        return path
    return None


_processing = False

def start_processing(file_obj):
    """Called when user clicks Start Processing."""
    global INPUT_VIDEO, OUTPUT_VIDEO, _processing
    if file_obj is None:
        return "Please upload a video file first."
    if _processing:
        return "Already processing a video. Please wait..."

    video_path = file_obj.name if hasattr(file_obj, 'name') else str(file_obj)
    INPUT_VIDEO = video_path

    # Build output path next to the script, named after the input file
    base = os.path.splitext(os.path.basename(video_path))[0]
    OUTPUT_VIDEO = os.path.join(
        os.path.dirname(os.path.abspath(__file__)),
        f"{base}_annotated.mp4"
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
    with gr.Blocks(title="ANPR Monitor", theme=gr.themes.Base(), js=_LIGHTBOX_JS) as demo:
        gr.Markdown("# ANPR Monitor — Detections")

        with gr.Row():
            with gr.Column(scale=3):
                file_upload = gr.File(
                    label="Upload Video",
                    file_types=[".mp4", ".avi", ".flv", ".mkv"],
                    file_count="single",
                )
            with gr.Column(scale=1):
                start_btn     = gr.Button("Start Processing", variant="primary")
                upload_status = gr.Textbox(label="Status", interactive=False, lines=2)

        start_btn.click(fn=start_processing, inputs=file_upload, outputs=upload_status)

        stats_md = gr.Markdown("Waiting...")

        # Download row — file component appears once processing is done
        with gr.Row():
            download_file = gr.File(
                label="Download Annotated Video (available when processing completes)",
                interactive=False,
                visible=True,
            )

        with gr.Tabs():
            with gr.Tab("Recognized"):
                rec_html = gr.HTML(value="<p style='color:#888'>Waiting for detections...</p>")

            with gr.Tab("Unrecognized"):
                unrec_html = gr.HTML(value="<p style='color:#888'>Waiting for detections...</p>")

        timer = gr.Timer(value=1.0)
        timer.tick(fn=get_stats,             outputs=stats_md)
        timer.tick(fn=get_recognized_html,   outputs=rec_html)
        timer.tick(fn=get_unrecognized_html, outputs=unrec_html)
        timer.tick(fn=get_output_file,       outputs=download_file)

    return demo


# ── Entry Point ───────────────────────────────────────────────────────────────

if __name__ == "__main__":
    ui = build_ui()
    ui.launch(server_name="0.0.0.0", server_port=7860, share=False)
