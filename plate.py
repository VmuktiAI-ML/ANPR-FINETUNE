import cv2
import os
import csv
import requests
from datetime import datetime
from dotenv import load_dotenv
from ultralytics import YOLO
from paddleocr import PaddleOCR
import numpy as np
import gi
import threading
from azure.storage.blob import BlobServiceClient, ContentSettings

load_dotenv()

gi.require_version('Gst', '1.0')
from gi.repository import Gst, GObject

# Enable GStreamer debug logs
os.environ["GST_DEBUG"] = "4"

# Initialize GStreamer
Gst.init(None)

# Local Storage Configuration
LOCAL_SAVE_DIR = "plate_detections-1"
os.makedirs(LOCAL_SAVE_DIR, exist_ok=True)

# ──────────────────────────────────────────────────────────────────────
# AZURE CONFIGURATION  (set these in your environment or .env file)
# ──────────────────────────────────────────────────────────────────────
AZURE_CONNECTION_STRING = os.getenv("AZURE_CONNECTION_STRING", "")
AZURE_SAS_TOKEN         = os.getenv("AZURE_SAS_TOKEN", "")
AZURE_CONTAINER_NAME    = os.getenv("AZURE_CONTAINER_NAME", "nvrdatashinobi")
AZURE_BLOB_PREFIX       = os.getenv("AZURE_BLOB_PREFIX", "live-record/frimages")
STATIC_IMAGE_URL = f"https://{AZURE_CONTAINER_NAME}.blob.core.windows.net/{AZURE_CONTAINER_NAME}/{AZURE_BLOB_PREFIX}"

# ──────────────────────────────────────────────────────────────────────
# API CONFIGURATION
# ──────────────────────────────────────────────────────────────────────
API_URL    = os.getenv("API_URL", "https://tn2023demo.vmukti.com/api/analytics")
API_AN_ID  = int(os.getenv("API_AN_ID", "55"))

# Initialize Azure Blob Service Client
try:
    blob_service_client = BlobServiceClient.from_connection_string(AZURE_CONNECTION_STRING)
    print("✅ Azure Blob Service Client initialized successfully")
except Exception as e:
    print(f"❌ Failed to initialize Azure Blob Service Client: {e}")
    blob_service_client = None

# Initialize YOLO and PaddleOCR on GPU
model = YOLO(os.getenv("YOLO_MODEL", "best2.pt")).to('cuda')
ocr = PaddleOCR(rec_model_dir=os.getenv("OCR_REC_MODEL", ""),
                det_model_dir=os.getenv("OCR_DET_MODEL", ""),
                use_angle_cls=True, lang='en', use_gpu=True)

unique_plates = set()


def save_unique_plate_text_to_csv(text, file_path="detected_images_dataset.csv"):
    """Save unique detected plates to a CSV file."""
    if text not in unique_plates:
        unique_plates.add(text)
        with open(file_path, 'a', newline='', encoding='utf-8') as file:
            writer = csv.writer(file)
            writer.writerow([text])


def contains_license_plate_format(text):
    """Check if text matches a valid license plate format."""
    if not text:
        return False
    num_alpha = sum(c.isalpha() for c in text)
    num_digit = sum(c.isdigit() for c in text)
    num_dash_dot = text.count('-') + text.count('.')
    return (
        10 <= len(text) <= 14 and
        text[:2] in ('MH', 'PB', 'GJ', 'RJ', 'AN', 'AP', 'AR', 'AS', 'BH', 'BR', 'CH', 'CG', 'DD', 'GL', 'GA', 'GJ',
                     'HR', 'HP', 'JK', 'JH', 'KA', 'KL', 'LA', 'LD', 'MP', 'MN', 'ML', 'MZ', 'NL', 'OD', 'PY', 'SK',
                     'TN', 'TS', 'TR', 'UP', 'UK', 'WB', 'TG') and
        num_alpha >= 4 and
        num_digit >= 6 and
        num_alpha + num_digit + num_dash_dot == len(text)
    )


# ── Premium UI Helpers ────────────────────────────────────────────────────────

def draw_hud_corners(image, box, color, thickness=3, length=30):
    """Draw stylish neon HUD corners around a box."""
    x1, y1, x2, y2 = box
    # Top-Left
    cv2.line(image, (x1, y1), (x1 + length, y1), color, thickness)
    cv2.line(image, (x1, y1), (x1, y1 + length), color, thickness)
    # Top-Right
    cv2.line(image, (x2, y1), (x2 - length, y1), color, thickness)
    cv2.line(image, (x2, y1), (x2, y1 + length), color, thickness)
    # Bottom-Left
    cv2.line(image, (x1, y2), (x1 + length, y2), color, thickness)
    cv2.line(image, (x1, y2), (x1, y2 - length), color, thickness)
    # Bottom-Right
    cv2.line(image, (x2, y2), (x2 - length, y2), color, thickness)
    cv2.line(image, (x2, y2), (x2, y2 - length), color, thickness)

def draw_glass_badge(image, x, y, text, color):
    """Draw a semi-transparent glass-style label badge."""
    font = cv2.FONT_HERSHEY_DUPLEX
    scale = 1.0
    thick = 2
    (w, h), bl = cv2.getTextSize(text, font, scale, thick)
    
    # Badge background (dark glass)
    overlay = image.copy()
    bx1, by1 = x, y - h - bl - 20
    bx2, by2 = x + w + 30, y
    cv2.rectangle(overlay, (bx1, by1), (bx2, by2), (20, 20, 20), -1)
    cv2.addWeighted(overlay, 0.7, image, 0.3, 0, image)
    
    # Accent line and text
    cv2.line(image, (bx1, by1), (bx1, by2), color, 4)
    cv2.putText(image, text, (x + 15, y - 15), font, scale, (255, 255, 255), thick, cv2.LINE_AA)

def draw_anpr_logo(image):
    """Draw a stylized ANPR logo in the top-right corner."""
    h, w = image.shape[:2]
    pw, ph = 240, 60
    px1, py1 = w - pw - 20, 20
    px2, py2 = w - 20, py1 + ph
    
    # Glass panel
    overlay = image.copy()
    cv2.rectangle(overlay, (px1, py1), (px2, py2), (10, 10, 15), -1)
    cv2.addWeighted(overlay, 0.8, image, 0.2, 0, image)
    
    # Border and Accent
    cv2.rectangle(image, (px1, py1), (px2, py2), (100, 100, 100), 1)
    cv2.line(image, (px1, py1), (px1 + 30, py1), (0, 255, 120), 3)
    
    # Text
    cv2.putText(image, "ANPR", (px1 + 15, py1 + 35), 
                cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2, cv2.LINE_AA)
    cv2.putText(image, "MONITOR", (px1 + 115, py1 + 35), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 120), 1, cv2.LINE_AA)



def save_image_locally(frame, filename):
    """Save detected plate image to local directory."""
    try:
        local_path = os.path.join(LOCAL_SAVE_DIR, filename)
        cv2.imwrite(local_path, frame)
        print(f"✅ Saved locally: {local_path}")
        return local_path
    except Exception as e:
        print(f"❌ Local save failed: {e}")
        return None


def upload_image_to_azure(blob_service_client, cam_id, frame_img):
    """
    Encode frame_img as JPEG, upload to Azure Blob Storage,
    and return a publicly-accessible URL (with SAS token).
    Returns None on any failure.
    """
    try:
        if blob_service_client is None:
            print(f"[{cam_id}] Azure Blob Service Client not initialized")
            return None
            
        if frame_img is None:
            print(f"[{cam_id}] Frame is None — skipping upload")
            return None
            
        if frame_img.size == 0:
            print(f"[{cam_id}] Frame is empty (size=0) — skipping upload")
            return None
            
        if len(frame_img.shape) != 3:
            print(f"[{cam_id}] Frame has invalid shape {frame_img.shape} — skipping upload")
            return None
            
        print(f"[{cam_id}] Frame info: shape={frame_img.shape} dtype={frame_img.dtype}")
        
        # Build a timestamped filename
        timestamp = datetime.now().strftime("%Y-%m-%d-%H-%M-%S-000")
        filename = f"{cam_id}_{timestamp}.jpg"
        blob_name = f"{AZURE_BLOB_PREFIX}/{filename}"
        
        # Encode frame → JPEG bytes
        success, buf = cv2.imencode(".jpg", frame_img,
                                    [cv2.IMWRITE_JPEG_QUALITY, 85])
        if not success:
            print(f"[{cam_id}] cv2.imencode failed")
            return None
            
        image_bytes = buf.tobytes()
        if len(image_bytes) == 0:
            print(f"[{cam_id}] Encoded image has 0 bytes")
            return None
            
        print(f"[{cam_id}] Encoded size: {len(image_bytes) / 1024:.1f} KB")
        
        # Upload to Azure
        blob_client = blob_service_client.get_blob_client(
            container=AZURE_CONTAINER_NAME,
            blob=blob_name,
        )
        blob_client.upload_blob(
            image_bytes,
            overwrite=True,
            content_settings=ContentSettings(content_type="image/jpeg"),
        )
        
        # Build public URL
        image_url = f"{STATIC_IMAGE_URL}/{filename}"
        print(f"[{cam_id}] ✓ Image uploaded: {filename}")
        return image_url
        
    except Exception as exc:
        print(f"[{cam_id}] Azure upload failed: {exc}")
        return None


def send_to_api(camera_id, image_url, recognized_numberplate):
    """
    Send detected license plate data to the analytics API.
    """
    try:
        payload = {
            "cameradid": camera_id,
            "sendtime": datetime.now().strftime('%Y-%m-%d %H:%M:%S.000'),
            "imgurl": image_url,
            "an_id": API_AN_ID,
            "ImgCount": 0,
            "numberplateid": recognized_numberplate
        }
        print(f"[{camera_id}] Prepared API payload: {payload}")
        
        print(f"[{camera_id}] Sending to API: {recognized_numberplate}")
        response = requests.post(API_URL, json=payload, timeout=10)
        print(f"[{camera_id}] API Response: {response.status_code} - {response.text}")
        if response.status_code == 200:
            print(f"[{camera_id}] ✅ Successfully sent data for {recognized_numberplate}")
            return True
        else:
            print(f"[{camera_id}] ❌ Failed to send data for {recognized_numberplate}. "
                  f"Status Code: {response.status_code}, Response: {response.text}")
            return False
            
    except requests.exceptions.Timeout:
        print(f"[{camera_id}] ❌ API request timeout for {recognized_numberplate}")
        return False
    except Exception as e:
        print(f"[{camera_id}] ❌ API request failed for {recognized_numberplate}: {e}")
        return False


def create_rtmp_pipeline(output_rtmp_url, width, height, fps, bitrate):
    """Create GStreamer pipeline for RTMP output."""
    pipeline_str = f"""
    appsrc name=source format=GST_FORMAT_TIME is-live=true do-timestamp=true !
    capsfilter caps=video/x-raw,format=RGB,width={width},height={height},framerate={fps}/1 !
    queue max-size-buffers=1 max-size-time=0 max-size-bytes=0 leaky=downstream !
    videoconvert ! video/x-raw, format=I420 !
    queue max-size-buffers=1 max-size-time=0 max-size-bytes=0 leaky=downstream !
    x264enc speed-preset=ultrafast tune=zerolatency bitrate={bitrate} key-int-max=30 bframes=0 rc-lookahead=0 !
    video/x-h264, profile=high !
    queue max-size-buffers=1 max-size-time=0 max-size-bytes=0 leaky=downstream !
    flvmux streamable=true !
    queue max-size-buffers=1 max-size-time=0 max-size-bytes=0 leaky=downstream !
    rtmp2sink location={output_rtmp_url}
    """
    try:
        pipeline = Gst.parse_launch(pipeline_str)
        source = pipeline.get_by_name("source")
        return pipeline, source
    except Exception as e:
        print(f"Error creating GStreamer pipeline: {e}")
        return None, None


def process_stream(input_source, camera_id, rtmp_output_url, width=None, height=None, fps=None, bitrate=None):
    """Process video stream with YOLO detection and OCR."""
    cap = cv2.VideoCapture(input_source)
    if not cap.isOpened():
        print(f"Error opening source {input_source} for camera {camera_id}")
        return

    # Check if input is a file
    is_file = any(input_source.lower().endswith(ext) for ext in ['.mp4', '.avi', '.flv', '.mkv'])

    # Get video properties from input stream
    input_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    input_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    input_fps = int(cap.get(cv2.CAP_PROP_FPS))

    if input_fps <= 0:
        input_fps = 30  # default fps if not detectable

    # Use input parameters if not explicitly specified
    output_width = width if width is not None else input_width
    output_height = height if height is not None else input_height
    output_fps = fps if fps is not None else input_fps

    # Calculate a reasonable bitrate if not specified
    if bitrate is None:
        output_bitrate = int((output_width * output_height * output_fps * 0.1) / 1000)
        output_bitrate = max(500, min(output_bitrate, 8000))
    else:
        output_bitrate = bitrate

    print(f"Camera {camera_id} - Input: {input_width}x{input_height} @ {input_fps}fps")
    print(f"Camera {camera_id} - Output: {output_width}x{output_height} @ {output_fps}fps, bitrate: {output_bitrate}Kbps")

    pipeline, source = create_rtmp_pipeline(rtmp_output_url, output_width, output_height, output_fps, output_bitrate)
    if not pipeline or not source:
        print(f"Failed to create GStreamer pipeline for camera {camera_id}")
        cap.release()
        return

    pipeline.set_state(Gst.State.PLAYING)

    frame_count = 0
    tracked_plates = {}  # track_id -> recognized_text
    box_history = {}  # track_id -> list of recent box sizes
    current_detections = []
    sent_plates = set()  # Track which plates have been sent to API (global across all tracks)

    while True:
        ret, frame = cap.read()
        if not ret:
            if is_file:
                print(f"Finished processing file for camera {camera_id}. Restarting...")
                cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                continue
                
            print(f"Stream disconnected for camera {camera_id}. Reconnecting in 3s...")
            cap.release()
            import time
            time.sleep(3)
            cap = cv2.VideoCapture(input_source)
            if not cap.isOpened():
                print(f"Reconnect failed for {camera_id}. Retrying...")
            continue

        frame_count += 1
        
        # If output dimensions differ from input, resize the frame
        if output_width != input_width or output_height != input_height:
            frame = cv2.resize(frame, (output_width, output_height))

        # Perform YOLO detection and tracking
        if frame_count % 3 == 0:
            results = model.track(frame, persist=True, verbose=False, conf=0.5, iou=0.5)
            new_detections = []
            
            if results and results[0].boxes is not None:
                for box in results[0].boxes:
                    # Extract coordinates and track_id
                    x1, y1, x2, y2 = map(int, box.xyxy[0])
                    track_id = int(box.id[0]) if box.id is not None else None
                    
                    box_width = x2 - x1
                    box_height = y2 - y1
                    
                    # Skip if box is too large
                    frame_area = frame.shape[0] * frame.shape[1]
                    box_area = box_width * box_height
                    if box_area > frame_area * 0.15:
                        continue
                    
                    # Skip if aspect ratio doesn't match a license plate
                    aspect_ratio = box_width / box_height if box_height > 0 else 0
                    if not (1.5 <= aspect_ratio <= 6.0):
                        continue

                    # Stability check
                    if track_id is not None:
                        if track_id not in box_history:
                            box_history[track_id] = []
                        box_history[track_id].append(box_area)
                        box_history[track_id] = box_history[track_id][-5:]
                        
                        if len(box_history[track_id]) >= 3:
                            areas = box_history[track_id]
                            size_variance = max(areas) / min(areas) if min(areas) > 0 else 999
                            if size_variance > 2.0:
                                continue

                    # Check if we already have a valid OCR result for this track
                    recognized_text = tracked_plates.get(track_id) if track_id is not None else None
                    
                    # Default label and color
                    label = f"ID:{track_id}" if track_id is not None else "Plate"
                    label_color = (0, 0, 255)  # Red (searching/unconfirmed)
                    
                    if recognized_text is None:
                        # Perform OCR
                        plate_img = frame[y1:y2, x1:x2]
                        
                        # Validate crop size before OCR
                        crop_h, crop_w = plate_img.shape[:2]
                        if crop_w > 400 or crop_h > 200:
                            label = f"ID:{track_id} (too large)"
                            new_detections.append({
                                'box': (x1, y1, x2, y2),
                                'label': label,
                                'label_color': (0, 165, 255)  # Orange = skipped
                            })
                            continue

                        temp_recognized_text = ''
                        ocr_result = ocr.ocr(plate_img, cls=True)
                        if ocr_result and ocr_result[0]:
                            for line in ocr_result:
                                for word_info in line:
                                    temp_recognized_text += word_info[1][0]
                            
                            # Clean and validate recognized text
                            temp_recognized_text = temp_recognized_text.strip().upper()
                            
                            if contains_license_plate_format(temp_recognized_text):
                                recognized_text = temp_recognized_text
                                if track_id is not None:
                                    tracked_plates[track_id] = recognized_text
                                
                                # Print recognized plate
                                print(f"\n🚗 Recognized Number Plate: {recognized_text} (ID: {track_id})")
                                print(f"Camera ID: {camera_id}")
                                
                                # Save locally and process if new unique plate
                                if recognized_text not in unique_plates:
                                    unique_plates.add(recognized_text)
                                    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
                                    filename = f"{camera_id}_{recognized_text}_{timestamp}_ID{track_id}.jpg"
                                    
                                    # Create enriched annotated frame with premium UI
                                    frame_copy = frame.copy()
                                    
                                    # 1. Neon Corners (Glow effect)
                                    draw_hud_corners(frame_copy, (x1, y1, x2, y2), (0, 255, 120), thickness=4, length=40)
                                    
                                    # 2. Transparent fill for detection box
                                    box_overlay = frame_copy.copy()
                                    cv2.rectangle(box_overlay, (x1, y1), (x2, y2), (0, 255, 120), -1)
                                    cv2.addWeighted(box_overlay, 0.15, frame_copy, 0.85, 0, frame_copy)
                                    
                                    # 3. Glassmorphism Badge
                                    draw_glass_badge(frame_copy, x1, y1, recognized_text, (0, 255, 120))
                                    
                                    # 4. Stylized ANPR Logo in Top-Right
                                    draw_anpr_logo(frame_copy)
                                    
                                    # Save locally
                                    save_image_locally(frame_copy, filename)
                                    save_unique_plate_text_to_csv(recognized_text)
                                    
                                    # ═══════════════════════════════════════════════════════════
                                    # AZURE UPLOAD AND API SUBMISSION
                                    # ═══════════════════════════════════════════════════════════
                                    
                                    # Upload to Azure
                                    print(f"[{camera_id}] Uploading to Azure for plate: {recognized_text}")
                                    azure_url = upload_image_to_azure(
                                        blob_service_client, 
                                        camera_id, 
                                        frame_copy
                                    )
                                    
                                    if azure_url:
                                        # Send to API
                                        print(f"[{camera_id}] Sending to API for plate: {recognized_text}")
                                        api_success = send_to_api(
                                            camera_id, 
                                            azure_url, 
                                            recognized_text
                                        )
                                        
                                        if api_success:
                                            sent_plates.add(recognized_text)
                                            print(f"[{camera_id}] 🎉 Complete workflow successful for {recognized_text}")
                                    else:
                                        print(f"[{camera_id}] ⚠️ Skipping API call - Azure upload failed")
                                    
                                    # ═══════════════════════════════════════════════════════════
                                    
                            elif temp_recognized_text:
                                label = f"OCR: {temp_recognized_text}"
                    
                    # If we have a cached/confirmed plate, update label and color
                    if recognized_text:
                        label = f"{recognized_text} (ID:{track_id})" if track_id is not None else recognized_text
                        label_color = (0, 255, 0)  # Green (confirmed)
                    
                    new_detections.append({
                        'box': (x1, y1, x2, y2),
                        'label': label,
                        'label_color': label_color
                    })
            
            current_detections = new_detections

        # Draw detections on EVERY frame with premium HUD style
        h_frame, w_frame = frame.shape[:2]
        for det in current_detections:
            x1, y1, x2, y2 = det['box']
            label = det['label']
            label_color = det['label_color']

            # ── Transparent fill ──
            box_ov = frame.copy()
            cv2.rectangle(box_ov, (x1, y1), (x2, y2), label_color, -1)
            cv2.addWeighted(box_ov, 0.12, frame, 0.88, 0, frame)

            # ── Neon HUD corners ──
            L = max(10, int(min(x2 - x1, y2 - y1) * 0.25))
            T = 3
            cv2.line(frame, (x1, y1), (x1 + L, y1), label_color, T)
            cv2.line(frame, (x1, y1), (x1, y1 + L), label_color, T)
            cv2.line(frame, (x2, y1), (x2 - L, y1), label_color, T)
            cv2.line(frame, (x2, y1), (x2, y1 + L), label_color, T)
            cv2.line(frame, (x1, y2), (x1 + L, y2), label_color, T)
            cv2.line(frame, (x1, y2), (x1, y2 - L), label_color, T)
            cv2.line(frame, (x2, y2), (x2 - L, y2), label_color, T)
            cv2.line(frame, (x2, y2), (x2, y2 - L), label_color, T)
            cv2.rectangle(frame, (x1, y1), (x2, y2), label_color, 1)

            # ── Label badge ──
            font = cv2.FONT_HERSHEY_DUPLEX
            (lw, lh), bl = cv2.getTextSize(label, font, 0.5, 1)
            bx, by = x1, y1 - lh - bl - 12
            cv2.rectangle(frame, (bx, by), (bx + lw + 16, by + lh + bl + 10), (15, 15, 15), -1)
            cv2.line(frame, (bx, by), (bx, by + lh + bl + 10), label_color, 3)
            cv2.putText(frame, label, (bx + 8, by + lh + 4),
                        font, 0.5, (255, 255, 255), 1, cv2.LINE_AA)

        # ── Dashboard panel (top-right) ──
        n_det = len(current_detections)
        n_unique = len(unique_plates)
        pw, ph = 320, 70
        px = w_frame - pw - 15
        py = 15

        panel_ov = frame.copy()
        cv2.rectangle(panel_ov, (px, py), (px + pw, py + ph), (10, 10, 12), -1)
        cv2.addWeighted(panel_ov, 0.82, frame, 0.18, 0, frame)

        accent = (0, 255, 150) if n_det > 0 else (180, 180, 180)
        cv2.line(frame, (px, py), (px, py + ph), accent, 3)
        cv2.line(frame, (px, py), (px + pw, py), accent, 2)

        cv2.putText(frame, "ANPR MONITOR", (px + 12, py + 24),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)

        # Separator
        cv2.line(frame, (px + 170, py + 8), (px + 170, py + ph - 8), (50, 50, 50), 1)

        cv2.putText(frame, f"PLATES: {n_det}", (px + 185, py + 24),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, accent, 1, cv2.LINE_AA)

        cv2.putText(frame, f"DETECTED: {n_det}   UNIQUE: {n_unique}",
                    (px + 12, py + 55),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, (160, 160, 160), 1, cv2.LINE_AA)
        cv2.line(frame, (px, py + ph), (px + pw, py + ph), accent, 1)

        # Send frame to RTMP stream
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        buffer = Gst.Buffer.new_wrapped(frame_rgb.tobytes())
        source.emit("push-buffer", buffer)

    cap.release()
    pipeline.set_state(Gst.State.NULL)


if __name__ == "__main__":
    # Create temp_frames directory if it doesn't exist
    os.makedirs(LOCAL_SAVE_DIR, exist_ok=True)

    # Camera configurations (list of dictionaries)
    camera_configs = [
        {
            'input_source': 'nil5.mp4',
            'camera_id': 'DELH-123468-EXHIB-AI',
            'rtmp_output_url': 'rtmp://fail1.vmukti.com:80/live-record/DELH-123468-EXHIB-AI',
            'width': 1920,
            'height': 1080,
            'fps': 20,
        },
        # Examples for video file inputs:
        # {
        #     'input_source': 'video.mp4',
        #     'camera_id': 'File-MP4',
        #     'rtmp_output_url': 'rtmp://192.168.5.210:80/panel/file-out',
        # },
        # {
        #     'input_source': 'video.avi',
        #     'camera_id': 'File-AVI',
        #     'rtmp_output_url': 'rtmp://192.168.5.210:80/panel/file-out',
        # },
        # {
        #     'input_source': 'video.flv',
        #     'camera_id': 'File-FLV',
        #     'rtmp_output_url': 'rtmp://192.168.5.210:80/panel/file-out',
        # },
    ]

    # Create and start a thread for each camera
    threads = []
    for config in camera_configs:
        thread = threading.Thread(target=process_stream, kwargs=config)
        threads.append(thread)
        thread.start()

    # Wait for all threads to complete
    for thread in threads:
        thread.join()

    print("All camera streams processed.")
