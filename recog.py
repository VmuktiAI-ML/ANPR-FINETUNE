import os
import csv
import json
import time
import requests

API_TOKEN = "28a284cc140b322dd59aaadb695b80dc3b106112"
IMAGE_DIR = "images"
OUT_CSV = "plate_results_with_boxes.csv"
JSON_DIR = "responses"   # raw API replies saved here

url = "https://api.platerecognizer.com/v1/plate-reader/"
headers = {"Authorization": f"Token {API_TOKEN}"}

MAX_RETRIES = 3

os.makedirs(JSON_DIR, exist_ok=True)

files = [f for f in sorted(os.listdir(IMAGE_DIR))
         if f.lower().endswith((".jpg", ".jpeg", ".png", ".webp"))]
print(f"Found {len(files)} images in {os.path.abspath(IMAGE_DIR)}")

with open(OUT_CSV, "w", newline="") as csvfile:
    writer = csv.writer(csvfile)
    writer.writerow(["image", "plate_text", "score", "xmin", "ymin", "xmax", "ymax"])

    for fname in files:
        path = os.path.join(IMAGE_DIR, fname)
        plate = score = xmin = ymin = xmax = ymax = ""

        # --- send to API, with retries on network failure ---
        resp = None
        for attempt in range(1, MAX_RETRIES + 1):
            try:
                with open(path, "rb") as f:
                    resp = requests.post(url, files={"upload": f},
                                         headers=headers, timeout=(10, 120))
                break
            except (requests.exceptions.Timeout,
                    requests.exceptions.ConnectionError) as e:
                print(f"{fname}: network error (attempt {attempt}/{MAX_RETRIES}) - {type(e).__name__}")
                if attempt < MAX_RETRIES:
                    time.sleep(5)

        if resp is None:
            print(f"{fname}: FAILED after {MAX_RETRIES} attempts")
            writer.writerow([fname, "NETWORK_ERROR", "", "", "", "", ""])
            csvfile.flush()
            continue

        print(f"{fname}: HTTP {resp.status_code}")

        # --- read the answer ---
        if resp.status_code in (200, 201):
            data = resp.json()

            # save full raw response (free insurance for the future)
            with open(os.path.join(JSON_DIR, fname + ".json"), "w") as jf:
                json.dump(data, jf, indent=2)

            results = data.get("results", [])
            if results:
                top = results[0]
                plate = top.get("plate", "")
                score = top.get("score", "")
                box = top.get("box", {})
                xmin = box.get("xmin", "")
                ymin = box.get("ymin", "")
                xmax = box.get("xmax", "")
                ymax = box.get("ymax", "")
                print(f"  Plate: {plate}  score: {score}  box: ({xmin},{ymin})-({xmax},{ymax})")
            else:
                print("  No plate detected")
        else:
            print("  Error:", resp.text[:300])

        # --- write row immediately ---
        writer.writerow([fname, plate, score, xmin, ymin, xmax, ymax])
        csvfile.flush()

        time.sleep(1)  # respect 1 lookup/second rate limit

print(f"\nDone. CSV: {OUT_CSV}   Raw responses: {JSON_DIR}/")