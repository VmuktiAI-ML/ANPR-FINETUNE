import os
import csv
import cv2

CSV_FILE = "plate_results_with_boxes.csv"   # your CSV
IMAGE_DIR = "images"                        # original full images
OUT_DIR = "bike"                            # cropped plates go here
LABEL_FILE = "bike_label.txt"               # tab-separated labels

os.makedirs(OUT_DIR, exist_ok=True)

saved, skipped = 0, 0

with open(CSV_FILE, "r") as f, open(LABEL_FILE, "w") as lf:
    reader = csv.reader(f)

    for row in reader:
        # skip header row or malformed rows
        if not row or row[0] == "image" or len(row) < 7:
            continue

        fname, plate, score, xmin, ymin, xmax, ymax = row[:7]

        # skip rows with no plate or no coordinates (network errors, no detection)
        if not plate or plate == "NETWORK_ERROR" or not xmin:
            print(f"SKIP {fname}: no plate/coords")
            skipped += 1
            continue

        img_path = os.path.join(IMAGE_DIR, fname)
        img = cv2.imread(img_path)
        if img is None:
            print(f"SKIP {fname}: image not found at {img_path}")
            skipped += 1
            continue

        # convert coords to int and clamp inside image boundaries
        h, w = img.shape[:2]
        x1 = max(0, int(float(xmin)))
        y1 = max(0, int(float(ymin)))
        x2 = min(w, int(float(xmax)))
        y2 = min(h, int(float(ymax)))

        if x2 <= x1 or y2 <= y1:
            print(f"SKIP {fname}: invalid box ({x1},{y1})-({x2},{y2})")
            skipped += 1
            continue

        crop = img[y1:y2, x1:x2]

        out_path = os.path.join(OUT_DIR, fname)
        cv2.imwrite(out_path, crop)

        # label line: filename TAB PLATETEXT (uppercase, like your example)
        lf.write(f"{fname}\t{plate.upper()}\n")

        saved += 1
        print(f"OK {fname} -> {plate.upper()}  crop {x2-x1}x{y2-y1}px")

print(f"\nDone. {saved} crops in {OUT_DIR}/, {skipped} skipped. Labels: {LABEL_FILE}")