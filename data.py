"""
Step 1: Pull number-plate OCR feedback data from MongoDB and convert it into
the format PaddleOCR's recognition model expects:

    images/<filename>.jpg<TAB><CORRECT_TEXT>

How the "correct text" is decided:
- action == "like"    -> number_plate_text is already correct, use it.
- action == "dislike" -> the model was wrong, use number_plate_corrected_text
                         (the human-corrected ground truth).

Anti-overfitting split: train/eval is split by UNIQUE PLATE TEXT, not by row.
A plate that was liked/disliked more than once contributes several crops —
if those crops were split randomly by row, near-identical images of the same
plate could land on both sides, inflating eval accuracy and hiding real
overfitting. Splitting by plate keeps each plate's crops entirely on one side.

Output:
    dataset/
        images/                <- all downloaded cropped plate images
        train_label.txt
        eval_label.txt
"""

import os
import re
import random
import requests
from PIL import Image
from pymongo import MongoClient
from dotenv import load_dotenv

load_dotenv()

# ---------------------------------------------------------------------
# 1. CONFIG — pulled from .env (never hardcode DB credentials in a script)
# ---------------------------------------------------------------------
MONGO_URI = os.getenv("MONGO_URI", "")
DB_NAME = os.getenv("MONGO_DB_NAME", "arcis")
COLLECTION_NAME = os.getenv("MONGO_COLLECTION_NAME", "anpr_feedback")

OUTPUT_DIR = "dataset"
IMAGES_DIR = os.path.join(OUTPUT_DIR, "images")
TRAIN_LABEL_FILE = os.path.join(OUTPUT_DIR, "train_label.txt")
EVAL_LABEL_FILE = os.path.join(OUTPUT_DIR, "eval_label.txt")
TWO_LINE_LABEL_FILE = os.path.join(OUTPUT_DIR, "two_line_skipped.txt")

EVAL_FRACTION = 0.10   # ~10% of unique PLATES held out, not 10% of rows
RANDOM_SEED = 42

# Reject obviously-broken corrections before they poison training
# (e.g. someone typed a stray word instead of a plate).
_LABEL_RE = re.compile(r'^[A-Z0-9]{5,10}$')

# Two-wheeler plates are stored as ONE flattened line in MongoDB (e.g.
# "GJ01AB1234") but the crop itself is the whole two-line plate image.
# At inference, PaddleOCR's own detector splits that crop into two
# single-line boxes and feeds each to the recognizer separately — the
# recognizer never actually sees a whole two-line image. Training it on
# (two-line image -> full flattened text) teaches it a task it will never
# be asked to do in production, so we filter those crops out here by
# aspect ratio instead (single-line plates are wide; two-line ones are
# roughly square/portrait — same idea as ASPECT_MIN/MAX in final_working.py).
MIN_LINE_ASPECT = 2.0


def is_single_line_crop(path):
    try:
        with Image.open(path) as img:
            w, h = img.size
        return (w / h) >= MIN_LINE_ASPECT if h > 0 else False
    except Exception as e:
        print(f"  [skip] Could not read image dimensions for {path}: {e}")
        return False

# ---------------------------------------------------------------------
# 2. Helper: figure out the correct ground-truth text for one record
# ---------------------------------------------------------------------
def get_ground_truth_text(doc):
    """
    Returns the correct plate text for this record, or None if it
    can't be determined or looks invalid (so we can skip bad/incomplete
    records safely).
    """
    action = doc.get("action")

    if action == "like":
        text = doc.get("number_plate_text")
    elif action == "dislike":
        text = doc.get("number_plate_corrected_text")
    else:
        text = None

    if not text:
        return None

    # Basic cleanup: remove stray whitespace, force uppercase
    # (plate numbers are always uppercase letters/digits)
    text = text.strip().upper().replace(" ", "")
    return text if _LABEL_RE.match(text) else None


# ---------------------------------------------------------------------
# 3. Helper: download one image to local disk (resume-friendly)
# ---------------------------------------------------------------------
def download_image(url, save_path):
    if os.path.exists(save_path):
        return True  # already downloaded on a previous run — skip re-fetching
    try:
        response = requests.get(url, timeout=15)
        response.raise_for_status()
        with open(save_path, "wb") as f:
            f.write(response.content)
        return True
    except Exception as e:
        print(f"  [skip] Failed to download {url}: {e}")
        return False


# ---------------------------------------------------------------------
# 4. Main pipeline
# ---------------------------------------------------------------------
def main():
    if not MONGO_URI:
        raise SystemExit("MONGO_URI is not set — check your .env file.")

    os.makedirs(IMAGES_DIR, exist_ok=True)

    # --- Connect to MongoDB and pull all documents ---
    client = MongoClient(MONGO_URI, serverSelectionTimeoutMS=10000)
    collection = client[DB_NAME][COLLECTION_NAME]
    docs = list(collection.find({}))
    print(f"Fetched {len(docs)} documents from MongoDB.")

    # plate text -> list of "images/<file>.jpg\t<TEXT>" lines for that plate
    by_plate = {}
    two_line_lines = []
    skipped_no_label = skipped_no_image = skipped_download = skipped_two_line = 0

    for doc in docs:
        text = get_ground_truth_text(doc)
        image_url = doc.get("number_plate_cropped_image")

        if not text:
            skipped_no_label += 1
            continue
        if not image_url:
            skipped_no_image += 1
            continue

        # Build a clean, unique local filename from the Mongo _id
        filename = f"{doc['_id']}.jpg"
        local_path = os.path.join(IMAGES_DIR, filename)

        if not download_image(image_url, local_path):
            skipped_download += 1
            continue

        line = f"images/{filename}\t{text}"
        if not is_single_line_crop(local_path):
            skipped_two_line += 1
            two_line_lines.append(line)
            continue

        # PaddleOCR expects the path RELATIVE to data_dir, with forward slashes
        by_plate.setdefault(text, []).append(line)

    total_lines = sum(len(v) for v in by_plate.values())
    print(f"Prepared {total_lines} labeled samples across {len(by_plate)} unique plates.")
    print(f"Skipped — no/invalid label: {skipped_no_label}, "
          f"no image url: {skipped_no_image}, download failed: {skipped_download}, "
          f"likely two-line (excluded from recognizer training): {skipped_two_line}")

    if two_line_lines:
        with open(TWO_LINE_LABEL_FILE, "w", encoding="utf-8") as f:
            f.write("\n".join(two_line_lines))
        print(f"Saved {len(two_line_lines)} two-line samples to {TWO_LINE_LABEL_FILE} "
              f"(not used for training — kept for future dedicated two-line handling)")

    # --- Split by unique plate text so a plate's crops never leak across train/eval ---
    plates = list(by_plate.keys())
    random.Random(RANDOM_SEED).shuffle(plates)
    n_eval_plates = max(1, int(len(plates) * EVAL_FRACTION)) if plates else 0
    eval_plates = set(plates[:n_eval_plates])

    train_lines, eval_lines = [], []
    for plate, lines in by_plate.items():
        (eval_lines if plate in eval_plates else train_lines).extend(lines)

    random.Random(RANDOM_SEED).shuffle(train_lines)
    random.Random(RANDOM_SEED).shuffle(eval_lines)

    with open(TRAIN_LABEL_FILE, "w", encoding="utf-8") as f:
        f.write("\n".join(train_lines))

    with open(EVAL_LABEL_FILE, "w", encoding="utf-8") as f:
        f.write("\n".join(eval_lines))

    print(f"Wrote {len(train_lines)} lines to {TRAIN_LABEL_FILE} "
          f"({len(plates) - n_eval_plates} unique plates)")
    print(f"Wrote {len(eval_lines)} lines to {EVAL_LABEL_FILE} ({n_eval_plates} unique plates)")
    print(f"Images saved in: {IMAGES_DIR}")


if __name__ == "__main__":
    main()