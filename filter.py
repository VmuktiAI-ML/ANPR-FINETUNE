from datetime import datetime, timezone
import os
import random
import requests
from pymongo import MongoClient

MONGO_URI = "mongodb+srv://doadmin:1T80qL7vcg3r4X25@db-mongodb-blr1-95767-fc3863a2.mongo.ondigitalocean.com/arcis?tls=true&authSource=admin"
DB_NAME = "arcis"
COLLECTION_NAME = "anpr_feedback"

OUTPUT_DIR = "dataset"
IMAGES_DIR = os.path.join(OUTPUT_DIR, "images")
TRAIN_LABEL_FILE = os.path.join(OUTPUT_DIR, "train_label.txt")
EVAL_LABEL_FILE = os.path.join(OUTPUT_DIR, "eval_label.txt")

TRAIN_SPLIT_RATIO = 0.9
RANDOM_SEED = 42

TARGET_DATE = "2026-07-02"   # <-- change this to whatever date you need


def get_ground_truth_text(doc):
    action = doc.get("action")
    if action == "like":
        text = doc.get("number_plate_text")
    elif action == "dislike":
        text = doc.get("number_plate_corrected_text")
    else:
        text = None
    if not text:
        return None
    return text.strip().upper()


def download_image(url, save_path):
    try:
        response = requests.get(url, timeout=15)
        response.raise_for_status()
        with open(save_path, "wb") as f:
            f.write(response.content)
        return True
    except Exception as e:
        print(f"  [skip] Failed to download {url}: {e}")
        return False


def main():
    os.makedirs(IMAGES_DIR, exist_ok=True)

    client = MongoClient(MONGO_URI)
    collection = client[DB_NAME][COLLECTION_NAME]

    # --- Aggregation pipeline ---
    # timestamp is stored as a string like "2026-07-06T10:00:00.000000"
    # so we filter using $gte / $lt on the string prefix (ISO format sorts correctly)
    pipeline = [
        {
            "$match": {
                "$expr": {
                    "$and": [
                        {"$gte": ["$timestamp", TARGET_DATE + "T00:00:00"]},
                        {"$lt":  ["$timestamp", TARGET_DATE + "T23:59:59"]}
                    ]
                }
            }
        },
        {
            "$project": {
                "_id": 1,
                "action": 1,
                "number_plate_text": 1,
                "number_plate_corrected_text": 1,
                "number_plate_cropped_image": 1,
                "timestamp": 1
            }
        }
    ]

    docs = list(collection.aggregate(pipeline))
    print(f"Fetched {len(docs)} documents for {TARGET_DATE}.")

    label_lines = []
    seen_filenames = set()

    for doc in docs:
        text = get_ground_truth_text(doc)
        image_url = doc.get("number_plate_cropped_image")

        if not text or not image_url:
            continue

        doc_id = str(doc.get("_id"))
        filename = f"{doc_id}.jpg"

        if filename in seen_filenames:
            continue
        seen_filenames.add(filename)

        local_path = os.path.join(IMAGES_DIR, filename)
        if not download_image(image_url, local_path):
            continue

        relative_path = f"images/{filename}"
        label_lines.append(f"{relative_path}\t{text}")

    print(f"Successfully prepared {len(label_lines)} labeled samples.")

    random.seed(RANDOM_SEED)
    random.shuffle(label_lines)

    split_idx = int(len(label_lines) * TRAIN_SPLIT_RATIO)
    train_lines = label_lines[:split_idx]
    eval_lines  = label_lines[split_idx:]

    with open(TRAIN_LABEL_FILE, "w", encoding="utf-8") as f:
        f.write("\n".join(train_lines))

    with open(EVAL_LABEL_FILE, "w", encoding="utf-8") as f:
        f.write("\n".join(eval_lines))

    print(f"Wrote {len(train_lines)} lines to {TRAIN_LABEL_FILE}")
    print(f"Wrote {len(eval_lines)} lines to {EVAL_LABEL_FILE}")
    print(f"Images saved in: {IMAGES_DIR}")


if __name__ == "__main__":
    main()