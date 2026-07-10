#!/usr/bin/env python3
"""
Convert ANPR OBB-style dataset (anpr_rec/{train,valid}/{images,labelTxt})
into the flat dataset format:

    dataset/
      images/
        <filename>.jpg
      train_label.txt
      eval_label.txt

Each line in train_label.txt / eval_label.txt looks like:

    images/<filename>.jpg\t<PLATE_TEXT>

Source labelTxt/*.txt lines look like:

    x1 y1 x2 y2 x3 y3 x4 y4 PLATE_TEXT difficulty

(9 space-separated fields per detected plate; a single image's .txt file
 may contain more than one line if it has multiple plates.)

Usage:
    python convert_anpr_dataset.py \
        --src /path/to/anpr_rec \
        --dst /path/to/dataset

This will read anpr_rec/train and anpr_rec/valid and produce:
    dataset/images/*.jpg          (copied from both splits, flattened)
    dataset/train_label.txt       (from anpr_rec/train)
    dataset/eval_label.txt        (from anpr_rec/valid)
"""

import argparse
import shutil
import uuid
from pathlib import Path


def parse_label_file(txt_path: Path) -> str:
    """
    Read a labelTxt file and return the plate text(s) for that image.
    If multiple plate lines exist, join them with a space.
    """
    plates = []
    with open(txt_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            parts = line.split()
            # Expect: x1 y1 x2 y2 x3 y3 x4 y4 PLATE_TEXT difficulty  (10 fields)
            # but be lenient in case difficulty is missing.
            if len(parts) < 9:
                print(f"  [WARN] Skipping malformed line in {txt_path.name}: {line}")
                continue
            plate_text = parts[8]
            plates.append(plate_text)
    return " ".join(plates)


def convert_split(split_dir: Path, images_out_dir: Path, label_out_file: Path):
    images_dir = split_dir / "images"
    labels_dir = split_dir / "labelTxt"

    if not images_dir.exists() or not labels_dir.exists():
        print(f"[SKIP] {split_dir} missing images/ or labelTxt/")
        return 0

    images_out_dir.mkdir(parents=True, exist_ok=True)

    count = 0
    lines_out = []

    for img_path in sorted(images_dir.iterdir()):
        if img_path.suffix.lower() not in (".jpg", ".jpeg", ".png"):
            continue

        label_path = labels_dir / (img_path.stem + ".txt")
        if not label_path.exists():
            print(f"  [WARN] No label file for {img_path.name}, skipping.")
            continue

        plate_text = parse_label_file(label_path)
        if not plate_text:
            print(f"  [WARN] No plate text parsed for {img_path.name}, skipping.")
            continue

        # Copy image into flat output images/ dir
        dest_img = images_out_dir / img_path.name
        if not dest_img.exists():
            shutil.copy2(img_path, dest_img)

        lines_out.append(f"images/{img_path.name}\t{plate_text}")
        count += 1

    with open(label_out_file, "w", encoding="utf-8") as f:
        f.write("\n".join(lines_out) + ("\n" if lines_out else ""))

    print(f"[OK] {split_dir.name}: wrote {count} entries -> {label_out_file}")
    return count


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True, help="Path to anpr_rec (contains train/ and valid/)")
    ap.add_argument("--dst", required=True, help="Path to output dataset directory")
    args = ap.parse_args()

    src = Path(args.src)
    dst = Path(args.dst)
    dst.mkdir(parents=True, exist_ok=True)

    images_out = dst / "images"

    total = 0
    total += convert_split(src / "train", images_out, dst / "train_label.txt")
    total += convert_split(src / "valid", images_out, dst / "eval_label.txt")

    print(f"\nDone. Total entries written: {total}")
    print(f"Images copied to: {images_out}")


if __name__ == "__main__":
    main()