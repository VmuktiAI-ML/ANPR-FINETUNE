"""
Quick visual sanity check: shows a few cropped plate images next to
their label text, so you can confirm the data is correctly matched
before you start training.

Run this AFTER prepare_paddleocr_dataset.py has created the dataset folder.
"""

import os
import random
import matplotlib.pyplot as plt
from PIL import Image

OUTPUT_DIR = "dataset"
IMAGES_DIR = os.path.join(OUTPUT_DIR, "images")
TRAIN_LABEL_FILE = os.path.join(OUTPUT_DIR, "train_label.txt")

NUM_SAMPLES_TO_SHOW = 6


def main():
    with open(TRAIN_LABEL_FILE, "r", encoding="utf-8") as f:
        lines = [line.strip() for line in f if line.strip()]

    samples = random.sample(lines, min(NUM_SAMPLES_TO_SHOW, len(lines)))

    fig, axes = plt.subplots(len(samples), 1, figsize=(6, 3 * len(samples)))
    if len(samples) == 1:
        axes = [axes]

    for ax, line in zip(axes, samples):
        rel_path, text = line.split("\t")
        img_path = os.path.join(OUTPUT_DIR, rel_path)

        img = Image.open(img_path)
        ax.imshow(img)
        ax.set_title(f"Label: {text}", fontsize=14)
        ax.axis("off")

    plt.tight_layout()
    plt.savefig("sanity_check.png")
    print("Saved sanity_check.png — open it and check each image's plate "
          "matches the label text above it.")


if __name__ == "__main__":
    main()