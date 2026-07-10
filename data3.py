import os
import random
import shutil

LABEL_FILE = "bike_label.txt"
SRC_DIR = "bike"                 # folder with all cropped plates
OUT_BASE = "dataset1"             # final structure created here
EVAL_RATIO = 0.15                # 15% for eval, 85% for train
SEED = 42                        # fixed seed = same split every run

random.seed(SEED)

# read all label lines
with open(LABEL_FILE, "r") as f:
    lines = [ln.strip() for ln in f if ln.strip()]

print(f"Total samples: {len(lines)}")

# shuffle and split
random.shuffle(lines)
n_eval = int(len(lines) * EVAL_RATIO)
eval_lines = lines[:n_eval]
train_lines = lines[n_eval:]

print(f"Train: {len(train_lines)}   Eval: {len(eval_lines)}")

# create folders
train_dir = os.path.join(OUT_BASE, "train")
eval_dir = os.path.join(OUT_BASE, "eval")
os.makedirs(train_dir, exist_ok=True)
os.makedirs(eval_dir, exist_ok=True)

def process(lines, img_dir, label_path, subfolder):
    missing = 0
    with open(label_path, "w") as lf:
        for ln in lines:
            fname, text = ln.split("\t", 1)
            src = os.path.join(SRC_DIR, fname)
            if not os.path.exists(src):
                print(f"  MISSING image: {src}")
                missing += 1
                continue
            shutil.copy2(src, os.path.join(img_dir, fname))
            # label path relative to data_dir (./dataset/)
            lf.write(f"{subfolder}/{fname}\t{text}\n")
    return missing

m1 = process(train_lines, train_dir, os.path.join(OUT_BASE, "train_label.txt"), "train")
m2 = process(eval_lines, eval_dir, os.path.join(OUT_BASE, "eval_label.txt"), "eval")

print(f"\nDone. Structure created:")
print(f"  {OUT_BASE}/train/            ({len(train_lines)-m1} images)")
print(f"  {OUT_BASE}/eval/             ({len(eval_lines)-m2} images)")
print(f"  {OUT_BASE}/train_label.txt")
print(f"  {OUT_BASE}/eval_label.txt")