"""
Fine-tune your existing PaddleOCR recognition model on your number-plate
dataset, then export the best checkpoint to an inference model.

This script uses fully absolute paths throughout, so it can be run from
ANY directory (you no longer need to `cd` into PaddleOCR first).

Usage:
    python3 finetune_rec.py
"""

import os
import subprocess
import sys

# ---------------------------------------------------------------------
# CONFIG — edit these paths to match your setup
# ---------------------------------------------------------------------
ANPR_ROOT = "/home/vmukti/Downloads/sujal_vmukti/anpr/ANPR"
PADDLEOCR_ROOT = os.path.join(ANPR_ROOT, "PaddleOCR")

CONFIG_PATH = os.path.join(ANPR_ROOT, "dataset", "plate.yaml")

TRAIN_SCRIPT = os.path.join(PADDLEOCR_ROOT, "tools", "train.py")
EXPORT_SCRIPT = os.path.join(PADDLEOCR_ROOT, "tools", "export_model.py")

PRETRAINED_REC_MODEL = os.path.join(
    ANPR_ROOT,
    "pp_rec_models_v4_train",
    "en_PP-OCRv4_rec_train",
    "best_accuracy",
)
# NOTE: this is where train.py actually saves checkpoints — confirmed to be
# ANPR_ROOT/output/rec_plate_finetune (NOT inside PaddleOCR/), based on
# Global.save_model_dir in plate.yaml being a relative path resolved from cwd.
OUTPUT_DIR = os.path.join(ANPR_ROOT, "output", "rec_plate_finetune")
TRAINED_BEST_MODEL = os.path.join(OUTPUT_DIR, "best_accuracy")
INFERENCE_OUTPUT_DIR = os.path.join(OUTPUT_DIR, "inference_model")


_SKIP_PATTERN = "The pretrained params"

def run_command(command_list, step_name, cwd=None):
    """Runs a command, streams its output live, and stops the script
    if the command fails (non-zero exit code).
    Noisy repetitive ppocr WARNING lines are suppressed and shown as a count."""
    print("\n" + "=" * 60)
    print(f"STEP: {step_name}")
    print("=" * 60)
    print("Running:", " ".join(command_list))
    if cwd:
        print("Working directory:", cwd)

    env = os.environ.copy()
    env["GLOG_minloglevel"] = "3"    # suppress C++ paddle logs below ERROR
    env["PYTHONUNBUFFERED"] = "1"    # force line-by-line output so epochs show live

    skipped = 0
    proc = subprocess.Popen(
        command_list, cwd=cwd, env=env,
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
        text=True, bufsize=1,
    )
    for line in proc.stdout:
        line = line.rstrip()
        if _SKIP_PATTERN in line:
            skipped += 1
        else:
            print(line)
    proc.wait()

    if skipped:
        print(f"  [suppressed {skipped} 'pretrained params not in model' warnings — expected for architecture mismatch]")

    if proc.returncode != 0:
        print(f"\n[ERROR] '{step_name}' failed with exit code {proc.returncode}.")
        sys.exit(proc.returncode)

    print(f"[OK] '{step_name}' completed successfully.")


def main():
    # Sanity checks — fail fast with a clear message instead of a cryptic
    # "No such file or directory" deep inside subprocess.
    for label, path in [
        ("train.py", TRAIN_SCRIPT),
        ("export_model.py", EXPORT_SCRIPT),
        ("config file", CONFIG_PATH),
    ]:
        if not os.path.isfile(path):
            print(f"[ERROR] {label} not found at: {path}")
            sys.exit(1)

    # We run train.py/export_model.py with cwd=PADDLEOCR_ROOT so that any
    # relative paths INSIDE plate.yaml (e.g. data_dir: ./dataset/) keep
    # resolving the same way they did during your original successful run.
    # Since save_model_dir in your yaml is "./output/rec_plate_finetune",
    # and your last run was launched from ANPR_ROOT (not PaddleOCR/), we
    # explicitly set cwd=ANPR_ROOT to match that and keep checkpoints
    # landing in the same place as before.
    RUN_CWD = ANPR_ROOT

    # -------------------------------------------------------------
    # Step 1: Fine-tune the recognition model
    # -------------------------------------------------------------
    train_command = [
        "python3", TRAIN_SCRIPT,
        "-c", CONFIG_PATH,
        "-o", f"Global.pretrained_model={PRETRAINED_REC_MODEL}",
    ]
    run_command(train_command, "Fine-tuning recognition model", cwd=RUN_CWD)

    # -------------------------------------------------------------
    # Step 2: Verify the best checkpoint actually exists before export
    # -------------------------------------------------------------
    if not os.path.isfile(TRAINED_BEST_MODEL + ".pdparams"):
        print(f"[ERROR] Expected checkpoint not found: {TRAINED_BEST_MODEL}.pdparams")
        print(f"        Check the contents of: {OUTPUT_DIR}")
        sys.exit(1)

    # -------------------------------------------------------------
    # Step 3: Export the best checkpoint to an inference model
    # -------------------------------------------------------------
    export_command = [
        "python3", EXPORT_SCRIPT,
        "-c", CONFIG_PATH,
        "-o",
        f"Global.pretrained_model={TRAINED_BEST_MODEL}",
        f"Global.save_inference_dir={INFERENCE_OUTPUT_DIR}",
    ]
    run_command(export_command, "Exporting best model to inference format", cwd=RUN_CWD)

    print("\n" + "=" * 60)
    print("ALL DONE")
    print(f"Your fine-tuned inference model is saved at:\n  {INFERENCE_OUTPUT_DIR}")
    print("It contains: inference.pdmodel, inference.pdiparams, inference.pdiparams.info")
    print("=" * 60)


if __name__ == "__main__":
    main()