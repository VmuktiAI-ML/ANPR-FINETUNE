"""
Fine-tune your existing PaddleOCR recognition model on your number-plate
dataset, then export the best checkpoint to an inference model.

IMPORTANT: This must be run from inside your PaddleOCR repo root directory,
because it calls /home/vmukti/Downloads/sujal_vmukti/anpr/ANPR/PaddleOCR/tools/train.py and tools/export_model.py as subprocesses
(the same scripts you'd normally call from the command line).

Usage:
    cd PaddleOCR
    cp /path/to/rec_plate_finetune.yml .
    python3 finetune_rec.py
"""

import os
import subprocess
import sys

# ---------------------------------------------------------------------
# CONFIG — edit these paths to match your setup
# ---------------------------------------------------------------------
CONFIG_PATH = "/home/vmukti/Downloads/sujal_vmukti/anpr/ANPR/dataset/plate.yaml"

PRETRAINED_REC_MODEL = (
    "/home/vmukti/Downloads/sujal_vmukti/anpr/ANPR/pp_rec_models_v4_train/"
    "en_PP-OCRv4_rec_train/best_accuracy"
)

TRAINED_BEST_MODEL = "./output/rec_plate_finetune/best_accuracy"
INFERENCE_OUTPUT_DIR = "./output/rec_plate_finetune/inference_model"


def run_command(command_list, step_name):
    """Runs a command, streams its output live, and stops the script
    if the command fails (non-zero exit code)."""
    print("\n" + "=" * 60)
    print(f"STEP: {step_name}")
    print("=" * 60)
    print("Running:", " ".join(command_list))

    result = subprocess.run(command_list)

    if result.returncode != 0:
        print(f"\n[ERROR] '{step_name}' failed with exit code {result.returncode}.")
        sys.exit(result.returncode)

    print(f"[OK] '{step_name}' completed successfully.")


def main():
    # Sanity check: make sure we're being run from inside the PaddleOCR repo
    if not os.path.isfile("/home/vmukti/Downloads/sujal_vmukti/anpr/ANPR/PaddleOCR/tools/train.py"):
        print(
            "[ERROR] /home/vmukti/Downloads/sujal_vmukti/anpr/ANPR/PaddleOCR/tools/train.py not found. "
            "Please run this script from inside the PaddleOCR repo root directory."
        )
        sys.exit(1)

    if not os.path.isfile(CONFIG_PATH):
        print(f"[ERROR] Config file not found at: {CONFIG_PATH}")
        sys.exit(1)

    # -------------------------------------------------------------
    # Step 1: Fine-tune the recognition model
    # -------------------------------------------------------------
    train_command = [
        "python3", "/home/vmukti/Downloads/sujal_vmukti/anpr/ANPR/PaddleOCR/tools/train.py",
        "-c", CONFIG_PATH,
        "-o", f"Global.pretrained_model={PRETRAINED_REC_MODEL}",
    ]
    run_command(train_command, "Fine-tuning recognition model")

    # -------------------------------------------------------------
    # Step 2: Export the best checkpoint to an inference model
    # -------------------------------------------------------------
    export_command = [
        "python3", "tools/export_model.py",
        "-c", CONFIG_PATH,
        "-o",
        f"Global.pretrained_model={TRAINED_BEST_MODEL}",
        f"Global.save_inference_dir={INFERENCE_OUTPUT_DIR}",
    ]
    run_command(export_command, "Exporting best model to inference format")

    print("\n" + "=" * 60)
    print("ALL DONE")
    print(f"Your fine-tuned inference model is saved at:\n  {INFERENCE_OUTPUT_DIR}")
    print("It contains: inference.pdmodel, inference.pdiparams, inference.yml")
    print("=" * 60)


if __name__ == "__main__":
    main()