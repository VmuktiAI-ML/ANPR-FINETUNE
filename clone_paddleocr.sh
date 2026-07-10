#!/bin/bash
# ---------------------------------------------------------------------
# Clones the full PaddleOCR repository (needed for /home/vmukti/Downloads/sujal_vmukti/anpr/ANPR/PaddleOCR/tools/train.py and
# tools/export_model.py, which the pip-installed 'paddleocr' package
# does NOT include).
# ---------------------------------------------------------------------

set -e

CLONE_DIR="$HOME/PaddleOCR"

if [ -d "$CLONE_DIR" ]; then
    echo "Folder already exists at $CLONE_DIR — skipping clone."
else
    echo "Cloning PaddleOCR into $CLONE_DIR ..."
    git clone --branch release/2.7 https://github.com/PaddlePaddle/PaddleOCR.git "$CLONE_DIR"
fi

echo "Checking for /home/vmukti/Downloads/sujal_vmukti/anpr/ANPR/PaddleOCR/tools/train.py ..."
if [ -f "$CLONE_DIR//home/vmukti/Downloads/sujal_vmukti/anpr/ANPR/PaddleOCR/tools/train.py" ]; then
    echo "[OK] Found: $CLONE_DIR//home/vmukti/Downloads/sujal_vmukti/anpr/ANPR/PaddleOCR/tools/train.py"
else
    echo "[ERROR] /home/vmukti/Downloads/sujal_vmukti/anpr/ANPR/PaddleOCR/tools/train.py still not found. Clone may have failed."
    exit 1
fi

echo "----------------------------------------"
echo "Now install PaddleOCR's training requirements:"
echo "  cd $CLONE_DIR"
echo "  pip install -r requirements.txt"
echo "----------------------------------------"