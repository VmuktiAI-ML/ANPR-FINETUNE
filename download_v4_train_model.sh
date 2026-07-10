#!/bin/bash
# ---------------------------------------------------------------------
# Downloads the TRAINABLE (not inference) PP-OCRv4 English recognition
# model, plus its official matching .yml config, as a guaranteed-compatible
# pair. Run this from wherever you want pp_rec_models_v4_train/ to be created.
# ---------------------------------------------------------------------

set -e

mkdir -p pp_rec_models_v4_train
cd pp_rec_models_v4_train

echo "Downloading trainable PP-OCRv4 English recognition model..."
wget -O en_PP-OCRv4_rec_train.tar \
  https://paddleocr.bj.bcebos.com/PP-OCRv4/english/en_PP-OCRv4_rec_train.tar

echo "Extracting..."
tar -xf en_PP-OCRv4_rec_train.tar

echo "Downloading the OFFICIAL matching config file..."
wget -O en_PP-OCRv4_rec.yml \
  https://raw.githubusercontent.com/PaddlePaddle/PaddleOCR/release/2.7/configs/rec/PP-OCRv4/en_PP-OCRv4_rec.yml

echo "----------------------------------------"
echo "Done. Contents of pp_rec_models_v4_train/:"
ls -la
echo "----------------------------------------"
echo "Look for files like: best_accuracy.pdparams, best_accuracy.pdopt"
echo "That confirms this IS a trainable checkpoint (not inference-only)."