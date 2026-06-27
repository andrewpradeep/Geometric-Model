#!/usr/bin/env bash
set -euo pipefail

WHITEBOARD_MODEL_DIR="../WhiteBoard/public/models/geometric"
SOURCE_ONNX="./chrome_mobile_deployment"
SOURCE_TOKENIZER="./final_trained_model"

mkdir -p "$WHITEBOARD_MODEL_DIR/onnx"
cp -f "$SOURCE_ONNX"/*_quantized.onnx "$WHITEBOARD_MODEL_DIR/onnx/"

cp -f "$SOURCE_TOKENIZER/config.json" "$WHITEBOARD_MODEL_DIR/"
cp -f "$SOURCE_TOKENIZER/generation_config.json" "$WHITEBOARD_MODEL_DIR/" 2>/dev/null || true
cp -f "$SOURCE_TOKENIZER/tokenizer.json" "$WHITEBOARD_MODEL_DIR/"
cp -f "$SOURCE_TOKENIZER/tokenizer_config.json" "$WHITEBOARD_MODEL_DIR/"
cp -f "$SOURCE_TOKENIZER/special_tokens_map.json" "$WHITEBOARD_MODEL_DIR/"
cp -f "$SOURCE_TOKENIZER/added_tokens.json" "$WHITEBOARD_MODEL_DIR/"
cp -f "$SOURCE_TOKENIZER/spiece.model" "$WHITEBOARD_MODEL_DIR/"

echo "Deployed model artifacts to $WHITEBOARD_MODEL_DIR"
