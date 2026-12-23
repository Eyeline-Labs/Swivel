#!/bin/bash
set -euo pipefail
SAMPLE_DIR="$(realpath "${SAMPLE_DIR:?set SAMPLE_DIR to a sample folder}")"
MASK="${MASK:+$(realpath "$MASK")}"   # optional: inpaint the masked region of the video instead of image-to-video
cd "$(dirname "$0")/.."   # repo root
CKPT="${CKPT:-checkpoints}"
SEED="${SEED:-0}"
SWIVEL_ENV="${SWIVEL_ENV:-swivel}"

# a sample from scripts/extract_cubes.sh (cubes/), or one of the examples (first_frame.png + cubes.npz)
if [ -f "$SAMPLE_DIR/cubes/cubes.npz" ]; then
    SRC=(--video "$SAMPLE_DIR/cubes/video_720p.mp4"); CUBES="$SAMPLE_DIR/cubes/cubes.npz"
else
    SRC=(--image "$SAMPLE_DIR/first_frame.png"); CUBES="$SAMPLE_DIR/cubes.npz"
fi

flag=-n; [[ $SWIVEL_ENV == */* ]] && flag=-p
conda run --no-capture-output $flag "$SWIVEL_ENV" env PYTHONPATH="$PWD" python -m swivel.generate \
    --ckpt "$CKPT/swivel/ckpt" --wan "$CKPT/Wan2.1-T2V-1.3B" \
    "${SRC[@]}" --cubes "$CUBES" \
    --prompt "$(cat "$SAMPLE_DIR/prompt.txt")" --seed "$SEED" ${MASK:+--mask "$MASK"} \
    --out "$SAMPLE_DIR/outputs/generated.mp4" --save_control
