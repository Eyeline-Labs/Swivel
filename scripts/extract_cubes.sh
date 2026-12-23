#!/bin/bash
set -euo pipefail
SAMPLE_DIR="$(realpath "${SAMPLE_DIR:?set SAMPLE_DIR to a sample folder}")"
cd "$(dirname "$0")/.."   # repo root
CKPT="${CKPT:-checkpoints}"
OBJECT="${OBJECT:-$(cat "$SAMPLE_DIR/object.txt" 2>/dev/null || true)}"
SWIVEL_ENV="${SWIVEL_ENV:-swivel}"
SAM3D_ENV="${SAM3D_ENV:-swivel-sam3dbody}"
TRACKER_ENV="${TRACKER_ENV:-swivel-spatracker}"

WORK="$SAMPLE_DIR/cubes"
V="$WORK/video_480p.mp4"
stage() {
    local env=$1 flag=-n; shift
    [[ $env == */* ]] && flag=-p
    conda run --no-capture-output $flag "$env" env PYTHONPATH="$PWD" python -m swivel.extract "$@"
}

stage "$SWIVEL_ENV" prepare "$SAMPLE_DIR/video.mp4" "$WORK"
stage "$SWIVEL_ENV" geometry "$V" "$WORK" --ckpt "$CKPT/Pi3X"
if [ -z "$OBJECT" ]; then
    stage "$SAM3D_ENV" human "$V" "$WORK" --hires "$WORK/video_720p.mp4" \
        --repo third_party/sam-3d-body --ckpt "$CKPT/sam-3d-body-dinov3/model.ckpt" \
        --mhr "$CKPT/sam-3d-body-dinov3/assets/mhr_model.pt" --detector "$CKPT/vitdet"
    stage "$TRACKER_ENV" points "$V" "$WORK" --repo third_party/SpaTrackerV2 \
        --ckpt "$CKPT/SpatialTrackerV2-Offline" --sam "$CKPT/sam_vit_b_01ec64.pth"
else
    stage "$TRACKER_ENV" points "$V" "$WORK" --repo third_party/SpaTrackerV2 \
        --ckpt "$CKPT/SpatialTrackerV2-Offline" --sam "$CKPT/sam_vit_b_01ec64.pth" \
        --prompt "$OBJECT" --gdino "$CKPT/grounding-dino-base"
fi
stage "$SWIVEL_ENV" cubes "$WORK" --video "$V"
