#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."
C=checkpoints
hf() { conda run --no-capture-output -n "${SWIVEL_ENV:-swivel}" hf "$@"; }

hf download Wan-AI/Wan2.1-T2V-1.3B models_t5_umt5-xxl-enc-bf16.pth Wan2.1_VAE.pth \
    --local-dir $C/Wan2.1-T2V-1.3B
hf download Wan-AI/Wan2.1-T2V-1.3B --include "google/*" --local-dir $C/Wan2.1-T2V-1.3B
hf download Eyeline-Labs/Swivel --local-dir $C/swivel   # ckpt/ and examples/
hf download yyfz233/Pi3X --local-dir $C/Pi3X
hf download facebook/sam-3d-body-dinov3 --local-dir $C/sam-3d-body-dinov3
hf download Yuxihenry/SpatialTrackerV2-Offline --local-dir $C/SpatialTrackerV2-Offline
hf download IDEA-Research/grounding-dino-base --local-dir $C/grounding-dino-base
mkdir -p $C/vitdet
curl -L -o $C/vitdet/model_final_f05665.pkl \
    https://dl.fbaipublicfiles.com/detectron2/ViTDet/COCO/cascade_mask_rcnn_vitdet_h/f328730692/model_final_f05665.pkl
curl -L -o $C/sam_vit_b_01ec64.pth https://dl.fbaipublicfiles.com/segment_anything/sam_vit_b_01ec64.pth
