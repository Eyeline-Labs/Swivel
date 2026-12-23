#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."

conda env create -f setup/swivel.yml
conda env create -f setup/sam3dbody.yml
conda env create -f setup/spatracker.yml
# detectron2 compiles CUDA ops against the env's own toolkit; this works on a node without a system CUDA
conda run -n swivel-sam3dbody env FORCE_CUDA=1 TORCH_CUDA_ARCH_LIST="8.0;8.6;8.9;9.0" bash -c \
    'CUDA_HOME="$CONDA_PREFIX" pip install --no-build-isolation --no-deps \
     "git+https://github.com/facebookresearch/detectron2.git@a1ce2f956a1d2212ad672e3c47d53405c2fe4312"'

mkdir -p third_party
git clone https://github.com/facebookresearch/sam-3d-body third_party/sam-3d-body
git -C third_party/sam-3d-body checkout b5c765a
git clone https://github.com/henry123-boy/SpaTrackerV2 third_party/SpaTrackerV2
git -C third_party/SpaTrackerV2 checkout 7e12274
git -C third_party/SpaTrackerV2 apply "$PWD/setup/spatrackerv2.patch"
