# Swivel: Learning Rotation-Aware Video Motion Control from Real-World Videos

[Paper](https://arxiv.org/abs/2612.36404) | [Project Page](https://eyeline-labs.github.io/Swivel) | [Model](https://huggingface.co/Eyeline-Labs/Swivel)

[Ziyu Chen](https://ziyc.github.io/)<sup>1,2†</sup>, [Yuancheng Xu](https://yuancheng-xu.github.io/)<sup>1</sup>, [Haoyue Xiao]()<sup>1,2†</sup>, [Ryan Burgert](https://ryanndagreat.github.io/)<sup>1</sup>, [Lvmin Zhang](https://lvminzhang.com/)<sup>2</sup>, [Yash Kant](https://yashkant.github.io/)<sup>1</sup>, [Chih-Hao Lin](https://chih-hao-lin.github.io/)<sup>1,3†</sup>, [Wei-Lin Hsiao]()<sup>1</sup>, [Yanyu Li]()<sup>1</sup>, [Paul Debevec](https://www.pauldebevec.com/)<sup>1</sup>, [Jiajun Wu](https://jiajunwu.com/)<sup>2</sup>, [Ning Yu](https://ningyu1991.github.io/)<sup>1</sup> <br/>
<sup>1</sup>Netflix, <sup>2</sup>Stanford University, <sup>3</sup>UIUC <br/>
<sup>†</sup>Work done during an internship at Netflix.

# Overview

![Swivel teaser](assets/teaser.webp)

**Swivel** is a research exploration of 6-DoF motion control for video generation, and is for demonstration and inspiration purposes only. It measures how the parts of a real video move and turn, draws each part as a cube, and generates a video from a first frame that follows the cubes.

This repository contains:

- **Cube extraction**: an in-the-wild video in, the 6-DoF trajectory of each part out (`cubes.npz`), for videos of people and of objects.
- **Video generation**: inference code. A first frame (or a video and a mask, for inpainting) and `cubes.npz` in, a video that follows the cubes out.

# Environment setup

```bash
git clone https://github.com/Eyeline-Labs/Swivel.git && cd Swivel
bash setup/install.sh                # conda environments + SAM 3D Body and SpatialTrackerV2 in third_party/
bash setup/download_checkpoints.sh   # public models into checkpoints/
```

SAM 3D Body is gated on Hugging Face: request access and run `hf auth login` before downloading. The [Swivel checkpoint](https://huggingface.co/Eyeline-Labs/Swivel) and its examples go to `checkpoints/swivel/`.

Tested on Linux with one NVIDIA H200. Generation needs about 40 GB of GPU memory and 70 GB of CPU memory.

# Usage

Each sample is one folder:

```
my_sample/
├── video.mp4     input video (first 81 frames)
├── prompt.txt    text prompt
└── object.txt    optional: what the moving subject is, e.g. "a dog." Used only to find it
                  when extracting cubes, not by the video model. Leave it out for people.
```

To try an example, skip step 1:

```bash
SAMPLE_DIR=checkpoints/swivel/examples/basketball bash scripts/generate.sh
```

**1. Extract cubes** from the video:

```bash
SAMPLE_DIR=my_sample bash scripts/extract_cubes.sh
```

**2. Generate** a video from the first frame and the cubes:

```bash
SAMPLE_DIR=my_sample bash scripts/generate.sh
```

The same checkpoint also inpaints: to regenerate only part of the input video, pass a mask (white or 1 = regenerate). It can be an `.npz`, a mask video, or one image for all frames:

```bash
SAMPLE_DIR=my_sample MASK=my_sample/mask.png bash scripts/generate.sh
```

Outputs:

```
my_sample/
├── cubes/
│   ├── cubes.npz                  6-DoF trajectories of the cubes
│   └── preview.mp4                the cubes drawn over the video
└── outputs/
    ├── generated.mp4              generated video, 81 frames at 1248x720
    └── generated_control.mp4      the cubes it followed
```

`cubes.npz` holds N cubes over T frames. The main keys are `position` (N,T,3) and `rotation` (N,T,3,3) in camera space, `size` (N,), `valid` (N,T) and the intrinsics `K` (T,3,3). Edit `position` and `rotation` to change the motion, then run step 2 again. `python -m swivel.generate --help` lists the other options, such as which cubes to draw.

# Acknowledgements

Builds on [Wan](https://github.com/Wan-Video/Wan2.2) and [DiffSynth-Studio](https://github.com/modelscope/DiffSynth-Studio) (video model), [Pi3](https://github.com/yyfz/Pi3) (geometry), [SAM 3D Body](https://github.com/facebookresearch/sam-3d-body) (human meshes), [SpatialTrackerV2](https://github.com/henry123-boy/SpaTrackerV2) (point tracking), [Segment Anything](https://github.com/facebookresearch/segment-anything), [Grounding DINO](https://huggingface.co/IDEA-Research/grounding-dino-base) and [detectron2](https://github.com/facebookresearch/detectron2).

# Citation

```bibtex
@inproceedings{chen2027swivel,
  title     = {Swivel: Learning Rotation-Aware Video Motion Control from Real-World Videos},
  author    = {Chen, Ziyu and Xu, Yuancheng and Xiao, Haoyue and Burgert, Ryan and Zhang, Lvmin and Kant, Yash and Lin, Chih-Hao and Hsiao, Wei-Lin and Li, Yanyu and Debevec, Paul and Wu, Jiajun and Yu, Ning},
  booktitle = {International Conference on Learning Representations (ICLR)},
  year      = {2027}
}
```
