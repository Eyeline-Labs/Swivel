import os

from ..media import read_video, resize_short_side, write_video


def run(video, work, frames=81):
    clip, fps = read_video(video, 0, frames)
    os.makedirs(work, exist_ok=True)
    for short in (480, 720):
        out = os.path.join(work, f"video_{short}p.mp4")
        small = resize_short_side(clip, short)
        write_video(out, small, fps)
        print(f"[prepare] {out}: {len(small)} frames, {small.shape[2]}x{small.shape[1]}, {fps:.3g} fps",
              flush=True)
