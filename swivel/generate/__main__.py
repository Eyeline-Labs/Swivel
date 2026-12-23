import argparse
import os

from swivel import media
from swivel.generate.render import render_cubes_file

WIDTH, HEIGHT, FRAMES = 1248, 720, 81


def main():
    ap = argparse.ArgumentParser(prog="python -m swivel.generate",
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt", required=True, help="Swivel checkpoint folder")
    ap.add_argument("--wan", required=True, help="Wan2.1 folder with the text encoder, VAE and tokenizer")
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--image", help="first frame")
    src.add_argument("--video", help="video whose first frame is used")
    ap.add_argument("--cubes", required=True, help="cubes.npz")
    ap.add_argument("--mask", help="inpainting: region of --video to regenerate (1 or white = regenerate); "
                                   ".npz, a mask video, or one image for all frames. Without it, image-to-video")
    ap.add_argument("--prompt", default="")
    ap.add_argument("--out", required=True)
    ap.add_argument("--select", help="comma-separated cube indices to draw (default: all moving cubes + --static)")
    ap.add_argument("--static", type=int, default=4, help="most static cubes to draw (default 4)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--steps", type=int, default=30)
    ap.add_argument("--no_offload", action="store_true", help="keep every model on the GPU")
    ap.add_argument("--save_control", action="store_true", help="also write the cube video")
    a = ap.parse_args()

    select = [int(i) for i in a.select.split(",")] if a.select else None
    control, fps = render_cubes_file(a.cubes, WIDTH, HEIGHT, FRAMES, select=select, max_static=a.static)
    if a.mask:
        if not a.video:
            ap.error("--mask needs --video")
        frames = media.fit(media.read_video(a.video, 0, FRAMES)[0], WIDTH, HEIGHT)
        masked, mask = media.inpaint_inputs(frames, media.read_mask(a.mask, FRAMES, WIDTH, HEIGHT))
    else:
        first = media.read_image(a.image) if a.image else media.read_video(a.video, 0, 1)[0][0]
        masked, mask = media.i2v_inputs(media.fit(first[None], WIDTH, HEIGHT)[0], FRAMES)
    if a.save_control:
        media.write_video(os.path.splitext(a.out)[0] + "_control.mp4", control, fps)

    import torch
    from swivel.generate.pipeline import Swivel
    pipe = Swivel.from_pretrained(a.ckpt, a.wan, offload=not a.no_offload)
    video = pipe(a.prompt, control, masked, mask, seed=a.seed, steps=a.steps)
    media.write_video(a.out, video, fps)
    print(f"wrote {a.out} ({len(video)} frames, {WIDTH}x{HEIGHT}); "
          f"peak GPU memory {torch.cuda.max_memory_allocated() / 2**30:.1f} GiB")


if __name__ == "__main__":
    main()
