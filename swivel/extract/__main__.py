import argparse
import os

import numpy as np


def assemble(work, frames=81, static=True):
    from .. import cubes
    from . import human_cubes, object_cubes, static_cubes
    hp, tp = os.path.join(work, "human.npz"), os.path.join(work, "tracks.npz")
    tracks = dict(np.load(tp)) if os.path.exists(tp) else None
    if os.path.exists(hp):
        src = dict(np.load(hp))
        kind, (fg, why) = "human", human_cubes.build(src, frames)
        K_static = src["intrinsics"]
    elif tracks is not None and str(tracks["prompt"]):
        src = tracks
        kind, (fg, why) = "object", object_cubes.build(src, frames)
        K_static = None
    else:
        raise SystemExit(f"{work}: run `human`, or `points` with a prompt, first")
    T = min(frames, len(src["intrinsics"]))
    rec = cubes.empty(T, src["size_wh"], src["fps"], src["intrinsics"], src["extrinsics"], why or "")
    if fg is None:
        return rec
    size = fg["size"]
    rec = cubes.concat(rec, cubes.make(kind, fg.pop("labels"), **fg))
    if static and tracks is not None:
        st, _ = static_cubes.build(tracks, size, frames, K_dst=K_static)
        if st is not None:
            rec = cubes.concat(rec, cubes.make("static", st.pop("labels"), **st))
    return rec


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m swivel.extract",
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="stage", required=True)
    r = sub.add_parser("prepare", help="first frames of the video at short side 480 and 720")
    r.add_argument("video"); r.add_argument("work"); r.add_argument("--frames", type=int, default=81)
    g = sub.add_parser("geometry", help="Pi3X depth, intrinsics, camera poses")
    g.add_argument("video"); g.add_argument("work"); g.add_argument("--ckpt", required=True)
    h = sub.add_parser("human", help="SAM 3D Body people, gate and person filter")
    h.add_argument("video"); h.add_argument("work")
    for k in ("--repo", "--ckpt", "--mhr", "--detector"):
        h.add_argument(k, required=True)
    h.add_argument("--hires", help="higher-resolution copy of the same video for SAM 3D Body")
    p = sub.add_parser("points", help="foreground masks and SpatialTrackerV2 tracks")
    p.add_argument("video"); p.add_argument("work")
    for k in ("--repo", "--ckpt", "--sam"):
        p.add_argument(k, required=True)
    p.add_argument("--prompt", help='objects to track, e.g. "a dog."; default: people')
    p.add_argument("--gdino", help="Grounding DINO model directory (with --prompt)")
    c = sub.add_parser("cubes", help="fit, verify and export cubes (numpy only)")
    c.add_argument("work"); c.add_argument("--video", help="also write preview.mp4 over this video")
    c.add_argument("--frames", type=int, default=81); c.add_argument("--no-static", action="store_true")
    a = ap.parse_args(argv)

    if a.stage == "prepare":
        from .prepare import run
        run(a.video, a.work, a.frames)
    elif a.stage == "geometry":
        from .geometry import run
        run(a.video, a.work, a.ckpt)
    elif a.stage == "human":
        from .human_mesh import run
        run(a.video, a.work, a.repo, a.ckpt, a.mhr, a.detector, a.hires)
    elif a.stage == "points":
        if a.prompt and not a.gdino:
            ap.error("--prompt needs --gdino")
        from .points import run
        run(a.video, a.work, a.repo, a.ckpt, a.sam, a.prompt, a.gdino)
    else:
        from .. import cubes
        rec = assemble(a.work, a.frames, not a.no_static)
        out = os.path.join(a.work, "cubes.npz")
        cubes.save(out, rec)
        counts = {k: int((rec["kind"] == k).sum()) for k in cubes.KINDS}
        print(f"[cubes] {out}: {counts}" + (f" -- {rec['reason']}" if str(rec["reason"]) else ""))
        if a.video:
            cubes.render_preview(a.video, rec, os.path.join(a.work, "preview.mp4"))


if __name__ == "__main__":
    main()
