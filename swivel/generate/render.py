import cv2
import numpy as np

from ..cubes import CUBE_FACE_RGB, CUBE_QUADS, cube_corners
from ..media import plan_frame


def render_cube_video(cubes, K, geom, num_frames, active=None):
    if not len(cubes):
        raise ValueError("no cubes to draw")
    n = num_frames
    corners = np.stack([cube_corners(np.asarray(c["pos"], np.float64)[:n],
                                     np.asarray(c["dR"], np.float64)[:n], float(c["size3d"]))
                        for c in cubes])
    frames = np.zeros((n, geom.out_h, geom.out_w, 3), np.uint8)
    for t in range(n):
        cam = corners[:, t]
        uv, _ = geom.project(cam, K[t])
        uvi = np.rint(uv).astype(np.int32)
        for c in np.argsort(-cam[:, :, 2].mean(1)):
            if active is not None and not active[c, t]:
                continue
            v3 = cam[c]
            for f, quad in enumerate(CUBE_QUADS):
                a, b, d = v3[quad[0]], v3[quad[1]], v3[quad[2]]
                if np.cross(b - a, d - a) @ a >= 0:
                    continue
                col = CUBE_FACE_RGB[f]
                cv2.fillConvexPoly(frames[t], uvi[c][quad], (int(col[0]), int(col[1]), int(col[2])),
                                   lineType=cv2.LINE_AA)
    return frames


def pick_static(cubes, K, geom, n, min_sep=0.045):
    keep, seen = [], []
    for i, c in enumerate(cubes):
        if len(keep) == n:
            break
        if not c["static"]:
            continue
        uv, z = geom.project(np.asarray(c["pos"][0], np.float64), K[0])
        if z <= 1e-6 or not (0 <= uv[0] < geom.out_w and 0 <= uv[1] < geom.out_h):
            continue
        if all(np.hypot(*(uv - p)) >= min_sep * geom.out_w for p in seen):
            keep.append(i)
            seen.append(uv)
    return keep


def render_cubes_file(path, out_w, out_h, num_frames, select=None, max_static=4):
    with np.load(path, allow_pickle=False) as z:
        d = {k: z[k] for k in ("size_wh", "fps", "K", "position", "rotation", "valid", "size", "kind")}
    K = d["K"].astype(np.float64)
    if len(K) < num_frames:
        raise ValueError(f"{path} has {len(K)} frames; need {num_frames}")
    cubes = [{"pos": d["position"][i, :num_frames], "dR": d["rotation"][i, :num_frames],
              "size3d": float(d["size"][i]), "static": str(d["kind"][i]) == "static"}
             for i in range(len(d["size"]))]
    geom = plan_frame(*(int(x) for x in d["size_wh"]), out_w, out_h)
    if select is None:
        select = ([i for i, c in enumerate(cubes) if not c["static"]]
                  + pick_static(cubes, K, geom, max_static))
    active = d["valid"][list(select), :num_frames]
    video = render_cube_video([cubes[i] for i in select], K, geom, num_frames, active=active)
    return video, float(d["fps"])
