import numpy as np

KINDS = ("human", "object", "static")
STATS = ("rot_deg", "resid_pct", "quality", "shake", "path_frac", "inframe_frac",
         "reproj_frac", "n_points")

CUBE_VERTS = np.array([
    [-.5, -.5, -.5], [+.5, -.5, -.5], [+.5, +.5, -.5], [-.5, +.5, -.5],
    [-.5, -.5, +.5], [+.5, -.5, +.5], [+.5, +.5, +.5], [-.5, +.5, +.5],
], np.float64)
CUBE_QUADS = np.array([[0, 3, 2, 1], [4, 5, 6, 7], [0, 4, 7, 3],
                       [1, 2, 6, 5], [0, 1, 5, 4], [3, 7, 6, 2]], np.int32)
CUBE_FACE_RGB = np.array([[255, 255, 255], [255, 255, 0], [0, 230, 230],
                          [75, 240, 0], [30, 30, 255], [255, 10, 10]], np.uint8)
_D = np.diag([-1.0, -1.0, 1.0])


def empty(T, size_wh, fps, K, world_to_camera, reason=""):
    return {"size_wh": np.asarray(size_wh, np.int32), "fps": np.float32(fps),
            "K": np.asarray(K[:T], np.float32),
            "world_to_camera": np.asarray(world_to_camera[:T], np.float32),
            "position": np.zeros((0, T, 3), np.float32),
            "rotation": np.zeros((0, T, 3, 3), np.float32),
            "valid": np.zeros((0, T), bool), "size": np.zeros(0, np.float32),
            "kind": np.zeros(0, "<U6"), "label": np.zeros(0, "<U16"),
            "reason": np.str_(reason), **{k: np.zeros(0, np.float32) for k in STATS}}


def make(kind, labels, position, rotation, valid, size, **stats):
    n = len(labels)
    out = {"position": np.asarray(position, np.float32).reshape(n, -1, 3),
           "rotation": np.asarray(rotation, np.float32).reshape(n, -1, 3, 3),
           "valid": np.asarray(valid, bool).reshape(n, -1),
           "size": np.broadcast_to(np.asarray(size, np.float32), (n,)).copy(),
           "kind": np.full(n, kind, "<U6"), "label": np.asarray(labels, "<U16")}
    for k in STATS:
        out[k] = np.asarray(stats.get(k, np.full(n, np.nan)), np.float32).reshape(n)
    return out


def concat(rec, part):
    keys = ("position", "rotation", "valid", "size", "kind", "label") + STATS
    return {**rec, **{k: np.concatenate([rec[k], part[k]]) for k in keys}}


def validate(d):
    T = d["K"].shape[0]
    N = d["position"].shape[0]
    want = {"size_wh": (2,), "fps": (), "K": (T, 3, 3), "world_to_camera": (T, 4, 4),
            "position": (N, T, 3), "rotation": (N, T, 3, 3), "valid": (N, T), "size": (N,),
            "kind": (N,), "label": (N,), "reason": (), **{k: (N,) for k in STATS}}
    for k, shape in want.items():
        if k not in d:
            raise ValueError(f"missing key {k}")
        if np.shape(d[k]) != shape:
            raise ValueError(f"{k} has shape {np.shape(d[k])}, expected {shape}")
    if d["valid"].dtype != bool:
        raise ValueError("valid must be bool")
    bad = sorted(set(d["kind"].tolist()) - set(KINDS))
    if bad:
        raise ValueError(f"unknown kind {bad}")
    if not (np.isfinite(d["position"]).all() and np.isfinite(d["rotation"]).all()):
        raise ValueError("position and rotation must be finite")
    if N and np.abs(np.linalg.det(d["rotation"].astype(np.float64)) - 1).max() > 1e-3:
        raise ValueError("rotation is not a rotation")
    return d


def save(path, d):
    validate(d)
    np.savez(path, **d)


def load(path):
    with np.load(path, allow_pickle=False) as z:
        return validate({k: z[k] for k in z.files})


def corner_to_camera(t_obj):
    z = t_obj / max(np.linalg.norm(t_obj), 1e-9)
    y = np.array([0.0, 1.0, 0.0]) - np.dot(np.array([0.0, 1.0, 0.0]), z) * z
    y /= max(np.linalg.norm(y), 1e-9)
    R = np.stack([np.cross(y, z), y, z], axis=1)
    ay = np.radians(45.0)
    roty = np.array([[np.cos(ay), 0, np.sin(ay)], [0, 1, 0], [-np.sin(ay), 0, np.cos(ay)]])
    ax = -np.arctan(1 / np.sqrt(2))
    rotx = np.array([[1, 0, 0], [0, np.cos(ax), -np.sin(ax)], [0, np.sin(ax), np.cos(ax)]])
    return R @ rotx @ roty


def cube_corners(position, rotation, size):
    position = np.asarray(position, np.float64)
    m0 = _D @ corner_to_camera(_D @ position[0])
    rot = np.einsum("tij,jk->tik", np.asarray(rotation, np.float64), m0) * float(size)
    return np.einsum("tij,vj->tvi", rot, CUBE_VERTS) + position[:, None, :]


def draw_cubes(img, corners, K, active=None, bgr=True):
    import cv2
    z = np.clip(corners[..., 2], 1e-6, None)
    u = K[0, 0] * corners[..., 0] / z + K[0, 2]
    v = K[1, 1] * corners[..., 1] / z + K[1, 2]
    uvi = np.rint(np.stack([u, v], -1)).astype(np.int32)
    for c in np.argsort(-corners[:, :, 2].mean(1)):
        if active is not None and not active[c]:
            continue
        v3 = corners[c]
        for f, quad in enumerate(CUBE_QUADS):
            a, b, d = v3[quad[0]], v3[quad[1]], v3[quad[2]]
            if np.cross(b - a, d - a) @ a >= 0:
                continue
            col = CUBE_FACE_RGB[f][::-1] if bgr else CUBE_FACE_RGB[f]
            cv2.fillConvexPoly(img, uvi[c][quad], tuple(int(x) for x in col),
                               lineType=cv2.LINE_AA)
    return img


def render_preview(video, d, out):
    from .media import read_video, write_video
    W, H = (int(x) for x in d["size_wh"])
    T = d["K"].shape[0]
    frames, _ = read_video(video, 0, T)
    corners = [cube_corners(d["position"][n], d["rotation"][n], d["size"][n])
               for n in range(len(d["size"]))]
    out_frames = []
    for t, img in enumerate(frames):
        if img.shape[:2] != (H, W):
            import cv2
            img = cv2.resize(img, (W, H), interpolation=cv2.INTER_AREA)
        img = np.ascontiguousarray(img)
        if corners:
            draw_cubes(img, np.stack([c[t] for c in corners]), d["K"][t].astype(np.float64),
                       d["valid"][:, t], bgr=False)
        out_frames.append(img)
    write_video(out, np.stack(out_frames), float(d["fps"]) or 16.0)
    return out
