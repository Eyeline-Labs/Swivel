from dataclasses import dataclass

import numpy as np
from scipy.signal import savgol_filter

from .rigid import angles_deg, kabsch_series, savgol, to_camera

CUBE_SIZE = 0.10

JOINT_NAME = {
    0: "nose", 1: "eye_L", 2: "eye_R", 3: "ear_L", 4: "ear_R",
    5: "shoulder_L", 6: "shoulder_R", 7: "elbow_L", 8: "elbow_R",
    9: "wrist_L", 10: "wrist_R", 11: "hip_L", 12: "hip_R",
    13: "knee_L", 14: "knee_R", 15: "ankle_L", 16: "ankle_R",
}
JOINT_NAME.update({i: "foot" for i in range(17, 21)})
JOINT_NAME.update({i: "hand" for i in range(21, 63)})
JOINT_NAME.update({i: "torso_surf" for i in range(63, 70)})

EXCLUDED_PARTS = frozenset({"elbow_L", "elbow_R"})


def name_of(j):
    return JOINT_NAME.get(int(j), f"j{int(j)}")


def label_of(j):
    return name_of(j) if int(j) <= 16 else f"{name_of(j)}_{int(j)}"


@dataclass
class CubeMotionFilter:
    max_resid_pct: float = 6.0
    min_rot_deg: float = 5.0
    patch_radius_frac: float = 0.11
    min_pts: int = 18
    keep_frac: float = 0.75
    passes: int = 3
    exclude_parts: bool = True
    min_inframe_frac: float = 0.5


@dataclass
class ShakeFilter:
    base: float = 0.25
    slack: tuple = (("foot", 3.0), ("hand", 3.0),
                    ("ankle_L", 2.4), ("ankle_R", 2.4), ("wrist_L", 2.4), ("wrist_R", 2.4),
                    ("knee_L", 2.2), ("knee_R", 2.2), ("elbow_L", 2.2), ("elbow_R", 2.2))

    def ceiling(self, joint):
        return self.base * dict(self.slack).get(name_of(joint), 1.0)


LADDER = (13, 11, 9, 7, 5)
PASSES, TOL, ROT_WIN = 2, 0.50, 9


def inside(pts, K, W, H):
    K = np.asarray(K)
    z = np.clip(pts[..., 2], 1e-6, None)
    sh = (-1,) + (1,) * (pts.ndim - 2)
    u = K[:, 0, 0].reshape(sh) * pts[..., 0] / z + K[:, 0, 2].reshape(sh)
    v = K[:, 1, 1].reshape(sh) * pts[..., 1] / z + K[:, 1, 2].reshape(sh)
    return (u >= 0) & (u < W) & (v >= 0) & (v < H)


def patch_rotation(vcam, j3d, radius, min_pts=18, keep_frac=0.75, passes=3):
    d0 = np.linalg.norm(vcam[0] - j3d[0], axis=1)
    idx = np.where(d0 < radius)[0]
    if len(idx) < min_pts:
        return None, f"only {len(idx)} verts within {radius:.3f}"
    for _ in range(passes):
        if len(idx) <= min_pts:
            break
        _, res = kabsch_series(vcam[0][idx], vcam[1:, idx])
        worst = res.max(0) if len(res) else np.zeros(len(idx))
        keep = worst <= np.percentile(worst, 100 * keep_frac)
        if keep.sum() < min_pts:
            break
        idx = idx[keep]
    P0 = vcam[0][idx]
    rad = float(np.linalg.norm(P0 - P0.mean(0), axis=1).mean())
    dR, resid = kabsch_series(P0, vcam[:, idx])
    return dR, {
        "n_verts": int(len(idx)),
        "patch_radius": round(rad, 4),
        "resid_pct": round(100 * float(np.median(resid.mean(1))) / max(rad, 1e-9), 2),
        "rot_deg": round(float(np.max(angles_deg(dR))), 1),
    }


def filter_joints(vcam, jcam, K, W, H, cfg=None):
    cfg = cfg or CubeMotionFilter()
    span = float(np.linalg.norm(vcam[0].max(0) - vcam[0].min(0)))
    radius = cfg.patch_radius_frac * span
    centre_t = vcam.mean(1)
    kept, rejected = [], {}

    def reject(reason):
        rejected[reason] = rejected.get(reason, 0) + 1

    for j in range(jcam.shape[1]):
        if cfg.exclude_parts and name_of(j) in EXCLUDED_PARTS:
            reject("excluded_part")
            continue
        dR, diag = patch_rotation(vcam, jcam[:, j], radius=radius, min_pts=cfg.min_pts,
                                  keep_frac=cfg.keep_frac, passes=cfg.passes)
        if dR is None:
            reject("patch_too_small")
            continue
        if diag["resid_pct"] > cfg.max_resid_pct:
            reject("not_rigid")
            continue
        if diag["rot_deg"] < cfg.min_rot_deg:
            reject("rotates_too_little")
            continue
        inframe = float(inside(jcam[:, j], np.asarray(K)[:len(jcam)], W, H).mean())
        if inframe < cfg.min_inframe_frac:
            reject("off_frame")
            continue
        pos = jcam[:, j]
        kept.append({"joint": j, "dR": dR, "pos": pos, "inframe_frac": inframe,
                     "path_frac": float(np.linalg.norm(np.diff(pos - centre_t, axis=0),
                                                       axis=1).sum() / span),
                     **diag})
    return kept, rejected


def filter_clip(coords, labels, extrinsics, num_frames, person_sel, K, W, H, cfg=None):
    n = min(num_frames, coords.shape[0])
    vcam = to_camera(coords[:, person_sel & (labels == 1)], extrinsics, n)
    jcam = to_camera(coords[:, person_sel & (labels == 2)], extrinsics, n)
    return filter_joints(vcam, jcam, K, W, H, cfg)


def deshake(coords, labels, person_sel, extrinsics, passes=PASSES, tol=TOL):
    T = len(coords)
    idx = np.where(person_sel)[0]
    vsel = person_sel & (labels == 1)
    out = np.asarray(coords, float)
    for _ in range(passes):
        cam = to_camera(out, extrinsics, T)
        span = float(np.linalg.norm(cam[0][vsel].max(0) - cam[0][vsel].min(0)))
        sub, world = cam[:, idx], out[:, idx]
        rng = np.linalg.norm(sub - sub.mean(0), axis=2).mean(0) / max(span, 1e-9)
        res, sm = {}, {}
        for w in LADDER:
            res[w] = np.sqrt(((sub - savgol(sub, w)) ** 2).sum(2).mean(0)) / max(span, 1e-9)
            sm[w] = savgol(world, w)
        pick = np.full(len(idx), LADDER[-1])
        done = np.zeros(len(idx), bool)
        for w in LADDER:
            ok = (~done) & (res[w] <= tol * np.maximum(rng, 1e-9))
            pick[ok], done = w, done | ok
        nxt = np.array(out, copy=True)
        for w in LADDER:
            m = pick == w
            if m.any():
                nxt[:, idx[m]] = sm[w][:, m]
        out = nxt
    return out


def smooth_rotation(dR, win=ROT_WIN, poly=2):
    w = min(win | 1, (len(dR) // 2) * 2 - 1)
    if w <= poly:
        return dR
    S = savgol_filter(np.asarray(dR, float).reshape(len(dR), 9), w, poly, axis=0)
    U, _, Vt = np.linalg.svd(S.reshape(-1, 3, 3))
    U[:, :, 2] *= np.sign(np.linalg.det(U @ Vt))[:, None]
    return U @ Vt


def rotation_tremor(dR, win=11, poly=2):
    inc = np.einsum("tij,tkj->tik", dR[1:], dR[:-1])
    ang = angles_deg(inc)
    w = min(win | 1, (len(ang) // 2) * 2 - 1)
    if w <= poly:
        return 0.0
    return float(np.median(np.abs(ang - savgol_filter(ang, w, poly))))


def build(h, num_frames=81, cfg=None, shake=None):
    cfg, shake = cfg or CubeMotionFilter(), shake or ShakeFilter()
    ok = np.asarray(h["person_ok"], bool)
    if not ok.any():
        return None, str(h["reason"]) or "all persons filtered"
    coords, labels = np.asarray(h["coords"]), np.asarray(h["labels"])
    extr, K, pid = np.asarray(h["extrinsics"]), np.asarray(h["intrinsics"]), np.asarray(h["person_id"])
    W, H = (int(x) for x in h["size_wh"])
    cand = [p for p in np.flatnonzero(ok).tolist() if (pid == p).any()]
    if not cand:
        return None, "valid person not in coords"
    person = max(cand, key=lambda p: int(((labels == 1) & (pid == p)).sum()))
    sel = pid == person
    T = min(num_frames, len(coords))

    raw, _ = filter_clip(coords, labels, extr, T, sel, K, W, H, cfg)
    if not raw:
        return None, "no joint passed the filter"
    sm = deshake(coords[:T], labels, sel, extr[:T])
    smoothed, _ = filter_clip(sm, labels, extr, T, sel, K, W, H,
                              CubeMotionFilter(max_resid_pct=1e9))
    by = {k["joint"]: k for k in smoothed}

    out = []
    for k in raw:
        src = by.get(k["joint"], k)
        dR = smooth_rotation(src["dR"][:T], ROT_WIN)
        tremor = np.float32(rotation_tremor(dR))
        pos = np.asarray(src["pos"][:T], np.float32)
        inframe = float(inside(pos.astype(np.float64), K[:T], W, H).mean())
        if inframe < cfg.min_inframe_frac or tremor > shake.ceiling(k["joint"]):
            continue
        out.append(dict(joint=k["joint"], dR=dR, pos=pos, shake=tremor, inframe=inframe,
                        rot_deg=k["rot_deg"], resid_pct=k["resid_pct"],
                        path_frac=k.get("path_frac", 0.0), n_verts=k["n_verts"]))
    if not out:
        return None, "every cube shakes above its ceiling"
    scale = round(float(np.asarray(h["person_scale"])[person]), 5)
    col = lambda key: np.array([c[key] for c in out], np.float64)
    return {"labels": [label_of(c["joint"]) for c in out],
            "position": np.stack([c["pos"] for c in out]),
            "rotation": np.stack([c["dR"] for c in out]),
            "valid": np.ones((len(out), T), bool),
            "size": CUBE_SIZE * scale,
            "rot_deg": col("rot_deg"), "resid_pct": col("resid_pct"), "shake": col("shake"),
            "path_frac": col("path_frac"), "inframe_frac": col("inframe"),
            "n_points": col("n_verts")}, None
