from dataclasses import dataclass

import numpy as np

from .rigid import kabsch_series, max_deg, pad_series, project_norm, savgol, to_camera

CUBE_FRAC = 0.09
MAX_CUBES = 16


@dataclass
class TrackFilterConfig:
    vis_thr: float = 0.5
    relaxed_vis_frac: float = 0.45
    smooth_win: int = 11
    smooth_poly: int = 2

    outlier_k: float = 4.0
    outlier_floor: float = 0.002
    local_win: int = 9
    max_local_jitter: float = 0.006
    local_bg_margin: float = 4.0
    min_window: int = 32
    pool_window_cover: float = 0.9

    min_move: float = 0.03
    bg_margin: float = 3.0
    max_move_thr: float = 0.15
    max_jitter: float = 0.15
    min_straight: float = 0.12

    cluster_radius_frac: float = 0.45
    cluster_size: int = 120
    min_pts: int = 30
    keep_frac: float = 0.6
    passes: int = 4
    n_bg_clusters: int = 24
    max_candidates: int = 80


@dataclass
class CubeQualityGate:
    max_null_reproj_frac: float = 0.0023
    max_null_rot_deg: float = 12.0
    max_null_resid_pct: float = 8.0

    max_reproj_rel: float = 0.20
    max_reproj_frac: float = 0.016
    max_reproj_p90_frac: float = 0.037
    max_holdout_ratio: float = 1.35
    min_axis_conc: float = 0.45
    min_rot_straight: float = 0.40
    min_thickness: float = 0.12
    min_rot_deg: float = 12.0
    max_rot_deg: float = 150.0
    max_resid_pct: float = 25.0
    rot_null_margin: float = 3.0
    min_vis_frac: float = 0.85
    min_inframe_frac: float = 0.9


def load_tracks(t):
    return {"coords": np.asarray(t["coords"]).astype(np.float64), "visibs": np.asarray(t["visibs"]),
            "labels": np.asarray(t["labels"]).astype(bool),
            "K": np.asarray(t["intrinsics"]).astype(np.float64),
            "extrinsics": np.asarray(t["extrinsics"]).astype(np.float64)}


def scene_scale(coords):
    med = np.median(coords, axis=0)
    return float(np.linalg.norm(med.max(0) - med.min(0)))


def _smooth(x, cfg):
    return savgol(x, cfg.smooth_win, cfg.smooth_poly)


def _fit_sim(A, B, keep_frac=0.7, passes=3, max_scale=1.5, min_keep=12):
    keep = np.ones(len(A), bool)
    s, R, t, r = 1.0, np.eye(3), np.zeros(3), np.zeros(len(A))
    for _ in range(passes):
        a, b = A[keep], B[keep]
        ac, bc = a - a.mean(0), b - b.mean(0)
        U, S, Vt = np.linalg.svd(ac.T @ bc)
        d = np.sign(np.linalg.det(Vt.T @ U.T))
        R = Vt.T @ np.diag([1, 1, d]) @ U.T
        s = float(np.clip((S[:2].sum() + d * S[2]) / max((ac ** 2).sum(), 1e-12),
                          1 / max_scale, max_scale))
        t = b.mean(0) - s * (R @ a.mean(0))
        r = np.linalg.norm(s * (A @ R.T) + t - B, axis=1)
        nk = r <= np.percentile(r[keep], 100 * keep_frac)
        if nk.sum() < min_keep:
            break
        keep = nk
    return s, R, t, float(np.median(r[keep]))


def stabilize(coords, visibs, bg, cfg=None, min_ref=12):
    cfg = cfg or TrackFilterConfig()
    T = len(coords)
    vis = visibs > cfg.vis_thr
    ref = np.where(bg & (vis.mean(0) >= 0.5))[0]
    if len(ref) < min_ref:
        ref = np.where(bg)[0]
    if len(ref) < min_ref:
        return coords.copy(), np.zeros(T)
    target, out, resid = coords[0][ref], coords.copy(), np.zeros(T)
    for _ in range(2):
        out = coords.copy()
        for t in range(T):
            m = vis[t][ref]
            if m.sum() < min_ref:
                m = np.ones(len(ref), bool)
            s, R, tr, r = _fit_sim(coords[t][ref][m], target[m])
            out[t], resid[t] = s * (coords[t] @ R.T) + tr, r
        target = out[:, ref].mean(0)
    return out, resid


def _rolling_rms(r, w):
    w = max(3, w | 1)
    pad = w // 2
    c = np.cumsum(np.pad(r ** 2, ((pad + 1, pad), (0, 0)), mode="edge"), axis=0)
    return np.sqrt((c[w:] - c[:-w]) / w)


def _longest_run(ok, min_len):
    T, N = ok.shape
    best = np.zeros((N, 2), int)
    cur_start = np.zeros(N, int)
    run = np.zeros(N, int)
    for t in range(T):
        started = ok[t] & (run == 0)
        cur_start[started] = t
        run = np.where(ok[t], run + 1, 0)
        better = ok[t] & (run > (best[:, 1] - best[:, 0]))
        best[better, 0], best[better, 1] = cur_start[better], t + 1
    best[(best[:, 1] - best[:, 0]) < min_len] = 0
    return best


def clean_trajectories(world, visibs, scale, cfg, bg=None):
    sm = _smooth(world, cfg)
    r = np.linalg.norm(world - sm, axis=2)
    s = np.percentile(r, 40, axis=0) * 1.4826
    thr = np.maximum(cfg.outlier_k * s, cfg.outlier_floor * scale)
    out = r > thr
    clean = np.where(out[..., None], sm, world)
    sm2 = _smooth(clean, cfg)
    r2 = np.linalg.norm(clean - sm2, axis=2)
    local = _rolling_rms(r2, cfg.local_win) / max(scale, 1e-9)
    bar = cfg.max_local_jitter
    if bg is not None and bg.any():
        bar = max(bar, cfg.local_bg_margin * float(np.median(local[:, bg])))
    ok = (local <= bar) & (visibs > cfg.vis_thr) & ~out
    win = _longest_run(ok, cfg.min_window)
    return {"clean": clean, "outlier": out, "local_jitter": local, "jitter_bar": bar,
            "window": win, "win_len": win[:, 1] - win[:, 0]}


def track_stats(world, visibs, scale, cfg, window=None):
    T, N = world.shape[:2]
    sm = _smooth(world, cfg)
    step = np.linalg.norm(np.diff(sm, axis=0), axis=2)
    res = ((world - sm) ** 2).sum(2)
    vis = (visibs > cfg.vis_thr).astype(np.float64)
    if window is None:
        window = np.tile([0, T], (N, 1))
    a, b = window[:, 0], np.maximum(window[:, 1], window[:, 0] + 1)
    cs = np.pad(np.cumsum(step, axis=0), ((1, 0), (0, 0)))
    cr = np.pad(np.cumsum(res, axis=0), ((1, 0), (0, 0)))
    cv = np.pad(np.cumsum(vis, axis=0), ((1, 0), (0, 0)))
    n = np.arange(N)
    L = np.maximum(b - a, 1)
    move = (cs[b - 1, n] - cs[a, n]) / np.maximum(L - 1, 1) * max(T - 1, 1) / max(scale, 1e-9)
    jit = np.sqrt((cr[b, n] - cr[a, n]) / L) / max(scale, 1e-9)
    net = (np.linalg.norm(sm[b - 1, n] - sm[a, n], axis=1) / np.maximum(L - 1, 1)
           * max(T - 1, 1) / max(scale, 1e-9))
    return {"move": move, "jitter": jit, "net": net,
            "jitter_ratio": jit / np.maximum(move, 1e-9),
            "straight": net / np.maximum(move, 1e-9),
            "vis_frac": (cv[b, n] - cv[a, n]) / L,
            "win_len": b - a}


def background_noise(st, labels, vis_frac):
    bg = ~labels & (vis_frac >= 0.9)
    if bg.sum() < 20:
        bg = ~labels & (vis_frac >= 0.5)
    return round(float(np.median(st["move"][bg])), 4) if bg.any() else 0.0


def _trim_fit(cam, idx, cfg):
    for _ in range(cfg.passes):
        if len(idx) <= cfg.min_pts:
            break
        _, res = kabsch_series(cam[0][idx], cam[1:, idx])
        worst = res.max(0)
        keep = worst <= np.percentile(worst, 100 * cfg.keep_frac)
        if keep.sum() < cfg.min_pts:
            break
        idx = idx[keep]
    P0 = cam[0][idx]
    rad = float(np.linalg.norm(P0 - P0.mean(0), axis=1).mean())
    dR, resid = kabsch_series(P0, cam[:, idx])
    return dR, idx, rad, float(np.median(resid.mean(1)))


def global_rotation(cam, bg_pool, cfg):
    if len(bg_pool) < cfg.min_pts:
        return np.tile(np.eye(3), (len(cam), 1, 1))
    return _trim_fit(cam, bg_pool, cfg)[0]


def pick_cluster(cam, centre_idx, pool, radius, cfg):
    link = np.linalg.norm(cam[:, pool] - cam[:, centre_idx][:, None], axis=2)
    near = link[0] < radius
    if near.sum() < cfg.min_pts:
        return None
    aff = np.where(near, link.std(0) / np.maximum(link.mean(0), 1e-9), np.inf)
    return pool[np.argsort(aff)[:min(cfg.cluster_size, int(near.sum()))]]


def gate_clip(info, gate):
    null = info.get("null")
    if not null:
        return "no_background_reference"
    for reason, ok in (("null_reproj", null["reproj_med"] <= gate.max_null_reproj_frac),
                       ("null_rotation", null["rot_p95"] <= gate.max_null_rot_deg),
                       ("null_resid", null["resid_med"] <= gate.max_null_resid_pct)):
        if not ok:
            return reason
    return None


def _rot_traj(R):
    inc = np.einsum("tij,tkj->tik", R[1:], R[:-1])
    ang = np.arccos(np.clip((np.trace(inc, axis1=1, axis2=2) - 1) / 2, -1, 1))
    v = np.stack([inc[:, 2, 1] - inc[:, 1, 2], inc[:, 0, 2] - inc[:, 2, 0],
                  inc[:, 1, 0] - inc[:, 0, 1]], -1)
    nrm = np.linalg.norm(v, axis=1, keepdims=True)
    axis = np.divide(v, nrm, out=np.zeros_like(v), where=nrm > 1e-12)
    path = float(np.degrees(ang.sum()))
    net = max_deg(R)
    return {"rot_deg": round(net, 1), "rot_path_deg": round(path, 1),
            "rot_straight": round(net / max(path, 1e-9), 3),
            "axis_conc": round(float(np.linalg.norm((axis * ang[:, None]).sum(0))
                                     / max(ang.sum(), 1e-12)), 3)}


def inframe_frac(cam_xyz, K, ref_wh):
    uv, z = project_norm(cam_xyz, K, ref_wh)
    return float((((uv >= 0) & (uv <= 1)).all(-1) & (z > 1e-6)).mean())


def _reproj(cam, idx, dR, K, ref_wh):
    P0 = cam[0][idx]
    pred = np.einsum("tij,nj->tni", dR, P0 - P0.mean(0)) + cam[:, idx].mean(1)[:, None]
    W = ref_wh[0]
    scl = np.array([1.0, ref_wh[1] / W])
    uvo = project_norm(cam[:, idx], K, ref_wh)[0] * scl
    e = np.linalg.norm(project_norm(pred, K, ref_wh)[0] * scl - uvo, axis=2)
    rad = np.linalg.norm(uvo - uvo.mean(1, keepdims=True), axis=2).mean(1)
    return (float(np.median(e)), float(np.percentile(e, 90)),
            float(np.median(e / np.maximum(rad[:, None], 1e-9))))


def _resid_pct(cam, idx):
    P0 = cam[0][idx]
    rad = float(np.linalg.norm(P0 - P0.mean(0), axis=1).mean())
    _, res = kabsch_series(P0, cam[:, idx])
    return 100 * float(np.median(res.mean(1))) / max(rad, 1e-9)


def measure_cluster(cam, centre_idx, pool, radius, K, ref_wh, cfg, Rg=None):
    idx = pick_cluster(cam, centre_idx, pool, radius, cfg)
    if idx is None:
        return None
    dR, idx, rad, resid = _trim_fit(cam, idx, cfg)
    P0 = cam[0][idx]
    sv = np.linalg.svd(P0 - P0.mean(0), compute_uv=False)
    err, p90, rel_cube = _reproj(cam, idx, dR, K, ref_wh)
    odd = pick_cluster(cam[1::2], centre_idx, pool, radius, cfg)
    ratio = np.inf
    if odd is not None:
        _, oi, _, _ = _trim_fit(cam[1::2], odd, cfg)
        ins = _resid_pct(cam[1::2], oi)
        ratio = _resid_pct(cam[0::2], oi) / max(ins, 1e-9)
    rel = dR if Rg is None else np.einsum("tij,tkj->tik", dR, Rg)
    m = {"n_verts": int(len(idx)), "patch_radius": round(rad, 4), "idx": idx,
         "resid_pct": round(100 * resid / max(rad, 1e-9), 2),
         "reproj_frac": round(err, 5), "reproj_p90_frac": round(p90, 5),
         "reproj_rel": round(rel_cube, 3),
         "holdout_ratio": round(float(min(ratio, 99)), 2),
         "thickness": round(float(sv[2] / max(sv[0], 1e-12)), 3),
         "rot_deg_cam": round(max_deg(dR), 1)}
    m.update(_rot_traj(rel))
    return dR, m


def background_null(cam, bg_pool, K, ref_wh, cfg, Rg=None, seed=0):
    if len(bg_pool) < cfg.min_pts:
        return None
    rng = np.random.default_rng(seed)
    rots, reps, resids = [], [], []
    for i in rng.choice(bg_pool, min(cfg.n_bg_clusters, len(bg_pool)), replace=False):
        d0 = np.linalg.norm(cam[0][bg_pool] - cam[0][i], axis=1)
        k = min(cfg.cluster_size, len(bg_pool) - 1)
        r = float(np.partition(d0, k)[k]) * 1.001
        out = measure_cluster(cam, i, bg_pool, r, K, ref_wh, cfg, Rg)
        if out is None:
            continue
        rots.append(out[1]["rot_deg"])
        reps.append(out[1]["reproj_frac"])
        resids.append(out[1]["resid_pct"])
    if not rots:
        return None
    return {"n": len(rots), "rot_p95": round(float(np.percentile(rots, 95)), 1),
            "reproj_med": round(float(np.median(reps)), 5),
            "resid_med": round(float(np.median(resids)), 1)}


def gate_cube(m, null, gate):
    rot_floor = gate.min_rot_deg
    if null:
        rot_floor = max(rot_floor, gate.rot_null_margin * null["rot_p95"])
    for reason, ok in (
        ("reproj", m["reproj_rel"] <= gate.max_reproj_rel),
        ("reproj_abs", m["reproj_frac"] <= gate.max_reproj_frac),
        ("reproj_tail", m["reproj_p90_frac"] <= gate.max_reproj_p90_frac),
        ("overfit", m["holdout_ratio"] <= gate.max_holdout_ratio),
        ("not_rigid", m["resid_pct"] <= gate.max_resid_pct),
        ("planar_cluster", m["thickness"] >= gate.min_thickness),
        ("rotates_too_little", m["rot_deg"] >= rot_floor),
        ("rotation_implausible", m["rot_deg"] <= gate.max_rot_deg),
        ("axis_wanders", m["axis_conc"] >= gate.min_axis_conc),
        ("rotation_jitters", m["rot_straight"] >= gate.min_rot_straight),
        ("occluded", m.get("vis_frac", 1.0) >= gate.min_vis_frac),
        ("off_frame", m.get("inframe_frac", 1.0) >= gate.min_inframe_frac),
    ):
        if not ok:
            return reason
    return None


def cube_quality(m, gate):
    def r(x, lo, hi):
        return float(np.clip((x - lo) / (hi - lo), 0, 1))
    return round(float(np.mean([
        r(m["rot_deg"], gate.min_rot_deg, 60.0),
        1 - r(m["reproj_rel"], 0.0, gate.max_reproj_rel),
        1 - r(m["holdout_ratio"], 1.0, gate.max_holdout_ratio),
        r(m["axis_conc"], gate.min_axis_conc, 1.0),
        r(m["rot_straight"], gate.min_rot_straight, 1.0),
        1 - r(m["resid_pct"], 0.0, gate.max_resid_pct),
    ])), 3)


def prepare(d, cfg, num_frames=None):
    labels = d["labels"]
    T = len(d["coords"]) if num_frames is None else min(num_frames, len(d["coords"]))
    coords, visibs = d["coords"][:T], d["visibs"][:T]
    world, _ = stabilize(coords, visibs, ~labels, cfg)
    scale = scene_scale(world)
    tr = clean_trajectories(world, visibs, scale, cfg, bg=~labels)
    st = track_stats(tr["clean"], visibs, scale, cfg, tr["window"])
    clean_raw = np.where(tr["outlier"][..., None], _smooth(coords, cfg), coords)
    cam = _smooth(to_camera(clean_raw, d["extrinsics"], T), cfg)
    bg_pool = np.where((~labels) & (tr["win_len"] >= cfg.min_window))[0]
    if len(bg_pool) < cfg.min_pts:
        bg_pool = np.where((~labels) & (st["vis_frac"] >= cfg.relaxed_vis_frac))[0]
    return dict(T=T, labels=labels, scale=scale, tr=tr, st=st, cam=cam,
                K=np.asarray(d["K"])[:T], bg_pool=bg_pool)


def filter_tracks(d, cfg=None, gate=None, ref_wh=(854, 480), num_frames=None):
    cfg, gate = cfg or TrackFilterConfig(), gate or CubeQualityGate()
    p = prepare(d, cfg, num_frames)
    T, labels, tr, st, cam, K = (p[k] for k in ("T", "labels", "tr", "st", "cam", "K"))
    win, wlen = tr["window"], tr["win_len"]
    info = {"n_frames": T, "bg_noise": background_noise(st, labels, st["vis_frac"])}
    rejected = {}

    def reject(reason, k=1):
        if k:
            rejected[reason] = rejected.get(reason, 0) + k

    good = labels & (wlen >= cfg.min_window)
    reject("no_clean_window", int((labels & ~good).sum()))
    move_thr = min(max(cfg.min_move, cfg.bg_margin * info["bg_noise"]), cfg.max_move_thr)
    for reason, passes in (("not_moving", st["move"] >= move_thr),
                           ("jittery", st["jitter_ratio"] <= cfg.max_jitter),
                           ("vibrating", st["straight"] >= cfg.min_straight)):
        reject(reason, int((good & ~passes).sum()))
        good &= passes

    fg_ok = labels & (wlen >= cfg.min_window)
    fg0 = cam[0][fg_ok] if fg_ok.sum() >= cfg.min_pts else cam[0][labels] if labels.any() else cam[0]
    extent = float(np.linalg.norm(np.percentile(fg0, 97, axis=0) - np.percentile(fg0, 3, axis=0)))
    radius = cfg.cluster_radius_frac * extent
    Rg = global_rotation(cam, p["bg_pool"], cfg)
    null = background_null(cam, p["bg_pool"], K, ref_wh, cfg, Rg)
    info.update(fg_extent=round(extent, 3), null=null)

    cand = np.where(good)[0]
    cand = cand[np.argsort(-st["move"][cand])]
    if len(cand) > cfg.max_candidates:
        cand = cand[np.linspace(0, len(cand) - 1, cfg.max_candidates).round().astype(int)]

    rows = np.arange(T)[:, None]
    ok_frames = (rows >= win[None, :, 0]) & (rows < win[None, :, 1])
    kept = []
    for i in cand:
        a, b = int(win[i, 0]), int(win[i, 1])
        pool = np.where(labels & (ok_frames[a:b].mean(0) >= cfg.pool_window_cover))[0]
        if len(pool) < cfg.min_pts:
            reject("no_pool_in_window")
            continue
        camw = cam[a:b]
        Rgw = np.einsum("tij,kj->tik", Rg[a:b], Rg[a])
        out = measure_cluster(camw, i, pool, radius, K[a:b], ref_wh, cfg, Rgw)
        if out is None:
            reject("cluster_too_small")
            continue
        dR, m = out
        posw = camw[:, i]
        m["vis_frac"] = round(float(st["vis_frac"][i]), 3)
        m["inframe_frac"] = round(inframe_frac(posw, K[a:b], ref_wh), 3)
        m["window"] = (a, b)
        m["win_len"] = b - a
        why = gate_cube(m, null, gate)
        if why:
            reject(why)
            continue
        centre_w = camw[:, pool].mean(1)
        cluster = m.pop("idx")
        kept.append({
            "track": int(i), "dR": pad_series(dR, a, b, T), "pos": pad_series(posw, a, b, T),
            "cluster_idx": cluster, "quality": cube_quality(m, gate),
            "path_frac": float(np.linalg.norm(np.diff(posw - centre_w, axis=0), axis=1).sum()
                               / max(extent, 1e-9)),
            "move": round(float(st["move"][i]), 4),
            "jitter_ratio": round(float(st["jitter_ratio"][i]), 4),
            "straight": round(float(st["straight"][i]), 3),
            **m,
        })
    kept.sort(key=lambda k: -k["quality"])
    info["clip_reject"] = gate_clip(info, gate)
    info["accept"] = bool(kept) and info["clip_reject"] is None
    return kept, rejected, info


def window_mask(kept, T):
    t = np.arange(T)
    win = np.array([c["window"] for c in kept], np.int32).reshape(-1, 2)
    return (t[None, :] >= win[:, :1]) & (t[None, :] < win[:, 1:2])


def build(t, num_frames=81, max_cubes=MAX_CUBES):
    d = load_tracks(t)
    kept, _, info = filter_tracks(d, ref_wh=tuple(int(x) for x in t["size_wh"]),
                                  num_frames=num_frames)
    if not info["accept"]:
        return None, info["clip_reject"] or "no cube passed"
    cubes = kept[:max_cubes]
    col = lambda key: np.array([c[key] for c in cubes], np.float64)
    return {"labels": [f"part_{i}" for i in range(len(cubes))],
            "position": np.stack([c["pos"] for c in cubes]),
            "rotation": np.stack([c["dR"] for c in cubes]),
            "valid": window_mask(cubes, info["n_frames"]),
            "size": round(CUBE_FRAC * info["fg_extent"], 6),
            "rot_deg": col("rot_deg"), "resid_pct": col("resid_pct"), "quality": col("quality"),
            "path_frac": col("path_frac"), "inframe_frac": col("inframe_frac"),
            "reproj_frac": col("reproj_frac"), "n_points": col("n_verts")}, None
