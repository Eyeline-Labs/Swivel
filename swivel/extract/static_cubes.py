import zlib
from dataclasses import dataclass

import numpy as np

from .object_cubes import (
    TrackFilterConfig, background_noise, background_null, global_rotation, inframe_frac,
    load_tracks, measure_cluster, prepare,
)
from .rigid import pad_series, project_norm


@dataclass
class StaticConfig:
    n_cubes: int = 20
    max_move_frac: float = 1.00
    max_move_abs: float = 0.010
    min_win_frac: float = 0.85
    min_vis_frac: float = 0.90
    max_jitter: float = 0.004
    min_inframe_frac: float = 0.85
    max_resid_pct: float = 20.0
    resid_null_margin: float = 1.2
    max_reproj_null_margin: float = 1.5
    max_rot_excess_deg: float = 4.0
    min_sep_3d_frac: float = 0.015
    min_sep_2d_frac: float = 0.045
    hard_sep_scale: float = 0.5
    max_candidates: int = 160
    random_init_rot: bool = True


def _rand_rot(seed):
    u1, u2, u3 = np.random.default_rng(seed).random(3)
    r1, r2 = np.sqrt(1 - u1), np.sqrt(u1)
    t1, t2 = 2 * np.pi * u2, 2 * np.pi * u3
    x, y, z, w = r1 * np.sin(t1), r1 * np.cos(t1), r2 * np.sin(t2), r2 * np.cos(t2)
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
        [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
        [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])


def _pick_spread(kept, K, ref_wh, scale, s, T):
    C = len(kept)
    pos = np.stack([k["pos"][:T] for k in kept])
    uv, z = project_norm(pos.transpose(1, 0, 2), K[:T], ref_wh)
    uv, z = uv.transpose(1, 0, 2), z.transpose(1, 0)
    act = np.zeros(z.shape, bool)
    for i, k in enumerate(kept):
        a, b = k["window"]
        act[i, a:b] = True
    act &= z > 1e-6
    p3 = np.stack([k["pos"][k["window"][0]] for k in kept])
    d3 = np.linalg.norm(p3[:, None] - p3[None, :], axis=-1) / max(scale, 1e-9)
    co = act[:, None] & act[None, :]
    duv = np.linalg.norm(uv[:, None] - uv[None, :], axis=-1)
    gap = np.where(co, duv, np.nan)
    with np.errstate(invalid="ignore"):
        gap = np.nanmedian(gap, axis=-1)
    gap = np.where(co.any(-1), gap, np.inf)
    picked = [0]
    for f in (1.0, s.hard_sep_scale):
        ok = (d3 >= f * s.min_sep_3d_frac) & (gap >= f * s.min_sep_2d_frac)
        np.fill_diagonal(ok, True)
        while len(picked) < s.n_cubes:
            free = [j for j in range(C) if j not in picked and ok[j, picked].all()]
            if not free:
                break
            picked.append(max(free, key=lambda j: gap[j, picked].min()))
        if len(picked) >= s.n_cubes:
            break
    return picked


def pick_static(d, name, cfg=None, scfg=None, ref_wh=(854, 480), num_frames=None):
    cfg = cfg or TrackFilterConfig()
    s = scfg or StaticConfig()
    p = prepare(d, cfg, num_frames)
    T, labels, scale, tr, st, cam, K, bg_pool = (
        p[k] for k in ("T", "labels", "scale", "tr", "st", "cam", "K", "bg_pool"))
    win, wlen = tr["window"], tr["win_len"]
    info = {"n_frames": T, "bg_noise": background_noise(st, labels, st["vis_frac"])}
    if len(bg_pool) < cfg.min_pts:
        return [], {**info, "reject": "no_background_pool", "accept": False}
    Rg = global_rotation(cam, bg_pool, cfg)
    null = background_null(cam, bg_pool, K, ref_wh, cfg, Rg)
    move_thr = min(s.max_move_frac * info["bg_noise"], s.max_move_abs)
    rej = {}

    def drop(why, n=1):
        rej[why] = rej.get(why, 0) + n

    good = (~labels) & (wlen >= max(cfg.min_window, int(s.min_win_frac * T)))
    drop("short_window", int(((~labels) & ~good).sum()))
    for why, ok in (("moves", st["move"] <= move_thr),
                    ("low_vis", st["vis_frac"] >= s.min_vis_frac),
                    ("jittery", st["jitter"] <= s.max_jitter)):
        drop(why, int((good & ~ok).sum()))
        good &= ok

    cand = np.where(good)[0]
    cand = cand[np.argsort(st["move"][cand])][:s.max_candidates]
    rows = np.arange(T)[:, None]
    ok_frames = (rows >= win[None, :, 0]) & (rows < win[None, :, 1])
    radius = cfg.cluster_radius_frac * float(
        np.linalg.norm(np.percentile(cam[0][bg_pool], 97, axis=0)
                       - np.percentile(cam[0][bg_pool], 3, axis=0)))
    kept = []
    for i in cand:
        a, b = int(win[i, 0]), int(win[i, 1])
        pool = np.where((~labels) & (ok_frames[a:b].mean(0) >= cfg.pool_window_cover))[0]
        if len(pool) < cfg.min_pts:
            drop("no_pool_in_window")
            continue
        camw = cam[a:b]
        Rgw = np.einsum("tij,kj->tik", Rg[a:b], Rg[a])
        out = measure_cluster(camw, i, pool, radius, K[a:b], ref_wh, cfg, Rgw)
        if out is None:
            drop("cluster_too_small")
            continue
        dR, m = out
        posw = camw[:, i]
        m["inframe_frac"] = round(inframe_frac(posw, K[a:b], ref_wh), 3)
        if m["inframe_frac"] < s.min_inframe_frac:
            drop("out_of_frame")
            continue
        if m["rot_deg"] > s.max_rot_excess_deg:
            drop("rotates")
            continue
        resid_bar = s.max_resid_pct
        reproj_bar = np.inf
        if null:
            resid_bar = min(resid_bar, s.resid_null_margin * null["resid_med"])
            reproj_bar = s.max_reproj_null_margin * null["reproj_med"]
        if m["resid_pct"] > resid_bar:
            drop("not_rigid")
            continue
        if m["reproj_frac"] > reproj_bar:
            drop("reproj")
            continue
        m["window"], m["win_len"] = (a, b), b - a
        m["vis_frac"] = round(float(st["vis_frac"][i]), 3)
        q = ((1 - min(m["resid_pct"] / max(resid_bar, 1e-9), 1)) * 0.4
             + (1 - min(m["reproj_frac"] / max(reproj_bar, 1e-9), 1)) * 0.3
             + m["inframe_frac"] * 0.2 + (m["win_len"] / T) * 0.1)
        if s.random_init_rot:
            R0 = _rand_rot(zlib.crc32(f"{name}-{int(i)}".encode()))
            Rgw = np.einsum("tij,jk->tik", Rgw, R0)
        kept.append({"track": int(i), "dR": pad_series(Rgw, a, b, T),
                     "pos": pad_series(posw, a, b, T), "cluster_idx": m.pop("idx"),
                     "quality": round(float(q), 4), "path_frac": 0.0, **m})
    kept.sort(key=lambda k: -k["quality"])
    if kept:
        kept = [kept[j] for j in _pick_spread(kept, K, ref_wh, scale, s, T)]
    info.update(n_pass=len(kept), rejected=rej, accept=len(kept) > 0 and null is not None)
    return kept, info


def reproject(pos, K_src, K_dst):
    z = pos[:, 2:3]
    out = pos.copy()
    for i in (0, 1):
        f_s, c_s = K_src[:, i, i:i + 1], K_src[:, i, 2:3]
        f_d, c_d = K_dst[:, i, i:i + 1], K_dst[:, i, 2:3]
        out[:, i:i + 1] = z * (f_s * pos[:, i:i + 1] / np.maximum(z, 1e-9) + c_s - c_d) / f_d
    return out


def build(t, size, num_frames=81, K_dst=None, scfg=None):
    s = scfg or StaticConfig()
    d = load_tracks(t)
    kept, info = pick_static(d, str(t["name"]), scfg=s, num_frames=num_frames,
                             ref_wh=tuple(int(x) for x in t["size_wh"]))
    if not info["accept"]:
        return None, info.get("reject") or "no static cube passed"
    cubes = kept[:s.n_cubes]
    T = info["n_frames"]
    pos = [np.asarray(c["pos"], np.float32).astype(np.float64) for c in cubes]
    if K_dst is not None:
        pos = [reproject(p, d["K"][:T], np.asarray(K_dst, np.float64)[:T]) for p in pos]
    tt = np.arange(T)
    col = lambda key: np.array([c[key] for c in cubes], np.float64)
    return {"labels": [f"static_{i}" for i in range(len(cubes))],
            "position": np.stack(pos), "rotation": np.stack([c["dR"] for c in cubes]),
            "valid": np.stack([(tt >= c["window"][0]) & (tt < c["window"][1]) for c in cubes]),
            "size": size,
            "rot_deg": col("rot_deg"), "resid_pct": col("resid_pct"), "quality": col("quality"),
            "path_frac": col("path_frac"), "inframe_frac": col("inframe_frac"),
            "reproj_frac": col("reproj_frac"), "n_points": col("n_verts")}, None
