import os
import sys

import numpy as np

NJ = 70
N_VERTS = 512
MAX_PERSONS = 4
DEPTH_TOL = 0.15
BBOX_THR = 0.5

PERSON_GATE = dict(jitter=0.40, drift=0.45, real_frac=0.50, gap_max=8.0, occ_person=0.20,
                   ident_swap=1.0, pos_jump=0.50)
GATE_LOWER = ("real_frac",)
MET = ("jitter", "drift", "real_frac", "gap_max", "occ_person", "ident_swap", "pos_jump")

IOU_REL, IOU_ABS, RUN_FRAMES = 0.60, 0.20, 10
OCC_FRAC, OCC_Q = 0.45, 75
OCC_REL, OCC_ABS = 0.15, 0.10
CELL, CONF_FLOOR = 8.0, 0.1
OCC_STRIDE = 3


def iou_matrix(a, b):
    if not len(a) or not len(b):
        return np.zeros((len(a), len(b)), np.float32)
    x1 = np.maximum(a[:, None, 0], b[None, :, 0]); y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 2], b[None, :, 2]); y2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    aa = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1]); bb = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    return (inter / np.clip(aa[:, None] + bb[None, :] - inter, 1e-6, None)).astype(np.float32)


def build_tracks(boxes_per_frame, iou_thr=0.20, max_gap=16):
    tracks = []
    for t, boxes in enumerate(boxes_per_frame):
        if not len(boxes):
            continue
        alive = [tr for tr in tracks if t - tr["last"] <= max_gap]
        M = iou_matrix(np.array([tr["cur"] for tr in alive], np.float32) if alive
                       else np.zeros((0, 4), np.float32), boxes)
        used_d, used_t = set(), set()
        if M.size:
            order = np.dstack(np.unravel_index(np.argsort(-M, axis=None), M.shape))[0]
            for i, j in order:
                if M[i, j] < iou_thr or i in used_t or j in used_d:
                    continue
                used_t.add(int(i)); used_d.add(int(j))
                alive[i]["box"][t] = boxes[j]; alive[i]["cur"] = boxes[j]; alive[i]["last"] = t
        for j in range(len(boxes)):
            if j not in used_d:
                tracks.append({"box": {t: boxes[j]}, "cur": boxes[j], "last": t})
    return tracks


def pick_tracks(tracks, T, max_persons, min_frac=0.12):
    scored = []
    for tr in tracks:
        ts = sorted(tr["box"])
        if len(ts) < max(3, int(min_frac * T)):
            continue
        a = np.median([(tr["box"][t][2] - tr["box"][t][0]) * (tr["box"][t][3] - tr["box"][t][1])
                       for t in ts])
        scored.append((len(ts) * float(np.sqrt(a)), tr))
    scored.sort(key=lambda x: -x[0])
    return [tr for _, tr in scored[:max_persons]]


def fill_boxes(tr, T):
    ts = np.array(sorted(tr["box"])); B = np.stack([tr["box"][t] for t in ts]).astype(np.float32)
    out = np.zeros((T, 4), np.float32); have = np.zeros(T, bool)
    lo, hi = ts[0], ts[-1]
    for k in range(4):
        out[lo:hi + 1, k] = np.interp(np.arange(lo, hi + 1), ts, B[:, k])
    have[lo:hi + 1] = True
    return out, have


def rolling_median(x, win=5):
    T = len(x)
    h = win // 2
    out = np.empty_like(x)
    for t in range(T):
        out[t] = np.median(x[max(0, t - h):min(T, t + h + 1)], axis=0)
    return out


def identity_swap(shape_p, scale_p, real):
    m = real & np.isfinite(shape_p).all(1) & np.isfinite(scale_p).all(1)
    if m.sum() < 10:
        return 0.0
    S, C = shape_p[m], scale_p[m]
    v_sh = float(np.median(S.std(0) / np.clip(np.abs(S).mean(0), 1e-6, None)))
    v_sc = float(np.median(C.std(0) / np.clip(np.abs(C).mean(0), 1e-6, None)))
    return float(min(v_sh / 0.45, v_sc / 0.70))


def person_metrics(coords, real, bx_real, projbox, radius, T, cam_surf):
    surf = cam_surf
    cen = np.full((len(coords), 3), np.nan, np.float32)
    rad = []
    for t in range(len(coords)):
        if not real[t] or not np.isfinite(surf[t]).all():
            continue
        cen[t] = surf[t].mean(0)
        rad.append(float(np.sqrt(((surf[t] - surf[t].mean(0)) ** 2).sum(1).mean())))
    ok = np.where(np.isfinite(cen[:, 0]))[0]
    if len(ok) >= 10 and rad:
        step = np.linalg.norm(np.diff(cen[ok], axis=0), axis=1) / max(float(np.median(rad)), 1e-6)
        mx = float(step.max())
        md = float(np.median(step))
        burst = mx / max(md, 1e-6)
        pos_jump = mx
        if burst > 15.0 and mx > 0.35:
            pos_jump = max(pos_jump, 0.51)
    else:
        pos_jump = 0.0
    j = coords[:, :NJ, :]
    res = np.abs(j - rolling_median(j, 5)).sum(-1)
    m = real & np.isfinite(res).all(1)
    jitter = float(np.median(np.percentile(res[m], 90, axis=0)) / max(radius, 1e-6)) \
        if m.sum() >= 5 else 9.9
    ious = [iou_matrix(projbox[t][None], bx_real[t][None])[0, 0]
            for t in range(T) if real[t] and np.isfinite(projbox[t][0])]
    drift = 1.0 - float(np.median(ious)) if ious else 1.0
    rf = float(real.mean())
    idx = np.where(real)[0]
    if len(idx) >= 2:
        d = np.diff(idx) - 1
        gap = int(d.max()) if len(d) else 0
    else:
        gap = T
    return jitter, drift, rf, gap, pos_jump


def occluded_by_person(vfull, K, T, cell=8.0, q=90, margin=0.05):
    P = len(vfull)
    cov = np.zeros((P, T), np.float32)
    if P < 2:
        return cov[:, 0] * 0.0
    for t in range(T):
        near = []
        for p in range(P):
            v = np.asarray(vfull[p, t])
            if not np.isfinite(v).all():
                near.append(None)
                continue
            z = np.clip(v[:, 2], 1e-6, None)
            uu = K[t, 0, 0] * v[:, 0] / z + K[t, 0, 2]
            vv = K[t, 1, 1] * v[:, 1] / z + K[t, 1, 2]
            keys = np.floor(np.stack([uu, vv], -1) / cell).astype(np.int64)
            d = {}
            for k, zz in zip(map(tuple, keys), z):
                if k not in d or zz < d[k]:
                    d[k] = zz
            near.append(d)
        for p in range(P):
            if not near[p]:
                continue
            hidden = 0
            for k, zp in near[p].items():
                for r in range(P):
                    if r == p or not near[r]:
                        continue
                    zr = near[r].get(k)
                    if zr is not None and zr < zp - margin:
                        hidden += 1
                        break
            cov[p, t] = hidden / len(near[p])
    return np.percentile(cov, q, axis=1).astype(np.float32)


def person_gate(met, names, gate=None):
    g = dict(PERSON_GATE if gate is None else gate)
    keep = np.ones(len(met), bool)
    for i, row in enumerate(met):
        for j, nm in enumerate(names):
            if nm in g and ((row[j] < g[nm]) if nm in GATE_LOWER else (row[j] > g[nm])):
                keep[i] = False
    return keep


def duplicate_fits(bb, drift_of, iou_thr=0.50, centre_thr=0.15, hratio_thr=1.25, min_shared=8):
    P = len(bb)
    alive = list(range(P))
    while True:
        drop = None
        for x in range(len(alive)):
            for y in range(x + 1, len(alive)):
                i, j = alive[x], alive[y]
                m = np.isfinite(bb[i][:, 0]) & np.isfinite(bb[j][:, 0])
                if m.sum() < min_shared:
                    continue
                A, B = bb[i][m], bb[j][m]
                if np.median(iou_matrix(A, B).diagonal()) <= iou_thr:
                    continue
                hA, hB = A[:, 3] - A[:, 1], B[:, 3] - B[:, 1]
                hmin = np.maximum(np.minimum(hA, hB), 1e-6)
                cA = np.stack([(A[:, 0] + A[:, 2]) / 2, (A[:, 1] + A[:, 3]) / 2], 1)
                cB = np.stack([(B[:, 0] + B[:, 2]) / 2, (B[:, 1] + B[:, 3]) / 2], 1)
                if np.median(np.linalg.norm(cA - cB, axis=1) / hmin) >= centre_thr:
                    continue
                if np.median(np.maximum(hA, hB) / hmin) >= hratio_thr:
                    continue
                drop = j if drift_of[j] >= drift_of[i] else i
                break
            if drop is not None:
                break
        if drop is None:
            return [p for p in range(P) if p not in alive]
        alive.remove(drop)


def one_euro_1d(x, present, freq=16.0, mincutoff=0.5, beta=0.05, dcutoff=1.0):
    out = np.asarray(x, np.float64).copy(); xp = None; dxp = 0.0
    for t in range(len(x)):
        if not present[t]:
            if xp is not None:
                out[t] = xp
            continue
        if xp is None:
            xp = float(x[t]); out[t] = xp; continue
        dx = (float(x[t]) - xp) * freq
        ad = 1.0 / (1.0 + (freq / (2 * np.pi * dcutoff)))
        dxp = ad * dx + (1 - ad) * dxp
        cutoff = mincutoff + beta * abs(dxp)
        a = 1.0 / (1.0 + (freq / (2 * np.pi * cutoff)))
        xp = a * float(x[t]) + (1 - a) * xp
        out[t] = xp
    return out


def fps_indices(pts, n):
    V = pts.shape[0]; n = min(n, V); sel = np.zeros(n, np.int64); d = np.full(V, np.inf)
    sel[0] = V // 2; last = sel[0]
    for i in range(1, n):
        d = np.minimum(d, np.sum((pts - pts[last]) ** 2, 1)); last = int(d.argmax()); sel[i] = last
    return np.unique(sel)


def lift(estimator, detector, frames, depths, intrs, extrs, cam_int_fn):
    T, Hc, Wc = depths.shape
    Hi, Wi = frames.shape[1:3]
    s_img = Wi / float(Wc)
    boxes_pf = []
    for t in range(T):
        b = detector.run_human_detection(frames[t][:, :, ::-1].copy(), det_cat_id=0,
                                         bbox_thr=BBOX_THR, nms_thr=0.3,
                                         default_to_full_image=False)
        boxes_pf.append(np.asarray(b, np.float32).reshape(-1, 4))
    tracks = pick_tracks(build_tracks(boxes_pf), T, MAX_PERSONS)
    if not tracks:
        return None, "no person track"
    P = len(tracks)
    bx = np.zeros((P, T, 4), np.float32); bhave = np.zeros((P, T), bool)
    for p, tr in enumerate(tracks):
        bx[p], bhave[p] = fill_boxes(tr, T)

    Kc = intrs
    idx = None; M = N_VERTS
    vcam = jcam = vdepth = inframe = vfull = None
    params = {}
    present = np.zeros((P, T), bool); s_frames = []; nerr = 0
    s_person = [[] for _ in range(P)]
    for t in range(T):
        act = np.where(bhave[:, t])[0]
        if not len(act):
            continue
        Ki = Kc[t].copy(); Ki[:2] *= s_img
        try:
            out = estimator.process_one_image(frames[t], bboxes=bx[act, t].reshape(-1, 4),
                                              cam_int=cam_int_fn(Ki), use_mask=False,
                                              inference_type="full")
        except Exception as e:
            if nerr == 0:
                print(f"  [sam3d] frame {t}: {type(e).__name__}: {e}", flush=True)
            nerr += 1
            continue
        if not out:
            continue
        for a, pr in zip(act, out):
            v = pr["pred_vertices"].astype(np.float32) + pr["pred_cam_t"].astype(np.float32)
            j = pr["pred_keypoints_3d"].astype(np.float32) + pr["pred_cam_t"].astype(np.float32)
            if idx is None:
                idx = fps_indices(v, N_VERTS); M = len(idx)
                vfull = np.full((P, T, v.shape[0], 3), np.nan, np.float32)
                for k in ("shape_params", "scale_params"):
                    if k in pr and np.asarray(pr[k]).size:
                        a0 = np.asarray(pr[k], np.float32)
                        params[k] = np.full((P, T) + a0.shape, np.nan, np.float32)
                vcam = np.full((P, T, M, 3), np.nan, np.float32)
                jcam = np.full((P, T, NJ, 3), np.nan, np.float32)
                vdepth = np.full((P, T, M), np.nan, np.float32)
                inframe = np.zeros((P, T, M), bool)
            vs = v[idx]; z = vs[:, 2]; ok = z > 1e-3
            u = np.full(M, -1.0); vv = np.full(M, -1.0)
            u[ok] = Ki[0, 0] * vs[ok, 0] / z[ok] + Ki[0, 2]
            vv[ok] = Ki[1, 1] * vs[ok, 1] / z[ok] + Ki[1, 2]
            pu = np.round(u / s_img).astype(int); pv = np.round(vv / s_img).astype(int)
            inb = ok & (pu >= 0) & (pu < Wc) & (pv >= 0) & (pv < Hc)
            dep = np.full(M, np.nan, np.float32)
            if inb.any():
                dd = depths[t, np.clip(pv, 0, Hc - 1), np.clip(pu, 0, Wc - 1)]
                dep[inb] = np.where(dd > 1e-3, dd, np.nan)[inb]
            vcam[a, t] = vs; jcam[a, t] = j; vdepth[a, t] = dep
            inframe[a, t] = inb; present[a, t] = True
            vfull[a, t] = v
            for k in params:
                if k in pr:
                    params[k][a, t] = np.asarray(pr[k], np.float32)
            good = inb & np.isfinite(dep)
            if good.sum() >= 20:
                s_frames.append(float(np.median(dep[good] / z[good])))
                s_person[a].append(float(np.median(dep[good] / z[good])))
    if idx is None or not s_frames:
        return None, f"no fit with depth to scale it (SAM 3D Body errors on {nerr}/{T} frames)"
    s = float(np.median(s_frames))
    s_p = np.array([float(np.median(v)) if len(v) >= 3 else s for v in s_person], np.float32)

    coords_all, labels_all, visibs_all, kept_p = [], [], [], []
    c2w = np.linalg.inv(extrs)
    for p in range(P):
        if not present[p].any():
            continue
        kept_p.append(p)
        Pcam = np.concatenate([jcam[p], vcam[p]], 1)
        pres = present[p]; pres_idx = np.where(pres)[0]
        for t in range(T):
            if not pres[t]:
                Pcam[t] = Pcam[int(pres_idx[np.argmin(np.abs(pres_idx - t))])]
        Z = np.clip(Pcam[..., 2], 1e-6, None); ray = Pcam[..., :2] / Z[..., None]
        zc = np.array([np.median(Pcam[t, NJ:, 2]) for t in range(T)])
        depth = Pcam[..., 2] + (one_euro_1d(zc, pres) - zc)[:, None]
        Q = np.stack([ray[..., 0] * depth, ray[..., 1] * depth, depth], -1)
        coords = (np.einsum("tij,tnj->tni", c2w[:, :3, :3], s_p[p] * Q)
                  + c2w[:, :3, 3][:, None, :]).astype(np.float32)
        vis_v = np.zeros((T, M), np.float32)
        for t in range(T):
            if not pres[t]:
                continue
            z = vcam[p, t, :, 2]; d = vdepth[p, t]
            ok = inframe[p, t] & np.isfinite(d) & (z > 1e-3)
            vis_v[t, ok] = (np.abs(d[ok] - s_p[p] * z[ok])
                            / np.clip(s_p[p] * z[ok], 1e-6, None) < DEPTH_TOL)
        vv = vis_v.copy()
        for t in range(T):
            lo, hi = max(0, t - 1), min(T, t + 2)
            vv[t] = (vis_v[lo:hi].mean(0) >= 0.5)
        vis_j = np.repeat(vv.mean(1, keepdims=True) >= 0.5, NJ, 1).astype(np.float32)
        coords_all.append(coords)
        labels_all.append(np.concatenate([np.full(NJ, 2, np.int32), np.full(M, 1, np.int32)]))
        visibs_all.append(np.concatenate([vis_j, vv], 1).astype(np.float32))
    if not coords_all:
        return None, "no usable person"

    bb = []
    for cc, vv_ in zip(coords_all, visibs_all):
        X = np.concatenate([cc, np.ones((*cc.shape[:2], 1), np.float32)], -1)
        Xc = np.einsum("tij,tnj->tni", extrs, X)[..., :3]
        zz = np.clip(Xc[..., 2], 1e-6, None)
        uu = Kc[:, 0, 0][:, None] * Xc[..., 0] / zz + Kc[:, 0, 2][:, None]
        vv2 = Kc[:, 1, 1][:, None] * Xc[..., 1] / zz + Kc[:, 1, 2][:, None]
        box = np.full((T, 4), np.nan, np.float32)
        for t in range(T):
            k = (vv_[t] > 0.5) & (np.arange(cc.shape[1]) >= NJ)
            if k.sum() < 20:
                continue
            box[t] = [uu[t, k].min(), vv2[t, k].min(), uu[t, k].max(), vv2[t, k].max()]
        bb.append(box)
    drift_of = []
    for i, box in enumerate(bb):
        p0 = kept_p[i]
        ious = [iou_matrix(box[t][None], (bx[p0, t] / s_img)[None])[0, 0]
                for t in range(T) if np.isfinite(box[t][0]) and bhave[p0, t]]
        drift_of.append(1.0 - float(np.median(ious)) if ious else 1.0)
    dup = duplicate_fits(bb, drift_of)
    if dup:
        keep = [i for i in range(len(coords_all)) if i not in dup]
        coords_all = [coords_all[i] for i in keep]
        labels_all = [labels_all[i] for i in keep]
        kept_p = [kept_p[i] for i in keep]
        bb = [bb[i] for i in keep]

    met = np.zeros((len(coords_all), len(MET)), np.float32)
    real_all = np.zeros((len(coords_all), T), bool)
    for i, (cc, p0) in enumerate(zip(coords_all, kept_p)):
        real = np.zeros(T, bool)
        real[sorted(tracks[p0]["box"])] = True
        real_all[i] = real
        rad = float(np.median([np.sqrt(((vcam[p0, t] - vcam[p0, t].mean(0)) ** 2).sum(1).mean())
                               for t in np.where(present[p0])[0]])) if present[p0].any() else 1.0
        jt, dr, rf, gp, pj = person_metrics(cc, real, bx[p0] / s_img, bb[i], rad, T,
                                            cam_surf=vcam[p0])
        sw = identity_swap(params["shape_params"][p0], params["scale_params"][p0], real) \
            if ("shape_params" in params and "scale_params" in params) else 0.0
        met[i] = [jt, dr, rf, gp, 0.0, sw, pj]
    idx_ok = np.where(person_gate(met, MET))[0]
    if len(idx_ok) > 1:
        occ = occluded_by_person(vfull[np.array([kept_p[i] for i in idx_ok], int)], Kc, T)
        for n, i in enumerate(idx_ok):
            met[i, MET.index("occ_person")] = occ[n]
    sel = np.where(person_gate(met, MET))[0]
    if not len(sel):
        return None, "every person failed the gate"
    rows = [kept_p[i] for i in sel]
    return dict(coords=np.concatenate([coords_all[i] for i in sel], 1),
                labels=np.concatenate([labels_all[i] for i in sel]),
                person_id=np.concatenate([np.full(len(labels_all[i]), n, np.int32)
                                          for n, i in enumerate(sel)]),
                intrinsics=Kc, extrinsics=extrs, s_img=s_img,
                verts=vfull[rows], scale=s_p[rows], boxes=bx[rows], real=real_all[sel]), None


def _iou(a, b):
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    if x2 <= x1 or y2 <= y1:
        return 0.0
    inter = (x2 - x1) * (y2 - y1)
    aa = max(a[2] - a[0], 0) * max(a[3] - a[1], 0)
    bb = max(b[2] - b[0], 0) * max(b[3] - b[1], 0)
    return float(inter / max(aa + bb - inter, 1e-6))


def _longest_run(mask):
    best = cur = 0
    for m in mask:
        cur = cur + 1 if m else 0
        best = max(best, cur)
    return int(best)


def drift_and_occlusion(verts, s, K, boxes, real, s_img, dz, cz, Cw, Ch):
    T = len(verts)
    gh, gw = dz.shape[1], dz.shape[2]
    ncx = int(Cw / CELL) + 2
    ncell = ncx * (int(Ch / CELL) + 2)
    ious, occ = [], []
    VP = np.asarray(verts, np.float32) * s
    for t in range(T):
        v = VP[t]
        if not np.isfinite(v).all():
            ious.append(np.nan)
            continue
        zc = np.clip(v[:, 2], 1e-6, None)
        u = K[t, 0, 0] * v[:, 0] / zc + K[t, 0, 2]
        w = K[t, 1, 1] * v[:, 1] / zc + K[t, 1, 2]
        ins = (u >= 0) & (u < Cw) & (w >= 0) & (w < Ch)
        if real[t] and ins.sum() >= 20:
            q = np.percentile(np.stack([u[ins], w[ins]]), (1, 99), axis=1)
            ious.append(_iou([q[0, 0], q[0, 1], q[1, 0], q[1, 1]], (boxes[t] / s_img).tolist()))
        else:
            ious.append(np.nan)
        if t % OCC_STRIDE or ins.sum() < 50:
            continue
        uu, ww, zz = u[ins], w[ins], zc[ins]
        gx = np.clip((uu * gw / Cw).astype(np.int32), 0, gw - 1)
        gy = np.clip((ww * gh / Ch).astype(np.int32), 0, gh - 1)
        sz, sc = dz[t // OCC_STRIDE][gy, gx], cz[t // OCC_STRIDE][gy, gx]
        inv = ((ww / CELL).astype(np.int64) * ncx + (uu / CELL).astype(np.int64))
        cb = np.bincount(inv, minlength=ncell)
        body = np.bincount(inv, weights=zz, minlength=ncell) / np.maximum(cb, 1)
        ok = (sc > CONF_FLOOR) & (sz > 1e-3)
        cs = np.bincount(inv[ok], minlength=ncell)
        scene = np.bincount(inv[ok], weights=sz[ok], minlength=ncell) / np.maximum(cs, 1)
        hid = (cs > 0) & (scene < body * (1.0 - OCC_REL)) & (scene < body - OCC_ABS)
        occ.append(float(hid.sum() / max(int((cb > 0).sum()), 1)))
    iou = np.array(ious, np.float32)
    ref = float(np.nanpercentile(iou, 75)) if np.isfinite(iou).any() else 0.0
    run = _longest_run(np.isfinite(iou) & (iou < max(IOU_ABS, IOU_REL * ref)))
    oc = np.array(occ, np.float32)
    occ_q = float(np.nanpercentile(oc, OCC_Q)) if np.isfinite(oc).any() else 0.0
    return run, round(occ_q, 3)


def person_filter(g, lp_z, conf, Cw, Ch):
    T = len(g["coords"])
    dz = np.asarray(lp_z[:T:OCC_STRIDE], np.float32)
    cz = np.asarray(conf[:T:OCC_STRIDE], np.float32)
    rows = []
    for p in range(len(g["scale"])):
        s = float(g["scale"][p])
        run, occ = drift_and_occlusion(g["verts"][p], s, g["intrinsics"], g["boxes"][p],
                                       g["real"][p], g["s_img"], dz, cz, Cw, Ch)
        rows.append((s, run, occ, run < RUN_FRAMES and occ <= OCC_FRAC))
    return rows


def native_depth(lp_z, H, W):
    z = np.asarray(lp_z, np.float32)
    n, ch, cw = z.shape
    yi = (np.arange(H) * ch // H).clip(0, ch - 1)
    xi = (np.arange(W) * cw // W).clip(0, cw - 1)
    return z[:, yi][:, :, xi]


def run(video, work, repo, ckpt, mhr, detector_dir, hires=None):
    import torch
    torch.zeros(1).cuda()
    import decord
    sys.path.insert(0, os.path.abspath(repo))
    from sam_3d_body import SAM3DBodyEstimator, load_sam_3d_body
    from tools.build_detector import HumanDetector

    geo = np.load(os.path.join(work, "geometry.npz"))
    H, W = (int(x) for x in geo["size_wh"][::-1])
    lp_z = geo["local_points"][..., 2]
    depths = native_depth(lp_z, H, W)
    intrs = geo["intrinsics"].astype(np.float32)
    extrs = geo["extrinsics"].astype(np.float32)
    T = len(depths)
    frames = decord.VideoReader(hires or video).get_batch(range(T)).asnumpy()

    model, cfg = load_sam_3d_body(ckpt, device=torch.device("cuda"), mhr_path=mhr)
    estimator = SAM3DBodyEstimator(sam_3d_body_model=model, model_cfg=cfg)
    detector = HumanDetector(name="vitdet", device="cuda", path=detector_dir)
    g, reason = lift(estimator, detector, frames, depths, intrs, extrs,
                     lambda K: torch.from_numpy(K).float()[None])
    out = dict(size_wh=geo["size_wh"], fps=geo["fps"], intrinsics=intrs, extrinsics=extrs)
    if g is None:
        out.update(coords=np.zeros((T, 0, 3), np.float32), labels=np.zeros(0, np.int32),
                   person_id=np.zeros(0, np.int32), person_scale=np.zeros(0, np.float32),
                   person_drift_run=np.zeros(0, np.int32), person_occ_scene=np.zeros(0),
                   person_ok=np.zeros(0, bool), reason=np.str_(reason))
    else:
        rows = person_filter(g, lp_z, geo["conf"], W, H)
        out.update(coords=g["coords"], labels=g["labels"], person_id=g["person_id"],
                   person_scale=np.array([r[0] for r in rows], np.float32),
                   person_drift_run=np.array([r[1] for r in rows], np.int32),
                   person_occ_scene=np.array([r[2] for r in rows], np.float64),
                   person_ok=np.array([r[3] for r in rows], bool),
                   reason=np.str_("" if any(r[3] for r in rows) else "every person filtered"))
    np.savez(os.path.join(work, "human.npz"), **out)
    print(f"[human] {int(out['person_ok'].sum())} usable of {len(out['person_ok'])} gated people"
          f"{' -- ' + str(out['reason']) if str(out['reason']) else ''}", flush=True)
