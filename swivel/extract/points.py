import os
import sys
import zlib

import numpy as np

N_KF, PASS1_GRID, SEED_GRID, JITTER = 5, 32, 160, 1.0
BUDGET = {"person": (1600, 700), "text": (1900, 400)}


def jittered_grid(grid, H, W, seed, jitter=1.0):
    from models.SpaTrackV2.models.utils import get_points_on_a_grid
    g = get_points_on_a_grid(grid, (H, W), device="cpu")[0].numpy().copy()
    if jitter > 0:
        rng = np.random.default_rng(seed & 0xFFFFFFFF)
        step = np.array([W / float(grid), H / float(grid)], np.float32)
        g += (rng.uniform(-0.5, 0.5, g.shape) * step * jitter).astype(np.float32)
        g[:, 0] = np.clip(g[:, 0], 1, W - 2)
        g[:, 1] = np.clip(g[:, 1], 1, H - 2)
    return g


def person_fg_mask(detector, predictor, img, score_thr=0.5):
    import torch
    t = torch.from_numpy(img).permute(2, 0, 1).float().to("cuda") / 255.0
    with torch.no_grad():
        o = detector([t])[0]
    keep = (o["labels"] == 1) & (o["scores"] > score_thr)
    boxes = o["boxes"][keep].cpu().numpy()
    mrm = (o["masks"][keep, 0].cpu().numpy() > 0.5)
    fg = np.zeros(img.shape[:2], bool)
    if len(boxes) == 0:
        return fg
    predictor.set_image(img)
    for i, b in enumerate(boxes):
        try:
            m, s, _ = predictor.predict(box=b.astype(np.float32), multimask_output=False)
            mm = m[0].astype(bool)
            if mm.sum() < 0.3 * max(1, mrm[i].sum()):
                mm = mrm[i]
        except Exception:
            mm = mrm[i]
        fg |= mm
    return fg


def text_fg_mask(gdino, predictor, img, text, box_thr=0.35, text_thr=0.25, max_boxes=4):
    import torch
    from PIL import Image
    proc, mdl = gdino
    im = Image.fromarray(img)
    inp = proc(images=im, text=text, return_tensors="pt").to("cuda")
    with torch.no_grad():
        out = mdl(**inp)
    r = proc.post_process_grounded_object_detection(
        out, inp.input_ids, threshold=box_thr, text_threshold=text_thr,
        target_sizes=[im.size[::-1]])[0]
    boxes = r["boxes"].cpu().numpy(); scores = r["scores"].cpu().numpy()
    fg = np.zeros(img.shape[:2], bool)
    if not len(boxes):
        return fg
    H, W = img.shape[:2]
    order = np.argsort(-scores)[:max_boxes]
    predictor.set_image(img)
    for i in order:
        b = boxes[i].astype(np.float32)
        x0, y0, x1, y1 = np.clip(b, 0, [W, H, W, H]).astype(int)
        box_area = max(1, (x1 - x0) * (y1 - y0))
        box_mask = np.zeros((H, W), bool); box_mask[y0:y1, x0:x1] = True
        try:
            m, _, _ = predictor.predict(box=b, multimask_output=False)
            mm = m[0].astype(bool)
        except Exception:
            mm = np.zeros((H, W), bool)
        if mm.sum() > 1.6 * box_area or mm.sum() < 20:
            mm = box_mask
        fg |= mm
    if fg.mean() > 0.55:
        alt = np.zeros((H, W), bool)
        for i in order:
            x0, y0, x1, y1 = np.clip(boxes[i], 0, [W, H, W, H]).astype(int)
            alt[y0:y1, x0:x1] = True
        if alt.mean() < fg.mean():
            fg = alt
    return fg


def run_forward(model, vt, depth, intrs, extrs_w2c, query_xyt, support):
    import torch
    with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
        c2w, K, pm, cd, tr3d, tr2d, vis, conf, video = model.forward(
            vt, depth=depth, intrs=intrs, extrs=np.linalg.inv(extrs_w2c), queries=query_xyt,
            fps=1, full_point=False, iters_track=4, query_no_BA=True, fixed_cam=False, stage=1,
            unc_metric=None, support_frame=support, replace_ratio=0.2)
    world = (torch.einsum("tij,tnj->tni", c2w[:, :3, :3], tr3d[:, :, :3].cpu())
             + c2w[:, :3, 3][:, None, :]).numpy()
    tr2d = tr2d[..., :2].float().cpu().numpy()
    vis = vis.squeeze(-1).float().cpu().numpy() if vis.ndim == 3 else vis.float().cpu().numpy()
    return world, tr2d, vis, c2w.cpu().numpy(), K.cpu().numpy()


def build_queries(H, W, kfs, masks, cov2d, cov_vis, fg_budget, bg_budget, grid=SEED_GRID,
                  seed=0, jitter=JITTER):
    cand = jittered_grid(grid, H, W, seed + 12345, jitter)
    cx = np.clip(cand[:, 0].round().astype(int), 0, W - 1)
    cy = np.clip(cand[:, 1].round().astype(int), 0, H - 1)
    r_cover = 1.6 * (W / grid)
    fg_q, bg_q = [], []
    in_fg0 = masks[0][cy, cx]
    bg_cand = cand[~in_fg0]
    if len(bg_cand) > bg_budget:
        bg_cand = bg_cand[np.linspace(0, len(bg_cand) - 1, bg_budget).astype(int)]
    for xy in bg_cand:
        bg_q.append((0, xy[0], xy[1]))
    for xy in cand[in_fg0]:
        fg_q.append((0, xy[0], xy[1]))
    for ki, kf in enumerate(kfs[1:], 1):
        Mk = masks[ki]
        if Mk.sum() == 0:
            continue
        in_fg = Mk[cy, cx]
        cov = cov2d[kf][cov_vis[kf] > 0.5]
        for j in np.where(in_fg)[0]:
            p = cand[j]
            if len(cov) == 0 or np.min(np.sum((cov - p) ** 2, 1)) > r_cover ** 2:
                fg_q.append((kf, p[0], p[1]))
    fg_q = np.array(fg_q, np.float32) if fg_q else np.zeros((0, 3), np.float32)
    bg_q = np.array(bg_q, np.float32) if bg_q else np.zeros((0, 3), np.float32)
    if len(fg_q) > fg_budget:
        fg_q = fg_q[np.linspace(0, len(fg_q) - 1, fg_budget).astype(int)]
    q = np.concatenate([fg_q, bg_q], 0)
    labels = np.concatenate([np.ones(len(fg_q), np.int8), np.zeros(len(bg_q), np.int8)])
    return q, labels


def vote_labels(world, vis, E_w2c, K, kfs, masks, fallback):
    T, N = world.shape[:2]
    labels = fallback.copy().astype(np.int8)
    for n in range(N):
        fgv = tot = 0
        for ki, kf in enumerate(kfs):
            M = masks[ki]
            if M.sum() == 0 or vis[kf, n] <= 0.5:
                continue
            cam = E_w2c[kf, :3, :3] @ world[kf, n] + E_w2c[kf, :3, 3]
            if cam[2] <= 1e-3:
                continue
            u = int(round(K[kf, 0, 0] * cam[0] / cam[2] + K[kf, 0, 2]))
            v = int(round(K[kf, 1, 1] * cam[1] / cam[2] + K[kf, 1, 2]))
            if 0 <= u < M.shape[1] and 0 <= v < M.shape[0]:
                tot += 1; fgv += int(M[v, u])
        if tot > 0:
            labels[n] = 1 if fgv * 2 >= tot else 0
    return labels


def run(video, work, repo, ckpt, sam_ckpt, prompt=None, gdino=None):
    video, work, repo, ckpt, sam_ckpt = (os.path.abspath(p) for p in (video, work, repo, ckpt, sam_ckpt))
    gdino = os.path.abspath(gdino) if gdino else gdino
    import torch
    import torch.nn.functional as F
    sys.path.insert(0, repo)
    os.chdir(repo)
    import decord
    from models.SpaTrackV2.models.predictor import Predictor
    from segment_anything import SamPredictor, sam_model_registry

    geo = np.load(os.path.join(work, "geometry.npz"))
    W, H = (int(x) for x in geo["size_wh"])
    z = torch.from_numpy(np.ascontiguousarray(geo["local_points"][..., 2])).float()[:, None]
    depth = F.interpolate(z, size=(H, W), mode="nearest")[:, 0].numpy()
    intrs = geo["intrinsics"].astype(np.float32)
    extrs_w2c = geo["extrinsics"].astype(np.float32)
    vr = decord.VideoReader(video)
    if len(vr) != len(depth):
        raise RuntimeError(f"video has {len(vr)} frames but geometry has {len(depth)}")
    frames = vr.get_batch(range(len(depth))).asnumpy()
    if frames.shape[1:3] != (H, W):
        raise RuntimeError("the tracker runs at the geometry's resolution; use the same video")

    model = Predictor.from_pretrained(ckpt)
    model.eval().to("cuda")
    predictor = SamPredictor(sam_model_registry["vit_b"](checkpoint=sam_ckpt).to("cuda").eval())
    if prompt:
        from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor
        gd = (AutoProcessor.from_pretrained(gdino),
              AutoModelForZeroShotObjectDetection.from_pretrained(gdino).to("cuda").eval())
        mask_fn = lambda img: text_fg_mask(gd, predictor, img, prompt)
    else:
        import torchvision
        w = torchvision.models.detection.MaskRCNN_ResNet50_FPN_Weights.DEFAULT
        det = torchvision.models.detection.maskrcnn_resnet50_fpn(weights=w).eval().to("cuda")
        mask_fn = lambda img: person_fg_mask(det, predictor, img)
    fg_budget, bg_budget = BUDGET["text" if prompt else "person"]

    name = os.path.splitext(os.path.basename(video))[0]
    vt = torch.from_numpy(frames).permute(0, 3, 1, 2).float()
    T = vt.shape[0]
    kfs = np.unique(np.linspace(0, T - 1, N_KF).round().astype(int)).tolist()
    seed = zlib.crc32(name.encode()) % (2 ** 31)
    g1 = jittered_grid(PASS1_GRID, H, W, seed, JITTER)
    q1 = np.concatenate([np.zeros((len(g1), 1), np.float32), g1], 1)
    world1, tr2d1, vis1, _, _ = run_forward(model, vt, depth, intrs, extrs_w2c, q1, T - 1)
    masks = [mask_fn(frames[kf]) for kf in kfs]
    q, labels = build_queries(H, W, kfs, masks, tr2d1, vis1, fg_budget, bg_budget, seed=seed)
    if len(q) < 16:
        q, labels = q1, np.zeros(len(q1), np.int8)
    world, tr2d, vis, c2w, K = run_forward(model, vt, depth, intrs, extrs_w2c, q, T - 1)
    labels = vote_labels(world, vis, np.linalg.inv(c2w), K, kfs, masks, fallback=labels)
    np.savez(os.path.join(work, "tracks.npz"),
             coords=world.astype(np.float32), extrinsics=np.linalg.inv(c2w).astype(np.float32),
             intrinsics=K.astype(np.float32), visibs=vis.astype(np.float32),
             query_t=q[:, 0].astype(np.int32), labels=labels,
             size_wh=geo["size_wh"], fps=geo["fps"], name=np.str_(name),
             prompt=np.str_(prompt or ""))
    print(f"[points] {len(labels)} tracks, {int(labels.sum())} foreground "
          f"({'text: ' + prompt if prompt else 'people'})", flush=True)
