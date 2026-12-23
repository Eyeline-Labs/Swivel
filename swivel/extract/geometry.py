import os

import numpy as np

PIXEL_LIMIT = 255000


def fit_K(local_points, mask):
    import torch
    N, H, W, _ = local_points.shape
    dev = local_points.device
    vv, uu = torch.meshgrid(torch.arange(H, device=dev).float(),
                            torch.arange(W, device=dev).float(), indexing="ij")
    uu = uu[None].expand(N, -1, -1); vv = vv[None].expand(N, -1, -1)
    X, Y, Z = local_points[..., 0], local_points[..., 1], local_points[..., 2]
    A = torch.stack([(X / Z)[mask], torch.ones_like((X / Z)[mask])], 1)
    B = torch.stack([(Y / Z)[mask], torch.ones_like((Y / Z)[mask])], 1)
    fx, cx = torch.linalg.lstsq(A, uu[mask]).solution
    fy, cy = torch.linalg.lstsq(B, vv[mask]).solution
    K = np.eye(3, dtype=np.float32)
    K[0, 0], K[1, 1], K[0, 2], K[1, 2] = float(fx), float(fy), float(cx), float(cy)
    return K


def run(video, work, ckpt, device="cuda"):
    import cv2
    import torch
    from pi3.models.pi3x import Pi3X
    from pi3.utils.basic import load_images_as_tensor

    cap = cv2.VideoCapture(video)
    W, H, fps = int(cap.get(3)), int(cap.get(4)), float(cap.get(cv2.CAP_PROP_FPS))
    cap.release()
    if W <= 0 or H <= 0:
        raise RuntimeError(f"cannot read video header: {video}")
    model = Pi3X.from_pretrained(ckpt).eval()
    model.disable_multimodal()
    model = model.to(device)
    imgs = load_images_as_tensor(video, interval=1, PIXEL_LIMIT=PIXEL_LIMIT).to(device)
    with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
        res = model(imgs[None])
    lp = res["local_points"][0].float()
    cp = res["camera_poses"][0].float().cpu()
    conf = torch.sigmoid(res["conf"][0, ..., 0]).float()
    N, ch, cw = lp.shape[:3]
    K = fit_K(lp, lp[..., 2] > 1e-3)
    K[0, :] *= W / cw; K[1, :] *= H / ch
    os.makedirs(work, exist_ok=True)
    np.savez(os.path.join(work, "geometry.npz"),
             local_points=lp.cpu().numpy().astype(np.float16),
             conf=conf.cpu().numpy().astype(np.float16),
             extrinsics=torch.inverse(cp).numpy().astype(np.float32),
             intrinsics=np.repeat(K[None], N, 0).astype(np.float32),
             size_wh=np.array([W, H], np.int32), fps=np.float32(fps))
    print(f"[geometry] {N} frames, {W}x{H}, compute {cw}x{ch}", flush=True)
