import numpy as np
from scipy.signal import savgol_filter


def to_camera(points, extrinsics, num_frames=None):
    n = points.shape[0] if num_frames is None else min(num_frames, points.shape[0])
    return np.stack([points[t] @ extrinsics[t][:3, :3].T + extrinsics[t][:3, 3]
                     for t in range(n)])


def kabsch_series(P, Q):
    Pc = P - P.mean(0)
    Qc = Q - Q.mean(1, keepdims=True)
    U, S, Vt = np.linalg.svd(np.einsum("ni,tnj->tij", Pc, Qc))
    V, Ut = np.swapaxes(Vt, 1, 2), np.swapaxes(U, 1, 2)
    d = np.sign(np.linalg.det(V @ Ut))
    V = V.copy()
    V[:, :, 2] *= d[:, None]
    R = V @ Ut
    return R, np.linalg.norm(np.einsum("ni,tji->tnj", Pc, R) - Qc, axis=2)


def angles_deg(R):
    return np.degrees(np.arccos(np.clip((np.trace(R, axis1=1, axis2=2) - 1) / 2, -1, 1)))


def max_deg(R):
    return float(angles_deg(R).max())


def savgol(x, win, poly=2):
    w = min(win | 1, (len(x) // 2) * 2 - 1)
    return savgol_filter(x, w, poly, axis=0) if w > poly else x


def pad_series(x, a, b, T):
    idx = np.clip(np.arange(T), a, b - 1) - a
    return x[idx]


def project_norm(cam_xyz, K, ref_wh):
    W, H = ref_wh
    K = np.asarray(K)
    z = np.clip(cam_xyz[..., 2], 1e-6, None)
    sh = (-1,) + (1,) * (cam_xyz.ndim - 2)
    u = (K[:, 0, 0].reshape(sh) * cam_xyz[..., 0] / z + K[:, 0, 2].reshape(sh)) / W
    v = (K[:, 1, 1].reshape(sh) * cam_xyz[..., 1] / z + K[:, 1, 2].reshape(sh)) / H
    return np.stack([u, v], -1), z
