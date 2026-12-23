import os
from dataclasses import dataclass
from fractions import Fraction

import cv2
import numpy as np

GREY = 128


def read_video(path, start=0, num_frames=None):
    import av
    frames = []
    with av.open(path) as c:
        stream = c.streams.video[0]
        fps = float(stream.average_rate or 16)
        for i, f in enumerate(c.decode(stream)):
            if i < start:
                continue
            frames.append(f.to_ndarray(format="rgb24"))
            if num_frames is not None and len(frames) == num_frames:
                break
    if not frames or (num_frames is not None and len(frames) < num_frames):
        raise ValueError(f"{path}: need {num_frames} frames from frame {start}, got {len(frames)}")
    return np.stack(frames), fps


def write_video(path, frames, fps=16):
    import av
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with av.open(path, "w") as c:
        s = c.add_stream("libx264", rate=Fraction(fps).limit_denominator(1001))
        s.width, s.height, s.pix_fmt = frames.shape[2], frames.shape[1], "yuv420p"
        s.options = {"crf": "18"}
        for f in frames:
            c.mux(s.encode(av.VideoFrame.from_ndarray(np.ascontiguousarray(f), format="rgb24")))
        c.mux(s.encode())


def read_image(path):
    img = cv2.imread(path, cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError(f"cannot read {path}")
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


@dataclass
class FrameGeometry:
    ref_w: int
    ref_h: int
    out_w: int
    out_h: int
    scale: float
    crop_x: int
    crop_y: int

    @property
    def resized(self):
        return int(round(self.ref_w * self.scale)), int(round(self.ref_h * self.scale))

    def project(self, cam_xyz, K):
        z = np.clip(cam_xyz[..., 2], 1e-6, None)
        u = (K[0, 0] * cam_xyz[..., 0] / z + K[0, 2]) * self.scale - self.crop_x
        v = (K[1, 1] * cam_xyz[..., 1] / z + K[1, 2]) * self.scale - self.crop_y
        return np.stack([u, v], -1), z

    def apply_to_frame(self, img, interp=None):
        rw, rh = self.resized
        if (img.shape[1], img.shape[0]) != (rw, rh):
            if interp is None:
                interp = cv2.INTER_AREA if rw < img.shape[1] else cv2.INTER_LINEAR
            img = cv2.resize(img, (rw, rh), interpolation=interp)
        return img[self.crop_y:self.crop_y + self.out_h, self.crop_x:self.crop_x + self.out_w]


def plan_frame(ref_w, ref_h, out_w, out_h):
    scale = max(out_w / ref_w, out_h / ref_h)
    rw, rh = int(round(ref_w * scale)), int(round(ref_h * scale))
    return FrameGeometry(int(ref_w), int(ref_h), int(out_w), int(out_h), scale,
                         max(0, (rw - out_w) // 2), max(0, (rh - out_h) // 2))


def fit(frames, out_w, out_h, interp=None):
    geom = plan_frame(frames.shape[2], frames.shape[1], out_w, out_h)
    return np.stack([geom.apply_to_frame(f, interp) for f in frames])


def resize_short_side(frames, short):
    h, w = frames.shape[1:3]
    s = short / min(h, w)
    W, H = 2 * round(w * s / 2), 2 * round(h * s / 2)
    if (W, H) == (w, h):
        return frames
    interp = cv2.INTER_AREA if s < 1 else cv2.INTER_CUBIC
    return np.stack([cv2.resize(f, (W, H), interpolation=interp) for f in frames])


def read_mask(path, num_frames, out_w, out_h):
    """Mask of the region to regenerate, 1 = regenerate, as (T, H, W) float32.

    .npz (first array, (T, H, W) or (H, W)), a video (white = regenerate) or an image used for every frame.
    """
    ext = os.path.splitext(path)[1].lower()
    if ext == ".npz":
        with np.load(path) as z:
            m = z[z.files[0]].astype(np.float32)
        m = m / 255 if m.max() > 1 else m
    elif ext in (".png", ".jpg", ".jpeg", ".bmp"):
        m = read_image(path)[..., 0].astype(np.float32) / 255
    else:
        m = read_video(path, 0, num_frames)[0][..., 0].astype(np.float32) / 255
    if m.ndim == 2:
        m = np.repeat(m[None], num_frames, 0)
    if len(m) < num_frames:
        raise ValueError(f"{path}: need {num_frames} mask frames, got {len(m)}")
    m = fit(np.ascontiguousarray(m[:num_frames, ..., None].repeat(3, -1)), out_w, out_h, cv2.INTER_NEAREST)[..., 0]
    return (m > 0.5).astype(np.float32)


def inpaint_inputs(frames, mask):
    masked = frames.copy()
    masked[mask > 0.5] = GREY
    return masked, mask


def i2v_inputs(first_frame, num_frames):
    T, (H, W) = num_frames, first_frame.shape[:2]
    masked = np.full((T, H, W, 3), GREY, np.uint8)
    masked[0] = first_frame
    mask = np.ones((T, H, W), np.float32)
    mask[0] = 0
    return masked, mask
