"""Look inside a real JEPA: Meta's V-JEPA 2 (326 M parameters) on any video you like.

    pip install transformers opencv-python-headless
    python lab/07_look_inside_vjepa2.py clip.mp4 --start 47.3 --box 357 132 341 --out look.npz

What it does
  1. Takes 32 frames (8 per second) and cuts out a square box.
  2. Runs the frozen encoder 16 times on slightly shifted copies and interleaves the
     results. V-JEPA 2 describes 16x16-pixel tiles, and this gives a 4x finer, calmer map.
  3. Removes each frame's average, because the raw features flicker with a fixed time pattern.
  4. Squeezes 1,024 numbers to 3 colours (PCA).
Needs about 6 GB of RAM and 5-10 minutes on 4 CPU cores. Downloads 1.3 GB once.
"""
import argparse

import cv2
import numpy as np
import torch
import torch.nn.functional as F

MEAN, STD = torch.tensor([.485, .456, .406]), torch.tensor([.229, .224, .225])
SIZE, TILE, SHIFTS = 256, 16, 4


def read_clip(path, start, fps, n, box):
    cap = cv2.VideoCapture(path)
    rate = cap.get(cv2.CAP_PROP_FPS)
    out = []
    for i in range(n):
        cap.set(cv2.CAP_PROP_POS_FRAMES, round((start + i / fps) * rate))
        ok, f = cap.read()
        if not ok:
            raise SystemExit(f"clip ends after {i} frames")
        f = cv2.cvtColor(f, cv2.COLOR_BGR2RGB)
        x, y, s = box or ((f.shape[1] - min(f.shape[:2])) // 2, 0, min(f.shape[:2]))
        out.append(cv2.resize(f[y:y + s, x:x + s], (SIZE + TILE,) * 2, interpolation=cv2.INTER_CUBIC))
    return np.stack(out)


@torch.inference_mode()
def dense_features(model, frames):
    """-> time/2 x 64 x 64 x 1024"""
    T, k = len(frames) // 2, TILE // SHIFTS
    out = torch.zeros(T, TILE * SHIFTS, TILE * SHIFTS, 1024)
    for a in range(SHIFTS):
        for b in range(SHIFTS):
            crop = torch.tensor(frames[:, a * k:a * k + SIZE, b * k:b * k + SIZE]).float() / 255
            x = ((crop - MEAN) / STD).permute(0, 3, 1, 2)[None]
            z = F.layer_norm(model.get_vision_features(x)[0], (1024,)).view(T, 16, 16, 1024)
            out[:, a::SHIFTS, b::SHIFTS] = z - z.mean((1, 2), keepdim=True)
            print(f"pass {a * SHIFTS + b + 1}/16", flush=True)
    return out


def smooth(z, sigma=1.6):
    r = torch.arange(-4, 5).float()
    k = torch.exp(-r**2 / (2 * sigma**2))
    k = (k / k.sum()).view(1, 1, -1)
    T, H, W, D = z.shape
    x = z.permute(0, 3, 1, 2).reshape(-1, 1, H, W)
    x = F.conv2d(F.pad(x, (4, 4, 4, 4), mode="replicate"), k[..., None])
    return F.conv2d(x, k[:, :, None]).view(T, D, H, W).permute(0, 2, 3, 1)


def to_colours(z):
    """PCA to three numbers, shown as red, green and blue."""
    f = z.reshape(-1, z.shape[-1])
    f = f - f.mean(0)
    _, v = torch.linalg.eigh(f.T @ f)
    p = f @ v[:, -3:].flip(1)
    lo, hi = np.quantile(p.numpy(), .01, axis=0), np.quantile(p.numpy(), .99, axis=0)
    return ((p.numpy() - lo) / (hi - lo)).clip(0, 1).reshape(*z.shape[:3], 3)


def linear_detector(z, is_object, n_train, lam=.3):
    """One linear layer, fitted on the first n_train time steps, applied to all of them."""
    f = z.reshape(-1, z.shape[-1]).double()
    f = torch.cat([f, torch.ones(len(f), 1)], 1)
    y = torch.tensor(is_object).reshape(-1)
    m = n_train * z.shape[1] * z.shape[2]
    A, t = f[:m], y[:m].double() * 2 - 1
    w = torch.where(t > 0, (t < 0).sum() / (t > 0).sum(), 1.).double()
    W = torch.linalg.solve(A.T @ (A * w[:, None]) + lam * m * torch.eye(A.shape[1]).double(), A.T @ (w * t))
    return (f @ W).float().view(z.shape[:3]).numpy()


def auc(score, truth):
    s, y = score.ravel(), truth.ravel().astype(bool)
    r = s.argsort().argsort() + 1.
    a, b = y.sum(), (~y).sum()
    return (r[y].sum() - a * (a + 1) / 2) / (a * b)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("video")
    ap.add_argument("--start", type=float, default=0)
    ap.add_argument("--box", type=int, nargs=3, metavar=("X", "Y", "SIDE"))
    ap.add_argument("--out", default="look.npz")
    a = ap.parse_args()
    from transformers import AutoModel
    frames = read_clip(a.video, a.start, 8, 32, a.box)
    z = smooth(dense_features(AutoModel.from_pretrained("facebook/vjepa2-vitl-fpc64-256").eval(), frames))
    np.savez_compressed(a.out, frames=frames, colours=(to_colours(z) * 255).astype("uint8"))
    print("saved", a.out)
