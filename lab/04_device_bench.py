"""Experiment 4: will it run on MY device?

Builds JEPA encoders at the published sizes (random weights: speed does not depend on
the values) and times one forward pass. Copy this one file to the target device.
Run:  python lab/04_device_bench.py                    # CPU, up to ViT-L
      python lab/04_device_bench.py --device cuda --half --all
"""
import argparse
import json
import pathlib
import platform
import time

import torch
import torch.nn as nn
import torch.nn.functional as F

# name: width, depth, heads, mlp width, patch, image, frames (tubelet 2 if frames > 1), who uses it
MODELS = {
    "ViT-Ti/14 image": (192, 12, 3, 768, 14, 224, 1, "LeWorldModel encoder"),
    "ViT-S/16 image": (384, 12, 6, 1536, 16, 224, 1, "LeJEPA ViT-S/16"),
    "ViT-B/16 image": (768, 12, 12, 3072, 16, 384, 1, "V-JEPA 2.1 ViT-B, one image"),
    "ViT-L/16 16-frame clip": (1024, 24, 16, 4096, 16, 256, 16, "V-JEPA 2 ViT-L"),
    "ViT-H/14 image": (1280, 32, 16, 5120, 14, 224, 1, "I-JEPA ViT-H/14"),
    "ViT-g/16 16-frame clip": (1408, 40, 22, 6144, 16, 256, 16, "V-JEPA 2 ViT-g"),
}


class Block(nn.Module):
    def __init__(self, w, h, m):
        super().__init__()
        self.h, self.n1, self.n2 = h, nn.LayerNorm(w), nn.LayerNorm(w)
        self.qkv, self.out = nn.Linear(w, 3 * w), nn.Linear(w, w)
        self.mlp = nn.Sequential(nn.Linear(w, m), nn.GELU(), nn.Linear(m, w))

    def forward(self, x):
        B, N, W = x.shape
        q, k, v = self.qkv(self.n1(x)).view(B, N, 3, self.h, W // self.h).permute(2, 0, 3, 1, 4)
        x = x + self.out(F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(B, N, W))
        return x + self.mlp(self.n2(x))


class ViT(nn.Module):
    def __init__(self, w, d, h, m, patch, img, frames, _):
        super().__init__()
        self.t = 2 if frames > 1 else 1
        self.tokens = (img // patch) ** 2 * (frames // self.t)
        self.embed = nn.Linear(3 * self.t * patch * patch, w)
        self.blocks = nn.ModuleList(Block(w, h, m) for _ in range(d))
        self.norm = nn.LayerNorm(w)
        self.patch_dim = 3 * self.t * patch * patch

    def forward(self, x):
        x = self.embed(x)
        for b in self.blocks:
            x = b(x)
        return self.norm(x)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--half", action="store_true", help="fp16 (use on GPUs)")
    ap.add_argument("--all", action="store_true", help="include ViT-H and ViT-g")
    ap.add_argument("--reps", type=int, default=5)
    a = ap.parse_args()
    dt = torch.float16 if a.half else torch.float32
    rows = []
    print(f"{platform.processor() or platform.machine()} | torch {torch.__version__} | "
          f"{a.device} {dt} | {torch.get_num_threads()} threads")
    for name, cfg in MODELS.items():
        if not a.all and cfg[0] >= 1280:
            continue
        m = ViT(*cfg).to(a.device, dt).eval()
        x = torch.randn(1, m.tokens, m.patch_dim, device=a.device, dtype=dt)
        ts = []
        with torch.inference_mode():
            for i in range(a.reps + 1):
                t0 = time.perf_counter()
                m(x)
                if a.device == "cuda":
                    torch.cuda.synchronize()
                ts.append((time.perf_counter() - t0) * 1000)
        n = sum(p.numel() for p in m.parameters())
        ms = sorted(ts[1:])[a.reps // 2]
        rows.append(dict(model=name, used_by=cfg[-1], params_m=round(n / 1e6, 1), tokens=m.tokens,
                         ms=round(ms, 1), weights_mb=round(n * (2 if a.half else 4) / 1e6)))
        print(f"{name:24s} {n/1e6:7.1f}M params  {m.tokens:5d} tokens  {ms:9.1f} ms  ({cfg[-1]})", flush=True)
        del m
    out = pathlib.Path(__file__).parent / "results"
    out.mkdir(exist_ok=True)
    (out / "device_bench.json").write_text(json.dumps(rows, indent=1))
