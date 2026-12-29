"""Exports the trained mini world model so explorer/index.html can run it in a browser.

Run:  python lab/05_export_web.py          (about 2 minutes) -> lab/results/web_model.json
"""
import base64
import importlib
import json
import pathlib

import numpy as np
import torch
import torch.nn as nn

from tinyjepa import render

plan = importlib.import_module("03_plan")
OUT = pathlib.Path(__file__).parent / "results/web_model.json"


def fold(conv_or_linear, bn):
    """BatchNorm at inference is a scale and a shift, so bake it into the layer before it."""
    w, b = conv_or_linear.weight.detach().clone(), conv_or_linear.bias.detach().clone()
    k = bn.weight / (bn.running_var + bn.eps).sqrt()
    return w * k.view(-1, *[1] * (w.dim() - 1)), (b - bn.running_mean) * k + bn.bias


def pack(t):
    return dict(shape=list(t.shape), b64=base64.b64encode(t.detach().numpy().astype("<f4").tobytes()).decode())


if __name__ == "__main__":
    torch.set_num_threads(2)
    enc, pred = plan.train(wall=False, dim=3, seed=0)
    n, layers = enc.net, []
    for i in (0, 3, 6):
        layers += fold(n[i], n[i + 1])
    layers += fold(n[10], n[11])
    layers += [n[13].weight, n[13].bias]
    p = pred.net
    pw = [p[0].weight, p[0].bias, p[1].weight, p[1].bias, p[3].weight, p[3].bias, p[4].weight, p[4].bias, p[6].weight, p[6].bias]
    with torch.no_grad():                              # reference values, so the JS port can be checked
        pos, act = torch.tensor([[.3, .7], [.62, .21]]), torch.tensor([[.05, -.1], [-.12, .03]])
        z = enc(render(pos))
        ref = dict(pos=pos.tolist(), act=act.tolist(), z=z.tolist(), next=pred(z, act).tolist())
    OUT.write_text(json.dumps(dict(enc=[pack(t) for t in layers], pred=[pack(t) for t in pw], ref=ref)))
    print(sum(t.numel() for t in [*layers, *pw]), "parameters,", OUT.stat().st_size // 1000, "kB")
