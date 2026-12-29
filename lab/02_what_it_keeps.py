"""Experiment 2: what does each objective choose to remember?

Every image holds two dots:
  * the AGENT, small, moved by the action  -> its future is predictable
  * a DISTRACTOR, larger and brighter in total. Two versions:
      flicker : jumps to a random place every frame (unpredictable, like TV static)
      frozen  : random place per clip, but does not move (perfectly predictable, useless)

We squeeze each model through a small latent and then ask, with probes, which
of the two dots survived.  Writes lab/results/keeps_*.json.
Run:  python lab/02_what_it_keeps.py       (about 10 minutes on 4 CPU cores)
"""
import json
import pathlib
import sys

import torch
import torch.nn.functional as F

from tinyjepa import (Decoder, blob, ema_update, loss_fn, make_models, random_actions,
                      render, ridge_r2, step, knn_r2)

OUT = pathlib.Path(__file__).parent / "results"
STEPS, BATCH, DIM = 1000, 256, 4


def scene(n, kind, gen=None):
    r = lambda: torch.rand(n, 2, generator=gen) * 0.9 + 0.05
    p0, d0 = r(), r()
    d1 = r() if kind == "flicker" else d0
    a = random_actions(n, gen)
    p1 = step(p0, a)
    big = lambda d: 0.8 * blob(d, 0.10)
    return render(p0, extra=big(d0)), a, render(p1, extra=big(d1)), p0, d0


def run(objective, kind, seed):
    torch.manual_seed(seed)
    enc, pred, tgt = make_models(DIM)
    dec = Decoder(DIM)
    opt = torch.optim.AdamW([*enc.parameters(), *pred.parameters(), *dec.parameters()], lr=1e-3)
    for _ in range(STEPS):
        x0, a, x1, *_ = scene(BATCH, kind)
        if objective == "autoencoder":        # rebuild the frame you just saw
            loss = F.mse_loss(dec(enc(x0)), x0) * 100
        elif objective == "next_pixels":      # generative world model: draw the next frame
            loss = F.mse_loss(dec(pred(enc(x0), a)), x1) * 100
        else:                                 # JEPA: predict the next latent
            loss, _, _ = loss_fn(objective, enc, pred, tgt, x0, a, x1)
        opt.zero_grad()
        loss.backward()
        opt.step()
        if objective == "ema":
            ema_update(tgt, enc, 0.99)
    enc.eval()
    with torch.no_grad():
        x0, _, _, p, d = scene(3000, kind, torch.Generator().manual_seed(99))
        z = enc(x0)
    out = dict(objective=objective, kind=kind, seed=seed,
               agent=ridge_r2(z[:2000], p[:2000], z[2000:], p[2000:]),
               distractor=ridge_r2(z[:2000], d[:2000], z[2000:], d[2000:]),
               agent_knn=knn_r2(z[:2000], p[:2000], z[2000:], p[2000:]),
               distractor_knn=knn_r2(z[:2000], d[:2000], z[2000:], d[2000:]))
    print({k: round(v, 3) if isinstance(v, float) else v for k, v in out.items()}, flush=True)
    return out


if __name__ == "__main__":
    kinds = [sys.argv[1]] if len(sys.argv) > 1 else ["flicker", "frozen"]
    torch.set_num_threads(int(sys.argv[2]) if len(sys.argv) > 2 else 4)
    objectives = [sys.argv[3]] if len(sys.argv) > 3 else ["autoencoder", "next_pixels", "ema", "sigreg"]
    OUT.mkdir(exist_ok=True)
    for k in kinds:
        for o in objectives:
            (OUT / f"keeps_{k}_{o}.json").write_text(json.dumps([run(o, k, s) for s in range(3)]))
