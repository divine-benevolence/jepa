"""Experiment 1: what is collapse, and what stops it?

Same data, same network, four training recipes. Writes lab/results/collapse.json.
Run:  python lab/01_collapse.py            (about 6 minutes on 4 CPU cores)
"""
import json
import pathlib
import sys

import torch

from tinyjepa import (effective_rank, ema_update, loss_fn, make_models, random_actions,
                      render, ridge_r2, step)

OUT = pathlib.Path(__file__).parent / "results"
STEPS, BATCH, DIM = 1000, 256, 16
SNAP = [0, 20, 50, 100, 150, 200, 300, 400, 600, 800, 1000]


def run(method, seed=0, snaps=True):
    torch.manual_seed(seed)
    enc, pred, tgt = make_models(DIM)
    opt = torch.optim.AdamW([*enc.parameters(), *pred.parameters()], lr=1e-3, weight_decay=1e-4)
    gen = torch.Generator().manual_seed(1234)
    test_pos = torch.rand(1200, 2, generator=gen) * 0.9 + 0.05
    test_x = render(test_pos)
    log, frames = [], []
    for it in range(STEPS + 1):
        if it % 50 == 0 or it in SNAP:
            enc.eval()
            with torch.no_grad():
                z = enc(test_x)
                a = random_actions(1200, torch.Generator().manual_seed(7))
                z1 = enc(render(step(test_pos, a)))
                mse = float(((pred(z, a) - z1) ** 2).mean())
            enc.train()
            var = float(z.var(0).mean())
            # A probe rescales its input, so it can still read a cloud that has shrunk to
            # almost nothing. Real users of the latent (planner, int8 weights, a second
            # network) cannot. So we also probe after adding a small fixed amount of noise.
            zn = z + 0.05 * torch.randn(z.shape, generator=torch.Generator().manual_seed(3))
            row = dict(step=it, pred_loss=mse, std=var**0.5, rank=effective_rank(z),
                       probe_r2=ridge_r2(z[:800], test_pos[:800], z[800:], test_pos[800:]),
                       probe_noisy=ridge_r2(zn[:800], test_pos[:800], zn[800:], test_pos[800:]))
            log.append(row)
            if snaps and it in SNAP:
                c = z - z.mean(0)
                _, _, v = torch.linalg.svd(c, full_matrices=False)
                pc = c[:300] @ v[:2].T
                frames.append(dict(step=it, xy=[[round(float(u), 3) for u in q] for q in pc]))
        pos = torch.rand(BATCH, 2) * 0.9 + 0.05
        act = random_actions(BATCH)
        loss, _, _ = loss_fn(method, enc, pred, tgt, render(pos), act, render(step(pos, act)))
        opt.zero_grad()
        loss.backward()
        opt.step()
        if method == "ema":
            ema_update(tgt, enc, 0.99)
    return dict(method=method, seed=seed, log=log, frames=frames,
                pos=[[round(float(u), 3) for u in q] for q in test_pos[:300]])


if __name__ == "__main__":
    torch.set_num_threads(int(sys.argv[2]) if len(sys.argv) > 2 else 4)
    OUT.mkdir(exist_ok=True)
    todo = sys.argv[1].split(",") if len(sys.argv) > 1 else ["none", "ema", "vicreg", "sigreg"]
    for m in todo:
        r = [run(m, s, snaps=s == 0) for s in range(3)]
        (OUT / f"collapse_{m}.json").write_text(json.dumps(r))
        for x in r:
            e = x["log"][-1]
            print(f"{m:7s} seed {x['seed']}  pred_loss {e['pred_loss']:.2e}  std {e['std']:.3f}  "
                  f"rank {e['rank']:.1f}/{DIM}  probe R2 {e['probe_r2']:.3f}  "
                  f"with readout noise {e['probe_noisy']:.3f}", flush=True)
