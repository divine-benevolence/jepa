"""Experiment 5: what does a JEPA imagine when the future is a coin flip?

A dot moves up by a fixed amount AND jumps left or right at random. The picture before the
jump gives no clue about which. We compare two ways of building a world model:

  jepa    encoder and predictor learn together, so the encoder may choose what to forget
  frozen  the encoder is fixed and remembers everything, only the predictor learns

Run:  python lab/06_two_futures.py         (about 6 minutes on 4 CPU cores)
"""
import json
import pathlib

import torch
import torch.nn.functional as F

from tinyjepa import Decoder, Encoder, Predictor, knn_r2, render, sigreg

OUT = pathlib.Path(__file__).parent / "results"
DIM, STEPS, BATCH, JUMP = 8, 1500, 256, 0.25


def pair(n, gen=None):
    p = torch.rand(n, 2, generator=gen) * torch.tensor([0.3, 0.5]) + torch.tensor([0.35, 0.35])
    side = (torch.rand(n, generator=gen) < 0.5).float() * 2 - 1
    q = p + torch.stack([side * JUMP, torch.full((n,), -0.15)], 1)
    return p, q, side


def train(frozen_encoder=None, seed=0):
    """frozen_encoder=None: a normal JEPA that shapes its own latent.
    Otherwise: keep that encoder fixed and train only the predictor on top of it."""
    torch.manual_seed(seed)
    enc, pred = frozen_encoder or Encoder(DIM), Predictor(DIM)
    params = [*pred.parameters()] + ([] if frozen_encoder else [*enc.parameters()])
    opt = torch.optim.AdamW(params, lr=1e-3)
    zero = torch.zeros(BATCH, 2)
    for _ in range(STEPS):
        p, q, _ = pair(BATCH)
        with torch.set_grad_enabled(frozen_encoder is None):
            z0, z1 = enc(render(torch.cat([p, q]))).chunk(2)        # one batch, so BatchNorm sees both
        loss = F.mse_loss(pred(z0, zero), z1)
        if frozen_encoder is None:
            loss = loss + 0.05 * (sigreg(z0) + sigreg(z1)) / 2
        opt.zero_grad(); loss.backward(); opt.step()
    return enc.eval(), pred.eval()


def autoencoder(seed=0):
    """An encoder that is forced to remember everything in the picture."""
    torch.manual_seed(seed)
    enc, dec = Encoder(DIM), Decoder(DIM)
    opt = torch.optim.AdamW([*enc.parameters(), *dec.parameters()], lr=2e-3)
    for _ in range(STEPS):
        p, q, _ = pair(BATCH // 2)
        x = render(torch.cat([p, q]))
        loss = F.mse_loss(dec(enc(x)), x) * 100
        opt.zero_grad(); loss.backward(); opt.step()
    return enc.eval(), dec


def viewer(enc, seed=0):
    """A decoder for looking at latents. Trained afterwards, the model never sees it."""
    torch.manual_seed(seed)
    dec = Decoder(DIM)
    opt = torch.optim.Adam(dec.parameters(), lr=2e-3)
    for _ in range(STEPS):
        p, q, _ = pair(BATCH // 2)
        x = render(torch.cat([p, q]))
        with torch.no_grad():
            z = enc(x)
        loss = F.mse_loss(dec(z), x) * 100
        opt.zero_grad(); loss.backward(); opt.step()
    return dec


@torch.no_grad()
def examine(enc, pred, dec):
    p, q, side = pair(3000, torch.Generator().manual_seed(1))
    other = q.clone(); other[:, 0] -= 2 * side * JUMP
    zq, zo, zp = enc(render(q)), enc(render(other)), pred(enc(render(p)), torch.zeros(3000, 2))
    spread = (zq - zq[torch.randperm(3000)]).norm(dim=1).mean()
    y = torch.stack([side, side], 1)
    i = 7
    show = dict(before=render(p[i:i+1]), left=render(torch.where(side[i] < 0, q[i], other[i])[None]),
                right=render(torch.where(side[i] > 0, q[i], other[i])[None]), seen=dec(zq[i:i+1]), imagined=dec(zp[i:i+1]))
    return dict(
        # how different do the two real futures look INSIDE the latent, compared with any two pictures?
        gap_vs_spread=((zq - zo).norm(dim=1).mean() / spread).item(),
        side_readable=knn_r2(zq[:2000], y[:2000], zq[2000:], y[2000:]),
        height_readable=knn_r2(zq[:2000], q[:2000, 1:], zq[2000:], q[2000:, 1:]),
        miss_truth=((zp - zq).norm(dim=1).mean() / spread).item(),
        miss_average=((zp - (zq + zo) / 2).norm(dim=1).mean() / spread).item(),
        images={k: [[round(u, 3) for u in r] for r in v.view(32, 32).clamp(0, 1).tolist()] for k, v in show.items()})


if __name__ == "__main__":
    res = {}
    enc, pred = train()
    res["jepa"] = examine(enc, pred, viewer(enc))
    enc, dec = autoencoder()
    _, pred = train(frozen_encoder=enc)
    res["frozen"] = examine(enc, pred, viewer(enc))
    (OUT / "two_futures.json").write_text(json.dumps(res))
    for k, v in res.items():
        print(k, {a: round(b, 3) for a, b in v.items() if a != "images"})
