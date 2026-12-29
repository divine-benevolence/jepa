"""Experiment 3: use the JEPA. Train a world model from pixels, then plan inside it.

No reward, no policy network, no demonstrations of the task: just random wandering,
then "find the actions whose imagined ending looks like the goal picture".

It also asks a question that surprises people: does a latent that a probe can read
perfectly also make a good map for planning?   Writes lab/results/plan_*.json.

Run:  python lab/03_plan.py                    all 15 runs, about 45 minutes on 4 CPU cores
      python lab/03_plan.py open 3 0           one run: room, latent size, seed (about 3 minutes)
"""
import json
import pathlib
import sys

import torch

from tinyjepa import MAX_STEP, knn_r2, loss_fn, make_models, random_actions, render, ridge_r2, step

OUT = pathlib.Path(__file__).parent / "results"
STEPS, BATCH, EPISODES = 1500, 256, 100
SUCCESS = 0.08                       # come within 8% of image width of the goal


def free(n, gen=None):
    return torch.rand(n, 2, generator=gen) * 0.9 + 0.05


def side(n, x0, gen):
    return torch.stack([torch.rand(n, generator=gen) * .3 + x0, torch.rand(n, generator=gen) * .8 + .1], 1)


def train(wall, dim, seed=0):
    torch.manual_seed(seed)
    enc, pred, tgt = make_models(dim)
    opt = torch.optim.AdamW([*enc.parameters(), *pred.parameters()], lr=1e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, STEPS)
    for _ in range(STEPS):
        p, a = free(BATCH), random_actions(BATCH)
        loss, _, _ = loss_fn("sigreg", enc, pred, tgt, render(p, wall), a, render(step(p, a, wall), wall))
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
    return enc.eval(), pred.eval()


@torch.no_grad()
def cem(model, z, zg, horizon, samples=200, iters=5, elites=20):
    """Cross-Entropy Method: guess plans, keep the best, guess again near them."""
    E, D = z.shape
    mu, sd = torch.zeros(E, horizon, 2), torch.ones(E, horizon, 2) * MAX_STEP
    for _ in range(iters):
        acts = (mu[:, None] + sd[:, None] * torch.randn(E, samples, horizon, 2)).clamp(-MAX_STEP, MAX_STEP)
        s = z[:, None].expand(E, samples, D).reshape(-1, D)
        dist = []
        for h in range(horizon):
            s = model(s, acts[:, :, h].reshape(-1, 2))
            dist.append(((s.view(E, samples, D) - zg[:, None]) ** 2).sum(-1))
        energy = dist[-1] + 0.1 * sum(dist)       # the JEPA "energy": end at the goal, and do not dawdle
        best = energy.topk(elites, largest=False).indices
        el = torch.gather(acts, 1, best[..., None, None].expand(-1, -1, horizon, 2))
        mu, sd = el.mean(1), el.std(1) + 1e-3
    return mu


@torch.no_grad()
def episodes(enc, pred, start, goal, wall, horizon, policy, budget=25):
    p, path = start.clone(), [start.clone()]
    zg = enc(render(goal, wall))
    for _ in range(budget):
        if policy == "random":
            a = random_actions(len(p))
        elif policy == "true_physics":        # same planner, but handed the real simulator
            a = cem(lambda s, u: step(s, u, wall), p, goal, horizon)[:, 0]
        else:
            a = cem(pred, enc(render(p, wall)), zg, horizon)[:, 0]        # act once, look again
        p = step(p, a, wall)
        path.append(p.clone())
    path = torch.stack(path, 1)
    done = ((path - goal[:, None]).norm(dim=-1) < SUCCESS).any(1)
    return done.float().mean().item(), path


def rank_corr(a, b):
    r = lambda v: v.argsort().argsort().float()
    return torch.corrcoef(torch.stack([r(a), r(b)]))[0, 1].item()


@torch.no_grad()
def extras(enc, pred, wall, g):
    """Energy landscape over a single action, and how fast blind imagination drifts."""
    p0, a_true = torch.tensor([[0.35, 0.6]]), torch.tensor([[0.07, -0.05]])
    zg = enc(render(step(p0, a_true, wall), wall))
    ax = torch.linspace(-MAX_STEP, MAX_STEP, 41)
    grid = torch.stack(torch.meshgrid(ax, ax, indexing="xy"), -1).view(-1, 2)
    e = ((pred(enc(render(p0, wall)).expand(len(grid), -1), grid) - zg) ** 2).sum(-1)
    energy = dict(ax=ax.tolist(), e=e.view(41, 41).tolist(), true=a_true[0].tolist())
    lib_p = free(6000, g)                       # read a latent by finding its nearest known picture
    lib_z = enc(render(lib_p, wall))
    read = lambda u: lib_p[torch.cdist(u, lib_z).argmin(1)]
    p = 0.25 + 0.5 * torch.rand(500, 2, generator=g)
    s, drift = enc(render(p, wall)), []
    for k in range(16):
        drift.append(dict(k=k, imagined=(read(s) - p).norm(dim=-1).mean().item(),
                          looking=(read(enc(render(p, wall))) - p).norm(dim=-1).mean().item()))
        a = random_actions(500, g)
        s, p = pred(s, a), step(p, a, wall)
    return dict(energy=energy, drift=drift)


def main(room, dim, seed):
    wall = room == "wall"
    enc, pred = train(wall, dim, seed)
    g = torch.Generator().manual_seed(5 + seed)
    q = free(2000, g)
    with torch.no_grad():
        z = enc(render(q, wall))
    i = torch.randint(0, 2000, (4000, 2), generator=g)
    stats = dict(probe_r2=ridge_r2(z[:1500], q[:1500], z[1500:], q[1500:]),
                 knn_r2=knn_r2(z[:1500], q[:1500], z[1500:], q[1500:]),
                 map_quality=rank_corr((q[i[:, 0]] - q[i[:, 1]]).norm(dim=1), (z[i[:, 0]] - z[i[:, 1]]).norm(dim=1)))
    n = EPISODES
    tests = {"open": (free(n, g), free(n, g))}
    plans = [("random", 0), ("jepa", 1), ("jepa", 5), ("true_physics", 5)]
    if wall:
        a, b, c = side(n, .1, g), side(n, .1, g), side(n, .6, g)
        tests = {"same_side": (a, b), "through_door": (a, c)}
        plans += [("jepa", 10), ("true_physics", 10)]
    rows, paths = [], {}
    for name, (s, t) in tests.items():
        for policy, H in plans:
            rate, path = episodes(enc, pred, s, t, wall, H, policy)
            rows.append(dict(room=room, dim=dim, seed=seed, test=name, policy=policy, horizon=H, success=rate, **stats))
            print({k: round(v, 3) if isinstance(v, float) else v for k, v in rows[-1].items()}, flush=True)
            if policy == "jepa" and H == 5:
                paths[name] = dict(paths=path[:40].tolist(), goals=t[:40].tolist())
    more = extras(enc, pred, wall, g) if seed == 0 else {}
    (OUT / f"plan_{room}_{dim}_{seed}.json").write_text(json.dumps(dict(rows=rows, paths=paths, **more)))


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    if len(sys.argv) > 3:
        torch.set_num_threads(1)
        main(sys.argv[1], int(sys.argv[2]), int(sys.argv[3]))
    else:
        for seed in range(3):
            for dim in (2, 3, 8, 16):
                main("open", dim, seed)
            main("wall", 3, seed)
