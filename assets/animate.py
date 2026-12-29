"""Builds the animations and the 3-D energy picture from real results.  python assets/animate.py"""
import importlib
import json
import pathlib
import sys

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.font_manager as fm
import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.colors import LinearSegmentedColormap
from PIL import Image

from plate import C, HERE, OUT

ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "lab"))
RES = ROOT / "lab/results"
plt.rcParams.update({"font.family": ["Inter", "DejaVu Sans"], "figure.facecolor": C["bg"], "axes.facecolor": "#0e0d0a", "text.color": C["ink"],
                     "axes.labelcolor": C["sub"], "xtick.color": C["sub"], "ytick.color": C["sub"], "axes.edgecolor": C["line"], "font.size": 12})
HEAT = LinearSegmentedColormap.from_list("h", ["#0e0d0a", "#3c2340", "#a83a4a", "#ff8a4a", "#ffe08a"])


def grab(fig):
    fig.canvas.draw()
    a = np.asarray(fig.canvas.buffer_rgba())[:, :, :3].copy()
    plt.close(fig)
    return a


def gif(frames, name, ms):
    ims = [Image.fromarray(f) for f in frames]
    pal = Image.fromarray(np.vstack([frames[i] for i in np.linspace(0, len(frames) - 1, 5).astype(int)])).quantize(200, method=Image.Quantize.MEDIANCUT)
    ims = [i.quantize(palette=pal, dither=Image.Dither.NONE if name != "pounce" else Image.Dither.FLOYDSTEINBERG) for i in ims]
    ims[0].save(OUT / f"{name}.gif", save_all=True, append_images=ims[1:], duration=ms, loop=0, optimize=True)
    print(name, len(ims), "frames", (OUT / f"{name}.gif").stat().st_size // 1000, "kB")


def pounce():
    rd = lambda n: cv2.imread(str(HERE / "media" / n))[:, :, ::-1]
    v, c, d = rd("fox_frames.jpg"), rd("fox_colours.jpg"), rd("fox_detector.jpg")
    cut = lambda a, i: cv2.resize(a[:, i * 256:(i + 1) * 256], (330, 330), interpolation=cv2.INTER_CUBIC)
    out = []
    for i in range(32):
        t = min(i / 2, 15)
        a, b, w = int(t), min(int(t) + 1, 15), t - int(t)
        mix = lambda s: (cut(s, a) * (1 - w) + cut(s, b) * w).astype("uint8")
        fig = plt.figure(figsize=(10.5, 4.1), dpi=84)
        for k, (im, lab) in enumerate([(cut(v, i), "The video"), (mix(c), "What V-JEPA 2 stores"), (mix(d), "Where a tiny detector sees “fox”")]):
            ax = fig.add_axes([.012 + k * .3305, .03, .3145, .8055])
            ax.imshow(im)
            ax.axis("off")
            ax.set_title(lab, fontsize=14.5, fontweight="bold", color=[C["ink"], C["enc"], C["pred"]][k], pad=9)
        if i < 10:
            fig.text(.835, .06, "studying", color=C["enc"], fontsize=13, ha="center", fontweight="bold")
        out.append(grab(fig))
    gif(out, "pounce", [125] * 31 + [1300])


def collapse():
    names = dict(none="No guard", ema="Slow teacher", vicreg="Spread rule (VICReg)", sigreg="Shape rule (SIGReg)")
    cols = dict(none=C["bad"], ema=C["tgt"], vicreg=C["enc"], sigreg=C["pred"])
    D = {m: json.loads((RES / f"collapse_{m}.json").read_text())[0] for m in names}
    steps = [f["step"] for f in D["none"]["frames"]]
    pos = np.array(D["none"]["pos"])
    cen = pos - pos.mean(0)
    XY = {}
    for m in names:
        XY[m] = []
        for f in D[m]["frames"]:
            xy = np.array(f["xy"])
            u, _, vt = np.linalg.svd((xy - xy.mean(0)).T @ cen)
            XY[m].append(xy @ (u @ vt))
    cm = LinearSegmentedColormap.from_list("p", ["#4fd0ff", "#9bd861", "#ffb04a"])
    out, dur = [], []
    sub = 5
    for k in range((len(steps) - 1) * sub + 1):
        a, w = divmod(k, sub)
        w /= sub
        b = min(a + 1, len(steps) - 1)
        st = steps[a] * (1 - w) + steps[b] * w
        fig = plt.figure(figsize=(10.5, 5.6), dpi=100)
        fig.text(.02, .945, f"Training step {st:.0f}", fontsize=19, fontweight="bold")
        for j, m in enumerate(names):
            ax = fig.add_axes([.02 + j * .245, .40, .225, .4219])
            p = XY[m][a] * (1 - w) + XY[m][b] * w
            ax.scatter(p[:, 0], p[:, 1], c=pos[:, 0], cmap=cm, s=9, lw=0)
            ax.set(xlim=(-4.3, 4.3), ylim=(-4.3, 4.3), xticks=[], yticks=[])
            ax.set_title(names[m], fontsize=13.5, fontweight="bold", color=cols[m], loc="left", pad=7)
        ax = fig.add_axes([.085, .09, .87, .235])
        for m in names:
            x = np.array([r["step"] for r in D[m]["log"]])
            y = np.log10([r["pred_loss"] for r in D[m]["log"]])
            q = np.linspace(0, st, 160)
            yy = np.interp(q, x, y)
            ax.plot(q, yy, color=cols[m], lw=2.4)
            ax.scatter(q[-1], yy[-1], color=cols[m], s=34, zorder=4)
        ax.set(xlim=(0, 1000), ylim=(-4.6, -.6), yticks=[-4, -3, -2, -1])
        ax.set_yticklabels(["0.0001", "0.001", "0.01", "0.1"], fontsize=10)
        ax.grid(axis="y", color=C["line"], lw=.7)
        ax.tick_params(length=0)
        for s in ax.spines.values():
            s.set_visible(False)
        ax.text(995, -.98, "prediction loss, lower looks better", ha="right", fontsize=12, color=C["sub"])
        out.append(grab(fig))
        dur.append(110)
    dur[-1] = 2600
    gif(out, "collapse", dur)


def load_model():
    plan = importlib.import_module("03_plan")
    f = pathlib.Path(RES / "world_model.pt")
    from tinyjepa import make_models
    enc, pred, _ = make_models(3)
    if f.exists():
        s = torch.load(f, weights_only=True)
        enc.load_state_dict(s["enc"]); pred.load_state_dict(s["pred"])
    else:
        enc, pred = plan.train(False, 3, 0)
        torch.save(dict(enc=enc.state_dict(), pred=pred.state_dict()), f)
    return enc.eval(), pred.eval(), plan


def field(enc, goal, n=60):
    from tinyjepa import render
    g = torch.linspace(.05, .95, n)
    P = torch.stack(torch.meshgrid(g, g, indexing="xy"), -1).view(-1, 2)
    with torch.no_grad():
        z = enc(render(P))
        return P, z, ((z - enc(render(goal))) ** 2).sum(1).view(n, n).numpy()


def planning():
    from tinyjepa import MAX_STEP, render, step
    torch.manual_seed(4)
    enc, pred, plan = load_model()
    p, goal = torch.tensor([[.14, .84]]), torch.tensor([[.84, .18]])
    P, Z, F = field(enc, goal)
    near = lambda z: P[torch.cdist(z, Z).argmin(1)].numpy()
    trail, shots = [p[0].numpy()], []
    with torch.no_grad():
        zg = enc(render(goal))
        for t in range(14):
            z = enc(render(p))
            acts = (torch.rand(60, 5, 2) * 2 - 1) * MAX_STEP
            s, tr = z.expand(60, -1), []
            for h in range(5):
                s = pred(s, acts[:, h]); tr.append(near(s))
            fan = np.stack(tr, 1)
            best = plan.cem(pred, z, zg, 5)
            s, tb = z, []
            for h in range(5):
                s = pred(s, best[:, h]); tb.append(near(s)[0])
            shots.append((p[0].numpy(), fan, np.array(tb), list(trail)))
            p = step(p, best[:, 0]); trail.append(p[0].numpy())
            if (p - goal).norm() < .05:
                break
    shots.append((p[0].numpy(), None, None, list(trail)))
    out, dur = [], []
    for pos, fan, tb, tl in shots:
        for phase in ((0, 1, 2) if fan is not None else (3,)):
            fig = plt.figure(figsize=(10.5, 5.9), dpi=100)
            for k in range(2):
                ax = fig.add_axes([.015 + k * .4975, .02, .4725, .841])
                if k:
                    ax.imshow(np.sqrt(F).max() - np.sqrt(F), extent=(.05, .95, .95, .05), cmap=HEAT, interpolation="bicubic")
                q0 = np.array(tl)
                ax.plot(q0[:, 0], q0[:, 1], color=C["ink"], lw=2, ls=(0, (1, 2)))
                if fan is not None and phase >= 1:
                    for f in fan[:40]:
                        q = np.vstack([pos, f])
                        ax.plot(q[:, 0], q[:, 1], color=C["enc"], lw=1, alpha=.35)
                if fan is not None and phase == 2:
                    q = np.vstack([pos, tb])
                    ax.plot(q[:, 0], q[:, 1], color=C["pred"] if not k else C["ink"], lw=4.5, solid_capstyle="round")
                ax.scatter(*goal[0], marker="*", s=420, color=C["warn"], zorder=5, edgecolor=C["bg"])
                ax.scatter(*pos, s=210, color=C["ink"], zorder=6, edgecolor=C["bg"], lw=2)
                ax.set(xlim=(.02, .98), ylim=(.98, .02), xticks=[], yticks=[])
                ax.set_title(["The world, and the futures it imagines", "Its energy map: brighter feels closer to the goal"][k], fontsize=14, fontweight="bold", loc="left", pad=9, color=[C["ink"], C["pred"]][k])
            fig.text(.025, .045, ["1  Look", "2  Imagine many futures", "3  Pick the best, take one step", "Arrived"][phase], fontsize=15, fontweight="bold", color=C["warn"])
            out.append(grab(fig))
            dur.append([260, 420, 620, 2400][phase])
    gif(out, "planning", dur)


def energy3d():
    enc, _, _ = load_model()
    goal = torch.tensor([[.72, .3]])
    P, _, F = field(enc, goal, 70)
    H = np.sqrt(F)
    X, Y = P[:, 0].view(70, 70).numpy(), P[:, 1].view(70, 70).numpy()
    from scipy.interpolate import RegularGridInterpolator
    g = np.linspace(.05, .95, 70)
    f = RegularGridInterpolator((g, g), H, bounds_error=False, fill_value=None)
    fig = plt.figure(figsize=(12, 7), dpi=200)
    ax = fig.add_axes([-.25, -.42, 1.5, 1.5], projection="3d", computed_zorder=False)
    ax.set_facecolor(C["bg"])
    ax.plot_surface(X, Y, H, facecolors=HEAT(1 - H / H.max()), rcount=70, ccount=70, linewidth=.15, edgecolor=(1, 1, 1, .10), shade=True, zorder=1)
    for a, col in [((.12, .86), C["enc"]), ((.9, .9), C["tgt"]), ((.14, .16), C["llm"])]:
        q, tr = np.array(a), []
        for _ in range(260):                                   # roll downhill
            tr.append(q.copy())
            d = np.array([f((q[1], q[0] + .01)) - f((q[1], q[0] - .01)), f((q[1] + .01, q[0])) - f((q[1] - .01, q[0]))]).ravel()
            q = np.clip(q - .006 * d / (np.linalg.norm(d) + 1e-9), .05, .95)
            if f((q[1], q[0])) < .12:
                break
        tr = np.array(tr)
        z = np.array([f((b, a_)) for a_, b in tr]).ravel() + .06
        ax.plot(tr[:, 0], tr[:, 1], z, color=col, lw=4, zorder=5)
        ax.scatter(*tr[0], z[0], s=130, color=col, edgecolor=C["bg"], zorder=6)
    ax.scatter(*goal[0].numpy(), .1, marker="*", s=700, color=C["warn"], edgecolor=C["bg"], zorder=7)
    ax.view_init(43, -122)
    ax.set_axis_off()
    ax.set_box_aspect((1, 1, .52))
    fig.text(.04, .925, "The goal is the bottom of a valley", fontsize=25, fontweight="bold")
    fig.text(.04, .875, "Real energy of our mini JEPA: height is the latent distance to the goal (star). Three balls roll downhill.", fontsize=13.5, color=C["sub"])
    fig.savefig(OUT / "energy3d.webp", pil_kwargs=dict(quality=90), facecolor=C["bg"])
    plt.close(fig)
    print("energy3d")


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    for f in sys.argv[1:] or ["pounce", "collapse", "energy3d", "planning"]:
        globals()[f]()
