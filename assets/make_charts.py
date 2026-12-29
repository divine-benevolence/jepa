"""Regenerates every data chart from lab/results/*.json and the published numbers below.

    python assets/make_charts.py
"""
import csv
import glob
import json
import pathlib
import collections

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap

from svgkit import THEMES

ROOT = pathlib.Path(__file__).resolve().parent.parent
RES, FIG = ROOT / "lab/results", ROOT / "assets/figures"
plt.rcParams.update({"font.family": ["Inter", "DejaVu Sans"], "font.size": 11.5, "svg.fonttype": "path",
                     "axes.spines.top": False, "axes.spines.right": False, "svg.hashsalt": "jepa"})
C = {}


def themed(fn):
    """Draw once per theme."""
    def go():
        for t, c in THEMES.items():
            C.clear()
            C.update(c)
            plt.rcParams.update({"figure.facecolor": c["bg"], "axes.facecolor": c["bg"], "savefig.facecolor": c["bg"],
                                 "text.color": c["ink"], "axes.labelcolor": c["sub"], "xtick.color": c["sub"],
                                 "ytick.color": c["sub"], "axes.edgecolor": c["line"], "grid.color": c["line"]})
            fig = fn()
            fig.savefig(FIG / f"{fn.__name__}-{t}.svg", metadata={"Date": None})
            plt.close(fig)
        print(fn.__name__)
    go.name = fn.__name__
    return go


def title(fig, t, s=None, top=0.965):
    h = fig.get_figheight()
    fig.text(0.02, 1 - 0.30 / h, t, fontsize=15, fontweight="bold", color=C["ink"], va="center")
    if s:
        fig.text(0.02, 1 - 0.60 / h, s, fontsize=11, color=C["sub"], va="center")


def bare(ax, grid=None):
    ax.tick_params(length=0)
    if grid:
        ax.grid(axis=grid, lw=.6, alpha=.6)
        ax.set_axisbelow(True)


NAMES = {"none": "No guard", "ema": "Slow teacher (EMA)", "vicreg": "VICReg", "sigreg": "SIGReg"}
ROLE = {"none": "bad", "ema": "tgt", "vicreg": "enc", "sigreg": "pred"}


@themed
def collapse():
    fig, axs = plt.subplots(1, 3, figsize=(10, 4))
    fig.subplots_adjust(left=.06, right=.98, top=.70, bottom=.13, wspace=.26)
    title(fig, "The broken model has the best loss", "Mini world model on moving-dot images. Mean of 3 seeds, band shows min to max.")
    for ax, (k, lab) in zip(axs, [("pred_loss", "Prediction loss (lower looks better)"), ("std", "Spread of the latents"),
                                  ("probe_noisy", "Can we still read the position?")]):
        for m in NAMES:
            runs = json.loads((RES / f"collapse_{m}.json").read_text())
            x = [r["step"] for r in runs[0]["log"]]
            y = np.array([[r[k] for r in run["log"]] for run in runs])
            ax.plot(x, y.mean(0), color=C[ROLE[m]], lw=2.4 if m == "none" else 1.9, label=NAMES[m], zorder=3 if m == "none" else 2)
            ax.fill_between(x, y.min(0), y.max(0), color=C[ROLE[m]], alpha=.16, lw=0)
        ax.set_title(lab, fontsize=11.5, loc="left", color=C["ink"])
        bare(ax, "y")
        ax.set_xlabel("training step")
    axs[0].set_yscale("log")
    axs[2].set_ylim(-.05, 1.05)
    fig.legend(*axs[0].get_legend_handles_labels(), loc="upper left", bbox_to_anchor=(.012, .86), ncol=4, frameon=False, columnspacing=1.6)
    return fig


@themed
def collapse_clouds():
    fig, axs = plt.subplots(1, 4, figsize=(10, 3.5))
    fig.subplots_adjust(left=.02, right=.98, top=.72, bottom=.03, wspace=.06)
    title(fig, "Same data, same network, four recipes: the latents after training",
          "Each point is one image, drawn at the same scale. Colour is the dot's true left-to-right position.")
    cm = LinearSegmentedColormap.from_list("b", [C["enc"], C["line"], C["pred"]])
    for ax, m in zip(axs, NAMES):
        r = json.loads((RES / f"collapse_{m}.json").read_text())[0]
        xy, p = np.array(r["frames"][-1]["xy"]), np.array(r["pos"])
        ax.scatter(xy[:, 0], xy[:, 1], c=p[:, 0], cmap=cm, s=15, lw=0)
        ax.set(xlim=(-4.4, 4.4), ylim=(-4.4, 4.4), xticks=[], yticks=[], aspect="equal")
        for s in ax.spines.values():
            s.set_visible(True)
        ax.set_title(NAMES[m], fontsize=12, color=C["ink"])
    axs[0].annotate("all 300 images\nare in this speck", (0.05, .1), (0, 2.6), ha="center", fontsize=11, color=C["bad"],
                    arrowprops=dict(arrowstyle="->", color=C["bad"], lw=1.4))
    return fig


@themed
def keeps():
    fig, axs = plt.subplots(1, 2, figsize=(10, 3.9), sharey=True)
    fig.subplots_adjust(left=.19, right=.965, top=.70, bottom=.13, wspace=.10)
    title(fig, "A JEPA remembers what it can predict, useful or not",
          "How well each dot's position can be recovered from a 4-number latent (nearest-neighbour probe R², 3 seeds).")
    order = [("autoencoder", "Rebuild this frame"), ("next_pixels", "Draw the next frame"), ("ema", "JEPA, slow teacher"), ("sigreg", "JEPA, SIGReg")]
    for ax, (k, t) in zip(axs, [("flicker", "Distractor jumps at random"), ("frozen", "Distractor never moves")]):
        for i, (o, lab) in enumerate(order):
            rs = json.loads((RES / f"keeps_{k}_{o}.json").read_text())
            for j, (key, role) in enumerate([("agent_knn", "enc"), ("distractor_knn", "pred")]):
                v = [max(0, r[key]) for r in rs]
                y = -i + (.18 if j == 0 else -.18)
                ax.barh(y, np.mean(v), .32, color=C[role], label=["the agent (what we care about)", "the distractor"][j] if i == 0 else None)
                ax.scatter(v, [y] * len(v), s=12, color=C["bg"], edgecolor=C["ink"], lw=.7, zorder=4)
                ax.text(max(max(v), np.mean(v)) + .035, y, f"{np.mean(v):.2f}", va="center", fontsize=11, color=C["ink"])
        ax.set(xlim=(0, 1.16), yticks=[-i for i in range(4)], xticks=[0, .5, 1])
        ax.set_yticklabels([l for _, l in order], color=C["ink"])
        ax.set_title(t, fontsize=12, loc="left", color=C["ink"])
        bare(ax, "x")
        ax.spines["left"].set_visible(False)
    fig.legend(*axs[0].get_legend_handles_labels(), loc="upper left", bbox_to_anchor=(.012, .86), ncol=2, frameon=False)
    return fig


def plan_rows():
    return [r for f in sorted(glob.glob(str(RES / "plan_*.json"))) for r in json.loads(open(f).read())["rows"]]


@themed
def map_quality():
    rows = [r for r in plan_rows() if r["room"] == "open"]
    dims = sorted({r["dim"] for r in rows})
    fig, axs = plt.subplots(1, 3, figsize=(10, 3.8), gridspec_kw=dict(width_ratios=[1, 1, 1.35]))
    fig.subplots_adjust(left=.05, right=.98, top=.70, bottom=.16, wspace=.20)
    title(fig, "The probe and the planner disagree about which latent is best",
          "SIGReg world models that differ only in latent size. The real world here has 2 dimensions. Dots are seeds, bars are means.")

    def bars(ax, key, pick, dx, w, role, alpha=1.0):
        for i, d in enumerate(dims):
            v = [r[key] for r in rows if r["dim"] == d and (r["policy"], r["horizon"]) == pick]
            ax.bar(i + dx, np.mean(v), w, color=C[role], alpha=alpha)
            ax.scatter([i + dx] * len(v), v, s=13, color=C["bg"], edgecolor=C["ink"], lw=.7, zorder=4)
            ax.text(i + dx, max(v) + .04, f"{100*np.mean(v):.0f}%" if key == "success" else f"{np.mean(v):.2f}", ha="center", fontsize=10.5, color=C["ink"])
    bars(axs[0], "probe_r2", ("jepa", 5), 0, .56, "enc")
    bars(axs[1], "map_quality", ("jepa", 5), 0, .56, "tgt")
    bars(axs[2], "success", ("jepa", 1), -.21, .38, "pred", .5)
    bars(axs[2], "success", ("jepa", 5), .21, .38, "pred")
    for ax, t in zip(axs, ["Linear probe R²", "Far in latent = far in reality?", "Planning success (pale: 1 step, solid: 5)"]):
        ax.set(ylim=(0, 1.16), xticks=range(len(dims)), yticks=[0, .5, 1], xlabel="numbers in the latent")
        ax.set_xticklabels(dims)
        ax.set_title(t, fontsize=11.5, loc="left", color=C["ink"])
        bare(ax, "y")
    return fig


@themed
def energy():
    d = json.loads((RES / "plan_open_3_0.json").read_text())
    fig, axs = plt.subplots(1, 2, figsize=(10, 4.5), gridspec_kw=dict(width_ratios=[1.12, 1]))
    fig.subplots_adjust(left=.07, right=.97, top=.77, bottom=.12, wspace=.18)
    title(fig, "Planning is walking downhill on an energy landscape", "Real output of the trained mini model from lab/03_plan.py. Circles are starts, stars are goals.")
    ax, e = axs[0], d["energy"]
    cm = LinearSegmentedColormap.from_list("s", [C["enc_bg"], C["enc"]])
    im = ax.contourf(e["ax"], e["ax"], np.array(e["e"]), 14, cmap=cm)
    ax.scatter(*e["true"], marker="*", s=230, color=C["pred"], edgecolor=C["bg"], zorder=4)
    ax.annotate("action that really\nreaches the goal", e["true"], (-.055, .035), color=C["ink"], fontsize=11, ha="center",
                arrowprops=dict(arrowstyle="->", color=C["ink"], lw=1))
    ax.set(xlabel="move left / right", ylabel="move up / down", aspect="equal", xticks=[-.1, 0, .1], yticks=[-.1, 0, .1])
    ax.invert_yaxis()
    ax.set_title("Energy of every possible single action", fontsize=12, loc="left", color=C["ink"])
    cb = fig.colorbar(im, ax=ax, fraction=.045, pad=.03, ticks=[])
    cb.set_label("low energy  →  high energy")
    cb.outline.set_visible(False)
    bare(ax)
    ax = axs[1]
    P = d["paths"]["open"]
    for p, g in list(zip(P["paths"], P["goals"]))[:9]:
        p = np.array(p)
        hit = np.where(np.linalg.norm(p - g, axis=1) < .08)[0]
        p = p[:hit[0] + 1] if len(hit) else p
        ax.plot(p[:, 0], p[:, 1], color=C["enc"] if len(hit) else C["bad"], lw=1.6, alpha=.9)
        ax.scatter(*p[0], s=26, color=C["bg"], edgecolor=C["enc"] if len(hit) else C["bad"], lw=1.5, zorder=3)
        if not len(hit):
            ax.plot([p[-1, 0], g[0]], [p[-1, 1], g[1]], color=C["bad"], lw=1, ls=(0, (3, 3)))
        ax.scatter(*g, marker="*", s=110, color=C["pred"], zorder=3, lw=0)
    ax.set(xlim=(0, 1), ylim=(1, 0), aspect="equal", xticks=[], yticks=[])
    for s in ax.spines.values():
        s.set_visible(True)
    ax.set_title("Nine planned trips (red: missed its goal)", fontsize=12, loc="left", color=C["ink"])
    return fig


@themed
def door():
    rows = [r for r in plan_rows() if r["room"] == "wall"]
    d = json.loads((RES / "plan_wall_3_0.json").read_text())
    fig, axs = plt.subplots(1, 2, figsize=(10, 4.4), gridspec_kw=dict(width_ratios=[1, 1.25]))
    fig.subplots_adjust(left=.0, right=.97, top=.77, bottom=.12, wspace=.46)
    title(fig, "Add a wall, and the model's inner map fails before the planner does", "Same planner in every row. Only the model it imagines with changes. 100 trips per bar, 3 seeds.")
    ax = axs[0]
    P = d["paths"]["through_door"]
    for p, g in list(zip(P["paths"], P["goals"]))[:12]:
        p = np.array(p)
        ok = (np.linalg.norm(p - g, axis=1) < .08).any()
        ax.plot(p[:, 0], p[:, 1], color=C["enc"] if ok else C["bad"], lw=1.4, alpha=.85)
        ax.scatter(*g, marker="*", s=70, color=C["pred"], zorder=3, lw=0)
    for a, b in [(0, .38), (.62, 1)]:
        ax.fill_between([.48, .52], a, b, color=C["ink"], lw=0)
    ax.set(xlim=(0, 1), ylim=(1, 0), aspect="equal", xticks=[], yticks=[])
    for s in ax.spines.values():
        s.set_visible(True)
    ax.set_title("Blue: arrived. Red: stuck.", fontsize=12, loc="left", color=C["ink"])
    ax = axs[1]
    bars = [("random", 0, "Random moves", "line"), ("jepa", 1, "JEPA, looks 1 step ahead", "pred"), ("jepa", 5, "JEPA, 5 steps", "pred"),
            ("jepa", 10, "JEPA, 10 steps", "pred"), ("true_physics", 10, "True physics, 10 steps", "tgt")]
    for i, (pol, h, lab, role) in enumerate(bars):
        for j, t in enumerate(["same_side", "through_door"]):
            v = [100 * r["success"] for r in rows if r["policy"] == pol and r["horizon"] == h and r["test"] == t]
            y = -i + (.19 if j == 0 else -.19)
            ax.barh(y, np.mean(v), .34, color=C[role], alpha=.45 if j == 0 else 1)
            ax.text(np.mean(v) + 1.5, y, f"{np.mean(v):.0f}%" + ([" same side", " through the door"][j] if i == 0 else ""), va="center", fontsize=11, color=C["ink"])
    ax.set(xlim=(0, 118), xticks=[0, 50, 100], yticks=[-i for i in range(5)])
    ax.set_yticklabels([b[2] for b in bars], color=C["ink"])
    ax.spines["left"].set_visible(False)
    ax.set_xlabel("success, %  (pale bar: same side, solid bar: through the door)")
    bare(ax, "x")
    return fig


@themed
def drift():
    d = json.loads((RES / "plan_open_3_0.json").read_text())["drift"]
    fig, ax = plt.subplots(figsize=(8, 3.6))
    fig.subplots_adjust(left=.08, right=.78, top=.80, bottom=.16)
    title(fig, "Imagination drifts, looking does not", "Average position error, in % of image width, over 500 random walks.")
    x = [r["k"] for r in d]
    for k, role, lab in [("imagined", "pred", "imagining blind"), ("looking", "enc", "looking each step")]:
        y = [100 * r[k] for r in d]
        ax.plot(x, y, color=C[role], lw=2.2)
        ax.text(15.3, y[-1], lab, color=C["ink"], va="center", fontsize=11.5)
    ax.set(xlabel="steps into the future", xlim=(0, 15), ylim=(0, None))
    ax.yaxis.set_major_formatter(lambda v, _: f"{v:.0f}%")
    bare(ax, "y")
    return fig


# ------------------------------------------------------------------ published numbers
@themed
def growth():
    c = collections.Counter()
    for r in csv.DictReader(open(ROOT / "assets/data/jepa_papers.csv")):
        c[f"20{r['arxiv_id'][:2]} Q{(int(r['arxiv_id'][2:4]) - 1) // 3 + 1}"] += 1
    q = [f"{y} Q{k}" for y in range(2023, 2027) for k in range(1, 5)]
    v = [c[k] for k in q]
    fig, ax = plt.subplots(figsize=(9, 3.4))
    fig.subplots_adjust(left=.03, right=.98, top=.78, bottom=.17)
    title(fig, "Three quarters of these JEPA papers appeared in 2026", "arXiv papers with JEPA in the title, by quarter.")
    ax.bar(range(16), v, .66, color=[C["pred"] if k.startswith("2026") else C["line"] for k in q])
    for i, n in enumerate(v):
        ax.text(i, n + 1, str(n), ha="center", fontsize=10.5, color=C["ink"])
    ax.set(xticks=range(16), yticks=[])
    ax.set_xticklabels([k[5:] + (f"\n{k[:4]}" if k.endswith("Q1") else "") for k in q])
    ax.spines["left"].set_visible(False)
    bare(ax)
    return fig


@themed
def devices():
    m = [("LeWorldModel", 39.5, 24.2, "enc"), ("LeJEPA ViT-S", 44.2, 24.3, "enc"), ("V-JEPA 2.1 ViT-B", 219.8, 118.8, "enc"),
         ("V-JEPA 2 ViT-L", 652.7, 349, "enc"), ("I-JEPA ViT-H", 1264.8, 675, "enc"), ("V-JEPA 2 ViT-g", 2070.8, 1108, "enc"),
         ("V-JEPA 2-AC (robot)", 2641.3, 1409.3, "enc"), ("for scale: an 8 B LLM", 16000, 8000, "llm")]
    fig, ax = plt.subplots(figsize=(10, 4.7))
    fig.subplots_adjust(left=.19, right=.97, top=.80, bottom=.20)
    title(fig, "Most JEPAs fit on a phone-class device", "Weight file size. Left end of each bar: 8-bit. Right end: 16-bit. Logarithmic scale.")
    for i, (n, f16, q8, role) in enumerate(m):
        ax.plot([q8, f16], [-i, -i], color=C[role], lw=9, solid_capstyle="round")
        lab = f"{q8:.0f}–{f16:.0f} MB" if f16 < 1000 else (f"{q8/1000:.1f}–{f16/1000:.1f} GB" if role == "enc" else "~8–16 GB")
        ax.text(f16 * 1.22, -i, lab, va="center", fontsize=11, color=C["ink"], zorder=5,
                bbox=dict(facecolor=C["bg"], edgecolor="none", pad=1.5))
    for x, l in [(4e3, "4 GB\nsmall phone,\nRaspberry Pi"), (24e3, "24 GB\ndesktop\nGPU")]:
        ax.axvline(x, color=C["sub"], lw=1, ls=(0, (4, 3)), zorder=0)
        ax.text(x * 1.06, .55 if x < 5e3 else .55, l, fontsize=10, color=C["sub"], va="top")
    ax.set(xscale="log", xlim=(15, 9e4), ylim=(-7.6, .8), yticks=[-i for i in range(8)], xticks=[1e2, 1e3, 1e4])
    ax.set_xticklabels(["100 MB", "1 GB", "10 GB"])
    ax.minorticks_off()
    ax.set_yticklabels([a[0] for a in m], color=C["ink"])
    ax.spines["left"].set_visible(False)
    bare(ax, "x")
    fig.text(.02, .035, "File sizes: jepa.cpp model cards. The LLM row is arithmetic (8 billion × 1 or 2 bytes). Running a model needs extra memory for activations.",
             fontsize=9.5, color=C["sub"])
    return fig


@themed
def latency():
    m = [("Cosmos video model, RTX 4090", 240, "4 min", "llm"), ("V-JEPA 2-AC, RTX 4090", 16, "16 s", "pred"),
         ("LeWorldModel with CEM search", 1.48, "1.48 s", "pred"), ("INTACT, no search", .0042, "about 3–6 ms", "tgt")]
    fig, ax = plt.subplots(figsize=(9, 3.1))
    fig.subplots_adjust(left=.33, right=.97, top=.74, bottom=.16)
    title(fig, "Time to choose one action fell from minutes to milliseconds", "Logarithmic scale. Different robots, tasks and hardware, so compare orders of magnitude only.")
    for i, (n, s, lab, role) in enumerate(m):
        ax.plot([1e-3, s], [-i, -i], color=C["line"], lw=1.5, zorder=1)
        ax.scatter(s, -i, s=120, color=C[role], zorder=3)
        ax.text(s * 1.6, -i, lab, va="center", fontsize=11.5, color=C["ink"], fontweight="bold")
    ax.set(xscale="log", xlim=(1e-3, 3e3), ylim=(-3.5, .5), yticks=[-i for i in range(4)], xticks=[1e-3, 1e-2, .1, 1, 10, 100])
    ax.set_xticklabels(["1 ms", "10 ms", "0.1 s", "1 s", "10 s", "100 s"])
    ax.minorticks_off()
    ax.set_yticklabels([a[0] for a in m], color=C["ink"])
    ax.spines["left"].set_visible(False)
    bare(ax, "x")
    return fig


@themed
def robot():
    tasks = ["Grasp\ncup", "Grasp\nbox", "Carry\ncup", "Carry\nbox", "Pick & place\ncup", "Pick & place\nbox"]
    octo, vj = [15, 0, 15, 70, 15, 10], [65, 25, 75, 75, 80, 65]
    fig, ax = plt.subplots(figsize=(9, 3.9))
    fig.subplots_adjust(left=.03, right=.98, top=.70, bottom=.16)
    title(fig, "V-JEPA 2-AC on real robot arms it had never seen", "Success rate, average of two labs, 10 trials per task in each. Both models trained on DROID data.")
    x = np.arange(6)
    for dx, v, role, lab in [(-.19, octo, "llm", "Octo (imitation, vision-language-action)"), (.19, vj, "pred", "V-JEPA 2-AC (JEPA world model + planning)")]:
        ax.bar(x + dx, v, .35, color=C[role], label=lab)
        for a, b in zip(x + dx, v):
            ax.text(a, b + 2, f"{b}%", ha="center", fontsize=11, color=C["ink"])
    ax.set(xticks=x, yticks=[], ylim=(0, 92))
    ax.set_xticklabels(tasks, color=C["ink"])
    ax.spines["left"].set_visible(False)
    bare(ax)
    fig.legend(*ax.get_legend_handles_labels(), loc="upper left", bbox_to_anchor=(.012, .85), ncol=2, frameon=False)
    return fig


@themed
def ssv2():
    m = [("DINOv2 (images)", 50.7, 86.1, "llm"), ("SigLIP 2 (images + text)", 49.9, 88.0, "llm"), ("InternVideo2 1B (video + text)", 69.7, 85.8, "tgt"),
         ("V-JEPA 2 ViT-L", 73.7, 83.5, "pred"), ("V-JEPA 2 ViT-g, 384 px", 77.3, 85.1, "pred")]
    fig, axs = plt.subplots(1, 2, figsize=(9.6, 3.3), sharey=True)
    fig.subplots_adjust(left=.27, right=.97, top=.70, bottom=.06, wspace=.1)
    title(fig, "Video JEPAs win on motion, image models hold a small edge on appearance", "Accuracy with a frozen encoder and the same attentive probe (V-JEPA 2 paper, table 4).")
    for ax, k, t in [(axs[0], 1, "Motion: Something-Something v2"), (axs[1], 2, "Appearance: ImageNet")]:
        for i, r in enumerate(m):
            ax.barh(-i, r[k], .6, color=C[r[3]])
            ax.text(r[k] + 1.5, -i, f"{r[k]:.1f}", va="center", fontsize=11, color=C["ink"])
        ax.set(xlim=(0, 104), xticks=[], yticks=[-i for i in range(5)])
        ax.set_yticklabels([r[0] for r in m], color=C["ink"])
        ax.set_title(t, fontsize=12, loc="left", color=C["ink"])
        ax.spines[["left", "bottom"]].set_visible(False)
        bare(ax)
    return fig


@themed
def bench():
    rows = json.loads((RES / "device_bench.json").read_text())
    fig, ax = plt.subplots(figsize=(9, 2.9))
    fig.subplots_adjust(left=.36, right=.93, top=.74, bottom=.06)
    title(fig, "One forward pass on a small 4-core cloud CPU, 32-bit, plain PyTorch", "Measured by lab/04_device_bench.py. An optimised runtime or 8-bit weights would be faster.")
    top = max(r["ms"] for r in rows)
    for i, r in enumerate(rows):
        ax.barh(-i, r["ms"], .58, color=C["enc"])
        ax.text(r["ms"] + top * .015, -i, f"{r['ms']:.0f} ms" if r["ms"] < 1000 else f"{r['ms']/1000:.1f} s", va="center", color=C["ink"])
    ax.set(xticks=[], yticks=[-i for i in range(len(rows))], xlim=(0, top * 1.12))
    ax.set_yticklabels([f"{r['used_by']}  ({r['tokens']:,} tokens)" for r in rows], color=C["ink"])
    ax.spines[["left", "bottom"]].set_visible(False)
    bare(ax)
    return fig


@themed
def sigreg_idea():
    rng = np.random.default_rng(3)
    good = rng.normal(size=(600, 2))
    bad = np.c_[rng.normal(size=600) * .25 + rng.choice([-1.2, 1.2], 600), rng.normal(size=600) * .22]
    fig, axs = plt.subplots(2, 4, figsize=(10, 4.9), gridspec_kw=dict(width_ratios=[1.15, 1, 1, 1]))
    fig.subplots_adjust(left=.10, right=.98, top=.78, bottom=.07, wspace=.14, hspace=.32)
    title(fig, "SIGReg: check the cloud by looking at its shadows",
          "Simulated points. Project the latents onto random directions. If every shadow is a bell curve, the cloud is a round Gaussian.")
    g = np.linspace(-3.5, 3.5, 200)
    for row, (pts, role, lab) in enumerate([(good, "good", "healthy"), (bad, "bad", "partly\ncollapsed")]):
        ax = axs[row, 0]
        ax.scatter(pts[:, 0], pts[:, 1], s=5, color=C[role], alpha=.6, lw=0)
        ax.set(xlim=(-3.6, 3.6), ylim=(-3.6, 3.6), aspect="equal", xticks=[], yticks=[])
        ax.set_ylabel(lab, rotation=0, ha="right", va="center", color=C["ink"], fontsize=12)
        for s in ax.spines.values():
            s.set_visible(True)
        for k, th in enumerate([8, 50, 95]):
            u = np.array([np.cos(np.radians(th)), np.sin(np.radians(th))])
            ax.annotate("", u * 3.2, -u * 3.2, arrowprops=dict(arrowstyle="->", color=C["ink"], lw=1, alpha=.8))
            b = axs[row, k + 1]
            b.hist(pts @ u, bins=34, range=(-3.5, 3.5), density=True, color=C[role], alpha=.6)
            b.plot(g, np.exp(-g**2 / 2) / np.sqrt(2 * np.pi), color=C["ink"], lw=1.5)
            b.set(xticks=[], yticks=[], xlim=(-3.5, 3.5))
            b.spines["left"].set_visible(False)
            if row == 0:
                b.set_title(f"shadow {k + 1}", fontsize=11, color=C["sub"])
    axs[0, 3].text(1.1, .36, "target", fontsize=10.5, color=C["ink"])
    return fig


ALL = [collapse, collapse_clouds, keeps, map_quality, energy, door, drift, growth, devices, latency, robot, ssv2, bench, sigreg_idea]
if __name__ == "__main__":
    import sys
    want = sys.argv[1:]
    for f in ALL:
        if not want or f.name in want:
            f()
