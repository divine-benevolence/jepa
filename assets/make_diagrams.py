"""Regenerates every hand-drawn diagram:  python assets/make_diagrams.py"""
from svgkit import Fig


def jepa_vs_llm():
    f = Fig(960, 560, "What an LLM predicts versus what a JEPA predicts")
    # LLM lane
    f.text(28, 38, "LLM: guess the next piece of the data itself", 19, weight=700)
    for i, t in enumerate(["The", "ball", "rolls", "off", "the"]):
        f.box(28 + i * 58, 74, 52, 38, t, role="llm", size=14)
    f.text(28, 136, "input: discrete tokens", 13, "sub")
    f.arrow([(320, 93), (356, 93)])
    f.box(360, 60, 170, 66, "Transformer", "causal self-attention", role="llm")
    f.arrow([(532, 93), (568, 93)])
    for i, (w, p) in enumerate([("table", .62), ("edge", .21), ("shelf", .09), ("cliff", .05)]):
        y = 56 + i * 21
        f.rect(574, y, round(150 * p) + 4, 15, "llm", r=3)
        f.text(round(574 + 150 * p) + 12, y + 12, f"{w}  {p:.2f}", 13)
    f.text(574, 153, "a probability for every word in the vocabulary", 13, "sub")
    f.arrow([(730, 93), (762, 93)])
    f.box(766, 64, 170, 58, "Loss: was it exactly", "the word “table”?", role="llm", size=14)
    f.arrow([(28, 186), (932, 186)], "line", 1.2, head=False)
    # JEPA lane
    f.text(28, 226, "JEPA: guess the meaning of what comes next, never the data itself", 19, weight=700)

    def scene(x, y, bx, by, lab):
        f.rect(x, y, 124, 88, "soft", "line", 6, 1.2)
        f.rect(x + 8, y + 52, 74, 6, "sub", r=1)
        f.rect(x + 20, y + 58, 5, 24, "sub", r=0)
        f.rect(x + 66, y + 58, 5, 24, "sub", r=0)
        f.circle(x + bx, y + by, 8, "pred")
        f.text(x + 62, y + 106, lab, 13, "sub", anchor="middle")
    scene(28, 256, 60, 44, "frame now")
    scene(28, 406, 98, 72, "frame later")
    f.arrow([(154, 300), (196, 300)])
    f.box(200, 270, 128, 60, "Encoder", "keeps what matters", role="enc")
    f.arrow([(330, 300), (366, 300)])
    f.vec(372, 267, 6)
    f.text(378, 350, "state", 13, "sub", anchor="middle")
    f.arrow([(388, 300), (430, 300)])
    f.box(434, 262, 150, 76, "Predictor", "imagines the\nnext state", role="pred")
    f.arrow([(509, 384), (509, 342)], "pred")
    f.text(509, 402, "action or question", 13, "sub", anchor="middle")
    f.text(509, 419, "“push right”, “block at (3,5)”", 12, "sub", anchor="middle")
    f.arrow([(586, 300), (626, 300)])
    f.vec(632, 267, 6, "pred", vals=[.9, .4, .65, .25, .8, .5])
    f.text(638, 256, "predicted state", 13, "sub", anchor="middle")
    f.arrow([(154, 450), (196, 450)])
    f.box(200, 420, 128, 60, "Encoder", "same job, the target", role="tgt")
    f.arrow([(330, 450), (626, 450)])
    f.vec(632, 417, 6, "tgt")
    f.text(638, 500, "actual state", 13, "sub", anchor="middle")
    f.arrow([(648, 300), (740, 352)])
    f.arrow([(648, 450), (740, 398)])
    f.box(744, 340, 190, 70, "Loss: how far apart", "are the two states?", role="soft" if 0 else "enc", size=15)
    f.text(744, 438, "No pixels are ever drawn.\nBlades of grass, camera noise\nand lighting can be ignored.", 13, "sub")
    f.text(28, 542, "The word probabilities are illustrative.", 12, "sub")
    f.save("jepa-vs-llm")


def three_families():
    f = Fig(960, 400, "Three ways to learn without labels, and where each computes its loss")
    cols = [(24, "1  Match two views", "Joint embedding: SimCLR, DINO, CLIP"),
            (340, "2  Rebuild the data", "Generative: MAE, video diffusion, LLMs"),
            (656, "3  Predict the state", "JEPA: I-JEPA, V-JEPA, LeWorldModel")]
    for x, t, s in cols:
        f.rect(x, 16, 280, 368, "none", "line", 10, 1.2)
        f.text(x + 18, 46, t, 18, weight=700)
        f.text(x + 18, 67, s, 12.5, "sub")
    x = 24
    f.box(x + 90, 92, 100, 34, "distance", role="soft" if 0 else "enc", size=13)
    for dx, l, e in [(28, "view x", "Encoder"), (152, "view y", "Encoder")]:
        f.box(x + dx, 186, 100, 42, e, role="enc" if dx < 100 else "tgt", size=14)
        f.plain(x + dx, 268, 100, 32, l, size=13)
        f.arrow([(x + dx + 50, 266), (x + dx + 50, 231)])
        f.arrow([(x + dx + 50, 184), (x + (118 if dx < 100 else 162), 130)])
    f.text(x + 18, 330, "Learns what stays the same.\nNeeds hand-made augmentations,\nand discards what they change.", 13, "sub")
    x = 340
    f.box(x + 128, 92, 124, 34, "pixel / token loss", role="llm", size=13)
    f.box(x + 28, 142, 90, 34, "Decoder", role="llm", size=14)
    f.box(x + 28, 200, 90, 34, "Encoder", role="enc", size=14)
    f.plain(x + 28, 268, 90, 32, "x (partial)", size=13)
    f.plain(x + 152, 268, 90, 32, "y (full)", size=13)
    f.arrow([(x + 73, 266), (x + 73, 237)])
    f.arrow([(x + 73, 198), (x + 73, 179)])
    f.arrow([(x + 73, 140), (x + 73, 109), (x + 124, 109)])
    f.arrow([(x + 197, 266), (x + 197, 130)])
    f.text(x + 18, 330, "Learns to reproduce everything,\nincluding noise that nobody\ncould predict. Cannot collapse.", 13, "sub")
    x = 656
    f.box(x + 128, 92, 124, 34, "distance", role="enc", size=13)
    f.box(x + 28, 142, 90, 34, "Predictor", role="pred", size=14)
    f.box(x + 28, 200, 90, 34, "Encoder", role="enc", size=14)
    f.box(x + 152, 200, 90, 34, "Encoder", role="tgt", size=14)
    f.plain(x + 28, 268, 90, 32, "x (partial)", size=13)
    f.plain(x + 152, 268, 90, 32, "y (full)", size=13)
    f.text(x + 6, 164, "z", 15, "pred", 700)
    f.arrow([(x + 15, 159), (x + 26, 159)], "pred", 1.4)
    f.arrow([(x + 73, 266), (x + 73, 237)])
    f.arrow([(x + 197, 266), (x + 197, 237)])
    f.arrow([(x + 73, 198), (x + 73, 179)])
    f.arrow([(x + 73, 140), (x + 73, 109), (x + 124, 109)])
    f.arrow([(x + 197, 198), (x + 197, 130)])
    f.text(x + 18, 330, "Learns what is predictable, given z\n(an action or a location). Can cheat\nby collapsing, so it needs a guard.", 13, "sub")
    f.save("three-families")


def anatomy():
    f = Fig(960, 520, "V-JEPA 2 ViT-g with tensor shapes at every step")
    f.text(24, 36, "Follow one 16-frame clip through V-JEPA 2 (ViT-g, 256 px)", 19, weight=700)
    y = 74
    f.plain(24, y, 128, 74, "Video clip", "16 × 256 × 256 × 3\n3.1 M numbers")
    f.arrow([(154, y + 37), (180, y + 37)])
    f.box(184, y, 150, 74, "Patchify", "3-D conv, 2×16×16\n→ 8×16×16 = 2,048 tokens", role="enc", subsize=11.5)
    f.arrow([(259, y + 76), (259, 206)])
    f.text(248, 178, "drop the tokens\nto be guessed", 12.5, "sub", anchor="end")
    f.box(184, 210, 150, 92, "Context encoder", "40 transformer blocks\nwidth 1408, 22 heads\n1.0 B parameters", role="enc")
    f.arrow([(336, 256), (384, 256)])
    f.text(360, 246, "visible", 11.5, "sub", anchor="middle")
    f.box(388, 210, 164, 92, "Predictor", "12 blocks, width 384\n22 M parameters", role="pred")
    f.plain(388, 336, 164, 52, "Mask tokens", "“what is at position (t,h,w)?”", 13, 11.5)
    f.arrow([(470, 334), (470, 306)], "pred")
    f.arrow([(554, 256), (612, 256)])
    f.plain(616, 224, 150, 64, "Predicted latents", "hidden tokens × 1408", 13)
    f.arrow([(336, 111), (610, 111)])
    f.text(474, 101, "all 2,048 tokens", 12, "sub", anchor="middle")
    f.box(614, 66, 154, 90, "Target encoder", "same shape, no gradient\nweights = slow average\n(EMA 0.99925)", role="tgt")
    f.arrow([(770, 111), (852, 111), (852, 214)])
    f.arrow([(768, 256), (792, 256)])
    f.box(796, 218, 140, 76, "L1 distance", "on hidden tokens only", role="enc")
    f.arrow([(300, 208), (300, 182), (690, 182), (690, 160)], "tgt", 1.6, "5 4")
    f.text(495, 174, "weights copied slowly (EMA)", 12.5, "tgt", anchor="middle")
    f.arrow([(866, 296), (866, 424), (470, 424), (470, 392)], "bad", 1.4, "5 4", head=False)
    f.arrow([(470, 424), (240, 424), (240, 306)], "bad", 1.4, "5 4")
    f.text(620, 442, "gradients reach the predictor and the context encoder, never the target", 12.5, "bad", anchor="middle")
    f.rect(24, 462, 912, 42, "soft", r=8)
    f.text(40, 488, "After training you keep one encoder. For planning you also keep an action-conditioned predictor. The target branch is discarded.", 13.5)
    f.save("anatomy")


def collapse_guards():
    f = Fig(960, 420, "Four families of protection against collapse")
    f.text(24, 36, "Collapse: “map everything to the same point” makes the prediction loss zero", 19, weight=700)
    f.text(24, 60, "Every JEPA recipe is mostly a choice of how to forbid that cheat.", 14, "sub")
    cards = [("Slow teacher", "EMA + stop-gradient", "I-JEPA, V-JEPA 1, 2, 2.1", "tgt",
              "The target comes from a lagging\ncopy that gets no gradient.",
              "Proven at 2 B parameters", "No explicit objective, and the\nloss does not show quality"),
             ("Statistics penalty", "VICReg family", "PLDM, EB-JEPA examples", "enc",
              "Penalise low variance and\ncorrelated dimensions.",
              "Simple, readable terms", "Up to 6 loss weights to tune\nin PLDM"),
             ("Shape target", "SIGReg", "LeJEPA, LeWM, H-JEPA", "pred",
              "Force the batch of latents to\nlook like a round Gaussian.",
              "One weight, no teacher", "A Gaussian may be the wrong\nshape for some worlds"),
             ("Outside anchor", "Frozen or contrastive", "DINO-WM, V-JEPA 2-AC", "llm",
              "Freeze a pretrained encoder, or\nuse negatives / action labels.",
              "Very stable", "Limited by what the frozen\nencoder already knows")]
    for i, (t, m, who, role, how, pro, con) in enumerate(cards):
        x = 24 + i * 231
        f.rect(x, 82, 219, 320, "none", "line", 10, 1.2)
        f.rect(x, 82, 219, 58, f"{role}_bg", role, 10, 1.5)
        f.text(x + 14, 107, t, 16, weight=700)
        f.text(x + 14, 127, m, 12.5, "sub")
        f.text(x + 14, 166, how, 12.5)
        f.text(x + 14, 216, "Used by", 12, "sub")
        f.text(x + 14, 234, who, 12, weight=600)
        f.text(x + 14, 270, "+", 16, "good", 700)
        f.text(x + 30, 269, pro, 12.5)
        f.text(x + 14, 308, "–", 16, "bad", 700)
        f.text(x + 30, 307, con, 12.5)
    icons = [0, 1, 2, 3]
    import random
    rnd = random.Random(4)
    for i in icons:
        cx, cy = 24 + i * 231 + 110, 372
        role = cards[i][3]
        if i == 0:
            f.curve(f"M{cx-50},{cy+8} C{cx-20},{cy-24} {cx+10},{cy+20} {cx+48},{cy-8}", "enc", 2, head=False)
            f.curve(f"M{cx-50},{cy+14} C{cx-14},{cy-6} {cx+14},{cy+14} {cx+48},{cy+6}", "tgt", 2, "4 3", head=False)
        elif i == 1:
            for k, h in enumerate([18, 16, 19, 17, 18, 16]):
                f.rect(cx - 42 + k * 15, cy + 14 - h, 10, h, role, r=2)
        elif i == 2:
            for _ in range(46):
                f.circle(round(cx + rnd.gauss(0, 13), 1), round(cy + 2 + rnd.gauss(0, 8), 1), 1.7, role, op=.8)
        else:
            f.rect(cx - 14, cy - 4, 28, 20, role, r=4)
            f.curve(f"M{cx-8},{cy-4} v-6 a8,8 0 0 1 16,0 v6", role, 3, head=False)
    f.save("collapse-guards")


def planning():
    f = Fig(960, 430, "How a JEPA acts: plan by imagining")
    f.text(24, 36, "Using a JEPA world model: imagine many futures, act on the best one", 19, weight=700)
    f.plain(24, 74, 120, 58, "Camera now", size=14)
    f.plain(24, 296, 120, 58, "Goal picture", "“cup in the box”", 14)
    f.arrow([(146, 103), (178, 103)])
    f.arrow([(146, 325), (178, 325)])
    f.box(182, 76, 100, 54, "Encoder", role="enc")
    f.box(182, 298, 100, 54, "Encoder", role="enc")
    f.arrow([(284, 103), (314, 103)])
    f.vec(320, 70, 6)
    f.arrow([(284, 325), (744, 325)])
    f.vec(750, 292, 6, "tgt")
    f.text(756, 376, "goal state", 13, "sub", anchor="middle")
    f.rect(356, 66, 344, 216, "none", "pred", 10, 1.5, "5 4")
    f.text(372, 90, "Predictor, run in imagination", 14, weight=700)
    ends = [(150, .35), (186, 1), (222, .35), (258, .35)]
    names = ["plan A", "plan B", "plan C", "plan …"]
    for (y, op), n in zip(ends, names):
        yy = y - 20
        f.text(372, yy + 5, n, 13, "ink" if op == 1 else "sub", 700 if op == 1 else 400)
        for k in range(4):
            f.circle(446 + k * 62, yy, 9, "pred", op=op)
            if k < 3:
                f.arrow([(457 + k * 62, yy), (494 + k * 62, yy)], "pred" if op == 1 else "line", 1.6)
    f.arrow([(334, 103), (354, 103)])
    f.arrow([(702, 166), (740, 166)])
    f.box(744, 128, 192, 76, "Energy", "distance from imagined\nending to goal state", role="tgt")
    f.arrow([(764, 290), (820, 208)], "tgt")
    f.arrow([(900, 206), (900, 396), (10, 396), (10, 103), (22, 103)], "good", 2)
    f.text(500, 414, "do only the first action of the best plan, look again, replan", 13.5, "good", 600, "middle")
    f.text(330, 160, "state", 12, "sub", anchor="middle")
    f.save("planning-loop")


def block():
    f = Fig(960, 400, "Operators inside a JEPA transformer block compared with an LLM block")
    f.text(24, 36, "Inside one block: almost the same operators as an LLM, wired differently", 19, weight=700)
    cols = [(24, "LLM block", "llm", [("RMSNorm", ""), ("Causal self-attention", "each token sees only the past"), ("RMSNorm", ""),
                                      ("Gated MLP (SwiGLU)", "4× width or similar")], "KV-cache grows\nwith every token"),
            (340, "JEPA encoder block", "enc", [("LayerNorm", ""), ("Full self-attention", "every patch sees every patch"), ("LayerNorm", ""),
                                                ("MLP with GELU", "e.g. 1408 → 6144 → 1408")], "One pass,\nno cache, no loop"),
            (656, "World-model predictor block", "pred", [("AdaLN", "scale and shift set by the action"), ("Time-causal attention", "sees all patches of past frames"),
                                                          ("AdaLN", "starts at zero for stable training"), ("MLP with GELU", "")], "Loops once per\nimagined step")]
    for x, t, role, ops, note in cols:
        f.text(x + 4, 72, t, 16, weight=700)
        for i, (a, b) in enumerate(ops):
            y = 88 + i * 58
            f.box(x, y, 210, 46, a, b or None, role=role, size=14, subsize=11)
            if i < 3:
                f.arrow([(x + 105, y + 47), (x + 105, y + 57)], "sub", 1.4)
        for a, b in [(82, 192), (198, 308)]:
            f.curve(f"M{x+212},{a+8} h16 v{b-a-8} h-14", "sub", 1.4)
            f.text(x + 236, (a + b) / 2 + 10, "+", 16, "sub", 700)
        f.text(x + 4, 344, note, 13, "sub")
    f.text(24, 388, "LLM column shows a typical modern design (Llama-style). Norm and MLP choices vary between models in all three columns.", 12, "sub")
    f.save("operators")


def timeline():
    f = Fig(960, 640, "Timeline of the JEPA family from 2022 to December 2026")
    f.text(24, 36, "The family in one picture", 19, weight=700)
    f.text(24, 58, "Dates are first arXiv posting. Colour shows what the model is for.", 13, "sub")
    lanes = [("Vision", "enc"), ("World models\nand robots", "pred"), ("Language", "llm"), ("Theory and\nanti-collapse", "tgt")]
    x0, x1 = 128, 940
    marks = [("2022", 0), ("2023", 1), ("2024", 2), ("2025", 3), ("2026", 4), ("", 5)]
    # stretch: 2022-2024 compressed, 2026 wide
    pos = [0, .09, .22, .34, .50, 1.0]
    def X(t):
        i = min(int(t), 4)
        return x0 + (x1 - x0) * (pos[i] + (pos[i + 1] - pos[i]) * (t - i))
    top, H = 84, 128
    for i, (n, r) in enumerate(lanes):
        y = top + i * H
        f.rect(x0 - 8, y, x1 - x0 + 16, H - 8, "soft", r=6)
        f.text(24, y + 54, n, 14, weight=700)
        f.rect(18, y + 40, 3, 34, r, r=1)
    for lab, t in marks[:5]:
        f.arrow([(X(t), top), (X(t), top + 4 * H - 8)], "line", 1, "3 4", head=False)
        f.text(X(t) + 4, top + 4 * H + 14, lab, 13, "sub", 600)
    items = [  # lane, time, label, row, bold
        (3, .45, "JEPA vision paper", 0, 1), (0, 1.05, "I-JEPA", 0, 1), (0, 2.1, "V-JEPA", 1, 0), (0, 3.45, "V-JEPA 2", 0, 1),
        (0, 4.2, "V-JEPA 2.1", 1, 1), (0, 4.65, "LeVJEPA", 2, 0), (0, 3.94, "VL-JEPA", 2, 1),
        (0, 4.92, "scaling laws", 0, 0),
        (1, 2.85, "DINO-WM", 0, 0), (1, 3.13, "PLDM", 1, 0), (1, 3.45, "V-JEPA 2-AC", 2, 1), (1, 4.2, "LeWorldModel", 0, 1),
        (1, 4.57, "INTACT", 1, 0), (1, 4.76, "H-JEPA", 2, 1), (1, 4.77, "RoboJEPA", 0, 0),
        (2, 3.69, "LLM-JEPA", 0, 0), (2, 4.15, "Semantic Tube Prediction", 1, 0), (2, 4.56, "“JEPA paradox”", 2, 0),
        (2, 4.915, "Platonic\nReasoning", 0, 0),
        (3, 1.35, "", 0, 0), (3, 2.5, "implicit bias", 1, 0), (3, 3.86, "LeJEPA / SIGReg", 0, 1), (3, 4.4, "identifiability proof", 1, 0),
        (3, 4.87, "SADL", 2, 0), (3, 4.955, "", 0, 0),
    ]
    items = [i for i in items if i[2]]
    for lane, t, lab, row, b in items:
        y = top + lane * H + 22 + row * 36
        role = lanes[lane][1]
        x = X(t)
        f.circle(x, y, 6 if b else 4.5, role)
        end = x > 830
        f.text(x - 10 if end else x + 11, y + 4.5, lab, 13, "ink", 700 if b else 400, "end" if end else "start", 1.1)
    sx = X(4.95)
    f.arrow([(sx, 78), (sx, top + 4 * H - 8)], "bad", 1.6, "5 3", head=False)
    f.text(936, 72, "13 Dec 2026: “I’ve completely solved JEPA”", 13, "bad", 600, "end")
    f.text(24, top + 4 * H + 14, "", 12)
    f.save("timeline")


def solved_map():
    f = Fig(960, 476, "What solved could mean: seven problems and their status")
    f.text(24, 36, "“Solved JEPA” is at least seven different claims", 19, weight=700)
    f.text(24, 59, "Status is this repository's reading of the published papers, as of 29 December 2026.", 13, "sub")
    rows = [("Collapse to a point", "good", "Largely handled", "EMA works in practice and SIGReg gives an explicit guard.\nSADL reports 0 of 10 seeds collapsing, down from half."),
            ("Knowing the latent is right", "warn", "Partly", "Proven when the world's hidden variables are Gaussian.\nCounterexamples have been built outside that case."),
            ("Scaling predictably", "warn", "Partly", "First scaling laws exist: LeVJEPA up to 1 B parameters,\nRoboJEPA across 12 robot bodies."),
            ("Long-horizon planning", "warn", "Partly", "H-JEPA lifts Visual AntMaze from 18% to 73% in simulation.\nReal-robot evidence is thinner."),
            ("Uncertain futures", "bad", "Open", "Most models output one future, not a distribution over many."),
            ("Language and abstract reasoning", "bad", "Open", "Some fine-tuning gains, but a controlled audit found none\nthat survived correction, and theory explains why text is hard."),
            ("A general agent you can buy", "bad", "Open", "No JEPA product does what a general chat assistant does.")]
    for i, (a, st, lab, why) in enumerate(rows):
        y = 78 + i * 55
        f.rect(24, y, 912, 48, "soft", r=8)
        f.text(40, y + 28, a, 14.5, weight=600)
        f.rect(290, y + 11, 128, 24, f"{st}_bg", st, 12, 1.2)
        icon = {"good": "✓", "warn": "~", "bad": "○"}[st]
        f.text(354, y + 28, f"{icon} {lab}", 13, st, 600, "middle")
        f.text(438, y + (19.5 if "\n" in why else 28), why, 13, "ink", lh=1.3)
    f.save("solved-map")


def hierarchy():
    f = Fig(960, 350, "H-JEPA: planning at several timescales")
    f.text(24, 36, "H-JEPA: plan the trip first, then the next step", 19, weight=700)
    lv = [("Level 3", "most abstract: where am I in the maze?", [0, 4, 8], "tgt"), ("Level 2", "coarser steps", [0, 2, 4, 6, 8], "enc"),
          ("Level 1", "raw actions and leg pose", list(range(9)), "pred")]
    x = lambda k: 330 + k * 72
    for i, (n, d, ks, r) in enumerate(lv):
        y = 92 + i * 90
        f.text(24, y, n, 16, weight=700)
        f.text(24, y + 20, d, 13, "sub")
        for a, b in zip(ks, ks[1:]):
            f.arrow([(x(a) + 11, y), (x(b) - 12, y)], r, 2)
        for k in ks:
            f.circle(x(k), y, 9, r)
        if i < 2:
            k = ks[1]
            f.arrow([(x(k), y + 12), (x(k), y + 76)], "sub", 1.8, "4 3")
            f.text(x(k) + 10, y + 48, "becomes the subgoal for the level below", 13, "sub")
    f.text(x(8), 72, "goal", 13, "sub", anchor="middle")
    f.text(24, 330, "Each level has its own latent space and drops detail that cannot be predicted that far ahead. Drawn for a stride of 2 per level.", 13, "sub")
    f.save("hierarchy")


if __name__ == "__main__":
    for fn in (jepa_vs_llm, three_families, anatomy, collapse_guards, planning, block, timeline, solved_map, hierarchy):
        fn()
    print("diagrams written")
