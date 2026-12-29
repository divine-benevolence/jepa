"""Puts the lab's real results into template.html -> index.html.   python explorer/build.py"""
import json
import pathlib

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
RES = HERE.parent / "lab/results"
data = {"model": json.loads((RES / "web_model.json").read_text()), "collapse": {}, "keeps": {}}

for m in ("none", "ema", "vicreg", "sigreg"):
    r = json.loads((RES / f"collapse_{m}.json").read_text())[0]
    log = {e["step"]: e for e in r["log"]}
    pos = np.array(r["pos"])[:200]
    centred = pos - pos.mean(0)
    out = dict(xy=[], loss=[], std=[], read=[])
    for f in r["frames"]:
        xy = np.array(f["xy"])[:200]
        u, _, vt = np.linalg.svd((xy - xy.mean(0)).T @ centred)      # turn the cloud so frames line up
        out["xy"].append(np.round(xy @ (u @ vt), 2).tolist())
        e = log[f["step"]]
        out["loss"].append(float(f"{e['pred_loss']:.3g}"))
        out["std"].append(round(e["std"], 4))
        out["read"].append(round(e["probe_noisy"], 3))
    data["collapse"][m] = out
    data["collapse"]["steps"] = [f["step"] for f in r["frames"]]
    data["collapse"]["px"] = np.round(pos[:, 0], 2).tolist()

for k in ("flicker", "frozen"):
    data["keeps"][k] = {}
    for o in ("autoencoder", "next_pixels", "ema", "sigreg"):
        rs = json.loads((RES / f"keeps_{k}_{o}.json").read_text())
        data["keeps"][k][o] = [round(max(0, float(np.mean([r[q] for r in rs]))), 3) for q in ("agent_knn", "distractor_knn")]
data["keepnote"] = json.loads((HERE / "keepnote.json").read_text())

html = (HERE / "template.html").read_text().replace("/*DATA*/null", json.dumps(data, separators=(",", ":")))
(HERE / "index.html").write_text(html)
print(f"index.html {len(html) // 1000} kB")
