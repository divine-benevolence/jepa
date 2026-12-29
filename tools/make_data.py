#!/usr/bin/env python3
"""Turns the raw lab results into what the pages need: assets/js/data.js and assets/world.json. Needs numpy."""
import base64, json, pathlib
import numpy as np
R = pathlib.Path(__file__).resolve().parent.parent; L = R / "lab/results"; rd = lambda n: json.loads((L / n).read_text())
D = {"collapse": {}, "keeps": {}}
for m in ("none", "ema", "vicreg", "sigreg"):
    r = rd(f"collapse_{m}.json")[0]; log = {e["step"]: e for e in r["log"]}; pos = np.array(r["pos"])[:130]; c = pos - pos.mean(0); o = dict(xy=[], loss=[], std=[], read=[])
    for f in r["frames"]:
        xy = np.array(f["xy"])[:130]; u, _, vt = np.linalg.svd((xy - xy.mean(0)).T @ c); e = log[f["step"]]      # turn the clouds so that the steps line up
        o["xy"].append(np.round(xy @ (u @ vt), 2).tolist()); o["loss"].append(float(f"{e['pred_loss']:.3g}")); o["std"].append(round(e["std"], 3)); o["read"].append(round(max(0, e["probe_noisy"]), 2))
    D["collapse"][m] = o; D["collapse"]["steps"] = [f["step"] for f in r["frames"]]; D["collapse"]["px"] = np.round(pos[:, 0], 2).tolist()
for k in ("flicker", "frozen"):
    D["keeps"][k] = {o: [round(max(0, float(np.mean([r[q] for r in rd(f"keeps_{k}_{o}.json")]))), 2) for q in ("agent_knn", "distractor_knn")] for o in ("autoencoder", "next_pixels", "ema", "sigreg")}
(R / "assets/js/data.js").write_text("/* Recorded by the lab, written by tools/make_data.py. */\nV.D = " + json.dumps(D, separators=(",", ":")) + ";\n")
w = rd("web_model.json"); f16 = lambda t: {"shape": t["shape"], "b": base64.b64encode(np.frombuffer(base64.b64decode(t["b64"]), "<f4").astype("<f2").tobytes()).decode()}
(R / "assets/world.json").write_text(json.dumps({"enc": [f16(t) for t in w["enc"]], "pred": [f16(t) for t in w["pred"]], "ref": w["ref"]}, separators=(",", ":")))
print((R / "assets/js/data.js").stat().st_size // 1000, "kB data,", (R / "assets/world.json").stat().st_size // 1000, "kB model")
