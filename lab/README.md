# The lab

Small, honest experiments that show the main ideas of JEPA on a CPU. In experiments 1 to 6 the world is a 32 × 32 picture of a dot, and actions move the dot. Experiment 7 uses Meta's real model.

![A mini JEPA planning](../assets/plates/planning.gif)

| Script | Question | Time on 4 CPU cores |
|---|---|---|
| [`tinyjepa.py`](tinyjepa.py) | The library: world, encoder, predictor, SIGReg, VICReg, EMA, probes. **Read this first** | – |
| [`01_collapse.py`](01_collapse.py) | What is collapse, and what stops it? | ~6 min |
| [`02_what_it_keeps.py`](02_what_it_keeps.py) | Which details does each objective remember? | ~10 min |
| [`03_plan.py`](03_plan.py) | Can it plan? Is a readable latent a good map? | ~3 min for one run, ~45 min for all 15 |
| [`04_device_bench.py`](04_device_bench.py) | How fast are the published encoder sizes on my device? | ~1 min |
| [`06_two_futures.py`](06_two_futures.py) | What does it expect when the future is a coin flip? | ~6 min |
| [`07_look_inside_vjepa2.py`](07_look_inside_vjepa2.py) | What does the real V-JEPA 2 make of my video? | ~5–10 min, 6 GB RAM, 1.3 GB download |
| [`05_export_web.py`](05_export_web.py) | Exports the model used by the [explorer](../explorer/index.html) | ~2 min |

Raw outputs are in [`results/`](results). To redraw everything:

```bash
python assets/make_charts.py                       # data charts
python assets/animate.py                           # animations and the 3-D landscape
python assets/make_plates.py && node assets/render_plates.js && python assets/make_plates.py webp
python explorer/build.py                           # interactive page
```

## Try these

1. In `tinyjepa.py`, change the SIGReg weight `0.05` to `0`, then to `5`. What breaks in each case?
2. In `01_collapse.py`, set the EMA factor `0.99` to `0`. Is stop-gradient alone enough here?
3. In `02_what_it_keeps.py`, raise `DIM` from 4 to 16. Does the forgotten dot come back?
4. In `03_plan.py`, change the planning horizon. Where does looking further ahead stop helping?

## Limits

This is a toy. The world has two degrees of freedom, a small CNN replaces the vision transformer, and there are three seeds per setting (one in experiment 6). It shows *mechanisms*. It does not show which recipe is best at real scale. The loss weights were not tuned for a fair contest between recipes.
