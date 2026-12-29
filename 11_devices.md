---
title: "Devices"
dek: "Which JEPA fits on which machine, what makes it slow, and what training costs."
sum:
  - "The smallest useful world model is about 24 MB. The largest open encoder has 2 billion parameters."
  - "Memory is rarely the problem. The number of frames and the number of imagined plans are."
  - "For planning, prefer 16-bit numbers. Four-bit versions of the robot model drift too far."
  - "You can train a world model of LeWorldModel's size on one graphics card in a few hours."
near:
  - { u: "quantization/", t: "Quantization", w: "What 8, 4 and 2 bits do to numbers." }
  - { u: "export/", t: "Export", w: "Getting a model onto a phone." }
  - { u: "hardware/", t: "Hardware Engineering", w: "Why memory is the slow part." }
quiz:
  - { q: "Your camera clip becomes twice as long. What happens to the work of attention?", a: "Twice as many tokens, and about four times the attention work." }
  - { q: "Why is 4-bit riskier for planning than for recognising?", a: "A plan feeds each prediction back into the model. A small error is carried along and grows. Recognising takes a single pass." }
ten: |
  A big suitcase does not fit in a small car. But you can fold the clothes tighter, or leave the winter coat at home.

  It is the same with models. You can write their numbers shorter, or show them fewer pictures at once. Only do not fold so tightly that nobody can wear the shirt afterwards.
try: "Find out how much free space a phone has. How many models of 24 MB would fit? How many of 2 GB?"
src: [jepacpp, vjepa2, lewm, ebjepa, ijepa, twobit, jetson-acm, jetson-pr, intact]
---

**Short answer: JEPAs are small by LLM standards. The largest open encoder is about 2 B parameters, and useful world models start at 15 M. Memory is rarely the problem. The number of frames and the number of imagined plans are.**

<figure class="shot"><img src="assets/figures/devices.svg" alt="Model file sizes against typical device memory" width="720" height="338" loading="lazy"><figcaption>Model file sizes against typical device memory.</figcaption></figure>

## Measured numbers

Published by the [jepa.cpp](https://huggingface.co/jepacpp) project, a C/C++ runtime for JEPA models in the spirit of llama.cpp. All at 16-bit precision, encoder only.

| Model | Params | File, 16-bit | File, 8-bit | Peak RAM (CPU) | 32-thread workstation CPU | RTX 4500 Ada GPU |
|---|---|---|---|---|---|---|
| LeWorldModel (Push-T) | 18 M | 40 MB | 24 MB | 47 MiB | 10 ms / image | 0.9 ms |
| LeJEPA ViT-S/16 | 22 M | 44 MB | 24 MB | 52 MiB | 13 ms / image | 1.1 ms |
| V-JEPA 2.1 ViT-B, 384 px | 80 M* | 220 MB | 119 MB | 948 MiB | 60 ms / image, 853 ms / 16 frames | 4.4 ms / image |
| V-JEPA 2 ViT-L | 326 M | 653 MB | 349 MB | 1,034 MiB | 821 ms / 16 frames | 46.5 ms |
| I-JEPA ViT-H/14 | 631 M | 1.3 GB | 675 MB | 1,230 MiB | 147 ms / image | 15.5 ms |
| V-JEPA 2 ViT-g | 1.03 B | 2.1 GB | 1.1 GB | 2,546 MiB | 2.4 s / 16 frames, 16.3 s / 64 frames | 142.8 ms |
| V-JEPA 2-AC (encoder + predictor) | 1.32 B | 2.6 GB | 1.4 GB | 3,092 MiB | 2.2 s / 16 frames | see model card |

*CPU: AMD Threadripper PRO 7995WX. These are the project's own figures, not independently repeated here. \*80 M is Meta's figure; the converted file holds somewhat more.*

LeWorldModel is listed as "15 M" in its paper and "18 M" in the released checkpoint card. Both refer to the same design.

## Rough device guide

The memory column follows from the file sizes above. The last column is **this repository's judgement, not a benchmark**.

| Device class | Typical memory | Models that fit | Realistic use |
|---|---|---|---|
| Microcontroller | under 1 MB | None of the published models | Would need a custom tiny encoder |
| Raspberry Pi, phone, smart camera | 2–12 GB shared | LeWM, ViT-S, ViT-B | A few frames per second for understanding. Slow planning |
| Jetson Orin class | 8–64 GB | Up to ViT-L in real time with work, ViT-g slowly | Robots, inspection, vehicles |
| Laptop | 8–32 GB | Everything up to ViT-g | Development, offline video analysis |
| Single desktop GPU, 24 GB | 24 GB | Everything, including V-JEPA 2-AC planning | Also enough to **train** LeWM-size models |
| Multi-GPU server | 80 GB+ per GPU | Pretraining ViT-H and larger | Only if you must pretrain your own large encoder |

Two published data points for embedded hardware:

- A [paper on V-JEPA with mixed precision](https://dl.acm.org/doi/10.1145/3803291.3803358) reports up to 4× better throughput and latency on a Jetson AGX Orin.
- An [unreviewed developer report](https://github.com/prithviramg-nd/vjepa2/pull/1) on a Jetson Orin NX brought a small V-JEPA 2.1 backbone from 252 ms to 50 ms by using a fused attention kernel. A tuned smaller-input version averaged 38.7 ms.

No published phone benchmark turned up in this research. Measure on your own device:

```bash
python lab/04_device_bench.py                        # CPU
python lab/04_device_bench.py --device cuda --half --all
```

<figure class="shot"><img src="assets/figures/bench.svg" alt="Latency measured on a 4-core cloud CPU" width="648" height="209" loading="lazy"><figcaption>Latency measured on a 4-core cloud CPU.</figcaption></figure>

<div class="lab" data-lab="fit"></div>

## What drives the cost

**1. Frames and resolution.** Doubling the clip length doubles the tokens and quadruples the attention work. In the table, going from 16 to 64 frames (4×) made V-JEPA 2 ViT-g about 7× slower.

**2. Planning.** One decision needs `samples × rounds × horizon` predictor steps. V-JEPA 2-AC takes **16 seconds per action** on an RTX 4090 (800 samples, 10 rounds). The video-generating Cosmos baseline took 4 minutes, with ten times fewer samples. LeWorldModel plans in under one second because its state is a single vector.

<figure class="shot"><img src="assets/figures/latency.svg" alt="Time to choose one action" width="648" height="223" loading="lazy"><figcaption>Time to choose one action.</figcaption></figure>

**3. Precision.** Quantisation behaves differently from LLMs, because errors are fed back at every imagined step:

- **8-bit held up in the published tests** when features are averaged per clip: V-JEPA 2 ViT-L kept its accuracy on a 10-class video test, and V-JEPA 2-AC still picked the same action.
- **Single tokens are more fragile.** The V-JEPA 2 ViT-L card advises 32-bit if you use individual patch tokens, because a few of them degrade badly even at 16-bit.
- **For planning, prefer 16-bit.** That is the advice on the V-JEPA 2-AC card, which also says its 4-bit rollouts "drift too far to plan with". On a GPU, one 4-bit version chose a different action.
- **2-bit is possible with special codes.** One [study](https://huggingface.co/papers/2612.29741) kept 84.5% success against 85.8% at full precision, on a laptop.

## What you need for training

| Goal | Hardware | Time |
|---|---|---|
| Run this repository's lab | 4 CPU cores | About an hour for everything |
| [EB-JEPA](https://huggingface.co/papers/2602.03604) tutorials | One GPU | Up to a few hours each |
| LeWorldModel on your own recordings | One GPU (the authors used an L40S) | A few hours |
| Probe on a frozen V-JEPA 2 | One GPU | Hours to a day, depending on data |
| Action predictor on a frozen encoder | One to several GPUs | Days |
| I-JEPA ViT-H on ImageNet | 16 × A100 | Under 72 hours |
| V-JEPA 2 ViT-g from scratch | A cluster | Several GPU-**years** |

The last figure is derived from the paper: about 60 GPU-years for naive full-resolution training, reduced 8.4× by growing the resolution gradually, which leaves about 7.
