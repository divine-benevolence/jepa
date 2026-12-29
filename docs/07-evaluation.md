# 7. How JEPA models are evaluated

> **Level: Intermediate** · about 8 min · You need: Chapter 5

An LLM can be asked questions. A JEPA cannot. So every evaluation answers one of three questions: **What does the latent contain? Does it predict well? Can you act with it?**

## Level 1: What does the latent contain?

Freeze the encoder. Train something small on top. See how well it does.

| Method | What it adds | Tells you |
|---|---|---|
| **k-NN** | Nothing at all | Are similar things already close together? |
| **Linear probe** | One matrix | Is the information there *and* easy to read? |
| **Attentive probe** | A small attention network (4 layers in V-JEPA 2) | Is the information there at all? |
| **Low-shot probe** | A probe with 1% of the labels | How much labelling does it save? |
| **Full fine-tuning** | Updates everything | Is it a good starting point? Tells you least about the latent |

Common benchmarks:

| Benchmark | Tests | Reference result |
|---|---|---|
| ImageNet-1k | Object recognition | V-JEPA 2 ViT-g384: 85.1% (attentive) |
| Something-Something v2 | Motion ("pushing left" against "pushing right") | V-JEPA 2: 77.3%, V-JEPA 2.1: 77.7% |
| Kinetics-400 | Everyday actions, mostly appearance | V-JEPA 2: 87.3% |
| EPIC-KITCHENS-100 | What will happen one second from now? | V-JEPA 2: 39.7 recall@5, V-JEPA 2.1: 40.8 |
| NYUv2 depth, ADE20K segmentation | Fine spatial detail | V-JEPA 2.1: 0.307 RMSE on NYUv2 |

**Compare probes only with the same probe.** A linear 79% and an attentive 85% are different exams.

![Motion versus appearance](../assets/figures/ssv2.svg)

This is the pattern to remember: image-trained models win slightly on appearance, and JEPAs trained on video win clearly on motion.

## Level 2: Does it predict well?

| Method | How it works |
|---|---|
| **Rollout error** | Imagine *k* steps, compare with reality, plot against *k* |
| **Violation of expectation** | Show an impossible event, such as an object teleporting, and check that the prediction error spikes. Borrowed from infant psychology |
| **Physical probing** | Read position, angle and speed from the imagined states |
| **Imagination error** | RoboJEPA found it follows a power law in compute and tracks real planning performance |

Never compare raw prediction loss *between* models. Each model has its own latent space with its own scale. It is like comparing distances when one map is in miles and the other has no scale at all.

## Level 3: Can you act with it?

| Benchmark | Task |
|---|---|
| Push-T | Push a T-shaped block into place |
| TwoRoom / FourRoom | Navigate through doors |
| OGBench-Cube | Pick and place with a simulated arm |
| Reacher | Move a two-joint arm to a pose |
| Visual AntMaze | A four-legged body walks through a maze |
| DROID, real Franka arms | Reach, grasp, pick and place |

Report **success rate, time per decision, and number of random seeds** together. Any one of them alone can hide a weakness.

## Health checks during training

| Signal | Healthy | Trouble |
|---|---|---|
| Spread (std) of the latents | Stays near its target | Slides towards zero |
| Effective rank | High and stable | Falls to a few directions |
| Prediction loss | Often *rises* first, then settles above zero | **Drops quickly towards zero** |
| SIGReg value | Falls early, then flat | Never falls |
| Small probe on real labels | Improves | Flat |

The H-JEPA authors say it directly: a prediction loss falling to zero is the signature of collapse.

**Use several signals.** In our own lab, effective rank looked perfectly healthy (about 14 of 16) on a model that had collapsed, because rank ignores scale. A standard probe was fooled too. [See the experiment](05-training.md#see-it-happen).

One recent improvement: with LeJEPA the total training loss itself tracks downstream accuracy closely. The paper reports up to about 99% rank correlation after a simple rescaling. EMA-based models have no such signal.

## Check yourself

<details><summary>1. Model A has a prediction loss of 0.01, model B 0.02. Which is better?</summary>

You cannot tell. Each has its own latent space with its own scale. Compare them on a probe or a task.
</details>

<details><summary>2. Which single number would you ask a robotics vendor for?</summary>

Trick question. Ask for three together: success rate, time per decision, and number of seeds or trials.
</details>

Next: [Planning](08-planning.md)
