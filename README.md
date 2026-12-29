# JEPA 101

**JEPA (Joint-Embedding Predictive Architecture) trains a neural network to predict what something *means*, not what it looks like.** An LLM learns by guessing the next word. A JEPA learns by guessing the next *state of the world*, written in a private language of numbers that it invents while training.

This repository takes someone who knows LLMs to a solid understanding of JEPA: how it works, what it is good for, where it fails, what it runs on, and what the "solved JEPA" news was about. It includes a small lab that trains real JEPAs on an ordinary CPU.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/figures/jepa-vs-llm-dark.svg">
  <img alt="What an LLM predicts versus what a JEPA predicts" src="assets/figures/jepa-vs-llm-light.svg">
</picture>

**See one run:** open [`explorer/index.html`](explorer/index.html) in a browser (download the file first, since GitHub shows only its source). It contains a small trained JEPA that plans live while you drag its goal around.

## The short answers

| Your question | Answer | More |
|---|---|---|
| **What is it?** | An architecture plus a training recipe, like "autoregressive LM". Not a single model | [1](docs/01-what-is-jepa.md) |
| **What does it bring?** | It learns from unlabelled video, ignores unpredictable detail, stays small, and can *plan* by imagining outcomes | [1](docs/01-what-is-jepa.md), [3](docs/03-architecture.md) |
| **How does it differ from an LLM?** | It predicts vectors and not tokens. It has no prompt and no text output, and its training can cheat by "collapsing" | [2](docs/02-jepa-vs-llm.md) |
| **Which operators?** | Nearly the same as an LLM: attention, MLP, normalisation. No sampling loop and no growing cache in the encoder | [3](docs/03-architecture.md) |
| **Inputs and outputs?** | In: images, video, sensors, actions. Out: latent vectors, read by a small head or a planner | [3](docs/03-architecture.md) |
| **How is it trained?** | Hide or delay part of the data, predict its latent, and add a guard against collapse | [4](docs/04-training.md) |
| **Which types exist?** | Masked perception, action-conditioned world models, hierarchical, cross-modal, LLM add-ons | [5](docs/05-family.md) |
| **How is it evaluated?** | Probes on frozen features, prediction tests, and success at planning | [6](docs/06-evaluation.md) |
| **What does it run on?** | 15 M-parameter models fit in 24 MB. The largest open encoder has 2 B parameters. Most run on a laptop | [7](docs/07-devices.md) |
| **Who is working on it?** | AMI Labs, Meta FAIR, NYU, Brown, Mila, INRIA, Zhejiang, Tsinghua and others | [8](docs/08-state-and-labs.md) |
| **Why does Yann LeCun back it?** | He argues that text is a thin slice of reality, and that generating every detail of the world is the wrong goal | [8](docs/08-state-and-labs.md) |
| **What are the drawbacks?** | No language interface, short horizons, needs action data, one imagined future, fragile geometry | [9](docs/09-drawbacks.md) |
| **Did someone solve it?** | A PhD student claimed so on 13 December 2026. No paper, code or weights had been found by 29 December | [10](docs/10-solved-jepa.md) |
| **What am I missing?** | The planner matters as much as the model, and the choice of training pairs decides what is learned | [11](docs/11-missing-pieces.md) |

## Three things to remember

**1. The model grades its own exam.** It writes both the prediction and the right answer. So the easiest way to score perfectly is to learn nothing. Preventing this is the central technical problem of the field.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/figures/collapse-dark.svg">
  <img alt="The broken model has the best loss" src="assets/figures/collapse-light.svg">
</picture>

*From our own lab: the unguarded model ends with the lowest loss of the four, and with a latent nobody can use.*

**2. It is usable for seeing, promising for robots, and unproven for language.**

**3. It is a complement to LLMs today, not a replacement.** The strongest systems combine them.

## Reading paths

| You have | Read |
|---|---|
| **10 minutes** | This page and the [explorer](explorer/index.html) |
| **1 hour** | Chapters [1](docs/01-what-is-jepa.md), [2](docs/02-jepa-vs-llm.md), [4](docs/04-training.md), [10](docs/10-solved-jepa.md) |
| **A decision to make** | Chapters [7](docs/07-devices.md), [8](docs/08-state-and-labs.md), [9](docs/09-drawbacks.md), and the project questions in [11](docs/11-missing-pieces.md#questions-to-ask-about-your-own-project) |
| **Four weeks** | The [study plan](docs/11-missing-pieces.md#a-four-week-path) |

Stuck on a word? See the [glossary](docs/glossary.md). Want to check a claim? See [sources and disagreements](docs/sources.md).

## Run the lab

```bash
pip install -r lab/requirements.txt
python lab/01_collapse.py            # watch a JEPA cheat, then stop it
python lab/02_what_it_keeps.py       # what does it choose to remember?
python lab/03_plan.py open 3 0       # train a world model and plan with it
python lab/04_device_bench.py        # will it run on this machine?
```

No GPU needed. Everything important is in the 200 lines of [`lab/tinyjepa.py`](lab/tinyjepa.py). Details are in [`lab/README.md`](lab/README.md).

## What is in here

```
docs/       eleven chapters, glossary, sources
lab/        small JEPAs you can train, with raw results
explorer/   interactive page with a live model
assets/     figures and the scripts that draw them
```

*Written on 29 December 2026. This field moves monthly, so chapters 8 and 10 will date first.*
