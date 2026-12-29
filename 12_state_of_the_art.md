---
title: "State of the art"
dek: "What works at the end of 2026, who works on it, and why Yann LeCun believes in it."
sum:
  - "Usable now: understanding video. Promising: robots in the lab. Unproven: language."
  - "The best known groups are AMI Labs, Meta FAIR, NYU, Brown and Mila, with many more in medicine, driving and science."
  - "LeCun's argument: text is a thin slice of reality, and drawing every detail of the world is the wrong goal."
  - "Robot results rest on about ten trials per task. Read them with care."
near:
  - { u: "timeline/", t: "AI Timeline", w: "Where this sits among 370 moments." }
  - { u: "models/", t: "Models", w: "What the other camp has built." }
  - { u: "training/", t: "Training", w: "Models that see and act." }
quiz:
  - { q: "V-JEPA 2-AC managed 8 of 10 cups in one lab. How sure is that 80 percent?", a: "Not very. With ten trials the true rate could easily lie between about 50 and 95 percent. Try the lab above." }
  - { q: "Name the strongest counter-evidence to \"latents beat pixels\".", a: "SALT: a teacher trained on pixels, then frozen, led to students that beat V-JEPA 2." }
ten: |
  Some people think you learn best from books. Others say: go outside, climb a tree, fall down, and try again.

  For years computers mostly read books, almost all the books there are. A famous scientist called Yann LeCun says it is time to go outside. He may be right. We will see.
try: "Name something you know that you could never have learned from a book."
src: [ami, mitreview, vjepa2, vjepa21, physics, salt, hjepa, turing, ijepa]
---

*As of 29 December 2026.*

## Maturity at a glance

| Area | Stage | Evidence |
|---|---|---|
| Image and video understanding | **Usable now** | Open weights under permissive licences, strong frozen-feature results |
| Motion and action anticipation | **Best in class at release** | V-JEPA 2: 39.7 recall@5 on EPIC-KITCHENS-100 against 27.6 for the previous best. V-JEPA 2.1: 40.8 |
| Robot manipulation | **Promising research** | Success on simple tasks in two labs, 10 trials per task |
| Long tasks | **Early research** | H-JEPA, mostly in simulation |
| Language and reasoning | **Unproven** | Mixed results ([chapter 10](10_drawbacks.md)) |
| Commercial products | **Almost none** | This research found no documented production deployment |

<figure class="shot"><img src="assets/figures/robot.svg" alt="Real-robot success rates" width="648" height="281" loading="lazy"><figcaption>Real-robot success rates.</figcaption></figure>

Read this chart with care. Each bar is an average over a small number of trials, and the pick-and-place runs were given intermediate goal pictures.

<div class="lab" data-lab="trials"></div>

## Who is working on it

| Group | Known for |
|---|---|
| **AMI Labs** (Paris, New York, Montreal, Singapore) | LeCun's company. H-JEPA, open code and weights |
| **Meta FAIR** | I-JEPA, V-JEPA 1, 2, 2.1, VL-JEPA, EB-JEPA library |
| **New York University** | LeCun's academic group. PLDM, DINO-WM, LeWorldModel |
| **Brown University** (Randall Balestriero) | LeJEPA, SIGReg, most of the theory |
| **Mila, Montreal** | LeWorldModel, scaling laws |
| **INRIA Paris** | Planning studies, H-JEPA |
| **Zhejiang University and Tsinghua AIR** | INTACT, SADL |
| **Yale** | LeVJEPA scaling laws |
| Many domain groups | Medicine, driving, audio, science ([chapter 6](06_types.md)) |

**AMI Labs in brief** ([Wikipedia](https://en.wikipedia.org/wiki/Advanced_Machine_Intelligence_Labs)): LeCun left Meta in November 2025. The company announced a $1.03 billion seed round in March 2026, at a reported $3.5 billion valuation. LeCun is executive chairman and Alexandre LeBrun is CEO. It describes itself as a research organisation and does not expect a sellable product for about five years.

**The competition is not only LLMs.** Other groups build world models that *generate*: Google DeepMind (Genie, Dreamer), NVIDIA (Cosmos) and World Labs (3-D scenes). The real debate is "predict latents" versus "predict pixels".

## Why LeCun says this is the next step

His argument, in five steps:

1. **Language is a thin slice of reality.** Most of what a child or an animal knows was never written down.
2. **The physical world is continuous and only partly predictable.** You can list probabilities for 100,000 tokens. You cannot list them for every possible video frame.
3. **So generating every detail is the wrong goal.** Learn an abstract representation and predict there, ignoring what cannot be predicted ([MIT Technology Review interview](https://www.technologyreview.com/2026/01/22/1131661/yann-lecuns-new-venture-ami-labs/)).
4. **Acting requires imagining consequences.** An agent needs a world model it can search, not only a policy that reacts.
5. **Therefore:** JEPA for the world model, energy instead of probabilities, planning instead of token sampling.

### How strong is each step?

| Step | Supporting evidence | Counter-evidence |
|---|---|---|
| Latent beats pixel prediction for *understanding* | I-JEPA ablation (1% of ImageNet labels): 66.9% with latent targets, 40.7% with pixel targets. [Intuitive physics study](https://huggingface.co/papers/2502.11831): only latent predictors were clearly above chance | [SALT](https://huggingface.co/papers/2509.24317) beats V-JEPA 2 using a teacher trained on *pixels* |
| Latent planning beats video planning | V-JEPA 2-AC against Cosmos: faster and more successful | One comparison by the JEPA authors, on a Cosmos model that was not designed for control |
| LLMs cannot get there | Weak physical intuition in the same study | LLM-based agents and VLA robots keep improving. This is a forecast, not a result |

Keep his position in context: he is a Turing Award winner with a strong record, and he also leads a company built on this bet.

## Is it growing?

Fast. In the Hugging Face index, 131 of the 176 papers with JEPA in the title appeared in 2026. One [survey page](https://www.turingpost.com/p/jepa-world-models-2026) counts about 440 in total, 370 of them from 2026.
