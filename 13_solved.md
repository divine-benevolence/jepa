---
title: "The “solved JEPA” claim"
dek: "On 13 December 2026 a student wrote that JEPA is completely solved. What that could mean, and what is known."
sum:
  - "Up to 29 December 2026 no paper, code or weights behind the claim had been found."
  - "\"Solved\" can mean at least seven things. Only one is largely handled: the model no longer collapses."
  - "The same author has two real papers, INTACT and SADL. That is why people listened."
  - "When something appears, ask for code, ten or more seeds, hard tasks and a stranger who repeated it."
near:
  - { u: "evals/", t: "Evals", w: "How to read a spectacular number." }
  - { u: "metrics/", t: "Metrics", w: "Chance, and how to rule it out." }
  - { u: "timeline/", t: "AI Timeline", w: "Earlier claims, and what became of them." }
quiz:
  - { q: "Somebody shows one training run without collapse. Is the problem solved?", a: "No. If half of all runs collapse, one good run is a coin flip. Ask for ten or more." }
  - { q: "Would a perfect fix for collapse make JEPA able to talk?", a: "No. It would make training reliable. What the model keeps, and what it can be used for, are separate questions." }
ten: |
  A boy in the playground says he can jump over the fence. Maybe he can! He once jumped over the bench, and everybody saw it.

  But nobody has seen him jump over the fence yet. So you do not say "liar", and you do not say "champion". You say: "Show me."
try: "Next time you hear something amazing, ask one question: who else has seen it?"
src: [solved-tracker, solved-status, solved-check, intact, sadl, impossible, threesixty, lejepa, lewm]
---

*Checked on 29 December 2026. This page will age quickly.*

## What was said

On **13 December 2026**, Junhan Sun, a computer-science PhD student at Zhejiang University, [posted on X](https://github.com/hhxpoint/solved-jepa):

> "I've completely solved JEPA. A new era—the multimodal era—is coming. I will open-source it."

The post went viral. Yann LeCun first replied with an eyes emoji. The next day he [reportedly added](https://www.aimodeling.com/en/news/slug/sun-junhan-jepa-solved-claim-fact-check) that JEPA is four years old, that 4,400 papers have followed, and that we will see the results. That is not an endorsement.

## What has been released

**Nothing that supports the claim, as far as this research could find.** The most recent checks found were from [18–19 December](https://jepasolved.com/is-jepa-open-source): no paper, code or weights. No report of a release was found for 20–29 December either, but coverage of those days was thin. Look for yourself before repeating this.

| Easily confused with it | What it really is |
|---|---|
| `open_solved_jepa` on GitHub | An unofficial reconstruction, by its own description |
| 360°-JEPA (14 Dec) | An unrelated team's work on panoramic images |
| jepasolved.com and similar sites | Third-party trackers |

## Why people did not simply laugh

The same author has two real, public papers:

- **[INTACT](https://huggingface.co/papers/2607.26056)** (July 2026) replaces slow plan search with a direct action output. About 95% average success on LeWorldModel's four tasks, with planning roughly 300× faster.
- **[SADL](https://huggingface.co/papers/2611.21596)** (November 2026) tackles collapse. Its finding is subtle: the guard acts on the *output* of a projector, and a BatchNorm in that projector hides from the guard that the encoder underneath is collapsing. SADL adds a direct check on the encoder. Reported collapse over ten seeds: 50% → 0%.

Both are preprints from one group, tested on small simulated tasks.

## What would "solved" have to mean?

<figure class="shot"><img src="assets/plates/solved.webp" alt="Seven different claims hidden inside " width="2400" height="1572" loading="lazy"><figcaption>Seven different claims hidden inside .</figcaption></figure>

The most natural technical reading is the narrow one: **training no longer collapses, on any task, without tuning.** That is a real problem and SADL is a serious attempt at it.

It would *not* mean that JEPA can reason, talk, plan for hours, or replace LLMs. Fixing collapse makes training reliable. It does not tell the model *what* to remember, and it does not make planning cheap. The [impossibility paper](https://arxiv.org/abs/2612.26987) from the same month makes this point formally: a JEPA can avoid collapse, reach the best possible loss, and still discard what your task needs. It names SADL among its examples.

LeJEPA and LeWorldModel were also described as "solving" collapse, in November 2025 and March 2026. Each closed part of the gap, and the next paper found what was left.

<div class="lab" data-lab="luck"></div>

## A checklist for the day something is released

1. **Is there code and are there weights** that a stranger can run?
2. **How many random seeds?** Collapse is a matter of luck. One good run proves nothing. Ask for ten or more.
3. **Which tasks?** Push-T, Reacher, Cube and TwoRoom are small. Look for real video or real robots.
4. **Were the baselines tuned** as carefully as the new method?
5. **Does downstream success improve,** or only the loss and the rank? Our lab shows how both can mislead.
6. **Has someone outside the group reproduced it?**
7. **What exactly is claimed?** Match it against the seven rows above.
