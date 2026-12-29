# 9. Drawbacks and open problems

Each item says how serious it is for someone who wants to *use* JEPA.

## Hard limits today

**1. No language interface.** Goals are pictures or numbers. V-JEPA 2's authors list language goals as future work. *Serious for products.*

**2. Short horizons.** Errors add up with every imagined step, and the number of possible plans explodes. V-JEPA 2-AC needed hand-supplied intermediate goal pictures for pick-and-place. [See it in our lab](#our-lab-imagination-drifts). *Serious for robotics.*

**3. One future, not many.** Most predictors output a single latent. If a car might turn left or right, the average of the two is neither. [Critics](https://huggingface.co/papers/2507.05169) call this a basic flaw. Probabilistic variants exist but are not mainstream. *Serious in crowds, traffic and games.*

**4. You need action data.** Video is free. Video with synchronised actions is not. *Often the real bottleneck.*

**5. Fragile to setup.** V-JEPA 2-AC is sensitive to camera position. The authors tried several positions by hand before settling on one. *Plan for calibration time.*

## Subtle problems you will only notice later

**6. A good latent may still be a bad map.** Planners measure distance in latent space. If that distance does not match real progress, planning stalls even though every probe looks fine. [Our lab reproduces this](04-training.md#a-readable-latent-is-not-automatically-a-good-map).

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../assets/figures/door-dark.svg">
  <img alt="Success with a wall in the way" src="../assets/figures/door-light.svg">
</picture>

With a wall in the room, our mini model reaches goals on its own side 93% of the time, but goals through the door only 46% of the time (22%, 40% and 76% for the three seeds). The *same* planner using true physics manages 96%. The information is in the latent. The map is bent.

**7. SIGReg's Gaussian may be the wrong shape.** This is the liveliest argument of late 2026:

| Paper | Finding |
|---|---|
| [When Does LeJEPA Learn a World Model?](https://huggingface.co/papers/2605.26379) | Proof that the true hidden state is recovered (up to a linear map) if the hidden variables are Gaussian, and *only* then |
| [No Gaussian Required](https://huggingface.co/papers/2608.17542) | Replacing SIGReg with an action-guessing task: 80% against 58% on a multi-object scene |
| [LeJEPA Features Are Not Isotropic, and Should Not Be](https://huggingface.co/papers/2611.31216) | The regulariser misses its own target, and the target is too strict |
| [Anisotropic Representations Improve Planning](https://huggingface.co/papers/2609.37441) | Letting some directions be wider improved planning in all four test environments |
| [Why JEPA and LeJEPA Can Fail at Every Global Optimum](https://arxiv.org/abs/2612.26987) | A constructed world where the perfect JEPA solution scores 1% on a task the raw input solves at 99% |

**8. It can miss speed.** A model that encodes one frame at a time [cannot see velocity](https://huggingface.co/papers/2610.04585): position probes scored about 0.95, velocity probes at or below chance, on the official LeWorldModel weights.

**9. It may lock on to the wrong thing.** JEPA keeps what is *predictable*, which is not always what is *useful*. A static background is perfectly predictable. [See our lab](04-training.md#what-does-it-choose-to-remember).

**10. Text is a poor fit so far.** Next to an image patch there is usually one sensible answer. In a masked sentence there are many, and [averaging them is meaningless](https://huggingface.co/papers/2607.23531). A [careful audit](https://huggingface.co/papers/2605.15394) tested 22 JEPA-style add-ons for LLM fine-tuning, and none survived statistical correction. Against that, [LLM-JEPA](https://huggingface.co/papers/2509.14252) and [Semantic Tube Prediction](https://huggingface.co/papers/2602.22617) report gains. Treat it as open.

## Practical and legal

**11. Licences differ.** Check before commercial use:

| Weights | Licence on the model card |
|---|---|
| V-JEPA 2 | MIT or Apache-2.0, depending on the checkpoint |
| LeWorldModel | MIT |
| EB-JEPA library | Apache-2.0 |
| **I-JEPA** | **CC BY-NC 4.0: non-commercial** |
| **LeVJEPA** (GGUF conversion) | **CC BY-NC 4.0: non-commercial** |

**12. The evidence base is thin.** Robot results rest on around 10 trials per task. World-model papers share a handful of small simulators, where a random policy can score 52% on some tasks. Most 2026 results are preprints.

**13. Interpretability is limited.** You cannot read a latent the way you can read a chain of thought.

## Our lab: imagination drifts

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../assets/figures/drift-dark.svg">
  <img alt="Prediction error of blind rollouts" src="../assets/figures/drift-light.svg">
</picture>

The model from [`lab/03_plan.py`](../lab/03_plan.py) imagines 15 steps without looking. Its average error grows from 0.6% to 5.3% of the image width, about nine times worse. If it looks at every frame, the error stays at 0.6%. That is why every real system replans after each look at the camera.

Next: [What does "solved JEPA" mean?](10-solved-jepa.md)
