---
title: "Planning"
dek: "How a model that only imagines ends up doing something."
math: true
sum:
  - "Planning means: imagine many futures, keep the one that ends closest to the goal, take one step, and look again."
  - "The distance to the goal in latent space is called the energy. A good plan walks downhill."
  - "Errors grow with every imagined step, and the number of possible plans explodes. Hierarchy helps with both."
  - "A latent that a probe reads perfectly can still be a crumpled map. Then the planner gets lost."
near:
  - { u: "reinforcement-learning/", t: "Reinforcement Learning", w: "Learning a habit instead of thinking ahead." }
  - { u: "code/", t: "Code", w: "Search, from a programmer's side." }
  - { u: "math/", t: "Mathematics", w: "Minima, slopes and valleys." }
quiz:
  - { q: "Why execute only the first step of a plan?", a: "The prediction error grows with every imagined step. After one real step you can look again and start from the truth." }
  - { q: "A linear probe reads position perfectly from your latent, yet planning fails. Name a possible cause.", a: "The latent may be a crumpled map. Position is in there, but straight-line distance does not match real distance, so the energy points the wrong way." }
  - { q: "LeWorldModel uses 300 samples, up to 30 rounds and a horizon of 5. How many predictor steps is that per decision?", a: "300 × 30 × 5 = 45,000, run in large parallel batches. This is why the size of the state matters so much." }
ten: |
  You are in a dark room and want to reach the door. Before each step you close your eyes and imagine: if I go left, do I get closer? If I go straight on? You take the best step. Then you open your eyes and look again.

  If you imagine too many steps without looking, you walk into the cupboard.
try: "Look at a door across the room, close your eyes, and walk five steps towards it. Open them. Do it again, but look after every step."
src: [lewm, vjepa2, hjepa, intact, whatdrives, stalls, velocity, counterfactual]
---

A world model answers "what if?". Planning is asking it many times and acting on the best answer.

<figure class="shot"><img src="assets/plates/planning.gif" alt="A trained mini JEPA planning a route, with its imagined futures" width="1050" height="590" loading="lazy"><figcaption>A trained mini JEPA planning a route, with its imagined futures.</figcaption></figure>

<div class="lab" data-lab="trip"></div>

## The problem in one line

Find the actions whose *imagined* ending is closest to the goal, measured in latent space:

$$
a^{*}_{1:H} = \arg\min_{a_{1:H}} \; \lVert \hat z_H - z_g \rVert^2, \qquad \hat z_{t+1} = P(\hat z_t, a_t), \quad \hat z_0 = E(\text{now}), \quad z_g = E(\text{goal})
$$

- $E$ is the encoder and $P$ the predictor.
- $H$ is how many steps you look ahead.
- The distance is the **energy**. Planning means walking downhill on it.

<figure class="shot"><img src="assets/plates/energy3d.webp" alt="The energy landscape of a real mini JEPA" width="2400" height="1400" loading="lazy"><figcaption>The energy landscape of a real mini JEPA.</figcaption></figure>

There is no reward and no training at this stage. The model's weights stay fixed. Only the *actions* are optimised.

## Four ways to search

From the simplest to the most advanced:

| Method | How it works | Cost | Used by |
|---|---|---|---|
| **Random shooting** | Try many random plans, take the best | High | Baseline |
| **Cross-Entropy Method (CEM)** | Try random plans, keep the best 10%, sample again near them, repeat | Thousands of imagined futures per decision | V-JEPA 2-AC, LeWorldModel, our lab |
| **Gradient descent** | The predictor is differentiable, so follow the slope of the energy back to the actions | Tens of steps, a few starting points | H-JEPA |
| **Learned shortcut** | Train the network to output the action directly from "here" and "goal" | One pass | INTACT |

CEM in full, close to the version in [`lab/03_plan.py`](https://github.com/divine-benevolence/jepa/blob/main/lab/03_plan.py):

```python
mean, std = zeros(H, action_dim), ones(H, action_dim)
for _ in range(5):
    plans  = mean + std * randn(200, H, action_dim)    # 200 guesses
    z      = encoder(now).repeat(200, 1)
    for t in range(H):
        z  = predictor(z, plans[:, t])                 # imagine, in latent space
    energy = ((z - encoder(goal))**2).sum(-1)
    best   = plans[energy.topk(20, largest=False).indices]
    mean, std = best.mean(0), best.std(0)              # aim nearer to what worked
execute(mean[0])                                       # one step, then look again
```

**Act, look, replan.** Only the first step (or first few) is carried out. This loop is called Model Predictive Control. It turns a slightly wrong model into a usable one, because every glance at reality resets the error.

<div class="lab" data-lab="budget"></div>

<details class="walk" id="walk-cem" data-walk="sys/cem"><summary>Planning in latent space: imagine, choose the best, imagine again</summary></details>

## Why looking far ahead is hard

Two things grow with the horizon:

1. **Error.** Each imagined step starts from the last imagined step.
2. **Choices.** With 10 options per step, 5 steps give 100,000 plans and 10 steps give 10 billion.

<figure class="shot"><img src="assets/figures/drift.svg" alt="Prediction error of blind rollouts" width="576" height="259" loading="lazy"><figcaption>Prediction error of blind rollouts.</figcaption></figure>

The model from [`lab/03_plan.py`](https://github.com/divine-benevolence/jepa/blob/main/lab/03_plan.py) imagines 15 steps without looking. Its average error grows from 0.6% to 5.3% of the image width, about nine times worse. If it looks at every frame, the error stays at 0.6%. That is why every real system replans after each look at the camera.

## Hierarchy: plan the trip before the steps

<figure class="shot"><img src="assets/plates/hierarchy.webp" alt="H-JEPA plans a route first, then the steps" width="2400" height="1894" loading="lazy"><figcaption>H-JEPA plans a route first, then the steps.</figcaption></figure>

H-JEPA attacks both problems. The upper level takes long strides, so it needs few steps. Its first predicted state becomes a nearby subgoal for the level below, which then only needs a short horizon. The authors tested two explanations separately, and both contributed: shorter subproblems, *and* a better sense of "am I closer?" in the more abstract latent space.

## A readable latent is not automatically a good map

We trained SIGReg world models that differ only in latent size, then used each one to plan ([`lab/03_plan.py`](https://github.com/divine-benevolence/jepa/blob/main/lab/03_plan.py)).

<figure class="shot"><img src="assets/figures/map_quality.svg" alt="Probe quality and planning success for different latent sizes" width="720" height="274" loading="lazy"><figcaption>Probe quality and planning success for different latent sizes.</figcaption></figure>

| Latent size | Linear probe R² | Is far in the latent also far in reality? (rank correlation) | Arrives, looking 1 step ahead | Arrives, looking 5 steps ahead |
|---|---|---|---|---|
| 2 | 0.52 | **0.70** | **91%** | **90%** |
| 3 | 0.61 | 0.68 | 71% | 81% |
| 8 | 0.60 | 0.35 | 39% | 59% |
| 16 | **0.99** | 0.31 | 35% | 74% |

*Three seeds, 100 trips each. Random moves arrive 16–20% of the time. The same planner with true physics arrives 100% of the time.*

**The usual test picks the wrong model.** The 16-number latent wins the linear probe easily and is among the worst at planning. Position is fully present in *every* one of these latents (a nearest-neighbour probe scores above 0.99). What differs is the *shape*. SIGReg asks for a round cloud in all 16 dimensions, but this world has only two, so the model crumples its map to fill the space. Straight-line distance on a crumpled map misleads the planner. Looking further ahead repairs part of the damage.

LeWorldModel's authors suspected the same effect in their simplest environment, and several late-2026 papers attack it ([chapter 9](09_theory.md#5-the-counter-current-should-it-be-round)). Our toy agrees with them, but it is a toy: do not conclude that real models should use two numbers.

### Add a wall, and it shows

<figure class="shot"><img src="assets/figures/door.svg" alt="Success with a wall in the way" width="720" height="317" loading="lazy"><figcaption>Success with a wall in the way.</figcaption></figure>

With a wall in the room, our mini model reaches goals on its own side 93% of the time, but goals through the door only 46% of the time (22%, 40% and 76% for the three seeds). The *same* planner using true physics manages 96%. The information is in the latent. The map is bent.

## What else goes wrong

| Problem | What you see | Known remedies |
|---|---|---|
| **Stalling** | The model predicts progress, the object does not move, and the same plan repeats. One study found this behind at least 96% of failures on pushing tasks in most settings | Random restarts at each replan, or remembering past prediction errors |
| **Model exploitation** | The search finds an action the model has never seen and wrongly loves | Limit actions to the range in the training data, as V-JEPA 2-AC does |
| **No sense of speed** | Overshooting | Feed several frames, or add an explicit motion code |
| **Hidden disturbances** | Wind or slipping changes the outcome | Correct each prediction with the last observed error |

Sources: [Stuck in Place](https://huggingface.co/papers/2611.25415), [Velocity Blind Spot](https://huggingface.co/papers/2610.04585), [Counterfactual World Models](https://huggingface.co/papers/2611.24778).
