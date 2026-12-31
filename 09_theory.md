---
title: "Theory"
dek: "Why it works, and when it cannot. The hardest chapter; every section starts in plain words."
math: true
sum:
  - "Energy instead of probability: low for things that fit, and no need to add up all possible futures."
  - "With a frozen encoder the prediction is the average of all futures. An encoder that learns can instead delete what it cannot predict."
  - "SIGReg checks random shadows of the cloud. If all are bell curves, the cloud is a round Gaussian."
  - "If the world's hidden variables are Gaussian, the true state is recovered up to a rotation. Outside that case there are counterexamples."
near:
  - { u: "math/", t: "Mathematics", w: "Probability, projections and eigenvalues." }
  - { u: "machine-learning/", t: "Machine Learning", w: "Bias, variance and what a model may forget." }
  - { u: "training/", t: "Training", w: "Scaling laws for language models." }
quiz:
  - { q: "Why can a JEPA collapse, while a masked autoencoder cannot?", a: "The autoencoder's target is the image itself, which is fixed. The JEPA's target is produced by the network, so it can make the target trivial." }
  - { q: "VICReg reports perfect variance and zero covariance. Could the latent still be badly shaped?", a: "Yes. Two separate clusters, or a ring, can have the right variance and covariance. Only a test of the whole distribution notices." }
  - { q: "SIGReg is exactly zero and the prediction loss is as low as possible. Is the model good for my task?", a: "Not necessarily. It has kept what is predictable. If your task needs something unpredictable, or if the world is far from Gaussian, there is no guarantee." }
ten: |
  You want to know whether a thing is a ball, but you may only look at its shadow. One round shadow is not enough: a coin has one too. So you turn it and look again and again. If every shadow is round, it is a ball.

  The computer checks its cloud of numbers in just this way.
try: "Hold three things in front of a lamp and let somebody guess them from the shadows. How many turns do they need?"
src: [lecun-2022, lejepa, identifiability, drive-decay, sadl, isotropic, anisotropic, no-gaussian, impossible, platonic, paradox, scaling, vicreg]
---

You need basic linear algebra and probability for the formulas. You can skip them on a first read.

## 1. JEPA as an energy-based model

**In words.** Instead of asking "how probable is this future?", ask "how badly does this future fit?". That number is the energy.

$$
E(x, y, z) = \lVert P(s_x, z) - s_y \rVert^2, \qquad s_x = f(x), \quad s_y = \bar f(y)
$$

A probability model must make all possible futures sum to one. For video, that sum runs over every possible image and cannot be computed. An energy needs no such sum. It only has to be **low for things that fit and higher for things that do not**.

**Collapse in this language:** a landscape that is flat and zero everywhere. Everything "fits". There are two ways to prevent it:

| Strategy | Idea | Examples | Weakness |
|---|---|---|---|
| **Contrastive** | Push the energy up at wrong answers | InfoNCE in VL-JEPA, AC-MTM | You need many wrong answers, more so in high dimensions |
| **Regularised** | Limit how much space can have low energy | VICReg, SIGReg | You must choose the limit well |

EMA teachers fit neither box neatly. They change the *dynamics* of training and have no simple energy to minimise. That is why they were hard to explain.

## 2. What exactly does the predictor learn? The average

**In words.** If the future can go two ways, a single prediction trained with squared error lands in the middle, where nothing ever happens.

For squared error, the best possible prediction is the conditional mean:

$$
P^{*}(s_x, z) = \mathbb{E}\,[\, s_y \mid s_x, z \,]
$$

(With the L1 loss that V-JEPA uses, it is the median. The lesson is the same.)

We tested it. A dot jumps up and, by coin flip, left or right. The picture beforehand gives no hint ([`lab/06_two_futures.py`](https://github.com/divine-benevolence/jepa/blob/main/lab/06_two_futures.py)):

<figure class="shot"><img src="assets/plates/two-futures.webp" alt="Two world models asked to imagine a coin flip" width="2400" height="1814" loading="lazy"><figcaption>Two world models asked to imagine a coin flip.</figcaption></figure>

| | Encoder frozen | JEPA trained end to end |
|---|---|---|
| Can left/right be read from the latent of the *real* result? | Yes (R² 1.00) | **No (R² below 0)** |
| Can height be read? | Yes (1.00) | Yes (1.00) |
| Distance between the two futures, compared with two random pictures | 109% | **4%** |
| Where the prediction lands | On the average (off by 4%), far from either truth (55%) | On both at once, because they are now the same point |

**With a frozen encoder,** the textbook statement is exactly right: the prediction is the average.

**With an encoder that can learn, something more interesting happens.** The average is only a bad prediction if left and right look *different*. So the encoder learns to make them look the same. It does not blur the uncertain part. It **deletes** it, and stays blind to it even when the answer is in plain sight.

This is JEPA's greatest strength and its greatest danger in one experiment. (One training run per column.)

**Why this is often good.** Deleting irrelevant noise is exactly the filter we want. Camera grain disappears.

**Why it is sometimes bad.** Which way the other car turns is also unpredictable. You do not want a model that has learned not to see it.

**Remedies:** give the predictor a hidden variable `z` that selects the future (LeCun's original proposal), predict a distribution, or generate samples in latent space with diffusion. None is standard yet.

<div class="lab" data-lab="coin"></div>

## 3. When does training collapse?

**In words.** At the start, two forces compete. One makes the latents grow, because the views share information. The other shrinks them, because a small latent has a small error. Whoever is stronger at the start wins.

[Drive vs. Decay](https://huggingface.co/papers/2610.02344) makes this precise. Look at training near the point where everything is zero. For each direction $i$ of the latent:

$$
\mu_i = \frac{\gamma_i}{\sigma_i} = \frac{\text{drive}}{\text{decay}}, \qquad \mu_i > 1 \Rightarrow \text{the direction grows}, \quad \mu_i < 1 \Rightarrow \text{it dies}
$$

The number of directions with $\mu_i > 1$ limits the rank of what you can learn. The familiar tricks turn out to be knobs on this ratio:

| Trick | What it does to $\mu$ |
|---|---|
| Start the predictor with **small** weights | Raises it, in inverse proportion to the scale |
| Hide more of the input | Weakens the link between views. Too much kills the drive |
| EMA teacher | Changes the *speed*, not the boundary |
| SIGReg, VICReg | Lower the decay |
| Weight decay on the encoder | Raises the decay |

The authors checked the predicted boundary on more than 800 training runs.

**Two kinds of collapse.** *Complete*: all inputs give one point. *Dimensional*: the cloud is flat and uses only a few directions. The second is sneakier, because the loss and simple probes may look fine.

**Collapse can hide.** [SADL](https://huggingface.co/papers/2611.21596) found that with a BatchNorm projector after the encoder, the *projector output* can look healthy while the encoder underneath collapses. The BatchNorm removes the shared component, so the guard never sees it.

<details class="walk" id="walk-vicreg" data-walk="sys/vicreg"><summary>Against collapse: variance and covariance</summary></details>

## 4. SIGReg, step by step

**In words.** A cloud is a round Gaussian exactly when all its shadows are bell curves. So check random shadows.

**Step 1. Shadows are enough** (Cramér–Wold theorem). Two distributions in $D$ dimensions are equal if and only if all their one-dimensional projections are equal.

**Step 2. Test each shadow** (Epps–Pulley test). Take a direction $u$ and project the batch: $h_n = u^\top z_n$. Compare its *characteristic function* with that of a standard Gaussian:

$$
T(u) = \int w(t) \left| \frac{1}{N}\sum_{n=1}^{N} e^{\,i t h_n} - e^{-t^2/2} \right|^2 dt
$$

**Step 3. Average over $M$ random directions.**

$$
\mathrm{SIGReg}(Z) = \frac{1}{M}\sum_{m=1}^{M} T(u_m)
$$

**Why a characteristic function and not a histogram?** It is smooth and bounded, so gradients never explode. It is a plain average over samples, so it is cheap and works across many GPUs. In code it is ten lines, see `sigreg` in [`tinyjepa.py`](https://github.com/divine-benevolence/jepa/blob/main/lab/tinyjepa.py).

**Why a Gaussian at all?** LeJEPA's argument: you do not know which task comes later. Among clouds of equal size, the round Gaussian minimises the worst-case error of simple readouts. A stretched cloud makes some future tasks needlessly hard.

**How is this different from VICReg?** VICReg controls only variance and covariance. A ring, or two separate blobs, can pass that test. SIGReg looks at the whole shape.

<figure class="shot"><img src="assets/figures/sigreg_idea.svg" alt="SIGReg checks random shadows of the latent cloud" width="720" height="353" loading="lazy"><figcaption>SIGReg checks random shadows of the latent cloud.</figcaption></figure>

<div class="lab" data-lab="shadows"></div>

<details class="walk" id="walk-sigreg" data-walk="sys/sigreg"><summary>SIGReg: look at the cloud from many sides</summary></details>

## 5. The counter-current: should it be round?

**First, the good news.** [When Does LeJEPA Learn a World Model?](https://huggingface.co/papers/2605.26379) proves a remarkable statement. Suppose the world has independent hidden variables, its statistics do not drift, and each step adds independent noise. If the hidden variables are Gaussian, any perfect LeJEPA solution recovers the *true* hidden state, up to a rotation. In that case, planning in latent space is as good as planning in the real state.

**Now the catch.** The same paper proves the reverse: within this class of worlds, the Gaussian is the **only** distribution with this guarantee. Real worlds have walls, contacts and switches, which are not Gaussian.

**And the pushback:**

| Finding | What it suggests |
|---|---|
| Trained LeJEPA features are not actually round, and roundness conflicts with the prediction term ([paper](https://huggingface.co/papers/2611.31216)) | Control size and direction separately |
| Letting some directions be wider improves planning ([paper](https://huggingface.co/papers/2609.37441)) | Important directions deserve more room |
| Replacing SIGReg with "guess the action": 80% against 58% on a multi-object scene ([paper](https://huggingface.co/papers/2608.17542)) | Let the data decide the shape |
| Our lab: a 16-number latent for a 2-number world plans worse than a 2-number latent ([chapter 8](08_planning.md#a-readable-latent-is-not-automatically-a-good-map)) | Forcing a round cloud into spare dimensions crumples the map |

## 6. A limit that no trick removes

**In words.** A perfect JEPA can still be useless for *your* task.

JEPA rewards what is **predictable**. If your task depends on something unpredictable, the ideal JEPA solution is free to delete it. [Chen (December 2026)](https://arxiv.org/abs/2612.26987) builds a clean example. The raw input solves a 100-class task with 99% accuracy. The best representation under two JEPA objectives gets 1%, pure chance.

You can see the same mechanism in our lab: with a motionless distractor, the model [forgot the agent completely](05_training.md#what-does-it-choose-to-remember) without any sign in the loss.

**What to take from this:** the choice of training pairs is not a detail. It defines what the model may forget. Fixing collapse does not fix this.

## 7. How next-token prediction fits in

[Balestriero and LeCun](https://huggingface.co/papers/2610.39302) turn the comparison around. They show that next-token prediction is itself a JEPA whose "views" are parts of the same document. Such views are poor, because they share wording as well as meaning. With good views (two descriptions of the same scene), a text model reached the same alignment with vision using 42 times fewer training samples.

[The JEPA Paradox in Language](https://huggingface.co/papers/2607.23531) explains the difficulty from the other side. Next to an image patch there is usually one sensible answer. A gap in a sentence has many. By section 2, the model predicts their average, and an average of words means nothing.

## 8. Does it scale?

The first systematic study ([LeVJEPA scaling laws](https://huggingface.co/papers/2612.06223), models from 5.5 M to 1 B parameters) compares with Chinchilla, the classic LLM result:

| | LLM (Chinchilla) | Video JEPA (LeVJEPA) |
|---|---|---|
| Reducible loss falls with compute $C$ as | $C^{-0.154}$ | $C^{-0.176}$ |
| Best amount of fresh data grows with model size $N$ as | $N^{1.19}$ | $N^{0.49}$ |

The second row is the interesting one. When a JEPA gets bigger, it needs far *less* extra data than an LLM does. Two cautions: the losses measure different things, and this is one study by one group.
