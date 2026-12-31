---
title: "Training"
dek: "Hide something, guess what it means, and make sure the network cannot cheat."
sum:
  - "The network writes both the guess and the answer. If everything gets the same answer, the loss is perfect and the model is useless. This is **collapse**."
  - "Guards: a slow teacher, a rule for the spread, a rule for the shape (SIGReg), or a frozen encoder."
  - "In our lab the broken model had the best loss, by a factor of 20 to 240. Rank and a normal probe missed it too."
  - "A JEPA keeps what is predictable. A dot that never moves pushes out the one you care about."
near:
  - { u: "training/", t: "Training", w: "Optimizers, schedules and everything else that also applies here." }
  - { u: "math/", t: "Mathematics", w: "Covariance and bell curves." }
  - { u: "machine-learning/", t: "Machine Learning", w: "Learning with and without labels." }
quiz:
  - { q: "Why is stop-gradient on the target useful?", a: "Without it, the target can move towards the prediction, which is the easy route to collapse. With it, only the prediction side has to do the work." }
  - { q: "You train on security-camera video and the model learns nothing about people. What might have happened?", a: "The background never changes, so it is perfectly predictable and fills the latent. Use inputs where the background varies, or add a task that needs the moving parts, such as guessing the action." }
ten: |
  You write your own test and also mark it yourself. The easiest way to get full marks: write "potato" as the question and "potato" as the answer, every time. Full marks, and nothing learned.

  So your teacher adds a rule: your answers must all be different from each other. Now you have to think.
try: "Play a guessing game with one rule that makes it possible to cheat. Find a second rule that stops the cheating without making the game boring."
src: [ijepa, vjepa2, lejepa, lewm, vicreg, pldm, slow-features]
---

## The loop

1. Take an input `y`. Make a partial version `x` by hiding blocks, or take the previous moment in time.
2. Encode `x`. Encode `y`.
3. From the latent of `x`, plus a condition `z`, predict the latent of `y`.
4. Loss = distance between prediction and target, **plus something that prevents cheating**.
5. Update by gradient descent (AdamW). No labels anywhere.

In code, simplified from [`lab/tinyjepa.py`](https://github.com/divine-benevolence/jepa/blob/main/lab/tinyjepa.py):

```python
z0, z1 = encoder(frame_now), encoder(frame_next)
loss = mse(predictor(z0, action), z1) + 0.05 * sigreg(z0, z1)
loss.backward()
```

That really is the whole of the LeJEPA / LeWorldModel idea.

<details class="walk" id="walk-jepa" data-walk="sys/jepa"><summary>One training step of a JEPA: predict the meaning, not the pixels</summary></details>

## The cheat: collapse

The network writes both the prediction and the answer. If the encoder outputs the *same* vector for every image, the prediction is always perfect. Loss: zero. Knowledge: zero.

LLMs cannot do this, because the correct next token is fixed by the data.

<figure class="shot"><img src="assets/plates/guards.webp" alt="Four families of protection against collapse" width="2400" height="1534" loading="lazy"><figcaption>Four families of protection against collapse.</figcaption></figure>

<details class="walk" id="walk-vicreg" data-walk="sys/vicreg"><summary>Against collapse: variance and covariance</summary></details>

### SIGReg in one picture

<figure class="shot"><img src="assets/figures/sigreg_idea.svg" alt="SIGReg checks random shadows of the latent cloud" width="720" height="353" loading="lazy"><figcaption>SIGReg checks random shadows of the latent cloud.</figcaption></figure>

Testing whether a cloud in 192 dimensions is a round Gaussian is hard. Testing a one-dimensional shadow is easy. A theorem by Cramér and Wold says that if *every* shadow is a bell curve, the whole cloud is Gaussian. SIGReg checks about 1,000 random shadows per step. A collapsed cloud casts a spike, which is heavily penalised.

## See it happen

<figure class="shot"><img src="assets/plates/collapse.gif" alt="Four recipes during training: the unguarded model shrinks to a point while its loss beats all others" width="1050" height="560" loading="lazy"><figcaption>Four recipes during training: the unguarded model shrinks to a point while its loss beats all others.</figcaption></figure>

We trained the same mini world model four times on moving-dot images, changing only the guard. Run it yourself with [`lab/01_collapse.py`](https://github.com/divine-benevolence/jepa/blob/main/lab/01_collapse.py).

<figure class="shot"><img src="assets/figures/collapse.svg" alt="Loss, spread and readability for four recipes" width="720" height="288" loading="lazy"><figcaption>Loss, spread and readability for four recipes.</figcaption></figure>

What the numbers say after 1,000 steps (mean of three seeds):

| Guard | Prediction loss | Spread of latents | Position readable, with slight noise |
|---|---|---|---|
| **None** | **0.00006 (best)** | 0.008 | **0.02 (useless)** |
| Slow teacher (EMA) | 0.0013 | 0.43 | 0.98 |
| VICReg | 0.0092 | 1.02 | 1.00 |
| SIGReg | 0.0140 | 0.95 | 0.98 |

Three lessons:

1. **The loss ranks the models exactly the wrong way round.** The useless model beats the others by 20 to 240 times.
2. **Common health checks can be fooled.** On the collapsed model, effective rank was still 14 out of 16 and a plain linear probe still scored about 0.81. Both rescale the latents first, which magnifies the speck back to normal size. We only saw the damage by looking at the raw spread, and by adding a little noise (0.05) before probing. Real systems always have such noise, from 8-bit weights for example.
3. **All three guards work here.** This toy cannot tell you which is best at scale.

<div class="lab" data-lab="collapse"></div>

## What does it choose to remember?

JEPA's promise is that it ignores irrelevant detail. We tested that. Each picture holds two dots: the **agent**, which responds to actions, and a larger **distractor**. The latent has only four numbers, so the model must choose. Run it with [`lab/02_what_it_keeps.py`](https://github.com/divine-benevolence/jepa/blob/main/lab/02_what_it_keeps.py).

<figure class="shot"><img src="assets/figures/keeps.svg" alt="What each objective keeps" width="720" height="281" loading="lazy"><figcaption>What each objective keeps.</figcaption></figure>

**When the distractor jumps at random,** both JEPAs keep the agent perfectly and drop the distractor completely. An autoencoder does the reverse: the distractor covers more pixels, so it gets the space.

**When the distractor stands still,** the result flips. A motionless object is trivially easy to predict, so the JEPAs keep *it*. The SIGReg model loses the agent entirely. The loss gives no warning.

**A surprise worth knowing.** The model that draws the next frame in pixels *also* ignored the random distractor in its latent. So the filtering comes from **predicting the future**, not from working in latent space as such. What the pixel model cannot avoid is the cost: it still needs a decoder, and it still pays a loss for a dot nobody could have predicted. "JEPA ignores noise and generative models do not" is too simple.

**The lesson for your own project:** JEPA filters by *predictability*. Static backgrounds, watermarks, a fixed camera's scenery and time stamps are all perfectly predictable. Researchers call this the [slow-features problem](https://arxiv.org/abs/2211.10831). Common remedies are to make the model guess the action (inverse dynamics), to use a bigger latent, or to choose training pairs in which the nuisance changes.

<div class="lab" data-lab="keeps"></div>

## Recipes used by the real models

| | I-JEPA | V-JEPA 2 | V-JEPA 2-AC | LeWorldModel |
|---|---|---|---|---|
| Data | ImageNet, 1.3 M images | 22 M videos, over 1 M hours | 62 h of robot video | 10,000–20,000 recorded episodes |
| Hides | 4 blocks of 15–20% each | Large space-time blocks | The next frames | The next frame |
| Loss | L2 | L1 | L1, one-step + two-step rollout | MSE + 0.1 × SIGReg |
| Guard | EMA, 0.996 → 1 | EMA, 0.99925 | Encoder is frozen | SIGReg, 1,024 projections |
| Batch | 2,048 | 3,072 | see paper | 128 clips of 4 frames |
| Length | 300 epochs | 252,000 steps | see paper | 10 epochs |
| Hardware | 16 × A100, under 72 h | Cluster | see paper | 1 × L40S, a few hours |

<figure class="shot"><img src="assets/plates/masks.webp" alt="Random holes against large blocks, with scores" width="2400" height="1344" loading="lazy"><figcaption>Random holes against large blocks, with scores.</figcaption></figure>

**The mask is not a detail.** In I-JEPA, large multi-block masks gave 54.2% on the 1%-label ImageNet test. Random masks, the kind that suits pixel reconstruction, gave 17.6%. Random holes can be filled by copying texture from neighbours. Large holes force the model to think about objects.

**The target is not a detail either.** The same ViT-L trained to predict pixels scored 40.7%, against 66.9% when predicting latents.

## Stages of a real project

1. **Get an encoder.** Pretraining needs a great deal of unlabelled video, so you usually download this part.
2. **Then one of two branches:**
   - *To recognise:* train a small probe on the frozen encoder. Hundreds to thousands of labels are enough to begin.
   - *To act:* keep the encoder frozen and train an action predictor. That takes tens of hours of recordings with actions.
3. **Plan.** Search with CEM or gradients. Nothing is trained any more.

The alternative to steps 1 and 2 is a small world model, trained end to end on your own recordings.
