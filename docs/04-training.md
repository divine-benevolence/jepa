# 4. How a JEPA is trained

## The loop

1. Take an input `y`. Make a partial version `x` by hiding blocks, or take the previous moment in time.
2. Encode `x`. Encode `y`.
3. From the latent of `x`, plus a condition `z`, predict the latent of `y`.
4. Loss = distance between prediction and target, **plus something that prevents cheating**.
5. Update by gradient descent (AdamW). No labels anywhere.

In code, simplified from [`lab/tinyjepa.py`](../lab/tinyjepa.py):

```python
z0, z1 = encoder(frame_now), encoder(frame_next)
loss = mse(predictor(z0, action), z1) + 0.05 * sigreg(z0, z1)
loss.backward()
```

That really is the whole of the LeJEPA / LeWorldModel idea.

## The cheat: collapse

The network writes both the prediction and the answer. If the encoder outputs the *same* vector for every image, the prediction is always perfect. Loss: zero. Knowledge: zero.

LLMs cannot do this, because the correct next token is fixed by the data.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../assets/figures/collapse-guards-dark.svg">
  <img alt="Four families of protection against collapse" src="../assets/figures/collapse-guards-light.svg">
</picture>

### SIGReg in one picture

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../assets/figures/sigreg_idea-dark.svg">
  <img alt="SIGReg checks random shadows of the latent cloud" src="../assets/figures/sigreg_idea-light.svg">
</picture>

Testing whether a cloud in 192 dimensions is a round Gaussian is hard. Testing a one-dimensional shadow is easy. A theorem by Cramér and Wold says that if *every* shadow is a bell curve, the whole cloud is Gaussian. SIGReg checks about 1,000 random shadows per step. A collapsed cloud casts a spike, which is heavily penalised.

## See it happen

We trained the same mini world model four times on moving-dot images, changing only the guard. Run it yourself with [`lab/01_collapse.py`](../lab/01_collapse.py).

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../assets/figures/collapse-dark.svg">
  <img alt="Loss, spread and readability for four recipes" src="../assets/figures/collapse-light.svg">
</picture>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../assets/figures/collapse_clouds-dark.svg">
  <img alt="Latent clouds after training" src="../assets/figures/collapse_clouds-light.svg">
</picture>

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

## What does it choose to remember?

JEPA's promise is that it ignores irrelevant detail. We tested that. Each picture holds two dots: the **agent**, which responds to actions, and a larger **distractor**. The latent has only four numbers, so the model must choose. Run it with [`lab/02_what_it_keeps.py`](../lab/02_what_it_keeps.py).

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../assets/figures/keeps-dark.svg">
  <img alt="What each objective keeps" src="../assets/figures/keeps-light.svg">
</picture>

**When the distractor jumps at random,** both JEPAs keep the agent perfectly and drop the distractor completely. An autoencoder does the reverse: the distractor covers more pixels, so it gets the space.

**When the distractor stands still,** the result flips. A motionless object is trivially easy to predict, so the JEPAs keep *it*. The SIGReg model loses the agent entirely. The loss gives no warning.

**A surprise worth knowing.** The model that draws the next frame in pixels *also* ignored the random distractor in its latent. So the filtering comes from **predicting the future**, not from working in latent space as such. What the pixel model cannot avoid is the cost: it still needs a decoder, and it still pays a loss for a dot nobody could have predicted. "JEPA ignores noise and generative models do not" is too simple.

**The lesson for your own project:** JEPA filters by *predictability*. Static backgrounds, watermarks, a fixed camera's scenery and time stamps are all perfectly predictable. Researchers call this the [slow-features problem](https://arxiv.org/abs/2211.10831). Common remedies are to make the model guess the action (inverse dynamics), to use a bigger latent, or to choose training pairs in which the nuisance changes.

## A readable latent is not automatically a good map

We trained SIGReg world models that differ only in latent size, then used each one to plan ([`lab/03_plan.py`](../lab/03_plan.py)).

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../assets/figures/map_quality-dark.svg">
  <img alt="Probe quality and planning success for different latent sizes" src="../assets/figures/map_quality-light.svg">
</picture>

| Latent size | Linear probe R² | Is far in the latent also far in reality? (rank correlation) | Arrives, looking 1 step ahead | Arrives, looking 5 steps ahead |
|---|---|---|---|---|
| 2 | 0.52 | **0.70** | **91%** | **90%** |
| 3 | 0.61 | 0.68 | 71% | 81% |
| 8 | 0.60 | 0.35 | 39% | 59% |
| 16 | **0.99** | 0.31 | 35% | 74% |

*Three seeds, 100 trips each. Random moves arrive 16–20% of the time. The same planner with true physics arrives 100% of the time.*

**The usual test picks the wrong model.** The 16-number latent wins the linear probe easily and is among the worst at planning. Position is fully present in *every* one of these latents (a nearest-neighbour probe scores above 0.99). What differs is the *shape*. SIGReg asks for a round cloud in all 16 dimensions, but this world has only two, so the model crumples its map to fill the space. Straight-line distance on a crumpled map misleads the planner. Looking further ahead repairs part of the damage.

LeWorldModel's authors suspected the same effect in their simplest environment, and several late-2026 papers attack it ([chapter 9](09-drawbacks.md)). Our toy agrees with them, but it is a toy: do not conclude that real models should use two numbers.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../assets/figures/energy-dark.svg">
  <img alt="Energy landscape and planned trips" src="../assets/figures/energy-light.svg">
</picture>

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

**The mask is not a detail.** In I-JEPA, large multi-block masks gave 54.2% on the 1%-label ImageNet test. Random masks, the kind that suits pixel reconstruction, gave 17.6%. Random holes can be filled by copying texture from neighbours. Large holes force the model to think about objects.

**The target is not a detail either.** The same ViT-L trained to predict pixels scored 40.7%, against 66.9% when predicting latents.

## Stages of a real project

```mermaid
flowchart LR
    A["1. Pretrain encoder<br/>unlabelled video<br/><b>usually download this</b>"] --> B["2a. Train a small probe<br/>labels: hundreds to thousands"]
    A --> C["2b. Freeze encoder, train<br/>action predictor<br/>data: tens of hours with actions"]
    C --> D["3. Plan with CEM or MPC<br/>no more training"]
    B --> E["Classify, detect, anticipate"]
    F["Alternative: train a small world model<br/>end to end on your own recordings"] --> D
```

Next: [The family](05-family.md)
