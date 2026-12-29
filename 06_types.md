---
title: "Every type of JEPA"
dek: "Eight types, from the simplest to the hardest, all explained the same way."
sum:
  - "For every type ask five things: what goes in, what is hidden, what is predicted, what stops the cheating, and what you do with it."
  - "I-JEPA hides blocks of a picture. V-JEPA hides tubes through time. V-JEPA 2-AC predicts what an action will do."
  - "LeWorldModel learns to see and to act together, with 15 million parameters on one graphics card."
  - "To understand video, start with a frozen V-JEPA 2. For one fixed setup with actions, start with LeWorldModel."
near:
  - { u: "vision/35_self_supervised_learning", t: "Vision: Self-supervised learning", w: "Other ways to learn from pictures without labels." }
  - { u: "reinforcement-learning/", t: "Reinforcement Learning", w: "World models with rewards." }
  - { u: "agents/", t: "Agents", w: "Acting with language instead." }
quiz:
  - { q: "Why does V-JEPA hide the same region in every frame?", a: "If a region were visible one frame earlier, the model could copy it. Little moves in a tenth of a second. Hiding a tube through time forces it to understand the scene." }
  - { q: "Types D and E both predict the next state from an action. What is the main difference?", a: "Type D freezes a large pretrained encoder and trains only the predictor. Type E's end-to-end versions learn the encoder too, from pixels, so they need a collapse guard. (DINO-WM is the exception: it freezes its encoder.)" }
  - { q: "Your factory camera never moves and you want to spot unusual machine behaviour. Which type?", a: "Start with type B, frozen, plus a small head. If you also log control signals, type E can predict the next state. A large prediction error is then your alarm." }
ten: |
  There is a whole family. The oldest guesses what is under a sticker on a photo. Her brother guesses what is under a sticker on a film. A cousin guesses what happens when you push something.

  They all play the same game: something is hidden, and you say what it means. Only the hiding place is different.
try: "Invent a ninth member of the family. What does it look at, and what is hidden from it?"
src: [chelsea, ijepa, vjepa1, vjepa2, vjepa21, lejepa, levjepa, dinowm, pldm, lewm, hjepa, vljepa, llmjepa, stp, robojepa]
---

This chapter goes from the simplest JEPA to the hardest. Each type answers the same five questions, so you can compare them directly:

**What goes in? What is hidden? What is predicted? What stops the cheating? What do you do with it?**

| | Type | New idea added | Difficulty |
|---|---|---|---|
| **A** | [I-JEPA](#type-a-i-jepa-fill-in-the-missing-part-of-a-picture) | Predict hidden blocks of an image | ●○○○ |
| **B** | [V-JEPA](#type-b-v-jepa-the-same-idea-with-time) | Add time | ●○○○ |
| **C** | [LeJEPA and LeVJEPA](#type-c-lejepa-and-levjepa-throw-away-the-tricks) | Remove the teacher, the predictor and the masks | ●●○○ |
| **D** | [Action-conditioned](#type-d-v-jepa-2-ac-add-actions) | Add "what if I do this?" | ●●○○ |
| **E** | [Small end-to-end world models](#type-e-dino-wm-pldm-and-leworldmodel-small-world-models) | Learn seeing and acting together | ●●●○ |
| **F** | [Hierarchical](#type-f-h-jepa-several-clocks-at-once) | Several timescales | ●●●● |
| **G** | [Cross-modal](#type-g-vl-jepa-from-video-to-the-meaning-of-an-answer) | Predict from one kind of data to another | ●●●○ |
| **H** | [JEPA inside an LLM](#type-h-jepa-as-a-helper-inside-an-llm) | A second loss for language models | ●●●○ |

---

## Type A. I-JEPA: fill in the missing part of a picture

<figure class="shot"><img src="assets/plates/type-a.webp" alt="I-JEPA: the visible context, the hidden blocks and the prediction" width="2400" height="864" loading="lazy"><figcaption>I-JEPA: the visible context, the hidden blocks and the prediction.</figcaption></figure>

- **In:** one image, cut into 14 × 14 or 16 × 16 pixel tiles.
- **Hidden:** four blocks, each 15–20% of the image. The context is one large block (85–100%) with the hidden parts cut out.
- **Predicted:** the latent of every hidden tile. The predictor is told only *where* the tile is.
- **Guard:** a slow teacher (EMA) plus stop-gradient.
- **Use:** freeze it, add a small head, and classify, count or estimate depth.

```python
ctx    = encoder(image[visible])                  # never sees the hidden tiles
target = teacher(image)[hidden].detach()          # the teacher sees everything
loss   = l2(predictor(ctx, positions=hidden), target)
```

**Why it works.** To say what belongs in a hidden block behind the cat's ear, you must have understood "cat". Copying nearby texture is not enough, because the holes are large.

**Subtle point.** The target is masked at the *output* of the teacher, not the input. The teacher looks at the whole picture first, so each target tile already "knows" its context. The authors call this crucial.

**Limit.** Still images only. No time and no actions.

---

<div class="lab" data-lab="masker"></div>

---

## Type B. V-JEPA: the same idea with time

<figure class="shot"><img src="assets/plates/type-b.webp" alt="V-JEPA: tubes hidden through space and time" width="2400" height="906" loading="lazy"><figcaption>V-JEPA: tubes hidden through space and time.</figcaption></figure>

- **In:** a clip of 16 to 64 frames, cut into small space-time cubes (2 frames × 16 × 16 pixels).
- **Hidden:** the same region in *every* frame, so that the model cannot peek at the previous moment. V-JEPA uses two mask types: 8 blocks covering 15% of each frame, and 2 blocks covering 70%.
- **Predicted:** the latents of all hidden cubes.
- **Guard:** slow teacher (EMA).
- **Use:** motion understanding, action anticipation, video search.

**Three generations:**

| | V-JEPA (2024) | V-JEPA 2 (2025) | V-JEPA 2.1 (2026) |
|---|---|---|---|
| Data | 2 M videos | 22 M videos | 163 M images and videos |
| Largest model | ViT-H, ~630 M | ViT-g, 1 B | ViT-G, 2 B |
| New trick | Predicting features is enough on its own | Scale, 3-D rotary positions, growing resolution | Loss on *visible* tiles too, and at several depths |
| Fixes | – | Weak on long clips | Noisy per-tile features |

You can see that last fix coming: our own look inside V-JEPA 2 in [chapter 2](02_what_a_jepa_sees.md) needed heavy smoothing to become readable.

**Limit.** It understands video but has no idea what *you* could do about it.

---

## Type C. LeJEPA and LeVJEPA: throw away the tricks

<figure class="shot"><img src="assets/plates/type-c.webp" alt="LeJEPA: several views, one encoder, one round cloud" width="2400" height="956" loading="lazy"><figcaption>LeJEPA: several views, one encoder, one round cloud.</figcaption></figure>

- **In:** several views of the same image or clip (crops, or random subsets of tiles).
- **Hidden:** nothing explicitly. Each small view must predict the latent of the full view.
- **Guard:** SIGReg, with one weight to tune.
- **Gone:** the teacher, stop-gradient, the separate predictor and the schedules.

```python
z    = encoder(views)                             # views x batch x dim, one network
loss = ((z - z.mean(0))**2).mean() + lam * sigreg(z)
```

**Why it matters.** The training loss becomes meaningful: it tracks downstream accuracy, so you can pick a model without labels. It is also cheaper. LeVJEPA reports matching or beating V-JEPA 2 at equal size with 5.6 to 20.8 times less pretraining compute.

**Limit.** It assumes that a round Gaussian is the right shape. That is contested ([chapter 9](09_theory.md)).

*Is it still a "predictive" architecture without a predictor? The authors say yes: with symmetric views, the best prediction of one view's latent is simply the other's. Some people would file it under joint-embedding methods instead.*

---

## Type D. V-JEPA 2-AC: add actions

<figure class="shot"><img src="assets/plates/type-d.webp" alt="V-JEPA 2-AC: frozen eyes, a new predictor that takes actions" width="2400" height="932" loading="lazy"><figcaption>V-JEPA 2-AC: frozen eyes, a new predictor that takes actions.</figcaption></figure>

- **In:** current frame, robot arm state, and the action about to be taken.
- **Hidden:** the next frame.
- **Predicted:** the full 16 × 16 grid of latents for the next frame.
- **Guard:** the encoder is *frozen*, so it cannot collapse.
- **Use:** give it a goal picture, search for actions whose imagined result matches ([chapter 8](08_planning.md)).

```python
z = frozen_vjepa2(frames)                         # no learning here
one_step = l1(predictor(z[:-1], actions, states), z[1:])
two_step = l1(rollout(predictor, z[0], actions[:2]), z[2])
loss = one_step + two_step
```

**Why it matters.** Learning to see used over a million hours of video. Learning to act used 62 hours. Splitting the two is what makes robot data affordable.

**Limit.** Whatever the frozen encoder ignores, the planner can never use. It takes 16 seconds per action.

---

## Type E. DINO-WM, PLDM and LeWorldModel: small world models

<figure class="shot"><img src="assets/plates/type-e.webp" alt="Three recipes for a compact world model" width="2400" height="976" loading="lazy"><figcaption>Three recipes for a compact world model.</figcaption></figure>

All three learn "state + action → next state" from recordings without rewards. They differ in how they avoid collapse:

| | Encoder | State | Guard | Trade-off |
|---|---|---|---|---|
| **DINO-WM** | Frozen DINOv2 | Grid of patches | Frozen | Rich detail, slow planning |
| **PLDM** | Learned | Compact | VICReg terms + guess-the-action | End-to-end, but 6 loss weights to tune |
| **LeWorldModel** | Learned | **One vector of 192 numbers** | SIGReg | Fast and simple, loses fine detail |

```python
z    = encoder(frames)                            # learned from scratch, from pixels
loss = mse(predictor(z[:-1], actions), z[1:]) + 0.1 * sigreg(z)
```

**Why it matters.** This is the class you can train yourself: 15 M parameters, one GPU, a few hours. Our [lab](https://github.com/divine-benevolence/jepa/tree/main/lab) is a miniature of LeWorldModel.

**Limit.** Each model knows one environment. A single frame also hides speed, so fast dynamics are a blind spot.

---

## Type F. H-JEPA: several clocks at once

<figure class="shot"><img src="assets/plates/hierarchy.webp" alt="H-JEPA plans a route first, then the steps" width="2400" height="1894" loading="lazy"><figcaption>H-JEPA plans a route first, then the steps.</figcaption></figure>

- **In:** the same recordings as type E.
- **New:** a stack of JEPAs. Level 1 predicts the next moment. Level 2 takes level 1's latents, skips ahead, and predicts further. Each level has its own latent space and its own SIGReg.
- **Use:** plan top-down. The top level's first predicted state becomes the goal of the level below.

**Why it matters.** Far ahead, leg positions are unpredictable but the route is not. Higher levels automatically drop what cannot be predicted at their distance. In Visual AntMaze the top level forgets leg pose and keeps position, and success rises from 18% to 73%.

**Limit.** Time strides are fixed by hand. The evidence is mostly from simulators.

---

## Type G. VL-JEPA: from video to the *meaning* of an answer

<figure class="shot"><img src="assets/plates/type-g.webp" alt="VL-JEPA predicts the embedding of the answer, not its words" width="2400" height="920" loading="lazy"><figcaption>VL-JEPA predicts the embedding of the answer, not its words.</figcaption></figure>

- **In:** a video and a question.
- **Predicted:** the embedding of the *answer text*, as one vector. Not the words.
- **Parts:** frozen V-JEPA 2 as eyes, 8 layers of Llama 3.2 as predictor, EmbeddingGemma as answer encoder. A small decoder writes words only when needed.
- **Guard:** contrastive loss (InfoNCE): the right answer must be closer than the others in the batch.
- **Use:** live video. Watch the answer vector and call the decoder only when it changes, about 2.85 times less often for the same quality.

**Why it matters.** "The lamp is off" and "the room goes dark" share no words but mean the same. A token loss treats them as different answers. An embedding loss does not. In a matched comparison it beat a standard vision-language model with half the trainable parameters.

**Limit.** Tested on perception questions. Not shown for multi-step reasoning.

---

## Type H. JEPA as a helper inside an LLM

<figure class="shot"><img src="assets/plates/type-h.webp" alt="A JEPA term added next to next-token prediction" width="2400" height="808" loading="lazy"><figcaption>A JEPA term added next to next-token prediction.</figcaption></figure>

The model stays an ordinary LLM and keeps its next-token loss. A second term is added:

| | Extra term | Reported result |
|---|---|---|
| **LLM-JEPA** | From the latent of a *description*, predict the latent of the matching *code* | Better fine-tuning on several datasets |
| **Semantic Tube Prediction** | Keep the hidden states on a smooth, nearly straight path through the sentence | Matches a baseline with 16× less data on one synthetic dataset |

```python
loss = next_token_loss(llm, text) + lam * distance(predict(h_description), h_code)
```

**Limit.** The evidence conflicts. An independent audit of 22 such add-ons found none that survived statistical correction ([chapter 10](10_drawbacks.md)).

---

## Which type do I need?

<div class="lab" data-lab="chooser"></div>

## The family as a whole

<figure class="shot"><img src="assets/plates/timeline.webp" alt="Timeline of the JEPA family" width="2400" height="1534" loading="lazy"><figcaption>Timeline of the JEPA family.</figcaption></figure>

## The main models in numbers

| Model | Date | Size | Data | What it showed |
|---|---|---|---|---|
| [I-JEPA](https://huggingface.co/papers/2301.08243) | Jan 2023 | ViT-B to ViT-g | ImageNet-1k / 22k | Strong image features without hand-made augmentations. ViT-H/14: 79.3% linear probe on ImageNet, trained in under 72 h on 16 A100s |
| [V-JEPA](https://huggingface.co/papers/2404.08471) | Feb 2024 | ViT-L, ViT-H | 2 M videos | Feature prediction alone is enough to learn from video |
| [V-JEPA 2](https://huggingface.co/papers/2506.09985) | Jun 2025 | 300 M to 1 B | 22 M videos, over 1 M hours | 77.3% on Something-Something v2. Zero-shot robot pick-and-place with the AC version |
| [LeJEPA](https://huggingface.co/papers/2511.08544) | Nov 2025 | Tested on 60+ architectures, up to 1.8 B | ImageNet and others | SIGReg: one loss weight, no teacher. ViT-H/14: 79% linear probe |
| [VL-JEPA](https://huggingface.co/papers/2512.10942) | Dec 2025 | 1.6 B | Images and video with captions | Predicts the *embedding* of the answer. Half the trainable parameters of a matched VLM |
| [V-JEPA 2.1](https://huggingface.co/papers/2603.14482) | Mar 2026 | 80 M to 2 B | 163 M images and videos | Sharp per-patch features. +20% real-robot grasp success over V-JEPA 2-AC |
| [LeWorldModel](https://huggingface.co/papers/2603.19312) | Mar 2026 | 15 M | Task recordings, 10,000–20,000 episodes | Trains from raw pixels on one GPU in a few hours. Plans up to 48× faster than DINO-WM |
| [LeVJEPA](https://huggingface.co/papers/2608.27395) | Aug 2026 | ViT-S/B/L | Video | Matches or beats V-JEPA 2 at the same size with 5.6–20.8× less pretraining compute |
| [H-JEPA](https://huggingface.co/papers/2610.06805) | Oct 2026 | Stacked small models | Simulators, DROID robot video | Visual AntMaze: 18% → 73% success with three levels |
| [RoboJEPA](https://huggingface.co/papers/2610.10515) | Oct 2026 | A scaling series | 12 robot bodies | Robot planning improves predictably with compute |

A useful way to read this table: until late 2025 the line was *bigger encoder, more video, EMA teacher*. From LeJEPA onwards a second line appeared: *small, end-to-end, one regulariser*.

## Spread across domains

There is now a JEPA for almost every data type. These titles are all on arXiv:

| Domain | Examples |
|---|---|
| Audio and music | A-JEPA, Audio-JEPA, WavJEPA, Stem-JEPA, Music-JEPA |
| Medicine | EchoJEPA (heart ultrasound), RadJEPA, US-JEPA, Brain-JEPA, EEG-JEPA, CGM-JEPA (glucose) |
| 3-D and driving | Point-JEPA, 3D-JEPA, AD-L-JEPA, Drive-JEPA, Auto-JEPA |
| Robotics | ACT-JEPA, VLA-JEPA, Tactile-JEPA, SkyJEPA (drones), JEPLO (legged robots) |
| Science | HEP-JEPA (particle physics), Cell-JEPA, ProteinJEPA, JEPA-DNA, PDE-JEPA |
| Tables, time series, software | T-JEPA, Phys-JEPA, ERP-JEPA, GUI-JEPA |

<figure class="shot"><img src="assets/figures/growth.svg" alt="JEPA papers per quarter" width="648" height="245" loading="lazy"><figcaption>JEPA papers per quarter.</figcaption></figure>

*Counted by title in Hugging Face's paper index on 29 December 2026, so this is a lower bound that shows the trend. The raw list is in [`assets/data/jepa_papers.csv`](https://github.com/divine-benevolence/jepa/blob/main/assets/data/jepa_papers.csv).*

**Watch out for names.** "T-JEPA" is used by at least two unrelated papers, and "D-JEPA" is ambiguous too. Always check the arXiv number.
