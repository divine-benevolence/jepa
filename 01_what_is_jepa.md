---
title: "What JEPA is"
dek: "A way to train networks: predict what a hidden or future thing means, not what it looks like."
sum:
  - "**JEPA** stands for Joint-Embedding Predictive Architecture. It is a recipe for training, not a model you can download."
  - "It has four parts: an encoder, a predictor, a target, and a guard against cheating."
  - "A **latent** is the network's own description of its input: a list of numbers. A JEPA predicts latents."
  - "Most JEPAs have no text and draw no pictures. They describe, and something else reads the description."
near:
  - { u: "vision/24_vision_transformers", t: "Vision: Transformers for pictures", w: "The network inside nearly every JEPA." }
  - { u: "reinforcement-learning/", t: "Reinforcement Learning", w: "The other road to machines that act." }
  - { u: "machine-learning/", t: "Machine Learning", w: "If learning from data is new to you." }
quiz:
  - { q: "In one sentence, what does a JEPA predict?", a: "The network's own description (latent) of something hidden or future, never the raw pixels or words." }
  - { q: "Is JEPA a competitor to the transformer?", a: "No. A transformer is a type of network. JEPA is a way to train one. Most JEPAs *are* transformers." }
ten: |
  Your friend throws a ball behind a wall. You cannot see it any more, but you know it will come out on the other side, lower and faster.

  You did not paint a picture in your head with every brick of the wall. You only kept the important part: a ball, flying, coming down. A JEPA is a computer that practises exactly this.
try: "Watch somebody pour a glass of water and look away just before it is full. Say in five words what happens next. Which things did you leave out?"
src: [lecun-2022, ijepa, vjepa2, lewm]
---

**JEPA (Joint-Embedding Predictive Architecture) is a way of training neural networks. The network learns by predicting the *meaning* of a missing or future piece of the world, instead of predicting the raw data.**

Yann LeCun proposed it in his June 2022 position paper, [*A Path Towards Autonomous Machine Intelligence*](https://openreview.net/forum?id=BZ5a1r-kVsf).

## The idea in one example

A ball rolls off a table. What happens next?

- A **video generator** must paint every pixel of the next frame: the ball, the wood grain, the shadows, the camera noise. Most of that is unpredictable or irrelevant.
- A **JEPA** only has to say "the ball will be lower and moving faster". It learns its own internal language for "ball", "lower" and "faster", and is scored in that language.

<figure class="shot"><img src="assets/plates/families.webp" alt="Three ways to learn without labels" width="2400" height="1624" loading="lazy"><figcaption>Three ways to learn without labels.</figcaption></figure>

<div class="lab" data-lab="keepit"></div>

## Is it a model, or a technology?

It is an **architecture plus a training recipe**, on the same level as "autoregressive language model". You do not download "JEPA". You download a specific model trained this way, just as you download Llama and not "autoregression".

| Level | LLM world | JEPA world |
|---|---|---|
| Principle | Predict the next token | Predict the next latent state |
| Building block | Transformer | Transformer too (usually a ViT) |
| Trained model | Llama, Qwen, Claude | V-JEPA 2, LeWorldModel, I-JEPA |
| Product | Chat assistant, coding agent | Nothing mainstream yet |

## The four parts

| Part | Job | LLM equivalent |
|---|---|---|
| **Encoder** | Turns an image, clip or sensor reading into a latent (a list of numbers) | Token embedding plus most of the network |
| **Predictor** | Takes a latent and a condition `z` and outputs the predicted latent of the target | The output head, except it outputs a state and not a word |
| **Target encoder** | Produces the "right answer" latent. Often a slow copy of the encoder | The tokenizer: it defines what an answer looks like |
| **Collapse guard** | Stops the network from cheating (see [chapter 5](05_training.md)) | Not needed: token targets are fixed |

The condition `z` is what makes it *predictive* and not just *similar*. In images `z` is a location ("what is in this block?"). In robots it is an action ("what if I push left?").

## Three words you will meet constantly

**Latent (embedding, representation).** The network's internal description of an input. In LeWorldModel a whole camera frame becomes 192 numbers.

**World model.** Any model that answers "if I do *this*, what will the world look like?". JEPA is one way to build one. Others generate video (Genie, Cosmos) or use rewards (Dreamer). Not every JEPA is a world model: I-JEPA only understands still images.

**Energy.** A single number for how badly two things fit together. In JEPA, energy is the distance between the predicted latent and the actual one. Low energy means "this makes sense". Unlike a probability, energies need not add up to 1, so the model never has to list every possible future.

## Where JEPA sits in LeCun's bigger plan

The 2022 paper describes a full agent with six modules: a configurator, perception, a **world model**, a cost, an actor and a short-term memory. JEPA is the proposal for the *world model* module only. When someone says "JEPA will replace LLMs", they usually mean this whole agent, most of which has not been built.

## What JEPA is not

- **Not a chatbot.** Most JEPAs have no text input or output at all.
- **Not a generator.** It cannot draw the future it imagines. Papers that show pictures trained a separate decoder afterwards, just for viewing.
- **Not a new network type.** The layers are ordinary transformer layers ([chapter 4](04_architecture.md)).
- **Not a finished technology.** See [chapter 12](12_state_of_the_art.md) for what works today.
