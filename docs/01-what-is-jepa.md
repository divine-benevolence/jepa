# 1. What JEPA is

> **Level: Beginner** · about 6 min · You need: nothing

**JEPA (Joint-Embedding Predictive Architecture) is a way of training neural networks. The network learns by predicting the *meaning* of a missing or future piece of the world, instead of predicting the raw data.**

Yann LeCun proposed it in his June 2022 position paper, [*A Path Towards Autonomous Machine Intelligence*](https://openreview.net/forum?id=BZ5a1r-kVsf).

## The idea in one example

A ball rolls off a table. What happens next?

- A **video generator** must paint every pixel of the next frame: the ball, the wood grain, the shadows, the camera noise. Most of that is unpredictable or irrelevant.
- A **JEPA** only has to say "the ball will be lower and moving faster". It learns its own internal language for "ball", "lower" and "faster", and is scored in that language.

![Three ways to learn without labels](../assets/plates/families.webp)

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
| **Collapse guard** | Stops the network from cheating (see [chapter 5](05-training.md)) | Not needed: token targets are fixed |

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
- **Not a new network type.** The layers are ordinary transformer layers ([chapter 4](04-architecture.md)).
- **Not a finished technology.** See [chapter 12](12-state-and-labs.md) for what works today.

## Check yourself

<details><summary>1. In one sentence, what does a JEPA predict?</summary>

The network's own description (latent) of something hidden or future, never the raw pixels or words.
</details>

<details><summary>2. Is JEPA a competitor to the transformer?</summary>

No. A transformer is a type of network. JEPA is a way to train one. Most JEPAs *are* transformers.
</details>

Next: [What a real JEPA sees](02-what-a-jepa-sees.md)
