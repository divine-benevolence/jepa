# 3. JEPA versus LLMs

> **Level: Beginner** · about 8 min · You need: Some idea of how LLMs work

You already have a strong mental model of LLMs. This chapter translates it, then lists the places where the translation breaks.

![What an LLM predicts versus what a JEPA predicts](../assets/plates/compare.webp)

## Side by side

| Question | LLM | JEPA |
|---|---|---|
| What goes in? | Tokens from a fixed vocabulary | Image patches, video cubes, sensor data, sometimes actions |
| What comes out? | A probability for every token | A latent vector, or a grid of them |
| What is the loss? | Cross-entropy against the true token | Distance between predicted and actual latent |
| Who defines the right answer? | The data. Fixed forever | The network itself, and it moves during training |
| Can the loss be cheated? | No | **Yes: output a constant.** This is collapse |
| Does a lower loss mean a better model? | Mostly | **Not by itself** |
| How is it used? | Sample tokens in a loop | Read the latent with a small head, or search over actions |
| Randomness at inference | Temperature, top-p | Usually none in the model. The *planner* samples |
| How do you state a task? | Write a prompt | Give a goal image, train a small head, or define a cost |
| What costs the most at inference? | Tokens generated × model size | Encoder passes, plus planner samples × steps |
| Failure you will see | Confident false statements | Imagined futures drift from reality, or the planner exploits model errors |
| Typical open model size | 1 B to 1 T parameters | 5 M to 2 B parameters |

## Seven LLM instincts to unlearn

**1. "Just prompt it."** There is no instruction interface. V-JEPA 2-AC is told what to do with a *picture of the finished task*.

**2. "Loss went down, so it is learning."** In [our own lab run](05-training.md#see-it-happen), the broken model had the *best* prediction loss of all four, by more than ten times.

**3. "It outputs something I can read."** A latent is meaningless until you attach a probe, a decoder or a planner. Plan for that extra piece in every project.

**4. "Inference is one pass."** Understanding is one pass. *Acting* is a search. LeWorldModel's planner imagines 300 candidate plans for up to 30 rounds: 9,000 imagined futures for one decision.

**5. "Bigger is better."** LeWorldModel reaches strong results on its benchmarks with 15 M parameters. For JEPA scaling laws, the first systematic studies only appeared in late 2026.

**6. "Fine-tune the whole thing."** The normal pattern is to *freeze* the encoder and train something small on top: a probe, or an action-conditioned predictor. V-JEPA 2-AC did this with 62 hours of robot video.

**7. "Data is text from the internet."** For understanding, unlabelled video is enough. For control you need *actions* recorded alongside the video, and that is scarce.

## So is it really "vastly different"?

Yes in **what is predicted, how it fails and how it is used**. No in **hardware, layers and tooling**: it is still transformers, AdamW, PyTorch and GPUs. An engineer who can train a small ViT can train a small JEPA in an afternoon.

The two camps are also closer than the headlines suggest:

- **VL-JEPA** builds its predictor from the last 8 layers of Llama-3.2-1B.
- **V-JEPA 2** was connected to an 8 B-class language model to answer questions about videos.
- **LLM-JEPA** and **Semantic Tube Prediction** add a JEPA-style term to ordinary LLM training.
- Balestriero and LeCun [argue](https://huggingface.co/papers/2610.39302) that next-token prediction *is* a JEPA, only one with poorly chosen pairs.

## When would you pick which?

| Your problem | Start with | Why |
|---|---|---|
| Text, code, documents, dialogue | LLM | Language is already symbolic. JEPA for text is unproven |
| Video search, action recognition, monitoring | V-JEPA 2 / 2.1 frozen encoder plus a small head | Strong motion understanding, small, runs locally |
| Robot or machine control from cameras | JEPA world model plus planner, compared with a VLA model | Can plan without rewards |
| Industrial sensors, ECG, satellite data | Domain JEPA trained on your own unlabelled data | LeJEPA beat much larger general models on galaxy images this way |
| Producing images or video | Diffusion or autoregressive generator | JEPA does not generate |
| "Explain this video in words" | A vision-language model | VL-JEPA is promising, but it is early |

## Check yourself

<details><summary>1. Your JEPA's loss falls very quickly to almost zero. Good news?</summary>

Probably not. It is the typical sign of collapse. Check the spread of the latents.
</details>

<details><summary>2. How do you tell V-JEPA 2-AC what to do?</summary>

Show it a picture of the finished task. It has no text prompt.
</details>

Next: [Architecture and operators](04-architecture.md)
