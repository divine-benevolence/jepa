---
title: "Architecture"
dek: "Operators, inputs, outputs, and the size of everything on the way through."
sum:
  - "A 16-frame clip of 256 by 256 pixels becomes 2,048 tokens. The encoder reads them all in one pass."
  - "The layers are those of an LLM. The wiring is different: every patch may look at every other patch."
  - "LeWorldModel keeps one vector of 192 numbers per frame. DINO-WM keeps a grid. Speed against detail."
  - "For use you need matrix products, softmax, normalisation, GELU and rotary positions. Any runtime has them."
near:
  - { u: "pytorch-essentials/", t: "PyTorch Essentials", w: "To write such a network yourself." }
  - { u: "vision/24_vision_transformers", t: "Vision: Transformers for pictures", w: "Patches, step by step." }
  - { u: "export/", t: "Export", w: "To take an encoder out of Python." }
quiz:
  - { q: "How many tokens does a 16-frame clip at 256 × 256 pixels become?", a: "8 time steps × 16 × 16 = 2,048." }
  - { q: "Why has a JEPA encoder no KV-cache?", a: "It processes the whole clip in one pass. There is no word-by-word loop that would reuse earlier results. (Streaming versions with causal attention are an exception.)" }
ten: |
  You cut a film into little cubes, like a cake. Every cube gets a number card. Then all the cubes sit in a circle and may ask each other questions: "Are you fox too?"

  After forty rounds of questions, every cube knows not only what it is, but what it belongs to.
try: "Cut a photo from a magazine into 16 squares and mix them up. How do you find out which ones belong next to each other?"
src: [vjepa2, ijepa, lewm, dinowm, intact, sadl]
---

<figure class="shot"><img src="assets/plates/anatomy.webp" alt="V-JEPA 2 with tensor shapes at every step" width="2400" height="1920" loading="lazy"><figcaption>V-JEPA 2 with tensor shapes at every step.</figcaption></figure>

## Follow the shapes

One 16-frame clip through V-JEPA 2 ViT-g at 256 px:

| Step | Operation | Shape afterwards |
|---|---|---|
| Input | Video clip | `16 × 256 × 256 × 3` |
| Patchify | 3-D convolution, kernel and stride `2×16×16` | `8 × 16 × 16 = 2,048` tokens × 1408 |
| Mask | Drop the tokens to be guessed | Only visible tokens remain |
| Encode | 40 transformer blocks | visible × 1408 |
| Project | Linear | visible × 384 |
| Ask | Append mask tokens holding the *positions* to guess | (visible + hidden) × 384 |
| Predict | 12 transformer blocks | hidden × 384 |
| Project back | Linear | hidden × 1408 |
| Compare | L1 distance to the target encoder's output | One number |

A 64-frame clip gives 8,192 tokens. Attention cost grows with the square of that, which is why long video is expensive ([chapter 11](11_devices.md)).

A token here is not a word. It is a 16 × 16 pixel tile lasting two frames.

<div class="lab" data-lab="tokens"></div>

<details class="walk" id="walk-vit" data-walk="vision/vit"><summary>ViT: an image becomes a sentence</summary></details>

## Operators inside a block

The table lists the operators. The picture shows the real difference to an LLM, which is who may look at whom.

<figure class="shot"><img src="assets/plates/attention.webp" alt="Operators in an LLM block, a JEPA encoder block and a world-model predictor block" width="2400" height="1218" loading="lazy"><figcaption>Operators in an LLM block, a JEPA encoder block and a world-model predictor block.</figcaption></figure>

| Operator | Where | Why it is there |
|---|---|---|
| **Conv3d / Conv2d patchify** | Input | Cuts the video into tubelets. One big matrix multiply |
| **LayerNorm** | Every block | Keeps activations in range |
| **Multi-head self-attention** | Every block | Patches exchange information. *No causal mask* in the encoder |
| **3-D RoPE** | V-JEPA 2 attention | Rotary positions split across time, height and width. V-JEPA 2 reports it stabilised its largest models |
| **MLP + GELU** | Every block | Per-token processing, about 4× wider inside |
| **AdaLN-zero** | LeWorldModel predictor | The action produces a scale and shift for each LayerNorm. It starts at zero, so actions fade in during training |
| **Block-causal attention** | V-JEPA 2-AC predictor | A frame sees all patches of itself and of earlier frames |
| **Attentive pooling (cross-attention)** | Evaluation heads | Turns 2,048 tokens into one answer |
| **BatchNorm projector** | LeWorldModel, H-JEPA | Needed because a final LayerNorm would block the collapse guard. Also the spot SADL identifies as a source of collapse |
| **EMA update** | Training only | `target = 0.99925 · target + 0.00075 · encoder` |
| **SIGReg** | Training only | Random projections, then sine and cosine statistics |

**For deployment this is good news.** At inference you need only matrix multiply, softmax, LayerNorm, GELU and a rotary embedding. Every common runtime supports these. There is no growing KV-cache in the encoder and no sampling loop.

<details class="walk" id="walk-attention" data-walk="lm/attention"><summary>Scaled dot-product attention with a causal mask</summary></details>

## Three concrete models

| | I-JEPA ViT-H/14 | V-JEPA 2 ViT-g | LeWorldModel |
|---|---|---|---|
| Input | One image, 224 px | 16 to 64 frames, 256 or 384 px | Short history of frames plus actions |
| Encoder | ViT-H, ~630 M params | ViT-g, ~1.0 B params | ViT-Tiny, ~5 M params |
| Latent | Grid of patches × 1280 | Grid of tubelets × 1408 | **One 192-number vector per frame** |
| Predictor | Narrow ViT, 12 blocks, width 384 | ViT-S-like, 12 blocks, width 384 | Transformer, 6 blocks, 16 heads, ~10 M params |
| Condition `z` | Positions of hidden blocks | Positions of hidden tubelets | Action, through AdaLN |
| Collapse guard | EMA + stop-gradient | EMA + stop-gradient | SIGReg |
| You use it to | Classify, count, transfer | Understand video, anticipate actions | Plan actions |

**One vector or a grid?** This choice matters more than it looks. LeWorldModel's single vector uses about 200× fewer tokens than DINO-WM's patch grid, which is where most of its planning speed comes from. The price is fine detail: its own decoder visualisations lose the angle of the robot gripper.

## Adding actions: V-JEPA 2-AC

1. Freeze the V-JEPA 2 encoder. Encode each frame to a `16 × 16 × 1408` grid.
2. Interleave three kinds of token for each time step: action (7 numbers), arm state (7 numbers), and image patches.
3. Run a new ~300 M-parameter predictor (24 layers, 16 heads, width 1024) with block-causal attention.
4. Train on two losses: predict the next frame (teacher forcing), and predict two steps ahead from its own output (rollout).

The 7 numbers are 3 for position, 3 for rotation and 1 for the gripper.

## Using it to act

<figure class="shot"><img src="assets/plates/planning.gif" alt="A trained mini JEPA imagining futures and choosing one" width="1050" height="590" loading="lazy"><figcaption>A trained mini JEPA imagining futures and choosing one.</figcaption></figure>

The model never outputs "the answer". It scores imagined futures, and a search picks the best one. That is a topic of its own: [chapter 8](08_planning.md).

Read the 200 lines of [`lab/tinyjepa.py`](https://github.com/divine-benevolence/jepa/blob/main/lab/tinyjepa.py) next. It contains a complete, working version of everything on this page.
