# 5. The JEPA family

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../assets/figures/timeline-dark.svg">
  <img alt="Timeline of the JEPA family" src="../assets/figures/timeline-light.svg">
</picture>

## Five types worth telling apart

| Type | Predicts | Condition `z` | Examples | Good for |
|---|---|---|---|---|
| **Masked perception** | Hidden parts of the same input | Location | I-JEPA, V-JEPA 1 / 2 / 2.1, LeVJEPA | Understanding images and video |
| **Action-conditioned world model** | The next state | Action | V-JEPA 2-AC, DINO-WM, PLDM, LeWorldModel, RoboJEPA | Planning and control |
| **Hierarchical** | States at several timescales | Macro-actions | H-JEPA | Longer tasks |
| **Cross-modal** | One modality's latent from another | A text question | VL-JEPA | Video question answering, retrieval |
| **Training add-on for LLMs** | One view of a text from another | View type | LLM-JEPA, Semantic Tube Prediction | Fine-tuning, data efficiency |

## The main models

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

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../assets/figures/growth-dark.svg">
  <img alt="JEPA papers per quarter" src="../assets/figures/growth-light.svg">
</picture>

*Counted by title in Hugging Face's paper index on 29 December 2026, so this is a lower bound that shows the trend. The raw list is in [`assets/data/jepa_papers.csv`](../assets/data/jepa_papers.csv).*

**Watch out for names.** "T-JEPA" is used by at least two unrelated papers, and "D-JEPA" is ambiguous too. Always check the arXiv number.

Next: [Evaluation](06-evaluation.md)
