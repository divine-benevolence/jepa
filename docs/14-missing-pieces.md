# 14. The missing pieces

> **Level: In practice** · about 8 min · You need: Chapters 1 to 3

What someone coming from LLMs usually does not know to ask.

## Ideas that explain the field

**1. The answer key is alive.** In an LLM the correct token never changes. In a JEPA the network writes both the prediction and the answer. Nearly every difficulty (collapse, EMA, SIGReg, odd loss curves) follows from this one fact.

**2. JEPA is a filter, and you choose the filter.** It keeps what can be predicted *from the pairs you show it*. Pairs of nearby frames keep slow things. Pairs with actions keep controllable things. **Choosing the pairs is the JEPA version of prompt engineering, and it happens before training.**

**3. The model is half of the system.** With LLMs the model is the product. Here the *planner* and the *cost function* do as much work as the network. A great world model with a poor planner fails.

**4. It is control engineering under a new name.** MPC, state estimation and system identification are decades old. A control engineer on the team is worth more than a second LLM engineer.

**5. Understanding and controlling need different data.** Passive video teaches how the world *looks and moves*. Only action data teaches what *you* can change.

## Neighbours to study alongside

| Approach | In one line | Look at it when |
|---|---|---|
| **DINOv2 / DINOv3** | Image features by self-distillation | You need image features. The baseline to beat |
| **Dreamer, TD-MPC2** | World models trained with rewards | You have a simulator and a reward |
| **Genie, Cosmos** | World models that generate video | You need to *see* the future, or create training data |
| **VLA models** (π0, OpenVLA) | Language-driven robot policies | You need instructions in words. JEPA's main rival in robotics |
| **DINO-WM** | JEPA-style planning on frozen DINOv2 features | You want a world model without training an encoder |
| **Critiques of World Models** | The best-argued opposing view | Before you commit |

## Questions to ask about your own project

1. Do we have a **physical or sensor** problem, or a text problem in disguise?
2. How many hours of **unlabelled** data do we own? How many come with **synchronised actions**?
3. What does a **wrong prediction cost** us? Is there a safe fallback?
4. What is our **time budget per decision**: 5 ms, 1 s or 1 minute?
5. Can a goal be shown as an **example picture or signal**? If it must be a sentence, we need a language model as well.
6. Does a **frozen V-JEPA 2 or DINOv3 plus a small head** already solve it? Try this first. It takes days, not months.
7. Is the **licence** of the weights compatible with our use?

## A four-week path

| Week | Do | You can then |
|---|---|---|
| **1. Intuition** | Read chapters 1–5. Run [`lab/01_collapse.py`](../lab/01_collapse.py). Break it on purpose: set the SIGReg weight to 0, then to 5 | Explain collapse on a whiteboard |
| **2. Use a real one** | Point [`lab/07_look_inside_vjepa2.py`](../lab/07_look_inside_vjepa2.py) at one of your own videos. Then extract features from 200 clips. Train a linear probe | Judge whether pretrained features fit your data |
| **3. World models** | Read chapters 6–9. Run [`lab/03_plan.py`](../lab/03_plan.py), then the LeWorldModel code on Push-T | Train a planner on one GPU |
| **4. Decide** | Compare against the simplest baseline. Measure latency on the target device. Write one page: go, wait or no | Give your company a grounded recommendation |

### Loading a pretrained model

```python
import torch
from transformers import AutoModel, AutoVideoProcessor

name = "facebook/vjepa2-vitl-fpc64-256"          # 326 M parameters, MIT licence
proc = AutoVideoProcessor.from_pretrained(name)
model = AutoModel.from_pretrained(name).eval()

video = torch.randint(0, 255, (16, 3, 256, 256), dtype=torch.uint8)   # replace with your 16 frames
with torch.inference_mode():
    z = model.get_vision_features(**proc(video, return_tensors="pt"))
print(z.shape)                                    # (1, 2048, 1024): 8 x 16 x 16 tokens
features = z.mean(1)                              # one vector per clip, ready for a linear probe
```

## Reading order for the papers

1. **[LeWorldModel](https://huggingface.co/papers/2603.19312)**. The clearest complete system. Start here.
2. **[I-JEPA](https://huggingface.co/papers/2301.08243)**. The original image version. Short.
3. **[LeJEPA](https://huggingface.co/papers/2511.08544)**. Sections 1, 4 and 5 first. The proofs can wait.
4. **[V-JEPA 2](https://huggingface.co/papers/2506.09985)**. Sections 2 to 4: scale, then robots.
5. **[What Drives Success in Physical Planning](https://huggingface.co/papers/2512.24497)**. Practical design choices.
6. **[H-JEPA](https://huggingface.co/papers/2610.06805)**. Where planning is heading.
7. **[Critiques of World Models](https://huggingface.co/papers/2507.05169)**. The other side.
8. **[LeCun 2022](https://openreview.net/forum?id=BZ5a1r-kVsf)**. The vision. Easier once you know the rest.

## Signs that would change the picture

- A JEPA controlling real robots on **long tasks from language**, reproduced by outsiders
- A JEPA beating a strong **VLA** baseline on equal data
- A text JEPA that beats next-token training **at scale**
- Independent confirmation, or a quiet end, of the [December 2026 claim](13-solved-jepa.md)
