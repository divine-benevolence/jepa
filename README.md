# JEPA 101: from zero to expert

**Read it on the site: [divine-benevolence.github.io/jepa](https://divine-benevolence.github.io/jepa/)**, with 18 live labs, search, and a model that plans in your browser.

![A fox pounces. Left: the video. Middle: what V-JEPA 2 stores. Right: where a tiny detector reading the model sees a fox](assets/plates/pounce.gif)

*Real output. Left: the video. Middle: how Meta's V-JEPA 2 describes each part of it, shown as colours. Right: one linear layer reading that description. It studied only the standing fox, then followed the leap on its own.*

**JEPA (Joint-Embedding Predictive Architecture) trains a neural network to predict what something *means*, not what it looks like.** An LLM learns by guessing the next word. A JEPA learns by guessing the next *state of the world*, in a private language of numbers that it invents while training.

This repository takes you from "what is that?" to the open research questions. It includes a lab where you train small JEPAs on an ordinary computer.

![Three kinds of AI answer the same question](assets/plates/compare.webp)

## Your route

![Fourteen chapters in four levels](assets/plates/path.webp)

| Level | Chapter | You will be able to |
|---|---|---|
| **Beginner** | [1. What JEPA is](01_what_is_jepa.md) | Explain it to a colleague |
| | [2. What a real JEPA sees](02_what_a_jepa_sees.md) | Read a feature map without being fooled |
| | [3. JEPA versus LLMs](03_jepa_vs_llm.md) | Drop seven LLM habits that mislead you |
| **Intermediate** | [4. Architecture](04_architecture.md) | Follow a clip through the network, shape by shape |
| | [5. Training](05_training.md) | Recognise collapse and prevent it |
| | [6. Every type of JEPA](06_types.md) | Tell eight types apart and choose one |
| | [7. Evaluation](07_evaluation.md) | Judge a published result |
| **Advanced** | [8. Planning](08_planning.md) | Turn a world model into decisions |
| | [9. Theory](09_theory.md) | Say why it works, and where it cannot |
| | [10. Drawbacks](10_drawbacks.md) | Name the limits before they surprise you |
| **In practice** | [11. Devices](11_devices.md) | Pick a model for your hardware |
| | [12. State of the art](12_state_of_the_art.md) | Know who does what, and what LeCun argues |
| | [13. The "solved JEPA" claim](13_solved.md) | Separate the news from the noise |
| | [14. The missing pieces](14_missing_pieces.md) | Plan your first project |

Each chapter states its level and ends with questions to check yourself. Stuck on a word? See the [glossary](https://divine-benevolence.github.io/jepa/glossary.html). Doubt a claim? See the [sources](https://divine-benevolence.github.io/jepa/sources.html).

## The short answers

| Question | Answer |
|---|---|
| **What is it?** | An architecture plus a training recipe, like "autoregressive language model". Not a single model |
| **What does it bring?** | It learns from unlabelled video, ignores much unpredictable detail, stays small, and can plan by imagining outcomes |
| **How is it different from an LLM?** | It predicts vectors, not tokens. No prompt, no text output, and its training can cheat |
| **What does it run on?** | Useful models start at 24 MB. The largest open encoder has 2 billion parameters. Most run on a laptop |
| **How far along is it?** | Usable for understanding video. Promising for robots. Unproven for language |
| **Did someone solve it?** | A PhD student said so on 13 December 2026. No paper, code or weights had been found by 29 December |

## Three ideas worth the visit

### 1. The model grades its own exam

It writes both the prediction and the right answer, so the easiest perfect score comes from learning nothing. Watch the red model shrink to a point while its loss beats all the others:

![Four recipes during training](assets/plates/collapse.gif)

### 2. It acts by imagining

A trained mini JEPA looks, imagines many futures, takes one step towards the best, and looks again. It was never told what a goal is.

![A mini JEPA planning a route](assets/plates/planning.gif)

### 3. It can learn not to see

Show a JEPA something that cannot be predicted, and it may erase it from its view of the world. That is its greatest strength and its greatest danger.

![Two world models asked to imagine a coin flip](assets/plates/two-futures.webp)

All three come from the [lab](lab) in this repository. You can rerun them.

## Try it yourself

**No installation:** download [`explorer/index.html`](explorer/index.html) and open it. A trained JEPA runs in your browser while you drag its goal around.

**On your computer, no GPU needed:**

```bash
pip install -r lab/requirements.txt
python lab/01_collapse.py                 # watch a JEPA cheat, then stop it
python lab/03_plan.py open 3 0            # train a world model and plan with it
python lab/06_two_futures.py              # ask it to imagine a coin flip
python lab/04_device_bench.py             # will it run on this machine?
```

**On your own video, with the real V-JEPA 2:**

```bash
pip install transformers opencv-python-headless
python lab/07_look_inside_vjepa2.py your_clip.mp4 --out look.npz
```

More experiments are in the [lab guide](lab/README.md).

## What is in here

```
*.md        the chapters, published as a website with Jekyll
_data/      navigation, glossary and sources
lab/        small JEPAs you can train, a look inside a real one, raw results
explorer/   one page with a live model, works without the site
assets/     figures, animations, labs, and the scripts that make them
tools/      checks for the site
```

*Written in December 2026. This field moves monthly, so chapters 12 and 13 will date first. Fox footage: Lubo Ondrasko, CC BY 3.0. All credits are in [sources](https://divine-benevolence.github.io/jepa/sources.html).*
