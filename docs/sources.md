# Sources and how far to trust them

## How this repository was checked

- **Paper facts** come from the papers themselves, through Hugging Face's paper mirror. The table says how much of each was read.
- **Model sizes** come from the model files themselves.
- **Lab results** come from the code in [`lab/`](../lab). The raw numbers are in [`lab/results/`](../lab/results).
- **News** (the "solved" claim, funding) comes from secondary sources and is the least certain part.
- Cut-off: **29 December 2026**.

## Papers

| Paper | arXiv | Read as |
|---|---|---|
| A Path Towards Autonomous Machine Intelligence (LeCun, 2022) | [OpenReview](https://openreview.net/forum?id=BZ5a1r-kVsf) | Secondary summaries |
| VICReg | [2105.04906](https://huggingface.co/papers/2105.04906) | Through the LeWorldModel paper |
| I-JEPA | [2301.08243](https://huggingface.co/papers/2301.08243) | Main text |
| V-JEPA | [2404.08471](https://huggingface.co/papers/2404.08471) | Selected sections |
| DINO-WM | [2411.04983](https://huggingface.co/papers/2411.04983) | Through the LeWorldModel paper |
| PLDM | [2502.14819](https://huggingface.co/papers/2502.14819) | Through the LeWorldModel paper |
| Intuitive physics from video | [2502.11831](https://huggingface.co/papers/2502.11831) | Abstract |
| V-JEPA 2 | [2506.09985](https://huggingface.co/papers/2506.09985) | Sections 1–6 |
| Critiques of World Models | [2507.05169](https://huggingface.co/papers/2507.05169) | Sections on JEPA |
| LLM-JEPA | [2509.14252](https://huggingface.co/papers/2509.14252) | Abstract and results |
| SALT (frozen teachers) | [2509.24317](https://huggingface.co/papers/2509.24317) | Abstract |
| LeJEPA | [2511.08544](https://huggingface.co/papers/2511.08544) | Abstract, introduction, section 6 |
| VL-JEPA | [2512.10942](https://huggingface.co/papers/2512.10942) | Main text |
| What Drives Success in Physical Planning | [2512.24497](https://huggingface.co/papers/2512.24497) | Abstract |
| EB-JEPA library | [2602.03604](https://huggingface.co/papers/2602.03604) | Abstract and introduction |
| Semantic Tube Prediction | [2602.22617](https://huggingface.co/papers/2602.22617) | Abstract |
| V-JEPA 2.1 | [2603.14482](https://huggingface.co/papers/2603.14482) | Main sections |
| LeWorldModel | [2603.19312](https://huggingface.co/papers/2603.19312) | Full text with appendix |
| Representation Without Reward (audit) | [2605.15394](https://huggingface.co/papers/2605.15394) | Abstract |
| When Does LeJEPA Learn a World Model? | [2605.26379](https://huggingface.co/papers/2605.26379) | Introduction and theorem statements |
| The JEPA Paradox in Language | [2607.23531](https://huggingface.co/papers/2607.23531) | Abstract |
| INTACT | [2607.26056](https://huggingface.co/papers/2607.26056) | Abstract and limitations |
| No Gaussian Required | [2608.17542](https://huggingface.co/papers/2608.17542) | Abstract and introduction |
| LeVJEPA | [2608.27395](https://huggingface.co/papers/2608.27395) | Abstract |
| Anisotropic Representations Improve Planning | [2609.37441](https://huggingface.co/papers/2609.37441) | Abstract |
| Training Dynamics of JEPAs (Drive vs. Decay) | [2610.02344](https://huggingface.co/papers/2610.02344) | Main sections |
| The Velocity Blind Spot | [2610.04585](https://huggingface.co/papers/2610.04585) | Abstract |
| H-JEPA | [2610.06805](https://huggingface.co/papers/2610.06805) | Main sections and training appendix |
| RoboJEPA | [2610.10515](https://huggingface.co/papers/2610.10515) | Abstract |
| Platonic Representation with JEPAs | [2610.39302](https://huggingface.co/papers/2610.39302) | Abstract |
| SADL | [2611.21596](https://huggingface.co/papers/2611.21596) | Abstract |
| LeJEPA Features Are Not Isotropic | [2611.31216](https://huggingface.co/papers/2611.31216) | Abstract |
| Platonic Reasoning | [2611.41696](https://huggingface.co/papers/2611.41696) | Introduction |
| LeVJEPA scaling laws | [2612.06223](https://huggingface.co/papers/2612.06223) | Abstract and introduction |
| Why JEPA and LeJEPA Can Fail | [2612.26987](https://arxiv.org/abs/2612.26987) | **Search summary only** |
| Stuck in Place (stalling planners) | [2611.25415](https://huggingface.co/papers/2611.25415) | Abstract |
| Counterfactual World Models | [2611.24778](https://huggingface.co/papers/2611.24778) | Abstract |
| JEPA at two bits per weight | [2612.29741](https://huggingface.co/papers/2612.29741) | Abstract |

No proofs were checked. Before you rely on a number for a decision, open the paper.

## Pictures and footage

| Used for | Source | Licence |
|---|---|---|
| Fox | "Red fox (Vulpes vulpes) looking for a mouse" by Lubo Ondrasko, [Wikimedia Commons](https://commons.wikimedia.org/wiki/File:Red_fox_(Vulpes_vulpes)_looking_for_a_mouse.webm) | CC BY 3.0. Cropped, resized, and processed by V-JEPA 2 |
| Horse | Eadweard Muybridge, *Animal Locomotion* (1887), plate 626, [Wikimedia Commons](https://commons.wikimedia.org/wiki/File:Muybridge_race_horse_animated.gif) | Public domain |
| Cat | "Chelsea" by Stefan van der Walt, from scikit-image | CC0 |
| Lettering | Libre Franklin | SIL Open Font License |

## Code and weights

| What | Where |
|---|---|
| V-JEPA 2 and 2.1 | [github.com/facebookresearch/vjepa2](https://github.com/facebookresearch/vjepa2), [Hugging Face](https://huggingface.co/facebook/vjepa2-vitl-fpc64-256) |
| I-JEPA (archived) | [github.com/facebookresearch/ijepa](https://github.com/facebookresearch/ijepa) |
| EB-JEPA tutorials | [github.com/facebookresearch/eb_jepa](https://github.com/facebookresearch/eb_jepa) |
| LeWorldModel | [le-wm.github.io](https://le-wm.github.io/), [weights](https://huggingface.co/quentinll/lewm-pusht) |
| INTACT, SADL, CLEAR-LeWM | [github.com/zju3dv](https://github.com/zju3dv) |
| jepa.cpp | [model files](https://huggingface.co/jepacpp), [code](https://github.com/aselimc/jepa.cpp) |

## News and secondary sources

- "Solved JEPA": [community tracker](https://github.com/hhxpoint/solved-jepa) (data to 14 Dec), [jepasolved.com](https://jepasolved.com/) (checks to about 19 Dec), [aimodeling.com fact check](https://www.aimodeling.com/en/news/slug/sun-junhan-jepa-solved-claim-fact-check). Only the first was read in full. The others were read as search summaries.
- AMI Labs: [Wikipedia](https://en.wikipedia.org/wiki/Advanced_Machine_Intelligence_Labs), [MIT Technology Review](https://www.technologyreview.com/2026/01/22/1131661/yann-lecuns-new-venture-ami-labs/) (search summary).
- Jetson results: [ACM paper](https://dl.acm.org/doi/10.1145/3803291.3803358) and a [developer pull request](https://github.com/prithviramg-nd/vjepa2/pull/1) (search summaries).

## Places where sources disagree

| Topic | Disagreement | What this guide does |
|---|---|---|
| LeWorldModel size | 15 M in the paper, 18 M in the converted checkpoint's card | Says both |
| LeWorldModel planning time | "Under one second" in its own paper, 1.48 s in INTACT's comparison | Says both |
| INTACT success rate | 95.33% and 95.61% in different versions | Says "about 95%" |
| Number of JEPA papers | 4,400 (LeCun, as reported), about 440 (a survey page), 176 (our title search) | They count different things: mentions, papers about JEPA, papers with JEPA in the title |
