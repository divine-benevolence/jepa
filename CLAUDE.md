# CLAUDE.md: JEPA

Instructions for any assistant (or person) editing this repository. The standing rules are those of the other guides:
the references page is last; the appearance selector is a palette icon only; every chapter has a figure, a live lab, "In short",
"Check yourself", a summary for a ten-year-old with something to try, links to the other guides, and its sources; new terms go in
`_data/glossary.yml`; numbers are honest; plain words.

## Build and check

```bash
bundle exec jekyll build                                  # LC_ALL=C.UTF-8, base path /jepa
python3 tools/build_labs.py                               # labs.md lists every lab
python3 tools/check_site.py                               # structure, ids, links, sources last
node tools/shoot.js http://localhost:4000/jepa            # every page at two widths (Playwright)
```

## Layout

- One film carries the guide: a fox hears a mouse. Identity: grass-white paper, fox orange, warm black for pictures (`assets/css/site.css`).
- 14 chapters in four levels. Numbers and order are in `_data/nav.yml`. `index.md` is the home page; `README.md` is for GitHub only.
- `assets/js/labs.js`: labs. `world.js`: the small JEPA and its planner. `bigpic.js`: the Big Picture. `data.js` and `assets/world.json`
  are written by `tools/make_data.py` from `lab/results`.
- Pictures: `assets/make_plates.py`, `animate.py` and `make_charts.py`. See `lab/README.md`.
- `assets/js/{viz,more,kit,warmth,footbar}.js` and `assets/css/{kit,more}.css` are shared with JAX Essentials, Export, Security,
  Computational Photography and Hugging Face: change them everywhere at once.
- Chapters 12 and 13 describe December 2026 and date first. The sources page says how much of each source was read: keep that true.
- This repository needs no Pages site of its own. The home site builds it while Pages is off here, and serves it at /jepa/.

## Step-by-step walkthroughs

- `<details class="walk" id="walk-ID" data-walk="PACK/ID"><summary>Title</summary></details>` on one line, with a blank line on both sides. It is always
  closed at first. Opened, it lists every step with its formula and variables, then runs the same steps on real tensors: each formula is
  drawn with the tensors in the places of their names, and large tensors as a stack of channels.
- `assets/js/walk.js` is the engine and explains the format at the top; `assets/css/walk.css` its look. Packs here: `walk-lm.js`, `walk-sys.js`, `walk-vision.js`.
  Engine, style, packs and `tools/test_walks.js` are the same files in every guide: change them everywhere at once.
- `node tools/test_walks.js` runs every walkthrough with every setting. Numbers are computed in the page, never typed.

## Languages

- The chapters are written in English only. `assets/js/i18n.js` shows them in Chinese, block by block, from the generated dictionaries in
  `i18n/zh/`. It is the same file in every guide: change it everywhere at once. Never edit a dictionary by hand.
- After an edit the changed paragraph shows in English until the dictionaries are made again. How:
  `scripts/guides-i18n/README.md` in `divine-benevolence.github.io`.
- `translate="no"` on an element keeps it, and all inside it, in English.
