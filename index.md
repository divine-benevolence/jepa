---
title: JEPA
permalink: /
wide: true
bodyclass: is-home no-terms
---
<section class="ho wide">
<div class="ho-t">
<h1>What happens next?</h1>
<p>A language model answers with a word. A video generator paints a picture. A JEPA says what the next moment <em>means</em>. This guide explains how, from the first idea to the questions nobody has answered yet.</p>
</div>
<figure class="ho-film"><img src="assets/plates/pounce.gif" width="882" height="344" alt="Left: a fox pounces on a mouse. Middle: the same film as V-JEPA 2 describes it, in false colours. Right: a small detector marks the fox."><figcaption>Real output of Meta's V-JEPA 2. Middle: places with a similar meaning have similar colours. Right: one linear layer reads that description. It studied only the standing fox, then followed the leap by itself.</figcaption></figure>
</section>
<div class="go2 wide"><a href="big_picture.html">The whole story in fourteen pictures</a><a class="q" href="01_what_is_jepa.html">Start with chapter 1</a><a class="q" href="13_solved.html">Has somebody solved it?</a></div>
<section class="live wide">
<h2>This one runs in your browser</h2>
<p>A tiny JEPA with 109,142 numbers learned from pictures of a dot that wandered about. Nobody ever told it what a goal is. Drag the star and watch it imagine its way there.</p>
<div id="trip"><noscript><p>The live model needs JavaScript. The guide reads fine without it.</p></noscript></div>
</section>
{% include index.html %}

## What you can rely on

The film above comes from the real V-JEPA 2. Fifteen planning models, twelve training runs on collapse and more were trained for this guide on an ordinary processor, and the raw numbers are in the [repository](https://github.com/divine-benevolence/jepa/tree/main/lab). Everything else is cited, and the [last page](./sources.md) says how much of each source was read.

These are small experiments. They show **how** things work, not which method wins at large scale. This field moves every month: the edition is December 2026.

## Where to begin

If all of this is new, take the [Big Picture](./big_picture.md) and then chapters 1 to 3, which need no mathematics. If you build things, go from [Architecture](./04_architecture.md) to [Evaluation](./07_evaluation.md). If you have to decide whether your team should use it, read [Devices](./11_devices.md), [Drawbacks](./10_drawbacks.md) and [The missing pieces](./14_missing_pieces.md).

To train one yourself:

```bash
git clone https://github.com/divine-benevolence/jepa && cd jepa
pip install -r lab/requirements.txt
python lab/01_collapse.py          # watch a JEPA cheat, then stop it
python lab/03_plan.py open 3 0     # train a world model and plan with it
```

The neighbours: [Vision](https://divine-benevolence.github.io/vision/) for the networks inside, [Language Modelling](https://divine-benevolence.github.io/language-modelling/) for the other camp, [Reinforcement Learning](https://divine-benevolence.github.io/reinforcement-learning/) for the other road to machines that act, and [Training](https://divine-benevolence.github.io/training/) for everything both have in common.
