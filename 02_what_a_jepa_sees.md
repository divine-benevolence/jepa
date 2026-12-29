---
title: "What a real JEPA sees"
dek: "A fox jumps on a mouse, and we look at what Meta's V-JEPA 2 makes of it. No theory in this chapter."
sum:
  - "V-JEPA 2 turns every small tile of a video into 1,024 numbers. Shown as colours, tiles with a similar meaning look similar."
  - "One linear layer that studied only the standing fox found it again in the leap and the landing, with a score of 0.99."
  - "The features are noisy and had to be smoothed, and colour alone already scored 0.91. One clip is not a benchmark."
  - "The prettiest picture of this chapter was wrong, and was left out. Check beautiful latent pictures twice."
near:
  - { u: "vision/24_vision_transformers", t: "Vision: Transformers for pictures", w: "How a picture becomes tiles." }
  - { u: "object-detection/", t: "Object Detection", w: "The professional way to find the fox." }
  - { u: "metrics/", t: "Metrics", w: "What a score of 0.99 does and does not say." }
quiz:
  - { q: "The fox tiles share a colour. Does the model know the word \"fox\"?", a: "No. It knows that these tiles belong together and differ from grass. A word appears only if you attach something trained with words." }
  - { q: "Why train the detector only on the early frames?", a: "To be sure it reads something general. If it also saw the later frames, it could memorise where the fox was." }
ten: |
  Imagine a map where every kind of place has its own colour. All the water is blue, all the forest green. You never need to read the names to see where the sea is.

  The computer painted such a map of a film with a fox. Nobody told it what a fox is. But everywhere the fox was, it used the same colour.
try: "Take a photo and colour it in with only three pencils, one for each kind of thing. What did you decide belongs together?"
src: [vjepa2, vjepa21, fox, muybridge]
---

We take **V-JEPA 2**, a real 326-million-parameter model from Meta, show it real footage, and look at what comes out.

## A fox hears a mouse

<figure class="shot"><img src="assets/plates/sees.webp" alt="A fox pounces, what V-JEPA 2 makes of each frame, and a small detector reading its output" width="2400" height="1612" loading="lazy"><figcaption>A fox pounces, what V-JEPA 2 makes of each frame, and a small detector reading its output.</figcaption></figure>

**Top row: the video.** A fox listens, crouches, leaps and lands with its nose in the grass.

**Middle row: what V-JEPA 2 turns it into.** Each small tile of the video becomes 1,024 numbers. We cannot see 1,024 numbers, so we squeezed them into three and used those as red, green and blue. **Tiles with similar meaning get similar colours.** Nobody told the model what a fox is. It learned from unlabelled video, and still the fox stands apart from the grass in every frame.

**Bottom row: reading the answer.** We trained the simplest possible detector, a single linear layer, on the first five time steps only, while the fox stands still. It says "fox" or "not fox" for each tile. Then we let it run on the crouch, the leap and the landing, which it had never seen.

| Method, tested on the unseen moments | Score (0.5 = guessing, 1 = perfect) |
|---|---|
| **Linear layer on V-JEPA 2 features** | **0.99** |
| The same linear layer on plain tile colours | 0.91 |
| "The fox is where it was before" | 0.49 |

*The score is the area under the ROC curve. An honest caveat: we made the "true fox" labels from colour, because a red fox on green grass is easy to separate. So colour was always going to do well here. The useful points are that the features do better still, and that the detector follows the fox to places and poses it never studied. One clip, not a benchmark.*

This is the everyday way to use a JEPA: **keep the big model frozen, and add something tiny that reads it.**

<figure class="shot"><img src="assets/plates/pounce.gif" alt="Animation of the fox pouncing with the model's view beside it" width="882" height="344" loading="lazy"><figcaption>Animation of the fox pouncing with the model's view beside it.</figcaption></figure>

<div class="lab" data-lab="seefox"></div>

## A horse from 1887

<figure class="shot"><img src="assets/plates/horse.webp" alt="Muybridge's galloping horse and V-JEPA 2's view of it" width="2400" height="1404" loading="lazy"><figcaption>Muybridge's galloping horse and V-JEPA 2's view of it.</figcaption></figure>

Eadweard Muybridge published these photographs of a mare called Annie G. in 1887. Years earlier, his pictures had settled a famous argument: a galloping horse does lift all four feet off the ground. The images are grainy, black-and-white and about 140 years old, nothing like the internet video V-JEPA 2 was trained on. The horse and rider still separate cleanly from the background.

## What you should take from this

1. **The output is a grid of number lists, not words or pictures.** The colours are our translation.
2. **Meaning appears without labels.** Predicting hidden parts of videos was enough.
3. **It is a tool for other tools.** On its own it answers nothing. With a small reader on top it answers quickly.

## What these pictures do *not* show

We want you to trust the figures in this guide, so here is what we had to do:

- **The raw output is noisy.** V-JEPA 2's individual tiles are speckled. We ran the model 16 times on slightly shifted copies and combined the results, then removed a flicker that repeats over time. Meta built V-JEPA 2.1 partly to fix this noise.
- **The colours are relative.** They compare tiles within one clip. The same colour in two figures means nothing.
- **We could not show it imagining the leap.** We hid the later frames, asked the model's own predictor where the fox would be, and first got a beautiful glowing blob. Then we checked it. The blob came from a mistake in our fox mask. After fixing that, our readout of the *predicted* frames was worse than simply repeating the last visible frame. So we left it out. Seeing is well supported here. Imagining needs a different setup, which you will meet in [chapter 8](08_planning.md).

That last point is a good habit for this whole field: **the prettiest latent picture is the one to double-check.**

*Footage: "Red fox looking for a mouse" by Lubo Ondrasko, [Wikimedia Commons](https://commons.wikimedia.org/wiki/File:Red_fox_(Vulpes_vulpes)_looking_for_a_mouse.webm), CC BY 3.0, cropped. Horse: Eadweard Muybridge, *Animal Locomotion*, plate 626, public domain. Model: [facebook/vjepa2-vitl-fpc64-256](https://huggingface.co/facebook/vjepa2-vitl-fpc64-256). Script: [`lab/07_look_inside_vjepa2.py`](https://github.com/divine-benevolence/jepa/blob/main/lab/07_look_inside_vjepa2.py).*
