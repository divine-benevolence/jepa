---
title: The Big Picture
dek: A fox hears a mouse. Fourteen stops from there to a machine that imagines before it acts.
wide: true
bodyclass: no-terms
scripts: [/assets/js/bigpic.js]
ten: |
  A fox cannot see the mouse in the grass. It only hears it rustle. In its head it knows where the mouse is and where it will land if it jumps now. Then it jumps.

  The fox did not think in words, and it did not paint a picture of every blade of grass. It only thought of what matters. This guide is about computers that are learning to do that.
try: "Close your eyes and listen for one minute. What can you say about things you did not see?"
src: [vjepa2, lejepa, lewm, fox]
---
<div class="tour wide">
<div class="tour-stage"></div>
<div class="tour-cards">
<section class="stop-card"><h2>Something rustles</h2><p>A fox stands in a meadow and listens. Somewhere under the grass is a mouse. The fox cannot see it.</p><p>Even so, it knows something about it.</p></section>
<section class="stop-card"><h2>It crouches</h2><p>You have probably already guessed what comes next. Pay attention to <em>how</em> you guessed. Did you see every blade of grass?</p><p class="go-to"><a href="01_what_is_jepa.html">What JEPA is</a></p></section>
<section class="stop-card"><h2>Three answers</h2><p>A language model says a word. A video generator paints the picture. A <strong>JEPA</strong> says what the next moment <em>means</em>, in a language of numbers that it invented itself.</p><p class="go-to"><a href="03_jepa_vs_llm.html">JEPA versus LLMs</a></p></section>
<section class="stop-card"><h2>Cut into cubes</h2><p>First the film is cut up: sixteen by sixteen pixels, two frames deep. These cubes are its words.</p><p class="go-to"><a href="04_architecture.html">Architecture</a></p></section>
<section class="stop-card"><h2>A map of meaning</h2><p>An <strong>encoder</strong> describes every cube with 1,024 numbers. The colours are real: this is how Meta's V-JEPA 2 sees the fox. Nobody told it what a fox is.</p><p class="go-to"><a href="02_what_a_jepa_sees.html">What a real JEPA sees</a></p></section>
<section class="stop-card"><h2>Hide something</h2><p>This is how it learned that. Parts of the film are covered, and it has to say what they mean. Millions of films, no labels.</p><p class="go-to"><a href="06_types.html">Every type of JEPA</a></p></section>
<section class="stop-card"><h2>Guess and compare</h2><p>A <strong>predictor</strong> gives its guess. The answer comes from an encoder that may see everything. The closer the two are, the better.</p><p class="go-to"><a href="05_training.html">Training</a></p></section>
<section class="stop-card"><h2>The cheat</h2><p>But the network writes the answers itself. The easiest trick: give everything the same meaning. In our experiment, the model that did this had the best score of all.</p><p class="go-to"><a href="05_training.html#the-cheat-collapse">The cheat: collapse</a></p></section>
<section class="stop-card"><h2>The guard</h2><p>So there is a second rule. The answers must differ from one another. How exactly to demand that is the great question of this field.</p><p class="go-to"><a href="09_theory.html">Theory</a></p></section>
<section class="stop-card"><h2>What if?</h2><p>Now tell it an action as well. It answers with the state that would follow. It has become a <strong>world model</strong>.</p><p class="go-to"><a href="06_types.html#type-d-v-jepa-2-ac-add-actions">Adding actions</a></p></section>
<section class="stop-card"><h2>Imagine, then act</h2><p>It plays through many futures and keeps the one that ends closest to the goal. One step, then it looks again.</p><p class="go-to"><a href="08_planning.html">Planning</a></p></section>
<section class="stop-card"><h2>What it does not see</h2><p>Left or right, by pure chance: that cannot be predicted. Ours therefore learned to make no difference between the two. That is its strength, and its danger.</p><p class="go-to"><a href="09_theory.html#2-what-exactly-does-the-predictor-learn-the-average">What the predictor learns</a></p></section>
<section class="stop-card"><h2>Where we stand</h2><p>You can use it today to understand video. Robots are learning with it in laboratories. For language it is an open question. And “solved” it is not.</p><p class="go-to"><a href="12_state_of_the_art.html">State of the art</a>, <a href="13_solved.html">the “solved” claim</a></p></section>
<section class="stop-card"><h2>And the mouse?</h2><p>It was exactly where the fox had imagined it.</p><p>The chapters take you there more slowly.</p><p class="go-to"><a href="01_what_is_jepa.html">Begin with chapter 1</a></p></section>
</div>
</div>
