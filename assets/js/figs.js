/* Figures of the JEPA guide. The illustrated plates are pictures in assets/plates; these two are drawn here. */
(function (root) {
  'use strict';
  var V = root.V, fig = function (id, f) { V.fig(id, function (box) { box.appendChild(f()); }); };
  fig('limits', function () { return V.layers({ w: 760, bh: 46, bw: 250, n: 68, rows: [
    ['On the first day', 'No words as goals. Actions are missing from your recordings. The licence.', 't5'], ['In the first test', 'The camera moved. The plan looks only a few steps ahead. Speed is invisible.', 't4'],
    ['After weeks', 'The model kept the background and dropped the machine. The map is bent.', 't3'], ['When it matters', 'Two futures were possible, and it imagined their average, or neither.', 't6']] }); });
  fig('weeks', function () { return V.time({ w: 820, h: 200, items: [['Week 1', 'Intuition', 'Chapters 1 to 5. Break a small JEPA on purpose.', 'f1'], ['Week 2', 'A real one', 'V-JEPA 2 on your own clips, with a small probe.', 'f2'], ['Week 3', 'World models', 'Chapters 6 to 9. Train one that plans.', 'f3'], ['Week 4', 'Decide', 'Against the simplest baseline, on the real device.', 'f5']] }); });
})(typeof window !== 'undefined' ? window : globalThis);
