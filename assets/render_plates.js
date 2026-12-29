// node assets/render_plates.js [name,name]   (needs Playwright with Chromium)
const { chromium } = require('playwright'), path = require('path'), fs = require('fs');
(async () => {
  const out = path.join(__dirname, 'plates'), want = (process.argv[2] || '').split(',').filter(Boolean);
  fs.mkdirSync(out, { recursive: true });
  const b = await chromium.launch(), p = await b.newPage({ viewport: { width: 1240, height: 900 }, deviceScaleFactor: 2 });
  await p.goto('file://' + path.join(__dirname, 'plates.html')); await p.evaluate(() => document.fonts.ready);
  for (const e of await p.$$('.plate')) { const n = await e.getAttribute('id'); if (!want.length || want.includes(n)) await e.screenshot({ path: path.join(out, n + '.png') }); }
  // then: python assets/make_plates.py webp   converts the PNGs to WebP
  await b.close();
})();
