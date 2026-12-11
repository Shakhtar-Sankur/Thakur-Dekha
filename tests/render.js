const { chromium } = require('playwright'); const fs = require('fs'); const path = require('path');
(async () => { const b = await chromium.launch({ args: ['--use-gl=angle', '--use-angle=swiftshader'] });
  const p = await b.newPage({ viewport: { width: 960, height: 540 } }); const errs = []; p.on('pageerror', e => errs.push(String(e)));
  await p.goto('file://' + path.resolve('scene.html')); await p.waitForFunction(() => window.ready, null, { timeout: 60000 });
  fs.mkdirSync('frames', { recursive: true }); const poses = [];
  for (let i = 0; i < 120; i++) { poses.push(await p.evaluate(i => window.pose(i), i));
    await (await p.$('canvas')).screenshot({ path: `frames/${String(i).padStart(4, '0')}.png` }); }
  fs.writeFileSync('poses.json', JSON.stringify(poses)); console.log('frames', poses.length, 'errors', errs); await b.close(); })();
