// Plays the game in a real browser: keys, touch, pause, win, loss, race, frame
// times, reduced motion. Needs Playwright (npm i playwright) and saves
// screenshots:  node demo/lost-robot/tools/browser_check.mjs [folder]
import { createServer } from 'node:http';
import { readFile, mkdir } from 'node:fs/promises';
import { createRequire } from 'node:module';
import { fileURLToPath } from 'node:url';
import path from 'node:path';

const { chromium } = createRequire(import.meta.url)('playwright');
const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
const out = path.resolve(process.argv[2] || 'lost-robot-shots');
await mkdir(out, { recursive: true });
const types = { '.html': 'text/html', '.js': 'text/javascript', '.css': 'text/css', '.svg': 'image/svg+xml' };
const server = createServer(async (req, res) => {
  const p = path.join(root, new URL(req.url, 'http://x').pathname.replace(/\/$/, '/index.html'));
  try { const body = await readFile(p); res.writeHead(200, { 'content-type': types[path.extname(p)] || 'text/plain' }); res.end(body); } catch { res.writeHead(404); res.end(); }
}).listen(0);
const base = `http://localhost:${server.address().port}/`;
const browser = await chromium.launch();
let failed = 0;
const check = (name, ok, detail = '') => { console.log(`${ok ? 'ok  ' : 'FAIL'} ${name}${detail ? '  ' + detail : ''}`); if (!ok) failed++; };

async function open(name, query, { phone = false, calm = false } = {}) {
  const context = await browser.newContext({
    viewport: phone ? { width: 390, height: 844 } : { width: 1440, height: 900 }, deviceScaleFactor: 1,
    hasTouch: phone, isMobile: phone, reducedMotion: calm ? 'reduce' : 'no-preference',
  });
  const page = await context.newPage();
  const errors = [];
  page.on('pageerror', (e) => errors.push(e.message));
  page.on('console', (m) => { if (m.type() === 'error') errors.push(m.text()); });
  page.on('request', (r) => { if (!r.url().startsWith(base) && !r.url().startsWith('data:')) errors.push('outside request ' + r.url()); });
  await page.goto(base + query);
  return {
    page,
    state: (f) => page.evaluate(f),
    until: (f, timeout = 60000) => page.waitForFunction(f, null, { timeout, polling: 100 }),
    shot: (s) => page.screenshot({ path: path.join(out, `${name}-${s}.png`) }),
    async done() {
      const wide = await page.evaluate(() => document.documentElement.scrollWidth > innerWidth);
      check(`${name}: no errors, no outside requests, no sideways scroll`, !errors.length && !wide, errors.join('; '));
      await context.close();
    },
  };
}

await Promise.all([
  (async () => {
    const t = await open('keyboard', '?seed=1');
    await t.page.waitForTimeout(2500); await t.shot('title');
    await t.page.keyboard.press('Enter'); // Begin has the focus
    await t.until(() => lostRobot.screen === 'play');
    await t.page.keyboard.down('ArrowRight'); await t.page.waitForTimeout(1500);
    const walk = await t.state(() => lostRobot.game.me.body.v);
    await t.page.keyboard.down('Shift'); await t.page.waitForTimeout(1500);
    const run = await t.state(() => [lostRobot.game.me.body.v, lostRobot.game.me.range]);
    check('keys: arrows walk, Shift runs and the light shrinks', walk > 0.5 && walk < 0.8 && run[0] > 1.2 && run[1] < 2.2, `${walk.toFixed(2)} then ${run[0].toFixed(2)} m/s, light ${run[1].toFixed(1)} m`);
    await t.shot('running');
    await t.page.keyboard.up('ArrowRight'); await t.page.keyboard.up('Shift');
    await t.page.keyboard.press('Escape');
    const at = await t.state(() => lostRobot.game.time); await t.page.waitForTimeout(400);
    check('Escape pauses the clock', at === await t.state(() => lostRobot.game.time));
    await t.shot('paused');
    await t.page.keyboard.press('Escape');
    check('Escape again goes on', await t.state(() => lostRobot.screen) === 'play');
    await t.done();
  })(),
  (async () => {
    const t = await open('touch', '?floor=light&seed=1', { phone: true });
    const cdp = await t.page.context().newCDPSession(t.page);
    const touch = (type, x, y) => cdp.send('Input.dispatchTouchEvent', { type, touchPoints: type === 'touchEnd' ? [] : [{ x, y }] });
    await t.page.waitForTimeout(500);
    await touch('touchStart', 120, 600); await touch('touchMove', 160, 600);
    await t.page.waitForTimeout(1500);
    const walk = await t.state(() => lostRobot.game.me.body.v);
    await touch('touchMove', 195, 600); await t.page.waitForTimeout(900);
    await t.shot('drag');
    const run = await t.state(() => lostRobot.game.me.body.v);
    await touch('touchEnd'); await t.page.waitForTimeout(900);
    const stop = await t.state(() => lostRobot.game.me.body.v);
    check('touch: a short drag walks, a long one runs, letting go stops', walk > 0.4 && walk < 0.8 && run > 1 && Math.abs(stop) < 0.05, [walk, run, stop].map((v) => v.toFixed(2)).join(' / '));
    const small = await t.page.evaluate(() => [...document.querySelectorAll('button')].filter((b) => b.offsetParent && b.getBoundingClientRect().height < 44).length);
    check('touch: every visible button is at least 44px tall', small === 0);
    await t.done();
  })(),
  (async () => {
    const t = await open('win', '?floor=someone&seed=2&auto=vet');
    await t.until(() => lostRobot.game.person.found);
    await t.until(() => lostRobot.screen === 'end');
    check('someone is found and brought out', await t.state(() => lostRobot.game.state) === 'won');
    await t.page.waitForTimeout(2800); await t.shot('reveal');
    await t.page.click('[data-mode="mine"]'); await t.shot('reveal-mine');
    await t.page.click('[data-mode="true"]'); await t.shot('reveal-true');
    await t.page.click('#next');
    check('the next floor starts', await t.state(() => lostRobot.run.index) === 5);
    await t.done();
  })(),
  (async () => {
    const t = await open('loss', '?floor=haste&seed=2', { phone: true });
    await t.until(() => lostRobot.game.battery < lostRobot.game.capacity * 0.2);
    check('low battery is said in words, not only colour', (await t.page.textContent('#batteryWord')) === 'Battery low');
    await t.shot('low');
    await t.until(() => lostRobot.screen === 'end');
    check('the battery runs out and the floor is lost', await t.state(() => lostRobot.game.reason) === 'battery');
    await t.page.waitForTimeout(2800); await t.shot('reveal');
    await t.done();
  })(),
  (async () => {
    const t = await open('race', '?race&seed=5&auto=1.1', { phone: true });
    await t.page.waitForTimeout(9000); await t.shot('9s');
    await t.until(() => lostRobot.screen === 'end', 100000);
    await t.page.waitForTimeout(2800); await t.page.click('[data-who="rival"]'); await t.shot('rival-map');
    check('the race ends and shows both maps', true, await t.page.textContent('#endTitle'));
    await t.done();
  })(),
  // Haste cannot be won at a walk: a newcomer has to be told how to run.
  ...[false, true].map(async (phone) => {
    const t = await open(phone ? 'hint-touch' : 'hint-keys', '?floor=haste&seed=1', { phone });
    await t.page.waitForTimeout(3500);
    const said = await t.page.textContent('#whisper');
    check(`Haste says how to run, ${phone ? 'touch' : 'keys'}`, (phone ? /drag further/i : /shift/i).test(said), said);
    await t.done();
  }),
  (async () => {
    const t = await open('race-wall', '?race&seed=5');
    await t.page.keyboard.down('ArrowDown');
    await t.until(() => lostRobot.game.bumps > 0);
    await t.page.waitForTimeout(200);
    const said = await t.page.textContent('#whisper');
    check('a race, which shows no battery, does not talk about one', !/battery/i.test(said), said);
    await t.done();
  })(),
  (async () => {
    const t = await open('calm', '?floor=twins&seed=2', { calm: true });
    await t.page.waitForTimeout(2000); await t.shot('three-rooms');
    check('three rooms: the gauge says Lost', (await t.page.textContent('#feelWord')) === 'Lost');
    await t.done();
  })(),
]);

// Frame cost, alone on the machine: time spent in the game per frame.
for (const phone of [false, true]) {
  const name = phone ? 'phone size, CPU slowed 4x' : '1440 x 900';
  const t = await open('speed', '?race&seed=5&auto=1.1', { phone });
  if (phone) await (await t.page.context().newCDPSession(t.page)).send('Emulation.setCPUThrottlingRate', { rate: 4 });
  await t.page.waitForTimeout(3000);
  const ms = await t.page.evaluate(() => new Promise((done) => {
    const gaps = []; let last = performance.now();
    const f = () => { const n = performance.now(); gaps.push(n - last); last = n; if (gaps.length < 100) requestAnimationFrame(f); else done(gaps.sort((a, b) => a - b)); };
    requestAnimationFrame(f);
  }));
  console.log(`     frames in a race, ${name}: median ${ms[50].toFixed(1)} ms, 95th ${ms[95].toFixed(1)} ms (software rendering)`);
  await t.done();
}
await browser.close();
server.close();
console.log(failed ? `${failed} failed` : `all passed; screenshots in ${out}`);
process.exit(failed ? 1 : 0);
