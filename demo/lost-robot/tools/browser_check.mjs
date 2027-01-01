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

// A few pages at a time: with all of them at once the game runs too slowly to test.
let free = 5; const waiting = [];
const enter = () => (free > 0 ? (free--, null) : new Promise((go) => waiting.push(go)));
const leave = () => { const go = waiting.shift(); if (go) go(); else free++; };

async function open(name, query, { phone = false, calm = false } = {}) {
  await enter();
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
      await context.close(); leave();
    },
  };
}

await Promise.all([
  (async () => {
    const t = await open('keyboard', '?seed=1');
    await t.page.waitForTimeout(2500); await t.shot('title');
    await t.page.keyboard.press('Enter'); // Begin has the focus
    await t.until(() => lostRobot.screen === 'play');
    await t.until(() => lostRobot.game.time > 0.1);
    await t.page.keyboard.down('ArrowRight'); await t.page.waitForTimeout(1500);
    const walk = await t.state(() => lostRobot.game.me.body.v);
    await t.page.keyboard.down('Shift');
    await t.until(() => lostRobot.game.me.body.v > 1.4 && lostRobot.game.me.range < 1.9, 6000).catch(() => {});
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
    await t.until(() => lostRobot.game.time > 0.1);
    await touch('touchStart', 120, 600); await touch('touchMove', 160, 600);
    await t.page.waitForTimeout(1500);
    const walk = await t.state(() => lostRobot.game.me.body.v);
    await touch('touchMove', 195, 600); await t.page.waitForTimeout(900);
    await t.shot('drag');
    const run = await t.state(() => lostRobot.game.me.body.v);
    await touch('touchEnd');
    await t.state(() => { window.letGo = lostRobot.game.time; });
    await t.until(() => lostRobot.game.time > window.letGo + 0.9); // game time: a busy machine runs slow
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
    await t.until(() => !document.body.classList.contains('telling'), 30000); await t.page.waitForTimeout(1200); await t.shot('reveal');
    await t.page.click('[data-mode="mine"]'); await t.shot('reveal-mine');
    await t.page.click('[data-mode="true"]'); await t.shot('reveal-true');
    await t.page.click('#next');
    check('then one moment of the run is explained', await t.state(() => lostRobot.screen) === 'lesson', await t.page.textContent('#lessonText'));
    await t.page.waitForTimeout(2500); await t.shot('lesson');
    const cards = await t.state(() => lostRobot.taught.cards.length);
    for (let i = 0; i < cards; i++) await t.page.click('#lessonNext');
    check('the next floor starts', await t.state(() => lostRobot.run.index) === 5);
    await t.done();
  })(),
  (async () => {
    const t = await open('loss', '?floor=haste&seed=2', { phone: true });
    await t.until(() => lostRobot.game.time > 1.6); await t.state(() => { lostRobot.game.battery = 12; });
    await t.until(() => document.querySelector('#battery').dataset.low === 'true');
    check('low battery is said in words, not only colour', (await t.page.textContent('#batteryWord')) === 'Battery low');
    await t.shot('low');
    await t.until(() => lostRobot.screen === 'end');
    check('the battery runs out and the floor is lost', await t.state(() => lostRobot.game.reason) === 'battery');
    check('a loss says what happened and what to do', (await t.page.textContent('#endLine')).length > 20 && (await t.page.textContent('#endAdvice')).length > 20, await t.page.textContent('#endAdvice'));
    await t.until(() => !document.body.classList.contains('telling'), 30000); await t.page.waitForTimeout(1200); await t.shot('reveal');
    await t.page.click('#next'); await t.page.click('#lessonSkip');
    await t.until(() => lostRobot.screen === 'play');
    check('after a loss the battery is fuller, and it says so', await t.state(() => lostRobot.game.capacity > lostRobot.game.level.battery) && /fuller/.test(await t.page.textContent('#arriveNumber')));
    await t.done();
  })(),
  (async () => {
    const t = await open('think', '?floor=light&seed=1');
    await t.until(() => lostRobot.game.time > 0.5);
    const open1 = () => t.state(() => !document.querySelector('#thoughts').hidden);
    await t.page.keyboard.press('t'); await t.page.waitForTimeout(500);
    check('T, tapped, opens what it thinks', await open1(), await t.page.textContent('#tGuesses'));
    await t.shot('open');
    const [a, b] = await t.page.evaluate(() => new Promise((done) => { const t0 = performance.now(), g0 = lostRobot.game.time; setTimeout(() => done([(performance.now() - t0) / 1000, lostRobot.game.time - g0]), 2000); }));
    check('time runs slowly while it is open', b > 0.1 && b < a * 0.5, `${b.toFixed(1)} s in ${a.toFixed(1)} s`);
    await t.page.keyboard.press('t');
    check('T again closes it', !await open1());
    await t.page.keyboard.down('t'); await t.page.waitForTimeout(700); const held = await open1(); await t.page.keyboard.up('t');
    check('T, held, shows it only while held', held && !await open1());
    await t.done();
  })(),
  (async () => {
    const t = await open('think-touch', '?floor=haste&seed=1', { phone: true });
    await t.until(() => lostRobot.game.time > 0.5);
    await t.page.tap('#think'); await t.page.waitForTimeout(400);
    check('the Think button opens it by touch', await t.state(() => !document.querySelector('#thoughts').hidden));
    await t.page.tap('#think');
    check('and closes it', await t.state(() => document.querySelector('#thoughts').hidden));
    await t.done();
  })(),
  (async () => {
    const t = await open('hints', '?floor=haste&seed=4&auto=new');
    await t.until(() => document.querySelector('#whisper.why.show'), 60000);
    check('it says why, when it happens', true, await t.page.textContent('#whisper'));
    await t.shot('why');
    // When each line comes and goes, in the game's own time.
    await t.state(() => { window.lines = []; let was = ''; const w = document.querySelector('#whisper'), look = () => { const now = w.classList.contains('show') ? w.textContent : ''; if (now !== was && lostRobot.screen === 'play') lines.push([lostRobot.game.time, now, w.classList.contains('why')]); was = now; }; was = w.textContent; new MutationObserver(look).observe(w, { attributes: true, childList: true }); });
    await t.until(() => lostRobot.screen !== 'play', 150000);
    const lines = await t.state(() => window.lines), gaps = lines.flatMap(([at, text, why], i) => (why && text && i ? [lines[i - 1][1] ? 0 : at - lines[i - 1][0]] : []));
    check('hints leave about 4 s of quiet before them', gaps.length > 2 && Math.min(...gaps) > 3.8, gaps.map((g) => g.toFixed(1)).join(' '));
    await t.done();
  })(),
  ...[['vet', true], ['0.7', false]].map(async ([auto, got]) => {
    const t = await open(`swift-${got}`, `?floor=haste&seed=3&auto=${auto}`, { phone: got });
    await t.until(() => lostRobot.screen === 'end' && !document.body.classList.contains('telling'), 150000);
    await t.page.waitForTimeout(1200); await t.shot('end');
    const on = await t.state(() => [lostRobot.game.state, document.querySelector('#endSwift').dataset.got]);
    check(got ? 'running Haste earns the swift mark' : 'walking Haste wins, without the swift mark', on[0] === 'won' && on[1] === String(got), await t.page.textContent('#endSwift'));
    await t.page.click('#home'); await t.page.waitForTimeout(1500); await t.shot('floors');
    check('the floor list says what the mark asks for', await t.state(() => document.querySelectorAll('.floors .swift').length) === (got ? 1 : 0), await t.page.textContent('#swift'));
    check('and the title keeps its size', await t.state(() => document.querySelector('.title h1, h1').getBoundingClientRect().height) > 60);
    await t.done();
  }),
  (async () => {
    const t = await open('warn', '?floor=haste&seed=1');
    await t.until(() => lostRobot.game.time > 0.5);
    await t.state(() => lostRobot.game.emit('feel', { to: 'lost' }));
    await t.until(() => /Stop and look\.$/.test(document.querySelector('#whisper').textContent) && /not sure/.test(document.querySelector('#whisper').textContent), 3000);
    check('a warning does not wait for quiet', true); await t.done();
  })(),
  (async () => {
    const t = await open('quiet', '?floor=haste&seed=4&auto=new');
    await t.state(() => document.querySelector('#explain').click());
    await t.state(() => { window.why = 0; new MutationObserver(() => { if (document.querySelector('#whisper.why.show')) window.why++; }).observe(document.querySelector('#whisper'), { attributes: true }); });
    await t.until(() => lostRobot.screen === 'end', 120000);
    await t.page.click('#next');
    check('with explanations off there are no hints and no lesson', await t.state(() => window.why) === 0 && await t.state(() => lostRobot.screen) === 'play');
    await t.done();
  })(),
  ...[false, true].map(async (phone) => {
    const t = await open(phone ? 'lab-phone' : 'lab', '', { phone });
    await t.page.click('#bench'); await t.page.waitForTimeout(2500);
    check('the workbench runs', await t.state(() => lostRobot.bench.lab.time) > 0.5);
    await t.page.click('#labTries button:nth-child(4)');
    check('a thing to try sets the knobs', await t.state(() => lostRobot.bench.lab.me.filter.n) === 5);
    await t.page.focus('#labKnobs input'); for (let i = 0; i < 5; i++) await t.page.keyboard.press('ArrowRight');
    check('knobs turn by keyboard, and act', Math.abs(await t.state(() => lostRobot.bench.lab.knobs.speed) - 1.2) < 0.01, await t.page.textContent('#labKnobs output'));
    await t.page.waitForTimeout(3000); await t.shot('open');
    await t.page.keyboard.press('Escape');
    check('Escape leaves the workbench', await t.state(() => lostRobot.screen) === 'title');
    await t.done();
  }),
  (async () => {
    const t = await open('race', '?race&seed=5&auto=1.1', { phone: true });
    await t.until(() => lostRobot.game.rival._box && lostRobot.game.rival.ticks > 10);
    const off = await t.state(() => { const { _box: b, _view: v } = lostRobot.game.rival; return Math.hypot(v[0] - b[0] - b[2] / 2, v[1] - b[1] - b[3] / 2); });
    check('the explorer\'s map is in its panel from the start', off < 0.6, `${off.toFixed(1)} m off`);
    await t.page.waitForTimeout(9000); await t.shot('9s');
    await t.until(() => lostRobot.screen === 'end', 100000);
    await t.page.click('[data-who="rival"]'); await t.page.waitForTimeout(1200); await t.shot('rival-map');
    check('the race ends and shows both maps', true, await t.page.textContent('#endTitle'));
    await t.done();
  })(),
  // Haste is about running: a newcomer has to be told how.
  ...[false, true].map(async (phone) => {
    const t = await open(phone ? 'hint-touch' : 'hint-keys', '?floor=haste&seed=1', { phone });
    await t.until(() => /shift|further/i.test(document.querySelector('#whisper').textContent), 30000);
    const said = await t.page.textContent('#whisper');
    check(`Haste says how to run, ${phone ? 'touch' : 'keys'}`, (phone ? /drag further/i : /shift/i).test(said), said);
    await t.done();
  }),
  (async () => {
    const t = await open('hint-late', '?floor=haste&seed=1');
    await t.page.keyboard.down('Shift'); await t.page.keyboard.down('ArrowRight');
    await t.until(() => lostRobot.game.runTime > 1.5);
    await t.page.keyboard.up('ArrowRight'); await t.page.keyboard.up('Shift');
    await t.page.waitForTimeout(1500);
    const said = await t.page.textContent('#whisper');
    check('nobody who has run is told how to run', !/shift|further/i.test(said), said);
    await t.done();
  })(),
  // Enter and Space also press the focused button, which leaves the reveal.
  ...['Enter', 'Space'].map(async (key) => {
    const t = await open(`skip-${key}`, '?floor=light&seed=1');
    await t.until(() => lostRobot.game.time > 0.1);
    await t.state(() => { lostRobot.game.battery = 0.1; });
    await t.until(() => lostRobot.screen === 'end');
    await t.page.keyboard.press(key); await t.page.waitForTimeout(500);
    const [screen, telling] = await t.state(() => [lostRobot.screen, document.body.classList.contains('telling')]);
    check(`${key} skips to the end of the reveal, not past it`, screen === 'end' && !telling, screen);
    await t.page.keyboard.press(key);
    check(`${key} again goes on`, await t.state(() => lostRobot.screen) === 'play');
    await t.done();
  }),
  (async () => {
    const t = await open('low-window', '?lab=run');
    await t.page.setViewportSize({ width: 1366, height: 650 }); await t.page.waitForTimeout(500);
    const [top, end] = await t.state(() => { const at = (q) => document.querySelector(q).getBoundingClientRect(); return [at('#labTries').top - at('#lab header').bottom, at('#labKey').top - at('#labBack').bottom]; });
    check('a low window: the workbench does not lie over itself', top >= 0 && end >= 0, `${top.toFixed(0)} and ${end.toFixed(0)} px free`);
    await t.done();
  })(),
  (async () => {
    const t = await open('cut-hint', '?floor=haste&seed=1');
    await t.page.keyboard.down('Shift'); await t.page.keyboard.down('ArrowRight');
    await t.until(() => { const w = document.querySelector('#whisper'); if (!w.classList.contains('why')) return false; lostRobot.game.emit('exitSeen'); return true; }, 30000);
    await t.until(() => /door/.test(document.querySelector('#whisper').textContent));
    await t.page.keyboard.press('m'); // saves
    const counted = await t.state(() => Object.values(JSON.parse(localStorage.getItem('lost-robot')).hints).reduce((a, b) => a + b, 0));
    check('a hint pushed aside before it could be read may come back', counted === 0, `${counted} counted as said`);
    await t.done();
  })(),
  (async () => {
    const t = await open('opening', '?floor=haste&seed=1');
    await t.until(() => /^Running is quick/.test(document.querySelector('#whisper').textContent));
    await t.until(() => lostRobot.game.time > 0.05);
    const at = await t.state(() => lostRobot.game.time);
    await t.until(() => !/^Running is quick/.test(document.querySelector('#whisper').textContent) || !document.querySelector('#whisper').classList.contains('show'));
    const stood = await t.state(() => lostRobot.game.time) - at;
    check('the line that explains Haste stays long enough to read', stood > 5, `${stood.toFixed(1)} s`);
    await t.done();
  })(),
  (async () => {
    const t = await open('race-wall', '?race&seed=5');
    await t.page.keyboard.down('ArrowDown');
    await t.until(() => lostRobot.game.bumps > 0);
    await t.page.waitForTimeout(200);
    const said = await t.page.textContent('#whisper');
    check('a race, which shows no battery, does not talk about one', !/battery/i.test(said), said);
    await t.done();
  })(),
  // The picture must not know where the robot really is, or what is really there.
  ...['haste', 'wet', 'twins', 'someone', 'blackout', 'haste+think', 'twins+think'].map(async (floor) => {
    const [id, thinking] = floor.split('+'), t = await open(`honest-${id}${thinking || ''}`, `?floor=${id}&seed=3&auto=vet`);
    await t.until(() => lostRobot.game.time > 5);
    if (thinking) await t.page.keyboard.press('t');
    const [truth, belief] = await t.state(() => {
      const { game, view } = lostRobot, me = game.me, { body, filter } = me;
      const look = () => { view.draw(game, 1, 0, 50, null, { heading: 0, lamp: 1 }); lostRobot.think(); return view.ctx.getImageData(0, 0, view.el.width, view.el.height).data; };
      const diff = (a, b) => { let n = 0; for (let i = 0; i < a.length; i += 4) if (a[i] !== b[i] || a[i + 1] !== b[i + 1] || a[i + 2] !== b[i + 2]) n++; return n; };
      look(); const a = look();
      body.pose = [body.pose[0] + 2, body.pose[1] + 1, body.pose[2] + 1]; body.wet = !body.wet;
      me.error = me.worstError = 9; lostRobot.rec.last.real = [3, 3, 0]; lostRobot.rec.last.error = 9; game.world.occ.fill(1); game.world.exit = [1, 1]; game.world.wet = [[2, 2]];
      const b = look();
      for (let i = 0; i < filter.n; i++) { filter.x[i] += 0.5; filter.px[i] += 0.5; if (i % 2) filter.y[i] += 0.3; }
      return [diff(a, b), diff(b, look())];
    });
    check(`${floor}: moving the true robot and walls changes no pixel, moving the particles does`, truth === 0 && belief > 1000, `${truth} and ${belief}`);
    await t.done();
  }),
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
