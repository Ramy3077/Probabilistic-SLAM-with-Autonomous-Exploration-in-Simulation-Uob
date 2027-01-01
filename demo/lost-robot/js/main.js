// Screens, the clock, and what is said when. The rules live in game.js.
import { LEVELS } from './levels.js';
import { generateFloor } from './generator.js';
import { Game } from './game.js';
import { Autopilot, Veteran, Newcomer } from './autopilot.js';
import { Renderer } from './render.js';
import { Reveal } from './reveal.js';
import { letter, wordPath } from './letters.js';
import { ending, swiftAsks, swiftSays } from './story.js';
import { Sound } from './audio.js';
import { Input } from './input.js';
import { Recorder, cm } from './record.js';
import { Hints, QUIET, reading } from './hints.js';
import { lesson } from './lessons.js';
import { Replay, beams, guesses, average, GOOD } from './thought.js';
import { Bench, keyOf } from './bench.js';
import * as R from './rules.js';

const $ = (id) => document.getElementById(id);
const view = new Renderer($('view'));
const input = new Input($('view'));
const sound = new Sound();
const calm = window.matchMedia('(prefers-reduced-motion: reduce)');
const params = new URLSearchParams(location.search);

const save = (() => {
  const blank = { done: [], depth: 0, sound: true, explain: true, hints: {}, losses: {}, swift: [], lately: [] };
  let data = blank;
  try { data = { ...blank, ...JSON.parse(localStorage.getItem('lost-robot') || '{}') }; } catch { /* private mode */ }
  return { data, write() { try { localStorage.setItem('lost-robot', JSON.stringify(data)); } catch { /* private mode */ } } };
})();

const RACE = { battery: 240, depth: 2 }; // sizes where the explorer takes about a minute
let screen = 'title', game = null, pilot = null, run = null;
let acc = 0, last = 0, reveal = null, said = new Set(), whisperUntil = 0, lowSaid = false, whisperKey = '';
let rivalFrame = 0;
let arrive = 0, leaving = 0; // s left of the way in, s since the end
let rec = null, hints = null, thinking = false, thinkAt = 0, toldAt = 0, taught = null, hinted = null;
const SLOW = 0.35; // how fast time runs while you look at what it thinks
const ARRIVE = 1.7, STRIKE = 0.6, LEAVE = 1.5;

// --- starting things ---
// run: {kind: 'floor', index} | {kind: 'endless', seed, depth} | {kind: 'race', seed}
function start(next) {
  run = next;
  let level;
  if (run.kind === 'floor') level = LEVELS[run.index];
  else if (run.kind === 'endless') level = generateFloor(run.seed, run.depth);
  else level = { ...raceFloor(), name: 'Race', battery: RACE.battery, line: 'The explorer has the same light, and never runs.' };
  run.try = (run.try || 0) + 1;
  game = new Game(level, { seed: params.has('seed') ? Number(params.get('seed')) : (Date.now() + run.try) % 100000, race: run.kind === 'race', losses: (run.kind === 'floor' ? save.data.losses[level.id] : run.losses) || 0 });
  rec = new Recorder(game.me); hints = new Hints(save.data.hints); taught = null; hinted = null; think(false);
  const auto = params.get('auto'); // ?auto=vet or ?auto=0.7 plays by itself, for tests and screenshots
  pilot = auto === null ? null : auto === 'vet' ? new Veteran(game) : auto === 'new' ? new Newcomer(game, { seed: Number(params.get('seed')) || 1 }) : new Autopilot(game, { speed: Number(auto) || R.WALK });
  said = new Set(); lowSaid = false; whisperUntil = 0; acc = 0;
  view.reset(); input.clear(); sound.start();
  letter($('floor'), level.name);
  letter($('arriveName'), level.name);
  const number = run.kind === 'floor' ? `Floor ${run.index + 1} of ${LEVELS.length}` : run.kind === 'race' ? 'First to the door' : 'Endless';
  $('arriveNumber').textContent = game.extra ? `${number}. A fuller battery this time.` : number;
  arrive = ARRIVE; leaving = 0; $('hud').classList.remove('leaving'); $('arrive').className = 'arrive in';
  sound.event({ type: 'arrive' });
  $('rival').hidden = !game.rival; $('think').hidden = !!game.rival;
  $('hud').classList.toggle('race', !!game.rival);
  $('battery').hidden = !!game.rival; // a race is decided by the door
  $('battery').setAttribute('aria-valuemax', Math.round(level.battery));
  show('play');
  $('whisper').classList.remove('show');
  say(level.line || (game.person ? 'Someone is down here.' : 'Find the door.'), Math.max(5, 1 + (level.line || '').length * 0.055)); // time to read it
}

// A race needs some building between the start and the door.
function raceFloor() {
  for (;; run.seed++) {
    const f = generateFloor(run.seed, RACE.depth);
    if (f.report.route > 14) return f;
  }
}

function show(name) {
  screen = name;
  aim();
  const sharp = name === 'end' || name === 'lesson';
  if (view.sharp !== sharp) { view.sharp = sharp; view.resize(); }
  document.body.dataset.screen = name;
  $('title').hidden = name !== 'title';
  $('hud').hidden = name !== 'play' && name !== 'paused';
  $('paused').hidden = name !== 'paused';
  $('end').hidden = name !== 'end'; $('lesson').hidden = name !== 'lesson'; $('lab').hidden = name !== 'lab';
  input.active = name === 'play';
  if (name !== 'play') { input.clear(); sound.hush(); }
  document.body.classList.toggle('telling', name === 'end' && !calm.matches);
  const focus = { title: 'begin', paused: 'resume', end: 'next', lesson: 'lessonNext', lab: 'labBack' }[name];
  if (focus) $(focus).focus({ preventScroll: true }); else document.activeElement?.blur?.();
}

// The robot sits clear of the title text and of the explorer's panel.
function aim() {
  const narrow = innerWidth <= 640;
  view.focus = screen === 'title' ? (narrow ? [0.5, 0.2] : [0.72, 0.5]) : game?.rival && narrow ? [0.5, 0.58] : [0.5, 0.5];
}

const BOLT = '<svg viewBox="0 0 16 16" aria-hidden="true"><path d="M9.5 1.5 3.5 9h4l-1 5.5 6-7.5h-4z"/></svg>'; // filled once earned

function home() {
  game = new Game(LEVELS[4], { seed: Math.floor(Math.random() * 1000), particles: 300 });
  pilot = new Autopilot(game);
  view.reset();
  $('floors').replaceChildren(...LEVELS.map((l, i) => {
    const li = document.createElement('li'), b = document.createElement('button');
    b.innerHTML = `<i aria-hidden="true">${i + 1}</i>${l.name}`;
    b.dataset.done = save.data.done.includes(l.id);
    const swift = save.data.swift.includes(l.id);
    if (swift) b.insertAdjacentHTML('beforeend', `<span class="swift" data-got="true">${BOLT}</span>`);
    if (b.dataset.done === 'true') b.setAttribute('aria-label', `${l.name}, done${swift ? ', swift' : ''}`);
    if (i === nextFloor()) b.dataset.next = true;
    b.onclick = () => start({ kind: 'floor', index: i });
    li.append(b);
    return li;
  }));
  const asks = LEVELS.find((l) => l.swift && save.data.done.includes(l.id));
  $('swift').hidden = !asks;
  if (asks) { $('swift').dataset.got = save.data.swift.includes(asks.id); $('swift').innerHTML = `${BOLT}<span>Swift: ${swiftAsks(asks)}</span>`; }
  const next = nextFloor();
  $('begin').textContent = next === 0 ? 'Begin' : 'Continue';
  $('best').textContent = save.data.depth ? `Deepest floor reached: ${save.data.depth}` : '';
  show('title');
}
const nextFloor = () => Math.max(0, LEVELS.findIndex((l) => !save.data.done.includes(l.id)));

// --- words ---
function say(text, seconds = 4, key = text) {
  if (!text || said.has(key)) return;
  said.add(key);
  if (hinted && game.time < hinted.until - 1.5) hints.forget(hinted.key); // pushed aside before it was read
  hinted = null;
  whisperKey = key;
  $('whisper').textContent = text;
  $('whisper').classList.remove('why');
  $('whisper').classList.add('show');
  whisperUntil = game.time + seconds;
}

// Warnings and news above are said at once. Tips and hints leave some quiet first.
const quiet = () => game.time > whisperUntil + QUIET;

// Why it is happening: quieter, and only when nothing else is being said.
function explain(frame) {
  if (!save.data.explain) return;
  const hint = hints.see(frame, game, quiet() && game.dock < 0.05 && game.state === 'play');
  if (!hint) return;
  whisperKey = ''; $('whisper').textContent = hint.text;
  $('whisper').classList.add('show', 'why');
  whisperUntil = game.time + reading(hint.text);
  hinted = { key: hint.key, until: whisperUntil };
}

// --- what it thinks ---
function think(on) {
  thinking = on; toldAt = -9;
  $('think').setAttribute('aria-pressed', String(on));
  $('thoughts').hidden = !on;
  $('hud').classList.toggle('thinking', on);
}
function thoughts(now) {
  const { ctx, dpr } = view, f = rec.last;
  if (!f) return;
  ctx.setTransform(1, 0, 0, 1, 0, 0); ctx.globalCompositeOperation = 'source-over'; ctx.globalAlpha = 1;
  ctx.fillStyle = 'rgba(5,7,10,0.55)'; ctx.fillRect(0, 0, view.el.width, view.el.height);
  const s = view.cam.s * dpr;
  view.world(ctx, dpr);
  beams(ctx, f, f.guesses.best, s, dpr, GOOD); average(ctx, f, s, dpr); guesses(ctx, f, s, dpr);
  if (now - toldAt < 0.25) return; // numbers that can be read
  toldAt = now;
  const { best, worst } = f.guesses, pc = (v) => `${Math.round(v * 100)}%`;
  $('tGuesses').textContent = f.rooms > 1 ? `${f.n} of them, in ${f.rooms} places.` : `${f.n} of them, spread ${cm(f.spread)}.`;
  $('tBeams').textContent = f.fired ? `${f.fired} a look, ${f.hits} met a wall.` : 'None. The light is out.';
  $('tFit').textContent = !f.fired ? 'Nothing to compare.' : best && worst && !Number.isNaN(best.fit) ? `Best guess ${pc(best.fit)}, worst ${pc(worst.fit)}. Hollow ones fit badly.` : 'No known wall in the light yet.';
  $('tMap').textContent = game.me.plan ? 'Given to it. It adds nothing.' : f.drew ? 'Drawing, from the average guess (dashed ring).' : !f.fired ? 'Waiting for light.'
    : f.fit < R.GAME_FILTER.searchBelowFit ? 'Waiting: what it sees does not fit.' : 'Waiting: the guesses are too far apart.';
}

function tips() {
  if (run.kind === 'floor' && run.index === 0) {
    const [x, y] = game.start, moved = Math.hypot(game.me.pose[0] - x, game.me.pose[1] - y);
    if (game.time > 3.5 && moved < 0.3) say(matchMedia('(pointer: coarse)').matches ? 'Drag anywhere to move.' : 'Arrow keys, or drag, to move.', 6, 'move');
    if (moved > 2.2 && quiet()) say('Stand still, and the light opens up.', 5, 'still');
  }
  // Haste is about running, so it has to say how.
  if (run.kind === 'floor' && run.index === 1 && quiet() && game.runTime < 0.3 && Math.abs(game.me.body.v) < R.WALK * 1.2) {
    say(matchMedia('(pointer: coarse)').matches ? 'Drag further to run.' : 'Hold Shift, or drag further, to run.', 6, 'run');
  }
  if (game.nearDoor && game.me.exitSeen && !game.needsPerson && game.inside < R.RING_SHARE) say('Get all of you inside the ring.', 4, 'ring');
}

function hear(e) {
  sound.event(e);
  if (e.type === 'bump') { view.bump(game); if (input.touched) navigator.vibrate?.(16); }
  if (e.type === 'feel' && e.to === 'sure') view.heal();
  if (e.type === 'found') view.robot.cheer();
  if (e.type === 'exitSeen' && !game.returning) say(game.needsPerson ? 'A door. Not without them.' : 'That is the door.', 3.5);
  if (e.type === 'feel' && e.to === 'lost' && !game.dark) say(game.me.modes.length > 1 ? 'You could be any of these.' : 'You are not sure any more. Stop and look.', 4, 'lost');
  if (e.type === 'feel' && e.to === 'sure' && whisperKey === 'lost') whisperUntil = Math.min(whisperUntil, game.time);
  if (e.type === 'found') say(game.returning ? 'They follow you. Take them back.' : 'They follow you. Find the door.', 4.5);
  if (e.type === 'wrongDoor') say('The door should be here.', 4);
  if (e.type === 'lampOff') say('Dark. The wheels are all you have.', 3);
  if (e.type === 'bump' && !game.rival) say('Walls cost battery.', 2.5);
  if (e.type === 'won' || e.type === 'lost') finish();
}

function hud() {
  const share = game.battery / game.capacity, low = share < 0.25;
  $('charge').style.transform = `scaleX(${Math.max(0, share)})`;
  const s = String(Math.ceil(game.battery));
  if ($('seconds').textContent !== s) {
    $('seconds').textContent = s;
    $('battery').setAttribute('aria-valuenow', s);
    $('battery').dataset.low = low;
    $('batteryWord').textContent = low ? 'Battery low' : 'Battery';
  }
  if (low && !lowSaid) { lowSaid = true; sound.event({ type: 'low' }); }
  const f = $('feel');
  if (f.dataset.feel !== game.feeling) {
    f.dataset.feel = game.feeling;
    $('feelWord').textContent = { sure: 'Sure', unsure: 'Unsure', lost: 'Lost' }[game.feeling];
  }
  f.style.setProperty('--gap', Math.min(9, game.feeling === 'lost' ? 9 : game.me.filter.spread * 20).toFixed(1));
  if (game.time > whisperUntil || game.dock > 0.05) $('whisper').classList.remove('show');
  if (game.rival) {
    // Its panel changes slowly, so it need not cost every frame.
    if (rivalFrame++ % 4 === 0) view.drawRival($('rivalView'), game.rival);
    const c = game.rival.brain.choice;
    const text = !c ? 'is looking around.' : c.door ? `has seen the door, ${c.cost.toFixed(1)} m away.`
      : `heads for the best unknown edge: ${c.size > 60 ? 'a big one' : c.size > 20 ? 'a middling one' : 'a small one'}, ${c.cost.toFixed(1)} m away.`;
    if ($('rivalSays').textContent !== text) $('rivalSays').textContent = text;
  }
}

// --- the end of a floor ---
function finish() {
  const s = game.summary(), won = game.state === 'won';
  if (won && run.kind === 'floor' && !save.data.done.includes(game.level.id)) save.data.done.push(game.level.id);
  if (won && run.kind === 'endless') save.data.depth = Math.max(save.data.depth, run.depth);
  save.write();
  if (run.kind === 'floor') save.data.losses[game.level.id] = won ? 0 : (save.data.losses[game.level.id] || 0) + 1; else run.losses = won ? 0 : (run.losses || 0) + 1;
  rec.stop(); think(false);
  taught = save.data.explain && !game.rival ? lesson(rec, game, save.data.lately) : null;
  if (taught) save.data.lately = [taught.id, ...save.data.lately].slice(0, 2);
  const swift = run.kind === 'floor' && won && game.level.swift;
  if (swift && s.swift && !save.data.swift.includes(game.level.id)) save.data.swift.push(game.level.id);
  save.write();
  const told = ending(game, run.kind);
  letter($('endTitle'), told.title);
  $('endLine').textContent = told.line;
  $('endAdvice').textContent = told.advice;
  $('endAdvice').hidden = !told.advice;
  $('endSwift').hidden = !swift;
  if (swift) { $('endSwift').dataset.got = s.swift; $('endSwift').lastChild.textContent = swiftSays(game.level, s); }
  const facts = [['Time', `${s.time.toFixed(0)} s`], ['Walls right', `${Math.round(s.wallsRight * 100)}%`], ['Time lost', `${s.lostTime.toFixed(0)} s`], ['Knocks', s.bumps]];
  if (won && !game.rival) facts.splice(1, 0, ['Battery left', Math.round(s.battery)]);
  $('facts').replaceChildren(...facts.map(([k, v]) => {
    const d = document.createElement('div'), dt = document.createElement('dt'), dd = document.createElement('dd');
    dt.textContent = k; dd.textContent = v; d.append(dt, dd);
    return d;
  }));
  const lastFloor = run.kind === 'floor' && run.index === LEVELS.length - 1;
  onward = !won ? 'Try again' : run.kind === 'race' ? 'Another building' : lastFloor ? 'Keep going down' : 'Next floor';
  $('next').textContent = taught ? 'Next' : onward;
  $('again').hidden = !won && !taught; $('again').textContent = won ? 'Again' : 'Try again';
  $('who').hidden = !game.rival;
  reveal = { at: 0, mode: 'both', who: 'me', told: false, tale: { me: new Reveal(game, game.me), rival: game.rival && new Reveal(game, game.rival) } };
  press('mode', 'both'); press('who', 'me'); names('me');
  $('whisper').classList.remove('show');
  $('hud').classList.add('leaving');
  leaving = 1e-6; // the frame loop takes it from here
}

// --- one moment of it, explained ---
let onward = '', replay = null, card = 0;
function teach() {
  if (!taught) return advance();
  replay = new Replay(rec, taught); card = 0;
  letter($('lessonTitle'), taught.title);
  const f = rec.frames[taught.at];
  $('lessonFrom').textContent = `From your run, ${Math.round(f.time)} seconds in`;
  $('lessonTry').hidden = !bench.fits(taught.id);
  turn(0);
  show('lesson');
}
function turn(k) {
  card = k;
  const c = taught.cards[k], last = k === taught.cards.length - 1;
  replay.card(c);
  $('lessonText').textContent = c.text;
  $('lessonKey').replaceChildren(...keyOf(c.show, rec.frames[c.hold === undefined ? taught.at : Math.max(c.hold, taught.from)]));
  $('lessonNext').textContent = last ? onward : 'Next';
  $('lessonSkip').hidden = last;
  $('lessonDots').replaceChildren(...taught.cards.map((_, i) => { const d = document.createElement('li'); d.dataset.on = i === k; return d; }));
}
const nextCard = () => (card < taught.cards.length - 1 ? turn(card + 1) : advance());

function advance() {
  const won = game.state === 'won';
  if (!won) return start(run);
  if (run.kind === 'floor') return run.index < LEVELS.length - 1 ? start({ kind: 'floor', index: run.index + 1 }) : start({ kind: 'endless', seed: newSeed(), depth: 1 });
  if (run.kind === 'endless') return start({ kind: 'endless', seed: run.seed, depth: run.depth + 1 });
  return start({ kind: 'race', seed: newSeed() });
}
const newSeed = () => (params.has('seed') ? Number(params.get('seed')) : Math.floor(Math.random() * 1e6));

function names(who) {
  const me = who === 'me';
  document.querySelector('[data-mode="mine"]').textContent = me ? 'Your map' : 'Its map';
  $('thought').textContent = me ? 'Where you thought you were' : 'Where it thought it was';
  $('facts').style.visibility = me ? '' : 'hidden'; // these numbers are the player's
  $('was').textContent = me ? 'Where you were' : 'Where it was';
}

function press(group, value) {
  for (const b of $(group).children) b.setAttribute('aria-pressed', String(Object.values(b.dataset)[0] === value));
}

// The reveal plays once; any key or tap goes straight to its end.
function toldAll() {
  if (screen !== 'end' || reveal.told) return;
  reveal.told = true;
  document.body.classList.remove('telling');
  sound.event({ type: 'told', won: game.state === 'won' });
}

// --- clock ---
function frame(ms) {
  requestAnimationFrame(frame);
  const dt = Math.min(0.1, (ms - last) / 1000 || 0);
  last = ms;
  view.calm = calm.matches;
  if (screen === 'end') {
    const b = $('space').getBoundingClientRect(), tale = reveal.tale[reveal.who];
    const k = calm.matches || reveal.told ? 1 : Math.min(1, (performance.now() - reveal.at) / 1000 / tale.seconds);
    tale.draw(view, reveal.mode, k, { x: b.x, y: b.y, w: b.width, h: b.height }, ms / 1000);
    sound.tale(tale.gap(Math.floor(tale.at(k))), k);
    if (k >= 1) toldAll();
    return;
  }
  if (screen === 'lesson') { const b = $('lessonSpace').getBoundingClientRect(); replay.draw(view, { x: b.x, y: b.y, w: b.width, h: b.height }, dt, calm.matches); return; }
  if (screen === 'lab') { view.pace(dt); bench.frame(dt, calm.matches, ms / 1000); return; }
  const cmd = pilot ? null : input.command();
  let heading = cmd?.heading ?? null;
  if (screen === 'play' && arrive > 0) {
    const was = arrive;
    arrive -= dt;
    if ((cmd && cmd.throttle) && arrive > STRIKE) arrive = STRIKE; // no waiting for those who know
    if (was > STRIKE && arrive <= STRIKE) { sound.event({ type: 'strike' }); $('arrive').className = 'arrive out'; }
  } else if (leaving) {
    leaving += dt;
    if (leaving > (calm.matches ? 0.05 : LEAVE)) { leaving = 0; show('end'); reveal.at = performance.now(); return; }
  } else if (screen !== 'paused') {
    acc = Math.min(acc + dt * (thinking && screen === 'play' ? SLOW : 1), R.DT * 3);
    while (acc >= R.DT) {
      acc -= R.DT;
      const go = pilot ? pilot.command() : input.command();
      heading = go.heading;
      game.tick(go);
      const frame = screen === 'play' ? rec.note(game.time, game.feeling) : null;
      const events = game.drain();
      if (screen === 'play') { events.forEach(hear); if (game.state === 'play') { tips(); explain(frame); } }
      else if (game.state !== 'play') { home(); return; }
    }
  }
  if (pilot) heading = heading ?? pilotHeading;
  pilotHeading = heading;
  // The tube flickers on when you arrive, and dies when the battery does.
  const lit = 1 - arrive / STRIKE;
  let lamp = screen !== 'play' || arrive <= 0 ? 1 : calm.matches ? Math.max(0, Math.min(1, lit)) : arrive > STRIKE ? 0 : lit > 0.8 ? 1 : [0.5, 0, 0.8, 0.1, 0.9, 0.6][Math.floor(lit * 7)] ?? 1;
  const gone = leaving / LEAVE;
  if (leaving && game.state === 'lost' && game.reason === 'battery') lamp = Math.max(0, 1 - gone * 2.2);
  view.pace(dt);
  view.draw(game, Math.min(1, acc / R.DT), dt, ms / 1000, screen === 'play' ? input.drag : null, { heading, lamp, gone });
  if (thinking && screen !== 'title' && !leaving) thoughts(ms / 1000);
  if (screen === 'title') tear(view.doubt, game.me.filter.spread);
  if (screen === 'play') { hud(); if (!leaving && arrive <= 0) sound.update(game, dt); }
}
let pilotHeading = null;

// The name on the title is drawn three times, and stands apart by as much as
// the robot wandering behind it is unsure.
function tear(doubt, spread) {
  const gap = 0.05 + Math.min(0.7, spread * 1.1 + doubt * 0.25);
  $('mark').style.setProperty('--gap', gap.toFixed(3));
}
function mark() {
  const a = wordPath('LOST'), b = wordPath('ROBOT');
  // The O of LOST is a room with its door open, and a light on inside.
  const lost = a.d.replace('M6.9 0L8.9 0L9.9 1L9.9 5L8.9 6L6.9 6L5.9 5L5.9 1L6.9 0', 'M9.9 4L9.9 5L8.9 6L6.9 6L5.9 5L5.9 1L6.9 0L8.9 0L9.9 1L9.9 2');
  const copy = (k) => `<g class="copy c${k}"><path d="${lost}"/><path d="${b.d}" transform="translate(0 8.4)"/></g>`;
  const svg = document.createElement('span');
  svg.setAttribute('aria-hidden', 'true');
  svg.innerHTML = `<svg viewBox="-1.4 -1 ${b.w + 2.8} 16.4"><circle class="lamp" cx="7.9" cy="3" r="0.62"/>${copy(0)}${copy(1)}${copy(2)}</svg>`;
  $('mark').append(svg);
}

// --- buttons ---
$('begin').onclick = () => start({ kind: 'floor', index: nextFloor() });
$('endless').onclick = () => start({ kind: 'endless', seed: newSeed(), depth: 1 });
$('race').onclick = () => start({ kind: 'race', seed: newSeed() });
const pause = () => { if (screen === 'play' && game.state === 'play') show('paused'); };
$('pause').onclick = pause;
$('resume').onclick = () => show('play');
$('restart').onclick = () => start(run);
$('quit').onclick = home;
$('home').onclick = home;
$('next').onclick = teach;
$('lessonNext').onclick = nextCard;
$('lessonSkip').onclick = advance;
$('lessonTry').onclick = () => { bench.open(taught.id); labFrom = 'lesson'; show('lab'); };
$('bench').onclick = () => { bench.open(); labFrom = 'title'; show('lab'); };
const leaveLab = () => { if (labFrom === 'lesson') show('lesson'); else home(); };
$('labBack').onclick = leaveLab;
// Press for a moment to hold it open, tap to leave it open.
const press1 = () => { if (screen !== 'play' || arrive > 0 || game.rival || game.state !== 'play') return; thinkAt = performance.now(); if (thinking) { think(false); thinkAt = -1; } else think(true); };
const release1 = () => { if (thinkAt > 0 && performance.now() - thinkAt > 350) think(false); thinkAt = 0; };
$('think').addEventListener('pointerdown', (e) => { e.preventDefault(); press1(); });
for (const t of ['pointerup', 'pointercancel']) window.addEventListener(t, release1);
$('think').addEventListener('click', (e) => { if (e.detail === 0) { press1(); thinkAt = 0; } }); // from the keyboard or a screen reader
window.addEventListener('keyup', (e) => { if (e.code === 'KeyT') release1(); });
$('again').onclick = () => start(run);
$('mode').onclick = (e) => { const m = e.target.dataset.mode; if (m) { reveal.mode = m; press('mode', m); } };
$('who').onclick = (e) => { const w = e.target.dataset.who; if (w) { reveal.who = w; press('who', w); names(w); } };
function setExplain(on) {
  save.data.explain = on; save.write();
  if (!on) $('whisper').classList.contains('why') && (whisperUntil = 0);
  for (const id of ['explain', 'explain2']) { $(id).textContent = on ? 'Explanations on' : 'Explanations off'; $(id).setAttribute('aria-pressed', on); }
}
$('explain').onclick = $('explain2').onclick = () => setExplain(!save.data.explain);
function setSound(on) {
  save.data.sound = on; save.write();
  sound.setOn(on);
  for (const id of ['sound', 'sound2']) { $(id).textContent = on ? 'Sound on' : 'Sound off'; $(id).setAttribute('aria-pressed', on); }
}
$('sound').onclick = $('sound2').onclick = () => { setSound(!save.data.sound); };
window.addEventListener('pointerdown', () => toldAll());
document.addEventListener('click', (e) => { if (e.target.closest('button')) sound.event({ type: 'press' }); });
window.addEventListener('keydown', (e) => {
  // The key that skips the reveal must not also press the focused button.
  if (screen === 'end' && (e.repeat || !reveal.told) && ['Enter', 'NumpadEnter', 'Space'].includes(e.code)) e.preventDefault();
  if (screen === 'lesson' && e.repeat && ['Enter', 'NumpadEnter', 'Space'].includes(e.code)) e.preventDefault(); // a held key must not flip every page
  if (e.repeat) return;
  toldAll();
  if (e.code === 'Escape' || e.code === 'KeyP') { if (screen === 'play') pause(); else if (screen === 'paused') show('play'); }
  if (e.code === 'KeyT' && !e.metaKey && !e.ctrlKey) press1();
  if (e.code === 'Escape') { if (screen === 'lesson') advance(); else if (screen === 'lab') leaveLab(); }
  if (screen === 'lesson' && e.code === 'ArrowRight') nextCard();
  if (screen === 'lesson' && e.code === 'ArrowLeft' && card > 0) turn(card - 1);
  if (e.code === 'KeyM') setSound(!save.data.sound);
});
document.addEventListener('visibilitychange', () => { if (document.hidden) pause(); });
window.addEventListener('blur', () => { if (!params.has('auto')) pause(); });
window.addEventListener('resize', () => { view.resize(); aim(); });

const bench = new Bench(view, $);
let labFrom = 'title';
mark();
letter($('pausedTitle'), 'Paused'); letter($('labTitle'), 'Workbench');
setSound(save.data.sound); setExplain(save.data.explain);
home();
if (params.has('floor')) start({ kind: 'floor', index: Math.max(0, LEVELS.findIndex((l) => l.id === params.get('floor'))) });
else if (params.has('depth')) start({ kind: 'endless', seed: newSeed(), depth: Number(params.get('depth')) });
else if (params.has('lab')) { bench.open(params.get('lab')); show('lab'); }
else if (params.has('race')) start({ kind: 'race', seed: newSeed() });
requestAnimationFrame(frame);
window.lostRobot = { get game() { return game; }, get screen() { return screen; }, get run() { return run; }, get rec() { return rec; }, get taught() { return taught; }, get bench() { return bench; }, think: () => { if (thinking) thoughts(last / 1000); }, view }; // for the browser tests
