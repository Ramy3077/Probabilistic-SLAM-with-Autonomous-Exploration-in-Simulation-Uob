// Runs the project's Python code in Pyodide, off the main thread.
const PYODIDE = "https://cdn.jsdelivr.net/pyodide/v0.27.7/full/";
importScripts(PYODIDE + "pyodide.js");

const DT = 0.064;
const WORLDS = ["rooms", "loop"];
const SHOW_CORRECTION = 0.15; // m; smaller corrections are applied without stopping to show them
const HOLD_MS = 3200;
let py = null;
let demo = null;
let run = 0;          // id of the current run, echoed so the page can drop stale frames
let holdUntil = 0;    // paused until then while the page shows a loop closing
let running = false;
let speed = 1; // sim seconds per wall second; 0 = as fast as possible
let budget = 0;
let last = 0;
let timer = null;

const status = (text, step, total = 4) => postMessage({ type: "status", text, step, total });

async function fetchText(path) {
  const r = await fetch(path);
  if (!r.ok) throw new Error(`${path}: HTTP ${r.status}`);
  return r.text();
}

async function boot() {
  // Fetch the project's own files while the runtime downloads.
  const modulesP = (async () => {
    const files = JSON.parse(await fetchText("core/manifest.json"));
    const sources = await Promise.all(files.map((f) => fetchText("core/" + f)));
    const simSrc = await Promise.all(["sim.py", "runner.py"].map((f) => fetchText("py/" + f)));
    return { files, sources, simSrc, mapTexts: await Promise.all(WORLDS.map((w) => fetchText(`maps/${w}.json`))) };
  })();
  modulesP.catch(() => {});
  status("Loading Python runtime (about 5 MB)\u2026", 1);
  py = await loadPyodide({ indexURL: PYODIDE, stdout: () => {}, stderr: (s) => console.warn(s) });
  status("Loading NumPy (about 3 MB)\u2026", 2);
  await py.loadPackage("numpy");

  status("Fetching the project's modules\u2026", 3);
  const { files, sources, simSrc, mapTexts } = await modulesP;
  py.FS.mkdirTree("/app/core");
  files.forEach((f, i) => {
    const dir = "/app/core/" + f.split("/")[0];
    py.FS.mkdirTree(dir);
    py.FS.writeFile("/app/core/" + f, sources[i]);
  });
  py.FS.mkdirTree("/app/demo");
  ["sim.py", "runner.py"].forEach((f, i) => py.FS.writeFile("/app/demo/" + f, simSrc[i]));

  status("Importing SLAM modules (fastslam, frontiers, path planner)\u2026", 4);
  py.globals.set("MAPS_JSON", `[${mapTexts.join(",")}]`);
  py.runPython(`
import sys, json
sys.path[:0] = ["/app/core", "/app/demo"]
import runner
runner.silence_prints()
MAPS = json.loads(MAPS_JSON)
`);
  const maps = Object.fromEntries(WORLDS.map((w, i) => [w, JSON.parse(mapTexts[i])]));
  postMessage({ type: "ready", files, maps });
}

function reset({ particles, noise, world, closure, id }) {
  if (demo) demo.destroy();
  py.globals.set("N_PARTICLES", particles);
  py.globals.set("NOISE", noise);
  py.globals.set("WORLD", WORLDS.indexOf(world));
  py.globals.set("CLOSURE", closure);
  demo = py.runPython("runner.Demo(MAPS[WORLD], num_particles=N_PARTICLES, noise=NOISE, loop_closure=CLOSURE, stall_guard=True)");
  run = id;
  holdUntil = 0;
  budget = 0;
  sendFrame();
}

function buf(f, key) {
  const p = f.get(key);
  const b = p.getBuffer();
  const out = b.data.slice();
  b.release();
  p.destroy();
  return out;
}

function sendFrame(stepMs = 0) {
  const f = demo.frame();
  const msg = {
    type: "frame",
    run,
    closures: f.get("closures"),
    edges: buf(f, "loop_edges"),
    step: f.get("step"),
    t: f.get("t"),
    err: f.get("err"),
    herr: f.get("herr"),
    spread: f.get("spread"),
    n: f.get("n"),
    explored: f.get("explored"),
    done: f.get("done"),
    doneReason: f.get("done_reason"),
    stepMs,
    true: buf(f, "true"),
    est: buf(f, "est"),
    particles: buf(f, "particles"),
    map: buf(f, "map"),
    frontiers: buf(f, "frontiers"),
    path: buf(f, "path"),
    ranges: buf(f, "ranges"),
  };
  f.destroy();
  postMessage(msg, [msg.map.buffer, msg.particles.buffer, msg.frontiers.buffer, msg.path.buffer, msg.ranges.buffer]);
}

// The map was just corrected: send the keyframes before and after.
function sendClosure() {
  const c = demo.closure_frame();
  const max = c.get("max_correction");
  const show = max >= SHOW_CORRECTION;
  postMessage({ type: "closure", run, show, holdMs: HOLD_MS, max, correction: c.get("correction"),
    before: buf(c, "old"), after: buf(c, "new"), trail: buf(c, "trail") });
  c.destroy();
  if (show) holdUntil = performance.now() + HOLD_MS;
}

function tick() {
  timer = null;
  if (!running || !demo) return;
  const now = performance.now();
  if (now < holdUntil) {
    last = now;
    timer = setTimeout(tick, 30);
    return;
  }
  const elapsed = Math.min(0.25, (now - last) / 1000);
  last = now;
  budget += speed === 0 ? Infinity : (elapsed * speed) / DT;
  const t0 = performance.now();
  let steps = 0;
  const before = demo.closure_count;
  // Step until caught up with the requested speed or 45 ms of work, then draw.
  try {
    while (budget >= 1 && performance.now() - t0 < 45 && !demo.done) {
      demo.step();
      budget -= 1;
      steps++;
      if (demo.closure_count !== before) break;
    }
    if (demo.closure_count !== before) sendClosure();
  } catch (err) {
    running = false;
    postMessage({ type: "error", text: String(err.message || err) });
    return;
  }
  if (speed === 0 || budget > 8) budget = Math.min(budget, 1);
  if (steps > 0) sendFrame((performance.now() - t0) / steps);
  if (demo.done) {
    running = false;
    return;
  }
  timer = setTimeout(tick, steps > 0 ? 0 : 8);
}

function setRunning(on) {
  running = on;
  if (on && !timer) {
    last = performance.now();
    tick();
  }
}

onmessage = async (e) => {
  const m = e.data;
  try {
    if (m.type === "boot") await boot();
    else if (m.type === "reset") reset(m);
    else if (m.type === "run") setRunning(m.on);
    else if (m.type === "speed") speed = m.value;
    else if (m.type === "noise" && demo) demo.set_noise(m.value);
  } catch (err) {
    running = false;
    postMessage({ type: "error", text: String(err && err.message ? err.message : err) });
  }
};
