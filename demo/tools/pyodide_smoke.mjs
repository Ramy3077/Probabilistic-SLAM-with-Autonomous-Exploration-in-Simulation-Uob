// Runs the built demo's corridor loop in the exact Pyodide version worker.js
// pins, until a loop closes. Pyodide is 32-bit: code that passes the normal
// test suite can still fail there (np.int64 is not the index type).
//
//   sh demo/build.sh && npm install --no-save pyodide@0.27.7
//   node demo/tools/pyodide_smoke.mjs [directory holding the Pyodide release files]
import { readFileSync } from "node:fs";
import { createRequire } from "node:module";
import { resolve } from "node:path";

const dist = new URL("../dist/", import.meta.url);
const read = (f) => readFileSync(new URL(f, dist), "utf8");
const url = read("worker.js").match(/PYODIDE = "([^"]+)"/)[1];
const pinned = url.match(/\/v([\d.]+)\//)[1];

const local = process.argv[2] && resolve(process.argv[2]);
const require = createRequire(import.meta.url);
const { loadPyodide, version } = require(local ? `${local}/pyodide.js` : "pyodide");
if (version !== pinned) throw new Error(`worker.js pins Pyodide ${pinned}, this is ${version}`);
const py = await loadPyodide(local ? { indexURL: local } : { packageCacheDir: ".pyodide-cache" });
await py.loadPackage("numpy");

for (const f of JSON.parse(read("core/manifest.json"))) {
  py.FS.mkdirTree("/app/core/" + f.split("/")[0]);
  py.FS.writeFile("/app/core/" + f, read("core/" + f));
}
py.FS.mkdirTree("/app/demo");
for (const f of ["sim.py", "runner.py"]) py.FS.writeFile("/app/demo/" + f, read("py/" + f));
py.globals.set("LOOP", read("maps/loop.json"));
console.log(py.runPython(`
import sys, json, time
sys.path[:0] = ["/app/core", "/app/demo"]
import numpy as np, runner
runner.silence_prints()
demo = runner.Demo(json.loads(LOOP), num_particles=20, seed=1001, loop_closure=True, stall_guard=True)
ms = []
while not demo.done and demo.step_count < 2600:
    t = time.perf_counter()
    demo.step()
    ms.append((time.perf_counter() - t) * 1e3)
f = demo.frame()
demo.closure_frame()
assert np.intp is not np.int64, "expected a 32-bit build"
assert f["done_reason"] == "patrol finished", f["done_reason"]
assert f["closures"] >= 1 and f["err"] < 0.4, (f["closures"], f["err"])
f"numpy {np.__version__}: {f['closures']} corrections, final error {f['err']:.2f} m, median step {np.median(ms):.0f} ms, longest {max(ms):.0f} ms"
`));
