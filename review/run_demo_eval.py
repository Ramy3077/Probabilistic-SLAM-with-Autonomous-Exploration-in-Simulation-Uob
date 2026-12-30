"""Autonomous demo loop on seeds the project's benchmark does not use (criterion 8)."""
import argparse
import csv
import json
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np

import eval_worlds as ew
import runner

SPEC = json.loads((ew.ROOT / "demo/maps/rooms.json").read_text())


def make(variant, noise, seed):
    if variant == "main":
        return runner.Demo(SPEC, num_particles=40, noise=noise, seed=seed)
    return runner.Demo(SPEC, num_particles=40, noise=noise, seed=seed, loop_closure="on" in variant,
                       stall_guard="guard" in variant)  # the browser demo ships "on+guard"


def run(job):
    variant, noise, seed = job
    runner.silence_prints()
    d, ms = make(variant, noise, seed), []
    while not d.done and d.step_count < 600 / runner.DT:
        t = time.perf_counter()
        d.step()
        ms.append((time.perf_counter() - t) * 1e3)
    f = d.frame()
    return dict(variant=variant, noise=noise, seed=seed, t=round(f["t"], 1), err=round(f["err"], 4),
                explored=round(f["explored"], 4), done=f["done"], reason=f["done_reason"],
                ms_median=round(np.median(ms), 2), ms_max=round(max(ms), 1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--variants", nargs="+", default=["main"])
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    jobs = [(v, n, s) for n in (1.0, 2.0) for s in range(7100, 7120) for v in a.variants]
    with ProcessPoolExecutor(a.jobs) as ex:
        rows = list(ex.map(run, jobs))
    with open(a.out, "w", newline="") as fh:
        w = csv.DictWriter(fh, rows[0].keys())
        w.writeheader()
        w.writerows(rows)
    for v in a.variants:
        for n in (1.0, 2.0):
            r = [x for x in rows if x["variant"] == v and x["noise"] == n]
            print(v, n, "err>0.5:", sum(x["err"] > .5 for x in r), "median err", np.median([x["err"] for x in r]),
                  "median explored", np.median([x["explored"] for x in r]), "done", sum(x["done"] for x in r),
                  "max ms", max(x["ms_max"] for x in r))
