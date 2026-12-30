"""Paired replay: the same recorded log through the filter without and with closure.

    python review/run_eval.py --variants off on --seeds 7100:7110 --out runs.csv
"""
from __future__ import annotations

import argparse
import csv
import math
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np

import eval_worlds as ew
from models.motion import sample_motion_diffdrive
from slam.fastslam import FastSLAMConfig, ParticleFilterSLAM
from slam.loop_closure import LoopCloser
from slam.occupancy import GridSpec, LaserScan, OccupancyGrid


def build(variant, grid, start, rng):
    cfg = FastSLAMConfig(num_particles=40, beam_subsample=1)  # the demo's settings
    slam = ParticleFilterSLAM(grid, start, sample_motion_diffdrive, cfg, rng)
    slam.closer = LoopCloser(slam) if variant == "on" else None  # shipped defaults
    return slam


def closures(slam):
    """Accepted closures as (step_a, step_b, relative pose of b in a)."""
    c = slam.closer
    return [(c.kf_step[e.i], c.kf_step[e.j], e.z) for e in c.loops] if c else []


def rel(a, b):
    c, s = math.cos(a[2]), math.sin(a[2])
    dx, dy = b[0] - a[0], b[1] - a[1]
    return np.array([c * dx + s * dy, -s * dx + c * dy, math.remainder(b[2] - a[2], 2 * math.pi)])


def run(job):
    name, seed, variant, kw = job
    spec, amin, ainc, log = ew.record(name, seed, **kw)
    H, W = len(spec["rows"]), len(spec["rows"][0])
    # 3 m margin so that a drifted map is not cut off by the grid edge
    m = 60
    grid = OccupancyGrid(GridSpec(ew.RES, W + 2 * m, H + 2 * m, -m * ew.RES, -m * ew.RES))
    slam = build(variant, grid, log[0][2].copy(), np.random.default_rng([seed, 2]))
    err, herr, dt = [], [], []
    for u, ranges, truth in log:
        t = time.perf_counter()
        scan = LaserScan(ranges, amin, ainc, 0.1, 4.0)
        p = slam.step(u, ew.DT, scan)
        if slam.closer:
            ev = slam.closer.update(p, scan, u, ew.DT)
            p = ev.pose if ev else p
        dt.append((time.perf_counter() - t) * 1e3)
        err.append(math.hypot(p[0] - truth[0], p[1] - truth[1]))
        herr.append(abs(math.remainder(p[2] - truth[2], 2 * math.pi)))
    truths = [l[2] for l in log]
    cl = closures(slam)
    bad = 0
    for a, b, z in cl:
        e = rel(truths[a], truths[b]) - z
        bad += math.hypot(e[0], e[1]) > 0.5 or abs(math.remainder(e[2], 2 * math.pi)) > 0.26
    far = sum(math.dist(truths[a][:2], truths[b][:2]) > 2.0 for a, b, _ in cl)
    err, dt = np.array(err), np.array(dt)
    st = slam.closer.stats if slam.closer else {}
    f1 = ew.map_f1(slam.grid.log_odds[m:-m, m:-m], spec, log, amin, ainc)
    q = len(dt) // 4
    return dict(scenario=name, seed=seed, variant=variant, steps=len(log),
                final_err=round(err[-1], 4), rmse=round(float(np.sqrt((err ** 2).mean())), 4),
                max_err=round(err.max(), 4), final_herr_deg=round(math.degrees(herr[-1]), 2),
                map_f1=round(f1, 4), closures=len(cl), false_closures=int(bad),
                far_closures=far, corrected=st.get("corrected", 0), rolled_back=st.get("rolled_back", 0),
                ms_first_q=round(np.median(dt[:q]), 2), ms_last_q=round(np.median(dt[-q:]), 2),
                ms_p99=round(np.percentile(dt, 99), 2), ms_max=round(dt.max(), 1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--variants", nargs="+", default=["off"])
    ap.add_argument("--scenarios", nargs="+", default=list(ew.SCENARIOS))
    ap.add_argument("--seeds", default="7100:7110")
    ap.add_argument("--laps", type=float)
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    lo, hi = map(int, a.seeds.split(":"))
    jobs = [(s, k, v, {"laps": a.laps} if a.laps and "loop" in s and "no_" not in s else {})
            for k in range(lo, hi) for s in a.scenarios for v in a.variants]
    with ProcessPoolExecutor(a.jobs) as ex, open(a.out, "w", newline="") as fh:
        w = None
        for r in ex.map(run, jobs):
            if w is None:
                w = csv.DictWriter(fh, r.keys())
                w.writeheader()
            w.writerow(r)
            fh.flush()
            print(" ".join(f"{k}={v}" for k, v in r.items()), flush=True)
