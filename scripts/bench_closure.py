"""Loop closure off against on, in the 2D simulator (not Webots).

Scripted worlds: the robot drives a fixed route on its true pose, the sensor
stream is recorded once, and both arms replay exactly that recording. Rooms:
the full autonomous demo loop, where the two arms may drive differently.
Runs seeds 0..N-1; the settings were chosen on other worlds and seeds >= 1000.

    results/bench_closure_runs.csv      one row per run
    results/bench_closure_summary.csv   mean and sample sd per world and arm

Usage:
    python scripts/bench_closure.py            # 12 seeds, about 20 minutes on 4 cores
    python scripts/bench_closure.py --seeds 2 --worlds eval_maze
"""
from __future__ import annotations

import argparse
import csv
import json
import statistics
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import closure_run as cr
import closure_worlds
import numpy as np
import runner  # noqa: E402  (closure_run puts demo/py on the path)

CONDITIONS = {"standard": (1.0, 0.01), "hard": (2.0, 0.02)}  # simulator noise, wheel calibration sd
METRICS = ("traj_rmse_m", "live_rmse_m", "final_err_m", "wall_f1", "ms_per_step")


def run_scripted(world_name, condition, seed):
    noise, calibration = CONDITIONS[condition]
    world, log = cr.record(world_name, seed, noise, calibration)
    seen = cr.visible_walls(world, log)
    for closure in (False, True):
        out, _, _ = cr.replay(world, log, seed, closure, seen=seen)
        yield dict(world=world_name, condition=condition, seed=seed, closure=closure, **out)


def run_rooms(condition, seed):
    """Autonomous exploration in the demo's Rooms world. No calibration error here:
    this is the published demo loop as it ships."""
    runner.silence_prints()
    spec = json.loads((closure_worlds.MAPS / "rooms.json").read_text())
    for closure in (False, True):
        demo = runner.Demo(spec, num_particles=40, noise=CONDITIONS[condition][0], seed=seed, loop_closure=closure)
        truth, est = [], []
        t0 = time.process_time()
        while not demo.done and demo.step_count < cr.MAX_STEPS:
            truth.append(demo.robot.pose.copy())
            demo.step()
            est.append(demo.pose.copy())
        ms = (time.process_time() - t0) * 1e3 / demo.step_count
        truth, est = np.array(truth), np.array(est)
        log = [(None, None, p) for p in truth]
        e = np.hypot(*(est[:, :2] - truth[:, :2]).T)
        live = float(np.sqrt((e ** 2).mean()))
        row = dict(world="rooms", condition=condition, seed=seed, closure=closure, steps=demo.step_count,
                   live_rmse_m=live, final_err_m=float(e[-1]), ms_per_step=ms, traj_rmse_m=live,
                   closures=0, false_closures=0, corrections=0, rolled_back=0, match_tries=0,
                   max_correction_m=0.0, worst_update_ms=float("nan"),  # not timed separately here
                   no_loops_rmse_m=float("nan"),
                   wall_f1=cr.wall_f1(demo.world, cr.visible_walls(demo.world, log), demo.grid))
        if demo.closer:
            row.update(cr.closer_report(demo.closer, truth))
        yield row


def job(a):
    kind, condition, seed = a
    return list(run_rooms(condition, seed) if kind == "rooms" else run_scripted(kind, condition, seed))


def summarise(rows):
    out = []
    for world, cond in dict.fromkeys((r["world"], r["condition"]) for r in rows):
        for closure in (False, True):
            rs = [r for r in rows if (r["world"], r["condition"], r["closure"]) == (world, cond, closure)]
            s = dict(world=world, condition=cond, closure=closure, runs=len(rs))
            for m in METRICS + ("no_loops_rmse_m",):
                v = [r[m] for r in rs]
                s[m + "_mean"] = round(statistics.mean(v), 3)
                s[m + "_sd"] = round(statistics.stdev(v), 3) if len(v) > 1 and v[0] == v[0] else 0.0
            for m in ("closures", "false_closures", "corrections", "rolled_back"):
                s[m] = sum(r[m] for r in rs)
            s["runs_corrected"] = sum(r["corrections"] > 0 for r in rs)
            worst = max(r["worst_update_ms"] for r in rs)
            s["worst_update_ms"] = round(worst) if worst == worst else worst
            off = {r["seed"]: r for r in rows if (r["world"], r["condition"], r["closure"]) == (world, cond, False)}
            s["runs_worse_traj"] = sum(r["traj_rmse_m"] > off[r["seed"]]["traj_rmse_m"] + 0.02 for r in rs)
            s["runs_worse_map"] = sum(r["wall_f1"] < off[r["seed"]]["wall_f1"] - 0.02 for r in rs)
            out.append(s)
    return out


def write_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows({k: round(v, 4) if isinstance(v, float) else v for k, v in r.items()} for r in rows)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--worlds", nargs="+", default=list(closure_worlds.EVAL) + ["rooms"])
    ap.add_argument("--conditions", nargs="+", default=list(CONDITIONS), choices=list(CONDITIONS))
    ap.add_argument("--seeds", type=int, default=12)
    ap.add_argument("--jobs", type=int, default=cr.os.cpu_count())
    ap.add_argument("--out", type=Path, default=cr.ROOT / "results")
    a = ap.parse_args()
    jobs = [(w, c, s) for s in range(a.seeds) for w in a.worlds for c in a.conditions]
    rows = []
    with ProcessPoolExecutor(a.jobs) as pool:
        for n, f in enumerate(as_completed([pool.submit(job, j) for j in jobs]), 1):
            off, on = f.result()
            rows += [off, on]
            print(f"[{n}/{len(jobs)}] {on['world']:<13}{on['condition']:<9} seed {on['seed']:<3} "
                  f"traj {off['traj_rmse_m']:.2f} -> {on['traj_rmse_m']:.2f} m  walls {off['wall_f1']:.2f} -> {on['wall_f1']:.2f}  "
                  f"closures {on['closures']} (false {on['false_closures']})", flush=True)
    order = {j: k for k, j in enumerate((w, c, s) for w in a.worlds for c in a.conditions for s in range(a.seeds))}
    rows.sort(key=lambda r: (order[r["world"], r["condition"], r["seed"]], r["closure"]))
    write_csv(a.out / "bench_closure_runs.csv", rows)
    summary = summarise(rows)
    write_csv(a.out / "bench_closure_summary.csv", summary)

    pm = lambda s, m, d=2: f"{s[m + '_mean']:.{d}f} ± {s[m + '_sd']:.{d}f}"  # noqa: E731
    print("\n| World | Noise | Closure | Trajectory RMSE (m) | Final error (m) | Wall F1 | ms per step | Closures (false) | Worse runs: path, map |")
    print("|---|---|---|---|---|---|---|---|---|")
    for s in summary:
        on = s["closure"]
        print(f"| {s['world']} | {s['condition']} | {'on' if on else 'off'} | {pm(s, 'traj_rmse_m')} | {pm(s, 'final_err_m')} | "
              f"{pm(s, 'wall_f1')} | {pm(s, 'ms_per_step', 1)} | {str(s['closures']) + ' (' + str(s['false_closures']) + ')' if on else '-'} | "
              f"{str(s['runs_worse_traj']) + ', ' + str(s['runs_worse_map']) + ' of ' + str(s['runs']) if on else '-'} |")


if __name__ == "__main__":
    main()
