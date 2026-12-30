"""Wall stall, StallGuard off against on, in the 2D simulator (not Webots).

The robot drives into a wall of the Rooms world, pushes for 34 s with its
wheels turning, then reverses out for 6 s. The poses and seeds were not used
while writing slam/stall_guard.py. A second table counts false alarms: ticks
flagged as stalled on the ordinary drives of scripts/bench_closure.py.

Seeds start at 100: a first version was evaluated on 0-11, raised false alarms
on 12% of driving ticks, and was fixed on the dev worlds, so those are spent.

    python scripts/bench_stall.py       # about 4 minutes on 4 cores
"""
from __future__ import annotations

import argparse
import json
import math
import statistics
from concurrent.futures import ProcessPoolExecutor

import closure_run as cr
import closure_worlds
import numpy as np
from bench_closure import write_csv
from sim import SimRobot, World
from slam.stall_guard import StallGuard

PUSH_S, BACK_S = 34.0, 6.0
# (x, y, heading): head-on, shallow and steep angles, a corner, near a doorway
STARTS = {"head_on": (-3.5, 2.0, math.pi), "shallow": (-4.3, -1.0, math.pi / 2 + 0.3), "steep": (-2.0, 3.8, 1.1),
          "corner": (-1.2, -4.0, -0.9), "right_room": (3.0, 3.5, 0.4)}


def stall(a):
    start, seed, guarded = a
    spec = json.loads((closure_worlds.MAPS / "rooms.json").read_text())
    spec["start"] = STARTS[start]
    world = World(spec)
    robot = SimRobot(world, np.random.default_rng(seed), 1.0)
    guard = StallGuard(cr.sample_motion_diffdrive) if guarded else None
    slam = cr.ParticleFilterSLAM(
        cr.OccupancyGrid(cr.GridSpec(world.res, world.width, world.height, world.origin_x, world.origin_y, 0.85, -0.4)),
        world.start.copy(), guard.motion_model if guard else cr.sample_motion_diffdrive,
        cr.FastSLAMConfig(num_particles=40), np.random.default_rng(seed + 10**6))
    odom, err, bumped, poses = (0.0, 0.0), [], 0, []
    for k in range(int((PUSH_S + BACK_S) / cr.DT)):
        scan = cr.LaserScan(*robot.scan(), 0.1, cr.LIDAR_MAX_RANGE)
        if guard:
            guard.update(odom, cr.DT, scan)
        p = slam.step(odom, cr.DT, scan)
        err.append(math.hypot(p[0] - robot.pose[0], p[1] - robot.pose[1]))
        poses.append((None, None, robot.pose.copy()))
        robot.set_velocity_vw(*((0.5, 0.0) if k * cr.DT < PUSH_S else (-0.3, 0.2)))
        odom = robot.advance(cr.DT)
        bumped += robot.bumped
    return dict(start=start, seed=seed, guard=guarded, stalled_ticks=bumped, final_err_m=err[-1], max_err_m=max(err),
                wall_f1=cr.wall_f1(world, cr.visible_walls(world, poses), slam.grid))


def false_alarms(a):
    world_name, noise, seed = a
    _, log = cr.record(world_name, seed, noise)
    guard = StallGuard(cr.sample_motion_diffdrive)
    wrong = 0
    truth = np.array([p for *_, p in log])
    for k, (odom, scan, _) in enumerate(log):
        flagged = guard.update(odom, cr.DT, cr.LaserScan(*scan, 0.1, cr.LIDAR_MAX_RANGE))
        moved = np.hypot(*(truth[k, :2] - truth[max(0, k - guard.window), :2]))
        wrong += bool(flagged and moved > guard.min_travel)
    return dict(world=world_name, noise=noise, seed=seed, ticks=len(log), false_alarms=wrong)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seeds", type=int, default=12)
    ap.add_argument("--jobs", type=int, default=cr.os.cpu_count())
    a = ap.parse_args()
    seeds = range(100, 100 + a.seeds)
    with ProcessPoolExecutor(a.jobs) as pool:
        rows = list(pool.map(stall, [(s, k, g) for s in STARTS for k in seeds for g in (False, True)]))
        alarms = list(pool.map(false_alarms, [(w, n, k) for w in closure_worlds.EVAL for n in (1.0, 2.0) for k in seeds]))
    write_csv(cr.ROOT / "results" / "bench_stall_runs.csv", rows)
    write_csv(cr.ROOT / "results" / "bench_stall_false_alarms.csv", alarms)
    print("| Start | Guard | Final error (m) | Worst error (m) | Wall F1 | Runs ending over 0.5 m |\n|---|---|---|---|---|---|")
    for s in list(STARTS) + ["all"]:
        for g in (False, True):
            rs = [r for r in rows if r["guard"] == g and s in (r["start"], "all")]
            v = lambda k: [r[k] for r in rs]  # noqa: E731
            pm = lambda k: f"{statistics.mean(v(k)):.2f} ± {statistics.stdev(v(k)):.2f}"  # noqa: E731
            print(f"| {s} | {'on' if g else 'off'} | {pm('final_err_m')} | {max(v('max_err_m')):.2f} | {pm('wall_f1')} | "
                  f"{sum(e > 0.5 for e in v('final_err_m'))} of {len(rs)} |")
    print(f"\nFalse alarms on ordinary drives: {sum(r['false_alarms'] for r in alarms)} of {sum(r['ticks'] for r in alarms)} ticks")


if __name__ == "__main__":
    main()
