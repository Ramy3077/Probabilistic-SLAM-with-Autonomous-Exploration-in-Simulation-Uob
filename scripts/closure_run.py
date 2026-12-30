"""Drive a scripted route once, then replay the same sensor data through the
SLAM code with loop closure off or on. Shared by the benchmark and the tuning runs."""
from __future__ import annotations

import math
import os
import sys
import time
from pathlib import Path

# One BLAS thread per process: the runs are already parallel, and competing
# thread pools turned 100 ms solves into seconds.
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT / "controllers" / "robot_controller"), str(ROOT / "demo" / "py"), str(ROOT / "scripts")]

import closure_worlds  # noqa: E402
from models.motion import sample_motion_diffdrive  # noqa: E402
from sim import LIDAR_MAX_RANGE, SimRobot, World  # noqa: E402
from slam.fastslam import FastSLAMConfig, ParticleFilterSLAM  # noqa: E402
from slam.loop_closure import LoopCloser, between, compose, wrap  # noqa: E402
from slam.occupancy import GridSpec, LaserScan, OccupancyGrid, distance_field  # noqa: E402

DT = 0.064
MAX_STEPS = 9000


def record(world_name, seed, noise=1.0, calibration=0.01):
    """Drive the route on the true pose. Returns (world, log of (odometry, scan, true pose)).

    calibration: sd of a fixed scale error on each wheel's encoder, drawn once
    per run. The demo simulator has none, so its odometry is unbiased and errs
    on the easy side; real wheel radii are off by about a percent."""
    spec, route = closure_worlds.get(world_name)
    world = World(spec)
    robot = SimRobot(world, np.random.default_rng(seed), noise)
    scale = 1.0 + np.random.default_rng([seed, 77]).normal(0.0, calibration, 2)
    odom, log, k = (0.0, 0.0), [], 1
    while k < len(route):
        if len(log) >= MAX_STEPS:
            raise RuntimeError(f"{world_name} seed {seed}: route not finished")
        scan = robot.scan()
        x, y, th = robot.pose
        log.append((odom, scan, robot.pose.copy()))
        while k < len(route) and math.hypot(route[k][0] - x, route[k][1] - y) < 0.25:
            k += 1
        if k == len(route):
            break
        e = wrap(math.atan2(route[k][1] - y, route[k][0] - x) - th)
        robot.set_velocity_vw(0.5 * math.cos(e) ** 4 if abs(e) < 1 else 0.0, max(-1.5, min(1.5, 2 * e)))
        vl, vr = robot.advance(DT)
        odom = (vl * scale[0], vr * scale[1])
    return world, log


def visible_walls(world, log):
    """Wall cells hit by a noise-free scan somewhere on the route."""
    seen = np.zeros_like(world.occ)
    a = np.linspace(-math.pi, math.pi, 720, endpoint=False)
    for _, _, (x, y, _) in log[::4]:
        r = world.raycast(x, y, a, LIDAR_MAX_RANGE)
        ok = np.isfinite(r)
        i, j = world.cell(x + r[ok] * np.cos(a[ok]), y + r[ok] * np.sin(a[ok]))
        inside = (i >= 0) & (i < world.height) & (j >= 0) & (j < world.width)
        seen[i[inside], j[inside]] = True
    return seen


def wall_f1(world, seen, grid, tol=0.10):
    """F1 of mapped wall cells against real ones, within tol metres."""
    est = grid.log_odds > 0
    if not est.any():
        return 0.0
    near = lambda m: distance_field(m, world.res, tol + world.res) <= tol + 1e-9  # noqa: E731
    precision = near(world.occ)[est].mean()
    recall = near(est)[seen].mean()
    return float(2 * precision * recall / max(1e-9, precision + recall))


def closer_report(closer, truth):
    """Score a LoopCloser against the true pose of every step.

    A closure is false when its relative pose is more than 0.5 m or 10 degrees
    from the true relative pose of the two keyframes it joins."""
    kf, kf_step = np.array(closer.poses), np.array(closer.kf_step)
    owner = np.clip(np.searchsorted(kf_step, np.arange(len(truth)), side="right") - 1, 0, len(kf) - 1)

    def rmse(p):    # keyframe error, weighted by how long the robot was at each
        e = np.hypot(*(np.asarray(p)[:, :2] - truth[kf_step, :2]).T)
        return float(np.sqrt((e[owner] ** 2).mean()))

    # Ablation: the same graph with its loop edges removed.
    chain = [truth[0]]
    for edge in closer.chain:
        chain.append(compose(chain[-1], edge.z))
    false = 0
    for edge in closer.loops:
        d = between(between(truth[kf_step[edge.i]], truth[kf_step[edge.j]]), edge.z)
        false += math.hypot(d[0], d[1]) > 0.5 or abs(d[2]) > math.radians(10)
    return dict(traj_rmse_m=rmse(kf), no_loops_rmse_m=rmse(chain), false_closures=false,
                closures=len(closer.loops), corrections=closer.stats["corrected"],
                rolled_back=closer.stats["rolled_back"], match_tries=closer.stats["tried"],
                max_correction_m=max([0.0] + closer.corrections))


def replay(world, log, seed, closure, particles=40, config=None, seen=None, trace=None, motion=sample_motion_diffdrive):
    spec = GridSpec(world.res, world.width, world.height, world.origin_x, world.origin_y, 0.85, -0.4)
    slam = ParticleFilterSLAM(OccupancyGrid(spec), world.start.copy(), motion,
                              FastSLAMConfig(num_particles=particles), np.random.default_rng(seed + 10**6))
    closer = LoopCloser(slam, config) if closure else None
    live, event_ms, update_ms = [], [], []
    t0 = time.process_time()
    for n, (odom, (ranges, amin, ainc), _) in enumerate(log):
        scan = LaserScan(ranges, amin, ainc, 0.1, LIDAR_MAX_RANGE)
        pose = slam.step(odom, DT, scan)
        if closer:
            t1 = time.process_time()
            ev = closer.update(pose, scan, odom, DT)
            ms = (time.process_time() - t1) * 1e3
            update_ms.append(ms)
            if ev:
                pose = ev.pose
                event_ms.append(ms)
                if trace:
                    trace(n, ev)
        live.append(np.array(pose))
    wall = time.process_time() - t0
    truth = np.array([p for *_, p in log])
    live = np.array(live)
    err = np.hypot(*(live[:, :2] - truth[:, :2]).T)
    out = {"steps": len(log), "live_rmse_m": float(np.sqrt((err ** 2).mean())), "final_err_m": float(err[-1]),
           "ms_per_step": wall / len(log) * 1e3}
    # Trajectory as known at the end of the run. Without closure nothing is
    # ever revised, so this is the live estimate.
    out["traj_rmse_m"] = out["live_rmse_m"]
    out.update(closures=0, false_closures=0, corrections=0, rolled_back=0, match_tries=0,
               max_correction_m=0.0, worst_update_ms=0.0)
    out["no_loops_rmse_m"] = float("nan")
    if closer:
        out.update(closer_report(closer, truth))
        out["worst_update_ms"] = max(update_ms)
    out["wall_f1"] = wall_f1(world, visible_walls(world, log) if seen is None else seen, slam.grid)
    return out, slam, closer
