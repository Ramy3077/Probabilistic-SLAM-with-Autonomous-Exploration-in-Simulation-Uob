"""Loop closure: the optimiser, the map rebuild, and when it must and must not fire.

The end-to-end tests feed LoopCloser scans from the true pose together with a
drifted estimate, so they do not depend on the particle filter's luck."""
import json
import math
import sys
from pathlib import Path

import numpy as np
import pytest

import runner
from sim import World
from slam.fastslam import FastSLAMConfig, ParticleFilterSLAM
from slam.loop_closure import (Edge, LoopCloser, LoopClosureConfig, between, compose, integrate_points,
                               inverse, optimise_pose_graph)
from slam.occupancy import GridSpec, LaserScan, OccupancyGrid, update_map

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
import closure_worlds  # noqa: E402

DT = 0.064


def _scan(world, pose, n=180):
    a = -math.pi + np.arange(n) * 2 * math.pi / n
    return LaserScan(world.raycast(pose[0], pose[1], pose[2] + a, 4.0), -math.pi, 2 * math.pi / n, 0.1, 4.0)


def _route_poses(route, start, step=0.15):
    """Straight legs with turns on the spot."""
    poses, th = [], start[2]
    for (x0, y0), (x1, y1) in zip(route, route[1:]):
        want = math.atan2(y1 - y0, x1 - x0)
        turn = (want - th + math.pi) % (2 * math.pi) - math.pi
        for k in range(int(abs(turn) / 0.2)):
            poses.append((x0, y0, th + turn * k / max(1, int(abs(turn) / 0.2))))
        th = want
        n = int(math.hypot(x1 - x0, y1 - y0) / step)
        poses += [(x0 + (x1 - x0) * k / n, y0 + (y1 - y0) * k / n, th) for k in range(n)]
    return np.array(poses)


def _drive(world_name, scale, config=None, bend=0.0, stop_at_loop=False):
    """Replay a route whose estimate and odometry are too short by `scale` and
    turn `bend` rad per metre too much. Returns (closer, events, truth, estimates)."""
    spec, route = closure_worlds.get(world_name)
    world = World(spec)
    truth = _route_poses(route, spec["start"])
    grid = OccupancyGrid(GridSpec(world.res, world.width, world.height, 0.0, 0.0))
    slam = ParticleFilterSLAM(grid, truth[0], None, FastSLAMConfig(num_particles=5), np.random.default_rng(0))
    closer = LoopCloser(slam, config)
    est, events, estimates = truth[0].copy(), [], []
    for k, p in enumerate(truth):
        control = (0.0, 0.0)
        if k:
            step = between(truth[k - 1], p)
            step[2] += bend * math.hypot(step[0], step[1])
            step[0] *= scale
            est = compose(est, step)
            control = ((step[0] - 0.225 * step[2]) / DT, (step[0] + 0.225 * step[2]) / DT)
        for q in slam.particles.particles:
            q.pose = est
        ev = closer.update(est, _scan(world, p), control, DT)
        if ev:
            events.append(ev)
            est = ev.pose
        estimates.append(est)
        if stop_at_loop and closer.loops:
            break
    return closer, events, truth, np.array(estimates)


def test_se2_helpers_are_inverse_of_each_other():
    a, b = np.array([1.0, -2.0, 2.5]), np.array([-0.3, 0.7, -3.0])
    assert np.allclose(compose(a, between(a, b)), b)
    assert np.allclose(compose(a, inverse(a)), 0.0, atol=1e-12)


def test_optimiser_recovers_a_drifted_square():
    side = [np.array([1.0, 0.0, 0.0])] * 5 + [np.array([1.0, 0.0, math.pi / 2])]
    truth = [np.zeros(3)]
    for z in side * 4:
        truth.append(compose(truth[-1], z))
    truth = np.array(truth)
    drifted, chain = [np.zeros(3)], []
    for k in range(len(truth) - 1):
        z = between(truth[k], truth[k + 1]) + np.array([0.0, 0.0, 0.01])
        chain.append(Edge(k, k + 1, z, np.diag([400.0, 400.0, 2500.0])))
        drifted.append(compose(drifted[-1], z))
    drifted = np.array(drifted)
    n = len(truth) - 1
    loop = Edge(0, n, between(truth[0], truth[n]), np.diag([400.0, 400.0, 4000.0]))
    fixed = optimise_pose_graph(drifted, chain, [loop])
    err = lambda p: np.hypot(*(p[:, :2] - truth[:, :2]).T)  # noqa: E731
    assert err(drifted).max() > 0.5
    assert err(fixed).max() < 0.2 * err(drifted).max()
    assert np.allclose(fixed[0], 0.0)


def test_robust_kernel_outvotes_one_bad_loop():
    """Three good loops against one wrong one: the kernel must side with the three."""
    n = 20
    truth = np.array([[0.5 * k, 0.0, 0.0] for k in range(n)])
    chain = [Edge(k, k + 1, np.array([0.5, 0.0, 0.0]), np.eye(3) * 1e3) for k in range(n - 1)]
    info = np.eye(3) * 400
    loops = [Edge(k, n - 1 - k, between(truth[k], truth[n - 1 - k]), info) for k in range(3)]
    loops.append(Edge(0, n - 1, np.array([7.0, 3.0, 0.5]), info))
    off = lambda d: np.abs(optimise_pose_graph(truth, chain, loops, robust_delta=d)[:, :2] - truth[:, :2]).max()  # noqa: E731
    assert off(2.0) < 0.15
    assert off(1e9) > 3 * off(2.0)


def test_vectorised_rebuild_matches_the_per_beam_map_update():
    world = World(json.loads((ROOT / "demo" / "maps" / "rooms.json").read_text()))
    spec = GridSpec(world.res, world.width, world.height, world.origin_x, world.origin_y)
    slow, fast = OccupancyGrid(spec), OccupancyGrid(spec)
    for k in range(6):
        pose = np.array([0.1 * k, 0.05 * k, 0.3 * k])
        scan = _scan(world, pose)
        update_map(slow, pose, scan, sticky_walls=False, wall_cells=1)
        integrate_points(fast, pose, LoopCloser._points(scan))
    seen = slow.log_odds != 0
    assert (np.sign(slow.log_odds) == np.sign(fast.log_odds))[seen].mean() > 0.97
    assert ((fast.log_odds != 0) == seen).mean() > 0.995


def _wall_share(closer, name, cells=2):
    """Share of mapped wall cells within `cells` of a real wall."""
    occ = World(closure_worlds.get(name)[0]).occ
    grown = np.zeros_like(occ)
    for di in range(-cells, cells + 1):
        for dj in range(-cells, cells + 1):
            grown |= np.roll(np.roll(occ, di, 0), dj, 1)
    return grown[closer.slam.grid.log_odds > 0].mean()


def test_loop_is_closed_and_the_map_straightened():
    drift = dict(scale=0.985, bend=0.002)
    closer, events, truth, est = _drive("demo_loop", **drift)
    never = LoopClosureConfig(min_agreeing=10**6)
    open_loop, none, _, est_open = _drive("demo_loop", config=never, **drift)
    open_loop.rebuild_map()
    closer.rebuild_map()
    assert events and not none
    end = lambda e: np.hypot(*(e[-1, :2] - truth[-1, :2]))  # noqa: E731
    assert end(est_open) > 0.5
    assert end(est) < 0.2 * end(est_open)
    assert _wall_share(closer, "demo_loop") > _wall_share(open_loop, "demo_loop") + 0.2
    # particles moved with the map
    poses, _ = closer.slam.particles.as_arrays()
    assert np.hypot(*(poses[0, :2] - est[-1, :2])) < 0.3


def test_identical_lanes_do_not_close():
    """Parallel look-alike lanes, never revisited: matches are found, none may be accepted."""
    closer, events, _, _ = _drive("dev_lanes", scale=0.97)
    assert closer.stats["tried"] > 0
    assert not events and not closer.loops
    assert closer.stats["matched"] == 0 or closer.stats["rolled_back"] > 0


def test_lanes_would_be_closed_wrongly_without_the_verification():
    """Shows the guard is what protects the case above, not luck."""
    open_door = LoopClosureConfig(max_chi2=math.inf, verify_max_conflict=1.0, verify_margin=1.0)
    closer, _, _, _ = _drive("dev_lanes", scale=0.97, config=open_door, stop_at_loop=True)
    assert closer.loops


@pytest.mark.parametrize("name", ["rooms", "loop"])
def test_demo_runs_with_closure_and_reports_it(name):
    runner.silence_prints()
    spec = json.loads((ROOT / "demo" / "maps" / f"{name}.json").read_text())
    demo = runner.Demo(spec, num_particles=10, seed=1001, loop_closure=True)
    for _ in range(60):
        demo.step()
    f = demo.frame()
    assert f["closures"] == 0 and f["loop_edges"].size == 0
    assert runner.Demo(spec, num_particles=10, seed=1001).closer is None  # off unless asked for


def test_demo_patrol_snaps_the_map():
    runner.silence_prints()
    spec = json.loads((ROOT / "demo" / "maps" / "loop.json").read_text())
    demo = runner.Demo(spec, num_particles=20, seed=1001, loop_closure=True)
    while not demo.done and demo.step_count < 2600:
        demo.step()
    f = demo.frame()
    assert f["done_reason"] == "patrol finished"
    assert f["closures"] >= 1 and f["loop_edges"].size % 4 == 0 and f["loop_edges"].size > 0
    assert f["err"] < 0.4
    c = demo.closure_frame()
    assert c["old"].size == c["new"].size and c["max_correction"] > 0.06
