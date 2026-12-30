"""StallGuard: wheels turning against a wall, a free drive, and a corridor with nothing to judge by."""
import json
import math
from pathlib import Path

import numpy as np

import runner
from models.motion import sample_motion_diffdrive
from sim import LIDAR_MAX_RANGE, SimRobot, World
from slam.occupancy import GridSpec, LaserScan, OccupancyGrid
from slam.fastslam import FastSLAMConfig, ParticleFilterSLAM
from slam.stall_guard import StallGuard

MAP = json.loads((Path(__file__).resolve().parent.parent / "demo" / "maps" / "rooms.json").read_text())


def _drive(start, v, seconds, guard, slam=None, seed=5):
    robot = SimRobot(World({**MAP, "start": start}), np.random.default_rng(seed), 1.0)
    odom, flags, bumps, pose = (0.0, 0.0), [], [], None
    for _ in range(int(seconds / runner.DT)):
        scan = LaserScan(*robot.scan(), 0.1, LIDAR_MAX_RANGE)
        flags.append(guard.update(odom, runner.DT, scan) if guard else False)
        if slam:
            pose = slam.step(odom, runner.DT, scan)
        robot.set_velocity_vw(v, 0.0)
        odom = robot.advance(runner.DT)
        bumps.append(robot.bumped)
    return np.array(flags), np.array(bumps), robot.pose, pose


def test_stall_is_flagged_and_free_driving_is_not():
    flags, bumps, _, _ = _drive([-4.0, 0.0, math.pi], 0.5, 6.0, StallGuard(sample_motion_diffdrive))
    assert bumps.sum() > 50
    assert flags[bumps].mean() > 0.9
    assert flags[~bumps].sum() <= 4
    flags, bumps, _, _ = _drive([-4.0, -3.0, 0.2], 0.5, 4.0, StallGuard(sample_motion_diffdrive))
    assert not bumps.any() and not flags.any()


def test_no_opinion_without_a_wall_in_the_direction_of_travel():
    guard = StallGuard(sample_motion_diffdrive)
    n = 180
    a = -math.pi + np.arange(n) * 2 * math.pi / n
    with np.errstate(divide="ignore"):
        side = np.where(np.abs(np.sin(a)) > 0.3, 1.0 / np.abs(np.sin(a)), np.inf)   # endless corridor
    scan = LaserScan(side, -math.pi, 2 * math.pi / n, 0.1, 4.0)
    # wheels turn, the scan never changes: true of a stall and of a real drive here
    assert not any(guard.update((0.5, 0.5), runner.DT, scan) for _ in range(20))


def test_noisy_corridor_drive_raises_no_alarm():
    """Regression: normals from adjacent beams made side walls look like
    evidence, and 12% of ordinary corridor ticks were flagged as stalled."""
    n = 180
    a = -math.pi + np.arange(n) * 2 * math.pi / n
    rng = np.random.default_rng(3)
    side = np.where(np.abs(np.sin(a)) > 0.27, 1.0 / np.maximum(np.abs(np.sin(a)), 1e-3), np.inf)
    guard = StallGuard(sample_motion_diffdrive)
    flags = [guard.update((0.5, 0.5), runner.DT,
                          LaserScan(side + rng.normal(0, 0.02, n), -math.pi, 2 * math.pi / n, 0.1, 4.0))
             for _ in range(300)]
    assert sum(flags) <= 1


def test_long_push_against_a_wall_keeps_the_estimate():
    """Without the guard this seed ends more than 1 m off (the README's old known limitation)."""
    def final_error(use_guard):
        world = World(MAP)
        guard = StallGuard(sample_motion_diffdrive) if use_guard else None
        slam = ParticleFilterSLAM(
            OccupancyGrid(GridSpec(world.res, world.width, world.height, world.origin_x, world.origin_y)),
            np.array([-4.0, 0.0, math.pi]), guard.motion_model if guard else sample_motion_diffdrive,
            FastSLAMConfig(num_particles=40), np.random.default_rng(1001 + 10**6))
        _, _, true, pose = _drive([-4.0, 0.0, math.pi], 0.5, 34.0, guard, slam, seed=1001)
        return math.hypot(pose[0] - true[0], pose[1] - true[1])
    assert final_error(True) < 0.1
    assert final_error(False) > 1.0
