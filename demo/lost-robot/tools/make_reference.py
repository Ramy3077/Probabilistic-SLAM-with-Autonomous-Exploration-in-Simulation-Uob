"""Record what the project's own Python filter and planner do, for the
JavaScript port to reproduce (tests/parity.test.mjs).

    python demo/lost-robot/tools/make_reference.py            # write the fixture
    python demo/lost-robot/tools/make_reference.py --check    # fail if it is out of date

Every random draw is logged as a standard normal or a uniform, so the port can
replay the same numbers and has to land on the same poses and the same map.
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(ROOT / "controllers" / "robot_controller"), str(ROOT / "demo" / "py")]

from control.path_planner import AStarPlanner  # noqa: E402
from explore.frontiers import cluster_frontiers, detect_frontiers  # noqa: E402
from explore.planner import choose_frontier  # noqa: E402
from models.motion import sample_motion_diffdrive  # noqa: E402
from slam.fastslam import FastSLAMConfig, ParticleFilterSLAM  # noqa: E402
from slam.occupancy import GridSpec, LaserScan, OccupancyGrid, distance_field  # noqa: E402

OUT = Path(__file__).resolve().parents[1] / "tests" / "reference.json"
RES, W, H = 0.05, 110, 90
DT = 0.064


class TapeRng:
    """Stands in for numpy's Generator and logs every draw."""

    def __init__(self, seed):
        self.g = np.random.default_rng(seed)
        self.normals, self.uniforms = [], []

    def normal(self, mu=0.0, sigma=1.0):
        z = float(self.g.standard_normal())
        self.normals.append(z)
        return mu + sigma * z

    def random(self):
        u = float(self.g.random())
        self.uniforms.append(u)
        return u

    def uniform(self, lo, hi):
        return lo + (hi - lo) * self.random()

    def multivariate_normal(self, mean, cov, size):
        assert not np.any(cov), "the project starts every particle on one pose"
        return np.tile(np.asarray(mean, dtype=float), (size, 1))


def world():
    occ = np.zeros((H, W), dtype=bool)
    occ[:2] = occ[-2:] = True
    occ[:, :2] = occ[:, -2:] = True
    occ[2:50, 52:54] = True
    occ[60:66, 20:30] = True
    occ[30:34, 80:84] = True
    return occ


def scan(occ, pose, rng, beams=60):
    inc = 2 * math.pi / beams
    out = []
    for k in range(beams):
        a = pose[2] - math.pi + k * inc
        d, r = RES / 4, math.inf
        while d < 3.0:
            if occ[int((pose[1] + d * math.sin(a)) / RES), int((pose[0] + d * math.cos(a)) / RES)]:
                r = d + float(rng.normal(0, 0.01))
                break
            d += RES / 4
        out.append(r)
    return np.array(out), -math.pi, inc


def build():
    ref = {"res": RES, "width": W, "height": H, "dt": DT, "range_max": 3.0}

    # 1. Motion model on its own.
    tape = TapeRng(3)
    cases = []
    for vl, vr in [(0.5, 0.5), (0.3, 0.6), (-0.3, -0.3), (0.0, 0.0), (0.4, -0.4)] * 8:
        pose = [1.0, 2.0, float(tape.g.uniform(-3, 3))]
        cases.append({"pose": pose, "vl": vl, "vr": vr,
                      "out": sample_motion_diffdrive(np.array(pose), (vl, vr), DT, tape).tolist()})
    ref["motion"] = {"cases": cases, "normals": tape.normals, "uniforms": tape.uniforms}

    # 2. Distance field.
    occ = world()
    df = distance_field(occ, RES, 0.15)
    ref["distance_sum"] = float(df.sum())
    ref["distance_row_31"] = df[31].tolist()

    # 3. The whole filter: 40 particles, 90 ticks through the test world.
    truth_rng = np.random.default_rng(11)
    tape = TapeRng(5)
    start = np.array([1.2, 1.0, 1.2])
    grid = OccupancyGrid(GridSpec(resolution=RES, width=W, height=H, origin_x=0.0, origin_y=0.0))
    slam = ParticleFilterSLAM(grid, start, sample_motion_diffdrive, FastSLAMConfig(num_particles=40), rng=tape)
    true = start.copy()
    steps = []
    for t in range(90):
        vl, vr = (0.5, 0.5) if t < 45 else (0.55, 0.25) if t < 70 else (0.5, 0.5)
        v, w = (vl + vr) / 2 * truth_rng.normal(1, 0.05), (vr - vl) / 0.45 + truth_rng.normal(0, 0.05)
        true = true + np.array([v * DT * math.cos(true[2]), v * DT * math.sin(true[2]), w * DT])
        r, amin, inc = scan(occ, true, truth_rng)
        est = slam.step((vl, vr), DT, LaserScan(r, amin, inc, 0.1, 3.0))
        steps.append({"vl": vl, "vr": vr,
                      "ranges": [None if not math.isfinite(q) else float(q) for q in r],
                      "est": [float(q) for q in est],
                      "ess": slam.last_diag["ess"], "resampled": bool(slam.last_diag["resampled"])})
    ref["run"] = {"start": start.tolist(), "particles": 40, "steps": steps,
                  "normals": tape.normals, "uniforms": tape.uniforms,
                  "true_end": true.tolist(),
                  "log_odds": [round(float(q), 5) for q in grid.log_odds.ravel()]}

    # 4. Frontier choice on the map that run built, from three places.
    codes = np.zeros(grid.log_odds.shape, dtype=int)
    codes[grid.log_odds < 0] = -1
    codes[grid.log_odds > 0] = 1
    cells = detect_frontiers(codes, unknown_val=0, free_val=-1)
    clusters = cluster_frontiers(cells)
    planner = AStarPlanner(safety_distance=0.45, allow_diagonal=True)
    picks = []
    ei, ej = grid.world_to_grid(*slam.estimate()[:2])
    for start_ij, current in [((ei, ej), None), ((ei, ej), (1.0, 3.5)), ((24, 26), None), ((40, 28), None)]:
        f, path = choose_frontier(clusters, start_ij, codes, RES, (0.0, 0.0), planner, current_target_xy=current)
        length = None if path is None else sum(math.dist(a, b) for a, b in zip(path, path[1:]))
        picks.append({"start": [int(q) for q in start_ij], "current": current,
                      "centroid": None if f is None else [float(q) for q in f.centroid],
                      "size": None if f is None else f.size, "length": length})
    ref["frontiers"] = {"cells": len(cells), "sizes": sorted((c.size for c in clusters), reverse=True), "picks": picks}
    return ref


def close(a, b, tol=1e-6):
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(close(a[k], b[k], tol) for k in a)
    if isinstance(a, (list, tuple)):
        return len(a) == len(b) and all(close(p, q, tol) for p, q in zip(a, b))
    if isinstance(a, float) or isinstance(b, float):
        return a is not None and b is not None and abs(a - b) <= tol
    return a == b


if __name__ == "__main__":
    fresh = json.loads(json.dumps(build()))
    if "--check" in sys.argv:
        if not close(fresh, json.loads(OUT.read_text())):
            sys.exit("reference.json no longer matches the Python code: re-run make_reference.py, then fix the port")
        print("reference.json matches the Python code")
    else:
        OUT.write_text(json.dumps(fresh, separators=(",", ":")) + "\n")
        print(f"wrote {OUT} ({OUT.stat().st_size // 1024} KB)")
        print(json.dumps(fresh["frontiers"], indent=1))
