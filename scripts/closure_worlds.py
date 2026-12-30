"""Worlds and scripted routes for the loop-closure benchmark (scripts/bench_closure.py).

Worlds are built from wall rectangles on a 5 cm grid, in the same JSON shape as
demo/maps/*.json. Each comes with a route: the driver follows it with the TRUE
pose, so the sensor stream does not depend on the filter being tested and the
"closure off" and "closure on" runs see exactly the same data.

DEV worlds were used while choosing thresholds. EVAL worlds were not looked at
until the settings in slam/loop_closure.py were frozen.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

RES = 0.05
MAPS = Path(__file__).resolve().parent.parent / "demo" / "maps"


def build(name, w, h, blocks, start, holes=()):
    """Rectangles are (x0, y0, x1, y1) in metres; origin is the lower-left corner."""
    nx, ny = int(round(w / RES)), int(round(h / RES))
    g = np.zeros((ny, nx), dtype=bool)
    g[:2, :] = g[-2:, :] = g[:, :2] = g[:, -2:] = True

    def cells(r):
        x0, y0, x1, y1 = (int(round(v / RES)) for v in r)
        return slice(max(0, y0), y1), slice(max(0, x0), x1)

    for r in blocks:
        g[cells(r)] = True
    for r in holes:
        g[cells(r)] = False
    return {
        "name": name, "source": "scripts/closure_worlds.py", "note": "Synthetic benchmark world.",
        "resolution": RES, "width": nx, "height": ny, "origin_x": 0.0, "origin_y": 0.0,
        "start": list(start),
        "rows": ["".join("1" if v else "0" for v in row) for row in g],
    }


def dev_ring():
    """One 18 x 12 m corridor loop with a few pillars and alcoves."""
    core = (2.2, 2.2, 15.8, 9.8)
    holes = [(5.0, 2.2, 6.2, 3.2), (12.0, 9.0, 13.5, 9.8), (15.0, 5.0, 15.8, 6.5)]
    blocks = [core, (9.0, 0.0, 9.4, 0.4), (17.5, 8.0, 18.0, 8.5), (4.0, 11.5, 4.8, 12.0), (0.0, 6.0, 0.4, 6.8)]
    route = [(1.1, 1.1), (16.9, 1.1), (16.9, 10.9), (1.1, 10.9), (1.1, 1.1), (8.0, 1.2)]
    return build("dev_ring", 18, 12, blocks, (1.1, 1.1, 0.0), holes), route


def dev_corridor():
    """Out along one plain corridor and back up a parallel one that looks the
    same. The end of the route is never near anywhere visited: no closure."""
    blocks = [(0.0, 2.0, 19.8, 4.0), (6.0, 1.6, 6.3, 2.0), (6.0, 5.6, 6.3, 6.0), (12.0, 0.0, 12.3, 0.4), (12.0, 4.0, 12.3, 4.4)]
    route = [(1.0, 1.0), (20.9, 1.0), (20.9, 5.0), (1.0, 5.0)]
    return build("dev_corridor", 22, 6, blocks, (1.0, 1.0, 0.0)), route


def dev_lanes():
    """Four identical parallel lanes, driven once each like a lawnmower. Every
    lane looks like its neighbour 2 m away: the place to provoke false closures."""
    blocks = [(0.0, 1.9, 12.0, 2.1), (2.0, 3.9, 14.0, 4.1), (0.0, 5.9, 12.0, 6.1)]
    for k in range(4):
        blocks += [(5.0, 2.0 * k + 0.1, 5.4, 2.0 * k + 0.4), (9.0, 2.0 * k + 1.6, 9.4, 2.0 * k + 1.9)]
    route = [(1.0, 1.0), (13.0, 1.0), (13.0, 3.0), (1.0, 3.0), (1.0, 5.0), (13.0, 5.0), (13.0, 7.0), (1.0, 7.0)]
    return build("dev_lanes", 14, 8, blocks, (1.0, 1.0, 0.0)), route


def demo_loop():
    """Ring corridor with a few rooms, for the browser demo (demo/maps/loop.json)."""
    core = (2.0, 2.0, 15.0, 8.0)
    holes = [(2.2, 4.0, 4.4, 7.8), (2.0, 5.0, 2.2, 6.1), (12.2, 2.2, 14.8, 4.6), (12.9, 2.0, 14.0, 2.2)]
    blocks = [core, (5.0, 0.0, 5.3, 0.4), (16.6, 5.5, 17.0, 6.2)]
    route = [(1.0, 1.0), (16.0, 1.0), (16.0, 9.0), (1.0, 9.0), (1.0, 1.0), (4.0, 1.0)]
    spec = build("Corridor loop", 17, 10, blocks, (1.0, 1.0, 0.0), holes)
    spec["mode"] = "patrol"     # see Demo._patrol
    spec["note"] = "Synthetic ring corridor for the loop-closure demo."
    return spec, route


DEV = {"dev_lanes": dev_lanes, "dev_ring": dev_ring, "dev_corridor": dev_corridor}
WORLDS = {**DEV, "demo_loop": demo_loop}


def get(name):
    return WORLDS[name]()


if __name__ == "__main__":
    # Write the browser demo's loop world.
    (MAPS / "loop.json").write_text(json.dumps(demo_loop()[0], separators=(",", ":")))
    print("wrote", MAPS / "loop.json")
