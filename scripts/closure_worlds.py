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


DEV = {"dev_lanes": dev_lanes, "dev_ring": dev_ring, "dev_corridor": dev_corridor, "demo_loop": demo_loop}


# ---- evaluation worlds, written after the settings were frozen ----

def eval_office():
    """22 x 14 m ring corridor with rooms off it, driven one lap and a bit."""
    core = (1.8, 1.8, 20.2, 12.0)
    holes = [(2.0, 3.0, 6.0, 7.0), (1.8, 4.5, 2.0, 5.5), (9.0, 2.0, 13.0, 5.5), (10.5, 1.8, 11.6, 2.0),
             (16.0, 6.0, 20.0, 10.0), (20.0, 7.5, 20.2, 8.6), (7.0, 8.5, 12.0, 11.8), (8.0, 11.8, 9.2, 12.0)]
    blocks = [core, (15.0, 0.0, 15.5, 0.35), (21.6, 4.0, 22.0, 4.6)]
    route = [(0.95, 0.95), (21.1, 0.95), (21.1, 13.0), (0.95, 13.0), (0.95, 0.95), (12.0, 0.95)]
    return build("eval_office", 22, 14, blocks, (0.95, 0.95, 0.0), holes), route


def eval_figure8():
    """Two loops sharing a middle corridor; the first closes long before the second."""
    blocks = [(2.0, 2.0, 7.5, 9.0), (9.5, 2.0, 16.0, 9.0), (4.0, 0.0, 4.4, 0.4), (17.6, 6.0, 18.0, 6.6), (12.0, 10.6, 12.7, 11.0)]
    holes = [(2.0, 4.0, 3.2, 5.2), (13.5, 8.0, 15.0, 9.0)]
    route = [(1.0, 1.0), (8.5, 1.0), (8.5, 10.0), (1.0, 10.0), (1.0, 1.0), (17.0, 1.0), (17.0, 10.0),
             (8.5, 10.0), (8.5, 3.0)]
    return build("eval_figure8", 18, 11, blocks, (1.0, 1.0, 0.0), holes), route


def eval_maze():
    """The walls of webots_worlds/Maze.wbt: cluttered, so the filter has plenty to hold on to."""
    spec = json.loads((MAPS.parent.parent / "scripts" / "maze.json").read_text())
    return spec, plan(spec, [spec["start"][:2], (-4.1, -0.9), (-1.0, -1.8), (0.3, 0.5), (1.9, -2.0),
                       spec["start"][:2]], clearance=0.36)


def eval_lanes():
    """Five identical lanes 1.8 m apart, never revisited: closure must not fire."""
    blocks = []
    for k in range(1, 5):
        y = 1.8 * k
        blocks.append((0.0, y - 0.1, 14.0, y + 0.1) if k % 2 else (2.0, y - 0.1, 16.0, y + 0.1))
    for k in range(5):
        blocks += [(6.0, 1.8 * k + 0.1, 6.3, 1.8 * k + 0.35), (10.5, 1.8 * k + 1.45, 10.9, 1.8 * k + 1.7)]
    route = []
    for k in range(5):
        y = 1.8 * k + 0.9
        route += [(1.0, y), (15.0, y)] if k % 2 == 0 else [(15.0, y), (1.0, y)]
    return build("eval_lanes", 16, 9, blocks, (1.0, 0.9, 0.0)), route


def plan(spec, stops, clearance=0.32):
    """Shortest 4-connected route through the stops on the real map, thinned to waypoints."""
    from collections import deque

    occ = np.array([[c == "1" for c in r] for r in spec["rows"]])
    r = int(round(clearance / RES))
    pad = np.pad(occ, r, constant_values=True)
    blocked = np.zeros_like(occ)
    for di in range(-r, r + 1):
        for dj in range(-r, r + 1):
            if di * di + dj * dj <= r * r:
                blocked |= pad[r + di:r + di + occ.shape[0], r + dj:r + dj + occ.shape[1]]
    free = np.argwhere(~blocked)

    def cell(p):    # nearest drivable cell
        ij = ((p[1] - spec["origin_y"]) / RES, (p[0] - spec["origin_x"]) / RES)
        return tuple(int(v) for v in free[np.argmin(((free - ij) ** 2).sum(axis=1))])

    out = [tuple(stops[0])]
    for a, b in zip(stops, stops[1:]):
        a, b = cell(a), cell(b)
        prev, queue = {b: None}, deque([b])
        while queue and a not in prev:
            i, j = queue.popleft()
            for n in ((i + 1, j), (i - 1, j), (i, j + 1), (i, j - 1)):
                if n not in prev and not blocked[n]:
                    prev[n] = (i, j)
                    queue.append(n)
        if a not in prev:
            raise ValueError(f"no route between {a} and {b}")
        path, c = [], a
        while c is not None:
            path.append(c)
            c = prev[c]
        out += [(spec["origin_x"] + (j + 0.5) * RES, spec["origin_y"] + (i + 0.5) * RES) for i, j in path[8::8] + [b]]
    return out


EVAL = {"eval_office": eval_office, "eval_figure8": eval_figure8, "eval_maze": eval_maze, "eval_lanes": eval_lanes}
WORLDS = {**DEV, **EVAL}


def get(name):
    return WORLDS[name]()


if __name__ == "__main__":
    # Write the browser demo's loop world.
    (MAPS / "loop.json").write_text(json.dumps(demo_loop()[0], separators=(",", ":")))
    print("wrote", MAPS / "loop.json")
