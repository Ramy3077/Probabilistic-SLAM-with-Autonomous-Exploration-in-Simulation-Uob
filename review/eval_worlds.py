"""Worlds, driver and metrics for the independent loop-closure review.

Written from `main` before the loop-closure branch was read. The robot is
driven along fixed waypoints from its TRUE pose, and sensors draw from their own
random stream, so one recorded log (encoders, scans, truth) can be replayed
through any filter: with and without closure see exactly the same data.
Everything here is the project's 2D simulator (demo/py/sim.py), not Webots.
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT / "controllers" / "robot_controller"), str(ROOT / "demo" / "py")]

from sim import SimRobot, World  # noqa: E402

RES, DT = 0.05, 0.064


class Canvas:
    """Solid block from which rectangles (metres) are carved free."""

    def __init__(self, w, h):
        self.occ = np.ones((round(h / RES), round(w / RES)), dtype=bool)

    def _set(self, x0, y0, x1, y1, v):
        self.occ[round(y0 / RES):round(y1 / RES), round(x0 / RES):round(x1 / RES)] = v

    def free(self, *r):
        self._set(*r, False)

    def wall(self, *r):
        self._set(*r, True)

    def spec(self, start):
        return {"resolution": RES, "origin_x": 0.0, "origin_y": 0.0, "start": list(start),
                "rows": ["".join("1" if c else "0" for c in row) for row in self.occ]}


def ring(w, h, niches):
    """Rectangular corridor loop, 1.8 m wide. niches: (side, position, width, depth)."""
    c, m, k = Canvas(w, h), 1.0, 1.8
    c.free(m, m, w - m, h - m)
    c.wall(m + k, m + k, w - m - k, h - m - k)
    for side, p, wd, dp in niches:
        if side == "S":
            c.free(p, m - dp, p + wd, m)
        elif side == "N":
            c.free(p, h - m, p + wd, h - m + dp)
        elif side == "W":
            c.free(m - dp, p, m, p + wd)
        else:
            c.free(w - m, p, w - m + dp, p + wd)
    a = m + k / 2
    corners = [(w - a, a), (w - a, h - a), (a, h - a), (a, a)]
    return c, (w / 3, a, 0.0), corners


def long_loop(laps=1.3):
    """64 m loop with irregular niches: every place looks different."""
    n = [("S", 3.1, .9, .5), ("S", 9.4, .5, .4), ("S", 11.2, 1.5, .7), ("S", 17.0, .7, .3),
         ("E", 4.2, 1.2, .6), ("E", 8.8, .6, .4), ("N", 18.3, .6, .7), ("N", 13.5, 1.8, .4),
         ("N", 6.0, .8, .6), ("W", 9.7, 1.0, .5), ("W", 5.1, .5, .7)]
    c, start, cs = ring(22, 14, n)
    return c.spec(start), _laps(start, cs, laps)


def symmetric_loop(laps=1.3):
    """Square loop whose four sides are identical: true AND false closures exist."""
    n = [(s, p, .8, .5) for s in "SNEW" for p in (3.6, 6.6, 9.6)]
    c, start, cs = ring(14, 14, n)
    return c.spec(start), _laps(start, cs, laps)


def _laps(start, corners, laps):
    """Whole laps back to the start, then the remaining share of one more."""
    s = start[:2]
    pts = []
    full = int(laps)
    for _ in range(full):
        pts += corners + [s]
    ring_pts = [s] + corners + [s]
    left = (laps - full) * sum(math.dist(a, b) for a, b in zip(ring_pts, ring_pts[1:]))
    for a, b in zip(ring_pts, ring_pts[1:]):
        d = math.dist(a, b)
        if left <= 0:
            break
        f = min(1.0, left / d)
        pts.append((a[0] + f * (b[0] - a[0]), a[1] + f * (b[1] - a[1])))
        left -= d
    return pts


def twin_corridors():
    """Serpentine of five identical corridors 2.1 m apart; no place is revisited.
    Any closure between two corridors is false."""
    c, L, k, pitch = Canvas(13, 12), 11.0, 1.8, 2.1
    pts = []
    for i in range(5):
        y = 1.0 + i * pitch
        c.free(1, y, 1 + L, y + k)
        for x in (3.0, 6.0, 9.0):          # identical pillars on both walls
            c.wall(x, y, x + .3, y + .3)
            c.wall(x + .9, y + k - .3, x + 1.2, y + k)
        if i < 4:
            if i % 2 == 0:
                c.free(1 + L - 1.4, y + k, 1 + L, y + pitch)
            else:
                c.free(1, y + k, 2.4, y + pitch)
        ends = [(1.8, y + k / 2), (L + .2, y + k / 2)]
        pts += ends if i % 2 == 0 else ends[::-1]
    return c.spec((*pts[0], 0.0)), pts[1:]


def periodic_corridor():
    """One straight 36 m corridor with the same niche every 3 m, driven one way."""
    c = Canvas(38, 4)
    c.free(1, 1.1, 37, 2.9)
    for x in np.arange(2.0, 36, 3.0):
        c.free(x, .6, x + .8, 1.1)
    return c.spec((1.8, 2.0, 0.0)), [(36.0, 2.0)]


def no_loop():
    """Six different rooms in a row, driven one way."""
    c = Canvas(27, 6)
    for i, (y0, y1) in enumerate([(1, 4.6), (.6, 5.2), (1.5, 5.4), (.4, 4.4), (1.2, 5.0), (.7, 4.8)]):
        c.free(1 + 4.2 * i, y0, 5 + 4.2 * i, y1)
    for i, y in enumerate([2.0, 3.0, 2.2, 1.9, 3.0]):
        c.free(4.9 + 4.2 * i, y, 5.3 + 4.2 * i, y + 1.2)
    for r in [(2.4, 3.6, 2.9, 4.6), (6.5, .6, 7.2, 1.3), (11.6, 4.4, 12.6, 5.4), (15.0, .4, 15.4, 1.0), (19.4, 4.2, 20.2, 5.0)]:
        c.wall(*r)
    pts = []
    for i, y in enumerate([2.6, 3.6, 2.8, 2.5, 3.6]):
        pts += [(4.4 + 4.2 * i, y), (5.8 + 4.2 * i, y)]
    return c.spec((1.8, 2.2, 0.0)), pts + [(25.0, 3.0)]


class SlippingRobot(SimRobot):
    """Encoders keep counting while a wheel loses `loss` of its grip for ~0.5 s,
    about once every 4 s, on top of the simulator's own noise."""
    loss = (.1, .3)
    slip_left = 0
    grip = (1.0, 1.0)

    def advance(self, dt):
        if self.slip_left == 0 and self.rng.random() < dt / 4.0:
            self.slip_left = 8
            g = 1 - self.rng.uniform(*self.loss)
            self.grip = [(g, 1.0), (1.0, g), (g, g)][self.rng.integers(3)]
        enc = self.wheel_l, self.wheel_r
        if self.slip_left:
            self.slip_left -= 1
            self.wheel_l, self.wheel_r = enc[0] * self.grip[0], enc[1] * self.grip[1]
        super().advance(dt)
        self.wheel_l, self.wheel_r = enc
        return enc


class HeavySlipRobot(SlippingRobot):
    loss = (.3, .8)


SCENARIOS = {  # name: (world, simulator noise, robot class, real loop?)
    "long_loop": (long_loop, 1.0, SimRobot, True),
    "long_loop_slip": (long_loop, 2.0, SlippingRobot, True),
    "long_loop_heavy_slip": (long_loop, 2.0, HeavySlipRobot, True),
    "symmetric_loop": (symmetric_loop, 1.0, SimRobot, True),
    "symmetric_loop_slip": (symmetric_loop, 2.0, SlippingRobot, True),
    "twin_corridors": (twin_corridors, 1.0, SimRobot, False),
    "twin_corridors_slip": (twin_corridors, 2.0, SlippingRobot, False),
    "periodic_corridor": (periodic_corridor, 1.0, SimRobot, False),
    "no_loop": (no_loop, 1.0, SimRobot, False),
    "no_loop_slip": (no_loop, 2.0, SlippingRobot, False),
}


def record(name, seed, **kw):
    """Drive the scenario once. Returns the map spec and [(control, scan, truth)]."""
    make, noise, cls, _ = SCENARIOS[name]
    spec, pts = make(**kw)
    rob = cls(World(spec), np.random.default_rng([seed, 1]), noise)
    log, odom, k, limit = [], (0.0, 0.0), 0, 40000
    while k < len(pts):
        ranges, amin, ainc = rob.scan()
        log.append((odom, ranges, rob.pose.copy()))
        x, y, th = rob.pose
        if math.hypot(pts[k][0] - x, pts[k][1] - y) < .15:
            k += 1
            if k == len(pts):
                break
        e = (math.atan2(pts[k][1] - y, pts[k][0] - x) - th + math.pi) % (2 * math.pi) - math.pi
        rob.set_velocity_vw(0.5 * max(0.0, 1 - abs(e) / .6), float(np.clip(2 * e, -1.5, 1.5)))
        odom = rob.advance(DT)
        if len(log) > limit:
            raise RuntimeError(f"{name} seed {seed}: driver stuck")
    return spec, amin, ainc, log


def _near(mask, r=2):
    p = np.pad(mask, r)
    H, W = mask.shape
    out = np.zeros_like(mask)
    for i in range(2 * r + 1):
        for j in range(2 * r + 1):
            out |= p[i:i + H, j:j + W]
    return out


def map_f1(log_odds, spec, log, amin, ainc):
    """F1 of mapped walls, 10 cm tolerance, against wall cells the LiDAR hit."""
    occ = np.array([[c == "1" for c in r] for r in spec["rows"]])
    seen = np.zeros_like(occ)
    for _, ranges, (x, y, th) in log[::5]:
        a = th + amin + np.arange(len(ranges)) * ainc
        ok = np.isfinite(ranges)
        j = ((x + ranges[ok] * np.cos(a[ok])) / RES).astype(int).clip(0, occ.shape[1] - 1)
        i = ((y + ranges[ok] * np.sin(a[ok])) / RES).astype(int).clip(0, occ.shape[0] - 1)
        seen[i, j] = True
    seen &= _near(occ, 1)
    est = log_odds > 0
    if not est.any():
        return 0.0
    prec = (est & _near(seen)).sum() / est.sum()
    rec = (seen & _near(est)).sum() / seen.sum()
    return float(2 * prec * rec / max(prec + rec, 1e-9))
