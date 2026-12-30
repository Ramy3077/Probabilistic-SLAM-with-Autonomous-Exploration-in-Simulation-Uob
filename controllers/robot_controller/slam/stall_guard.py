"""Notice when the wheels turn but the robot does not move.

Pushing against a wall, the encoders keep counting. ParticleFilterSLAM holds a
few particles on "did not move", but each step is only 3 cm, less than a cell,
so the scan hardly separates them; the estimate creeps, the scan is written
into the shared map at the crept pose, and the map then agrees with it.

StallGuard breaks that circle by never looking at the map. It compares the
current scan with the one a few ticks earlier and solves for how far the walls
say the robot travelled along the direction the wheels report. If that is a
small part of the wheel distance, most particles are told the robot stood
still. A share of them always believe the wheels, so the filter can follow as
soon as the robot comes free. In a plain corridor no wall faces the direction
of travel; the guard then has no opinion and does nothing.

    guard = StallGuard(sample_motion_diffdrive)
    slam = ParticleFilterSLAM(grid, pose, guard.motion_model, ...)
    guard.update(control, dt, scan)     # before every slam.step
"""
from __future__ import annotations

import math
from collections import deque

import numpy as np

from models.motion import compute_motion_odometry

from .occupancy import LaserScan


class StallGuard:
    def __init__(self, motion_model, window: int = 4, min_travel: float = 0.05, stall_ratio: float = 0.4,
                 min_hold: float = 5.0, hold_share: float = 0.9) -> None:
        self.base = motion_model
        self.window = window            # ticks between the two scans compared
        self.min_travel = min_travel    # m the wheels must report over the window
        self.stall_ratio = stall_ratio  # scan travel / wheel travel below this = stalled
        self.min_hold = min_hold        # sum over beams of cos^2(wall normal, travel)
        self.hold_share = hold_share    # particles told to stay put
        self.history: deque = deque(maxlen=window)
        self.stalled = False
        self.stalled_ticks = 0

    def motion_model(self, pose, control, dt, rng):
        if self.stalled and rng.random() < self.hold_share:
            half = (control[1] - control[0]) / 2.0     # keep the turn, drop the travel
            control = (-half, half)
        return self.base(pose, control, dt, rng)

    def update(self, control, dt: float, scan: LaserScan) -> bool:
        for h in self.history:
            h[0] = compute_motion_odometry(h[0], control, dt)
        self.stalled = False
        r = np.asarray(scan.ranges, dtype=float)
        ok = np.isfinite(r) & (r >= scan.range_min) & (r < scan.range_max - 0.1)
        ang = scan.angle_min + np.arange(len(r)) * scan.angle_inc
        pts = np.column_stack([np.where(ok, r, 0.0) * np.cos(ang), np.where(ok, r, 0.0) * np.sin(ang)])
        if len(self.history) == self.window:
            odom, old_pts, old_ok = self.history[0]
            ratio = self._travel_ratio(odom, old_pts, old_ok, pts, ok, scan)
            self.stalled = ratio is not None and ratio < self.stall_ratio
        self.stalled_ticks += self.stalled
        self.history.append([np.zeros(3), pts, ok])
        return self.stalled

    def _travel_ratio(self, odom, old, old_ok, new, new_ok, scan):
        d = math.hypot(odom[0], odom[1])
        if d < self.min_travel:
            return None
        u = odom[:2] / d
        n = len(old)
        # Wall normal at each old hit, from beams 3 to either side. Adjacent
        # beams are only 3 cm apart on a near wall, so range noise tilts their
        # normals enough to make a side wall look like evidence about travel.
        m = 3
        left, right = np.roll(old, m, axis=0), np.roll(old, -m, axis=0)
        t = right - left
        ln = np.hypot(t[:, 0], t[:, 1])
        normal = np.column_stack([-t[:, 1], t[:, 0]]) / np.maximum(ln, 1e-3)[:, None]
        bow = np.abs(np.einsum("ij,ij->i", normal, old - left))     # 0 on a straight wall
        flat = (old_ok & np.roll(old_ok, m) & np.roll(old_ok, -m)
                & (ln > 0.1) & (ln < 1.5) & (bow < 0.05))
        # new hits turned into the old heading, paired by bearing
        c, s = math.cos(odom[2]), math.sin(odom[2])
        turned = new @ np.array([[c, s], [-s, c]])
        k = np.rint((np.arctan2(turned[:, 1], turned[:, 0]) - scan.angle_min) / scan.angle_inc).astype(int) % n
        gap = np.einsum("ij,ij->i", normal[k], old[k] - turned)     # distance to the old wall line
        use = new_ok & flat[k] & (np.abs(gap) < d + 0.08)
        along = normal[k] @ u
        use &= np.abs(along) > 0.5      # walls seen edge-on say nothing about travel
        hold = float((along[use] ** 2).sum())
        if hold < self.min_hold:
            return None
        return float((along[use] * gap[use]).sum() / hold) / d
