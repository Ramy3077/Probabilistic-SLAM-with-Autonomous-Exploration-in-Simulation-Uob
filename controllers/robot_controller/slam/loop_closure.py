"""Loop closure for the shared-map particle filter (NumPy only, runs in Pyodide).

ParticleFilterSLAM is left as it is. LoopCloser watches its output, keeps the
scans, and when the robot recognises a place it has seen before it

    1. matches the recent scans against the old ones (correlative search),
    2. waits for several matches that agree with each other,
    3. optimises a pose graph over the keyframes,
    4. checks the corrected map for walls standing in space seen to be free,
    5. rebuilds the occupancy grid from the corrected poses and moves the
       particles with it.

Steps 2 and 4 are the guard against false closures; a rejected hypothesis
leaves the filter untouched. docs/LOOP_CLOSURE.md explains the choices.

    closer = LoopCloser(slam)
    pose = slam.step(control, dt, scan)
    event = closer.update(pose, scan, control, dt)     # None, or a ClosureEvent
    if event: pose = event.pose           # map and particles already corrected
"""
from __future__ import annotations

import math
from collections import Counter
from dataclasses import dataclass, field
from typing import List, Optional, Tuple

import numpy as np

from models.motion import compute_motion_odometry

from .occupancy import GridSpec, LaserScan, OccupancyGrid, distance_field

LO_FREE, LO_OCC, LO_CLAMP = -0.7, 0.9, 5.0  # same increments as occupancy.update_map


@dataclass
class LoopClosureConfig:
    # Keyframes and stored scans
    keyframe_dist: float = 0.5          # m
    keyframe_angle: float = 0.6         # rad
    scan_dist: float = 0.06             # m between scans kept for the rebuild
    scan_angle: float = 0.06            # rad
    # Candidates: old keyframes near the current estimate
    min_loop_path: float = 8.0          # m driven since the old keyframe
    gate_base: float = 0.6              # m, search radius at zero path
    gate_rate: float = 0.08             # m of extra radius per m driven
    gate_max: float = 3.5               # m
    angle_window: float = 0.30          # rad
    query_keyframes: int = 5            # recent keyframes matched together
    target_halfwidth: int = 6           # old keyframes each side of the candidate
    max_candidates: int = 2             # matches tried per keyframe
    # Accepting one match
    match_sigma: float = 0.08           # m, width of the matching field
    min_inlier: float = 0.70            # mean field value over points in known space
    min_overlap: float = 0.55           # share of points landing in known space
    max_conflict: float = 0.08          # share of points in space seen to be free
    max_rival: float = 0.88             # score of the best match elsewhere / best
    rival_dist: float = 0.30            # m, "elsewhere"
    # Accepting a set of matches
    min_agreeing: int = 3
    agree_window: float = 5.0           # m driven
    min_agree_span: float = 1.0         # m driven between the first and last
    agree_dist: float = 0.25            # m
    agree_angle: float = 0.07           # rad
    # Verifying the optimised graph
    max_chi2: float = 25.0              # how far the odometry chain may be bent (sigmas^2)
    verify_max_conflict: float = 0.10
    verify_margin: float = 0.01
    # Pose graph
    edge_sigma_dist: float = 0.05       # wheel odometry, m per m driven
    edge_sigma_floor: float = 0.01      # m, filter step where the scan has walls to hold on to
    edge_disagree: float = 0.3          # extra odometry sigma per m it disagrees with the filter
    edge_sigma_angle: float = 0.010     # rad per keyframe
    loop_sigma: Tuple[float, float] = (0.05, 0.015)  # m, rad
    robust_delta: float = 2.0           # Huber threshold on loop residuals (sigmas)
    # Corrections smaller than this are recorded but do not rebuild the map
    min_correction: float = 0.06        # m
    min_correction_angle: float = 0.02  # rad


@dataclass
class Edge:
    i: int
    j: int
    z: np.ndarray       # pose of j in the frame of i
    info: np.ndarray    # 3x3


@dataclass
class ClosureEvent:
    pose: np.ndarray            # corrected current pose
    correction: float           # m, how far the current pose moved
    max_correction: float       # m, largest keyframe move
    edges: List[Tuple[int, int]]
    old_poses: np.ndarray       # keyframes before
    new_poses: np.ndarray       # keyframes after


@dataclass
class _Match:
    i: int
    j: int
    z: np.ndarray
    delta: np.ndarray           # world transform that moves the current end onto the old map
    inlier: float


# ---------- SE(2) ----------

def wrap(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


def compose(a, b):
    """a then b; b may be (3,) or (N, 3)."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    c, s = np.cos(a[..., 2]), np.sin(a[..., 2])
    return np.stack([a[..., 0] + c * b[..., 0] - s * b[..., 1],
                     a[..., 1] + s * b[..., 0] + c * b[..., 1],
                     wrap(a[..., 2] + b[..., 2])], axis=-1)


def between(a, b):
    """Pose of b seen from a."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    dx, dy = b[..., 0] - a[..., 0], b[..., 1] - a[..., 1]
    c, s = np.cos(a[..., 2]), np.sin(a[..., 2])
    return np.stack([c * dx + s * dy, -s * dx + c * dy, wrap(b[..., 2] - a[..., 2])], axis=-1)


def inverse(a):
    return between(a, np.zeros(3))


def transform_points(p, pts):
    c, s = math.cos(p[2]), math.sin(p[2])
    return np.stack([p[0] + c * pts[:, 0] - s * pts[:, 1], p[1] + s * pts[:, 0] + c * pts[:, 1]], axis=1)


# ---------- map building ----------

def integrate_points(grid: OccupancyGrid, pose, pts: np.ndarray) -> None:
    """Vectorised occupancy.update_map (wall_cells=1, sticky_walls=False) for
    one scan given as hit points in the robot frame. Differs only in that the
    log-odds are clamped once per scan instead of once per beam."""
    if len(pts) == 0:
        return
    sp = grid.spec
    w = transform_points(pose, pts)
    j1 = np.floor((w[:, 0] - sp.origin_x) / sp.resolution).astype(np.int64)
    i1 = np.floor((w[:, 1] - sp.origin_y) / sp.resolution).astype(np.int64)
    i0, j0 = grid.world_to_grid(pose[0], pose[1])
    # intp, not int64: np.repeat refuses int64 counts on 32-bit builds (Pyodide)
    n = np.maximum(np.abs(i1 - i0), np.abs(j1 - j0)).astype(np.intp)
    total = int(n.sum())
    beam = np.repeat(np.arange(len(n)), n)
    t = np.arange(total) - np.repeat(np.cumsum(n) - n, n)
    f = t / np.maximum(n, 1)[beam]
    i = np.rint(i0 + f * (i1 - i0)[beam]).astype(np.int64)
    j = np.rint(j0 + f * (j1 - j0)[beam]).astype(np.int64)
    H, W = sp.height, sp.width
    lo = grid.log_odds.reshape(-1)
    ok = (i1 >= 0) & (i1 < H) & (j1 >= 0) & (j1 < W)
    hits = i1[ok] * W + j1[ok]
    ok = (i >= 0) & (i < H) & (j >= 0) & (j < W)
    free = i[ok] * W + j[ok]
    keep = lo[hits].copy()
    lo[hits] = np.nan                   # a beam must not carve another beam's hit
    free = free[~np.isnan(lo[free])]
    lo[hits] = keep
    np.add.at(lo, free, np.float32(LO_FREE))
    np.add.at(lo, hits, np.float32(LO_OCC))
    for c in (free, hits):
        lo[c] = np.clip(lo[c], -LO_CLAMP, LO_CLAMP)


# ---------- pose graph ----------

def graph_chi2(x: np.ndarray, edges: List[Edge]) -> float:
    r = between(x[[e.i for e in edges]], x[[e.j for e in edges]]) - np.array([e.z for e in edges])
    r[:, 2] = wrap(r[:, 2])
    return float(np.einsum("ei,eij,ej->", r, np.array([e.info for e in edges]), r))


def optimise_pose_graph(poses: np.ndarray, chain: List[Edge], loops: List[Edge],
                        robust_delta: float = 2.0, iterations: int = 12) -> np.ndarray:
    """Gauss-Newton on SE(2) with node 0 fixed and a Huber kernel on the loop
    edges. Dense normal equations: a few hundred keyframes need no sparse solver."""
    x = np.array(poses, dtype=float)
    edges = chain + loops
    n = len(x)
    I = np.array([e.i for e in edges])
    J = np.array([e.j for e in edges])
    Z = np.array([e.z for e in edges])
    Om = np.array([e.info for e in edges])
    is_loop = np.arange(len(edges)) >= len(chain)
    m = len(edges)
    for _ in range(iterations):
        a, b = x[I], x[J]
        c, s = np.cos(a[:, 2]), np.sin(a[:, 2])
        dx, dy = b[:, 0] - a[:, 0], b[:, 1] - a[:, 1]
        r = np.stack([c * dx + s * dy, -s * dx + c * dy, b[:, 2] - a[:, 2]], axis=1) - Z
        r[:, 2] = wrap(r[:, 2])
        A = np.zeros((m, 3, 3))
        B = np.zeros((m, 3, 3))
        A[:, 0, 0], A[:, 0, 1], A[:, 0, 2] = -c, -s, -s * dx + c * dy
        A[:, 1, 0], A[:, 1, 1], A[:, 1, 2] = s, -c, -c * dx - s * dy
        A[:, 2, 2] = -1.0
        B[:, 0, 0], B[:, 0, 1], B[:, 1, 0], B[:, 1, 1], B[:, 2, 2] = c, s, -s, c, 1.0
        chi = np.sqrt(np.einsum("ei,eij,ej->e", r, Om, r))
        w = np.where(is_loop & (chi > robust_delta), robust_delta / np.maximum(chi, 1e-12), 1.0)
        WO = Om * w[:, None, None]
        AO, BO = np.einsum("eki,ekl->eil", A, WO), np.einsum("eki,ekl->eil", B, WO)
        H = np.zeros((n, n, 3, 3))
        g = np.zeros((n, 3))
        np.add.at(H, (I, I), AO @ A)
        np.add.at(H, (I, J), AO @ B)
        np.add.at(H, (J, I), BO @ A)
        np.add.at(H, (J, J), BO @ B)
        np.add.at(g, I, np.einsum("eil,el->ei", AO, r))
        np.add.at(g, J, np.einsum("eil,el->ei", BO, r))
        Hd = H.transpose(0, 2, 1, 3).reshape(3 * n, 3 * n)[3:, 3:]
        step = np.linalg.solve(Hd + 1e-9 * np.eye(3 * n - 3), -g[1:].reshape(-1)).reshape(-1, 3)
        x[1:] += step
        x[:, 2] = wrap(x[:, 2])
        if np.abs(step).max() < 1e-5:
            break
    return x


# ---------- matching ----------

class _Target:
    """Local map of a run of old keyframes, ready to score points against."""

    def __init__(self, poses, clouds, res, sigma, margin=0.6):
        pts = np.concatenate([transform_points(p, c) for p, c in zip(poses, clouds)])
        lo = np.minimum(pts.min(0), poses[:, :2].min(0)) - margin
        hi = np.maximum(pts.max(0), poses[:, :2].max(0)) + margin
        w, h = (np.ceil((hi - lo) / res).astype(int) + 1)
        self.grid = OccupancyGrid(GridSpec(res, int(w), int(h), float(lo[0]), float(lo[1])))
        for p, c in zip(poses, clouds):
            integrate_points(self.grid, p, c)
        self.res, self.lo, self.shape = res, lo, (int(h), int(w))
        self.dist = distance_field(self.grid.log_odds > 0, res, max_dist=0.25)
        self.near = np.exp(-0.5 * (self.dist / sigma) ** 2)
        self.near[self.dist >= 0.25] = 0.0
        known = self.grid.log_odds != 0
        self.known = known | (self.dist < 0.1)
        self.blocked = (self.grid.log_odds < -1.0) & (self.dist >= 0.2)  # clearly free space
        value = self.near - 0.5 * self.blocked
        self.value = value.astype(np.float32)
        # Coarse level: the best value within 2 cells, so a 0.2 m step cannot
        # step over a peak.
        v = np.pad(self.value, 2, constant_values=0.0)
        out = np.full(self.shape, -1.0, dtype=np.float32)
        H, W = self.shape
        for di in range(5):
            for dj in range(5):
                np.maximum(out, v[di:di + H, dj:dj + W], out=out)
        self.coarse = out

    def cells(self, xy):
        ij = np.floor((xy - self.lo) / self.res).astype(np.int64)
        j, i = ij[..., 0], ij[..., 1]
        ok = (i >= 0) & (i < self.shape[0]) & (j >= 0) & (j < self.shape[1])
        return np.where(ok, i * self.shape[1] + j, -1)

    def score(self, table, xy):
        c = self.cells(xy)
        flat = table.reshape(-1)
        return np.where(c >= 0, flat[np.maximum(c, 0)], 0.0).mean(axis=-1)

    def quality(self, xy):
        c = self.cells(xy)
        inside = c >= 0
        c = np.maximum(c, 0)
        known = inside & self.known.reshape(-1)[c]
        k = int(known.sum())
        if k == 0:
            return 0.0, 0.0, 1.0
        near = float(self.near.reshape(-1)[c][known].sum() / k)
        conflict = float((self.blocked.reshape(-1)[c] & inside).sum() / k)
        return near, k / len(xy), conflict


def _search(target: _Target, table, pts, centre, seeds, dxy, dth):
    """Score pts at every seed + offset. pts are relative to centre."""
    th = np.unique(np.round(np.add.outer(seeds[:, 2], dth).ravel(), 6))
    c, s = np.cos(th), np.sin(th)
    rot = np.stack([c[:, None] * pts[:, 0] - s[:, None] * pts[:, 1],
                    s[:, None] * pts[:, 0] + c[:, None] * pts[:, 1]], axis=-1) + centre
    gx, gy = np.meshgrid(dxy, dxy, indexing="ij")
    off = np.stack([gx.ravel(), gy.ravel()], axis=1)
    out_p, out_s = [], []
    for seed in seeds:
        for k in np.unique(np.searchsorted(th, np.round(seed[2] + dth, 6))):
            t = off + seed[:2]
            xy = rot[k][None, :, :] + t[:, None, :]
            out_s.append(target.score(table, xy))
            out_p.append(np.column_stack([t, np.full(len(t), th[k])]))
    return np.concatenate(out_p), np.concatenate(out_s)


def _thin(pts, cell, limit):
    key = np.floor(pts / cell).astype(np.int64)
    _, idx = np.unique(key[:, 0] * 100003 + key[:, 1], return_index=True)
    pts = pts[np.sort(idx)]
    if len(pts) > limit:
        pts = pts[np.linspace(0, len(pts) - 1, limit).astype(int)]
    return pts


class LoopCloser:
    def __init__(self, slam, config: Optional[LoopClosureConfig] = None) -> None:
        self.slam = slam
        self.cfg = config or LoopClosureConfig()
        self.poses: List[np.ndarray] = []       # keyframe poses (corrected in place)
        self.clouds: List[np.ndarray] = []      # keyframe scans, robot frame
        self.path: List[float] = []             # metres driven at each keyframe
        self.chain: List[Edge] = []
        self.loops: List[Edge] = []
        # Every stored scan: owning keyframe, pose relative to it, points.
        self.scan_kf: List[int] = []
        self.scan_rel: List[np.ndarray] = []
        self.scan_pts: List[np.ndarray] = []
        self.pending: List[_Match] = []
        self.stats: Counter = Counter()
        self.verify_log: List[dict] = []
        self.corrections: List[float] = []      # largest keyframe move of each correction
        self.kf_step: List[int] = []            # update() call that made each keyframe
        self.calls = 0
        self.driven = 0.0
        self._odom = np.zeros(3)                # dead reckoning since the last keyframe
        self._last_pose: Optional[np.ndarray] = None
        self._last_scan_pose: Optional[np.ndarray] = None

    # -- bookkeeping --
    @staticmethod
    def _points(scan: LaserScan) -> np.ndarray:
        r = np.asarray(scan.ranges, dtype=float)
        ok = np.isfinite(r) & (r >= scan.range_min) & (r <= scan.range_max)
        a = scan.angle_min + np.flatnonzero(ok) * scan.angle_inc
        return np.column_stack([r[ok] * np.cos(a), r[ok] * np.sin(a)])

    @staticmethod
    def _moved(a, b, dist, angle):
        return math.hypot(b[0] - a[0], b[1] - a[1]) >= dist or abs(wrap(b[2] - a[2])) >= angle

    def update(self, pose, scan: Optional[LaserScan], control: Tuple[float, float],
               dt: float) -> Optional[ClosureEvent]:
        """Call after every ParticleFilterSLAM.step with the pose it returned
        and the wheel speeds that went into that step."""
        pose = np.asarray(pose, dtype=float)
        self.calls += 1
        self._odom = compute_motion_odometry(self._odom, control, dt)
        if self._last_pose is not None:
            self.driven += math.hypot(*(pose[:2] - self._last_pose[:2]))
        self._last_pose = pose
        if scan is None:
            return None
        cfg = self.cfg
        new_kf = not self.poses or self._moved(self.poses[-1], pose, cfg.keyframe_dist, cfg.keyframe_angle)
        if not new_kf and not self._moved(self._last_scan_pose, pose, cfg.scan_dist, cfg.scan_angle):
            return None
        pts = self._points(scan)
        if new_kf:
            if self.poses:
                self.chain.append(self._chain_edge(self.poses[-1], pose, self.clouds[-1], self._odom))
            self._odom = np.zeros(3)
            self.poses.append(pose)
            self.clouds.append(pts)
            self.path.append(self.driven)
            self.kf_step.append(self.calls - 1)
        k = len(self.poses) - 1
        self.scan_kf.append(k)
        self.scan_rel.append(between(self.poses[k], pose))
        self.scan_pts.append(pts.astype(np.float32))
        self._last_scan_pose = pose
        return self._try_close() if new_kf else None

    def _chain_edge(self, a, b, cloud, odom) -> Edge:
        """Relative pose of two consecutive keyframes and its uncertainty.

        Where walls face a direction, the filter's own step is good to about a
        centimetre. Along a plain corridor the scan says nothing about progress
        and the filter lags behind the wheels (it prefers poses that keep the
        endpoints on walls already mapped), by up to 40% in a bare stretch. So
        the step is a weighted mean: the filter in directions the scan holds,
        wheel odometry in the others. The leftover uncertainty tells the
        optimiser where a loop's error came from.
        """
        cfg = self.cfg
        i = len(self.poses) - 1
        z = between(a, b)
        d = math.hypot(odom[0], odom[1])
        gap = math.hypot(odom[0] - z[0], odom[1] - z[1])
        s_odom = math.hypot(cfg.edge_sigma_floor + cfg.edge_sigma_dist * d, cfg.edge_disagree * gap)
        info_odom = np.eye(2) / s_odom ** 2
        info_scan = np.zeros((2, 2))
        if len(cloud) > 10:
            t = np.roll(cloud, -1, axis=0) - np.roll(cloud, 1, axis=0)
            ln = np.hypot(t[:, 0], t[:, 1])
            ok = (ln > 1e-3) & (ln < 0.8)
            nrm = np.column_stack([-t[ok, 1], t[ok, 0]]) / ln[ok, None]
            ev, U = np.linalg.eigh(nrm.T @ nrm / len(cloud))    # eigenvalues sum to <= 1
            # under ~8% of beams facing a direction is beam noise, not a wall
            strength = np.clip((ev - 0.08) / 0.12, 0.0, 1.0)
            info_scan = (U * strength) @ U.T / cfg.edge_sigma_floor ** 2
        info = np.zeros((3, 3))
        info[:2, :2] = info_odom + info_scan
        info[2, 2] = 1.0 / cfg.edge_sigma_angle ** 2
        z[:2] = np.linalg.solve(info[:2, :2], info_odom @ odom[:2] + info_scan @ z[:2])
        return Edge(i, i + 1, z, info)

    # -- detection --
    def _try_close(self) -> Optional[ClosureEvent]:
        cfg = self.cfg
        j = len(self.poses) - 1
        if j < cfg.query_keyframes:
            return None
        P = np.array(self.poses)
        path = np.array(self.path)
        gap = path[j] - path
        dist = np.hypot(P[:, 0] - P[j, 0], P[:, 1] - P[j, 1])
        gate = np.minimum(cfg.gate_max, cfg.gate_base + cfg.gate_rate * gap)
        cand = np.flatnonzero((gap > cfg.min_loop_path) & (dist < gate))
        used = 0
        tried: List[int] = []
        for i in cand[np.argsort(dist[cand])]:
            if any(abs(i - t) <= 2 * cfg.target_halfwidth for t in tried):
                continue
            if used >= cfg.max_candidates:
                break
            tried.append(int(i))
            used += 1
            m = self._match(int(i), j, P, float(gate[i]))
            if m is not None:
                self.pending.append(m)
        self.pending = [m for m in self.pending if path[j] - path[m.j] <= cfg.agree_window]
        if not used:
            return None
        group = self._agreeing(path)
        return self._close(group) if group else None

    def _match(self, i, j, P, gate) -> Optional[_Match]:
        cfg = self.cfg
        self.stats["tried"] += 1
        lo, hi = max(0, i - cfg.target_halfwidth), i + cfg.target_halfwidth + 1
        target = _Target(P[lo:hi], self.clouds[lo:hi], self.slam.grid.spec.resolution, cfg.match_sigma)
        q0 = j - cfg.query_keyframes + 1
        pts = np.concatenate([transform_points(P[k], self.clouds[k]) for k in range(q0, j + 1)])
        pts = _thin(pts, 0.10, 220)
        centre = P[j, :2]
        rel = pts - centre
        # coarse: 0.2 m, 3 degrees on every second point
        dxy = np.arange(-math.ceil(gate / 0.2), math.ceil(gate / 0.2) + 1) * 0.2
        na = math.ceil(cfg.angle_window / 0.05)
        cp, cs = _search(target, target.coarse, rel[::2], centre, np.zeros((1, 3)), dxy,
                         np.arange(-na, na + 1) * 0.05)
        # keep the best few seeds that are not neighbours of each other
        seeds: List[np.ndarray] = []
        for k in np.argsort(-cs)[:400]:
            if all(math.hypot(*(cp[k, :2] - s[:2])) > 0.25 or abs(cp[k, 2] - s[2]) > 0.08 for s in seeds):
                seeds.append(cp[k])
                if len(seeds) == 10:
                    break
        fp, fs = _search(target, target.value, rel, centre, np.array(seeds),
                         np.arange(-3, 4) * 0.05, np.arange(-2, 3) * 0.0175)
        best = fp[int(np.argmax(fs))]
        fp2, fs2 = _search(target, target.value, rel, centre, best[None],
                           np.arange(-2, 3) * 0.025, np.arange(-3, 4) * 0.005)
        # centroid of the near-best poses: finer than the 5 cm cells allow
        top = fs2 >= fs2.max() - 0.01
        best, score = fp2[top].mean(axis=0), float(fs2.max())
        c, s = math.cos(best[2]), math.sin(best[2])
        moved = rel @ np.array([[c, s], [-s, c]]) + centre + best[:2]
        inlier, overlap, conflict = target.quality(moved)
        # Is there another place that fits nearly as well? Catches corridors
        # (the score is a ridge) and repeated structure inside the window.
        away = np.hypot(fp[:, 0] - best[0], fp[:, 1] - best[1]) > cfg.rival_dist
        rival = float(fs[away].max() / max(score, 1e-9)) if away.any() else 0.0
        # The seeds may all sit on one peak, so probe around the best as well.
        ang = np.arange(12) * (np.pi / 6)
        for rad in (cfg.rival_dist + 0.05, 2 * cfg.rival_dist):
            ring = np.column_stack([rad * np.cos(ang), rad * np.sin(ang)])
            for dth in (-0.0175, 0.0, 0.0175):
                cc, ss = math.cos(best[2] + dth), math.sin(best[2] + dth)
                r = rel @ np.array([[cc, ss], [-ss, cc]]) + centre + best[:2]
                rival = max(rival, float(target.score(target.value, r[None] + ring[:, None]).max()) / max(score, 1e-9))
        self.last_match = dict(i=i, j=j, inlier=inlier, overlap=overlap, conflict=conflict, rival=rival, shift=best)
        for name, bad in (("low_overlap", overlap < cfg.min_overlap), ("poor_fit", inlier < cfg.min_inlier),
                          ("wall_in_free_space", conflict > cfg.max_conflict), ("ambiguous", rival > cfg.max_rival)):
            if bad:
                self.stats[name] += 1
                return None
        self.stats["matched"] += 1
        new = np.array([P[j, 0] + best[0], P[j, 1] + best[1], wrap(P[j, 2] + best[2])])
        return _Match(i, j, between(P[i], new), compose(new, inverse(P[j])), inlier)

    def _agreeing(self, path) -> Optional[List[_Match]]:
        """Matches that ask for the same correction as the newest one."""
        cfg = self.cfg
        if not self.pending:
            return None
        ref = self.pending[-1]
        at = np.array(self.poses[ref.j])
        want = compose(ref.delta, at)
        group = []
        for m in self.pending:
            got = compose(m.delta, at)
            if math.hypot(*(got[:2] - want[:2])) <= cfg.agree_dist and abs(wrap(got[2] - want[2])) <= cfg.agree_angle:
                group.append(m)
        js = sorted({m.j for m in group})
        if len(js) < cfg.min_agreeing or path[js[-1]] - path[js[0]] < cfg.min_agree_span:
            return None
        return group

    # -- correction --
    def _close(self, group: List[_Match]) -> Optional[ClosureEvent]:
        cfg = self.cfg
        old = np.array(self.poses)
        info = np.diag([cfg.loop_sigma[0] ** -2, cfg.loop_sigma[0] ** -2, cfg.loop_sigma[1] ** -2])
        new_edges = [Edge(m.i, m.j, m.z, info) for m in group]
        new = optimise_pose_graph(old, self.chain, self.loops + new_edges, cfg.robust_delta)
        self.pending = []
        i_max, j_min = max(m.i for m in group), min(m.j for m in group)
        split = (i_max + j_min) // 2
        before, after = self._conflict(old, split), self._conflict(new, split)
        # Would the drift needed to explain this loop be believable? A match with
        # a look-alike lane next door bends the chain where the walls held it.
        chi2 = graph_chi2(new, self.chain)
        self.last_verify = dict(before=before, after=after, chi2=chi2)
        self.verify_log.append(self.last_verify)
        if chi2 > cfg.max_chi2 or after > cfg.verify_max_conflict or after > before + cfg.verify_margin:
            self.stats["rolled_back"] += 1
            return None
        self.loops += new_edges
        self.stats["closed"] += 1
        shift = np.hypot(*(new[:, :2] - old[:, :2]).T)
        turn = np.abs(wrap(new[:, 2] - old[:, 2]))
        if shift.max() < cfg.min_correction and turn.max() < cfg.min_correction_angle:
            return None     # confirms the map; nothing worth rebuilding
        self.stats["corrected"] += 1
        self.corrections.append(float(shift.max()))
        self.poses = [p for p in new]
        T = compose(new[-1], inverse(old[-1]))
        particles = self.slam.particles.particles
        moved = compose(T, np.array([p.pose for p in particles]))
        for p, q in zip(particles, moved):
            p.pose = q
        pose = compose(T, self._last_pose)
        self._last_pose = pose
        self._last_scan_pose = compose(T, self._last_scan_pose)
        self.rebuild_map()
        return ClosureEvent(pose=pose, correction=float(math.hypot(*(pose[:2] - compose(inverse(T), pose)[:2]))),
                            max_correction=float(shift.max()), edges=[(e.i, e.j) for e in new_edges],
                            old_poses=old, new_poses=new)

    def _conflict(self, poses, split) -> float:
        """Share of the later scans' hits that stand in space the earlier
        scans saw to be free, over the area both have seen."""
        g = OccupancyGrid(self.slam.grid.spec)
        for p, c in zip(poses[:split], self.clouds[:split]):
            integrate_points(g, p, c)
        dist = distance_field(g.log_odds > 0, g.spec.resolution, max_dist=0.2)
        known = (g.log_odds != 0) | (dist < 0.1)
        blocked = (g.log_odds < -1.0) & (dist >= 0.2)
        pts = np.concatenate([transform_points(p, c) for p, c in zip(poses[split:], self.clouds[split:])])
        j = np.floor((pts[:, 0] - g.spec.origin_x) / g.spec.resolution).astype(int)
        i = np.floor((pts[:, 1] - g.spec.origin_y) / g.spec.resolution).astype(int)
        ok = (i >= 0) & (i < g.spec.height) & (j >= 0) & (j < g.spec.width)
        i, j = i[ok], j[ok]
        return float(blocked[i, j].sum() / max(1, known[i, j].sum()))

    def trajectory(self) -> np.ndarray:
        """Corrected pose of every stored scan."""
        P = np.array(self.poses)
        return compose(P[self.scan_kf], np.array(self.scan_rel))

    def rebuild_map(self) -> None:
        """Clear the filter's grid and write every stored scan from its corrected pose."""
        self.slam.grid.clear()
        for pose, pts in zip(self.trajectory(), self.scan_pts):
            integrate_points(self.slam.grid, pose, pts)
