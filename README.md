# Probabilistic SLAM with Autonomous Exploration

A particle-filter SLAM system in Python that lets a simulated robot map a building it has never seen and choose where to explore next.

Group project of three (Intelligent Robotics, University of Birmingham). Ramy Mekhzer wrote the SLAM core: motion model, particle weighting, resampling and occupancy mapping. Bassel Kenaan built the exploration and Sahib Singh the control. Details under [Team and roles](#team-and-roles).

[![tests](https://github.com/Ramy3077/Probabilistic-SLAM-with-Autonomous-Exploration-in-Simulation-Uob/actions/workflows/tests.yml/badge.svg)](https://github.com/Ramy3077/Probabilistic-SLAM-with-Autonomous-Exploration-in-Simulation-Uob/actions/workflows/tests.yml)

**Live demo: [fastslam-demo-production.up.railway.app](https://fastslam-demo-production.up.railway.app)** (runs in the browser, no install)

[![The browser demo after a run: estimated map, true and estimated trails, and the Done summary with coverage, time and final pose error](docs/demo.png)](https://fastslam-demo-production.up.railway.app)

## How the SLAM works

The robot only knows two things: how far its wheels turned and what its 360 degree LiDAR sees. A cloud of particles, each one a guess of the robot's pose, is moved forward with a differential-drive motion model whose noise grows with speed and turn rate, and which keeps a few particles on the hypothesis that the wheels slipped. Each particle is then scored with a likelihood field: every LiDAR endpoint is compared with its distance to the nearest wall in the occupancy grid built so far. The weighted mean of the particles is the pose estimate and is used to write the scan into the map. The map stores log-odds per 5 cm cell: cells along a beam are marked free and the cell at its end is marked occupied. When the weights collapse onto a few particles, the set is resampled with low-variance resampling.

This is a simplified FastSLAM: every particle shares one global map instead of carrying its own.

## Live demo

`demo/` runs the project's own Python modules in the browser through [Pyodide](https://pyodide.org): `slam/`, `models/`, `explore/` and `control/` are copied in at build time and imported unchanged. What is specific to the demo:

- **World:** the walls of `webots_worlds/SLAM_Project.wbt`, rasterised to a 5 cm grid by `demo/tools/wbt_to_grid.py`. Furniture is left out.
- **Simulator:** `demo/py/sim.py` stands in for Webots. Same robot radius, wheel base and 4 m LiDAR range, with wheel slip and range noise you can turn up.
- **Loop:** `demo/py/runner.py` follows the per-tick loop of `scripts/live_slam_frontier.py`. The A* safety-margin check is answered from a precomputed obstacle dilation so it runs fast in WebAssembly; the result is the same. The demo adds recovery the Webots loop does not have: it re-plans every 10 ticks rather than every tick, gives up on goals it stops making progress towards, drives towards frontiers that `explore/planner.py` cannot score (thin LiDAR fans seen through doorways), and stops with a summary once no reachable frontier is left.

Run it locally:

```bash
sh demo/build.sh
python3 -m http.server 8000 --directory demo/dist
# open http://localhost:8000
```

## Results (2D demo simulator)

These numbers come from the browser demo's 2D simulator (`demo/py/sim.py`) run headless, not from Webots. Each row is 10 runs (seeds 0 to 9) of the full loop until it reaches its terminal state, on the `SLAM_Project.wbt` wall layout. Noise scales the simulator's wheel slip and range noise; the filter's own noise model is unchanged. Pose error is the distance between the filter's estimate and the true position at the end of the run. Free space mapped is the share of the world's free cells that the estimated map has marked as known.

| Particles | Noise | Final pose error (m), mean ± sd | Median pose error (m) | Free space mapped (%), mean ± sd | Time to Done (s), mean ± sd |
|---|---|---|---|---|---|
| 10 | 0.5x | 0.66 ± 1.91 | 0.05 | 98.4 ± 4.9 | 76.0 ± 31.6 |
| 10 | 1.0x | 0.04 ± 0.04 | 0.03 | 99.9 ± 0.1 | 73.1 ± 12.2 |
| 10 | 2.0x | 1.95 ± 3.22 | 0.14 | 94.7 ± 8.0 | 108.7 ± 55.4 |
| 30 | 0.5x | 0.07 ± 0.05 | 0.05 | 99.7 ± 0.6 | 76.3 ± 18.7 |
| 30 | 1.0x | 0.08 ± 0.11 | 0.05 | 99.4 ± 1.8 | 81.7 ± 24.6 |
| 30 | 2.0x | 0.08 ± 0.08 | 0.06 | 99.7 ± 0.3 | 83.2 ± 32.7 |
| 100 | 0.5x | 0.07 ± 0.03 | 0.08 | 96.7 ± 6.5 | 102.6 ± 24.0 |
| 100 | 1.0x | 0.10 ± 0.20 | 0.04 | 99.5 ± 1.2 | 100.0 ± 54.0 |
| 100 | 2.0x | 0.07 ± 0.12 | 0.03 | 95.3 ± 14.5 | 72.1 ± 17.2 |

All 90 runs stopped on their own. 5 of 90 ended more than 0.5 m off, 4 of them with 10 particles; before the fixes in [docs/ACCURACY_INVESTIGATION.md](docs/ACCURACY_INVESTIGATION.md) it was 50 of 90, and the old table is kept in `results/before/`.

Reproduce (runs in parallel on all cores):

```bash
pip install numpy
python scripts/bench_demo.py
```

Per-run results are in `results/bench_demo_runs.csv` and the table above is `results/bench_demo_summary.csv`.

### Loop closure, off against on

Also from the 2D simulator, not Webots. 12 seeds (0 to 11) per row, 40 particles. In the first four worlds the robot drives a fixed route and both arms replay the same recorded sensor data; in Rooms it explores on its own. Trajectory error is over the whole path as known at the end of the run. Wall F1 compares mapped walls with real ones within 10 cm (1 is perfect). "Hard" doubles the simulator's noise and wheel calibration error (2% instead of 1%; Rooms has no calibration error).

| World | Noise | Trajectory RMSE (m), off | on | Wall F1, off | on | Closures (false) | Worse runs |
|---|---|---|---|---|---|---|---|
| Office ring, 74 m drive | standard | 1.77 ± 0.11 | 0.22 ± 0.04 | 0.34 ± 0.04 | 0.78 ± 0.12 | 162 (0) | 0 of 12 |
| Office ring | hard | 3.62 ± 6.28 | 2.69 ± 6.60 | 0.33 ± 0.08 | 0.47 ± 0.16 | 115 (0) | 0 of 12 |
| Figure of eight, 72 m | standard | 0.74 ± 0.26 | 0.14 ± 0.05 | 0.29 ± 0.11 | 0.85 ± 0.12 | 438 (0) | 0 of 12 |
| Figure of eight | hard | 2.73 ± 4.68 | 1.62 ± 4.32 | 0.36 ± 0.11 | 0.56 ± 0.15 | 340 (0) | 0 of 12 |
| `Maze.wbt` walls, 25 m | standard | 0.03 ± 0.03 | 0.02 ± 0.03 | 0.96 ± 0.04 | 0.97 ± 0.04 | 188 (0) | 0 of 12 |
| `Maze.wbt` walls | hard | 0.21 ± 0.23 | 0.16 ± 0.15 | 0.79 ± 0.20 | 0.82 ± 0.16 | 190 (0) | 4 of 12 |
| Identical lanes, never revisited | standard | 0.50 ± 0.12 | 0.50 ± 0.12 | 0.77 ± 0.17 | 0.77 ± 0.17 | 0 (0) | 0 of 12 |
| Identical lanes | hard | 1.03 ± 1.15 | 1.02 ± 1.13 | 0.48 ± 0.19 | 0.48 ± 0.19 | 0 (0) | 0 of 12 |
| Rooms, exploring | standard | 0.05 ± 0.02 | 0.05 ± 0.01 | 0.98 ± 0.03 | 1.00 ± 0.01 | 276 (0) | 1 of 12 |
| Rooms, exploring | hard | 0.08 ± 0.03 | 0.07 ± 0.02 | 0.95 ± 0.06 | 0.98 ± 0.03 | 446 (0) | 1 of 12 |

- **What got worse:** 6 of 120 runs lost more than 2 cm of trajectory accuracy or 0.02 of wall F1. The largest losses were 0.04 m and 0.11. All six were runs where the filter was already within 0.2 m, so there was little to gain. The position at the very end of the drive got more than 0.1 m worse in 3 runs, the largest from 0.06 to 0.91 m (office ring, hard); with closure off, errors along a loop can cancel at the end.
- **What it could not rescue:** the large spreads in the hard rows are runs where the filter lost its heading completely (up to 23 m off). Closure recovered one of five.
- **Where the gain comes from:** mostly not from the loops themselves. The pose graph also leans on the wheels where the scan gives no hold, and that re-weighting alone gives most of the improvement. Median trajectory error for closure off, the same graph with its loop edges removed, and the full method: office ring 1.75, 0.16, 0.21 m (hard: 1.59, 0.75, 0.48 m); figure of eight 0.76, 0.22, 0.12 m (hard: 0.80, 0.51, 0.33 m). The loops help further in three of those four rows, and they are what triggers the correction.
- **Live estimate:** closure fixes the past only when a loop closes. Error at the time the robot was there barely changes (office ring 1.77 to 1.69 m).
- **Cost:** 0.3 to 2.5 ms per step on average, on top of 6 to 11 ms. The longest single correction took 0.44 s. The solver is dense, so this grows with the drive: 1.3 s on a 256 m drive of four laps (about 500 keyframes).

Reproduce (about 20 minutes on 4 cores):

```bash
python scripts/bench_closure.py
```

Per-run results are in `results/bench_closure_runs.csv`. Settings were frozen before the evaluation worlds were written; [docs/LOOP_CLOSURE.md](docs/LOOP_CLOSURE.md) has the method.

### Stall guard, off against on

The same 90 runs as the first table, with `slam/stall_guard.py` on: runs ending more than 0.5 m off fell from 5 to 1, and the worst final error from 9.17 m to 0.50 m. In 60 forced stalls (34 s of pushing against a wall, new poses and seeds) the mean final error fell from 0.45 ± 1.06 m to 0.07 ± 0.12 m. It wrongly flagged 28 of 194,742 ticks of ordinary driving. Reproduce with `python scripts/bench_demo.py --stall-guard --out results/stall_guard` and `python scripts/bench_stall.py`.

## Loop closure

![The browser demo before and after a loop closes: the map was 2.5 m short and moves into place](docs/loop_closure.png)

*Left: the map as the robot comes back round, 2.45 m off. Right: the same run after the correction, 0.03 m off. Green is the true path, orange the estimate, pink the closure edges, red the real walls.*

`slam/loop_closure.py` watches the filter without changing it. It matches the last few keyframes against old ones, waits until several matches ask for the same correction, optimises a pose graph, and rebuilds the shared map from the corrected poses. A hypothesis is thrown away if the match is ambiguous, if it needs more drift than the odometry makes believable, or if it would put walls where the robot has seen free space.

In the demo, pick **Show a loop closing**, or switch the Loop closure box off to see the same corridor without it. In that world the robot follows the wall instead of exploring. The demo also runs with the stall guard on.

Both modules are optional and off by default, so the first results table still describes the plain filter.

## Design decisions and trade-offs

- **One shared map instead of a map per particle.** Full FastSLAM gives each particle its own map, so a particle that guessed the pose wrong also carries its own wrong map and can be dropped with it. Here the particles only estimate the pose, and the best one writes into a single grid (`slam/fastslam.py`). Memory and map updates stay constant as the particle count grows, which matters in Python and in the browser. Cost: a wrong pose written into the map is only cleared slowly by later scans, or by a loop closure if the robot comes back to a known place. Measured against per-particle maps on 60 s runs, accuracy was the same and per-particle maps cost about 25 times the time per step; see the investigation report.
- **Pick the mapping pose before resampling.** After resampling the weights are uniform, so the pose that writes the map is taken while the weights still reflect the scan match. It is the weighted mean of the particles.
- **Particle count.** Each particle scores every LiDAR beam in the demo (180) and every second beam in Webots (256 of 512); scoring is vectorised, so cost grows slowly with the particle count. With 10 particles the filter can still lose track after a collision (see the table); the Webots loop uses 50 and the demo 40.
- **Recovery logic in the demo loop, not in the planner.** The demo needed to stop parking when frontiers remained and to end runs with a result. `explore/planner.py` and the control code belong to teammates and are what the Webots loop runs, so the fixes (re-plan every 10 ticks, drop goals that stop making progress, drive towards frontiers the planner cannot score, stop when nothing reachable is left) live in `demo/py/runner.py`. Cost: the demo and the Webots loop now behave differently, and the Webots loop does not get these fixes.
- **A 2D stand-in simulator for the demo and benchmark.** Webots cannot run in a browser or in CI, so `demo/py/sim.py` uses the same robot radius, wheel base and LiDAR range on the real wall layout. Cost: no furniture, simplified physics, and the results table is for this simulator, not Webots.

## Known limitations

- A long stall against a wall at a shallow angle (17 degrees in the benchmark) is not caught by the stall guard and can still pull the estimate off by up to 0.9 m. Steeper stalls are caught; with the guard off, any long stall can do this.
- Error still builds up until the robot returns to a place it has seen. Loop closure then corrects it, but cannot recover a run where the filter has lost its heading.
- Loop closure and the stall guard are not connected to the Webots controller yet, and neither has been run in Webots.
- In plain corridors longer than the 4 m LiDAR range the filter falls behind the wheels. This is the main source of the drift above.
- The benchmark numbers come from the 2D demo simulator, not Webots. The Webots worlds have not been re-run since the accuracy fixes.
- The motion model's noise parameters are set by hand, not calibrated on the Webots robot.

## Run the tests

```bash
pip install numpy pytest
pytest
```

The suite covers particle initialisation, the motion update, resampling, a short end-to-end SLAM loop, frontier detection, the evaluation metrics, and a headless run of the demo loop. CI runs it on every push.

## Run it in Webots

1. Install [Webots R2025a](https://cyberbotics.com/) (the worlds use R2025a protos) and the Python packages: `pip install -r requirements.txt`.
2. Open one of the worlds in `webots_worlds/`: `SLAM_Project.wbt`, `Small_Room.wbt`, `Maze.wbt` or `Large_Appartment.wbt`.
3. The robot's controller is `robot_controller`. By default it runs frontier exploration (`scripts/live_slam_frontier.py`).
4. To run the random-walk baseline instead, change the import at the top of `controllers/robot_controller/robot_controller.py` to `scripts.live_slam_random`.
5. Map snapshots and a CSV log are written to `controllers/robot_controller/eval_logs/` as the run goes.

## Project structure

```
controllers/robot_controller/
  robot_controller.py      Webots entry point
  slam/
    fastslam.py            particle filter: predict, weight, resample, map update
    particles.py           particle set, effective sample size, low-variance resampling
    occupancy.py           log-odds occupancy grid and inverse sensor model
    visualize.py           map snapshots (matplotlib)
  models/motion.py         differential-drive motion models
  explore/
    frontiers.py           frontier detection and clustering
    planner.py             frontier scoring and selection
  control/
    path_planner.py        A* on the occupancy grid, path simplification
    waypoint_follow.py     go-to-goal controller
    trap_recovery.py       stuck detection for the random baseline
  robots/robot.py          Webots motors, encoders and LiDAR
  eval/                    coverage and entropy metrics, CSV logger
  scripts/                 run loops (live_slam_frontier.py, live_slam_random.py,
                           benchmark_exploration.py) and plotting helpers
  tests/                   frontier and metric tests
tests/                     particle filter and SLAM loop tests
demo/                      browser demo (Pyodide) and its build script
scripts/bench_demo.py      headless benchmark of the demo simulator
results/                   benchmark CSVs
webots_worlds/             the four Webots worlds
```

`controllers/robot_controller/eval_logs/` holds two CSVs from mock runs used while developing the logger. They are not experimental results.

## Team and roles

Group project for Intelligent Robotics (06-30227), University of Birmingham.

- **Ramy Mekhzer:** SLAM core. Particle filter, motion and measurement models and the step-window inverse sensor model.
- **Bassel Kenaan:** exploration. Frontier detection and clustering, frontier selection, evaluation metrics and logging.
- **Sahib Singh:** robot control. Webots robot interface, A* path planning and waypoint following.

## Attribution

The motion model equations and the overall particle filter structure follow [PythonRobotics](https://github.com/AtsushiSakai/PythonRobotics) (Atsushi Sakai). The Bresenham line tracing in `slam/occupancy.py` follows [toolbuddy/2D-Grid-SLAM](https://github.com/toolbuddy/2D-Grid-SLAM). Webots provides the simulator and hardware API; NumPy and Matplotlib are used throughout.
