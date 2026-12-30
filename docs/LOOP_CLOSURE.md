# Loop closure and stall guard: design notes

Everything measured here comes from the 2D simulator (`demo/py/sim.py`), not Webots.

## What was wrong

The filter keeps one shared map. In a plain corridor longer than the 4 m LiDAR range, the scan does not say how far along the robot is. Two things then happen:

1. **The estimate lags the wheels.** The filter prefers poses that keep the scan on walls it has already mapped, and a fifth of its particles assume some wheel slip on each step. In the bare stretches of the development world a half-metre step came out 5 to 27 cm short. Turning the slip hypothesis off (`p_slip=0`) removed most of the drift on two development seeds, but that hypothesis is what lets the filter survive collisions, so it stays.
2. **The error hides.** Going out along one side of a loop and back along the other, the two lags partly cancel. A map can be 0.9 m wrong in the middle and look 0.2 m wrong where the loop meets.

## Approach

`slam/loop_closure.py` sits beside the filter and does not change it. With closure off, the code path is the one that was there before.

| Choice | Why |
|---|---|
| Keyframes every 0.5 m, plus a stored scan every 6 cm | The graph stays small enough to solve densely in NumPy; the extra scans keep the rebuilt map as solid as the live one. |
| Match the last 5 keyframes together against about 13 old ones | One scan in a corridor fits almost anywhere. A few metres of driving usually includes a corner or a doorway. |
| Correlative search (coarse, then fine), not ICP | It does not need a good starting guess, and its scores show whether a second place fits nearly as well. |
| Edge weights from the wall normals in the scan | Where walls face a direction, the filter's step is trusted to 1 cm. Where none do, the wheel odometry is used, with a wider tolerance. This puts the correction where the drift happened. |
| Dense Gauss-Newton with a Huber kernel on loop edges | A redescending kernel would ignore a true loop whose starting error is 2 m, which is the case that matters. |
| Rebuild the whole grid from corrected poses | A shared map cannot be bent in place. A vectorised copy of `update_map` keeps this to a fraction of a second. |

Per-particle maps would be the textbook FastSLAM answer. They were measured earlier at about 25 times the time per step, with no gain on short runs.

## Rejecting false closures

A match must pass all of these, in order:

1. **Fit:** enough overlap with known space, a high share of points on walls, few points in space seen to be free.
2. **Uniqueness:** no other pose more than 0.3 m away scores within 12% of it. This rejects plain corridors.
3. **Agreement:** at least 3 matches, spread over at least 1 m of driving, ask for the same correction.
4. **Believable drift:** bending the odometry chain to fit must cost less than chi-squared 25. On the development worlds true loops cost up to 11 and look-alike lanes at least 56.
5. **Consistent map:** after optimising, later scans must not put walls where earlier scans saw free space.

Failing 4 or 5 discards the hypothesis and leaves the filter untouched. `tests/test_loop_closure.py` drives a world of identical lanes, checks that nothing closes, and checks that it would close wrongly with steps 4 and 5 removed.

## How the benchmark was kept fair

- Settings were chosen on the `dev_*` worlds and `demo_loop`, seeds 1000 and up, and committed before the `eval_*` worlds were written (see the git history). Evaluation uses seeds 0 to 11. Nothing was changed after seeing evaluation results.
- On the scripted worlds, the drive follows the true pose and is recorded once. Both arms replay the same sensor data.
- Each wheel gets a fixed calibration error per run (sd 1%, or 2% in the hard setting). The demo simulator has none, which would flatter anything that trusts the wheels.
- "Same graph, no loops" is an ablation: the wheel-weighted keyframe chain without any closures. It shows how much of the gain comes from re-weighting the odometry and how much from closing loops.
- A closure counts as false if its relative pose is more than 0.5 m or 10 degrees from the truth.
- Trajectory error is the error of the whole path as known at the end of the run. Correcting the past is the point of closure; the error at the time the robot was there is in the CSV as `live_rmse_m`.

## Stall guard

`slam/stall_guard.py` compares the current raw scan with the one 4 ticks earlier and works out how far the walls say the robot moved along the direction the wheels report. If that is under 40% of the wheel distance, 90% of the particles are told the robot stood still. It never looks at the map, because the map is what goes wrong: the scan is written at the crept pose, and the map then agrees with it. With no wall facing the direction of travel it has no opinion and does nothing.

The first version was evaluated on seeds 0 to 11 and wrongly flagged 12% of ordinary driving ticks: wall normals taken from adjacent beams were noisy enough to make side walls look like evidence. The fix (normals over a wider baseline, and only walls within 60 degrees of head-on) was made on the development worlds and evaluated on new seeds, 100 to 111. The price is that shallow stalls, such as sliding along a wall at 17 degrees, are no longer caught. The failing case is now a test.

## Limits

- Closure only acts when the robot returns somewhere. Until then the live estimate drifts as before.
- If the filter has lost the heading completely, closure cannot recover it. The search covers 17 degrees and 3.5 m.
- Truly identical places that are also consistent with all earlier free space cannot be told apart by any of the checks.
- A scale error common to both wheels cannot be seen from a loop.
- The Webots controller does not use either module yet, and neither has been run in Webots.
