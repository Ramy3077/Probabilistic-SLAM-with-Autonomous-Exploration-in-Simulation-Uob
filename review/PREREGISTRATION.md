# Loop-closure review: what I will accept, written before seeing any result

Written from `main` (2bb9898) without reading `claude/loop-closure`. World
difficulty was tuned on seeds 900-905 with the existing filter only. The seeds
below had not been run with any variant when this was committed.
All numbers are from the project's 2D simulator, not Webots.

**Design.** Each scenario/seed is recorded once (encoders, LiDAR, true pose,
driven from the true pose) and replayed through the filter without and with
closure: 40 particles, same filter seed. `off` is the filter as on `main`.
Seeds 7100-7109. Defaults of the branch are used as shipped; no tuning by me.

**Scenarios.** `long_loop` (64 m, irregular, 1.3 laps), `symmetric_loop` (four
identical sides), `twin_corridors` (serpentine of identical corridors 2.1 m
apart, never revisited), `periodic_corridor` (a niche every 3 m, one way),
`no_loop` (six different rooms, one way), and slip versions of these.

**Metrics.** Online final error, RMSE over the run, map F1 (10 cm), accepted
closures, false closures (relative pose wrong by > 0.5 m or > 15 deg against
truth), time per step.

**Helps**, all required:
1. `long_loop` and `long_loop_slip`: median final error at least 25% lower, and
   lower in at least 7 of 10 seeds, in each.
2. `long_loop`: median map F1 higher.

**Does no harm**, all required:
3. No scenario's median final error or RMSE rises by more than 0.05 m, or 10%
   if that is larger.
4. Over all runs, at most 5% end more than 0.5 m worse than their own `off` run.
   (`long_loop_heavy_slip` is reported but exempt: `off` is already lost there.)
5. False closures: none in runs without slip; at most 5% of accepted ones with slip.
6. `twin_corridors`, `periodic_corridor`, `no_loop`: zero closures between
   places more than 2 m apart in truth.

**Runs acceptably:**
7. Median step time in the last quarter of a 4-lap `long_loop` at most 1.5x the
   first quarter, and the worst single step under 1 s natively.
8. Autonomous demo loop, seeds 7100-7119, noise 1 and 2: runs ending more than
   0.5 m off do not increase by more than 1 of 40, coverage median does not drop
   by more than 1 point, every run terminates.

"Does nothing" means 3-8 hold but 1-2 fail because few closures are accepted.
"Harms" means any of 3-6 fails.
