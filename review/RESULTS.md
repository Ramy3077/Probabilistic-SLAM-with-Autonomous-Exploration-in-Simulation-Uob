# Loop-closure review: results

Run against `claude/loop-closure` at b8e9fca (2D simulator, not Webots), after
the criteria in PREREGISTRATION.md were committed. Seeds 7100-7109. The scripts
need `slam/loop_closure.py`, so run them on that branch.

| scenario | variant | final m | rmse m | map F1 | lower final | >0.5 m worse | closures | false | ms/step q1->q4 | max ms |
|---|---|---|---|---|---|---|---|---|---|---|
| long_loop | off | 0.379 | 0.593 | 0.422 | 0/10 | 0 | 0 | 0 | 15.7->16.4 | 49 |
| long_loop | on | 0.089 | 0.578 | 0.992 | 8/10 | 0 | 223 | 0 | 14.7->14.4 | 387 |
| long_loop_slip | off | 1.484 | 1.007 | 0.274 | 0/10 | 0 | 0 | 0 | 16.2->15.9 | 47 |
| long_loop_slip | on | 0.250 | 0.772 | 0.582 | 9/10 | 0 | 217 | 0 | 14.6->14.0 | 449 |
| long_loop_heavy_slip | off | 9.888 | 7.025 | 0.224 | 0/10 | 0 | 0 | 0 | 15.3->14.9 | 53 |
| long_loop_heavy_slip | on | 9.888 | 7.025 | 0.224 | 0/10 | 0 | 0 | 0 | 15.2->13.9 | 241 |
| symmetric_loop | off | 0.138 | 0.103 | 0.945 | 0/10 | 0 | 0 | 0 | 12.0->12.2 | 58 |
| symmetric_loop | on | 0.073 | 0.100 | 0.999 | 6/10 | 0 | 290 | 0 | 12.5->12.4 | 319 |
| symmetric_loop_slip | off | 0.424 | 0.511 | 0.408 | 0/10 | 0 | 0 | 0 | 12.1->11.2 | 23 |
| symmetric_loop_slip | on | 0.266 | 0.423 | 0.813 | 7/10 | 0 | 242 | 0 | 11.8->11.5 | 335 |
| twin_corridors | off | 0.076 | 0.048 | 1.000 | 0/10 | 0 | 0 | 0 | 10.9->10.5 | 15 |
| twin_corridors | on | 0.076 | 0.048 | 1.000 | 0/10 | 0 | 0 | 0 | 10.7->10.4 | 136 |
| twin_corridors_slip | off | 0.885 | 0.697 | 0.432 | 0/10 | 0 | 0 | 0 | 11.2->10.3 | 22 |
| twin_corridors_slip | on | 0.885 | 0.697 | 0.432 | 0/10 | 0 | 0 | 0 | 11.0->10.5 | 172 |
| periodic_corridor | off | 0.491 | 0.279 | 0.888 | 0/10 | 0 | 0 | 0 | 12.7->11.8 | 24 |
| periodic_corridor | on | 0.491 | 0.279 | 0.888 | 0/10 | 0 | 0 | 0 | 12.1->12.2 | 46 |
| no_loop | off | 0.093 | 0.045 | 0.998 | 0/10 | 0 | 0 | 0 | 12.1->12.6 | 22 |
| no_loop | on | 0.093 | 0.045 | 0.998 | 0/10 | 0 | 0 | 0 | 12.2->13.2 | 37 |
| no_loop_slip | off | 0.784 | 0.318 | 0.644 | 0/10 | 0 | 0 | 0 | 12.0->13.6 | 20 |
| no_loop_slip | on | 0.784 | 0.318 | 0.644 | 0/10 | 0 | 0 | 0 | 13.1->14.1 | 40 |

"lower final" counts seeds whose final error fell; unchanged runs are not counted.

| Criterion | Result |
|---|---|
| 1 final error on real loops | pass: median -77% (8/10 seeds), with slip -83% (9/10) |
| 2 map F1 | pass: 0.42 -> 0.99 |
| 3 no scenario worse in the median | pass |
| 4 runs over 0.5 m worse | pass: none |
| 5 false closures | pass: 0 of 972 |
| 6 no closures where nothing is revisited | pass: none |
| 7 long drives | **miss**: step time 1.10x (limit 1.5x), but worst step 1.28 s (limit 1 s) on 4 laps |
| 8 autonomous demo, 40 runs | pass: over 0.5 m in 5 runs on main, 4 with closure, 0 with closure and stall guard |

In criterion 8 closure alone made two already-lost runs worse at the end
(noise 2, seeds 7100 and 7105: 1.45 -> 3.56 m, 1.15 -> 3.20 m). Seed 7103 accepted
two closures about 11 degrees and 0.5 m wrong while the estimate was off after a
collision. The browser demo ships with the stall guard on, where none of the 40
runs ended over 0.5 m.
