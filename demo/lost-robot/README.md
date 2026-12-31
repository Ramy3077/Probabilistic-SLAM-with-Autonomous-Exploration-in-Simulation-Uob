# Lost Robot

A small browser game about not knowing where you are. You are a robot in a dark building. You see only what your laser touches, your wheels lie to you, and your map is made of your own mistakes. Find the door, or find someone, before the battery dies.

It was added to this repository after the group project, as a way to feel what the particle filter does. The team and their roles are in the [main README](../../README.md#team-and-roles).

```bash
python3 -m http.server 8000 --directory demo/lost-robot
# open http://localhost:8000
```

No build step, no dependencies, no external files. `demo/build.sh` also copies it into the Pyodide demo's output at `/lost-robot/`.

## How to play

| | |
|---|---|
| Move | Arrow keys or WASD, or drag anywhere |
| Run | Hold Shift, or drag past the inner circle |
| Pause, sound | Escape or P, M |

There is one trade. Wheels and laser share the power: standing still, the light reaches 4.6 m; walking, 3.2 m; running, 1.25 m with a sixth of the beams. Running is more than twice as fast, and you stop knowing where you are.

When the filter is unsure, the walls, the light and you come apart into red, green and blue copies. Each copy is a place the robot may really be. Stand still near something it remembers and they fall back together into white. The door opens when 85% of the particles are inside its ring **and** you are really there.

Floors: First light, Haste, Wet floor, Three doors, Someone, Blackout. Then endless floors, and a race against an explorer that picks its goals with this project's frontier score. Every floor ends by laying the true building over the map you believed in.

Address options, mostly for testing: `?floor=twins`, `?depth=6`, `?race`, `?seed=5`, `?auto=vet` (plays itself).

## What is real

- `js/filter.js`, `js/occupancy.js`: a port of `slam/fastslam.py`, `slam/particles.py`, `slam/occupancy.py` and `models/motion.py`. `tools/make_reference.py` records a run of the Python code with every random draw; `tests/parity.test.mjs` replays it. Over 90 ticks the poses agree to 1e-9 m and no map cell differs.
- `js/explorer.js`: frontier detection, clustering and the choice of goal follow `explore/`. The same test checks that it picks the same frontiers as the Python code in four cases. Path following and recovery are the game's own and simpler than `demo/py/runner.py`.
- Nothing on screen is an effect laid over the truth. The renderer draws the current scan at 24 poses sampled from the particle set. The true pose is used only by the simulator, the rules, and the reveal.
- `tests/test_lost_robot_reference.py` in the main suite fails if the Python code changes and the recording no longer matches.

## Where the game departs from the project

| Change | Why |
|---|---|
| Wider motion noise, likelihood temperature 0.1, `sigma_hit` 0.08 | The robot's wheels are worse, and beams are treated as less independent. Same model, other numbers (`js/rules.js`). |
| `p_unknown` 0.85 instead of 0.3 | With 0.3, unmapped ground ahead scored worse than known walls behind, and the estimate stayed behind while running: errors of 3 to 4 m at a spread of 0.2 m. With 0.85, error and spread are of the same size, which a test checks. |
| The map is drawn only while sure, or after 1.4 s of standing still | Writing while unsure made the shared map agree with the robot's own mistake and hid the uncertainty. Now stopping is a decision: it settles for its best guess, right or wrong. |
| Particles spread out when the scan does not fit the map | So that being wrong is visible and can be recovered from. The project has no such recovery. |
| "Three doors" starts with three equal hypotheses on a known plan | The project always starts from one known pose. |

## Decisions

- **One control.** Look, walk and run are one axis, so there is nothing to explain and it works with a thumb.
- **The door tests certainty as well as position.** It turns "how sure is the filter" into the thing you are trying to win.
- **The battery is a clock.** An earlier version charged extra for running. That made running barely worth it, which removed the choice.
- **Generated floors are checked before they are shown** (`js/generator.js`): a route for a body wider than the robot, and battery for at least twice the walk. If a draft fails, another is drawn.

## Two rounds of review

Each round: play it headless, look at the screenshots at 1440 and 390 px, name the three weakest points, fix them.

| Round | Weak point | Fix |
|---|---|---|
| 1 | The hint text contradicted the gauge | Hints follow the state of the filter |
| 1 | The explorer's panel was small and full of jargon | Bigger, in plain words, its choices drawn on its map |
| 1 | The end screen said "You always knew where you were" when that was false | It reports the worst real error |
| 2 | Leaning on a wall charged the battery again and again | One charge per contact |
| 2 | Some races started almost at the door, and showed a battery that meant nothing | Longer routes only, no battery in a race |
| 2 | The title's robot hid behind the text on phones, and locked floors were unclear | New placement, locked floors marked |

## Tests

```bash
node --test "demo/lost-robot/tests/*.test.mjs"   # Node 22, about 40 s
python demo/lost-robot/tools/make_reference.py --check
node demo/lost-robot/tools/browser_check.mjs     # needs Playwright; keys, touch, win, loss, race, screenshots
node demo/lost-robot/tools/tune.mjs 4            # how two test players fare on each floor
```

The solvability tests use a test player that knows the route and steers by the walls, but still needs the filter to be sure at the door. It wins all six floors on four seeds each and generated floors down to depth 12. A further 1500 generated floors are checked by route and battery only.

## Limits

- That player is not a person. It shows a floor *can* be won, not that it is fun or fair the first time.
- The filter can be certain and wrong. That is honest, and sometimes it will feel unfair. In Three doors, leaning on a wall without leaving the room used to settle it on a random room within seconds. Wheels now stall against a wall, which leaves 0 wrong rooms in 24 after four seconds and 3 in 24 after eight.
- One shared map and no loop closure, as in the project: on long floors the map bends and stays bent.
- Frame times were measured only in headless Chromium without a graphics card. The game lowers its resolution when frames stay slow, but it has not been run on a real phone or laptop.
- The sound was written without being heard. It runs without errors; whether it is good needs ears.
