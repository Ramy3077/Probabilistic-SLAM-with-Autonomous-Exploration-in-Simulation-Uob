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
| See what it thinks | T, or the Think button: tap to keep it open, hold to peek |
| Pause, sound | Escape or P, M |

Directions are the screen's, not the robot's. There is one trade. Wheels and laser share the power: standing still, the light reaches 4.6 m; walking, 3.2 m; running, 1.25 m with a sixth of the beams. Running is more than twice as fast, and you stop knowing where you are.

When the filter is unsure, the light, the remembered walls and you come apart into red, green and blue copies. Each copy is a place the robot may really be. Stand still near something it remembers and they fall back together into white. The door opens when 85% of the particles are inside its ring **and** you are really there.

Floors: First light, Haste, Wet floor, Three doors, Someone, Blackout. Then endless floors, and a race against an explorer that picks its goals with this project's frontier score. Every floor ends with the walk told again: the robot you thought you were and the one you were set off together, and the true building lights up as the real one passes it. A key or a tap skips to the end. A lost floor also says what cost you the most and what to try, and gives you a fuller battery next time (a fifth more for each loss, at most three fifths).

Address options, mostly for testing: `?floor=twins`, `?depth=6`, `?race`, `?seed=5`, `?auto=vet` or `?auto=new` (plays itself, knowing the way or not), `?lab=run` (the workbench).

## What it teaches

The game is about one question: why does the robot lose track, and how does it find itself again? Four places answer it, each in plain words, and all can be ignored or switched off (Explanations, on the title and pause screens).

| | |
|---|---|
| Hints (`js/hints.js`) | One line when something happens, such as "Running, it fires 30 beams a look, not 180." Each waits for the state of the filter that makes it true, is said at most once a visit, and twice ever. About 4 s of quiet come before each. One worth hearing waits its turn for up to 12 s and is then said in the past tense. Warnings never wait. |
| The thinking view | The guesses as arrowheads (hollow if they fit badly), the best guess's beams with a dot where they end on a remembered wall and a cross where they do not, the average guess that the map is drawn from, and whether it is drawing. Time runs at about a third of its speed while it is open. Not offered in a race. |
| A lesson after each floor (`js/lessons.js`) | One moment from that run, replayed and explained in two or three steps. Every number in the words is read from the recorded frames. |
| The workbench (`js/lab.js`) | Four knobs: speed, wheel slip, number of guesses, laser noise. It shows what the robot believes and what is real, and says whether it is sure, and whether it is right. |

All four read the same recording (`js/record.js`), which watches the filter and changes nothing. "Fit" is the share of beam ends that land on a remembered wall, counted softly with the filter's own `sigma_hit`. "Spread" is the root mean square distance of the guesses from their average. `tests/teach.test.mjs` plays all floors and checks each hint and number against the filter.

## What is real

- `js/filter.js`, `js/occupancy.js`: a port of `slam/fastslam.py`, `slam/particles.py`, `slam/occupancy.py` and `models/motion.py`. `tools/make_reference.py` records a run of the Python code with every random draw; `tests/parity.test.mjs` replays it. Over 90 ticks the poses agree to 1e-9 m and no map cell differs.
- `js/explorer.js`: frontier detection, clustering and the choice of goal follow `explore/`. The same test checks that it picks the same frontiers as the Python code in four cases. Path following and recovery are the game's own and simpler than `demo/py/runner.py`.
- Nothing on screen is an effect laid over the truth. The renderer draws the current scan at 24 poses sampled from the particle set. The true pose is used only by the simulator, the rules, and the reveal (`js/reveal.js`). `tools/browser_check.mjs` moves the true robot and fills in the true walls on five floors: no pixel changes. Moving the particles changes over 50,000. It does the same with the thinking view open, on two floors.
- The remembered walls part into three colours by how far those guesses really stand from each other (at most 30 cm). How far the walls then break into loose pieces follows the filter's spread, but where each piece drifts is invented. So are the dust, the slab joints and the concrete, which hang on the robot's own map.
- Guesses less than 7 cm apart are drawn as one robot, and stand exactly where they are from 20 cm. The walls are never tidied like this.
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

- **The look has one rule: everything is drawn like a floor plan.** The lettering (`js/letters.js`) is walls with cut corners, buttons share the corners, and the O of the name is a room with its door open. The name on the title parts by the doubt of the robot wandering behind it.
- **The robot reacts only to what it can know** (`js/robot.js`): its wheels, bumper, battery and filter. Its eyes go wide when lost.
- **Corners are brushed past.** Clipping a corner by up to 15 cm slides the robot round it instead of stopping it and charging battery. This lost more tries of Haste than slowness did.

## Who can finish a floor

`node tools/newcomer.mjs all 40` plays every floor with a player made to be like someone who has never seen it. They take 0.5 to 0.8 s to react, hold one of eight directions and aim loosely, stop to think, explore only what the robot has mapped, run half the straights, sometimes run when they should not, and do not always stop when lost. Each of 40 people makes three visits and learns nothing in between except what the game gives: a fuller battery after a loss.

| Floor | First visit, before | now | By the third, before | now |
|---|---|---|---|---|
| First light | 100% | 100% | 100% | 100% |
| Haste | 0% | 93% | 0% | 100% |
| Wet floor | 83% | 95% | 100% | 100% |
| Three doors | 95% | 95% | 100% | 100% |
| Someone | 88% | 93% | 100% | 100% |
| Blackout | 3% | 83% | 18% | 100% |

What changed: Haste is 26 m long instead of 40, starts with a clear straight to feel a run in, and has battery 90 instead of 54. Blackout is 19 m instead of 32, and the light is off for 2.6 s instead of 3.2. Wet floor and Someone have about a tenth to a fifth more battery. Earlier tests used players who knew the way (`tools/fairness.mjs`), which hid all this.

Haste can now be walked from end to end, which it could not before. Running still costs certainty: the widest spread in a visit averages 0.36 m for this player and 0.17 m for one who never runs. For clumsy hands it does not even save time. Someone who never runs finishes 98% of first visits (half of them within 65 of battery), this player 93% (67), someone who runs everywhere 75% (72).

For those who know the way, Haste has a mark: **Swift**, for running out on 35 battery or less. It counts battery used, so the fuller battery after a loss does not help, and nothing depends on it. In `tools/fairness.mjs haste 40`, players who know the way and run get it in 23 to 40 of 40 tries, depending on their hands. Those who walk use 36.0 at the very least. A flawless walk that grazes every corner can just reach 34.9, so the mark also asks for more than a second of running.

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

A later pass worked only on finish, in four rounds of playing and fixing, each compared with the earlier frames:

| Round | Weak point | Fix |
|---|---|---|
| 1 | Pixelated walls, flat light, a robot like a play button, hard cuts, a reveal like a plot | Traced walls, wall faces, laser returns, dust, a character, arrivals and exits, a reveal that tells the walk |
| 2 | Walls burnt out to white; the robot was a blur even when sure | Light rebalanced; near-identical guesses drawn as one robot |
| 3 | On phones, long buildings were tiny in the reveal; the person looked like an egg | Long buildings stand on end; the person has a hood, a face and a lantern |
| 4 | In mild doubt the robot became a smear; text lay over the opening door | The middle guess of each colour is drawn strongest; the display leaves with you |

## Tests

```bash
node --test "demo/lost-robot/tests/*.test.mjs"   # Node 22, two to three minutes
python demo/lost-robot/tools/make_reference.py --check
node demo/lost-robot/tools/browser_check.mjs     # needs Playwright; keys, touch, win, loss, race, screenshots
node demo/lost-robot/tools/tune.mjs 4            # how two test players fare on each floor
node demo/lost-robot/tools/newcomer.mjs all 40   # how someone new fares on each floor
node demo/lost-robot/tools/fairness.mjs haste 24 # players who know the way, by reaction time
```

The solvability tests use a test player that knows the route and steers by the walls, but still needs the filter to be sure at the door. It wins all six floors on four seeds each and generated floors down to depth 12. A further 1500 generated floors are checked by route and battery only.

## Limits

- That player is not a person, and neither is the newcomer, whose habits were guessed and not measured on people. Real players may fare worse or better.
- The hint for a view that does not fit the map is rare: the robot usually redraws before it notices.
- The filter can be certain and wrong. That is honest, and sometimes it will feel unfair. In Three doors, leaning on a wall without leaving the room used to settle it on a random room within seconds. Wheels now stall against a wall, which leaves 0 wrong rooms in 24 after four seconds and 3 in 24 after eight.
- One shared map and no loop closure, as in the project: on long floors the map bends and stays bent.
- Frame times were measured only in headless Chromium without a graphics card. The game lowers its resolution when frames stay slow, but it has not been run on a real phone or laptop.
- The sound was written without being heard. Rendered offline it does not clip, and events stand clear of the hum. Whether it is good needs ears.
- Without a graphics card, at full resolution and 1440 x 900, a race frame takes about 55 ms against 45 ms for the first version. On a machine that slow the game lowers its resolution and goes without concrete, bloom and most echoes; at phone size with the CPU slowed 4x it then draws as fast as before (about 100 ms, still not smooth).
