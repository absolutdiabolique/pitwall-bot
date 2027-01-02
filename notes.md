# Notes — PITWALL API, bots, and the team-deathmatch idea

Working notes meant to make it easy to pick this back up on another machine. Not polished documentation.

## 1. PITWALL API reference

PITWALL (`siddharthahiremath/pitwall`, forked as `absolutdiabolique/pitwall-1`) is a bot-racing game.
Each bot is a Python file with up to two entry points, run in a sandboxed subprocess/exec at ~20Hz:

```python
def setup(ctx) -> dict:   # called once per race, before the start
    ...
def drive(state) -> dict: # called every tick (~20Hz)
    ...
```

### `setup(ctx)`
Allocates car stats under a 60-point budget. Cost model per stat level `l`: `cost = l*l/4 + l` (convex —
diminishing returns, so spreading points is usually better than maxing one stat). Returns level choices for
downforce / drag / battery / tyres / weight (exact key names are in `examples/v3_template.py` and
`examples/apex.py` in the game repo — not duplicated here since they may drift).

### `drive(state)`
Returns `{"steer": float, "throttle": float, "brake": float, ...}` (plus optional v3 fields like
`brake_bias`, `manual_pit`). Key `state` fields used by the bots in this repo:

- `me["s"]`, `me["n"]` — position along track centerline (arc length) and lateral offset.
- `ahead[i]["d"]`, `ahead[i]["curvature"]` — lookahead points with distance and track curvature.
- `me["wheels"]` — per-wheel temp/wear/load/grip (API v3).
- `me["wake"]`, `me["tailwind"]` — drafting signals (API v3). Drafting reduces downforce
  (`down *= 1 - .18*wake`) and drag (`kd *= 1 - .24*wake`) — see `server.py` `Car.grip()`.
- `me["road_grip"]`, `me["wetness"]` — track surface condition (API v3).
- `ahead[i]["lines"]` — per-position racing-line grip/wetness/rubber/marbles for left/center/right (API v3).
- `me["ers"]["temp"]`, `me["ers"]["limit"]` — ERS thermal taper: above 56°C,
  `ers_limit = clamp(1 - .035*(battery_temp-56), .35, 1)` (API v3).
- `brake_bias` (0.35–0.65) — front/rear brake-heat and wear split (API v3).

### Physics gotchas learned the hard way
- `server.py`'s own `contact_grip()`/`grip()` already folds thermal + load-weighted grip into a single
  `tyre_grip_factor` when `SIM.adaptive=True` — don't re-derive grip from `me["wheels"]` separately, it's
  redundant and easy to get wrong.
- **Minimum-curvature racing line**: solving "cancel curvature everywhere" (`D @ n = -k_ref` via least
  squares) is ill-posed on a closed loop — total signed curvature around any simple closed curve is a fixed
  topological invariant (≈2π), so that system has no good solution (offsets blew up to ±364m in testing).
  Fix: smooth the *existing* curvature-proportional heuristic target with Tikhonov regularization instead of
  trying to cancel curvature directly — well-posed because the fit-to-target term anchors scale. Must be
  solved over the whole lap at once, not a short reactive window.
- A live forward/traction speed-pass (valid in `setup()`'s closed-loop `_estimate_lap()`, which has the whole
  track) made things **worse** when run live over a short (~400m) `ahead` window reseeded from current speed
  every tick — it compounds noise instead of finding real pace. Removed; kept only a backward braking pass.

### Local test harness (in the game repo, not here)
- `tests/support/inproc.py` (`InProcWorker`) / `runner_core.py` (`BotSpaces`) — bots run **in-process** via
  `exec()` into per-car namespace dicts, directly inspectable from a script after a run. Much faster than
  shelling out, and lets you log training data with no file I/O.
- `tests/sim/race_tools.py` (`grid()`, `run_until()`) — multi-car in-process race harness. `grid()` applies a
  NEUTRAL setup by default and does **not** call a bot's own `setup()` — call `car.worker.run_setup(...)` +
  `car.apply_setup(...)` manually if you need that.
- `trackgen.generator.generate(seed, ttype)` + `server.set_world(t)` — generate a real procedural track
  (`power`/`technical`/`street`/`flowing`/`mixed`/`classic`) for testing. **Only testing on "classic" is not
  enough** — a live bug (see below) only showed up on other track types / in real traffic, never reproduced
  locally despite extensive attempts on all generated types.
- numpy is safe as a bot runtime dependency (the sandbox shares `sys.prefix` with the server), but the NN bot
  here still uses a pure-Python forward pass for portability.

### Context-cost lesson (tooling, not game-specific)
Never `Read` a large generated data/weights file directly into the conversation — a ~140KB weights-literal
file once cost ~60k tokens and got truncated. Assemble such files via a script that reads/writes on disk
instead (see how `bots/neural_net_v3.py` was built: header + support code + weight literals assembled by a
Python script, never opened with the Read tool).

## 2. The bots in this repo

- **`bots/time_optimal_v3.py`** — the fastest bot and the one to upload (Dec 25 2026). Written from scratch from the game's
  physics; shares no code with the others. See section 7.
- **`bots/optimal_line_v3.py`** — hand-tuned controller with a precomputed whole-lap racing line (see the
  curvature gotcha above), plus v3-aware wake/thermal/brake-bias/ERS logic. Solo lap ~65.6s on Classic
  (vs. ~67.5s for a plain reactive-heuristic line). Validated safe in multi-car testing.
- **`bots/neural_net_v3.py`** — (Dec 20 2026 retrain on the current teacher, see section 6) 95→256→96→3 tanh MLP with a linear input
  skip, 49.8 k parameters, pure-Python forward pass (numpy only for the line build in `setup()` and two `np.interp` per tick), weights
  embedded as base64 float16 (the game refuses scripts > 200 000 chars; the bot is ~170 k). Behavior-cloned from the minimum-curvature-line
  teacher on 150 generated tracks + Classic (dry and rain), then 2 DAgger rounds; no lidar; sees the racing line's curvature/offsets and
  wetness. On the 21 benchmark tracks: solo/5-car/stint 0 DNF, 0 collisions, 0 s off-track (teacher the same), +0.2 / +0.2 / +0.6 % finish
  time vs the teacher; mixed field +0.4 % with 18 collisions vs the teacher's 15 (Classic best lap 62.98 s vs 63.06 s). Built by
  `tools/nn/build_bot.py` from `tools/nn/bot_template.py` + `tools/nn/weights/neural_net_v3.json` - edit the template, never the generated bot.
- **`bots/neural_net_v3_legacy.py`** — the previous network (59→64→32→3, 6,019 params, behavior-cloned on ~51k samples from 12 races
  with an *old* teacher, sklearn `MLPRegressor`; R² 0.99 / 0.985 / 0.965). Fine on Classic (67.2 s) but a lone car fails on most generated
  tracks (6/21 DNF, 626 collisions, ~4,000 s off-track solo; 7 DNF / 3,497 collisions in 5-car races). Kept only for comparison; also in
  git history (`117f567`).

## 3. Open thread: unresolved live bug (in the game, not in this repo)

A deployed version of the optimal-line approach caused a real live failure once: 55–73 track-limits
violations, 230s/60s penalties owed, cars stuck sliding on grass near-zero speed. **Never reproduced
locally** despite: solo runs on all 5 generated track types, multi-car races up to 18 laps on 5 types, and
two attempted forced-collision tests (both turned out methodologically flawed — they read normal
grid/pit-lane-merge state as "post-collision," and `coll` never actually incremented). Mitigated by
reverting the live bot to the pre-optimal-line version (simple reactive heuristic line + backward-only
braking pass — same wake/thermal/brake-bias/ERS v3 logic, just the old line/braking). That revert is what's
currently deployed; its source isn't in this repo (it was a scratch file, deleted after being hand-delivered
once) — regenerate it by stripping the `_build_line`/`OPT_S`/`OPT_N`/`OPT_K` precomputed-line logic back out
of `bots/optimal_line_v3.py` and reverting to `offset = clip(k_here * LINE_GAIN, -5, 5)` with `k_here = max
curvature over the next ~40m`, plus a single backward-only braking pass directly over `ahead[i]["curvature"]`.

**Update Dec 2026 — probably reproduced, see section 5.** With a 5-car same-bot race on generated street/technical
tracks the *old* optimal-line bot spends 40-80 s per car on the grass, collides repeatedly and needs tow-truck
recoveries (the earlier forced-collision tests were the wrong tool; ordinary traffic on tight tracks is enough). Three
causes compound: a zero-floor brake cap, the step-change dodge, and cooked tyres. All three are fixed in the current
`optimal_line_v3.py`. Not confirmed against the actual live incident (no live logs here), but the symptoms
(many track-limit hits, cars sliding on grass at low speed) match.

Next step if resuming this (only if it recurs): build an instrumented version with `print()` diagnostics and run it supervised in
Practice mode, since blind simulation-based reproduction wasn't productive. Not yet started — needs a
go-ahead.

## 4. New idea (discussed, not started): team deathmatch bot game

Same core shape as PITWALL — a tick-based `act(state) -> command` loop per bot, sandboxed execution, a
`setup()`-style stat-allocation budget per bot/team — but combat instead of racing. 6v6, each team is 1
leader + up to 6 players.

Open design questions, not yet resolved:
- **Leader abstraction** — is the leader just another bot whose state includes extra info/command fields, or
  a separate meta-controller tick whose output (orders) gets fed into the player bots' own `state`? This is
  the main fork to settle before writing any engine code.
- **Combat physics** — hit detection, line-of-sight/occlusion, projectile vs. hitscan, damage model. All new;
  nothing to reuse from PITWALL here.
- **Team coordination channel** — some shared blackboard or broadcast mechanism so players can see the
  leader's orders (and maybe each other's intents) each tick.
- Stat-budget allocation (health/speed/damage/ammo etc. under a fixed point budget, like PITWALL's
  downforce/drag/battery split) should carry over fairly directly.

Nothing has been built yet — this section exists so a resumed conversation doesn't have to re-derive the
design questions from scratch.

## 5. Benchmark-driven improvement pass (Dec 2026)

Harness: `tools/bench.py` (see README). Everything below was found by looking at *many tracks, traffic and long
stints*; a single Classic lap hides all of it. The game checkout used was upstream `siddharthahiremath/pitwall`
`main` (the `absolutdiabolique/pitwall-1` fork was behind and has no API v3).

**What was wrong, in order of impact**
1. **Brake cap collapsed to zero.** drive()'s friction-circle clamp was `sqrt(max(0, grip^2 - lat_need^2))`, i.e. *no
   braking at all* once lateral demand reached the grip limit, while the planner's braking pass floors the same term
   at 15%. On tight tracks (street/technical) the car arrived a little hot, coasted instead of braking, slid, and
   ran wide: lap times of 80-130 s vs 71-75 s. Fix: floor scaled by overspeed (`BRAKE_FLOOR_OVER_GAIN`), zero when
   on target so clean tracks are untouched. A flat 15% floor also worked but cost ~0.35 s/lap on Classic.
2. **Step-change dodge cascade.** Dodging a car ahead by jumping the lateral target to +/-5.5 m at 55 m/s overshoots
   the track edge; a slid-out car then becomes the next follower's obstacle, so the whole pack goes onto the grass.
   Dirty air (wake derates downforce) at a 98%-of-grip target is what starts it. Replaced by Gipps-style following:
   `v_safe = -b*tau + sqrt((b*tau)^2 + v_lead^2 + 2*b*gap)` with b=24, tau=0.25 (flat plateau - 12..30 all similar).
   5 same-bot cars: 87 -> 0 collisions. Tried a slew-rate-limited dodge too: no pace gain over not dodging.
3. **Slides.** The sim multiplies grip by `kinetic_grip` (0.8) while sliding; the planner ignored that and kept
   targeting full-grip corner speeds. Now plans with it.
4. **Tyre cliff on tight tracks.** Usage ~1.0 everywhere -> heat ~ usage^2 -> tyres hit the 170 degC cap in ~3 laps
   (optimum 86/94/101 for soft/medium/hard), grip falls to ~55%, wear accelerates (`1 + .025*hot`). Laps went
   71 -> 76 -> 89 -> 167 s. Pit rule only looked at wear (>0.82 on tight tracks), far too late. Fix: derate grip-use as
   the hottest tyre passes optimum+8 degC (full 0.25 derate over the next 40 degC; off in quali), and pit when
   tyre-only grip (load-weighted `wheels[*].grip`) < 0.80. Deliberately NOT `tyre_grip_factor`: it also contains road
   grip and wetness, so a green/damp track could trigger a pit stop every lap.
5. **Rain.** Benchmarked with `BENCH_RAIN=start,duration,peak` (one scripted `Weather` cell; needs race rules, which
   the harness switches on - weather does not advance under practice rules). Driving at 98% of `tyre_grip_factor`
   while the track is still getting wetter each lap leaves no margin: a 4 m/s sideways drift flips the car into
   "sliding" (grip x0.8), which it then cannot recover from, so it goes off, takes a +5 s track-limit penalty, and
   in a pack takes others with it (44 track-limit hits / 5 collisions on the 6-track set, 75 / 22 in a wet-from-the-
   start race). Fix: `grip_use -= WET_DERATE * min(1, local_wetness / WET_SPAN)` (0.20 over 0.40; applies in quali
   too), giving 0-2 hits and 0 collisions and 2-12% less total time (the saved penalties and recoveries pay for the
   slower corners) across four rain profiles. Tried and rejected: capping path curvature by grip (understeers off the
   track; 7-30% worse in total time, with 180-450 track-limit hits), a stronger or weaker slide counter-steer (`0.08*v_lat` -> 0.15 is much worse; 0.03 is a bit
   better alone but not once the wet margin is in; 0 is worse), zero or full brake while sliding (worse), holding the
   slide response a few ticks after the slide ends (a wash). The tyre choice itself (inter/wet crossovers at wetness
   ~0.22/~0.78) was already fine; in the Classic trace the first slide came on the *slick* tyre at wetness 0.14,
   before the switch to inters.
6. **Overtaking is not a measured gap.** `bench.py pass`: the candidate starts last behind five slower (-4%, -2%),
   equal-pace, or `examples/` rivals, 4 laps, 21 tracks. It is rank 1 on all 21 in every variant with zero contact.
   The drafting car behind is faster than the car in front (the front car gets no slipstream, laps ~1 s slower), so the
   pass happens on its own; the Gipps follower only has to avoid contact while it does. This says nothing about
   passing a rival that defends, or one that is genuinely faster on the same line.
7. **The racing line was barely a racing line (user report: "painfully slow in sharp corners", Dec 2026).** The user
   said the bot dropped under 150 km/h in a ~90-degree corner where the best bot stayed above 200, and that the best bot
   maxes downforce, then drag, tyres, weight, minimal battery. Findings, in the order they were found:
   - At the slowest apexes the old bot was already using 0.9-1.0 of the grip it had (lateral accel / `car.grip()`), and a
     hairpin of radius R can only do `sqrt(mu*g*R)` (R=30 m -> ~88 km/h; aero is negligible below ~100 km/h), so the
     driving was not the problem and "200+" belongs to ~100 m radius corners. Not a grip-use or braking problem either:
   - setup splits (downforce 8-10, drag 4-8, battery 0, tyres 0-6, weight 0-4, incl. 10/8/0/0/0): all within 0.7% of the
     searched setup (downforce 6 -> 10 is only +4.7% `k_down`). Tyre compound in stints: soft 14490, medium 14168, hard
     14195 vs 14178 (the 4-lap solo suites always start on medium, so they cannot show compound effects). Thermal derate
     off: +1.1% slower; `GRIP_USE=1.0`: collision for nothing; `BRAKE_USE=0.94`: +1.3% slower. The built-in autodrive
     (`examples/v3_template.py`) corners 20-30 km/h slower than this bot. `FORCE_SETUP` in the bot is an A/B switch.
   - **Root cause: the line.** `_build_line`'s curvature-proportional target + Tikhonov smoothing gave a path whose sum of
     squared curvature was within 0.5% of the plain centreline's (Classic: tightest radius 49.5 m vs centreline 51.5 m)
     and it only used +-5.7 of the 7.5 m half-width. Every corner was driven at roughly its centreline radius.
   - Fix: `_min_curv_offsets()` - box-constrained minimum-curvature solve (Braghin-style linearisation: curvature_i ~
     N_i . (p[i-1] - 2 p[i] + p[i+1]) / ds^2 is linear in the offsets; projected Gauss-Seidel, which is monotone so it
     cannot be worse than the centreline; 0.04 s). A first attempt with a flawed active-set solve came out *worse* than
     the centreline - check any line solver against the centreline's sum k^2 before trusting its lap time.
     In the lap model it gave -5.3% (Classic 7.8%); in the sim 4 laps solo -4.5% best lap, slowest corner speeds
     technical/12 78 -> 91, street/13 67 -> 84, Classic 121 -> 129, power/11 110 -> 120 km/h, Classic best lap
     65.6 s (original) / 66.1 s -> 63.1 s.
   - Costs, and what paid for them: the wider line at `GRIP_USE` 0.98 slid off (20 collisions, 92 s off-track solo; 63 in
     the 5-car race). Edge margin 0.6 -> 2.5 m did not fix it (it only costs time), a lateral-movement penalty in the
     solve (`MINCURV_SMOOTH`) fixes it but costs more lap time than lowering grip-use, and `GRIP_USE` 0.98 -> 0.88 was the
     clean point (0.90: 2 collisions; lap time moves <0.5% from 0.98 to 0.90). Stints then still slid late in a stint
     (worn, hot tyres; street/33 at an S-bend, 15 excursions) with the throttle pinned at 4-5 degrees of slip, before the
     sim flags `sliding`: a pre-emptive throttle fade (`TC_ONSET_DEG` 3, `TC_SPAN_DEG` 2.5, `TC_MIN` 0.2) removed all of
     them. With it, 0.90-0.96 are 0.4-0.8% faster still but bring back 2-16 solo collisions, so 0.88 stays.
   - Final, original -> current: solo 4 laps 1424.9 -> 1258.7 summed mean (0 collisions, 0 s off-track); 5-car race
     0/0 and -9.2% finish time; 8-car mixed 285 -> 20 collisions, 2201 -> 63 s off-track, -16.1%; 20-lap stints
     15883 -> 13465 (-15.2%) with no grass; rain, 4 profiles: 280/411/133/169 track-limit hits -> 1/1/0/0, collisions
     93/148/35/46 -> 0; overtaking test still rank 1 on 21/21.
   - Upstream `main` moved 49 commits (to b2be51f) past the checkout used here; only track-limit wheel geometry changed in
     physics and benchmark numbers were identical on it.
   - Not validated: real qualifying (`GRIP_USE_QUALI` 1.00 -> 0.90 was scaled by hand), and whether the site's current map
     now shows the corner speed the user expects. The NN bot was distilled from the old teacher and was stale until the Dec 20 retrain (section 6).

**Gotchas for the next person**
- The harness has no race director, so `session.laps_total` was `None` until it was patched in: any rule that
  depends on laps remaining (e.g. "no pit stop in the last 2 laps") silently never fired, and pass mode showed a
  phantom "rank 6" on technical/22 that was a pit stop on the final lap. `bench.py` now supplies `laps_total`.
  Dry-suite numbers moved by <0.5% when this was fixed (solo summed mean 1321.4 -> 1315.7, stints 14222 -> 14178).
- Races default to **50 laps** (`PITWALL_LAPS`); 3-4 lap tests miss tyre behaviour entirely - always include a stint.
- The harness is deterministic; identical configs give identical numbers, but outcomes are chaotic - a one-line
  tweak can move a single track's collision count by +/-10. Only trust differences that show up across the whole
  21-track sweep in more than one suite (solo, race, mixed, stint).
- Setting `SIM.phase = "quali"` while `rules == "practice"` (what `BENCH_PHASE=quali` does) is not a combination the
  game really runs: even the old bot takes ~175 s laps on Classic. Quali behaviour is therefore *not* validated.
- NN bot (the legacy network): Classic 67.2 s solo, but on generated tracks a lone car fails (6/21 DNF). Wrapping its output in a
  follower/brake-floor layer did not help; retraining on many tracks did (section 6).

**Not done / next candidates**
- Retrain the NN bot on the *current* teacher (minimum-curvature line, GRIP_USE 0.88, traction control, rain margin) with
  rain in the data: it was distilled from the old teacher and is ~5% slower than the current one and has no rain margin.
- Line quality beyond minimum curvature (late apex into long straights, a time-optimal solve) and a steering controller
  that tracks fast lateral transitions better would let GRIP_USE go back up (0.90-0.96 are 0.4-0.8% faster but slide).
- Real overtaking/defending (side choice with room check, early, smooth, hysteresis) - only worth building against a
  rival that is NOT slower and defends its line; the `pass` benchmark above cannot show a need for it. Related: it also queues behind a *stationary* car on its line (the game tows a stuck car after 10 s below 1 m/s, so
  the wait is bounded, but a bypass for blockers with speed < 5 m/s would be cleaner). Standing grid starts were not
  benchmarked either - the harness launches cars from their boxes 1 s apart.
- Weather: the teacher is now validated in four single-cell rain profiles (item 5). Still open: the remaining
  heavy-rain case (wet from lap 1: 1 tow, ~54 s off-track on the 6-track set), a rain cell that arrives mid-pit-window,
  and the NN bot, which has no rain margin (same off-track/tow counts as the old teacher in rain) - retrain it after
  the teacher is final, with rain in the data. The pit stop rule is deliberately disabled when wetness >= 0.15.
- Strategy is reactive only (pit on wear/grip/wrong-tyre); there is no lookahead using `weather.forecast` to pit
  *before* the rain arrives or to time a stop around traffic. Not measured: the forecast is noisy
  (sigma 0.05 -> 0.30 over 20 min), so it needs its own benchmark before it is trusted.
- Remaining mixed-field contacts (44 in 84 car-races vs 285 originally) are mostly on the grass edge around other
  bots' wrecks - a long tail, not one bug.

## 6. Neural-net retrain (Dec 2026)

Result and commands: README "Neural net" / "Neural-net pipeline". What was learned doing it:

**What worked**
- Lots of tracks, validated by track. 150 train tracks (seeds 100-129, 5 types) + Classic; validation tracks (seeds 200-211) are in no
  dataset; the benchmark seeds (11-45) were only run for the final numbers. Random-sample validation would have said R² 0.99 all along.
- Dropping lidar. The 36 lidar rays are effectively a fingerprint of the track position, which is what lets a net memorise 12 tracks.
  Not ablated on its own (data, features and DAgger all changed at once), but the retrained net has no lidar and generalises.
- Physics helper inputs (corner-speed + braking envelope from curvature, grip and downforce; Gipps safe speed) from the start; then adding
  4 "pedal law on that envelope" helper inputs + a linear input→output skip (and fixing the slide label, below) took held-out R² for
  throttle 0.946→0.979 and brake 0.952→0.967.
- DAgger rounds. Round-0-only (teacher data, no DAgger; 128x64, plain loss) already drives held-out tracks, but on the 60 validation tracks the
  shipped recipe (3 DAgger rounds, asymmetric brake/throttle loss, 192x96) took collisions from 11/45/124 (solo/5-car/mixed) to 8/30/76 (teacher: 9/23/84).
  Those changes were not ablated one by one, and each single number is noisy.
- Letting the net follow cars by itself (3 car slots + closing speed as inputs; teacher labels contain the Gipps rule).

**What did not, or bit me**
- A Gipps clamp (the teacher's follower rule) after the net doubled collisions on held-out tracks (5-car 38→83, mixed 90→162): its hard
  stops get cars rear-ended and it fights the net. `SAFETY_CLAMP = False` in the template; the code stays for reproducibility.
- Double slide-recovery: the teacher adds `0.08*v_lat` to steer while sliding; labels already contained it and my bot added it again
  (steer -0.59 vs -0.22 in a slide). Labels are now collected without that term and the bot adds it once.
- Steering-noise injection for the teacher (DART): sigma 0.05 already wrecks the teacher on a 98 %-of-grip line (off-track 10-30 s/3 laps),
  so use sigma 0.015-0.05, and keep pedal glitches rare.
- Capacity is not the limit: 256x128 vs 128x64 improved val MSE by ~5 %; closed loop is within noise (192x96 shipped).
- Weighting steering 4x halved steering MSE but did not change how often the car slides - the ~2x higher slide rate than the teacher on
  tight tracks (street/technical; it drives at 98 % of grip, a few % of control error crosses the limit) is why it pits more in stints and is ~2 % slower.
- Closed-loop results are chaotic: identical nets with float32 vs float16 weights moved mixed-field collisions 37 → 24 and race off-track
  10 s → 0 s. Compare nets over 60 tracks x several suites, never on one number.
- Some "held-out" tracks are hard for the teacher too (flowing/206: teacher 9 solo collisions and 23 in a 5-car race). Judge the student against the teacher on the same tracks.
- **The game rejects bot scripts over 200 000 characters** (`MAX_CODE` in server.py). A decimal-literal 31 k-parameter net was 362 k characters; base64 float16 is 111 k
  and changes outputs by ~1e-4 (max 4e-3).

**Where things are**: code in `tools/nn/` (`collect.py` rollouts + logging, `plans.py` job lists/track splits, `run.py` CLI, `train.py` torch trainer,
`build_bot.py`, `evalbot.py` closed-loop validation). Datasets and the game checkout used were scratch (not in the repo): round 0 = `run.py teacher`
(~10 min on 12 cores, 2.6 M rows), each DAgger round = `run.py dagger` (~10 min, ~2.7 M rows), training 3-6 min on CPU. Shipped training recipe: r0 + 3 DAgger
rounds (β = 0.1, 0, 0), 192x96, 48 epochs, `--under-brake 2 --over-throttle 1.5`, `--trouble-w 2` (sliding/off-asphalt rows weighted up).

### Retrain on the minimum-curvature teacher (Dec 20 2026, H100)

Why: after the racing-line / `GRIP_USE` 0.88 / traction-control / rain-margin changes (section 5) the shipped net was ~5 % slower than its
teacher (Classic 66.7 s vs 63.1 s) and had no rain margin. Retrained on the current teacher, on a rented 1x H100 box (26 cores), in about 4 h of
wall time including ~16 trained variants. Final numbers: README "Neural net".

**What had to change in the template** (otherwise the student cannot imitate the new teacher):
- features 63 → 95: wetness; the racing line's curvature at the 22 lookahead points and 8 line offsets (relative to the car); the
  pure-pursuit steer on that line as a helper input; the physics speed envelope now runs over the *line's* curvature with `GRIP_USE` 0.88, the
  thermal derate and the wet derate. `setup()` builds the same minimum-curvature line as the teacher (copied solver, numpy).
- pre-emptive traction control (slip-angle throttle fade) is applied by the bot, so throttle labels are divided by `tc_factor(me)`
  when collected (like the slide steer term). The brake cap uses the line's curvature.
- `collect.py`: scripted rain cells per job (`spec["rain"] = [start_s, duration_s, peak]`, rules switched to "race" - same as `BENCH_RAIN`),
  `session.laps_total` injected like `bench.py` does (no race director in the harness, so the teacher would pit on the last lap), dry
  and rain variants of every job kind in `plans.py`.

**What was measured** (60 held-out tracks; teacher: solo 15346, 5-car 59173, mixed 49599 (85 coll), stints 7942, rain-solo 17826 s):

| variant | solo | 5-car | rain solo | notes |
|---|---|---|---|---|
| a0: 192-96, r0 only, 48 ep, asym loss | 15444 (+0.64 %) | 59635 | 17886 | mixed 49935 / 54 coll, stints 7993 |
| a1: + DAgger round 1 (beta 0.1) | 15508 | 59750 | 17879 | |
| a2: + DAgger round 2 | 15563 | 59959 (4 coll) | 17877 | slower again |
| b1: 256-96, r0+d1, 64 ep | 15491 | 59766 | 17868 | mixed 49838 / 78 coll |
| b1-192-e96: 192-96, 96 ep | 15558 | 59920 | 17862 | cleanest (0.3 s / 0.5 s off) but slowest |
| m1: 256-96, loss 1.3 / 1.2, r0+d1 | 15457 | 59662 | 17868 | mixed 49707 / 65 coll, stints 7983 |
| s2: 256-96, symmetric loss, r0+d1+d2 | 15412 | 59425 (0 coll) | 17886 | mixed 49774 / 87 coll, stints 8004 |
| **sd1** (shipped): same recipe, seed 1 | **15357 (+0.07 %)** | 59255 (6 coll) | 17871 | mixed 49566 / 82 coll, stints 7945 |
| sd2 / sd3: same recipe, seeds 2 / 3 | 15381 / 15564 | 59393 / 59924 (4 / 5 coll) | 17874 / 17890 | |

- Pace of the clone is limited by the loss, not the capacity: asymmetric weights (`--under-brake 2 --over-throttle 1.5`, the old recipe)
  taught it to brake early and cost ~0.5 %; a symmetric loss got within 0.1-0.4 % of the teacher.
- DAgger did *not* improve closed-loop pace this time (a0 → a1 → a2: +0.64 → +1.06 → +1.4 % solo), it only traded speed for a little less
  off-track time; with the minimum-curvature line the round-0 student already drives the held-out tracks without collisions. d2 data
  (states visited by a1) hurt more than it helped in the asymmetric variants; the final recipe still uses r0+d1+d2 because that was the best
  symmetric-loss result (s2/sd1), but the difference to r0+d1 was not isolated.
- **Seed variance is as large as any recipe change**: four seeds of the identical recipe gave solo 15357-15564 s (1.3 %) and race
  off-track 3-33 s. Pick among seeds on the validation tracks (what was done), then run the benchmark seeds once.
- Pooled selection score on the val tracks (finish time + 5 s per track-limit hit + 10 s per collision, solo + 5-car + mixed + stints + rain
  solo): teacher 150986, sd1 151204 (+0.14 %), m1 151587, s2 151706.
- Light/short rain is its weak spot (100 s + 240 s, peak 0.6: 28.7 s off-track, 9 track-limit hits over 6 tracks x 20 laps vs 0 for the teacher).
  More weight on rain-transition rows, or a rain-specific margin feature, is the obvious next step.

**Box / harness traps** (all hit once; see also the memory notes for this repo):
- The box has Python 3.10: `ProcessPoolExecutor(max_tasks_per_child=)` needs 3.11. `bench.pmap` / `collect.run_plan` now use `multiprocessing.Pool`.
- 25 rollout processes x 26 BLAS threads = load average 134 and a stalled collection. `OMP_NUM_THREADS=1` fixes it.
- Shell quoting through ssh+tmux: `~` inside quotes is not expanded (`train.py` now expands it), `${S}` in a double-quoted tmux command is expanded
  by the ssh shell (three trainings wrote the same file), and `tmux has-session -t fin` matches a session named `fin2` (a waiter waited on itself).
  Put loops in script files and give sessions names that are not prefixes of each other.
- The box is shared with other jobs of the user (texture training showed up mid-run): CPU work ran under `nice -n 10`.

**Next candidates**: rain transitions (above); slide rate / track discipline in the 5-car suite (a teacher with a little more margin, or more
weight on trouble rows); overtaking (neither bot has it); real quali; confirming the 200+ km/h second-to-last-corner speed on the site's own map.

## 7. The time-optimal bot (Dec 25 2026)

`bots/time_optimal_v3.py`. Goal: be faster than https://github.com/loganoe/pitwall-bot, which beat `optimal_line_v3.py` by about 7 % over
a 4-lap sprint. Results are in the README. No code was taken from that repo (it is MIT, so reuse would need its notice); what its laps did show was
which ideas pay: low drag / low downforce on fast tracks, using the kerbs, pricing battery energy, and one flat-out qualifying lap on softs.

**Where the time was** (old bot against the new one, largest first)
1. **The line.** Minimum curvature is not minimum time. The new line minimises lap time directly: forward/backward friction-circle lap model,
   exact gradient by the adjoint method, FFT-smoothed Adam over the lateral offsets, out to 8.2 m (the white line is at 7.5, all four wheels are off at
   about 8.5; the kerb costs 8 % grip). Rolling resistance and the speed lost by turning (`k^2 v^3 / 240`) belong in the model.
2. **Grip actually used.** The old bot planned at 0.88 of the grip because its steering could not hold more. Controls act one tick late, so
   `predict()` runs the game's own integrator one tick ahead and the steering law is near dead-beat; tracking error is a few cm at 0.985 of the grip.
3. **Setup per track.** Downforce 0 on power tracks and the faster flowing ones, 8-10 on technical, street and Classic. The choice needs a half-converged line:
   from a line made for the wrong car it picks the wrong car (cost 0.5 s a lap on flowing/34 before `init()` ran two stages).
4. **Battery.** Seconds per joule along the lap, one price for the whole lap. Extra power only helps above about 73 m/s (traction limited below).
5. **Tyres.** Lap time falls off a cliff at 0.75 wear. The first version stopped at a fixed 0.72; `plan_stints()` (below) replaced that in the dry. A stop costs about 28.5 s. Driving more
   gently to save a stop, or a tyre-friendly setup, was slower in total on every set of tracks tried.

**Traffic bugs worth remembering** (each found by tracing incidents, none visible in solo laps)
- *Lights out*: rivals below racing speed were predicted at constant speed, so the whole grid looked parked and the car swerved between lanes. Cost 65-110 m in 6 s.
  Now predicted from their measured acceleration, and lane changes are sized for the speed the car is about to reach.
- *Knocks*: a light touch leaves spin (`omega_ext`, decays at 2.5/s) that steering cannot cancel (yaw is capped at 1.15 g/v), and the tyres then pull the car wherever the nose
  points. The friction circle serves braking first, so braking hard makes the car go straight on instead: `slide_out()` decides. Contacts in a mixed field 80 -> 40.
- *Facing the wall*: turning the short way round pinned the car against it for good. It now turns by way of the road and reverses when stuck.
- *Line changes under the car*: swapping in a re-optimised line mid-corner threw the car wide (mostly in the rain). `install()` blends it in ahead.
- Cars that are off the road, sliding or crawling are predicted from their real velocity; they tend to come straight back across the track.
- 5 % of grip is held back in corners while a car is alongside (track limits 40 -> 26 in the mixed field).

**Measuring traffic is noisy.** The same bot in the same 8-car, 8-track test gave 7 and 20 contacts, because the optimiser is limited by wall-clock time and races are
chaotic. Several single-run "improvements" vanished on repetition; compare at least two or three runs, and prefer changes that move contacts and track limits together.

**Second pass, evening of Dec 25: keeping its own pace in a pack.** The gap was found by logging every tick of a race and comparing each 10 m of track with the same
bot's solo lap. None of the suspects from the first pass (grip margin, wake margin, following cap) was the main cause.
- *Leaving the line for nothing* (about 67 s per car in a 20-lap race): any car within 160 m made the bot compare lanes, and a 2.4 s rollout rewards cutting inside because
  the bill comes after the horizon. `GATE` / `OFF`: no lane may score better than the free line does with nobody there, so it only moves when a car on the line really costs time.
  `OFF` 1 instead of 3 cut contacts in one test and raised them in the next: no real difference.
- *Pitting at a fixed wear* left the last stint over the cliff. `plan_stints()` plans all remaining stops together. Lap time follows the **most worn wheel**, not the mean:
  T = T0 * exp(0.70 gx (0.8 L(max) + 0.2 L(mean))), L = -ln(grip lost to wear), within 0.7 %.
- *A line made for fresh tyres* is up to 0.8 s a lap off late in a stint. `MIDLIFE`: the race line is made for 94 % of fresh grip (0.95 and 0.91 were equal, 1.0 and 0.87 slower),
  closer to full grip in races under 14 laps.
- *The way back after a touch* followed the road's bend, which asked for half the speed it had, and braking then took the steering away. `Arc` is the least-bending path back
  to the line inside the road. With penalties: 3.0 s lost per knock, was 3.6.
- *Out of the pits* the same path is used, and it is stored as an offset from the line. When `install()` swapped in a new line, the whole path moved with it, over the track limit:
  +5 s in 6 of 138 pit exits, always near 400 m. `install()` now drops the path so it is planned afresh. Watch for this with anything stored relative to the line.
- *Rivals keep their lane too* (`HOLDS`), and a car more than 0.4 m ahead alongside will take its line (`YIELD`). Two of our own cars could block each other at a wall for
  minutes; a random back-off time frees them (0 of 250 random pairs stuck, was 2).

**Third pass, Dec 26-27: a full 22-car field, and the car choice** (game version `50a1b3f`). The aim was 2.5 % on almost every track. Result: 2.35 % on average over 50 laps in a
full field, faster in 18 of 18 races, 2.5 % or more in 6 of them (README). Twisty tracks gain about 3 %, fast ones 1.4-2.3 %.
- *Where the ceiling is*. Alone the bot is 0.5-1.6 % from the best lap the physics allow, so no amount of work gives 2.5 % there. In a full field the version before was 4-11 % slower
  than alone, so that is where the time was. On power tracks only about 2.5 % is left between a full field and an empty road.
- *Rivals from memory*: `rivals()` predicts each car from the path and speed of its own earlier laps (8 m cells) instead of from our line. `explore()` drives a few dozen paths at once
  in numpy among them, 3.6 s ahead.
- *Braking behind a slower car* only counts on the grip that the bend leaves over (`MINB`, `HOLDB`, `CAPS`). Before, it braked hard in the bend behind someone and slid wide.
- *Short lane changes* are allowed away from the start; *smooth ways* round a car and back to the line (`ways()`, `round_cars()`) come on top of the lanes: +0.8 % +- 0.45.
- *A new plan needs 0.3 m more room than the current one* (`MORE`): +1.15 % +- 0.31, better on 6 of 6, fewer knocks. 0.6 m was no better.
- *Car choice*: with the tyres worn to 0.92 of their grip in mind the best car often has more downforce than on fresh ones. Measured lone 50-lap races: technical/33 5 % faster with 10/5 than 6/10
  (downforce/drag), Classic 1.2 %, three of four flowing and power tracks 1-1.8 % faster with 0/10. Tyre level 2-8 at the best downforce and drag is mostly flat (within 0.4 %, once 0.8 %).
- *Car choice on a slow computer*: a half-finished line makes downforce look better than it is, and a loaded machine picked 10/5 on mixed/75, 1-2 % too slow. Now the car is picked with
  every other node (twice as fast), and the step size of the optimiser shrinks with the time used, not with the iteration count. Regret against measured races on 13 tracks: 0.04 % (was
  0.34 %), and 0.09 % on a computer three times slower (was about 0.5 %).
- *3 s limit*: once a bot has said which API it uses, `server.py` restarts it after 3 s of silence, and `init()` runs inside that. Everything in `init()` now shares one time budget
  (2.3 s, also on the slow cores). Test with `taskpolicy -b` on a Mac.
- *Full battery*: the speed plan counts on generator drag, and stopped counting on it at once at 95 % charge. In the rain (little to spend it on) that happened in mid-braking: 3 m/s too fast, off
  the road. It now fades out from 75 %. Rain 0.7 % faster than before.

*Tried in the third pass, no gain*: waiting for several looks to agree before changing lane (halves the lane changes, not faster), a longer horizon with leaving the line only to win a place
(2 % slower), a dearer change of lane, smaller grip margins in traffic, breaking away from a car we lean on, slipstreaming with the team mate.

**Fourth pass, Dec 28-29: overtaking.** Method: one-against-one duels (30 s, starting behind an equal or slower car, 500-1000 per build, error 5-8 m), then full 22-car races. Result: 0.49 % +- 0.24 and
0.96 % +- 0.30 on two sets of 12 unused tracks (README).
- *A touch was far too cheap.* `CRASH` was 70 m, but the same 81 starts with and without a touch differ by 330 m of road plus 3.7 s of penalty, about 570 m in all. The bot knowingly drove into cars: 48 of 55 touches
  were predicted as certain. Now 100 m, times 4 when it would come within 0.6 s. Pricing every touch at 300 m was no better, because most far-off "touches" never happen.
- *Following was too timid.* It counted on 4-11 m/s2 of braking even where the bend leaves grip for far more. `CB` / `CBM` use 85 % of the grip that is left, up to 40 m/s2.
- *But braking late needs time to react.* With `CB` alone the bot was no faster in full races (+0.10 % +- 0.40, then -0.05 % +- 0.25) and ran into the back of cars more often (1.06 per car against 0.73, then 0.82 against
  0.53). `REACT` = 0.5 s before that braking counts brought this back to the old level (0.55 against 0.55 over 24 tracks). **Duels did not show it**: there this build looked 7 m worse than the one without it.
- *Paths beside the line had kinks*, because the track is given to the centimetre and its bend is a second difference. They looked slower than they are. The bend is now smoothed, and paths are worked out every 4 m.
- Knocks per car, old -> new over 24 tracks: we moved over on a car beside us 1.00 -> 0.74, a car beside us moved over 0.71 -> 0.87, into the back of a car 0.55 -> 0.55.

*Tried in the fourth pass, no gain*: hanging back before a bend for a better exit (182 decisions raced both ways: 26 m worse, and worse in 72 %), a longer horizon, DRS and slipstream in the rollouts, easing off beside a car, letting a
faster car through, spending battery to pass (-10 m +- 6, and +1 m +- 6).

**Fifth pass, Dec 29: overtaking again.** Full 22-car races only, 5 laps, 40 per round, because the duels had misled. Result on unused tracks: 1.07 % +- 0.34 in the same races as the version before (seeds 740-751, better on 9 of 12) and
2.00 % +- 0.27 among other people's bots (752-759, 8 of 8). Knocks 1.64 -> 1.23 and 2.64 -> 1.28 per car. What did it, in the order it was added (each measured on used tracks, against the step before):
- *Racing lines for one side of the road* (`side_steps()`, `SIDES`), and the exact bend of every path instead of a second difference: +1.09 % +- 0.45. A lane at a fixed distance from the line is a poor line of its own.
- *The inside on the way to the first corner* (`START`): +0.69 % +- 0.45. Worth more to us than twice as much (`START` = 60 or 150) or the same for every bend: those gained places but no time.
- *Better prediction of cars moving sideways* (`SWT` .. `SWC`, fitted to 22-car races: offset, sideways speed and sideways acceleration decay over about 3 s): about +0.6 %, knocks 1.8 -> 1.15 per car.
- *A bug: paths started at the nearest 4 m node, not at the car.* Every new path jumped sideways by up to 1.7 m, more than 0.2 m about once in 5 s per car, and a way round a car began at the wrong angle. Everything is now worked out from
  the car's exact place (`between()`). Jumps over 0.2 m went from 308 to 11 in the same two races. +0.36 % +- 0.36.
- *The path we are already on is charged for leaving the road too* (`EDGE_W` ..). It was exempt from the check the others get. Fewer track-limit hits, no change in time.
- *Stay on the line while the car ahead is still far* (`FAR`): off the line in a bend with a car 15-40 m ahead cost 0.2 s more per 4 s and led to hardly more passes. +0.2 to +0.5 %.

*Tried in the fifth pass, no gain*: smaller margins to other cars (twice), better prediction on its own, wider side lines, two sets of lanes.

*Why loganoe's bot gains 10 places on lap 1 from the back*: it is 5 m inside on the way to the first bend, brakes 0.7-1 s later and is 35 km/h faster 100 m into it. It pays with three times the track-limit hits, so the net gain is about 4 s
from the back of the grid and nothing from the front. This is the largest piece still open in short races.

**Rain stops, Dec 29.** Started from full wets being fitted where intermediates are right (street/93, 10 laps, `BENCH_RAIN=120,400,0.9`: 740 s against 700 s), seen only on a busy computer.
- *Load was the trigger, not the cause.* `tyre_plan()` had the two within 0.1-0.3 s a lap of each other for the whole wet phase; on the road wets were 4-8 s a lap slower. A car that reached the pit entry a second late went
  round again, and the tie tipped over. It also happened in 1 of 9 runs with only each other for company, and not at all on the slow cores, seven times slower (0 of 4).
- *Why it was a tie*: the lap time it started from was `LINE["T"]`, of the line as re-made for worn tyres in the wet (57 -> 76 s), so the wet counted twice. And tyre temperature was missing: full wets are best at 65 degC, intermediates at
  75, and the worst wheel runs at 85-110, so on twisty tracks wets wear as fast as intermediates and lose more grip.
- *Correcting only that made it slower*: the old rule also charged a whole stop for changing now even when one was due a lap later, and the inflated lap time had been hiding it. `plan_rain()` now does what `plan_stints()` does in the dry:
  every stop lap and compound, by total time to the flag, with the forecast wetness of each lap. About 2 ms four times a lap (15 ms on the slow cores with 60 laps to go).
- *What it is based on* (measured with cars forced onto one compound): temperature of the worst wheel = 30 + heat * (1 + 0.4 wear) * (1 - 0.25 wetness), the same on every compound, `heat` 52-74 by track; wear goes up 45 % of the grip lost to
  water; lap time follows grip^-gx on twisty tracks, but on fast ones the first 8-9 % of lost grip cost nothing (`learn_pace()` learns that from our own laps). With the temperature slope at 0.25 it fitted fresh mediums on a wet track.
- Result, old -> new: next to 8 other races 4 of 6 runs of street/93 had a car on wets -> 0 of 8; slow cores 0 of 4 -> 0 of 5; free computer 0 of 4 -> 0 of 5. Rain with both versions in the same 12-car races, 8 unused tracks x 2 patterns:
  1.88 % +- 0.45 faster, 14 of 16 races, worst -0.1 %. Alone over 20 laps with the track drying, 6 unused tracks x 2: 1.1 %, worst -0.1 %. Dry races are the same to the last digit (4 tracks, with a clock that ticks per call instead of real time;
  that trick makes any two builds exactly comparable).

**Sixth pass, Dec 30: a race day as the site runs it.** The site showed car 1 crashing at every start and car 2 not; nothing in `tools/` could show that, because the site differs from the bench in ways that matter:
- *One process for the whole day.* Break -> qualifying (900 s, **only each team's #1 car is driven**) -> grid (60 s + lights + a random 0.2-3 s) -> race. `race.director.Director` moves the cars to the grid by hand with status "track".
  The bot's memory of where it was on its line (`CAR["j"]`) pointed at the place qualifying had ended; `locate()` only walks locally, the heading error came out above 1.2 rad and the "turned round" recovery put on full lock at the lights.
  Fix (`GRID_FIX`): any jump in position the car's speed cannot explain throws that memory away, a line position more than 40 m off is searched again along the whole lap, and (`FRESH_RACE`) the race starts with car 1 knowing no more than car 2.
- *Held on the grid with the throttle open counted as stuck*: 12 ticks, then 24 ticks of reverse, repeating. With the bench's fixed 30 s wait the phase happened to be harmless; with 30.6 s the car was in reverse at the lights (2.99 s to the line against 1.47 s).
- *One pit box per team.* The second car waits in the lane ("X waits: Y is in the team's box"). `state["team"]` is shared by the two cars. A rule that keeps the car behind out for a lap (`BOX_SHARE`) never fires: stops come above its
  wear threshold. Left off; a rule that pits one car a lap early is still open (worth about 0.1 %).
- *Damage*: about 16.5 % of lap time per unit, 6 s per unit to repair, no fixed part, so repair at every stop (`REPAIR_MIN` 0.004). Planning stops around damage (`DMG_LAP`) brought nothing.
- *`SIM.adaptive` is off unless the harness turns it on* (live servers turn it on). Without it the wheels never wear in the state the bot reads and it never pits: twelve race days of mine were worthless before I saw that.
- Method: race days through the Director, 22 cars, two cars a team sharing a box and a `team` dict, settings drawn per team, team-level regression with race fixed effects. 18 race days x 30 laps (seeds 2720-2737): `FRESH_RACE`
  +1.71 % +- 0.73, `GRID_FIX` +1.97 % +- 0.70 of race time; old behaviour car 1: 10 bad starts in 24, +116 s on lap 1; fixed: 1 in 132. Tyre level 7 for 4: -0.16 +- 0.35. Soak: five days of 900 s + 50 laps (2780-2784), no errors, 4 wins.
- Where fixed cars still lose in a 22-car race: lap 1 (+1.7 s against the field's median, loganoe's cars -1.2 s: traced again, same cause as in the fifth pass: they brake 0.5-1 s later into the first bend), and laps 2-4 (+2.2 s a lap above
  their own clean pace). A grid place is worth about 0.3 s of a 30-lap race and 0.1 finishing places against slower bots.
- Overtaking settings once more (18 fifty-lap races, seeds 2484-2501): all eleven within +- 0.14 %. Nothing to adopt.
- Tyre level 4 against 6, 7, 8 alone over 50 laps on ten unused tracks (seeds 2900-2909): -0.05, +0.08, +0.05 % on average, from -0.6 to +0.4 by track (a stop saved on three of ten, weight lost on all). Not changed.
- Seeds looked at in this pass: 301-310, 2000-2119, 2200-2279, 2300-2425, 2430-2437, 2450-2465, 2466-2501, 2600-2602, 2700-2737, 2760-2762, 2780-2784, 2800-2807, 2900-2909.

**Seventh pass, Dec 30 evening: the qualifying lap.** On the site the fastest lap was about 1 s off the best bot's. What decides a flying lap is settled before it starts:
- *Tyre temperature* (`race/dynamics.py`): best at soft 86, medium 94, hard 101 degC; nothing lost within +-8 degC, then `((|d|-8)/88)^2` on the cold side, `/67` on the hot side. New tyres are 72 degC. Heat per wheel is
  `(.34 + 2.15 usage^2 + 3 sliding) x 4 x load share`, cooling `(.013 + .00013 v)(T - road)`, road = air + 12, air uniform 16-31 degC per race from a secret seed. `me["wheels"][k]["temp"]` gives the bot each wheel.
  On the copy of the site's Saint-Avel at 26.7 degC air: out lap at 75 % of the grip -> 87/98/89/100 degC at the line, 98/116/100/117 at the end, lap 48.85; at 40 % and gentle on the throttle -> 76/84/78/87, lap 47.74.
- *It depends on the day and the track*: on cool days and fast tracks a flat-out lap leaves the tyres at 65-75 degC whatever the out lap, and a gentle one loses 0.1 s. So the bot measures the hottest wheel's mean over a flat-out lap `F`
  (the session's first lap is one: v2 cars start boxed on mediums and cannot change in the box) and aims the hottest wheel on the out lap at `best + clamp(-12, 4, 2 (best - F) - 4)`: `F` 4 degC over the best -> as cool as possible, 4 under -> as
  warm as possible (it then drives at 90 %). In the 12-track test, wherever the aim mattered, the best fixed aim was the one this rule picks (`F` >= 90: -12; `F` <= 82: 0 or +4; no track fell between).
- *Wear*: grip falls by 0.16 x wear and an out lap alone puts 0.12-0.18 on softs. *Rubber*: each car passing a 40-m cell adds 0.6 % rubber to its lane (lanes split at +-2.5 m), 5 % grip when full; with 11 cars the road gains 3-4 % over a session,
  so the last lap is the fast one. Alone each lap adds next to nothing, so compare equal lap numbers in single-car tests (the conclusions here hold on the first flying lap as well).
- *Pit entry from a lane*: `plan_moves` only steered for the entry when the racing line itself was wide of it; in a lane beside somebody the car stayed there and drove past. Now it looks at where the planned path is at the entry.
- *Harness lesson*: the solo tools build the weather with seed 7 (air always 26.7 degC, the hot side) and my Director harness had a fixed clock (the same air in every session of a slot). `DAYS=1` now moves the clock a day per session.
  A session with one car takes 15 s of computing and is exact to 0.05-0.1 s (the setup choice flips between near ties from run to run), so 12-16 tracks x 5 settings is a three-minute experiment.
- Results: README. Tried and dropped: out-lap pace planned from the time left (+0.02 % +- 0.05, 24 sessions), giving up laps 0.7 s down (-0.03 % +- 0.05 and -0.10 +- 0.12 in two sets: kept, it halves the spoiled laps), a gap to the car ahead
  before the lap (0.0), run-up from 450 m instead of 900 m (+0.03 s), braking at 60 % on the out lap (+0.04 s), a bigger battery for the qualifying car (race-day places 8.0 against 8.8-10.0 with it), less grip or softer braking in the race
  (GRIP_USE 0.95/0.92: +0.4/+0.9 s a lap for -0.3/-2 degC), setups chosen for less grip (site track +0.6 %, technical/2906 -0.8 %, mean 0).
- Open: (1) a car just out of the pits appears in the middle of the road at the lane's end, untouchable for 2 s; `rivals()` skips such cars, so four of 20 contacts in the traffic test were our car at full speed running into one the moment
  it turned solid (60-115 km/h). (2) Our slow out-lap car is hit from behind (11 of 20, loganoe's bot). (3) Cold days on fast tracks: grip from heat stays at 0.96-0.99; only weaving or brake pulses could warm the tyres. (4) The last flying lap
  starts about 80 s before the flag on average. (5) A tow on a power track is worth 0.3 s (one old-version car qualified 0.35 s ahead of its twins that way).
- Seeds looked at in this pass: 3000-3423 in part, 3500-3511, 3600-3607, 3700-3703, 3800-3815, 3900-3915.
- *Late on Dec 30*: open item (1) is fixed (`GHOSTS = 1` in `rivals()`: a car out of the pits counts once `room < dv * left - 6 * left^2 - 2`, i.e. when we cannot be past it before it turns solid). Open item (2), cars from
  further behind (`BACK_S = 2.5`): hits 0.22 -> 0.20, best lap -0.09 % +- 0.07, left off. Open item (3), brake pulses on the straights of the out lap until the hottest wheel is at its aim: tyres arrive 10-20 degC warmer (grip from
  heat 0.961 -> 0.988 on power/3810) and the lap is the same to 0.02 s; dropped. Rivals' fixed setups (downforce 10, drag 3-5) in our bot: 3.5-5.8 % slower on fast tracks, equal on street and technical ones; no change.
  Seeds: 4001-4012, 4100-4115, 4200-4211.

**Eighth pass, Dec 31: following and passing one car.** On the site our passes took 7-8 s (median) against 4.3 s for the best bot, and clean-air laps swung by 4 s behind lapped cars. A two-car test (one of ours catching a copy that uses 80 % or 88 % of the grip, same engine; time lost against the same car alone) plus traces gave three faults:
- *Wake geometry* (`race/dynamics.py wake()`): for each car within 85 m and pointing within 32 degrees of us, `gap` is measured back along THAT CAR'S heading and `side` across it; strength `(1 - gap/80)(1 - side/(2.5 + 0.03 gap)) min(1, v/55)`. In a bend the follower on the same line is beside the wake by `gap^2 k / 2`. The old estimate used track coordinates and saw 0.56-0.67 where the game gave 0.0-0.13. `wake_ahead()` now predicts it per node (`WAKE_GEO`), `explore()` gives each trial path its own wake (`TOW`), and the cap behind a car counts the braking each step allows (`CAP_T`).
- *Bends* (`ARCS`): a car at offset y covers `1 / (1 - kc y)` m of centreline per metre driven; our own trial runs knew that, the prediction of other cars did not. On the inside of a tight bend the car ahead looked 10 % slow, the trial run of our own line flagged a hit for 15 cm inside the 0.8 m buffer, and the bot took a lane with 35 m/s where the corner takes 55.
- *Straights* (`STRAIGHTS`): cars without a learned speed table are predicted at `skill x our line speed`, and `skill` (their pace against ours where our plan is under 65 m/s) is 0.80-0.86 for everyone early on because the first corners are taken in a pack; known cars use the speed they had at that place before, which on the start straight is the standing start. So every car ahead "slowed" on the straights and each lane behind a car looked 45-58 m worse over 3.6 s. `free_nodes()` marks where our plan is neither loaded sideways (under 4 m/s2) nor braking within 40 m; there a car keeps its speed against our plan and draws level with it.
- *Results*: README. What the tests are worth: the two-car numbers have heavy tails (single runs lose 20-35 s), so 48 runs give +-0.6-0.9 s and ranked five equal builds 1.9 to 3.3 s; 144 runs give +-0.2-0.4 s. Whole race days: +-0.26 % per switch from 32 runs of 12 laps, +-0.18 % when each race day is run twice with every team's switches swapped (same seeds, `RTAG`/`FLIP`). **Half of that test said the bend change cost 1.0 +- 0.35 % (2.9 standard errors); the full test says -0.07 +- 0.18.** Do not read a split design before it is complete.
- *Tried and left out*: `TOW_HOLD` (only "stay" options while in a tow on a straight: race days -0.14 +- 0.18 %, duels +0.12 +- 0.12 s better); `TOW_SEEK` (every option's score is capped at the empty-road score, so a tow can never win a lane; lifting that cap and counting the tow past the 3.6 s horizon makes the bot sit behind close rivals: 4.6 s lost per pass against 2.8, 13 never past against 8); `CATCH` (speed limits per node equal to the rival's speed there from where we would catch it: 16 s instead of 136 s past a close car on street/762, but 114 s instead of 6 s past a slow one, since it no longer closes under braking; choosing by the rival's pace did not rescue it); exact path-length sums instead of the local factor in the cap (no better); grip held back only with a car alongside (`CROWD_BEHIND = 0`: nothing); knock recovery `KNOCK_SHARE 0.3` (race days -0.47 +- 0.37 and -0.16 +- 0.46 %).
- *Open*: prediction of unknown cars 3 s ahead is still poor in laps 1-2 (rms 18-20 m, bends over-predicted by 3-8 m with `ARCS`, which is where the extra knocks come from); on straights the bot still sits beside an equal car instead of using its tow; passing a car that is equal on the straights takes a median 25 s.
- Seeds: 5400-5407, 5500-5507, 5700-5707 (stopped), 5800-5815; two-car tracks site/3, power/760, technical/761, flowing/763, street/762, mixed/764.

**Ninth pass, Dec 31: the 24-hour race.** Game `48b58c6` (`race/endurance.py`, `race/relief.py`, `server.py`): `PITWALL_ENDURANCE_MODE`, race to a clock, no qualifying (grid from the last regular qualifying; `setup(ctx)` gets `ctx["endurance"]`), 20x points, only completed laps count.
- *Fuel*: tank 110 kg, 0.34 kg/km, 8 kg/s at a stop on top of the tyre time, dry tank = 30 s penalty and a tow. The mass only enters the drive acceleration, so fuel costs time only where the engine is the limit: measured 1.1 s a lap for 90 kg at 805 kg (`FUEL_T 0.19`). `me["fuel"] = {kg, laps_left, capacity}`; control `fuel_load` (2..110 or "auto"); the server calls fuel stops itself only for a bot that sends no `pit`. `fuel_plan()` asks for the next stint's laps + `FUEL_SPARE 1.2`; `plan_stints()`/`plan_rain()` get `kmax`, the laps the fuel on board allows; `want_pit()` stops when it cannot come round again (`thirsty`). Against the game's own fuelling: 1.4-1.5 % in laps.
- *Race without an end in sight*: stints are planned as if `LONG 60` laps were left. No qualifying set-up for car 1 in this race.
- *Box*: `box_early()`: both cars publish in `state["team"]["plan"]` when they mean to stop; if both would stop next lap within `BOX_WIN 9` s, the higher number comes in now. Left over: 11 waits in 24 hours on the mixed track (rain stops, which are not planned a lap ahead), about 5 s each.
- *Safety net* (`RESCUE`): `drive()` = `pilot()` inside try/except. One failed tick repeats `CAR["last"]`. After that `rescue()`: pure pursuit of the racing line pulled in to 60 % of its offset, look-ahead `max(8, 0.6 v)`, speed from `0.55 x` the plan's speed squared with 36 m/s2 per node of braking over 170 nodes, scaled by the tyre grip factor, throttle <= 0.8, brake <= 0.45, stops at wear 0.6, damage 0.4, 2 laps of fuel or the wrong tyre for the water. The first version followed the line itself and braked fully: 52-56 track-limit events in 20 laps and tyres gone in 265 s. `FAULT=n` (test switch) throws every n ticks, `FAULT=-n` from tick n on.
- *Restarts* (`MEMO`): the tyre record is `[wear, laps, s, medium-laps, wear when first seen, worst wear when first seen]`, so a process that starts in mid-stint learns from the wear it sees grow, not from what was there; `wearlap`, `wearmax`, `wearwet`, `heat` go to `state["mem"]["wear"]` every 100 ticks with the race id. A new upload takes a car over at its next stop (the stop then lasts at least 12 s) and keeps `state["mem"]` (64 KB of JSON per car).
- *Water ahead* (`WET_AHEAD`): grip of every node of the live speed plan x `grip_at(tyre, water in that cell and lane) / grip_at(tyre, me["wetness"])`, clipped 0.75-1.3. With 22 cars in rain the water under the car is 2-17 % below the nominal wetness and the water 60-200 m ahead differs from it by 1.6 % (sd) in the damp up to 15 % in heavy rain: a small effect.
- *Measured and left alone*: tyre level 0/4/7/10 over 2 h: within 0.3 %. Grip use in corners: 0.95-0.97 of the true limit dry, damp and wet (0.88 mid-corner on new tyres). Wet stints: the worst wheel is at 0.74-0.77 when the car reaches the box; intermediates wear 0.25 a lap on technical/77 (3-lap stints), 0.19 on mixed/9001 (4). The right wheels wear 1.2-1.4 x the left ones, front and rear alike, so brake balance (which only moves heat and wear between the axles, +-15 % while braking) has nothing to even out. A two-tyre stop saves 0.7 s of 28. Driving at 90 % instead of 97 % of the grip would give a 4th lap but cost 5 % of lap time (lap time goes with grip to the power -0.61 to -0.67 here). At wetness 0.4 hards (8-lap stints, 64.7 s) and intermediates (3 laps, 58.2 s) take the same time per lap once the stops are counted, which is where the plan changes over.
- *Model check* (`k/wetcal.py`): real lap / model lap on slicks 1.00-1.03 from dry to wetness 0.4. One flaw left in: the temperature of a compound that is not on the car is taken from the heat measured on the one that is, and intermediates run 20 degC cooler than hards do in the damp (92 against 110); while on slicks the model has the intermediates 3-5 s a lap too slow and changes a lap or so late on a rising track.
- Rehearsal tools (scratch only): `k/en.py` (game's director, teams of two, env `HOURS`, `TYPE`, `SEED`, `RAIN`, `CELLS`, `RESTART`, `FUEL0`, `STOP_S`), `k/ens.py`, `k/enrun.py`, `k/endbg.py`, `k/util.py`, `k/wetmap.py`, `k/wetcal.py`.

**Tenth pass, Dec 31 evening: four wheels over the line, wet kerbs.** Site race `2027-01-10-0930` (street track, 22 cars): our cars P16/P19, `tl` 4 and 5, four or more of them at s 506-545 m, the exit of a 190 m sweeper before a hairpin. On every such lap a car was 110-190 m ahead, already in the hairpin.
- *Reproduction*: the site's track (public `/api/track`) as `site/4`, 12 copies of the bot through the game's director with a rolling 20 Hz trace per car dumped at every offence (`k/en.py` with `TLT=1`, summaries `k/tlsum.py`, `k/tlwhy.py`): 39 offences in 514 laps, nearly all at 480-530 m. Alone: none, also with uniform rubber, rubber on the line and marbles beside it, 5 m/s of wind. In 12 of 13 traced cases the speed limit for cars (`v_cap`) was under the car's speed for about 1 s before, lateral use down to 0.80 of the grip, no wake, no slide.
- *Cause 1* (`plan_moves`): the "right behind it now" limit `ve - 0.12 fb + sqrt((0.12 fb)^2 + 2 fb gap)` takes `fb` from the braking the *present* bend leaves (4-5 m/s2 in a fast one), so a car in the next slow corner caps us 10-20 m/s under our own plan; braking for a cap may take 0.6 of the grip from steering (`CAPS`).
- *Fix* (`OWN_PLAN`): our own speed plan (`CAR["usp"]`) is integrated over the 24 look-ahead steps; a car is skipped by every cap branch while it is more than `max(OWN_G 25 m, OWN_T 0.6 s x v)` ahead, does at least `OWN_V 0.9` of our planned speed at its place, and our plan stays `CAR_LEN + GAP + OWN_M 6 + 0.05 v` behind its predicted places throughout. Without the pace and time conditions a slower car was knocked in one more battery case.
- *Cause 2* (rain): `Planner.surface()` already takes `0.12 x pl.wetness` off the kerb factor once `refine()` has planned in the wet, and the live plan scaled `LINE["surf"]` for the wet again: 0.53-0.62 instead of 0.81. In the "shifting" branch (a move under way: back to the line after a stop) the factor was right, so the plan fell 62 -> 52 m/s the moment the move ended in mid-bend: 15 of 16 offences in a heavy-rain run, all on the lap out of the pits. *Fix* (`SURF_W`): `LINE["surfw"]` keeps the wetness the factor was made for and the live plan converts it. `KERB_WET`: on a wet kerb `tyre_grip_factor` holds the kerb's own wet loss (13 %), which `dry_wet` passed on to the whole road ahead.
- *Numbers*: see the README table. Dry, `SURF_W` leaves lap times identical to the last digit (fixed clock). Battery of one car catching one other (48 runs): e4 1.92 s lost per pass, +slipstream 1.72, +`OWN_PLAN` 1.54; the two knocks left (technical/761 and street/762, gap 150) are in every version.
- *Tried and dropped this pass*: shedding speed early for far cars (`CAP_FAR`, offences 13 -> 23); patching only the step loop of the cap (no effect: the "right behind" branch still fired); giving up less steering near the outside edge (`EDGE_ROOM`: 13 -> 13, the steering is cut in mid-road, a second before the edge); a kerb-grip correction of the road map (`ROAD_MU`: slower in three of four battery parts); setup-grip variants; kerb wetness by cell instead of the weather's mean (no difference alone); a smaller edge allowance (`EDGE` 8.0 / 7.8: 0.17 / 0.22 % slower alone, and no offences alone to save).
- *Rain tyres, measured and left alone*: in site race `2027-01-10-0930` the winner ran intermediates four laps a stint at our lap times (hottest wheel 93-97 degC against our 100-101, wear 0.17-0.19 a lap against 0.22-0.24; a fourth lap is worth about 3 % of a wet lap). Where our heat comes from, one car alone on the copied track at wetness 0.55-0.75 (`k/heat.py`, the game's `update_wheels` wrapped): 80 % of the time is spent in bends, at usage squared 0.86-0.93; driving out of bends is 48 % of the heat, braking in bends 25 %, holding speed 12 %; no sliding; hottest wheel 101.6. Three ways of using less (`k/heatsum.py`): (a) lower corner and braking use in the speed plan only, 0.95 / 0.9 / 0.85: wear -3 / -12 / -19 %, laps +1 / +2 / +4 %, because the pedals fill the friction circle to 0.99 whatever the plan says; (b) plan and pedals together, 0.96 / 0.93 / 0.90: wear -10 / -13 / -20 %, hottest wheel 96.8 / 95.9 / 93.5, laps +1.6 / +1.8 / +3.3 %; (c) pedals and braking only, 0.90 / 0.85: wear on the first lap of a stint -15 / -20 %, laps +3.0 / +4.5 %. Whole runs of 22 laps with stops: 1741 s unchanged against 1722-1769 for the seven variants, no trend. The cooler tyre gives back 2-4 % of grip on the hottest wheel only, not enough to pay for the 7-10 % given up. Eight cars for 48 minutes agreed for (a): all in equal on the street track, 1-4 % slower in heavy rain on the technical one. A fixed brake balance of 0.35 or 0.65 only moves the worst wheel from front right to rear right. How the winner does it is not known.
- *`OWN_PLAN` in mixed fields (read after the commit of the bot)*: paired race days, `k/gp2.py` with `FACTORS=gpf_V1.py` (6 teams of ours, half with `OWN_PLAN` 0 and half 1, swapped in the second run; c80 x2, c88 x2, logan; 22 cars, 50 laps; power, technical, street, flowing, mixed; 8 race days complete in both runs, 48 team comparisons, `k/gppair.py V1a V1b`): with `OWN_PLAN = 1` race time +0.25 +- 0.10 %, place 1.46 +- 0.44 worse, knocks 4.5 against 3.5 per car, track-limit offences 86 against 66 in 4,780 laps each (1.80 against 1.38 per 100); slower on 6 of the 8 race days, and the size follows the extra knocks. No errors or warnings at either level. The same field on the copied site track (`k/gp3.py`, `FACTORS=gpf_S.py TYPES=site LAPS=20`, four race days run twice with different grids, 24 comparisons): time -0.15 +- 0.31 %, offences 40 against 55 (4.2 against 5.7 per 100 laps), knocks 2.6 against 2.0. So the change pays among cars of our own pace on that track (own field: 1 offence against 14, 0.3 % faster) and costs among slower cars on the generated tracks, where the offence it cures is rare to begin with (1.4 per 100 laps against 6.5 on the site track and 9 in the site race). Kept on, because the site race looked like the first case; `OWN_PLAN = 0` is the old behaviour. Not done: finding which contacts are new (the race-day result files count knocks per car but do not say where), and a gate on the pace of the car ahead (the `corner` record that `tow_hold()` keeps) so that lapped cars get the old careful limit. The site results do not carry track-limit counts; the live feed does (`tl`), and in race 0930 the top seven had 1-3 each, ours 4 and 5.
- *Trap*: a new constant named `ROOM` silently replaced the existing `ROOM = 7.75` (room for sideways moves). Check a patched file for names defined twice before running it.
- *Left open*: (1) about 1 offence per 100 laps remains: first-lap crowds, and dirty air met in mid-bend (the own plan drops, the over-speed rule cuts the steering). (2) Closing laps of a fixed-length race on a drying track: the stint plan is indifferent to within a few seconds between one more stop and none, and on the site one car made two stops more than the leaders in the last 9 laps (inters, mediums, mediums against one set of hards for 10 laps at wetness 0.41 -> 0.27): about 25 s. The model's lap times are right to 1-2 s; the leaders simply stay out. (3) In that race our cars ran within 60 m of a car ahead on 60-80 % of their laps and lost 0.4-0.6 s in each big braking zone against the leaders' clear laps; in qualifying the first car was third of 30 (0.85 s off pole, 0.3 s off second).

**Eleventh pass, Jan 1 2027: right of way.** The user asked for defensive driving. Site feed of race `2027-01-10-0930` (Pine Hollow), our car 1 between 12 and 33 s: ten cars that were 4-12 m behind are ahead 1.5-3 s later, our car on part throttle and 4-5 m/s slower than the cars round it.
- *Test*: `k/def2.py` (scratch): one of ours on the racing line, one rival started GAP m behind at the same speed, two laps, against the same car alone; site tracks `site/2..5` and five generated ones; either the rival on new mediums against our hards at 10 % wear (24 starts) or equal tyres (26 starts). Read with `k/dcases.py`; `k/cmpalone.py` puts the run with the rival next to the run alone at the same places, which is what found every cause below. Rival: the copy of loganoe's bot (it passes most, and its car is the worst to be behind: see the last point).
- *Cause* (`explore()`): every other car is pictured on its own line plus a fading offset, whatever we do, and we are the ones who must avoid. A follower that is faster into the braking zone is pictured inside or through our car 1-2 s ahead. `stay` then costs 100-400 (`CRASH`, `NEAR`) like every other path; the chooser takes a side line or a lane, the live plan drops 10-17 m/s for the new path (a half-road line is 5 s a lap slower than the racing line, far more in a fast kink: 64-70 m/s where the line allows 95-98), and the follower is through. Vilanova turn 1: apex at 40 m/s instead of 53, 1.0 s lost; first kink of Pine Hollow: 1.06 s; Invercairn turn 1: 0.3 s.
- *Fix* (`OURS`, `OURS_Y`): on the path we are on (`shy == 0`, not a "give" option), a car with `g0 < OURS - CAR_LEN` is dropped from `lap` until its predicted place is `dx > OURS - CAR_LEN` with `dy >= OURS_Y`: it may draw level beside us, it may not run through us. `CAR["side"]` (5 % grip held back for a car alongside) likewise needs the nose `OURS` past our tail. `OURS = 2.0`.
- *Two cars, s lost over two laps / starts in which we were passed* (rival loganoe): worn tyres, 24 starts: before 1.01 / 17, `OURS` 1.0 0.74 / 17, 2.0 0.55 / 16, 3.0 0.43 / 14, 4.1 0.45 / 14. Equal tyres, 26 starts: before 1.87 / 18, 1.0 0.92 / 11, 2.0 0.89 / 11, 4.1 0.85 / 10. No contact the game counts (dv > 3 m/s) in any of them. Rivals c80, c88, gh8 (8 starts each, `OURS` 2.0): passed 0, 0, 1 times. Overtaking battery (`k/pb2.sh`, 96 runs behind slower cars): 2.45 s lost against 2.48, knocks the same, passed back 0.20 times a run against 0.24.
- *Full fields* (paired race days `k/gp3.py` with `FLIP`, 6 teams of ours with the setting on or off among c80 x2, c88 x2, loganoe; 12 laps; 8 days run twice, 48 teams; + is better with the rule): `OURS` 2.0: time +0.06 +- 0.30 %, place +0.65 +- 0.66, knocks -0.17 +- 0.32, penalty +0.26 +- 0.23 s, lap 1 -0.11 +- 0.31 s. `OURS` 4.1 alone: time +0.09 +- 0.23 %, place +0.08 +- 0.47, **knocks -0.51 +- 0.25**; as one of three factors: time +0.02 +- 0.22 %, knocks -0.14 +- 0.27. `OURS` 1.0 (4 days): time +0.59 +- 0.37 %, place +0.69 +- 0.76, knocks -0.08 +- 0.48. So: real car against car, not measurable over a race, and 4.1 costs contact. The trace of the one bad 4.1 duel: rival's nose 2.6 m past our tail on the inside of the Pine Hollow kink, we sweep across at 7 m/s sideways, a touch under 3 m/s spins us, both cars off the road, 8.8 s.
- *Tried and dropped*: (1) `DEFEND`, moving to the inside lane before the braking point when a car closes from behind: held 1 start of 24, 1.6 s lost (6 of 24 and 1.1 s with a 12 m trigger): the inside is too slow. It seldom engaged in full fields (4 paired days: +0.44 +- 0.29 % time). (2) `TAIL` / `REAR`, not counting a follower as "beside" for the caps: off the road at turn 1, or no effect. (3) `LET`, giving way at once to a faster car that has its nose alongside (follow it through instead of going round the outside): 0.77 -> 0.62 s in 16 duels, but 1.5 and 2.4 s lost in two of six passes of a slower car (the car just passed gets a tow, is "faster and alongside", and is let by again), and race days -0.12 +- 0.22 % time, -0.46 +- 0.48 places. (4) `WIDE`, two more side lines `(-7.6, 4.0)`, `(-4.0, 7.6)` that leave one car's width at an edge: lap 57.6 s against 56.1 for the racing line and 61.0-61.3 for the half-road lines on Pine Hollow (`k/bandv.py`), but 26 duels level (0.83 against 0.90 s, 13 against 15 starts held) and the chooser moved onto one 40 m before the kink to block the follower: plan 63 instead of 80 m/s. (5) `CROWD_OUT`, the 5 % grip margin only for a car on the outside of the bend: no change in 50 duels. In that kink the margin takes the plan from 83 to about 78 m/s (near the limit of the wings 5 % of the grip is 6 % of the speed, against 2.5 % in a slow corner); the rest of the drop to 63-69 seen in the traces is the change of line. (6) The inside-line bonus of the first lap (`START` 30 against 0): stays, +0.16 +- 0.22 % time, +0.61 +- 0.48 places.
- *Left open*: (1) what a lost place to loganoe's car costs is not the pass (0.6 s) but the two laps behind it (6 s on Pine Hollow and Invercairn). Its copy here runs downforce 0, drag 9, tyres 9, weight 1 where we run 10/5/4/3: 1.4 s a lap slower alone by our lap model, 5 m/s faster at the end of the straights, and our car in its wake is no faster than it (`WAKE=1 k/setuptab.py`: 59.5 against 57.9 s alone). The lap model still picks full downforce for us even in full dirty air, so the answer is position, not the car. (2) The chooser promised +5 m for the move onto the wide line that cost 17 m/s: the rollout and the live plan disagree about paths that start in the entry of a fast bend. (3) In a fast bend `SHIFT_G` and `CROWD` cost two to three times the speed they cost in a slow one. (4) In these local race days the copy of loganoe's bot finishes 18th-22nd with 25-50 s of penalties, far from its results on the site: the copy, or the local field, is not what runs there.

**What did not work**
- Simulating a few braking shares ahead when too fast for a corner. It looked good in the knock test (worst tenth 4.3 -> 3.5 s) and won every race on fast tracks, but on tight
  tracks contacts went from 0.4-0.9 to 2.4-2.9 per car and track limits doubled. It knew neither the car ahead nor the +5 s for four wheels off, and **the knock test only measured
  time, not penalties** (`tools/knock.py` now counts both). Teaching it both was not enough. Always race tight *and* fast tracks before keeping a traffic change.
- A full simulated slide recovery: worse than counter-steering (1.9 against 1.4 s per knock).
- Other setups for fast tracks: all within 0.4 % over 50 laps.

**How big the gain is, and how not to fool yourself.** On tracks used for tuning the new version looked 1 % quicker per car; on 22 unused ones it was 0.2 %, which is within the
margin of error. Single runs of 11 races swung by two or three wins, and two "improvements" from two runs each vanished on the next set of tracks. Compare old and new on the same
unused tracks, at least twice, on time per car including penalties. Seeds 11-45, 71-101, 300-304, 400-402, 500-502, 600-602, 701-711, 713-770, 1000-1059, 121-127, 131-134, 141-147, 151-158 and 161-166 have now been looked at; use new ones for the next verdict.
Best test so far: both versions in the *same* races, three teams each in a 22-car field, places swapped (`tools/grid.py`, name a bot once per team). Error over 6 tracks: 4 laps 1.2 %, 12 laps 0.3-0.6 %, 50 laps 0.3 %.
Classic is the same track whatever its seed.

**Known limits**
- Clean places are mostly lost while held up off the line behind one car, as a third comes by 5-9 m/s faster. About two thirds of the fifth pass's gain among other bots over 5 laps is made on the first; over 50 laps it is worth 0.92 % +- 0.30 (seeds 765-770), almost nothing on the power track.
- In a full field it still loses about 5 % against an empty road: off its line and on the way back to it, about 25 s a race in penalties and off the road, and knocks. Once knocked,
  most of what is lost is at the limit of the physics, so avoiding knocks is what is left. Rollouts still promise 5-7 m more for a change of plan than it brings, compared with staying put.
- In a full field loganoe's bot is usually ahead for the first few laps: it brakes later into the first corners and takes the penalties.
- Rain tyres last only about 3 laps on tight tracks, so long wet races are mostly pit strategy. Plans that take the same time still change from run to run: on street/93 one stop on lap 5 or two on laps 3 and 6, both 700 s and
  both on intermediates.
- The rain plan trusts the forecast as it is; it does not allow for it being vague 10-20 minutes ahead. Sessions without a known length are planned as if 30 laps were left.
- On the live site (Dec 30) the fixed version starts cleanly and qualifies level with every car that has no extra battery. The fastest teams there give their first car a big battery for qualifying (level 6-7, about 0.8 s a lap
  on a fast track) and their second car a race setup; ours gives both the race setup.
