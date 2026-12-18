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

## 2. The two bots in this repo

- **`bots/optimal_line_v3.py`** — hand-tuned controller with a precomputed whole-lap racing line (see the
  curvature gotcha above), plus v3-aware wake/thermal/brake-bias/ERS logic. Solo lap ~65.6s on Classic
  (vs. ~67.5s for a plain reactive-heuristic line). Validated safe in multi-car testing.
- **`bots/neural_net_v3.py`** — 59→64→32→3 tanh-MLP (6,019 params), pure-Python forward pass, trained by
  behavior cloning on ~51k samples logged from `optimal_line_v3.py` across 12 races / 6 track types
  (`sklearn.neural_network.MLPRegressor`, `hidden_layer_sizes=(64,32)`, `activation="tanh"`, `alpha=1e-4`).
  R² ≈ 0.99 / 0.985 / 0.965 (steer/throttle/brake). Solo pace nearly matches the teacher.
  **Known gap, not yet fixed**: the 59 inputs have no explicit nearby-car relative position/speed, only
  indirect lidar-style hits, so it racked up 19 collisions in multi-car (power/technical/flowing) testing.
  Not race-ready as-is. Fix path (agreed, not yet started): add car-relative features (`rel_x`, `rel_y`,
  closing speed per nearby car) to the 59-dim input and retrain on denser-traffic data.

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

Next step if resuming this: build an instrumented version with `print()` diagnostics and run it supervised in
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
