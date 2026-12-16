# pitwall-bot

Control-policy bots for [PITWALL](https://github.com/siddharthahiremath/pitwall), a bot-racing game with a physics-based `drive(state) -> dict` / `setup(ctx) -> levels` API (targeting API v3).

This repo contains the bot source only — not the game/server itself.

## Bots

### `bots/optimal_line_v3.py` — hand-tuned, precomputed racing line

A pure-pursuit style controller built around a precomputed whole-lap racing line:

- On `setup()`, builds a Tikhonov-regularized smoothing of a curvature-proportional heuristic target around the **entire closed lap** at once (a direct curvature-cancelling solve is ill-posed on a closed loop — total signed curvature around any simple closed curve is a fixed topological invariant, so "cancel curvature everywhere" has no solution; smoothing a feasible target instead is well-posed).
- Uses the precomputed line's curvature for a lookahead braking pass, and the precomputed lateral offset for steering, instead of a purely reactive window.
- Exploits API v3 physics: tyre thermal/load-weighted grip, wake/drafting-aware downforce and drag, per-wheel brake bias, and ERS thermal-limit gating.
- Validated in solo quali and multi-car (`race_tools`) safety checks with zero added collisions/damage versus the baseline heuristic bot.

### `bots/neural_net_v3.py` — behavior-cloned neural net

A from-scratch, pure-Python (no numpy/sklearn at runtime) 59→64→32→3 tanh-MLP control policy (6,019 parameters), trained via behavior cloning on ~51k (feature, action) samples logged from `optimal_line_v3.py` across 12 races on 6 procedurally-generated track types.

- Fit quality: R² ≈ 0.99 (steer), 0.985 (throttle), 0.965 (brake) against the teacher.
- Solo pace closely matches the teacher bot.
- **Known limitation:** the 59-dim input has no explicit nearby-car relative-position/speed features (only indirect lidar-style hits), so it has not reliably learned traffic avoidance — multi-car safety testing showed collisions. Treat this one as a proof-of-concept, not race-ready.

## Non-learned parts

Both bots share non-control logic (tyre pick, pit strategy, DRS/ERS/brake-bias heuristics) that isn't learned — only the core steer/throttle/brake decision differs between them.
