"""PITWALL bot (API v3) - neural-net control (v3: imitates the minimum-curvature-line teacher, rain-aware).

GENERATED FILE: bots/neural_net_v3.py is assembled from tools/nn/bot_template.py + tools/nn/weights/*.json by
tools/nn/build_bot.py. Edit the template, not the generated bot. (The previous, 12-race network is kept as
bots/neural_net_v3_legacy.py.)

A small tanh MLP (see NET below; pure-Python forward pass, no numpy in the network itself) replaces the hand-coded
pure-pursuit / braking-pass decision of bots/optimal_line_v3.py: 95 features in, (steer, throttle, brake) out.
It is behavior-cloned from that teacher on ~12 M states collected over 150 procedurally generated tracks + Classic
(solo, 5-car and mixed fields, 20-lap tyre-wear stints, noise-perturbed teacher runs, dry AND scripted-rain jobs) -
round 0 = teacher demonstrations (4.3 M states), then two DAgger rounds (the student drives, the teacher relabels the
states it actually visits) - and trained on an H100 (256-96 tanh MLP, symmetric loss, 64 epochs; seed picked on the
held-out tracks). Validation is by held-out track (seeds 200-211), never by random sample - see README.md, "Neural net".

Inputs (extract_features), all computed in pure Python from `state` (+ the racing line that setup() builds):
  16 ego/tyre values (speed, heading error, lateral offset, v_lat, yaw rate, slip, sliding, on_track, off-asphalt,
     effective grip factor, grip_now, tyre wear, damage, wake, thermal excess, local wetness);
  22 signed centreline curvatures ahead (every 10 m to 160 m, then every 50 m to 400 m);
  22 curvatures of the racing line at the same distances, and 8 line offsets (relative to the car) 6..100 m ahead;
   1 the teacher's pure-pursuit steer command on that line (a helper, like the pedal-law ones below);
   3 physics speed headroom values (what a friction-circle corner-speed + braking envelope over the near / mid /
     whole 400 m window says the car may carry, minus the current speed) - physics, not learned;
  18 for the nearest 3 cars ahead (track gap, nearness, lateral-offset difference, closing speed, rel_x, rel_y);
   1 Gipps safe-speed headroom for cars in my lane;
   4 pedal-law helpers: fine-scaled headroom to min(envelope, Gipps speed) at 400 m / 150 m and the pedals a
     plain "hold the envelope" rule would give (throttle, brake) - so the net only learns the correction, and a
     linear skip connection from all inputs to the outputs lets it pass them through exactly.
No lidar: its 36 rays are a fingerprint of the track and let the first network memorise the 12 tracks it saw.

Not learned (shared with the teacher): setup(), tyre choice, pit rule (wear / damage / tyre-only grip), DRS, ERS,
brake bias and the pit-lane autopilot.
"""
API = 3

import binascii
import math
import struct
from operator import mul

import numpy as np     # setup() and the per-tick line lookups only; the forward pass stays pure Python

# ---- constants shared with the teacher (bots/optimal_line_v3.py) ----
ERS_DEPLOY_SOC = 0.08
ERS_TEMP_MARGIN = 2.0
DOWNFORCE_FLOOR = 6
STRAIGHT_K = 1.0 / 700.0
BIAS_GAIN = 0.003
TIGHT_TYPES = ("technical", "street")
GRIP_USE = 0.88          # with the minimum-curvature line (0.98 on the old heuristic line)
BRAKE_USE = 0.88
KINETIC_GRIP = 0.80
THERMAL_DERATE = 0.25
THERMAL_ONSET = 8.0
THERMAL_SPAN = 40.0
PIT_GRIP_FACTOR = 0.80
WET_DERATE = 0.20          # grip_use reduction with local wetness (full at WET_SPAN)
WET_SPAN = 0.40
TC_ONSET_DEG = 3.0         # pre-emptive traction control: throttle fades from 1x at this slip angle ...
TC_SPAN_DEG = 2.5          # ... to TC_MIN x this many degrees later (same constants and law as the teacher)
TC_MIN = 0.2
LINE_EDGE_MARGIN = 1.0     # minimum-curvature line stays this far inside the white line
MINCURV_SWEEPS = 300
LINE_POINTS = 300

CAR_LENGTH = 5.6
FOLLOW_DECEL = 24.0
FOLLOW_TAU = 0.25
FOLLOW_STANDSTILL_GAP = 2.0
FOLLOW_LANE = 2.6
FOLLOW_RANGE = 100.0

# ---- post-processing knobs (see drive()) ----
BRAKE_CAP_MODE = 2         # 0 = no friction-circle cap on the brake, 1 = cap floored at BRAKE_CAP_FLOOR (fraction of
                           # grip^2), 2 = floor grows with overspeed vs the physics envelope (like the teacher's cap)
BRAKE_CAP_FLOOR = 0.6
BRAKE_FLOOR_OVER_GAIN = 2.0
BRAKE_FLOOR_MAX = 0.6
SAFETY_CLAMP = False       # Gipps follower clamp after the net. OFF on purpose: with it on, collisions on held-out tracks about
                           # doubled (5-car 38 -> 83, mixed 90 -> 162) - the net already learned to follow, and the clamp's
                           # hard stops get cars rear-ended. Kept only so the experiment is reproducible.

P = {}
LONGEST = (0.0, 0.0, 0.0)
TRACK_LEN = 0.0
TRACK_TYPE = "classic"
SETUP_K_DOWN = None
SETUP_K_DRAG = None
OPT_S = None     # racing line: s grid, lateral offset (+left) and the path's own curvature (see _build_line)
OPT_N = None
OPT_K = None


def init(track, params):
    global LONGEST, TRACK_LEN, TRACK_TYPE
    P.update(params)
    k = track.get("curvature") or []
    s = track.get("s") or []
    length = track.get("length") or 0.0
    TRACK_LEN = length
    TRACK_TYPE = track.get("type", "classic")
    LONGEST = _find_longest_straight(k, s, length)


def _find_longest_straight(k, s, length):
    n = len(k)
    if n < 3 or length <= 0:
        return (0.0, 0.0, 0.0)
    flags = [abs(v) < STRAIGHT_K for v in k]
    if all(flags):
        return (0.0, length, length)
    if not any(flags):
        return (0.0, 0.0, 0.0)
    rot = flags.index(False)
    f = flags[rot:] + flags[:rot]
    best_len, best_start, i = 0, 0, 0
    while i < n:
        if f[i]:
            j = i
            while j < n and f[j]:
                j += 1
            if j - i > best_len:
                best_len, best_start = j - i, i
            i = j
        else:
            i += 1
    start_idx = (rot + best_start) % n
    end_idx = (rot + best_start + best_len) % n
    start_s = s[start_idx]
    end_s = s[end_idx] if end_idx != 0 else length
    return (start_s, end_s, best_len * (length / n))


def _on_longest_straight(s_pos):
    start, end, L = LONGEST
    if L <= 0:
        return False
    if start <= end:
        return start <= s_pos <= end
    return s_pos >= start or s_pos <= end


# ---------------- the racing line (same minimum-curvature solve as the teacher; see its _min_curv_offsets) ----------------
def _circ_interp(s_src, v_src, s_q, length):
    s_ext = np.concatenate([s_src, s_src[:1] + length])
    v_ext = np.concatenate([v_src, v_src[:1]])
    return np.interp(np.asarray(s_q) % length, s_ext, v_ext)


def _curvature_3pt(px, py):
    n = len(px)
    kap = np.zeros(n)
    for i in range(n):
        a, b, c = (i - 1) % n, i, (i + 1) % n
        d1 = math.hypot(px[b] - px[a], py[b] - py[a])
        d2 = math.hypot(px[c] - px[b], py[c] - py[b])
        d3 = math.hypot(px[c] - px[a], py[c] - py[a])
        area2 = (px[b] - px[a]) * (py[c] - py[a]) - (py[b] - py[a]) * (px[c] - px[a])
        denom = d1 * d2 * d3
        kap[i] = (2 * area2 / denom) if denom > 1e-9 else 0.0
    return kap


def _min_curv_offsets(cx, cy, nx, ny, w, sweeps):
    N = len(cx)
    idx = np.arange(N)
    D = np.zeros((N, N))
    D[idx, (idx - 1) % N] = 1.0
    D[idx, idx] = -2.0
    D[idx, (idx + 1) % N] = 1.0
    r0 = nx * (D @ cx) + ny * (D @ cy)
    M = D * (np.outer(nx, nx) + np.outer(ny, ny))
    H = M.T @ M
    g = M.T @ r0
    hd = np.diag(H) + 1e-9
    n = np.zeros(N)
    for _ in range(sweeps):
        for i in range(N):
            n[i] = min(w, max(-w, n[i] - (g[i] + H[i] @ n) / hd[i]))
    return n


def _build_line(track):
    length = float(track["length"])
    s_native = np.array(track["s"], dtype=float)
    cl = np.array(track["centerline"], dtype=float)
    heading_native = np.unwrap(np.array(track["heading"], dtype=float))
    n_pts = max(60, min(LINE_POINTS, int(length / 10)))
    s_grid = np.linspace(0, length, n_pts, endpoint=False)
    cx = _circ_interp(s_native, cl[:, 0], s_grid, length)
    cy = _circ_interp(s_native, cl[:, 1], s_grid, length)
    heading = _circ_interp(s_native, heading_native, s_grid, length)
    nx, ny = -np.sin(heading), np.cos(heading)
    w = max(1.0, track.get("half_width", 7.5) - LINE_EDGE_MARGIN)
    n = _min_curv_offsets(cx, cy, nx, ny, w, MINCURV_SWEEPS)
    k = _curvature_3pt(cx + n * nx, cy + n * ny)
    if not (np.all(np.isfinite(n)) and np.all(np.isfinite(k))):
        raise ValueError("bad line")
    return s_grid, n, k


# ---------------- track-aware setup() (identical to the teacher's) ----------------
def _stat_cost(levels):
    return sum(l * l / 4.0 + l for l in levels)


def _effects(D, R, B, W, base_k_down, base_k_drag):
    battery_mj = 2.0 + 0.3 * B
    k_down_mult = 0.94 + 0.012 * D
    k_drag_mult = (1.06 - 0.012 * R) * (1 + 0.010 * (D - 5))
    mass = 800.0 + 6.0 * (battery_mj - 2.0) + 12.0 - 2.4 * W
    k_down = base_k_down * k_down_mult * (800.0 / mass)
    k_drag = base_k_drag * k_drag_mult * (800.0 / mass)
    return k_down, k_drag, mass


def _estimate_lap(ks, ds, D, R, B, W, mu_base, g, power, max_drive_accel, base_k_down, base_k_drag):
    k_down, k_drag, mass = _effects(D, R, B, W, base_k_down, base_k_drag)
    n = len(ks)
    mu = mu_base * GRIP_USE
    vmax = []
    for kk in ks:
        den = abs(kk) - mu * k_down
        vmax.append(120.0 if den <= 1e-6 else min(120.0, math.sqrt(mu * g / den)))
    for _ in range(2):
        for i in range(n - 1, -1, -1):
            vn = vmax[(i + 1) % n]
            g_av = mu * BRAKE_USE * (g + k_down * vn * vn)
            lat = vn * vn * abs(ks[(i + 1) % n])
            a_b = math.sqrt(max(g_av * g_av - lat * lat, 0.15 * g_av * g_av)) + k_drag * vn * vn
            vmax[i] = min(vmax[i], math.sqrt(vn * vn + 2 * a_b * ds))
    for _ in range(2):
        for i in range(n):
            vp = vmax[i - 1]
            acc = min(power / mass / max(vp, 1.0), max_drive_accel) - k_drag * vp * vp
            vmax[i] = min(vmax[i], math.sqrt(max(vp * vp + 2 * max(acc, 0.0) * ds, 1.0)))
    return sum(ds / max(v, 1.0) for v in vmax)


def setup(ctx):
    global SETUP_K_DOWN, SETUP_K_DRAG, OPT_S, OPT_N, OPT_K
    track = ctx.get("track") or {}
    ks_full = track.get("curvature")
    length = track.get("length")
    base_k_down = P.get("k_down", 0.00265)
    base_k_drag = P.get("k_drag", 0.00098)
    if not ks_full or not length:
        levels = {"downforce": 6, "drag": 4, "battery": 5, "tyres": 5, "weight": 3}
    else:
        step = max(1, len(ks_full) // 150)
        ks = ks_full[::step]
        ds = length / len(ks)
        mu_base = P.get("mu", 1.75)
        g = P.get("g", 9.81)
        power = P.get("power", 760000.0)
        max_drive_accel = P.get("max_drive_accel", 13.0)
        best = None
        t_candidates = (10,) if TRACK_TYPE in TIGHT_TYPES else (3, 5)
        for D in range(DOWNFORCE_FLOOR, 11):
            for R in range(0, 11):
                for B in (3, 5):
                    for T in t_candidates:
                        fixed_cost = (D * D / 4.0 + D) + (R * R / 4.0 + R) + (B * B / 4.0 + B) + (T * T / 4.0 + T)
                        remaining = 60.0 - fixed_cost
                        if remaining < 0:
                            continue
                        W = 0
                        for w in range(10, -1, -1):
                            if w * w / 4.0 + w <= remaining + 1e-9:
                                W = w
                                break
                        lap = _estimate_lap(ks, ds, D, R, B, W, mu_base, g, power, max_drive_accel,
                                            base_k_down, base_k_drag)
                        if best is None or lap < best[0]:
                            best = (lap, {"downforce": D, "drag": R, "battery": B, "tyres": T, "weight": W})
        levels = best[1] if best else {"downforce": 6, "drag": 4, "battery": 5, "tyres": 5, "weight": 3}
    assert _stat_cost(levels.values()) <= 60.0 + 1e-6
    SETUP_K_DOWN, SETUP_K_DRAG, _ = _effects(
        levels["downforce"], levels["drag"], levels["battery"], levels["weight"], base_k_down, base_k_drag)
    try:
        if ks_full and length:
            OPT_S, OPT_N, OPT_K = _build_line(track)
    except Exception:
        OPT_S = OPT_N = OPT_K = None     # features fall back to the centreline (zero offsets)
    return levels


SPRINT_LAPS = 4


def pick_tyre(weather, in_quali=False, laps_left=None):
    wetness = (weather or {}).get("wetness", 0.0)
    if wetness > 0.78:
        return "wet"
    if wetness > 0.22:
        return "inter"
    if in_quali:
        return "soft"
    normal = "medium" if TRACK_TYPE in ("technical", "power") else "hard"
    if laps_left is not None and laps_left <= SPRINT_LAPS:
        return {"hard": "medium", "medium": "soft", "soft": "soft"}[normal]
    return normal


def _tyre_wrong_for_conditions(current_tyre, weather):
    wetness = (weather or {}).get("wetness", 0.0)
    if current_tyre not in ("inter", "wet"):
        return wetness > 0.27
    if current_tyre == "inter":
        return wetness < 0.17 or wetness > 0.83
    return wetness < 0.73


def drive_pit_lane(me):
    pit = me.get("pit") or {}
    state = pit.get("state")
    u = pit.get("u", 0.0)
    box_u = pit.get("box_u", u)
    limit_from_u = pit.get("limit_from_u", 0.0)
    limit_to_u = pit.get("limit_to_u", 0.0)
    speed = pit.get("speed", me.get("speed", 0.0))
    speed_limit = pit.get("speed_limit", 80 / 3.6)
    lim = speed_limit - 2.2
    if state == "pit_out":
        vt = lim if u < limit_to_u else 60.0
    else:
        togo = box_u - u
        line = limit_from_u - u
        vt = min(math.sqrt(max(0.0, lim * lim + 2 * 10.0 * max(line - 0.12 * speed, 0.0))), 60.0)
        vt = min(vt, math.sqrt(max(0.0, 2 * 7.0 * max(togo - 0.15, 0.0))))
        if togo < 0.3 and speed < 0.6:
            vt = 0.0
    if speed < vt - 0.3:
        throttle, brake = 1.0, 0.0
    elif speed > vt + 0.2:
        throttle, brake = 0.0, min(1.0, (speed - vt) / 1.5 + 0.4)
    else:
        throttle, brake = 0.15, 0.0
    if vt == 0.0:
        throttle, brake = 0.0, 1.0
    return {"throttle": throttle, "brake": brake, "steer": 0.0}


# ---------------- the network ----------------
# The weights live in NET_B64 as base64 of little-endian float16 (the game rejects bot scripts over 200 000 characters,
# and float16 text-free storage is 4x smaller than decimal literals; the rounding error is ~1e-4 on the outputs).
# Flat order: w1 (h1 x n_in), b1, w2 (h2 x h1), b2, w3 (3 x (h2 + n_in)), b3 - one row per neuron.
# @@NET@@  (tools/nn/build_bot.py replaces the next two lines)
NET_SHAPE = None
NET_B64 = None


def _load_net(shape, b64):
    n_in, h1, h2, n_out = shape
    raw = binascii.a2b_base64(b64)
    vals = struct.unpack("<%de" % (len(raw) // 2), raw)
    pos = 0
    net = {}
    for name, rows, cols in (("1", h1, n_in), ("2", h2, h1), ("3", n_out, h2 + n_in)):
        net["w" + name] = [list(vals[pos + r * cols: pos + (r + 1) * cols]) for r in range(rows)]
        pos += rows * cols
        net["b" + name] = list(vals[pos: pos + rows])
        pos += rows
    assert pos == len(vals)
    return net


NET = _load_net(NET_SHAPE, NET_B64) if NET_B64 else None


def _forward(x):
    """Pure-Python MLP forward pass: two tanh hidden layers, linear output with an input skip. One row per neuron."""
    n = NET
    tanh = math.tanh
    h = [tanh(sum(map(mul, row, x)) + b) for row, b in zip(n["w1"], n["b1"])]
    h = [tanh(sum(map(mul, row, h)) + b) for row, b in zip(n["w2"], n["b2"])]
    hx = h + x            # output layer sees the last hidden layer AND the raw inputs (linear skip connection)
    return [sum(map(mul, row, hx)) + b for row, b in zip(n["w3"], n["b3"])]


# ---------------- features ----------------
CURV_IDX = tuple(range(0, 17)) + (20, 25, 30, 35, 40)   # ahead[i]: i * 10 m
OFF_D = (6.0, 12.0, 20.0, 30.0, 40.0, 55.0, 75.0, 100.0)  # metres ahead at which the line's offset is an input
N_CAR_SLOTS = 3
CAR_SEARCH_M = 150.0
CAR_SEARCH_LAT = 8.0


def _grip_factor(me):
    """Same effective grip factor the teacher plans with (tyre x damage x surface, x kinetic grip while sliding)."""
    surf = P["surface"].get(me["surface"], 1.0)
    gf = me["tyre_grip_factor"] * (1 - 0.3 * me["damage"]) * (surf if surf < 0.9 else 1.0)
    if me["sliding"]:
        gf *= P.get("kinetic_grip", KINETIC_GRIP)
    return gf


def _thermal_excess(me):
    wheels = me.get("wheels")
    if not wheels:
        return 0.0
    hottest = max(w.get("temp", 0.0) for w in wheels.values())
    opt = me.get("optimum_temp") or 94.0
    return (hottest - opt - THERMAL_ONSET) / THERMAL_SPAN


def _speed_envelopes(ahead, ks, mu_lat, mu_brk, k_down, k_drag):
    """min over ahead points of sqrt(vc^2 + 2*a_brake*d): the fastest the car may be right now if it must reach
    each point's friction-limited corner speed. Returned for the nearest 60 m, 150 m and the whole window."""
    g = P["g"]
    near = mid = far = 150.0
    for p, kk in zip(ahead[1:], ks[1:]):
        d = p["d"]
        den = abs(kk) - mu_lat * k_down
        vc = 120.0 if den <= 1e-6 else min(120.0, math.sqrt(mu_lat * g / den))
        a_b = mu_brk * (g + k_down * vc * vc) + k_drag * vc * vc
        vr = math.sqrt(vc * vc + 2.0 * a_b * d)
        if d <= 60:
            near = min(near, vr)
        if d <= 150:
            mid = min(mid, vr)
        far = min(far, vr)
    return near, mid, far


def tc_factor(me):
    """Throttle multiplier of the teacher's pre-emptive traction control (1.0 = untouched). Labels are divided by it."""
    v = me["speed"]
    if me["sliding"] or v <= 10.0:
        return 1.0
    slip_deg = math.degrees(math.atan2(abs(me["v_lat"]), v))
    return 1.0 - (1.0 - TC_MIN) * min(1.0, max(0.0, (slip_deg - TC_ONSET_DEG) / TC_SPAN_DEG))


_ENV_TARGET = 120.0   # physics speed target of the latest extract_features() call (used by the brake cap)


def _clip(x, lo, hi):
    return lo if x < lo else hi if x > hi else x


def extract_features(state):
    me = state["me"]
    ahead = state["ahead"]
    v = me["speed"]
    wake = me.get("wake", 0.0)
    gf = _grip_factor(me)
    therm = _thermal_excess(me)
    k_down = (SETUP_K_DOWN if SETUP_K_DOWN is not None else P["k_down"]) * (1 - 0.18 * wake)
    k_drag = SETUP_K_DRAG if SETUP_K_DRAG is not None else P["k_drag"]
    wet = me.get("wetness", 0.0)
    grip_use = GRIP_USE - THERMAL_DERATE * _clip(therm, 0.0, 1.0) - WET_DERATE * min(1.0, wet / WET_SPAN)
    mu = P["mu"] * gf
    s_me = me["s"]
    look = max(12.0, min(48.0, 9.0 + 0.36 * v))
    if OPT_K is not None:
        qs = [s_me + p["d"] for p in ahead] + [s_me + d for d in OFF_D] + [s_me + look]
        kq = _circ_interp(OPT_S, OPT_K, qs[:len(ahead)], TRACK_LEN).tolist()
        nq = _circ_interp(OPT_S, OPT_N, qs[len(ahead):], TRACK_LEN).tolist()
    else:
        kq = [p["curvature"] for p in ahead]
        nq = [0.0] * (len(OFF_D) + 1)
    near, mid, far = _speed_envelopes(ahead, kq, mu * grip_use, mu * BRAKE_USE, k_down, k_drag)
    surf = P["surface"].get(me["surface"], 1.0)
    my_lat0 = me.get("lateral_offset", 0.0)

    # the teacher's pure-pursuit steering on the line (target point = centreline point at `look` m + the line's offset)
    i = min(len(ahead) - 2, int(look // 10))
    u = (look - ahead[i]["d"]) / 10.0
    pa, pb = ahead[i], ahead[i + 1]
    tx = pa["x"] + (pb["x"] - pa["x"]) * u - math.sin(pa["heading"]) * nq[-1]
    ty = pa["y"] + (pb["y"] - pa["y"]) * u + math.cos(pa["heading"]) * nq[-1]
    c_, s_ = math.cos(me["heading"]), math.sin(me["heading"])
    dx, dy = tx - me["x"], ty - me["y"]
    fx, fy = dx * c_ + dy * s_, -dx * s_ + dy * c_
    steer_pp = _clip(math.atan(2 * fy / max(1.0, fx * fx + fy * fy) * P["wheelbase"]) / P["max_steer"], -1.0, 1.0)

    f = [
        v / 100.0,
        me["heading_error"],
        me["lateral_offset"] / 5.0,
        me["v_lat"] / 10.0,
        me["yaw_rate"],
        me["slip_angle_deg"] / 20.0,
        1.0 if me["sliding"] else 0.0,
        1.0 if me["on_track"] else 0.0,
        1.0 - surf,
        gf,
        me["grip_now"] / 20.0,
        me["tyre_wear"],
        me["damage"],
        wake,
        _clip(therm, -1.0, 2.0),
        wet,
    ]
    f += [ahead[i]["curvature"] * 100.0 for i in CURV_IDX]
    f += [kq[i] * 100.0 for i in CURV_IDX]
    f += [_clip((nq[j] - my_lat0) / 5.0, -3.0, 3.0) for j in range(len(OFF_D))]
    f.append(steer_pp)
    f += [_clip((near - v) / 30.0, -2.0, 2.0), _clip((mid - v) / 30.0, -2.0, 2.0), _clip((far - v) / 30.0, -2.0, 2.0)]

    # nearest cars ahead of me in the lane corridor, plus the teacher's Gipps safe speed for the in-lane ones
    my_lat = me.get("lateral_offset", 0.0)
    cands = []
    for o in state["cars"]:
        if o["in_pit"] or o["ghost"]:
            continue
        gap = o.get("track_gap", 0.0)
        if 0.0 < gap < CAR_SEARCH_M and abs(o["lateral_offset"] - my_lat) < CAR_SEARCH_LAT:
            cands.append((gap, o))
    cands.sort(key=lambda c: c[0])
    safe_min = 120.0
    bt = FOLLOW_DECEL * FOLLOW_TAU
    for gap, o in cands:
        if gap < FOLLOW_RANGE and abs(o["lateral_offset"] - my_lat) < FOLLOW_LANE:
            bumper = max(gap - CAR_LENGTH - FOLLOW_STANDSTILL_GAP, 0.0)
            safe = -bt + math.sqrt(bt * bt + o["speed"] ** 2 + 2 * FOLLOW_DECEL * bumper)
            if safe < safe_min:
                safe_min = safe
    for k in range(N_CAR_SLOTS):
        if k < len(cands):
            gap, o = cands[k]
            f += [gap / CAR_SEARCH_M,
                  math.exp(-max(gap - 7.6, 0.0) / 25.0),
                  (o["lateral_offset"] - my_lat) / 4.0,
                  _clip((o["speed"] - v) / 30.0, -2.0, 2.0),
                  _clip(o["rel_x"] / 50.0, -2.0, 2.0),
                  _clip(o["rel_y"] / 5.0, -2.0, 2.0)]
        else:
            f += [1.0, 0.0, 2.0, 0.0, 2.0, 2.0]
    f.append(_clip((safe_min - v) / 30.0, -2.0, 2.0))
    # the teacher's pedal law applied to the physics envelope (the learned part is the difference to the real thing)
    global _ENV_TARGET
    _ENV_TARGET = min(far, safe_min)
    head = _ENV_TARGET - v
    f += [_clip(head / 3.0, -3.0, 3.0), _clip((min(mid, safe_min) - v) / 3.0, -3.0, 3.0),
          1.0 if head > 0.8 else (0.5 if head >= -0.3 else 0.0),
          0.0 if head >= -0.3 else min(1.0, -head / 2.0)]
    return f


N_FEATURES = 16 + 2 * len(CURV_IDX) + len(OFF_D) + 1 + 3 + 6 * N_CAR_SLOTS + 1 + 4


def drive(state):
    me = state["me"]
    ahead = state["ahead"]
    weather = state.get("weather")
    v = me["speed"]
    session_info = state.get("session")
    in_quali = not session_info or session_info.get("type") == "quali"

    session = state.get("session") or {}
    laps_total = session.get("laps_total")
    laps_left = (laps_total - me.get("laps", 0)) if laps_total is not None else None
    tyre = pick_tyre(weather, in_quali, laps_left)

    if me.get("in_pit") or me.get("status") in ("pit_in", "boxed", "pit_out"):
        out = drive_pit_lane(me)
        out.update({
            "drs": 0, "ers": 0.0, "pit": False, "tyre": tyre,
            "service": {"tyres": 4, "compound": tyre, "repair": me.get("damage", 0.0) > 0.08},
            "release": "auto", "brake_bias": 0.5, "manual_pit": False,
        })
        return out

    steer, throttle, brake = _forward(extract_features(state))
    steer = _clip(steer, -1.0, 1.0)
    throttle = _clip(throttle, 0.0, 1.0)
    brake = _clip(brake, 0.0, 1.0)

    # friction-circle cap on the brake pedal, floored so a car that is over its corner speed can still brake
    if BRAKE_CAP_MODE:
        grip = me["grip_now"]
        near_k = float(_circ_interp(OPT_S, OPT_K, [me["s"] + 10.0], TRACK_LEN)[0]) if OPT_K is not None else ahead[1]["curvature"]
        lat_need = v * v * abs(near_k)
        if BRAKE_CAP_MODE == 1:
            floor = BRAKE_CAP_FLOOR
        else:
            floor = min(BRAKE_FLOOR_MAX, BRAKE_FLOOR_OVER_GAIN * max(0.0, (v - _ENV_TARGET) / max(_ENV_TARGET, 1.0)))
        brake_cap = math.sqrt(max(floor * grip * grip, grip * grip - lat_need * lat_need)) / (P["brake_limit"] * grip + 1e-6)
        brake = min(brake, brake_cap * 0.95)
    throttle *= tc_factor(me)       # the teacher's pre-emptive traction control (labels are collected without it)
    if me["sliding"]:
        # the teacher's slide recovery (training labels are collected WITHOUT the steering term, so it is added once, here)
        steer = _clip(steer + 0.08 * me["v_lat"], -1.0, 1.0)
        throttle, brake = min(throttle, 0.2), min(brake, 0.3)

    if SAFETY_CLAMP:
        # same Gipps rule the teacher follows: never carry more speed than lets us stop behind the car ahead
        my_lat = me.get("lateral_offset", 0.0)
        bt = FOLLOW_DECEL * FOLLOW_TAU
        limit = 1e9
        for o in state["cars"]:
            if o["in_pit"] or o["ghost"]:
                continue
            if 0 < o["rel_x"] < 14 and abs(o["rel_y"]) < 2.4:
                limit = min(limit, o["speed"] - 1.0)
            gap = o.get("track_gap", 0.0)
            if 0 < gap < FOLLOW_RANGE and abs(o["lateral_offset"] - my_lat) < FOLLOW_LANE:
                bumper = max(gap - CAR_LENGTH - FOLLOW_STANDSTILL_GAP, 0.0)
                limit = min(limit, -bt + math.sqrt(bt * bt + o["speed"] ** 2 + 2 * FOLLOW_DECEL * bumper))
        if v > limit + 0.3:
            throttle = 0.0
            brake = max(brake, min(1.0, (v - limit) / 2.0))
        elif v > limit - 0.8:
            throttle = min(throttle, 0.5)

    horizon = max(60.0, v * 1.2)
    straight = all(abs(p["curvature"]) < 1 / 600 for p in ahead if p["d"] <= horizon)
    drs = 100 if brake == 0 and (in_quali or straight) else 0

    ers_state = me.get("ers") or {}
    soc = ers_state.get("soc", 0.0)
    deploy_left = ers_state.get("deploy_left_mj", 4.0)
    batt_temp = ers_state.get("temp")
    temp_ok = batt_temp is None or batt_temp < 56.0 - ERS_TEMP_MARGIN
    on_big_straight = _on_longest_straight(me.get("s", 0.0))
    big_straight_reserve_mj = 0.15 * (LONGEST[2] / 80.0) if LONGEST[2] > 0 else 0.0
    if brake > 0.05:
        ers = -1.0
    elif throttle > 0.3 and soc > ERS_DEPLOY_SOC and deploy_left > 0.05 and temp_ok:
        if on_big_straight or not straight:
            ers = 1.0 if straight else 0.5
        elif deploy_left > big_straight_reserve_mj + 0.3:
            ers = 1.0
        else:
            ers = 0.0
    else:
        ers = 0.0

    wheels = me.get("wheels")
    brake_bias = 0.5
    if wheels:
        front_t = (wheels.get("fl", {}).get("temp", 0) + wheels.get("fr", {}).get("temp", 0)) / 2
        rear_t = (wheels.get("rl", {}).get("temp", 0) + wheels.get("rr", {}).get("temp", 0)) / 2
        brake_bias = max(0.35, min(0.65, 0.5 - BIAS_GAIN * (front_t - rear_t)))

    pit_wear = 0.82 if TRACK_TYPE in TIGHT_TYPES else 0.65
    pit = (me["tyre_wear"] > pit_wear or me["damage"] > 0.45
           or _tyre_wrong_for_conditions(me["tyre"], weather))
    dry = (weather or {}).get("wetness", 0.0) < 0.15
    if not pit and not in_quali and dry and wheels and (laps_left is None or laps_left > 2):
        # tyre-only grip (compound x wear x thermal, load-weighted) - not tyre_grip_factor, which also folds in road grip
        load = sum(w.get("load", 0.0) for w in wheels.values()) or 1.0
        rubber = sum(w.get("grip", 1.0) * w.get("load", 0.0) for w in wheels.values()) / load
        pit = rubber < PIT_GRIP_FACTOR

    return {
        "throttle": throttle, "brake": brake, "steer": steer,
        "drs": drs, "ers": ers, "pit": pit, "tyre": tyre,
        "brake_bias": brake_bias, "manual_pit": False,
    }
