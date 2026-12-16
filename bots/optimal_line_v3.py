"""PITWALL bot (API v3). One script drives both of your cars.

Ported from the API v2 bot (pure-pursuit racing line + friction-circle braking + a track-aware setup()
search), plus what v3 actually adds over v2:
- wake (slipstream) directly reduces downforce (server.py Car.grip(): "down *= 1 - .18*wake"), so corner_speed()
  derates its own k_down by the same factor - otherwise a car exiting a tow would plan a corner entry for grip
  it doesn't have right now, right where carrying too much speed actually matters.
- tyre_grip_factor already *is* the thermally-correct, load-weighted grip (server.py Car.contact_grip() under
  adaptive physics: rubber_grip = sum(wheel_grip[i] * load[i])) - the core speed-limit math needs no change for
  that; the only reason to also read me["wheels"] directly is brake_bias, which nothing in v1/v2 could touch.
- brake_bias (v3-only, 0.35-0.65, front share of brake heat/wear) is nudged toward whichever axle is cooler,
  so neither end gets cooked relative to its optimum_temp over a stint.
- ERS deploy additionally respects the battery's own thermal taper (ers.limit falls below 1 above 56 degC,
  per server.py: "ers_limit = clamp(1 - .035*(battery_temp-56), .35, 1)") - stop deploying a couple of degrees
  before that bites, so it isn't detuned exactly when the straight needs full power.
- manual_pit is left False (the v2 pit-lane autopilot still drives the lane; v3 only lets you take the wheel
  there if you ask to).

Racing line: setup() also precomputes a smoothed, whole-lap-ahead racing line once per track (OPT_N/OPT_K
below), instead of the old per-tick "cut toward whatever's 40 m ahead right now" reactive offset. Directly
solving "minimize this path's curvature" by inverting kappa_path = kappa_ref + d^2n/ds^2 turns out to be
ill-posed for a closed loop (total signed curvature around any simple closed curve is a fixed topological
invariant, so a solver free to cancel curvature everywhere fights that constraint and produces wild, unusable
offsets - confirmed by trying it). What's used instead: the same curvature-proportional target the old
reactive offset already used, evaluated at every point around the whole lap at once (not just the car's
current 40 m window) and smoothed (Tikhonov-regularized least squares - well-posed, no closed-loop ill-
posedness, since the fit-to-target term anchors the scale and only the smoothness term involves differences).
That lets the line anticipate a corner before the reactive 40 m window would have noticed it. drive() then
runs the SAME forward (power) + backward (braking) converged speed-profile pass setup()'s own lap-time
estimator already uses, just live and grip/condition-aware, over this precomputed line's actual path curvature
instead of the raw centerline's - so it also accounts for traction-limited corner exits, which the old
backward-only pass never did. Falls back to the old reactive-offset logic if any of this fails to come
together for a given track (see the try/except in setup()) rather than risk driving on a broken line.
"""
API = 3

import math

import numpy as np

# ---- tuning knobs (ported from the v2 bot; re-validate against this sim's own physics/track set before
# trusting these numbers the way the v2 ones were - see tests/sim/race_tools for how to) ----
GRIP_USE = 0.98       # fraction of the grip limit to drive at (re-tuned against this sim: see commit notes)
BRAKE_USE = 0.88      # fraction of grip to plan braking with
LINE_GAIN = 400.0     # how hard to cut toward the apex (0 = drive the centerline)
ERS_DEPLOY_SOC = 0.08  # keep a reserve; stop deploying below this charge
ERS_TEMP_MARGIN = 2.0  # stop deploying this many degrees before the thermal taper (56 degC) starts biting
DOWNFORCE_FLOOR = 6    # minimum downforce level setup() will consider (see setup())
STRAIGHT_K = 1.0 / 700.0  # |curvature| below this counts as "straight" for ERS/DRS/setup search
BIAS_GAIN = 0.003      # deg C of front-rear temp gap -> brake_bias shift (clamped 0.35-0.65 by the server anyway)

# Quali is a lone flying lap (no traffic) and only the grid slot is at stake - a spin just costs that lap, not
# the car. Pushed past the baseline on the v2 bot (verified against that sim over many seeds): wide/sweeping
# corners take noticeably more grip demand with zero wall contact and a clear lap-time gain; tight corners just
# slide without going faster. Carried over as a starting point - re-validate against this sim's own tracks.
GRIP_USE_QUALI = 1.00
BRAKE_USE_QUALI = 1.00
AGGRESSIVE_QUALI_TYPES = ("power", "flowing", "mixed")

TIGHT_TYPES = ("technical", "street")

P = {}
LONGEST = (0.0, 0.0, 0.0)   # (start_s, end_s, length_m) of this track's longest straight
TRACK_LEN = 0.0
TRACK_TYPE = "classic"
SETUP_K_DOWN = None
SETUP_K_DRAG = None
SETUP_MASS = None

# ---- the precomputed racing line (see setup()/_build_line()); None until setup() succeeds ----
OPT_S = None     # (N,) s-positions of the line's own grid
OPT_N = None     # (N,) lateral offset at each grid point, +left (same convention as lateral_offset)
OPT_K = None     # (N,) the resulting path's own curvature at each grid point (not the centerline's)
LINE_WINDOW_M = 25.0   # how far ahead each grid point looks when building its curvature-proportional target
LINE_SMOOTH = 4.0      # Tikhonov smoothing strength (higher = straighter/earlier-anticipating line)
LINE_POINTS = 300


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


# ---------------- track-aware setup() (api>=2: the server calls this for v3 cars too) ----------------
STATS = ("downforce", "drag", "battery", "tyres", "weight")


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


def _circ_interp(s_src, v_src, s_q, length):
    """np.interp with wraparound, for values sampled around a closed loop."""
    s_ext = np.concatenate([s_src, s_src[:1] + length])
    v_ext = np.concatenate([v_src, v_src[:1]])
    return np.interp(np.asarray(s_q) % length, s_ext, v_ext)


def _curvature_3pt(px, py):
    """Exact discrete curvature of the actual (x, y) path, via the circumradius of each point and its
    neighbours - robust (never blows up the way inverting the curvature equation directly did; see the
    module docstring), unlike a direct linear curvature-matching solve."""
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


def _build_line(track, car_half_width):
    """Precompute a smoothed, whole-lap racing line once per track (see the module docstring for why this
    isn't a direct curvature-cancelling solve). Returns (s_grid, n, k_path) or raises on anything unusable -
    the caller falls back to the old reactive line rather than risk driving on a broken one."""
    length = float(track["length"])
    s_native = np.array(track["s"], dtype=float)
    k_native = np.array(track["curvature"], dtype=float)
    cl = np.array(track["centerline"], dtype=float)
    heading_native = np.unwrap(np.array(track["heading"], dtype=float))

    n_pts = max(60, min(LINE_POINTS, int(length / 10)))
    s_grid = np.linspace(0, length, n_pts, endpoint=False)
    ds = length / n_pts
    k_grid = _circ_interp(s_native, k_native, s_grid, length)
    cx = _circ_interp(s_native, cl[:, 0], s_grid, length)
    cy = _circ_interp(s_native, cl[:, 1], s_grid, length)
    heading = _circ_interp(s_native, heading_native, s_grid, length)

    half_width = track.get("half_width", 7.5) + track.get("kerb", 1.4) - car_half_width - 0.3
    win_pts = max(1, int(round(LINE_WINDOW_M / ds)))
    target = np.empty(n_pts)
    for i in range(n_pts):
        idx = np.arange(i, i + win_pts) % n_pts
        window = k_grid[idx]
        k_here = window[np.argmax(np.abs(window))]
        target[i] = max(-half_width, min(half_width, k_here * LINE_GAIN))

    A = np.eye(n_pts) * (1 + 2 * LINE_SMOOTH)
    rows = np.arange(n_pts)
    A[rows, (rows - 1) % n_pts] -= LINE_SMOOTH
    A[rows, (rows + 1) % n_pts] -= LINE_SMOOTH
    n = np.linalg.solve(A, target)
    n = np.clip(n, -half_width, half_width)   # the solve shouldn't need this (see module docstring), but never trust it blind

    nx, ny = -np.sin(heading), np.cos(heading)
    k_path = _curvature_3pt(cx + n * nx, cy + n * ny)
    return s_grid, n, k_path


def setup(ctx):
    global SETUP_K_DOWN, SETUP_K_DRAG, SETUP_MASS, OPT_S, OPT_N, OPT_K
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
    SETUP_K_DOWN, SETUP_K_DRAG, SETUP_MASS = _effects(
        levels["downforce"], levels["drag"], levels["battery"], levels["weight"], base_k_down, base_k_drag)
    try:
        if ks_full and length:
            OPT_S, OPT_N, OPT_K = _build_line(track, P.get("width", 1.8) / 2.0)
    except Exception:
        OPT_S = OPT_N = OPT_K = None   # drive() falls back to the old reactive line if this didn't work out
    return levels


def corner_speed(k, grip_factor, grip_use=GRIP_USE, wake=0.0):
    mu = P["mu"] * grip_factor * grip_use
    k_down = SETUP_K_DOWN if SETUP_K_DOWN is not None else P["k_down"]
    k_down *= 1 - 0.18 * wake   # server.py Car.grip(): drafting derates downforce, not just drag
    den = abs(k) - mu * k_down
    if den <= 1e-6:
        return 120.0
    return min(120.0, math.sqrt(mu * P["g"] / den))


SPRINT_LAPS = 4


def pick_tyre(weather, in_quali=False, laps_left=None):
    wetness = (weather or {}).get("wetness", 0.0)
    if wetness > 0.78:
        return "wet"
    if wetness > 0.22:
        return "inter"
    if in_quali:
        # form_grid() zeroes wear/damage for everyone before the race, so whatever the tyres
        # look like at the end of quali is thrown away - softest dry compound is free grip.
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


def drive(state):
    me = state["me"]
    ahead = state["ahead"]
    weather = state.get("weather")
    v = me["speed"]
    # real races always carry a populated "session" (v2_extras() sets it every tick, api>=2); an absent one only
    # happens in a standalone/solo-lap harness, which is exactly the no-traffic, nothing-at-stake case quali is
    session_info = state.get("session")
    in_quali = not session_info or session_info.get("type") == "quali"
    quali_push = in_quali and TRACK_TYPE in AGGRESSIVE_QUALI_TYPES
    grip_use = GRIP_USE_QUALI if quali_push else GRIP_USE
    brake_use = BRAKE_USE_QUALI if quali_push else BRAKE_USE
    wake = me.get("wake", 0.0)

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

    surf = P["surface"].get(me["surface"], 1.0)
    gf = me["tyre_grip_factor"] * (1 - 0.3 * me["damage"]) * (surf if surf < 0.9 else 1.0)

    # ---------- target speed: corner limits, then a converged braking+traction pass over the
    # precomputed line's own curvature (falls back to the old centerline-only backward pass if setup()
    # didn't manage to build a line for this track) ----------
    mu = P["mu"] * gf
    k_down = (SETUP_K_DOWN if SETUP_K_DOWN is not None else P["k_down"]) * (1 - 0.18 * wake)
    k_drag = SETUP_K_DRAG if SETUP_K_DRAG is not None else P["k_drag"]
    ds_list = [ahead[i + 1]["d"] - ahead[i]["d"] for i in range(len(ahead) - 1)]
    if OPT_K is not None:
        # the precomputed line's own curvature, not the raw centerline's, feeds the same backward braking
        # pass as before. A live forward/traction pass (mirroring setup()'s _estimate_lap()) was tried here
        # too and measurably made lap times worse: _estimate_lap runs it over the whole closed lap, where a
        # car has the whole track to accelerate from; here it's a 400 m linear window re-seeded from
        # whatever the car's momentary actual speed happens to be each tick, which just adds tick-to-tick
        # noise and double-counts the braking pass's own constraint rather than finding real extra pace -
        # confirmed by A/B timing it both ways (test_drive.py), not just reasoned about.
        line_ks = _circ_interp(OPT_S, OPT_K, [me["s"] + p["d"] for p in ahead], TRACK_LEN)
        vmax = [corner_speed(k, gf, grip_use, wake) for k in line_ks]
        for i in range(len(vmax) - 2, -1, -1):
            vn = vmax[i + 1]
            g_av = mu * brake_use * (P["g"] + k_down * vn * vn)
            lat = vn * vn * abs(line_ks[i + 1])
            a_b = math.sqrt(max(g_av * g_av - lat * lat, 0.15 * g_av * g_av)) + k_drag * vn * vn
            vmax[i] = min(vmax[i], math.sqrt(vn * vn + 2 * a_b * ds_list[i]))
    else:
        vmax = [corner_speed(p["curvature"], gf, grip_use, wake) for p in ahead]
        for i in range(len(ahead) - 2, -1, -1):
            vn = vmax[i + 1]
            g_av = mu * brake_use * (P["g"] + k_down * vn * vn)
            lat = vn * vn * abs(ahead[i + 1]["curvature"])
            a_b = math.sqrt(max(g_av * g_av - lat * lat, 0.15 * g_av * g_av)) + k_drag * vn * vn
            vmax[i] = min(vmax[i], math.sqrt(vn * vn + 2 * a_b * (ahead[i + 1]["d"] - ahead[i]["d"])))
    lead = min(1.0, v * 0.12 / 10.0)
    target = vmax[0] + (vmax[1] - vmax[0]) * lead

    # ---------- racing line + traffic ----------
    look = max(12.0, min(48.0, 9.0 + 0.36 * v))
    i = min(len(ahead) - 2, int(look // 10))
    u = (look - ahead[i]["d"]) / 10.0
    pa, pb = ahead[i], ahead[i + 1]
    tx = pa["x"] + (pb["x"] - pa["x"]) * u
    ty = pa["y"] + (pb["y"] - pa["y"]) * u
    th = pa["heading"]
    if OPT_N is not None:
        offset = float(_circ_interp(OPT_S, OPT_N, [me["s"] + look], TRACK_LEN)[0])
    else:
        k_here = max((p["curvature"] for p in ahead[i:i + 4]), key=abs)
        offset = max(-5.0, min(5.0, k_here * LINE_GAIN))

    for o in state["cars"]:
        if o["in_pit"] or o["ghost"]:
            continue
        if 0 < o["rel_x"] < 40 and abs(o["rel_y"]) < 4.0:
            closing = v - o["speed"]
            if closing > -1:
                side = 1 if o["lateral_offset"] < 0 else -1
                offset = max(-5.5, min(5.5, o["lateral_offset"] + side * 4.2))
            if o["rel_x"] < 14 and abs(o["rel_y"]) < 2.4:
                target = min(target, o["speed"] - 1.0)

    tx += -math.sin(th) * offset
    ty += math.cos(th) * offset

    # ---------- pure pursuit steering ----------
    c, s = math.cos(me["heading"]), math.sin(me["heading"])
    dx, dy = tx - me["x"], ty - me["y"]
    fx = dx * c + dy * s
    fy = -dx * s + dy * c
    curv = 2 * fy / max(1.0, fx * fx + fy * fy)
    steer = math.atan(curv * P["wheelbase"]) / P["max_steer"]

    if abs(me["heading_error"]) > 1.3:
        target = min(target, 10.0)

    # ---------- pedals ----------
    if v < target - 0.8:
        throttle, brake = 1.0, 0.0
    elif v > target + 0.3:
        throttle, brake = 0.0, min(1.0, (v - target) / 2.0)
    else:
        throttle, brake = 0.5, 0.0
    grip = me["grip_now"]
    near_k = float(_circ_interp(OPT_S, OPT_K, [me["s"] + 10.0], TRACK_LEN)[0]) if OPT_K is not None else ahead[1]["curvature"]
    lat_need = v * v * abs(near_k)
    brake_cap = math.sqrt(max(0.0, grip * grip - lat_need * lat_need)) / (P["brake_limit"] * grip + 1e-6)
    brake = min(brake, brake_cap * 0.95)
    if me["sliding"]:
        steer += 0.08 * me["v_lat"]
        throttle, brake = min(throttle, 0.2), min(brake, 0.3)

    # ---------- DRS ----------
    horizon = max(60.0, v * 1.2)
    straight = all(abs(p["curvature"]) < 1 / 600 for p in ahead if p["d"] <= horizon)
    drs = 100 if brake == 0 and (in_quali or straight) else 0

    # ---------- ERS: harvest under braking; deploy, but save the per-lap budget for the
    # longest straight, and never deploy once the battery's thermal taper is about to bite ----------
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

    # ---------- brake bias: nudge away from whichever axle is hotter, so neither end cooks ----------
    wheels = me.get("wheels")
    brake_bias = 0.5
    if wheels:
        front_t = (wheels.get("fl", {}).get("temp", 0) + wheels.get("fr", {}).get("temp", 0)) / 2
        rear_t = (wheels.get("rl", {}).get("temp", 0) + wheels.get("rr", {}).get("temp", 0)) / 2
        brake_bias = max(0.35, min(0.65, 0.5 - BIAS_GAIN * (front_t - rear_t)))

    # ---------- strategy ----------
    pit_wear = 0.82 if TRACK_TYPE in TIGHT_TYPES else 0.65
    pit = (me["tyre_wear"] > pit_wear or me["damage"] > 0.45
           or _tyre_wrong_for_conditions(me["tyre"], weather))

    return {
        "throttle": throttle, "brake": brake, "steer": max(-1, min(1, steer)),
        "drs": drs, "ers": ers, "pit": pit, "tyre": tyre,
        "brake_bias": brake_bias, "manual_pit": False,
    }
