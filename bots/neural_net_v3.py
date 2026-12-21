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
# 95-256-96-3 tanh MLP with input skip, 49824 parameters (float16); sd1_256x96_e64
NET_SHAPE = (95, 256, 96, 3)
NET_B64 = (
    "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"
    "mzc+qAW4zLYKt4y0PLXJOJI1sCqwqRYv3rSKKp41CjYOM04uoT7tv+bAT7jfPclA1EDANSK2PbnxuU+517k8ue20eaYfMa+zqyr1"
    "tom0WKFgvadAn7fkPNG5NLy4t/Kre0KNNPEzJLXvsOW47KonqpAkdKEjtVqx06MUJLMy551lJ6i9ZQ7fLlW0CiC0Ls+yzzFXtbTA"
    "L8aUtXI6RCzJLzc/EczROce49y9/uE6z/zAgL7kxjjw8O4cxb7gNuEeu3yg2M3+spKRhLzw0yzQXMS+xVSnnqkS4bq0vNcOwNjNC"
    "NBQ/O7pSuLAsdDwOO5o1LzVaMTCueLgYtvK5R7gFuYi5nLb/OCoyLjfauWuz0TRSOMStNTBrrROwOBr8M6u7WLMNPQE8qi3oOKiv"
    "gDFlNPggOTKCPPercKHUMUwnjLl+u0YtGS53NXyooS/UOHA8HTMnwxC7ibIfrnzCKCjIwY68UDirOwi8zTS6soGvfq62KFW1frQC"
    "NOM55CiguPm2R7VMLvYsWzdgMe0y4jBSM+y1qjTCskaxVbZYLA6UT65dMEe/Erb9MWw75jjfpA6xM6rXsYKwcLEVr3orADJEtB2w"
    "pSnsOJ2yJLGQM0wsATgzsgq1ebe/sGuv57DIQrc6+LYDtEzCT78aOm61Z725QA8tf7kPoJeev7A1rj25rzLtLvg1NTFeLTU1ED+4"
    "P4nJBkwKvGA4JzgftYG0E7wORcFG1cfMxvo08bwAvNsxjztGQPO1nLfXuDC4MqoJN6M5IzgwNjOz4bQVsUIuDKQeLo6xH7Rwtn4u"
    "1rGhrkaTWD9ItPm9w71rvuW6EDabORY5CTW0JBQ3kziuN102tDVONRumuTHXslE4KiaMvJs1UTVtOFc4tDTYpKq1a8YROwyvXLYr"
    "tzg2sih6nn82d6cost5AKKmFpdY4qSlON7XFiq8xsQO6Ppm5sWY09TI6wnZADi9yQ7qutzEJNyS9djlVvF0+Yix0LmwwtbuzMzgw"
    "4zVcuve0mrDoqpKyESb/t8y0E7AaNGUx7jTonvqrNCxVNPCs2TM0MdCxIK/Uta40SrQ7teW63jgJOpw4VTTQL7UzD7RdsFevp6/f"
    "rg8pGrYhuB6hpTTaLKk2VjU+Nyi5PrLetQ64YbPypIFIvLcsrYg3nMHBOB1AHTPhuP1E7DQ4OCKmMzGDrKmlaa0lvq8pMzAEs6mp"
    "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"
    "3y4GNlI45T21OwY8fTV8tjW3ArjrNwYyW7DAssOzKK99LL4XUS4INyE8f68gsYy2eLhnOjI1AzThMBg2L6l0syO3mcK+vHu62r1+"
    "txK4DLLbNDQz6Cgvttk8jiJ4NE803ab9tHRBuB0xNNM42qkFsZyzBLgCQjq+tbSon/EyEUZ5KtOkicitrjU4vawkpMesTyAwseMk"
    "w51tsGkr47C3sHmp5S0FqU2uUqmWK56sYrF+JgMuyKrxqJSnLa75qCAu+Cl1pmaS87GWNRKx66joKNarMSEsLDwyqyUMpsouaaia"
    "oT8qcyudLdsmZLC+p/wnnzOYs7AdKDIBpQMsrqrUpp1FBS5drimtPDG1Lq0i/SgssEolmq8kJVcl85wALHGkabOltSUjTKzALJql"
    "3SWKplUmmbNpMsm+7jfptVw9C6kmqgBFdjQ4Ptwwxjh8Ngw0u7P8spUqgjQMpSy1/rQ9tRu1LLJ6MXs1DTTyswW4ZrXXsoG0/R37"
    "NmsyfqnJLS+0LK3hPkrAyTyuPNAh/rlZtzuvnjDgLpS0XCk7NVo2l62MswAphrKHNrusWDPPrrk18bD5MSCrNbo0K/s1qjYJvmm4"
    "XrrPtDs6WzxVsfW3Sy1RtckuDEHbqQksHDfspW24o0JtnfKw3zhwBLs0eDbaOEjA/kgAR3VCzS9ssn2wGzqUwTm6+rkzubiq7C79"
    "txc5+CjAOJo01zHmLSKpNK7LJCOqKSt8n64w5STqLqOnKKkSLToz3C/iK3AovLCvrTutCj0IvNQ46jgdOB00HzQRMiIwNTLbr/Su"
    "yDE4MDcwEbXytmes5aJ6NAUpSDDxOGO0ZbN5srmzCLBAo4mloz5TuTSwN7RhHLukmSurM7aspaUztLq5URh0LLssp63ftR2+eyCP"
    "FPqoOK5HMQkrVqlUwWJJAEGWv5awt7eItgWz7kiXwMQ/6kHetYSqEJ0XtsyrHrVWNRI2pDdBroS3wra7LlMuFTIaMAQ0Dp2CM1oy"
    "QjLlniwwIycULfMmZa2Tqr1Ayr3AvFc4UjZ0NFix9rDSK6ygRLbVtfyxbbTarWexFTP1MaazFBT+MZCoNr2ePB+zmTlotwqxwDEM"
    "MtQ5yLlxsi49ZS6HOTAoIajCMtUkKzRJPzmk+Kc8MpylhDTxPnajMbC2LiQiE7YMt0u/m0EBuBBEjTIDIV007zFgoRfInrc7tcG6"
    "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"
    "bjH9N4Y7UTbJsDy4+LW4tXzDHEOcPNo57jYRNCsyHDi+NYgziTclr2W1t7mLuWctHjyxuN4vCTYiOLY0czj2togvC7QxMFgzHTJl"
    "MiBAsLyRtnM/WrmZuquhfzemNIuyFLVtNkgn0p7wMyEwRagqwGsmIDLTtIUqdqm9NTy5TcGWPOHDjTFYuGO2cri5PT9Bhj7uKmky"
    "Ljy6MP2vUi1OsgG6SjGDtkuzP7VhtMK4m7hbtOW0DbMDLu2q2i7OrAo0O62nuCO0bjVUMQkwdi8rRSdDWbpRwge3WDl7OGg3VjMk"
    "MyEs3rYqthm4tBi/NG84fjX8tT+wux0Qr8u5LjxIvHCyXjlXtWq29y4BQOk2c7OarT4whSNdnJKlnqcOqcIxprWRpiopHa04po2y"
    "EbvRIwAu3Ku5KRAwWTRWvEvBqL7lPzXBhqduKOwoGzp9tea4sappu5Y01LU6tBQ42jJYuyGySDN+OK8yZLRNtpS3F64YNAk1yDbg"
    "LKept7FZpjA19y/4sjKxsScCrR+pKTsTuDw5R7XDuRq61rgDteO0+6eUszeg7yY5sNkuEjKTK+k1lzCjtOExZikorGq2BjbIMK8o"
    "xqZUKBmmN763Ovk87T05LYA+9p8Usb83UKijszKosSJtresznKL0tY1ADKY7L6Y53ioctoUzgjc4SzjHiLEgOt6kFydQNUO9hkTC"
    "sJo65DhqsPewd7HkrlwQKjWUOCk3DjU+sTO3crRINVw4ZCkzoMimOaBWtdytu7D0rzuuaq1aqG6mFjB4JuTChENgNPs26rZ6t0K1"
    "QbNxtOO08KmapiU3yzQ5NaEwGS5RrwclljCms7+iQjTcujcpRrfRsSU1BjHZLMVBCDRQNnQ0a7jvtkYtpyaQpcgw4KlLPDcZ5yUU"
    "Mjgj7KyZQl6gAya8OOQl6bDsILSyvEJcRzy49rnyNCy+GTf7xplAZbAutFDALiMpMBS3hq9JtKG5GDgysNW4ArUKNt44rjfkrTO4"
    "gLVLqB8yIzgHMTioB7E/sloo0iKzq0eu2SaEvhlCwC5Yva3AobThO7Y4ySICqoQsAjOZqtyo4ioWpZMwmis8sEkruyI2sB+z/Ljq"
    "NlAxvTqbNBWyc65nwd4xJ7j1rpesOTnXpJE0qTO+o0KzCjaIpEwlAjSCKDkizTmsnWwwGy3lH8GpKi/QJoTABcXIQMU+0actMmcw"
    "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"
    "GTgPNV44hLQIJw2luLXhoaE4P7eiqBqtwbVoJi+0KUBCK4gbJjFLpI6t0zHJsIK3h0DJvh+6MaSpsTs3v0Clw280uLa0P/g2vzjv"
    "Nzc2VrRZuKY0NbCfNVE0kTd9MTQ4vRzbseO0eK+SLDY5WTgZsUq5ObfjuWAxAzbXL9Qv9TQXtNs8nj9cP4Q+hTwiN1a29bc7uAe2"
    "mLezs5yxsy1IOjqkzDEFtN+4BacxrE8wF7gZsJ6wkChINL4vXj6mPKA33jiYrPI5R6ytsPwzDjAeN+ZFtisNNuM0Kq59OTq2ng+m"
    "MmwqcCdtpDq6armHxeRGCEIFOHmsjz6+svxAokxDvfm5UTRHuvQn2TfotEi0rb6aLSAzVipUrmYyxLH4M+Mqf6I8lKet6qfJKXqm"
    "BjWWLGGvL6yeKAwslbB4tLYo8Lz7Oo8v0bK7thSwwSUVL+QvfjQsGiewezNeMiGx667hLB+dKLW+Mtc1Cjt+srQ1pbc+reUdlKSf"
    "sQk/mboPs7wsUT7JRAM1Hse8JMKtBi6eudOoqTVdrLsmTrX4vqkkKjFSpDCgNrU7L16250A9RBHIzzzdM9s4zTWYLZTI9Tw5u72w"
    "pTjKt369ILJUN1I+9Ta3rLO247KsMDczyy4zs1u5jbV9s5MpcrHeLFiuTjA9NF84OzaXNK4xaKsxQSa8IjwzPJk4yr7outy3Ny+9"
    "N5gyvjFzL4o02qeTt4K43bBZsXm1iLTOMDO2SDJntIc1wLRGMoEsLTE6NVa6mbXONw+7xboFLKE2yzK6pU4jACrBJMYvO7EQJHEt"
    "7cD9oXaserONpu+YvrR5uNU+JLF9x3E/xS+dNl2lPjqTMPa0XyNVPq+4irA1Hywp2jAmNOiuEy/zMG8tQSs4MCgkdS1kLKstMx46"
    "LO4xN6EBKsQtlrBQs6sutKfEq9WqeryKNLunna6IsSKrdCx5suusNbI/LAMw+zTEMF0uOq+iqOEwqbPUMDGbey4Xs3EyBazwMqEp"
    "5rBzrNgl5zmuPt4/AEDTN542haHHtUys4KGPKg6u/aVQpLediyREp10z+CM9pxiu4R/4Kt4zJy5tRSrGBMWxtNesezJytAu7EELB"
    "u8u5uMAEPs6w87aJN6YzGLANOBSxbbRxtAukjDG/MmoqYK6wsQawNLWJtfAofTQPNBSs+y8tNAAobjHQoe7Ck0GVPKM61rgttGIq"
    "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"
    "xj3iOFI5pzkLOWS9XDVyuTi5Krjmrp02YC2QrvuqCC/6qmS0ibZ5tfS35i0MNWA4IKQxrcqt9TIetnHAZR+mLsi1FDM1uZDCUStX"
    "rXEvUa2jOaKvE7M9NRSys7wCPwc0HjQPNkm0bsT0OHC53cE1LpC2DriPtt80ITqPvhqsnTnDONY2di30I9KlPZ1yM+IxwC0KqCQQ"
    "26wLNjI4FKuwm3g0YyywK+/En8Khvyu0Kj06PUI7wDcDNXM09bBGlsMwIjOQsV8ySjhFs12zvLQmK3+xursFOAU4JzeYttS2UCrF"
    "Nwe2FUBaPCw7BiGMrocqli7Mqk2o3K2npMCn9zLoqKgni7AOup8oHqv+pfSl0zHZsiSotCglPE9B4r5nNddDuK0TOKdJgDS2tTXE"
    "6zLNMEq8ezp9rbi5HLgXuD6wqSw7NYkyRi9Qp3ixOLXfp2y2oK2rrhgwjS/TMjQ16rA6rX+x36AsQDs+iD0rOxo4EjFCsrgr9zFR"
    "NXw0PrAzKm4qPDLtqxKoX6+vqJMyVjLqqD2v8bQPKm8wPzaVNCYsjq32Q3e8IroSsAU3bzlIqcyoZTOwrOwuQLQ/K62qwSAOsJyu"
    "eT4/K0OtXybHK7M2gSxMtBk3eje6MJfA0bscOOUumEJXzGc4L7p7w1s1mrhFrF2pajoGPje1ezTTsQO4bLe1rAg45TJiuOG3kbPQ"
    "sXOyVLPDryEzsjIyMWw0ozMfMYypWr2kPMku4axLwDGwbD5kOic4RzBmMAc0r7eIsAe0DhxvLNAwMLRosRCskrA6Mae4EjUsrK2z"
    "6LT2MAM1bMXgOyi4/rSiNTi88CTBuca2cjDTOPQzr6zcMW62lig/t+TAbqd2rS+xuC9rN+Y8BDy2PPnGJEWKOK8vWblIoYC/UUYq"
    "qqStv8A0u7W0ubYFNV80mTrGNLsvl634MRys5LN9rxut+SuBNQE0Jy6Os0Sw6SrwMrgz6SMbJ8GoXyoItPdEckJiPxgyJL3JtOMi"
    "ni7+tX62wrAEJbIxozKWqe6tK7F5rAor2CI7sI81SjTctKCz4SumMg+lGCyxpfM89zLVL5I0i7f2NrUkK55oNpgi97S3tAkmiqXl"
    "MIShuC4dubye7KkjrzGfdC9/s6ar5jz/MSLANLm6tRgp0LFVwNO4QTzyMaVC2K0Qtzu7u7RsOGc+Jj1ZtKG4QbZLrkc2pDg9OM80"
    "8DRrGGW1WarvqiO1mLDxOMesujAlNeivtLP+vojD+cM5w4XBob56G7E3OziDOKYxrzVWObEqva0DNIs5s7fPMR259zHKNgq8G7S0"
    "Nfg4mDLJrWyyTqx1Pko4TTpOulk1NLXQsTs1BLLjHkM5qrqSpuivNrWjGJA0Pr7QLBmzMLI/rsywPyBcL10lBLi0R2i1sLQrs/4x"
    "7K54QouiHT80uyO63CywNfi0lK79OKk0qTT4MqUxKzHsFBgyyDAzNXwvhLSUtvq015vOpLI10TNJNXguj6+0NjmkpcDTwEBD3T5y"
    "NVOv1rnyuuy4abYtMZgrfzM3MuwvpLdgtAila5XHNGi5ly5TPWu/ZDQFvJkpTTaPNcczBrowOx40bDVZrY2y8aFVsZIqwCUPsw23"
    "wiUfqYMmQ6cssPS1MiS6qCEnp5YYKFax9i3qNp3J9DFOstc4/zvxqUZAJkLTzGo4TUBIszWq1SzCtTEyYrWgsvUtizSrLkY0SzX7"
    "N2arcbXLsAuzTbESKV2sQLcLs2o3GzHYMhAzh6ZANETFHMLRN6FACT0+L3i6RbWrrzyxdTJMNyk0ijOCtJK2jKhCMFG0zLChMM22"
    "VTwsvhE9Gy8bvbaqeTczOGK8ZrwbL3izdKz5ozueZaeIq+Yn5rXuurcmf6fzHcgY2jEwwGkk9S+TtUioATEVrKurTEiaRH0zAsLc"
    "Lho4PLRxsKNAR7s9PfY/WrDSmlm+D7WfuUS8k7DGMlKx27Z4nlsuXDPXHkSro7IVGDW18qnPrY+nzCc+MmUuzDRZMikr+yNTw1A6"
    "MkG8NC6957wDunGwT7jTtAu1nzAuMD+qMyQTNj+0ZrOwtau09TVAtcA+26+iNp24ubLrqvKznK7lw/+3lrU0N1Onib4Gp2Qx87Li"
    "r6azNcCApawlq6lvr5OxBsEgJh4wdrTlNi2tfjhZrg25ELHiQHPDkjbNsyUytz29vWG2wT23uks4rzYrtHo9C0S6PQS4UTCvLQcs"
    "gLIns1WsvSx8Nb2yPKyPrrs1Jqzxsv61Di0eODGrHi7/oRyrY7QBO042O6TYsKay3LGUMn0oi7LVpVc1GTg6OFM3MTSpLYK66zE8"
    "sucxJqx8rVG1Y7AjrT831jRKNGAw+7nwOgk98zuttEs2oDDgPNyz8iWGNvVBviOHMYw1X6yzvvbFYLKer4s5iTEsPOi1wC5ivchK"
    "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"
    "cLCMHqEnrLIWHGIu1LBStaOxR7VeNkkxpKXDoKo48iQ2nEMoZTJuLLSoY6xDqHFEWjjoObM5kzJIOJIDdzXWJqinK7IgMxkdoTXe"
    "rGQjuroIwd8sYDHXNaseEbcir2Ey+bmdOYJCBbnKJ4I1RDCfuMzAlLyVPflAaq8dm4q2ibl0Ly+7KzBVKMusFyRYtpGtYyXvNQgx"
    "FTENtdMucrCpLyGufSeyMeKw4RbhLBUuQirMNEw2+LZdsrQ0sjTNsBkpfycRtEew0yoWNiceqLdpsYMyWKqXM5W0vKxfJUepXDW+"
    "tBqlpa6UsN6neqYtqjc/BEFQQhu+Uz2IMvc0CTSwqSo3mzsBqnWy6qXSnok2lbqwpD8uI7QPpWfDjrvQvAk+rUuzwbMxQzarMHU0"
    "ozNiRPDLZ0AFPZ82nCoENlQlLLZXvU+5J7AzLB810jRAN8w2VTQtNI018TWLMmIniLXztEydEDc2Msi2D7IHrJ0x78PmtxO9Bj88"
    "OwApLbaBsDCmsCpAqGslfTTFMvwz0DDOrPG65TloMY8spLV1PFq50zTFppK3Hi7hLcSdv70HP6mwwL6TMxi2fa3Asx2xSCUlNJk9"
    "aarDo64wrCFrNUm2SxvukBOzsyadMOa3ULyKP1G/ZTgrRemtGjUpNJg83EXuQfHCO7pnrk68nbrlPpaquML3OlmsC7lhtlIdMjlu"
    "OVYzK7D6tdWsiSBKNmQxAy1wMF+QsS51JXQxva3urOk4t7pnuqi5bjVDraOzerOOtIi4Jy7YNn44Ap/orE+umrYxs3kzRbi/NYiu"
    "bTnBIbwylbMmHP2ltyaXrnm/27VFtCs37TxtRUu7actlOsKpJTmhRI8jbTRkMVQgRDjGSGCsJ7flMpEuW73Jr7C8IEPhvdzDFr1S"
    "sb+k+DizsVJKYzljNcu0li1xMjQ0IzCHtBi34jH4sRWxc6hsrZmnpTD3MF4xAqQnMNms0660KZCsKzDzMCI0VLA3sBssXDE+NpGk"
    "hze7NmysA6+yJSOvlLS/s7KtbbOks0W0rKyYsYEs/zATMxIsm6zitCG0Z7M5sLq0F6/VNNczZzSOsnM42kCQQOornDUfKA2mfBzG"
    "mxAmBzY6JP4vUSwiqCqkYzgtFIoqKy0Pn00wf6AENNM5PsnpxSg4EDY1PkKliUACM6K02j02uLSvYTODNCq0ZLiEtZsyzJ74kQW1"
    "DbUurZ2zr69btDWvky+sqRyhIrJvNFM2gy4uKNwuDCuytEMobsKdPb4tf6ytuX+4RLkrtdawQ6CbMuEskLAys8Cz9LDTrqk2U7BE"
    "sSc3IoF3sVWxTzb8HLAvrjBvqZkuYTUPtdK307qXuhLBkDGONqu4lDQ0MbC94qHUobm0G6luOxuy16n3I4a5ZKqEJLY4UT0Iwj08"
    "FkJhMt+0TrSosXa8DkuHtdu8MMNvMx+4oTKdOtWvQrK8t4qsdyjbNuAfkbI9LYQyEDOHNqIx/SwGMPo0nK3jM/Yp4LDOqIUlPTIw"
    "L049ksGeskg5nzilLdC2MbU2skEsLqpWNBq1Ma5mrBCuizC3Kn4xObErsoitnrh4N+6xQjd5uMmsKCyUMji75LXcvl/BlTKTuYsW"
    "AbDrtEotbjUXMqCk5qpksc4hsjISvyebXLHJttch2ypusoQ4zkeQQZzFMkEIOdmwPDXuv1C+NCUuvlXG9iicvI26oblmP7q0uZz5"
    "t463t7SNLzIu0yrWJocoNjTzJKOyD7YHMt8xyzKMp6etqTM8phSw/7VXN5iblq+KM2yraKx5sYMkgTDboxGwzLjZtAMeAjRhMfMt"
    "BKf5rhauFy0IOHMzBi5MKdMwirF7HtkwpKW3PW482z1PPg06+LV8rZypgrZwK+g3i8AuKEupF7ofKtM2NriDnn8y5LV4m+U26zmK"
    "OVw+e78/u4zAcLUtuUk5YjbGyAS43z1lSQczujzKOHw1T7wFwKI4L6wCtrCzByuqrj01fi0IMGK0/LOQt6mtgbB6sQC11axsK4Ew"
    "pDB0tDI2bLTIPas7tjgsvOe5Urb/Mcms6LNpOEk5cSWVM9+xYK0/qFS1hix1sK42lrcXPqq8SDX8uHS2gqwlo9Yvs73uPBo6nDp7"
    "OOA9ZqQpMPky1alILhUyq6aOsh8voSb3urXEICfrreMYQijatM+/G79QQS5FtJYitmG4lrdjuei96EYINZixI75HLWG5P7o5sSs3"
    "zS42OM+0TbeDscS0Q7iNtb+1CrDvsg21/LcGtYe4D7ZTrLAmpbTgN6s0UzEZMgVFFUAIQgbA8L2QvRu4KbYwo8Y0bzf4Mb8yxh2R"
    "M30xKLKUMLO0MLXrsZuwsTX8uS+3K7n0OEI1di+9qqy7pjo4OHy5XCmwMU6br7JFMZqkJTR+uUOevCmJtR8JhLattXkhJSs0Mm0g"
    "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"
    "u7Y3uKK3zCQzNIw0UTT2qVWyQKszsaYsgC4QNB83jTS8LoUwoJdpMW6qwLQjKblBDsJrwQM5HD5VPJs3UCQSrL0qiLKSrNS2G7Wv"
    "tkS1sa6oMdixKS4cNO6sZsAdQUizwz+YuTaziqSDLhfBYDIVOjw8GyAVtEinDrH+qmIj7K5ytscl4q3YqVwfEzfKMwCkHK+KsOak"
    "tqvdsbQtSzhbvsJGkTh2ODSrBzX5PZNLAszCPVTCRKlZtGS3dTFTMVa4WrU2rQAwNzGQrKmyATCfLFYwyjLrLD0ywTBENIc07Sdn"
    "HTks6rE2sjQp4CvJsjo4BbQNtZYuhq/2Ju8nzbBKrd2eJa3GtVWvfa1etEQw1bDuNX8xTrCisDu0qjixnuozUyRdJ+6sF6GJLqO9"
    "n8DjwNWYhLZSJyMwzKnRp+u0arc4JFguPi06JBq1FcFjKEutkrEEph+xaKcTqUo/L8PXr8XEhbpaPCS6tLRUyJo7nDqSQUC5na5x"
    "vsqxgCmENyw4AadIuLK50KqIKCcxdaMlMTSuhjKBtJUg3jVdNqIvLac8M78rBTRurCguPLqVQGW9KCQCNYs1bLj6sPU1xTW6Ktms"
    "oLSJtLy2bbYgtjw3VCW/tBmwRJhXtLO4YbDJMJWlq6voqBGkh0bTscw2ZaiWNfu7g67wKygkbLjjOU051qhJtJKwV6qls4mtGqeN"
    "LEI1LqSRuAwxWi9bP9pAgsFFPSM2Ljj8LMq5WcaANLe5XjnENHK067XypJA29zn3OmQ4ACfTtIy08JyQtMG3t7cdtf+0Eq7AtKy0"
    "ZrVDuVGutK0iIMy4nrDlrtW7XT4wN2o6cUNXKA2+GMBgv2+9iruTuC8zpTfDOec7ZTdmsEg0vjjhMKYosDuuMQm+tLVEsdk1TTi9"
    "Mw0/A7y1NFi2jjDVKh6mijGtn7qo3LcguEsel6c9MhSpBLFVuTclYJiArsWdWTChJ68eWrGitD85EkFMNHI+HjLTPF3JdjMPNdXC"
    "srtgMyk5/La6tDm3Ybv9N1M3wB1ssnwxI7H1q7q4pbQSsqEs4SE6KwiscLVCsd8sGq8+MIiwkTDPxJk1PkDYOJu1vbArNWk5uzZN"
    "KGgoFy6MNZg0jTThLx8xsbKNKJqwiDRiskg1V7yDNsSySjUHNC8xzp+EPzCt/ra1u6QyarmMqNuyg7bkLLE0MMH8pk4nyLeRqv0w"
    "7r4BqDuxXLXnHsQ3FEA4QADFkENzyKQ5CDk8uECjt7Pxya81B7s/Rom4q6npn+G3QqY1N6C6L7XFsmgsFi9lLJsrIA/MtBauFR0H"
    "Ff+r4jL2MYUt6zIONkgvgjCsqnEs6L+AOpe7TrcutoGzHyt8NLc0gzAisPoowyvRLX6xTrMXsp2l/K2psOssFLGmNbI3ODPOqayx"
    "nLIOIZIurrxzMr85rTvWNDs1gSGrJfGs6xt5tAGyj6BfHpgygqjcLui5TqN2pTWtHSxmLBC0ejMDv0e5+USjOBS46DDiMy3AHcSi"
    "NOAx7Kjgv4Oyfa+tpRQsfMF5N8Qyu7X+t4SxyTVBOTA2RixusdStTiN6tZmuG7OxsfIutbCrrLsp/DNBr6W8yq6jPTk8Bry4uX+7"
    "d7G/LmA1jzLGNrc1qy2pNRywNbaYMrk0QLTdswYwWTmtu8Y30rqGsLw1MKgKmERCybpxPbs3HrniwDovozaNtWqhBCh6OsGofq0M"
    "MWgWx6pJNGmZrC0JKZgk2KM8sCM4R8PEvNm6MChZOlPDBjgEulNJpCgZty3DaTNCuaM61DZDtyDI2LYMt4ux9avhMZk2HTfzMzC0"
    "AakvKH6hzy3KMqwzrjMrNpyyWLefLsautLLJwMy88bg/siixYDAyNX0yZSbSsCMvqSqgr1MtDTMaJX4yNatFtnmxB5kVNMw3EzCc"
    "M7WtXzQ2pkcsObGIyEE8j7rGu3esVT3uL1Kw5zOsqmsxoT6SrNetmS2LKju2NEJzLECqejj7HuaqBbQ8Nom8DL3sMVM+izb1NFet"
    "fjueSzg6wTzrQCQ7h5iXtKgyrzFxKlW3PTV1NFQ14DeXOB+wWTWnr8WjzLBUNeYwvDQssUwpdTL7LVcgC5vdMVut0sPDvblBFjA9"
    "t4a0S7T2MkQgsDAEqnSsVTLDNLixCrgYtMQrcymHLke1fTHePGy9nDqDvdM1/i+3Mg0yV0D2rpcxBzKoquiziSVuLeOq2iUhsBo7"
    "+yOXrQA0I6WMKvQ//6BXIFc0CaENsD+8gr6SwNO+n0EpN4ix5RyjNQNAF8O9RfvH17nqOL+6K732ubA8JjDjPmc8BTh8Kje0ybhW"
    "tCu2KLXeLYQsoKkZMRix/bnyvGm6CjyMMDMxsLB+uEm6Lr50upA/Hjhju5+6w7pquGG5e7pWt8e0/LevtAO8vLiIOlwq5rXbtgQ4"
    "wjjTszo6GDERvXe0PrK7Mhu/AsIyvTW2C7e/O9Moey/dN/gu8ruiPfwshi9UOZAqoCx+KxskPjOfrxi11CxZpI2zDTYvvjfB9sQi"
    "MIi24qOFNP668sQuQd9FEymEst+0arojsPM0zr6euuS2GKyqrVovbjRSOKM4KjH8s0Gr+7O2rWmwljQxLM6whrDNtWY2WbJ0wte/"
    "Hb3mtgA02LBeuP66H7JuNb0xGqcCL56tozS0ss+sE6xROMw2JLn1MkIycTUFNHIqVbFYKYunn7NnxDY4+6XouxI6mTG0q5mx87Rk"
    "qLM3lrR4rhOup7NCMUcx18Awqayo9LXXJO4+cbBGPHKxT7o1Qo4wTLZTO52y6DmTP0283TzdQR65irOkKwQ1LbQJursvaDEjNg+c"
    "Ki+zLTmtnikHKgu04KzstvG1oq1WMAo5jTWLtYMqTSzUK8Wt0D2ns9I9VKY0uSO8BbfsMLQwTCH5NQs0gTPEJgSsJ7SJuIKnOTTq"
    "Lci1rDNVtdy2uy4IrDA0pDCslgqtvTkIth+8dbpoNEqz+hk4KyKvo6BqNmm4PRrPM3K2labVOM0/aapCqO+tYSZ3MIStvz3PvgW1"
    "vEd7wAW0tkMUOFJE9LYjuGg5qz44PJMvRDgut341pTjpMnKx6LIQrYiwO65XLJu0AJsIsRouJSYhrROyoLg/Mq80yzGxNcEx8aj3"
    "MHY5OjbUJju1BjQCMEgpi7Tyr3m0TbVSLw+Wma3VNLc0+zVOt2K1b7AdLaO0nLGft2C1CjJALbMxFTDAoMS6IcCcwCTAELz2vjEt"
    "4TX1smAsC7cEPbwn/DbYNHgkgrSbve0QaCEBqLcoFa72mqy4wELtv3C8X779ujjA37JZwA1Kt7vJtJS3ODXRrlYx4TB6KESxfLwW"
    "KxE7TzrZMdOolrmVtRgo9ihiIrg0YC9pNXU0Ey7TuBe2jTERKVapD63xMGo3tr/xN1E4QTwyNv+zc60xKlO297cFtlkphi6gNd+z"
    "uTjktSimSzCiMey+PjuXuC88DC7lstSwySxxuyMyyzG8Pni8A8JbJyA5sLbUL/y39TZwK0sv5DP7IS44SaBJpWOzMLW+FyAw9jmn"
    "slTEu8WrvRlAgrMkOpsxLTk6SMo61LNmvSc+gq9QtvI5CDN7Nzms6zI1NhY3Aa0Zt3G4rS2xKf02by07r9CwaK+irjGxSTBRLFk0"
    "UJKiMW0oyD6zwhu9cbhBP486Qi0otxqjia9vJmCr0TL2M8eth7SYIu2x3a9OK6e0FS2Ju/E5SLexN720jLVDryUyNEETLAevSrB7"
    "KUM8ZxhVsnw0djElpkm0pxZgsC6xNCBCOCS0C6RLKEW1Kh+6s0i3VbTCQODJb0AgwVwvYr5bOUg9tCuNO2o860GTvDUtv737uU06"
    "R0LkPNQxPzEBMpg6rTw1PiQ+BD0sOnI3EzgpnkkmqC10NmgmOb+qvlerfrJdLjpCzT+ePYY6ojnSOqk39jY6sEAr3auwtme8eLyB"
    "utu5LbsvuF206Dv8M2kzGLahtSK4GpoIKW0wHy9tJrNKeTfJuDErJDsZPbyta7RAGJ6vbjbxwB2hD7ciuoMukL5Dw1uzRjmuOVw0"
    "C52BtgvAT7StPY9GXkAYOMCwrjChPAvIwzlyv+W4aq8nvHS8irTXOkk+Sylztf2upy0SOIGsBLFPsYe26rQRtdsuJDgvNC2xYDbo"
    "OrO4xbypMv00VDRyMIO9uMGjwmbCUsGgwJG+VLyHtlE2RzxyOmgzrLWosHkweisKOMss7Lf8tnu3OqwhN6k4VzZZqdKxNrcpPx24"
    "d7SUuZSys7OZMbiKBK+4qQW4DEEEsBIxrjXpMyO5PTkeqCwzrT0sOBg7KTKNNSS1vrNNMaXAsrfGPTBBFDrrzQuxrjU1QWItejTQ"
    "N2K/163buqs2v7iotRs0DC9cL0wp7Sx+MkogZrGwsOGxkbLatLyg/DSwMCclehz5Ky2w66/qvX0vXzgvNf8gNiUFDS0qKK2Opfcs"
    "CTC9rDiwYbFeM8MryrB3quSyVzWbOEKsoq3XtWW0ITGCL4AxLcaBwZXBPsNPvQjKH75hOEu45D79qHW0tS24Mje0W6xXvo+/y6tr"
    "rmk6mB19szqwGTFGOMbMPsTSQjk6IMA6NgO58M9+wiRCYUWPvJ+05Tuxu7u2vCHGN4g1IjKXqOCzTrOSuHe1XTBTNAUxvrNOlpkq"
    "Ia5fKlW2ebPnsjg2hyRcrr07fTZmO0szILJ8uHK0fSZpM6OkwTF2NTEznDdfNvc2jS9XtqO1Y7QULs8soq1ONMAtujY9qTUv5629"
    "tsO/uDerNvU05jaRQOgwbbOIKGWtDa3APlCpbDByNaMcLKTevD2uFTPnsVkt7TU6thm3M0BPP0NIwjFhuQQ8xC3sPeHHdT+nuj7G"
    "cynIMJIyv7CrNDOoSLk8tSm2JqxKKEOSGDXxOLI5bTieMQkY4SgVMxKvTrlsuh85cbRtuJi4UrIgOL46aDr3Ne4yaLK/ts64VbXP"
    "tjOzaas/MSivkjIlNUGw/7aZIsw4BTnXrFE4rTeBrPC2m7WLqRWzJbijPOW83ELLP8O2+DyfsPE28zT1KUmoxkD/qrc1WTZ1p9Yt"
    "YUb0qlExITwBqOm0HbU4OMogk76QQuFAfDJCsziyDDw9zMjIvj9RQuG4KimkMv2icKx7uA+60rpxuIcxly52ND6pi7H8tWwkbzFL"
    "KfOdsjCFpP0owK0XKmiyPrAAMa2uJDxcOy29IcABPKw4pDRqNpE0dDQ3KJC0M7EKnD4kIzGyMEO1FjQEMRyyiCgav+9BDb5mLFM6"
    "LKkbtPayiEEVsAW4Ar4bPc47KqX2tj2zgq2TL7A5GJkXJdEpTiYKLM49YygZKyQsr6LwHGS4lre3Qxu/qr9puwo4YsA+Omu81cYr"
    "unEzM0mruRs3mLSZvv8zEUhJt2m4bipWpkC3v7oEuTgvrDcKOCK0B7iAsdidM7GoqnCxm7uVK1+447AZj4G42TIkNjE6KLmYvRW8"
    "tbdMNKOwwq/hsiC0MDSNsPauS7h6tUs3SDkVMR8nZjvuOoiwraz6tHm1cLMstkI4/b4luQy4my2YwNykLLUkuGKwjrTgvPeNeTNb"
    "sg+mSjkUwfqtcrURuLMsQzjANHy06yhBJGrIHEAgsAS9wjXcKCLIVLorOEPHPEHOqoMw2zpoM6JAuirwtM+1bjFdNS0smrFEsjWm"
    "SC+3JOsssTI5NF+kRqb5rgKwC6omrUYvr6OeNmW9ITZZNtspo6w/s/EuDDIlGzWvDK2+pq603bTIJ9cuQS/yKbUtLbQXL1EugaSd"
    "MSCwjazzsbiwwLAvrjtAVTmatlO4BrkmJFExZS2hGz6yeCwcoKcqbTHEDwgsKzERHSQqJK2Jo5osPrjFtG62abwyODA+8a+BQNOw"
    "3r2MSPbH2TMwvHK2ni1ft1atj7FbuOOiHDSJKCkxerDFMXOw9LHur1effKhUqH2wlyvLsfQgFrEHLr8vqKLZMn2qYzz9vv01YjhO"
    "PP87biw3sXu3IbGMMgCyYCBqrJSpvDT/MkCwECb4KKmzFzDIt7wo3bZwM40yvaQvKRoxG0F3Ockuc70/Ndm1L6+KNM2xZx/LNvy5"
    "pxtzrOm16afUL1M59p99J1woaaMxOIM2Vz0LwLa+iUWDwWizXsB1OLE+JkDNpmC7FL6CKQWsBTnTOX84QECbtuG50bkUtn6tfTUF"
    "Ntgu+jN2qRy147WgMYWu5i1wJgu3nKFZNo+wJ7HwKss/i7f3N785VjtqOos5AznMMhE20S2UqaAiMDhqpeyuG7h2uBoveC17LBss"
    "XjVONa229bEwq96vdawftqq7Nr6avh0u0SMMrUGvPy5NL6AtZ7Glxm2rty8PueQbo7wAxrWqajDisMopeBboOyk18bV7PUBGCjyZ"
    "pi0tFS5NMtvDOSqpNRBGjMR2NMuoBbTLsNuw1y2urbKcfS+VLlokCKpqsPSvPCpRLZ+mPx51rZkt/ifPr8sfVC2iL+Krohx9sy00"
    "irRgrYS0CS4TNUOwPS4CNDivjyh0qUeyNCxnLOEnAithsJSxfjCDpR8q4iwQrjOxfjAdsrYGJCnvNkLAnjmgNYYUiLA4oqgtD6yG"
    "DTCupbaKI2OnXqy8ncUi4zReG6oiYx2LBKAhM7hiLrw8xjl4xWumFDqJNhW0zbQgzCG6VLhsPns0rrs0vIw0fzy0rc23tjHBOMc5"
    "SzZwMoSfnSyyrwQ0oDTLNWEy5zRQobesN7bdMFWyrTAdOVGq3LgMwC0/TT5gPB85ijaGJoSslalPMEwrarCILJ4sDy/PpPyzYDkx"
    "t2C6+zJ3sU86Xq2zsWewPavEMQYuRjwFwB28m8BDnGc4jh/5svIs/ST5MwnAA7AnINS0jSsJOb/EZyRisjm8yqQStkK4nzhjNgG6"
    "mMaQPSC+6jpHvFfEe0ggwgA+OkCzshmp+DhhOFY2nkaUt1Ug064CrZKtfLFcs92wirIiuDow1rT5Lb+3Krf3tlczMS0OMV80x6z9"
    "pOk+3bzILEe1lLlns9ssmDHosV2zZSU6LtQq8zSfr981nxxvtFq3aqx0J/8sjbaxOFsp7qcwtA2ws7J/s75ACydAN34l0DdOQbGs"
    "fLfyNfEzJjRbQeKhrbXhNGqlUTMdSOQYVDBbPI4j96mWlz+qli8xuFy8yzrcMDc9QyuWsBy87T4wMF25k6mJOaA7ercgt7e9PzVD"
    "MLYrJrQ2K70ytrCbNMqrxi8ApyQw2yf/Nxk17CV7oqg5/rHOtxa15LKdtyGxIjMKOfkrQTBOtdi2erQ7sBu2gKk0KaesGrRluBuz"
    "+7UqNJo44zEcNKE4dDGPrnoy3y2YsEyqiCUaxBY01q58uTtB1EgBuAvNVbRbN8o14zwYr1su9zFpJ+46Q7Z0o/Ynkbf3nzeym6qj"
    "MpG5205OrHU7SDJnoeouyrVPUIu+Yzi4uSgsxbHHtMM2IbOUvC8wsSrNpw8xizNtLoCxrrAOMoox7BqcLkWs9jBLMGGtLyyzMYWr"
    "NSUKKiglhrYgLAmzJKT+r1wieSgLLvCvg6xkIGsmnbEBtO6r4axdr/4xw6c5qAGuGynirYEyLacHss+qLamJMOQvwD12vlDBK8DQ"
    "NEa5fSTasHG0BiheL6wwCqJprlghlh4qsI2sgiNOFXQsYyHjLw80gTJSNPgsnj39vzS5vTR3L2E7Y8sdN6O4wUEvOjax+qu7tFg2"
    "YzhGsxQrvqzntae16ilgMrwwS7Ext/21jbRrJRAxfikLrvKwuCQ9NbE0aDVcKd89HLfOOdwkrLces12hcK9PMIwggKbrsYKvYTcE"
    "LKAmfChpLV6xd7ZwttEmpS5MtcK02LQcsgk0TDEtLTXB0zG1tK643Ku/rgct3ahkryUqdjjDO2Gk5bD9riIofSiWwAyg7qS2sQEm"
    "brPuvMq847y3xIQ6pzHYrfMwubcjPRbKHDXyuFvCJDwxJAIxjzcZs0Onq6gpM1I46jJUq2KwvrDdsKixIzH7pNEwNC1XsOe0LbJ3"
    "tNIu5rZnsG8b0xqKwBY5EChlNik4EjcApCk0nDZ3KFQ0rjGWL4kxPjbvNcEwfLl8OGEzIasEqLA2orJmNkwlr5gbqdor1a7mvyg9"
    "rrRDt8Kw9DpcqJ2bLDR1LfIwTDjrJdSqh6UfpPqyXjptJMUyszRfKNWyDzm7Puu+jbu6QcshXLvvvhipJMF9qfbAYUGWu9WxrDMX"
    "Oaw2ebbkRewul5//smKwLas4obi0UzFvMSg0+rKWsFW2vrXtsCUfUaauNxiwESfhq7gq2UD9vQMxQjVSOzU6RTbDqUk0xbC7JNkt"
    "byuZMh0vGy38NfWy4adKpkk0K7IiuTI5ILqas3WozyBaMhko6zqVLWC6e7mTrH86UKlGq5M1XqQuNRO69afALe2vTK7cOj646aNX"
    "KGe4aS6MqOEyn49iOI+zEkZfua60MUMwvE0wVD24s7+5/sZiuzKxekBwQmvAwMCzMQo1vjsbPBM9gj3RPVU6KDrOlnGyrrqPuO6t"
    "bTWjOHU3rDU7tv6v2zkpMgS8szs8PSFANkHmQRVCekG8QBE/uDgkJIq4tbm9tq+4frjvOGW4RDGUNN61uLV5snata7AHqwcw5DKg"
    "NjC9aj78sRE8RT/aQ1otxLDGOhQ0Xjl0Pa0pcjiKN+S4lrYIQ8EsMrZBNFaz7DjguI24EzgBPP44OSu4M9g7iCPnuow4ljbSMSg+"
    "vTYaLgaw8LVpJqIxv7SHMeoqQjSFMlcwIyrAq8eo/65gqwOhX69HLY4u/CZSrnEfvS/Mr1IrUaojwWM9bjmqsta2H7D0r5CYh6kT"
    "Mak0+rIrLFGzoS/mMa6g2KtvseczCbCmLZc7j7oAMei4IDh/MBiq6SfwuLG7WbfXsx80bLkKIIswALZjJhitub1RH4ciQbQJJN8x"
    "aD2wnCMqzijbnHEykrlsvO/Iuz6LQO08Py75o5+5sL2cR0a4ni4+tsK5wLBPtCu257B8MGO7HrcJqu4xHRetrly1d7c4tlKpDK03"
    "LvwvnjBirVQunzLcN0EpTKXNrdKuUES6PGjAvbugNkE5pDqJnPEsMLNctUG3srBOtyGpPqoMN1On5bGRLfIqSTFTva4+M7pwPOcz"
    "ZrbwtGYvRbBKuAM2nTvlNqS8P6gZsJ23nazcsEO/ZiZbrAC0QaKbKBs5A5sJKhUoYZ+nMoyztyjbtmg98MfXvRm1xjKnsaC1p0al"
    "u1w8mEKlrEsxy7Q7KjWdBbEcOaw3FyAHtKiw1qmRKq+ZWi5+oMApfS/qqI8qMrDEJFQzrS3gLUSnZSUor5U9CrlQrmq0iyzjMucw"
    "DjTjrWa3JbFQrFyoK6/NssAp9Ks7Limyxq4TokoxB7U9rNC0ODDysOAj5y5ONEw76DhHOVM+fDXvNi2cprHrqv0larjVvBSq9S+k"
    "MTAfz7jmOE4r2yrsNLylyTdqN200/b/SPQDIPz4CtXQtWbJMNUfKHTq4uw+/AjU9uMu46wwCO4M9TDPqJpEkL6gbozMorSv8qHog"
    "sqxFKA6oAS1gpUcwSKg4qQUwW6m8r/0whqylt0y0rjS0M9isVKpyJ1ipEZgVMp8YPrQYs0qul6yqrKYsGy1UJnAwYbOcMA60dbDD"
    "sPW14izSLH0vjSejP6Y/kD6DPoWybLocKAwza7IhJE6qkTgRpNerXTAuInWyO7V4oA2prDKAn1KpRC3EJVa9M8ofuAu9KqMev2Mz"
    "IUJZxkG5HTtmSAk3MzMUORS8ZzYGO3g23jngKWSzDbC9KOAzSzAnsCsvp6w5tUGzH67HLrCbfLQNteqwpLAqpdQzY8DAvZkwOTf6"
    "t1e4H7bmpNUtCzGGNNGgqCv+MA6urTCbLk40JK1fNngtLrbwMt25fTjeM8KqADMHLMgoUsgeuFW8s7YSNqm/b7URv9euQravr/c+"
    "GSJ1Mlgcky5trBxE2CG4sIM5ACyzM1Mwi7Izv5LAY8BmPYqyXa1EsYU5vrmpPTK8HrvtNwiyULaRMxsyEi8WPEYthbcnuCon3JHm"
    "sLAxADFepSCxN7aTtAOytbSVsPgz47vLFHKwDbO/qIk/MbUFQCVA9DMDwNW9Y7vTtpcnObIzrlI2QDWMMgQ3OjiitIgu/jMvNawn"
    "LTkTNm+xNrZJuXSwLCGksVRAQcAWtg67fK8IMBwj3iv8LG+k8TS7sRYkQ6lrsnuoDzb+uQUknpxBtjUg0yyosWW1vjsQvM4+Ir3P"
    "tDC4sSqyMjJFLDLBPH07v7jbMGWqVLe6NP059yf3rNSxXLSEJB0sSzQuFEgwhTH7M5ItXK/1tIKyJbQfk9y3MbEIs7GutCqhP+HA"
    "gzgjONS1KrzJuZ+6grKfr2kwHTqqOGc52TgXOnY0+6XytCw0LTdUtTMe5akbtL6uAKudNE0p/LK0vTY4RrwnvBS3NLswL3cpGq4I"
    "pziw6sBjHmEsNLSKoGsxB8IZJZ4t97impuout7WXufjGkkMmRyRDyDias+y5EripxWC3zbx8RDo8ja/EsQzAsz0nQIesqDQ/OKY4"
    "WTvROUs6ljtkPBs73DgQNqqqQa12Ni8087dQtx+5Wa4Lpey0tzfqPTs+H0AOQAFAmT6HPeU7xjqHNdi13rmQuQu5uq2etbY3YLgh"
    "LxS1vjpoOUI1LK3mo5SySLGAr2uzvkD3tXrEpL46PVpANS6ntCCzKLFINvrA3KXbsNu0Ga1ivXrH1CtwuHe4fC/PQd03USnxODi/"
    "+z5LPmA1hLsKNFy+gMqBu6Qn676EtWai3a3FttgvgilDOXQn2q4IlI2ombUxseCo+C08qrAopaVYsUyxqrEutXkoyzK5qAIwSTFp"
    "Jb1D1TQawUuwCD28PByw97aLsOGzcLMwKlc1SzX4Mx4zQhkMuFkzzapHs3+n/LgSOBW5ZTfIrDi0ciyyNHUwOh4ao7urNC1fOhgh"
    "S6fNIg80+zIENaKmdylDrmqkWzLCttWYmaRfsVAj4ybGKHOw20HWRS3IEirsPh+kycQJw3NIrjhsuGjEEcKgxUY7UL/AuYG4AEOz"
    "PBfBZ6DsydXJokEsS3u/QEYHQ9fCQMPUwUxB40nFxZbA2USyNc65bEGKRWZAgrlwwGnEBUTtOK49K7rQxExD2LKav/XAysh0RGo+"
    "5EONx0JFR8GLyTU6ikXyuJNJ5MiKthuySUKKzGXFB0Mcvp08E6moRUk/gz3sxv2/NMRMNsfAbzYRSK1K9DghxdG5h0NcRC7HRkow"
    "SKFL5UCJuqrDVEXbxNVHcjaTwkI+87ulvi/GLDcrwbI+1sWyyDhAOUjGSLdATD2mRPrES8hAScZGlrgESdFArzglSAdBuDvDQ8lB"
    "0D1nSD7IaMZYt5e738X9tN7BCcPmukTIkjuitlBBgEmKwFEzU0PkwPRFVcU9SKpAiD46SLIu00jiwBTNcMkeTLe6ISkxveHEzcjh"
    "QiJMTTf/PZs9HsDnufPEbT8RwkNKKUM3xI8/HctvNhg8YDMyxGTDlUj5wlC7g8FnTG3Gpr8hSbvBJ0Mkxt42bDP0x3XCdUO2x8jE"
    "yMSgP7TJsMTdwNFF5UATScjAYkwiwztAFUKJQt5DkEHhPAvANz8fw+/CBkVTvRs5psO4Sb1BIMj7Qey97Uj+SJk+/MIzSX01Csfy"
    "QTU9ScF2upbGzkh+QAtAQUQxvf1CeEkUyD3DszQOPFmkaDZjOImyXDQsuDs377FCsRe3prDktQO197JhtCu1RyKLNnS4vLPLLWCj"
    "bDgxLQo76S2NL/UsCbYlKsA1/TR0PDq//zwXNh6ukK9Hstoz0zU/tRCfwD1kLi0ob63QNPAv0LjlOlC10De2rx227Tb1KXC1S691"
    "N+wlXzHFrEq3OrkfvJO1hzaXMIYxQjROtpO0aTUUOCq5PLokNSoxQyrjukApzTfKuGo3DSWSML2y0iUstQ8tfrJBLoWyPqworqW3"
    "jDkmMjUvzrB6MRex4LF8tUA2grbHrZw3ILO2rpswLLYDLlyOsCmcMhIuiTFyLSq0YbFCNNIxMCw9Jnw1xrJjtdezPZq4NAWycDCW"
    "rOez2LoYtlaqdiJBtBcxQa4UMImu3awqGkwufa1mOJYyMynDKEAtCrDnM+420DDvvBI2V7MtMDozaqVZMr4tn6yIKG40BzuVOC2o"
    "mDkptKK0x6Qrr5AsgrQvt+qv4LZMtTIstTMOtg6vIC5EtPq1iDT3tmWrajIWrQ23QbgyMyQvHrTSsI6tbjFWozO2Bas4OFcm3rqr"
    "uGG6K7sfOYSpwi+Csyu2q7DzGbE976wGte40TDm8sCe30xy+t481G7HRNAIlLTXOtpm3/Z/oOJEqNy4dNL07/Sj3MG21drUlPGC8"
    "USpiMIi0QrR4uDAtUjjDIhMnB6j6Icuf0JxXqbup5KLGoCUvJJ50oiksQy02JZ6hSakvGU2qths0l9A1rxkto0KbwyiTK3wYoyOw"
    "qAQo3SuMIyGibSqlpkSiniZ2Kiuomqt6oRsh2gASqAEg5BpnMV0kpSIcKMqeySTwnS4oIrEyKfEjSaEeFaaiRKa1JHMfnq2vo6ol"
    "/iT+JW8smiWdovMSniWlqg6ubyIQqH4maZ8WlSwla6ZrI6KjESiupTyk2qeOHxOlNaEHJYCe6KUgrIOp65yzKfwdA5yconClLBdN"
    "HYakZqVjnLqmQqQjlRSpaSMmLIOVZaSzKDylrKHIoE+eepgVokEWISLrIfqpn6jdpzwVOhpypTea/xckp/4imyf5J46gphwVsC0l"
    "yqXQIg4nY5tYsfApK6rfq1ihQ6OfIf6mB6cYpXWoZjTZJB4fXaqbHdC5batmIDmpwSkGJLcmHCkcpoMxoqowJTsowSF4JI0XoCGY"
    "Jlqh9DGHI1goB6PxEPMmSR49J08ceyN/niSlICivIuwl5gtJFkegxqhkI1EkWJKeqAgg2Z4WqDsWoSIkKjOqaqwRJbUmpqa+Ix0l"
    "fKglrSCnKKsWoxQgGSoVJXSroZ9FJaukUSM5LKopOCZIpgSuSKgJqISo3KSkIQ4oI6eZCOOiXKQ7AAUsOKXZJ+8gf6sxotsg/xx+"
    "LPukAjTPqKSuZjektAg0y7iDMXOvDqD3tY24PiiCJJaxjzbLNRK16jXVteu1I6T8rjm0EafIPAMxmjJxIoywerh9r9Y1+yTquJiz"
    "nTvBmck2drFftG2w+CvctbY6ryl7NwKzEjGhNYWpxDSeMc4uHjXWMomzhDU9t+a17in8Gc21wiUDNw2nT6r9uVcwpTc6LnqsOjor"
    "NN+smqbtsYG5IqoStG+4ELrOsOuodB8suc84d7YMuPuuuqrMtbU1pDBpLikoPq0EqyWqCi5dMLu1CrHeKvQtqzOJMz622ajosyk0"
    "oSUysR0x9y7nsN2sriBhNCK2SKhKuNCuObhtOEc0G7QeNGcgtymnqRQwPzHrLrO38i9sLWo0miy5OE2vg7N3Ncsg0DHMMY4xGrf9"
    "si61siYzMCOdOa1attwwExmrt4stwLYBMR64JDlwtB+tarKtpu+rLDbhIiS55zQaNQWvLq2JJCw42C6IMPa5zDISODux9bU+N3sy"
    "DSuMte0qSLRmtZmsUbhPOb617y8OK1A4nTewKG+tCibSt1i2baE+Itkz9TQ7NfAogqgGLbC4TKgTozo0sjEJKiwwyzOLt+oto7UJ"
    "tk+z6K9YsvwrZrVbLmqlT7FAN0olgatMr2a0Mylfs8okOzLWOPy3X7NhpzkxOLTus7m2WbKgLIO0UzBts8O0Ly76sMGyNzeONJqz"
    "uScbOA+xoq9UpVqzQ7GTkPu5by4bLo+w3S14rBo4ZLFANMyx0aScMzq8BKwNMKYdHDlQL1euNzVrN5m6hLZ9uWStNazVI32iU7Wx"
    "NPem3rpoItizbTJLsrY4NSmnJEY5jDbJr44mAC9/scM18bACtm+tNTAHNC4ybDHut3iw7jI/NjWxojTYOmWtxragNcI2+7WTsFEz"
    "9TG3NI+wPaX/MEK0ejROrkgtq6hxNwG3fbWYtAE19TAyOOk0pTUYtNKh+CroKACld63/NDOuUTggsY80iipRKwYwsraRsjkzDbVJ"
    "t68ycLfuMQctPzHZuB65hDZXtIO0mq3tNVidPTO8tJcwvzHatMAwAjBJMF6i1jYXs5yoCLIurI8Q07W7M0w2UjQpuBK04jHrM2Wy"
    "C5vfNWq5BzeTM2Ww17Rms3M2BzQhs0GvOy5cq7S4zjUTt1emWLfDNfI6vTC3NsktIDefLsozUjRrMng37zaCNsA0wytutiEzXLW8"
    "sQMd6jRQuCo1hLgytrIk8jY0qQMxi7SNtY8xkaRUtA4o/zrLuDM8trdYuBIuMq/3OkQtNyzEsPyyIzSvLhCv57Gytraz5h9bJj66"
    "b7DUMa6zKLPEJ543y64otIovxDHKtTS8sramONiu+CuQMQq0cpRXOX42MDgVLgwtE7oqqC+XfS78rAisHShoLAgxpi33Iz+1VSGF"
    "oBCwzLAYrgovCTAarP4v2qR5rB050KclKcEsdybxoR6qgqllI1inB6p/q0WwFq2qIOGhWKrDsLEtsTDTnZ2lMCdLGxKoFSjtMgwk"
    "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"
    "irUnu4qxoKyTtk0kW7Yhr6ai4rQ9srSwfLHprIKwajappdW2QTZfLgM0fzVDsjM4JbdANX00nrTqs0ot+aQ2OiOkKzA4rMYz7zKm"
    "tws1gajQtaYyYrnzuia0/DLfN0Gx2y+PNucw1jWIMpI1azk8rH+s2zW1Lucv/bQzsuU0iLE9sbKx67DStMMpIqvxLvu4cpfXtswu"
    "3rC2rL+0ObA+OQUn6rBbJRG4eDLiMYm0YjG2NTc0i7iwNFG3PLhUqUgwOa/Sr7220zQgLPU0ZzI5uAo1hrL5LvS7uq3btYYxXzL+"
    "rrixWzezs+GxoKVrNVoc9azpLnk1MDZor4EvObayK6a30riouB+qULWQsFG5Wa8+rECi2RzIJnAUgh1CKuQrSiVGFgGweCNEKGyp"
    "2a03mj0pWSmdGKUl1512HK8xUpjWJ4qoN6wIK0gdMJ8vLYCokKY1oHeepKian6UgW6dfqOImk6iwJ0ugz6PPJ7KfxaX3Mb2erhvb"
    "HfWexqcVJPmpVC0pqCmn7qKSIVElMikMnXsgTywAIbKVGiIFr/GsLqLIoEgVIheQLJ8vA6H0IWCl4o1HmU0klyUzLPOgs6L4JzQn"
    "pSieIMsmeaE5qC8lDiQOK1spqqITrE6mGyHiKLaf86HyqAcnDButlCYmp6Z8HFgtoqZKrHsckiSGp2wp0I55JKOZYCZdGuCam6WK"
    "GDoq2SYuIuwlwaMQJtgkwJGzJmqmsalhqBihlp54KjgdZIBMp7qfNqHdMqyoSSShKTKURSMTpDkl7yjYo04p1TiwHZiqdSrvIZG4"
    "8SwWnMcnZqpQorOmk6lvJBCucahcGvSfSZzao/kdPJ7+rEwcrjicpKyhaSLKlgGmMZwxodmkhKceI8cYYCKCJ0IllKFumC6f/Cc4"
    "HZGoyKbHlvSdmR5mKAIXRaj9q3apcyu3qqCiHCTAEimoSB5jKvEp3yqvJnCfXKqmp/MlDKeyoSQphSEOq5enzqaKIkwsTqCwJ6Aj"
    "epubp5iq6ilBKLsjsRz9mqKunBV0psyoHCx5JZWgw6KUrUU9fCtvMR2ysDc2NX6r2LXrtBU4HCgRNFCuMzBYssu1WLRoLk4pX7sZ"
    "OaU51rtTrkgwNTdpsIq1sbXaN8awfDjxnogmZTLZOD6wTzSHtFwukjifNGO0lbWFNne4PLrvL0S4CrezMqesEjWPNJYvsrLxLuC2"
    "trPPODGw+THtNGww5ygnOcI2dqRCvsK2dzYtsxkpIjXJKA4u1Cd4O6YzorCgHCM2yLQCNcG0fLFqLX6t/LSELWo1M7K0txa7SiA4"
    "L+Or2rLQK8qlTqLtsZUyzTRYNd82LTX0qfIu1SvJo8m44jmeL1cpFLMWtkW2ayNeO1610DmcK74ltTBKLLuwxbnJNC2e+DRpMdUy"
    "2TRqJSG0PyybKWgyPTHgNie0rDIStgC85rlzrDGz0rTkMLY2FDHXKVs3sTWsunqw4i70O4Y1XS14r9U1RDPXsXyxPznDpW4qw7F/"
    "uXmoWDfOMVA69C66NJW0xTKnna4w8rnqsoW4sbGgsTcs/DmDMIMkd7YGOgy4gbbds226dqFxKn+wcrqAM+qZLDcVNeAsV7NMNCex"
    "nLKZuOq3e7uMptu0grJBNli1Z7QTJUm447QuN0SiwjZ9u2q0QLgxLsYueDQFMRspHLASNqG0iK7ZN8E0aDgOOlO2RTlwuhorUjKw"
    "rtI1xzzItR2ldbXJr3O24rDENEg0CqZWlqMlTCaQJPidQilGKT8lJyFWs5kjLiekqDiueyVNJUAqexzPJXscEiYlNZCiDytAG0Yd"
    "56VRIbcUnCePqwasaKdgJTiiziVXpRejuKkRKIynQyUXHvmQsSJBoqWlIDzmqTkoa6VpHAmo0BxapPQueasWppEg8aBhIoQoMqKR"
    "E1osbCfGn9inD6/KrL2f7yFBJRao7ixQLVKhwykGISak7yKCIaci/qtyI82mzCK0KbklihlUgyQmdqNMHacc2ijwKUGfv6phoI4i"
    "mSnplCyg3yfeG2mgg6CaJcuZlhwuLc2nOqxnpGUfkKkbLRqmoSiJlEem9R1ApmSdaBm1JxgoWysoJOKg7h7zJfwlSifjqcapQiY4"
    "Fe+fwSheDuKSsyo8pDEli72Aq6+g9Czzo2IhiZ+vKBEsESg/Hki9Xh9mq8wrbhhVK2UqcKcUKnGqyhZBqv+pnpmGrqgmj6R8qFIg"
    "DKAGoFKldqpnJe+976IophMmNx/JqcwkJ6ikltCoNSduIsmhF6n9IEckSpMjI8MlH6ZIqDwZyB4jIkmjsSiyndkd0qt9MHUrAiAd"
    "qQUmLiP9o6qlPS1CK0ckDiHTnNapxaaNm/QbfqSoJOInkKZEp74utiZlLiAiaSlHKhmjyqr6puQV7ysHKSklFZiHrJepaadkpVYt"
    "Wx3LpDUeJZ/7LOYqT6yhpTuqDaCWq6arkadOoQAn8BIOpjYpTy42pQui6KqXoT+orqC1GJu0hKKhqA+RCydJKHIUsCDRqXkuHCtr"
    "JP+n4imZoxAWmiLiKo2nERxMqFqWRyHypl0lJyYXtDUpr6fxLMoiCypzqLehLbLTKw0oRBBuJi6Y4KnsIDYYNK7upyKasClKLoYu"
    "1x3qH22hwyQCrGutJhzjqwojU50rpNqgLqRvKWQjRSS7okSlEKfmlg8iFKU/JlmhQKBsqX6rVJlxLLmaRp5zqi0ffiBZoqGbpaPz"
    "IFynM6d7ni6wzCfDLMwksaoJKQKh7CTopBKkVqWJFR4sQpupIUurzah+qMyinyUWpeCo+ZNtpIkpSiiJqkKl/iJ2kRqkYai7HzCg"
    "YaXXtlcqAp4XrXQpsKR+Izylsaz4G+ulFLeDH9oobatfoaE0FrDfJger9Cg2nY0p9CoVpPYw9K3apQIkLSc4qJgoJBzJJjmjAbkr"
    "FXQp6qe9FlAoK6MlJO8a0yVrpjKooShMH3Wlr5tAo70l4aDHJC8ssYPporGhJyYKqX0ggyM6KYQtIqsaJC8dcqSYHfoqdCffrvWr"
    "pKs6pkgYAixKJhGrkRR0JQapG6PtKKwnLKwzphmsTyK1qDCpyhwYKu0pJawerGqmXKpeITYr7SONJycqAK9Ppb6lUZR8Joc1hjhK"
    "uim0C7ansAMzDq4BOHq1DK7gt2mz9SpDN5azIq3ZLYAujzinuGa5oK4+MaOyjTZKNQc29TWnrgC5SbgwMy4zdbEoOec6uji7rj03"
    "S7dkqsczHjSsszo7bDAWNAczuqlTOKM36q/SqVG4XjDUMSi6jDTxuPG06zRbJCi5X7AqKpu1yzN9sYC05bBMN+qvMilinYy4Ya1Y"
    "uPI0dTg4uB63SLgqqtSh57iiItU2IjYLK0OuzSYFM+k40jaHqNols7RfvJK19jgxNCawwjFTrkA0YbiwN266I7Q4uYI41TkOscU0"
    "vTiqqni3lDK9OJ2wKS/4uxuvWag6MbY0fqvVNHiuIbX5rVy4sraprwyztDDXrxC3Pjh9rqy0w7MGNfEbyDmgOmawwTIDuJct6jmi"
    "LWG2kbpFNOS1R7ORrO+xQLopLWS5Wrd4LBi4PC66MXSrIjd5NEW7nTgPqqczG7WjpJguiLhqNZy4sjg1pLGwiLwoNvQxU7aztge1"
    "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"
    "EDh2tNU05bh/N4ywFKo1MpOukrVOLyuuNiClNGsudTCGtgm0D7KiLX0vuzRTOwouMjcVMwSygripLxoqZjhHME0zSDmRsZEuH7pz"
    "uJwtmKiBsfs516AUMXQwEjHOrHIz/TVxMHm49bTVsqAltzKetO2y0TPKNSu5NLADML+zYrhRrnm6pBapM0ShgbXJtsEzKzAatGgt"
    "g7VUtQS64LNXsRsyDrZDtmc66QAatdeUNat1OaUt+TYdOHY0E7h7tTqyRTlHKk0r8jA5M6212bYTNj+7Ua4ktXAyQzezsYW2wTCk"
    "tPKw0LuDNqOl2Dh5LsK0NjoPOIEzya25MGetlrQ9sgw0Qye+rBu6ILE8N8ykqjExOPO3w61gsQs3mysCNng1jreLt2EztjRPN4a3"
    "kbEuKjW1Gzhytfq0JbwIrTC2BTejLnS7P7CHLymx3jQxOSq5Vi75tPKx8LyqOL22+jJYLw4yry5fNVC2grX3OZE7cK3XtrEmVrij"
    "N2YpZrMRtps0CRwJtLk4iDupr9W5JLRdLxexTKxfOvemfjn+NJkpnTcwtOouVjcFsCQ2zbvzr9gsiymnKFg0lrjIpxEyDSSWL/os"
    "HbTUstExJzSPueE0orLAL86rqKc7t2UyNTkRN6g37rgGsoCx+TNKI2kq2DGIrbu4RDhwtmC14jJCKv6so65dKI0d0q1lsC6nZqwS"
    "OXSyvqeAKFA0xC/RrGevj6cUqZGfCy26sFcuwiJVLz2lKSrerN+pSrHwLSYt5So7rFIszSQ2KT0xAS6MrHa09akJoTSu9ZkeMGOg"
    "1r0tMQmtoqs5IHAmayK+LG01+SpeLKyoSCSNKoirJCoHLlAsS61xr1qqVq67NBeSYy1RpKQrMLJYtZop5LVYLVWq6aMeqAkpf6s2"
    "L+AwwKoSqJesMyVGKEMj9i6WpfKnSK2PMC8jPjNoJ0CuIbRCquMutC5vCh6tGqZusqCrEJ11srIs1jRBpjiyjSRzL6IsZSbfslet"
    "4ySALoIwKSG6rlKxY7BdJzwsTbDdHE6rRakIKp0uwCxJqHYom7KYpjIoWacLKiSwwj2DL0ouhKRkK9qtmSffJSmwIqkXLDM+GClu"
    "FG+xU65aOzOuOR8gKhYscp36LtgwDbH2NG6vLDASLIMrWqQSMNEk0ixdqNY3/yZhLisayC8oKnGwwiKXJ50o/Kq4rIChZrEEn6io"
    "v6tTqBGpTyqEL6SUJaqgpyqs/K09LRox/ixzJfSzoi5fpI2gSC4nKDsghLAKNLqcpK3hLWgtnir5scEmxKZvsGKjejQTLoYq065C"
    "sqQQRKyYr7cn0iogLSGx0igBrg2k6y2VLO2o4i7wLjuwSKgHsempXTSOtQ+4qKJQme6zwbKsMCalArViL2mwZBSwpxmj3a5KKrer"
    "Fi2dLD2xBDYRMho2l6ebtb80gbR0KdO4tDNYN+sqkix8NS+5OzGzK9QsoDaZmAQkua8DpGmsNK7XNYawta7jLH2pGClcOIQ0kDGw"
    "N2WyIDDiruetnjfTsC2zf7JGN0Uo0TfdNXq06S19NOS6AKmsG6Ilk6uLIyW6Izaerj+14DcqJ5cxBi3dtzc0oTFMNsEvNS/ZGjyt"
    "HjYmtDSybTKKMn0vOTliMzMn5LRCMuatLhtDtq6zCLQ1NGssUDURs0gsZyvcsdKvNytUNLsuVix2sxexV6+AMI+w4LRPtNytC7Rq"
    "LzIsfiIVLdCxMjRoqWW3YLCptuOoMbI+sTIw27O1NxcoyrKJOZMsgamtrOyvECZTsuctPDV1LjozSDSDtVY7VC71LrgyPrPfr4oh"
    "1DCHL2uq5KciPAa0OKe2qxI1Zaq0PaU0s6q5piC3eK5NMa8yUrTLNWMt5bGHMAO1ArOcqbM3IbUdM00xuDBxtOE0vSBUsJq1bTIT"
    "tBKv6bQYuNCvJKgtLkw02y+dN4IpazUlqt82sLAgNLAxLy15KxOsTLQINcgvaC0dLiI0ITZ6HI0yWrY3tak0uTTtM/m59LMeqSWs"
    "mbOen9A3Kiq0MIg0SDYXOHGzljXaqH2xFTUXsMMrhjb7sE8gP6hkto829LIBOr+1h7ESuf2zaLC9ru+ufy9qL0qtsDj0uG243K1Z"
    "MSAyLjX5MLelRTWSstq0frp+NLM0iDczsZs7TDWNIig2Rq4BJpsy/zQqtcY3/ijkNJyswB7dOYIyNjm9Jiez7SVqqSywWjPntxmz"
    "cDWOq9G5N7epMEK1Z7rzs/Kw7bAbNiUxD7Y3rBa3uK8XtAWxDjjcsz63FrWkKZWtJLQHtsA6CTSIrlci8y+FsgM5azSdMOeY4LhP"
    "vBioWzZTLXOwszSlKcgweLi3NlC7zbNzuJ81/arwLdSn+zOeHA+0HK7POa6zpShquxaw0TJfMZKoprARNnm08ZmCqe+s17Crska6"
    "u7AurtOz/TCaKwMrfbL5NmSuUThANdCpP6rQryu0DDkuJqe0HbWYNj62vC7DLryhrbTsMMC5OS06MYC09iN9HRuy0Ta+Mu62Wjfq"
    "pR419rr5NCMmCLVoL2O1VzRIrdy01rjULlM35rKKtDKuw65qststmrQRsEI06aqLLoM2STW+ndavPrIxuoUxwJkfriWmijfFKtK0"
    "bLD+sUKyvDByMxY3PTajug+pBC3pL5MyArQBpl02ji1Pshiy9rYAtg+ra7V4tFUw6bD0JMm4+Dh4tKQ0Ii8fN9k51y0sNAC3NDUR"
    "qfCoI7tPLpS4cDIat7qsF6quqIks2ilpHGUSAS3ULYAoqR3rrT8k2SfjqWiwjycbKQQtIiA7K2MgRh4XtTukLSzZmEmi4aWQHvqa"
    "mCpsrrasX6aBJGCoxyY9oJek0KwnKXsoEygiGFqbhSQ1pnunwLg7qwgnwqb+HWOrniXDptExvazrqDghmJWzJJEqFKUFnz0vjyir"
    "AZqpJrA6ryelBJj4JzupAi61MNGlcCuxjJsY6BxDHXAlIKllHKao8STiKQIpThhyFzUpLajSHs4dRCyRLAaj9qvGmwsjpCwVIaek"
    "ph2nIqmVCaEPKdol1h8rMPWpcK61ptUobqpZKuOl5ihYJTUZ1BsaqIqkJaCNLBsrbiulJzeiUShIKDMhjSjiqg+sdiUfIWilLijT"
    "IFEeta/5ol4naDWQrLMmqi7bp68kdqFaKTEtcihdFP47wgwZrO4tqolavTAvp6csLBqsWaB5rCmstSaxsYQo9hwKqOSeliPVpSWl"
    "QK3oJuU9g6M3qYUo+45PqoEf9qiOneGoCie+I3akiqgNI94g1xtlI7UmqqfRqrEaoxfRIkYaGin4oJuh3Kxmt/0tKKgGppQo4h/k"
    "qWalcS8ELIYp0CZMoW6s/aiAKU2b1qZsKNgmN6huqmIswChGMBcmlyqMK7wXIKuvqtopMCwwKS8py6BbrDCgGKhfqqovZSUXnN8c"
    "Cqt7qIGtdjWtKFC24aw8sMU2+bbepxWvVDEAtWM27C1INGG1oq5QOCstXzD/r6+46K3isZ+wBLG2rQq1orfBrz4w+6hbsMa3jzyO"
    "sCIul7CXNJS0FTbjMZwuPS5xr0+vfyrZrlIcrylSKNM1jbNcqlOn2DC5rkSzPy2dNH68vzPPL5mtNy9hONQ1kDUzNSG40aoUKE8s"
    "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"
    "QbJcMycx0zciNLusHK07tRA8JTC+NR0sdCybHq4xgbW4Mwu0KLCgM/65W7IiMh2uAjcPuG+S0LADNHgxXCKktUg2qq4kM1A6pzR/"
    "qz4wOyB9Jj6sfbevugS4rbRWtC2rCbaiNIIwMrIQLR0riC9WrCMxsiVmMUYfv7rfqasxtrb2toSwBDCNKuChsimxMaWwEL+sm/ow"
    "jiaFtV+w8CF9HamtQrE5sQaswbB3tC0pmSwtsgMgCjAhPAA0QbD3MN2nk6Y5q8+y8LK6MKayPywArnwuJLQxOO+x2K3WKcOwp7CR"
    "NNOuYzQDIysx9jMmLpa00rPpJV0wOa1jLq4x6jZvo8U2EjD3J48vyrGAJyI01i46r6UohzSLnpynlKTtsn6t3aairjIwtjBKLwqj"
    "BSw7MS4wETDCsd4xlah0Mc0xiR8kLPsp0DPjLm+2WCHBqZqpzzM6LLOqHbXZMM8oqLDMLOYtwDOPLtMr5TI3sLEyoi4jMbOkZzAX"
    "tCQwGTFeKacypqxfM6m8gy6qKh7A97BkNGwujiQMrqivLTKZMDKzuS0HPcKy7KtJMTY0iLPGtVOvqzFzs36srixjsagv/LUSKXmz"
    "jLPdsykvNDE7oRG1pa0srGaqOa+vMIqqW5YMMVywnirStNsyobFBstitlyh3LSwslquzK7mx1jCGqOcr6S1vLiymc7AvL4e1z7jP"
    "MhKi7DCZMl6w2rLiKlWyRK4WMictRC1GpbuuuDdwsUCT9ayrqcq2DjBmLxAtVDH+qa4nhTbkJBwtmSpfKNkxRa4mLzSnt7IlsGWx"
    "bDQ5LmesTziCq+s04zn9rfsxtTTcnnUwubO/skizFLO0spS2U7KRteawICvbJZg2maitHEk0tJdBuROypjKyNRk0XCL5tJ2yFLU+"
    "LXOyezW4NkC2Q6b2LoCtkrJ2Ma88JjWPsiks4a3zsCErCD8JucsoYpekK9qywTYoLQc+la82LpORLqjeKrmyZrLiNGgwk6npMl4y"
    "XioftdguxDZLMg60BrAQNK0pjDcetFYvvCR0skmmjjC8tq+pFjHRri4nnq8Wsli0Ja8EprwrnDWhMEA0ybXSK2ou9q1Nsp2yay28"
    "sH03rC62OFeryS25KUezS7p5L5i0i7gXNIYnNS1ct8qvMh0gMW6yFyoKKgIoQbhdG5gsHrbcCJuyF66gOTy4JDDVrQKvKLZlMbIr"
    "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"
    "hCqGIoQ+FjEqNeqy46wVtfcpEK4pNaCzPSLlLvOxAKxDsPEsg7R2rU+qUDM4rogmDbSyrKSuuChzPbuVGy8otHW21zT9KbIxYbUA"
    "p3Ous6zhqGuqvi6uL62yzLHTI/6xmqznreSzpSwQtTCrzDCzqiQxezN2OTy0SZqHLaYwQSC9MJ+qSyVfJqyxSTUrLT80ATJBLXki"
    "QzC0LKAZR6xwrQKxXTA4KpkxwrJjpg2sLjQ9tSUsQTFQreixorK7Jfi0+i+OtNSiGiXqJHkobzCdpOYo958+E0EtjSmRrMsMjKBj"
    "MiYt96UwM/eefbTCJEMy8CmAsIszQKsAuncVt6wjunalnrOFsjaimzSlLQQmLC9ltAesILxwreazp68QpOe9R600sLasR68KLugx"
    "wSqeHeW5q6feqJSvYC6EJKkrryatLAOppbOzMBGiYiYhsiMrTasRLK8uF7E2oNO0qyI/KsUmiSnasGGtRCU9MC4vUDKotdAu3iDf"
    "qnAkeLIFtPc4Mi3Zr+KzeSyPpJm3XzadKuWpEKPqLZsh456Mqt0zS65PKZo1VjVVMbUdabYlLiQ3s5+dLjsxVDMyqYogCbQXMuUx"
    "rLLvKC+wzRm1tU0b3yCwq1kxcysHuBG8TLaENAs3sTG6r2mwpjngMnIycDNusAAtwiT5tJ84A7lqMv6f3q+iMzSw1iU/raQtTDKo"
    "uPyxazSPMoipeTe5OJO1x6dOqTupUrdntPWoLzXDNC0qGSloJPO8Gqx1MBwst7OXMx63OjMsN6g10qTytTwuYTE2qvY1DrGHtoWn"
    "zzEmtyUsSKtYsmstY7fMqt2wgTS6OUU25TTuMucgZ7ZntTeqPzdoMkmxza6lttiouKqtNNWlgTgduDKwnqvLNDYxwTYluj+vrLRw"
    "JVoz+bDssF+28DTmsFo0IjRLNe2wi7H+Kt8yGpiTMdUwsTmzuHuyublosmEtQLjkJIuzODRgLX00CTcdL2sbsjc8KJI1X6/Tq8g/"
    "8jXetOQ2g6vnMma0lh94s5IuIiw+rRUvBrmttXO1gzGLLNs64rBfMdAspDRgNs40eLRfrFEynzIEt0cwxaP6r/WigbXHOAO3v6O9"
    "NbOuijP3sdM1/6jLNXawiDMGLQu0uytlNTG0LDvnuR6poLD8qyqvtywcMScvJzzwKsMcEjFALrm0lrUiOeEq3bdVswY1B6wbM/oz"
    "bq1fLNqutahuLy8uTbInu/QqUK+vNFaxH62dMH0zSDaTMXQ4p6fdtEKxAjgGKqWiRbj9N4WvpbJwvfe4RrQUKBioVCVrqAEzN7G3"
    "NZwcUzJNqlwgijWWMH25wbGBNJkZfTKnK3Qw67HWq/m3A6W8pxmzX6RRIcIjKywapKwsprRHs14uvq4bMDKwH6fsMTIk9ikTthWx"
    "EiwwMXysbjIGMlitdy2fsfaz9CwwJhittzQgmAmz1qw0tO4njDEoMzuuV7QyLOU0eqIatIArw68EMi4uXa4XNG2tWCokuEE04jRw"
    "q8Qt+Kxms7AddLgiJ9WrtC4uMBKxbLVTuQGsSSNAuc+kHK3dMwqudZqCNJkuiqfTr3QmQDHjsJ61dSx1I5Kls6sQOLEpVzO3qQ8x"
    "jbU7teu3CjS/K0+uzaz1MOS1zyxitIIxOZ6DO6C0l69QMMElkytjtlUoQKZPsd2vjDQSs3snsy7pLEWxq6qytb2u06o/s/iwvjV1"
    "M1Q7EbGXii4oPaxgNU0wY7NqstYxzTWzJ1c1/bIftgGmhrAgLdQwFrHsq+ivxK0VMGOzeiwaNr+slTsxuMowQjT6L6khvSmxO9eV"
    "IjNQsjUmNjGUrkwq0qUtLuAs4ytDNrqxvaobMTEqWCeCmwKscbUYp8Wz1DQvLsuxRSnyMXkqrLJfLsyuCqTSN1maLo4HMPS3ljX9"
    "L6AxkZ1CsOI0mzI2LEWwO6y8uW4rMLdsL7azNzHGummxn7SGP9ezgzTCKHM4RjO3sjS1O7JdNymqqK1MtFa1cSxVnCsgY7K5OFa0"
    "ADWIMcA1MDJcrx6tV7RfJoGx1zQbJqOzxLNitNwthbM9r56sXTd+McO03LGKKVQWo7c+KTqziagpMSU4cyEFGn+z07ostt+34yuX"
    "sOMzYTBctUm0Ri9SuX+txLERtWoz77aytamxsyOHsiOnErXTNXixwDCfL/y49SkSOBYs9LarMJexjK3HMpY1mbT+Js2xHSW9M3kx"
    "jjSzryqvtjbVOKyvxS4lNaAxpDNgtz+2zK7GLF+2qbmhsyy1dbZAq3UzUjq9NHW0l60MrZkwESC/M/41orGCOfsslTq2qnS3KSlq"
    "ti20KjZ3H6wu6LWhLZaz3SgRlDAtNrRktjkutLWErIc0sajRNlsxryxpNBUkSZ40OvElBjiiNZU2JjNSsRW1BrilNHGyIC0yqrIs"
    "m7C3Nrs1w7SWNj84dzAGMRQjcjcqMrI1xrdsMRG1RZxFMO+xrrSKOMa0Jyw9Mo4gO7gZLGc4PSacM963TbTHMdgzULMusCUy3jQ7"
    "MuyzazNQLvw4PS0OMEy117OUuHQ4bCkIr+4vYDkvM14j0DV1stG0068LNFotbzDBsoW3aTOvt7C0hKtfG9mu3ThZpqeulLLKsWo1"
    "0q68LYQ0/rXoNBiyWjj1rXm0Yrl3NfY0aTSwtMS1+LesMKyyMbM1L+U3yLUYKZw3fbTFN7quRTGbtA86LTzEtsS48LdFOsG2VTQf"
    "rlcyqTLIsn+w2zU9OGW0s7QWNxuox7Q8KQaz47TjsiQynSqENbSvqrDwI2QzlLcoNL+41LHjPWIesTh0pkexxDUep6cYr67fp4gy"
    "0SlmOICyyCWbLLk4cbiruJc4dKtINuazc7ZMJCC06yRfrO6tZzlwMzwyOTtyOMq01S3TMUm4lyaTM8uqyrTts4wzmjXDrmy4T7QK"
    "Mh44npCaOPe4gzJBsJIq2K35Nwisb647nzYwjzJzKAm6cTXArTwtdKV0NMkynTcaKrk2v7eGuGswHTkanBIzSjgAtEgl5KxeL+my"
    "CzmTp98tRjH3KtciS60xMDYxyLZ8LMYihzM/Mek38jdXKB84jTBqKXa4njSXpE+4iqz/tASshjJMtSMqCzTtsNQyPbfaq8W2JzMB"
    "N5a3ErjItpYvCLdStdO1AraeMCesRbX1GqIpUTVnM9Q4HKusvA218LX4ryG2wzGysmI7+yxwsAGrdKmXmbKxPjJtt4CwZLggp8K0"
    "/DIktQi0ZzPupsAzQTGptq8sNTB3uIkqbi0+tMywLy/ItBc4qzFgua60ubXGMd2yvqpCrqWtdTQGsjG0JSgQLcyjR7BWq5cxkrYR"
    "OAE1wSRtMvKy/680sVCZh7PlOGQtX7TtNXiqRrROOAixhLj6sowycbGttMI4DzRttsaoAbJgt9M0x7VQNBW4+jMXrqo2STWbNEgx"
    "1qjxqc+iwynRshY1/TVBMuOyZiWNJoCyea25txAvlzTMOUi55rWOvU03bLwvudwudqyrLMwxDa9RtN81z7VYr8knzy7vrIy3Wjf4"
    "vOO1CCNSsMM1u7JasOc0qDUUtyusOTh2Lu4xzDJtPS83yLJnMZ6y77AANIEw3CLJNJI4JS/arKA2EzreN6ww0DKqMr0xCLkJtPEr"
    "4SAStUqzuLFSMQm2ajJxoXo8qrPdtNWyzi97sUOst7R1KR23GTsNNNQ1VrIWtponnTXftGA19jerKRq3F5nYtPE4JDIgrrKwX7GT"
    "r9wv9S8kspQxcC71ruYscDRtMH+hz6V7tiKqSi1gM920Z6wBuRS5cR1HmFM2ca2wuAuw4zR9N3+0MzRFIxm1py2QOVQw+jkds0Sw"
    "HDjLsCCxLC9Wtk6q3Lmit7kssqHpOe20p7OBsdCs4KvCuMqt7SbVOhWy0a1TNF2ZaTKztK6raysOObysgygFNACsKKmPuTKrFTBa"
    "Nd8zlzMvpv6z8DOht5y0CjmJM4Y0XDwJLGywHrajLeI5fiSisBGxoa0grGiqoLjyMMMxTrBWOB8x7K4MN2EvPLMNNQMn/TG4tXAg"
    "A7bMthS5BLL5qXAxcaSftEIxpCX1OBAxTa45MtYuA7IXsgi8/DNcrbmx6C8esxawDrHsNGSiNTQnMdIwCi1xMhMcAa3hoO60fTf4"
    "ONU0DLBMKx00H7XxKhi2GiiVOUwwYqwtJ061SzDTuHy3rCpJuLQwXSgNJCu0QTU6sPeraLPFs8s0NbajqXu0BLDlNVWqVanIMCav"
    "ejd6KXu21CxbN7oyeyhlN/401ynJMLAsp7S7J8aonylOM3EwIDQ8sJO31DVDOEc1LC0TtF01bTXWs7SmyavELJmyXim0t9Ss7bFf"
    "nxSvijtrs521uq3hIIQmk6fUniOclbOZOvgshji/uBqv4i16r8KtdTRKOMg0ISAyNf6vKjrvMJA0rrIGtiE1X7CwMRc0cbGLMTak"
    "fy1cLnOtzTDItC6sMS+gsYIx3bRRLhu4abHUM7KqgzQArwO0hynhL2szIbOMJIIrjqx9MI6w8bYsN2A1w6M+NcqxzahVLVG0xqZq"
    "NwCryCmiMFkwp7RAM8g1DS1JNGK26SpRMnE4BbHztDEyGCJhLmqnPijzI1s4MjFasoI3MDNtt92zKS7/qXEoCTSYqPGw5rg3s/S0"
    "G7AqOQQpVi3+MgmzBatJtEszKTT2tJmwCCqlsMQwyrQ8Kb4oijIrMGkzwiPbsXExDrIJtLoj1zZBMgMxFC4ZsG4wALROrlGxch5O"
    "NEOkajEPNv857a2yM4EtsDfPsz2YFKgSsKWp+iVLpOet862upvQk0jU2qwOtnSoTM8anKKuvsuKkM6yIoj+jY7zeLeqvj6pysF4i"
    "lR53JuWrLisuJ1Yu3B8YMNinW6GzJQswbq9OMU+p+KZlHYQn1Sj7oOcxfbD/noiqmydRKBMs1Sw0rm8vWCw+rDSkdK2rqQwesakR"
    "scqs7ihiqvYucy+aKoSqwiD4JvWpU7UHpeWiYyHtoIAocy4SrIgtAqnxMompmLC6r0IcgK/0JnAk4qHbKZWxUqw+K+uxU5EprIYW"
    "tJXsrMMoEh/zJKUfvrDOIdIlVyDeKT0yTC+JJzAx2bIlKTCsLq+1K6moMRkNq98dUytTqMeyJ6fDKaKt4R6ZqdenDCuwMO4wMyfg"
    "pJCvVqf3oYq8sC6Tr3i3NTLhsCKq7SvNrX6lGa5+sAKtLbP4ri6cLawqsMKmBTg1rpwkSq/jMa2qDS+lLW+QCzZ/pPoujTCWK/Qo"
    "XiU5KIouyK7Mu1WqGyghqxWm1CjpLA4w6quXMHarfSthrROt4SzsqVmpU6brrbgq+CrPoLIs9qbSJWahIiQeoP6uarYqqmurGjJ/"
    "rIakgyl+JQSx5q3oq4aodZkCLCMt3a2oqgcr/ajZsEYsXK3mpiisNrTzq5Swn6sYriiojCxZr1EmwqDFoKMgBjBvHTwrq6oJsrgl"
    "LjAdm7w1rjmmtj0wAbXjt+g1oSy0M3e53Te+r4g5izEnM4E2GDRroS4pOquuuSg86Tkynyq0Wy1RsRm3LCmTu9MwPzpzOQG0bbRz"
    "vYE8FLyKuRcy7rVVs1S1a7SosC04Q7VZq4stJaTns4S6ozMgu1Oz+6wvtWWxA7TmsSI7gSkyuHexjDauN32wGTdTPHU1OrXXt6+1"
    "2bQDOFYtEjTeJpA1CDI9tw84yTuGOawnvC23qpktbrYbtzOwPC7WrTUvLbmFqDy17azcn/M8cLbDtgSrBSgzrQCrvLSkOUG4HTqy"
    "Mfyjubmgq2ipRDR1sbayQTq1Lsm6ODSPpJo6WzB3L5Kyj7S7sv+2zTEarzYtWTARtVoxPTdAL+0tqDDvs1mqWyWdNLi4LDTEuDm2"
    "CS9TKfCxeKrcur+ZEDEoNPKx/iikMpK4oao5O4+1yDqlJDkyyzXhpSGcFTHQuTixHSSAr+S0B7Y0Oue4QrBWsKywvTbVsyU1LC6C"
    "NtiyN7dnNcssP6WDMfQwO678OpquZLRrM6YywrO0vN4uJCylOHE61zBOqP2z5qE8uNG2iDsROScxqDtRsmiyrbUiprs6gawIsti1"
    "5LQWOSaiFbrSL1ky9TBQOCs2PjWvOD60j7VNOCw1fjMJtq6no7ENIym4jLWNqcAv8zXltDs6dDXIMr6uKDUcLgQ5TTDoLga4Ti1q"
    "N2U42TXXtXU3g7BxNdGzSRYXLJs0hbgKOu6qn7AcHsq4kDc7NkWxvrUPLBO4cLHnIau49S4LMkY3dCvyqPezPLustl2s+a0IKxM4"
    "ozHctBowYzfFu82wRLK2s96397HUqA609zS7NmcsXbIIMtWyWDfFONOyeraPNIY1IrX4Mp2yITSPLnAxR7J7qhA6I6y9Lg+ysDcI"
    "NOq0KjpTOf4ySbAosqQ4UbJus9u2HDcKMeAfarj8tVW0fiE4qdQ5OjYDOUmzErY/NBmt2C1QLw85a7JbOAY0jzkxsua5xhqOM3O1"
    "FDc/LPcvFbhaq/q8rzDsNjq5uDIjrsawr7YHuKck8jE0IhsuWDK5N0ip761gO8mlmS05NkgshrQtLBK4vrcur3UpYTK/NTO1W7Zn"
    "Nfw0drhVsHM6uDDNOSc8jjuwNoGz7id3NwEqsjAwLzO3YbahNEO39TTNsdo6VzQxtOQ3ZLTUOY8mZrWRME002bgju7U0DywoMzAs"
    "rDSYrU82cKRGt+ItpjdIuYC5eyOfNNg0VClfuEO0PDAHuHat6itMNoCsEjmCrzG4Yi7RqiOoXzgyOYKvarnErFoqfbcPLeax2bFE"
    "LD04OLGSMrQ2cS29taIwGDNXM8m0MDUCtaG3Db5CtMY3WqrBNW+r57VcLfCuKrH7OZy15jTvspueUpwypQAjTCgTpkOr9aw4ogmo"
    "7TQ0F0mkoC27LtEqK6qDrFAmfKz7HIoirLOxJFWqjZ4vJ1UkuR/ZJiWqACDCLPcrbycSLiKlVqTQI3ssSKxsseqhiBu/oSGoUiKv"
    "GFEwkSALpI4oxKX5IhwgNywwtDcq2SrUp5qmqSOJp7ErSyL4reKoaSt6n1Wk9SxnJoyoy6BsK5OnyLA5K4CmbCQbqGOWPRXnqTgp"
    "JKoYK+qqFat2qSse0asIqV4ot6VAIKSrEKoYJ3shJhnpp70jpaY/HiUnXhzDpgikNKtGqymk/CGUJCYw/gE6KCMsUa7ro72oeqXk"
    "oiKlJC0kq+Ak7JQupSWuq6VentelmhxzpTaqDJegLUQqciGUoYSxLihuoZkoBiwmHI63qC/Rrk6tOSRJH4Gfy6kWqm2qWKz3uTkp"
    "YyE+qlYiPCmLpxUoHazELaoooCrxK2+mrDGIEjsrKyeAJVUglCUuJTKoj6RkuYIjIKXXp3aYsCjOm7UrQZuQK6QVACNrKVEhmytc"
    "naojvCRTrM8kRianJM+q8CBVpmWs/Z/hIYEl2aWMrLsk7iUwrIkgm6c6pGSvyahGq4ym4CL2Ka8rgK4iK4gn6KP0I4EuYilBIyWp"
    "qrC+ob2ppal4qMmiwiIDqVurq6R4nHOhlCqNptgpz6ZIqqKfVSvRIL8v+qgnOOkx2zZsOVOqKC+JtD0yDKGzMpqvn7OQnXy6Ty1n"
    "sce0t6RNLFK4PaS4tIwo+q8+qLk6gCZwNwg0IKz8Ma4yzzW8PAy+XjvpOD+uYC3zKBAgBDDatFEflDpQLEswcayRNjC4vDLSN9on"
    "jibwqK+2DzjcrkG4rbIzOKEtOzTHrh+z5bY7ulq1sDTJNBEpSjO+snKnmK7kMvG4YrkpOJ02gTAdulIsbDpdttQ1vDNism+4gC8n"
    "tHaxQqrUrxu1R6zPqq+z5zeBJxeqPa9/Jf2xxjBvrbk0ErGYtFgzMJofK6ou6bl8nL2w0DVEtHmyha0lNiM0T69uLEkxYzMzL6gz"
    "SagLso6v/jSxNm6xlawNtgwToilMtG4kECxjrdC0DTQVMs4tbLIHMNiv+S0rLv42Cp2+Ng0xEjAeLy0wsTMVuYytMbYtNoQ15rNp"
    "qsYwAq9uLuAo0jvrOHm2kDHKuAYtZzT1MlwtALnzt/6x7h6HtiipYy27tjOxhim2th254C5zsBC3e7IqJ9a4I7klNIalOLXFKe2u"
    "1TCQKbWzySwjOO4xMrcssEu4XLh3MZms0KWsOEGwcbFRKik93qsysFIwtDjMtwwyHKj1uMsxFbLZNLunbCpKrQsco6vwq+0wD6ee"
    "MQA7RzU+tJW0G7N6OOK8JTOLJ8C25DCiptu1bbOcrFgpVpceL/mubS9pMROj9TCYrxcuDrFatEqczzVONB+06agWKKo4q7gMKhqx"
    "uDC8rTimpzA2NsittiqjLgW0WaxzLbo48bK0M4uz+LRXojWzKjgOMTixEDQ7s3aqPbAZMFK1OjDEOQQ1mLT2NR2vGrQFPOWv2LYD"
    "HIyr0ajSM8q3bbUDswe0d7MKLOkxwKwfsPq17rRIsHIy+SpQsiowNiz5rpC1tSi/NpK1bS0mtaMosahpLQwxerJNOLOxhDDjJ1Qu"
    "STklpFOp8C0KM0A5jymhNeK16K6oKjwQ9zP8NIOwj6Y3t04wlqb1MMssAqQBNVC6iDEvNWQ8PLh5MmIt2Tiwsh23BqzBszmsei9i"
    "K8g0VrQHvT24ejE0OIK1Mp5dN2Is8zDpJL2qKDkVrggyHarbsGWzVKPJsHSx8CwxrUO0qDePt3M0MbQmrEcqYTFosg6nzDT2OECo"
    "dR/LK82yVzDjrDq0NKdGqJk0oK1DK+qxQbWIuP+29LX7qTiq0TOGqugviLf2sNmzhalsr/gxNaufGc4w77DhOZqzqzM9LpAugbBr"
    "uwmu3C7SsYguW7AUtT41giqML/+r5DmBsLu0GyslMco3PbLIKx+zzjjbsei26axaLfO8HLbFseM49aiKMU6v1KynOWgtfjD9tHs7"
    "5LQ4L64h/atVqL4xHbb3sDU0PDJZIEiyLzpusEunETXaMFcyFjaFuGwpVLQtt5G1hLe+qcYwRrQJtAev07b4nlAsbKNdGC2zOatx"
    "NlItdrW1NOst+poEwEiuYLEctWu4vC5wudo2Gyk6uAQ4CzIXtp6uo6+OOHKwS7sflFY1FrKyoA00ryuks2QzYDrTsBq2qa+htjOu"
    "wbWTt9Q6gKLZMzw2+riLtN4saTEXsKu2PbQpux4smbXHtP2zSjBUNaQv7zmWHiOmpay6t5u2JDHiMvAsXjiINEQ8qzgYKFUyqTb2"
    "LLYznTkeOGCuVLMard6vMjmVsdat0DHFtee10CRSN8e0cikUtAex2LCxrhE0zqe1MQ+vJi/0M4is07GZKMU2dapXNhc4RDfUs1Ch"
    "WygIKmSmTinWtYI1UyfIMdYyMifJpmq1LS4Qowe2DQ1CL0CtRbabtYiu2TawLsm56jWHpmqv/jQ4McQ1mTmJm281+7HCNeY6GjHj"
    "pz21g6+FOI80mrbpr0AwgCyUsMSxbTH7uvYztjjmtrC1GLHENcQ1gDzqs/KpZal/Ky8ovTUuM481NKuqLi+yUp6PsHW4gji9sOA1"
    "NjW0KWqrbzN3NuMvxLiiOTA1k4G8tjeplLeetw6JnS5PuA8xNymmKU+3eikPMwMl76vRNY+8hytyp6qyTjVHu6i2DrwFrWegO7L9"
    "MMIz/DYAMNwgAbTMtDAyfRrkMkY3qLFhsCqz9rHwMPApLDYBLBau0irENN6tB6LyufEt/LOvJE07naWGLD4wRbBxtQE4Ziy2I821"
    "sTOqM8CzEiO2rkap2TQ4Lg2umbJZq9CbRq/ur1A4rTQ6LHKrRSugp1UyXCh3sWs0Drh4rRYdmK5Psb00jbDKtpi00TiuLIywki+y"
    "MsE0w7IftXwrhLCSOCafyiZds7csj7WUl5s0TjTkL260x6ysNdI3KLBTsCUxdaNrMaewYrThsa2elqifpIysYS5UIVml97T/q3O4"
    "97D7NBQ0VyOkq7K4d7QpuJI23TMmOj4lHLRtttipOjDgNQQte7SuNXuuIrQtNoWhOiQnqUwlIC6aLi24uaf+tf6s9jEWNPIzuLbu"
    "NqY1viPNM5SwdS2qs3SylbW0NeuihTKFtIIzCyHmsYcrtaZnsQq1eS3vpeWdlS0sMaM037ZnNVYtLThar6wxwzPVNuGyoCsdqB+W"
    "bCOGqZu1XS/gry2wTDBFNgse8SGvs/i1iadCtXuuVC3Or7W06bbcKNc2uC/LNDO0JDWptLqxoKNQNIao+Cb+sb20OLQystM41SwM"
    "MeSo7TQUrqawB63QrVsujbEhKNApYLT+sRKzM7D6Nx4wgTevLc87ozVeNWSwHhcuq/CyQ5TetJ2qZLQAOB0syrb6uv4vrDZ9MHQ4"
    "OLSIqYU0zrhwofmwmqJYtGa2YLiVtKeo2DLkrbW4vzBprlWyti7cLMG2j7gppcOvDqjKMb0ptC1SMD8yeb9wssAuza5kNSywzTBw"
    "rmUzeraTLhYeeiMWtpUyXbZGuFozOTiHNCep2a/HOI0wgrHaLhSw8rHTNKWwpi6Csq61q7hTMEs2faxJMC64MzREMlY8uadTtQyy"
    "GbOKtFW1ZyX6t08oHSw0L/gyHKzEsZAtQrWIsi0tZiAuI/YyHDKbO7yza6aeLyAsvC54L+w74jTmNcwksrY9tqy0bixisjiyVy5T"
    "sBk0abBtuOq2mCt+s+i9HDW+sXwqNbO4rAM5qTJGMiUzwzNaMFAwLTLfPY0tKKvAL9ipCTVXsjGw0bIKr5gvzjd8NhO5oLMgMNk1"
    "P7ihLBIu9jH/MVU7R7RmIEQ027D7NCStVayasSc1N7B6pRUwLLS5riewM7CeNw4ws67AOUUxlDWhNKO1daysOM8tozNerx45ubL6"
    "pFs3njhiqRqsnDRZrQs8kDD+KDsxaKmYt2uuJTzlIz4txjXfsBoyQDjOuk8yKjQFsgotM7LfKqCojStsM6Yz9K0rMlu2K7kbtVG0"
    "/S7WrCitbjnVKyW0bbCKrku12DAmKA4iFLldupE4HbHssUI4QLVguKgyEY3jqG2spjEJNB686rijtJgzwzgdMT81SDBiseitr7JG"
    "tYUjGzLJtoowhrD0sOWoPbUIPAA4KS/2s/u0biTwt/m2orSqM6I4gbSfNbSwmTJQvMO3JrMOKCquYK1tM0exAa7asCMuYrPHs4gs"
    "+jN4tgeyjDj5NJopdrRENQg4WbeHNLivDLRNLjQxkrjTN8cwObmrM7K1CzQjsuct2KxnLJuulLLaNXq2ZqWmuWQtOjc3MpG0cqS7"
    "NEMyjLmXLt8sXC6dudm3lzDRMOkrEDBRNG+ymrbINFKw2zbEMuygijJFnEk0NLBDMzW0mC0vJmYz67XGstEoL7CLtiUki6bPtL0t"
    "crgztL0kErTeNLKwuzarKgM4qDRSNDw0Xa3lNLy00BlHLIeupJrUuda0xbf+sSGtsCehM14uJjgwJWGymDDvr8Q42zV8oOE0XzzX"
    "sRY0MyBJL9ox87PkMMIwGLUhtP+ynqYQN3eesjTANhQwKjleKNE6nbVBtEG1C6lAL9gyUTQNsNQ0mzXCNu6lCzkwM7Wv4aEwM8u3"
    "Ai1hMJIqcS0HMre3HLJRPEa2RCQ4tGw1hLBVNhmojK9eoTK3eK+ytBQwzq/hNs0tizCVsCWpyTEeMCGxmTXFod4yNK5huJ+0nTFk"
    "tWY00DDvNpId6asHsDczbiu/p7KuRTZZJGMpsDA8NFoyOa0bMDy1QLH4r5K01rVvuACzSK81shUoGLSvtkQgmyhssq2zYTDdrOct"
    "UrISryesXazKLu6uU7AgNxiyFrjFKmkuDjG3s/AzsKgwuIasUxXxMcumaDM/qkK4dKveJHEmLq6WJ0ywgikWMWmwd7MJMc8qY6g4"
    "MBut8q3UMF+YArFfMS4eP6qmJbWoTyqpsj447TpvuAKjWyLEKeg1H7D0t1W0ITXgN3K20aX/MpMuzLQKMVGpfycENZeyqCozLKIx"
    "07WFsIo0jTkzs0a0NjZXqSuvSymgNZ4vfrRKrc2hWLQCLNG2ZbLGpWmyVTbYKlq2kTEHtXu2I7Y0OSmp9rHhsFQ0dLJoNayxiSsu"
    "sUYyejAONDwtpzgsqIa1Gx4bK2Yi7qjiN3s0EymJrMewMzV/M1YuB65HMmiybSzdssA1ri3ms9o0nrN4L7+zTrIdMVyv16y6tk6x"
    "qKyArXuyVC72K/I0KCwbpYayLTpWpCKf/LCDKII2jTORtVsw9y+PpRs4SDHWOG211TXbrW4xHrYXrmEsrDLhKtMr0bQKr1CtWLAG"
    "rBE3HjBorzQ2IzV7M4KoTjBTt7+oPrM1NGYmiayNrGW3+SvNN02tUrC6Mgu0M6v8s+Ipga1Qrzi07Kf1NGM6TzAyqx+xLSliu0Ix"
    "l7l+sbOv+q1WLEUrzCJ3tJ8j7a4hNWAs2TSttH28wzWLNeOzFKxcJksn8S8yKcCvOi3FrrgtFDFcqAsyEjHyHk6syzKGK8+sfiwD"
    "r9g4K7YgM1e2BiPmJDqphDTKs0C58zYlt2OhDTEXsqs5STTwLFkyfzKyvLQpga23LwwzgrGkNlm2gzRVrYOyzrU+r680DDZiNmKz"
    "Grc/NNMlU7UxNw40ErXFM+K3/qtisksqXS4UNx2zjilbM3W5Vjg5N3QrSye+umY3yTRXrX40GDVHqRUwUjlDtfAxNK29tCE1+jV3"
    "t2mwxK18NaGx7iZ7tMQx2rQfGYY1lK6eskezGTKdMim0RjTDK342pjGtN1W8Kzc0KmO1hbOqs7Ex+C9FLy6zJCxxtBwzVDWJMBSo"
    "dLCql9YqOjCvNYMsGCsJLl+2krcdtGuv9zR9sM2tYrFRtBY1f6hZtYItJ7ATMEo8Yi93q3ew27P8sD2wbrINoUWzaDP6NVYfzzHs"
    "L2E3D6u1Nlq1vqYbOVA0YrYItjguta0Rtg0v6q52KKMtCjChLak3W7lJNgCsmTE4NPs7zyaQrDqsGjcsHQ62ZjQOt142qKioOMmt"
    "rTbrOQ2yLDMEMfQ1JzROOAm00zXlLCu07a61tCQ0XzKtKsYyybD5NuYtpq9sLQSwYTVmsdG13aGaqNAzzbwGqz0xOakmLpK5fjg1"
    "OAU1dTAfMrWz5DVmNgizerYrKGiwwjBmsBumk7QFKwmmJDKpsA2vsTCUJwuv7rwwMM9AxqARr5qnFjwtLVG2aytaK4OveCw/Jy0x"
    "G6usmK6keKqlMpoz3i3/sIctZquzqEo0HSWrpKk1UqWdqDE2TjNhs+iyHS50rDus1Kyusl6tRCkYKpCs9zlFKVquDiwEGdgopDFH"
    "N3Cy2KjiIEsuErQFPxYwNCiEqnuzj6BqI4Sw9TAhHLW1uaLKrmEsTS3fMKuq/y8gMBusQC8CMIseFq28pYqqW6ZcKAUr+KmnqMO1"
    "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"
    "+jasrT8pArW8OMq3hbWqOKIjdyjxMWu1IjPONTwxW7D0NiktZDbXrgK4JrXWtogxADlXIlAmyzSBL6m0VbUbJIcoibcVHba1RLNV"
    "L4WqzC+BLz+1GSl/t1gy6jBuptA2abRdsaOjsTZquMAtE6UXtkald7M2tdS0ebLUMqc1gyxrsU2r1zbLL9etlbekNfcdIrRGNyUy"
    "UKH5N1I5TLFpLpIzRDp9Lb2q4ahdNF42hTkosm8uObnhsI20krH5smk1YjWGtOqrqjjQNcU3ETFMNNKiJaWAJ4y63ac0InqrvLJx"
    "uGw5WbSKM4o2urYCL28upLLONGiwKi/sJq0xirQ8uPchkDFfK1w0aTRhtrw1NrF5rxqtX7FjO82lkhjfMR81hLklr5i4r63uN6K2"
    "5zSKrSy0dLcPLVOx4TddsB40si+WrCU0UbGNtuktjjH8MyI2LbhkqckwbbX2sK64u63yNKG33jfrNbQ0z64QLWa0chxwLV0xdLTQ"
    "NVUw6i+msvWwtDiCNYSvjTCEuOiwNzEptXczKaskr040A7TkuM2eGDGxL+g4yKrupbi0Iit9pmG4e7AguP2jZbXstYGqobWKKlmx"
    "Iy2WrSYx36wzO3IwCK7brrcwXDoNOJI2DqmorS62+LMqt981NzPLtdYzO61VMqywqTc8s7yUxbRNNzsyTyBUnrQ1cqi7sxw1gTDt"
    "MLw1/7ZfLmCxx7FLONquTDiNtZm2TrGCth60BK3gKQQznKQOMdcwJzGHrV2yFTFOM645qTbyMTyuVrAvsTw45TRSsbG2pTVRtUs1"
    "yjEAq5W5ZrT8s+MrrawftWO1yC0uJ8stcjQIu9g4BrUTOPO0RTTGLZK1QzB+s584ECgeoXa41DWPqwe0YLVFroO1ebecsF80Qyda"
    "Ogo1Jbh2OIA0HCE3rHCyZbTqNRsxR7WXNnM4w7A3tU4a+DBwOL42w7QTNza2I7QWJWY20DTpJ16yYi8ElgAuLy/aJAuxjDbVL1a2"
    "8SxGNLq5pqhfqLo8nbIROLg10Ta5N2Y2qTIfsno08DP4s2O5sqv7ttS0/7S3q/OrJTmftVGthDHHsSUyibhRPH20tK1KtjmyrrYy"
    "thiuk64NsUmrNzoIuQi3iDTUKmc7wDbxORE3JDdbtNWt8rhZqjQ2zjsFulA55jhgok80IbcgMAcxP6qqtuw9JCd5sBQw+Sj1NFms"
    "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"
    "aLJYLVq0QS6zMmew8TH8N9ur3KyLKeQ0ca3Qspq1JzhbsB8x5jBLN9KroK3+Pkyo8qDDNGavXa8YtAS1JKq+JcCpKLZXrUe2Yrv1"
    "mwi3aDJlJTE6FyRqqIG4BTQwL4WoELGIowOztLF2s2SqArRLqE8yZiTjLdA06DNasDmiZCc7MVWzSTZyoCAeEi9YLFQtDTDcH+Wn"
    "KrDWsoA1KrBtMvOljC6iLO2rKjQ2MJQlAzBqNvI4dKoPsdSwpjyUMO8zSbRKND+xHyCYqaevAaxHsBcxcS4FrkSutjB9NGgysLQa"
    "srgvTTuXqq+3/TQbMyel4rAeK5W1ArRorSisEKIyMLOtxqEfKuG0DC0VL20pTDNILkE1jzVgrMckDq0oGDUoUi1QrdO0BbUoqMmx"
    "Sxx0LhQtOiyxrjKvFjioMdexzy+lNpg08zQcsEyqKrbEJ+Ix8jMMsnUtKKdWs1csRKpWsiwiliztLcU0yS2hLWu2eS5/KQww2jFh"
    "sKy2gDIlLT6tgyketXGwjzeYLTEna7SQskmvxK0Hnx01eiqwL1k0EbX/JOQzDjJDtJ+yz7NWrOst7ap+pis2AqwLt6M4qi3OKsmq"
    "yrRYqc6tIzOssK+sgin3o2w0aJ5QMa+qdbDLo4ul67EAMTCu+zI4pp8pIi4+KSqotCi9sWmoO7NsKFSwbrFqLZe0yDI0pSa1njOu"
    "K6exDLQbrR+x0K/6ovyxEzBDoIQxKzRylAoxCy5cNMQ23DD8NUM0h69CqVArFjF+LdgrmrK9sFEqVTM+PIg0x7fWrFysLDZANPGu"
    "/6tXq8MlLDVbMTG2bDdpNA20A7G+N1ksmqWcLvm457GlsmOf/yPXNHs1N7i/qVYsKLLuL8wv1rOHK86yWbSkIISu4aeAsDaY8q5P"
    "INuhzjOStV4uwS/7rrunwjfOsgu1nSxsMEwzKzcisVUozDJzOBszFbPWLKKwpLQgrpiokbaVKggxNy+gIBsyZbF4rnizRTV5rIYv"
    "bzD6q12uIzG1sRCxczdUtJ+sVS3rsiIxoLImtusyUiqXLmur2yybJgmq4q1cJxctYChXOawx7C1+MLUqHbCdqiywvRgTqRembycb"
    "N5As95iMny2mP6t6MeEkU7HanJgtEqlTnpwwNSQYLSU0NzSSr5m20pc/LV8wY54qMtwsw7Q7NkqyLy8QJrYtWqmYsWUu7yJiMK2o"
    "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"
    "TqlbrdQgLyRtteQs5JjMNBQ0sKzus0SwTi8EMK8nnKHyPDIt8C/rsCQw3S6aM6YtAq/Jq0wv1iVpM5YySTChshulv6siquU59ilQ"
    "JqykzTRjLe2Uf7TjtQK2BbJwKYgomLKVsCm1Zi9HNG+tgKu4L/UxaZ1orkC2FLEzlUCxmTOZNDIg1qkRL9YwTLPaLuWjhLTes8Up"
    "4x8/L5yr27CeMJA0CquxtW8t1atfKrQu16pnLoAtKZ+rsAQsoiavMKwwJLK/MA2xEK44rSCsnbZis0G1Nq+HJfivFy0cMduwbSEv"
    "O6gyi7BJMu01hCkGrsK5PbbyqGYi7C/wsbasSbBxsOYcHrbzL7or+rPUskU4Zjj+JD8v4jmSrx0XjC63s5ysdbE5sXq1Iy9CtO0o"
    "+TAjrru+hTPKMISwoa+UN7mybinUrVahlquULtIzarFSNxQgvylZq280Wy/esLeuOKBHNDQ52zSfqdmrTqy3LysnELDaLUa0+bC2"
    "NJSWhLB/MLSziDTWKzGt+ifKnOQpLq/prEgyajIvLrYqSDf3snEx6DaUo6GwgahYLAs0VjIMLvKtY6pnK1YvPBhNqTg5naopKCYw"
    "ji4xMhu0869is7MyAK2xskqzQDS5tP+knqbFrLIwW7F4Kwuuv67iqBG0YCtLNX4sTqQlsQ2uTbVVs4M0iK1OsFqufjC8MQa37Sqz"
    "tGgyha0+rEW086j8MQuzxDORq7o1l6gVM3s037IzsUKlWioQsXK4GrEuKsgj7awgO5qst6uaMOW1lLEdJVkvv6n5MwGmSafLJjIf"
    "aq4suc0sZzIHtJwtxSyqsFgxkKfeK1I2EDQTtQk0IS/tMTy27S+4MgouGikjMl04lzluKsatuqhvp0a1UJaatlW3p7CBtcuoRjEZ"
    "NT2uJSxRp3EqvjgysTAbyzLROE81H7ODNUErbDQVuMyyfakbsG81rTQktimx37fIsqCzhrWQMWYwhTCrKXq0GbC/ucE49i/nr7W3"
    "vKpDta00fRNzMCWpvyx0r6cyvrOaLv+oNLR2P9w1R7OrqQe2wSgKK482HzLQMckwezLdo5OmnSg6sAOybikpLak1UrtwsAw1m7jd"
    "rMGk5i/8rPW5uTHVMOgu87BFtdItGCclt4uxlTMCK1SyAyyELmk1/TW4OYO3ojP9JPG1bTbLrFwwpbNRLLmo1TeJtvsv5bBPNCcp"
    "VrFpsbOna7FSs0Iu0jUeo380QyuAN800pR5zL5e1q6tiM5izvCKzsGox6KsDNOM0ibEhNECbfrTBskmv7TGpMlE1uq2TL644UzcT"
    "MiI0DK61LSK6Qj3PqQsldiTprv4imrTmrYuaRzQcMp63VjFputIsmC/CLBmy8ityIbOrXyztrlWnUrH4rDMkKzHhLgYooa3VnTIo"
    "36kqn6SnHDl+oCyluC2nL9+u4qY+JhG0Ai1hpM2lHq1WMIku6pR+I48tLKZANlCqkRzWqs6rkC6wJte557HZsUKsiiwDKqAnNbMi"
    "sA0xMCzCJ0cxnLDFoCYqVym7sAKoZB/8sqGvsjNoKfsqviyMpX2yVLGpKH21JCUDLq4nMyqvoD+xgCqrL7WsMicKsFEoD5qNgjEw"
    "p6wdH4WxGq43szs0nCy+qfatRSxVpDUsH6i4qUSfsauqrvQqgqYgLPMwrCibJdswEjqFIlup9rHQKNEgiSoGr+cpk6yMrtWm76gg"
    "LCQv3qNQqzyw5y9IMFKg2as7r5w42SzbHC05tihCrTm0YS66KU+x/6ofLQkpSK0YJpss5a54vUurCTIaLU6r2zj4sqemtbAhqMqh"
    "VCUuLB0s8zEzMv+n/SxKMBetGigwn4AvUiuuNz4rfCqmoYIlIyxhLqwkO6+lqv8sy62iLestxqRDMKwnSLB5qS0sXC+LKvSwlCmr"
    "rF+szqqHKUQzD6+LqLkuui3FqyiiySKsGT+zs62yI2SqDCt6LwqqfrIgLh8uKCgrMK4oWqPFqu6dnbByMSOla6xCK1wvSrM8j+e0"
    "FrBnJp0eAjdTrIchq5vXqwYo8q8zqoAvozSgNPq3ULU2tTM4N6fisSA4+K6bsPe396WTLFc31q9PLi8vIKIVN66w9riMsAkspymv"
    "N1g2tTFDMoAtMLQKtyk06bQotag5NzagpfGzvCpIJt0xEzBBLfYmQzdCIwMvFrN5roU6cDmQqrm4qrb5Lz8yebURrQWqdLbMOpsu"
    "erk8sGMz8rDsOXqoZDatNGMzILSLMImwYbgnMEW2u69jNZMz4Lj9vJ2dK7JCrii047i1Jb60ZApDOJ4xrTOMKAI0diEas4e6gqyb"
    "L0M0k6xfOBIyojiysv82YLgLLuK4qjhoOqiswjCNM5S26rWcNlg4IyuDN4W4fTNIsxWtWjfZs/mwEI0ssiO1TLoVrsIyzjbLNcQx"
    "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"
    "jBKcN6qwEazwMEU0vzJMkvswEDAgKyoxdbg4r2g18DPCoBszd6v5spE2JLa3s2S1sC7or2Az5bDeKq0wwjW1vK2t7S8jMkWzWrQt"
    "uDCrjzm0OCcrcbBkMS0jvDQ8NbmyGbdXMmMrCzXlN/0p3TfvMzqqDbKaqnk46ziCNv+vNzT8mnEoEzhIMGs0WCvJtTU0PzQLrBex"
    "7DXyqZI4obrZs562YSgir2k2QzbiuSSzbiQ3JHAmTqKJJGc2fSwqOckxkDXOKO2hVSzkN/SvyDmONDI4PbXIrOO45DQNNCC1G7AF"
    "s7ouMLjMNJw2tS0YsHwwvjNVNWe0XrE8MmAv9awvOumotrdgrGW35rWWMF4wGzafrrK43a7As/UxV7BxNFI5AzHGL+48bjYqlqm1"
    "7jVFNL2xMK+QLpeu1LY9NnW1ATXCMos3lrb+O5gsbiyANzo4ljVRsL43F7M/o5AzAjX+p6835zM4FBI5l7TmtcgjrS/xsmWombFr"
    "MlWyZzhwuRa1ezh9JB6117MbO9e0SjaKMwW5vCo1uPQ3njl4NVCy4TWXL0Wu7i7AtNiyI7J/McIsB7hBNAawy7AIq54tlTMANGe2"
    "IjWHqZ6ysr0vNgM3+awDMeelZK7QMQ4nOy60OWi1KTSbvhy5RrypOZI5VzsOtO02HSvSqaErFp4GNxi1OTGMtsqwHh11scAwdKyK"
    "HSc05TIeGoS3yrDcNSi277blMmo4ILFcNGOswCwnvBWxu7l9sF8kwqXFNykvQSTasgSnJaz1sKE1QSD+JUC29DwPOLo5nxUxtmE2"
    "RqdONEg0PbNnsCQzWLq4tqshO7insOK3tSzcq9s3a7E3qw84ky2+Lc2vmLO3nUiprjbDsG+2tDRssF01gbWaNxssOyQCtjsotjEa"
    "MqAtZzdLtSipWbONMKQmJjblr9Kp5S/HslWwQrPUNgSq7rfTMmmxWyxnqBKxK6hJuC45DKrhNEW0zbnvMFSutC0YtoIzOjWjoaOz"
    "qzGFJH+047EuLOg1QindscA3PrY3tnuuJSYMtQ629KhgOUO2PqrZKMi51zOHsa4yqzC5suI2YT1FOVUzUbCSOF6v5C2cLx6wfy3D"
    "Kxc2y7ZANDG2FbiLO1I3ozmpqWE8yyZhtwm0KybRMlIp2i48MHorArIbLyg10zvPtr2r2rGhM60zODnTpVqv8apAMia4SrIPOrex"
    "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")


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
