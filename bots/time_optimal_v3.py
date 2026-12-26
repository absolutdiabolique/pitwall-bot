"""PITWALL bot (API v3): minimum-time racing line, exact-model tracking, simulated traffic decisions.

How it works, in the order things happen:
  init()    finds the fastest line for this track with a lap-time model (gradient descent on lateral offsets), then the
            fastest legal car setup for that line. Takes about 2 s. refine() keeps improving the line during the race for
            the real wind, road grip, wetness and tyres, and install() blends each new line in ahead of the car.
  drive()   predicts the car one control tick ahead with the game's own physics, plans speed over the next 320 m from the
            grip it will really have there, and steers almost dead-beat onto the path.
  traffic   plan_moves() simulates a few lanes 2.4 s ahead among the predicted rivals and takes the best one; slide_out()
            decides whether to brake after a knock.
  strategy  tyre_plan() / want_pit() choose compound and stops from wear and the rain forecast; ers_plan() / lap_energy()
            spend the battery where a joule saves most time; quali_step() runs out-lap, one flat-out lap, in-lap.

Needs numpy. Measured results and the reasoning behind the constants: README.md and notes.md section 7.
"""
API = 3

import math
import random
import time

import numpy as np

# ---- tuning ----
REPLAN_AT = 0.10      # re-optimise the line when tyre/wet grip has moved this much
SCRUB = 1 / 240  # speed lost to turning: k^2 v^3 dt/2 at the game's 120 Hz physics
PLAN_GRIP = 0.97      # grip fraction the racing line is optimised for
GRIP_USE = 0.985       # fraction of true grip used for cornering in the live speed plan
BRAKE_USE = 0.97      # fraction of the friction circle used while braking in the live speed plan
EDGE = 8.2            # m, furthest the car centre goes from the centreline (white line at 7.5; past 8.5 all wheels are off)
KERB_SOFT = 0.08      # m, blur of the asphalt/kerb grip step seen by the line optimiser
POLE = 0.55           # closed-loop pole (per tick) of the path-tracking law
PIT_WEAR = 0.72    # wear we never want to drive past: grip falls off a cliff after 0.75
PIT_LOSS = 28.5    # s, what a stop costs (lane, service and cold out-lap)
CAR_LEN = 5.6         # m
SIDE = 2.55           # m between car centres that counts as clear (cars are 2.0 wide)
LANE_ACC = 9.0       # m/s2 of sideways acceleration a lane change is sized for
ROOM = 7.75            # m from the centreline that a sideways move may use
DWELL = 14             # ticks a chosen lane is kept unless contact looms
STEPS, DT = 16, 0.15  # horizon of the traffic rollouts
LANES = (-7.2, -4.8, -2.4, 0.0, 2.4, 4.8, 7.2)
SPEED_W = 1.5        # s, what a m/s at the end of a rollout is worth in metres
STAY = 1.8            # m of progress another lane must gain before we change our mind
LINE_BONUS = 0.8      # m, preference for being on the planned line
FOLLOW_B = 11.0       # m/s2 of braking advantage assumed over the car ahead
PLAN_S = 2.0          # s, wall-clock budget for the optimiser when the bot loads
REG_A = 0.005          # line cost: s per (lateral grip usage)^2 summed over nodes (keeps demand low where time is flat)
REG_DK = 1000.0        # line cost: squared change of curvature between nodes
ERS_HARV = 0.35       # harvest on the throttle where a joule buys less than this share of the going price
BIAS_GAIN = 0.0      # brake balance shift per degC of front-rear temperature difference
KNOCK = 1              # brake out of a slide that would leave the road
SQUEEZE = 1            # drop back when a car leans on us at the edge of the road
WILD = 1               # expect cars that are off the road or crawling to come straight back across it
CROWD = 0.05            # share of grip held back in corners with a car alongside
TRUST = 0.0            # m a car beside us is expected to come over into our space
POLISH = 12           # restarts of the line search while parked before the start
ITERS_TICK = 5        # line-optimiser iterations per control tick (about 1 ms each)
STINTS = 1             # plan all remaining stints together instead of pitting at a fixed wear
GATE = 1               # leave the line only when a car on it costs us time
OFF = 3.0              # m, what being off the planned line at the end of a rollout is worth
MIDLIFE = 0.94          # the race line is made for tyres with this share of their fresh grip
ML_LAPS = 14.0         # in races shorter than this many laps the tyres stay fresher: closer to full grip
FADE = 2               # after a knock, let the offset from the line fade out instead of following the road
ARC_W = 0.003
ARC_A, ARC_R = 0.3, 7.4
DEV = 1.4              # m off the path before it is planned afresh from where the car is
HOLDS = 1              # rivals may stay in their lane as well as move with the line
QW, QO, QB, QC = 60.0, 15.0, 150.0, 0.95     # choosing the way back: m per m too wide, per m/s too fast, per share of grip above QC
REPATH = 1
QT = 250.0              # m, what a way back that may leave the road costs
YIELD = 0.4           # m a car alongside has to be ahead before we expect it to take its line and make room
HORIZON = 80          # path nodes (4 m each) in the live speed plan
AUTO_SETUP = True
TYRE_LEVEL = 4
SETUP = {"downforce": 3, "drag": 10, "battery": 0, "tyres": 4, "weight": 4}
STATS = ("downforce", "drag", "battery", "tyres", "weight")

P = {}
TRACK = {}
LINE = {}             # the planned line, see _finish_line()
CENTRE = {}           # the road centreline in the same form
CAR = {}              # per-car runtime memory


# ------------------------------------------------------------------ setup / physics numbers
def effects(lv):
    m = 800.0 + 1.8 * lv["battery"] + 12.0 - 2.4 * lv["weight"]
    kd = P["k_down"] * (0.94 + 0.012 * lv["downforce"]) * 800.0 / m
    cd = P["k_drag"] * (1.06 - 0.012 * lv["drag"]) * (1 + 0.010 * (lv["downforce"] - 5)) * 800.0 / m
    return kd, cd, m


# ------------------------------------------------------------------ minimum-time line
class Planner:
    """Lap time of the line c + n*N under the game's own friction-circle model, with an exact adjoint gradient,
    minimised over the lateral offsets n (one per 4 m) by FFT-smoothed Adam."""

    def __init__(self, tr, mu, kd, cd, m, w):
        c = np.array(tr["centerline"], float)
        h = np.array(tr["heading"], float)
        self.cx, self.cy, self.nx, self.ny, self.N = c[:, 0], c[:, 1], -np.sin(h), np.cos(h), len(h)
        self.mu, self.kd, self.cd, self.m, self.w = mu, kd, cd, m, w
        self.pw = [P["power"]] * self.N
        self.hd = np.unwrap(h)
        self.mus = np.full(self.N, float(mu))
        self.tail = np.zeros(self.N)
        self.kerb_at = tr.get("half_width", 7.5) - 0.02
        self.best = (1e9, np.zeros(self.N))
        self.gen = None
        self.wetness = 0.0
        self.v0 = None                                      # entry speed of a lap that starts and ends at the line
        self.thin = [1.0] * self.N                          # drag factor per node (DRS)

    def env(self, wind, grip):
        """Real conditions: wind vector (m/s) and grip multiplier per node."""
        self.tail = wind[0] * np.cos(self.hd) + wind[1] * np.sin(self.hd)
        self.mus = self.mu * np.asarray(grip, float)
        self.best = (1e9, self.best[1])
        self.gen = None

    def ers_plan(self, k, l, sf, start_mj=0.0):
        """Where to spend and where to harvest battery energy: nodes ranked by lap time bought per joule."""
        kw, hv = 150e3, 250e3
        lam = 0.0
        for rnd in range(3):
            T, V, _, _ = self.lap(k, l, True, sf)
            dt = l / V
            src = np.array(self.src)
            acc = np.roll(src, -1) == 2                                      # the step node -> next is accelerating
            worth = np.where(acc, -np.array(self.val) * 2 / self.m, 0.0)     # s per J added at this node
            usable = np.clip((P["max_drive_accel"] * self.m * V - P["power"]) / kw, 0.0, 1.0)
            decel = np.maximum(0.0, (V * V - np.roll(V, -1) ** 2) / (2 * l) - self.cd * V * V) * self.m * V
            brake_in = 0.85 * float((np.minimum(decel, hv) * dt)[~acc].sum())
            lo, hi = 0.0, float(worth.max()) + 1e-12
            for _ in range(30):
                lam = 0.5 * (lo + hi)
                dep = (worth > lam) & (usable > 0.02)
                har = acc & (worth < ERS_HARV * lam) & (V > 60.0)
                out = float((kw * usable * dt)[dep].sum())
                back = brake_in + 0.85 * hv * float(dt[har].sum())
                if out > min(4e6, back + start_mj * 1e6):
                    lo = lam
                else:
                    hi = lam
            pw = P["power"] + np.where(dep, kw * usable, 0.0) - np.where(har, hv, 0.0)
            self.pw = pw.tolist()
        self.worth, self.price = worth, lam
        self.flow = np.where(dep, kw * usable * dt, 0.0) - np.where(har, 0.85 * hv * dt, 0.0) - np.where(
            acc, 0.0, 0.85 * np.minimum(decel, hv) * dt)                     # J taken from the battery at each node
        T, V, _, _ = self.lap(k, l, True, sf)
        return T, V

    def geom(self, n):
        px = self.cx + n * self.nx
        py = self.cy + n * self.ny
        dx = np.roll(px, -1) - px
        dy = np.roll(py, -1) - py
        l = np.hypot(dx, dy)
        dxm, dym, lm = np.roll(dx, 1), np.roll(dy, 1), np.roll(l, 1)
        q = np.hypot(dx + dxm, dy + dym)
        return px, py, dx, dy, l, 2 * (dxm * dy - dym * dx) / (l * lm * q), q

    def surface(self, n):
        """Grip multiplier (and its slope) from running over the kerbs."""
        z = np.clip((np.abs(n) - self.kerb_at) / KERB_SOFT, -30, 30)
        q = 1 / (1 + np.exp(-z))
        drop = 1 - P["surface"]["kerb"] + 0.12 * self.wetness
        return 1 - drop * q, -drop * q * (1 - q) / KERB_SOFT * np.sign(n)

    def lap(self, k, l, grad=True, surf=None):
        N, g, kd, cd, m, pw = self.N, P["g"], self.kd, self.cd, self.m, self.pw
        amax, bl_, tl_, roll = P["max_drive_accel"], P["brake_limit"], P["traction_limit"], P["rolling"]
        ka = np.abs(k)
        mus, tw = self.mus if surf is None else self.mus * surf, self.tail
        # corner limit: |k| v^2 = mu (g + kd (v - w)^2)
        den = ka - mus * kd
        b_ = 2 * mus * kd * tw
        c_ = mus * (g + kd * tw * tw)
        den = np.where(np.abs(den) < 1e-7, 1e-7, den)
        disc = b_ * b_ + 4 * den * c_
        vc = (np.sqrt(np.maximum(disc, 0.0)) - b_) / (2 * den)
        big = (disc > 0) & (vc > 0) & (vc < 120.0)
        vc = np.where(big, vc, 120.0)
        cap = vc * vc
        K, Lg, M, W = ka.tolist(), l.tolist(), mus.tolist(), tw.tolist()
        U = cap.tolist()
        src, du, dk, dl, dm = [0] * N, [0.0] * N, [0.0] * N, [0.0] * N, [0.0] * N
        i0 = int(np.argmin(cap))
        sq = math.sqrt
        for j in range(N - 1, -1, -1):
            i = (i0 + j) % N
            n = i + 1 if i + 1 < N else 0
            u, kk, mu = U[n], K[n], M[n]
            v = sq(u)
            va = v - W[n]
            q = va * va
            qu = va / v
            a = mu * (g + kd * q)
            au = mu * kd * qu
            la = u * kk
            t = a * a - la * la
            bl = bl_ * a
            if t > bl * bl:
                f, fu, fk, fm = bl, bl_ * au, 0.0, bl / mu
            elif t > 0.0025 * a * a:
                f = sq(t)
                fu, fk, fm = (a * au - la * kk) / f, -la * u / f, a * a / (mu * f)
            else:
                f, fu, fk, fm = 0.05 * a, 0.05 * au, 0.0, 0.05 * a / mu
            sc = SCRUB * kk * kk * u * v
            f += cd * q + sc + roll
            fu += 1.5 * sc / u
            fk += 2 * SCRUB * kk * u * v
            h = 2 * Lg[i]
            x = u + h * f
            if x < U[i]:
                U[i] = x
                src[i], du[i], dk[i], dl[i], dm[i] = 1, 1 + h * (fu + cd * qu), h * fk, 2 * f, h * fm
        thin, f0, laps = self.thin, i0, N
        if self.v0 is not None:                             # one lap from the line, not a steady state
            f0, laps = 0, N - 1
            U[0] = min(U[0], self.v0 ** 2)
        for j in range(1, laps + 1):
            i = (f0 + j) % N
            p = i - 1 if i else N - 1
            u, kk, mu = U[p], K[p], M[p]
            v = sq(u)
            va = v - W[p]
            q = va * va
            qu = va / v
            a = mu * (g + kd * q)
            au = mu * kd * qu
            la = u * kk
            t = a * a - la * la
            pa = pw[p] / m / v
            if pa > amax:
                f, fu = amax, 0.0
            else:
                f, fu = pa, -0.5 * pa / u
            fk = fm = 0.0
            if t < f * f or f > tl_ * a:
                if t > tl_ * tl_ * a * a:
                    f, fu, fm = tl_ * a, tl_ * au, tl_ * a / mu
                elif t > 0.0025 * a * a:
                    f = sq(t)
                    fu, fk, fm = (a * au - la * kk) / f, -la * u / f, a * a / (mu * f)
                else:
                    f, fu, fm = 0.05 * a, 0.05 * au, 0.05 * a / mu
            cp = cd * thin[p]
            sc = SCRUB * kk * kk * u * v                    # turning costs speed too: the sideways part is thrown away
            f -= cp * q + sc + roll
            fu -= 1.5 * sc / u
            fk -= 2 * SCRUB * kk * u * v
            h = 2 * Lg[p]
            x = u + h * f
            if x < U[i]:
                U[i] = x
                src[i], du[i], dk[i], dl[i], dm[i] = 2, 1 + h * (fu - cp * qu), h * fk, 2 * f, h * fm
        V = np.sqrt(np.array(U))
        s_ = V + np.roll(V, -1)
        T = float((2 * l / s_).sum())
        if not grad:
            return T, V
        gv = -2 * l / s_ ** 2
        A = ((gv + np.roll(gv, 1)) * 0.5 / V).tolist()
        gk, gl, gm = [0.0] * N, (2 / s_).tolist(), [0.0] * N
        val = [0.0] * N                     # dT/d(speed^2) carried by each accelerating step (for the ERS price)
        for j in range(laps, 0, -1):
            i = (f0 + j) % N
            if src[i] == 2:
                p = i - 1 if i else N - 1
                a = A[i]
                val[p] = a
                A[p] += a * du[i]
                gk[p] += a * dk[i]
                gm[p] += a * dm[i]
                gl[p] += a * dl[i]
                A[i] = 0.0
        for j in range(0, N):
            i = (i0 + j) % N
            if src[i] == 1:
                n = i + 1 if i + 1 < N else 0
                a = A[i]
                A[n] += a * du[i]
                gk[n] += a * dk[i]
                gm[n] += a * dm[i]
                gl[i] += a * dl[i]
                A[i] = 0.0
        self.src, self.val = src, val
        F = np.where(big, 2 * ka * vc - 2 * mus * kd * (vc - tw), 1.0)
        Ac = np.array(A) * (np.array(src) == 0) * big * 2 * vc / F
        gk = np.array(gk) - Ac * cap
        self.gm = (np.array(gm) + Ac * (g + kd * (vc - tw) ** 2)) * self.mus
        return T, V, gk * np.sign(k), np.array(gl)

    def grad(self, n):
        px, py, dx, dy, l, k, q = self.geom(n)
        sf, dsf = self.surface(n)
        T, V, gk, gl = self.lap(k, l, True, sf)
        self.T = T
        gsurf = self.gm * dsf
        d2 = k - np.roll(k, 1)                                   # keep curvature small and smooth where time is flat
        ay = V * V / (self.mus * (P["g"] + self.kd * (V - self.tail) ** 2))
        T += float(REG_A * ((ay * k) ** 2).sum() + REG_DK * (d2 * d2).sum())
        gk = gk + 2 * REG_A * ay * ay * k + 2 * REG_DK * (d2 - np.roll(d2, -1))
        lm = np.roll(l, 1)
        dxm, dym = np.roll(dx, 1), np.roll(dy, 1)
        ex, ey = dx + dxm, dy + dym
        gcr = gk * 2 / (l * lm * q)
        glq = -gk * k / q
        gs = gl - gk * k / l - np.roll(gk * k / lm, -1)
        gdx = -gcr * dym + glq * ex / q + gs * dx / l + np.roll(gcr * dy + glq * ex / q, -1)
        gdy = gcr * dxm + glq * ey / q + gs * dy / l + np.roll(-gcr * dx + glq * ey / q, -1)
        return T, (np.roll(gdx, 1) - gdx) * self.nx + (np.roll(gdy, 1) - gdy) * self.ny + gsurf

    def steps(self, sched=((60, .6, .1, 400), (30, .3, .03, 800), (15, .1, .01, 1500))):
        N, w = self.N, self.w
        om = 2 * np.pi * np.arange(N // 2 + 1) / N / 4.0
        for lam, s0, s1, iters in sched:
            H = 1 / (1 + (om * lam) ** 4)
            m, v, n = np.zeros(N), np.zeros(N), self.best[1].copy()
            for it in range(iters):
                T, g = self.grad(n)
                if T < self.best[0]:
                    self.best = (T, n.copy())
                g = np.where(((n >= w - 1e-6) & (g < 0)) | ((n <= -w + 1e-6) & (g > 0)), 0.0, g)
                g = np.fft.irfft(np.fft.rfft(g) * H, N)
                m = 0.9 * m + 0.1 * g
                v = 0.99 * v + 0.01 * g * g
                vs = np.convolve(np.r_[v[-15:], v, v[:15]], np.ones(31) / 31, "valid")
                n = np.clip(n - (s0 + (s1 - s0) * it / iters) * m / (np.sqrt(vs) + 1e-9), -w, w)
                yield it

    def run(self, budget_s, sched):
        self.gen = self.steps(sched)
        t0 = time.perf_counter()
        for _ in self.gen:
            if time.perf_counter() - t0 > budget_s:
                return False
        return True


def _finish_line(pl, n):
    """Everything drive() needs about the line, as plain lists."""
    px, py, dx, dy, l, k, _ = pl.geom(n)
    hd = np.unwrap(np.arctan2(dy, dx))                        # heading of segment i -> i+1
    sf = pl.surface(n)[0]
    T, V = pl.ers_plan(k, l, sf)
    cxs, cys, cdx, cdy, cl, ck, _ = pl.geom(np.zeros(pl.N))
    N1 = (np.roll(n, -1) - np.roll(n, 1)) / (cl + np.roll(cl, 1))
    CENTRE.update(N=pl.N, px=cxs.tolist(), py=cys.tolist(), dx=cdx.tolist(), dy=cdy.tolist(), l=cl.tolist(), k=ck.tolist(),
                  hd=np.unwrap(np.arctan2(cdy, cdx)).tolist())
    LINE.update(ka=np.asarray(k), na=np.asarray(n), surf=sf.tolist(), n1=N1.tolist(), kc=ck.tolist(), worth=pl.worth.tolist(), price=pl.price, n=n.tolist(), px=px.tolist(), py=py.tolist(), dx=dx.tolist(), dy=dy.tolist(), l=l.tolist(),
                k=k.tolist(), hd=hd.tolist(), U=(V * V).tolist(), T=T, N=pl.N, src=list(pl.src), val=list(pl.val))


def install(pl, me):
    """Switch to the improved line without moving it under the car: the old one is kept next to the car and blended
    into the new one over the next 2.5 s of road. Half a lap later the rest is swapped in as well."""
    n, j = pl.best[1], CAR.get("j")
    CAR["again"] = None
    if j is not None and me["status"] == "track" and me["speed"] > 10.0:
        old = np.array(LINE["n"])
        i = (np.arange(pl.N) - j) % pl.N                    # nodes ahead of the car
        up = np.clip((i - 2 - 0.1 * me["speed"]) / max(20.0, 0.6 * me["speed"]), 0.0, 1.0)
        dn = np.clip((pl.N - i - 5) / 25.0, 0.0, 1.0)
        w = np.minimum(up * up * (3 - 2 * up), dn * dn * (3 - 2 * dn))
        d = (1 - w) * (n - old)
        if np.abs(d).max() > 0.03:
            n = n - d
            CAR["again"] = (j + pl.N // 2) % pl.N
    _finish_line(pl, n)
    mv = CAR.get("mv")
    if REPATH and mv is not None and mv.o is not None and mv.xo < mv.o.L:      # its offsets were from the old line: plan it afresh
        CAR["mv"] = None


def refine(state):
    """Keep improving the line while the car runs, for the race's real wind, road grip and tyres."""
    pl, me = LINE["pl"], state["me"]
    w = state.get("weather") or {}
    cells = CAR.setdefault("cells", {})
    if state.get("ahead") and "lines" in state["ahead"][0]:
        for p in state["ahead"][::4]:                       # one look every 40 m of road
            q = p["lines"]
            c = int(((me["s"] + p["d"]) % TRACK["length"]) // 40.0)
            cells[c] = (q["left"]["grip"], q["center"]["grip"], q["right"]["grip"])
    if me["status"] == "track" and not me["sliding"]:
        tg = me["tyre_grip_factor"] / max(0.3, me.get("road_grip", 1.0))
        CAR["tg"] = CAR["tg"] + 0.004 * (tg - CAR["tg"]) if "tg" in CAR else tg
    ref = CAR.get("ref")
    need = None
    wet = w.get("wetness", 0.0)
    if "wind" in w:
        if "env" not in CAR:
            CAR["envw"] = wet
            if me.get("setup"):                             # the car we were really given (setup() is skipped on a hot swap)
                pl.kd, pl.cd, pl.m = effects(me["setup"])
            need, sched = "first", ((60, .4, .1, 200), (30, .3, .03, 800), (15, .1, .01, 1500))
        elif len(cells) * 40.0 >= 0.98 * TRACK["length"] and me["laps"] >= 1 and (
                CAR["env"] == "first" or (ref is None and abs(wet - CAR["envw"]) > REPLAN_AT)):
            CAR["envw"] = wet
            need, sched = CAR["tg"], ((60, .3, .05, 300), (30, .2, .03, 700), (15, .1, .01, 1500))
    if need is not None:
        CAR["env"] = need
        g = np.ones(pl.N)
        if need != "first":
            n = pl.best[1]
            for i in range(pl.N):
                q = cells.get(int(i * TRACK["length"] / pl.N // 40.0))
                if q:
                    g[i] = q[0] if n[i] > 2.5 else q[2] if n[i] < -2.5 else q[1]
            g *= need * (1.0 - (1.0 - MIDLIFE) * min(1.0, (state["session"].get("laps_total") or 99) / ML_LAPS) if state["session"].get("type") != "quali" else 1.0)
        CAR["keep"], pl.wetness = None, wet
        pl.env(w["wind"], g)
        pl.gen = pl.steps(sched)
        ref = CAR["ref"] = 0
    parked = me["speed"] < 1.0 and me["laps"] == 0
    if CAR.get("keep") and not parked:                      # lights out in the middle of a restart: forget it
        pl.best, CAR["keep"], CAR["ref"], ref = CAR["keep"], None, None, None
    if ref is None and parked and CAR.get("env") == "first" and CAR.setdefault("tries", 0) < POLISH:
        CAR["tries"] += 1                                   # waiting for the start: look for a better line from elsewhere
        CAR["keep"] = pl.best
        rng = np.random.default_rng(CAR["tries"])
        n = pl.best[1] * rng.uniform(0.0, 0.6)
        if CAR["tries"] % 2 == 0:                           # flip one stretch of road to the other side
            q = np.zeros(pl.N)
            q[:rng.integers(pl.N // 8, pl.N // 2)] = 1.6
            q = np.roll(q, rng.integers(0, pl.N))
            om = 2 * np.pi * np.arange(pl.N // 2 + 1) / pl.N / 4.0
            n = pl.best[1] * (1 - np.fft.irfft(np.fft.rfft(q) / (1 + (om * 60.0) ** 4), pl.N))
        pl.best = (1e9, n)
        pl.gen = pl.steps(((60, .4, .1, 300), (30, .3, .03, 800), (15, .1, .01, 1400)))
        ref = CAR["ref"] = 0
    if CAR.get("again") is not None and CAR.get("j") is not None and (CAR["j"] - CAR["again"]) % pl.N < 40:
        install(pl, me)
    if ref is None:
        return
    done = False
    t0 = time.perf_counter()
    for _ in range(ITERS_TICK):
        if time.perf_counter() - t0 > 0.008:                # slow computer: never make the controls late
            break
        if next(pl.gen, None) is None:
            done = True
            break
    CAR["ref"] += 1
    keep = CAR.get("keep")
    if keep:
        if done:
            if keep[0] < pl.best[0]:
                pl.best = keep
            CAR["keep"] = CAR["ref"] = None
            _finish_line(pl, pl.best[1])
        return
    if done or CAR["ref"] % 100 == 0:
        install(pl, me)
    if done:
        CAR["ref"] = None


def init(track, params):
    P.update(params)
    TRACK.clear()
    TRACK.update(track)
    kd, cd, m = effects(SETUP)
    pl = Planner(track, P["mu"] * PLAN_GRIP, kd, cd, m, EDGE)
    pl.run(0.6 * PLAN_S, ((60, .6, .1, 400), (30, .3, .05, 400)))         # a rough line is enough to pick the car
    if AUTO_SETUP:
        SETUP.update(choose_setup(pl))
        pl.kd, pl.cd, pl.m = effects(SETUP)
        pl.best = (1e9, pl.best[1])
    pl.run(0.4 * PLAN_S, ((30, .3, .03, 300), (15, .1, .02, 500)))
    LINE["pl"] = pl
    g = pl.geom(pl.best[1])
    t0 = pl.lap(g[5], g[4], False)[0]
    pl.mus = pl.mus * 0.7
    LINE["gx"] = math.log(pl.lap(g[5], g[4], False)[0] / t0) / -math.log(0.7)      # lap time goes with grip^-gx
    pl.mus = pl.mus / 0.7
    _finish_line(pl, pl.best[1])


def stat_cost(l):
    return l * l / 4.0 + l


def choose_setup(pl):
    """Fastest legal car for this line under the lap model (tyre level fixed: it only pays off over a stint)."""
    g = pl.geom(pl.best[1])
    k, l, sf = g[5], g[4], pl.surface(pl.best[1])[0]
    keep = pl.kd, pl.cd, pl.m, pl.pw
    best = None
    for D in range(0, 11, 2):
        for R in range(4, 11):
            left = 60.0 - stat_cost(D) - stat_cost(R) - stat_cost(TYRE_LEVEL)
            if left < 0:
                continue
            W = max(w for w in range(11) if stat_cost(w) <= left + 1e-9)
            lv = {"downforce": D, "drag": R, "battery": 0, "tyres": TYRE_LEVEL, "weight": W}
            pl.kd, pl.cd, pl.m = effects(lv)
            T = pl.lap(k, l, False, sf)[0]
            if best is None or T < best[0]:
                best = (T, lv)
    pl.kd, pl.cd, pl.m, pl.pw = keep
    CAR["rec"] = best[2:]
    return best[1]


def setup(ctx):
    return dict(SETUP)


# ------------------------------------------------------------------ model
def wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


def predict(me, wind, kd, cd, m):
    """The car one control tick from now under the inputs already applied (server.py Car.step_track, 6 substeps)."""
    x, y, h, vx, vy = me["x"], me["y"], me["heading"], me["vx"], me["vy"]
    dt = 1 / 120.0
    v = math.hypot(vx, vy)
    drs = me["drs"] / 100.0
    dmg = me["damage"]
    dn = kd * (1 - P["drs_down_cut"] * drs) * (1 - 0.35 * dmg) * (1 - 0.18 * me.get("wake", 0.0))
    va = max(0.0, v - wind)
    mu = me["grip_now"] / (P["g"] + dn * va * va)              # everything but the aero load
    thr, brk = me["throttle"], me["brake"]
    tan = math.tan(me["steer"] * P["max_steer"]) / P["wheelbase"]
    vl0 = vx * math.cos(h) + vy * math.sin(h)                 # yaw left over from a knock: decays at 2.5/s
    old = vl0 * math.tan(CAR.get("steer0", me["steer"]) * P["max_steer"]) / P["wheelbase"]
    lim = me["grip_now"] * P["steer_overreach"] / max(abs(vl0), 3.0)
    ext = me["yaw_rate"] - max(-lim, min(lim, old))
    CAR["steer0"] = me["steer"]
    if abs(ext) < 0.08:
        ext = 0.0
    ers = me.get("ers") or {}
    pw = (P["power"] + max(0.0, ers.get("power_kw", 0.0)) * 1e3) * (1 - 0.25 * dmg)
    cdd = cd * (1 - P["drs_drag_cut"] * drs) * (1 + 0.25 * dmg) * (1 - 0.24 * me.get("wake", 0.0))
    for _ in range(6):
        c, s = math.cos(h), math.sin(h)
        vl, vt = vx * c + vy * s, -vx * s + vy * c
        v = math.hypot(vl, vt)
        va = max(0.0, v - wind)
        g = mu * (P["g"] + dn * va * va)
        cap = g * P["steer_overreach"] / max(abs(vl), 3.0)
        h += (max(-cap, min(cap, vl * tan)) + ext) * dt
        ext *= 0.9794
        a = 0.0
        if thr > 0:
            a = min(thr * min(pw / m / max(abs(vl), 1.0), P["max_drive_accel"]), P["traction_limit"] * g)
        if brk > 0 and vl > 0.05:
            a -= brk * min(P["brake_limit"] * g, P["max_brake_accel"])
        a = max(-g, min(g, a))
        la = math.sqrt(max(g * g - a * a, 0.0))
        al = max(-la, min(la, -vt / dt))
        aw = vl - wind
        vl = max(0.0, vl + (a - cdd * aw * abs(aw) - P["rolling"]) * dt)
        vt += al * dt
        vx, vy = c * vl - s * vt, s * vl + c * vt
        x += vx * dt
        y += vy * dt
    return x, y, h, vx, vy, mu, dn, cdd, pw, ext


def slide_out(jc, n0, psi, slip, v, ext, mu, dn, brake):
    """Where a car with leftover spin ends up: furthest distance from the centreline over the next 1.2 s, counter-steering
    all the way, with this much brake. psi: direction of travel against the road; slip: nose against direction of travel.
    Braking uses up the tyres' grip first, so the car keeps going straight on instead of following its nose."""
    KC, N = CENTRE["k"], CENTRE["N"]
    dt, x, n, far = 0.04, 0.0, n0, abs(n0)
    for q in range(30):
        g = mu * (P["g"] + dn * v * v) * (0.8 if abs(slip) > 0.05 else 1.0)
        free = abs(slip) < 0.03 and abs(ext) < 0.3
        b = 0.0 if free else brake * min(P["brake_limit"] * g, P["max_brake_accel"])
        la = math.sqrt(max(0.0, g * g - b * b))
        kc = KC[(jc + int(x / 4.0)) % N]
        if free:                                            # in hand again: steer back towards the middle of the road
            want = kc * v * v - (3.0 * n + 5.0 * v * psi) * 1.0
            a = max(-0.9 * la, min(0.9 * la, want))
            slip = 0.0
        else:
            a = max(-la, min(la, v * slip / dt))
        cap = g * P["steer_overreach"] / max(v, 3.0)
        turn = a / max(v, 3.0)
        w = 0.0 if free else ext + max(-cap, min(cap, turn - slip / 0.12 - ext))
        if not free:
            slip += (w - turn) * dt
        psi += (turn - v * kc) * dt
        ext *= 0.905
        n += v * math.sin(psi) * dt
        x += v * dt
        v = max(5.0, v - b * dt)
        far = max(far, abs(n))
    return far


def locate(x, y, j, line):
    """Nearest point on a line, searching from node j: (node, fraction, signed offset +left)."""
    N, px, py, dx, dy, l, k = (line[q] for q in ("N", "px", "py", "dx", "dy", "l", "k"))
    if j is None:
        j = min(range(N), key=lambda i: (px[i] - x) ** 2 + (py[i] - y) ** 2)
    for _ in range(60):
        u = ((x - px[j]) * dx[j] + (y - py[j]) * dy[j]) / (l[j] * l[j])
        if u < 0:
            pj = (j - 1) % N
            if ((x - px[pj]) * dx[pj] + (y - py[pj]) * dy[pj]) / (l[pj] * l[pj]) >= 1:
                u = 0.0
                break
            j = pj
        elif u >= 1:
            j = (j + 1) % N
        else:
            break
    u = max(0.0, min(1.0, u))
    e = (dx[j] * (y - py[j]) - dy[j] * (x - px[j])) / l[j]
    kk = k[j] + (k[(j + 1) % N] - k[j]) * u
    return j, u, e + 0.5 * kk * l[j] * l[j] * u * (1 - u)       # the line is an arc between nodes, not a chord


# ------------------------------------------------------------------ driving
class Quint:
    """Quintic from (d, d', d'') now to (d1, 0, 0) after len_ metres, constant afterwards."""

    def __init__(self, d, v, a, d1, len_):
        L = max(5.0, len_)
        self.L, self.d1 = L, d1
        v, a, h = v * L, a * L * L, d1 - d
        self.c = (d, v, a / 2, 10 * h - 6 * v - 1.5 * a, -15 * h + 8 * v + 1.5 * a, 6 * h - 3 * v - 0.5 * a)

    def at(self, x):
        t = x / self.L
        if t >= 1.0:
            return self.d1, 0.0, 0.0
        t = max(0.0, t)
        a, b, c, d, e, f = self.c
        L = self.L
        return (a + t * (b + t * (c + t * (d + t * (e + t * f)))),
                (b + t * (2 * c + t * (3 * d + t * (4 * e + t * 5 * f)))) / L,
                (2 * c + t * (6 * d + t * (12 * e + t * 20 * f))) / (L * L))


class Arc:
    """Offset from the planned line, from where the car is now back to zero after L metres, along the path that bends
    least within the road. Same interface as Quint."""
    H = 6.0

    def __init__(self, jc, off, slope, len_):
        h = self.H
        M = max(6, int(len_ / h))
        self.L, self.d1 = M * h, 0.0
        i = (jc + (np.arange(M + 1) * h / 4.0).astype(int)) % LINE["N"]
        k, n = LINE["ka"][i], LINE["na"][i]
        D = np.zeros((M, M + 2))                            # second differences at nodes 1..M of offsets 0..M+1
        q = np.arange(M)
        D[q, q], D[q, q + 1], D[q, q + 2] = 1 / h ** 2, -2 / h ** 2, 1 / h ** 2
        o = np.zeros(M + 2)
        o[0], o[1] = off, off + slope * h
        F = D[:, 2:M]                                        # free offsets 2..M-1
        fix = D[:, 0] * o[0] + D[:, 1] * o[1]
        A = (1 + ARC_A) * F.T @ F
        b = -F.T @ (k[1:M + 1] + (1 + ARC_A) * fix)
        lo, hi = -ARC_R - n[2:M], ARC_R - n[2:M]
        W, tgt = np.zeros(M - 2), np.zeros(M - 2)
        for _ in range(5):                                  # push back inside the road where it runs out
            z = np.linalg.solve(A + np.diag(W), b + W * tgt)
            bad = (z < lo - 0.05) | (z > hi + 0.05)
            if not (bad & (W == 0)).any():
                break
            tgt = np.where(z < lo - 0.05, lo, np.where(z > hi + 0.05, hi, tgt))
            W = np.where(bad | (W > 0), ARC_W, 0.0)
        o[2:M] = z
        self.o = o.tolist()
        self.o2 = np.r_[0.0, D @ o].tolist()
        self.o2[0] = self.o2[1]

    def at(self, x):
        if x >= self.L:
            return 0.0, 0.0, 0.0
        x = max(0.0, x) / self.H
        i = int(x)
        f, o, h = x - i, self.o, self.H
        a, b = self.o2[i], self.o2[min(i + 1, len(self.o2) - 1)]
        d = o[i + 1] - o[i]                                 # cubic piece with these second derivatives
        return (o[i] + f * d + h * h / 6 * ((f ** 3 - f) * b + ((1 - f) ** 3 - (1 - f)) * a),
                d / h + h / 6 * ((3 * f * f - 1) * b - (3 * (1 - f) ** 2 - 1) * a), a + (b - a) * f)


class Move:
    """The path actually driven: a smooth blend (weight w) between the planned line and a lane y metres left of the
    centreline. It always stays between the two, so it can never leave the road. After a knock an offset o is added
    that fades out: the way back to the line that bends least."""

    def __init__(self, w, y, o=None):
        self.w, self.y, self.xw, self.xy = w, y, 0.0, 0.0
        self.o, self.xo = o, 0.0

    def active(self):
        return self.xw < self.w.L or self.w.d1 > 1e-6 or (self.o is not None and self.xo < self.o.L)

    def advance(self, d):
        self.xw += d
        self.xy += d
        self.xo += d

    def at(self, x, k, kc, n, n1):
        """Offset from the line, its slope, and the curvature of the blended path x metres on."""
        w, w1, w2 = self.w.at(self.xw + x)
        o = o1 = 0.0
        if self.o is not None and self.xo + x < self.o.L:
            o, o1, o2 = self.o.at(self.xo + x)
            k += o2
        if w == 0.0 and w1 == 0.0 and w2 == 0.0:
            return o, o1, k
        y, y1, y2 = self.y.at(self.xy + x)
        kl = kc / max(0.4, 1 - kc * y) + y2
        return o + w * (y - n), o1 + w1 * (y - n) + w * (y1 - n1), k + w * (kl - k) + w2 * (y - n) + 2 * w1 * (y1 - n1)

    def lane(self, y1, len_):
        """Go to (or change) the lane."""
        w, wv, wa = self.w.at(self.xw)
        if w < 0.02:
            self.y, self.xy = Quint(y1, 0.0, 0.0, y1, 1.0), 0.0
        else:
            self.y, self.xy = Quint(*self.y.at(self.xy), y1, len_), 0.0
        if self.w.d1 != 1.0:
            self.w, self.xw = Quint(w, wv, wa, 1.0, len_), 0.0

    def line(self, len_):
        """Go back to the planned line."""
        if self.w.d1 != 0.0:
            self.w, self.xw = Quint(*self.w.at(self.xw), 0.0, len_), 0.0


def rubber(me, right, front):
    """Load-weighted tyre grip for a given load split (server.py: rubber_grip = sum(wheel_grip * load))."""
    w = me.get("wheels")
    if not w:
        return me["tyre_grip_factor"]
    return (w["fl"]["grip"] * front * (1 - right) + w["fr"]["grip"] * front * right
            + w["rl"]["grip"] * (1 - front) * (1 - right) + w["rr"]["grip"] * (1 - front) * right)


WET_GRIP = {"soft": (1.06, 0.88, 0.72, 0.60, 0.52, 0.46), "medium": (1.00, 0.83, 0.68, 0.57, 0.49, 0.44),
            "hard": (0.955, 0.79, 0.65, 0.54, 0.47, 0.42), "inter": (0.86, 0.85, 0.82, 0.77, 0.71, 0.64),
            "wet": (0.76, 0.76, 0.75, 0.74, 0.72, 0.70)}      # race/weather.py: grip at wetness 0, .2, .4 ... 1
WEAR_X = {"soft": 1.75, "medium": 1.0, "hard": 0.62, "inter": 1.8, "wet": 1.57}     # wear per lap against the medium


def grip_at(c, w):
    w = max(0.0, min(1.0, w)) * 5.0
    i = min(4, int(w))
    return WET_GRIP[c][i] + (WET_GRIP[c][i + 1] - WET_GRIP[c][i]) * (w - i)


def wear_x(c, w):
    """Wear per lap against a dry medium (rain tyres cook on a drying track)."""
    extra = 1 + 15.0 * max(0.0, 0.2 - w) if c == "inter" else 1 + 11.4 * max(0.0, 0.35 - w) if c == "wet" else 1.0
    return WEAR_X[c] * extra


def tyre_plan(me, state, laps_left):
    """(best compound for the next stint, is it worth stopping for right now): lap time from grip, plus the share of a
    pit stop that each compound's life costs per lap, with the track wetness rolled forward from the forecast."""
    we = state.get("weather") or {}
    w, rain, fc = we.get("wetness", 0.0), we.get("rain", 0.0), we.get("forecast") or []
    T, ex = LINE["T"], LINE["gx"]
    dry = {"cloudy": 0.6, "sunny": 1.5}.get(we.get("sky"), 1.0) * 0.0016 * (0.4 + 0.6 * min(1.0, len(state["cars"]) / 33.0))
    left = laps_left if laps_left is not None else 60
    ws, t = [], 0.0
    for k in range(14):                                      # wetness at the end of each coming lap
        for _ in range(4):
            m = int(t / 60.0)
            r = rain if m == 0 or not fc else fc[min(len(fc), m) - 1]["intensity"] if fc[min(len(fc), m) - 1]["rain_p"] > 0.4 else 0.0
            w += (0.004 * r * (1 - w) - dry * (1 - r) * w) * T / 4.0
            t += T / 4.0
        ws.append(w)
    base = max(0.04, min(0.25, CAR.get("wearlap", 0.12)))
    cost = {}
    for c in WET_GRIP:
        n = max(1.0, PIT_WEAR / (base * wear_x(c, ws[1])) - 0.4)
        if n >= left:
            n = max(1.0, left)
        q = [T * (0.94 * grip_at(c, x)) ** -ex for x in ws[:max(1, min(14, int(n + 0.5)))]]
        cost[c] = sum(q) / len(q) + PIT_LOSS / n
    best = min(cost, key=cost.get)
    cur = me["tyre"]
    now = T * ((1 - 0.16 * min(0.75, me["tyre_wear"])) * grip_at(cur, ws[0])) ** -ex
    CAR["cost"] = cost
    return best, best != cur and now > cost[best] + 1.0


def lap_energy(me, stop, last):
    """Battery plan for one particular lap that starts with the present charge and may end with only `stop` left.
    last: nothing after the finish line counts."""
    pl, e = LINE["pl"], me["ers"]
    cap = e["capacity_mj"]
    keep = pl.pw, pl.worth, pl.price, pl.mus
    n = pl.best[1]
    was = CAR["env"] if isinstance(CAR.get("env"), float) else 1.0          # tyre grip the line was made for
    pl.mus = pl.mus / PLAN_GRIP * max(0.8, min(1.25, me["tyre_grip_factor"] / max(0.3, me.get("road_grip", 1.0)) / was))
    g = pl.geom(n)
    if last:
        pl.v0 = max(20.0, me["speed"])
        z = CAR.get("zone") or {}
        if quali_drs(me):
            pl.thin = [1.0 - P["drs_drag_cut"] * z.get(i // 5, 0.0) for i in range(pl.N)]
    pl.ers_plan(g[5], g[4], pl.surface(n)[0], max(0.0, e["soc"] - stop) * cap)
    pl.v0, pl.thin = None, [1.0] * pl.N
    need, q = [0.0] * pl.N, stop
    for i in range(pl.N - 1, -1, -1):                       # charge wanted at each point to finish the lap on plan
        q = min(1.0, max(stop, q + float(pl.flow[i]) / (cap * 1e6)))
        need[i] = q
    CAR["lap_e"] = (me["laps"], pl.worth.tolist(), pl.price, need)
    pl.pw, pl.worth, pl.price, pl.mus = keep


def quali_drs(me):
    return CAR.get("run") == "hot"


def quali_step(me):
    """Qualifying runs: out lap (fill the battery), one flat-out lap on everything we have, back in for new tyres."""
    if me.get("in_pit"):
        CAR["run"], CAR["runlap"] = "out", None
        return
    if CAR.get("runlap") is None:
        CAR["runlap"] = me["laps"]
        CAR.setdefault("run", "out")
    elif me["laps"] != CAR["runlap"]:
        CAR["runlap"] = me["laps"]
        CAR["run"] = {"out": "hot", "hot": "in"}.get(CAR["run"], "in")
        if CAR["run"] == "hot" and me.get("ers"):
            lap_energy(me, 0.0, True)


def drive_pit_lane(me):
    """Drive the lane by hand (manual_pit): brake as late as the lane's 25 m/s2 allows, stop on the mark, and
    accelerate as soon as the speed-limit zone ends."""
    pit = me.get("pit") or {}
    st, u, T = pit.get("state"), pit.get("u", 0.0), 0.05
    v, box = pit.get("speed", me["speed"]), pit.get("box_u", 0.0)
    lim = pit.get("speed_limit", 80 / 3.6) + 0.1
    a0, a1 = pit.get("limit_from_u", 90.0), pit.get("limit_to_u", 1e9)
    if st == "boxed":
        return {"throttle": 1.0, "brake": 0.0, "steer": 0.0}
    acc = 8.0 * max(0.0, me["throttle"]) - 25.0 * me["brake"]           # what this tick is already doing
    v1 = min(60.0, max(0.0, v + acc * T))
    u1 = u + 0.5 * (v + v1) * T

    def cap(x):
        """Highest speed allowed at lane position x."""
        c = 60.0
        if x < a0:
            c = min(c, math.sqrt(lim * lim + 2 * 23.0 * max(0.0, a0 - 0.6 - x)))
        elif x <= a1:
            c = min(c, lim)
        if st == "pit_in":
            c = min(c, math.sqrt(2 * 21.0 * max(0.0, box - 0.1 - x)))
        return c
    lo, hi = -25.0, 8.0                                                 # strongest acceleration that stays under cap
    for _ in range(12):
        a = 0.5 * (lo + hi)
        v2 = max(0.0, v1 + a * T)
        if v2 <= cap(u1 + 0.5 * (v1 + v2) * T) and (v2 <= lim or u1 > a1 + 0.3 or u1 < a0 - 4.0):
            lo = a
        else:
            hi = a
    a = lo
    if st == "pit_in" and box - u1 < 0.35:
        a = -25.0
    if a >= 0:
        return {"throttle": min(1.0, a / 8.0), "brake": 0.0, "steer": 0.0}
    return {"throttle": 0.0, "brake": min(1.0, -a / 25.0), "steer": 0.0}


def worn(w):
    """Log of the grip lost with the most worn wheel at w (the others trail it by about a fifth)."""
    a = 1 - 0.16 * w if w < 0.75 else max(0.42, 0.88 - 1.7 * (w - 0.75))
    b = 1 - 0.128 * w if w < 0.9375 else 0.85
    return -0.8 * math.log(a) - 0.2 * math.log(b)


def stint(c, w, r, n):
    """Times of up to n laps, as running totals, on compound c from worst-wheel wear w. r: medium's wear per lap."""
    ex, r = 0.7 * LINE["gx"], r * WEAR_X[c]
    t, out = 0.0, [0.0]
    base = LINE["T"] * WET_GRIP[c][0] ** -ex
    for _ in range(n):
        d = r * (1 + 0.35 * w)
        t += base * math.exp(ex * 0.5 * (worn(min(1.1, w + 0.25 * d)) + worn(min(1.1, w + 0.75 * d))))
        w += d
        out.append(t)
        if w > 1.15:
            break
    return out


def plan_stints(wear, r, n):
    """n laps to go after this one, worst wheel at `wear` by then: (stop at the end of this lap?, compound to fit)."""
    fresh = {c: stint(c, 0.0, r, n) for c in ("soft", "medium", "hard")}
    B, first = [0.0], ["hard"]
    for m in range(1, n + 1):
        best = (1e9, "hard")
        for c, S in fresh.items():
            if m < len(S):
                best = min(best, (S[m], c))
            for k in range(1, min(m, len(S))):
                best = min(best, (S[k] + PIT_LOSS + B[m - k], c))
        B.append(best[0])
        first.append(best[1])
    S = stint(CAR["on"], wear, r, n)
    cost = [S[k] + (PIT_LOSS + B[n - k] if k < n else 0.0) for k in range(len(S))]
    k = min(range(len(cost)), key=cost.__getitem__)
    CAR["stints"] = (k, first[max(0, n - k)], B[n])
    return k == 0 and n > 0, first[max(0, n - k)] if k < n else first[n]


def dry_ahead(weather):
    return weather.get("wetness", 0.0) < 0.03 and weather.get("rain", 0.0) < 0.01 and not any(
        q["rain_p"] > 0.3 and q["intensity"] > 0.05 for q in weather.get("forecast") or [])


def want_pit(me, ses, weather, laps_left):
    """Box at the end of this lap? Yes if another lap after it would take the tyres over the edge."""
    wear, s = me["tyre_wear"], me["s"] / TRACK["length"]
    t = CAR.get("tyre")                                     # [wear at the last look, laps driven on this set]
    if t is None or wear < t[0] - 0.02:
        t = CAR["tyre"] = [wear, 0.0, s]
    t[1] += (s - t[2] + 0.5) % 1.0 - 0.5
    t[0], t[2] = wear, s
    if t[1] > 0.6:
        CAR["wearlap"] = wear / t[1] / wear_x(me["tyre"], weather.get("wetness", 0.0))
    rate = 1.04 * CAR.get("wearlap", 0.12) * wear_x(me["tyre"], weather.get("wetness", 0.0))
    if me["damage"] > 0.45:
        return laps_left is None or laps_left > 1
    if STINTS and laps_left is not None and me["tyre"] in ("soft", "medium", "hard") and me.get("wheels") and dry_ahead(weather):
        key = (me["laps"], int(4 * s), me["tyre"])
        if CAR.get("dp_key") != key:
            CAR["dp_key"], CAR["on"] = key, me["tyre"]
            top = max(q["wear"] for q in me["wheels"].values())
            if t[1] > 0.6:
                CAR["wearmax"] = top / t[1] / (1 + 0.175 * top) / WEAR_X[me["tyre"]]
            r = CAR.get("wearmax", 0.1)
            CAR["dp"] = plan_stints(top + r * WEAR_X[me["tyre"]] * (1 + 0.35 * top) * (1 - s), r, max(0, laps_left - 1))
        CAR["tyres"] = (CAR["dp"][1], False)
        return CAR["dp"][0]
    CAR.pop("dp_key", None)
    if CAR["tyres"][1]:
        return laps_left is None or laps_left > 1
    if laps_left is not None and wear + rate * (laps_left - s) < PIT_WEAR + 0.05:
        return False                                        # these will last to the flag
    if laps_left is not None and laps_left <= 9 and weather.get("wetness", 0.0) < 0.05 and me["tyre"] in ("soft", "medium", "hard"):
        def laps(c, w, r, n):                               # time for n laps from wear w (worst wheel a bit ahead of the mean)
            t = 0.0
            while n > 0.0:
                w += r * min(1.0, n)
                q = 1.06 * w
                t += min(1.0, n) * LINE["T"] * (WET_GRIP[c][0] * (1 - 0.16 * q if q < 0.75 else max(0.42, 0.88 - 1.7 * (q - 0.75)))) ** -LINE["gx"]
                n -= 1.0
            return t
        n, new = laps_left - s, CAR["tyres"][0]
        if wear + 1.05 * rate * n < 0.96 and laps(me["tyre"], wear, 1.05 * rate, n) < PIT_LOSS + laps(
                new, 0.0, rate * wear_x(new, 0.0) / wear_x(me["tyre"], 0.0), n):
            return False                                    # a stop this late costs more than finishing on worn tyres
    return wear + rate * (2.0 - s) > PIT_WEAR + (0.06 if me["tyre"] in ("inter", "wet") else 0.0)


def rivals(state, j, v, y_me):
    """Cars near enough to matter, with a guess at where each will be over the next STEPS*DT seconds:
    [gap now, speed, lateral now, [gap at t], [lateral at t], car]."""
    N, NL, UG, HD, LN, CL = LINE["N"], LINE["n"], LINE["U"], LINE["hd"], LINE["l"], CENTRE["l"]
    out = []
    seen = CAR.get("seen") or {}
    for o in state["cars"]:
        if o["in_pit"] or o["ghost"] or o["status"] != "track":
            continue
        vo = o["speed"]
        g = o["track_gap"] + (vo - v) * 0.05
        if not -14.0 < g < 160.0 or (g < -(CAR_LEN + 1.0) and vo < v + 3.0):   # those behind have to look out for us
            continue
        jo = (j + int(math.floor(g / 4.0))) % N
        y, n0 = o["lateral_offset"], NL[jo]
        r = vo / math.sqrt(UG[jo])                            # how fast it is compared with our own plan
        drift = o["vy"] * math.cos(HD[jo]) - o["vx"] * math.sin(HD[jo]) if vo > 3 else 0.0      # sideways speed against the line
        drift = max(-14.0, min(14.0, drift))
        n1 = LINE["n1"][jo] * vo
        acc = max(0.0, min(12.0, (vo - seen.get(o["name"], vo)) * 20.0))       # pulling away (the start, a slow corner)
        wild = WILD and (abs(y) > 8.0 or (r < 0.45 and acc < 3.0) or o.get("sliding"))             # off the road or crawling: it may cut straight across
        o["wide"] = 0.7 if wild else 0.0
        x, xs, ys = g, [], []
        for q in range(STEPS):
            jq = (jo + int((x - g) / 4.0)) % N
            t = (q + 1) * DT
            vq = min(vo + 12.0 * t, min(1.05, r) * math.sqrt(UG[jq])) if 0.6 < r else min(vo + acc * t, max(vo, 0.95 * math.sqrt(UG[jq])))
            x += vq * DT * CL[jq] / LN[jq]
            jq = (jo + int((x - g) / 4.0)) % N
            follow = y + (NL[jq] - n0) if r > 0.6 else y      # rivals mostly run parallel to the fast line
            straight = y + (drift + n1) * min(t, 0.5)
            w = min(1.0, 0.25 + t)
            yq = (1 - w) * straight + w * follow if not wild else y + (drift + n1) * min(t, 1.6)
            if abs(g) < 10.0 and (g < YIELD or q < 3):        # beside us: it stays on its own side, unless its nose is ahead
                yq = max(yq, min(y, y_me + SIDE - TRUST)) if y > y_me else min(yq, max(y, y_me - SIDE + TRUST))
            xs.append(x)
            ys.append(max(-8.2, min(8.2, yq)) if abs(y) < 8.5 else yq if WILD else y)
        out.append((g, vo, y, xs, ys, o))
    out.sort(key=lambda q: q[0])
    return out


def rollout(mv, j, v, mu, dn, amax, cars, give=None):
    """Drive a candidate path for STEPS*DT seconds among the predicted cars. Returns (metres made minus contact cost,
    how much too fast we are for it already, how far it runs past the usable road, contact cost, steering demand).
    give: name of a car alongside that we let go first."""
    N, NL, K, KC, N1 = LINE["N"], LINE["n"], LINE["k"], LINE["kc"], LINE["n1"]
    m_ = 2 if v < 75.0 else 3                                 # look every 8 m, or 12 m at speed
    D, M = 4.0 * m_, 26
    ys, cu, st, out = [], [], [], 0.0
    for i in range(M):                                        # where the path is and its corner limit
        jj = (j + m_ * i) % N
        d, _, k = mv.at(i * D, K[jj], KC[jj], NL[jj], N1[jj])
        yy = NL[jj] + d
        ys.append(yy)
        st.append(max(0.4, 1 - KC[jj] * yy))
        if d != 0.0:
            out = max(out, abs(yy) - ROOM)
        cu.append(corner_u(abs(k), mu * (1.0 if abs(yy) < 7.5 else 0.92), dn, 0.0))
    for i in range(M - 2, -1, -1):
        cu[i] = min(cu[i], cu[i + 1] + 2.0 * D * st[i] * 0.85 * mu * (P["g"] + dn * cu[i + 1]))
    over = v - math.sqrt(cu[0])
    bend = 0.0                                                # share of the grip the first 40 m need for steering alone
    for i in range(11):
        jj = (j + i) % N
        k = mv.at(i * 4.0, K[jj], KC[jj], NL[jj], N1[jj])[2]
        v2 = max(0.3 * v * v, v * v - 160.0 * i)
        bend = max(bend, abs(k) * v2 / (mu * (P["g"] + dn * v2)))
    x, cost = 0.0, 0.0
    vq = v
    for q in range(STEPS):
        i = min(M - 2, int(x / D))
        f = min(1.0, x / D - i)
        lim = math.sqrt(cu[i] + (cu[i + 1] - cu[i]) * f)
        vn = min(vq + amax * DT * (1.0 if vq < 70 else 70.0 / vq * 0.5), lim)
        vn = max(vn, vq - 40.0 * DT)
        xn = x + vn * DT / st[i]
        si = st[i]
        i = min(M - 2, int(xn / D))
        f = min(1.0, xn / D - i)
        y = ys[i] + (ys[i + 1] - ys[i]) * f
        for g, vo, yo, xs, yo_, o in cars:
            dx = xs[q] - xn
            if dx > CAR_LEN + 0.8 or dx < -(CAR_LEN + 0.6):
                continue
            dy = abs(y - yo_[q]) - o["wide"]
            if HOLDS and q < 9 and g > CAR_LEN - 0.2:
                dy = min(dy, abs(y - yo) + 0.4)
            if dy >= SIDE:
                continue
            if (g > CAR_LEN - 0.2 and dx > -3.0) or (o["name"] == give and dx > 0.0):     # it is ahead of us: slot in behind
                need = max(0.0, (xs[q] - CAR_LEN - 0.8 - x) / DT * si)
                if need < vn:
                    if need < vq - 38.0 * DT:
                        cost += (SIDE - dy + 0.5) * 6.0
                    vn = max(need, vq - 38.0 * DT, 0.0)
                    xn = x + vn * DT / si
            else:                                             # alongside: sideways contact
                cost += (SIDE - dy) * (9.0 if q < 6 else 4.0)
        x, vq = xn, vn
    return x + SPEED_W * vq - cost, over, out, cost, bend


def way_cost(sc, ov, wide, bend):
    """What a way back to the line costs, in metres, from what rollout() says about it. Past about 8.4 m all four wheels
    can be off the road: +5 s."""
    return QW * max(0.0, wide) + (QT if wide > 0.6 else 0.0) + QO * max(0.0, ov) + QB * max(0.0, bend - QC) - sc


def copy_move(mv):
    m = Move(mv.w, mv.y)
    m.xw, m.xy, m.o, m.xo = mv.xw, mv.xy, mv.o, mv.xo
    return m


def plan_moves(state, me, pit, j, v, e, y_me, mu, dn, amax):
    """Decide where to be sideways: right of +2.8 m for the pit entry, otherwise the best of the planned line and a
    few lanes given where the other cars are going. Returns the speed cap set by a car we have to follow, and how deep
    in somebody's wake we are about to be (0-1, costs up to 18% downforce)."""
    mv, N, NL = CAR["mv"], LINE["N"], LINE["n"]
    CAR["side"] = False
    to_entry = me.get("distance_to_pit_entry", 1e9)
    entry = pit and to_entry < 60.0 + 1.5 * v                # the pit lane only takes cars right of +4 m
    if entry and not CAR.get("pitmove"):
        CAR["pitmove"] = True
        if NL[(j + int(to_entry / 4.0) + 1) % N] > 2.8:
            mv.lane(2.5, max(40.0, to_entry - 5.0))
    elif not entry and CAR.pop("pitmove", None):
        mv.line(100.0)
    cars = rivals(state, j, v, y_me)
    CAR["side"] = any(abs(q[0]) < 9.0 and abs(q[2] - y_me) < 5.0 for q in cars)
    CAR["dwell"] = dwell = CAR.get("dwell", 0) - 1
    if not cars and mv.w.d1 == 0.0:
        return 1e9, 0.0
    if v < 3.0 and me["laps"] == 0:                          # lights out: go straight until we see how the others get away
        CAR["seen"] = {q[5]["name"]: q[1] for q in cars}
        return 1e9, 0.0
    v_ = max(v, min(v + 12.0, math.sqrt(LINE["U"][(j + 10) % N])))              # speed in the middle of a move, still accelerating
    path = mv
    if not entry:
        give = CAR.get("give")
        beside = [q for q in cars if 0.5 < q[0] < CAR_LEN - 0.2]             # overlapping, but its nose is ahead
        if give not in [q[5]["name"] for q in cars if -1.0 < q[0] < 25.0]:
            give = CAR["give"] = None
        sc0, over0, out0, cost0, bend0 = rollout(mv, j, v, mu, dn, amax, cars, give)
        on_line = mv.w.d1 == 0.0
        free = 1e9
        if GATE:                                             # cutting towards the inside looks quick within the horizon, but is paid for later
            free = rollout(Move(Quint(0.0, 0.0, 0.0, 0.0, 1.0), Quint(0.0, 0.0, 0.0, 0.0, 1.0)), j, v, mu, dn, amax, [])[0]
            sc0 = min(sc0, free) - (0.0 if on_line else OFF)
        if dwell <= 0 or cost0 > 3.0:
            best = sc0 + (STAY if dwell <= 0 else 2 * STAY)
            pick = None
            opts = [] if on_line else [(None, give)]
            if cars:
                opts += [(y, give) for y in LANES if on_line or abs(y - mv.y.d1) > 0.8]
            if give:
                opts += [(None, None), ("keep", None)]
            elif beside:
                opts += [(None, beside[0][5]["name"]), ("keep", beside[0][5]["name"])]
            for y, gv in opts:
                if y == "keep":
                    sc = min(free, rollout(mv, j, v, mu, dn, amax, cars, gv)[0]) - (0.0 if on_line or not GATE else OFF)
                    if sc > best:
                        best, pick = sc, (mv, gv)
                    continue
                far = abs((NL[(j + int(v / 4.0)) % N] if y is None else y) - y_me)
                ln = max(30.0, v_ * math.sqrt(5.8 * max(0.6, far) / LANE_ACC))
                for f in (1.0, 1.6, 2.4):
                    m = copy_move(mv)
                    m.line(ln * f) if y is None else m.lane(y, ln * f)
                    sc, over, out, cost, bend = rollout(m, j, v, mu, dn, amax, cars, gv)
                    if over < max(0.0, over0) + 0.3 and bend < max(1.03 if y is None else 0.95, bend0) and out < max(0.0, out0) + 0.02:
                        break
                else:
                    continue
                sc = min(sc, free)
                sc += LINE_BONUS if y is None else -0.15 * far - (OFF if GATE else 0.0)
                if not cars:
                    sc = 1e9
                if sc > best:
                    best, pick = sc, (m, gv)
            if pick is not None:
                path = CAR["mv"] = pick[0]
                CAR["give"] = pick[1]
                CAR["dwell"] = DWELL
    # whoever is in the way of the chosen path sets a speed cap
    K, KC, N1 = LINE["k"], LINE["kc"], LINE["n1"]

    def path_y(x):
        jj = (j + int(max(0.0, x) / 4.0)) % N
        return NL[jj] + path.at(max(0.0, x), K[jj], KC[jj], NL[jj], N1[jj])[0]
    cap, air = 1e9, 0.0
    seen = CAR.get("seen") or {}
    CAR["seen"] = {q[5]["name"]: q[1] for q in cars}
    for g, vo, yo, xs, ys, o in cars:
        if (SQUEEZE and -2.5 < g < CAR_LEN + 0.5 and abs(y_me) > 5.0 and abs(yo) < abs(y_me) and yo * y_me > 0
                and abs(y_me - yo) < 2.5 and abs(ys[2]) > abs(yo) - 0.1):      # leaning on us at the edge: let it go
            cap = min(cap, vo - 5.0)
            continue
        if o["name"] == CAR.get("give") and g < CAR_LEN + 1.0:                 # let it go: drop back behind it
            cap = min(cap, vo - 2.0 - 1.2 * (CAR_LEN + 1.0 - g))
            continue
        if g < CAR_LEN - 0.2:
            continue
        closing = max(0.5, v + 2.0 - vo)
        q = min(STEPS - 1, int((g - CAR_LEN) / closing / DT))
        side = min(abs(path_y(g) - yo), abs(path_y(xs[q]) - ys[q]))
        if HOLDS:                                            # it may as well stay in its lane
            side = min(side, abs(path_y(xs[q]) - yo) + 0.4)
        gp = max(CAR_LEN, g - max(0.0, v - vo))
        air = max(air, (1 - gp / 80.0) * (1 - side / (2.5 + 0.03 * gp)))
        if side < SIDE - 0.25:
            gap = max(0.0, g - CAR_LEN - 1.0)
            ve = vo + 3.0 * max(-2.5, min(0.0, vo - seen.get(o["name"], vo)))      # already braking: it will be slower
            b = FOLLOW_B
            cap = min(cap, ve - b * 0.12 + math.sqrt((b * 0.12) ** 2 + 2 * b * gap) if gap > 0 else ve - 1.0)
    return cap, air


def corner_u(ka, mu, dn, tw):
    """Speed^2 at which a corner of curvature ka uses exactly the grip mu*(g + dn*(v-tw)^2)."""
    den = ka - mu * dn
    if -1e-7 < den < 1e-7:
        den = 1e-7
    b = 2 * mu * dn * tw
    d = b * b + 4 * den * mu * (P["g"] + dn * tw * tw)
    if d <= 0:
        return 14400.0
    v = (math.sqrt(d) - b) / (2 * den)
    return min(14400.0, v * v) if v > 0 else 14400.0


def drive(state):
    refine(state)
    me = state["me"]
    ses = state.get("session") or {}
    weather = state.get("weather") or {}
    quali = ses.get("type") == "quali"
    laps_left = ses["laps_total"] - me["laps"] if ses.get("laps_total") else None
    wn = weather.get("wetness", 0.0)
    CAR["tick"] = CAR.get("tick", -1) + 1
    if "tyres" not in CAR or CAR["tick"] % 20 == 0 and (quali or "dp_key" not in CAR):
        CAR["tyres"] = tyre_plan(me, state, laps_left)
    tyre = CAR["tyres"][0]
    if quali:                                                    # one-lap pace is all that counts
        tyre = max(WET_GRIP, key=lambda c: grip_at(c, wn))
    if quali:
        if me["status"] == "track":
            CAR.setdefault("zone", {})[int(me["s"] / 20.0)] = 1.0 if me.get("drs_zone") else 0.0
        quali_step(me)
    if me.get("in_pit") or me["status"] != "track":
        CAR["j"] = CAR["mv"] = None
        out = drive_pit_lane(me)
        out.update(drs=0, ers=0.0, pit=False, tyre=tyre, release="auto", brake_bias=0.5, manual_pit=True,
                   service={"tyres": 4, "compound": tyre, "repair": me["damage"] > 0.08})
        return out
    lv = me.get("setup") or SETUP
    kd, cd, m = effects(lv)
    wx, wy = weather.get("wind", (0.0, 0.0))
    N, K, LN, HD, UG = LINE["N"], LINE["k"], LINE["l"], LINE["hd"], LINE["U"]
    G, MU = P["g"], P["mu"]

    # ---- where the car will be when this command takes effect ----
    x, y, h, vx, vy, mu_now, dn, cdd, pw, ext = predict(me, me.get("tailwind", 0.0), kd, cd, m)
    v = max(1.0, math.hypot(vx, vy))
    j, u, e = locate(x, y, CAR.get("j"), LINE)
    jc, uc, nc = locate(x, y, j, CENTRE)                         # the same, seen from the centreline
    CAR["j"] = j
    T = 0.05
    kj = K[j] + (K[(j + 1) % N] - K[j]) * u
    th = HD[j] + kj * LN[j] * (u - 0.5)                          # line heading at the car
    course = h if v < 8.0 else math.atan2(vy, vx)
    psi = wrap(course - th)
    KC, NL, N1 = LINE["kc"], LINE["n"], LINE["n1"]
    kcj = KC[jc] + (KC[(jc + 1) % N] - KC[jc]) * uc
    thc = CENTRE["hd"][jc] + kcj * CENTRE["l"][jc] * (uc - 0.5)
    nj, n1j = NL[jc] + (NL[(jc + 1) % N] - NL[jc]) * uc, N1[jc] + (N1[(jc + 1) % N] - N1[jc]) * uc
    mv = CAR.get("mv")
    if mv is None or abs(nc - nj - mv.at(0.0, kj, kcj, nj, n1j)[0]) > DEV:     # fresh from the pits, or knocked off line
        sl = max(-0.35, min(0.35, math.tan(max(-1.0, min(1.0, wrap(course - thc))))))
        hold = 1.0 if me["speed"] < 15.0 and me["laps"] == 0 else 0.0
        best = 1e9
        for run in (40.0,) if v < 25.0 else (0.7 * v, 1.1 * v, 1.7 * v):        # the way back that asks least of the tyres
            for far in {max(-6.0, min(6.0, nc + q * sl * run)) for q in (0.0, 0.2, 0.4, 0.6)}:
                for back in (50.0,) if v < 25.0 else (0.8 * v, 1.3 * v, 2.0 * v):
                    m_ = Move(Quint(1.0, 0.0, 0.0, hold, max(30.0, back)), Quint(nc, sl, 0.0, far, max(30.0, run)))
                    sc, ov, wide, _, bend = rollout(m_, jc, v, 0.96 * mu_now, dn, 5.0, [])
                    q = way_cost(sc, ov, wide, bend)
                    if q < best:
                        best, mv = q, m_
        if FADE and v >= 15.0:
            keep = CAR.get("mv")
            if FADE > 1:
                best = 1e9
                for run in (90.0, 150.0, 230.0, 320.0):
                    m_ = Move(Quint(0.0, 0.0, 0.0, 0.0, 1.0), Quint(0.0, 0.0, 0.0, 0.0, 1.0), Arc(jc, nc - nj, sl - n1j, run))
                    sc, ov, wide, _, bend = rollout(m_, jc, v, 0.96 * mu_now, dn, 5.0, [])
                    q = way_cost(sc, ov, wide, bend)
                    if q < best:
                        best, mv = q, m_
            for run in (0.5, 0.8, 1.2, 1.8, 2.6):
                for old in (None, keep) if keep is not None and keep.w.d1 > 0.0 else (None,):
                    if old is None:                          # back to the line, or to the lane we were in
                        m_ = Move(Quint(0.0, 0.0, 0.0, 0.0, 1.0), Quint(0.0, 0.0, 0.0, 0.0, 1.0), Quint(nc - nj, sl - n1j, 0.0, 0.0, run * v))
                    else:
                        m_ = copy_move(old)
                        m_.o = None
                        d0, d1, _ = m_.at(0.0, kj, kcj, nj, n1j)
                        m_.o, m_.xo = Quint(nc - nj - d0, sl - n1j - d1, 0.0, 0.0, run * v), 0.0
                    sc, ov, wide, _, bend = rollout(m_, jc, v, 0.96 * mu_now, dn, 5.0, [])
                    q = way_cost(sc, ov, wide, bend)
                    if q < best:
                        best, mv = q, m_
        CAR["mv"] = mv
    pit = want_pit(me, ses, weather, laps_left)
    if not quali:
        tyre = CAR["tyres"][0]
    if quali:
        pit = CAR["run"] == "in" or me["damage"] > 0.3 or (
            me["tyre"] != tyre and grip_at(tyre, wn) > 1.03 * grip_at(me["tyre"], wn))
    elif me.get("ers") and (me["laps"] == 0 and v > 20.0 or laps_left == 1) and (CAR.get("lap_e") or (-1,))[0] != me["laps"]:
        lap_energy(me, 0.0 if laps_left == 1 else 0.2, laps_left == 1)
    dmgd = kd * (1 - 0.35 * me["damage"])
    v_cap, air = plan_moves(state, me, pit, jc, v, e, nc, 0.96 * mu_now, dmgd * (1 - 0.18 * me.get("wake", 0.0)), min(pw / m / v, P["max_drive_accel"]))
    slow = CAR.get("slow", 0)
    slow = CAR["slow"] = slow + 1 if me["speed"] < 4.0 and (me["laps"] > 0 or me["s"] > 60.0 and abs(nc) > 8.5) else max(0, slow - 3)
    if slow > 40:                                                # blocking each other at the wall: stop waiting for the other car
        CAR["jam"], CAR["slow"] = 50 + int(37 * random.random()), 0
    jam = CAR["jam"] = max(0, CAR.get("jam", 0) - 1)
    if jam:
        v_cap = 1e9
    mv = CAR["mv"]
    ds = max(0.5, v * T)
    shifting = mv.active()
    if shifting:                                                 # off the planned line: work from the centreline
        d0, d1, _ = mv.at(0.0, kj, kcj, nj, n1j)
        stretch = max(0.4, 1 - kcj * (nj + d0))                  # metres driven per metre of centreline
        e, psi = nc - nj - d0, wrap(course - thc - math.atan((n1j + d1) / stretch))
        j, u, th = jc, uc, thc

    # ---- live speed plan over the next HORIZON nodes, with the grip the car will really have there ----
    sliding = me["sliding"]
    gl_, gr_ = rubber(me, 0.68, 0.5), rubber(me, 0.32, 0.5)     # left turn loads the right tyres
    bl_, br_ = rubber(me, 0.62, 0.38), rubber(me, 0.38, 0.38)
    dry_wet = me["tyre_grip_factor"] / max(0.05, me.get("road_grip", 1.0) * rubber_now(me))
    cells = [p["lines"] for p in state["ahead"]]
    NL, SF = LINE["n"], LINE["surf"]
    air = 0.18 * max(air, me.get("wake", 0.0))
    kerb = P["surface"]["kerb"] - 0.12 * wn                    # wet kerbs are slippery
    H = HORIZON
    us, ks = [0.0] * (H + 1), [0.0] * (H + 1)
    jj = (j + H) % N
    un = UG[jj] * 0.9
    us[H] = un
    dist = H * 4.0
    kn = K[jj]
    bu, gu = (BRAKE_USE - 0.02, GRIP_USE - 0.03) if shifting else (BRAKE_USE, GRIP_USE)
    if CAR.get("side"):
        bu, gu = bu - CROWD, gu - CROWD
    LS = LN
    if shifting:
        LS, CL = {}, CENTRE["l"]
    for i in range(H - 1, -1, -1):
        jj = (j + i) % N
        dist -= 4.0
        nj = NL[jj]
        cg = cells[min(40, int(dist / 10.0 + 0.5))]["left" if nj > 2.5 else "right" if nj < -2.5 else "center"]["grip"] * dry_wet * MU
        kk = K[jj]
        if shifting:
            d0, _, kk = mv.at(i * 4.0 + 2.0, kk, KC[jj], nj, N1[jj])
            nj += d0
            LS[jj] = CL[jj] * max(0.4, 1 - KC[jj] * nj)
            sf = 1.0 if abs(nj) < 7.5 else kerb if abs(nj) < 8.9 else P["surface"]["grass"]
        else:
            sf = SF[jj]
            if sf < 1.0 and wn > 0.02:
                sf = 1.0 - (1.0 - sf) * (1.0 - kerb) / (1.0 - P["surface"]["kerb"])
        cg *= sf
        hh = HD[jj]
        tw = wx * math.cos(hh) + wy * math.sin(hh)
        ka = ks[i] = abs(kk)
        mu = cg * gu * (gl_ if kk > 0 else gr_)
        vv = math.sqrt(un)
        kdn = dmgd * (1 - air * min(1.0, vv / 55.0)) if air > 0 else dmgd
        uc = corner_u(ka, mu, kdn, tw)
        # braking from here to the next node
        va = max(0.0, vv - tw)
        a = cg * bu * (bl_ if kn > 0 else br_) * (G + kdn * va * va)
        la = un * abs(kn)
        r = math.sqrt(max(a * a - la * la, 0.0025 * a * a))
        r = min(r, P["brake_limit"] * a) + cdd * va * va
        un = min(uc, un + 2 * LS[jj] * r)
        us[i] = un
        kn = kk

    # ---- speed command ----
    pos = u * LS[j] + ds
    i = 0
    while i < H - 1 and pos > LS[(j + i) % N]:
        pos -= LS[(j + i) % N]
        i += 1
    f = min(1.0, pos / LS[(j + i) % N])
    v2 = math.sqrt(us[i] + (us[i + 1] - us[i]) * f)             # planned speed at the end of the command's interval
    tail = wx * math.cos(h) + wy * math.sin(h)
    va = max(0.0, v - tail)
    grip = mu_now * (G + dn * va * va)
    res = cdd * va * va + P["rolling"]
    a_req = (min(v2, v_cap) - v) / T + res

    # ---- steering: reference curvature over the interval + dead-beat-ish feedback on offset and course ----
    kref = 0.0
    for q in (0.17, 0.5, 0.83):
        pq = u * LS[j] + ds * q
        a_ = j
        while pq > LS[a_]:
            pq -= LS[a_]
            a_ = (a_ + 1) % N
        fr = pq / LS[a_]
        k_ = K[a_] + (K[(a_ + 1) % N] - K[a_]) * fr
        if shifting:
            b_ = (a_ + 1) % N
            k_ = mv.at(ds * q / stretch, k_, KC[a_] + (KC[b_] - KC[a_]) * fr, NL[a_] + (NL[b_] - NL[a_]) * fr,
                       N1[a_] + (N1[b_] - N1[a_]) * fr)[2]
        kref += k_ / 3.0
    mv.advance(v * T / (stretch if shifting else 1.0))
    p_ = POLE
    d_ = max(ds, 1.5)
    ec = max(-3.0, min(3.0, e))
    fb = -(1 - p_) ** 2 / (d_ * d_) * ec - (1 - p_) * (3 + p_) / (2 * d_) * psi
    kc = kref + fb
    vv2 = v * v
    lim = grip * (0.7 if sliding else 1.0)
    kc = max(-lim / vv2, min(lim / vv2, kc)) if v > 5 else max(-0.09, min(0.09, kc))
    lat = vv2 * abs(kc)
    over = (v - min(v2, v_cap)) / max(10.0, v)
    share = min(0.75, 0.1 + 6.0 * max(0.0, over - 0.02)) if not sliding else 0.0
    if a_req < 0 and lat > grip * math.sqrt(1 - share * share):      # too fast for the corner: slow down first
        kc *= grip * math.sqrt(1 - share * share) / lat
        lat = vv2 * abs(kc)

    # ---- pedals ----
    circ = math.sqrt(max(0.0, (0.99 * grip) ** 2 - lat * lat))
    thr = brk = 0.0
    if a_req >= 0:
        amax = min(pw / m / v, P["max_drive_accel"])
        thr = min(1.0, a_req / amax, circ / amax)
    else:
        abrk = min(P["brake_limit"] * grip, P["max_brake_accel"])
        brk = min(1.0, -a_req / abrk, max(circ, share * 0.95 * grip) / abrk)
    herr = wrap(h - th)
    turned = abs(herr) > 1.2 and v < 25.0
    if abs(herr) > 1.2 and v >= 25.0:
        thr, brk = 0.0, 0.4
    if sliding or abs(ext) > 0.35:
        thr, brk = 0.0, 0.0
        if KNOCK and v > 12.0:
            q = (jc, nc, wrap(course - thc), wrap(h - course), v, ext, mu_now, dn)
            f0 = slide_out(*q, 0.0)
            if f0 > 7.6:                                     # it would run wide: brake as much as it helps
                f1, f2 = slide_out(*q, 0.7), slide_out(*q, 1.0)
                brk = 0.0 if f0 < min(f1, f2) + 0.15 else 0.7 if f1 < f2 + 0.15 else 1.0
        kc = 0.4 * kref + wrap(math.atan2(vy, vx) - h) / max(1.0, 1.6 * ds) if v > 5 else kc
        lim = 1.1 * grip / vv2
        kc = max(-lim, min(lim, kc))
        if brk > 0.0 and any(o["status"] == "track" and not o["ghost"] and -7.5 < o["track_gap"] < -3.0
                             and abs(o["lateral_offset"] - nc) < 2.4 for o in state["cars"]):
            brk = 0.0                                        # a car is on our tail: braking would only keep us locked to it
        if FADE > 1:
            CAR["mv"] = None if not sliding and abs(ext) < 0.45 else CAR["mv"]
    kc -= 0.94 * ext / v                                         # cancel the leftover spin
    steer = math.atan(kc * P["wheelbase"]) / P["max_steer"]
    if turned:                                                   # facing the wrong way: turn round, by way of the road
        steer = -1.0 if herr > 0 else 1.0
        if abs(herr) > 1.75 and abs(nc) > 4.0:
            steer = -1.0 if nc < 0 else 1.0
        thr, brk = (0.6, 0.0) if v < 8.0 else (0.0, 0.3 if v > 10.0 else 0.0)
    vl_ = me["vx"] * math.cos(me["heading"]) + me["vy"] * math.sin(me["heading"])
    CAR["stuck"] = stuck = CAR.get("stuck", 0) + 1 if abs(vl_) < 1.5 and me["throttle"] > 0.3 and me["speed"] < 2.5 else 0
    if stuck > 12:                                               # nose against something: back off for a second
        CAR["back"] = 24 if not jam else 16 + int(30 * random.random())
    if CAR.get("back", 0) > 0:
        CAR["back"] -= 1
        thr, brk, steer = -1.0, 0.0, -1.0 if wrap(h - thc) < 0 else 1.0

    # ---- DRS: open only where the reduced downforce still covers the bend and no braking is due (it needs 0.4 s to shut) ----
    drs = 0
    if me.get("drs_available") and thr > 0.9 and brk == 0.0 and v_cap > v + 0.5:
        far = int(0.5 * v / 4.0) + 1
        low = dn / (1 - P["drs_down_cut"] * me["drs"] / 100.0) * (1 - P["drs_down_cut"])
        if all(us[q] > vv2 and ks[q] * vv2 < 0.88 * mu_now * (G + low * va * va) for q in range(0, far + 1)):
            drs = 100

    # ---- ERS ----
    ers = me.get("ers") or {}
    soc = ers.get("soc", 0.0)
    e_cmd = 0.0
    if brk > 0.02:
        e_cmd = -1.0
    elif quali and CAR["run"] != "hot":                          # out and in laps: fill it up
        e_cmd = -1.0 if soc < 0.99 and v > 45.0 else 0.0
    elif thr > 0.95 and v > 60.0:
        le = CAR.get("lap_e")
        if le and le[0] == me["laps"]:
            worth, price = le[1][j], le[2] * math.exp(4.0 * (le[3][j] - soc))
        else:
            worth, price = LINE["worth"][j], LINE["price"] * math.exp(1.5 * (0.2 - soc))
        usable = (P["max_drive_accel"] * m * v - P["power"]) / 150e3
        if worth > price and soc > 0.0 and ers.get("deploy_left_mj", 0.0) > 0.0 and usable > 0.02:
            e_cmd = min(1.0, usable)
        elif worth < ERS_HARV * price and soc < 0.97:
            e_cmd = -1.0

    bias = 0.5
    if me.get("wheels"):
        q = me["wheels"]
        bias = max(0.35, min(0.65, 0.5 - BIAS_GAIN * (q["fl"]["temp"] + q["fr"]["temp"] - q["rl"]["temp"] - q["rr"]["temp"]) / 2))
    CAR["dbg"] = (e, psi, v, v2, lat / max(grip, 1), thr, brk, v_cap, air, kref)
    return {"throttle": thr, "brake": brk, "steer": max(-1.0, min(1.0, steer)), "drs": drs, "ers": e_cmd, "pit": pit,
            "tyre": tyre, "brake_bias": bias, "manual_pit": False}


def rubber_now(me):
    w = me.get("wheels")
    if not w:
        return me["tyre_grip_factor"]
    return sum(q["grip"] * q["load"] for q in w.values())
