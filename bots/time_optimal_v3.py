"""PITWALL bot (API v3): minimum-time racing line, exact-model tracking, simulated traffic decisions.

How it works, in the order things happen:
  init()    finds a rough fastest line for this track with a lap-time model (gradient descent on lateral offsets), the
            fastest legal car setup for it, then a finer line for that car. Stops itself after 2.3 s. refine() keeps improving
            the line during the race for the real wind, road grip, wetness and tyres, and install() blends each new line in
            ahead of the car.
  drive()   predicts the car one control tick ahead with the game's own physics, plans speed over the next 320 m from the
            grip it will really have there, and steers almost dead-beat onto the path.
  traffic   rivals() predicts the other cars from their earlier laps and from how they are moving now; plan_moves() drives a
            few dozen paths (racing lines made for one side of the road by side_steps(), lanes, ways round a car, ways back to
            the line) 3.6 s ahead among them in explore() and takes the best one; on the way to the first corner the inside
            is worth extra; slide_out() decides whether to brake after a knock.
  strategy  tyre_plan() / want_pit() choose compound and stops from wear and the rain forecast; ers_plan() / lap_energy()
            spend the battery where a joule saves most time; quali_step() runs out-lap, one flat-out lap, in-lap: the out
            lap cools or warms the tyres for the lap, depending on what a flat-out lap does to them on that track that day.
            In the 24-hour race fuel_plan() takes fuel for one stint at a time and the stint plans know the fuel on board.
  safety    drive() runs pilot(); if that fails, the last controls are repeated for one tick and then rescue(), a simple
            careful driver, takes the car round. What is learnt about tyre wear is kept in state["mem"] for a process
            that starts in mid-race.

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
EDGE = 8.2           # m, furthest the car centre goes from the centreline (white line at 7.5; past 8.5 all wheels are off)
EDGE_Q = 8.78         # m, the same in qualifying, where only the centre past 8.9 counts
OUT_LAP = 0.4         # share of the usual grip used on a qualifying out lap: the soft tyres must be cool and fresh at the line,
#                       hot ones cost a second on the lap that counts
Q_LAUNCH = 900.0      # m before the line where the out lap turns into the run-up to the flying lap
Q_TRACT = 1           # 1: the out lap also accelerates gently (the tyres heat up under power as well)
Q_BRAKE = 0.0         # share of the usual braking on the out lap, if more than OUT_LAP: less in the way of cars braking late behind
Q_FIRST = 1           # 1: flat out on the tyres the session starts on (they come off after one lap anyway)
Q_QUIT = 0.7          # s behind our best lap at the same place: this lap is lost, in for new tyres at the end of it (0: never)
Q_HOLD = 7.0          # s at most to wait in the pit box so that the last flying lap starts just before the flag (0: never)
Q_GAP = 0.0           # s of road wanted behind a car on the same kind of lap before the flying lap starts (0: none)
Q_SAFE = 12.0         # s before the flag by which the last flying lap is planned to start
Q_PLAN = 0            # 1: out laps as gentle as the number of runs that fit allows, between Q_FAST and Q_SLOW (0: always OUT_LAP)
Q_FAST, Q_SLOW = 0.5, 0.33
Q_AIM = -8.0          # degC against the tyre's best temperature that the hottest wheel is kept at on the out lap (None: fixed pace)
Q_ADAPT = 1           # 1: that aim follows what a flat-out lap does to the tyres here today, between Q_COLD and Q_WARM
Q_COLD, Q_WARM = -12.0, 4.0     # aim where a flat-out lap overheats the tyres (as cool as they get), and where it leaves them cold
Q_STEP = 0.15         # share of the grip added per degC that the hottest wheel is below the aim
Q_PUSH = 0.9          # most of the usual grip an out lap uses to warm cold tyres
KERB_SOFT = 0.08      # m, blur of the asphalt/kerb grip step seen by the line optimiser
POLE = 0.55           # closed-loop pole (per tick) of the path-tracking law
PIT_WEAR = 0.72    # wear we never want to drive past: grip falls off a cliff after 0.75
PIT_LOSS = 28.5    # s, what a stop costs (lane, service and cold out-lap)
FRESH_RACE = 1      # 1: the car that qualified starts the race knowing no more than its team mate that did not
GRID_FIX = 1        # 1: no backing off while held on the grid, and find the car again whenever the server has moved it
BOX_SHARE = 0  # 1: a team has one pit box for both cars; the car that would have to queue for it stays out a lap instead
BOX_GAP = 2.0       # s between the team mate leaving the box and our reaching it, below which we count the box as taken
REPAIR_MIN = 0.004  # damage above this is repaired at every stop: 6 s once for a wreck, against 16 % of every lap carried
DMG_LAP = 0.0  # share of the lap time a fully damaged car loses (less downforce and power, more drag): stops are planned with it
CAR_LEN = 5.6         # m
SIDE = 2.55           # m between car centres that counts as clear (cars are 2.0 wide)
LANE_ACC = 9.0       # m/s2 of sideways acceleration a lane change is sized for
EDGE_W, EDGE_0, EDGE_T, EDGE_B = 20.0, 0.1, 60.0, 60.0    # m, what a path costs that leaves the road, or bends more than the grip allows; also the one we are on
ROOM = 7.75            # m from the centreline that a sideways move may use
DWELL = 14             # ticks a chosen lane is kept unless contact looms
STEPS, DT = 24, 0.15  # horizon of the traffic rollouts
CELL = 8.0            # m, resolution of what is remembered of the other cars' laps
START, START_Y = 30, 5.8  # m, what being on the inside on the way to the first corner is worth, and how far inside
EVERY = 2   # ticks between looks for a better path in traffic
SHIFT_B, SHIFT_G = 0.02, 0.03     # share of the grip held back off the planned line
MINB = 0.35  # share of the grip that can be had for braking even in a bend
HOLDB = 1.4  # twice the share of the possible braking that a planned approach to a car uses
WAY_H, WAY_N = 8.0, 40  # m between the nodes of such a way, and how many
WAY_W = 0.03  # how firmly it keeps clear of a car
WAY_M = 0.35  # m of room beyond SIDE it plans for
MORE = 0.3   # m, extra room to other cars asked of a change of plan
CRASH = 100.0  # m, what touching another car costs in a rollout, times the chance of it
NEAR, NEAR_Q = 4.0, 4  # times that when it would come within NEAR_Q steps: such a touch really happens, and costs about 570 m
SOFT = 1.1   # m over which the chance of touching goes from none to certain
CB, CBM = 0.85, 40.0  # behind a car: share of the grip left over in the bend that we count on for braking, and m/s2 at most
REACT = 0.5  # s before that braking counts: a car can also move in front of us, or brake, when we do not expect it
CAPS = 0.6  # largest share of the grip taken from steering to brake for a car ahead
# how a car goes on moving sideways, against its usual line, t seconds from now: shares of its offset, its sideways speed and
# its sideways acceleration now (fitted to 22-car races)
SWT = (0.0, 0.15, 0.3, 0.45, 0.75, 1.05, 1.5, 2.1, 3.0, 3.6)
SWA = (1.0, 1.0, 0.995, 0.972, 0.894, 0.797, 0.634, 0.437, 0.25, 0.15)
SWB = (0.05, 0.19, 0.296, 0.393, 0.509, 0.527, 0.437, 0.275, 0.12, 0.05)
SWC = (0.0, 0.019, 0.062, 0.084, 0.110, 0.117, 0.103, 0.069, 0.03, 0.01)
PASS = 4.0  # m, what having got past a car is worth
LANES = (-7.2, -4.8, -2.4, 0.0, 2.4, 4.8, 7.2)
SPEED_W = 1.5        # s, what a m/s at the end of a rollout is worth in metres
STAY = 1.8            # m of progress another lane must gain before we change our mind
LINE_BONUS = 0.8      # m, preference for being on the planned line
GAP = 1.0            # m kept behind a car we follow
GHOSTS = 1           # 1: a car just out of the pits counts as soon as it will be solid before we are through it (0: never, as before)
GHOST_S = 2.0        # s for which such a car cannot be touched (the game's PIT_EXIT_GHOST_S)
BACK_S = 0.0         # s: cars behind that reach us within this time count too (0: only those 14 m behind, as before)
FOLLOW_B = 11.0       # m/s2 of braking advantage assumed over the car ahead
COARSE = 2            # the car is picked with a line made of every COARSE-th node
SHARE = 0.35          # of the time at load that goes into that
PLAN_S = 2.3          # s, wall-clock budget for the optimiser when the bot loads
REG_A = 0.005          # line cost: s per (lateral grip usage)^2 summed over nodes (keeps demand low where time is flat)
REG_DK = 1000.0        # line cost: squared change of curvature between nodes
ERS_HARV = 0.35       # harvest on the throttle where a joule buys less than this share of the going price
BIAS_GAIN = 0.0      # brake balance shift per degC of front-rear temperature difference
WAKE_GEO = 1            # 1: the dirty air of the cars ahead is worked out for every node of the speed plan from where they will be
WAKE_M = 0.5            # m by which a wake is taken to be wider than it is
OWN_PLAN = 1            # 1: a car more than OWN_G m ahead sets no speed cap while our own speed plan keeps us OWN_M m (and 0.05 s) behind where it is
OWN_G, OWN_M = 25.0, 6.0   #    going to be for the next 3.6 s. Without it a car in the slow corner after a fast bend had us brake in mid-bend, as if
                        #    the little braking the bend leaves were all we would ever have, and the car ran wide at the exit: track limits
OWN_V = 0.9             # ... and only a car that is, where it is now, at least this share of our own planned speed there: one that is slower
                        #    than we would be is one we are catching, however far ahead (without this: contact with slower cars in bends)
OWN_T = 0.6             # ... and only a car at least this many seconds up the road: closer than that we are following it, and the careful rule holds
                        #    Measured both ways: among cars of our own pace on a copy of a site track 1 offence against 14 and 0.3 % faster;
                        #    among slower bots on generated tracks 0.25 % slower, with one more contact per car per race. 0 is the old careful limit
SURF_W = 1             # 1: the kerb factor of the line is brought from the wetness it was planned for to the wetness now (0: the wet
                       #    was taken off twice once the line had been planned anew in the rain: kerbs at 0.6 instead of 0.8)
KERB_WET = 1            # 1: on a wet kerb (or wet grass) the grip the car reports is 13 % (30 %) lower than on the road beside it. The speed plan took
                        #    that for the road ahead, dropped by 10 m/s the moment the car touched the exit kerb, and the braking that followed
                        #    took the steering with it: off the road, in the rain, at the exit of fast bends
CAP_T = 1               # 1: behind a car we count on the braking each part of the approach leaves us; 0: on the least of the next second
TOW_HOLD = 1            # 1: stay in the wake of the car ahead on a straight until we close fast enough to pass it
TOW_SEEK = 1            # 1: and move back to the line behind it from a lane beside its path
TOW_V, TOW_GAP, TOW_Y = 30.0, 40.0, 1.3      # m/s we must be doing, m behind it at most (nose to tail), m beside its path at most
TOW_ROAD, TOW_T = 150.0, 1.6                 # m and s of road without a braking point that must lie ahead
TOW_MIN, TOW_PULL = 4.0, 1.5                 # pull out at this many m, or when we would reach the car in this many s
TOW_ROOM, TOW_REACH = 6.0, 6.5               # seek only with this many m more than that, and from at most this far beside its path
TOW_SEEN = 20                                # looks at a car in corners before we believe its pace there
TOW_PACE = 0.84                              # only behind cars that take corners at least this fast against our plan (speed squared):
                                             # a slower one brakes early, and is passed there from a lane beside it
TOW = 1                 # 1: candidate paths are tried with the tow (24 % less drag) and dirty air (18 % less downforce) they would really have
STRAIGHTS = 1           # 1: on the straights of our plan a car ahead is expected to go as fast as its engine allows, whatever its pace in the bends
ARCS = 1                # 1: other cars' progress along the centreline allows for which side of the bend they are on
CROWD = 0.05            # share of grip held back in corners with a car alongside
SIDES = ((1.3, 7.6), (-7.6, -1.3), (3.6, 7.6), (-7.6, -3.6))      # parts of the road (m left of the centre) that get a racing line of their own, for driving beside others
POLISH = 12           # restarts of the line search while parked before the start
ITERS_TICK = 5        # line-optimiser iterations per control tick (about 1 ms each)
STINTS = 1             # plan all remaining stints together instead of pitting at a fixed wear
MEMO = 1               # 1: what is learnt about tyre wear goes into state["mem"], for a process that starts in mid-race
WET_AHEAD = 1          # 1: grip ahead from the water on each cell and lane of the road, not from the water under the car now
RESCUE = 1             # 1: an error in drive() gets the car a careful stand-in for that tick instead of the game's brake
FAULT = 0              # tests only: drive() fails on every FAULT-th tick (negative: on every tick after the -FAULT-th)
FAILS = [0, ""]        # errors caught since the bot loaded, and the last one
ENDURO = 1             # 1: the 24-hour race is driven with fuel for one stint at a time and its stops are planned with the fuel on board
FUEL_SPARE = 1.2       # laps of fuel taken on beyond the laps planned for the stint
FUEL_MIN = 0.1         # laps of fuel that must be left at the pit entry
FUEL_LAPS = 14         # laps of fuel to take when no stint has been planned yet
FUEL_T = 0.19          # share of the lap time that grows with the car's mass (measured: 1.1 s a lap for 90 kg at 805 kg)
LONG = 60              # laps: a longer race is planned as if this many were left
BOX_EARLY = 1          # 1: when both cars of the team plan to stop next lap, the one with the higher number stops now
BOX_WIN = 9.0          # s between the two reaching the box, below which the second would have to wait
OFF = 3.0              # m, what being off the planned line at the end of a rollout is worth
OURS = 2.0             # m. While we stay on the path we are on, a car whose nose is less than OURS m past our tail has to look out
OURS_Y = 2.0           # for us: it is not pictured running into us or through us, only drawing level, OURS_Y m or more to one side.
                       # Before, a car that followed closely and braked later was pictured inside our car at every turn-in: each
                       # path then cost a crash, ours included, the car left its line and its plan, took the bend 10 m/s slower and
                       # gave the place away (1 Jan 2027: a second lost to one such car at the first bend of Vilanova). 50 starts
                       # with the fastest rival 7-20 m behind: 0.73 s lost instead of 1.46, passed in 27 instead of 35. At 4.1
                       # (until it is nearly level) two-car results are no better on equal tyres and full fields see half a knock
                       # more per team and race: it turns in on cars that are half alongside. OURS None: as before
FAR = 2.0              # times that is added while the nearest car ahead is still 24 m away or more (none of it at 12 m)
MIDLIFE = 0.94          # the race line is made for tyres with this share of their fresh grip
ML_LAPS = 14.0         # in races shorter than this many laps the tyres stay fresher: closer to full grip
ARC_W, ARC_A, ARC_R = 0.003, 0.3, 7.4     # ways: how firmly they stay on the road, price of bending beside the line, m from the centre they may use
DEV = 1.4              # m off the path before it is planned afresh from where the car is
QW, QO, QB, QC = 60.0, 15.0, 150.0, 0.95     # choosing the way back: m per m too wide, per m/s too fast, per share of grip above QC
QT = 250.0              # m, what a way back that may leave the road costs
HARV = 1               # slow down with the battery's generator where it does the job: that costs no tyre grip
HV_KW = 200.0          # kW of generator drag the line and the speed plan count on
SPARE = 1              # charge the battery with engine power the car cannot use
HORIZON = 80          # path nodes (4 m each) in the live speed plan
AUTO_SETUP = True
SETUP_GRIP = (1.0, 0.92)         # shares of the fresh grip the car is chosen for: tyres are worn for most of a race
TYRE_LEVEL = 4
BATT_LEVEL = 0         # battery level of the race car
Q_AUTO = 0             # choose the qualifying car's battery by the lap model
Q_LEVELS = ((3, 4), (5, 4), (7, 3))      # (battery, tyre) levels it may have
Q_GAIN = 0.15          # s the flying lap must gain before a bigger battery is taken
QDBG = {}
Q_BATT, Q_TYRE = 0, 4       # battery and tyre level of the team's first car, the only one that drives in qualifying (its lap places both cars); battery 0 = same car as its team mate
SETUP = {"downforce": 3, "drag": 10, "battery": 0, "tyres": 4, "weight": 4}
QSET = {}             # the qualifying car, if it is a different one
TYRE_24 = 9            # tyre level of the car for the 24-hour race (0: the usual one): rain most of the day, and every stop there costs half a lap
ESET = {}             # that car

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
        self.lim = None                                     # (lowest, highest) offset, if not the whole road
        self.gen = None
        self.wetness = 0.0
        self.v0 = None                                      # entry speed of a lap that starts and ends at the line
        self.ds = tr.get("ds", 4.0)                          # m between nodes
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
        gen = HV_KW * 1e3 / m if HARV else 0.0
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
            if gen:                                         # off the brakes: generator drag on top of 6 m/s2 from the tyres
                hp = gen / v
                if f > 6.0:
                    if 6.0 + hp > f:
                        f, fu, fk, fm = 6.0 + hp, -0.5 * hp / u, 0.0, 0.0
                else:
                    f, fu = f + hp, fu - 0.5 * hp / u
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

    def steps(self, sched=((60, .6, .1, 400), (30, .3, .03, 800), (15, .1, .01, 1500)), secs=0.0):
        N = self.N
        lo, hi = self.lim or (-self.w, self.w)
        om = 2 * np.pi * np.arange(N // 2 + 1) / N / self.ds
        for lam, s0, s1, iters in sched:
            H = 1 / (1 + (om * lam) ** 4)
            m, v, n = np.zeros(N), np.zeros(N), self.best[1].copy()
            t0 = time.perf_counter()
            for it in range(iters):
                f = it / iters
                if secs:                                    # settle down in time even where the computer is slow
                    f = max(f, (time.perf_counter() - t0) / secs / len(sched))
                    if f >= 1.0:
                        break
                T, g = self.grad(n)
                if T < self.best[0]:
                    self.best = (T, n.copy())
                g = np.where(((n >= hi - 1e-6) & (g < 0)) | ((n <= lo + 1e-6) & (g > 0)), 0.0, g)
                g = np.fft.irfft(np.fft.rfft(g) * H, N)
                m = 0.9 * m + 0.1 * g
                v = 0.99 * v + 0.01 * g * g
                vs = np.convolve(np.r_[v[-15:], v, v[:15]], np.ones(31) / 31, "valid")
                n = np.clip(n - (s0 + (s1 - s0) * f) * m / (np.sqrt(vs) + 1e-9), lo, hi)
                yield it

    def run(self, budget_s, sched):
        self.gen = self.steps(sched, budget_s)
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
    LINE["surfw"] = pl.wetness
    T, V = pl.ers_plan(k, l, sf)
    cxs, cys, cdx, cdy, cl, ck, _ = pl.geom(np.zeros(pl.N))
    N1 = (np.roll(n, -1) - np.roll(n, 1)) / (cl + np.roll(cl, 1))
    CENTRE.update(N=pl.N, px=cxs.tolist(), py=cys.tolist(), dx=cdx.tolist(), dy=cdy.tolist(), l=cl.tolist(), k=ck.tolist(),
                  hd=np.unwrap(np.arctan2(cdy, cdx)).tolist())
    ck = np.asarray(ck)                                       # the track is given to the centimetre: without this, paths beside the line have kinks
    ck = smooth(np.concatenate([ck[-8:], ck, ck[:8]]), (1.0, 2.0, 3.0, 4.0, 3.0, 2.0, 1.0))[8:-8]
    LINE.update(ka=np.asarray(k), na=np.asarray(n), kca=ck, n1a=np.asarray(N1), ua=np.asarray(V) ** 2, surf=sf.tolist(), n1=N1.tolist(), kc=ck.tolist(), worth=pl.worth.tolist(), price=pl.price, n=n.tolist(), px=px.tolist(), py=py.tolist(), dx=dx.tolist(), dy=dy.tolist(), l=l.tolist(),
                k=k.tolist(), hd=hd.tolist(), U=(V * V).tolist(), T=T, N=pl.N, src=list(pl.src), val=list(pl.val),
                pwm=np.asarray(pl.pw) / pl.m)
    side_lines(pl)


def sway(k, kc, n):
    """Second derivative of the sideways position n of a path with curvature k, beside a centreline with curvature kc."""
    g = np.maximum(0.4, 1.0 - kc * n)
    return (k - kc / g) * g * g


def side_steps(pl, sched, fine):
    """Work out a racing line for each part of the road in SIDES, a few steps at a time: roughly on every other node, then all."""
    N = pl.N
    for q, lim in enumerate(SIDES):
        old = LINE["side"][q] if q < len(LINE.setdefault("side", [])) else None
        rough = Planner({"centerline": TRACK["centerline"][::2], "heading": TRACK["heading"][::2], "ds": 8.0,
                         "half_width": TRACK.get("half_width", 7.5)}, pl.mu, pl.kd, pl.cd, pl.m, pl.w)
        rough.lim, rough.mus, rough.tail, rough.pw = lim, pl.mus[::2], pl.tail[::2], list(pl.pw[::2])
        rough.best = (1e9, np.clip(pl.best[1][::2] * 0.45 + 0.5 * (lim[0] + lim[1]), *lim) if old is None else old[::2].copy())
        for _ in rough.steps(sched):
            yield
        n = np.interp(np.arange(N), np.arange(rough.N + 1) * 2.0, np.r_[rough.best[1], rough.best[1][0]])
        n = smooth(np.concatenate([n[-8:], n, n[:8]]))[8:-8]
        full = Planner(TRACK, pl.mu, pl.kd, pl.cd, pl.m, pl.w)
        full.lim, full.mus, full.tail, full.pw = lim, pl.mus, pl.tail, list(pl.pw)
        full.best = (1e9, np.clip(n, *lim))
        for _ in full.steps(fine):
            yield
        while getattr(CAR.get("mv"), "q", 0) == q + 1 and CAR["mv"].active():       # not while we drive on it
            yield
        if old is None:
            LINE["side"].append(full.best[1])
        else:
            LINE["side"][q] = full.best[1]
        side_lines(pl)


def side_lines(pl):
    """The side lines as drive() needs them: offset from the planned line and its first two derivatives."""
    cl = np.asarray(CENTRE["l"])
    LINE["alt"] = [None]
    for n in LINE.get("side", ()):
        k = pl.geom(n)[5]
        k = smooth(np.concatenate([k[-8:], k, k[:8]]))[8:-8]
        d = (n - LINE["na"], (np.roll(n, -1) - np.roll(n, 1)) / (cl + np.roll(cl, 1)) - LINE["n1a"],
             sway(k, LINE["kca"], n) - sway(LINE["ka"], LINE["kca"], LINE["na"]))
        LINE["alt"].append(tuple(d) + tuple(a.tolist() for a in d))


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
    if mv is not None and not mv.beside() and mv.o is not None and mv.xo < mv.o.L:      # its offsets were from the old line: plan it afresh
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
    kind = (state.get("session") or {}).get("type")
    if (CAR.setdefault("kind", kind) == "quali") != (kind == "quali"):      # qualifying is over: the race needs its own line
        CAR["ref"] = None
        for q in ("env", "keep", "tg", "run", "runlap", "lap_e", "q"):
            CAR.pop(q, None)
        if FRESH_RACE:                                      # and a clean memory: how the others drove on their qualifying, out
            keep = {q: CAR[q] for q in ("tick", "zone", "cells", "ref") if q in CAR}      # and in laps, our tyre wear and pace
            CAR.clear()                                     # on those laps, and any move we were in the middle of mislead it
            CAR.update(keep)
    CAR["kind"] = kind
    ref = CAR.get("ref")
    need = None
    wet = w.get("wetness", 0.0)
    if "wind" in w:
        if "env" not in CAR:
            CAR["envw"] = wet
            pl.w = EDGE_Q if kind == "quali" else EDGE
            pl.best = (1e9, np.clip(pl.best[1], -pl.w, pl.w))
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
    if kind != "quali" and CAR.get("env") is not None and (ref is None or len(LINE.get("side", ())) < len(SIDES)) and LINE.get("sides", 0) < 2:
        if LINE.get("side_gen") is None:
            LINE["side_gen"] = side_steps(pl, *(((60, .5, .1, 60), (25, .25, .05, 60)), ((15, .08, .02, 60),)) if not LINE.get("sides") else (((25, .2, .03, 300),), ((15, .08, .01, 200),)))
        t0 = time.perf_counter()
        for _ in range(ITERS_TICK):
            if time.perf_counter() - t0 > 0.008:
                break
            if next(LINE["side_gen"], 0) == 0:
                LINE["side_gen"], LINE["sides"] = None, LINE.get("sides", 0) + 1
                break
        return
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
    t0 = time.perf_counter()                                 # the game gives up on a bot that is silent for 3 s
    left = lambda: PLAN_S - 0.1 - (time.perf_counter() - t0)
    P.update(params)
    TRACK.clear()
    TRACK.update(track)
    kd, cd, m = effects(SETUP)
    N, q = len(track["heading"]), COARSE
    rough = dict(track, centerline=track["centerline"][::q], heading=track["heading"][::q], ds=4.0 * q)
    pl = Planner(rough, P["mu"] * PLAN_GRIP, kd, cd, m, EDGE)       # every other node: twice as fast, good enough to pick the car
    pl.run(SHARE * PLAN_S, ((60, .6, .1, 400), (30, .3, .05, 400)))
    if AUTO_SETUP:
        t1 = left()
        SETUP.update(choose_setup(pl, (1.0,)))
        if SETUP["downforce"] > 2 and left() > 2.2 * (t1 - left()) + 0.1:      # bends that are not flat out: the car for worn tyres
            SETUP.update(choose_setup(pl, SETUP_GRIP))
        ESET.clear()
        if ENDURO and TYRE_24 and TYRE_24 != TYRE_LEVEL:
            ESET.update(choose_setup(pl, SETUP_GRIP if SETUP["downforce"] > 2 else (1.0,), None, TYRE_24))
        QSET.clear()
        if Q_AUTO and left() > 0.5:
            QSET.update(choose_q(pl) or {})
        elif Q_BATT and (Q_BATT, Q_TYRE) != (BATT_LEVEL, TYRE_LEVEL):
            QSET.update(choose_setup(pl, (1.0,), Q_BATT, Q_TYRE))
    n = np.interp(np.arange(N), np.arange(len(pl.best[1]) + 1) * float(q), np.r_[pl.best[1], pl.best[1][0]])
    pl = Planner(track, P["mu"] * PLAN_GRIP, *effects(SETUP), EDGE)
    pl.best = (1e9, n)
    pl.run(max(0.1, left()), ((30, .2, .03, 300), (15, .1, .02, 500)))
    LINE["pl"] = pl
    g = pl.geom(pl.best[1])
    lap0 = pl.lap(g[5], g[4], False)[0]
    pl.mus = pl.mus * 0.7
    LINE["gx"] = math.log(pl.lap(g[5], g[4], False)[0] / lap0) / -math.log(0.7)      # lap time goes with grip^-gx
    pl.mus = pl.mus / 0.7
    _finish_line(pl, pl.best[1])
    LINE["T0"] = LINE["T"]                                    # lap time on fresh mediums in the dry


def stat_cost(l):
    return l * l / 4.0 + l


def choose_setup(pl, grips, batt=None, tyre=None):
    """Fastest legal car for this line under the lap model (tyre and battery levels fixed: they pay off over a stint or a single lap)."""
    batt = BATT_LEVEL if batt is None else batt
    tyre = TYRE_LEVEL if tyre is None else tyre
    g = pl.geom(pl.best[1])
    k, l, sf = g[5], g[4], pl.surface(pl.best[1])[0]
    keep, mus = (pl.kd, pl.cd, pl.m, pl.pw), pl.mus
    best = None
    for D in range(11):
        for R in range(4, 11):
            left = 60.0 - stat_cost(D) - stat_cost(R) - stat_cost(tyre) - stat_cost(batt)
            if left < 0:
                continue
            W = max(w for w in range(11) if stat_cost(w) <= left + 1e-9)
            lv = {"downforce": D, "drag": R, "battery": batt, "tyres": tyre, "weight": W}
            pl.kd, pl.cd, pl.m = effects(lv)
            T = 0.0
            for q in grips:
                pl.mus = mus * q
                T += pl.lap(k, l, False, sf)[0]
            if best is None or T < best[0]:
                best = (T, lv)
    (pl.kd, pl.cd, pl.m, pl.pw), pl.mus = keep, mus
    CAR["rec"] = best[2:]
    return best[1]


def choose_q(pl):
    """The car for qualifying, if a bigger battery makes one flying lap faster under the lap model: full at the line, up to
    4 MJ spent, soft tyres. On twisty tracks braking fills a small battery often enough and the weight only costs."""
    g = pl.geom(pl.best[1])
    k, l, sf = g[5], g[4], pl.surface(pl.best[1])[0]
    keep = pl.kd, pl.cd, pl.m, pl.pw, pl.mus, getattr(pl, "worth", None), getattr(pl, "price", None)
    pl.mus = pl.mus * WET_GRIP["soft"][0]

    def flying(lv):
        pl.kd, pl.cd, pl.m = effects(lv)
        pl.pw = [P["power"]] * pl.N
        mj = 2.0 + 0.3 * lv["battery"]
        T, V = pl.ers_plan(k, l, sf, mj)
        pl.v0 = float(V[-1])
        T, V = pl.ers_plan(k, l, sf, mj)
        pl.v0 = None
        return T
    best = (flying(SETUP) - Q_GAIN, None)
    QDBG.clear()
    QDBG[0] = best[0] + Q_GAIN
    for b, t in Q_LEVELS:
        lv = choose_setup(pl, (1.0,), b, t)
        T = flying(lv)
        QDBG[b] = T
        if T < best[0]:
            best = (T, lv)
    pl.kd, pl.cd, pl.m, pl.pw, pl.mus, pl.worth, pl.price = keep
    return best[1]


def setup(ctx):
    """The team's first car is the only one that drives in qualifying, and its lap places both cars on the grid: it gets the
    car for one fast lap. The two cars are separate copies of this script and only know their id here: the first car is
    asked first and (as the game hands out ids) has the odd one. If either is not so, both get the race car."""
    cid = ctx.get("car_id") if isinstance(ctx, dict) else None
    if ENDURO and ESET and isinstance(ctx, dict) and ctx.get("endurance"):
        return dict(ESET)
    if QSET and isinstance(cid, int) and not (ENDURO and ctx.get("endurance")):       # the 24-hour race has no qualifying
        seen = np.__dict__.setdefault("_pw_first_car", {})      # the one thing both copies can see
        if seen.setdefault((ctx.get("race_id"), globals().get("__file__")), cid) == cid and cid % 2 == 1:
            return dict(QSET)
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
    ec, lm = CAR.get("ecmd", 0.0), ers.get("limit", 1.0)      # the battery command that is running now
    dep = 150e3 * ec * lm if ec > 0.0 and ers.get("soc", 0.0) > 0.0 and ers.get("deploy_left_mj", 0.0) > 0.0 else 0.0
    gen = -250e3 * ec * lm if ec < 0.0 and brk <= 0.0 and ers.get("soc", 1.0) < 0.999 else 0.0
    pw = (P["power"] + dep) * (1 - 0.25 * dmg)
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
            a = min(thr * min(pw / (m + CAR.get("fuelkg", 0.0)) / max(abs(vl), 1.0), P["max_drive_accel"]), P["traction_limit"] * g)
        elif thr < 0 and vl > 0.05:
            a = 6.0 * thr
        if brk > 0 and vl > 0.05:
            a -= brk * min(P["brake_limit"] * g, P["max_brake_accel"])
        a = max(-g, min(g, a))
        la = math.sqrt(max(g * g - a * a, 0.0))
        al = max(-la, min(la, -vt / dt))
        aw = vl - wind
        vl = max(0.0, vl + (a - cdd * aw * abs(aw) - P["rolling"] - gen / m / max(5.0, vl)) * dt)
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
def between(A, i, u):
    """Value of a per-node list u of the way from node i to the next one."""
    a = A[i]
    return a + (A[i + 1 if i + 1 < len(A) else 0] - a) * u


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
    """Offset from the planned line, from where the car is now back to zero, along the path that bends least within the
    road: a cubic spline worked out by ways(). Same interface as Quint."""

    def many(self, x):
        """at() for an array of places: offset and second derivative."""
        t = np.maximum(0.0, x) / WAY_H
        i = np.minimum(t.astype(int), len(self.o) - 2)
        f, o, h, o2 = t - i, np.array(self.o), WAY_H, np.array(self.o2)
        a, b = o2[i], o2[np.minimum(i + 1, len(o2) - 1)]
        on = x < self.L
        return (np.where(on, o[i] + f * (o[i + 1] - o[i]) + h * h / 6 * ((f ** 3 - f) * b + ((1 - f) ** 3 - (1 - f)) * a), 0.0),
                np.where(on, a + (b - a) * f, 0.0))

    def at(self, x):
        if x >= self.L:
            return 0.0, 0.0, 0.0
        x = max(0.0, x) / WAY_H
        i = int(x)
        f, o, h = x - i, self.o, WAY_H
        a, b = self.o2[i], self.o2[min(i + 1, len(self.o2) - 1)]
        d = o[i + 1] - o[i]                                 # cubic piece with these second derivatives
        return (o[i] + f * d + h * h / 6 * ((f ** 3 - f) * b + ((1 - f) ** 3 - (1 - f)) * a),
                d / h + h / 6 * ((3 * f * f - 1) * b - (3 * (1 - f) ** 2 - 1) * a), a + (b - a) * f)


def along(A, z):
    """Values of a per-node array at places z, in nodes."""
    i = z.astype(int)
    f = z - i
    return A[i % len(A)] * (1.0 - f) + A[(i + 1) % len(A)] * f


def ways(jc, off, slope, specs, u=0.0):
    """Many Arcs at once, for a way back to the line or past other cars. specs: list of (metres until it is on the line,
    [(from node, to node, lowest, highest sideways position), ...]). Nodes are WAY_H metres apart, WAY_N of them."""
    h, M = WAY_H, WAY_N
    i = jc + u + np.arange(M + 1) * h / 4.0
    k, n = along(LINE["ka"], i), along(LINE["na"], i)[1:M]
    if "D" not in CAR:
        D = np.zeros((M + 1, M + 2))                         # second differences at nodes 0..M of offsets 0..M+1
        q = np.arange(1, M + 1)
        D[q, q - 1], D[q, q], D[q, q + 1] = 1 / h ** 2, -2 / h ** 2, 1 / h ** 2
        D[0, 0], D[0, 1] = -2 / h ** 2, 2 / h ** 2           # the first one also takes the direction we are going in
        T = np.diag(np.full(M + 1, 4.0)) + np.eye(M + 1, k=1) + np.eye(M + 1, k=-1)
        T[0, 1] = 2.0
        F = D[:, 1:M].copy()
        F[0] *= 0.5
        CAR["D"] = D, F, (1 + ARC_A) * F.T @ D[:, 1:M], np.linalg.inv(T / 6.0)
    D, F, A, D2 = CAR["D"]
    C = len(specs)
    fix = D[:, 0] * off
    fix[0] -= 2.0 * slope / h
    b = -F.T @ (k + (1 + ARC_A) * fix)
    lo, hi, wt = np.tile(-ARC_R - n, (C, 1)), np.tile(ARC_R - n, (C, 1)), np.full((C, M - 1), ARC_W)
    lo, hi = np.minimum(lo, 0.0), np.maximum(hi, 0.0)       # the line itself is always allowed
    W, tgt = np.zeros((C, M - 1)), np.zeros((C, M - 1))
    ends = []
    for c, (L, bounds) in enumerate(specs):
        e = max(4, min(M, int(L / h + 0.5)))
        ends.append(e)
        for a, z, l, r in bounds:
            a, z = max(1, a - 1), max(0, z)
            lo[c, a:z] = np.maximum(lo[c, a:z], l - n[a:z])
            hi[c, a:z] = np.minimum(hi[c, a:z], r - n[a:z])
            wt[c, a:z] = WAY_W
        wt[c, e - 1:] = 1.0
        lo[c, e - 1:] = hi[c, e - 1:] = 0.0
        W[c, e - 1:] = 1.0
    q = np.arange(M - 1)
    for it in range(4):
        AA = np.repeat(A[None], C, 0)
        AA[:, q, q] += W
        z = np.linalg.solve(AA, (b + W * tgt)[:, :, None])[:, :, 0]
        bad = (z < lo - 0.05) | (z > hi + 0.05)
        if not (bad & (W == 0)).any():
            break
        tgt = np.where(z < lo - 0.05, lo, np.where(z > hi + 0.05, hi, tgt))
        W = np.where(bad | (W > 0), wt, 0.0)
    o = np.zeros((C, M + 2))
    o[:, 0], o[:, 1:M] = off, z
    o2 = o @ D.T
    o2[:, 0] -= 2.0 * slope / h
    o2 = o2 @ D2.T
    out = []
    for c in range(C):
        a = Arc.__new__(Arc)
        a.L, a.d1, a.o, a.o2 = ends[c] * h, 0.0, o[c].tolist(), o2[c].tolist()
        out.append(a)
    return out


class Move:
    """The path actually driven: the planned line plus up to three offsets. A lane y metres left of the centreline or one
    of the side lines, blended in with a weight (so the path stays between the two and never leaves the road), and an
    offset o that fades out: the way back after a knock, or a way past another car."""

    def __init__(self, w, y, o=None, q=0, wq=None):
        self.w, self.y, self.xw, self.xy = w, y, 0.0, 0.0
        self.q, self.wq, self.xq = q, wq, 0.0                # number of the side line (0: none) and its weight
        self.o, self.xo = o, 0.0
        self.past = False                                    # a way round another car

    def beside(self):
        """On (or going to) a side line."""
        return self.q > 0 and self.wq.d1 > 0.0

    def fading(self):
        return self.o is not None and self.xo < self.o.L

    def active(self):
        return self.xw < self.w.L or self.w.d1 > 1e-6 or self.fading() or self.q > 0 and (self.xq < self.wq.L or self.wq.d1 > 0.0)

    def advance(self, d):
        self.xw += d
        self.xy += d
        self.xo += d
        self.xq += d

    def at(self, x, k, kc, n, n1, i, u=0.0):
        """Offset from the line, its slope, and the curvature of the path x metres on, which is u of the way from node i to the next."""
        o = o1 = o2 = 0.0
        g = 1.0 - kc * n
        g = g if g > 0.4 else 0.4
        n2 = (k - kc / g) * g * g                            # second derivative of the line's own sideways position
        if self.q:
            w, w1, w2 = self.wq.at(self.xq + x)
            if w != 0.0 or w1 != 0.0 or w2 != 0.0:
                a, a1, a2 = LINE["alt"][self.q][3:]
                b = i + 1 if i + 1 < len(a) else 0
                d, d1, d2 = a[i] + (a[b] - a[i]) * u, a1[i] + (a1[b] - a1[i]) * u, a2[i] + (a2[b] - a2[i]) * u
                o, o1, o2 = w * d, w * d1 + w1 * d, w * d2 + 2 * w1 * d1 + w2 * d
        if self.fading() and self.xo + x < self.o.L:
            z, z1, z2 = self.o.at(self.xo + x)
            o, o1, o2 = o + z, o1 + z1, o2 + z2
        w, w1, w2 = self.w.at(self.xw + x)
        if w != 0.0 or w1 != 0.0 or w2 != 0.0:
            y, y1, y2 = self.y.at(self.xy + x)
            o, o1, o2 = o + w * (y - n), o1 + w1 * (y - n) + w * (y1 - n1), o2 + w * (y2 - n2) + 2 * w1 * (y1 - n1) + w2 * (y - n)
        if o == 0.0 and o1 == 0.0 and o2 == 0.0:
            return 0.0, 0.0, k
        g = 1.0 - kc * (n + o)
        g = g if g > 0.4 else 0.4
        return o, o1, kc / g + (n2 + o2) / (g * g)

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
        if self.beside():
            self.wq, self.xq = Quint(*self.wq.at(self.xq), 0.0, len_), 0.0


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
WEAR_X = {"soft": 1.75, "medium": 1.0, "hard": 0.62, "inter": 1.6, "wet": 1.3}     # wear per lap against the medium, none overheated
BEST_TEMP = {"soft": 86, "medium": 94, "hard": 101, "inter": 75, "wet": 65}     # degC; hotter tyres lose grip and wear faster


def grip_at(c, w):
    w = max(0.0, min(1.0, w)) * 5.0
    i = min(4, int(w))
    return WET_GRIP[c][i] + (WET_GRIP[c][i + 1] - WET_GRIP[c][i]) * (w - i)


def wear_x(c, w, temp):
    """Wear per lap against a dry medium: rain tyres cook on a drying track and at a temperature a slick is happy with, and
    with less grip more of the lap is driven at the limit."""
    extra = 1 + 15.0 * max(0.0, 0.2 - w) if c == "inter" else 1 + 11.4 * max(0.0, 0.35 - w) if c == "wet" else 1.0
    return WEAR_X[c] * extra * (1.45 - 0.45 * grip_at(c, w)) * (1 + 0.025 * max(0.0, temp - BEST_TEMP[c] - 10.0))


def heat_grip(c, temp):
    """Share of the grip left with the worst wheel at temp (the others are about 7 degC cooler)."""
    d = temp - 7.0 - BEST_TEMP[c]
    return 1 - np.minimum(0.27, (np.maximum(0.0, abs(d) - 8.0) / np.where(d < 0, 88.0, 67.0)) ** 2)


def temp_at(wear, w):
    """Temperature of the worst wheel, worn to `wear`, at wetness w. It is nearly the same on every compound; CAR["heat"] is what
    this track and our driving put in, measured on the way."""
    return 30.0 + CAR.get("heat", 62.0) * (1 + 0.4 * wear) * (1 - 0.25 * w)


def wet_ahead(state, lap, first, n):
    """Mean track wetness in each of the next n laps of `lap` seconds, from the forecast. first: s until the first of them starts."""
    we = state.get("weather") or {}
    w, fc = we.get("wetness", 0.0), we.get("forecast") or []
    dry = {"cloudy": 0.6, "sunny": 1.5}.get(we.get("sky"), 1.0) * 0.0016 * (0.4 + 0.6 * min(1.0, len(state["cars"]) / 33.0))
    ts = [0.0] + [q["in_s"] for q in fc]
    rs = [we.get("rain", 0.0)] + [q["intensity"] if q["rain_p"] > 0.4 else 0.0 for q in fc]
    h = lap / 4.0
    pre = max(1, round(first / h))
    r = np.interp((np.arange(pre + 4 * n) + 0.5) * h, ts, rs).tolist()
    out = []
    for q in r:
        w += (0.004 * q * (1 - w) - dry * (1 - q) * w) * h
        out.append(w)
    return np.array(out[pre:]).reshape(n, 4).mean(1)


def tyre_plan(me, state, laps_left):
    """(best compound for the next stint, is it worth stopping for right now): lap time from grip, plus the share of a
    pit stop that each compound's life costs per lap, with the track wetness rolled forward from the forecast.
    Only for the first look and for dry sessions without a known length: plan_stints() and plan_rain() know better."""
    we = state.get("weather") or {}
    w, rain, fc = we.get("wetness", 0.0), we.get("rain", 0.0), we.get("forecast") or []
    T, ex, cur = LINE["T0"], LINE["gx"], me["tyre"]          # not LINE["T"]: that lap time has the wet and the worn tyres in it already
    worn_ = 1 - 0.16 * min(0.75, me["tyre_wear"])
    lap = T * (worn_ * grip_at(cur, w)) ** -ex               # s, how long a lap takes at present
    dry = {"cloudy": 0.6, "sunny": 1.5}.get(we.get("sky"), 1.0) * 0.0016 * (0.4 + 0.6 * min(1.0, len(state["cars"]) / 33.0))
    left = laps_left if laps_left is not None else 60
    ws, t = [], 0.0
    for k in range(14):                                      # wetness at the end of each coming lap
        for _ in range(4):
            m = int(t / 60.0)
            r = rain if m == 0 or not fc else fc[min(len(fc), m) - 1]["intensity"] if fc[min(len(fc), m) - 1]["rain_p"] > 0.4 else 0.0
            w += (0.004 * r * (1 - w) - dry * (1 - r) * w) * lap / 4.0
            t += lap / 4.0
        ws.append(w)
    base = max(0.04, min(0.25, CAR.get("wearlap", 0.12)))
    cost = {}
    for c in WET_GRIP:
        n = max(1.0, PIT_WEAR / (base * wear_x(c, ws[1], temp_at(0.4, ws[1]))) - 0.4)
        if n >= left:
            n = max(1.0, left)
        q = [T * (0.94 * float(heat_grip(c, temp_at(0.4, x))) * grip_at(c, x)) ** -ex for x in ws[:max(1, min(14, int(n + 0.5)))]]
        cost[c] = sum(q) / len(q) + PIT_LOSS / n
    best = min(cost, key=cost.get)
    now = T * (worn_ * float(heat_grip(cur, temp_at(me["tyre_wear"], ws[0]))) * grip_at(cur, ws[0])) ** -ex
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


def q_times(Q):
    """What a run takes: the flying lap, from its end to leaving the pit box, from there to the start of the next one."""
    H = Q["best"] or 0.97 * LINE["T"]
    return H, Q.get("I") or 1.55 * H, Q.get("R") or (0.42 + 1.1 / math.sqrt(OUT_LAP)) * H


def quali_step(me, ses, right):
    """Qualifying runs: a gentle out lap, one flat-out lap on everything we have, back in for new tyres. A flying lap that
    is Q_QUIT s behind our best one at the same place is lost: in at the end of it, a lap sooner than otherwise."""
    now, left = ses.get("t", 0.0), ses.get("time_left")
    Q = CAR.get("q")
    if Q is None:
        Q = CAR["q"] = {"best": None, "ref": None, "sp": {}, "t0": None, "end": None, "rel": None, "quit": 0, "laps": []}
    if me.get("in_pit"):
        q_heat(Q)
        CAR["run"], CAR["runlap"] = "out", None
        return
    if CAR.get("runlap") is None:
        CAR["runlap"] = me["laps"]
        CAR.setdefault("run", "out")
    elif me["laps"] != CAR["runlap"]:
        CAR["runlap"] = me["laps"]
        was = CAR["run"]
        q_heat(Q)
        if was == "hot" and Q["t0"] is not None:
            lap = now - Q["t0"]
            Q["laps"].append(round(lap, 2))
            if Q["best"] is None or lap < Q["best"]:
                Q["best"], Q["ref"] = lap, Q["sp"]
            Q["end"] = now
        CAR["run"] = ("hot" if right else "out") if was == "out" else "in"       # no flying lap on tyres that are about to come off
        if CAR["run"] == "hot":
            if Q["rel"] is not None:
                Q["R"], Q["rel"] = now - Q["rel"], None
                H = Q["best"] or 0.97 * LINE["T"]                # how long the out lap really took against the rule of thumb
                Q["k"] = max(0.7, min(1.4, (Q["R"] - 0.4 * H) / (H * (1.22 / math.sqrt(Q.get("pace", OUT_LAP)) - 0.17))))
            Q["t0"], Q["sp"] = now, {}
            if me.get("ers"):
                lap_energy(me, 0.0, True)
    if CAR["run"] == "hot" and Q["t0"] is not None:
        k = int(me["s"] // 50.0)
        if k not in Q["sp"]:
            Q["sp"][k] = now - Q["t0"]
            ref = Q["ref"]
            if Q_QUIT and ref and k in ref and Q["sp"][k] - ref[k] > Q_QUIT and me.get("distance_to_pit_entry", 0.0) > 150.0:
                H, I, R = q_times(Q)
                if left is None or left - H * (1.0 - me["s"] / TRACK["length"]) - 0.55 * H - R > Q_SAFE:      # time for one more run
                    CAR["run"], Q["end"] = "in", None
                    Q["quit"] += 1
    if me.get("wheels") and (CAR["run"] == "hot" or (CAR["run"] == "out" and not right and Q_FIRST)):      # flat out
        Q["hs"], Q["hn"] = Q.get("hs", 0.0) + max(q["temp"] for q in me["wheels"].values()), Q.get("hn", 0) + 1
        if Q.get("hp") is not None:
            Q["hd"] = Q.get("hd", 0.0) + min(100.0, (me["s"] - Q["hp"]) % TRACK["length"])
        Q["hp"] = me["s"]


def q_heat(Q):
    """The hottest tyre's mean temperature over a flat-out lap: what this track does to tyres today. Kept: the hottest lap."""
    if Q.get("hn") and Q.get("hd", 0.0) > 0.6 * TRACK["length"]:
        Q["F"] = max(Q.get("F", 0.0), Q["hs"] / Q["hn"])
    Q["hs"], Q["hn"], Q["hd"], Q["hp"] = 0.0, 0, 0.0, None


def q_release(me, ses):
    """In the pit box in qualifying: go when the road is clear, but first wait as long as the crew lets us (8 s) if that puts
    the last flying lap nearer the flag: the track is fastest then."""
    Q, pit = CAR.get("q"), me.get("pit") or {}
    now, left = ses.get("t", 0.0), ses.get("time_left")
    if Q is None or pit.get("state") != "boxed" or not pit.get("serviced"):
        if Q is not None and Q.get("b0") is not None:        # on our way out
            if Q["end"] is not None:
                Q["I"], Q["end"] = Q["b0"] - Q["end"], None
            Q["rel"], Q["b0"] = now, None
        return "auto"
    if Q.get("b0") is None:                                  # the crew is done: how gently and how late can this run go?
        Q["b0"], Q["wait"], Q["pace"] = now, 0.0, OUT_LAP
        H, I, R = q_times(Q)
        k = Q.get("k", 1.0)
        out = lambda p: k * H * (1.22 / math.sqrt(p) - 0.17) + 0.4 * H      # s from the box to the line at that share of the grip
        if left is not None and Q_PLAN and left - Q_SAFE > out(Q_FAST):
            n = 1 + int((left - Q_SAFE - out(Q_FAST)) // (H + I + out(Q_FAST)))      # runs that still fit
            each = (left - Q_SAFE - (n - 1) * (H + I)) / n                           # s each may take from the box to the line
            x = (each - 0.4 * H) / (k * H) + 0.17
            Q["pace"] = max(Q_SLOW, min(Q_FAST, (1.22 / x) ** 2))
            Q["wait"] = max(0.0, min(Q_HOLD, each - out(Q["pace"])))
        elif left is not None and Q_HOLD:
            first = left - R - Q_SAFE                        # s to the flag when this run's lap starts
            if first > 0.0:
                more = int(first // (H + I + R))             # runs after this one
                Q["wait"] = min(Q_HOLD, (first - more * (H + I + R)) / (more + 1))
        Q["out"] = out(Q["pace"]) - 0.4 * H
    return False if now - Q["b0"] < Q["wait"] else "auto"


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


def plan_stints(wear, r, n, dl=0.0, fix=0.0, fw=0.0, kmax=None):
    """n laps to go after this one, worst wheel at `wear` by then: (stop at the end of this lap?, compound to fit).
    dl: s a lap lost to damage until the next stop, fix: s the repair takes there. 24-hour race: fw, s a lap that one lap's
    fuel on board costs (a stint of k laps starts with k + FUEL_SPARE laps of it), kmax, laps the fuel on board still allows."""
    fresh = {c: stint(c, 0.0, r, n) for c in ("soft", "medium", "hard")}
    B, first, leng = [0.0], ["hard"], [0]
    for m in range(1, n + 1):
        best = (1e9, "hard", m)
        for c, S in fresh.items():
            if m < len(S):
                best = min(best, (S[m] + fw * (0.5 * m * m + FUEL_SPARE * m), c, m))
            for k in range(1, min(m, len(S))):
                best = min(best, (S[k] + fw * (0.5 * k * k + FUEL_SPARE * k) + PIT_LOSS + B[m - k], c, k))
        B.append(best[0])
        first.append(best[1])
        leng.append(best[2])
    S = stint(CAR["on"], wear, r, n)
    cost = [S[k] + dl * k + (PIT_LOSS + fix + B[n - k] if k < n else 0.0) for k in range(len(S) if kmax is None else max(1, min(len(S), kmax + 1)))]
    k = min(range(len(cost)), key=cost.__getitem__)
    CAR["stints"] = (k, first[max(0, n - k)], B[n])
    CAR["next_len"] = leng[n - k] if k < n else 0
    return k == 0 and n > 0, first[max(0, n - k)] if k < n else first[n]


def learn_pace(me, wn, top, temp):
    """What low grip really costs here, from our own lap times: log(lap / T0) = a + gx * max(0, x - x0), x = -log(grip). On twisty
    tracks x0 is 0; on fast ones the bends stay flat out for the first tenth of lost grip. CAR["pace"] = (a, x0)."""
    q = CAR.get("lapsum")
    if q is None or q[0] != me["laps"]:
        if q is not None and q[0] > 0 and CAR["tick"] - q[1] == q[2]:              # a whole lap without a stop, and not the first
            gx, x = LINE["gx"], q[3] / q[5]
            y = math.log(0.05 * q[2] / LINE["T0"]) - 0.7 * gx * q[4] / q[5]
            f = CAR.setdefault("fit", [0.0, 1.0, 0.04 * 0.05, 0.05])               # two weighted means, starting from 0 and 0.04
            a, x0 = CAR.get("pace", (0.0, 0.04))
            if x < 0.06:
                f[0], f[1] = 0.8 * f[0] + y - gx * max(0.0, x - x0), 0.8 * f[1] + 1.0
            else:
                f[2], f[3] = f[2] + x * x * (x - (y - a) / gx), f[3] + x * x
            CAR["pace"] = (max(-0.03, min(0.1, f[0] / f[1])), max(0.0, min(0.12, f[2] / f[3])))
        q = CAR["lapsum"] = [me["laps"], CAR["tick"], 0, 0.0, 0.0, 0]
    q[2] += 1
    if q[2] % 20 == 1:
        q[3] -= math.log(grip_at(me["tyre"], wn) * float(heat_grip(me["tyre"], temp)))
        q[4] += worn(top)
        q[5] += 1


def plan_rain(me, state, wear, r, n, kmax=None):
    """The same with rain about: n laps to go after this one, worst wheel at `wear` by then. Every stop lap and compound is
    compared by the total time to the flag, with the wetness each lap will have. r: worst wheel's wear per medium lap."""
    gx, cur, s = LINE["gx"], me["tyre"], me["s"] / TRACK["length"]
    a, x0 = CAR.get("pace", (0.0, 0.04))
    T = LINE["T0"] * math.exp(a)
    lap = T * (0.94 * grip_at(cur, state["weather"].get("wetness", 0.0))) ** -gx
    ws = wet_ahead(state, lap, (1 - s) * lap, n)

    def worn_np(w):                                          # worn() for arrays
        return -0.8 * np.log(np.where(w < 0.75, 1 - 0.16 * w, np.maximum(0.42, 0.88 - 1.7 * (w - 0.75)))) - 0.2 * np.log(
            np.where(w < 0.9375, 1 - 0.128 * w, 0.85))

    def run(c, w):                                           # [laps driven][lap it starts in] -> time, from wear w
        m = len(w)
        A = -np.log(np.interp(ws * 5.0, np.arange(6), WET_GRIP[c]))
        X = r * np.array([wear_x(c, q, 0.0) for q in ws.tolist()])
        A, X, W = np.r_[A, np.full(n, 30.0)], np.r_[X, np.zeros(n)], np.r_[ws, ws]      # no laps after the flag
        t, out = np.zeros(m), [np.zeros(m)]
        for k in range(min(n, 24)):
            temp = temp_at(w, W[k:k + m])
            d = X[k:k + m] * (1 + 0.35 * w) * (1 + 0.025 * np.maximum(0.0, temp - BEST_TEMP[c] - 10.0))
            t = t + T * np.exp(gx * (np.maximum(0.0, A[k:k + m] - np.log(heat_grip(c, temp)) - x0)
                                     + 0.35 * (worn_np(w + 0.25 * d) + worn_np(w + 0.75 * d))))
            w = np.minimum(1.2, w + d)
            out.append(t)
            if w.min() > 1.15:
                break
        return np.array(out)
    names = list(WET_GRIP)
    S = [run(c, np.zeros(n)) for c in names]
    K = max(len(q) for q in S)
    S = np.array([np.vstack([q, np.full((K - len(q), n), 1e9)]) for q in S])[:, 1:]      # compound, laps - 1, first lap
    B, first, leng = np.zeros(n + K), [cur] * (n + 1), [0] * (n + 1)      # best time from each lap to the flag, on the tyres to fit there
    for i in range(n - 1, -1, -1):
        q = S[:, :, i] + B[i + 1:i + K]
        a = int(q.argmin())
        first[i], leng[i] = names[a // (K - 1)], a % (K - 1) + 1
        B[i] = q.flat[a] + PIT_LOSS
    own = run(cur, np.array([wear]))[:, 0]
    if kmax is not None:                                     # 24-hour race: the laps the fuel on board allows
        own = own[:max(1, kmax + 1)]
    cost = own + B[:len(own)] + DMG_LAP * T * me["damage"] * np.arange(len(own))      # damage is carried until the stop
    k = int(cost.argmin())
    CAR["stints"] = (k, first[k], float(cost[k]))
    CAR["next_len"] = leng[k]
    return k == 0, first[k]


def dry_ahead(weather):
    return weather.get("wetness", 0.0) < 0.03 and weather.get("rain", 0.0) < 0.01 and not any(
        q["rain_p"] > 0.3 and q["intensity"] > 0.05 for q in weather.get("forecast") or [])


def want_pit(me, state, weather, laps_left):
    """Box at the end of this lap? Yes if another lap after it would take the tyres over the edge."""
    wear, s, wn = me["tyre_wear"], me["s"] / TRACK["length"], weather.get("wetness", 0.0)
    top, temp = max((q["wear"], q["temp"]) for q in me["wheels"].values()) if me.get("wheels") else (1.2 * wear, temp_at(wear, wn))
    mem, race = state.get("mem"), (state.get("session") or {}).get("race_id")
    if MEMO and isinstance(mem, dict) and "tyre" not in CAR:                     # a new process: what the last one knew of this race
        old = mem.get("wear")
        if isinstance(old, dict) and old.get("race") == race:
            for q in ("wearlap", "wearmax", "wearwet", "heat"):
                if isinstance(old.get(q), float) and 0.005 < old[q] < 300.0:
                    CAR.setdefault(q, old[q])
    t = CAR.get("tyre")                                     # [wear at the last look, laps driven on this set, place, the same laps in medium laps,
    if t is None or wear < t[0] - 0.02:                     #  mean and worst wear the set had when we first saw it]
        t = CAR["tyre"] = [wear, 0.0, s, 0.0, wear if MEMO and wear > 0.03 else 0.0, top if MEMO and wear > 0.03 else 0.0]
    ds = (s - t[2] + 0.5) % 1.0 - 0.5
    t[1] += ds
    t[3] += ds * wear_x(me["tyre"], wn, temp)
    t[0], t[2] = wear, s
    if t[1] > 0.6:                                          # warmed up
        CAR["wearlap"] = (wear - t[4]) / t[3]
        if MEMO and isinstance(mem, dict) and CAR["tick"] % 100 == 0:
            mem["wear"] = dict({q: float(CAR[q]) for q in ("wearlap", "wearmax", "wearwet", "heat") if q in CAR}, race=race)
        CAR["heat"] = CAR.get("heat", 62.0) + 0.002 * ((temp - 30.0) / ((1 + 0.4 * top) * (1 - 0.25 * wn)) - CAR.get("heat", 62.0))
    learn_pace(me, wn, top, temp)
    rate = 1.04 * CAR.get("wearlap", 0.12) * wear_x(me["tyre"], wn, temp_at(top, wn))
    fl, kmax = CAR.get("fuel_laps"), None                    # 24-hour race: laps of fuel on board
    CAR["thirsty"] = False
    if fl is not None:
        kmax = max(0, int(fl - (1.0 - s) - FUEL_MIN))        # whole laps it allows after this one
        if kmax == 0 and (laps_left is None or laps_left - s + 0.2 > fl):
            CAR["thirsty"] = True                            # not enough to come round again
            if "dp_key" not in CAR:
                CAR["tyres"] = (CAR["tyres"][0], False)
            return True
    if me["damage"] > 0.45:
        return laps_left is None or laps_left > 1
    if STINTS and laps_left is not None and me["tyre"] in ("soft", "medium", "hard") and me.get("wheels") and dry_ahead(weather):
        key = (me["laps"], int(4 * s), me["tyre"], int(40 * me["damage"]))
        if CAR.get("dp_key") != key:
            CAR["dp_key"], CAR["on"] = key, me["tyre"]
            if t[1] > 0.6:
                CAR["wearmax"] = (top - t[5]) / t[1] / (1 + 0.175 * (top + t[5])) / WEAR_X[me["tyre"]]
            r = CAR.get("wearmax", 0.1)
            CAR["dp"] = plan_stints(top + r * WEAR_X[me["tyre"]] * (1 + 0.35 * top) * (1 - s), r, max(0, laps_left - 1),
                                    DMG_LAP * LINE["T"] * me["damage"], 6.0 * me["damage"], CAR.get("fw", 0.0), kmax)
        CAR["tyres"] = (CAR["dp"][1], False)
        return CAR["dp"][0]
    if STINTS and me.get("wheels") and (laps_left is not None or not dry_ahead(weather)):      # the same with rain about
        key, n = (me["laps"], int(4 * s), "rain", int(40 * me["damage"])), (31 if laps_left is None else laps_left) - 1
        if CAR.get("dp_key") != key:
            if t[1] > 0.6:
                CAR["wearwet"] = (top - t[5]) / t[3] / (1 + 0.175 * (top + t[5]))
            r = CAR.get("wearwet", 0.115)
            CAR["dp_key"], CAR["dp"] = key, (False, me["tyre"])
            if n > 0:
                CAR["dp"] = plan_rain(me, state, top + r * wear_x(me["tyre"], wn, temp_at(top, wn)) * (1 + 0.35 * top) * (1 - s), r, n, kmax)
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
                new, 0.0, rate * wear_x(new, 0.0, temp_at(0.4, 0.0)) / wear_x(me["tyre"], 0.0, temp_at(top, 0.0)), n):
            return False                                    # a stop this late costs more than finishing on worn tyres
    return wear + rate * (2.0 - s) > PIT_WEAR + (0.06 if me["tyre"] in ("inter", "wet") else 0.0)


def box_turn(me, state, pit, urgent):
    """Both cars of a team stop in the same box, and the second to arrive stands in the lane until the first has gone. The
    two tell each other through state["team"] when they will reach the lane and how long they will stand; the one behind
    then stays out another lap, unless it cannot wait (rain, heavy damage, tyres about gone, the last laps)."""
    team, ses = state.get("team"), state.get("session") or {}
    if not BOX_SHARE or not isinstance(team, dict):
        return pit
    box = team.get("box")
    if not isinstance(box, dict):
        box = team["box"] = {}
    now, race, mine = ses.get("t", 0.0), ses.get("race_id"), str(me["id"])
    old = box.get(mine)
    old = old if isinstance(old, list) and len(old) == 5 and old[0] == race else None
    stay = 2.7 + (6.0 * me["damage"] if me["damage"] > REPAIR_MIN else 0.0) + (me.get("penalty_s") or 0.0)
    if me["status"] != "track":                              # in the lane: the box is ours until we are out of it
        box[mine] = [race, now, me["status"] in ("pit_in", "boxed"), old[3] if old else now, old[4] if old else stay]
        return pit
    at = now + me.get("distance_to_pit_entry", 0.0) * LINE["T"] / TRACK["length"]
    if pit and not urgent:
        for k, q in box.items():
            if (k != mine and isinstance(q, list) and len(q) == 5 and q[0] == race and 0.0 <= now - q[1] < 1.0 and q[2]
                    and (q[3], k) < (at, mine) and at < q[3] + q[4] + BOX_GAP):
                pit = False
    box[mine] = [race, now, bool(pit), at, stay]
    return pit


def box_early(me, state, ses):
    """Two cars on the same plan reach the team's one box together, stop after stop, and the second stands there for as
    long as the first is served. Each tells the other through state["team"] when it plans to stop; if both mean to stop
    next lap and would arrive within BOX_WIN s, the one with the higher number comes in now: a lap less on the tyres once,
    and from then on they are a lap apart."""
    team = state.get("team")
    if not isinstance(team, dict):
        return False
    plan = team.get("plan")
    if not isinstance(plan, dict):
        plan = team["plan"] = {}
    now, race, mine = ses.get("t", 0.0), ses.get("race_id"), str(me["id"])
    st = CAR.get("stints")
    k = st[0] if st and "dp_key" in CAR else None
    lap = LINE["T"]
    at = now + me.get("distance_to_pit_entry", 0.0) * lap / TRACK["length"]
    plan[mine] = [race, now, None if k is None else at + k * lap, k]
    if k != 1:
        return False
    for o, q in plan.items():
        if (o != mine and isinstance(q, list) and len(q) == 4 and q[0] == race and 0.0 <= now - q[1] < 1.0 and q[3] == 1
                and q[2] is not None and abs(q[2] - at - lap) < BOX_WIN and o.isdigit() and int(o) < me["id"]):
            return True
    return False


def fuel_plan(me, fuel, laps_left, m):
    """24-hour race. Fuel only slows the car where the engine is the limit, by its share of the mass, and a stop takes as long
    as the fuel burnt since the last one takes to pour: so the least that lasts the stint is the fastest. -> kg wanted on
    board after the next stop: the laps planned for that stint and FUEL_SPARE more, and never more than the race still needs."""
    kg, left = fuel.get("kg", 0.0), fuel.get("laps_left", 0.0)
    if kg > 0.5 and left > 0.05:
        CAR["fuel_lap"] = kg / left                          # kg a lap, as the game counts it
    per = CAR.get("fuel_lap", TRACK["length"] * 0.00034)
    CAR["fuelkg"], CAR["fuel_laps"] = kg, left
    CAR["fw"] = FUEL_T * LINE["T"] * per / m
    n = CAR.get("next_len") or FUEL_LAPS
    if laps_left is not None:
        n = min(n, laps_left)
    return round(max(2.0, min(fuel.get("capacity", 110.0), (n + FUEL_SPARE) * per)), 1)


def watch(state):
    """Remember every team's own line and speed round the lap, from watching its cars: both cars of a team run one script,
    and scripts repeat themselves to within half a metre. CAR["ways"]: owner -> (lateral offset, speed) every CELL metres."""
    ways, tab = CAR.setdefault("ways", {}), CAR.setdefault("tab", {})
    if CAR["tick"] % 100 == 0 and ways:                      # how fast each of them takes the corners we have seen it in, against our plan
        ref = np.sqrt(LINE["ua"][(np.arange(int(TRACK["length"] / CELL) + 1) * (CELL / 4.0)).astype(int) % LINE["N"]])
        CAR["skill"] = {}
        for o, w in ways.items():
            q = (w[1] == w[1]) & (ref < 65.0)
            if q.sum() > 12:
                CAR["skill"][o] = float(np.clip(np.median(w[1][q] / ref[q]), 0.8, 1.02))
    n = int(TRACK["length"] / CELL) + 1
    for o in state["cars"]:
        if o["status"] != "track":
            tab.pop(o["name"], None)
            continue
        y, v, i = o["lateral_offset"], o["speed"], min(n - 1, int(o["s"] / CELL))
        t = tab.get(o["name"])
        if t is None:
            tab[o["name"]] = [i, 60, y, y, y, v, v]             # cell, ticks to ignore it for, last offsets, last speeds
            continue
        t[1] = max(t[1] - 1, 80 if o["sliding"] or abs(y) > 8.8 else 40 if v < 8.0 else 0)
        if i != t[0]:
            if t[1] == 0:
                w = ways.get(o["owner"])
                if w is None:
                    w = ways[o["owner"]] = (np.full(n, np.nan), np.full(n, np.nan))
                for q in {i, (t[0] + 1) % n} if (i - t[0]) % n == 2 else (i,):
                    if w[1][q] == w[1][q]:                      # known already: laps held up by others count for less
                        a = 0.5 if v > 0.97 * w[1][q] else 0.15
                        w[0][q] += a * (y - w[0][q])
                        w[1][q] += a * (v - w[1][q])
                    else:
                        w[0][q], w[1][q] = y, v
            t[0] = i
        t[2:] = [t[3], t[4], y, t[6], v]


def free_nodes():
    """For every node of the line, 1 where our plan is on a straight - little sideways load, not braking and no braking within
    40 m - and 0 in the bends and braking zones; in between where the load is in between."""
    UA = LINE["ua"]
    if LINE.get("free_of") is not UA:
        w = np.clip((UA * np.abs(LINE["ka"]) - 4.0) / 6.0, 0.0, 1.0)          # 4 to 10 m/s2 sideways
        br = (UA - np.roll(UA, -1) > 24.0).astype(float)                   # slowing by more than 3 m/s2
        for i in range(11):
            w = np.maximum(w, np.roll(br, -i))
        LINE["free"], LINE["free_of"] = 1.0 - w, UA
    return LINE["free"]


def rivals(state, j, v, y_me, u=0.0):
    """Cars near enough to matter and where they will be over the next STEPS*DT seconds: (list of
    [gap now, speed, lateral now, [gap at t], [lateral at t], car], gaps as an array, laterals as an array)."""
    N, NL, UG, HD, LN, CL = LINE["N"], LINE["na"], LINE["ua"], LINE["hd"], LINE["l"], CENTRE["l"]
    L, tab, ways = TRACK["length"], CAR.get("tab") or {}, CAR.get("ways") or {}
    near = []
    now, out = (state.get("session") or {}).get("t", 0.0), CAR.setdefault("gh", {})
    was, CAR["ght"] = CAR.get("ght", now), now
    for o in state["cars"]:
        if o["in_pit"] or o["status"] != "track":
            out[o["name"]] = None                            # in the lane: note the moment it comes out
            continue
        if o["ghost"]:
            if out.get(o["name"], 0.0) is None:
                out[o["name"]] = was                         # out since we last looked: untouchable from then
            left = max(0.0, GHOST_S - (now - (out.get(o["name"]) or -9.0)))
            room, dv = o["track_gap"] - CAR_LEN, v - o["speed"]
            if not GHOSTS or room < 0.0 or dv <= 0.0 or room < dv * left - 6.0 * left * left - 2.0:
                continue                                     # beside us, pulling away, or we are in it before it turns solid
        g = o["track_gap"] + (o["speed"] - v) * 0.05
        if not -14.0 - BACK_S * max(0.0, o["speed"] - v) < g < 160.0 or (g < -(CAR_LEN + 1.0) and o["speed"] < v + 3.0):   # those behind have to look out for us
            continue
        near.append((g, o))
    if not near:
        return [], None, None
    near.sort(key=lambda q: q[0])
    near = near[:9]
    C = len(near)
    nc = int(L / CELL) + 1
    Y, V = np.full((C, nc), np.nan), np.full((C, nc), np.nan)
    g0, y0, v0, s0, dr, acc, wild, yaw = [np.zeros(C) for _ in range(8)]
    for c, (g, o) in enumerate(near):
        y, vo = o["lateral_offset"], o["speed"]
        w, t = ways.get(o["owner"]), tab.get(o["name"])
        if w is not None:
            Y[c], V[c] = w
        g0[c], y0[c], v0[c], s0[c] = g, y, vo, o["s"] + vo * 0.05
        jo = (j + int(math.floor(g / 4.0))) % N
        if t is not None:
            dr[c] = max(-18.0, min(18.0, (y - t[3]) / 0.05))        # sideways speed
            acc[c] = max(-45.0, min(12.0, (vo - t[5]) * 20.0))
        yaw[c] = o.get("yaw_rate") or 0.0
        r = vo / math.sqrt(LINE["U"][jo])
        o["wide"] = 0.0
        if abs(y) > 8.0 or (r < 0.45 and acc[c] < 3.0) or o.get("sliding"):         # off the road or crawling: it may cut straight across
            wild[c], o["wide"] = 1.0, 0.7
    row = np.arange(C)
    jl = (j + np.floor(g0 / 4.0).astype(int)) % N
    i0 = (s0 / CELL).astype(int) % nc
    v_ = V[row, i0]
    known = ~np.isnan(v_)
    vb = np.where(known, v_, np.sqrt(UG[jl]))
    ratio = v0 / np.maximum(vb, 3.0)

    def at(A, z, m):                                         # value between two places of a table round the lap
        i = np.floor(z).astype(int)
        a = A[row, i % m] if A.ndim > 1 else A[i % m]
        return a + ((A[row, (i + 1) % m] if A.ndim > 1 else A[(i + 1) % m]) - a) * (z - i)

    # how far it is from its usual line and from ours, how fast that changes, and how fast that does
    zl = j + u + g0 / 4.0
    yb, y3 = at(Y, s0 / CELL, nc), at(Y, (s0 + 0.3 * v0) / CELL, nc)
    yn = at(NL, zl, N)
    kc = LINE["kca"][jl]
    aoff = np.clip(v0 * yaw - v0 * v0 * kc / np.maximum(0.4, 1 - kc * y0), -30.0, 30.0)
    off, doff = y0 - yb, np.clip(dr - (y3 - yb) / 0.3, -14.0, 14.0)
    offl, dofl = y0 - yn, np.clip(dr - (at(NL, zl + 0.075 * v0, N) - yn) / 0.3, -14.0, 14.0)
    skill = np.array([(CAR.get("skill") or {}).get(o["owner"], 0.95) for _, o in near])
    x, vq = g0.copy(), v0.copy()
    XS, YS = np.empty((STEPS, C)), np.empty((STEPS, C))
    pm, dg = P["power"] / P["mass"], P["k_drag"] * 0.95
    slow = ratio < 0.6
    front = g0[None, :] > g0[:, None] + 4.0
    if STRAIGHTS:
        FREE = free_nodes()
        rl, fr0 = v0 / np.maximum(np.sqrt(UG[jl]), 3.0), FREE[jl] > 0.5      # its speed against our plan where it is, and is that a straight
    for q in range(STEPS):
        t = (q + 1) * DT
        ic = ((s0 + x - g0) / CELL).astype(int) % nc
        jq = (jl + ((x - g0) / 4.0).astype(int)) % N
        vk = V[row, ic]
        kn = ~np.isnan(vk)
        lim = np.where(kn, np.where(np.isnan(vk), 0, vk) * (1 + (np.minimum(1.3, ratio) - 1) * math.exp(-t / 4.0)),
                       np.maximum(0.8, np.where(ratio < 1.0, np.minimum(ratio, 1.0) + (skill - np.minimum(ratio, 1.0)) * min(1.0, 0.4 * t), skill)) * np.sqrt(UG[jq]))
        if STRAIGHTS:                                        # on a straight: what it does against our plan now, drawing level with it
            pf = np.where(fr0 & ~slow, np.clip(rl + (1.0 - rl) * min(1.0, 0.3 * t), 0.8, 1.05), 1.0)
            lim = lim + (pf * np.sqrt(UG[jq]) - lim) * FREE[jq]
        up = np.minimum(12.0, pm / np.maximum(vq, 20.0)) - dg * vq * vq
        up = np.maximum(1.0, np.where(acc > 2.0, np.minimum(up, acc + 1.0), np.where(slow, np.minimum(up, 4.0), up)))
        vm = np.minimum(vq + up * DT, np.maximum(lim, vq - 40.0 * DT))
        w_ = math.exp(-(t - 0.5 * DT) / 0.3)                  # what it does now goes on for a moment
        vq = np.maximum(0.0, vm + w_ * (vq + acc * DT - vm))
        x = x + (vq * DT / np.maximum(0.4, 1.0 - LINE["kca"][jq] * (y0 if q == 0 else YS[q - 1])) if ARCS else vq * DT)
        ic = ((s0 + x - g0) / CELL).astype(int) % nc
        jq = (jl + ((x - g0) / 4.0).astype(int)) % N
        yk = at(Y, (s0 + x - g0) / CELL, nc)
        a_, b_, c_ = [float(np.interp(t, SWT, q_)) for q_ in (SWA, SWB, SWC)]
        yl = at(NL, zl + (x - g0) / 4.0, N) + a_ * offl + b_ * dofl
        yk = yk + a_ * off + b_ * doff
        yk = np.where(np.isnan(yk), yl, yk) + c_ * aoff
        yk = np.where(wild > 0, y0 + dr * min(t, 1.6) + 0.5 * aoff * min(t, 0.6) ** 2, np.clip(yk, -8.6, 8.6))
        last = y0 if q == 0 else YS[q - 1]
        yk = np.clip(yk, last - 14.0 * DT, last + 14.0 * DT)
        if C > 1:                                            # a car with another one in front of it is held up by it
            f = np.where(front & (np.abs(yk[None, :] - yk[:, None]) < 2.2), x[None, :] - CAR_LEN - 1.0, 1e9)
            m = f.argmin(axis=1)
            f = f[row, m]
            vq = np.where(f < x, np.minimum(vq, vq[m]), vq)
            x = np.minimum(x, np.maximum(f, x - 3.0))
        XS[q], YS[q] = x, yk
    X_, Y_ = XS.T.tolist(), YS.T.tolist()
    return [(g, o["speed"], o["lateral_offset"], X_[c], Y_[c], o) for c, (g, o) in enumerate(near)], XS, YS


def first_corner():
    """(place, +1/-1 inside) of the first bend after the start that can be felt: where the line is slowest in it."""
    U, K = LINE["U"], LINE["k"]
    for i in range(30, LINE["N"] // 2):
        if U[i] < 108.0 ** 2 and abs(K[i]) * U[i] > 8.0 and U[i] <= min(U[i - 5:i + 6]):
            return i * 4.0, 1.0 if K[i] > 0 else -1.0
    return 0.0, 1.0


def smooth(k, w=(1.0, 2.0, 3.0, 2.0, 1.0)):
    """Running average along the last axis."""
    m = len(w) // 2
    p = np.concatenate([np.repeat(k[..., :1], m, -1), k, np.repeat(k[..., -1:], m, -1)], -1)
    n = k.shape[-1]
    return sum(a * p[..., i:i + n] for i, a in enumerate(w)) / sum(w)


def explore(mv, opts, j, v, mu, dn, amax, cars, XS, YS, D, u_=0.0):
    # amax: (power per kg, drag per kg per (m/s)^2)
    """Drive many candidate paths at once for STEPS*DT seconds among the predicted cars. opts: list of
    (Move, metres until it turns back to the line or None, length of that way back, name of the car we let go or None).
    Returns arrays: score, too fast by, metres beyond the usable road, contact cost, steering demand."""
    N, M, K_ = LINE["N"], 40, len(opts)
    step = int(D / 4.0)
    MF = M * step                                            # paths are worked out every 4 m, driven every D
    jj = (j + np.arange(MF)) % N
    jn = (jj + 1) % N
    n, k0, kc, n1 = [a[jj] * (1.0 - u_) + a[jn] * u_ for a in (LINE["na"], LINE["ka"], LINE["kca"], LINE["n1a"])]      # at the car, and every 4 m from there
    X = np.arange(MF) * 4.0
    def quint(q, x0):
        c = np.array([a.c for a in q]).T[:, :, None]
        L = np.array([a.L for a in q])[:, None]
        t = np.minimum((X + np.array(x0)[:, None]) / L, 1.0)
        return (c[0] + t * (c[1] + t * (c[2] + t * (c[3] + t * (c[4] + t * c[5])))),
                (c[1] + t * (2 * c[2] + t * (3 * c[3] + t * (4 * c[4] + t * 5 * c[5])))) / L,
                (2 * c[2] + t * (6 * c[3] + t * (12 * c[4] + t * 20 * c[5]))) / (L * L))
    w, w1, w2 = quint([o[0].w for o in opts], [o[0].xw for o in opts])
    y, y1, y2 = quint([o[0].y for o in opts], [o[0].xy for o in opts])
    if any(o[1] is not None for o in opts):                   # those that turn back to the line later on
        a = np.array([1e6 if o[1] is None else o[1] for o in opts])[:, None]
        L = np.array([o[2] for o in opts])[:, None]
        t = np.clip((X - a) / L, 0.0, 1.0)
        r = 1 - t * t * t * (10 - 15 * t + 6 * t * t)
        r1 = -30 * t * t * (1 - t) ** 2 / L
        r2 = -60 * t * (1 - t) * (1 - 2 * t) / (L * L)
        w, w1, w2 = w * r, w1 * r + w * r1, w2 * r + 2 * w1 * r1 + w * r2
    o_, o2, seen = np.zeros((K_, MF)), np.zeros((K_, MF)), {}
    for q, a in enumerate(opts):
        a = a[0]
        if a.fading():
            z = seen.get(id(a.o))
            if z is None:
                if isinstance(a.o, Arc):
                    z = a.o.many(a.xo + X)
                else:
                    c, t = a.o.c, np.minimum((a.xo + X) / a.o.L, 1.0)
                    z = (c[0] + t * (c[1] + t * (c[2] + t * (c[3] + t * (c[4] + t * c[5])))),
                         (2 * c[2] + t * (6 * c[3] + t * (12 * c[4] + t * 20 * c[5]))) / (a.o.L * a.o.L))
                seen[id(a.o)] = z
            o_[q] = z[0]
            o2[q] = z[1]
        if a.q:
            p, p1, p2 = (d[jj] * (1.0 - u_) + d[jn] * u_ for d in LINE["alt"][a.q][:3])
            c, L = a.wq.c, a.wq.L
            t = np.minimum((a.xq + X) / L, 1.0)
            u, u1, u2 = (c[0] + t * (c[1] + t * (c[2] + t * (c[3] + t * (c[4] + t * c[5])))),
                         (c[1] + t * (2 * c[2] + t * (3 * c[3] + t * (4 * c[4] + t * 5 * c[5])))) / L,
                         (2 * c[2] + t * (6 * c[3] + t * (12 * c[4] + t * 20 * c[5]))) / (L * L))
            if opts[q][1] is not None:                       # and back to the planned line later on
                u, u1, u2 = u * r[q], u1 * r[q] + u * r1[q], u2 * r[q] + 2 * u1 * r1[q] + u * r2[q]
            o_[q] += u * p
            o2[q] += u * p2 + 2 * u1 * p1 + u2 * p
    g = np.maximum(0.4, 1 - kc * n)
    n2 = (k0 - kc / g) * g * g
    dy_ = y - n
    off = o_ + w * dy_
    yy = n + off
    g = np.maximum(0.4, 1 - kc * yy)
    k = kc / g + (n2 + o2 + w * (y2 - n2) + 2 * w1 * (y1 - n1) + w2 * dy_) / (g * g)
    ak = np.abs(smooth(k))
    if step > 1:                                             # back to the coarse grid, with the sharpest bend near each point
        ak = np.maximum(ak[:, ::step], np.maximum(ak[:, 1::step], np.concatenate([ak[:, :1], ak[:, step - 1:-1:step]], 1)))
        jj, n, kc = jj[::step], n[::step], kc[::step]
        yy, off, X = yy[:, ::step], off[:, ::step], X[::step]
    st = np.maximum(0.4, 1 - kc * yy)
    mo = np.abs(off) > 0.05
    out = np.where(mo, np.abs(yy) - np.maximum(ROOM, np.abs(n) + 0.05), -1.0)
    far = max(4, int(2.2 * v / D))
    out = np.array([out[q, :max(far, int((o[0].o.L - o[0].xo) / D) + 1) if o[0].fading() else far].max() for q, o in enumerate(opts)])
    muy = np.where(np.abs(yy) < 7.5, mu, 0.92 * mu)
    den = ak - muy * dn
    cu = np.where(den > 1e-6, muy * P["g"] / np.maximum(den, 1e-6), 14400.0)
    cu = np.minimum(cu, 14400.0)
    g_ = P["g"]
    cl = [None] * M
    cl[M - 1] = c1 = np.minimum(cu[:, M - 1], 1.1 * float(LINE["ua"][jj[M - 1]]))
    d2, sk = 2.0 * D * st, SCRUB * ak * ak
    for i in range(M - 2, -1, -1):                           # brake no harder than the bend leaves grip for
        a_, la = mu * (g_ + dn * c1), c1 * ak[:, i + 1]
        f = 0.95 * np.sqrt(np.maximum(a_ * a_ - la * la, 0.09 * a_ * a_)) + (amax[1] + sk[:, i + 1] * np.sqrt(c1)) * c1
        cl[i] = c1 = np.minimum(cu[:, i], c1 + d2[:, i] * f)
    pwm, sk = LINE["pwm"][jj], sk.ravel()
    lim = np.sqrt(np.array(cl).T)
    over = v - lim[:, 0]
    m = max(2, int(40.0 / D) + 1)
    vb = np.maximum(0.3 * v * v, v * v - 40.0 * X[:m])
    bend = (ak[:, :m] * vb / (mu * (g_ + dn * vb))).max(axis=1)
    lim, yy_, st_, ak_ = lim.ravel(), yy.ravel(), st.ravel(), ak.ravel()
    base = np.arange(K_) * M
    x, vq, risk = np.zeros(K_), np.full(K_, v), np.zeros(K_)
    top = M - 2
    C = len(cars)
    tow = False
    if C:
        g0 = np.array([q[0] for q in cars])[:, None]
        yo = np.array([q[2] for q in cars])[:, None]
        wide = np.array([q[5]["wide"] for q in cars])[:, None]
        ahead = g0 > CAR_LEN - 0.2
        give = np.array([[o[3] == q[5]["name"] for o in opts] for q in cars])
        slot = ahead | give
        real = np.array([o[3] != "*" for o in opts])           # "*": as if the road were empty
        shy = np.array([0.0 if o[0] is mv else MORE for o in opts])      # a new path must keep a little further away than the one we are on
        rear = None
        if OURS is not None and (g0 < OURS - CAR_LEN).any():
            rear = (g0 < OURS - CAR_LEN) & (shy == 0.0) & ~give
            along = np.zeros((C, K_), bool)
        VS = np.diff(XS, axis=0, prepend=g0.T) / DT
        tow = bool(TOW and (g0 > 3.0).any())
        if tow:                                              # which way each car points against the road, and the wake we are in now
            SL = np.diff(YS, axis=0, prepend=yo.T) / np.maximum(1.0, VS * DT)
            wk = np.full(K_, CAR.get("w0", 0.0))
    for q in range(STEPS):
        z = x / D
        i = np.minimum(top, z.astype(int))
        f = np.minimum(1.0, z - i)
        b = base + i
        l0 = lim[b]
        vl = l0 + (lim[b + 1] - l0) * f
        si = st_[b]
        v2 = vq * vq
        drag = amax[1]
        if tow:
            dnw = dn * (1.0 - 0.18 * wk)
            a_ = mu * (g_ + dnw * v2)
            den = ak_[b] - mu * dnw
            vl = np.where(wk > 0.01, np.minimum(vl, np.sqrt(np.where(den > 1e-6, mu * g_ / np.maximum(den, 1e-6), 14400.0))), vl)
            drag = drag * (1.0 - 0.24 * wk)
        else:
            a_ = mu * (g_ + dn * v2)
        la = v2 * ak_[b]
        f = np.minimum(np.minimum(12.8, pwm[i] / np.maximum(vq, 1.0)), 0.97 * np.sqrt(np.maximum(a_ * a_ - la * la, 0.0025 * a_ * a_)))
        vn = np.maximum(np.minimum(vq + (f - drag * v2 - sk[b] * v2 * vq) * DT, vl), vq - 40.0 * DT)
        xn = x + vn * DT / si
        if C:
            z = xn / D
            i = np.minimum(top, z.astype(int))
            b = base + i
            y0 = yy_[b]
            yn = y0 + (yy_[b + 1] - y0) * np.minimum(1.0, z - i)
            dx = XS[q][:, None] - xn
            dy = np.abs(yn - YS[q][:, None])
            if rear is not None:
                along |= rear & (dx > OURS - CAR_LEN) & (dy >= OURS_Y)
            if tow:                                          # a wake runs straight back from the car: in a bend the road curves away from it
                mid = np.clip(((xn + XS[q][:, None]) * (0.5 / D)).astype(int), 0, top)
                sd = np.abs(yn - YS[q][:, None] + SL[q][:, None] * dx + 0.5 * kc[mid] * dx * dx)
                wk = np.where((dx > 3.0) & (dx < 80.0), (1.0 - dx / 80.0) * (1.0 - sd / (2.5 + 0.03 * dx)) * np.minimum(1.0, VS[q][:, None] / 55.0), 0.0).max(axis=0)
                wk = np.maximum(wk, 0.0)
            if q < 9:
                dy = np.where(ahead, np.minimum(dy, np.abs(yn - yo) + 0.4), dy)
            dy = dy - wide - shy
            lap = (dy < SIDE + 0.15) & real
            if rear is not None:
                lap &= ~rear | along
            if lap.any():
                gap = XS[q][:, None] - CAR_LEN - 0.8 - x
                back = slot & lap & (dx > -3.0) & (dx < 40.0)          # it is ahead of us: slot in behind
                gr = mu * (g_ + dn * vq * vq)                  # braking the tyres have left over from cornering
                ab = np.sqrt(np.maximum(gr * gr - (vq * vq * ak_[base + np.minimum(top, z.astype(int))]) ** 2, (MINB * gr) ** 2)) * 0.88 + amax[1] * vq * vq
                sr = si if ARCS else 1.0
                hold = np.where(back, np.where(gap > 0, np.sqrt((np.maximum(0.0, VS[q][:, None]) * sr) ** 2 + HOLDB * ab * np.maximum(gap - VS[q][:, None] * DT, 0.0) * sr), 0.0), 1e3)
                need = np.where(back, np.maximum(0.0, gap / DT * si), 1e3)
                m_ = np.minimum(hold, need).min(axis=0)
                low = np.maximum(vq - ab * DT, 0.0)
                hit = back & (need < low - 0.5)
                late = NEAR if q < NEAR_Q else 1.0 if q < 7 else 7.0 / q
                risk = np.maximum(risk, late * np.where(hit, np.clip((SIDE + 0.5 - dy) / SOFT, 0.0, 1.0), 0.0).max(axis=0))
                vn = np.minimum(vn, np.maximum(m_, low))
                xn = x + vn * DT / si
                side = lap & ~back & (np.abs(dx) < CAR_LEN + 0.6 + 2.0 * shy)
                risk = np.maximum(risk, late * (np.where(side, np.clip((SIDE + 0.15 - dy) / SOFT, 0.0, 1.0), 0.0) ** 2).max(axis=0))
        x, vq = xn, vn
    z = np.minimum(top, (x / D).astype(int))
    ref = np.sqrt(LINE["ua"][jj[z]])
    cost = CRASH * risk
    sc = x + SPEED_W * (vq - ref) - cost
    if C and PASS:
        sc += PASS * (XS[-1][:, None] < x - CAR_LEN).sum(axis=0) - (0.0 if real.all() else 1e-6)
    return sc, over, out, cost, bend


def rollout(mv, j, v, mu, dn, amax, u=0.0):
    """Drive one path for STEPS*DT seconds on an empty road, for the way back after a knock. Returns (metres made, how
    much too fast we are for it already, how far it runs past the usable road, steering demand)."""
    N, NL, K, KC, N1 = LINE["N"], LINE["n"], LINE["k"], LINE["kc"], LINE["n1"]
    m_ = 2 if v < 75.0 else 3                                 # look every 8 m, or 12 m at speed
    D, M = 4.0 * m_, 26
    cu, st, out = [], [], 0.0
    for i in range(M):                                        # where the path is and its corner limit
        jj = (j + m_ * i) % N
        nn = between(NL, jj, u)
        d, _, k = mv.at(i * D, between(K, jj, u), between(KC, jj, u), nn, between(N1, jj, u), jj, u)
        yy = nn + d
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
        k = mv.at(i * 4.0, between(K, jj, u), between(KC, jj, u), between(NL, jj, u), between(N1, jj, u), jj, u)[2]
        v2 = max(0.3 * v * v, v * v - 160.0 * i)
        bend = max(bend, abs(k) * v2 / (mu * (P["g"] + dn * v2)))
    x, vq = 0.0, v
    for q in range(STEPS):
        i = min(M - 2, int(x / D))
        f = min(1.0, x / D - i)
        lim = math.sqrt(cu[i] + (cu[i + 1] - cu[i]) * f)
        vn = min(vq + amax * DT * (1.0 if vq < 70 else 70.0 / vq * 0.5), lim)
        vn = max(vn, vq - 40.0 * DT)
        x, vq = x + vn * DT / st[i], vn
    return x + SPEED_W * vq, over, out, bend


def way_cost(sc, ov, wide, bend):
    """What a way back to the line costs, in metres, from what rollout() says about it. Past about 8.4 m all four wheels
    can be off the road: +5 s."""
    return QW * max(0.0, wide) + (QT if wide > 0.6 else 0.0) + QO * max(0.0, ov) + QB * max(0.0, bend - QC) - sc


def copy_move(mv):
    m = Move(mv.w, mv.y)
    m.past, m.q, m.wq, m.xq = mv.past, mv.q, mv.wq, mv.xq
    m.xw, m.xy, m.o, m.xo = mv.xw, mv.xy, mv.o, mv.xo
    return m


def round_cars(j, v, y_me, amax, cars, XS, YS):
    """Where to keep clear of the others on a way past them: for each car we would draw level with, on either side of it."""
    x, vq, xs = 0.0, v, []
    N, U = LINE["N"], LINE["U"]
    for q in range(STEPS):                                   # how far we would get on the line
        pw = LINE["pwm"][(j + int(x / 4.0)) % N]
        vq = min(vq + (min(12.8, pw / max(vq, 1.0)) - amax[1] * vq * vq) * DT, max(vq - 30.0 * DT, math.sqrt(U[(j + int((x + vq * DT) / 4.0)) % N])))
        x += vq * DT
        xs.append(x)
    xs = np.array(xs)
    out = []
    for c, q in enumerate(cars):
        if q[0] < -1.0 and q[1] < v:
            continue
        near = np.nonzero(np.abs(XS[:, c] - xs) < CAR_LEN + 1.0)[0]
        level = abs(q[0]) < CAR_LEN - 0.2
        if not len(near) or len(out) > 9:
            continue
        a, z = int(near[0]), int(near[-1])
        y = YS[a:z + 1, c]
        wide = SIDE + WAY_M + q[5]["wide"]
        x0, x1 = (0.0 if level else xs[a] - 4.0), xs[z] + 6.0
        for side in ((1.0 if y_me > q[2] else -1.0),) if level else (1.0, -1.0):
            if side > 0:
                l, u = float(y.max()) + wide, 99.0
                if l > ARC_R + 0.3:
                    continue
            else:
                l, u = -99.0, float(y.min()) - wide
                if u < -ARC_R - 0.3:
                    continue
            if len(near) > 5:                                # long alongside: follow its path instead of keeping clear of all of it
                p = np.linspace(a, z, 4).astype(int)
                bounds = []
                for e, f in zip(p[:-1], p[1:]):
                    yy = YS[e:f + 1, c]
                    s0, s1 = (x0 if e == a else xs[e]), (x1 if f == z else xs[f])
                    bounds.append((int(s0 / WAY_H), int(s1 / WAY_H) + 1) + ((float(yy.max()) + wide, 99.0) if side > 0 else (-99.0, float(yy.min()) - wide)))
            else:
                bounds = [(int(x0 / WAY_H), int(x1 / WAY_H) + 1, l, u)]
            for f in (0.8, 1.8):
                out.append((min(WAY_H * WAY_N, max(60.0, x1 + f * max(v, 25.0))), bounds))
    return out


def tow_hold(cars, j, v, y_me, me):
    """"hold" while the wake of the car ahead is worth more than a free lane: it is close ahead on our path, no braking
    point is near, and we are not yet coming up to it fast enough to need the room for getting out from behind it.
    "seek" when all that holds but we are beside its path and it is on the planned line: go back to the line. Else a
    word for why not."""
    N, U, NL = LINE["N"], LINE["U"], LINE["n"]
    pace, top = CAR.setdefault("corner", {}), LINE.get("utop")
    if top is None:
        top = LINE["utop"] = 0.75 * max(U)
    for q in cars:                                           # how fast the cars ahead take the corners, against our plan there
        if CAR_LEN < q[0] < 100.0 and q[1] > 20.0:
            u_ = U[(j + int(q[0] / 4.0 + 0.5)) % N]
            if u_ < top:
                r, o = min(1.2, q[1] * q[1] / u_), pace.setdefault(q[5]["name"], [0.0, 0])
                o[0], o[1] = o[0] + max(0.03, 1.0 / (o[1] + 1.0)) * (r - o[0]), o[1] + 1
    if v < TOW_V or me["laps"] == 0 and me["s"] < 300.0:
        return "slow"
    a = min((q for q in cars if 1.0 < q[0] - CAR_LEN < TOW_GAP), key=lambda q: q[0], default=None)
    if a is None:
        return "nocar"
    o = pace.get(a[5]["name"])
    if o is None or o[1] < TOW_SEEN or o[0] < TOW_PACE:      # not seen in a corner yet: no reason to wait behind it
        return "slowcar"
    for i in range(int(max(TOW_ROAD, TOW_T * v) / 4.0)):     # the line brakes: 3 % of v^2 in 12 m is 11 m/s2 at 300 km/h
        if U[(j + i + 3) % N] < 0.97 * U[(j + i) % N]:
            return "brake"
    room = a[0] - CAR_LEN - max(TOW_MIN, TOW_PULL * (v - a[1]))
    if room <= 0.0:
        return "pull"
    its = a[2] - NL[(j + int(a[0] / 4.0 + 0.5)) % N]         # how far it is from the planned line, and we from its path
    off = y_me - NL[j] - its
    if abs(off) < TOW_Y:
        return "hold"
    if TOW_SEEK and room > TOW_ROOM and abs(off) < TOW_REACH and abs(its) < 1.0:
        return "seek"
    return "lane"


def plan_moves(state, me, pit, j, v, e, y_me, mu, dn, amax, u=0.0):
    """Decide where to be sideways: right of +2.8 m for the pit entry, otherwise the best of the planned line and a
    few lanes given where the other cars are going. Returns the speed cap set by a car we have to follow, and how deep
    in somebody's wake we are about to be (0-1, costs up to 18% downforce)."""
    mv, N, NL = CAR["mv"], LINE["N"], LINE["n"]
    CAR["side"] = False
    n_, n1_ = between(NL, j, u), between(LINE["n1"], j, u)
    here_ = between(LINE["k"], j, u), between(LINE["kc"], j, u), n_, n1_, j, u
    to_entry = me.get("distance_to_pit_entry", 1e9)
    entry = pit and to_entry < 60.0 + 1.5 * v                # the pit lane only takes cars right of +4 m
    if entry and not CAR.get("pitmove"):
        CAR["pitmove"] = True
        if mv.q:                                             # as a lane from where we are
            d0, d1, _ = mv.at(0.0, *here_)
            mv = CAR["mv"] = Move(Quint(1.0, 0.0, 0.0, 1.0, 1.0), Quint(n_ + d0, n1_ + d1, 0.0, n_ + d0, 20.0))
        there = mv.y.d1 if mv.w.d1 != 0.0 else NL[(j + int(to_entry / 4.0) + 1) % N]      # where this path is at the entry:
        if there > 2.8:                                      # in a lane beside somebody the line itself is no help
            mv.lane(2.5, max(40.0, to_entry - 5.0))
    elif not entry and CAR.pop("pitmove", None):
        mv.line(100.0)
    cars, XS, YS = rivals(state, j, v, y_me, u)
    CAR["side"] = any((abs(q[0]) < 9.0 if OURS is None else OURS - CAR_LEN < q[0] < 9.0) and abs(q[2] - y_me) < 5.0 for q in cars)
    CAR["dwell"] = dwell = CAR.get("dwell", 0) - 1
    if not cars and mv.w.d1 == 0.0 and not mv.beside():
        return 1e9, 0.0
    if v < 3.0 and me["laps"] == 0:                          # lights out: go straight until we see how the others get away
        CAR["seen"] = {q[5]["name"]: q[1] for q in cars}
        return 1e9, 0.0
    v_ = max(v, min(v + 12.0, math.sqrt(LINE["U"][(j + 10) % N])))              # speed in the middle of a move, still accelerating
    path = mv
    if not entry and (CAR["tick"] % EVERY == 0 or CAR.get("fresh")):
        CAR["fresh"] = False
        give = CAR.get("give")
        beside = [q[5]["name"] for q in cars if 0.5 < q[0] < CAR_LEN - 0.2]  # overlapping, but its nose is ahead
        if give not in [q[5]["name"] for q in cars if -1.0 < q[0] < 25.0]:
            give = CAR["give"] = None
        on_line = mv.w.d1 == 0.0 and not mv.beside()
        D = 4.0 if v < 28.0 else 8.0 if v < 72.0 else 12.0
        back = max(36.0, 1.7 * v_)
        near = min(30.0, 14.0 + 2.0 * v) if me["laps"] > 0 or me["s"] > 200.0 and me["s"] < TRACK["length"] - 400.0 else 30.0     # tight moves only to get round a standing car
        gives = [None] + beside if beside else [None]
        d0, d1, _ = mv.at(0.0, *here_)
        lane_from = mv
        flat = Quint(0.0, 0.0, 0.0, 0.0, 1.0)
        if mv.fading() or mv.q and mv.active():      # lanes start from where we are, not from the line
            lane_from = Move(Quint(1.0, 0.0, 0.0, 1.0, 1.0), Quint(n_ + d0, n1_ + d1, 0.0, n_ + d0, 20.0))
        opts, tag = [(mv, None, 1.0, give)], [("stay", 0.0)]
        for gv in gives:
            if gv != give:
                opts.append((mv, None, 1.0, gv))
                tag.append(("stay", 0.0))
            if not on_line:
                far = abs(NL[(j + int(v / 4.0)) % N] - y_me)
                ln = max(near, v_ * math.sqrt(5.8 * max(0.6, far) / LANE_ACC))
                for f in (1.0, 1.6, 2.4):
                    m = copy_move(mv)
                    m.line(ln * f)
                    opts.append((m, None, 1.0, gv))
                    tag.append((None, 0.0))
                left = max(0.0, mv.wq.L - mv.xq if mv.beside() else mv.w.L - mv.xw)
                for f in (0.7, 1.5):
                    opts.append((mv, left + f * v, back, gv))
                    tag.append(("stay", 0.0))
            for y in LANES:
                if not on_line and abs(y - mv.y.d1) < 0.8:
                    continue
                far = abs(y - y_me)
                ln = max(near, v_ * math.sqrt(5.8 * max(0.6, far) / LANE_ACC))
                for f in (1.0, 1.7):
                    m = copy_move(lane_from)
                    m.lane(y, ln * f)
                    for r in (None, 0.2, 1.1):
                        opts.append((m, None if r is None else ln * f + r * v, back, gv))
                        tag.append((y, far))
            for q in range(1, len(LINE["alt"])):
                if q == mv.q and mv.beside():
                    continue
                a, i = LINE["alt"][q], (j + int(0.5 * v / 4.0)) % N
                far = abs(NL[i] + a[3][i] - y_me)
                ln = max(near, v_ * math.sqrt(5.8 * max(0.6, far) / LANE_ACC))
                for f in (1.0, 1.7):
                    if not mv.active():                      # from the planned line: blend over
                        m = Move(flat, flat, None, q, Quint(0.0, 0.0, 0.0, 1.0, ln * f))
                    else:                                    # from anywhere else: let the difference fade out
                        m = Move(flat, flat, Quint(d0 - between(a[3], j, u), d1 - between(a[4], j, u), 0.0, 0.0, ln * f), q, Quint(1.0, 0.0, 0.0, 1.0, 1.0))
                    for r in (None, 0.2, 1.1):
                        opts.append((m, None if r is None else ln * f + r * v, back, gv))
                        tag.append((("side", q), far))
        if mv.active():
            specs = [(L, ()) for L in (60.0, 100.0, 160.0, 230.0) if L > 0.5 * v] if abs(d0) + 20.0 * abs(d1) > 0.15 else []
            back_n = len(specs)
        else:
            specs, back_n = [], 0
        if cars:
            specs += round_cars(j, v, y_me, amax, cars, XS, YS)
        if specs:
            z = Quint(0.0, 0.0, 0.0, 0.0, 1.0)
            for q, a in enumerate(ways(j, d0, d1, specs, u)):
                m = Move(z, z, a)
                m.past = q >= back_n
                for gv in gives if q < back_n else (None,):
                    opts.append((m, None, 1.0, gv))
                    tag.append(("way" if m.past else None, 0.0))
        if cars:                                              # the way back to the line, or along it, on an empty road
            opts += [(o[0], None, 1.0, "*") for o, t in zip(opts, tag) if t[0] is None and o[3] == gives[0]]
            if on_line:
                opts.append((mv, None, 1.0, "*"))
        CAR["w0"] = me.get("wake", 0.0)
        sc, over, out, cost, bend = explore(mv, opts, j, v, mu, dn / (1.0 - 0.18 * CAR["w0"]) if TOW else dn, amax, cars, XS, YS, D, u)
        if cars:
            nt = len(tag)
            free = float(sc[nt:].max())                       # cutting to the inside looks quick within the horizon, but is paid for later
            opts, sc, over, out, cost, bend = opts[:nt], np.minimum(sc[:nt], free), over[:nt], out[:nt], cost[:nt], bend[:nt]
            stays = np.array([t[0] == "stay" for t in tag])
            ends = np.array([(o[0].w.d1 > 0.0 or o[0].beside()) and o[1] is None for o in opts])
            gone = np.array([t[0] is None for t in tag])
            ahead_ = min([q[0] for q in cars if q[0] > CAR_LEN - 0.2], default=99.0)
            far_ = 0.0 if CAR["side"] or me["laps"] == 0 and me["s"] < 0.5 * TRACK["length"] else FAR * min(1.0, max(0.0, (ahead_ - 12.0) / 12.0))
            out_ = ~gone & ~(stays & np.array([on_line or o[1] is not None for o in opts]))
            sc = sc - OFF * far_ * out_ - OFF * ends - 0.15 * np.array([t[1] for t in tag]) + np.where(gone, LINE_BONUS, 0.0)
            if START and me["laps"] == 0:
                if "first" not in CAR:
                    CAR["first"] = first_corner()
                a_, in_ = CAR["first"]
                s_ = me["s"] - (TRACK["length"] if me["s"] > 0.7 * TRACK["length"] else 0.0)
                if s_ < a_:
                    i_ = int(a_ / 4.0)
                    ye = np.array([0.0 if o[1] is not None else o[0].y.d1 if o[0].w.d1 > 0.0 else NL[i_] + LINE["alt"][o[0].q][3][i_] if o[0].beside() else 0.0 for o in opts])
                    sc = sc + START * np.clip(1.0 - np.abs(ye * in_ - START_Y) / 6.0, 0.0, 1.0)
            sc = sc - EDGE_W * np.maximum(0.0, out - EDGE_0) - EDGE_T * (out > 0.55) - EDGE_B * np.maximum(0.0, bend - 1.04)
            lim = np.where(gone | np.array([t[0] == "way" for t in tag]), 1.03, 0.95)
            bad = (over > max(0.0, over[0]) + 0.3) | (bend > np.maximum(lim, bend[0])) | (out > max(0.0, out[0]) + 0.02)
            sc = np.where(bad & ~stays, -1e9, sc)
            if TOW_HOLD:
                tw = tow_hold(cars, j, v, y_me, me)
                if tw == "hold":                              # keep the path we are on
                    sc = np.where(stays, sc, -1e9)
                elif tw == "seek":                            # the best way back to the line that touches nobody
                    ok = gone & (sc > -1e8) & (cost < 3.0)
                    if ok.any():
                        sc = np.where(ok, sc + 50.0, sc)
            here = float(sc[stays].max())
            dw = dwell > 0 and float(cost[0]) <= 3.0
            q = int(np.argmax(np.where(stays, -1e9, sc)))
            better = float(sc[q]) > here + (2.5 * STAY if dw else STAY)
            if better:
                path = CAR["mv"] = opts[q][0]
                CAR["give"] = opts[q][3]
                CAR["dwell"] = DWELL
            else:
                q = int(np.argmax(np.where(stays, sc, -1e9)))
                if float(sc[q]) > float(sc[0]) + 0.5:
                    CAR["give"] = opts[q][3]
        elif not on_line:                                     # nobody about: back to the line, gently
            ok = [q for q in range(1, len(opts)) if tag[q][0] is None and bend[q] < max(1.03, bend[0]) and out[q] < max(0.0, out[0]) + 0.02 and over[q] < max(0.0, over[0]) + 0.3]
            if ok:
                q = max(ok, key=lambda q: sc[q])
                path = CAR["mv"] = opts[q][0]
                CAR["give"] = None
    # whoever is in the way of the chosen path sets a speed cap
    K, KC, N1 = LINE["k"], LINE["kc"], LINE["n1"]

    def path_y(x):
        x = max(0.0, x)
        z = u + x / 4.0
        i = int(z)
        f, i = z - i, (j + i) % N
        n = between(NL, i, f)
        return n + path.at(x, K[i], between(KC, i, f), n, between(N1, i, f), i, f)[0]
    cap, air = 1e9, 0.0
    grip = mu * (P["g"] + dn * v * v)                        # braking left over for the car ahead while cornering
    use = min(CAR.get("lat", 0.0), grip)
    if any(CAR_LEN - 0.2 <= q[0] < 45.0 for q in cars):
        for t in (0.25, 0.5, 0.75, 1.0):                     # and in the bend that is coming
            jj = (j + int(v * t / 4.0)) % N
            use = max(use, min(v * v, LINE["U"][jj]) * abs(path.at(v * t, K[jj], KC[jj], NL[jj], N1[jj], jj)[2]))
    fb = max(4.0, min(FOLLOW_B, 0.6 * math.sqrt(max(0.0, grip * grip - min(use, grip) ** 2))))
    fbl = max(fb, min(CBM, CB * math.sqrt(max(0.0, grip * grip - min(use, grip) ** 2))))
    seen = CAR.get("seen") or {}
    CAR["seen"] = {q[5]["name"]: q[1] for q in cars}
    xp = None                                                # how far our own speed plan takes us, step by step (it is a limit: never further)
    if OWN_PLAN and CAR.get("usp") and any(q[0] > OWN_G for q in cars):
        j0, us0 = CAR["usp"]
        i0 = (j - j0) % N
        if i0 < 6:
            xp, x_, t_, va, ln, i_ = [], 0.0, 0.0, max(v, 1.0), 4.0 * (1.0 - u), i0 + 1
            for q in range(STEPS):
                tq = (q + 1) * DT
                while True:
                    ve = min(math.sqrt(us0[i_]) if i_ < len(us0) else va, math.sqrt(va * va + 20.0 * ln))
                    dt_ = ln / max(1.0, 0.5 * (va + ve))
                    if t_ + dt_ >= tq:
                        break
                    x_, t_, va, ln, i_ = x_ + ln, t_ + dt_, ve, 4.0, i_ + 1
                xp.append(x_ + ln * (tq - t_) / dt_)
    st_me = max(0.4, 1.0 - between(KC, j, u) * y_me) if ARCS else 1.0     # metres driven per metre of centreline where we are
    for g, vo, yo, xs, ys, o in cars:
        if (-2.5 < g < CAR_LEN + 0.5 and abs(y_me) > 5.0 and abs(yo) < abs(y_me) and yo * y_me > 0
                and abs(y_me - yo) < 2.5 and abs(ys[2]) > abs(yo) - 0.1):      # leaning on us at the edge: let it go
            cap = min(cap, vo - 5.0)
            continue
        if o["name"] == CAR.get("give") and g < CAR_LEN + 1.0:                 # let it go: drop back behind it
            cap = min(cap, vo - 2.0 - 1.2 * (CAR_LEN + 1.0 - g))
            continue
        if g < CAR_LEN - 0.2:
            continue
        clear = (xp is not None and g > max(OWN_G, OWN_T * v) and vo * vo >= OWN_V * OWN_V * us0[min(len(us0) - 1, i0 + 1 + int(g / 4.0))]
                 and all(xp[q] < xs[q] - CAR_LEN - GAP - OWN_M - 0.05 * v for q in range(STEPS)))
        closing = max(0.5, v + 2.0 - vo)
        q = min(STEPS - 1, int((g - CAR_LEN) / closing / DT))
        side = min(abs(path_y(g) - yo), abs(path_y(xs[q]) - ys[q]))
        gp = max(CAR_LEN, g - max(0.0, v - vo))
        air = max(air, (1 - gp / 80.0) * (1 - side / (2.5 + 0.03 * gp)))
        if clear:
            continue
        if abs(path_y(g) - yo) < SIDE - 0.25:                # right behind it now
            gap = g - CAR_LEN - GAP
            ve = vo + 3.0 * max(-2.5, min(0.0, vo - seen.get(o["name"], vo)))      # already braking: it will be slower
            cap = min(cap, ve - fb * 0.12 + math.sqrt((fb * 0.12) ** 2 + 2 * fb * gap) if gap > 0 else ve - 1.0)
        shed = None
        if CAP_T and g < 90.0:                               # m we can drop back by each step, braking as the road allows once we have seen why
            shed, vd, sh, xl = [], 0.0, 0.0, g
            for q in range(STEPS):
                tq = (q + 0.5) * DT
                vr = (xs[q] - xl) / DT                       # where we are by then we will not be going faster than it does
                xl = xs[q]
                xm = max(0.0, min(v * tq, xl - CAR_LEN - GAP))
                jj = (j + int(u + xm / 4.0)) % N
                vs = min(v, max(vr, 10.0) * 1.03)
                gq = mu * (P["g"] + dn * vs * vs)
                us_ = min(vs * vs, LINE["U"][jj]) * abs(path.at(xm, K[jj], KC[jj], NL[jj], N1[jj], jj)[2])
                aq = max(fb, min(CBM, CB * math.sqrt(max(0.0, gq * gq - min(us_, gq) ** 2))))
                on = min(1.0, max(0.0, ((q + 1) * DT - REACT) / DT))
                sh += (vd + 0.5 * aq * DT * on) * DT
                vd += aq * DT * on
                shed.append(sh)
        for q in range(STEPS if shed else min(STEPS, int(v / fbl / DT) + 1)):   # be able to stay behind it wherever it is going to be in our way
            xq = xs[q] - CAR_LEN - GAP
            if v * (q + 1) * DT < xq - 2.0:
                continue
            side = abs(path_y(xq) - ys[q])
            if q < 9:
                side = min(side, abs(path_y(xq) - yo) + 0.4)
            if side < SIDE - 0.25:
                t = (q + 1) * DT
                cap = min(cap, max(0.0, xq * st_me / t + max(0.5 * fb * t, shed[q] / t if shed else 0.5 * fbl * max(0.0, t - REACT) ** 2 / t)))
                if xq < 0:
                    break
    if WAKE_GEO:
        air = wake_ahead(j, u, v, path_y, cars, amax)
    return cap, air


def wake_ahead(j, u, v, path_y, cars, amax):
    """How deep in the wake of a car ahead (0-1) each of the next HORIZON nodes of our path will be when we get there.
    A wake runs straight back from the car for 80 m and is 2.5 m (at the car) to 4.9 m wide on each side, so in a bend
    the car behind is beside it rather than in it."""
    H, N = HORIZON, LINE["N"]
    out = [0.0] * H
    lead = [q for q in cars if 2.0 < q[0] < 130.0][:3]
    if not lead:
        return out
    CX, CY, HD, NL = CENTRE["px"], CENTRE["py"], CENTRE["hd"], LINE["n"]
    T = STEPS * DT
    j0, U0 = CAR.get("usp") or (j, None)
    ts, ds, t, vv = [], [], 0.0, max(5.0, v)                 # when we reach each node on an empty road
    for i in range(H):
        d = max(0.0, (i + 0.5 - u) * 4.0)
        if i == 0:
            t = d / vv
        else:
            k = (j + i - j0) % N
            lim = U0[k] if U0 is not None and k < len(U0) else 14400.0
            vn = math.sqrt(max(25.0, min(lim, vv * vv + 8.0 * (min(12.0, amax[0] / max(vv, 20.0)) - amax[1] * vv * vv))))
            t += (d - ds[-1]) * 2.0 / (vv + vn)
            vv = vn
        ts.append(t)
        ds.append(d)
    ym = [None] * H
    for g, vo, yo, xs, ys, o in lead:
        if o.get("ghost"):
            continue
        X, Y = [g] + xs, [yo] + ys
        ve = max(0.0, (X[-1] - X[-3]) / (2.0 * DT))
        je = (j + int(u + X[-1] / 4.0)) % N

        def xat(t):
            f = t / DT
            if f >= STEPS:
                return X[-1] + ve * (t - T)
            q = int(f)
            return X[q] + (X[q + 1] - X[q]) * (f - q)

        def yat(t):
            f = t / DT
            if f >= STEPS:                                   # further on it keeps its place against the line
                return max(-8.6, min(8.6, Y[-1] + NL[(j + int(u + xat(t) / 4.0)) % N] - NL[je]))
            q = int(f)
            return Y[q] + (Y[q + 1] - Y[q]) * (f - q)
        late = 0.0
        for i in range(H):
            t, d = ts[i] + late, ds[i]
            xl = xat(t)
            if xl - d > 84.0:
                continue
            if ym[i] is None:
                ym[i] = path_y(d)
            if xl - d < CAR_LEN + GAP:                       # we would be up with it there: behind it if it is in the way, else beside it
                tb = t
                for _ in range(60):
                    if xat(tb + DT) >= d + CAR_LEN + GAP:
                        break
                    tb += DT
                a, b = xat(tb), xat(tb + DT)
                tb += DT * min(1.0, max(0.0, (d + CAR_LEN + GAP - a) / max(0.01, b - a)))
                if abs(ym[i] - yat(tb)) < SIDE:
                    late += tb - t
                    t, xl = tb, d + CAR_LEN + GAP
                elif xl - d < 2.0:
                    continue
            yl = yat(t)
            x2 = xat(t + DT)
            vl = (x2 - xl) / DT
            if vl < 15.0:
                continue
            z = u + xl / 4.0
            il = int(math.floor(z))
            fl, jl = z - il, (j + il) % N
            jn = (jl + 1) % N
            hc = HD[jl] + wrap(HD[jn] - HD[jl]) * (fl - 0.5)
            hl = hc + max(-0.3, min(0.3, (yat(t + DT) - yl) / max(1.0, x2 - xl)))
            px = CX[jl] + (CX[jn] - CX[jl]) * fl - yl * math.sin(hc)
            py = CY[jl] + (CY[jn] - CY[jl]) * fl + yl * math.cos(hc)
            z = u + d / 4.0
            im = int(math.floor(z))
            fm, jm = z - im, (j + im) % N
            jn = (jm + 1) % N
            hm = HD[jm]
            dx = CX[jm] + (CX[jn] - CX[jm]) * fm - ym[i] * math.sin(hm) - px
            dy = CY[jm] + (CY[jn] - CY[jm]) * fm + ym[i] * math.cos(hm) - py
            fx, fy = math.cos(hl), math.sin(hl)
            gp = -(dx * fx + dy * fy)
            if not 2.5 < gp < 80.0 or math.cos(hm - hl) < 0.8:
                continue
            side = max(0.0, abs(dx * fy - dy * fx) - WAKE_M)
            w = (1.0 - gp / 80.0) * (1.0 - side / (2.5 + 0.03 * gp)) * min(1.0, vl / 55.0)
            if w > out[i]:
                out[i] = w
    return out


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


def rescue(state):
    """drive() failed. The game brakes a car whose bot raises, with no steering, and does so tick after tick if the fault
    stays: one bad value could park the car for the rest of a race. Instead the path and traffic memory starts afresh (after
    three failures in a row all of this car's memory, as in a new process). The first tick repeats the last controls; from
    the second on the car follows the racing line, pulled in from the edges, at three quarters of its speed. The lane is driven for us (no manual_pit); stops for worn tyres and fuel are called."""
    me = state["me"]
    n = CAR.get("fail", 0) + 1
    if n >= 3:
        CAR.clear()
    else:
        for k in ("mv", "j", "dp_key", "at", "ways"):
            CAR.pop(k, None)
    CAR["fail"] = n
    if me.get("in_pit") or me.get("status") != "track":
        return {"throttle": 1.0, "brake": 0.0, "steer": 0.0}
    if n == 1 and isinstance(CAR.get("last"), dict):             # one missed tick: what the car was doing is the best guess
        return CAR["last"]
    x, y, h, v = me["x"], me["y"], me["heading"], max(1.0, me["speed"])
    N, U, NL = LINE["N"], LINE["U"], LINE["n"]
    CX, CY, HD = CENTRE["px"], CENTRE["py"], CENTRE["hd"]
    j = locate(x, y, None, LINE)[0]
    look = max(8.0, 0.6 * v)
    i = (j + int(look / 4.0) + 1) % N
    off = 0.6 * NL[i]                                            # the racing line pulled in from the edges: pursuit cuts corners
    ang = wrap(math.atan2(CY[i] + off * math.cos(HD[i]) - y, CX[i] - off * math.sin(HD[i]) - x) - h)
    steer = math.atan(2.0 * math.sin(ang) / look * P["wheelbase"]) / P["max_steer"]
    wet = (state.get("weather") or {}).get("wetness", 0.0)
    g = max(0.35, min(1.0, me.get("tyre_grip_factor", 1.0)))     # worn, cold or wet tyres: slower still
    vt = 1e9
    for q in range(170):                                         # three quarters of the line's speed, braking gently for what comes
        vt = min(vt, math.sqrt(g * (0.55 * U[(j + q) % N] + 36.0 * q)))
    thr = max(0.0, min(0.8, (vt - v) / 4.0))
    brk = max(0.0, min(0.45, (v - vt - 0.5) / 8.0))            # never hard: braking and turning share the tyres' grip
    fuel = me.get("fuel") if isinstance(me.get("fuel"), dict) else {}
    slick = me.get("tyre") in ("soft", "medium", "hard")
    out = {"throttle": 0.0 if brk > 0.0 else thr, "brake": brk, "steer": max(-1.0, min(1.0, steer)), "drs": 0, "ers": 0.0,
           "pit": bool(me.get("tyre_wear", 0.0) > 0.6 or me.get("damage", 0.0) > 0.4 or fuel.get("laps_left", 9.0) < 2.0
                       or (wet > 0.35 if slick else wet < 0.08)),
           "tyre": "wet" if wet > 0.62 else "inter" if wet > 0.2 else "hard" if fuel else "medium"}
    if isinstance(CAR.get("fuel_to"), float):
        out["fuel_load"] = CAR["fuel_to"]
    return out


def drive(state):
    """pilot() does the driving; this is the net under it."""
    if not RESCUE:
        return pilot(state)
    try:
        out = pilot(state)
        CAR["fail"], CAR["last"] = 0, out
        return out
    except Exception as err:
        FAILS[0] += 1
        FAILS[1] = "%s: %s" % (type(err).__name__, str(err)[:200])
        try:
            return rescue(state)
        except Exception:
            return {"throttle": 0.0, "brake": 0.2, "steer": 0.0}


def pilot(state):
    refine(state)
    me = state["me"]
    ses = state.get("session") or {}
    weather = state.get("weather") or {}
    quali = ses.get("type") == "quali"
    laps_left = ses["laps_total"] - me["laps"] if ses.get("laps_total") else None
    fuel = me.get("fuel") if ENDURO and ses.get("endurance") and ses.get("type") == "race" else None
    fuel = fuel if isinstance(fuel, dict) and fuel.get("laps_left") is not None and fuel.get("kg") is not None else None
    if ENDURO and laps_left is not None:
        tl = ses.get("time_left")
        if ses.get("endurance") and tl is not None:          # the clock ends it: the laps we can still do, not the leader's
            laps_left = max(1, min(laps_left, int(tl / (0.96 * LINE["T0"])) + 2))
        laps_left = min(laps_left, LONG)
    CAR["fuelkg"], CAR["fuel_laps"], CAR["fw"] = 0.0, None, 0.0
    fuel_to = CAR["fuel_to"] = fuel_plan(me, fuel, laps_left, effects(me.get("setup") or SETUP)[2]) if fuel else None
    wn = weather.get("wetness", 0.0)
    CAR["tick"] = CAR.get("tick", -1) + 1
    if FAULT:
        FAILS.append(None)                                       # ticks since the bot loaded: len(FAILS) - 2
        if len(FAILS) % FAULT == 0 if FAULT > 0 else len(FAILS) > -FAULT:
            raise ValueError("test fault")
    grid = GRID_FIX and ses.get("type") == "grid"                # held on the grid until the lights go out
    at, now = CAR.get("at"), ses.get("t", 0.0)
    CAR["at"] = (me["x"], me["y"], now)
    if GRID_FIX and at is not None and math.hypot(me["x"] - at[0], me["y"] - at[1]) > 8.0 + 1.5 * (me["speed"] + 10.0) * max(
            0.05, min(1.0, now - at[2])):                        # put somewhere else (the grid after qualifying, the tow truck):
        CAR["j"] = CAR["mv"] = None                              # where it was says nothing about where it is
    if "tyres" not in CAR or CAR["tick"] % 20 == 0 and (quali or "dp_key" not in CAR):
        CAR["tyres"] = tyre_plan(me, state, laps_left)
    tyre = CAR["tyres"][0]
    if quali:                                                    # one-lap pace is all that counts
        tyre = max(WET_GRIP, key=lambda c: grip_at(c, wn))
    if quali:
        if me["status"] == "track":
            CAR.setdefault("zone", {})[int(me["s"] / 20.0)] = 1.0 if me.get("drs_zone") else 0.0
        right = me["tyre"] == tyre or grip_at(tyre, wn) <= 1.03 * grip_at(me["tyre"], wn)       # the tyres for the lap that counts are on
        quali_step(me, ses, right)
    if me.get("in_pit") or me["status"] != "track":
        CAR["j"] = CAR["mv"] = None
        box_turn(me, state, True, True)
        out = drive_pit_lane(me)
        out.update(drs=0, ers=0.0, pit=False, tyre=tyre, release=q_release(me, ses) if quali else "auto", brake_bias=0.5, manual_pit=True,
                   service={"tyres": 4, "compound": tyre, "repair": me["damage"] > REPAIR_MIN})
        if fuel_to is not None:
            out["fuel_load"] = fuel_to
        return out
    lv = me.get("setup") or SETUP
    kd, cd, m = effects(lv)
    md = m + CAR["fuelkg"]                                       # what the engine has to push
    wx, wy = weather.get("wind", (0.0, 0.0))
    N, K, LN, HD, UG = LINE["N"], LINE["k"], LINE["l"], LINE["hd"], LINE["U"]
    G, MU = P["g"], P["mu"]

    # ---- where the car will be when this command takes effect ----
    x, y, h, vx, vy, mu_now, dn, cdd, pw, ext = predict(me, me.get("tailwind", 0.0), kd, cd, m)
    v = max(1.0, math.hypot(vx, vy))
    j, u, e = locate(x, y, CAR.get("j"), LINE)
    if GRID_FIX and abs(e) > 40.0:                               # nowhere near that part of the line: look along all of it
        j, u, e = locate(x, y, None, LINE)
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
    if mv is None or abs(nc - nj - mv.at(0.0, kj, kcj, nj, n1j, jc, uc)[0]) > DEV:     # fresh from the pits, or knocked off line
        sl = max(-0.35, min(0.35, math.tan(max(-1.0, min(1.0, wrap(course - thc))))))
        hold = 1.0 if me["speed"] < 15.0 and me["laps"] == 0 else 0.0
        best = 1e9
        for run in (40.0,) if v < 25.0 else (0.7 * v, 1.1 * v, 1.7 * v):        # the way back that asks least of the tyres
            for far in {max(-6.0, min(6.0, nc + q * sl * run)) for q in (0.0, 0.2, 0.4, 0.6)}:
                for back in (50.0,) if v < 25.0 else (0.8 * v, 1.3 * v, 2.0 * v):
                    m_ = Move(Quint(1.0, 0.0, 0.0, hold, max(30.0, back)), Quint(nc, sl, 0.0, far, max(30.0, run)))
                    sc, ov, wide, bend = rollout(m_, jc, v, 0.96 * mu_now, dn, 5.0, uc)
                    q = way_cost(sc, ov, wide, bend)
                    if q < best:
                        best, mv = q, m_
        if v >= 15.0:
            keep = CAR.get("mv")
            best = 1e9
            for way in ways(jc, nc - nj, sl - n1j, [(run, ()) for run in (90.0, 150.0, 230.0, 320.0)], uc):
                m_ = Move(Quint(0.0, 0.0, 0.0, 0.0, 1.0), Quint(0.0, 0.0, 0.0, 0.0, 1.0), way)
                sc, ov, wide, bend = rollout(m_, jc, v, 0.96 * mu_now, dn, 5.0, uc)
                q = way_cost(sc, ov, wide, bend)
                if q < best:
                    best, mv = q, m_
            for run in (0.5, 0.8, 1.2, 1.8, 2.6):
                for old in (None, keep) if keep is not None and (keep.w.d1 > 0.0 or keep.beside()) else (None,):
                    if old is None:                          # back to the line, or to the lane we were in
                        m_ = Move(Quint(0.0, 0.0, 0.0, 0.0, 1.0), Quint(0.0, 0.0, 0.0, 0.0, 1.0), Quint(nc - nj, sl - n1j, 0.0, 0.0, run * v))
                    else:
                        m_ = copy_move(old)
                        m_.o = None
                        d0, d1, _ = m_.at(0.0, kj, kcj, nj, n1j, jc, uc)
                        m_.o, m_.xo = Quint(nc - nj - d0, sl - n1j - d1, 0.0, 0.0, run * v), 0.0
                    sc, ov, wide, bend = rollout(m_, jc, v, 0.96 * mu_now, dn, 5.0, uc)
                    q = way_cost(sc, ov, wide, bend)
                    if q < best:
                        best, mv = q, m_
        CAR["mv"] = mv
    pit = want_pit(me, state, weather, laps_left)
    if BOX_EARLY and not quali and ses.get("type") == "race" and (box_early(me, state, ses) or CAR.get("early") == me["laps"]) and not pit:
        pit, CAR["early"] = True, me["laps"]                     # once decided it stands for the lap
    if not quali:
        tyre = CAR["tyres"][0]
        pit = box_turn(me, state, pit, CAR["thirsty"] or CAR["tyres"][1] or me["damage"] > 0.25 or (laps_left is not None and laps_left <= 2)
                       or tyre in ("inter", "wet") or me["tyre"] in ("inter", "wet")
                       or max(q["wear"] for q in me["wheels"].values()) > 0.72 if me.get("wheels") else True)
    if quali:
        pit = CAR["run"] == "in" or me["damage"] > 0.3 or (
            me["tyre"] != tyre and grip_at(tyre, wn) > 1.03 * grip_at(me["tyre"], wn))
    elif me.get("ers") and (me["laps"] == 0 and v > 20.0 or laps_left == 1) and (CAR.get("lap_e") or (-1,))[0] != me["laps"]:
        lap_energy(me, 0.0 if laps_left == 1 else 0.2, laps_left == 1)
    dmgd = kd * (1 - 0.35 * me["damage"])
    watch(state)
    v_cap, air = plan_moves(state, me, pit, jc, v, e, nc, 0.96 * mu_now, dmgd * (1 - 0.18 * me.get("wake", 0.0)), (pw / md, cdd), uc)
    rush = False
    if quali and CAR.get("run") == "out" and right:
        tl, togo = ses.get("time_left"), 1.0 - me["s"] / TRACK["length"]
        H_, _, R_ = q_times(CAR["q"])
        rush = tl is not None and tl - CAR["q"].get("out", R_ - 0.4 * H_) * togo < 2.0          # the flag is nearly out: get to the line
        if Q_GAP and not rush and togo * TRACK["length"] > Q_LAUNCH:
            for o in state["cars"]:                              # a car ahead on the same kind of lap: drop back now, not on the lap that counts
                g = o.get("track_gap", -1.0)
                if o["in_pit"] or o["status"] != "track" or not 0.0 < g < Q_GAP * max(v, 20.0) or o["speed"] < 0.7 * v:
                    continue
                v_cap = min(v_cap, o["speed"] * (0.75 + 0.25 * g / (Q_GAP * max(v, 20.0))))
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
        d0, d1, _ = mv.at(0.0, kj, kcj, nj, n1j, jc, uc)
        stretch = max(0.4, 1 - kcj * (nj + d0))                  # metres driven per metre of centreline
        e, psi = nc - nj - d0, wrap(course - thc - math.atan((n1j + d1) / stretch))
        j, u, th = jc, uc, thc

    # ---- live speed plan over the next HORIZON nodes, with the grip the car will really have there ----
    sliding = me["sliding"]
    gl_, gr_ = rubber(me, 0.68, 0.5), rubber(me, 0.32, 0.5)     # left turn loads the right tyres
    bl_, br_ = rubber(me, 0.62, 0.38), rubber(me, 0.38, 0.38)
    dry_wet = me["tyre_grip_factor"] / max(0.05, me.get("road_grip", 1.0) * rubber_now(me))
    if KERB_WET and me.get("surface") in ("kerb", "grass") and me.get("wetness", wn) > 0.0:
        q = P["surface"][me["surface"]]
        dry_wet *= q / max(0.05, q - (0.12 if me["surface"] == "kerb" else 0.15) * me.get("wetness", wn))
    cells = [p["lines"] for p in state["ahead"]]
    wet0 = grip_at(me["tyre"], me.get("wetness", wn)) if WET_AHEAD and wn > 0.01 else 0.0
    NL, SF = LINE["n"], LINE["surf"]
    sw = LINE.get("surfw", 0.0) if SURF_W else 0.0
    airs = None
    if isinstance(air, list):                                # node by node; what we feel now fades out over the first 20 m
        w0 = me.get("wake", 0.0)
        airs = [0.18 * max(a, w0 * (1.0 - 0.2 * i)) for i, a in enumerate(air)]
        air = max(airs)
    else:
        air = 0.18 * max(air, me.get("wake", 0.0))
    kerb = P["surface"]["kerb"] - 0.12 * wn                    # wet kerbs are slippery
    ers = me.get("ers") or {}
    room = HARV and ers.get("soc", 1.0) < 0.95 and not sliding
    # W per kg of generator drag to count on; less of it as the battery fills up, or the plan drops away in mid-braking
    gen = min(HV_KW, 235.0 * ers.get("limit", 1.0)) * min(1.0, (0.95 - ers.get("soc", 1.0)) / 0.2) * 1e3 / m if room else 0.0
    H = HORIZON
    us, ks = [0.0] * (H + 1), [0.0] * (H + 1)
    jj = (j + H) % N
    un = UG[jj] * 0.9
    us[H] = un
    dist = H * 4.0
    kn = K[jj]
    bu, gu = (BRAKE_USE - SHIFT_B, GRIP_USE - SHIFT_G) if shifting else (BRAKE_USE, GRIP_USE)
    if CAR.get("side"):
        bu, gu = bu - CROWD, gu - CROWD
    cool = quali and CAR.get("run") == "out" and TRACK["length"] - me["s"] > Q_LAUNCH and not rush and (right or not Q_FIRST)
    if cool:
        pace = CAR["q"].get("pace", OUT_LAP)
        if Q_AIM is not None and me.get("wheels"):           # cold day: the tyres need work to reach the line warm; hot day: none
            hot, best, aim = max(q["temp"] for q in me["wheels"].values()), BEST_TEMP.get(me["tyre"], 86), Q_AIM
            if Q_ADAPT and CAR["q"].get("F"):                # 4 degC over the best on a flat-out lap: start cool; 4 under: start warm
                aim = max(Q_COLD, min(Q_WARM, 2.0 * (best - CAR["q"]["F"]) - 4.0))
            pace = max(Q_SLOW, min(Q_PUSH, pace + Q_STEP * (best + aim - hot)))
        bu, gu = bu * max(pace, Q_BRAKE), gu * pace
    LS = LN
    if shifting:
        LS, CL = {}, CENTRE["l"]
        PK = []                                              # offset and bend of the path, the bend smoothed like in explore()
        for i in range(H):
            jj = (j + i) % N
            d0, _, kk = mv.at(max(0.0, (i + 0.5 - u) * 4.0), *[between(a, jj, 0.5) for a in (K, KC, NL, N1)], jj, 0.5)
            PK.append((d0, kk))
        z = [q[1] for q in PK]
        z = z[:1] * 2 + z + z[-1:] * 2
        PK = [(q[0], (z[i] + z[i + 4] + 2.0 * (z[i + 1] + z[i + 3]) + 3.0 * z[i + 2]) / 9.0) for i, q in enumerate(PK)]
    for i in range(H - 1, -1, -1):
        jj = (j + i) % N
        dist -= 4.0
        nj = NL[jj]
        if WET_AHEAD and shifting:
            nj += PK[i][0]                                   # the lane the path is really in there
        cg = cells[min(40, int(dist / 10.0 + 0.5))]["left" if nj > 2.5 else "right" if nj < -2.5 else "center"]
        cg = cg["grip"] * dry_wet * MU * (max(0.75, min(1.3, grip_at(me["tyre"], cg.get("wetness", wn)) / wet0)) if wet0 > 0.0 else 1.0)
        nj = NL[jj]
        kk = K[jj]
        if shifting:
            d0, kk = PK[i]
            nj += d0
            LS[jj] = CL[jj] * max(0.4, 1 - KC[jj] * nj)
            sf = 1.0 if abs(nj) < 7.5 else kerb if abs(nj) < 8.9 else P["surface"]["grass"]
        else:
            sf = SF[jj]
            if sf < 1.0 and (wn > 0.02 or sw > 0.0):
                sf = 1.0 - (1.0 - sf) * (1.0 - kerb) / (1.0 - P["surface"]["kerb"] + 0.12 * sw)
        cg *= sf
        hh = HD[jj]
        tw = wx * math.cos(hh) + wy * math.sin(hh)
        ka = ks[i] = abs(kk)
        mu = cg * gu * (gl_ if kk > 0 else gr_)
        vv = math.sqrt(un)
        kdn = dmgd * (1 - airs[i]) if airs is not None else dmgd * (1 - air * min(1.0, vv / 55.0)) if air > 0 else dmgd
        uc = corner_u(ka, mu, kdn, tw)
        # braking from here to the next node
        va = max(0.0, vv - tw)
        a = cg * bu * (bl_ if kn > 0 else br_) * (G + kdn * va * va)
        la = un * abs(kn)
        r = math.sqrt(max(a * a - la * la, 0.0025 * a * a))
        r = min(r, P["brake_limit"] * a)
        if gen:
            r = max(r, min(r, 6.0) + gen / vv)
        r += cdd * va * va
        un = max(1.0, min(uc, un + 2 * LS[jj] * r))
        us[i] = un
        kn = kk

    CAR["usp"] = (j, us)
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
                       N1[a_] + (N1[b_] - N1[a_]) * fr, a_, fr)[2]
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
    lat = CAR["lat"] = vv2 * abs(kc)
    over, near_ = (v - v2) / max(10.0, v), (v - v_cap) / max(10.0, v)
    share = min(0.75, 0.1 + 6.0 * max(0.0, over - 0.02)) if not sliding else 0.0
    if near_ > over and not sliding:                             # braking for a car ahead must not send us off the road
        share = max(share, min(CAPS, 0.1 + 6.0 * max(0.0, near_ - 0.02)))
    if a_req < 0 and lat > grip * math.sqrt(1 - share * share):      # too fast for the corner: slow down first
        kc *= grip * math.sqrt(1 - share * share) / lat
        lat = vv2 * abs(kc)

    # ---- pedals ----
    circ = math.sqrt(max(0.0, (0.99 * grip) ** 2 - lat * lat))
    thr = brk = e_gen = 0.0
    if a_req >= 0:
        amax = min(pw / md / v, P["max_drive_accel"])
        thr = min(1.0, a_req / amax, circ / amax)
        if cool and Q_TRACT:
            thr = min(thr, math.sqrt(max(0.0, (pace * grip) ** 2 - lat * lat)) / amax)
        if SPARE and room and v > 20.0 and thr < 0.97 and not sliding:
            a1 = min(amax, circ) - thr * amax                     # engine power and grip left over
            full = 250e3 * ers.get("limit", 1.0) / m / v
            if a1 > 0.3:
                e_gen = -min(1.0, a1 / full)
                thr = min(1.0, thr - e_gen * full / amax)
    else:
        abrk = min(P["brake_limit"] * grip, P["max_brake_accel"])
        brk = min(1.0, -a_req / abrk, max(circ, share * 0.95 * grip) / abrk)
        full = 250e3 * ers.get("limit", 1.0) / m / v
        if room and v > 15.0:
            rest = max(0.0, -a_req - full)                       # what the generator cannot do
            if rest <= 5.9 and min(rest, circ) + full >= brk * abrk - 1e-6 or min(circ, 5.9) + full > brk * abrk:
                e_gen = -min(1.0, -a_req / full)
                thr, brk = -min(rest, circ, 5.9) / 6.0, 0.0
    pedals = thr, brk
    herr = wrap(h - th)
    turned = abs(herr) > 1.2 and v < 25.0
    if abs(herr) > 1.2 and v >= 25.0:
        thr, brk = 0.0, 0.4
    if not (sliding or abs(ext) > 0.35):
        CAR["lock"] = 0
    else:
        thr, brk = 0.0, 0.0
        if v > 12.0:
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
        CAR["mv"] = None if not sliding and abs(ext) < 0.45 else CAR["mv"]
    kc -= 0.94 * ext / v                                         # cancel the leftover spin
    steer = math.atan(kc * P["wheelbase"]) / P["max_steer"]
    if turned:                                                   # facing the wrong way: turn round, by way of the road
        steer = -1.0 if herr > 0 else 1.0
        if abs(herr) > 1.75 and abs(nc) > 4.0:
            steer = -1.0 if nc < 0 else 1.0
        thr, brk = (0.6, 0.0) if v < 8.0 else (0.0, 0.3 if v > 10.0 else 0.0)
        out_ = math.sin(wrap(h - thc)) * nc > 0.0                # nose pointing off the road
        if out_ and 5.0 < abs(nc) < 9.0:
            if v > 3.0:
                thr, brk = 0.0, 1.0
            elif CAR.get("back", 0) <= 0:
                CAR["back"] = 25
    vl_ = me["vx"] * math.cos(me["heading"]) + me["vy"] * math.sin(me["heading"])
    CAR["stuck"] = stuck = CAR.get("stuck", 0) + 1 if abs(vl_) < 1.5 and me["throttle"] > 0.3 and me["speed"] < 2.5 else 0
    if grid:                                                     # standing there with the throttle open is what the grid is:
        CAR["stuck"] = stuck = 0                                 # backing off would have the car in reverse when the lights go out
        CAR["back"], CAR["was"] = 0, None
    elif CAR["tick"] % 60 == 0:                                    # three seconds of pushing against a car that pushes back
        q, CAR["was"] = CAR.get("was"), me["dist"]
        if q is not None and me["dist"] - q < 18.0 and me["speed"] < 8.0 and (me["laps"] > 0 or me["s"] > 60.0) and CAR.get("back", 0) <= 0 and any(
                o["status"] == "track" and 0.0 < o["track_gap"] < 9.0 and abs(o["lateral_offset"] - nc) < 3.0 for o in state["cars"]):
            CAR["back"], CAR["jam"] = 40 + int(25 * random.random()), 100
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
    soc = ers.get("soc", 0.0)
    e_cmd = 0.0
    if e_gen < 0.0 and (thr, brk) == pedals:
        e_cmd = e_gen
    elif brk > 0.02:
        e_cmd = -1.0
    elif quali and CAR["run"] != "hot":                          # out and in laps: fill it up
        e_cmd = -1.0 if soc < 0.99 and v > 45.0 else 0.0
    elif thr > 0.95 and v > 60.0:
        le = CAR.get("lap_e")
        if le and le[0] == me["laps"]:
            worth, price = le[1][j], le[2] * math.exp(4.0 * (le[3][j] - soc))
        else:
            worth, price = LINE["worth"][j], LINE["price"] * math.exp(1.5 * (0.2 - soc))
        usable = (P["max_drive_accel"] * md * v - P["power"]) / 150e3
        if worth > price and soc > 0.0 and ers.get("deploy_left_mj", 0.0) > 0.0 and usable > 0.02:
            e_cmd = min(1.0, usable)
        elif worth < ERS_HARV * price and soc < 0.97:
            e_cmd = -1.0

    bias = 0.5
    if me.get("wheels"):
        q = me["wheels"]
        bias = max(0.35, min(0.65, 0.5 - BIAS_GAIN * (q["fl"]["temp"] + q["fr"]["temp"] - q["rl"]["temp"] - q["rr"]["temp"]) / 2))
    CAR["ecmd"] = e_cmd
    CAR["dbg"] = (e, psi, v, v2, lat / max(grip, 1), thr, brk, v_cap, air, kref)
    out = {"throttle": thr, "brake": brk, "steer": max(-1.0, min(1.0, steer)), "drs": drs, "ers": e_cmd, "pit": pit,
           "tyre": tyre, "brake_bias": bias, "manual_pit": False}
    if fuel_to is not None:
        out["fuel_load"] = fuel_to
    return out


def rubber_now(me):
    w = me.get("wheels")
    if not w:
        return me["tyre_grip_factor"]
    return sum(q["grip"] * q["load"] for q in w.values())
