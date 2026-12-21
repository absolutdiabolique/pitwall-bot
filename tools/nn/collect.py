"""Data collection and rollouts for the neural-net bot (teacher demonstrations, noisy teacher, DAgger).

Everything runs in-process against the real game simulation (see tools/bench.py), one fresh process per job
because the game's server module is full of globals. Needs PITWALL_GAME=<checkout of siddharthahiremath/pitwall>
and a Python with numpy.

A job runs one race on one track with a list of cars. Each car has a role:
  teacher  drives with bots/optimal_line_v3.py (the demonstrator)
  student  drives with a built NN bot file (bots/neural_net_v3.py or a candidate); with `beta` > 0 the teacher's
           action is executed instead for random 1-4 s segments (DAgger's mixed policy)
  other    any other bot (examples/*.py), as traffic only
Cars with log=True record (features, teacher label) every `stride` control ticks. The label is ALWAYS the teacher's
action on that exact state, whoever executed it, so student-visited states get relabelled (DAgger) and `noise`
(OU steering noise + occasional pedal glitches, applied to the executed action only) widens state coverage while the
label stays clean (DART).  Features come from tools/nn/bot_template.py's extract_features(), i.e. the same code the
shipped bot runs.

The job also returns the bench-style metrics (collisions, off-track time, laps, finish time), so a student rollout is
at the same time a closed-loop evaluation.
"""
import json
import math
import os
import random
import sys
import traceback

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", ".."))
GAME = os.path.abspath(os.path.expanduser(os.environ.get("PITWALL_GAME", "")))
TEACHER = os.path.join(REPO, "bots", "optimal_line_v3.py")
TEMPLATE = os.path.join(HERE, "bot_template.py")
EXAMPLES = ["examples/template.py", "examples/apex.py", "examples/v3_template.py", "examples/v2_template.py"]

_PARSED = [None, None]
GLITCH_RATE = float(os.environ.get("NN_GLITCH_RATE", "0.0006"))   # per control tick at noise sigma 0.1 (pedal glitches)


def _parse(line):
    if isinstance(line, str):
        if _PARSED[0] is not line:
            _PARSED[0], _PARSED[1] = line, json.loads(line)
        return _PARSED[1]
    return line


def _make_space(path, S):
    """A fresh exec of a bot script with init() + setup() already run, as a one-car BotSpaces."""
    from runner_core import BotSpaces
    tyres = {k: {"grip": v[0], "wear_rate": v[1]} for k, v in S.TYRES.items()}
    init = json.loads(json.dumps({"track": S.GEOM, "params": S.P, "tyres": tyres}))
    bs = BotSpaces(open(path).read(), path, [{"car_id": 0, "name": "x"}], init["track"], init["params"], init["tyres"])
    bs.run_setup({"track": S.GEOM, "params": S.P})
    return bs.spaces[0]


def _make_workers(S):
    from tests.support.inproc import InProcWorker

    class CachedWorker(InProcWorker):
        """InProcWorker that parses the shared world line once per tick instead of once per car."""

        def send(self, world):
            return InProcWorker.send(self, _parse(world))

    class RecWorker(InProcWorker):
        def __init__(self, path, server, car_id, name, cfg, rng, shared):
            InProcWorker.__init__(self, path, server, car_id=car_id, name=name)
            self.cfg, self.rng, self.shared = cfg, rng, shared
            self.role = cfg["role"]
            self.rows, self.labels, self.meta = [], [], []
            self.n = 0
            self.nz = 0.0
            self.glitch = (0, None)
            self.seg_left = 0
            self.use_teacher = False
            self.nz_sigma = cfg.get("noise", 0.0)
            self.beta = cfg.get("beta", 0.0)
            self.stride = cfg.get("stride", 3)
            self.log_on = cfg.get("log", False)

        def send(self, world):
            w = _parse(world)
            cid = self.car_id
            try:
                st = self.bots.state_for(w, cid)
                if st is None:
                    with self.lock:
                        self.latest, self.error = {}, None
                    return
                me = st["me"]
                drive = self.bots.spaces[cid]["drive"]
                tdrive = self.shared["teacher"]["drive"]
                in_pit = bool(me.get("in_pit") or me.get("status") in ("pit_in", "boxed", "pit_out"))
                lab = None
                if self.role == "teacher":
                    res = drive(st)
                    lab = res
                else:
                    if self.beta > 0:
                        if self.seg_left <= 0:
                            self.use_teacher = self.rng.random() < self.beta
                            self.seg_left = self.rng.randint(20, 80)
                        self.seg_left -= 1
                    if self.use_teacher:
                        res = tdrive(st)
                        lab = res
                    else:
                        res = drive(st)
                if self.log_on and not in_pit and self.n % self.stride == 0:
                    if lab is None:
                        lab = tdrive(st)
                    self.rows.append(self.shared["feat"]["extract_features"](st))
                    # steering label WITHOUT the teacher's slide-recovery term (the bot re-adds it deterministically)
                    # throttle label WITHOUT the teacher's pre-emptive traction control (the bot re-applies it, tc_factor)
                    tc = self.shared["feat"]["tc_factor"](me)
                    self.labels.append((lab["steer"] - (0.08 * me["v_lat"] if me["sliding"] else 0.0),
                                        min(1.0, lab["throttle"] / max(tc, 1e-3)), lab["brake"]))
                    self.meta.append((w["t"], me["s"], me["speed"], 1.0 if me["sliding"] else 0.0,
                                      1.0 if me.get("surface") == "grass" else 0.0,
                                      res.get("steer", 0.0), res.get("throttle", 0.0), res.get("brake", 0.0)))
                self.n += 1
                if self.nz_sigma > 0 and not in_pit:
                    res = dict(res)
                    a = 0.95
                    self.nz = a * self.nz + self.nz_sigma * math.sqrt(1 - a * a) * self.rng.gauss(0, 1)
                    res["steer"] = max(-1.0, min(1.0, res.get("steer", 0.0) + self.nz))
                    left, kind = self.glitch
                    if left > 0:
                        self.glitch = (left - 1, kind)
                        if kind == "late":       # forgot to brake / kept the throttle down
                            res["brake"], res["throttle"] = 0.0, 1.0
                        elif kind == "early":    # stood on the brakes
                            res["brake"], res["throttle"] = 0.6, 0.0
                    elif self.rng.random() < GLITCH_RATE:
                        self.glitch = (self.rng.randint(8, 30), self.rng.choice(("late", "early")))
                with self.lock:
                    self.latest, self.error = res, None
            except BaseException:
                with self.lock:
                    self.error, self.latest = traceback.format_exc(limit=4), None
            self.ticks += 1

    return CachedWorker, RecWorker


def run_job(spec, hook=None):
    sys.path.insert(0, GAME)
    sys.path.insert(0, os.path.join(REPO, "tools"))
    os.chdir(GAME)
    import server as S
    from race import setup as SETUP
    import bench
    rng = random.Random(spec.get("seed", 0))
    ttype, tseed = spec["track"]
    bench._load_world(S, ttype, tseed)
    CachedWorker, RecWorker = _make_workers(S)
    shared = {"teacher": _make_space(TEACHER, S), "feat": _make_space(TEMPLATE, S)}

    S.SIM.__init__()
    S.SIM.rules = "practice"
    S.SIM.adaptive = True
    # No race director here, so session.laps_total would be None; in a real race it is known (the teacher does not
    # pit in its last 2 laps). Same patch as tools/bench.py.
    _orig_extras, _laps_total = S.SIM.v2_extras, spec["laps"]

    def _extras(cars_, trial=False, _o=_orig_extras):
        out = _o(cars_, trial)
        out["session"]["laps_total"] = _laps_total
        return out
    S.SIM.v2_extras = _extras
    if spec.get("rain"):       # [start_s, duration_s, peak]: one scripted rain cell (weather only advances under race rules)
        import race.weather as WX
        st, du, pk = spec["rain"]
        S.SIM.weather = WX.Weather(spec.get("seed", 7) % 1000, cells=[(st, du, pk)])
        S.SIM.rules = "race"
    S.EVENTS.clear()
    S.SIM.cars = {}
    cars, recs = [], []
    for k, cs in enumerate(spec["cars"]):
        path = cs["path"] if os.path.isabs(cs["path"]) else os.path.join(GAME, cs["path"])
        car = S.Car(1 + k, "bot%d" % k, 1, path, k, "#fff")
        if cs["role"] == "other":
            car.worker = CachedWorker(path, S, car_id=car.id, name=car.name)
        else:
            car.worker = RecWorker(path, S, car.id, car.name, cs, random.Random(rng.random()), shared)
            recs.append(car)
        if car.api >= 2:
            lv = car.worker.run_setup({"track": S.GEOM, "params": S.P})
            if lv is not None and (not isinstance(lv, dict) or "error" in lv):
                raise RuntimeError("setup failed: %r" % (lv,))
            lv2, err = SETUP.validate(lv) if lv else (None, True)
            car.apply_setup(lv2 if not err else SETUP.NEUTRAL)
        car.box_timer = 1.0 + spec.get("spacing", 1.0) * k
        S.SIM.cars[car.name] = car
        cars.append(car)

    laps = spec["laps"]
    dt = 1.0 / S.PHYS_HZ
    cand = [c for c, cs in zip(cars, spec["cars"]) if cs.get("score", cs["role"] != "other")]
    off_s = {c.id: 0.0 for c in cars}
    exc = {c.id: 0 for c in cars}
    was_off = {c.id: False for c in cars}
    grass_s = {c.id: 0.0 for c in cars}
    fin = {}
    lap_times = {c.id: [] for c in cars}
    last_laps = {c.id: 0 for c in cars}
    prog = {c.id: (0.0, 0.0) for c in cars}      # (best dist, time it was reached)
    max_t = 200.0 * (laps + 1) + 60
    stuck_s = spec.get("max_stuck_s", 90.0)
    t_done = None
    n_step = 0
    while S.SIM.t < max_t:
        S.SIM.step(dt)
        n_step += 1
        if hook is not None:
            hook(S, cars)
        for c in cars:
            if c.status == "track":
                _off = c.four_wheels_off()
                if _off and not was_off[c.id]:
                    exc[c.id] += 1
                was_off[c.id] = _off
                if _off:
                    off_s[c.id] += dt
                if c.surface == "grass":
                    grass_s[c.id] += dt
            if c.laps >= laps and c.id not in fin:
                fin[c.id] = S.SIM.t
            if c.laps != last_laps[c.id]:
                lap_times[c.id].append(round(c.last_lap, 3))
                last_laps[c.id] = c.laps
            if c.dist > prog[c.id][0] + 30.0:
                prog[c.id] = (c.dist, S.SIM.t)
        if all(c.laps >= laps for c in cand):
            t_done = S.SIM.t
            break
        if n_step % 120 == 0 and all(S.SIM.t - prog[c.id][1] > stuck_s for c in cand):
            break       # everybody scored is stuck: the rest of the run would only log junk
    tows = sum(1 for e in S.EVENTS if e["kind"] == "tow")
    out = {"name": spec["name"], "track": "%s/%s" % (ttype, tseed), "rain": spec.get("rain"), "done": t_done is not None, "t": round(S.SIM.t, 1),
           "tows": tows, "errors": {}, "cars": []}
    for c, cs in zip(cars, spec["cars"]):
        if c.worker.error:
            out["errors"][c.id] = str(c.worker.error)[-300:]
        full = lap_times[c.id][1:] or lap_times[c.id]
        out["cars"].append({"role": cs["role"], "laps": c.laps, "best": min(full) if full else None,
                            "mean": round(sum(full) / len(full), 3) if full else None,
                            "coll": c.collisions, "off_s": round(off_s[c.id], 1), "grass_s": round(grass_s[c.id], 1),
                            "exc": exc[c.id], "pit": c.pit_stops, "fin": fin.get(c.id), "cand": c in cand})
    X, Y, M, ci = [], [], [], []
    for c in recs:
        w = c.worker
        X += w.rows
        Y += w.labels
        M += w.meta
        ci += [c.id] * len(w.rows)
    if spec.get("out") and X:
        np.savez_compressed(spec["out"], X=np.array(X, dtype=np.float32), Y=np.array(Y, dtype=np.float32),
                            M=np.array(M, dtype=np.float32), car=np.array(ci, dtype=np.int16),
                            track=np.array(["%s/%s" % (ttype, tseed)] * len(X)), kind=np.array([spec.get("kind", "")] * len(X)))
    out["rows"] = len(X)
    return out


def _safe_job(args):
    i, spec = args
    try:
        return i, run_job(spec)
    except Exception as e:      # keep going: one bad job must not lose the rest
        return i, {"name": spec["name"], "track": "%s/%s" % tuple(spec["track"]), "error": repr(e),
                   "done": False, "cars": [], "tows": 0, "t": 0, "rows": 0, "errors": {}}


def run_plan(specs, workers=None, progress=True):
    """Run job specs in parallel (one fresh process each). Returns the list of result dicts in order.
    multiprocessing.Pool(maxtasksperchild=1) rather than ProcessPoolExecutor(max_tasks_per_child=1): the latter is 3.11+."""
    import multiprocessing
    workers = workers or os.cpu_count() or 4
    res = [None] * len(specs)
    done = 0
    with multiprocessing.get_context("spawn").Pool(workers, maxtasksperchild=1) as pool:
        for i, r in pool.imap_unordered(_safe_job, list(enumerate(specs)), chunksize=1):
            res[i] = r
            done += 1
            if progress and (done % 20 == 0 or done == len(specs)):
                print("  %d/%d jobs" % (done, len(specs)), flush=True)
    return res


def summarize(res, label=""):
    """bench-style one-liner over the scored cars of a list of job results."""
    coll = off = exc = dnf = tows = rows = 0
    sum_fin = n_fin = 0
    for r in res:
        if not r["done"]:
            dnf += 1
        tows += r["tows"]
        rows += r.get("rows", 0)
        for c in r["cars"]:
            if not c["cand"]:
                continue
            coll += c["coll"]
            off += c["off_s"]
            exc += c["exc"]
            if c["fin"]:
                sum_fin += c["fin"]
                n_fin += 1
    return ("%s jobs=%d dnf=%d coll=%d off_s=%.0f exc=%d tows=%d fin_n=%d sum_fin=%.0f rows=%d" %
            (label, len(res), dnf, coll, off, exc, tows, n_fin, sum_fin, rows))
