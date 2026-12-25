"""Benchmark harness for PITWALL bots (in-process, deterministic, ~25 s for a 21-track sweep on a 12-core Mac).

Needs a checkout of the game (https://github.com/siddharthahiremath/pitwall, API v3 = main as of Dec 2026) and a
Python (3.10+) with numpy. Point PITWALL_GAME at the checkout and run this file with that Python:

  export PITWALL_GAME=~/src/pitwall
  python tools/bench.py solo  bots/optimal_line_v3.py --laps 4        # lone car: lap times, wall hits, grass time
  python tools/bench.py race  bots/optimal_line_v3.py --cars 5        # N copies of the bot racing each other
  python tools/bench.py mixed bots/optimal_line_v3.py examples/template.py examples/apex.py ... --cars 8
        # candidate in the even grid slots, the other bots (paths relative to the game checkout, or absolute)
        # cycling through the odd slots; only the candidate's cars are scored
  python tools/bench.py pass  bots/optimal_line_v3.py examples/template.py examples/comet.py --cars 6 --laps 4
        # overtaking test: the candidate starts LAST behind slower rivals; prints its finishing rank per track
  python tools/bench.py solo  bots/optimal_line_v3.py --laps 20 --tracks classic/0,street/13   # tyre stints
  BENCH_RAIN=300,420,0.9 python tools/bench.py solo ...   # one rain cell: start s, duration s, peak 0..1
  BENCH_RACE=1 python tools/bench.py solo ...        # race rules in the dry: penalties, DRS from lap 3
  BENCH_TOTAL=50 python tools/bench.py solo ...      # tell the bot the race is this long, whatever --laps says
  BENCH_PHASE=quali python tools/bench.py solo ...   # bots see session.type == "quali" (single push laps)
  add  --json out.json  to keep per-lap times, wear and temperatures.

Tracks are the built-in Classic plus 4 seeds x {power, technical, street, flowing, mixed} generated tracks.
Each (mode, track) job runs in its own fresh process (the server module is full of globals). Metrics:
  collisions  car.collisions (includes being hit)         excursions  times all four wheels crossed the white line
  off_track_s seconds spent with all four wheels off      each one is a +5 s penalty in a real race
  sum_fin     summed time-to-finish for the scored cars   tows        tow-truck recoveries (any car)
"""
import argparse
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor

GAME = os.path.abspath(os.path.expanduser(os.environ.get("PITWALL_GAME", "")))
if not os.path.exists(os.path.join(GAME, "server.py")):
    sys.exit("set PITWALL_GAME to a checkout of the PITWALL game repo (see the docstring)")

# (track type, seed). "classic" = the built-in Classic.
TRACKS = [("classic", 0), ("power", 11), ("technical", 12), ("street", 13), ("flowing", 14), ("mixed", 15),
          ("power", 21), ("technical", 22), ("street", 23), ("flowing", 24), ("mixed", 25),
          ("power", 31), ("technical", 32), ("street", 33), ("flowing", 34), ("mixed", 35),
          ("power", 41), ("technical", 42), ("street", 43), ("flowing", 44), ("mixed", 45)]


def _load_world(S, ttype, seed):
    if ttype == "classic":
        S.set_world()
    else:
        from trackgen.generator import generate
        S.set_world(generate(seed, ttype))


def _make_grid(S, bots, rules="practice", spacing=1.0):
    from tests.support.inproc import InProcWorker
    from race import setup as SETUP
    S.SIM.__init__()
    S.SIM.rules = rules
    S.SIM.adaptive = True
    S.EVENTS.clear()
    S.SIM.cars = {}
    cars = []
    for k, b in enumerate(bots):
        car = S.Car(1 + k, "bot%d" % k, 1, b, k, "#fff")
        car.worker = InProcWorker(b, S, car_id=car.id, name=car.name)
        if car.api >= 2:
            lv = car.worker.run_setup({"track": S.GEOM, "params": S.P})
            if lv is not None and (not isinstance(lv, dict) or "error" in lv):
                raise RuntimeError("setup failed: %r" % (lv,))
            lv2, err = SETUP.validate(lv) if lv else (None, True)
            car.apply_setup(lv2 if not err else SETUP.NEUTRAL)
        car.box_timer = 1.0 + spacing * k
        S.SIM.cars[car.name] = car
        cars.append(car)
    return cars


def job(args):
    mode, bots, ttype, seed, laps = args
    sys.path.insert(0, GAME)
    os.chdir(GAME)
    import server as S
    _load_world(S, ttype, seed)
    cars = _make_grid(S, bots)
    # No director in this harness, so session.laps_total would be None; in a real race it is known. Bots that guard
    # their last laps (e.g. no pit stop in the last 2) must see it here too, or the benchmark pits on the final lap.
    _orig_extras = S.SIM.v2_extras

    def _extras(cars_, trial=False, _o=_orig_extras, _laps=int(os.environ.get("BENCH_TOTAL", laps))):
        out = _o(cars_, trial)
        out["session"]["laps_total"] = _laps
        return out
    S.SIM.v2_extras = _extras
    if os.environ.get("BENCH_RAIN"):      # "start_s,duration_s,peak" e.g. 300,420,0.9 : one scripted rain cell
        import race.weather as WX
        st, du, pk = (float(v) for v in os.environ["BENCH_RAIN"].split(","))
        S.SIM.weather = WX.Weather(7, cells=[(st, du, pk)])
        S.SIM.rules = "race"      # the weather only advances (and penalties only apply) under race rules
    elif os.environ.get("BENCH_RACE"):      # full race rules (penalties, DRS from lap 3), dry
        import race.weather as WX
        S.SIM.weather = WX.Weather(7, cells=[])
        S.SIM.rules = "race"
    if os.environ.get("BENCH_PHASE"):
        S.SIM.phase = os.environ["BENCH_PHASE"]     # e.g. quali: bots then see session.type == "quali"
    dt = 1.0 / S.PHYS_HZ
    off_s = {c.id: 0.0 for c in cars}
    exc = {c.id: 0 for c in cars}
    was_off = {c.id: False for c in cars}
    grass_s = {c.id: 0.0 for c in cars}
    lap_times = {c.id: [] for c in cars}
    lap_info = {c.id: [] for c in cars}
    fin = {}
    if mode == "pass":
        cand_ids = [cars[-1].id]
    else:
        cand_ids = [c.id for k, c in enumerate(cars) if mode != "mixed" or bots[k] == bots[0]]
    last_laps = {c.id: 0 for c in cars}
    max_t = 200.0 * (laps + 1) + 60
    errors = {}
    t_done = None
    while S.SIM.t < max_t:
        S.SIM.step(dt)
        for c in cars:
            if c.worker.error and c.id not in errors:
                errors[c.id] = str(c.worker.error)[:300]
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
                lap_info[c.id].append((c.compound, round(S.SIM.weather.w, 2) if S.SIM.weather else 0.0))
                last_laps[c.id] = c.laps
        if all(c.laps >= laps for c in cars if c.id in cand_ids) and (mode != "mixed" or S.SIM.t > 0):
            t_done = S.SIM.t
            break
        # bail out if everyone is stuck
    tows = sum(1 for e in S.EVENTS if e["kind"] == "tow")
    rank = None
    if mode == "pass":
        # the run stops when the candidate completes its laps; its rank is the game's own race position by progress
        # (laps * length + s) at that moment, so rivals still on their last lap count as ahead if they are
        S.SIM.rank()
        rank = cars[-1].position
    out = {"mode": mode, "rank": rank, "track": "%s/%s" % (ttype, seed), "done": t_done is not None,
           "t": round(S.SIM.t, 1), "tows": tows, "errors": errors, "cars": []}
    for c in cars:
        full = [t for t in lap_times[c.id][1:]] or lap_times[c.id]   # skip the standing-start lap
        out["cars"].append({"bot": os.path.basename(c.path),
                            "laps": c.laps, "best": min(full) if full else None,
                            "mean": round(sum(full) / len(full), 3) if full else None,
                            "coll": c.collisions, "dmg": round(c.damage, 3),
                            "off_s": round(off_s[c.id], 1), "grass_s": round(grass_s[c.id], 1),
                            "pit": c.pit_stops, "setup": getattr(c, "setup", None), "fin": fin.get(c.id), "cand": c.id in cand_ids, "lap_times": lap_times[c.id], "tl": c.track_limits, "pen": round(c.penalty, 1), "served": round(c.pen_served, 1), "lap_info": lap_info[c.id], "exc": exc[c.id], "wear": [round(w, 2) for w in c.wears], "temps": [round(t) for t in c.temps]})
    return out


def fmt(res):
    lines = []
    for r in res:
        for i, c in enumerate(r["cars"]):
            lines.append("%-14s %s car%d laps=%d best=%s mean=%s coll=%d dmg=%.2f off=%.1fs grass=%.1fs pit=%d%s%s" % (
                r["track"], "ok " if r["done"] else "DNF", i, c["laps"], c["best"], c["mean"], c["coll"], c["dmg"],
                c["off_s"], c["grass_s"], c["pit"], " TOWS=%d" % r["tows"] if r["tows"] else "",
                " ERR=%s" % r["errors"] if r["errors"] else ""))
    return "\n".join(lines)


def summarize(res, label):
    solo_best, coll, off, grass, dnf, excs = [], 0, 0.0, 0.0, 0, 0
    for r in res:
        if not r["done"]:
            dnf += 1
        for c in r["cars"]:
            if not c.get("cand", True):
                continue
            coll += c["coll"]
            excs += c.get("exc", 0)
            off += c["off_s"]
            grass += c["grass_s"]
    sum_t = sum(r["t"] for r in res)
    sum_best = sum(sum(c["best"] for c in r["cars"] if c["best"]) / len(r["cars"]) for r in res)
    sum_mean = sum(sum(c["mean"] for c in r["cars"] if c["mean"]) / len(r["cars"]) for r in res)
    tows = sum(r["tows"] for r in res)
    ranks = [r["rank"] for r in res if r.get("rank")]
    if ranks:
        print("   pass-mode mean finishing rank = %.2f of %d (lower is better), ranks=%s" % (sum(ranks) / len(ranks), len(res[0]["cars"]), ranks))
    fins = [c["fin"] for r in res for c in r["cars"] if c.get("cand", True) and c.get("fin")]
    sum_fin = sum(fins)
    print("== %s: jobs=%d dnf=%d collisions=%d off_track_s=%.1f excursions=%d tows=%d | sum_fin=%.0f(n=%d) sum_best=%.1f sum_mean=%.1f" % (label, len(res), dnf, coll, off, excs, tows, sum_fin, len(fins), sum_best, sum_mean))



def pmap(fn, items, workers):
    """Ordered parallel map, one FRESH process per item (jobs mutate the game's module globals, so processes must not
    be reused). ProcessPoolExecutor(max_tasks_per_child=) needs Python 3.11; multiprocessing.Pool works on 3.8+."""
    if sys.version_info >= (3, 11):
        with ProcessPoolExecutor(max_workers=workers, max_tasks_per_child=1) as ex:
            return list(ex.map(fn, items))
    import multiprocessing
    with multiprocessing.get_context("spawn").Pool(workers, maxtasksperchild=1) as pool:
        return pool.map(fn, items, chunksize=1)

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["solo", "race", "mixed", "pass"])
    ap.add_argument("bots", nargs="+")
    ap.add_argument("--laps", type=int, default=3)
    ap.add_argument("--cars", type=int, default=5)
    ap.add_argument("--tracks", default="all", help="comma list of type/seed or 'all' or 'quick'")
    ap.add_argument("--json", default=None)
    ap.add_argument("-j", type=int, default=os.cpu_count() or 4)
    a = ap.parse_args()
    bots = [os.path.abspath(b) if os.path.exists(b) else os.path.join(GAME, b) for b in a.bots]
    if a.tracks == "all":
        tracks = TRACKS
    elif a.tracks == "quick":
        tracks = TRACKS[:6]
    else:
        tracks = [(t.split("/")[0], int(t.split("/")[1])) for t in a.tracks.split(",")]
    jobs = []
    for ttype, seed in tracks:
        if a.mode == "solo":
            jobs.append(("solo", [bots[0]], ttype, seed, a.laps))
        elif a.mode == "race":
            jobs.append(("race", [bots[0]] * a.cars, ttype, seed, a.laps))
        elif a.mode == "pass":
            # candidate starts LAST behind clean, slower rivals (cycled); scored on rank, time lost, contact
            jobs.append(("pass", [bots[1:][k % len(bots[1:])] for k in range(a.cars - 1)] + [bots[0]], ttype, seed, a.laps))
        else:
            slots = []
            rivals = bots[1:]
            for k in range(a.cars):
                slots.append(bots[0] if k % 2 == 0 else rivals[(k // 2) % len(rivals)])
            jobs.append(("mixed", slots, ttype, seed, a.laps))
    res = pmap(job, jobs, a.j)
    print(fmt(res))
    summarize(res, "%s %s" % (a.mode, os.path.basename(bots[0])))
    if a.json:
        json.dump(res, open(a.json, "w"))
