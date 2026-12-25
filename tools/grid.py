"""Real race start: every bot is a team of two cars on a 2-wide standing grid, full race rules (penalties, pit stops, DRS).

    PITWALL_GAME=~/src/pitwall python tools/grid.py --laps 50 --tracks classic/0,technical/12 bots/a.py bots/b.py bots/a.py
    BENCH_RAIN=300,420,0.9 python tools/grid.py --laps 16 bots/a.py bots/b.py        # one rain cell (start s, duration s, peak)

Bots are listed in grid order (first bot = first two grid slots). Ranking is finish time plus any penalty still open.
"""
import argparse
import json
import os
import random
import sys
from concurrent.futures import ProcessPoolExecutor

import bench


def job(a):
    laps, trk, bots, wait = a
    sys.path.insert(0, bench.GAME)
    os.chdir(bench.GAME)
    import race.weather as WX
    import server as S
    ttype, seed = trk.split("/")
    bench._load_world(S, ttype, int(seed))
    cars = bench._make_grid(S, [b for b in bots for _ in (0, 1)])
    for i, c in enumerate(cars):
        c.owner, c.num, old = "team%d" % (i // 2), 1 + i % 2, c.name
        c.name = "%s_%d#%d" % (os.path.basename(bots[i // 2])[:-3], i // 2, c.num)
        c.slot = i                                           # own pit box, like the real game
        del S.SIM.cars[old]
        S.SIM.cars[c.name] = c
    extras = S.SIM.v2_extras

    def with_laps(cs, trial=False):                          # no race director here, so tell the bots the race length
        r = extras(cs, trial)
        r["session"]["laps_total"] = laps
        return r
    S.SIM.v2_extras = with_laps
    rain = os.environ.get("BENCH_RAIN")
    S.SIM.weather = WX.Weather(7, cells=[tuple(float(v) for v in rain.split(","))] if rain else [])
    S.SIM.rules = "race"
    if hasattr(S.SIM, "rng"):
        S.SIM.rng = random.Random(1)
    S.SIM.form_grid(cars, order=cars)
    S.SIM.clock = lambda: S.SIM.t                            # lights out in simulated, not wall-clock, time
    S.SIM.phase = "grid"
    S.SIM.start_at = S.SIM.clock() + wait
    for c in cars:
        c.soc = c.ers_cap
    fin, err, t0 = {}, {}, None
    while S.SIM.t < 110 * (laps + 2) and len(fin) < len(cars):
        S.SIM.step(1 / 120)
        if t0 is None and S.SIM.phase == "race":
            t0 = S.SIM.t
        for c in cars:
            if c.worker.error and c.name not in err:
                err[c.name] = str(c.worker.error)[-300:]
            if c.laps >= laps and c.name not in fin:
                fin[c.name] = S.SIM.t - t0
        if fin and S.SIM.t - t0 > min(fin.values()) + 400:
            break
    rows = [dict(name=c.name, grid=i + 1, fin=round(fin[c.name], 2) if c.name in fin else None, pen=c.penalty,
                 served=c.pen_served, laps=c.laps, best=c.best_lap, coll=c.collisions, tl=c.track_limits, pit=c.pit_stops,
                 dmg=round(c.damage, 2)) for i, c in enumerate(cars)]
    rows.sort(key=lambda r: r["fin"] + r["pen"] if r["fin"] else 1e5 - r["laps"])
    return dict(track=trk, rows=rows, err=err)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("bots", nargs="+", help="bot files (looked up in the game checkout too), in grid order")
    ap.add_argument("--laps", type=int, default=10)
    ap.add_argument("--tracks", default="classic/0,technical/12,flowing/14,mixed/25,power/21,street/13")
    ap.add_argument("--wait", type=float, default=60.0, help="seconds parked on the grid (180 in the real game)")
    ap.add_argument("--json")
    ap.add_argument("-j", type=int, default=max(1, (os.cpu_count() or 4) - 2))
    o = ap.parse_args()
    trks = ["%s/%d" % t for t in bench.TRACKS] if o.tracks == "all" else o.tracks.split(",")
    bots = [os.path.abspath(b) if os.path.exists(b) else os.path.join(bench.GAME, b) for b in o.bots]
    with ProcessPoolExecutor(max_workers=o.j, max_tasks_per_child=1) as ex:
        res = list(ex.map(job, [(o.laps, t, bots, o.wait) for t in trks]))
    agg = {}
    for r in res:
        print(r["track"], "  ".join("P%d %s(g%d) %s+%g c%d tl%d p%d" % (
            i + 1, q["name"], q["grid"], q["fin"], q["pen"], q["coll"], q["tl"], q["pit"]) for i, q in enumerate(r["rows"])),
            r["err"] or "")
        for i, q in enumerate(r["rows"]):
            g = agg.setdefault(q["name"].split("#")[0], [0, 0, 0, 0, 0])
            for k, v in enumerate((i + 1, q["coll"], q["tl"], 1, i == 0)):
                g[k] += v
    for k, g in agg.items():
        print("== %-24s mean finish %.2f  wins %d  contacts %d  track limits %d" % (k, g[0] / g[3], g[4], g[1], g[2]))
    if o.json:
        json.dump(res, open(o.json, "w"))
