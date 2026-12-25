"""Qualifying: each bot alone in a session that starts in the pit box on mediums, like the real game. Best legal flying lap.

    PITWALL_GAME=~/src/pitwall python tools/quali.py --seconds 420 --tracks all bots/a.py bots/b.py
"""
import argparse
import os
import sys
from concurrent.futures import ProcessPoolExecutor

import bench


def job(a):
    sec, trk, bot = a
    sys.path.insert(0, bench.GAME)
    os.chdir(bench.GAME)
    import race.director as RD
    import race.weather as WX
    import server as S
    ttype, seed = trk.split("/")
    bench._load_world(S, ttype, int(seed))
    c = bench._make_grid(S, [bot])[0]
    rain = os.environ.get("BENCH_RAIN")
    S.SIM.weather = WX.Weather(7, cells=[tuple(float(v) for v in rain.split(","))] if rain else [])
    S.SIM.rules, S.SIM.phase, S.SIM.clock = "race", "quali", lambda: S.SIM.t
    S.SIM._reset_car(c)
    c.put_in_box(first=True, wait=0.0)
    c.damage, c.soc = 0.0, c.ers_cap
    laps, bad, n = [], False, c.laps
    while S.SIM.t < sec:
        S.SIM.step(1 / 120)
        if c.worker.error:
            return trk, bot, "ERR " + c.worker.error[-300:], laps
        bad = bad or (c.status == "track" and abs(c.lat) > RD.TRACK_LIMIT)
        if c.laps > n:
            n = c.laps
            laps.append((round(c.last_lap, 2) if c.last_lap else None, "deleted" if bad else "" if c.flying else "out", c.compound))
            bad = False
    ok = [t for t, note, _ in laps if t and not note]
    return trk, bot, min(ok) if ok else None, laps


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("bots", nargs="+")
    ap.add_argument("--seconds", type=float, default=420.0)
    ap.add_argument("--tracks", default="all")
    ap.add_argument("-v", action="store_true", help="print every lap")
    ap.add_argument("-j", type=int, default=max(1, (os.cpu_count() or 4) - 2))
    o = ap.parse_args()
    trks = ["%s/%d" % t for t in bench.TRACKS] if o.tracks == "all" else o.tracks.split(",")
    bots = [os.path.abspath(b) for b in o.bots]
    with ProcessPoolExecutor(max_workers=o.j, max_tasks_per_child=1) as ex:
        res = list(ex.map(job, [(o.seconds, t, b) for t in trks for b in bots]))
    tot = {}
    for trk, bot, best, laps in res:
        name = os.path.basename(bot)
        print(trk.ljust(13), name.ljust(26), best, laps if o.v else "")
        tot.setdefault(name, []).append(best if isinstance(best, float) else 99.0)
    for k, v in tot.items():
        print("== %-26s sum of best laps %.2f over %d tracks" % (k, sum(v), len(v)))
