"""Knock test: a lone car gets touches like those seen in races, at the same places and strengths for every bot.

    PITWALL_GAME=~/src/pitwall python tools/knock.py --knocks 24 --tracks classic/0,flowing/24 bots/a.py bots/b.py

Reports the seconds lost over the next 7 s against the bot's own clean lap, plus 5 s for every track-limit hit. Count the
penalties: a change that looked good on time alone cost more than it saved. It says nothing about how often a bot gets touched.
"""
import argparse
import math
import os
import random
import sys

import bench


def job(a):
    trk, bot, n, seed = a
    sys.path.insert(0, bench.GAME)
    os.chdir(bench.GAME)
    import race.weather as WX
    import server as S
    ttype, tseed = trk.split("/")
    bench._load_world(S, ttype, int(tseed))
    c = bench._make_grid(S, [bot])[0]
    extras = S.SIM.v2_extras

    def with_total(cars, trial=False):
        out = extras(cars, trial)
        out["session"]["laps_total"] = 50
        return out
    S.SIM.v2_extras = with_total
    S.SIM.weather, S.SIM.rules = WX.Weather(7, cells=[]), "race"
    rng, length, clean, res = random.Random(seed), S.track.length, {}, []
    while c.laps < 2 and S.SIM.t < 250:                     # a clean flying lap: when it passes each metre
        S.SIM.step(1 / 120)
        if c.laps == 1:
            clean.setdefault(int(c.s), S.SIM.t)
    at = sorted(clean)

    def ref(s):
        return clean[min(at, key=lambda q: abs(q - s))]
    places, q = [500 + 700 * i for i in range(int((length - 1400) / 700) + 1)], 0
    while len(res) < n and S.SIM.t < 3000:
        c.wears[:] = [0.3] * 4
        target = places[q % len(places)]
        q += 1
        for _ in range(120 * 60):
            S.SIM.step(1 / 120)
            if c.status == "track" and 0 <= c.s - target < 3:
                break
        else:
            continue
        s0, t0, hits = c.s, S.SIM.t, c.track_limits
        lat, lon, spin = rng.choice((-1, 1)) * rng.uniform(0.2, 2.0), rng.uniform(-4, 2), rng.choice((-1, 1)) * rng.uniform(0.2, 1.1)
        fx, fy, far = math.cos(c.h), math.sin(c.h), 0.0
        c.vx += fx * lon - fy * lat
        c.vy += fy * lon + fx * lat
        c.omega_ext += spin
        for _ in range(120 * 7):
            S.SIM.step(1 / 120)
            far = max(far, abs(c.lat))
            if c.status != "track":
                break
        if c.status == "track" and c.s > s0:
            res.append((S.SIM.t - t0 - (ref(c.s) - ref(s0)), c.track_limits - hits, far))
    return bot, res, c.worker.error


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("bots", nargs="+")
    ap.add_argument("--knocks", type=int, default=24, help="per track and seed")
    ap.add_argument("--tracks", default="classic/0,technical/12,flowing/24,power/21,mixed/25,street/23")
    ap.add_argument("-j", type=int, default=max(1, (os.cpu_count() or 4) - 2))
    args = ap.parse_args()
    bots = [os.path.abspath(b) for b in args.bots]
    jobs = [(t, b, args.knocks, seed) for b in bots for t in args.tracks.split(",") for seed in (1, 2)]
    done = bench.pmap(job, jobs, args.j)                     # one fresh process per job
    for b in bots:
        k = sorted(x[0] + 5 * x[1] for name, res, _ in done if name == b for x in res)
        hits = sum(x[1] for name, res, _ in done if name == b for x in res)
        err = [e for name, _, e in done if name == b and e]
        print("%-28s %d knocks | lost %.2f s with penalties, median %.2f | %.2f track-limit hits per knock%s" % (
            os.path.basename(b), len(k), sum(k) / max(1, len(k)), k[len(k) // 2] if k else 0, hits / max(1, len(k)), " ERR " + str(err[0])[-200:] if err else ""))
