"""Closed-loop evaluation of a bot on the validation tracks (or the benchmark tracks) with tools/bench.py's jobs.

  python tools/nn/evalbot.py BOT [BOT ...] [--tracks val|bench|train12] [--suites solo race mixed stint]
Prints one summary line per (bot, suite): DNFs, collisions, off-track seconds, track-limit excursions, tows and the
summed finish time of the scored cars. `val` = 60 held-out generated tracks (seeds 200-211); `bench` = the official
21 benchmark tracks (only for final numbers, never for model selection).
"""
import argparse
import os
import sys
from concurrent.futures import ProcessPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(REPO, "tools"))
import bench  # noqa: E402
import plans  # noqa: E402

TEACHER = os.path.join(REPO, "bots", "optimal_line_v3.py")
RIVALS = ["examples/template.py", "examples/apex.py", "examples/v3_template.py", "examples/v2_template.py"]
STINT = {"val": [("classic", 0), ("street", 200), ("technical", 201), ("power", 202), ("flowing", 204), ("mixed", 207)],
         "test": [("classic", 0), ("street", 300), ("technical", 301), ("power", 302), ("flowing", 303), ("mixed", 304)],
         "bench": [("classic", 0), ("street", 13), ("technical", 22), ("power", 11), ("flowing", 14), ("mixed", 25)]}


def tracks_for(name):
    if name == "val":
        return plans.val_tracks(eval_set=True)
    if name == "bench":
        return bench.TRACKS
    if name == "test":      # a second, never-used set (seeds 300-305) for a last check of the finished bot
        return [(t, s) for s in range(300, 306) for t in plans.TYPES]
    if name == "train12":
        return [("classic", 0)] + [(t, 100) for t in plans.TYPES] + [(t, 101) for t in plans.TYPES]
    raise SystemExit("unknown track set " + name)


def run(bot, suite, tracks, laps=None, cars=5, workers=None, stint_tracks=None):
    bot = os.path.abspath(bot)
    jobs = []
    if suite == "stint":
        trs = stint_tracks or tracks[:6]
        laps = laps or 20
    else:
        trs = tracks
        laps = laps or (4 if suite == "solo" else 3)
    rivals = [os.path.join(bench.GAME, r) for r in RIVALS]
    for ttype, seed in trs:
        if suite in ("solo", "stint"):
            jobs.append(("solo", [bot], ttype, seed, laps))
        elif suite == "race":
            jobs.append(("race", [bot] * cars, ttype, seed, laps))
        elif suite == "mixed":
            slots = [bot if k % 2 == 0 else rivals[(k // 2) % len(rivals)] for k in range(8)]
            jobs.append(("mixed", slots, ttype, seed, laps))
    return bench.pmap(bench.job, jobs, workers or os.cpu_count())


def metrics(res):
    m = {"jobs": len(res), "dnf": 0, "coll": 0, "off": 0.0, "exc": 0, "tows": 0, "fin": 0.0, "n_fin": 0, "bad": []}
    for r in res:
        if not r["done"]:
            m["dnf"] += 1
            m["bad"].append(r["track"] + ":DNF")
        m["tows"] += r["tows"]
        for c in r["cars"]:
            if not c.get("cand", True):
                continue
            m["coll"] += c["coll"]
            m["off"] += c["off_s"]
            m["exc"] += c.get("exc", 0)
            if c.get("fin"):
                m["fin"] += c["fin"]
                m["n_fin"] += 1
        if r["errors"]:
            m["bad"].append(r["track"] + ":ERR " + str(list(r["errors"].values())[0])[-120:])
    return m


def line(label, m):
    return "%-34s jobs=%2d dnf=%2d coll=%4d off=%7.1fs exc=%4d tows=%3d fin(n=%d)=%.0f" % (
        label, m["jobs"], m["dnf"], m["coll"], m["off"], m["exc"], m["tows"], m["n_fin"], m["fin"])


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("bots", nargs="+")
    ap.add_argument("--tracks", default="val")
    ap.add_argument("--suites", nargs="+", default=["solo", "race", "mixed", "stint"])
    ap.add_argument("--laps", type=int, default=None)
    ap.add_argument("-v", action="store_true", help="list the bad tracks")
    a = ap.parse_args()
    trs = tracks_for(a.tracks)
    for bot in a.bots:
        for suite in a.suites:
            res = run(bot, suite, trs, a.laps, stint_tracks=STINT.get(a.tracks))
            m = metrics(res)
            print(line("%s/%s/%s" % (os.path.basename(bot), a.tracks, suite), m), flush=True)
            if a.v:
                worst = sorted(res, key=lambda r: -sum(c["off_s"] + 3 * c["coll"] for c in r["cars"] if c.get("cand", True)))[:6]
                print("    worst:", ", ".join("%s(c%d,o%.0f)" % (r["track"], sum(c["coll"] for c in r["cars"] if c.get("cand", True)),
                                                           sum(c["off_s"] for c in r["cars"] if c.get("cand", True))) for r in worst
                                                 if sum(c["off_s"] + c["coll"] for c in r["cars"] if c.get("cand", True)) > 0))
                if m["bad"]:
                    print("    bad:", ", ".join(m["bad"][:12]))
