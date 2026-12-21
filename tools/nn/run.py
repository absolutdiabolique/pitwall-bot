"""CLI for the NN pipeline's data jobs.

  python tools/nn/run.py teacher --out DIR            # round 0: teacher demonstrations (clean + noisy), many tracks
  python tools/nn/run.py dagger  --student BOT --beta 0.3 --out DIR   # relabel what the student visits
  python tools/nn/run.py smoke                          # one tiny job, prints feature statistics
Needs PITWALL_GAME (see tools/bench.py).
"""
import argparse
import json
import os
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import collect  # noqa: E402
import plans  # noqa: E402


SMOKE_OUT = os.path.join(tempfile.gettempdir(), "pitwall_nn_smoke.npz")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["teacher", "valdata", "dagger", "smoke"])
    ap.add_argument("--out", default=None)
    ap.add_argument("--student", default=plans.NN_BOT)
    ap.add_argument("--beta", type=float, default=0.0)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--stint-n", type=int, default=6, help="dagger: stint tracks per type")
    ap.add_argument("-j", type=int, default=os.cpu_count() or 4)
    a = ap.parse_args()
    if a.cmd == "smoke":
        spec = {"name": "smoke", "kind": "smoke", "track": ["classic", 0], "laps": 1, "spacing": 1.0, "seed": 1, "stride": 3,
                "cars": [{"role": "teacher", "path": collect.TEACHER, "log": True, "noise": 0.1}], "out": SMOKE_OUT}
        import numpy as np
        r = collect.run_job(spec)
        print(json.dumps(r)[:600])
        d = np.load(SMOKE_OUT)
        X, Y = d["X"], d["Y"]
        print("rows", X.shape, "labels", Y.shape, "finite", bool(np.isfinite(X).all()))
        np.set_printoptions(precision=3, suppress=True, linewidth=200)
        print("min", X.min(0)); print("max", X.max(0)); print("std", X.std(0))
        return
    os.makedirs(a.out, exist_ok=True)
    if a.cmd == "teacher":
        specs = plans.teacher_plan(a.out, a.seed)
    elif a.cmd == "valdata":
        specs = plans.val_plan(a.out, a.seed)
    else:
        specs = plans.student_plan(a.out, a.student, a.beta, a.seed, stint_n=a.stint_n)
    print("%d jobs -> %s" % (len(specs), a.out), flush=True)
    res = collect.run_plan(specs, workers=a.j)
    json.dump(res, open(os.path.join(a.out, "results.json"), "w"))
    kinds = {}
    for s, r in zip(specs, res):
        kinds.setdefault(s["kind"], []).append(r)
    for k, rs in kinds.items():
        print(collect.summarize(rs, k))
    errs = [r for r in res if r.get("error") or r.get("errors")]
    print("jobs with errors:", len(errs))
    for r in errs[:5]:
        print("  ", r["track"], r.get("error") or r["errors"])


if __name__ == "__main__":
    main()
