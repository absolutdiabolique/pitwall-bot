"""Job plans for tools/nn/collect.py: which tracks / fields to run to collect training data and to evaluate.

Track seeds: training tracks use seeds 100-129 of each generated type (+ the built-in Classic), held-out validation
tracks use 200-205. The benchmark's own tracks (seeds 11-15, 21-25, 31-35, 41-45) are never used for training or for
model selection - bench.py is only run on them to report final numbers.
"""
import os
import random

from collect import EXAMPLES, REPO, TEACHER

TYPES = ("power", "technical", "street", "flowing", "mixed")
TRAIN_SEEDS = tuple(range(100, 130))
VAL_SEEDS = tuple(range(200, 206))        # validation data / loss
VAL_EVAL_SEEDS = tuple(range(200, 212))   # closed-loop validation rollouts (the extra 6 are never seen in any dataset)
BENCH_SEEDS = (11, 12, 13, 14, 15, 21, 22, 23, 24, 25, 31, 32, 33, 34, 35, 41, 42, 43, 44, 45)
NN_BOT = os.path.join(REPO, "bots", "neural_net_v3.py")


def train_tracks():
    return [("classic", 0)] + [(t, s) for s in TRAIN_SEEDS for t in TYPES]


def val_tracks(eval_set=False):
    return [(t, s) for s in (VAL_EVAL_SEEDS if eval_set else VAL_SEEDS) for t in TYPES]


def stint_tracks(per_type=8):
    return [("classic", 0)] + [(t, s) for s in TRAIN_SEEDS[:per_type] for t in TYPES]


def rain_cell(rng, stint=False):
    """[start_s, duration_s, peak]: from already-wet at the start to a shower arriving mid-race. Peaks 0.4-1.0."""
    if stint:
        return [rng.uniform(60.0, 500.0), rng.uniform(250.0, 900.0), rng.uniform(0.4, 1.0)]
    return [rng.choice((0.0, rng.uniform(0.0, 120.0), rng.uniform(40.0, 200.0))), rng.uniform(200.0, 600.0), rng.uniform(0.4, 1.0)]


def _noise(rng, p_noisy):
    return rng.choice((0.015, 0.03, 0.05)) if rng.random() < p_noisy else 0.0


def teacher_plan(out_dir, seed=0):
    """Round 0: demonstrations from the teacher alone (clean + noise-perturbed), solo / 5-car / mixed / stints."""
    rng = random.Random(seed)
    specs = []

    def add(name, kind, track, laps, cars, spacing=1.0, stride=3, max_stuck_s=60.0, rain=None):
        i = len(specs)
        specs.append({"name": name, "kind": kind, "track": list(track), "laps": laps, "cars": cars, "spacing": spacing,
                      "seed": rng.randrange(10 ** 9), "stride": stride, "max_stuck_s": max_stuck_s, "rain": rain,
                      "out": os.path.join(out_dir, "%04d_%s_%s_%s.npz" % (i, kind, track[0], track[1]))})

    def T(noise=0.0, stride=3):
        return {"role": "teacher", "path": TEACHER, "log": True, "noise": noise, "stride": stride}

    for tr in train_tracks():
        add("solo", "solo", tr, 4, [T()])
        for _ in range(2):
            add("solo_noise", "solo_noise", tr, 3, [T(rng.choice((0.015, 0.03, 0.05)))])
        add("race5", "race5", tr, 3, [T(_noise(rng, 0.4)) for _ in range(5)], spacing=rng.uniform(0.5, 1.6))
        cars = []
        for k in range(8):
            if k % 2 == 0:
                cars.append(T(_noise(rng, 0.3)))
            else:
                cars.append({"role": "other", "path": EXAMPLES[(k // 2) % len(EXAMPLES)], "log": False})
        add("mixed", "mixed", tr, 3, cars, spacing=rng.uniform(0.5, 1.6))
    for tr in stint_tracks():
        add("stint", "stint", tr, 20, [T(_noise(rng, 0.25), stride=6)], stride=6, max_stuck_s=90.0)
    # rain: one scripted cell per job (wet-from-the-start up to a shower mid-race), the bot picks inters/wets itself
    for tr in train_tracks():
        r = rain_cell(rng)
        add("rain_solo", "rain_solo", tr, 5, [T(_noise(rng, 0.3))], rain=r)
        if rng.random() < 0.6:
            add("rain_race5", "rain_race5", tr, 4, [T(_noise(rng, 0.4)) for _ in range(5)], spacing=rng.uniform(0.5, 1.6), rain=rain_cell(rng))
        if rng.random() < 0.4:
            cars = [T(_noise(rng, 0.3)) if k % 2 == 0 else {"role": "other", "path": EXAMPLES[(k // 2) % len(EXAMPLES)], "log": False} for k in range(8)]
            add("rain_mixed", "rain_mixed", tr, 3, cars, spacing=rng.uniform(0.5, 1.6), rain=rain_cell(rng))
    for tr in stint_tracks():
        add("rain_stint", "rain_stint", tr, 20, [T(_noise(rng, 0.2), stride=6)], stride=6, max_stuck_s=90.0, rain=rain_cell(rng, stint=True))
    return specs


def student_plan(out_dir, student, beta, seed=1, tracks=None, stint_n=6):
    """A DAgger round: the student (with probability `beta` per 1-4 s segment replaced by the teacher) drives, every
    visited state is relabelled by the teacher. Solo, student-only 5-car, student + teacher traffic, mixed fields."""
    rng = random.Random(seed)
    specs = []
    tracks = tracks or train_tracks()

    def add(name, kind, track, laps, cars, spacing=1.0, stride=3, max_stuck_s=40.0, rain=None):
        i = len(specs)
        specs.append({"name": name, "kind": kind, "track": list(track), "laps": laps, "cars": cars, "spacing": spacing,
                      "seed": rng.randrange(10 ** 9), "stride": stride, "max_stuck_s": max_stuck_s, "rain": rain,
                      "out": os.path.join(out_dir, "%04d_%s_%s_%s.npz" % (i, kind, track[0], track[1])) if out_dir else None})

    def S(noise=0.0, stride=3):
        return {"role": "student", "path": student, "log": True, "beta": beta, "noise": noise, "stride": stride}

    def Tt(noise=0.0):
        return {"role": "teacher", "path": TEACHER, "log": False, "noise": noise}

    for tr in tracks:
        add("solo", "d_solo", tr, 3, [S(_noise(rng, 0.25))])
        add("race5", "d_race5", tr, 3, [S(_noise(rng, 0.2)) for _ in range(5)], spacing=rng.uniform(0.5, 1.6))
        cars = [S(), Tt(), S(), Tt(), S(), Tt()]
        add("race_mix_teacher", "d_mixT", tr, 3, cars, spacing=rng.uniform(0.5, 1.6))
        cars = []
        for k in range(8):
            if k % 2 == 0:
                cars.append(S(_noise(rng, 0.2)))
            else:
                cars.append({"role": "other", "path": EXAMPLES[(k // 2) % len(EXAMPLES)], "log": False})
        add("mixed", "d_mixed", tr, 3, cars, spacing=rng.uniform(0.5, 1.6))
    for tr in stint_tracks(stint_n):
        add("stint", "d_stint", tr, 14, [S(_noise(rng, 0.15), stride=6)], stride=6, max_stuck_s=60.0)
    for tr in tracks:
        add("rain_solo", "d_rain_solo", tr, 5, [S(_noise(rng, 0.25))], rain=rain_cell(rng))
        if rng.random() < 0.6:
            add("rain_race5", "d_rain_race5", tr, 4, [S(_noise(rng, 0.2)) for _ in range(5)], spacing=rng.uniform(0.5, 1.6), rain=rain_cell(rng))
        if rng.random() < 0.4:
            cars = [S(_noise(rng, 0.2)) if k % 2 == 0 else {"role": "other", "path": EXAMPLES[(k // 2) % len(EXAMPLES)], "log": False} for k in range(8)]
            add("rain_mixed", "d_rain_mixed", tr, 3, cars, spacing=rng.uniform(0.5, 1.6), rain=rain_cell(rng))
    for tr in stint_tracks(stint_n):
        add("rain_stint", "d_rain_stint", tr, 14, [S(_noise(rng, 0.15), stride=6)], stride=6, max_stuck_s=60.0, rain=rain_cell(rng, stint=True))
    return specs


def val_plan(out_dir, seed=7):
    """Teacher demonstrations on the held-out validation tracks - only used to compute validation loss."""
    rng = random.Random(seed)
    specs = []

    def add(kind, track, laps, cars, spacing=1.0, rain=None):
        specs.append({"name": kind, "kind": kind, "track": list(track), "laps": laps, "cars": cars, "spacing": spacing,
                      "seed": rng.randrange(10 ** 9), "stride": 3, "max_stuck_s": 60.0, "rain": rain,
                      "out": os.path.join(out_dir, "%04d_%s_%s_%s.npz" % (len(specs), kind, track[0], track[1]))})

    def T(noise=0.0):
        return {"role": "teacher", "path": TEACHER, "log": True, "noise": noise, "stride": 3}

    for tr in val_tracks():
        add("solo", tr, 3, [T()])
        add("race5", tr, 3, [T() for _ in range(5)], spacing=rng.uniform(0.5, 1.6))
        cars = [T() if k % 2 == 0 else {"role": "other", "path": EXAMPLES[(k // 2) % len(EXAMPLES)], "log": False} for k in range(8)]
        add("mixed", tr, 3, cars, spacing=rng.uniform(0.5, 1.6))
        add("rain_solo", tr, 5, [T()], rain=rain_cell(rng))
    return specs
