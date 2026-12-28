#!/usr/bin/env python3
"""Launch-video music for the PITWALL bot: percussion-led metal around a race start, with glitch edits.

  python make_track.py OUTDIR [60] [30]    writes launch_60s.wav and/or launch_30s.wav (48 kHz, 24 bit, stereo)

Drums and guitar are recordings from the sound library that GarageBand installs on a Mac; the amp, bass, engine and
effects are synthesised here. The first run copies the hits it needs to samples.npz next to this file. Apple allows
those recordings in your own music but not passing them on by themselves, so samples.npz must stay out of git.

Needs macOS with GarageBand's sounds, numpy and clang. 150 BPM, guitars tuned down to a low F. A bar is 1.6 s. Riffs
and drum patterns are written as text, one character per 16th note, under "the tune".
"""
import ctypes, os, subprocess, sys, tempfile, wave
import numpy as np

SR = 48000
STEP, BEAT, BAR = 4800, 19200, 76800        # samples in a 16th, a beat, a bar at 150 BPM
TAU = 2 * np.pi
rng = np.random.default_rng(23)

# ------------------------------------------------------------------ sample-by-sample DSP, in C
C_SRC = r"""
#include <math.h>
void svf(const double*x,double*y,const double*fc,double q,long n,int mode){
  double s1=0,s2=0,k=1/q;
  for(long i=0;i<n;i++){double f=fc[i]; if(f>21000)f=21000; if(f<15)f=15;
    double g=tan(M_PI*f/48000.0),a1=1/(1+g*(g+k)),a2=g*a1,a3=g*a2,v3=x[i]-s2;
    double v1=a1*s1+a2*v3,v2=s2+a2*s1+a3*v3; s1=2*v1-s1; s2=2*v2-s2;
    y[i]= mode==0? v2 : mode==1? k*v1 : x[i]-k*v1-v2;}}
void comp(const double*lev,double*g,long n,double thr,double ratio,double att,double rel){
  double e=0; for(long i=0;i<n;i++){double c=lev[i]>e?att:rel; e=c*e+(1-c)*lev[i];
    double db=10*log10(e+1e-12); g[i]= db>thr? pow(10,-(db-thr)*(1-1/ratio)/20):1;}}
void limit(const double*req,double*g,long n,int L,double rel){
  double e=1,sum=L; static double h[4096]; for(int i=0;i<L;i++)h[i]=1; int p=0;
  for(long i=0;i<n;i++){double m=1; for(int j=0;j<=L&&i+j<n;j++) if(req[i+j]<m)m=req[i+j];
    double r=e+(1-e)*rel; e=m<r?m:r; sum+=e-h[p]; h[p]=e; if(++p>=L)p=0; g[i]=sum/L;}}
"""
_d = tempfile.mkdtemp()
open(_d + "/dsp.c", "w").write(C_SRC)
subprocess.run(["clang", "-O3", "-shared", "-fPIC", "-o", _d + "/dsp.dylib", _d + "/dsp.c", "-lm"], check=True)
C = ctypes.CDLL(_d + "/dsp.dylib")
P = lambda a: a.ctypes.data_as(ctypes.POINTER(ctypes.c_double))
D, L_, I_ = ctypes.c_double, ctypes.c_long, ctypes.c_int


def filt(x, fc, q=0.71, mode="lp"):
    if x.ndim == 2:
        return np.stack([filt(c, fc, q, mode) for c in x])
    x = np.ascontiguousarray(x, float)
    fc = np.ascontiguousarray(np.broadcast_to(np.asarray(fc, float), x.shape))
    y = np.empty_like(x)
    C.svf(P(x), P(y), P(fc), D(q), L_(len(x)), I_({"lp": 0, "bp": 1, "hp": 2}[mode]))
    return y


# ------------------------------------------------------------------ building blocks
hz = lambda m: 440.0 * 2 ** ((np.asarray(m, float) - 69) / 12)
T = lambda n: np.arange(n) / SR
sec = lambda s: int(s * SR)
noise = lambda n: rng.uniform(-1, 1, n)


def saw(f, n, ph=None, pw=None):
    dt = np.broadcast_to(np.asarray(f, float) / SR, (n,))
    p0 = (rng.random() if ph is None else ph) + np.cumsum(dt)

    def one(p):
        p = p % 1.0
        y = 2 * p - 1
        m = p < dt
        t = p[m] / dt[m]
        y[m] -= t + t - t * t - 1
        m = p > 1 - dt
        t = (p[m] - 1) / dt[m]
        y[m] -= t * t + t + t + 1
        return y
    return one(p0) if pw is None else one(p0) - one(p0 + pw)


square = lambda f, n, pw=0.5: saw(f, n, pw=pw)


def adsr(gate, a, d, s, r):
    n, g = gate + sec(r), gate
    t = T(n)
    e = np.where(t < a, t / a, s + (1 - s) * np.exp(-(t - a) / max(d, 1e-4)))
    tail = np.clip(1 - (np.arange(n) - g) / max(1, n - g), 0, 1)
    return e * tail ** 1.5


def supersaw(m, n, cents=16, width=0.9):
    spread = np.array([-1, -0.62, -0.23, 0, 0.21, 0.6, 1])
    pans = np.array([-0.9, 0.7, -0.4, 0, 0.45, -0.65, 0.95]) * width
    out = np.zeros((2, n))
    for d, p in zip(spread, pans):
        s = saw(hz(m + d * cents / 100), n) * (0.9 if d == 0 else 0.6)
        out += np.stack([s * np.cos((p + 1) * np.pi / 4), s * np.sin((p + 1) * np.pi / 4)])
    return out / 3


# ------------------------------------------------------------------ recorded hits, from the library GarageBand installs
LIB = "/Library/Application Support/Logic/"
KIT = LIB + "Sampler Instruments/03 Drums & Percussion/04 Drum Kit Designer/Drum Kit Designer/Stereo/SoCal Kit.exs"
STRAT = LIB + "Sampler Instruments/08 Guitars/Vintage Strat.exs"
CACHE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "samples.npz")   # Apple's licence: use in music, never share raw


def read_exs(path):
    """Zones, group names and sample names of a Logic sampler instrument."""
    b, i, zones, groups, files = open(path, "rb").read(), 0, [], [], []
    num = lambda c, o: int.from_bytes(c[o:o + 4], "little", signed=True)
    while i + 84 <= len(b):
        n, kind = num(b, i + 4), b[i + 3] & 15
        c, name = b[i:i + 84 + n], b[i + 20:i + 84].split(b"\0")[0].decode("latin1")
        if kind == 1 and len(c) >= 180:
            zones.append(dict(root=c[85] + int.from_bytes(c[86:87], "little", signed=True) / 100, key=c[90], vel=c[94], soft=c[93],
                              a=num(c, 96), z=num(c, 100), group=num(c, 172), file=num(c, 176)))
        elif kind == 2:
            groups.append(name)
        elif kind == 3:
            files.append(name)
        i += 84 + n
    return zones, groups, files


def read_caf(name):
    hit = next(os.path.join(d, name) for d, _, f in os.walk(LIB + "EXS Factory Samples") if name in f)
    tmp = f"{_d}/{abs(hash(name))}.wav"
    subprocess.run(["afconvert", "-f", "WAVE", "-d", "LEF32", hit, tmp], check=True)
    b, i = open(tmp, "rb").read(), 12
    os.remove(tmp)
    while True:
        k, n = b[i:i + 4], int.from_bytes(b[i + 4:i + 8], "little")
        if k == b"fmt ":
            ch, sr = int.from_bytes(b[i + 10:i + 12], "little"), int.from_bytes(b[i + 12:i + 16], "little")
        if k == b"data":
            return np.frombuffer(b[i + 8:i + 8 + n], "<f4").reshape(-1, ch).T.astype(float), sr
        i += 8 + n + (n & 1)


def cut(x, sr, a, z, seconds):
    """One hit, at 48 kHz, starting exactly on its attack and faded at the end."""
    s = x[:, a:min(z, a + int(seconds * sr) + sr // 10)]
    n = s.shape[1]
    m = int(n * SR / sr)
    s = np.fft.irfft(np.fft.rfft(s, n)[:, : min(n, m) // 2 + 1], m) * m / n
    p = np.abs(s).max(0)
    s = s[:, max(0, int(np.argmax(p > 0.06 * p.max())) - 24):][:, : sec(seconds)]
    f = min(s.shape[1] // 3, sec(0.25))
    s[:, -f:] *= np.linspace(1, 0, f) ** 2
    s[:, :12] *= np.linspace(0, 1, 12)
    return s


def build_bank():
    from concurrent.futures import ThreadPoolExecutor
    out = {}
    zones, _, files = read_exs(KIT)
    gz, groups, gfiles = read_exs(STRAT)
    with ThreadPoolExecutor(7) as ex:
        au = list(ex.map(read_caf, files + gfiles))
    grp = lambda n: read_exs(KIT)[1].index(n)
    want = {"kick": (36, None, 6, 0.45), "snare": (38, None, 6, 0.7), "tom1": (48, None, 4, 0.8), "tom2": (47, None, 4, 0.9), "tom3": (43, None, 4, 1.0),
            "crashL": (49, None, 3, 1.5), "crashR": (57, None, 3, 1.5), "ride": (59, None, 4, 1.2), "hat": (42, grp("AnKit2:HH:o1:Pr"), 5, 0.3),
            "half": (46, grp("AnKit2:HH:o4:Pr"), 5, 0.45), "open": (46, grp("AnKit2:HH:o7:Pr"), 4, 0.9)}
    for name, (key, g, count, length) in want.items():
        zs = [z for z in zones if z["key"] == key and (g is None or z["group"] == g)]
        zs = sorted(zs, key=lambda z: -z["vel"])[:count]
        hits = [cut(*au[z["file"]], z["a"], z["z"], length) for z in zs]
        top = max(np.abs(h).max() for h in hits)
        for i, h in enumerate(hits):
            out[f"{name}/{i}"] = (h / top).astype("f4")
        if name == "snare":
            soft = [z for z in zones if z["key"] == key and 25 < z["vel"] < 75][:4]
            for i, z in enumerate(soft):
                h = cut(*au[z["file"]], z["a"], z["z"], 0.3)
                out[f"ghost/{i}"] = (h / np.abs(h).max()).astype("f4")
    for kind, gs, vel in (("open_g", (0, 1, 2), 127), ("mute_g", (8, 9, 10), 127)):
        for string, g in enumerate(gs):
            for z in gz:
                if z["group"] == g and z["vel"] == vel:
                    h = cut(*au[-1], z["a"], z["z"], 3.6 if kind == "open_g" else 0.9)[0]
                    out[f"{kind}/{string}/{z['root']:.2f}"] = (h / np.sqrt((h[: sec(0.2)] ** 2).mean()) * 0.2).astype("f4")
    np.savez(CACHE, **out)


if not os.path.exists(CACHE):
    build_bank()
BANK = {k: v.astype(float) for k, v in np.load(CACHE).items()}
TAKES = {n: [BANK[k] for k in BANK if k.startswith(n + "/")] for n in {k.split("/")[0] for k in BANK if not k[:5] in ("open_", "mute_")}}
for _n, _f in (("hat", 5500), ("half", 5500), ("open", 5000), ("ride", 3500), ("crashL", 500), ("crashR", 500)):
    TAKES[_n] = [filt(filt(x, _f, 0.7, "hp"), _f, 0.7, "hp") for x in TAKES[_n]]        # no bell-like ringing
_turn = {}


def true_pitch(x, m):
    """What a recorded string really sounds at, near its nominal note m: a hard-picked string starts sharp."""
    x = x[sec(0.01): sec(0.01) + sec(0.35)]
    X = np.abs(np.fft.rfft(x * np.hanning(len(x)), 1 << 19))
    f = np.fft.rfftfreq(1 << 19, 1 / SR)
    off, wt = [], []
    for h in (1, 2, 3, 4, 5):
        q = (f > h * hz(m - 0.6)) & (f < h * hz(m + 0.6))
        off.append(12 * np.log2(f[q][X[q].argmax()] / (h * hz(m))))
        wt.append(X[q].max())
    return m + np.average(off, weights=wt)


STRINGS = {}                                       # (muted?, string) -> [(real pitch, recording)]
for _k in BANK:
    if _k[:5] in ("open_", "mute_"):
        _kind, _s, _m = _k.split("/")
        STRINGS.setdefault((_kind == "mute_g", int(_s)), []).append((true_pitch(BANK[_k], float(_m)), BANK[_k]))


def hit(name, v=1.0):
    """The next recorded take of a drum, so repeated hits are never identical."""
    _turn[name] = _turn.get(name, -1) + 1
    return v * TAKES[name][_turn[name] % len(TAKES[name])]


def retune(x, semis):
    r = 2 ** (semis / 12)
    p = np.arange(int((len(x) - 4) / r)) * r + 1
    i = p.astype(int)
    f = p - i
    a, b, c, d = x[i - 1], x[i], x[i + 1], x[i + 2]
    return b + 0.5 * f * (c - a + f * (2 * a - 5 * b + 4 * c - d + f * (3 * (b - c) + d - a)))


# ---- pitched voices
def pad(notes, gate, c0, c1, v=1.0, att=0.6):
    e = adsr(gate, att, 5, 0.9, 0.25)
    n = len(e)
    x = sum(supersaw(m, n, 20, 1.0) for m in notes) / len(notes) ** 0.6
    return v * filt(filt(x, np.geomspace(c0, c1, n), 0.8), 130, 0.7, "hp") * e


def bass(m, gate, cut=1500, v=1.0):
    e = adsr(gate, 0.002, 0.12, 0.6, 0.015)
    n = len(e)
    x = saw(hz(m), n, 0) + 0.6 * saw(hz(m + 0.08), n, 0.3) + 0.5 * square(hz(m + 12), n)
    x = filt(x, 180 + cut * np.exp(-T(n) / 0.045), 1.5)
    return v * filt(np.tanh(1.6 * x), 60, 0.7, "hp") * e


def sub(m, gate, v=1.0):
    e = adsr(gate, 0.008, 9, 1, 0.03)
    n = len(e)
    p = TAU * hz(m) * T(n)
    return v * (np.sin(p) + 0.16 * np.sin(2 * p)) * e


def growl(m, gate, cycles, v=1.0, vowel=0):
    """FM bass through two moving formants; `cycles` wobbles over the note."""
    n = gate
    u = np.arange(n) / n
    w = 0.5 - 0.5 * np.cos(TAU * cycles * u) if cycles else np.sin(np.pi * u) ** 0.7
    f = hz(m)
    p = TAU * f * T(n)
    x = np.sin(p + (0.8 + 5.5 * w) * np.sin(2 * p) + 1.5 * w * np.sin(3 * p)) + 0.55 * saw(f, n, 0) + 0.35 * saw(f * 1.006, n, 0.4)
    a, b = ((280, 950), (850, 2500)) if not vowel else ((900, 300), (1100, 2900))
    y = 0.45 * filt(x, 380 + 2600 * w, 0.8) + 1.1 * filt(x, a[0] + (a[1] - a[0]) * w, 3.5, "bp") + 0.9 * filt(x, b[0] + (b[1] - b[0]) * w, 4.5, "bp")
    y = np.tanh(2.6 * y)
    hi = filt(y, 1200, 0.7, "hp")
    d = 210
    side = 0.35 * (np.concatenate([np.zeros(d), hi[:-d]]))
    edge = np.clip(np.arange(n) / 150, 0, 1) * np.clip((n - np.arange(n)) / 400, 0, 1)
    y = filt(y, 75, 0.7, "hp")
    return v * np.stack([y + side, y - side]) * edge


# ---- drums: recorded hits, with a synthetic punch under the kick
def mkick(v=1.0):
    n = sec(0.2)
    t = T(n)
    f = 50 + 90 * np.exp(-t / 0.018) + 700 * np.exp(-t / 0.003)
    x = np.tanh(2.4 * np.sin(TAU * np.cumsum(f) / SR) * np.where(t < 0.03, 1, np.exp(-(t - 0.03) / 0.045)))
    x = np.stack([x, x]) * np.clip((n - np.arange(n)) / 900, 0, 1)
    k = hit("kick")
    k = k + 1.3 * filt(filt(k, 2500, 0.7, "hp"), 9000)
    out = np.zeros((2, max(n, k.shape[1])))
    out[:, :n] += 0.62 * x
    out[:, : k.shape[1]] += 0.9 * np.tanh(1.6 * k)
    return v * out


def msnare(v=1.0):
    s = hit("snare")
    s = np.tanh(2.6 * (s + 0.5 * filt(s, 190, 1.0, "bp") + 0.35 * filt(s, 4500, 0.7, "hp")))
    return v * s


def tom(k, v=1.0):
    """k = 1 (high) to 4 (floor)."""
    x = hit(f"tom{min(k, 3)}")
    if k == 4:
        x = np.stack([retune(c, -4) for c in x])
    return v * np.tanh(1.8 * (x + 0.6 * filt(x, 110 if k > 2 else 160, 0.9, "bp")))


crash = lambda v=1.0: v * hit(("crashL", "crashR")[_turn.get("crashL", 0) > _turn.get("crashR", 0)])


# ---- guitars: a recorded electric guitar, plugged straight in; the amp comes afterwards, on the whole track
def guitar(notes, gate, mute=False, v=1.0):
    """Two takes of a power chord (left, right), each from different recordings where possible."""
    rel = sec(0.006 if mute else 0.02)
    n = gate + rel
    out = np.zeros((2, n + 160))
    for side in (0, 1):
        late = int(rng.integers(0, 150))
        for string, m in enumerate(notes):
            near = sorted(STRINGS[mute, min(string, 2)], key=lambda r: abs(r[0] - m))
            pitch, take = near[side % min(2, len(near))]
            x = retune(take, m - pitch + rng.normal(0, 0.03))[:n]
            out[side, late:late + len(x)] += x * np.clip((n - np.arange(len(x))) / rel, 0, 1)
    return v * out / len(notes) ** 0.5


def amp(x):
    """High-gain amp and a 4x12 cabinet. Distorts at 4x the sample rate so no false tones fold back."""
    x = filt(filt(x, 120, 0.7, "hp"), 7500)
    x = x + 1.5 * filt(x, 780, 0.7, "bp")
    n, out = x.shape[1], []
    for c in x:
        m = 1 << int(np.ceil(np.log2(n)))
        X = np.fft.rfft(c, m)
        Y = np.zeros(2 * m + 1, complex)
        Y[: m // 2 + 1] = X
        u = np.fft.irfft(Y, 4 * m) * 4
        u = np.tanh(2.4 * np.tanh(7.0 * u) + 0.22) - np.tanh(0.22)
        out.append(np.fft.irfft(np.fft.rfft(u)[: m // 2 + 1], m)[:n] / 4)
    y = filt(np.stack(out), 82, 0.8, "hp")
    y = y + 0.8 * filt(y, 125, 1.1, "bp") - 0.42 * filt(y, 480, 0.8, "bp") + 1.0 * filt(y, 2300, 0.8, "bp")
    return filt(filt(y, 5000, 0.75), 5600, 0.75)


def wall(root, gate, v=1.0):
    """The unbroken bed of noise and low fifths behind the drops."""
    e = adsr(gate, 0.004, 9, 1, 0.05)
    n = len(e)
    x = sum(supersaw(m, n, 24, 0.75) for m in (root, root + 7, root + 12, root + 19)) / 2
    grit = np.stack([filt(noise(n), 1300, 0.6, "bp") for _ in range(2)])
    x = np.tanh(2.2 * filt(x, 2400, 0.8) * (1 + 1.6 * grit))
    return v * filt(filt(x + 0.9 * filt(x, 2000, 0.8, "bp"), 150, 0.7, "hp"), 6500) * e


# ---- race sounds and effects
def engine(f):
    n = len(f)
    wob = filt(noise(n), 25) * 0.10
    f = f * (1 + wob)
    x = saw(f, n) + 0.7 * saw(f * 0.5, n) + 0.4 * saw(f * 1.5, n) + 0.25 * noise(n)
    x = np.tanh(1.4 * x)
    return 1.1 * filt(x, 850, 1.1, "bp") + 0.45 * filt(x, 3200) + 0.5 * filt(x, 2300, 1.6, "bp") + 0.05 * np.sin(TAU * np.cumsum(6 * f) / SR)


def flyby(before, after, f0=300, way=1):
    """A car passing at 290 km/h, 13 m away: real Doppler shift, distance and panning."""
    t = np.arange(-sec(before), sec(after)) / SR
    v, d = 80.0, 13.0
    r = np.hypot(d, v * t)
    x = engine(f0 / (1 + v * v * t / r / 343))
    x = filt(x, 900 + 9000 * d / r) * (d / r) ** 0.75
    a = (way * v * t / r * 0.9 + 1) * np.pi / 4
    fade = np.clip((t + before) / 0.25, 0, 1) * np.clip((after - t) / 0.8, 0, 1)
    return np.stack([x * np.cos(a), x * np.sin(a)]) * fade


def gears(n, count=8):
    """Up through the gears: rev, shift, rev."""
    out, lo, hi = [], 105.0, 205.0
    g = n // count
    for _ in range(count):
        out.append(np.geomspace(lo, hi, g))
        lo, hi = hi * 0.76, hi * 1.13
    f = np.concatenate(out)
    x = engine(f)
    k = np.arange(len(f)) % g
    x *= np.clip(k / 900, 0, 1) * np.clip((g - k) / 1500, 0.05, 1)
    return np.stack([x, np.concatenate([np.zeros(300), x[:-300]])]) * np.linspace(0.35, 1, len(f)) ** 1.3


def riser(n, v=1.0):
    u = np.linspace(0, 1, n)
    x = np.stack([filt(noise(n), 350 * 28 ** u, 1.3, "bp") for _ in range(2)])
    s = supersaw(53 + 12 * u ** 1.5, n, 25) + supersaw(60 + 12 * u ** 1.5, n, 25)
    return v * (1.3 * x + 0.35 * filt(s, 300 * 22 ** u)) * u ** 2 * np.clip((n - np.arange(n)) / 500, 0, 1)


def impact(v=1.0):
    n = sec(1.7)
    t = T(n)
    x = np.sin(TAU * np.cumsum(34 + 75 * np.exp(-t / 0.12)) / SR) * np.exp(-t / 0.42)
    y = np.stack([filt(noise(n), 2600 * np.exp(-t / 0.35) + 90) for _ in range(2)]) * np.exp(-t / 0.3)
    return v * (np.tanh(1.7 * x) + 0.9 * y) * np.clip((n - np.arange(n)) / 5000, 0, 1)


# ------------------------------------------------------------------ mixer
# level in dB, how much a kick ducks it, reverb and echo sends
BUS = {
    "kick":   (-4.3, 0.00, 0.02, 0.00), "snare": (-3.9, 0.00, 0.17, 0.00), "toms":   (-7.7, 0.00, 0.12, 0.00),
    "cym":    (-8.4, 0.00, 0.05, 0.00), "hats":  (-9.1, 0.00, 0.03, 0.00), "gtr":    (-19.7, 0.12, 0.05, 0.00),
    "radio":  (-21.3, 0.00, 0.10, 0.00), "bass":  (-14.3, 0.35, 0.00, 0.00), "sub":    (-13.9, 0.55, 0.00, 0.00),
    "wall":   (-15.1, 0.40, 0.08, 0.00), "growl": (-13.8, 0.20, 0.04, 0.00), "pad":    (-7.6, 0.00, 0.15, 0.00),
    "fx":     (-15.3, 0.10, 0.18, 0.00), "engine": (-19.0, 0.00, 0.12, 0.00),
}


def kweight(x):
    n = 1 << int(np.ceil(np.log2(x.shape[-1])))
    z = np.exp(-1j * TAU * np.fft.rfftfreq(n))
    h = (1.53512485958697 - 2.69169618940638 * z + 1.19839281085285 * z**2) / (1 - 1.69065929318241 * z + 0.73248077421585 * z**2)
    h = h * (1 - 2 * z + z**2) / (1 - 1.99004745483398 * z + 0.99007225036621 * z**2)
    return np.fft.irfft(np.fft.rfft(x, n) * h, n)[..., : x.shape[-1]]


def lufs(x, blocks=False):
    """Integrated loudness, ITU-R BS.1770 with both gates."""
    c = np.cumsum(np.pad((kweight(x) ** 2).sum(0), (1, 0)))
    s = np.arange(0, x.shape[-1] - 19200, 4800)
    p = (c[s + 19200] - c[s]) / 19200
    db = -0.691 + 10 * np.log10(p + 1e-15)
    if blocks:
        return db
    a = p[db > -70]
    if not len(a):
        return -99.0
    a = a[a > a.mean() * 0.1]
    return -0.691 + 10 * np.log10(a.mean())


def convolve(x, h):
    n = 1 << int(np.ceil(np.log2(x.shape[-1] + h.shape[-1])))
    return np.fft.irfft(np.fft.rfft(x, n) * np.fft.rfft(h, n), n)[:, : x.shape[-1]]


def reverb_ir():
    n = sec(2.6)
    t = T(n)
    w = rng.normal(size=(2, n))
    lo = filt(w, 700) * np.exp(-t / 0.34)
    mid = filt(filt(w, 700, mode="hp"), 4000) * np.exp(-t / 0.30)
    hi = filt(w, 4000, mode="hp") * np.exp(-t / 0.16) * 0.7
    h = filt(lo + mid + hi, 220, mode="hp") * np.clip(t / 0.004, 0, 1)
    h = np.concatenate([np.zeros((2, sec(0.018))), h], 1)
    return h / np.sqrt((h**2).sum(1, keepdims=True))


def oversampled_peak(x):
    n = x.shape[-1]
    m = 1 << int(np.ceil(np.log2(n)))
    X = np.fft.rfft(x, m)
    Y = np.zeros((2, 2 * m + 1), complex)
    Y[:, : m // 2 + 1] = X
    return np.abs(np.fft.irfft(Y, 4 * m) * 4)[:, : 4 * n].max(0).reshape(n, 4).max(1)


class Mix:
    def __init__(self, seconds):
        self.n = sec(seconds)
        self.b = {k: np.zeros((2, self.n + 4 * SR)) for k in BUS}
        self.kicks, self.cues, self.level, self.edits, self.quiet = [], [], [(0, 0.0)], [], []

    def add(self, bus, at, x, g=1.0, pan=0.0):
        at = int(at)
        if x.ndim == 1:
            a = (pan + 1) * np.pi / 4
            x = np.stack([x * np.cos(a), x * np.sin(a)]) * 1.4142
        if at < 0:
            x, at = x[:, -at:], 0
        m = min(x.shape[1], self.b[bus].shape[1] - at)
        self.b[bus][:, at:at + m] += g * x[:, :m]

    def kick(self, at, v=1.0):
        self.add("kick", at, mkick(v))
        self.kicks.append((int(at), v))

    def ride(self, a, b, db0, db1):
        """Fade the whole mix from db0 to db1 between samples a and b, then back to 0 dB."""
        self.level += [(a - 1, 0.0), (a, db0), (b, db1), (b + 1, 0.0)]

    def edit(self, kind, at, length, arg):
        """A glitch on the finished mix: stutter (repeat the first arg samples), chop (on and off every arg samples), stop (tape stop)."""
        self.edits.append((kind, int(at), int(length), int(arg)))

    def cue(self, at, what):
        self.cues.append((at / SR, what))

    def render(self, target=-11.5, ceiling=-1.3, fade=0.6):
        n = self.b["kick"].shape[1]
        duck = np.zeros(n)
        k = np.arange(sec(0.09)) / sec(0.09)
        shape = np.clip(1 - k, 0, 1) ** 1.6
        for at, v in self.kicks:
            m = min(len(shape), n - at)
            duck[at:at + m] = np.maximum(duck[at:at + m], v * shape[:m])
        duck = np.convolve(duck, np.ones(200) / 200, "same")
        dry, rev, echo, self.stems = np.zeros((2, n)), np.zeros((2, n)), np.zeros((2, n)), {}
        for name, (level, dk, r, e) in BUS.items():
            x = self.b[name]
            if not x.any():
                continue
            if name == "gtr":
                x = amp(x)
            if name == "radio":
                x = filt(filt(amp(x), 700, 0.8, "hp"), 1900, 0.8)
            x = x * (1 - dk * duck) * 10 ** (level / 20)
            for a, b in self.quiet if name != "engine" else ():       # the held breath before a drop: only the car is left
                x[:, a:b] *= np.clip(1 - np.arange(b - a) / sec(0.05), 0, 1) ** 2
            self.stems[name] = x
            dry += x
            rev += r * x
            echo += e * x
        echo = filt(filt(echo, 450, mode="hp"), 4200)
        mono, taps = echo.mean(0), np.zeros((2, n))
        for i in range(1, 7):                          # dotted-eighth echo, side to side
            d = 3 * STEP * i
            taps[i % 2, d:] += mono[:-d] * 0.52 ** (i - 1)
            taps[1 - i % 2, d:] += 0.25 * mono[:-d] * 0.52 ** (i - 1)
        wet = convolve(rev + 0.25 * taps, reverb_ir()) * 1.15 + taps
        y = dry + wet * (1 - 0.45 * duck)
        y = y * 10 ** (np.convolve(np.interp(np.arange(n), *zip(*self.level)), np.ones(480) / 480, "same") / 20)
        y = y + 0.38 * filt(y, 5000, mode="hp")        # a little air on top
        for kind, at, ln, arg in self.edits:
            x = y[:, at:at + ln].copy()
            if kind == "stutter":
                one = x[:, :arg] * np.clip(np.minimum(np.arange(arg), arg - np.arange(arg)) / 70, 0, 1)
                x = np.tile(one, ln // arg + 1)[:, :ln]
            elif kind == "chop":
                on = (np.arange(ln) // arg % 2 == 0).astype(float)
                x = x * np.clip(np.convolve(on, np.ones(90) / 90, "same"), 0, 1)
            else:
                u = np.arange(ln) / ln
                x = x[:, ((u - u * u / 2) * ln).astype(int)] * (1 - u) ** 0.5
            f = np.clip(np.minimum(np.arange(ln), ln - np.arange(ln)) / 100, 0, 1)
            y[:, at:at + ln] = y[:, at:at + ln] * (1 - f) + x * f
        low = filt(y, 110)                             # keep the bottom in mono
        y = y - low + low.mean(0)
        y = filt(y, 26, mode="hp")[:, : self.n]
        lev = np.ascontiguousarray((filt(y, 90, mode="hp") ** 2).mean(0))
        g = np.empty(self.n)
        C.comp(P(lev), P(g), L_(self.n), D(-17), D(1.8), D(np.exp(-1 / (0.012 * SR))), D(np.exp(-1 / (0.14 * SR))))
        y = y * g
        tail = np.clip((self.n - np.arange(self.n)) / sec(fade), 0, 1) ** 1.5
        y *= tail
        c = 10 ** (ceiling / 20)
        drive = target - lufs(y)
        for _ in range(5):
            z = y * 10 ** (drive / 20)
            z = np.where(np.abs(z) < 0.7, z, np.sign(z) * (0.7 + 0.5 * np.tanh((np.abs(z) - 0.7) / 0.5)))
            pk = oversampled_peak(z)
            req = np.ascontiguousarray(np.minimum(1, c / np.maximum(pk, 1e-9)))
            C.limit(P(req), P(g), L_(self.n), I_(192), D(1 - np.exp(-1 / (0.09 * SR))))
            z = z * g
            err = target - lufs(z)
            if abs(err) < 0.05:
                break
            drive += err
        self.limited = -20 * np.log10(g.min())
        return z


# ------------------------------------------------------------------ the tune: riffs and drum patterns, one character per 16th
# riffs:  0 = palm-muted low F     F G A B N C D E = power chord (G = G flat, N = B natural, D = D flat, E = E flat)
#         - = let it ring          lower case = the same chord picked again on every 16th         . = silence
CHORD = {"F": 41, "G": 42, "A": 44, "B": 46, "N": 47, "C": 36, "D": 37, "E": 39}
VEL = {"X": 1.0, "x": 0.6, "o": 0.45}
# the groove: half-time, with the snare pushed off the beat (two bars)
KICK = ["X.....x.X..x....", "X..x......X...x."]
SNARE = ["....X.........X.", "......X.....X..."]
GHOST = ["..o....o..o.....", ".o..o....o....o."]
RIFF = ["F-----0-0--0G---", "F--0--N---0---0-", "F-----0-0--0G---", "F--0--N---A---G-",
        "000000F-000000G-", "000000N-0000F-0-", "000000F-000000G-", "0000A-A-0000G-G-"]
BED = "FFFGFFAG"
DJENT = ["0..0..0...0.0...", "0..0..0...N---G-", "0..0..00..0.0000", "G---N---00000000"]
FAST = ["0000F-0000G-00F-", "0000F-0000N-B-A-", "0000F-0000G-00F-", "ggggggggaaaaaaaa",
        "dddddddddddddddd", "eeeeeeeeeeeeeeee", "ccccccccccccC---"]


def riff(mx, at, bars, bus="gtr", v=1.0, low=True):
    s = "".join(bars)
    assert len(s) == 16 * len(bars), bars
    i = 0
    while i < len(s):
        c, j = s[i], i + 1
        while j < len(s) and s[j] == "-":
            j += 1
        q, ln = at + i * STEP, (j - i) * STEP
        if c == "0":
            root, x = 29, guitar((29, 36, 41), int(0.72 * STEP), True, 1.25 * v)
        elif c in ".-":
            i = j
            continue
        else:
            root = CHORD[c.upper()]
            x = guitar((root, root + 7, root + 12), int(ln - 0.05 * STEP), False, v)
        mx.add(bus, q, x)
        if low:
            mx.add("bass", q, bass(root, int(0.75 * STEP) if c == "0" else int(ln - 0.06 * STEP), 2200), v)
        i = j


def low_end(mx, at, roots, v=1.0, bed=1.0):
    """One long sub note per bar, tied over when the root stays, and the wall of sound on top."""
    i = 0
    while i < len(roots):
        j = i + 1
        while j < len(roots) and roots[j] == roots[i]:
            j += 1
        m, n = CHORD[roots[i]], (j - i) * BAR
        mx.add("sub", at + i * BAR, sub(m - 12 if m > 40 else m, n - 900), v)
        if bed:
            mx.add("wall", at + i * BAR, wall(m if m > 40 else m + 12, n - 900), bed)
        i = j


def beat(mx, at, k="", s="", g="", t="", cr="", r="", h="", half="", oh="", v=1.0):
    """One bar of drums: kick, snare, ghost notes, toms, crash, ride, closed / half-open / open hats."""
    for i in range(16):
        q = at + i * STEP
        on = lambda p: VEL.get(p[i], 0) * v if i < len(p) else 0
        if on(k):
            mx.kick(q, on(k))
        if on(s):
            mx.add("snare", q, msnare(), on(s))
        if on(g):
            mx.add("snare", q, hit("ghost"), 0.30 * v)
        if i < len(t) and t[i] in "1234":
            n = int(t[i])
            mx.add("toms", q, tom(n), v * (1 if i % 4 == 0 else 0.8))
        if on(cr):
            mx.add("cym", q, crash(), on(cr))
        if on(r):
            mx.add("cym", q, hit("ride"), 0.55 * on(r))
        for p, name, lv in ((h, "hat", 0.8), (half, "half", 0.8), (oh, "open", 0.9)):
            if on(p):
                mx.add("hats", q, hit(name), lv * on(p))


def reverse_crash(mx, at, g=0.6):
    x = crash()[:, ::-1]
    mx.add("fx", at - x.shape[1], x * np.linspace(0, 1, x.shape[1]) ** 1.5, g)


def roll(mx, a, b, g0=0.2, g1=0.85):
    """Snare roll that doubles in speed twice between samples a and b."""
    t = a
    while t < b - 10:
        u = (t - a) / (b - a)
        mx.add("snare", t, msnare(), g0 + (g1 - g0) * u**1.4)
        t += 2 * STEP if u < 0.4 else STEP if u < 0.85 else STEP // 2


def start_light(mx, at, v):
    """One of the five lights: a deep, short slam."""
    mx.kick(at, 1.0)
    mx.add("toms", at, tom(4), 1.3 * v)
    x = impact()[:, : sec(0.7)]
    mx.add("fx", at, x * np.linspace(1, 0, x.shape[1]) ** 1.5, 1.0 * v)
    mx.add("gtr", at, guitar((29, 36, 41), int(2.6 * STEP), False, 1.2 * v))
    mx.add("sub", at, sub(29, int(2.6 * STEP)), 1.1 * v)
    mx.add("cym", at, crash()[:, : sec(0.35)] * np.linspace(1, 0, sec(0.35)) ** 1.5, 0.7 * v)


def intro(mx, at, bars):
    mx.cue(at, "Intro: low rumble, toms, the riff heard as if over team radio")
    mx.ride(at, at + bars * BAR - 1, -4.5, -3.0)
    riff(mx, at, [RIFF[b % 4] for b in range(bars)], "radio", low=False)
    for b in range(bars):
        beat(mx, at + b * BAR, k="X.........x.....", t=("4..4....4.4.....", "4..4....4..3.44.", "4..4..4.4.4..3..", "4.44..4.4.443322")[b], v=0.6 + 0.12 * b,
             h="" if b < 2 else "..x...x...x...x.")
    mx.add("pad", at, pad((29, 41, 48), bars * BAR, 160, 700, 1.0, 1.2))
    mx.add("sub", at, sub(29, bars * BAR - 2000), 0.6)
    reverse_crash(mx, at + bars * BAR)


def lights(mx, at, bars):
    """Build-up; the last three bars are the start lights: five slams, two beats of nothing, go."""
    mx.cue(at, "Build: toms and chugs")
    first = at + (bars - 3) * BAR
    hold, go = first + 10 * BEAT, at + bars * BAR
    mx.ride(at, hold, -5.0, -2.5)
    mx.add("cym", at, crash(), 0.8)
    pre = bars - 3
    riff(mx, at, ["F-------0.0.G---", "F-----0.0.0.N---"][-pre:] + ["....0.0.....0.0.", "....0.00....0000", "....0000........"])
    kicks = ["X...X...X...X...", "X...X...X...X..."][-pre:] + ["....x.......x...", "....x.x.....x.x.", "....xxxx........"]
    toms = ["4.4.3.4.4.4.3.2.", "4.4.3.4.4.3.2.1."][-pre:] + ["...44.4....44.4.", "...4444.4..44444", "...44444........"]
    for b in range(bars):
        beat(mx, at + b * BAR, k=kicks[b], t=toms[b], half="x.x.x.x.x.x.x.x." if b < pre else "", v=0.75 + 0.25 * b / (bars - 1))
    roll(mx, first, hold, 0.12, 0.8)
    mx.add("fx", at, riser(hold - at), 0.9)
    for i in range(5):
        start_light(mx, first + i * 2 * BEAT, 0.8 + 0.06 * i)
        mx.cue(first + i * 2 * BEAT, f"Start light {i + 1}")
    mx.quiet.append((hold, go - 24))
    mx.cue(hold, "Everything stops, car approaching")
    mx.add("engine", go - sec(0.9), flyby(0.9, 1.8, 310, 1), 1.6)


def drop(mx, at, bars=8, skip=0):
    mx.cue(at, "DROP: lights out, half-time groove and wall of sound, car passes left to right")
    mx.add("fx", at, impact(), 1.4)
    riff(mx, at, RIFF[skip:skip + bars])
    low_end(mx, at, BED[skip:skip + bars])
    for b in range(bars):
        o, n, last = at + b * BAR, b + skip, b % 4 == 3
        k, s = KICK[b % 2], SNARE[b % 2]
        if n >= 4:                                     # same groove, double kick filling every gap
            k = "".join("X" if c == "X" else "x" if s[i] == "." else "." for i, c in enumerate(k))
        beat(mx, o, k=k, s=s, g=GHOST[b % 2] if n < 4 else "", half="x.X.x.X.x.X.x.X." if n < 4 else "", oh="" if n < 4 else "X.x.X.x.X.x.X.x.",
             h=".x.x.x.x.x.x.x.x", cr="X..............." if b % 2 == 0 else "......X.........", r="" if n < 4 else "X...X...X...X...", t="" if not last else ".............344")
        if last:
            mx.edit("stutter", o + 14 * STEP, 2 * STEP, STEP // 2)
        elif b % 4 == 1:
            mx.edit("chop", o + 14 * STEP, 2 * STEP, STEP // 4)
    if bars > 4:
        mx.cue(at + 4 * BAR, "Double kick starts")
        mx.add("fx", at + 4 * BAR, impact(), 0.8)


def breakdown(mx, at, bars=4):
    mx.cue(at, "Drums alone over a low rumble; room for a voice or stats")
    mx.add("cym", at, crash(), 0.9)
    mx.add("fx", at, impact(), 0.9)
    toms = ("4..4..4...4.3...", "4..4..4...4.3.2.", "4.44..4.4.4.3.3.", "4.44.44.4.443322")
    for b in range(bars):
        beat(mx, at + b * BAR, k="X..x..x...X.....", t=toms[b], s="............X...", g="....o..o......o.", h="XxxxXxxxXxxxXxxx", half="..X...X...X...X.", v=0.85)
    low_end(mx, at, "FFFF"[:bars], 0.7, 0)
    mx.add("pad", at, pad((29, 41, 48), bars * BAR - 2500, 220, 520, 1.0, 0.1))
    roll(mx, at + (bars - 1) * BAR + 8 * STEP, at + bars * BAR - 3 * STEP, 0.15, 0.5)
    mx.edit("stop", at + bars * BAR - 3 * STEP, 3 * STEP, 0)


def build(mx, at, bars=4):
    mx.cue(at, "Second build: engine goes up through eight gears")
    go = at + bars * BAR
    hold = go - 2 * BEAT
    mx.ride(at, hold, -5.0, -2.5)
    mx.add("engine", at, gears(hold - at), 1.5)
    mx.add("cym", at, crash(), 0.8)
    riff(mx, at, ["0.......0.......", "0...0...0...0...", "0.0.0.0.0.0.0.0.", "00000000........"])
    for b, (k, t) in enumerate((("X...X...X...X...", "4..4..4.4..4..4."), ("X...X...X...X...", "4.4.3.4.4.4.3.4."),
                                ("X.x.X.x.X.x.X.x.", "4434443444344434"), ("XxxxXxxx........", "44332211........"))):
        beat(mx, at + b * BAR, k=k, t=t, v=0.75 + 0.08 * b)
    roll(mx, at + BAR, hold)
    mx.add("fx", at, riser(hold - at), 1.0)
    mx.quiet.append((hold, go - 24))
    mx.cue(hold, "Everything stops, car approaching")
    mx.add("engine", go - sec(0.9), flyby(0.9, 1.8, 330, -1), 1.6)


def djent(mx, at, bars=4, first_drop=True):
    mx.cue(at, "DROP: breakdown, kick locked to the guitars" + (", car passes right to left" if first_drop else ""))
    mx.add("fx", at, impact(), 1.6)
    pats = DJENT[-bars:]
    riff(mx, at, pats, v=1.3)
    for b, p in enumerate(pats):
        o, last = at + b * BAR, b == bars - 1
        beat(mx, o, k="".join("X" if c not in ".-" else "." for c in p), s="........X......." if not last else "........X...X.XX",
             oh="X...X...X...X...", cr="X.......X......." if b % 2 == 0 else "........X.......", t="" if not last else ".........1122344")
        for i, c in enumerate(p):
            if c not in ".-":
                m = 29 if c == "0" else CHORD[c]
                mx.add("sub", o + i * STEP, sub(m - 12 if m > 40 else m, int((1.6 if c == "0" and p[i + 1:i + 2] == "." else 0.9) * STEP)), 1.0)
        for s, ln in {0: ((4, 2), (13, 3)), 1: ((4, 2), (7, 1)), 2: ((4, 2), (8, 2)), 3: ()}[b + 4 - bars]:
            mx.add("growl", o + s * STEP, growl(41, int(0.95 * ln * STEP), 0 if ln < 3 else 3, 1.0, ln < 3))
        if b % 2 == 0 and not last:
            mx.edit("stutter", o + 13 * STEP, 3 * STEP, STEP // 2)
    reverse_crash(mx, at + bars * BAR)


def finale(mx, at):
    mx.cue(at, "Finale: full speed, double kick, wall of sound")
    mx.add("fx", at, impact(), 1.3)
    n = len(FAST)
    riff(mx, at, FAST)
    low_end(mx, at, "FFFADEC", 1.0, 1.0)
    for b in range(n):
        o = at + b * BAR
        if b < 3:
            beat(mx, o, k="XxxxXxxxXxxxXxxx", s="....X.......X...", oh="X.x.X.x.X.x.X.x.", r="X...X...X...X...", cr="X" if b != 1 else "")
        elif b < 6:                                    # blast beat: kick and snare alternate on 16ths
            beat(mx, o, k="X.x.X.x.X.x.X.x.", s=".x.x.x.x.x.x.x.x", r="X.x.X.x.X.x.X.x.", cr="X.......X.......")
        else:
            beat(mx, o, k="XxxxXxxxXxxxX...", s="X..X..X.........", t="........11223...", cr="X...........X...", oh="....X...X.......")
    mx.edit("stutter", at + 2 * BAR + 14 * STEP, 2 * STEP, STEP // 2)
    mx.cue(at + 3 * BAR, "Blast beat")
    mx.add("fx", at + 3 * BAR, impact(), 0.8)
    mx.add("fx", at + (n - 1) * BAR, riser(BAR), 0.7)
    reverse_crash(mx, at + n * BAR)


def ending(mx, at):
    mx.cue(at, "Final hit: logo / bot name")
    mx.add("fx", at, impact(), 1.8)
    beat(mx, at, k="X", s="X", cr="X", t="4")
    mx.add("cym", at, hit("crashR"), 0.8)
    n = sec(2.1)
    x = guitar((29, 36, 41), n)
    mx.add("gtr", at, x * np.clip(1 - np.arange(x.shape[1]) / sec(1.9), 0, 1), 1.2)
    mx.add("bass", at, bass(29, sec(1.3), 2200) * np.linspace(1, 0, sec(1.3) + sec(0.015)), 0.9)
    mx.add("sub", at, sub(29, sec(1.2)) * np.linspace(1, 0, sec(1.2) + sec(0.03)), 1.0)


def full():
    mx = Mix(60)
    intro(mx, 0, 4)
    lights(mx, 4 * BAR, 5)
    drop(mx, 9 * BAR, 8)
    breakdown(mx, 17 * BAR, 4)
    build(mx, 21 * BAR, 4)
    djent(mx, 25 * BAR, 4)
    finale(mx, 29 * BAR)
    ending(mx, 36 * BAR)
    return mx


def short():
    mx = Mix(30)
    lights(mx, 0, 4)
    drop(mx, 4 * BAR, 4, skip=4)
    djent(mx, 8 * BAR, 2, first_drop=False)
    finale(mx, 10 * BAR)
    ending(mx, 17 * BAR)
    return mx


def write_wav(path, x):
    d = rng.random(x.shape) - rng.random(x.shape)                   # dither
    i = np.clip(np.round(x * 8388607 + d), -8388608, 8388607).astype("<i4").T
    with wave.open(path, "wb") as w:
        w.setnchannels(2), w.setsampwidth(3), w.setframerate(SR)
        w.writeframes(i.copy(order="C").view(np.uint8).reshape(-1, 4)[:, :3].tobytes())


if __name__ == "__main__":
    out = sys.argv[1] if len(sys.argv) > 1 else "."
    os.makedirs(out, exist_ok=True)
    for name, make in (("launch_60s", full), ("launch_30s", short)):
        if sys.argv[2:] and name[7:9] not in sys.argv[2:]:
            continue
        rng = np.random.default_rng(23)
        mx = make()
        y = mx.render()
        write_wav(f"{out}/{name}.wav", y)
        print(f"{name}: {y.shape[1] / SR:.3f} s, {lufs(y):.1f} LUFS, true peak {20 * np.log10(oversampled_peak(y).max()):.2f} dB, most limiting {mx.limited:.1f} dB")
        for t, what in mx.cues:
            print(f"  {int(t // 60)}:{t % 60:05.2f}  {what}")
