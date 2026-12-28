#!/usr/bin/env python3
"""Launch-video music for the PITWALL bot. Everything is synthesised here: no samples, nothing to license.

  python make_track.py OUTDIR [60] [30]    writes launch_60s.wav and/or launch_30s.wav (48 kHz, 24 bit, stereo)

Needs numpy and a C compiler (clang). 150 BPM, guitars tuned down to a low F. A bar is 1.6 s.
Percussion-led metal: riffs and drum patterns are written as text, one character per 16th note, under "the tune".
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
void pluck(double*y,const double*exc,double period,double damp,double bright,long n){
  static double d[8192]; int L=(int)(period-0.5); double fr=period-0.5-L; double last=0,ap=0,apx=0;
  double c=(1-fr)/(1+fr); for(int i=0;i<L;i++) d[i]=exc[i]; int p=0;
  for(long i=0;i<n;i++){double v=d[p]; double lp=bright*v+(1-bright)*last; last=v; lp*=damp;
    double o=c*lp+apx-c*ap; apx=lp; ap=o; d[p]=o; y[i]=v; if(++p>=L)p=0;}}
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


# ---- drums
def metal(n, decay, hp):
    t = T(n)
    f = np.array([2051, 3047, 3719, 4583, 5417, 6997.0])
    out = []
    for k in range(2):
        s = sum(np.sign(np.sin(TAU * q * (1 + 0.004 * k) * t + rng.random() * 6)) for q in f) / 6
        out.append(filt(0.5 * s + 0.8 * noise(n), hp, 0.8, "hp"))
    return np.stack(out) * np.exp(-t / decay)


hat = lambda v=1.0: v * metal(sec(0.07), 0.016, 8500)
ohat = lambda v=1.0: v * metal(sec(0.22), 0.07, 7000)
ride = lambda v=1.0: v * metal(sec(0.4), 0.13, 5200)
crash = lambda v=1.0: v * metal(sec(2.4), 0.62, 3200)


def darbuka(kind, v=1.0):
    n = sec(0.35 if kind == "D" else 0.14)
    t = T(n)
    if kind == "D":
        x = np.sin(TAU * np.cumsum(92 + 60 * np.exp(-t / 0.02)) / SR) * np.exp(-t / 0.11)
        x += 0.2 * filt(noise(n), 700, 1, "bp") * np.exp(-t / 0.01)
    else:
        f = 1150 if kind == "T" else 860
        x = (np.sin(TAU * f * t) + 0.6 * np.sin(TAU * f * 1.59 * t)) * np.exp(-t / 0.018) * 0.5
        x += 0.9 * filt(noise(n), 3200, 0.9, "bp") * np.exp(-t / 0.022)
    return v * x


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


def oud(m, gate, v=1.0):
    n = gate + sec(0.5)
    out = 0
    for det, g in ((0, 1), (0.07, 0.8)):          # two strings per course
        per = SR / hz(m + det)
        exc = filt(noise(4096), 3800)
        exc = exc - 0.8 * np.roll(exc, int(per * 0.18))
        y = np.empty(n)
        C.pluck(P(y), P(np.ascontiguousarray(exc)), D(per), D(0.9945), D(0.62), L_(n))
        out = out + g * y
    out = out + 0.7 * filt(out, 330, 1.5, "bp")
    e = np.where(np.arange(n) < gate, 1, np.exp(-(np.arange(n) - gate) / (0.09 * SR)))
    return v * filt(out, 110, 0.7, "hp") * e * np.clip((n - np.arange(n)) / 900, 0, 1)


# ---- metal drums
def mkick(v=1.0):
    """Short, clicky kick that stays clear at ten hits a second."""
    n = sec(0.2)
    t = T(n)
    f = 52 + 95 * np.exp(-t / 0.018) + 900 * np.exp(-t / 0.003)
    x = np.tanh(2.6 * np.sin(TAU * np.cumsum(f) / SR) * np.where(t < 0.03, 1, np.exp(-(t - 0.03) / 0.045)))
    x += 0.9 * filt(noise(n), 3800, 0.9, "bp") * np.exp(-t / 0.0045)
    return v * x * np.clip((n - np.arange(n)) / 900, 0, 1)


def msnare(v=1.0):
    n = sec(0.42)
    t = T(n)
    p = TAU * np.cumsum(196 + 170 * np.exp(-t / 0.010)) / SR
    body = (np.sin(p) + 0.5 * np.sin(1.69 * p)) * np.exp(-t / 0.075)
    air = np.stack([filt(noise(n), 1700, 0.7, "hp") for _ in range(2)]) * (np.exp(-t / 0.105) + 1.2 * np.exp(-t / 0.006))
    return v * np.tanh(1.9 * (0.85 * body + 0.6 * air))


def tom(k, v=1.0):
    """k = 1 (high) to 4 (floor)."""
    f0, d = ((212, 0.12), (160, 0.15), (121, 0.19), (86, 0.25))[k - 1]
    n = sec(4 * d)
    t = T(n)
    x = np.sin(TAU * np.cumsum(f0 * (1 + 0.65 * np.exp(-t / 0.028))) / SR) * np.exp(-t / d)
    x = np.tanh(2.0 * x) + 0.5 * filt(noise(n), 2600, 0.8, "bp") * np.exp(-t / 0.008)
    return v * x * np.clip((n - np.arange(n)) / 1500, 0, 1)


china = lambda v=1.0: v * np.tanh(2.2 * metal(sec(0.9), 0.20, 1900))


def anvil(v=1.0, f0=523.0):
    """A struck steel bar: the overtones of a free bar, each dying at its own speed."""
    n = sec(0.9)
    t = T(n)
    ch = []
    for k in (1.0, 1.006):
        x = sum(a * np.sin(TAU * f0 * k * r * t + r) * np.exp(-t / d) for r, a, d in
                ((1, 0.5, 0.20), (2.756, 0.65, 0.20), (5.404, 0.8, 0.12), (8.933, 0.5, 0.06), (13.34, 0.3, 0.03)))
        ch.append(x + 1.5 * filt(noise(n), 5200, 0.8, "bp") * np.exp(-t / 0.004))
    return v * np.stack(ch) * np.clip((n - np.arange(n)) / 3000, 0, 1)


# ---- guitars: plucked strings, recorded dry; the amp comes afterwards, on the whole track
def guitar(notes, gate, mute=False, v=1.0):
    """Two takes of a power chord (left, right), each with its own pick noise, tuning and timing."""
    rel = sec(0.006 if mute else 0.02)
    n = gate + rel
    out = np.zeros((2, n + 160))
    tau, bright = (0.045, 0.56) if mute else (1.7, 0.70)
    for side in (0, 1):
        late = int(rng.integers(0, 150))
        for m in notes:
            per = SR / hz(m + rng.normal(0, 0.03))
            exc = filt(noise(4096), 2600 if mute else 5200)
            exc = exc - 0.85 * np.roll(exc, int(per * 0.13))
            exc -= exc[: int(per)].mean()
            y = np.empty(n)
            C.pluck(P(y), P(np.ascontiguousarray(exc)), D(per), D(np.exp(-per / SR / tau)), D(bright), L_(n))
            out[side, late:late + n] += y * np.clip((n - np.arange(n)) / rel, 0, 1) * np.clip(np.arange(n) / 20, 0, 1)
    return v * filt(out, 45, mode="hp") / len(notes) ** 0.5


def squeal(m, gate, v=1.0):
    """Pinch harmonic with wide vibrato."""
    t = T(gate)
    f = hz(m - 1.5 * np.exp(-t / 0.04) + 0.45 * np.sin(TAU * 6 * t) * np.clip(t / 0.12, 0, 1))
    x = saw(f, gate) * np.clip(t / 0.01, 0, 1) * np.clip((gate - np.arange(gate)) / 2500, 0, 1)
    return v * np.stack([x, np.roll(x, 90)])


def amp(x):
    """High-gain amp and a 4x12 cabinet. Distorts at 4x the sample rate so no false tones fold back."""
    x = filt(filt(x, 95, 0.7, "hp"), 9000)
    x = x + 1.6 * filt(x, 780, 0.7, "bp")
    n, out = x.shape[1], []
    for c in x:
        m = 1 << int(np.ceil(np.log2(n)))
        X = np.fft.rfft(c, m)
        Y = np.zeros(2 * m + 1, complex)
        Y[: m // 2 + 1] = X
        u = np.fft.irfft(Y, 4 * m) * 4
        u = np.tanh(2.4 * np.tanh(6.5 * u) + 0.22) - np.tanh(0.22)
        out.append(np.fft.irfft(np.fft.rfft(u)[: m // 2 + 1], m)[:n] / 4)
    y = filt(np.stack(out), 82, 0.8, "hp")
    y = y + 0.8 * filt(y, 125, 1.1, "bp") - 0.42 * filt(y, 480, 0.8, "bp") + 0.75 * filt(y, 2700, 1.0, "bp")
    return filt(filt(y, 5000, 0.75), 5600, 0.75)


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


def beep(m, dur, v=1.0):
    n = sec(dur)
    p = TAU * hz(m) * T(n)
    return v * (np.sin(p) + 0.28 * np.sin(3 * p) + 0.1 * np.sin(5 * p)) * np.clip(np.arange(n) / 200, 0, 1) * np.clip((n - np.arange(n)) / 1800, 0, 1)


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
    "kick":   (-9.2, 0.00, 0.02, 0.00), "snare": (-8.9, 0.00, 0.16, 0.00), "toms":   (-13.3, 0.00, 0.12, 0.00),
    "cym":    (-20.3, 0.00, 0.05, 0.00), "hats":  (-15.6, 0.00, 0.03, 0.00), "anvil":  (-16.1, 0.00, 0.16, 0.10),
    "perc":   (-4.6, 0.00, 0.14, 0.04), "gtr":   (-21.1, 0.12, 0.05, 0.00), "radio":  (-25.2, 0.00, 0.10, 0.00),
    "bass":   (-13.4, 0.35, 0.00, 0.00), "sub":   (-14.8, 0.60, 0.00, 0.00), "growl":  (-13.8, 0.20, 0.04, 0.00),
    "oud":    (-12.4, 0.00, 0.12, 0.06), "pad":   (-8.0, 0.00, 0.15, 0.00), "fx":     (-14.3, 0.10, 0.18, 0.00),
    "engine": (-19.0, 0.00, 0.12, 0.00), "beep":  (-14.8, 0.00, 0.16, 0.06),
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
        self.kicks, self.cues, self.level = [], [], [(0, 0.0)]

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
VEL = {"X": 1.0, "x": 0.78, "o": 0.5}
RIFF = ["00F-00G-00F-0GA-", "00F-00G-00N-B-A-", "00F-00G-00F-0GA-", "0000G---0000N---",
        "000000F-000000G-", "000000F-0000N-B-", "000000F-000000G-", "G---N---0000A-G-"]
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
            root, x = 29, guitar((29, 36, 41), int(0.66 * STEP), True, 1.25 * v)
        elif c in ".-":
            i = j
            continue
        else:
            root = CHORD[c.upper()]
            x = guitar((root, root + 7, root + 12), int(ln - 0.05 * STEP), False, v)
        mx.add(bus, q, x)
        if low:
            gate = int(0.70 * STEP) if c == "0" else int(ln - 0.06 * STEP)
            mx.add("bass", q, bass(root, gate, 2600), v)
            mx.add("sub", q, sub(root if root < 36 else root - 12 if root > 40 else root, gate - 300), v)
        i = j


def beat(mx, at, k="", s="", t="", ch="", cr="", r="", h="", oh="", a="", v=1.0):
    """One bar of drums: kick, snare, toms, china, crash, ride, hats, anvil."""
    for i in range(16):
        q = at + i * STEP
        on = lambda p: VEL.get(p[i], 0) * v if i < len(p) else 0
        if on(k):
            mx.kick(q, on(k))
        if on(s):
            mx.add("snare", q, msnare(), on(s))
        if i < len(t) and t[i] in "1234":
            n = int(t[i])
            mx.add("toms", q, tom(n), v * (1 if i % 4 == 0 else 0.8), (-0.6, -0.2, 0.25, 0.55)[n - 1])
        if on(ch):
            mx.add("cym", q, china(), 0.8 * on(ch), 0.0)
        if on(cr):
            mx.add("cym", q, crash(), on(cr))
        if on(r):
            mx.add("cym", q, ride(), 0.7 * on(r))
        if on(h):
            mx.add("hats", q, hat(), on(h), 0.3)
        if on(oh):
            mx.add("hats", q, ohat(), on(oh), 0.3)
        if on(a):
            mx.add("anvil", q, anvil(1.0, (523, 440)[i % 8 > 3]), on(a), 0.35 if i % 8 > 3 else -0.35)


def hand_drums(mx, at, pattern, v=1.0):
    for i, c in enumerate(pattern):
        if c != ".":
            mx.add("perc", at + i * STEP, darbuka(c.upper()), v * {"D": 1.0, "T": 0.8, "k": 0.45}[c], {"D": 0, "T": 0.3, "k": -0.35}[c])


def reverse_crash(mx, at, g=0.5):
    x = crash()[:, : sec(1.5)][:, ::-1] * np.linspace(0, 1, sec(1.5)) ** 1.5
    mx.add("fx", at - x.shape[1], x, g)


def roll(mx, a, b, g0=0.2, g1=0.85):
    """Snare roll that doubles in speed twice between samples a and b."""
    t = a
    while t < b - 10:
        u = (t - a) / (b - a)
        mx.add("snare", t, msnare(), g0 + (g1 - g0) * u**1.4)
        t += 2 * STEP if u < 0.4 else STEP if u < 0.85 else STEP // 2


def intro(mx, at, bars):
    mx.cue(at, "Intro: toms, hand drums and steel; the riff heard as if over team radio")
    mx.ride(at, at + bars * BAR - 1, -4.0, -3.0)
    riff(mx, at, RIFF[:bars], "radio", low=False)
    for b in range(bars):
        o, v = at + b * BAR, 0.55 + 0.12 * b
        beat(mx, o, k="X.....x.........", t=("4..4..4.4..4.3..", "4..4..4.4..3.2.1")[b % 2], a=("X.........o.....", "X.........o...x.")[b % 2], v=v)
        hand_drums(mx, o, "D.kkT.k.D.kkT.kk", 0.5 + 0.12 * b)
        if b >= 2:
            beat(mx, o, h="o.x.o.x.o.x.o.x.")
    mx.add("pad", at, pad((29, 41, 48), bars * BAR, 200, 800, 1.0, 1.2))
    mx.add("sub", at, sub(29, bars * BAR - 2000), 0.5)
    reverse_crash(mx, at + bars * BAR)


def lights(mx, at, bars):
    """Build-up; the last three bars are the start lights: five beeps, two beats of nothing, go."""
    mx.cue(at, "Build: toms and chugs")
    first = at + (bars - 3) * BAR
    hold, go = first + 10 * BEAT, at + bars * BAR
    mx.ride(at, hold, -5.5, -2.5)
    mx.add("cym", at, crash(), 0.8)
    riff(mx, at, ["F-------00G-----", "F-------00N-----", "0.0.0.0.0.0.0.0.", "000.000.000.000.", "00000000........"][-bars:])
    kicks = ["X...X...X...X...", "X...X...X...X...", "X.x.X.x.X.x.X.x.", "X.xxX.xxX.xxX.xx", "XxxxXxxx........"][-bars:]
    toms = ["4.4.3.4.4.4.3.2.", "4.4.3.4.4.3.2.1.", "4434443444344434", "4434433422332211", "44332211........"][-bars:]
    for b in range(bars):
        beat(mx, at + b * BAR, k=kicks[b], t=toms[b], a="x.......x......." if b < bars - 1 else "x...x...", v=0.7 + 0.3 * b / (bars - 1))
    roll(mx, first, hold)
    mx.add("fx", at, riser(hold - at), 0.9)
    for i in range(5):
        mx.add("beep", first + i * 2 * BEAT, beep(84, 0.24))
        mx.cue(first + i * 2 * BEAT, f"Start light {i + 1}")
    mx.cue(hold, "Everything stops, car approaching")
    mx.add("engine", go - sec(1.0), flyby(1.0, 1.8, 310, 1), 1.7)
    mx.add("beep", go, beep(89, 0.5), 0.7)


def drop(mx, at, bars=8, skip=0):
    mx.cue(at, "DROP: lights out, riff and drums, car passes left to right")
    mx.add("fx", at, impact(), 1.3)
    riffs = RIFF[skip:skip + bars]
    riff(mx, at, riffs)
    for b, r in enumerate(riffs):
        o, n = at + b * BAR, b + skip
        fill = b % 4 == 3
        if n < 4:                                      # kick locked to the palm mutes
            k = "".join("X" if c == "0" and i % 2 == 0 or i % 8 == 0 else "x" if c == "0" else "." for i, c in enumerate(r))
            beat(mx, o, k=k, s="....X.......X..." if not fill else "....X...X.......", oh="X.x.X.x.X.x.X.x.",
                 cr="X..............." if b % 2 == 0 else "", a="..........x....." if b % 2 else "", t="" if not fill else "..........112234")
        else:                                          # double kick all the way
            beat(mx, o, k="XxxxXxxxXxxxXxxx", s="....X.......X..." if not fill else "....X...X.X.....", ch="X...X...X...X..." if not fill else "X...X...........",
                 r="..x...x...x...x.", a="....o.......x...", cr="X" if b % 4 == 0 else "", t="" if not fill else "...........12344")
        if fill:
            mx.add("gtr", o + 4 * STEP, squeal(84, 4 * STEP), 0.10)
    if bars > 4:
        mx.cue(at + 4 * BAR, "Double kick starts")
        mx.add("fx", at + 4 * BAR, impact(), 0.7)


def breakdown(mx, at, bars=4):
    mx.cue(at, "Drums alone: hand drums, toms, steel; room for a voice or stats")
    mx.add("cym", at, crash(), 0.8)
    mx.add("fx", at, impact(), 0.8)
    hand = ("D.T.k.T.D.kkT.k.", "D.T.k.T.D.k.TkTk", "DkT.kkT.D.kkT.kk", "DkTkkkTkDkTkTkTk")
    toms = ("4.....4...4.....", "4.....4...3.2.1.", "4..4..4.4..4....", "4..4..3.44332211")
    steel = ("....x.......x...", "....x.......x.o.", "....x..o....x...", "....x..o....x.xx")
    strum = "0..0..1.0..0.1.."                         # muted oud, used as a drum: two notes only
    for b in range(bars):
        o = at + b * BAR
        hand_drums(mx, o, hand[b], 0.9 + 0.05 * b)
        beat(mx, o, k="X.........x.....", t=toms[b], a=steel[b], h="..o...o...o...o.", v=0.85)
        for i, c in enumerate(strum):
            if c != ".":
                mx.add("oud", o + i * STEP, oud(41 + int(c), int(0.7 * STEP)), 0.8)
        mx.add("sub", o, sub(29, BAR - 2500), 0.6)
        mx.add("pad", o, pad((29, 41, 48), BAR - 2500, 300 + 80 * b, 420 + 100 * b, 0.8, 0.1))
    roll(mx, at + 3 * BAR + 8 * STEP, at + bars * BAR, 0.15, 0.5)
    reverse_crash(mx, at + bars * BAR, 0.4)


def build(mx, at, bars=4):
    mx.cue(at, "Second build: engine goes up through eight gears")
    go = at + bars * BAR
    hold = go - 2 * BEAT
    mx.ride(at, hold, -5.5, -2.5)
    mx.add("engine", at, gears(hold - at), 1.5)
    mx.add("cym", at, crash(), 0.7)
    riff(mx, at, ["0.......0.......", "0...0...0...0...", "0.0.0.0.0.0.0.0.", "00000000........"])
    for b, (k, t) in enumerate((("X...X...X...X...", "4..4..4.4..4..4."), ("X...X...X...X...", "4.4.3.4.4.4.3.4."),
                                ("X.x.X.x.X.x.X.x.", "4434443444344434"), ("XxxxXxxx........", "44332211........"))):
        beat(mx, at + b * BAR, k=k, t=t, a="x.......x......." if b < 3 else "x...x...", v=0.75 + 0.08 * b)
    roll(mx, at + BAR, hold)
    mx.add("fx", at, riser(hold - at), 1.0)
    mx.cue(hold, "Everything stops, car approaching")
    mx.add("engine", go - sec(1.0), flyby(1.0, 1.8, 330, -1), 1.7)
    for i in (2, 4, 6):                                # stick count-in
        mx.add("anvil", hold + i * STEP, anvil(1, 880)[:, : sec(0.12)] * np.linspace(1, 0, sec(0.12)), 0.5)


def djent(mx, at, bars=4, first_drop=True):
    mx.cue(at, "DROP: half-time breakdown, kick locked to the guitars" + (", car passes right to left" if first_drop else ""))
    mx.add("fx", at, impact(), 1.5)
    pats = DJENT[-bars:]
    riff(mx, at, pats, v=1.3)
    for b, p in enumerate(pats):
        o, last = at + b * BAR, b == bars - 1
        beat(mx, o, k="".join("X" if c not in ".-" else "." for c in p), s="........X......." if not last else "........X...X.XX",
             ch="X...X...X...X...", cr="X" if b == 0 else "", a="...x..o......x.." if b % 2 == 0 else "...x......o.....", t="" if not last else ".........1122344")
        mx.add("snare", o + 8 * STEP, msnare(), 0.35)
        for s, ln in {0: ((4, 2), (13, 3)), 1: ((4, 2), (7, 1)), 2: ((4, 2), (8, 2)), 3: ()}[b + 4 - bars]:
            mx.add("growl", o + s * STEP, growl(41, int(0.95 * ln * STEP), 0 if ln < 3 else 3, 1.0, ln < 3))
    mx.add("gtr", at + (bars - 1) * BAR + 4 * STEP, squeal(83, 4 * STEP), 0.10)
    reverse_crash(mx, at + bars * BAR)


def finale(mx, at):
    mx.cue(at, "Finale: full speed, double kick")
    mx.add("fx", at, impact(), 1.2)
    n = len(FAST)
    riff(mx, at, FAST)
    for b in range(n):
        o = at + b * BAR
        if b < 3:
            beat(mx, o, k="XxxxXxxxXxxxXxxx", s="....X.......X...", ch="X...X...X...X...", r="..x...x...x...x.", cr="X" if b == 0 else "", a="..........x.....")
        elif b < 6:                                    # blast beat: kick and snare alternate on 16ths
            beat(mx, o, k="X.x.X.x.X.x.X.x.", s=".x.x.x.x.x.x.x.x", r="X.x.X.x.X.x.X.x.", cr="X.......X.......", a="x.......x.......")
        else:
            beat(mx, o, k="XxxxXxxxXxxxX...", s="X..X..X.........", t="........11223...", cr="X...........X...", ch="....X...X.......", a="............X...")
        if b in (0, 1, 2):
            hand_drums(mx, o, "..T.k.T...kkT.k.", 0.35)
    mx.cue(at + 3 * BAR, "Blast beat")
    mx.add("fx", at + 3 * BAR, impact(), 0.7)
    mx.add("fx", at + (n - 1) * BAR, riser(BAR), 0.7)
    reverse_crash(mx, at + n * BAR)


def ending(mx, at):
    mx.cue(at, "Final hit: logo / bot name")
    mx.add("fx", at, impact(), 1.8)
    beat(mx, at, k="X", s="X", ch="X", cr="X", a="o", t="4")
    n = sec(2.1)
    mx.add("gtr", at, guitar((29, 36, 41, 48), n) * np.clip((n + sec(0.02) + 160 - np.arange(n + sec(0.02) + 160)) / sec(1.6), 0, 1), 1.2)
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
