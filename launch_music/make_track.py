#!/usr/bin/env python3
"""Launch-video music for the PITWALL bot. Everything is synthesised here: no samples, nothing to license.

  python make_track.py OUTDIR [60] [30]    writes launch_60s.wav and/or launch_30s.wav (48 kHz, 24 bit, stereo)

Needs numpy and a C compiler (clang). 150 BPM, F minor with an Egyptian (Hijaz) colour. A bar is 1.6 s.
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
def kick(v=1.0, muffled=False):
    n = sec(0.34)
    t = T(n)
    f = 49 + 120 * np.exp(-t / 0.026) + (0 if muffled else 420 * np.exp(-t / 0.005))
    x = np.sin(TAU * np.cumsum(f) / SR) * np.where(t < 0.05, 1, np.exp(-(t - 0.05) / 0.085))
    x = np.tanh((1.2 if muffled else 2.4) * x)
    if not muffled:
        x += 0.25 * filt(noise(n), 3500, 0.7, "hp") * np.exp(-t / 0.004)
    return v * x * np.clip((n - np.arange(n)) / 900, 0, 1)


def clap(v=1.0):
    n = sec(0.32)
    t = T(n)
    e = sum(np.where(t >= o, np.exp(-(t - o) / 0.006), 0) for o in (0, 0.011, 0.021)) * 0.7
    e = e + np.where(t >= 0.03, np.exp(-(t - 0.03) / 0.075), 0)
    x = np.stack([filt(noise(n), 1500, 0.9, "bp") + 0.35 * filt(noise(n), 5000, 0.7, "hp") for _ in range(2)])
    return v * x * e


def snare(v=1.0, big=False):
    n = sec(0.45 if big else 0.2)
    t = T(n)
    body = np.sin(TAU * np.cumsum(185 + 130 * np.exp(-t / 0.012)) / SR) * np.exp(-t / (0.09 if big else 0.05))
    air = np.stack([filt(noise(n), 1800, 0.7, "hp") for _ in range(2)]) * np.exp(-t / (0.12 if big else 0.055))
    return v * np.tanh(1.5 * (0.9 * body + 0.55 * air))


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
def stab(notes, gate, cut=5000, v=1.0, cents=16, rel=0.06):
    e = adsr(gate, 0.003, 0.25, 0.65, rel)
    n = len(e)
    x = sum(supersaw(m, n, cents) for m in notes) / len(notes) ** 0.6
    x = filt(x, 500 + cut * np.exp(-T(n) / 0.16) + 0.35 * cut, 0.9)
    return v * filt(x, 170, 0.7, "hp") * e


def strings(m, gate, v=1.0):
    e = adsr(gate, 0.012, 0.12, 0.35, 0.09)
    n = len(e)
    x = supersaw(m, n, 11) + 0.5 * supersaw(m + 12, n, 9)
    return v * filt(filt(x, 3400 * (0.5 + 0.5 * e), 0.8), 200, 0.7, "hp") * e


def pad(notes, gate, c0, c1, v=1.0, att=0.6):
    e = adsr(gate, att, 5, 0.9, 0.25)
    n = len(e)
    x = sum(supersaw(m, n, 20, 1.0) for m in notes) / len(notes) ** 0.6
    return v * filt(filt(x, np.geomspace(c0, c1, n), 0.8), 130, 0.7, "hp") * e


def lead(m, gate, v=1.0, rich=False, prev=None):
    e = adsr(gate, 0.004, 0.3, 0.7, 0.07)
    n = len(e)
    t = T(n)
    mm = m + 0.12 * np.sin(TAU * 5.6 * t) * np.clip((t - 0.16) / 0.15, 0, 1)
    if prev is not None:
        mm = mm + (prev - m) * np.exp(-t / 0.012)
    c = 0.55 * square(hz(mm), n, 0.36) + 0.5 * saw(hz(mm + 0.06), n) + 0.5 * saw(hz(mm - 0.06), n)
    x = np.stack([c, c])
    if rich:
        w = [saw(hz(mm + d), n) for d in (-0.14, 0.15)]
        o = 0.35 * square(hz(mm - 12), n, 0.5)
        x = x + 0.6 * np.stack([w[0] + 0.3 * w[1], w[1] + 0.3 * w[0]]) + o
    x = filt(x, (3800 if not rich else 5200) + 4500 * np.exp(-t / 0.05), 0.8)
    return v * filt(np.tanh(0.8 * x), 280, 0.7, "hp") * e


def arp(m, cut, v=1.0):
    n = sec(0.24)
    t = T(n)
    x = 0.6 * square(hz(m), n, 0.25) + 0.5 * saw(hz(m + 0.05), n)
    return v * filt(x, 260 + cut * np.exp(-t / 0.05), 1.6) * np.exp(-t / 0.085) * np.clip(t / 0.002, 0, 1) * np.clip((n - np.arange(n)) / 600, 0, 1)


def chip(m, gate, v=1.0):
    return v * square(hz(m), gate, 0.25) * np.clip((gate - np.arange(gate)) / 200, 0, 1) * np.clip(np.arange(gate) / 60, 0, 1)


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


def laser(gate, v=1.0, up=False):
    f = np.geomspace(3200, 160, gate)
    x = square(f[::-1] if up else f, gate, 0.4)
    return v * filt(x, 6000) * np.clip((gate - np.arange(gate)) / 600, 0, 1)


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
    "kick":   (-8.8, 0.00, 0.00, 0.00), "drum":  (-9.7, 0.00, 0.10, 0.00), "hats":   (-13.5, 0.15, 0.03, 0.00),
    "perc":   (-2.7, 0.00, 0.14, 0.04), "bass":  (-12.8, 0.85, 0.00, 0.00), "sub":    (-14.8, 0.95, 0.00, 0.00),
    "chord":  (-4.8, 0.70, 0.16, 0.00), "arp":   (-17.9, 0.45, 0.14, 0.22), "lead":   (-13.2, 0.28, 0.13, 0.16),
    "oud":    (-9.1, 0.00, 0.20, 0.14), "str":   (-4.5, 0.25, 0.22, 0.00), "pad":    (-11.0, 0.60, 0.25, 0.00),
    "growl":  (-11.9, 0.55, 0.04, 0.00), "chip":  (-19.0, 0.20, 0.10, 0.15), "fx":     (-15.0, 0.20, 0.22, 0.00),
    "engine": (-17.3, 0.10, 0.12, 0.00), "beep":  (-15.9, 0.00, 0.20, 0.10),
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

    def kick(self, at, v=1.0, muffled=False):
        self.add("kick", at, kick(v, muffled))
        self.kicks.append((int(at), v * (0.5 if muffled else 1)))

    def ride(self, a, b, db0, db1):
        """Fade the whole mix from db0 to db1 between samples a and b, then back to 0 dB."""
        self.level += [(a - 1, 0.0), (a, db0), (b, db1), (b + 1, 0.0)]

    def cue(self, at, what):
        self.cues.append((at / SR, what))

    def render(self, target=-12.5, ceiling=-1.3, fade=0.6):
        n = self.b["kick"].shape[1]
        duck = np.zeros(n)
        k = np.arange(sec(0.30)) / sec(0.30)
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


# ------------------------------------------------------------------ the tune
CH = {  # chord -> bass root, voicing
    "Fm": (29, (53, 60, 65, 68, 72)), "Db": (37, (53, 61, 65, 68, 73)), "Eb": (39, (55, 58, 63, 67, 70)),
    "Ab": (32, (51, 60, 63, 68, 72)), "Gb": (30, (54, 58, 61, 66, 70)), "C": (36, (52, 58, 60, 67, 72)),
    "F5": (29, (53, 60, 65, 72)),
}
HOOK_1 = [  # (note, sixteenths) for each bar
    [(77, 3), (72, 3), (77, 2), (80, 3), (79, 3), (77, 2)],
    [(77, 3), (79, 3), (80, 2), (84, 4), (82, 2), (80, 2)],
    [(80, 3), (77, 3), (80, 2), (82, 3), (80, 3), (77, 2)],
    [(79, 3), (80, 3), (79, 2), (75, 4), (72, 2), (75, 2)],
    [(77, 3), (72, 3), (77, 2), (80, 3), (79, 3), (77, 2)],
    [(77, 3), (79, 3), (80, 2), (84, 4), (82, 2), (80, 2)],
    [(82, 3), (78, 3), (82, 2), (85, 4), (84, 2), (82, 2)],
    [(84, 3), (79, 3), (76, 2), (79, 2), (82, 2), (84, 4)],
]
HOOK_2 = [
    [(84, 3), (80, 3), (77, 2), (84, 4), (82, 2), (80, 2)],
    [(82, 3), (80, 3), (77, 2), (80, 6), (77, 2)],
    [(84, 3), (82, 3), (80, 2), (75, 4), (80, 2), (84, 2)],
    [(82, 3), (79, 3), (75, 2), (82, 6), (84, 2)],
    [(85, 3), (84, 3), (80, 2), (85, 4), (84, 2), (80, 2)],
    [(87, 3), (85, 3), (82, 2), (79, 4), (82, 2), (87, 2)],
    [(84, 3), (85, 3), (84, 2), (82, 2), (79, 2), (76, 2), (79, 2)],
]
OUD = [
    [(65, 2), (66, 2), (69, 2), (70, 2), (72, 4), (70, 2), (69, 2)],
    [(70, 2), (69, 2), (66, 4), (69, 1), (66, 1), (65, 6)],
    [(72, 2), (73, 2), (72, 2), (70, 2), (69, 2), (70, 2), (72, 4)],
    [(73, 2), (72, 1), (70, 1), (67, 2), (64, 2), (67, 2), (70, 2), (72, 4)],
]
SNEAK = [65, 72, 77, 72, 68, 72, 78, 77, 65, 72, 77, 72, 80, 79, 77, 72]
TRESILLO = [(0, 3), (3, 3), (6, 2), (8, 3), (11, 3), (14, 2)]


def play(mx, bars, at, voice, bus, **kw):
    prev = None
    for b, bar in enumerate(bars):
        s = 0
        for m, ln in bar:
            k = dict(kw)
            if voice is lead:
                k["prev"] = prev
            mx.add(bus, at + b * BAR + s * STEP, voice(m, int(ln * STEP * (0.92 if voice is lead else 0.98)), **k))
            prev, s = m, s + ln


def reverse_crash(mx, at, g=0.5):
    x = crash()[:, : sec(1.5)][:, ::-1] * np.linspace(0, 1, sec(1.5)) ** 1.5
    mx.add("fx", at - x.shape[1], x, g)


def roll(mx, a, b, g0=0.25, g1=1.0):
    """Snare roll that doubles in speed twice between samples a and b."""
    t = a
    while t < b - 10:
        u = (t - a) / (b - a)
        mx.add("drum", t, snare(), g0 + (g1 - g0) * u**1.4)
        t += 2 * STEP if u < 0.4 else STEP if u < 0.8 else STEP // 2


def intro(mx, at, bars):
    mx.cue(at, "Intro: quiet arpeggio, low pulse")
    n = bars * BAR
    for i in range(bars * 16):
        u = i / (bars * 16)
        mx.add("arp", at + i * STEP, arp(SNEAK[i % 16], 500 + 2300 * u), 0.55 + 0.35 * u, 0.5 * np.sin(i * 0.7))
        if i % 16 in (0, 3, 6, 10, 12) and i >= 16:
            mx.add("perc", at + i * STEP, darbuka("K", 0.35), 1, 0.35 if i % 2 else -0.35)
        if i >= bars * 8 and i % 2 == 0:
            mx.add("hats", at + i * STEP, hat(0.5 + 0.4 * (i % 4 == 2)))
    for i in range(bars * 2):
        mx.kick(at + i * 2 * BEAT, 0.6, True)
        mx.kick(at + i * 2 * BEAT + 3 * STEP, 0.38, True)
    mx.add("pad", at, pad((41, 48, 53), n, 250, 900, 1.0, 1.5))
    mx.add("sub", at, sub(29, n - 2000), 0.45)


def lights(mx, at, bars, ch=("Fm", "Fm", "Db", "Eb", "C")):
    """Build-up; the last three bars are the start lights: five beeps, two beats of nothing, go."""
    ch = ch[-bars:]
    mx.cue(at, "Build")
    first = at + (bars - 3) * BAR
    hold, go = first + 10 * BEAT, at + bars * BAR
    mx.ride(at, hold, -4.0, -1.5)
    n = hold - at
    for i in range(n // STEP):
        u = i / (n // STEP)
        root, notes = CH[ch[i // 16]]
        m = SNEAK[i % 16] if ch[i // 16] == "Fm" else notes[1:][(i * 3) % 4] + (12 if i % 8 > 3 else 0)
        mx.add("arp", at + i * STEP, arp(m, 2500 + 5000 * u), 0.9 + 0.3 * u, 0.6 * np.sin(i * 0.7))
        if i % 2 == 0:
            mx.add("bass", at + i * STEP, bass(root + 12, STEP, 500 + 1500 * u), 0.45 + 0.4 * u)
        mx.add("hats", at + i * STEP, hat(0.4 + 0.5 * (i % 4 == 2)))
    for i in range(n // BEAT):
        mx.kick(at + i * BEAT, 0.75, i < 4)
    for b in range(bars):
        ln = min(BAR, hold - at - b * BAR)
        mx.add("chord", at + b * BAR, stab(CH[ch[b]][1], ln - sec(0.05), 900 + 900 * b, 0.32 + 0.09 * b))
        mx.add("sub", at + b * BAR, sub(CH[ch[b]][0], ln - 2000), 0.6)
    roll(mx, at + (0 if bars < 5 else BAR), hold)
    mx.add("fx", at, riser(n), 0.9)
    for i in range(5):
        mx.add("beep", first + i * 2 * BEAT, beep(84, 0.24))
        mx.cue(first + i * 2 * BEAT, f"Start light {i + 1}")
    mx.cue(hold, "Everything stops, car approaching")
    mx.add("engine", go - sec(1.0), flyby(1.0, 1.8, 310, 1), 1.7)
    mx.add("beep", go, beep(89, 0.5), 0.8)


def groove(mx, at, bars, chords, fill=True, energy=1.0):
    for b in range(bars):
        o = at + b * BAR
        root, notes = CH[chords[b]]
        last = fill and b == bars - 1
        for q in range(4):
            if not (last and q == 3):
                mx.kick(o + q * BEAT)
            if q % 2:
                mx.add("drum", o + q * BEAT, clap(), 2.1)
                mx.add("drum", o + q * BEAT, snare(), 1.0)
            mx.add("hats", o + q * BEAT + 2 * STEP, ohat(), 0.95)
            if energy > 1:
                mx.add("hats", o + q * BEAT, ride(), 0.55)
                mx.add("hats", o + q * BEAT + 2 * STEP, ride(), 0.4)
        for i in range(16):
            mx.add("hats", o + i * STEP, hat(0.35 + 0.3 * rng.random()), 1, 0.25 * (-1) ** i)
            if i % 4:
                r = root + 12 if root < 36 else root
                mx.add("bass", o + i * STEP, bass(r + (12 if i % 4 == 3 else 0), int(STEP * 0.86), 1500 + 700 * (i % 4 == 2)), (0, 0.75, 1, 0.8)[i % 4])
        mx.add("sub", o, sub(root, BAR - 1500))
        for s, ln in TRESILLO:
            mx.add("chord", o + s * STEP, stab(notes, int(ln * STEP * 0.8), 5200 * energy, 0.85 * energy))
        if last:
            for i, v in ((12, 0.7), (13, 0.5), (14, 0.85), (15, 1.0)):
                mx.add("drum", o + i * STEP, snare(v))


def drop(mx, at, bars=8, chords=("Fm", "Fm", "Db", "Eb", "Fm", "Fm", "Gb", "C"), skip=0):
    mx.cue(at, "DROP: lights out, car passes left to right")
    mx.add("fx", at, impact(), 1.3)
    mx.add("fx", at, crash(), 0.8)
    chords = chords[skip:skip + bars]
    groove(mx, at, bars, chords)
    half = bars // 2
    play(mx, HOOK_1[skip:skip + half], at, lead, "lead", v=0.85)
    play(mx, HOOK_1[skip + half:skip + bars], at + half * BAR, lead, "lead", v=0.95, rich=True)
    if bars > 4:
        reverse_crash(mx, at + half * BAR)
        mx.add("fx", at + half * BAR, crash(), 0.6)
        mx.cue(at + half * BAR, "Fuller lead")
    for i in range(bars * 16):
        n = CH[chords[i // 16]][1]
        mx.add("arp", at + i * STEP, arp(n[(i * 3) % len(n)] + 12, 4500), 0.6, 0.7 * (-1) ** (i // 2))


def breakdown(mx, at, bars=4):
    mx.cue(at, "Breakdown: oud and hand drums, room for a voice or stats")
    mx.add("fx", at, crash(), 0.45)
    chords = ("F5", "Gb", "F5", "C")
    play(mx, OUD, at, oud, "oud")
    for b in range(bars):
        o = at + b * BAR
        notes = CH[chords[b]][1]
        for i, k in enumerate("D.T.k.T.D.kkT.k." if b % 2 == 0 else "D.T.k.T.D.k.TkTk"):
            if k != ".":
                mx.add("perc", o + i * STEP, darbuka({"k": "K"}.get(k, k), {"D": 1.0, "T": 0.75, "k": 0.4}[k]), 1, {"D": 0, "T": 0.25, "k": -0.3}[k])
        half = chords[b] if b != 1 else "F5"            # bar 2 comes home to F half-way, with the melody
        for i in range(8):
            c = CH[half][1] if i > 3 else notes
            m = (c[1], c[2], c[-1])[i % 3]
            mx.add("str", o + 2 * i * STEP, strings(m, int(1.3 * STEP), 0.95 if i in (0, 3, 6) else 0.5))
        for h, c in enumerate((chords[b], half)):
            mx.add("pad", o + h * BAR // 2, pad(CH[c][1][:3], BAR // 2 - 1500, 700 + 200 * b, 900 + 250 * b, 0.9, 0.08))
            mx.add("sub", o + h * BAR // 2, sub(CH[c][0], BAR // 2 - 1500), 0.8)
        mx.kick(o, 0.75, True)
        mx.kick(o + 8 * STEP, 0.6, True)
        for i in (4, 12):
            mx.add("drum", o + i * STEP, clap(0.35 + 0.05 * b))
    reverse_crash(mx, at + bars * BAR, 0.35)


def build(mx, at, bars=4, chords=("Db", "Eb", "C", "C")):
    mx.cue(at, "Second build: engine goes up through eight gears")
    go = at + bars * BAR
    hold = go - 2 * BEAT
    n = hold - at
    mx.ride(at, hold, -4.0, -1.5)
    mx.add("engine", at, gears(n), 1.4)
    for i in range(n // STEP):
        u = i / (n // STEP)
        notes = CH[chords[i // 16]][1]
        mx.add("arp", at + i * STEP, arp(notes[i % len(notes)] + 12, 1500 + 6500 * u), 0.7 + 0.5 * u, 0.6 * np.sin(i))
        if i % 2 == 0:
            mx.add("str", at + i * STEP, strings(notes[(i // 2) % len(notes)] + (12 if u > 0.5 else 0), int(1.3 * STEP), 0.6 + 0.4 * u))
    t = 0
    while t < n:
        mx.kick(at + t, 0.8)
        t += BEAT if t < 2 * BAR else 2 * STEP
    for b in range(bars):
        ln = min(BAR, n - b * BAR)
        mx.add("chord", at + b * BAR, stab(CH[chords[b]][1], ln - 2500, 800 + 1300 * b, 0.4 + 0.12 * b))
        mx.add("sub", at + b * BAR, sub(CH[chords[b]][0], ln - 2000), 0.6)
    roll(mx, at + BAR, hold)
    mx.add("fx", at, riser(n), 1.0)
    mx.cue(hold, "Everything stops, car approaching")
    mx.add("engine", go - sec(1.0), flyby(1.0, 1.8, 330, -1), 1.7)
    for i, m in enumerate((84, 84, 84)):
        mx.add("beep", hold + (2 + 2 * i) * STEP, beep(m, 0.07), 0.6)


G, Y, Z, K = "growl", "vowel", "laser", "chip"
CHOP = [  # (step, length, sound, note, wobbles)
    [(0, 3, G, 41, 1), (4, 2, Y, 41, 0), (6, 2, G, 44, 2), (8, 4, G, 41, 4), (12, 2, K, 77, 0), (14, 2, Z, 0, 0)],
    [(0, 3, G, 42, 1), (3, 3, G, 41, 1), (6, 2, Y, 39, 0), (8, 2, G, 41, 1), (10, 2, Y, 48, 0), (12, 4, G, 41, 6)],
    [(0, 2, G, 41, 1), (2, 1, Y, 53, 0), (3, 3, G, 41, 3), (6, 2, K, 80, 0), (8, 2, Y, 41, 0), (10, 2, G, 44, 2), (12, 2, G, 46, 2), (14, 2, K, 84, 0)],
    [(0, 3, G, 42, 3), (3, 3, G, 42, 1), (6, 2, Y, 42, 0), (8, 3, G, 36, 3), (11, 3, G, 36, 1), (14, 2, Z, 1, 0)],
]


def chop(mx, at, bars=4, first_drop=True):
    mx.cue(at, "DROP: chopped bass, half-time drums" + (", car passes right to left" if first_drop else ""))
    mx.add("fx", at, impact(), 1.4)
    mx.add("fx", at, crash(), 0.8)
    pats = CHOP[-bars:]
    for b, pat in enumerate(pats):
        o = at + b * BAR
        mx.kick(o)
        mx.kick(o + 6 * STEP, 0.9)
        if b % 2:
            mx.kick(o + 11 * STEP, 0.85)
        mx.add("drum", o + 8 * STEP, snare(big=True), 1.5)
        mx.add("drum", o + 8 * STEP, clap(), 0.9)
        for i in range(16):
            mx.add("hats", o + i * STEP, hat(0.45 + 0.35 * (i % 4 == 2)), 1, 0.3 * (-1) ** i)
        mx.add("hats", o + 4 * STEP, ohat(), 0.8)
        mx.add("hats", o + 12 * STEP, ohat(), 0.8)
        for s, ln, kind, m, w in pat:
            q, g = o + s * STEP, int(ln * STEP * 0.95)
            if kind in (G, Y):
                mx.add("growl", q, growl(m, g, w, 1.0, kind == Y))
                mx.add("sub", q, sub(m - 12 if m < 50 else m - 24, g - 1500), 1.35)
            elif kind == Z:
                mx.add("chip", q, laser(g, 0.8, bool(m)))
            else:
                for j in range(ln * 2):              # fast console-style arpeggio
                    mx.add("chip", q + j * STEP // 2, chip(m + (0, 4 if m == 80 else 3, 7, 12)[j % 4], STEP // 2 - 100), 0.9, 0.5 * (-1) ** j)
        notes = CH[("Fm", "Gb", "Fm", "Gb")[-bars:][b]][1]
        mx.add("chord", o, stab(notes, int(1.6 * STEP), 6500, 1.4))
        notes = CH[("Fm", "Fm", "Fm", "C")[-bars:][b]][1]
        mx.add("chord", o + 8 * STEP, stab(notes, int(1.6 * STEP), 6500, 1.2))
    end = at + bars * BAR
    for i, v in ((13, 0.6), (14, 0.8), (15, 1.0)):
        mx.add("drum", end - BAR + i * STEP, snare(v))
    reverse_crash(mx, end)


def finale(mx, at, chords=("Fm", "Db", "Ab", "Eb", "Db", "Eb", "C")):
    mx.cue(at, "Finale: everything together")
    mx.add("fx", at, impact(), 1.1)
    mx.add("fx", at, crash(), 0.9)
    mx.add("fx", at + 4 * BAR, crash(), 0.7)
    n = len(chords)
    groove(mx, at, n, chords, energy=1.15)
    play(mx, HOOK_2, at, lead, "lead", v=1.0, rich=True)
    for b, c in enumerate(chords):
        notes = CH[c][1]
        for i in range(8):
            mx.add("str", at + b * BAR + 2 * i * STEP, strings(notes[(i * 2) % len(notes)] + 12, int(1.2 * STEP), 0.6 if i % 3 else 0.9))
        for i in range(16):
            mx.add("arp", at + b * BAR + i * STEP, arp(notes[(i * 3) % len(notes)] + 12, 6000), 0.7, 0.7 * (-1) ** (i // 2))
        for i, k in enumerate("D.T.k.T.D.kkT.k."):
            if k in "Tk":
                mx.add("perc", at + b * BAR + i * STEP, darbuka("T" if k == "T" else "K", 0.4 if k == "T" else 0.22), 1, 0.4 if k == "T" else -0.4)
    a = at + (n - 1) * BAR
    x = riser(BAR)
    mx.add("fx", a, x, 0.7)
    reverse_crash(mx, at + n * BAR)


def ending(mx, at):
    mx.cue(at, "Final hit: logo / bot name")
    mx.kick(at)
    mx.add("fx", at, impact(), 1.7)
    mx.add("fx", at, crash(), 1.0)
    n = sec(1.5)
    x = sum(supersaw(m, n, 18) for m in (41, 53, 60, 65, 72, 77)) / 2.6
    x = filt(filt(x, 7000 * np.exp(-T(n) / 0.35) + 300, 0.8), 150, mode="hp") * np.exp(-T(n) / 0.55) * np.clip((n - np.arange(n)) / 9000, 0, 1)
    mx.add("chord", at, x, 1.5)
    mx.add("sub", at, sub(29, sec(0.9)) * np.exp(-T(sec(0.9) + sec(0.03)) / 0.4), 1.0)
    for i, m in enumerate((77, 84, 89)):
        mx.add("arp", at + (4 + 2 * i) * STEP, arp(m, 5000), 0.9, (-0.5, 0.5, 0)[i])


def full():
    mx = Mix(60)
    intro(mx, 0, 4)
    lights(mx, 4 * BAR, 5)
    drop(mx, 9 * BAR, 8)
    breakdown(mx, 17 * BAR, 4)
    build(mx, 21 * BAR, 4)
    chop(mx, 25 * BAR, 4)
    finale(mx, 29 * BAR)
    ending(mx, 36 * BAR)
    return mx


def short():
    mx = Mix(30)
    lights(mx, 0, 4)
    drop(mx, 4 * BAR, 4, skip=4)
    chop(mx, 8 * BAR, 2, first_drop=False)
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
