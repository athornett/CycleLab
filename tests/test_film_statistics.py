"""Known-answer and false-alarm test of the measurements behind the results film (cyclelab/film_pack.py).
Pure noise of eight kinds, then one cycle in noise. Takes a few minutes. Run: python tests/test_film_statistics.py [series per kind, default 60]"""
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from cyclelab import film_pack as F, gui as G, ml  # noqa: E402

M = int(sys.argv[1]) if len(sys.argv) > 1 else 60
rng = np.random.default_rng(1)


def noise(kind, n):
    e = rng.normal(size=n)
    t = np.arange(n)

    def level(y):
        return y - np.polyval(np.polyfit(t, y, 1), t)
    if kind == "white":
        return e
    if kind == "random walk":
        return level(np.cumsum(e))
    if kind == "walk and white":
        return level(np.cumsum(e) * .15 + rng.normal(size=n))
    if kind == "pink":
        f = np.fft.rfftfreq(n)
        return np.fft.irfft(np.fft.rfft(e) * np.where(f > 0, f, 1) ** -.5, n)
    if kind == "spiky":
        return rng.standard_t(2.5, size=n)
    return ml._ar1(n, float(kind), rng)


y = noise("0.9", 1500)
a = G.spectral.red_noise(G.spectral.mtm(y, 2., pad=4), y, 2.)
b = F._red(G, G.spectral.mtm(y, 2., pad=4), 2.)
assert a.rho == b.rho and np.allclose(a.conf[.99], b.conf[.99], rtol=1e-12), "the quick red-noise fit differs from the program's"
print("the quick red-noise fit of the films gives the same numbers as the program's")
s = G.spectral.mtm(y, .02, nw=2., pad=4)
R = np.geomspace(.5, 10, 60)
per, wt = zip(*G.sedrate.DEFAULT_TARGET)
a = G.sedrate._corr_for_rates(s.freq, s.power, R, per, wt, 2 / 30, 25., 1 / 30)
fit, nf = F._comb(G, s.freq, R, per, wt, 2 / 30, 25., 1 / 30)
assert np.allclose(fit(s.power), a[0], rtol=1e-9, equal_nan=True) and (nf == a[1]).all(), "the quick settling-rate fit differs from the program's"
print("the quick settling-rate fit of the films gives the same numbers as the program's")

bad = tested = 0
for n in (128, 512, 2048):
    for kind in ("white", "0.5", "0.9", "0.98", "random walk", "walk and white", "pink", "spiky"):
        k = both = old = 0
        for _ in range(M):
            y = noise(kind, n)
            C = F._look(G, y, 1.)[2]
            k += bool(C)
            both += any(min(F._halves(G, y, 1., c["f"])) > F.HALF for c in C)
            sp = G.spectral.red_noise(G.spectral.mtm(y, 1., nw=2, pad=4), y, 1.)
            old += bool(G.spectral.find_peaks_above(sp, .99, min_sep=4 / n))
        bad += k
        tested += M
        print(f"{n:5d} samples, {kind:15s} a cycle claimed in {k:3d} of {M}, also in both halves {both:2d}; "
              f"99 % line of the Spectrum tab crossed in {old} of {M}", flush=True)
print(f"false claims: {bad} of {tested} noise series ({100 * bad / tested:.1f} %)")
hit = near = 0
for i in range(M):
    n, P = 1024, float(np.exp(rng.uniform(math.log(6), math.log(200))))
    y = ml._ar1(n, .7, rng) + 1. * np.sin(2 * np.pi * np.arange(n) / P + rng.uniform(0, 6))
    C = F._look(G, y, 1.)[2]
    hit += bool(C)
    near += any(abs(c["f"] - 1 / P) * n < .7 for c in C)
print(f"a cycle as strong as 0.7 of the noise, any period from 6 to 200 samples: found {near} of {M} times at the right place")
assert bad <= .03 * tested, "too many false claims"
assert near >= .6 * M, "real cycles are missed"
print("FILM STATISTICS TEST PASSED")
