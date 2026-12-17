"""Engine checks on synthetic signals with known answers. Run: python tests/test_engine.py"""
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from cyclelab import filters, fringes, ml, preprocess, sedrate, spectral  # noqa: E402


def near(a, b, rel):
    return abs(a - b) <= rel * abs(b)


def test_mtm_peaks():
    dx = 1.0
    t = np.arange(1000) * dx
    rng = np.random.default_rng(0)
    y = np.sin(2 * np.pi * t / 50) + 0.6 * np.sin(2 * np.pi * t / 13) + 0.5 * rng.normal(size=t.size)
    sp = spectral.red_noise(spectral.mtm(y, dx, nw=2), y, dx, "robust")
    pk = spectral.find_peaks_above(sp, 0.99, min_sep=4 / (1000 * dx))
    per = [p["period"] for p in pk]
    assert any(near(p, 50, 0.03) for p in per), per
    assert any(near(p, 13, 0.03) for p in per), per
    print(f"MTM peaks >99%: {[round(p, 2) for p in per]}  rho={sp.rho:.2f}")


def test_false_positive_rate():
    rng = np.random.default_rng(3)
    n_exceed, n_total = 0, 0
    for _ in range(30):
        y = ml._ar1(1024, 0.7, rng)
        sp = spectral.red_noise(spectral.mtm(y, 1.0, nw=2, pad=1), y, 1.0, "robust")
        n_exceed += (sp.power > sp.conf[0.95]).sum()
        n_total += len(sp.power)
    rate = n_exceed / n_total
    print(f"AR(1) noise bins above 95% level: {rate:.3f} (expect ~0.05)")
    assert 0.01 < rate < 0.12


def test_lomb_scargle():
    rng = np.random.default_rng(1)
    x = np.sort(rng.uniform(0, 500, 400))
    y = np.sin(2 * np.pi * x / 20) + 0.3 * rng.normal(size=x.size)
    sp = spectral.lomb_scargle(x, y)
    p = 1 / sp.freq[np.argmax(sp.power)]
    print(f"Lomb-Scargle peak period: {p:.2f} (true 20)")
    assert near(p, 20, 0.02)


def test_wavelet_and_evolutive():
    x = np.arange(2000.0)
    y = np.where(x < 1000, np.sin(2 * np.pi * x / 40), np.sin(2 * np.pi * x / 80))
    period, power, coi = spectral.morlet_cwt(y, 1.0)
    p1 = period[np.argmax(power[:, 500])]
    p2 = period[np.argmax(power[:, 1500])]
    print(f"Wavelet periods: {p1:.1f} (true 40), {p2:.1f} (true 80)")
    assert near(p1, 40, 0.08) and near(p2, 80, 0.08)
    c, f, P = spectral.evolutive(x, y, 1.0, window=400, step=100, method="periodogram", pad=4)
    assert near(1 / f[np.argmax(P[:, 0])], 40, 0.08)


def test_filter_demod():
    dx = 0.5
    x = np.arange(4000) * dx
    env_true = 1 + 0.5 * np.sin(2 * np.pi * x / 500)
    y = env_true * np.sin(2 * np.pi * x / 25) + 0.8 * np.sin(2 * np.pi * x / 7)
    yf = filters.gaussian_bandpass(y, dx, 1 / 30, 1 / 21)
    env, ph, fi = filters.demodulate(yf, dx)
    mid = slice(400, -400)
    err = np.max(np.abs(env[mid] - env_true[mid]))
    print(f"Gaussian bandpass envelope max error: {err:.3f}; inst. period {1 / np.median(fi):.2f} (true 25)")
    assert err < 0.12 and near(1 / np.median(fi), 25, 0.01)
    yt = filters.flattop_bandpass(y, dx, 1 / 30, 1 / 21)
    assert np.corrcoef(yt[mid], (env_true * np.sin(2 * np.pi * x / 25))[mid])[0, 1] > 0.99


def test_lowess():
    x = np.linspace(0, 10, 800)
    y = np.sin(x) + 0.2 * np.random.default_rng(0).normal(size=x.size)
    tr = preprocess.lowess(x, y, 0.1)
    assert np.sqrt(np.mean((tr - np.sin(x)) ** 2)) < 0.06


def test_sedrate():
    depth, y = preprocess.synthetic_milankovitch(n=1500, dx=0.02, sed_rate_cm_kyr=2.0, seed=4)
    y, _ = preprocess.detrend(depth, y, "linear")
    t0 = time.time()
    r = sedrate.sedrate_scan(y, 0.02, sr_min=0.5, sr_max=8, n_rates=150, n_sim=100)
    best = r["rates"][np.nanargmax(r["corr"])]
    pbest = r["p_value"][np.nanargmax(r["corr"])]
    print(f"Sed-rate scan best: {best:.2f} cm/kyr (true 2.0), p={pbest:.3f}, {time.time() - t0:.1f}s")
    assert near(best, 2.0, 0.08) and pbest < 0.05
    age = sedrate.depth_to_time_tiepoints(depth, [0, 10, 20], [0, 500, 1000])
    assert near(age[-1], 1499 * 0.02 * 50, 1e-6)


def test_fringes():
    xx = np.arange(1000.0)
    phi = 3 * np.exp(-((xx - 500) / 150) ** 2)
    y = 0.5 + 0.4 * np.cos(2 * np.pi * xx / 12 + phi)
    f, p = fringes.fringe_period(y)
    r = fringes.takeda_1d(y)
    mid = slice(100, 900)
    e = (r["phase"] - phi) - np.mean((r["phase"] - phi)[mid])
    print(f"Fringe period {p:.3f} px (true ~12); 1D phase RMS error {np.sqrt(np.mean(e[mid] ** 2)):.3f} rad")
    assert np.sqrt(np.mean(e[mid] ** 2)) < 0.1
    img, phi2 = fringes.synthetic_fringes(noise=0.02)
    r2 = fringes.takeda_2d(img)
    ph = r2["phase"]
    sl = (slice(40, -40), slice(40, -40))
    # compare after removing plane from truth too
    ny, nx = img.shape
    yy, xg = np.mgrid[0:ny, 0:nx]
    A = np.column_stack([np.ones(phi2.size), xg.ravel(), yy.ravel()])
    c, *_ = np.linalg.lstsq(A, phi2.ravel(), rcond=None)
    truth = phi2 - (A @ c).reshape(phi2.shape)
    e2 = ph[sl] - truth[sl]
    e2 -= e2.mean()
    print(f"2D Takeda carrier {r2['carrier']}, phase RMS error {np.sqrt(np.mean(e2 ** 2)):.3f} rad")
    assert np.sqrt(np.mean(e2 ** 2)) < 0.3


def test_ml():
    t0 = time.time()
    det = ml.CycleDetector()
    sc = det.train_base(n_samples=2500, epochs=40)
    print(f"NN base training {time.time() - t0:.0f}s, held-in precision/recall {sc}")
    x = np.arange(1200.0)
    rng = np.random.default_rng(9)
    y = ml._ar1(1200, 0.6, rng) + 0.9 * np.sin(2 * np.pi * x / 40) + 0.7 * np.sin(2 * np.pi * x / 9)
    _, _, found = det.predict(y, 1.0)
    print("NN detected periods:", [(round(d["period"], 1), round(d["probability"], 2)) for d in found])
    assert any(near(d["period"], 40, 0.1) for d in found)
    assert any(near(d["period"], 9, 0.1) for d in found)
    det.add_example(y, 1.0, [40, 9])
    det.fine_tune(n_aug=20, n_synth=200, epochs=10)
    det.save("_tmp_model.pkl")
    ml.CycleDetector.load("_tmp_model.pkl")
    os.remove("_tmp_model.pkl")


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            print(f"--- {name}")
            fn()
    print("ALL TESTS PASSED")
