"""Sedimentation-rate estimation by correlating a depth-series spectrum with an
astronomical target spectrum, plus depth-to-time conversion.

Original implementation for CycleLab (MIT licence). The idea of scanning trial
sedimentation rates and correlating the data spectrum with an astronomical target
follows Li, Kump, Hinnov & Mann (2018, EPSL 501, 165-179; "COCO"). The code here is an
independent implementation and its statistics differ in detail: significance is
estimated from AR(1) surrogate series with the same lag-1 autocorrelation.
"""
from __future__ import annotations

import numpy as np

from .spectral import lag1, mtm

# Approximate present-day astronomical periods (kyr) and relative amplitudes.
# For deep time, shorten obliquity/precession periods appropriately.
DEFAULT_TARGET = [(405.0, 1.0), (125.0, 0.6), (95.0, 0.5), (41.0, 0.8), (23.0, 0.5), (19.0, 0.4)]


def _target_curve(freq, target_freqs, weights, width):
    t = np.zeros_like(freq)
    for ft, w in zip(target_freqs, weights):
        t += w * np.exp(-0.5 * ((freq - ft) / width) ** 2)
    return t


def _corr_for_rates(freq, power, rates_cm_kyr, periods, weights, width, f_nyq, f_ray):
    out = np.full(len(rates_cm_kyr), np.nan)
    nfit = np.zeros(len(rates_cm_kyr), int)
    lp = np.log(power + 1e-300)
    for i, sr in enumerate(rates_cm_kyr):
        ft = 1.0 / (np.asarray(periods) * sr / 100.0)  # cycles per metre
        keep = (ft < 0.9 * f_nyq) & (ft > 2 * f_ray)
        nfit[i] = keep.sum()
        if keep.sum() < 2:
            continue
        lo, hi = ft[keep].min() * 0.7, ft[keep].max() * 1.3
        m = (freq >= lo) & (freq <= hi)
        if m.sum() < 5:
            continue
        tc = _target_curve(freq[m], ft[keep], np.asarray(weights)[keep], width)
        a = lp[m] - lp[m].mean()
        b = tc - tc.mean()
        den = np.sqrt((a * a).sum() * (b * b).sum())
        out[i] = (a * b).sum() / den if den > 0 else np.nan
    return out, nfit


def _ar1_surrogate(n, rho, rng):
    e = rng.normal(size=n)
    r = np.empty(n)
    r[0] = e[0] / np.sqrt(max(1 - rho ** 2, 1e-6))
    for i in range(1, n):
        r[i] = rho * r[i - 1] + e[i]
    return r


def sedrate_scan(y, dx, periods=None, weights=None, sr_min=0.5, sr_max=10.0, n_rates=200,
                 nw=2.0, n_sim=200, seed=0, progress=None):
    """Correlate the data MTM spectrum with the target over trial sedimentation rates.

    dx in metres, rates in cm/kyr. Returns dict with rates, corr, p_value, n_fitted.
    """
    if periods is None:
        periods, weights = zip(*DEFAULT_TARGET)
    if weights is None:
        weights = np.ones(len(periods))
    rates = np.geomspace(sr_min, sr_max, n_rates)
    sp = mtm(y, dx, nw=nw, pad=4)
    f_nyq = 0.5 / dx
    f_ray = 1.0 / (len(y) * dx)
    width = nw * f_ray
    corr, nfit = _corr_for_rates(sp.freq, sp.power, rates, periods, weights, width, f_nyq, f_ray)
    exceed = np.zeros(n_rates)
    valid = np.zeros(n_rates)
    if n_sim > 0:
        rng = np.random.default_rng(seed)
        rho = lag1(y)
        for k in range(n_sim):
            s = _ar1_surrogate(len(y), rho, rng)
            sps = mtm(s, dx, nw=nw, pad=4)
            cs, _ = _corr_for_rates(sps.freq, sps.power, rates, periods, weights, width, f_nyq, f_ray)
            ok = np.isfinite(cs) & np.isfinite(corr)
            exceed[ok] += cs[ok] >= corr[ok]
            valid[ok] += 1
            if progress:
                progress(int(100 * (k + 1) / n_sim))
    with np.errstate(invalid="ignore", divide="ignore"):
        p = np.where(valid > 0, (exceed + 1) / (valid + 1), np.nan)
    return {"rates": rates, "corr": corr, "p_value": p, "n_fitted": nfit}


def evolutive_sedrate(x, y, dx, window, step=None, periods=None, weights=None,
                      sr_min=0.5, sr_max=10.0, n_rates=150, nw=2.0):
    """Sliding-window correlation (no surrogates). Returns centres, rates, corr[n_rates, nwin]."""
    nwin = int(round(window / dx))
    nstep = max(1, int(round((step or window / 10) / dx)))
    centres, cols, rates = [], [], None
    for s in range(0, len(y) - nwin + 1, nstep):
        seg = y[s:s + nwin]
        seg = seg - np.polyval(np.polyfit(np.arange(nwin), seg, 1), np.arange(nwin))
        r = sedrate_scan(seg, dx, periods, weights, sr_min, sr_max, n_rates, nw, n_sim=0)
        rates = r["rates"]
        cols.append(r["corr"])
        centres.append(x[s] + window / 2)
    return np.array(centres), rates, np.array(cols).T


def depth_to_time_constant(depth, sr_cm_kyr, t0=0.0):
    return t0 + (np.asarray(depth) - depth[0]) / (sr_cm_kyr / 100.0)


def depth_to_time_tiepoints(depth, tie_depths, tie_ages):
    """Piecewise-linear age model through tie points (extrapolated at the ends)."""
    td = np.asarray(tie_depths, float)
    ta = np.asarray(tie_ages, float)
    o = np.argsort(td)
    td, ta = td[o], ta[o]
    if len(td) < 2:
        raise ValueError("Need at least two tie points.")
    age = np.interp(depth, td, ta)
    lo = depth < td[0]
    hi = depth > td[-1]
    age[lo] = ta[0] + (depth[lo] - td[0]) * (ta[1] - ta[0]) / (td[1] - td[0])
    age[hi] = ta[-1] + (depth[hi] - td[-1]) * (ta[-1] - ta[-2]) / (td[-1] - td[-2])
    return age
