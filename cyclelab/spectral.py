"""Spectral analysis: periodogram, multitaper (MTM), Lomb-Scargle, AR(1) red noise,
evolutive spectra and Morlet wavelet transform.

Original implementation for CycleLab (MIT licence), written from the published methods:
  Thomson (1982) Proc. IEEE 70, 1055-1096 - multitaper with adaptive weighting
  Mann & Lees (1996) Climatic Change 33, 409-445 - robust red-noise background
  Torrence & Compo (1998) BAMS 79, 61-78 - continuous wavelet transform
"""
from __future__ import annotations

from dataclasses import dataclass, field
from functools import lru_cache

import numpy as np
from scipy import stats
from scipy.ndimage import median_filter
from scipy.signal import lombscargle as _lombscargle
from scipy.signal.windows import dpss


@dataclass
class Spectrum:
    freq: np.ndarray
    power: np.ndarray
    dof: np.ndarray | float = 2.0
    method: str = ""
    background: np.ndarray | None = None
    rho: float | None = None
    conf: dict = field(default_factory=dict)  # level -> array

    @property
    def period(self) -> np.ndarray:
        with np.errstate(divide="ignore"):
            return 1.0 / self.freq


def _nfft(n: int, pad: int) -> int:
    return int(2 ** np.ceil(np.log2(max(n * max(pad, 1), 2))))


def periodogram(y: np.ndarray, dx: float, pad: int = 2, window: str = "hann") -> Spectrum:
    y = np.asarray(y, float) - np.mean(y)
    n = len(y)
    w = np.hanning(n) if window == "hann" else np.ones(n)
    nfft = _nfft(n, pad)
    p = np.abs(np.fft.rfft(y * w, nfft)) ** 2 * dx / (w ** 2).sum()
    p[1:-1] *= 2
    f = np.fft.rfftfreq(nfft, dx)
    return Spectrum(f[1:], p[1:], 2.0, "Periodogram")


@lru_cache(maxsize=32)
def _tapers(n: int, nw: float, k: int):
    t, r = dpss(n, nw, Kmax=k, return_ratios=True)
    return np.atleast_2d(t), np.atleast_1d(r)


def mtm(y: np.ndarray, dx: float, nw: float = 2.0, k: int | None = None, pad: int = 2,
        adaptive: bool = True) -> Spectrum:
    """Thomson multitaper spectrum with adaptive weighting."""
    y = np.asarray(y, float) - np.mean(y)
    n = len(y)
    if k is None:
        k = max(1, int(2 * nw - 1))
    tapers, lam = _tapers(n, float(nw), int(k))
    nfft = _nfft(n, pad)
    sk = np.abs(np.fft.rfft(tapers * y[None, :], nfft, axis=1)) ** 2  # (k, nf)
    var = y.var()
    if adaptive and len(lam) > 1:
        s = sk[:2].mean(0)
        for _ in range(20):
            d2 = (s[None, :] / (lam[:, None] * s[None, :] + (1 - lam[:, None]) * var)) ** 2 * lam[:, None]
            s_new = (d2 * sk).sum(0) / d2.sum(0)
            if np.allclose(s_new, s, rtol=1e-4):
                s = s_new
                break
            s = s_new
        d2 = (s[None, :] / (lam[:, None] * s[None, :] + (1 - lam[:, None]) * var)) ** 2 * lam[:, None]
        dof = 2 * d2.sum(0) ** 2 / (d2 ** 2).sum(0)
    else:
        s = sk.mean(0)
        dof = np.full(s.shape, 2.0 * len(lam))
    p = s * dx
    p[1:-1] *= 2
    f = np.fft.rfftfreq(nfft, dx)
    return Spectrum(f[1:], p[1:], dof[1:], f"MTM (NW={nw:g}, K={k})")


def lomb_scargle(x: np.ndarray, y: np.ndarray, fmin: float | None = None, fmax: float | None = None,
                 nfreq: int | None = None, oversample: int = 4) -> Spectrum:
    """Lomb-Scargle periodogram for unevenly sampled data (frequency in cycles / x-unit)."""
    x = np.asarray(x, float)
    y = np.asarray(y, float) - np.mean(y)
    span = x[-1] - x[0]
    if fmin is None:
        fmin = 1.0 / span
    if fmax is None:
        fmax = 0.5 / np.median(np.diff(x))
    if nfreq is None:
        nfreq = int(oversample * (fmax - fmin) * span) + 2
    f = np.linspace(fmin, fmax, nfreq)
    p = _lombscargle(x, y, 2 * np.pi * f)
    p = p * 2 / len(x)  # amplitude-squared scale
    return Spectrum(f, p, 2.0, "Lomb-Scargle")


# ---------------------------------------------------------------- red noise
def ar1_theoretical(freq: np.ndarray, dx: float, rho: float, s0: float) -> np.ndarray:
    return s0 * (1 - rho ** 2) / (1 - 2 * rho * np.cos(2 * np.pi * freq * dx) + rho ** 2)


def lag1(y: np.ndarray) -> float:
    y = np.asarray(y, float) - np.mean(y)
    r = (y[:-1] * y[1:]).sum() / (y * y).sum()
    return float(np.clip(r, 0.0, 0.99))


def red_noise(spec: Spectrum, y: np.ndarray, dx: float, method: str = "robust",
              levels=(0.90, 0.95, 0.99), smooth_frac: float = 0.2) -> Spectrum:
    """Fit an AR(1) background to ``spec`` and add chi-square confidence levels.

    method='classic': rho from lag-1 autocorrelation, level matched to mean power.
    method='robust' : median-smoothed spectrum, rho and level fitted in log space
                      (after Mann & Lees 1996).
    """
    f, p = spec.freq, spec.power
    if method == "classic":
        rho = lag1(y)
        shape = ar1_theoretical(f, dx, rho, 1.0)
        s0 = p.mean() / shape.mean()
    else:
        win = max(3, int(smooth_frac * len(p)) | 1)
        ps = median_filter(p, size=win, mode="nearest")
        ps = np.maximum(ps, 1e-300)
        best = (np.inf, 0.0, 1.0)
        for rho in np.linspace(0.0, 0.98, 99):
            shape = ar1_theoretical(f, dx, rho, 1.0)
            ls0 = np.mean(np.log(ps) - np.log(shape))
            err = np.sum((np.log(ps) - np.log(shape) - ls0) ** 2)
            if err < best[0]:
                best = (err, rho, np.exp(ls0))
        _, rho, s0 = best
        # median of chi2 is below its mean: rescale so the background is the mean
        dof_med = float(np.median(np.atleast_1d(spec.dof)))
        s0 *= dof_med / stats.chi2.ppf(0.5, dof_med)
    bg = ar1_theoretical(f, dx, rho, s0)
    dof = np.broadcast_to(np.asarray(spec.dof, float), f.shape)
    conf = {lv: bg * stats.chi2.ppf(lv, dof) / dof for lv in levels}
    spec.background, spec.rho, spec.conf = bg, float(rho), conf
    return spec


def find_peaks_above(spec: Spectrum, level: float = 0.95, min_power_ratio: float = 1.0,
                     min_sep: float = 0.0):
    """Local maxima exceeding the given confidence level. Returns list of dicts.

    Peaks closer than ``min_sep`` in frequency (e.g. the MTM half-bandwidth W) are merged,
    keeping the strongest.
    """
    peaks = _raw_peaks(spec, level, min_power_ratio)
    if min_sep <= 0 or not peaks:
        return peaks
    kept = []
    for pk in sorted(peaks, key=lambda d: -d["power"]):
        if all(abs(pk["freq"] - k["freq"]) > min_sep for k in kept):
            kept.append(pk)
    return sorted(kept, key=lambda d: d["freq"])


def _raw_peaks(spec: Spectrum, level: float, min_power_ratio: float):
    p = spec.power
    thr = spec.conf.get(level) if spec.conf else None
    out = []
    for i in range(1, len(p) - 1):
        if p[i] >= p[i - 1] and p[i] > p[i + 1]:
            if thr is None or p[i] > thr[i] * min_power_ratio:
                # parabolic refinement in frequency
                a, b, c = np.log(p[i - 1:i + 2] + 1e-300)
                den = a - 2 * b + c
                off = 0.5 * (a - c) / den if den != 0 else 0.0
                fr = spec.freq[i] + off * (spec.freq[i + 1] - spec.freq[i])
                out.append({"freq": fr, "period": 1 / fr if fr > 0 else np.inf, "power": p[i],
                            "ratio": p[i] / spec.background[i] if spec.background is not None else np.nan})
    return out


# ---------------------------------------------------------------- evolutive
def evolutive(x: np.ndarray, y: np.ndarray, dx: float, window: float, step: float | None = None,
              method: str = "mtm", nw: float = 2.0, pad: int = 2, normalize: bool = True):
    """Sliding-window spectrum. Returns (centres, freq, power[nfreq, nwin])."""
    nwin = int(round(window / dx))
    if nwin < 8 or nwin > len(y):
        raise ValueError("Window must contain at least 8 samples and fit within the series.")
    nstep = max(1, int(round((step or window / 10) / dx)))
    centres, cols, freq = [], [], None
    for s in range(0, len(y) - nwin + 1, nstep):
        seg = y[s:s + nwin]
        seg = seg - np.polyval(np.polyfit(np.arange(nwin), seg, 1), np.arange(nwin))
        sp = mtm(seg, dx, nw=nw, pad=pad) if method == "mtm" else periodogram(seg, dx, pad=pad)
        pw = sp.power / sp.power.max() if normalize and sp.power.max() > 0 else sp.power
        cols.append(pw)
        freq = sp.freq
        centres.append(x[s] + window / 2)
    return np.array(centres), freq, np.array(cols).T


def morlet_cwt(y: np.ndarray, dx: float, dj: float = 1 / 12, s0: float | None = None,
               j1: int | None = None, omega0: float = 6.0):
    """Continuous Morlet wavelet transform (Torrence & Compo 1998).

    Returns (period, power[nscale, n], coi_period[n]).
    """
    y = np.asarray(y, float) - np.mean(y)
    n = len(y)
    if s0 is None:
        s0 = 2 * dx
    if j1 is None:
        j1 = int(np.log2(n * dx / s0) / dj)
    npad = int(2 ** np.ceil(np.log2(n)) * 2)
    yp = np.zeros(npad)
    yp[:n] = y
    yhat = np.fft.fft(yp)
    k = 2 * np.pi * np.fft.fftfreq(npad, dx)
    scales = s0 * 2.0 ** (np.arange(j1 + 1) * dj)
    fourier_factor = 4 * np.pi / (omega0 + np.sqrt(2 + omega0 ** 2))
    W = np.empty((len(scales), n), complex)
    for i, s in enumerate(scales):
        psi = np.pi ** -0.25 * np.sqrt(2 * np.pi * s / dx) * np.exp(-0.5 * (s * k - omega0) ** 2) * (k > 0)
        W[i] = np.fft.ifft(yhat * psi)[:n]
    power = np.abs(W) ** 2 / y.var() if y.var() > 0 else np.abs(W) ** 2
    period = fourier_factor * scales
    edge = np.minimum(np.arange(n) + 1, n - np.arange(n)) * dx
    coi = fourier_factor / np.sqrt(2) * edge
    return period, power, coi
