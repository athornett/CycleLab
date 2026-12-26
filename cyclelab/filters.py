"""Bandpass filters and amplitude/phase demodulation.

Original implementation for CycleLab (MIT licence).
"""
from __future__ import annotations

import numpy as np
from scipy.signal import hilbert


def _mirror_pad(y: np.ndarray):
    n = len(y)
    m = n // 2
    return np.concatenate([y[m:0:-1], y, y[-2:-m - 2:-1]]), m


def _apply_response(y: np.ndarray, dx: float, response_fn) -> np.ndarray:
    mu = y.mean()
    yp, m = _mirror_pad(y - mu)
    nfft = int(2 ** np.ceil(np.log2(len(yp))))
    Y = np.fft.rfft(yp, nfft)
    f = np.fft.rfftfreq(nfft, dx)
    out = np.fft.irfft(Y * response_fn(f), nfft)[:len(yp)]
    return out[m:m + len(y)]


def gaussian_bandpass(y: np.ndarray, dx: float, f_low: float, f_high: float) -> np.ndarray:
    """Gaussian frequency-domain bandpass; half-amplitude points at f_low and f_high."""
    fc = 0.5 * (f_low + f_high)
    sigma = max(f_high - f_low, 1e-12) / (2 * np.sqrt(2 * np.log(2)))
    return _apply_response(y, dx, lambda f: np.exp(-0.5 * ((f - fc) / sigma) ** 2))


def flattop_bandpass(y: np.ndarray, dx: float, f_low: float, f_high: float,
                     roll: float = 0.25) -> np.ndarray:
    """Flat passband between f_low and f_high with Gaussian roll-off (Taner-type).

    ``roll`` sets the roll-off width as a fraction of the passband width.
    """
    w = max(roll * (f_high - f_low), 1e-12)

    def resp(f):
        r = np.ones_like(f)
        lo = f < f_low
        hi = f > f_high
        r[lo] = np.exp(-0.5 * ((f[lo] - f_low) / w) ** 2)
        r[hi] = np.exp(-0.5 * ((f[hi] - f_high) / w) ** 2)
        return r

    return _apply_response(y, dx, resp)


def lowpass(y: np.ndarray, dx: float, f_cut: float) -> np.ndarray:
    sigma = f_cut / np.sqrt(2 * np.log(2))
    return _apply_response(y, dx, lambda f: np.exp(-0.5 * (f / sigma) ** 2)) + y.mean()


def demodulate(y_filtered: np.ndarray, dx: float):
    """Hilbert amplitude envelope, unwrapped phase and instantaneous frequency."""
    a = hilbert(y_filtered)
    env = np.abs(a)
    phase = np.unwrap(np.angle(a))
    inst_f = np.gradient(phase, dx) / (2 * np.pi)
    return env, phase, inst_f
