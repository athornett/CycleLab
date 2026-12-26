"""Interferometric fringe analysis: fringe period, Fourier-transform (Takeda) phase
retrieval in 1D and 2D, unwrapping, visibility and optical path difference.

Original implementation for CycleLab (MIT licence), after
  Takeda, Ina & Kobayashi (1982) J. Opt. Soc. Am. 72, 156-160.
"""
from __future__ import annotations

import numpy as np

from .spectral import mtm


def load_image_gray(path: str) -> np.ndarray:
    import matplotlib.image as mpimg
    img = mpimg.imread(path).astype(float)
    if img.ndim == 3:
        rgb = img[..., :3]
        img = rgb @ np.array([0.299, 0.587, 0.114])
    if img.max() > 1.5:
        img /= 255.0
    return img


def profile(img: np.ndarray, axis: int = 1, start: int | None = None, stop: int | None = None):
    """Mean intensity profile. axis=1: along columns (average rows start:stop)."""
    if axis == 1:
        return img[slice(start, stop), :].mean(axis=0)
    return img[:, slice(start, stop)].mean(axis=1)


def fringe_period(y: np.ndarray, dx: float = 1.0, fmin_cycles: float = 2.0):
    """Dominant fringe frequency/period with parabolic peak refinement."""
    sp = mtm(np.asarray(y, float), dx, nw=2, pad=8)
    m = sp.freq > fmin_cycles / (len(y) * dx)
    i = np.flatnonzero(m)[np.argmax(sp.power[m])]
    if 0 < i < len(sp.power) - 1:
        a, b, c = np.log(sp.power[i - 1:i + 2])
        den = a - 2 * b + c
        off = 0.5 * (a - c) / den if den != 0 else 0.0
    else:
        off = 0.0
    f = sp.freq[i] + off * (sp.freq[1] - sp.freq[0])
    return f, 1.0 / f


def takeda_1d(y: np.ndarray, dx: float = 1.0, carrier: float | None = None, bw_frac: float = 0.6):
    """Fourier-transform phase retrieval for a 1D fringe profile.

    Returns dict: carrier, wrapped (phase incl. carrier), phase (unwrapped, carrier removed),
    amplitude, visibility.
    """
    y = np.asarray(y, float)
    n = len(y)
    if carrier is None:
        carrier, _ = fringe_period(y, dx)
    mean = y.mean()
    win = np.hanning(n) ** 0.25  # gentle edge taper
    nfft = int(2 ** np.ceil(np.log2(n)) * 2)
    Y = np.fft.fft((y - mean) * win, nfft)
    f = np.fft.fftfreq(nfft, dx)
    hw = bw_frac * carrier
    H = np.exp(-0.5 * ((f - carrier) / (hw / 2)) ** 2) * (f > 0)
    a = np.fft.ifft(Y * H)[:n] * 2 / np.maximum(win, 1e-3)
    wrapped = np.angle(a)
    xx = np.arange(n) * dx
    phase = np.unwrap(wrapped) - 2 * np.pi * carrier * xx
    phase -= phase[n // 2]
    amp = np.abs(a)
    if mean > 0 and mean > 0.2 * np.median(amp):
        vis = np.clip(amp / mean, 0, None)
    else:  # intensity offset removed (e.g. detrended data): visibility undefined
        vis = np.full(n, np.nan)
    return {"carrier": carrier, "wrapped": wrapped, "phase": phase, "amplitude": amp, "visibility": vis}


def _unwrap2d(wrapped: np.ndarray) -> np.ndarray:
    """Simple row-then-column path unwrapping (adequate for clean, continuous maps)."""
    out = np.unwrap(wrapped, axis=1)
    col = np.unwrap(out[:, out.shape[1] // 2])
    out += (col - out[:, out.shape[1] // 2])[:, None]
    return out


def takeda_2d(img: np.ndarray, bw_frac: float = 0.8, dc_exclude: int = 3):
    """2D Fourier-transform phase retrieval. The carrier peak is found automatically.

    Returns dict with carrier (fy, fx in cycles/pixel), wrapped, phase (unwrapped, tilt removed),
    amplitude.
    """
    img = np.asarray(img, float)
    ny, nx = img.shape
    wy = np.hanning(ny) ** 0.25
    wx = np.hanning(nx) ** 0.25
    w = np.outer(wy, wx)
    F = np.fft.fft2((img - img.mean()) * w)
    fy = np.fft.fftfreq(ny)
    fx = np.fft.fftfreq(nx)
    FX, FY = np.meshgrid(fx, fy)
    P = np.abs(F)
    mask = (np.abs(FY) * ny > dc_exclude) | (np.abs(FX) * nx > dc_exclude)
    half = (FX > 0) | ((FX == 0) & (FY > 0))
    P = np.where(mask & half, P, 0)
    iy, ix = np.unravel_index(np.argmax(P), P.shape)
    cy, cx = fy[iy], fx[ix]
    r = bw_frac * np.hypot(cy, cx)
    H = np.exp(-0.5 * ((FX - cx) ** 2 + (FY - cy) ** 2) / (r / 2) ** 2)
    a = np.fft.ifft2(F * H) / np.maximum(w, 1e-3)
    wrapped = np.angle(a)
    yy, xx = np.mgrid[0:ny, 0:nx]
    unwrapped = _unwrap2d(wrapped)
    phase = unwrapped - 2 * np.pi * (cx * xx + cy * yy)
    # remove residual plane (tilt)
    A = np.column_stack([np.ones(phase.size), xx.ravel(), yy.ravel()])
    coef, *_ = np.linalg.lstsq(A, phase.ravel(), rcond=None)
    phase = phase - (A @ coef).reshape(phase.shape)
    return {"carrier": (cy, cx), "wrapped": wrapped, "phase": phase, "amplitude": np.abs(a)}


def phase_to_opd(phase: np.ndarray, wavelength: float, double_pass: bool = False) -> np.ndarray:
    """Convert phase (rad) to optical path difference (same units as wavelength).

    double_pass=True (e.g. Michelson/Fizeau surface test) returns surface height = OPD/2.
    """
    opd = phase / (2 * np.pi) * wavelength
    return opd / 2 if double_pass else opd


def synthetic_fringes(ny=256, nx=320, period_px=14.0, angle_deg=10.0, bump=3.0, noise=0.05, seed=0):
    """Synthetic interferogram with tilted carrier and a Gaussian phase bump (radians*2pi=bump waves)."""
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:ny, 0:nx]
    th = np.deg2rad(angle_deg)
    carrier = 2 * np.pi / period_px * (xx * np.cos(th) + yy * np.sin(th))
    phi = 2 * np.pi * bump * np.exp(-(((xx - nx / 2) / (nx / 5)) ** 2 + ((yy - ny / 2) / (ny / 5)) ** 2))
    img = 0.5 + 0.4 * np.cos(carrier + phi) + noise * rng.normal(size=(ny, nx))
    return img, phi
