"""Data loading and preprocessing: cleaning, interpolation, detrending.

Original implementation for CycleLab (MIT licence).
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def load_table(path: str) -> pd.DataFrame:
    """Load a CSV/TXT/Excel table. Header row is auto-detected."""
    low = path.lower()
    if low.endswith((".xlsx", ".xls")):
        raw = pd.read_excel(path, header=None)
    else:
        raw = pd.read_csv(path, sep=None, engine="python", header=None, comment="#")
    first = raw.iloc[0]
    try:
        first.astype(float)
        df = raw
        df.columns = [f"col{i + 1}" for i in range(df.shape[1])]
    except (ValueError, TypeError):
        df = raw.iloc[1:].reset_index(drop=True)
        df.columns = [str(c) for c in first]
    df = df.apply(pd.to_numeric, errors="coerce")
    df = df.dropna(axis=1, how="all")
    return df


def clean(x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Remove NaNs, sort by x and average duplicate x values."""
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    ok = np.isfinite(x) & np.isfinite(y)
    x, y = x[ok], y[ok]
    order = np.argsort(x, kind="stable")
    x, y = x[order], y[order]
    ux, inv = np.unique(x, return_inverse=True)
    if len(ux) < len(x):
        sums = np.bincount(inv, weights=y)
        counts = np.bincount(inv)
        y = sums / counts
        x = ux
    return x, y


def interpolate_even(x: np.ndarray, y: np.ndarray, dx: float | None = None):
    """Linearly interpolate onto an evenly spaced grid (default dx = median step)."""
    if dx is None or dx <= 0:
        dx = float(np.median(np.diff(x)))
    xi = np.arange(x[0], x[-1] + dx * 0.5, dx)
    xi = xi[xi <= x[-1] + 1e-12]
    return xi, np.interp(xi, x, y), dx


def lowess(x: np.ndarray, y: np.ndarray, frac: float = 0.3, iterations: int = 2,
           max_eval: int = 1500) -> np.ndarray:
    """Robust locally weighted linear regression (Cleveland 1979).

    For long series the fit is evaluated at ``max_eval`` points and interpolated.
    """
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    n = len(x)
    k = int(min(n, max(3, np.ceil(frac * n))))
    eval_idx = np.arange(n) if n <= max_eval else np.linspace(0, n - 1, max_eval).astype(int)
    rw = np.ones(n)

    def fit_at(idx_list):
        out = np.empty(len(idx_list))
        for j, i in enumerate(idx_list):
            d = np.abs(x - x[i])
            nb = np.argpartition(d, k - 1)[:k]
            h = d[nb].max()
            if h <= 0:
                h = 1.0
            w = np.clip(1 - (d[nb] / h) ** 3, 0, None) ** 3 * rw[nb]
            sw = w.sum()
            if sw <= 0:
                out[j] = y[i]
                continue
            xc = x[nb] - x[i]
            mx = (w * xc).sum() / sw
            my = (w * y[nb]).sum() / sw
            sxx = (w * (xc - mx) ** 2).sum()
            if sxx <= 1e-300:
                out[j] = my
            else:
                b = (w * (xc - mx) * (y[nb] - my)).sum() / sxx
                out[j] = my - b * mx
        return out

    fit = None
    for it in range(iterations + 1):
        fe = fit_at(eval_idx)
        fit = np.interp(x, x[eval_idx], fe)
        if it == iterations:
            break
        res = y - fit
        s = np.median(np.abs(res))
        if s <= 0:
            break
        u = res / (6 * s)
        rw = np.where(np.abs(u) < 1, (1 - u ** 2) ** 2, 0.0)
    return fit


def detrend(x: np.ndarray, y: np.ndarray, method: str = "linear", param: float = 1.0):
    """Return (detrended, trend). Methods: none, mean, linear, poly, lowess."""
    method = method.lower()
    if method == "none":
        trend = np.zeros_like(y)
    elif method == "mean":
        trend = np.full_like(y, y.mean())
    elif method == "linear":
        trend = np.polyval(np.polyfit(x, y, 1), x)
    elif method == "poly":
        deg = int(max(0, param))
        xs = (x - x.mean()) / (x.std() or 1)
        trend = np.polyval(np.polyfit(xs, y, deg), xs)
    elif method == "lowess":
        trend = lowess(x, y, frac=float(param))
    else:
        raise ValueError(f"Unknown detrend method: {method}")
    return y - trend, trend


def standardize(y: np.ndarray) -> np.ndarray:
    s = y.std()
    return (y - y.mean()) / (s if s > 0 else 1.0)


def synthetic_milankovitch(n: int = 1500, dx: float = 0.02, sed_rate_cm_kyr: float = 2.0,
                           noise: float = 0.6, rho: float = 0.6, seed: int = 0):
    """Synthetic depth series with eccentricity/obliquity/precession cycles + AR(1) noise.

    Returns depth (m) and proxy values. Periods (kyr): 405, 125, 95, 41, 23, 19.
    """
    rng = np.random.default_rng(seed)
    depth = np.arange(n) * dx
    t = depth / (sed_rate_cm_kyr / 100.0)  # kyr
    comps = [(405, 1.0), (125, 0.7), (95, 0.6), (41, 0.8), (23, 0.6), (19, 0.45)]
    y = sum(a * np.sin(2 * np.pi * t / p + rng.uniform(0, 2 * np.pi)) for p, a in comps)
    e = rng.normal(size=n)
    r = np.empty(n)
    r[0] = e[0]
    for i in range(1, n):
        r[i] = rho * r[i - 1] + e[i]
    y = y + noise * r / r.std() * np.std(y) + 0.02 * depth
    return depth, y
