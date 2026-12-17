"""Neural-network cycle detector.

A multilayer perceptron (scikit-learn MLPClassifier) looks at a signal's spectrum,
expressed relative to its fitted AR(1) red-noise background on a fixed log-frequency
grid, and outputs for each frequency bin the probability that a real periodic component
is present there. Because the grid is relative to the Nyquist frequency, one model
works for any sampling unit (metres, kyr, pixels...).

* ``train_base`` pre-trains on synthetic signals (AR(1) noise + 0-5 quasi-periodic
  components with drifting frequency).
* ``CycleDetector.add_example`` stores your own signals with known periods; ``fine_tune``
  continues training on augmented copies of them mixed with synthetic data, so the
  network adapts to your kind of data.

Original implementation for CycleLab (MIT licence).
Model files are Python pickles: only load model files you created or trust.
"""
from __future__ import annotations

import pickle
import warnings

import numpy as np
from sklearn.exceptions import ConvergenceWarning
from sklearn.neural_network import MLPClassifier

from .spectral import mtm, red_noise

NBINS = 128
U_MIN, U_MAX = 0.004, 0.95  # frequency / Nyquist
EDGES = np.geomspace(U_MIN, U_MAX, NBINS + 1)
CENTRES = np.sqrt(EDGES[:-1] * EDGES[1:])
MODEL_VERSION = 1


def features(y: np.ndarray, dx: float) -> np.ndarray:
    """Fixed-length feature vector: log(power / red-noise background) per log-frequency bin."""
    y = np.asarray(y, float)
    if len(y) < 64:
        raise ValueError("Need at least 64 samples.")
    y = (y - y.mean()) / (y.std() or 1.0)
    sp = mtm(y, dx, nw=2.0, pad=4)
    red_noise(sp, y, dx, method="robust", levels=())
    lr = np.log(sp.power / sp.background)
    u = sp.freq / (0.5 / dx)
    idx = np.digitize(u, EDGES) - 1
    ok = (idx >= 0) & (idx < NBINS)
    feat = np.full(NBINS, -np.inf)
    np.maximum.at(feat, idx[ok], lr[ok])
    empty = ~np.isfinite(feat)
    if empty.any():
        feat[empty] = np.interp(np.log(CENTRES[empty]), np.log(CENTRES[~empty]), feat[~empty])
    # bins below the Rayleigh resolution carry no information
    feat[CENTRES < 2.0 / len(y)] = 0.0
    feat = np.clip(feat, -4, 6)
    return np.concatenate([feat, [np.log10(len(y)) - 3]])


def labels_for(periods, dx: float) -> np.ndarray:
    lab = np.zeros(NBINS)
    for p in periods:
        if p <= 0:
            continue
        u = (1.0 / p) / (0.5 / dx)
        j = np.digitize(u, EDGES) - 1
        if 0 <= j < NBINS:
            lab[max(0, j - 1):j + 2] = 1
    return lab


def _ar1(n, rho, rng):
    e = rng.normal(size=n)
    r = np.empty(n)
    r[0] = e[0]
    for i in range(1, n):
        r[i] = rho * r[i - 1] + e[i]
    return r / r.std()


def synthetic_example(rng):
    n = int(rng.choice([256, 384, 512, 768, 1024, 1536, 2048]))
    t = np.arange(n, dtype=float)
    y = _ar1(n, rng.uniform(0, 0.92), rng)
    if rng.random() < 0.3:
        y += rng.normal(0, 0.5) * (t / n) + rng.normal(0, 0.3) * (t / n) ** 2
    periods = []
    used = []
    for _ in range(rng.integers(0, 6)):
        u = np.exp(rng.uniform(np.log(max(8.0 / n, U_MIN * 1.2)), np.log(0.8)))
        j = np.digitize(u, EDGES)
        if any(abs(j - k) < 4 for k in used):
            continue
        used.append(j)
        f = u * 0.5
        amp = np.exp(rng.uniform(np.log(0.12), np.log(1.5)))
        drift = 1 + rng.uniform(0, 0.06) * np.cumsum(rng.normal(size=n)) / np.sqrt(n)
        phase = 2 * np.pi * np.cumsum(f * drift)
        env = 1 + rng.uniform(0, 0.5) * np.sin(2 * np.pi * t / n * rng.uniform(0.5, 3) + rng.uniform(0, 6))
        y += amp * np.sqrt(2) * env * np.sin(phase + rng.uniform(0, 2 * np.pi))
        periods.append(1.0 / f)
    return y, 1.0, periods


def _augment(y, dx, periods, rng):
    n = len(y)
    if n >= 128 and rng.random() < 0.8:
        m = int(rng.uniform(0.6, 1.0) * n)
        s = rng.integers(0, n - m + 1)
        y = y[s:s + m]
    y = y * rng.uniform(0.5, 2.0)
    if rng.random() < 0.5:
        y = y[::-1]
    if rng.random() < 0.5:
        y = -y
    y = y + rng.uniform(0, 0.3) * y.std() * rng.normal(size=len(y))
    return y, dx, periods


class CycleDetector:
    def __init__(self, hidden=(256, 128), seed=0):
        self.model = MLPClassifier(hidden_layer_sizes=hidden, activation="relu", solver="adam",
                                   alpha=1e-4, batch_size=128, learning_rate_init=1e-3,
                                   max_iter=5, warm_start=True, random_state=seed)
        self.trained = False
        self.examples: list[tuple[np.ndarray, float, list[float]]] = []
        self.history: list[str] = []

    # ------------------------------------------------------------ training
    def _fit_epochs(self, X, Y, epochs, progress=None, p0=0, p1=100):
        chunk = 5
        done = 0
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", ConvergenceWarning)
            while done < epochs:
                self.model.max_iter = min(chunk, epochs - done)
                self.model.fit(X, Y)
                done += self.model.max_iter
                if progress:
                    progress(int(p0 + (p1 - p0) * done / epochs))
        self.trained = True

    @staticmethod
    def make_synthetic(n_samples, seed=1, progress=None, p0=0, p1=50):
        rng = np.random.default_rng(seed)
        X, Y = [], []
        for i in range(n_samples):
            y, dx, per = synthetic_example(rng)
            X.append(features(y, dx))
            Y.append(labels_for(per, dx))
            if progress and i % 50 == 0:
                progress(int(p0 + (p1 - p0) * i / n_samples))
        return np.array(X), np.array(Y)

    def train_base(self, n_samples=4000, epochs=60, progress=None, seed=1):
        X, Y = self.make_synthetic(n_samples, seed, progress, 0, 50)
        self._fit_epochs(X, Y, epochs, progress, 50, 100)
        self.history.append(f"base: {n_samples} synthetic, {epochs} epochs")
        return self.score(X[-500:], Y[-500:])

    def add_example(self, y, dx, periods):
        self.examples.append((np.asarray(y, float).copy(), float(dx), [float(p) for p in periods]))

    def fine_tune(self, n_aug=60, n_synth=1000, epochs=30, progress=None, seed=2):
        if not self.examples:
            raise ValueError("No user examples added.")
        rng = np.random.default_rng(seed)
        X, Y = [], []
        total = len(self.examples) * n_aug
        k = 0
        for (y, dx, per) in self.examples:
            for _ in range(n_aug):
                ya, dxa, pa = _augment(y, dx, per, rng)
                if len(ya) >= 64:
                    X.append(features(ya, dxa))
                    Y.append(labels_for(pa, dxa))
                k += 1
                if progress and k % 20 == 0:
                    progress(int(40 * k / total))
        Xs, Ys = self.make_synthetic(n_synth, seed + 10, progress, 40, 60)
        X = np.vstack([np.array(X), Xs])
        Y = np.vstack([np.array(Y), Ys])
        if not self.trained:
            self._fit_epochs(X, Y, epochs, progress, 60, 100)
        else:
            self._fit_epochs(X, Y, epochs, progress, 60, 100)
        self.history.append(f"fine-tune: {len(self.examples)} examples x {n_aug} aug + {n_synth} synthetic")

    # ------------------------------------------------------------ inference
    def predict(self, y, dx, threshold=0.5):
        """Return (periods_of_bins, probability, detected list of dicts)."""
        if not self.trained:
            raise RuntimeError("Model not trained yet.")
        prob = self.model.predict_proba(features(y, dx)[None, :])[0]
        per = 1.0 / (CENTRES * 0.5 / dx)
        det = []
        for j in range(NBINS):
            lo = prob[j - 1] if j > 0 else -1
            hi = prob[j + 1] if j < NBINS - 1 else -1
            if prob[j] >= threshold and prob[j] >= lo and prob[j] > hi:
                # probability-weighted centre over the 3 neighbouring bins
                js = np.arange(max(0, j - 1), min(NBINS, j + 2))
                lu = np.average(np.log(CENTRES[js]), weights=prob[js])
                det.append({"period": 1.0 / (np.exp(lu) * 0.5 / dx), "probability": float(prob[j])})
        return per, prob, det

    def score(self, X, Y):
        P = self.model.predict_proba(X) >= 0.5
        tp = (P & (Y == 1)).sum()
        fp = (P & (Y == 0)).sum()
        fn = (~P & (Y == 1)).sum()
        prec = tp / max(tp + fp, 1)
        rec = tp / max(tp + fn, 1)
        return {"precision": float(prec), "recall": float(rec)}

    # ------------------------------------------------------------ persistence
    def save(self, path):
        with open(path, "wb") as fh:
            pickle.dump({"version": MODEL_VERSION, "model": self.model, "trained": self.trained,
                         "examples": self.examples, "history": self.history,
                         "grid": (NBINS, U_MIN, U_MAX)}, fh)

    @classmethod
    def load(cls, path):
        """Load a model saved by CycleLab. Pickle files can run code: only load trusted files."""
        with open(path, "rb") as fh:
            d = pickle.load(fh)
        if d.get("grid") != (NBINS, U_MIN, U_MAX):
            raise ValueError("Model was saved with a different feature grid.")
        obj = cls()
        obj.model, obj.trained = d["model"], d["trained"]
        obj.examples, obj.history = d.get("examples", []), d.get("history", [])
        return obj
