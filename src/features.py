

from __future__ import annotations
import numpy as np
from typing import Tuple
from .simulation import DT

# --------------------------
# Helper di misura sul segnale
# --------------------------

def pulse_bounds(x: np.ndarray, frac: float = 0.01) -> Tuple[int, int]:
    m = float(np.max(x))
    if m <= 0:
        return 0, 0
    thr = frac * m
    idx = np.where(x >= thr)[0]
    return (int(idx[0]), int(idx[-1])) if idx.size else (0, 0)

def width_fraction(x: np.ndarray, frac: float) -> float:
    m = float(np.max(x))
    if m <= 0:
        return 0.0
    thr = frac * m
    idx = np.where(x >= thr)[0]
    return float((idx[-1] - idx[0]) * DT) if idx.size >= 2 else 0.0

def rise_fall_times(x: np.ndarray, lo: float = 0.1, hi: float = 0.9) -> Tuple[float, float]:
    m = float(np.max(x))
    if m <= 0:
        return 0.0, 0.0
    lo_thr, hi_thr = lo * m, hi * m
    idx = np.arange(len(x))
    above_lo = idx[x >= lo_thr]
    above_hi = idx[x >= hi_thr]
    if above_lo.size == 0 or above_hi.size == 0:
        return 0.0, 0.0
    t_lo_start, t_hi_start = int(above_lo[0]), int(above_hi[0])
    t_hi_end, t_lo_end = int(above_hi[-1]), int(above_lo[-1])
    return (t_hi_start - t_lo_start) * DT, (t_lo_end - t_hi_end) * DT

def spectral_centroid(x: np.ndarray) -> float:
    X = np.abs(np.fft.rfft(x))
    s = float(X.sum())
    if s == 0:
        return 0.0
    freqs = np.fft.rfftfreq(len(x), d=DT)
    return float((freqs * X).sum() / s)

def skew_and_kurtosis(seg: np.ndarray) -> Tuple[float, float]:
    """Skewness e Kurtosis (excess) con NumPy puro."""
    n = seg.size
    if n < 4:
        return 0.0, 0.0
    mu = float(seg.mean())
    var = float(((seg - mu) ** 2).mean())
    if var <= 0:
        return 0.0, 0.0
    std = var**0.5
    m3 = float(((seg - mu) ** 3).mean())
    m4 = float(((seg - mu) ** 4).mean())
    skew = m3 / (std**3)
    kurt_excess = m4 / (var**2) - 3.0
    return float(skew), float(kurt_excess)

# --------------------------
# Estrazione feature per singola waveform
# --------------------------

FEATURES = [
    "area","max_amp","fwhm","w10","w90","rise_10_90","fall_90_10","skew","kurt","spec_cent"
]

def extract_features_np(w: np.ndarray) -> np.ndarray:
    a, b = pulse_bounds(w, 0.01)
    seg = w[a:b+1] if b > a else w

    area = float(np.sum(w) * DT)
    max_amp = float(np.max(w))
    fwhm = width_fraction(w, 0.5)
    w10 = width_fraction(w, 0.1)
    w90 = width_fraction(w, 0.9)
    r, f = rise_fall_times(w, 0.1, 0.9)
    sk, ku = skew_and_kurtosis(seg)
    sc = spectral_centroid(w)

    return np.array([area, max_amp, fwhm, w10, w90, r, f, sk, ku, sc], dtype=float)

def features_from_waves(waves: np.ndarray) -> np.ndarray:
    """Costruisce la matrice (N, 10) di feature da (N, NS) waveform."""
    return np.vstack([extract_features_np(w) for w in waves])