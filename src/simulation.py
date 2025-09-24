 

from __future__ import annotations
import numpy as np
from typing import Tuple, List, Dict

# Griglia temporale
DT = 10e-9        # 10 ns (100 MHz)
NS = 1024         # ~10.24 µs
RNG = np.random.default_rng(42)

# --------------------------
# Kernel e primitive di base
# --------------------------

def _gaussian_kernel(sigma: float, dt: float) -> np.ndarray:
    if sigma <= 0:
        return np.array([1.0])
    half = int(np.ceil(6 * sigma / dt))
    t = (np.arange(-half, half + 1) * dt)
    g = np.exp(-(t**2) / (2 * sigma**2))
    g /= g.sum()
    return g

def _exp_mix(t: np.ndarray, tau1: float, tau2: float, frac1: float) -> np.ndarray:
    # somma di due decadimenti (singlet/triplet)
    e1 = np.exp(-t / tau1) / max(tau1, 1e-30)
    e2 = np.exp(-t / tau2) / max(tau2, 1e-30)
    return frac1 * e1 + (1.0 - frac1) * e2

def _conv_full(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return np.convolve(a, b, mode="full")

# --------------------------
# Kernel fisici S1 / S2
# --------------------------

def s1_kernel(
    dt: float = DT,
    singlet_tau: float = 2.2e-9,
    triplet_tau: float = 27e-9,
    singlet_frac: float = 0.35,
    pmt_sigma: float = 18e-9,
) -> np.ndarray:
    # core (singlet+triplet)
    tmax = int(np.ceil(8 * max(singlet_tau, triplet_tau) / dt))
    t = np.arange(tmax) * dt
    core = _exp_mix(t, singlet_tau, triplet_tau, singlet_frac)
    # risposta PMT gaussiana
    g = _gaussian_kernel(pmt_sigma, dt)
    k = _conv_full(core, g)
    m = k.max() if k.size else 1.0
    return k / (m if m != 0 else 1.0)

def s2_kernel(
    dt: float = DT,
    width: float = 0.8e-6,
    sigma: float = 0.35e-6,
) -> np.ndarray:
    # boxcar (transito nel gas) * gauss (diffusione)
    n_box = max(1, int(width / dt))
    box = np.ones(n_box)
    g = _gaussian_kernel(sigma, dt)
    k = _conv_full(box, g)
    m = k.max() if k.size else 1.0
    return k / (m if m != 0 else 1.0)

# --------------------------
# Utility posa impulso + rumore base
# --------------------------

def add_noise(sig: np.ndarray, sigma: float = 0.12) -> np.ndarray:
    return sig + RNG.normal(0, sigma, size=sig.shape)

def place_pulse(pulse: np.ndarray, t0_index: int, length: int = NS) -> np.ndarray:
    out = np.zeros(length)
    if t0_index >= length:
        return out
    n = min(len(pulse), length - t0_index)
    if n > 0:
        out[t0_index:t0_index + n] = pulse[:n]
    return out

# --------------------------
# Generatori S1 / S2 / SE (puliti)
# --------------------------

def gen_S1() -> np.ndarray:
    k = s1_kernel(
        DT,
        singlet_frac=np.clip(RNG.normal(0.35, 0.08), 0.1, 0.9),
        pmt_sigma=np.clip(RNG.normal(18e-9, 5e-9), 8e-9, 35e-9),
    )
    area = np.clip(RNG.lognormal(np.log(8.0), 0.35), 1.5, 100.0)
    k_area = k.sum() * DT
    pulse = (area / k_area) * k
    t0 = int(np.clip(RNG.uniform(0.5e-6, 1.5e-6) / DT, 0, NS - 1))
    return add_noise(place_pulse(pulse, t0), sigma=0.10)

def gen_S2() -> np.ndarray:
    k = s2_kernel(
        DT,
        width=np.clip(RNG.normal(1.2e-6, 0.25e-6), 0.5e-6, 2.0e-6),
        sigma=np.clip(RNG.normal(0.6e-6, 0.25e-6), 0.15e-6, 1.2e-6),
    )
    area = np.clip(RNG.lognormal(np.log(600.0), 0.35), 80.0, 5000.0)
    k_area = k.sum() * DT
    pulse = (area / k_area) * k
    t0 = int(np.clip(RNG.uniform(1.0e-6, 2.0e-6) / DT, 0, NS - 1))
    return add_noise(place_pulse(pulse, t0), sigma=0.18)

def gen_SE() -> np.ndarray:
    k = s2_kernel(
        DT,
        width=np.clip(RNG.normal(1.0e-6, 0.20e-6), 0.4e-6, 1.6e-6),
        sigma=np.clip(RNG.normal(0.4e-6, 0.15e-6), 0.1e-6, 1.0e-6),
    )
    area = np.clip(RNG.lognormal(np.log(35.0), 0.30), 8.0, 200.0)
    k_area = k.sum() * DT
    pulse = (area / k_area) * k
    t0 = int(np.clip(RNG.uniform(0.6e-6, 2.5e-6) / DT, 0, NS - 1))
    return add_noise(place_pulse(pulse, t0), sigma=0.12)

# --------------------------
# “Hard mode”: rumori & artefatti realistici
# --------------------------

def _white_noise(level: float = 0.1) -> np.ndarray:
    return RNG.normal(0.0, level, size=NS)

def _pink_noise(level: float = 0.05) -> np.ndarray:
    """1/f approx via shaping in frequenza (semplice, stabile)."""
    n = NS
    X = RNG.normal(size=n) + 1j * RNG.normal(size=n)
    freqs = np.fft.rfftfreq(n, d=DT)
    H = np.ones_like(freqs)
    H[1:] = 1.0 / np.sqrt(freqs[1:])  # ~1/sqrt(f)
    Xr = np.fft.rfft(X)
    Y = Xr * H
    y = np.fft.irfft(Y, n=n).real
    y = y / (np.std(y) + 1e-12) * level
    return y

def _baseline_drift(level: float = 0.05) -> np.ndarray:
    """Wander lento: random walk filtrato."""
    w = RNG.normal(0, level*0.1, size=NS).cumsum()
    # smooth semplice
    k = np.ones(25) / 25.0
    w = np.convolve(w, k, mode="same")
    return w

def _undershoot_overshoot(x: np.ndarray, alpha: float = 0.02) -> np.ndarray:
    """Piccolo artefatto lato elettronica (feedback semplice)."""
    y = x.copy()
    y[1:] += -alpha * x[:-1]
    return y

def _afterpulses(x: np.ndarray, prob: float = 0.2) -> np.ndarray:
    """Aggiunge piccoli impulsi ritardati."""
    y = x.copy()
    if RNG.random() < prob:
        delay = RNG.integers(int(0.2e-6/DT), int(1.0e-6/DT))
        amp = RNG.uniform(0.02, 0.08) * (np.max(x) if np.max(x) > 0 else 1.0)
        if delay < NS:
            y[delay:delay+3] += amp
    return y

def corrupt_waveform(x: np.ndarray, level: str = "medium") -> np.ndarray:
    """
    Applica combinazioni di white/pink noise, drift, undershoot/overshoot, afterpulses.
    level: 'light' | 'medium' | 'hard'
    """
    cfg = {
        "light":  dict(w=0.06, p=0.03, drift=0.02, alpha=0.01, ap=0.1),
        "medium": dict(w=0.10, p=0.05, drift=0.05, alpha=0.02, ap=0.2),
        "hard":   dict(w=0.16, p=0.08, drift=0.08, alpha=0.03, ap=0.3),
    }[level]
    y = x + _white_noise(cfg["w"]) + _pink_noise(cfg["p"]) + _baseline_drift(cfg["drift"])
    y = _undershoot_overshoot(y, cfg["alpha"])
    y = _afterpulses(y, cfg["ap"])
    return y

def pileup_mix(a: np.ndarray, b: np.ndarray, offset_samples: int) -> np.ndarray:
    """Somma due waveform con offset (pile-up)."""
    out = a.copy()
    if offset_samples >= 0:
        if offset_samples < NS:
            n = min(NS - offset_samples, NS)
            out[offset_samples:offset_samples + n] += b[:n]
    else:
        # b inizia prima
        off = -offset_samples
        n = min(NS - off, NS)
        out[:n] += b[off:off + n]
    return out

# --------------------------
# Dataset: includi hard mode + mix
# --------------------------

def _one_clean(lab: str) -> np.ndarray:
    return {"S1": gen_S1, "S2": gen_S2, "SE": gen_SE}[lab]()

def make_dataset(
    n_per_class: int = 800,
    hard_mode: bool = False,
    hard_level: str = "medium",
    mix_prob: float = 0.15,
    seed: int | None = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Crea dataset bilanciato. Se hard_mode=True, applica corruzioni realistiche e,
    con probabilità mix_prob, crea pile-up mescolando due impulsi (anche di classi diverse).
    Label: teniamo la classe del primo impulso (dominante).
    """
    if seed is not None:
        global RNG
        RNG = np.random.default_rng(seed)

    labs = ["S1", "S2", "SE"]
    waves, y = [], []

    for lab in labs:
        for _ in range(n_per_class):
            w = _one_clean(lab)

            # mix/pile-up (caso difficile)
            if RNG.random() < mix_prob:
                other = _one_clean(labs[RNG.integers(0, 3)])
                offset = int(RNG.integers(-int(0.6e-6/DT), int(0.6e-6/DT)))
                w = pileup_mix(w, other, offset)

            # corruzioni realistiche
            if hard_mode:
                w = corrupt_waveform(w, level=hard_level)

            waves.append(w)
            y.append(lab)

    return np.stack(waves, 0), np.array(y)