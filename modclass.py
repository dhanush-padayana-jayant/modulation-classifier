"""Signal simulation and feature extraction for automatic modulation classification.

Model: N complex baseband symbols of one modulation, unit average power, a random carrier phase
offset, plus complex AWGN at a given Es/N0 (dB). Perfect timing and no fading: this is the textbook
baseline, not a real radio channel.
"""
import numpy as np

MODS = ["BPSK", "QPSK", "8PSK", "16QAM", "64QAM"]
FEATURES = [
    "|C20|", "|C40|", "|C41|", "|C42|", "|C60|", "|C61|", "|C62|", "|C63|",
    "amp_cv", "amp_kurt", "amp_skew", "phase4_conc", "phase8_conc",
]


def constellation(mod):
    """Unit-average-power constellation points."""
    if mod == "BPSK":
        pts = np.array([-1.0, 1.0], dtype=complex)
    elif mod == "QPSK":
        pts = np.exp(1j * (np.pi / 4 + np.pi / 2 * np.arange(4)))
    elif mod == "8PSK":
        pts = np.exp(1j * 2 * np.pi * np.arange(8) / 8)
    elif mod in ("16QAM", "64QAM"):
        m = int(mod[:-3])
        side = int(np.sqrt(m))
        lv = np.arange(-(side - 1), side, 2)
        pts = (lv[:, None] + 1j * lv[None, :]).ravel()
    else:
        raise ValueError(f"unknown modulation {mod}")
    return pts / np.sqrt(np.mean(np.abs(pts) ** 2))


def simulate(mod, snr_db, n_symbols, n_frames, rng):
    """Returns an (n_frames, n_symbols) complex array."""
    pts = constellation(mod)
    x = pts[rng.integers(0, len(pts), size=(n_frames, n_symbols))]
    x = x * np.exp(1j * rng.uniform(0, 2 * np.pi, size=(n_frames, 1)))
    sigma = np.sqrt(10 ** (-snr_db / 10) / 2)
    noise = sigma * (rng.standard_normal(x.shape) + 1j * rng.standard_normal(x.shape))
    return x + noise


def cumulants(x):
    """Sample cumulants (Swami & Sadler 2000) of each row of x, normalised by C21^(order/2).
    Returns a dict of complex arrays, one value per frame."""
    x = x - x.mean(axis=1, keepdims=True)
    xc = np.conj(x)
    M = lambda p, q: np.mean(x ** (p - q) * xc ** q, axis=1)
    M20, M21, M22 = M(2, 0), M(2, 1), M(2, 2)
    M40, M41, M42, M43 = M(4, 0), M(4, 1), M(4, 2), M(4, 3)
    M60, M61, M62, M63 = M(6, 0), M(6, 1), M(6, 2), M(6, 3)
    C20 = M20
    C21 = M21
    C40 = M40 - 3 * M20 ** 2
    C41 = M41 - 3 * M20 * M21
    C42 = M42 - np.abs(M20) ** 2 - 2 * M21 ** 2
    C60 = M60 - 15 * M20 * M40 + 30 * M20 ** 3
    C61 = M61 - 5 * M21 * M40 - 10 * M20 * M41 + 30 * M20 ** 2 * M21
    C62 = M62 - 6 * M20 * M42 - 8 * M21 * M41 - M22 * M40 + 6 * M20 ** 2 * M22 + 24 * M21 ** 2 * M20
    C63 = M63 - 9 * M21 * M42 + 12 * M21 ** 3 - 3 * M20 * M43 - 3 * M22 * M41 + 18 * M20 * M21 * M22
    p = C21.real
    return {"C20": C20 / p, "C40": C40 / p ** 2, "C41": C41 / p ** 2, "C42": C42 / p ** 2,
            "C60": C60 / p ** 3, "C61": C61 / p ** 3, "C62": C62 / p ** 3, "C63": C63 / p ** 3}


def features(x):
    """Feature matrix (n_frames, len(FEATURES)). All features are invariant to the carrier phase offset
    and to the signal scale; none uses the SNR, which the receiver would not know."""
    c = cumulants(x)
    a = np.abs(x)
    a = a / a.mean(axis=1, keepdims=True)
    am = a - 1.0
    var = np.mean(am ** 2, axis=1)
    amp_cv = np.sqrt(var)
    amp_kurt = np.mean(am ** 4, axis=1) / np.maximum(var ** 2, 1e-12)
    amp_skew = np.mean(am ** 3, axis=1) / np.maximum(var ** 1.5, 1e-12)
    ph = x / np.maximum(np.abs(x), 1e-12)
    conc4 = np.abs(np.mean(ph ** 4, axis=1))   # high for QPSK-like rotational symmetry
    conc8 = np.abs(np.mean(ph ** 8, axis=1))   # high for 8PSK
    cols = [np.abs(c["C20"]), np.abs(c["C40"]), np.abs(c["C41"]), np.abs(c["C42"]),
            np.abs(c["C60"]), np.abs(c["C61"]), np.abs(c["C62"]), np.abs(c["C63"]),
            amp_cv, amp_kurt, amp_skew, conc4, conc8]
    return np.stack(cols, axis=1)


def make_dataset(snrs, n_per, n_symbols, seed):
    """Features, labels (index into MODS) and SNRs for n_per frames of every (modulation, SNR) pair."""
    rng = np.random.default_rng(seed)
    X, y, s = [], [], []
    for mi, mod in enumerate(MODS):
        for snr in snrs:
            f = features(simulate(mod, snr, n_symbols, n_per, rng))
            X.append(f); y.append(np.full(n_per, mi)); s.append(np.full(n_per, snr))
    return np.concatenate(X), np.concatenate(y), np.concatenate(s)
