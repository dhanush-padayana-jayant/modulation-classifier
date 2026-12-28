import numpy as np
import pytest
from modclass import MODS, FEATURES, constellation, simulate, cumulants, features, make_dataset


@pytest.mark.parametrize("mod,size", [("BPSK", 2), ("QPSK", 4), ("8PSK", 8), ("16QAM", 16), ("64QAM", 64)])
def test_constellation_size_and_unit_power(mod, size):
    c = constellation(mod)
    assert len(c) == size and len(set(np.round(c, 9))) == size
    assert np.mean(np.abs(c) ** 2) == pytest.approx(1.0)


def test_noise_power_matches_requested_snr():
    rng = np.random.default_rng(0)
    for snr in (0, 10, 20):
        clean = simulate("QPSK", 300, 200000, 1, rng)           # essentially noiseless
        noisy_power = np.mean(np.abs(simulate("QPSK", snr, 200000, 1, rng)) ** 2)
        assert noisy_power == pytest.approx(1 + 10 ** (-snr / 10), rel=0.02)
        assert np.mean(np.abs(clean) ** 2) == pytest.approx(1.0, rel=0.02)


@pytest.mark.parametrize("mod,expected", [
    # |cumulant| values for unit-power constellations, from the literature (Swami & Sadler 2000)
    ("BPSK", {"C40": 2.0, "C42": 2.0, "C60": 16.0, "C63": 16.0}),
    ("QPSK", {"C40": 1.0, "C42": 1.0, "C63": 4.0}),
    ("8PSK", {"C40": 0.0, "C42": 1.0, "C63": 4.0}),
    ("16QAM", {"C40": 0.68, "C42": 0.68, "C63": 2.08}),
    ("64QAM", {"C40": 0.619, "C42": 0.619, "C63": 1.797}),
])
def test_cumulants_match_theory(mod, expected):
    x = simulate(mod, 80, 400000, 1, np.random.default_rng(1))
    c = cumulants(x)
    for k, v in expected.items():
        assert abs(c[k][0]) == pytest.approx(v, abs=0.08), (mod, k)


def test_features_ignore_phase_offset_and_scale():
    x = simulate("16QAM", 12, 2048, 8, np.random.default_rng(2))
    f = features(x)
    assert f.shape == (8, len(FEATURES)) and np.isfinite(f).all()
    assert np.allclose(features(x * 3.7 * np.exp(1j * 1.234)), f, atol=1e-6)


def test_features_finite_at_very_low_snr():
    for mod in MODS:
        assert np.isfinite(features(simulate(mod, -10, 1024, 20, np.random.default_rng(3)))).all()


def test_dataset_is_reproducible_and_labelled():
    a = make_dataset([0, 10], 5, 256, seed=4)
    b = make_dataset([0, 10], 5, 256, seed=4)
    assert all(np.array_equal(u, v) for u, v in zip(a, b))
    X, y, s = a
    assert X.shape == (5 * 5 * 2, len(FEATURES)) and set(y) == set(range(5)) and set(s) == {0, 10}


def test_classifier_separates_psk_orders_at_high_snr():
    """Smoke test: BPSK/QPSK/8PSK are told apart almost perfectly at 16 dB."""
    from sklearn.ensemble import RandomForestClassifier
    Xtr, ytr, _ = make_dataset([16], 150, 1024, seed=5)
    Xte, yte, _ = make_dataset([16], 100, 1024, seed=6)
    keep_tr, keep_te = ytr <= 2, yte <= 2
    m = RandomForestClassifier(n_estimators=60, random_state=0).fit(Xtr[keep_tr], ytr[keep_tr])
    assert (m.predict(Xte[keep_te]) == yte[keep_te]).mean() > 0.98
