"""Classify simulated frames with the model saved by train.py.
Example: python predict.py --mod 16QAM --snr 14 --frames 200"""
import argparse
from collections import Counter
import joblib
import numpy as np
from modclass import MODS, simulate, features

ap = argparse.ArgumentParser()
ap.add_argument("--mod", choices=MODS, required=True, help="true modulation to simulate")
ap.add_argument("--snr", type=float, required=True, help="Es/N0 in dB")
ap.add_argument("--frames", type=int, default=100)
ap.add_argument("--seed", type=int, default=1)
a = ap.parse_args()

bundle = joblib.load("results/model.joblib")
x = simulate(a.mod, a.snr, bundle["n_symbols"], a.frames, np.random.default_rng(a.seed))
pred = bundle["model"].predict(features(x))
counts = Counter(bundle["mods"][i] for i in pred)
print(f"true {a.mod} at {a.snr:g} dB, {a.frames} frames of {bundle['n_symbols']} symbols")
for m in MODS:
    print(f"  {m:6s} {counts.get(m, 0):4d}  ({100 * counts.get(m, 0) / a.frames:.0f}%)")
print(f"accuracy {100 * counts.get(a.mod, 0) / a.frames:.0f}%")
