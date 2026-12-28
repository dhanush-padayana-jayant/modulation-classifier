"""Train and evaluate modulation classifiers. Run: python train.py   (about a minute on 2 CPU cores)"""
import json, time
import numpy as np
import pandas as pd
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.svm import SVC
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import confusion_matrix

from modclass import MODS, FEATURES, make_dataset

SNRS = list(range(-4, 22, 2))      # Es/N0 in dB
N_SYMBOLS = 1024                    # symbols per frame
N_TRAIN, N_TEST = 400, 300          # frames per (modulation, SNR)
SEED = 7

t0 = time.time()
Xtr, ytr, _ = make_dataset(SNRS, N_TRAIN, N_SYMBOLS, seed=SEED)
Xte, yte, ste = make_dataset(SNRS, N_TEST, N_SYMBOLS, seed=SEED + 1000)   # independent random draws
print(f"data: train {Xtr.shape}, test {Xte.shape} in {time.time() - t0:.0f}s")

models = {
    "Random forest": RandomForestClassifier(n_estimators=200, random_state=0, n_jobs=2),
    "Gradient boosting": HistGradientBoostingClassifier(max_iter=200, random_state=0),
    "SVM (RBF)": make_pipeline(StandardScaler(), SVC(C=10, gamma="scale")),
}
preds, overall = {}, {}
for name, m in models.items():
    t = time.time(); m.fit(Xtr, ytr); preds[name] = m.predict(Xte)
    overall[name] = float((preds[name] == yte).mean())
    print(f"{name}: overall test accuracy {overall[name]:.4f} ({time.time() - t:.0f}s)")

best = max(overall, key=overall.get)
rows = []
for snr in SNRS:
    mask = ste == snr
    rows.append({"snr_db": snr, **{n: float((p[mask] == yte[mask]).mean()) for n, p in preds.items()}})
df = pd.DataFrame(rows); df.to_csv("results/accuracy_by_snr.csv", index=False, float_format="%.4f")

# --- accuracy vs SNR
fig, ax = plt.subplots(figsize=(8, 5))
for name, mk in zip(models, ["o", "s", "^"]):
    ax.plot(df["snr_db"], df[name] * 100, marker=mk, label=name, lw=2)
ax.axhline(100 / len(MODS), color="gray", ls="--", label="Chance (20%)")
ax.set_xlabel("Es/N0 (dB)"); ax.set_ylabel("Test accuracy (%)"); ax.set_ylim(0, 102); ax.grid(alpha=.3)
ax.set_title(f"Modulation classification vs SNR ({N_SYMBOLS} symbols per frame, AWGN)"); ax.legend(loc="lower right")
fig.tight_layout(); fig.savefig("results/accuracy_vs_snr.png", dpi=150); plt.close(fig)

# --- confusion matrices for the best model
def cm_panel(ax, mask, title):
    cm = confusion_matrix(yte[mask], preds[best][mask], labels=range(len(MODS)))
    cm = cm / cm.sum(axis=1, keepdims=True)
    ax.imshow(cm, vmin=0, vmax=1, cmap="Blues")
    ax.set_xticks(range(len(MODS)), MODS, rotation=45); ax.set_yticks(range(len(MODS)), MODS)
    for i in range(len(MODS)):
        for j in range(len(MODS)):
            ax.text(j, i, f"{cm[i, j] * 100:.0f}", ha="center", va="center", color="white" if cm[i, j] > .5 else "black", fontsize=9)
    ax.set_title(title, fontsize=10); ax.set_xlabel("Predicted"); ax.set_ylabel("True")
panels = [(ste >= 10, "Es/N0 >= 10 dB"), (ste == 4, "Es/N0 = 4 dB"), (ste == 0, "Es/N0 = 0 dB"), (np.ones_like(ste, bool), "All SNRs")]
fig, axes = plt.subplots(1, 4, figsize=(17, 4.6))
for ax, (mask, title) in zip(axes, panels):
    cm_panel(ax, mask, f"{best}: {title}  (acc {(preds[best][mask] == yte[mask]).mean() * 100:.1f}%)")
fig.suptitle("Row-normalised confusion matrices (% of each true class)"); fig.tight_layout(); fig.savefig("results/confusion_matrices.png", dpi=150); plt.close(fig)

# --- feature importance from the random forest
rf = models["Random forest"]; imp = rf.feature_importances_; order = np.argsort(imp)
fig, ax = plt.subplots(figsize=(6.5, 4.5)); ax.barh(np.array(FEATURES)[order], imp[order], color="#2563eb")
ax.set_xlabel("Random-forest importance"); ax.set_title("Which features matter"); fig.tight_layout()
fig.savefig("results/feature_importance.png", dpi=150); plt.close(fig)

per_class = {}
for snr_lbl, mask in [("snr>=10", ste >= 10), ("snr=0", ste == 0)]:
    cm = confusion_matrix(yte[mask], preds[best][mask], labels=range(len(MODS)))
    per_class[snr_lbl] = {m: float(cm[i, i] / cm[i].sum()) for i, m in enumerate(MODS)}
metrics = {
    "setup": {"snrs_db": SNRS, "symbols_per_frame": N_SYMBOLS, "train_frames_per_class_snr": N_TRAIN,
              "test_frames_per_class_snr": N_TEST, "train_size": int(len(ytr)), "test_size": int(len(yte)), "seed": SEED},
    "overall_test_accuracy": overall, "best_model": best,
    "accuracy_by_snr": {str(r["snr_db"]): {k: v for k, v in r.items() if k != "snr_db"} for r in rows},
    "per_class_recall_best_model": per_class,
    "feature_importance_rf": {f: float(v) for f, v in zip(FEATURES, imp)},
}
json.dump(metrics, open("results/metrics.json", "w"), indent=2)
joblib.dump({"model": models[best], "mods": MODS, "n_symbols": N_SYMBOLS}, "results/model.joblib", compress=3)
print("best:", best, f"{overall[best]:.4f}"); print(df.round(3).to_string(index=False))
