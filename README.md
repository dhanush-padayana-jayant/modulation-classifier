# Automatic modulation classification (BPSK / QPSK / 8PSK / 16QAM / 64QAM)

A small, fully reproducible study: simulate digital modulations through an AWGN channel, extract
**higher-order cumulant** and amplitude/phase features, train classifiers, and measure **accuracy versus SNR**.
It comes from my ECE background (M.Tech, IIT Bhilai) and is a textbook-style baseline, not a real-radio system.

![accuracy vs SNR](results/accuracy_vs_snr.png)

## Setup (what is actually simulated)

| | |
|---|---|
| Classes | BPSK, QPSK, 8PSK, 16QAM, 64QAM (unit average power) |
| Channel | complex AWGN, Es/N0 from -4 to 20 dB in 2 dB steps (13 values) |
| Impairments | random carrier phase offset per frame. **Perfect** timing/symbol sync, no fading, no frequency offset, no pulse shaping |
| Frame | 1024 symbols |
| Data | train: 400 frames per (class, SNR) = 26,000. Test: 300 per (class, SNR) = 19,500, drawn independently |
| Features (13) | magnitudes of cumulants C20, C40, C41, C42, C60, C61, C62, C63 (normalised by C21 powers), amplitude coefficient of variation / kurtosis / skewness, phase concentration at 4th and 8th power |
| Models | random forest, histogram gradient boosting, RBF SVM, **one model trained on all SNRs**. The SNR is *not* given to the model |

The cumulant code is checked against published theoretical values (e.g. noiseless BPSK |C40| = 2, |C63| = 16; QPSK |C63| = 4; 16QAM |C40| = 0.68) in `test_modclass.py`.

## Results (measured, `python train.py`)

Overall test accuracy over all SNRs: **SVM 79.5%**, random forest 79.3%, gradient boosting 79.1%.
With 19,500 test frames the binomial standard error is about 0.3 percentage points, so the three models are **not meaningfully different**. I ran one seed and did not compute confidence intervals.

Accuracy by SNR (SVM, full table for all models in `results/accuracy_by_snr.csv`):

| Es/N0 | -4 dB | 0 dB | 4 dB | 8 dB | 12 dB | 16 dB | 20 dB |
|---|---|---|---|---|---|---|---|
| accuracy | 42.3% | 60.2% | 77.1% | 81.7% | 93.3% | 99.6% | 97.7% |

![confusion matrices](results/confusion_matrices.png)

What the confusion matrices show:
- **BPSK is always identified**, and QPSK and 8PSK are 100% correct from 4 dB up (in this simulation).
- Almost all remaining errors are **16QAM vs 64QAM**. At 4 dB, 87% of 16QAM frames are called 64QAM. For Es/N0 >= 10 dB the recall is 83% (16QAM) and 94% (64QAM).
- At 0 dB QPSK recall drops to 38% and 16QAM to 0%: with 1024 noisy symbols the cumulants of these classes overlap.
- 64QAM recall in a fresh draw of 1000 frames per class was 96.9% at 16 dB and 91.3% at 20 dB, so accuracy dips at the highest SNR. I did not investigate the cause. A plausible reason is that a model that does not know the SNR must trade 64QAM at high SNR against 16QAM at moderate SNR, but I have **not tested** that explanation.

![feature importance](results/feature_importance.png)

## Limitations

- Pure simulation with the same generator for training and testing. Nothing here shows it would work on over-the-air recordings (frequency offset, fading, multipath, filtering, unknown symbol timing would all hurt).
- Es/N0 here is per symbol; do not compare these dB values directly with papers that use Eb/N0 or SNR per sample without converting.
- Longer frames or an SNR estimate as an extra input would very likely improve 16QAM/64QAM separation. That is untested here.

## Run it

```bash
pip install -r requirements.txt
python train.py                      # ~1 minute on 2 cores; writes results/*
python predict.py --mod 16QAM --snr 14 --frames 200
pytest -q                            # 15 tests
```

## Files

- `modclass.py`: constellations, channel, cumulants, features
- `train.py`: dataset, training, plots, `results/metrics.json`
- `predict.py`: classify simulated frames with the saved model (`results/model.joblib`, produced by `train.py`)
- `test_modclass.py`: unit and smoke tests
