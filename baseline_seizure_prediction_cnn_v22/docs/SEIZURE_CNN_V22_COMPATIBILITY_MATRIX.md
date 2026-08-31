# seizure-prediction-CNN / V2.2 Protocol Compatibility Matrix

**TASK_ID:** SEIZURE_CNN_V22_PROTOCOL_REPRODUCTION_V1

The decisive adaptation is the **model input representation**: the original 3D-CNN consumes
a 5D spectrogram `(None,1,C,T,F)` over a per-case channel layout (22 for CHBMIT), while the
V2.2 read-only store provides log-magnitude STFT `(53,18,70)` (time, channel, freq). This is
handled by re-shaping the V2.2 STFT directly into the CNN's channels_first layout
`(1,18,53,70)`. All **protocol** dimensions are adopted verbatim from V2.2 so the two baselines
are comparable.

| Component | Original seizure-prediction-CNN | V2.2 unified protocol | Can preserve? | Adapted reproduction |
|---|---|---|---|---|
| Model input | Raw EEG → own STFT spectrogram (None,1,22,59,·) channels_first | Precomputed STFT log-mag (53,18,70)=(T,C,F) HDF5 | Partial | Use V2.2 STFT re-shaped to (1,C,T,F) — no raw EEG / own front-end |
| Spectrogram front-end | `stft.spectrogram` + freq-band concatenation + log10 inside loader | Precomputed STFT store | **No** (precomputed) | Reuse store as-is (log-mag), no re-computation |
| EEG channels | 22 for CHBMIT (subset of bipolar) | 18 canonical bipolar | Yes (18 ≤ 22) | Use 18 from V2.2 store |
| 3D-CNN body | Conv3D(16,(C,5,5),stride(1,2,2))→pool; Conv2D(32/64,(3,3))→pool; Dropout; Dense(128); Dense(2); softmax | n/a | Yes (identity) | ported to PyTorch `SeizureCNN` |
| Optimizer | Adam lr=5e-4 | (protocol: weight/depth config) | Yes | Adam lr=5e-4 (config) |
| Norm / class balance | none documented | TRAIN-only per-fold + WeightedRandomSampler train-only | Adopt V2.2 | identical to baseline |
| Label semantics | preictal vs interictal (own split) | 30 min preictal vs clean interictal, 1:1 test match, event-LOSO | Adopt V2.2 | use V2.2 folds/labels |
| Dev split | validation slice (40%? no explicit dev) | train.csv/dev.csv/test.csv per fold | Adopt V2.2 | use V2.2 splits |
| Early stop | on val_loss+loss, patience 10 | best DEV AUC | Dev-AUC protocol | DEV-AUC patience 8 (same as baseline) |
| Metrics | acc / AUC | AUC primary + PR-AUC / AP / log-loss (patient-level macro) | Same AUC | same metrics pipeline as baseline |

## Comparability statement
Per-fold and case-level metrics are produced by the identical metric implementation
(`compute_seizure_cnn_metrics.py` vs `compute_ms_ssa_hgcn_metrics.py`) over the identical
fold splits, so `SEIZURE_CNN_V22`, `MS_SSA_HGCN_STFT_V22`, and the main experiment can be
placed in one comparison table.
