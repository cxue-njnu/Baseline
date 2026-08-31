# seizure-prediction-CNN → V2.2 Reproduction : Original vs Adapted Diff

**TASK_ID:** SEIZURE_CNN_V22_PROTOCOL_REPRODUCTION_V1
**Original source:** `source_original/seizure-prediction-CNN-master` (Keras 3D-CNN, Truong et al. style)
**Adapted source:** `source_adapted/` (PyTorch, protocol-aligned reproduction)

This document records every design decision taken when re-implementing the original
seizure-prediction-CNN as a PyTorch reproduction that runs under **exactly the same
run-mode / protocol / output-schema** as `baseline_ms_ssa_hgcn_v22`, so the two baselines
and the main experiment are directly comparable.

## What stays identical (protocol — shared with baseline)
| Item | Value |
|---|---|
| Data root | `V2_2_FULL_PACKAGE` (read-only) |
| Folds | `v2_2_literature_aligned/folds/patient_event_loso` (117 event-LOSO folds) |
| Fold splits | `train.csv` / `dev.csv` / `test.csv` per fold; disjoint clip_ids |
| Preictal / SPH / exclusion | 30 min preictal, 5 min SPH, 4 h interictal exclusion (frozen in the folds) |
| Input store | V2.2 STFT `(N,53,18,70)` = (sample, time, channel, freq) |
| Feature lookup | `feature_index_v2_2.csv` → incremental / reused HDF5 stores |
| Normalization | TRAIN-only per-fold z-norm by frequency bin (leak-free) |
| Class balance | `WeightedRandomSampler` over TRAIN only (manual-seeded generator) |
| Checkpoint selection | best DEV AUC; TEST evaluated once at the end |
| Seed | 42; `CUBLAS_WORKSPACE_CONFIG=:16:8`, deterministic cuBLAS/cudnn |
| Result schema | `results/<model>_<fold>.json` + `_predictions.csv` + `.done.json` |
| Run mode | `python run_seizure_cnn_v22.py --seed 42 --device cuda --batch 32 --parallel 1` (+ per-fold / DONE-resume) |

## What changes (the model + host framework)
| Component | Original (Keras) | Adapted (PyTorch `seizure_cnn_lite`) |
|---|---|---|
| Framework | TensorFlow/Keras 1.x-era (`keras.layers`, channels_first) | PyTorch `torch.nn` |
| Model class | `ConvNN` in `models/cnn.py` | `SeizureCNN` in `seizure_cnn_lite/network_cnn.py` |
| Input | 5D spectrogram `(None,1,C,T,F)`, channels_first | `(B,1,C,T,F)` channels_first, built from `(53,18,70)` |
| BatchNorm placement | `BatchNormalization(axis=2)` on 5D / `mode=0` on 4D | idiomatic `BatchNorm3d(1)` / `BatchNorm2d(...)` on conv channels (equivalent normalizing role, documented axis remap) |
| Conv3D stage | `Conv3D(16,(C,5,5),stride(1,2,2))` + `MaxPool3D((1,2,2),same)` | `nn.Conv3d(1,16,(C,5,5),stride(1,2,2))` + `nn.MaxPool3d((1,2,2),2)` (no pad + floor; dimensions preserved) |
| Conv2D stages | `Conv2D(32,(3,3))`→ReLU→`MaxPool2D(2)` ; `Conv2D(64,(3,3))`→ReLU→`MaxPool2D(2)` | identical structure (`conv2`/`conv3`, `pool2`/`pool3`) |
| Head | Flatten → Dropout(0.5) → Dense(128,sigmoid) → Dropout(0.5) → Dense(2) → softmax(/temp) | Flatten → Dropout → Dense(128,sigmoid) → Dropout → Dense(2) logits; `temperature` preserved |
| Optimizer | Adam lr=5e-4, no weight decay | Adam lr=5e-4 (config), weight_decay per config (0.0) |
| Loss | categorical_crossentropy | CrossEntropyLoss on 2-class logits |
| Early stop | `MyEarlyStopping` on `val_loss+loss`, patience 10 ; checkpoint on `val_loss+loss` | early stop on **DEV AUC** patience 8 (protocol-aligned, same as baseline) |
| Output probability | softmax[**:,1**] | `softmax(model(x))[:,1]` → sigmoid-probability semantics (same as baseline) |

## Input representation decision
V2.2 provides only log-magnitude STFT `(T,C,F)`; the original raw EEG / its own
spectrogram front-end are not available (raw EDF source absent in this environment —
same blocker documented for the MS-SSA-HGCN baseline). Per the confirmed decision, the
V2.2 STFT store `(53,18,70)` is re-shaped to the CNN's channels-first 5D tensor
`(1,18,53,70)` with `(channel,time,freq)` axes — exactly the axis order the author's
`stft.spectrogram(...)->transpose(2,1,0)->reshape(-1,1,C,T,F)` produced for CHBMIT. No
raw-EEG reconstruction is attempted.

## Structural fidelity / implications for comparability
- All **protocol** dimensions are shared verbatim with `baseline_ms_ssa_hgcn_v22`, so
  per-fold AUC / AP / PR-AUC / log-loss are computed by the *same* metric function on the
  *same* fold splits and labels.
- The **architecture** is a faithful-but-idiomatic port; small numerical divergences vs
  the original Keras implementation are expected (BN axis handling, pooling padding
  convention, weight init via xavier uniform). This mirrors the baseline, which also ported
  the author architecture into PyTorch with a documented front-end substitution.
- Normalizer / sampler / scheduler all match the baseline's protocol to keep the two
  baselines and the main experiment on one fair footing.

## Data leakage risk
None introduced: no writes to `V2_2_FULL_PACKAGE`; normalization TRAIN-only; pairwise
overlap asserts enforced per fold; TEST evaluated once.
