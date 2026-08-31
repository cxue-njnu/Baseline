# MS-SSA-HGCN / V2.2 Compatibility Matrix

**TASK_ID:** MS_SSA_HGCN_V22_PROTOCOL_ALIGNED_BASELINE_REPRODUCTION_V1
**Verdict of this matrix:** the decisive incompatibility is the *model input representation*:
Original needs raw EEG time series; V2.2 read-only only provides lossy log-magnitude STFT + FC (no raw EEG, no phase).

| Component | Original MS-SSA-HGCN | V2.2 unified protocol | Can preserve? | Required adaptation |
|---|---|---|---|---|
| Model input | Raw EEG time series (B,1,18,T=1280); 5s @256Hz; internal wavelet/SSM front-end | STFT log-mag (53,18,70) + dynamic FC (53,18,18) HDF5 stores | **NO** — data absent | **BLOCKED**: cannot construct raw input from read-only store (blocker) |
| Segmentation | 5s window @256; step 1s preictal/interictal; non-overlap interictal | 30s non-overlap clips (OUTER_CLIP_SEC=30, stride 30) | n/a (input gate blocks) | n/a |
| EEG channels | 18 (matches V2.2 CANONICAL_CHANNELS order differs; original uses bipolar names + T8-P8-0 variants) | 18 canonical bipolar | Partial (same count) | channel-name/order mapping |
| Frequency representation | Internal learned wavelet + haar DWT + multi-band (gamma..delta) on raw time | Precomputed 1-70Hz log-magnitude STFT | **NO** — representation differs fundamentally | blocked by input gate |
| Graph | Hybrid static(trainable)+dynamic(similarity MLP)+positional, 18 local +5 global nodes; sample-specific | V2.2 uses static SC + dynamic FC (Pearson affinity) as graph inputs (different methodology) | Graph *methodology* differs; must follow original not borrow G3 SC/FC | If input were available, build original graph on 18 nodes |
| Labels | Preictal(15min default) vs interictal vs ictal-included | Preictal(30min, [onset-35,onset-5)) vs clean interictal; 1:1 test match | Use V2.2 labels (frozen) | adopt V2.2 label protocol |
| LOSO | LOOCV (leave-one-seizure) patient-specific | event-LOSO patient-specific, 117 folds | Use V2.2 folds (frozen) | adopt V2.2 folds |
| Negatives | random-balanced interictal (fixed non-seizure files, no 4h exclusion) | clean-interictal 1:1 matched, 4h exclusion, per-fold | Use V2.2 negatives | adopt V2.2 |
| Normalization | raw EEG (no documented global norm) | TRAIN-only scaler per fold | TRAIN-only | adopt TRAIN-only |
| Train/dev/test | no explicit dev (validation AUC used for early stop) | train.csv / dev.csv / test.csv per fold | Use V2.2 splits | adopt V2.2 |
| Metrics | acc/sens/spec/prec/F1/AUC | AUC (patient-level primary), PR-AUC, k-of-n etc. | Compatible AUC | adopt V2.2 metrics pipeline |

## Required adaptation, summarized (if input had existed)
If raw EEG were available, the adaptation would be: keep MS-SSA-HGCN model modules verbatim (source_adapted copy), feed (B,1,18,1280) built from V2.2 clips, use V2.2 folds/labels/negatives, TRAIN-only normalization, DEV-based checkpoint selection, result JSON/CSV/DONE schema matching v22_runs.

## Consequences for architecture fidelity
- ARCHITECTURE_FIDELITY would be HIGH if the raw input could be fed - model math untouched.
- Because the raw input is absent, we are at the input gate, which is BLOCKED.