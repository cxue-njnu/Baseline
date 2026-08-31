# MS-SSA-HGCN V2.2 Input Reproducibility Gate

**TASK_ID:** MS_SSA_HGCN_V22_PROTOCOL_ALIGNED_BASELINE_REPRODUCTION_V1

## Verdict
**INPUT_REPRODUCTION_STATUS = BLOCKED**

**BLOCKED reason code:** BLOCKED_FROM_CLAIMING_EXACT_MS_SSA_HGCN_BASELINE

## What the original model strictly requires
- Raw multi-channel EEG time series as (B, 1, 18, T) with T = 5s * 256Hz = 1280 samples (default).
- The front-end (models/mtfe.py) applies a learned temporal conv (kernel 3 on time axis) directly to raw samples, then WaveletTransform / TemporalDownsample(SSM) / HaarWaveletDownsample.
- There is no code path in the original that consumes a precomputed STFT/spectrogram/PSD/connectivity tensor.

## What the read-only V2.2 package provides
- Per clip: stft (53, 18, 70) = 1-70 Hz **log-magnitude** spectrogram, 1s Hann window, 0.5s hop.
- fc (53, 18, 18) dynamic Pearson affinity.
- clip_id, label, timestamps.
- NO raw time series. NO phase (STFT stores only log|X|).

## Why it is BLOCKED, not APPROXIMATE_ONLY
1. **Lossy representation**: V2.2 stores log-magnitude STFT. Phase is discarded. Raw 7680-sample (30s) time segments cannot be reconstructed from a (53,18,70) log-mag spectrogram (`np.log(|X|+eps)`) — inversion is mathematically impossible without phase.
2. **Model math mismatch**: feeding a (53,18,70) or re-shaped STFT into MTFE.InputProjection(nn.Conv2d(1,...)) / the wavelet-SSM front-end that expects raw time would be a *semantic substitution*, exactly what the task forbids ('hidden substitute-input then claim original reproduction').
3. **No raw source present**: the raw CHB-MIT EDF source (paths.py: F:\seizure pred\Train_CHB_MIT\chb-mit-scalp-eeg-database-1.0.0) is NOT present — F: drive does not exist in this environment; no .edf / raw .npy found under E:\seizure pred.
4. Per task rule set, APPROXIMATE_ONLY means 'can only approximate with a different representation' — but here we cannot even *faithfully* approximate because the required representation (raw EEG) is entirely absent and the read-only package forbids adding it.

## What would unblock it (required for a faithful baseline)
- Provide read-only access to the raw CHB-MIT EDF files (the F:\seizure pred\Train_CHB_MIT\chb-mit-scalp-eeg-database-1.0.0 tree, or an equivalent raw EEG source for the 117 V2.2 folds), allowing reconstruction of (B,1,18,T) raw clips via the author's edf_reader preprocessing (0-64Hz bandpass already applied at clip build; then 256Hz resample + clip extraction).
- OR store an additional unbiased raw-time / magnitude-and-phase representation per clip in the V2.2 feature store (would require owner authorization to augment the read-only package).

## What was NOT done (fail-closed policy)
- No approximate baseline was trained on STFT/FC while claiming to be the original MS-SSA-HGCN.
- No 1-fold pilot was run (pilot requires valid original input first).
- No weights/checkpoints trained. No result JSON, no prediction CSV produced.
- V2_2_FULL_PACKAGE was not modified. Key protocol files' SHA256 recorded before/after (audits/V22_KEY_PROTOCOL_SHA256_BASELINE.json).