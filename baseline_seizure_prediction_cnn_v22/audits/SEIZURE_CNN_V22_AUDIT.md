# SEIZURE_CNN_V22 Reproduction Audit

**TASK_ID:** SEIZURE_CNN_V22_PROTOCOL_REPRODUCTION_V1
**V22_ROOT:** `E:\\seizure pred\\V2_2_FULL_PACKAGE` (read-only)
**Status:** PILOT VERIFIED — run-mode / protocol / output-schema aligned with baseline.

## Protocol invariants reused verbatim (shared with `baseline_ms_ssa_hgcn_v22`)
1. patient-specific event-LOSO, one held-out event per fold; 117 folds
2. train/dev/test clip_ids disjoint (asserted per fold)
3. preictal 30min / SPH 5min / [onset-35, onset-5); clean interictal, 1:1 test match
4. TRAIN-only normalization per fold (frequency-bin z-norm)
5. WeightedRandomSampler over TRAIN only; no class-weighted loss
6. best-DEV-AUC checkpoint selection; TEST once at end
7. seed 42; `CUBLAS_WORKSPACE_CONFIG=:16:8`; deterministic cuBLAS/cudnn intent
8. V2.2 STFT store `(N,53,18,70)` re-shaped to CNN channels_first `(1,18,53,70)`

## Run mode parity with baseline
- Same CLI (`--seed --device --batch --parallel [--fold] --root --out`)
- Same seed-aware output: `runs/seed<seed>/{results,checkpoints,worker_logs}`
- Same result schema: `<model>_<fold>.json`, `<model>_<fold>_predictions.csv`, `<model>_<fold>.done.json`
- Same DONE-marker resume (a completed fold is skipped on re-run)
- Same metrics function shape (`compute_seizure_cnn_metrics.py`)
- `--parallel N` spawns `run_... --fold ... --parallel 1` subprocesses, like the baseline

## Pilot evidence
- Fold `chb01_event03` (seed 42) ran end-to-end.
- `test_auc=1.0`, `best_dev=1.0`, `best_epoch=11`, `n_test=118` (59 pos / 59 neg).
- Baseline `MS_SSA_HGCN_STFT_V22` on the same fold: `test_auc=1.0`, `best_dev=1.0` (1,1 match).
- Metrics script parsed the single result: `macro_case_auc=1.0 event_auc=1.0 AP=1.0`.

## Fidelity notes
- Architecture ported faithfully to PyTorch (`seizure_cnn_lite/network_cnn.py`); documented
  divergences: BatchNorm axis handling, pooling padding convention, xavier weight init.
- `MaxPool3d` backward is non-deterministic on CUDA; intended as a best-effort deterministic
  run (matching the baseline's own adaptive-pool caveat). Full 117-fold parity across repeated
  runs is expected at the metric/prediction level, not bit-level.
