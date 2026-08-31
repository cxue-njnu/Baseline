# baseline_seizure_prediction_cnn_v22

Reproduction of the **seizure-prediction-CNN** (`seizure-prediction-CNN-master.zip`, a Keras
3D-CNN / Truong et al. style) adapted to run under **exactly the same run-mode, protocol and
output-schema** as `baseline_ms_ssa_hgcn_v22`, so it can be fairly compared with the main
experiment and the MS-SSA-HGCN baseline on the shared V2.2 event-LOSO protocol.

## Layout (mirrors `baseline_ms_ssa_hgcn_v22`)
```
compute_seizure_cnn_metrics.py      # metric pipeline (identical math to baseline's)
configs/seizure_cnn_v22_seed42.json # frozen hyperparameters
docs/                               # adaptation diff + compatibility matrix
audits/                             # (optional) audit records
source_original/                    # original Keras source (unmodified, for reference)
source_adapted/                     # PyTorch reproduction (this is what runs)
    run_seizure_cnn_v22.py          # supervisor + CLI (same args/DONE-resume as baseline)
    train_cnn.py                    # training loop (same protocol as baseline train_v22.py)
    folds_cnn.py                    # fold loader (same folds / overlap asserts)
    dataset_cnn.py                  # V2.2 STFT store -> (1,C,T,F) tensors
    normalization.py                # TRAIN-only per-fold z-norm
    seizure_cnn_lite/network_cnn.py # PyTorch port of the 3D-CNN
runs/seed<seed>/{results,checkpoints,worker_logs}   # outputs (schema = baseline)
metrics/seed<seed>/                 # aggregate metrics
tests/                              # smoke tests
```

## Run
```
python source_adapted/run_seizure_cnn_v22.py --seed 42 --device cuda --batch 32 --parallel 1
python source_adapted/run_seizure_cnn_v22.py --seed 42 --device cuda --fold chb01_event03
python compute_seizure_cnn_metrics.py --seed 42
```
The runner reuses `V2_2_FULL_PACKAGE` folds and STFT stores (read-only), writes the standard
result JSON / predictions CSV / DONE-marker, and skips already-DONE folds on re-run (resume).

> **Note:** the PyTorch environment used during development/testing is the `tensorflow`
> conda env (`E:\Anaconda\envs\tensorflow\python.exe`, py3.9, torch 2.5.1 + numpy 1.26.4 + h5py).
> Confirm your GPU/torch setup before a full 117-fold run.
