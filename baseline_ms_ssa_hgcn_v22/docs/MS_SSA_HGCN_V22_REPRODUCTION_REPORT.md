# MS-SSA-HGCN V2.2 Reproduction Report (Phase A/B / gate outcome)

**TASK_ID:** MS_SSA_HGCN_V22_PROTOCOL_ALIGNED_BASELINE_REPRODUCTION_V1
**Phase reached:** AUDIT (Phase A) + PROTOCOL AUDIT (Phase B) + INPUT REPRODUCIBILITY GATE
**FINAL_STATUS:** BLOCKED_INPUT_REPRODUCTION

## 1. Original MS-SSA-HGCN architecture summary
Multi-Scale Sparse-Attention Hierarchical GCN. Input = raw EEG time series. MTFE computes 5-band multiscale representation (learned wavelet + temporal SSM downsample + Haar DWT). MLFA-FS sparse attention (9 heads, top-k mask at 4 levels). MSGCN: 5 local 18-node graphs + 1 global 5-node graph, hybrid adjacency (trainable static + dynamic similarity MLP + positional). Classification head (1x1 convs) → 2 logits. Loss CE or Focal. Trainer: Adam + StepLR(20,0.1) + early stop on val AUC.

## 2. Original input
Raw multi-channel EEG (B,1,18,1280) at 256 Hz, 5 s window. No external spectral input — spectrum computed inside MTFE on raw time.

## 3. V2.2 input availability
V2.2 read-only stores only log-magnitude STFT (53,18,70) + FC (53,18,18). Raw time series absent; raw EDF source (F:) absent. => cannot construct (B,1,18,T).

## 4. Structures kept identical
N/A at this stage — no model was adapted or run. (If input were available, all MS-SSA-HGCN modules would be kept verbatim.)

## 5. Modifications for V2.2 protocol
None applied. Gate blocks before adaptation. No ORIGINAL_VS_ADAPTED_DIFF.md produced because no model code was modified.

## 6. Architecture fidelity
Not evaluated (no model instantiated / no training). Would be HIGH only if raw input could be fed.

## 7. Data protocol identical?
V2.2 protocol verified (patient-specific event-LOSO, 30min preictal / 5min SPH / [onset-35,onset-5), 4h clean-interictal exclusion, 1:1 test neg match, TRAIN-only norm, 117 folds, seed42). Protocol is frozen & respected. The blocker is the *input representation*, not the protocol.

## 8. Training parameters
None run. Original defaults identified (Adam, lr/wd/epochs in missing config — SOURCE_NOT_CONFIRMED; StepLR(20,0.1)).

## 9. Parameter count
Not computed - model was not instantiated/trained (no cuda run performed at gate).

## 10. Pilot fold
chb01_event03 was selected as pilot candidate (verified in V2.2 folds).

## 11. Pilot results
None - pilot not run (blocker).

## 12. GPU memory / 13. training time / 15. estimated 117-fold time
N/A - not run.

## 14. parallel = 2 feasible
Not assessable without a run.

## 16. Data leakage risk
None introduced - no training/inference performed. Existing V2.2 package untouched.

## 17. Acceptable as paper primary baseline?
**NO at this time.** A fair MS-SSA-HGCN baseline requires raw EEG input; not available read-only. Feeding STFT/FC would be an approximate/bogus baseline and is explicitly disallowed. BLOCKED until raw EEG source is provided.