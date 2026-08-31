# V2.2 Protocol Audit (for MS-SSA-HGCN baseline)

**TASK_ID:** MS_SSA_HGCN_V22_PROTOCOL_ALIGNED_BASELINE_REPRODUCTION_V1
**V22_ROOT:** E:\\seizure pred\\V2_2_FULL_PACKAGE
**Status:** COMPLETE - protocol verified by direct read of manifests / config / folds.

## Methodological note
The task description sketched the protocol; this document verifies it against real frozen files, not assumption.

## Verified protocol constants (configs/resolved_config.json + code/v2_stft/config.py)
| Constant | Value | Confirmed |
|---|---|---|
| FS | 256 Hz | YES |
| NUM_NODES | 18 | YES |
| OUTER_CLIP_SEC | 30 | YES |
| OUTER_CLIP_STRIDE_SEC | 30 (non-overlap) | YES |
| PREICTAL_SEC | 1800 (30 min) | YES |
| SPH_SEC | 300 (5 min) | YES |
| Preictal interval | onset-(PREICTAL+SPH)=-2100s .. onset-SPH=-300s => [onset-35min, onset-5min) | YES (Y_PREICTAL_START_OFFSET=2100) |
| SEIZURE_CLUSTER_SEC | 1800 | YES |
| INTERICTAL_EXCLUSION_SEC | 14400 (4h) | YES |
| Clean interictal exclusion | onset-4h .. end+4h excluded | YES |
| STFT | 1s Hann, 0.5s hop, nfft 256, 1-70Hz log-magnitude | YES |
| STFT model tensor | (53,18,70) | YES |
| FC | per-4s Pearson |r| affine, thresh 0.3, (53,18,18) | YES |
| Filtering | Butterworth 1-70Hz order4 + 60Hz notch Q30 zero-phase | YES |
| SC | static SC_V2 spatial affinity 18x18, dist thresh 0.9 | YES |
| MODEL_STEPS | 53 | YES |
| FEATURE_DIM | 70 | YES |

## Cohort / folds (verified)
- LOSO-trainable core: chb01..chb23 excluding chb12,chb24 => 22 cases (README_V2_2_PACKAGE).
- Fold dirs in v2_2_literature_aligned/folds/patient_event_loso = 117 (counted).
- Fold naming <case>_event<nn>; pilot candidate chb01_event03 (event chb01_03_s1).
- Each fold = train.csv / dev.csv / test.csv + fold_manifest.json.
- Fold CSV cols: clip_id,case_id,edf_file,start_rel_sec,end_rel_sec,start_case_sec,end_case_sec,label,state,cluster_id,leading_event_id.
- chb01_event03 manifest: test_pos 59/test_neg 59; train_pos 288/train_neg 1414; dev_pos 51/dev_neg 250; fold_seed 22000.

## Seed note
fold_summary_v2_2.csv lists each fold with a seed (chb01_event03 -> 22000) baked into manifests. Task's formal seed is 42.

## Features (verified by opening real HDF5)
- incremental store incremental_features/chb01/chb01_03.h5: stft(79,53,18,70) f32, fc(79,53,18,18) f32, label, clip_id, timestamps.
- reused store features/chb01/chb01_03.h5: same layout.
- feature_index_v2_2.csv maps clip_id -> case_id,edf_file,label,split,feature_store,feature_row,feature_source.

## Output format compatibility target (verified from G2_stable result)
- result JSON: model,fold,fold_path,best_epoch,best_dev,test_auc,test_logits(=sigmoid prob), labels, clip_ids.
- prediction CSV: clip_id,case_id,edf_file,y_true,y_score.
- DONE marker: {status:DONE,model,fold,seed,checkpoint_sha256}.

## V2.2 authoritative invariants
1. patient-specific; 2. event-LOSO with one held-out event (test=all positive preictal + 1:1 matched clean interictal); 3. train/dev from remaining events; 4. train/dev/test clip_ids disjoint; 5. 117 folds; 6. chb12/chb24 not in primary LOSO; 7. seed 42; 8. TRAIN-only normalization; 9. TEST once at end.

## V22 READ-ONLY preservation
SHA256 of key protocol files recorded in audits/V22_KEY_PROTOCOL_SHA256_BASELINE.json. Re-checked after agent activity to confirm no writes to V2_2_FULL_PACKAGE.