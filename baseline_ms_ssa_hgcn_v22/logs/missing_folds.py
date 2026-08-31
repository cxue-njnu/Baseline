import os, glob, json, re
fold_root = 'E:/seizure pred/V2_2_FULL_PACKAGE/v2_2_literature_aligned/folds/patient_event_loso'
res_dir = 'E:/seizure pred/baseline_ms_ssa_hgcn_v22/runs/seed42/results'
all_folds = sorted(d for d in os.listdir(fold_root) if os.path.isdir(os.path.join(fold_root, d)))
print('total folds (dirs):', len(all_folds))
done = set()
for p in glob.glob(os.path.join(res_dir, '*.done.json')):
    base = os.path.basename(p)
    # MS_SSA_HGCN_STFT_V22_<fold>.done.json
    fold = base[len('MS_SSA_HGCN_STFT_V22_'):-len('.done.json')]
    done.add(fold)
missing = [f for f in all_folds if f not in done]
print('completed folds:', len(done))
print('missing/failed folds:', len(missing))
for f in missing: print('  MISSING:', f)