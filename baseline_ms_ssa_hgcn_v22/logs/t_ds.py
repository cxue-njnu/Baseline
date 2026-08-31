import sys
sys.path.insert(0, r'E:/seizure pred/baseline_ms_ssa_hgcn_v22/source_adapted')
import json, os
from dataset_v22 import build_feature_lookup, STFTFeatureDataset, stream_train_stats
from folds_v22 import load_fold
root = r'E:/seizure pred/V2_2_FULL_PACKAGE'
train, dev, test = load_fold(root, 'chb01_event03')
print('train/dev/test clips:', len(train), len(dev), len(test))
all_want = set([r['clip_id'] for r in train+dev+test])
rows_by_id = {r['clip_id']: r for r in train+dev+test}
lookup = build_feature_lookup(root, all_want, rows_by_id)
print('lookup size:', len(lookup), 'of want', len(all_want))
miss = all_want - set(lookup.keys())
print('missing:', len(miss))
# test reading one train clip
ds = STFTFeatureDataset(train[:3], lookup)
s0 = ds[0]
print('item0 stft', s0[0].shape, 'label', s0[1], 'clip', s0[2], 'case', s0[3], 'edf', s0[4])
# test streaming stats on a subset for speed
import numpy as np
sub = train[:50]
norm, cache = stream_train_stats(sub, lookup)
print('norm mean shape', norm['mean'].shape, 'std shape', norm['std'].shape, 'finite', bool(np.isfinite(norm['std']).all()))