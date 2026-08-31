# -*- coding: utf-8 -*-
"""test_seizure_cnn_v22.py — smoke tests for the CNN reproduction (run pre-pilot)."""
import os
import sys
sys.path.insert(0, 'E:/seizure pred/baseline_seizure_prediction_cnn_v22/source_adapted')

V22 = 'E:/seizure pred/V2_2_FULL_PACKAGE'
BASE = 'E:/seizure pred/baseline_seizure_prediction_cnn_v22'
RESULTS = {}

def check(name, cond, info=''):
    RESULTS[name] = bool(cond)
    print(('[PASS] ' if cond else '[FAIL] ') + name + (' ' + str(info) if info else ''))

def t_folds():
    from folds_cnn import load_fold, assert_no_overlap
    tr, dv, te = load_fold(V22, 'chb01_event03')
    ok = True
    try:
        assert_no_overlap(tr, dv, 't', 'd'); assert_no_overlap(tr, te, 't', 'e'); assert_no_overlap(dv, te, 'd', 'e')
    except Exception as e:
        ok = False; check('T_folds_overlap', False, e)
    check('T_folds_overlap', ok, 'train=%d dev=%d test=%d' % (len(tr), len(dv), len(te)))

def t_lookup():
    import numpy as np
    from folds_cnn import load_fold; from dataset_cnn import build_feature_lookup, stream_train_stats
    tr, dv, te = load_fold(V22, 'chb01_event03')
    aw = set([r['clip_id'] for r in tr + dv + te]); rbi = {r['clip_id']: r for r in tr + dv + te}
    lk = build_feature_lookup(V22, aw, rbi)
    norm, _ = stream_train_stats(tr, lk)
    ok = (len(lk) == len(aw)) and bool(np.isfinite(norm['mean']).all()) and bool(np.isfinite(norm['std']).all())
    check('T_lookup', ok, 'lookup=%d/%d' % (len(lk), len(aw)))

def t_dataset_slice():
    import numpy as np
    from folds_cnn import load_fold; from dataset_cnn import build_feature_lookup, stream_train_stats, STFTFeatureDataset
    tr, dv, te = load_fold(V22, 'chb01_event03')
    aw = set([r['clip_id'] for r in tr + dv + te]); rbi = {r['clip_id']: r for r in tr + dv + te}
    lk = build_feature_lookup(V22, aw, rbi)
    norm, cache = stream_train_stats(tr, lk)
    ds = STFTFeatureDataset(tr, lk, normalizer=norm, stores=cache)
    x, y, cid, case, edf = ds[0]
    check('T_slice_shape', tuple(x.shape) == (1, 18, 53, 70), str(tuple(x.shape)))
    check('T_slice_label', y in (0, 1) and (label_is_int(y)), str(y))

def label_is_int(y):
    return y == int(y)

def t_model():
    import torch
    from seizure_cnn_lite.network_cnn import build_seizure_cnn
    torch.manual_seed(42)
    m = build_seizure_cnn(n_channels=18, n_time=53, n_freq=70, nb_classes=2)
    x = torch.randn(4, 1, 18, 53, 70)
    y = m(x)
    check('T_model_out', tuple(y.shape) == (4, 2), str(tuple(y.shape)))
    loss = torch.nn.CrossEntropyLoss()(y, torch.tensor([1, 0, 1, 0]))
    loss.backward()
    nan_grad = any(bool((p.grad != p.grad).any()) for p in m.parameters() if p.grad is not None)
    check('T_model_backward', not nan_grad)

def t_enumerate():
    from run_seizure_cnn_v22 import enumerate_folds
    fs = enumerate_folds(V22)
    check('T_enumerate_117', len(fs) == 117, 'n=%d' % len(fs))

if __name__ == '__main__':
    t_enumerate(); t_folds(); t_lookup(); t_dataset_slice(); t_model()
    fails = [k for k, v in RESULTS.items() if not v]
    print('SUMMARY: %d/%d passed; fails=%s' % (len(RESULTS) - len(fails), len(RESULTS), fails))
    sys.exit(1 if fails else 0)
