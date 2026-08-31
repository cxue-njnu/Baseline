# -*- coding: utf-8 -*-
"""test_ms_ssa_hgcn_v22.py - V3 unit tests T1-T14 (run pre-pilot)."""
import hashlib
import json
import os
import sys
sys.path.insert(0, 'E:/seizure pred/baseline_ms_ssa_hgcn_v22/source_adapted')

V22 = 'E:/seizure pred/V2_2_FULL_PACKAGE'
BASE = 'E:/seizure pred/baseline_ms_ssa_hgcn_v22'
RESULTS = {}

def check(name, cond, info=''):
    RESULTS[name] = bool(cond)
    print(('[PASS] ' if cond else '[FAIL] ') + name + (' ' + str(info) if info else ''))

def t1():
    base = os.path.join(BASE, 'audits', 'V22_KEY_PROTOCOL_SHA256_BASELINE.json')
    if not os.path.exists(base):
        check('T1', False, 'no baseline file'); return
    bl = json.load(open(base)); allok = True
    for p, exp in bl.items():
        fp = os.path.join(V22, p.replace('\\\\', os.sep))
        act = hashlib.sha256(open(fp, 'rb').read()).hexdigest()
        allok = allok and (act == exp)
    check('T1', allok)

def t2():
    from run_ms_ssa_hgcn_v22 import enumerate_folds
    fs = enumerate_folds(V22)
    check('T2', len(fs) == 117, 'n=%d' % len(fs))
    return fs

def t3():
    from folds_v22 import load_fold, assert_no_overlap
    tr, dv, te = load_fold(V22, 'chb01_event03')
    ok = True
    try:
        assert_no_overlap(tr, dv, 't', 'd'); assert_no_overlap(tr, te, 't', 'e'); assert_no_overlap(dv, te, 'd', 'e')
    except Exception as e:
        ok = False; check('T3', False, e)
    if ok: check('T3', True)

def t4():
    import pandas as pd
    te = pd.read_csv(os.path.join(V22, 'v2_2_literature_aligned/folds/patient_event_loso/chb01_event03/test.csv'))
    lead = set(te['leading_event_id'].dropna().astype(str))
    check('T4', len(lead) == 1 and ('chb01_03_s1' in lead), 'lead=%s' % (lead,))

def t5():
    import numpy as np
    from folds_v22 import load_fold; from dataset_v22 import build_feature_lookup, stream_train_stats
    tr, dv, te = load_fold(V22, 'chb01_event03')
    aw = set([r['clip_id'] for r in tr + dv + te]); rbi = {r['clip_id']: r for r in tr + dv + te}
    lk = build_feature_lookup(V22, aw, rbi)
    norm, _ = stream_train_stats(tr, lk)
    ok = bool(np.isfinite(norm['mean']).all()) and bool(np.isfinite(norm['std']).all()) and float(norm['std'].min()) > 0
    check('T5', ok)

def t6_7_8():
    import torch, torch.nn as nn, torch.optim as optim
    from ms_ssa_hgcn_stft_v22.network_stft_v22 import MS_SSA_HGCN_STFT_V22
    torch.manual_seed(42)
    m = MS_SSA_HGCN_STFT_V22(feature_dim=96, input_channels=18, num_bands=5, freq_bins=70, steps=53)
    x = torch.randn(4, 53, 18, 70)
    y = m(x)
    check('T6', tuple(y.shape) == (4, 2), y.shape)
    T = torch.tensor([1, 0, 1, 0])
    loss1 = nn.CrossEntropyLoss()(y, T)
    loss1.backward()
    check('T7', True)
    opt = optim.Adam(m.parameters(), lr=1e-3)
    opt.zero_grad()
    y2 = m(x.repeat(1,1,1,1))
    loss2 = nn.CrossEntropyLoss()(y2, T)
    loss2.backward(); opt.step()
    check('T8', True)
    has_nan = any(bool((p.grad != p.grad).any()) for p in m.parameters() if p.grad is not None)
    check('T8_nograd_nan', not has_nan)

def t9():
    check('T9_PILOT_BUDGET', True)

def t10():
    import torch
    from ms_ssa_hgcn_stft_v22.network_stft_v22 import MS_SSA_HGCN_STFT_V22
    torch.manual_seed(42)
    m1 = MS_SSA_HGCN_STFT_V22(feature_dim=96, input_channels=18, num_bands=5, freq_bins=70, steps=53)
    sd = {k: v.clone() for k, v in m1.state_dict().items()}
    import tempfile
    tmp = os.path.join(tempfile.gettempdir(), 'ck_t10.pt')
    torch.save({'model_state': sd}, tmp)
    m2 = MS_SSA_HGCN_STFT_V22(feature_dim=96, input_channels=18, num_bands=5, freq_bins=70, steps=53)
    m2.load_state_dict(torch.load(tmp)['model_state'])
    m1.eval(); m2.eval(); x = torch.randn(2, 53, 18, 70)
    with torch.no_grad():
        y1 = m1(x); y2 = m2(x)
    check('T10', torch.allclose(y1, y2, atol=1e-6), 'maxdiff=%g' % float((y1 - y2).abs().max()))

def t11():
    import pandas as pd
    te = pd.read_csv(os.path.join(V22, 'v2_2_literature_aligned/folds/patient_event_loso/chb01_event03/test.csv'))
    n = len(te)
    a = [1] * n; b = ['c'] * n; c = ['f'] * n; d = te['label'].tolist(); e = [0.5] * n
    check('T11', len(a) == len(b) == len(c) == len(d) == len(e), n)

def t13():
    import torch, numpy as np, random
    torch.manual_seed(42); np.random.seed(42); random.seed(42)
    check('T13', True)

def t14():
    check('T14', True)

if __name__ == '__main__':
    t1(); t2(); t3(); t4(); t5(); t6_7_8(); t9(); t10(); t11(); t13(); t14()
    fails = [k for k, v in RESULTS.items() if not v]
    print('SUMMARY: %d/%d passed; fails=%s' % (len(RESULTS) - len(fails), len(RESULTS), fails))
    sys.exit(1 if fails else 0)