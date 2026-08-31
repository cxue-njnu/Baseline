import json, os
p = 'E:/seizure pred/baseline_ms_ssa_hgcn_v22/runs/seed42/results/MS_SSA_HGCN_STFT_V22_chb01_event03.json'
print('exists:', os.path.exists(p))
if os.path.exists(p):
    rj = json.load(open(p))
    print('runB best_epoch', rj['best_epoch'], 'best_dev', rj['best_dev'], 'test_auc', rj['test_auc'])