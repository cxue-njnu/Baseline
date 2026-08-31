import json
rj1 = json.load(open('E:/seizure pred/baseline_ms_ssa_hgcn_v22/runs/seed42/results/MS_SSA_HGCN_STFT_V22_chb01_event03.json'))
json.dump({'best_epoch': rj1['best_epoch'], 'best_dev': rj1['best_dev'], 'test_auc': rj1['test_auc'], 'test_logits': rj1['test_logits']}, open('E:/seizure pred/baseline_ms_ssa_hgcn_v22/logs/run1_snapshot.json','w'))
print('run1 best_epoch', rj1['best_epoch'], 'test_auc', rj1['test_auc'])