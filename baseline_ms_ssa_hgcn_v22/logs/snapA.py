import json
rj = json.load(open('E:/seizure pred/baseline_ms_ssa_hgcn_v22/runs/seed42/results/MS_SSA_HGCN_STFT_V22_chb01_event03.json'))
json.dump({'best_epoch': rj['best_epoch'], 'best_dev': rj['best_dev'], 'test_auc': rj['test_auc'], 'test_logits': rj['test_logits'], 'test_labels': rj['test_labels']}, open('E:/seizure pred/baseline_ms_ssa_hgcn_v22/logs/runA.json','w'))
print('runA best_epoch', rj['best_epoch'], 'best_dev', rj['best_dev'], 'test_auc', rj['test_auc'])