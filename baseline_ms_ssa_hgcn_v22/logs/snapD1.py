import json
rj = json.load(open('E:/seizure pred/baseline_ms_ssa_hgcn_v22/runs/seed42/results/MS_SSA_HGCN_STFT_V22_chb01_event03.json'))
json.dump(rj, open('E:/seizure pred/baseline_ms_ssa_hgcn_v22/logs/D1.json','w'))
print('D1 best_epoch', rj['best_epoch'], 'best_dev', rj['best_dev'], 'test_auc', rj['test_auc'])