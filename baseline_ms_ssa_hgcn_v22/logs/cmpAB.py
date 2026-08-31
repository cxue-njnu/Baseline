import json
ra = json.load(open('E:/seizure pred/baseline_ms_ssa_hgcn_v22/logs/runA.json'))
rb = json.load(open('E:/seizure pred/baseline_ms_ssa_hgcn_v22/runs/seed42/results/MS_SSA_HGCN_STFT_V22_chb01_event03.json'))
print('runA best_epoch', ra['best_epoch'], 'best_dev', ra['best_dev'], 'test_auc', ra['test_auc'])
print('runB best_epoch', rb['best_epoch'], 'best_dev', rb['best_dev'], 'test_auc', rb['test_auc'])
la = ra['test_logits']; lb = rb['test_logits']
import math
ma = max((lb[i]-la[i]) if i<len(la) else 9 for i in range(min(len(la),len(lb))))
ma = max(abs(lb[i]-la[i]) for i in range(min(len(la),len(lb))))
print('max logit diff A vs B:', ma)
same_labels = ra['test_labels']==rb['test_labels']
print('labels identical:', same_labels)