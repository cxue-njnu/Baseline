import json
run1 = json.load(open('E:/seizure pred/baseline_ms_ssa_hgcn_v22/logs/run1_snapshot.json'))
run2 = json.load(open('E:/seizure pred/baseline_ms_ssa_hgcn_v22/runs/seed42/results/MS_SSA_HGCN_STFT_V22_chb01_event03.json'))
print('RUN1: best_epoch=%s best_dev=%s test_auc=%s' % (run1['best_epoch'], run1['best_dev'], run1['test_auc']))
print('RUN2: best_epoch=%s best_dev=%s test_auc=%s' % (run2['best_epoch'], run2['best_dev'], run2['test_auc']))
l1 = run1['test_logits']; l2 = run2['test_logits']
same = (len(l1)==len(l2)) and all(abs(a-b) < 1e-6 for a,b in zip(l1,l2))
print('test_logits deterministic match:', same)
print('n probs', len(l2), 'nan', sum(1 for x in l2 if x!=x))