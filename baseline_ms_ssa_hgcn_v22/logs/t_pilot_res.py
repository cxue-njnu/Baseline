import json, os, csv, hashlib
base = 'E:/seizure pred/baseline_ms_ssa_hgcn_v22/runs/seed42'
rj = json.load(open(base + '/results/MS_SSA_HGCN_STFT_V22_chb01_event03.json'))
done = json.load(open(base + '/results/MS_SSA_HGCN_STFT_V22_chb01_event03.done.json'))
print('model', rj['model'], 'fold', rj['fold'], 'seed', rj['seed'])
print('best_epoch', rj['best_epoch'], 'best_dev', rj['best_dev'], 'test_auc', rj['test_auc'])
print('n test_logits', len(rj['test_logits']), 'n labels', len(rj['test_labels']), 'n clip_ids', len(rj['test_clip_ids']), 'n case_ids', len(rj['test_case_ids']), 'n edf', len(rj['test_edf_files']))
# NaN/Inf check on probs and labels
import math
nanp = sum(1 for x in rj['test_logits'] if not math.isfinite(x))
print('NAAN_COUNT_probs', nanp, 'INF_COUNT_probs', nanp)
# identity lengths all equal?
lens = {len(rj['test_logits']), len(rj['test_labels']), len(rj['test_clip_ids']), len(rj['test_case_ids']), len(rj['test_edf_files'])}
print('identity lens', lens)
# checkpoint sha matches?
ck_sha = hashlib.sha256(open(rj['checkpoint'], 'rb').read()).hexdigest()
print('ckpt sha match', ck_sha == rj['checkpoint_sha256'], '== done marker', ck_sha == done['checkpoint_sha256'])
print('done status', done['status'])
# predictions csv length + first rows
rows = list(csv.reader(open(base + '/results/MS_SSA_HGCN_STFT_V22_chb01_event03_predictions.csv')))
print('csv data rows', len(rows)-1, 'header', rows[0])
print('sample', rows[1], rows[-1] if len(rows)>1 else '')
# verify probabilities = test_logits (sigmoid prob semantic) and labels match csv
print('cv ip range', min(rj['test_logits']), max(rj['test_logits']))