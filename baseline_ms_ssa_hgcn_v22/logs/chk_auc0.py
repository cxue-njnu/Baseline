import csv
folds = list(csv.DictReader(open('E:/seizure pred/baseline_ms_ssa_hgcn_v22/metrics/seed42/metrics_v22_folds.csv')))
print('total fold rows:', len(folds))
failed = [r for r in folds if r.get('status') == 'FAILED_AUC0']
print('FAILED_AUC0 rows:', len(failed))
for r in failed: print('  ', r['fold'], 'auc=', r['roc_auc'], 'case=', r['case'])
cases = list(csv.DictReader(open('E:/seizure pred/baseline_ms_ssa_hgcn_v22/metrics/seed42/metrics_v22_cases.csv')))
print('case rows:', len(cases))
# show cases that include any failed fold -> their case_auc dropped
failed_cases = {r['case'] for r in failed}
for c in cases:
    if c['case'] in failed_cases:
        print('CASE', c['case'], 'n_folds', c['n_folds'], 'case_auc', c['case_roc_auc'])