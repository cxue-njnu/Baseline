import os, json, csv, glob
od = 'E:/seizure pred/baseline_ms_ssa_hgcn_v22/metrics/seed42'
print('output files:', [os.path.basename(x) for x in glob.glob(od + '/*')])
s = json.load(open(od + '/metrics_v22_summary.json'))
print('completed_result_files:', s['completed_result_files'], 'folds_parsed:', s['folds_parsed'], 'skipped:', s['skipped_files'], 'auc_mismatch:', s['auc_mismatch_count'])
print('models:', json.dumps(s['models'], indent=2))
# folds csv sanity
rows = list(csv.DictReader(open(od + '/metrics_v22_folds.csv')))
import statistics
print('fold rows:', len(rows))
aucs = [float(r['roc_auc']) for r in rows]
print('fold auc min/mean/max:', min(aucs), round(statistics.mean(aucs),4), max(aucs))
cases = list(csv.DictReader(open(od + '/metrics_v22_cases.csv')))
print('case rows:', len(cases))
vals = [(c['case'], c['case_roc_auc'], c['n_folds']) for c in cases]
print('cases sample:', vals[:4])