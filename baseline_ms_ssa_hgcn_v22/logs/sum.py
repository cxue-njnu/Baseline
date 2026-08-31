import json
s = json.load(open('E:/seizure pred/baseline_ms_ssa_hgcn_v22/metrics/seed42/metrics_v22_summary.json'))
print('all_fold_target:', s['all_fold_target'])
print('completed_result_files:', s['completed_result_files'])
print('failed_folds_auc0:', s['failed_folds_auc0'])
print('counted_folds:', s['counted_folds'])
print('skipped_files:', s['skipped_files'], 'auc_mismatch_count:', s['auc_mismatch_count'])
print('models:', json.dumps(s['models'], indent=2))