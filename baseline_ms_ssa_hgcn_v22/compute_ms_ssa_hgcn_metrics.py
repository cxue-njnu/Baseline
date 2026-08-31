#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
compute_ms_ssa_hgcn_metrics.py

Seed-aware V2.2 event-LOSO metric computation for the MS_SSA_HGCN_STFT_V22 baseline.

SAME metric math as V2_2_FULL_PACKAGE/compute_v22_metrics_fixed.py (roc_auc, step-wise
average_precision, pr_auc, log_loss, threshold metrics + case/macro/event aggregation).

Responsibility for the 117-fold framework (owner decision): the metric is computed over the
FULL 117-fold set. Folds that did NOT complete (no DONE marker / no result JSON) are treated
as FAILED folds and enter the aggregates with AUC=0 (and AP=0, PR=0). Their threshold /
log-loss metrics are marked as not-applicable (None).

Usage:
  python compute_ms_ssa_hgcn_metrics.py --seed 42 [--results <dir>] [--out <dir>]
  python compute_ms_ssa_hgcn_metrics.py --seed 42 --skip-failed   # to count only completed folds
"""

import argparse
import csv
import glob
import json
import os
import re
import sys
import numpy as np

MODELS = ['MS_SSA_HGCN_STFT_V22']


def _arrays(y, s):
    y = np.asarray(y, dtype=np.int64).reshape(-1)
    s = np.asarray(s, dtype=np.float64).reshape(-1)
    if len(y) != len(s) or len(y) == 0:
        raise ValueError('invalid label/score lengths')
    if not np.all(np.isfinite(s)):
        raise ValueError('non-finite prediction score')
    if not np.all(np.isin(y, [0, 1])):
        raise ValueError('labels must be 0/1')
    return y, s


def roc_auc(y, s):
    y, s = _arrays(y, s)
    n_pos = int((y == 1).sum()); n_neg = int((y == 0).sum())
    if n_pos == 0 or n_neg == 0:
        return None
    order = np.argsort(s, kind='mergesort')
    ranks = np.empty(len(s), dtype=np.float64)
    i = 0
    while i < len(s):
        j = i
        while j + 1 < len(s) and s[order[j + 1]] == s[order[i]]:
            j += 1
        ranks[order[i:j + 1]] = (i + j) / 2.0 + 1.0
        i = j + 1
    u = ranks[y == 1].sum() - n_pos * (n_pos + 1) / 2.0
    return float(u / (n_pos * n_neg))


def _pr_points(y, s):
    y, s = _arrays(y, s)
    n_pos = int((y == 1).sum())
    if n_pos == 0:
        return None, None
    order = np.argsort(-s, kind='mergesort')
    ys, ss = y[order], s[order]
    tp = np.cumsum(ys); fp = np.cumsum(1 - ys)
    ends = np.r_[np.where(ss[1:] != ss[:-1])[0], len(ss) - 1]
    tp = tp[ends].astype(float); fp = fp[ends].astype(float)
    precision = tp / np.maximum(tp + fp, 1.0)
    recall = tp / float(n_pos)
    return np.r_[0.0, recall], np.r_[1.0, precision]


def average_precision(y, s):
    recall, precision = _pr_points(y, s)
    if recall is None:
        return None
    return float(np.sum(np.diff(recall) * precision[1:]))


def pr_auc(y, s):
    recall, precision = _pr_points(y, s)
    if recall is None:
        return None
    return float(np.clip(np.trapz(precision, recall), 0.0, 1.0))


def threshold_metrics(y, s, threshold=0.5):
    y, s = _arrays(y, s)
    p = (s >= threshold).astype(np.int64)
    tp = int(((p == 1) & (y == 1)).sum()); fn = int(((p == 0) & (y == 1)).sum())
    tn = int(((p == 0) & (y == 0)).sum()); fp = int(((p == 1) & (y == 0)).sum())
    sens = tp / (tp + fn) if tp + fn else None
    spec = tn / (tn + fp) if tn + fp else None
    bacc = 0.5 * (sens + spec) if sens is not None and spec is not None else None
    return sens, spec, bacc, tp, fn, tn, fp


def log_loss(y, s, eps=1e-7):
    y, s = _arrays(y, s)
    p = np.clip(s, eps, 1.0 - eps)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


def case_from_fold(fold):
    m = re.match(r'(chb\d+)_', str(fold))
    return m.group(1) if m else str(fold)


def safe_mean(xs):
    xs = [float(x) for x in xs if x is not None and np.isfinite(float(x))]
    return float(np.mean(xs)) if xs else None


def rnd(x, n=6):
    return round(float(x), n) if x is not None and np.isfinite(float(x)) else None


def valid_done(result_path):
    if result_path.endswith('.done.json'):
        return False
    done = result_path[:-5] + '.done.json'
    if not os.path.exists(done):
        return False
    try:
        d = json.load(open(done, 'r', encoding='utf-8'))
        return d.get('status') == 'DONE' and bool(d.get('checkpoint_sha256'))
    except Exception:
        return False


def write_csv(path, rows, fields):
    with open(path, 'w', newline='', encoding='utf-8-sig') as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader(); w.writerows(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--results', default=None)
    ap.add_argument('--out', default=None)
    ap.add_argument('--threshold', type=float, default=0.5)
    ap.add_argument('--model', default='MS_SSA_HGCN_STFT_V22')
    ap.add_argument('--folds-root', default=None, help='V2.2 patient_event_loso fold dir (to enumerate all 117)')
    ap.add_argument('--skip-failed', action='store_true', help='count only completed folds (do NOT add AUC=0 for failed)')
    ap.add_argument('--allow-incomplete', action='store_true')
    args = ap.parse_args()

    script_dir = os.path.dirname(os.path.abspath(__file__))
    default_results = os.path.join(script_dir, 'runs', 'seed%d' % args.seed, 'results')
    results_dir = os.path.abspath(args.results) if args.results else default_results
    default_out = os.path.join(script_dir, 'metrics', 'seed%d' % args.seed)
    out_dir = os.path.abspath(args.out) if args.out else default_out
    os.makedirs(out_dir, exist_ok=True)
    MODELS = [args.model]
    if not os.path.isdir(results_dir):
        print('ERROR: results dir not found:', results_dir, flush=True)
        return 2

    # enumerate the full 117-fold set (authoritative fold dirs)
    if args.folds_root and os.path.isdir(args.folds_root):
        all_folds = sorted(d for d in os.listdir(args.folds_root) if os.path.isdir(os.path.join(args.folds_root, d)))
    else:
        all_folds = None

    files = sorted(glob.glob(os.path.join(results_dir, '*.json')))
    files = [p for p in files if not p.endswith('.done.json') and (args.allow_incomplete or valid_done(p))]
    if all_folds is None:
        all_folds = [case_from_fold(_fp) for _fp in files]  # fallback

    # map completed folds (result JSON basename WITHOUT the .done marker)
    completed = set()
    for fp in files:
        base = os.path.basename(fp)[:-len('.json')]
        # base = '<MODEL>_<fold>' ; strip the model prefix
        fold = base[len(args.model) + 1:] if base.startswith(args.model + '_') else base
        completed.add(fold)

    print('RESULTS_DIR =', results_dir, flush=True)
    print('all_folds (target set) =', len(all_folds), flush=True)
    print('completed result JSONs =', len(files), flush=True)

    rows, skipped, mismatches = [], [], []
    # 1) completed folds
    for fp in files:
        try:
            d = json.load(open(fp, 'r', encoding='utf-8'))
            model, fold = d.get('model'), d.get('fold')
            y, s = d.get('test_labels'), d.get('test_logits')
            if not model or not fold or y is None or s is None or len(y) == 0:
                skipped.append([os.path.basename(fp), 'missing model/fold/predictions']); continue
            y, s = _arrays(y, s)
            auc = roc_auc(y, s); apv = average_precision(y, s); prav = pr_auc(y, s)
            sens, spec, bacc, tp, fn, tn, fpv = threshold_metrics(y, s, args.threshold)
            ll = log_loss(y, s)
            stored = d.get('test_auc')
            diff = abs(float(stored) - auc) if stored is not None and auc is not None else None
            if diff is not None and diff > 1e-8:
                mismatches.append([model, fold, stored, auc, diff])
            rows.append({
                'seed': args.seed, 'model': model, 'fold': fold, 'case': case_from_fold(fold),
                'n_test': len(y), 'n_pos': int((y == 1).sum()), 'n_neg': int((y == 0).sum()),
                'roc_auc': rnd(auc), 'average_precision': rnd(apv), 'pr_auc': rnd(prav), 'log_loss': rnd(ll),
                'threshold': args.threshold, 'sensitivity': rnd(sens), 'specificity': rnd(spec),
                'balanced_accuracy': rnd(bacc), 'tp': tp, 'fn': fn, 'tn': tn, 'fp': fpv,
                'best_dev': d.get('best_dev'), 'best_epoch': d.get('best_epoch'),
                'stored_test_auc': stored, 'auc_abs_diff': rnd(diff, 12), 'status': 'ok',
            })
        except Exception as e:
            skipped.append([os.path.basename(fp), repr(e)])

    # 2) failed folds -> AUC=0 (unless --skip-failed)
    n_failed = 0
    if not args.skip_failed:
        for fold in all_folds:
            if fold in completed or fold in [r['fold'] for r in rows]:
                continue
            n_failed += 1
            rows.append({
                'seed': args.seed, 'model': args.model, 'fold': fold, 'case': case_from_fold(fold),
                'n_test': 0, 'n_pos': 0, 'n_neg': 0, 'roc_auc': 0.0, 'average_precision': 0.0, 'pr_auc': 0.0,
                'log_loss': None, 'threshold': args.threshold, 'sensitivity': None, 'specificity': None,
                'balanced_accuracy': None, 'tp': 0, 'fn': 0, 'tn': 0, 'fp': 0,
                'best_dev': None, 'best_epoch': None, 'stored_test_auc': 0.0, 'auc_abs_diff': None, 'status': 'FAILED_AUC0',
            })
    print('FAILED folds (counted as AUC=0):', n_failed, flush=True)

    fold_fields = ['seed','model','fold','case','n_test','n_pos','n_neg','roc_auc','average_precision','pr_auc','log_loss',
                   'threshold','sensitivity','specificity','balanced_accuracy','tp','fn','tn','fp','best_dev','best_epoch','stored_test_auc','auc_abs_diff','status']
    write_csv(os.path.join(out_dir, 'metrics_v22_folds.csv'), rows, fold_fields)

    grouped = {}
    for r in rows:
        grouped.setdefault(r['model'], {}).setdefault(r['case'], []).append(r)

    case_rows = []
    for model in MODELS:
        for case, frs in sorted(grouped.get(model, {}).items()):
            case_rows.append({
                'seed': args.seed, 'model': model, 'case': case, 'n_folds': len(frs),
                'case_roc_auc': rnd(safe_mean([x['roc_auc'] for x in frs])),
                'case_average_precision': rnd(safe_mean([x['average_precision'] for x in frs])),
                'case_pr_auc': rnd(safe_mean([x['pr_auc'] for x in frs])),
                'case_log_loss': rnd(safe_mean([x['log_loss'] for x in frs])),
                'case_sensitivity': rnd(safe_mean([x['sensitivity'] for x in frs])),
                'case_specificity': rnd(safe_mean([x['specificity'] for x in frs])),
                'case_balanced_accuracy': rnd(safe_mean([x['balanced_accuracy'] for x in frs])),
            })
    case_fields = ['seed','model','case','n_folds','case_roc_auc','case_average_precision','case_pr_auc','case_log_loss',
                   'case_sensitivity','case_specificity','case_balanced_accuracy']
    write_csv(os.path.join(out_dir, 'metrics_v22_cases.csv'), case_rows, case_fields)

    model_rows, macro_auc = [], {}
    for model in MODELS:
        cr = [r for r in case_rows if r['model'] == model]
        fr = [r for r in rows if r['model'] == model]
        ma = safe_mean([r['case_roc_auc'] for r in cr]); macro_auc[model] = ma
        model_rows.append({
            'seed': args.seed, 'model': model, 'n_folds': len(fr), 'n_cases': len(cr),
            'macro_case_roc_auc': rnd(ma),
            'macro_case_average_precision': rnd(safe_mean([r['case_average_precision'] for r in cr])),
            'macro_case_pr_auc': rnd(safe_mean([r['case_pr_auc'] for r in cr])),
            'macro_case_balanced_accuracy': rnd(safe_mean([r['case_balanced_accuracy'] for r in cr])),
            'event_weighted_roc_auc': rnd(safe_mean([r['roc_auc'] for r in fr])),
            'event_weighted_average_precision': rnd(safe_mean([r['average_precision'] for r in fr])),
            'event_weighted_pr_auc': rnd(safe_mean([r['pr_auc'] for r in fr])),
        })
    model_fields = ['seed','model','n_folds','n_cases','macro_case_roc_auc','macro_case_average_precision','macro_case_pr_auc',
                    'macro_case_balanced_accuracy','event_weighted_roc_auc','event_weighted_average_precision','event_weighted_pr_auc']
    write_csv(os.path.join(out_dir, 'metrics_v22_models.csv'), model_rows, model_fields)

    summary = {
        'seed': args.seed, 'results_dir': results_dir, 'completed_result_files': len(files),
        'all_fold_target': len(all_folds), 'failed_folds_auc0': n_failed, 'counted_folds': len(rows),
        'folds_parsed': len(rows), 'skipped_files': len(skipped), 'auc_mismatch_count': len(mismatches),
        'threshold': args.threshold, 'models': {r['model']: r for r in model_rows},
        'notes': {
            'metric_policy': 'FULL-117 framework (owner decision): failed folds (no DONE / no predictions) are counted as AUC=0, AP=0, PR=0; their log-loss & threshold metrics are None.',
            'average_precision': 'step-wise AP',
            'pr_auc': 'trapezoidal area under grouped PR curve',
            'test_logits': 'historical field name; actual field stores sigmoid probabilities',
        },
    }
    json.dump(summary, open(os.path.join(out_dir, 'metrics_v22_summary.json'), 'w', encoding='utf-8'), indent=2, ensure_ascii=False)
    if skipped:
        json.dump(skipped, open(os.path.join(out_dir, 'metrics_v22_skipped.json'), 'w', encoding='utf-8'), indent=2, ensure_ascii=False)
    if mismatches:
        mm = [{'model': x[0], 'fold': x[1], 'stored_test_auc': x[2], 'recomputed_roc_auc': x[3], 'abs_diff': x[4]} for x in mismatches]
        write_csv(os.path.join(out_dir, 'metrics_v22_auc_mismatches.csv'), mm, ['model','fold','stored_test_auc','recomputed_roc_auc','abs_diff'])

    print('\nWROTE:', out_dir, flush=True)
    for r in model_rows:
        if r['n_folds']:
            print('  %-20s folds=%3d cases=%2d macro_case_auc=%s event_auc=%s AP=%s' %
                  (r['model'], r['n_folds'], r['n_cases'], r['macro_case_roc_auc'],
                   r['event_weighted_roc_auc'], r['macro_case_average_precision']), flush=True)
    return 0


if __name__ == '__main__':
    sys.exit(main())