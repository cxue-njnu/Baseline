# -*- coding: utf-8 -*-
"""folds_cnn.py — load V2.2 event-LOSO fold split and build TRAIN/DEV/TEST record lists.

Byte-identical behaviour to baseline source_adapted/folds_v22.py (same fold CSVs and
columns). Kept as a separate module so the CNN package is self-contained.
"""
import csv
import os


def load_fold_csv(csv_path):
    rows = []
    with open(csv_path, 'r') as fh:
        rd = csv.DictReader(fh)
        for row in rd:
            r = dict(row)
            r['label'] = int(float(r['label']))
            rows.append(r)
    return rows


def load_fold(v22_root, fold):
    fold_dir = os.path.join(v22_root, 'v2_2_literature_aligned', 'folds', 'patient_event_loso', fold)
    train = load_fold_csv(os.path.join(fold_dir, 'train.csv'))
    dev = load_fold_csv(os.path.join(fold_dir, 'dev.csv'))
    test = load_fold_csv(os.path.join(fold_dir, 'test.csv'))
    return train, dev, test


def assert_no_overlap(a, b, name_a, name_b):
    sa = set(x['clip_id'] for x in a)
    sb = set(x['clip_id'] for x in b)
    inter = sa & sb
    if inter:
        raise RuntimeError('OVERLAP %s-%s: %d clip_ids' % (name_a, name_b, len(inter)))
    return len(inter)
