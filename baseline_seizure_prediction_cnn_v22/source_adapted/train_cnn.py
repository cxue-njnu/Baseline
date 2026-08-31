# -*- coding: utf-8 -*-
"""train_cnn.py — training/evaluation for the seizure-prediction-CNN under the V2.2 protocol.

Same protocol as baseline train_v22.py:
- optimizer Adam, lr/weight_decay from config
- scheduler StepLR(step_size=lr_step, gamma=lr_gamma) (author-style settings, configurable)
- epochs ceiling + early stopping on DEV AUC patience
- loss: CrossEntropyLoss (mean over batch) on 2-class logits
- class balance: WeightedRandomSampler over TRAIN only (manual-seeded generator)
- normalization: TRAIN-only (stream_train_stats); checkpoint selection: best DEV AUC; TEST once.
"""
import os
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, WeightedRandomSampler
from sklearn.metrics import roc_auc_score

from dataset_cnn import STFTFeatureDataset, preload_split, preload_train_and_stats
from folds_cnn import load_fold


def _collate(batch):
    xs = torch.stack([b[0] for b in batch], dim=0)
    labels = torch.tensor([b[1] for b in batch], dtype=torch.long)
    metas = [(b[2], b[3], b[4]) for b in batch]
    return xs, labels, metas


def _balanced_sampler(labels, generator=None):
    labels = np.asarray(labels)
    counts = np.bincount(labels, minlength=2)
    weights = np.array([1.0 / (counts[c] if counts[c] > 0 else 1) for c in labels], dtype=np.float64)
    return WeightedRandomSampler(weights, num_samples=len(labels), replacement=True, generator=generator)


def _auc(all_labels, all_probs):
    if len(set(all_labels)) < 2 or len(all_labels) == 0:
        return 0.5
    return float(roc_auc_score(all_labels, all_probs))


def run_fold(model, cfg, v22_root, fold, feature_lookup, device, out_dir):
    seed = cfg['seed']
    torch.manual_seed(seed); np.random.seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True, warn_only=True)
    g = torch.Generator().manual_seed(seed)

    train_rows, dev_rows, test_rows = load_fold(v22_root, fold)

    # Single HDF5 pass over TRAIN computes normalization stats AND preloads train features
    # (removes the 2nd full read that a separate stream_train_stats would cost — important
    # for the chb04-type folds with >13k train samples). dev/test preload in one pass each.
    norm, Xtr, Ytr, cache = preload_train_and_stats(train_rows, feature_lookup)
    Xde, Yde, cache = preload_split(dev_rows, feature_lookup, norm, stores=cache)
    Xte, Yte, cache = preload_split(test_rows, feature_lookup, norm, stores=cache)

    tr = STFTFeatureDataset(train_rows, feature_lookup, normalizer=norm, stores=cache, Xmem=Xtr, Ymem=Ytr)
    de = STFTFeatureDataset(dev_rows, feature_lookup, normalizer=norm, stores=cache, Xmem=Xde, Ymem=Yde)
    te = STFTFeatureDataset(test_rows, feature_lookup, normalizer=norm, stores=cache, Xmem=Xte, Ymem=Yte)

    _smpl = _balanced_sampler([r['label'] for r in train_rows], generator=g)
    tr_loader = DataLoader(tr, batch_size=cfg['batch'], sampler=_smpl, collate_fn=_collate, num_workers=0)
    de_loader = DataLoader(de, batch_size=cfg['batch'], shuffle=False, collate_fn=_collate, num_workers=0)
    te_loader = DataLoader(te, batch_size=cfg['batch'], shuffle=False, collate_fn=_collate, num_workers=0)

    model = model.to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=cfg['lr'], weight_decay=cfg['weight_decay'])
    scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=cfg['lr_step'], gamma=cfg['lr_gamma'])

    best_dev = -1.0; best_epoch = -1; best_state = None; patience = 0
    for epoch in range(cfg['epochs']):
        model.train(); tot = 0.0; cnt = 0
        for xs, labels, _ in tr_loader:
            xs, labels = xs.to(device), labels.to(device)
            optimizer.zero_grad()
            loss = criterion(model(xs), labels)
            loss.backward(); optimizer.step()
            tot += loss.item() * labels.size(0); cnt += labels.size(0)
        dev_auc = _evaluate(model, de_loader, device)
        if dev_auc > best_dev:
            best_dev = dev_auc; best_epoch = epoch
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            patience = 0
        else:
            patience += 1
        scheduler.step()
        if patience >= cfg['early_stop_patience']:
            break

    model.load_state_dict(best_state)
    test_auc, probs, labels = _evaluate(model, te_loader, device, return_probs=True)

    model_name = cfg.get('model', 'SEIZURE_CNN_V22')
    ckpt_path = os.path.join(out_dir, 'seed%s' % seed, 'checkpoints', '%s_%s.pt' % (model_name, fold))
    os.makedirs(os.path.dirname(ckpt_path), exist_ok=True)
    torch.save({'model_state': best_state, 'best_epoch': best_epoch, 'best_dev_auc': float(best_dev),
                'seed': seed, 'model': model_name}, ckpt_path)
    return dict(best_epoch=best_epoch, best_dev=float(best_dev), test_auc=float(test_auc),
                test_probs=probs, test_labels=labels, checkpoint=ckpt_path, fold=fold, seed=seed)


def _evaluate(model, loader, device, return_probs=False):
    model.eval(); all_probs = []; all_labels = []
    with torch.no_grad():
        for xs, labels, _ in loader:
            xs = xs.to(device)
            p = torch.softmax(model(xs), dim=1)[:, 1].detach().cpu().numpy()
            all_probs.extend(p.tolist()); all_labels.extend(labels.numpy().tolist())
    auc = _auc(all_labels, all_probs)
    if return_probs:
        return auc, all_probs, all_labels
    return auc
