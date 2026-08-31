# -*- coding: utf-8 -*-
"""run_ms_ssa_hgcn_v22.py - supervisor + CLI runner for MS_SSA_HGCN_STFT_V22.

Usage:
  python run_ms_ssa_hgcn_v22.py --seed 42 --device cuda --batch 64 --parallel 1
  python run_ms_ssa_hgcn_v22.py --seed 42 --device cuda --fold chb01_event03

Args: --seed --device --batch --parallel --fold --root --out
Outputs (seed-aware): <out>/seed<seed>/results|checkpoints|worker_logs
DONE-marker resume: skip when checkpoint+result+csv+done all present; else restart.
"""
import argparse
import csv
import hashlib
import json
import os
import subprocess
import sys
import threading
import queue

import warnings

warnings.filterwarnings(
    "ignore",
    message=r".*adaptive_avg_pool2d_backward_cuda does not have a deterministic implementation.*",
    category=UserWarning,
)

warnings.filterwarnings(
    "ignore",
    message=r".*adaptive_max_pool2d_backward_cuda does not have a deterministic implementation.*",
    category=UserWarning,
)

# Must be set before any CUDA/cuBLAS op: enables deterministic cuBLAS batched matmul,
# which is required for fully reproducible seed42 training (MSGCN uses torch.bmm/matmul).
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':16:8')

BASE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_ROOT = r"E:\\seizure pred\\V2_2_FULL_PACKAGE"
DEFAULT_OUT = os.path.join(os.path.dirname(BASE), "runs")
MODEL_NAME = "MS_SSA_HGCN_STFT_V22"

def enumerate_folds(v22_root):
    root = os.path.join(v22_root, "v2_2_literature_aligned", "folds", "patient_event_loso")
    if not os.path.isdir(root): raise FileNotFoundError("fold root not found: " + root)
    return sorted([d for d in os.listdir(root) if os.path.isdir(os.path.join(root, d))])

def is_done(out_dir, seed, fold):
    d = os.path.join(out_dir, "seed%s" % seed, "results")
    markers = [
        os.path.join(d, "%s_%s.done.json" % (MODEL_NAME, fold)),
        os.path.join(d, "%s_%s.json" % (MODEL_NAME, fold)),
        os.path.join(d, "%s_%s_predictions.csv" % (MODEL_NAME, fold)),
    ]
    ck = os.path.join(out_dir, "seed%s" % seed, "checkpoints", "%s_%s.pt" % (MODEL_NAME, fold))
    return all(os.path.exists(x) for x in markers) and os.path.exists(ck)

def run_one(config, fold):
    sys.path.insert(0, BASE)
    import torch
    from ms_ssa_hgcn_stft_v22.network_stft_v22 import MS_SSA_HGCN_STFT_V22
    from dataset_v22 import build_feature_lookup
    from folds_v22 import load_fold, assert_no_overlap
    from train_v22 import run_fold as _run_fold
    seed = config["seed"]; root = config["root"]; out = config["out"]; device = config["device"]
    train_rows, dev_rows, test_rows = load_fold(root, fold)
    assert_no_overlap(train_rows, dev_rows, "train", "dev")
    assert_no_overlap(train_rows, test_rows, "train", "test")
    assert_no_overlap(dev_rows, test_rows, "dev", "test")
    all_want = set([r["clip_id"] for r in train_rows + dev_rows + test_rows])
    rows_by_id = {r["clip_id"]: r for r in train_rows + dev_rows + test_rows}
    lookup = build_feature_lookup(root, all_want, rows_by_id)
    model = MS_SSA_HGCN_STFT_V22(**config["model_config"])
    res = _run_fold(model, config, root, fold, lookup, device, out)
    ck_sha = hashlib.sha256(open(res["checkpoint"], "rb").read()).hexdigest()
    result = {
        "model": MODEL_NAME, "fold": fold, "seed": seed, "best_epoch": res["best_epoch"],
        "best_dev": res["best_dev"], "test_auc": res["test_auc"],
        "test_logits": res["test_probs"],
        "test_raw_logits": res["test_probs"],
        "test_labels": res["test_labels"],
        "test_clip_ids": [r["clip_id"] for r in test_rows],
        "test_case_ids": [r["case_id"] for r in test_rows],
        "test_edf_files": [r["edf_file"] for r in test_rows],
        "checkpoint": res["checkpoint"], "checkpoint_sha256": ck_sha,
    }
    res_dir = os.path.join(out, "seed%s" % seed, "results")
    os.makedirs(res_dir, exist_ok=True)
    with open(os.path.join(res_dir, "%s_%s.json" % (MODEL_NAME, fold)), "w") as fh:
        json.dump(result, fh)
    with open(os.path.join(res_dir, "%s_%s_predictions.csv" % (MODEL_NAME, fold)), "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["clip_id", "case_id", "edf_file", "y_true", "y_score"])
        for i, r in enumerate(test_rows):
            w.writerow([r["clip_id"], r["case_id"], r["edf_file"], res["test_labels"][i], res["test_probs"][i]])
    done = {"status": "DONE", "model": MODEL_NAME, "fold": fold, "seed": seed, "checkpoint_sha256": ck_sha}
    with open(os.path.join(res_dir, "%s_%s.done.json" % (MODEL_NAME, fold)), "w") as fh:
        json.dump(done, fh)
    wlog = os.path.join(out, "seed%s" % seed, "worker_logs")
    os.makedirs(wlog, exist_ok=True)
    with open(os.path.join(wlog, "%s_%s.log" % (MODEL_NAME, fold)), "w") as fh:
        fh.write("[DONE] %s %.6f best_dev=%.6f best_epoch=%d\\n" % (fold, res["test_auc"], res["best_dev"], res["best_epoch"]))
    return result

def worker_entry(config, fold):
    try:
        r = run_one(config, fold)
        print("[MS_SSA_HGCN] %s DONE test_auc=%.4f best_dev=%.4f" % (fold, r["test_auc"], r["best_dev"]))
        return 0
    except Exception as e:
        import traceback
        traceback.print_exc()
        print("[MS_SSA_HGCN] %s ERROR %s" % (fold, e))
        return 1

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", default="cuda")
    p.add_argument("--batch", type=int, default=64)
    p.add_argument("--parallel", type=int, default=1)
    p.add_argument("--fold", default=None)
    p.add_argument("--root", default=DEFAULT_ROOT)
    p.add_argument("--out", default=DEFAULT_OUT)
    args = p.parse_args()
    config = {
        "seed": args.seed, "device": args.device, "batch": args.batch, "parallel": args.parallel,
        "root": args.root, "out": args.out,
        "model_config": {"feature_dim": 96, "input_channels": 18, "num_bands": 5, "freq_bins": 70, "steps": 53, "feature_dim_band": 27},
        "lr": 1e-3, "weight_decay": 5e-4, "lr_step": 20, "lr_gamma": 0.1,
        "epochs": 60, "early_stop_patience": 8,
    }
    if args.fold:
        folds = [args.fold]; total = 1
    else:
        folds = enumerate_folds(args.root); total = len(folds)
    pending = [f for f in folds if not is_done(args.out, args.seed, f)]
    print("[MS_SSA_HGCN] pending folds=%d/%d" % (len(pending), total))
    if args.parallel <= 1:
        for i, fold in enumerate(pending):
            rc = worker_entry(config, fold)
            if rc != 0:
                print("[MS_SSA_HGCN] ERROR on fold %s rc=%d" % (fold, rc)); return 1
            print("[MS_SSA_HGCN] %d/%d %s DONE" % (i + 1, len(pending), fold))
    else:
        q = queue.Queue()
        for f in pending: q.put(f)
        lock = threading.Lock(); results = []
        def do_work(wid):
            while True:
                try:
                    fold = q.get_nowait()
                except queue.Empty:
                    return
                cmd = [sys.executable, os.path.abspath(__file__), "--seed", str(args.seed), "--device", args.device, "--batch", str(args.batch), "--fold", fold, "--root", args.root, "--out", args.out, "--parallel", "1"]
                rc = subprocess.call(cmd)
                with lock: results.append((fold, rc))
        threads = [threading.Thread(target=do_work, args=(i,)) for i in range(args.parallel)]
        for t in threads: t.start()
        for t in threads: t.join()
        fails = [f for f, rc in results if rc != 0]
        if fails:
            print("[MS_SSA_HGCN] FAILED fold(s): %s" % fails); return 1
    return 0

if __name__ == "__main__":
    sys.exit(main())