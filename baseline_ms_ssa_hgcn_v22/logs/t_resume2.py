import sys, os, glob, torch
sys.path.insert(0, r'E:/seizure pred/baseline_ms_ssa_hgcn_v22/source_adapted')
import run_ms_ssa_hgcn_v22 as R
out = 'E:/seizure pred/baseline_ms_ssa_hgcn_v22/runs'
print('is_done(chb01_event03) =', R.is_done(out, 42, 'chb01_event03'))
ck = os.path.join(out, 'seed42', 'checkpoints', 'MS_SSA_HGCN_STFT_V22_chb01_event03.pt')
print('ckpt exists (seed-aware):', os.path.exists(ck))
ckp = torch.load(ck)
print('ckpt keys:', list(ckp.keys()))
print('ckpt best_epoch', ckp['best_epoch'], 'best_dev_auc', ckp['best_dev_auc'], 'seed', ckp['seed'])