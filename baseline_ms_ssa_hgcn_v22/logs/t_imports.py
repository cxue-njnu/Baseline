import sys
sys.path.insert(0, r'E:/seizure pred/baseline_ms_ssa_hgcn_v22/source_adapted')
import run_ms_ssa_hgcn_v22
import train_v22, dataset_v22, folds_v22, normalization
from ms_ssa_hgcn_stft_v22.network_stft_v22 import MS_SSA_HGCN_STFT_V22
# enumerate folds to confirm runner works
fs = run_ms_ssa_hgcn_v22.enumerate_folds(r'E:/seizure pred/V2_2_FULL_PACKAGE')
print('folds enumerated:', len(fs))
print('is_done false:', run_ms_ssa_hgcn_v22.is_done(r'E:/seizure pred/baseline_ms_ssa_hgcn_v22/runs', 42, 'chb01_event03'))