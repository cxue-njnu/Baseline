import sys, os
sys.path.insert(0, r'E:/seizure pred/baseline_ms_ssa_hgcn_v22/source_adapted')
import py_compile
base = 'E:/seizure pred/baseline_ms_ssa_hgcn_v22/source_adapted/'
for f in ['run_ms_ssa_hgcn_v22.py','dataset_v22.py','folds_v22.py','normalization.py','train_v22.py',
          'ms_ssa_hgcn_stft_v22/network_stft_v22.py','ms_ssa_hgcn_stft_v22/mtfe_stft_native.py',
          'ms_ssa_hgcn_stft_v22/mlafs.py','ms_ssa_hgcn_stft_v22/msgcn.py','ms_ssa_hgcn_stft_v22/mtfe.py',
          'ms_ssa_hgcn_stft_v22/loss.py','ms_ssa_hgcn_stft_v22/electrode_positions.py']:
    try:
        py_compile.compile(base + f, doraise=True)
        print('COMPILE OK', f)
    except Exception as e:
        print('COMPILE FAIL', f, '::', repr(e))
from ms_ssa_hgcn_stft_v22.network_stft_v22 import MS_SSA_HGCN_STFT_V22
import train_v22, folds_v22, dataset_v22, normalization
print('imports ok')