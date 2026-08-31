import os
out = 'E:/seizure pred/baseline_ms_ssa_hgcn_v22/runs'
d = os.path.join(out, 'seed42', 'results')
ck = os.path.join(out, 'seed42', 'checkpoints', 'MS_SSA_HGCN_STFT_V22_chb01_event03.pt')
import glob
print('results files:', [os.path.basename(x) for x in glob.glob(d + '/*')])
print('ck exists:', os.path.exists(ck))
print('res_dir exists:', os.path.isdir(d))