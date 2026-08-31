import sys
sys.path.insert(0, r'E:/seizure pred/baseline_ms_ssa_hgcn_v22/source_adapted')
import run_ms_ssa_hgcn_v22 as R
done = R.is_done('E:/seizure pred/baseline_ms_ssa_hgcn_v22/runs', 42, 'chb01_event03')
print('is_done(chb01_event03) =', done)