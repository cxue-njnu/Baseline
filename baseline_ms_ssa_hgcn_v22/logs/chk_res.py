import json, os, glob
rd = 'E:/seizure pred/baseline_ms_ssa_hgcn_v22/runs/seed42/results'
files = sorted(glob.glob(rd + '/*.json'))
non_done = [p for p in files if not p.endswith('.done.json')]
print('total json:', len(files), 'non-done:', len(non_done))
if non_done:
    d = json.load(open(non_done[0]))
    print('keys:', list(d.keys()))
    print('model:', d.get('model'), 'fold:', d.get('fold'))
    print('n labels:', len(d.get('test_labels',[])), 'n logits:', len(d.get('test_logits',[])))
    print('test_logits[0:3]:', d.get('test_logits',[])[:3])
    print('has done:', os.path.exists(non_done[0][:-5] + '.done.json'))