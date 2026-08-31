import hashlib, json, os
paths = [
  r"configs\\resolved_config.json",
  r"v2_2_literature_aligned\\manifests\\fold_summary_v2_2.csv",
  r"v2_2_literature_aligned\\folds\\patient_event_loso\\chb01_event03\\fold_manifest.json",
  r"v2_2_literature_aligned\\folds\\patient_event_loso\\chb01_event03\\train.csv",
  r"v2_2_literature_aligned\\folds\\patient_event_loso\\chb01_event03\\dev.csv",
  r"v2_2_literature_aligned\\folds\\patient_event_loso\\chb01_event03\\test.csv",
]
root = r"E:\\seizure pred\\V2_2_FULL_PACKAGE"
res = {}
for p in paths:
    fp = os.path.join(root, p)
    res[p] = hashlib.sha256(open(fp,"rb").read()).hexdigest()
out = os.path.join(r"E:\\seizure pred\\baseline_ms_ssa_hgcn_v22\\audits", "V22_KEY_PROTOCOL_SHA256_BASELINE.json")
with open(out, "w") as f:
    json.dump(res, f, indent=2)
print("WROTE", out)
print(json.dumps(res, indent=2))