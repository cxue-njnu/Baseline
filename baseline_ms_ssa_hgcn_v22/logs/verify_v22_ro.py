import hashlib, json, os
paths = json.load(open(r"E:\\seizure pred\\baseline_ms_ssa_hgcn_v22\\audits\\V22_KEY_PROTOCOL_SHA256_BASELINE.json"))
root = r"E:\\seizure pred\\V2_2_FULL_PACKAGE"
all_match = True
for p, expected in paths.items():
    fp_key = p.replace("\\\\", "\\")
    fp = os.path.join(root, p.replace("\\\\", os.sep))
    actual = hashlib.sha256(open(fp,"rb").read()).hexdigest()
    ok = (actual == expected)
    all_match = all_match and ok
    print(("MATCH " if ok else "DIFF  "), p, actual[:16] + "...")
print("ALL_MATCH=" + str(all_match))