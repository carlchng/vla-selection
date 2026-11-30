### Find Robometer labels copied from Chinmay's folder that belong to HIS version of an episode while the
### episode record + decisions in this folder are OUR version (both of us collected the same episode name).
### Such a label describes a different video, so it is removed and relabeled.  Usage:
###   python check_labels.py <our train_rollouts dir> <chinmay train_rollouts dir> [--delete]
import json
import sys
from pathlib import Path

import numpy as np

D, C = Path(sys.argv[1]), Path(sys.argv[2])
delete = "--delete" in sys.argv


def same_decisions(a, b):
    x, y = np.load(a), np.load(b)
    if not np.array_equal(x["n_exec"], y["n_exec"]):
        return False
    return np.allclose(x["exec_rep"].astype(np.float32), y["exec_rep"].astype(np.float32), atol=1e-2)


bad, n_checked = [], 0
for p in sorted((D / "episodes").glob("*.json")):
    e = json.load(open(p))
    name = p.stem
    lab, dec = D / "robometer" / f"{name}.npz", D / e["decisions"]
    if not lab.exists(): continue
    r = np.load(lab)
    n_dec = len(np.load(dec)["n_exec"])
    ### quick check that catches most cases: label length / outcome / end must match this episode
    if len(r["p"]) != n_dec + 1 or bool(r["z"]) != bool(e["success"]) or int(r["boundaries"][-1]) != int(e["length"]):
        bad.append(name)
        continue
    ### same length but possibly a different trajectory: label identical to Chinmay's while decisions differ
    clab, cdec = C / "robometer" / f"{name}.npz", C / "decisions" / f"{name}.npz"
    if clab.exists() and cdec.exists():
        n_checked += 1
        if np.array_equal(r["p"], np.load(clab)["p"]) and not same_decisions(dec, cdec):
            bad.append(name)

print(f"{len(bad)} mismatched labels (deep-checked {n_checked} shared episodes): {bad[:10]}")
if delete:
    for name in bad:
        (D / "robometer" / f"{name}.npz").unlink()
    print(f"deleted {len(bad)} labels -> relabel them with label_robometer.py")
