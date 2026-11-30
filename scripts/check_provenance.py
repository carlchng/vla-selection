### Every episode must come entirely from ONE collection run. For each episode name that exists in both our
### folder and Chinmay's, compare the episode record, decisions file and video byte for byte: a copied file is
### identical to his, a file we collected ourselves is not. If some files are his and some are ours, the episode
### is mixed (e.g. his video with our decisions) and its label cannot be trusted. --fix replaces a mixed episode
### with his complete version (record, decisions, video, and his label if he has one; otherwise our label is
### removed so it gets relabeled).  Usage:
###   python check_provenance.py <our train_rollouts dir> <chinmay train_rollouts dir> [--fix]
import filecmp
import json
import shutil
import sys
from pathlib import Path

D, C = Path(sys.argv[1]), Path(sys.argv[2])
fix = "--fix" in sys.argv

shared = ours = his = 0
mixed, unchecked = [], []
for p in sorted((C / "episodes").glob("*.json")):
    name = p.stem
    if not (D / "episodes" / f"{name}.json").exists():
        continue
    e = json.load(open(p))
    rels = [f"episodes/{name}.json", e["decisions"], e["video"]]
    if not all((D / r).exists() and (C / r).exists() for r in rels):
        unchecked.append(name)  # one of his files is missing, so this episode cannot be compared
        continue
    shared += 1
    same = [filecmp.cmp(D / r, C / r, shallow=False) for r in rels]
    if all(same):
        his += 1
    elif not any(same):
        ours += 1
    else:
        mixed.append((name, "his: " + ", ".join(r.split("/")[0] for r, s in zip(rels, same) if s)))

print(f"{shared} shared episodes: {his} entirely his copy, {ours} entirely ours, {len(mixed)} mixed"
      f" ({len(unchecked)} not comparable: {unchecked[:5]})")
for name, why in mixed[:20]:
    print(f"  mixed {name} ({why})")
if fix:
    for name, _ in mixed:
        e = json.load(open(C / "episodes" / f"{name}.json"))
        for r in [e["decisions"], e["video"], f"episodes/{name}.json"]:
            shutil.copy(C / r, D / r)
        lab_c, lab_d = C / "robometer" / f"{name}.npz", D / "robometer" / f"{name}.npz"
        if lab_c.exists():
            shutil.copy(lab_c, lab_d)
        elif lab_d.exists():
            lab_d.unlink()
    print(f"fixed {len(mixed)} mixed episodes (replaced with his complete version); "
          "any without his label need relabeling")
