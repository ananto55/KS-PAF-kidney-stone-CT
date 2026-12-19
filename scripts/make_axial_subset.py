#!/usr/bin/env python3
"""Copy the axial Stone/Normal images used for the external test out of the CT-KIDNEY download."""
import argparse
import shutil
from pathlib import Path

import pandas as pd

ap = argparse.ArgumentParser(description=__doc__)
ap.add_argument("src", help="unzipped CT-KIDNEY dataset (has Normal/ and Stone/ somewhere inside)")
ap.add_argument("dst", help="output folder, e.g. AXIAL_ONLY_ready")
ap.add_argument("--list", default=Path(__file__).resolve().parents[1] / "results" / "external_islam_slices.csv")
a = ap.parse_args()

want = pd.read_csv(a.list)[["Filename", "Class"]]
found = {}
for cls in ("Stone", "Normal"):
    for p in Path(a.src).rglob(f"{cls}/*"):
        if p.parent.name == cls and p.is_file():
            found[(p.name, cls)] = p

missing = 0
for fn, cls in want.itertuples(index=False):
    p = found.get((fn, cls))
    if p is None:
        missing += 1
        continue
    out = Path(a.dst) / cls
    out.mkdir(parents=True, exist_ok=True)
    shutil.copy2(p, out / fn)

print(f"copied {len(want) - missing} of {len(want)} images to {a.dst}")
if missing:
    print(f"{missing} files not found, check the download")
