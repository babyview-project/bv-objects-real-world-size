#!/usr/bin/env python3
"""Dataset descriptives for the abstract: frames, hours, children, age range, objects, context coverage.
Input: data/private/frames.parquet. Output: results/descriptives.csv
  python analysis/descriptives.py
"""
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
f = pd.read_parquet(ROOT / "data" / "private" / "frames.parquet")
d = {"frames": len(f), "hours (frames x 5 s)": len(f) * 5 / 3600, "children": f.child.nunique(), "videos": f.video.nunique(),
     "age_min_months": f.age_months.min(), "age_max_months": f.age_months.max(),
     "objects (body parts excluded)": int(f.n_obj.sum()), "objects per frame (pooled)": f.n_obj.mean(),
     "share of frames with context labels": f.Activity.notna().mean(),
     "share of frames with depth": f.scene_d.notna().mean()}
pd.Series(d, name="value").rename_axis("measure").to_csv(ROOT / "results" / "descriptives.csv")
print(pd.Series(d).to_string())
