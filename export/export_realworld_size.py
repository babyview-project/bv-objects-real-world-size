#!/usr/bin/env python3
"""Build the real-world size data from the object-detection repo's outputs (BabyView only; run after export_data.py).

Run once on the lab server:
  python export/export_realworld_size.py [--src /path/to/object-detection/analysis/qwen-open-vocab]

Uses the pseudonyms written by export_data.py (KEY_DIR/child_key.csv, video_key.csv), so children and videos match
frames.parquet and boxes_core.parquet.

Inputs:
  object-detection out/private/realworld_size/bv_boxes.pkl   main-set boxes with Depth Pro 2 depth (realworld_size.py prep:
      depth_analysis.load('dp2', 'all'); distance = median depth in the central half of the box, rescaled to the GoPro's
      specified focal length, 430 px). near / large = below / above the category's median distance / area; older = box
      age above the median box age (17.3 months).
  object-detection out/private/realworld_size/dino_sums.pkl  DINOv3 ViT-B/16 box embeddings (L2-normalized), summed per
      (child, category, real, near, large, older), from the Qwen embedding store.
  THINGSplus object-level property ratings (Stoinski et al., 2024; OSF jum2f, _property-ratings.tsv) and the
      object-detection repo's THINGS-to-category mapping (mapping/map_things.csv).
Outputs:
  data/private/boxes_depth.parquet   one row per box (lab only)
  data/private/dino_sums.npz         embedding sums per cell (lab only; child pseudonyms)
  data/realworld_size_ratings.csv    per category: THINGSplus size (0-520) and "lives" ratings, the THINGS concepts used
                                     (exact name match if any, else the median over mapped concepts), THINGS-27 domain
"""
import argparse
import pickle
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "private"
KEY_DIR = Path("/data2/j7yang/bv-objects-real-world-size-data/id_key")
TPLUS = Path("/data2/j7yang/ext/thingsplus/property-ratings.tsv")

ap = argparse.ArgumentParser()
ap.add_argument("--src", default="/home/j7yang/babyview-projects/vss2026/object-detection/analysis/qwen-open-vocab")
SRC = Path(ap.parse_args().src)
P = SRC / "out" / "private" / "realworld_size"

ukey = pd.read_csv(KEY_DIR / "child_key.csv", dtype=str).set_index("subject_id").child.to_dict()
vkey = pd.read_csv(KEY_DIR / "video_key.csv", dtype=str).set_index("video_id").video.to_dict()

# boxes ---------------------------------------------------------------------------------------------
b = pd.read_pickle(P / "bv_boxes.pkl")
b = pd.DataFrame(dict(child=b.unit.map(ukey), video=b.video_id.map(vkey), frame_number=b.frame_number.astype(int),
                      age_months=b.age_months, category=b.cat, format=b.format, real=b.real, indoor=b.indoor,
                      distance_m=b.d, area=b.area, cx=b.cx, cy=b.cy, near=b.near, large=b.large, older=b.older))
assert b.child.notna().all() and b.video.notna().all()
b.to_parquet(OUT / "boxes_depth.parquet", index=False)
print(f"boxes_depth: {len(b):,} boxes, {b.child.nunique()} children, {b.category.nunique()} categories")

# embedding sums -------------------------------------------------------------------------------------
with open(P / "dino_sums.pkl", "rb") as f:
    Z = pickle.load(f)
keys = list(Z["S"])
np.savez_compressed(OUT / "dino_sums.npz",
                    child=np.array([ukey[k[0]] for k in keys]), category=np.array([k[1] for k in keys]),
                    real=np.array([bool(k[2]) for k in keys]), near=np.array([bool(k[3]) for k in keys]),
                    large=np.array([bool(k[4]) for k in keys]), older=np.array([bool(k[5]) for k in keys]),
                    n=np.array([Z["N"][k] for k in keys]), sums=np.stack([Z["S"][k] for k in keys]).astype(np.float32))
print(f"dino_sums: {len(keys):,} cells, {sum(Z['N'].values()):,} boxes")

# size ratings ---------------------------------------------------------------------------------------
main = [l.strip() for l in open(ROOT / "data" / "included_categories_qwen_core.txt") if l.strip()]
m = pd.read_csv(SRC / "mapping" / "map_things.csv")
p = pd.read_csv(TPLUS, sep="\t").rename(columns={"uniqueID": "id"})
x = m.merge(p[["id", "size_mean", "property_lives_mean"]], on="id", how="left")
x = x[x.category.isin(main)]
rows = []
for c, g in x.groupby("category"):
    g0 = g[g.hypernym_distance == 0]; src = g0 if len(g0) else g
    rows.append(dict(category=c, size=src.size_mean.median(), lives=src.property_lives_mean.median(),
                     things_concepts=", ".join(src.id), exact_match=bool(len(g0))))
R = pd.DataFrame(rows).set_index("category")
dom = pd.read_csv(ROOT / "data" / "category_domains_things27.csv", index_col=0).domain
R["domain"] = dom.reindex(R.index).fillna("other").str.replace(r"^other:.*", "other", regex=True)
R["things_median_size"] = p.size_mean.median()
assert len(R) == len(main)
R.round(4).to_csv(ROOT / "data" / "realworld_size_ratings.csv")
print(f"ratings: {len(R)} categories ({int(R.exact_match.sum())} exact THINGS matches) -> data/realworld_size_ratings.csv")
