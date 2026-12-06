#!/usr/bin/env python3
"""Build the real-world size data for the expanded category set (BabyView only; run after export_data.py).

The main analyses use the 150 main-set categories, which were chosen to compare datasets. This project uses BabyView
only, so the expanded set adds every other Qwen category that:
  - matches a THINGS concept by name (hypernym distance 0 in mapping/map_things.csv), so it has its own THINGSplus
    size rating,
  - was seen by >= 20 children in >= 500 boxes (the open-vocabulary category table),
  - did not fail the crowd check of Qwen's names (annotation/crowd_core182: precision <= .50; most new categories
    were never rated),
  - is not a body part or a person.
All 150 main-set categories are kept, so the expanded set contains the main set.

Run once on the lab server (a few minutes; reads the full Depth Pro 2 run and every embedding shard):
  python export/export_realworld_size_expanded.py [--src /path/to/object-detection/analysis/qwen-open-vocab]

Same box measures as the main set (object-detection realworld_size.py prep): distance = median Depth Pro 2 depth over
the central half of the box, rescaled to the GoPro's specified focal length (430 px); near / large = below / above the
category's median distance / area; older = box age above the median box age of this set. DINOv3 ViT-B/16 box
embeddings (L2-normalized), summed per (child, category, real, near, large, older).
Outputs:
  data/included_categories_expanded.txt          the category list
  data/realworld_size_ratings_expanded.csv       THINGSplus ratings and THINGS-27 domain per category
  data/private/expanded/boxes_depth.parquet      one row per box (lab only)
  data/private/expanded/dino_sums.npz            embedding sums per cell (lab only; child pseudonyms)
"""
import argparse
import sys
from collections import defaultdict
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "private" / "expanded"
KEY_DIR = Path("/data2/j7yang/bv-objects-real-world-size-data/id_key")
TPLUS = Path("/data2/j7yang/ext/thingsplus/property-ratings.tsv")
STORE = Path("/data2/dataset/babyview/2025.2/outputs/object_detections/qwen3.8-27b_setupB_t1/shards")
KEYS = ["real", "near", "large", "older"]
MIN_CHILDREN, MIN_BOXES, MIN_PRECISION = 20, 500, .50


def category_set(src: Path) -> list[str]:
    main = [l.strip() for l in open(ROOT / "data" / "included_categories_qwen_core.txt") if l.strip()]
    c = pd.read_csv(src / "out" / "private" / "open_renamed_things27" / "categories.csv", index_col=0)
    m = pd.read_csv(src / "mapping" / "map_things.csv")
    crowd = pd.read_csv(src.parents[1] / "annotation" / "crowd_core182" / "out" / "private" / "crowd" / "keep_tiers.csv",
                        index_col="category").precision
    exact = set(m[m.hypernym_distance == 0].category)
    ok = (c.index.isin(exact) & (c.children >= MIN_CHILDREN) & (c.boxes >= MIN_BOXES)
          & ~c.index.isin(crowd[crowd <= MIN_PRECISION].index)
          & (c.domain_cdi != "body_parts") & (c.domain != "people"))
    new = sorted(set(c.index[ok]) - set(main))
    print(f"expanded set: {len(main)} main-set + {len(new)} new = {len(main) + len(new)} categories")
    return sorted(set(main) | set(new))


def ratings(src: Path, cats: list[str]) -> pd.DataFrame:
    """As export_realworld_size.py: exact THINGS match if any, else the median over the mapped concepts."""
    m = pd.read_csv(src / "mapping" / "map_things.csv")
    p = pd.read_csv(TPLUS, sep="\t").rename(columns={"uniqueID": "id"})
    x = m.merge(p[["id", "size_mean", "property_lives_mean"]], on="id", how="left")
    x = x[x.category.isin(cats)]
    rows = []
    for c, g in x.groupby("category"):
        g0 = g[g.hypernym_distance == 0]; s = g0 if len(g0) else g
        rows.append(dict(category=c, size=s.size_mean.median(), lives=s.property_lives_mean.median(),
                         things_concepts=", ".join(s.id), exact_match=bool(len(g0))))
    R = pd.DataFrame(rows).set_index("category")
    dom = pd.read_csv(src / "out" / "private" / "open_renamed_things27" / "categories.csv", index_col=0).domain
    R["domain"] = dom.reindex(R.index).fillna("other").str.replace(r"^other:.*", "other", regex=True)
    R["things_median_size"] = p.size_mean.median()
    R["main_set"] = R.index.isin([l.strip() for l in open(ROOT / "data" / "included_categories_qwen_core.txt") if l.strip()])
    assert len(R) == len(cats) and R["size"].notna().all()
    return R


def _sum_video(arg):
    """DINOv3 sums for one video's boxes (object-detection realworld_size.py _sum_video, unchanged)."""
    v, g = arg
    f = STORE / f"{v}.npz"
    if not f.exists():
        f = STORE / f"{v}_rotated.npz"
    S, N = defaultdict(lambda: np.zeros(768)), defaultdict(int)
    if not f.exists():
        return {}, {}, len(g)
    z = np.load(f, allow_pickle=True)
    if len(z["image_id"]) == 0:
        return {}, {}, len(g)
    e = pd.DataFrame(z["bbox"].astype(np.float32), columns=["xmin", "ymin", "xmax", "ymax"])
    e["frame_number"] = z["frame_number"]; e["_r"] = np.arange(len(e))
    k = ["frame_number", "xmin", "ymin", "xmax", "ymax"]
    g = g.copy(); g[["xmin", "ymin", "xmax", "ymax"]] = g[["xmin", "ymin", "xmax", "ymax"]].astype(np.float32)
    j = g.merge(e.drop_duplicates(k), on=k, how="left")
    ok = j._r.notna()
    E = z["dino_emb"][j._r[ok].astype(int).to_numpy()].astype(np.float32)
    E /= np.linalg.norm(E, axis=1, keepdims=True) + 1e-8
    jj = j[ok]
    for key, x in zip(zip(jj.unit, jj.cat, *(jj[c] for c in KEYS)), E):
        S[key] += x; N[key] += 1
    return dict(S), dict(N), int((~ok).sum())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="/home/j7yang/babyview-projects/vss2026/object-detection/analysis/qwen-open-vocab")
    src = Path(ap.parse_args().src)
    OUT.mkdir(parents=True, exist_ok=True)

    cats = category_set(src)
    (ROOT / "data" / "included_categories_expanded.txt").write_text("\n".join(cats) + "\n")
    R = ratings(src, cats)
    R.round(4).to_csv(ROOT / "data" / "realworld_size_ratings_expanded.csv")

    sys.path.insert(0, str(src))
    try:                                    # depth_analysis imports clutter_measures (for its paths only), which imports cv2
        import cv2  # noqa: F401
    except ImportError:
        import types; sys.modules["cv2"] = types.SimpleNamespace(setNumThreads=lambda n: None)
    import depth_analysis as DA
    _, bx, _ = DA.load("dp2", "all", coords=True)
    bx = bx[(bx.dataset == "bv") & bx.cat.isin(cats)].copy()
    bx["area"] = bx["area"].astype(float)
    bx["near"] = bx.d < bx.groupby("cat").d.transform("median")
    bx["large"] = bx.area > bx.groupby("cat").area.transform("median")
    bx["older"] = bx.age_months > bx.age_months.median()
    print(f"{len(bx):,} boxes with depth, {bx.cat.nunique()} categories, {bx.unit.nunique()} children; "
          f"median box age {bx.age_months.median():.1f} months", flush=True)
    missing = set(cats) - set(bx.cat)
    assert not missing, f"no depth boxes for {sorted(missing)}"

    ukey = pd.read_csv(KEY_DIR / "child_key.csv", dtype=str).set_index("subject_id").child.to_dict()
    vkey = pd.read_csv(KEY_DIR / "video_key.csv", dtype=str).set_index("video_id").video.to_dict()
    b = pd.DataFrame(dict(child=bx.unit.map(ukey), video=bx.video_id.map(vkey), frame_number=bx.frame_number.astype(int),
                          age_months=bx.age_months, category=bx.cat, format=bx.format, real=bx.real, indoor=bx.indoor,
                          distance_m=bx.d, area=bx.area, cx=bx.cx, cy=bx.cy, near=bx.near, large=bx.large,
                          older=bx.older)).reset_index(drop=True)
    assert b.child.notna().all() and b.video.notna().all()
    b.to_parquet(OUT / "boxes_depth.parquet", index=False)
    print(f"boxes_depth: {len(b):,} boxes", flush=True)

    cols = ["video_id", "frame_number", "xmin", "ymin", "xmax", "ymax", "cat", "unit"] + KEYS
    by_vid = {v: g for v, g in bx[cols].groupby("video_id")}
    del bx
    with Pool(24) as pool:
        parts = pool.map(_sum_video, list(by_vid.items()), chunksize=4)
    S, N, miss = defaultdict(lambda: np.zeros(768)), defaultdict(int), 0
    for s, n, m in parts:
        miss += m
        for k in s:
            S[k] += s[k]; N[k] += n[k]
    keys = list(S)
    np.savez_compressed(OUT / "dino_sums.npz",
                        child=np.array([ukey[k[0]] for k in keys]), category=np.array([k[1] for k in keys]),
                        real=np.array([bool(k[2]) for k in keys]), near=np.array([bool(k[3]) for k in keys]),
                        large=np.array([bool(k[4]) for k in keys]), older=np.array([bool(k[5]) for k in keys]),
                        n=np.array([N[k] for k in keys]), sums=np.stack([S[k] for k in keys]).astype(np.float32))
    print(f"dino_sums: {len(keys):,} cells, {sum(N.values()):,} boxes embedded; {miss:,} boxes without an embedding")


if __name__ == "__main__":
    main()
