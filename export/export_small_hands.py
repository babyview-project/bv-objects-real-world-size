#!/usr/bin/env python3
"""Small objects of the expanded set with the hands Qwen found on them (BabyView; lab server only; run after
export_realworld_size_expanded.py).

For each box of a small-third category (thirds of the expanded set's THINGSplus ratings), records whether a Qwen
"hand" box overlaps it (hand), whether that hand box reaches the bottom edge of the frame (hand_bottom: likely the
child's own hand) and whether any hand is in the frame. Hand boxes come from the Qwen detection shards: the depth run
left body parts out. Box coordinates and distance come from depth_analysis.load('dp2', 'all', coords=True), as in
export_realworld_size_expanded.py.

  python export/export_small_hands.py [--src /path/to/object-detection/analysis/qwen-open-vocab]
Output: data/private/expanded/small_boxes.parquet (lab only; child and video pseudonyms)
"""
import argparse
import sys
import types
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "private" / "expanded"
KEY_DIR = Path("/data2/j7yang/bv-objects-real-world-size-data/id_key")
STORE = Path("/data2/dataset/babyview/2025.2/outputs/object_detections/qwen3.8-27b_setupB_t1/shards")


def hands(v):
    f = STORE / f"{v}.npz"
    if not f.exists():
        f = STORE / f"{v}_rotated.npz"
    if not f.exists():
        return None
    z = np.load(f, allow_pickle=True)
    if len(z["image_id"]) == 0:
        return None
    m = np.isin(z["label"], ["hand", "hands"])
    if not m.any():
        return None
    h = pd.DataFrame(z["bbox"][m].astype(np.float32), columns=["hx0", "hy0", "hx1", "hy1"])
    h["frame_number"] = z["frame_number"][m]; h["video_id"] = v
    return h


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="/home/j7yang/babyview-projects/vss2026/object-detection/analysis/qwen-open-vocab")
    src = Path(ap.parse_args().src)
    R = pd.read_csv(ROOT / "data" / "realworld_size_ratings_expanded.csv", index_col=0)
    small = R.index[pd.qcut(R["size"], 3, labels=["small", "medium", "big"]) == "small"]
    sys.path.insert(0, str(src))
    try:                                    # depth_analysis imports clutter_measures (for its paths only), which imports cv2
        import cv2  # noqa: F401
    except ImportError:
        sys.modules["cv2"] = types.SimpleNamespace(setNumThreads=lambda n: None)
    import depth_analysis as DA
    _, bx, _ = DA.load("dp2", "all", coords=True)
    s = bx[(bx.dataset == "bv") & bx.cat.isin(small)].reset_index(drop=True)
    s["bid"] = np.arange(len(s))
    with Pool(24) as p:
        H = pd.concat([h for h in p.map(hands, s.video_id.unique(), chunksize=8) if h is not None], ignore_index=True)
    j = s[["bid", "video_id", "frame_number", "xmin", "ymin", "xmax", "ymax", "height"]].merge(H, on=["video_id", "frame_number"])
    iw = (np.minimum(j.xmax, j.hx1) - np.maximum(j.xmin, j.hx0)).clip(0)
    ih = (np.minimum(j.ymax, j.hy1) - np.maximum(j.ymin, j.hy0)).clip(0)
    j = j[iw * ih > 0]
    s["hand"] = s.bid.isin(j.bid)
    s["hand_bottom"] = s.bid.isin(j[j.hy1 >= .97 * j.height].bid)
    s["hand_any_in_frame"] = s.set_index(["video_id", "frame_number"]).index.isin(H.set_index(["video_id", "frame_number"]).index)
    ukey = pd.read_csv(KEY_DIR / "child_key.csv", dtype=str).set_index("subject_id").child.to_dict()
    vkey = pd.read_csv(KEY_DIR / "video_key.csv", dtype=str).set_index("video_id").video.to_dict()
    out = pd.DataFrame(dict(child=s.unit.map(ukey), video=s.video_id.map(vkey), frame_number=s.frame_number.astype(int),
                            age_months=s.age_months, category=s.cat, real=s.real, distance_m=s.d, area=s.area,
                            hand=s.hand, hand_bottom=s.hand_bottom, hand_any_in_frame=s.hand_any_in_frame))
    assert out.child.notna().all() and out.video.notna().all()
    out.to_parquet(OUT / "small_boxes.parquet", index=False)
    print(f"{len(out):,} small-object boxes; {len(H):,} hand boxes; hand on object {out.hand.mean():.1%}")


if __name__ == "__main__":
    main()
