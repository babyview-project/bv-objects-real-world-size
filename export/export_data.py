#!/usr/bin/env python3
"""Build this repo's data from the object-detection repo's preprocessed outputs (BabyView only, body parts excluded).

Run once on the lab server (needs the object-detection repo's private outputs and BabyView's context labels):
  python export/export_data.py [--src /path/to/object-detection/analysis/qwen-open-vocab]

Child and video IDs are replaced with pseudonyms (C01..., V00001...) and recording dates are dropped. The key back to
the original IDs is written outside the repo (KEY_DIR) and is never committed.

Inputs (object-detection, analysis/qwen-open-vocab/out/private/):
  bv_vedb_renamed/frames.csv.gz        per frame: objects, categories, people, depictions, median box area, box center
                                        (build_frame_stats.py; body-part boxes removed)
  depth/all_boxes.csv.gz               per box coordinates (depth_pro_sample.py), for the share of boxes cut off by
                                        the frame edge
  depth/scene_frames_dp2.csv.gz        per frame Depth Pro 2: scene depth, nearest object, any object within 0.5 m
                                        (depth_run.py -> depth_scene.py)
  clutter/frame_clutter.csv.gz         image clutter on the clutter sample (clutter_measures.py)
  dev_within_child_renamed/boxes.parquet  core-category boxes with area (build_child_month_means.py)
  /ccn2a/dataset/babyview/2025.2/outputs/merged_contexts.csv   Location and Activity per 10-s clip (model-generated)
Outputs (data/private/, git-ignored; a symlink to /data2):
  frames.parquet         one row per frame, every measure merged (what analysis/age_scene.py reads)
  clutter.parquet        clutter sample
  boxes_core.parquet     core-category boxes (analysis/size_within_category.py)
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "private"
KEY_DIR = Path("/data2/j7yang/bv-objects-real-world-size-data/id_key")   # outside the repo
CTX = Path("/ccn2a/dataset/babyview/2025.2/outputs/merged_contexts.csv")
W, H = 512, 910   # BabyView frames (rotated to portrait)

ap = argparse.ArgumentParser()
ap.add_argument("--src", default="/home/j7yang/babyview-projects/vss2026/object-detection/analysis/qwen-open-vocab")
P = Path(ap.parse_args().src) / "out" / "private"
OUT.mkdir(parents=True, exist_ok=True); KEY_DIR.mkdir(parents=True, exist_ok=True)


def frames():
    """Same merge as object-detection's dev_age_scene.py (frames())."""
    f = pd.read_csv(P / "bv_vedb_renamed/frames.csv.gz", dtype={"video_id": str, "unit": str})
    f = f[f.dataset == "bv"].copy()
    b = pd.read_csv(P / "depth/all_boxes.csv.gz", usecols=["dataset", "video_id", "frame_number", "xmin", "ymin", "xmax", "ymax"],
                    dtype={"video_id": str})
    b = b[b.dataset == "bv"]
    b["trunc"] = (b.xmin <= .01 * W) | (b.ymin <= .01 * H) | (b.xmax >= .99 * W) | (b.ymax >= .99 * H)
    t = b.groupby(["video_id", "frame_number"]).trunc.mean().rename("truncated").reset_index()
    s = pd.read_csv(P / "depth/scene_frames_dp2.csv.gz", dtype={"video_id": str, "unit": str})
    s = s[s.dataset == "bv"][["video_id", "frame_number", "scene_d", "nearest", "any_near05", "indoor"]]
    f = f.merge(t, on=["video_id", "frame_number"], how="left").merge(s, on=["video_id", "frame_number"], how="left")
    c = pd.read_csv(CTX, usecols=["video_id", "Location", "Activity"])
    c["vid"] = c.video_id.str.replace(r"_\d{3}\.mp4$", "", regex=True)
    c["clip"] = c.video_id.str.extract(r"_(\d{3})\.mp4$")[0].astype(int)
    f["clip"] = f.frame_number // 10
    f = f.merge(c[["vid", "clip", "Location", "Activity"]].rename(columns={"vid": "video_id"}), on=["video_id", "clip"], how="left")
    return f.drop(columns=["clip", "dataset", "n_hand", "n_face", "age_bin", "home"], errors="ignore")


f = frames()
cl = pd.read_csv(P / "clutter/frame_clutter.csv.gz", dtype={"video_id": str, "unit": str})
cl = cl[cl.dataset == "bv"].drop(columns=["dataset"])
bx = pd.read_parquet(P / "dev_within_child_renamed/boxes.parquet")

# pseudonyms: children ordered by first age recorded, videos in order of child and age
kids = f.groupby("unit").age_months.min().sort_values().index
ukey = {u: f"C{i + 1:02d}" for i, u in enumerate(kids)}
vids = pd.concat([f[["unit", "age_months", "video_id"]], cl[["unit", "age_months", "video_id"]],
                  bx[["unit", "age_months", "video_id"]]]).groupby("video_id").agg(unit=("unit", "first"), age=("age_months", "min"))
vids = vids.assign(c=vids.unit.map(ukey)).sort_values(["c", "age"])
vkey = {v: f"V{i + 1:05d}" for i, v in enumerate(vids.index)}
assert set(bx.unit) <= set(ukey) and set(cl.unit) <= set(ukey)
pd.Series(ukey, name="child").rename_axis("subject_id").to_csv(KEY_DIR / "child_key.csv")
pd.Series(vkey, name="video").rename_axis("video_id").to_csv(KEY_DIR / "video_key.csv")


def pseudo(d):
    d = d.copy(); d["unit"] = d.unit.map(ukey); d["video_id"] = d.video_id.map(vkey)
    assert d.unit.notna().all() and d.video_id.notna().all()
    return d.rename(columns={"unit": "child", "video_id": "video"})


for name, d in (("frames", f), ("clutter", cl), ("boxes_core", bx)):
    d = pseudo(d); d.to_parquet(OUT / f"{name}.parquet", index=False)
    print(f"{name}: {len(d):,} rows, {d.child.nunique()} children -> {OUT / f'{name}.parquet'}")
