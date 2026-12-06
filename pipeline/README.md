# pipeline/ (provenance copies)

Copies of the object-detection repo scripts that produced the tables in `data/private/`, taken on 2026-12-05 from
`object-detection` at commit e3bcf63 plus uncommitted changes. They run only inside that repo (they import its
modules and read BabyView frames and the Qwen box store), so they are here for reference, not to run.

| Step | Script | Output used here |
|---|---|---|
| 1. Objects per frame | Qwen3.8-27B open-vocabulary detection at 0.2 Hz (object-detection repo, `analysis/qwen-open-vocab/`) | box store |
| 2. Frame statistics, body parts removed | `build_frame_stats.py` | `bv_vedb_renamed/frames.csv.gz` |
| 3. Core-category boxes per child-month | `build_child_month_means.py` | `dev_within_child_renamed/boxes.parquet` |
| 4. Depth | `depth/depth_pro_sample.py` -> `depth/depth_run.py` (Depth Pro 2, GPU) -> `depth_analysis.py` (loader, focal rescaling) -> `depth_scene.py` | `depth/all_boxes.csv.gz`, `depth/scene_frames_dp2.csv.gz` |
| 5. Image clutter | `clutter_measures.py` | `clutter/frame_clutter.csv.gz` |
| 6. Original analyses (ported to `analysis/`) | `dev_age_scene.py`, `development_within_child.py` (object-size part) | |

Activity and location labels come from BabyView's `merged_contexts.csv` (one label per 10-s clip, model-generated).
