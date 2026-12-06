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
| 7. Real-world size: boxes with depth, DINOv3 sums | `realworld_size_prep.py` (`prep` stage; the original `realworld_size.py`, also holding the `analyze` / `claims` stages ported to `analysis/realworld_size.py`) | `realworld_size/bv_boxes.pkl`, `realworld_size/dino_sums.pkl` |

Activity and location labels come from BabyView's `merged_contexts.csv` (one label per 10-s clip, model-generated).

Real-world size (step 7, taken 2026-12-05 from object-detection e3bcf63 plus uncommitted files): `prep` loads the full
Depth Pro 2 run with `depth_analysis.load("dp2", "all", coords=True)`, keeps BabyView main-set boxes, and sums the
L2-normalized DINOv3 vectors of each box from the Qwen embedding store per (child, category, real, near, large, older).
Size ratings: THINGSplus object-level property ratings (OSF jum2f, `_property-ratings.tsv`, downloaded 2026-12-04).
