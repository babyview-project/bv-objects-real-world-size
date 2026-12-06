# How objects in young children's views change from 5 to 36 months

Code and data for the VSS 2026 abstract *Fewer, smaller and farther: how objects in young children's everyday views
change from 5 to 36 months*.

BabyView head-camera video from 35 children aged 5–36 months recorded at home. Objects were detected and named by
Qwen3.8-27B in frames sampled every 5 s (body parts excluded), depth was estimated by Depth Pro 2, image clutter was
measured on a sample of frames, and activity and location come from BabyView's per-clip labels. This project is
separate from the BabyView objects manuscript (object-detection repo), which shares the detections.

The repo also holds the analyses for the real-world size abstract (*Real real-world size: How children experience
object categories of different real-world sizes in everyday life*); see `REPORT_real_world_size.md` for the results and
figures.

## Layout

```text
analysis/age_scene.py             age changes in every frame measure; context by age; does context explain them
analysis/size_within_category.py  same objects smaller, or different objects? (within-category size by age)
analysis/figures.py               figures/ from results/ (summary tables only)
analysis/descriptives.py          hours, children, ages, objects, context coverage
analysis/check_abstract_numbers.py  checks every number in the abstract against results/
analysis/realworld_size.py        real-world size: distance, visual size, depictions, embeddings (analyze, claims)
analysis/realworld_size_age.py    real-world size: why object distance is flat with age
analysis/realworld_size_figures.py  figures/realworld_size/ (fig1-7; fig8 from realworld_size_age.py)
REPORT_real_world_size.md         the real-world size results, with figures
export/export_data.py             builds data/private/ from the object-detection repo's outputs (lab server only)
export/export_realworld_size.py   adds boxes_depth.parquet, dino_sums.npz and data/realworld_size_ratings.csv
pipeline/                         provenance copies of the preprocessing scripts (see pipeline/README.md)
data/included_categories_qwen_core.txt   the 150 main-set categories
data/category_domains_things27.csv       their THINGS-27 domains
data/realworld_size_ratings.csv          their THINGSplus size ratings
data/private/                     frame and box tables (git-ignored; lab only)
results/                          outputs of analysis/
figures/                          fig1 age changes, fig2 activities by age, fig3 size by activity,
                                  fig4 age change with and without context, fig5 size change per category
```

## Run

```bash
pip install -r requirements.txt
python export/export_data.py          # once, on the lab server
python analysis/age_scene.py          # ~15 min (frame-level fixed-effects models)
python analysis/size_within_category.py
python analysis/descriptives.py
python analysis/figures.py            # reads results/ only
python analysis/check_abstract_numbers.py  # 32 numbers in the abstract vs results/

# real-world size
python export/export_realworld_size.py     # once, after export_data.py
python analysis/realworld_size.py analyze  # ~5 min
python analysis/realworld_size.py claims   # ~10 min (bootstraps)
python analysis/realworld_size_figures.py
python analysis/realworld_size_age.py
```

`results/detection_validation.csv` is the detection validation from the manuscript (Qwen vs trained coders' corrected
boxes on BabyView frames; object-detection `annotation/gold_set/`, summary only).

The ported analyses reproduce the original outputs exactly (checked 2026-12-05: every number in
`results/*.csv` matches object-detection's `results/development/` and `results/bv_vedb_renamed/dev_size_summary.csv`
to < 1e-11).

## Data

`data/private/` (a symlink to `/data2/j7yang/bv-objects-real-world-size-data/private`) holds BabyView-derived tables:

| File | Rows | Contents |
|---|---|---|
| `frames.parquet` | 1,026,746 frames | child, video, frame_number, age_months; objects, categories, people, depicted, median box area, mean box center, share cut off by the edge, scene depth, nearest object, any object within 0.5 m, indoor, Location, Activity |
| `clutter.parquet` | 7,000 frames | edge density, Felzenszwalb segments, Feature Congestion |
| `boxes_core.parquet` | 5,441,089 boxes | core-category boxes: child, month, age, video, frame, category, format, area |
| `boxes_depth.parquet` | 4,943,338 boxes | main-set boxes with Depth Pro 2 distance (spec focal length), area, center, format, indoor; near / large / older splits |
| `dino_sums.npz` | 35,700 cells | DINOv3 embedding sums and counts per child x category x real x near x large x older |

Child and video IDs are pseudonyms (C01–C35 by age at first recording; V00001…); recording dates are removed. The key
to BabyView IDs is kept outside the repo. No images are included. These tables are for the lab only: BabyView data
use agreements apply, and they are not to be committed or published.
