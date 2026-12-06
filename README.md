# bv-objects-real-world-size

Code, summary results and figures for two VSS 2026 abstracts on the objects in young children's everyday views, from
BabyView head-camera video (35 children aged 5–36 months, recorded at home):

1. **Real-world size**: *Real real-world size: How children experience object categories of different real-world sizes
   in everyday life*. How far away objects of different real-world sizes are, how big they look, how often children
   see them as depictions, and whether DINOv3 embeddings of children's views carry real-world size. Results and figures
   are written up in [`REPORT_real_world_size.md`](REPORT_real_world_size.md).
2. **Age changes**: *Fewer, smaller and farther: how objects in young children's everyday views change from 5 to 36
   months*. How the number, size and distance of objects in view change with age, and whether activity and location
   explain those changes.

Objects were detected and named by Qwen3.8-27B in frames sampled every 5 s (body parts excluded), distance was
estimated by Depth Pro 2, image clutter was measured on a sample of frames, and activity and location come from
BabyView's per-clip labels. Real-world size ratings come from THINGSplus (Stoinski et al., 2024). The detections are
shared with the BabyView objects manuscript (object-detection repo), but this project is separate from it.

## Layout

```text
analysis/
  realworld_size.py             real-world size: distance, visual size, depictions, embeddings (stages: analyze, claims)
  realworld_size_age.py         real-world size: why object distance stays flat with age (also draws fig8)
  realworld_size_figures.py     figures/realworld_size/ fig1-7
  age_scene.py                  age changes in every frame measure; context by age; does context explain them
  size_within_category.py       same objects smaller, or different objects? (within-category size by age)
  descriptives.py               hours, children, ages, objects, context coverage
  figures.py                    figures/ fig1-5, from results/ only
  check_abstract_numbers.py     checks all 32 numbers in the age-changes abstract against results/
export/
  export_data.py                builds data/private/ from the object-detection repo's outputs (lab server only)
  export_realworld_size.py      adds boxes_depth.parquet and dino_sums.npz (lab server only)
pipeline/                       provenance copies of the preprocessing scripts; not runnable here (see pipeline/README.md)
data/
  included_categories_qwen_core.txt   the 150 main-set categories
  category_domains_things27.csv       their THINGS-27 domains
  realworld_size_ratings.csv          their THINGSplus real-world size ratings
  private/                            frame and box tables (git-ignored; lab only; see Data)
results/
  realworld_size/               real-world size tables (claims.csv: estimates and 95% CIs for the abstract numbers)
  *.csv                         age-changes tables; detection_validation.csv (see below)
figures/
  realworld_size/               fig1 distance and visual size, fig2 near views, fig3 categories, fig4 depictions,
                                fig5 RDM vs size, fig6 robustness, fig7 age, fig8 age diagnostics
  fig1-5                        age changes, context by age, size by activity, age change with and without context,
                                size change per category
REPORT_real_world_size.md       the real-world size results, with figures
```

## Run

```bash
pip install -r requirements.txt
ln -s /data2/j7yang/bv-objects-real-world-size-data/private data/private   # on the lab server

# only to rebuild data/private/ from object-detection (already done)
python export/export_data.py
python export/export_realworld_size.py     # after export_data.py

# real-world size
python analysis/realworld_size.py analyze  # ~5 min
python analysis/realworld_size.py claims   # ~10 min (bootstraps)
python analysis/realworld_size_figures.py
python analysis/realworld_size_age.py

# age changes
python analysis/age_scene.py               # ~15 min (frame-level fixed-effects models)
python analysis/size_within_category.py
python analysis/descriptives.py
python analysis/figures.py                 # reads results/ only
python analysis/check_abstract_numbers.py  # exits 1 if any abstract number disagrees with results/
```

`analysis/figures.py` reads only `results/`, so it runs without `data/private/`. `realworld_size_figures.py` also needs
`data/private/` for the per-child dots and the RDMs.

## Reproducibility

The analyses were ported from the object-detection repo and reproduce its outputs (checked 2026-12-05):

- Age changes: every number in `results/*.csv` matches object-detection's `results/development/` and
  `results/bv_vedb_renamed/dev_size_summary.csv` to < 1e-11.
- Real-world size: `analyze` outputs match exactly. Bootstrap CIs of child-level contrasts in `claims` differ in the
  2nd decimal, because children are resampled in pseudonym order rather than by BabyView ID.

`results/detection_validation.csv` is the detection validation from the manuscript (Qwen vs trained coders' corrected
boxes on BabyView frames; object-detection `annotation/gold_set/`, summary only).

## Data

`data/private/` (a symlink to `/data2/j7yang/bv-objects-real-world-size-data/private`) holds BabyView-derived tables:

| File | Rows | Contents |
|---|---|---|
| `frames.parquet` | 1,026,746 frames | child, video, frame_number, age_months; objects, categories, people, depicted, median box area, mean box center, share cut off by the edge, scene depth, nearest object, any object within 0.5 m, indoor, Location, Activity |
| `clutter.parquet` | 7,000 frames | edge density, Felzenszwalb segments, Feature Congestion |
| `boxes_core.parquet` | 5,441,089 boxes | core-category boxes: child, month, age, video, frame, category, format, area |
| `boxes_depth.parquet` | 4,943,338 boxes | main-set boxes with Depth Pro 2 distance (spec focal length), area, center, format, indoor; near / large / older splits |
| `dino_sums.npz` | 35,700 cells | DINOv3 embedding sums and counts per child x category x real x near x large x older |

Child and video IDs are pseudonyms (C01–C35 by age at first recording; V00001…), and recording dates are removed. The
key to BabyView IDs is kept outside the repo. No images are included. These tables are for the lab only: BabyView data
use agreements apply, so they must never be committed or published.
