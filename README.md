# bv-objects-real-world-size

Code, summary results and figures for our VSS 2026 abstract *Real real-world size: How children experience object
categories of different real-world sizes in everyday life*, from BabyView head-camera video (35 children aged 6–37
months, recorded at home). It covers how far away objects of different real-world sizes are, how much of the view they
fill, how often children see them as depictions, and whether DINOv3 embeddings of children's views carry real-world
size. Results and figures are written up in [`REPORT_real_world_size.md`](REPORT_real_world_size.md).

The repo also holds age-changes analyses: how the number, size and distance of objects in view change with age, and
whether activity and location explain those changes. Some of these may be added to the abstract.

Objects were detected and named by Qwen3.8-27B in frames sampled every 5 s (body parts excluded), distance was
estimated by Depth Pro 2, image clutter was measured on a sample of frames, and activity and location come from
BabyView's per-clip labels. Real-world size ratings come from THINGSplus (Stoinski et al., 2024). The detections are
shared with the BabyView objects manuscript (object-detection repo), but this project is separate from it.

## Layout

```text
analysis/
  realworld_size.py             real-world size: distance, visual size, depictions, embeddings (stages: analyze, claims)
  realworld_size_age.py         real-world size: why object distance stays flat with age (also draws fig8)
  realworld_size_small_age.py   expanded set: do small objects get closer with age? (category, activity, hands)
  realworld_size_rdm_tests.py   RDM ~ size: permutation tests, depiction control, each child (fig9)
  realworld_size_rdm_animacy.py RDM ~ size among inanimate objects vs animals
  realworld_size_rdm_animacy_children.py  the inanimate RDM ~ size test in each child; set level without depiction
  realworld_size_children_effects.py      each size-group effect (distance, visual size, within 0.5 m) in each child
  realworld_size_human_sim.py   DINOv3 RDM vs THINGS odd-one-out similarity; size beyond it
  realworld_size_fig10.py       fig10: animacy and human similarity
  realworld_size_fig11.py       fig11: size-difference, DINOv3 and human matrices side by side; worked example
  realworld_size_figures.py     figures/realworld_size/ fig1-7
  age_scene.py                  age changes in every frame measure; context by age; does context explain them
  size_within_category.py       same objects smaller, or different objects? (within-category size by age)
  descriptives.py               hours, children, ages, objects, context coverage
  figures.py                    figures/ fig1-5, from results/ only
  check_abstract_numbers.py     checks 32 age-change numbers (from an earlier draft) against results/
export/
  export_data.py                builds data/private/ from the object-detection repo's outputs (lab server only)
  export_realworld_size.py      adds boxes_depth.parquet and dino_sums.npz (lab server only)
  export_realworld_size_expanded.py   the same for the expanded set, 395 categories (data/private/expanded/; lab only)
  export_small_hands.py         small objects of the expanded set with Qwen hand overlap (lab only)
pipeline/                       provenance copies of the preprocessing scripts; not runnable here (see pipeline/README.md)
data/
  included_categories_qwen_core.txt   the 150 main-set categories
  category_domains_things27.csv       their THINGS-27 domains
  realworld_size_ratings.csv          their THINGSplus real-world size ratings
  included_categories_expanded.txt    the 395-category expanded set (main set + exact THINGS matches; see the report)
  realworld_size_ratings_expanded.csv its THINGSplus ratings
  private/                            frame and box tables (git-ignored; lab only; see Data)
results/
  realworld_size/               real-world size tables (abstract numbers: claims.csv for distance and visual size;
                                rdm_animacy.csv and rdm_animacy_nodep.csv for the inanimate RDM;
                                rdm_animacy_children.csv and children_effects.csv for each child)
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
# the same on the expanded set (395 categories): results/realworld_size_expanded/, figures/realworld_size_expanded/
python export/export_realworld_size_expanded.py   # lab server only, ~5 min (already done)
RWS_SET=expanded python analysis/realworld_size.py analyze   # then claims, realworld_size_age.py, realworld_size_figures.py
RWS_SET=new python analysis/realworld_size.py analyze        # the 245 new categories alone (held-out test); same stages
python export/export_small_hands.py && python analysis/realworld_size_small_age.py   # small objects and age
# reviewer checks (150 categories; RWS_SET=expanded|new for the other sets). The human-similarity check needs
# THINGS-data's spose_similarity.mat (OSF f5rn6, data/) in /data2/j7yang/ext/things_behavior/
OMP_NUM_THREADS=1 python analysis/realworld_size_rdm_tests.py   # ~5 min; permutations
python analysis/realworld_size_rdm_animacy.py
OMP_NUM_THREADS=1 python analysis/realworld_size_rdm_animacy_children.py   # ~5 min
python analysis/realworld_size_children_effects.py   # ~2 min; bootstrap over each child's videos
python analysis/realworld_size_human_sim.py
python analysis/realworld_size_fig10.py
python analysis/realworld_size_fig11.py

# age changes
python analysis/age_scene.py               # ~15 min (frame-level fixed-effects models)
python analysis/size_within_category.py
python analysis/descriptives.py
python analysis/figures.py                 # reads results/ only
python analysis/check_abstract_numbers.py  # exits 1 if any of those numbers disagrees with results/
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
