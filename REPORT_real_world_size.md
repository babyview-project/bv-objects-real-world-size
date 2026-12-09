# Real real-world size: how children experience objects of different real-world sizes

This report walks through the analyses behind our VSS abstract on real-world size: what was computed, why, and what
each result does and does not show. Every number comes from the scripts in `analysis/` (each section names its own;
the Files table lists them all), and every figure from `analysis/realworld_size_figures.py` or, for fig9–11, the
scripts named in Section 5.
The figures show aggregates only: children appear as anonymous dots, and nothing shows a frame.

## Summary

Children learn how big objects are from their everyday experiences. But how big an object looks depends on how far away
it is, and on whether it is the object itself or a depiction. We asked what children's experiences with objects of
different real-world sizes actually look like.

Big objects were farther from children than small objects, yet still took up much more of the frame. Small objects often
came within 0.5 m, but even then stayed small in view. Vehicles and wild and farm animals were the exception: children
saw them almost only as toys, books and screens. In DINOv3 embeddings of children's object views, categories closer in
real-world size had more similar embeddings. This held after accounting for visual size, distance, animacy, semantic
domain and depiction, and it held in every child, as did the visual-size difference; the other size effects held in at
least 28 of 32 children. It was carried by inanimate objects and was largely independent of
human similarity judgments (THINGS odd-one-out). As children got older, the scenes they viewed became deeper, but objects
of the same category stayed at similar distances. All of this held, mostly more strongly, with 395 categories.

## 1. Data and pipeline

We analyzed egocentric videos from the BabyView dataset: 35 children, 6–37 months, with frames sampled every 5 s
(1,026,746 frames, about 1,426 hours of video). An open-vocabulary model (Qwen) detected and named objects in each
frame and labeled each object as real or as a depiction (toy, picture, drawing, screen). We kept the 150 crowd-validated
categories of our main set, which gave 4,943,338 detections in 942,520 frames.

We estimated each object's distance with a monocular depth model (Depth Pro 2). Distance is the median depth over the
central half of the box, scaled to the camera's specified focal length. Visual size is the box's share of the frame.

For real-world size, we used adult ratings from THINGSplus (Stoinski et al., 2024). These rate each concept on a
0–520 scale running from a grain of sand to a skyscraper. 139 of our 150 categories match a THINGS concept exactly; for
the other 11, which are broad categories like *garment* or *utensil*, we took the median over the THINGS concepts mapped
to them. We split the categories into thirds by rating:

| | ratings | examples |
|---|---|---|
| small | 153–233 | eraser, spoon, cup, phone, sock |
| medium | 235–266 | pot, backpack, pillow, laptop, cat |
| big | 267–397 | chair, couch, bed, refrigerator, truck |

Because the size ratings come from outside our data, "big objects are farther away" is not built in. It would be if we
had estimated physical size from depth and box size.

For embeddings, each box was cut out of its frame, resized by the model's image processor, and passed through DINOv3
ViT-B/16 (`facebook/dinov3-vitb16-pretrain-lvd1689m`, trained on web images, not on BabyView); we keep the 768-d CLS
(pooler) output. Section 5 explains how these become a category-by-category dissimilarity matrix (RDM). Animacy is the
*animal* domain of the THINGS-27 domains we use in the manuscript.

Unless noted, numbers for children use real objects only. We take each child's median, then average over children. Numbers
for categories include all formats.

## 2. Big objects are farther away, and still fill more of the view

![distance and visual size](figures/realworld_size/fig1_distance_visual_size.png)

Objects from the largest third of categories were farther away than objects from the smallest third (1.51 vs. 0.89 m;
1.69× as far, 95% CI [1.53, 1.86]). Yet they took up eight times more of the frame (8.6% vs. 1.0%; 8.2×, [7.1, 9.4]).
Medium and big objects were at about the same distance (1.47 vs. 1.51 m; ratio 1.03 [0.94, 1.12]), so the step in
distance is between small objects and everything else. Visual size grew at every step.

| | small | medium | big |
|---|---|---|---|
| distance (m) | 0.89 [0.82, 0.97] | 1.47 [1.36, 1.59] | 1.51 [1.39, 1.63] |
| share of the frame | 1.0% [1.0, 1.1] | 2.3% [2.0, 2.7] | 8.6% [7.3, 9.9] |

*Mean over 35 children, 95% CI.*

The same pattern holds across individual categories:

![categories](figures/realworld_size/fig3_categories.png)

Across the 150 categories, real-world size was strongly related to visual size (Spearman's rho = 0.71 [0.64, 0.78])
and more weakly to distance (rho = 0.35 [0.18, 0.50]; 0.44 [0.29, 0.58] for real objects only). The open dots are
categories seen mostly as depictions. Several of them are big categories seen at about half a meter, which is what
weakens the distance relation.

## 3. Small objects come close, but stay small

![near views](figures/realworld_size/fig2_near_views.png)

Small objects were more often within 0.5 m of children (24% vs. 15% of views; difference 9 percentage points
[6.5, 11.7]). But even then they filled only 3.5% of the frame [3.3, 3.8]. Big objects at the same range filled 36%,
ten times more. A small object held close covers about as much of the view as a medium object at its usual distance.

We expected small objects to vary more in how big they look, but they did not. The spread of visual size within a category
was about the same for small objects as for big ones, or slightly smaller (10–90% range of log area: 1.16 small, 1.34
medium, 1.31 big).

## 4. The exceptions: vehicles and wild and farm animals are depictions

![depictions](figures/realworld_size/fig4_depictions.png)

Vehicles like buses, trucks, tractors and fire trucks were 97.7–99.6% depictions. They appeared at 0.44–0.75 m and
filled 2.1–2.7% of the frame, about as close and as small as small objects (0.76 m and 1.0%, all formats). Wild and
farm animals were 98–99.6% depictions. Not every vehicle or animal works this way: bicycles (29% depictions), shopping
carts (76%) and tricycles (91%) were mostly real or mixed, and seen from 1.4–1.8 m, like other big things. Cats and dogs
were only 64–65% depictions, because many of them are real pets. So for many big categories, what children see is the
size of the toy, not the size of the real thing. The line runs along interaction: at home, where BabyView was recorded,
big things children ride, push or live with are seen as real, and big things they do not interact with directly are seen
as depictions (Section 8 shows the same with 395 categories).

## 5. Embeddings of children's views are organized by real-world size

**The question.** When a vision model looks at the objects children actually see, do categories of similar real-world
size end up with similar embeddings? If so, children's views carry real-world size in their visual features, not only
through how big or how far objects are. The answer is yes, modestly: Spearman's rho = 0.27 across category pairs, and
about half of that survives every control we could build. The rest of this section explains what is computed, then the
results, then two checks (animacy and human similarity judgments).

### 5.1 What the RDM is

The RDM is a 150 × 150 table with one cell per pair of categories, holding how different the two categories' average
DINOv3 vectors are. It is built in four steps (`rdm()` and `_mats()` in `analysis/realworld_size.py`):

1. **One vector per box.** Each box's 768-d DINOv3 vector is scaled to length 1, so every box counts equally.
2. **One vector per category.** Average the box vectors of a category over all children and boxes (all formats, real
   and depicted; the "real" slice uses real boxes only). Categories need at least 20 boxes. Result: 150 × 768.
3. **Z-score each dimension across categories.** Each of the 768 dimensions has its mean over the 150 categories
   subtracted and is divided by its SD. This removes what every category shares (e.g., "a crop from a home video"), so
   distances reflect how categories differ from each other.
4. **Cosine distance between every pair**: 1 − cos(angle) between the two z-scored vectors (0 = same direction, 1 =
   unrelated, 2 = opposite).

```text
e_box  = DINOv3 CLS vector / its length
m_c    = mean of e_box over the boxes of category c
z_c    = (m_c − mean over categories) / SD over categories        (per dimension)
D_ij   = 1 − (z_i · z_j) / (|z_i| |z_j|)
```

The RDM has 150 × 149 / 2 = 11,175 distinct pairs. Every test below is a correlation over those 11,175 numbers.

Two points matter for reading it. The crop is resized to a fixed input size, so DINOv3 is never told how big the box was
on screen; visual size can only leak in through resolution, blur and how much surrounding context is in the box. And
DINOv3 was trained on adult web images: the RDM reflects both children's views and what this model does with them
(Section 9).

**A worked example**, six categories from the real matrices (`analysis/realworld_size_fig11.py` prints them). Size
ratings: spoon 190, cup 210, cat 246, pillow 257, chair 290, couch 326.

| DINOv3 distance | spoon | cup | pillow | cat | chair | couch |
|---|---|---|---|---|---|---|
| spoon | 0 | **0.64** | 1.15 | 1.03 | 1.21 | 1.36 |
| cup | 0.64 | 0 | 1.15 | 1.17 | 1.11 | 1.21 |
| pillow | 1.15 | 1.15 | 0 | 0.93 | 0.84 | **0.41** |
| cat | 1.03 | 1.17 | 0.93 | 0 | 1.13 | 1.08 |
| chair | 1.21 | 1.11 | 0.84 | 1.13 | 0 | **0.63** |
| couch | 1.36 | 1.21 | 0.41 | 1.08 | 0.63 | 0 |

| size difference (rating points) | spoon | cup | pillow | cat | chair | couch |
|---|---|---|---|---|---|---|
| spoon | 0 | 20 | 67 | 56 | 100 | 136 |
| cup | 20 | 0 | 47 | 36 | 80 | 116 |
| pillow | 67 | 47 | 0 | 11 | 33 | 69 |
| cat | 56 | 36 | 11 | 0 | 44 | 80 |
| chair | 100 | 80 | 33 | 44 | 0 | 36 |
| couch | 136 | 116 | 69 | 80 | 36 | 0 |

Spoon–cup and chair–couch are close in size and close in DINOv3; spoon–couch is far on both. Pillow–couch is the
closest DINOv3 pair, which likely also reflects shared material and setting (soft furnishings, often in the same crop):
this is why the controls below matter. Cat is mid-sized but far from everything, because animacy dominates.

![the three matrices](figures/realworld_size/fig11_matrices.png)

*Figure 11. All 150 categories sorted by size rating (smallest top-left); each cell shown as its rank within its own
matrix, since every test is a rank correlation. The size-difference matrix is a smooth gradient by construction. DINOv3
shows a faint version of it (darker near the diagonal, lighter in the small × big corners). The human matrix
(Section 5.5) shows category blocks with little size gradient.*

### 5.2 How size structure is tested

The test lines up the DINOv3 RDM with a size-difference matrix, pair by pair, and asks whether they rank together.

1. **Size-difference matrix.** For every pair, |size_i − size_j| in THINGSplus rating points. The predictor is
   continuous; the small / medium / big thirds are used only for distance and visual size (Sections 2–4).
2. **RSA correlation.** Spearman's rho between the 11,175 off-diagonal pairs of the two matrices.
3. **Control matrices**, built the same way, one cell per pair:
   - visual size: |median log box area_i − median log box area_j|
   - distance: |median log distance_i − median log distance_j|
   - animacy: 1 if one category is an animal and the other is not, else 0
   - domain: 1 if the THINGS-27 domains differ, else 0
   - depiction: |share of boxes depicted_i − share depicted_j| (Qwen's per-box format label)
   - human similarity (Section 5.5): the human RDM itself
4. **Partial correlation.** Rank every matrix's pairs, regress the control ranks out of both the DINOv3 ranks and the
   size ranks, and correlate the residuals. This asks: among pairs that differ equally in visual size, distance and so
   on, are those closer in real-world size still closer in DINOv3?
5. **p-values by permutation (Mantel test**; `analysis/realworld_size_rdm_tests.py`). The pairs are not independent
   (each category is in 149 of them), so ordinary p-values would be far too small. We shuffle the category labels of the
   DINOv3 RDM (rows and columns together) 10,000 times, keep the predictor and controls fixed, and recompute rho. The
   null's 97.5th percentile is about 0.02. p = (shuffles ≥ observed + 1) / 10,001, one-sided; p < .0001 means no
   shuffle reached the observed value, the smallest p 10,000 shuffles can give.
6. **Confidence intervals** resample categories (not pairs) with replacement, 2,000 times.

### 5.3 Results

![RDM by size](figures/realworld_size/fig5_rdm_size.png)

Categories closer in real-world size had more similar DINOv3 embeddings (rho = 0.27 [0.19, 0.36]). The right panel of
Figure 5 shows embedding distance rising steadily with the size difference.

Part of this could come from what children see rather than from size itself: big objects fill more of the view (Section
2), so DINOv3 could be grouping categories by apparent size. We therefore partialled out the pairwise differences in
visual size, distance, animacy and semantic domain. The relationship persisted (rho = 0.14 [0.08, 0.20]; Figure 5's
"with controls"), so about half of it is not carried by these cues. Restricting to pairs of categories in the same
domain (e.g., furniture with furniture) and partialling out visual size and distance, the relationship held for real
objects (rho = 0.21 [0.07, 0.35]). It was not reliable with depictions included (rho = 0.14 [−0.01, 0.29]).

![controls](figures/realworld_size/fig9_rdm_controls.png)

**Depiction.** Toy and picture vehicles and animals could carry part of the effect (a toy truck and a toy cat look more
alike than a truck and a cat), so we added the pairwise difference in the share of a category's views that are
depictions as a further control.

| | categories | no controls | visual size | + distance | + animacy | + domain | + depiction |
|---|---|---|---|---|---|---|---|
| all formats | 150 | .27 | .18 | .15 | .15 | .14 | .11 |
| real objects | 147 | .30 | .18 | .15 | .15 | .14 | .14 |
| categories ≤ 50% depicted | 116 | .35 | .19 | .14 | .14 | .13 | .14 |

*Controls added in turn, left to right; every value p < .0001 by permutation (`results/realworld_size/rdm_tests.csv`).*

Visual size takes the largest share of the raw relationship. The depiction control lowers the all-formats value from
0.14 to 0.11. It leaves real objects, and the categories seen mostly as real, at 0.14. What survives every control is
the part of the size relation not explained by how big, how far, what kind, or how often depicted the objects are in
children's views.

### 5.4 Inanimate objects vs animals

![animacy and human similarity](figures/realworld_size/fig10_animacy_human.png)

In adults, real-world size organizes inanimate objects more than animals (`analysis/realworld_size_rdm_animacy.py`).
The same holds here. Among the 133 inanimate categories rho = 0.36 (0.16 with visual size, distance and depiction
controlled; both p < .0001). Among the 17 animal categories it is weak and not reliable (0.17, p = .09; 0.11, p = .18).
The animal test has little power (136 pairs), and almost all animal views are toys and pictures. With 395 categories
the pattern is the same (inanimate 0.42 and 0.19; animals 0.18, p = .01, and 0.12, p = .07).

Controlling visual size, distance and domain without depiction, the inanimate value is 0.19 (p < .0001; real objects
0.14). The inanimate test also holds in each child (`analysis/realworld_size_rdm_animacy_children.py`; the 32 children
with at least 30 categories, 37–121 inanimate categories each, 2,000 permutations per child). Every one of the 32 was
positive and significant (p < .05) at every step: no controls (mean rho = 0.31 [0.29, 0.32]), visual size, distance and
domain (0.18 [0.17, 0.19]), and with depiction added (0.16 [0.15, 0.17]) (`results/realworld_size/rdm_animacy_children.csv`,
rows in random order).

### 5.5 Human similarity (THINGS odd-one-out)

**Why.** DINOv3 groups objects by kind, and kinds differ in size (furniture is big, cutlery is small). The size
structure could then be a by-product of the semantic similarity people also use. To test this we built a human RDM and
used it two ways: as something to compare DINOv3 with, and as one more control (`analysis/realworld_size_human_sim.py`).

**The human RDM.** In the THINGS triplet task (Hebart et al., 2023), adults saw three objects and picked the odd one
out, millions of times over 1,854 concepts. A 66-dimension embedding (SPoSE) was fit to those choices, and THINGS-data
gives from it a 1,854 × 1,854 similarity: the predicted probability that two concepts are kept together, averaged over
every possible third object (`spose_similarity.mat`, OSF f5rn6). For each of our categories we take the THINGS concepts
its size rating uses (the exact match, or the several concepts mapped to a broad category like *utensil*), average the
similarity over those concept pairs, and set human distance = 1 − similarity. The six example categories:

| human distance | spoon | cup | pillow | cat | chair | couch |
|---|---|---|---|---|---|---|
| spoon | 0 | 0.30 | 0.75 | 0.91 | 0.54 | 0.72 |
| cup | 0.30 | 0 | 0.53 | 0.88 | 0.43 | 0.56 |
| pillow | 0.75 | 0.53 | 0 | 0.84 | 0.34 | 0.19 |
| cat | 0.91 | 0.88 | 0.84 | 0 | 0.87 | 0.80 |
| chair | 0.54 | 0.43 | 0.34 | 0.87 | 0 | 0.18 |
| couch | 0.72 | 0.56 | 0.19 | 0.80 | 0.18 | 0 |

The pattern resembles DINOv3's: kitchen things together, furniture together, cat apart.

**The tests.** All are Spearman rho over the category pairs, with permutation p (10,000 shuffles of the first matrix's
category labels; `results/realworld_size/rdm_human.csv`).

| test | first matrix | second matrix | controlled for | rho, all formats (150) / real (147) | reads as |
|---|---|---|---|---|---|
| DINOv3 vs human | DINOv3 RDM | human RDM | — | .46 / .43 | DINOv3 and people group objects similarly |
| human vs size | human RDM | size difference | — | .10 / .09 (p < .001) | people's similarity judgments track size only weakly |
| human vs size, controlled | human RDM | size difference | visual size, distance, animacy, domain, depiction | .05 / .05 (p = .04) | almost nothing left |
| DINOv3 vs size | DINOv3 RDM | size difference | — | .27 / .30 | the main result |
| DINOv3 vs size, beyond humans | DINOv3 RDM | size difference | human RDM | .25 / .29 | human similarity explains little of it |
| DINOv3 vs size, all controls | DINOv3 RDM | size difference | visual size, distance, animacy, domain, depiction | .11 / .14 | as in 5.3 |
| DINOv3 vs size, all controls + human | DINOv3 RDM | size difference | all of the above + human RDM | .10 / .13 | adding human similarity removes .01 |

*Every DINOv3 row p < .0001.*

**What this shows.** The size structure in DINOv3's RDM is not borrowed from the semantic similarity people use in the
triplet task. If DINOv3 only grouped objects "the way people do", controlling for human similarity would have removed
the size relation; it lowered it by 0.02.

**What it does not show.**
- That people lack size knowledge. They made the size ratings. The triplet task rewards picking the odd *kind* of
  thing, so size rarely decides a choice. SPoSE does have a size-like dimension, so human similarity includes some size
  knowledge and this is a conservative control.
- Where the size structure comes from: children's views, or DINOv3 itself. Both are in the RDM (Section 9).

## 6. The relationships hold across slices of the data and in (nearly) every child

![robustness](figures/realworld_size/fig6_robustness.png)

| slice | rho, no controls | rho, all controls | rho, within domain |
|---|---|---|---|
| all | .27 [.19, .36] | .14 [.08, .20] | .14 [−.01, .29] |
| real objects | .30 [.22, .39] | .14 [.08, .21] | .21 [.07, .35] |
| far half of views | .30 [.22, .39] | .17 [.10, .24] | .15 [.01, .32] |
| near half | .22 [.15, .30] | .10 [.04, .16] | .13 [−.01, .28] |
| small on screen | .29 [.21, .38] | .15 [.08, .22] | .14 [.00, .30] |
| large on screen | .25 [.18, .33] | .12 [.06, .18] | .11 [−.03, .27] |
| younger (≤ 17.3 mo) | .26 [.19, .35] | .15 [.09, .21] | .15 [.01, .31] |
| older (> 17.3 mo) | .27 [.19, .36] | .14 [.08, .21] | .16 [.01, .32] |

Near and far, and large and small on screen, are median splits within each category, so both halves contain the same
categories.
- The relationship was weaker in near views than in far views (difference 0.07 [0.02, 0.12]).
- It did not differ between large and small views (0.03 [−0.02, 0.08]).
- It did not differ between younger and older children (−0.01 [−0.03, 0.02]).

We also computed it for each child separately, using the 32 children with at least 30 categories. Every one of them was
positive (mean rho = 0.24, and 0.14 [0.13, 0.15] with all controls). Tested by permutation within each child (2,000
shuffles), all 32 were significant (p < .05) without and with controls, and 31 of 32 with the depiction control added
(`results/realworld_size/rdm_tests_children.csv`, rows in random order).

The size-group effects were also tested in each of these 32 children, for real inanimate objects
(`analysis/realworld_size_children_effects.py`; 95% CI by resampling each child's videos, 1,000 draws;
`results/realworld_size/children_effects.csv`):

| effect | right direction | CI excludes no effect | median over children |
|---|---|---|---|
| big objects fill more of the frame than small ones | 32 of 32 | 32 | 7.3× |
| within 0.5 m, big objects fill more of the frame than small ones | 32 of 32 | 32 | 10.2× |
| big objects farther away than small ones | 31 of 32 | 29 | 1.8× |
| small objects more often within 0.5 m | 29 of 32 | 28 | 9.6 points |

Small objects within 0.5 m filled 2.0–5.4% of the frame (median over children 3.5%). Vehicles were mostly depictions
for 29 of the 30 children with at least 20 vehicle boxes (median 92%).

## 7. Development: deeper scenes, same objects

![age](figures/realworld_size/fig7_age.png)

We expected older children, who move around more, to see objects from farther away. We did not find that. Within
children, the distance of real objects did not change with age in any size group (−3.7%, −2.5% and −3.1% per year; CIs
from about −10% to +3%). Visual size did not change either (−2.1%, +3.1% and +4.1% per year; CIs from about −9% to +13%).

Since this surprised us, we checked whether the analysis can detect age changes at all.

![age diagnostics](figures/realworld_size/fig8_age_diagnostics.png)

It can. In the same frames, the scenes children viewed became deeper with age (median depth of the whole frame:
+9.9% per year within children [3.9, 16.2]). But objects did not follow. Looking at each category on its own, objects of
the same category stayed at similar distances (median change −0.1% per year across 95 categories [−1.5, +1.5]; 45 of
95 categories got farther). What changed was the mix:
- Older children saw about 10% more objects per frame each year.
- A few frequent, distant categories lost share (curtains, ceiling lights, plants, chairs), and nearby ones gained
  (tables, cups, pillows, phones). This fits younger infants lying down or being carried and looking up at the room,
  and older children sitting at tables with objects in hand.

So as children grow, the rooms they see get deeper, but the objects they look at stay about as close.

## 8. Expanded category set: 395 categories

The 150 main-set categories were chosen for the manuscript's comparisons across datasets: each needed at least 30
exemplars in BabyView, VEDB, THINGS, LVIS and ImageNet. That rule drops categories children see all the time. *Book*, the
most frequent category in BabyView (449,173 boxes), is out because THINGS has only 13 book images and ImageNet has no
book class. This project uses BabyView only, so we reran every analysis on a larger set
(`export/export_realworld_size_expanded.py`; `RWS_SET=expanded`). It keeps the 150 and adds every other Qwen category
that matches a THINGS concept by name (so it has its own size rating), was seen by at least 20 children in at least
500 boxes, did not fail the crowd check of Qwen's names (precision ≤ .50; this drops, e.g., car, train, duck, bird,
elephant and shoe), and is not a body part or a person. That adds 245 categories, 395 in all, with 8,368,716 boxes in
1,009,713 frames. Size groups are thirds of the 395 (small 115–217, medium 217–264, big 265–399), so they are not the
same groups as before.

As a held-out test we also ran every analysis on the 245 new categories alone (`RWS_SET=new`; thirds of the 245:
small 115–204, medium 204–263, big 264–399). None of them was used to build the main results.

| | 150 categories | 395 categories | 245 new only |
|---|---|---|---|
| distance, big / small (children) | 1.69× [1.53, 1.86] | 2.16× [1.97, 2.34] | 2.64× [2.39, 2.88] |
| distance, big / medium | 1.03× [0.94, 1.12] | 1.52× [1.40, 1.65] | 2.36× [2.13, 2.65] |
| share of the frame, big / small | 8.2× [7.1, 9.4] | 8.4× [7.4, 9.5] | 9.7× [6.1, 14.9] |
| views within 0.5 m, small − big | 9 points [6.5, 11.7] | 14 points [12.5, 16.5] | 20 points [17.3, 23.6] |
| share of the frame within 0.5 m: small, big | 3.5%, 36% | 2.3%, 31% | 1.2%, 24% |
| Spearman, size vs distance (categories, real) | .44 [.29, .58] | .54 [.45, .61] | .58 [.48, .66] |
| Spearman, size vs visual size (real) | .71 [.61, .78] | .72 [.65, .77] | .70 [.62, .78] |
| RDM ~ size difference, no controls | .27 [.19, .36] | .36 [.31, .41] | .40 [.34, .47] |
| RDM, all controls | .14 [.08, .20] | .19 [.14, .23] | .21 [.16, .26] |
| RDM, pairs within a domain (all formats) | .14 [−.01, .29] | .12 [.02, .22] | .13 [−.02, .27] |
| RDM, pairs within a domain (real) | .21 [.07, .35] | .20 [.12, .28] | .22 [.11, .33] |
| children with ≥ 30 categories, all positive | 32, mean .24 (controls .14) | 34, mean .31 (controls .18) | 32, mean .38 (controls .24) |
| wild and farm animals, share depicted | 17 categories, 64–99.6% | 32 categories, 64–99.9% | 15 categories, 85–99.9% |

Every result holds, both with the 395 and on the 245 held-out categories, and most get stronger:
- **Distance now rises with size beyond the small third.** With 150 categories medium and big objects were at the same
  distance; with 395, big objects are 1.5 times as far as medium ones. Many of the new big categories are fixtures seen
  across the room (window, door, railing, fence). So the "step between small objects and everything else" of Section 2
  is a property of the 150, not a general one.
- **Small objects come close but stay small** even more clearly: within 0.5 m they fill 2.3% of the frame, against 31%
  for big objects (1.2% against 24% in the held-out categories).
- **Depictions: at home, big things children do not interact with directly are seen as depictions.** The 15 new animals
  (zebra, giraffe, fox, panda, whale, ...) are 85–99.9% depictions, like the old ones, and so are vehicles children only
  look at (bus, truck, tractor, ambulance, helicopter: 89–99.6%). Vehicles children ride or are pushed in are mostly
  real (stroller 28% depicted, bicycle 29%, scooter 57%), so vehicles as a whole are now 65% depicted rather than 88%.
  This describes children's views at home, where BabyView was recorded; outdoors, real cars and buses would be common.
- **The embedding result** is larger and replicates on the held-out categories (.21 [.16, .26] with all controls; every
  one of 32 children positive). The within-domain test excludes zero for real objects in every set.
- **Book** is a medium object (rating 229). It is 0.83 m away at the median, within 0.5 m in 29% of views, and then fills
  13% of the frame. Leaving it out barely changes the medium group (1.19 vs 1.27 m).

**Age: do small objects get closer?** With 395 categories, real small objects were 8.5% closer per year
[−14.1, −2.6] (medium and big did not change; with 150 categories −3.7% [−9.7, +2.8]; with the 245 new ones −19.6%).
This is mostly a change in *which* small things children see, not the same objects coming closer
(`analysis/realworld_size_small_age.py`; `results/realworld_size_expanded/small_age*.csv`):

| real small objects, change in distance per year | |
|---|---|
| all | −8.5% [−14.1, −2.6] |
| without *plant* | −4.3% [−9.4, +1.2] |
| without the 10 small categories usually more than 1.5 m away | −1.9% [−7.2, +3.7] |
| same category (child × month × category) | −2.3% [−4.1, −0.6] |
| same category and same activity | −0.9% [−2.3, +0.4] |
| views with a hand on the object / without | −6.9% [−11.0, −2.6] / −7.4% [−12.9, −1.5] |

- **Distant small things drop out.** *Plant* is rated small (216) but is seen 2.6 m away at the median, and its share
  of small-object views falls from 9.7% to 7.6% between the younger and older half of each child's recordings. Light
  switches, decorations, thermostats and light bulbs, all small and far, fall too (most of them are among the new
  categories, which is why the new-only estimate is largest). This is the same shift as in Section 7: younger infants
  look up at the room. Without these 10 categories the change is −1.9%, not reliable.
- **Holding does not explain it.** Objects with a hand on them (a Qwen hand box overlapping the object; 6% of views) are
  half as far away (0.37 vs 0.76 m), but that share barely grows with age (5.4% to 6.3%), and the age change is the same
  with and without a hand on the object.
- **What remains is small and mixed.** Within a category, small objects got 2.3% closer per year. Tools (crayon, pen,
  chopsticks, sponge, soap) got closer, clothing and containers did not; of 90 small categories, 12 got reliably closer
  and 9 reliably farther. Holding the activity fixed as well, nothing is left.

Limits of the larger set:
- **The 245 new categories were never checked by raters.** If they are like the 181 we rated, about one in six would
  fail. The 25 that failed are out.
- **Outdoor categories are back** (tree, bush, fence, grass, street light; the main set dropped them only because a domain
  of two could not be analyzed). Some ratings fit the view poorly: *grass* is rated small (143, a blade) but fills 29% of
  the frame.
- **110 of the 395 categories have no THINGS-27 domain** ("other"). They count as different domains in the domain
  control, and the within-domain test leaves them out.

Results: `results/realworld_size_expanded/` and `results/realworld_size_new/`; figures: `figures/realworld_size_expanded/` and
`figures/realworld_size_new/`.

## 9. What we can and cannot say

- **Distances** depend on the camera's specified focal length. Comparisons between size groups do not.
- **DINOv3 describes the images, not children's representations.** We say "embeddings of children's views".
- **Children's views or the model?** Every RDM result is DINOv3, an adult-web-trained model, applied to children's
  crops. Size structure could come from what children see, from DINOv3 itself, or both. Separating them needs a
  baseline: the same RDM from DINOv3 on canonical photos of the same categories (THINGS images match 139 of the 150),
  then whether children's-view RDMs carry more, less or different size structure. Not yet done.
- **Crops are resized** to a fixed input, so screen size is not given to the model directly; the visual-size control
  handles what leaks through (resolution, blur, context in the box).
- **Human similarity is one task.** THINGS odd-one-out reflects which objects people group together, which rarely
  turns on size. It is not a measure of people's size knowledge.
- **The size ratings come from adults** and describe the concept, not the particular objects children saw.
- **Detections are Qwen's,** and so is the real-vs-depiction label.
- **Mobility:** we did not measure it, so the age results cannot speak to it directly.

## Files

| What | Where |
|---|---|
| Analyses | `analysis/realworld_size.py` (`analyze`, `claims`), `analysis/realworld_size_age.py` |
| Figures | `analysis/realworld_size_figures.py` → `figures/realworld_size/` |
| Numbers in the abstract | `results/realworld_size/claims.csv` (distance, visual size, with CIs), `rdm_animacy.csv`, `rdm_animacy_nodep.csv` (inanimate RDM), `rdm_animacy_children.csv`, `children_effects.csv` (each child), `depicted_vehicles_animals.csv` |
| Size groups, category stats, depictions | `size_groups.csv`, `size_correlations.csv`, `category_stats_{real,all}.csv`, `depicted_vehicles_animals.csv`, `domains.csv` |
| RDM results | `rdm_size.csv`, `rdm_size_controls.csv`, `rdm_slice_agreement.csv` |
| Age | `development.csv`, `age_diagnostics.csv`, `age_by_category.csv`, `age_category_share.csv` |
| Size ratings per category | `data/realworld_size_ratings.csv` |
| Expanded set (395 categories) | `data/included_categories_expanded.txt`, `data/realworld_size_ratings_expanded.csv`, `results/realworld_size_expanded/`, `figures/realworld_size_expanded/` |
| Held-out 245 categories | `RWS_SET=new`: `results/realworld_size_new/`, `figures/realworld_size_new/` |
| Small objects and age | `analysis/realworld_size_small_age.py` (data from `export/export_small_hands.py`) → `results/realworld_size_expanded/small_age*.csv` |
| RDM tests: permutations, depiction, each child | `analysis/realworld_size_rdm_tests.py` → `rdm_tests.csv`, `rdm_tests_children.csv`, fig9 |
| Inanimate vs animals | `analysis/realworld_size_rdm_animacy.py` → `rdm_animacy.csv` |
| Inanimate RDM in each child; set level without depiction | `analysis/realworld_size_rdm_animacy_children.py` → `rdm_animacy_children.csv`, `rdm_animacy_nodep.csv` |
| Size-group effects in each child | `analysis/realworld_size_children_effects.py` → `children_effects.csv` |
| Human similarity (THINGS odd-one-out) | `analysis/realworld_size_human_sim.py` → `rdm_human.csv`; fig10 by `analysis/realworld_size_fig10.py` |
| The three matrices, worked example (Section 5.1) | `analysis/realworld_size_fig11.py` → fig11 |
| Data (lab only) | `data/private/boxes_depth.parquet`, `data/private/dino_sums.npz`, built by `export/export_realworld_size.py` |
