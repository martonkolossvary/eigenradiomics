# Feature–Outcome Models & Volcano Plots

`compute_feature_associations` models **each feature against an outcome** — with
optional clinical adjustment and repeated-measures handling — and returns a tidy
table of effects, confidence intervals, p-values, and FDR. `plot_volcano`
visualizes it, and the result feeds the [clustered heatmap](clustered_heatmap.md)
and an Excel report.

!!! note "Optional dependencies"
    Survival (Cox) needs `lifelines`; binary and mixed models need `statsmodels`.
    Install them with the extras: `pip install "eigenradiomics[survival,modeling]"`.
    Continuous OLS+HC3 needs neither.

## Fit the models

The outcome type is inferred (a `[time, event]` frame → survival, ≤2 unique values
→ binary, else continuous) or set explicitly. Model **tiers** are fitted in
parallel — typically a univariable tier and one or more clinically-adjusted tiers:

```python
from eigenradiomics import compute_feature_associations

result = compute_feature_associations(
    X,                                  # samples × features (or a RadiomicsDataset)
    outcome,                            # Series / [time,event] frame / column name
    model_tiers={"Univariable": [], "Adjusted": ["age", "sex"]},
    covariate_data=clinical,            # where the covariate columns live
    catalog=catalog,                    # adds family / family_group annotation
)
result.table        # one row per (tier, feature): effect, CI, p, p_fdr, n, status
result.top_hits(mode="fdr")            # FDR-significant rows, per tier
result.top_hits(mode="ranked", per_panel=3, by="family",  # the 3 lowest-p rows of each family,
                one_per="feature_name")                    # one per base feature
```

Effects are the **HR** (survival), **OR** (binary), or **β** (continuous), each
with its confidence interval; survival rows also carry the **c-index**. The fit
`status` records non-fits (`no_events`, `constant_feature`, `fit_failed`, …).

## Mixed / repeated-measures models

Pass `groups` (a cluster identifier — e.g. patient ID for per-lesion data) and the
engine switches to a mixed/clustered variant: an exact **REML random-intercept**
linear model (continuous; it gives the same answer as statsmodels MixedLM when
MixedLM reaches the REML maximum), a
random-intercept **GLMM** or cluster-robust **GEE** (binary, via `mixed_method=`),
and **cluster-robust Cox** (survival).

```python
mixed_result = compute_feature_associations(
    X, outcome, groups="PatientID", covariate_data=clinical,
)
```

This call has no `model_tiers`, so it fits only the `"Univariable"` tier. The
examples below use `result` from the first block, which also has the
`"Adjusted"` tier.

With a `RadiomicsDataset`, the outcome (`StudyDesign` time/event/target), `groups`
(design group), and catalog are taken from the dataset automatically:
`compute_feature_associations(dataset)`.

## Effects of an exposure on each feature (trials)

In a trial, the question is reversed: does a treatment change each feature? Then
each feature is the outcome and the treatment is the predictor.
`compute_exposure_effects` fits one model per feature. The default `"ancova"` model
is follow-up value ~ exposure + baseline value of the same feature + covariates;
`"change"` uses the follow-up minus the baseline value as the outcome:

```python
from eigenradiomics import compute_exposure_effects, plot_forest

result = compute_exposure_effects(
    followup[features],           # one row per patient: the follow-up values
    clinical["treated"],          # the exposure (1 or 0), aligned by index
    baseline=baseline[features],  # the baseline values of the same features
    model_tiers={"Adjusted": ["age", "female", "marker_baseline"]},
    covariate_data=clinical,
    catalog=catalog,
)
result.grouped_summary("family")   # significant features per family
plot_forest(result, top=20, label_by="feature_name")
```

The effect is the difference in the feature between the exposure groups at the
same baseline value. With `groups` (for example the patient of each lesion), the
model has a random intercept for the group. The result is a
`FeatureAssociationResult`, so `plot_volcano`, `to_excel` and the heatmap tracks
work as below. `grouped_summary(by)` counts the features with an FDR below 0.05 per
group, for example per `"family"` or per `"feature_name"` (one feature across its
bin settings). `plot_forest` draws the effect and 95% CI of the top features, with
filled markers for FDR-significant rows.

`keep_residuals=True` keeps the residuals of each OLS fit (the follow-up value
minus its fitted value, on the same complete cases), and `residuals(tier)` gives
them as patients x features, NaN where a fit left a patient out. Their
correlations are the correlations of the test statistics of the features, for
example for the effective number of independent tests:

```python
result = compute_exposure_effects(followup[features], clinical["treated"],
                                  baseline=baseline[features], adjust_for=["age"],
                                  covariate_data=clinical, keep_residuals=True)
residuals = result.residuals("Adjusted")   # patients x features
correlation = residuals.corr()             # pairwise complete patients
```

`compute_feature_associations(..., keep_residuals=True)` does the same for a
continuous outcome.

`module_summary(cluster_labels, kme)` gives the same view per module of a
network: the features, the number with an FDR below `alpha`, the share of
aligned effects (`coef * sign(kME)`) with the main sign, the median aligned
effect, and the hub feature (the highest absolute kME):

```python
kme = compute_module_membership(X, reducer=reducer)
summary = result.module_summary(artifacts.cluster_labels, kme, tier="Adjusted")
```

To report several adjustment levels, give each its own tier and show them together.
The forest plot then draws one marker per tier in each row, each tier with its own
shape:

```python
models = {
    "Model 1: baseline value": [],
    "Model 2: + clinical factors": ["age", "female", "marker_baseline"],
    "Model 3: + lesion volume": ["age", "female", "marker_baseline", "log_lesion_volume"],
}
result = compute_exposure_effects(followup[features], clinical["treated"], baseline=baseline[features],
                                  model_tiers=models, covariate_data=clinical, catalog=catalog)
plot_forest(
    result,
    tier="Model 3: + lesion volume",  # chooses and orders the rows
    tiers=list(models),               # drawn in each row
    one_per="feature_name",           # the best bin setting of each base feature
    group_by="family_group",          # a bold section per large IBSI group
    label_by=lambda row: f"{row['feature_name']} ({row['family']})",
)
```

Each tier has its own Benjamini-Hochberg correction. Use the same patients in all
tiers (complete cases for the largest model), so that the tiers differ only in
their adjustment.

### Effect modifiers: subgroup effects

`modifier` adds an effect modifier, a 0/1 Series such as `female`. The model of
each feature is then outcome ~ exposure + modifier + exposure × modifier + the
baseline term + the covariates of the tier. Each tier and feature gets three
rows in the column `term`: the effect at each level of the modifier, and their
difference `"interaction"` (level 1 minus level 0). All three come from one OLS
fit, with the HC3 covariance and t-based intervals; `n_0` and `n_1` give the
units of each level, and the FDR is within each tier and term:

```python
from eigenradiomics import compare_subgroup_effects, plot_volcano, plot_volcano_grid

result = compute_exposure_effects(followup[features], clinical["treated"], baseline=baseline[features],
                                  model_tiers=models, covariate_data=clinical,
                                  modifier=clinical["female"], modifier_labels={0: "Men", 1: "Women"})
women = result.for_term("Women")              # one term: a result of its own
plot_volcano(result.for_term("interaction"))  # the difference between the levels
levels = result.terms_as_tiers("Model 3: + lesion volume", ["Men", "Women"])
plot_volcano_grid({"Treated vs control": levels}, ["Men", "Women"])  # a row per level
```

- A tier may not hold the modifier as a covariate, because the model has its
  main term. A unit without a modifier leaves the fits. `leave_out_influential`
  leaves out the units with the largest influence on each term.
- `joint_exposure_test(..., modifier=..., term="interaction")` tests one term
  over all outcomes, with the cross-outcome sandwich of that term.
- `plot_forest(results, panels="results", terms=["Men", "Women"],
  interaction_term="interaction")` draws one mark per level in each row, with a
  shape for each level, and a column "p for interaction" right of each panel,
  in bold when its FDR is below `fdr_alpha`.
- `compare_subgroup_effects(first, second)` tests the difference between two
  independent results, for example of two subgroups in their own models
  (Altman and Bland, BMJ 2003): the difference, its SE, a normal 95% CI, z, p
  and the FDR. `plot_volcano` takes the result.
- `plot_effect_agreement({"Men": result.for_term("Men"), "Women":
  result.for_term("Women")}, [tier], filled="either")` fills a point that
  passes the FDR in one level at least (`"x"` or `"y"`: the result of that
  axis), for when the smaller subgroup has no feature at that FDR. The legend
  names the rule, for example "FDR < 0.05 in Men or Women".

## Describe the cohort: Table 1 and flow diagram

`baseline_table` gives one row per baseline variable: the median (interquartile
range) or the number (percent) in each group, and a p-value (Mann-Whitney U,
Fisher exact or chi-square test). `plot_flow_diagram` draws a CONSORT-style
diagram; a step is a box text, or a pair of the box text and the text of the side
box for the patients left out. The layout is in millimetres: the diagram takes at
most the page width (180 mm for `page="full"`) and 170 mm of height, the text is
7 pt (the title 9 pt), the trunk boxes take the page width, and a box text wraps
into lines of about equal length (no word alone on the last line):

```python
from eigenradiomics import baseline_table, plot_flow_diagram

table_1 = baseline_table(
    patients, "treated",
    {"age": "Age, years", "female": "Female sex", "center": "Center"},
    group_labels={1: "Treated", 0: "Untreated"},
    categorical=["center"],
)
plot_flow_diagram(
    [("300 patients", "2 left out: duplicate images"), "298 patients"],
    {"Treated": [("150 patients", "1 left out: missing covariate"), "149 analysed"],
     "Untreated": [("148 patients", "2 left out: missing covariate"), "146 analysed"]},
    path="flow_diagram.png",
)
```

## Mediation and the shape of a continuous exposure

`compute_mediation_effects` splits the effect of an exposure on each feature into
a part through a mediator (indirect) and the rest (direct), with the
product-of-coefficients method and bootstrap confidence intervals. With
`baseline`, the models have the ANCOVA form. The result has the tiers
`"Total effect"`, `"Direct effect"` and `"Indirect effect"`, so `plot_forest`
can show all three in each row:

```python
from eigenradiomics import compute_mediation_effects, plot_forest

paths = compute_mediation_effects(
    followup[features], clinical["treated"], clinical["marker_fall"],
    baseline=baseline[features], adjust_for=["age", "female", "marker_baseline"],
    covariate_data=clinical, n_boot=1000, catalog=catalog,
)
plot_forest(paths, tier="Total effect", tiers=paths.tiers, top=20)
```

The split assumes no unmeasured confounding of the exposure, the mediator and the
feature, and no exposure-mediator interaction.

`plot_mediation_geometry` shows why a result looks as it does, one square panel
per outcome (for example per module score). Both axes are adjusted for the
baseline value and the covariates with the models of `compute_mediation_effects`,
so the picture adds up: the group centres stand *a* apart on the mediator and the
total effect apart on the outcome, and the points of each group follow a line of
slope *b*. A bar in a slim strip next to the y-axis splits the gap between the
centres (from 0 to the total effect) into the indirect effect, the part through
the mediator (hatched), and the direct part (solid black), the mirror of the slim bars under the x-axis
that show how much the mediator of the two groups overlaps. A dashed line through
both centres, over the span of the data, shows where the group lines would lie
with full mediation. One line under each title gives the total, the indirect
effect with its share, and the direct effect, with the true minus sign; a wrapped
line never ends with the separator, and the CIs stay in the result table. `significant` flags the panels that fail the FDR, for example the
best feature of a module without a significant lead feature: they get open
centre diamonds, "not significant" before their numbers and no share (the share of
a total near 0 is noise). A pale strip colour,
such as the grey of the features in no module, gets a thin edge.
`effect_bar="inside"` keeps the bar at the right edge of the panel:

```python
from eigenradiomics import module_color_map, plot_mediation_geometry

plot_mediation_geometry(
    scores_followup, clinical["treated"], clinical["marker_fall"],
    baseline=scores_baseline, adjust_for=["age", "female"], covariate_data=clinical,
    result=paths,                                   # the numbers come from the result
    panel_colors=module_color_map(labels),          # a strip in each module colour
    group_labels=("Control", "Treated"), mediator_label="Marker fall (units)",
)
```

`plot_miami` puts the p-values of every feature along the modules: one track gives
a Manhattan plot, two a Miami plot (the second mirrored downward), more tracks
stack. The features stand in module order with a tint of the module colour, and
inside each module by `order` (for example |kME|, largest first); points have the
module colour at FDR < 0.05 and are open grey otherwise. `marker_by` sets the
shape by a category, for example `"family_group"` (a column of the track tables):
the IBSI family groups keep one shape in every feature figure, a circle for
Intensity, a triangle for Morphology and a square for Texture. The module names
stand in near black, each after a small swatch of its colour, so that the text
keeps its contrast. A strong line (0.8 pt, near black, with a thin white halo)
marks each border between two modules in every track, as the module edges of the
heatmap; `show_module_edges=False` leaves only the tints:

```python
from eigenradiomics import plot_miami

total = paths.table.query("model == 'Total effect'").set_index("feature")
path_b = ...  # a table indexed by feature with p_value and p_fdr
plot_miami({"Total effect": total, "Path b": path_b}, labels, order=kme_own.abs())
```

`plot_mediation_map` shows, feature by feature, how much of the total effect runs
through the mediator: x is |total| and y the indirect effect turned the same way,
so the slope from the origin to a point is its share. The dashed line y = x is
full mediation, the solid line y = 0 none, and the dotted line has the pooled
share as its slope. Points have the module colour when the indirect effect has
FDR < 0.05 and are open grey otherwise, and each module name stands next to the
largest cloud of its coloured points. One square panel per result, for example
per mediator:

```python
from eigenradiomics import plot_mediation_map

plot_mediation_map({"Mediator A": paths_a, "Mediator B": paths_b}, labels)
```

All mediation figures draw the exposure groups in neutral greys (mid-grey open
circles for the unexposed, 4.5:1 on white, and dark filled circles for the
exposed), so they clash with no family, module or diverging colour.

`compute_exposure_linearity` adds a restricted cubic spline of a continuous
exposure (3 knots by default) to the ANCOVA and tests the spline terms;
`plot_exposure_curves` draws the spline (solid, with a grey 95% CI band) next to
the straight line (dashed), one panel per feature:

```python
from eigenradiomics import compute_exposure_linearity, plot_exposure_curves

shape = compute_exposure_linearity(followup[top], clinical["marker_fall"],
                                   baseline=baseline[top], adjust_for=["age"],
                                   covariate_data=clinical, reference=0.0)
plot_exposure_curves(shape, x_label="Marker fall (units)")
```

Three knots find a bend (for example a plateau); four or five knots also find an
S shape.

## A few outcomes, such as module scores

A module reducer turns hundreds of features into a few module scores, and the
scores go into the same analyses as the features. `module_scores` scores every
visit in one call, in SD units of a reference visit (the baseline by default),
with the names M1, M2, ... of `rename_modules`, and orients each score so that a
higher score means a higher value of its hub feature. Its module table gives the
number of features, the variance the score explains at baseline, the hub feature
(the largest |kME|), the sign rule and, with a catalog, the family mix:

```python
import pandas as pd
from eigenradiomics import (compute_exposure_effects, joint_exposure_test, module_scores,
                            plot_forest, plot_mediation_forest)

scores, modules = module_scores(reducer, {"baseline": X0, "followup": X1}, catalog=catalog)
result = compute_exposure_effects(scores["followup"], clinical["treated"],
                                  baseline=scores["baseline"], model_tiers=models,
                                  covariate_data=clinical)
joint_exposure_test(scores["followup"], clinical["treated"], baseline=scores["baseline"],
                    model_tiers=models, covariate_data=clinical, tier="Model 3")
groups = pd.Series(list(modules["module"]), index=modules["module"])
subtitles = {row.module: f"hub {row.hub_feature} · {row.n_features} features"
             for row in modules.itertuples()}
plot_forest(result, panels="tiers", groups=groups, subtitles=subtitles)
plot_forest({"Treated vs control": result, "Per 1 unit": result_dose}, tier="Model 3",
            groups=groups, x_label={"Treated vs control": "Difference (SD)",
                                    "Per 1 unit": "SD per 1 unit"})
plot_mediation_forest({"Mediator A": paths_a, "Mediator B": paths_b}, groups=groups,
                      show_share=True)
```

- `joint_exposure_test` tests that the exposure changes none of the outcomes, in
  one robust Wald test of one tier: each outcome keeps its own design (its own
  baseline value), and the covariance across the outcomes is a sandwich of the
  HC3 contributions of each patient, as in seemingly unrelated regressions. It
  gives the chi-square statistic, its df, p and n, and an F version for small
  samples; for one outcome it equals the HC3 t test.
- `plot_forest` draws one panel per tier of one result (`panels="tiers"`) or one
  panel per result for one tier (a mapping of results). Each panel has its own x
  scale and x label, which wraps to the panel; the rows are all outcomes in the
  given order, each name after
  a swatch of its group colour, with an optional subtitle. A filled marker in the
  group colour means FDR < 0.05, an open grey marker FDR ≥ 0.05. The layout is in
  millimetres on the page. One result without `panels` keeps the feature forest.
- `plot_mediation_forest` replaces the Miami plot for a few outcomes: the total,
  direct and indirect effect of each outcome with their 95% CIs, one panel per
  mediator, filled by FDR (`p_fdr_hc3`). `show_share=True` writes the share with
  its bootstrap CI, only where the total effect has FDR < 0.05; the mediation
  table now holds that CI (`proportion_mediated_ci_low`, `proportion_mediated_ci_high`).
- With 15 or fewer points, `plot_volcano`, `plot_effect_agreement` and
  `plot_mediation_map` name each point, at places that never meet. A name stands
  next to its point only where its point is the nearest point to it; else it
  stands farther out, with a thin leader line to its point. `label_points=True`
  or `False` forces it.
  `color_by` (and `groups` in the map) takes a mapping of outcome to group, in
  the module colours, and outcomes without a family get one marker shape. With
  few points, `plot_effect_agreement` also draws each 95% CI on both axes; when
  each point has a group of its own (one module per score), its legend lists no
  group, because the names are the key.

`module_weights` exports the scores as a table: the centre, the scale and the
eigengene loading of each feature of each module, and the mean, SD and sign of
the reference visit. `apply_module_weights` scores new rows with the table, with
the scores of `module_scores` for the same rows, so that new samples need
neither the reducer nor a refit:

```python
from eigenradiomics import apply_module_weights, module_weights

module_weights(reducer, modules).to_csv("module_weights.csv", index=False)
new_scores = apply_module_weights(X_new_clean, pd.read_csv("module_weights.csv"))
```

### Example images of the score extremes

A score is easier to read with examples: `select_examples` chooses, for each
score, the samples nearest the 5th and the 95th percentile (or the most extreme,
`mode="extremes"`), and on request the samples nearest the median. With
`covariates`, it chooses on the residual of each score after a straight-line fit
on them, so that the examples differ in the score and not in, for example, the
size of the region; the scores in `plain` keep their plain value. Only the
`eligible` samples serve as examples. `plot_example_gallery` then shows one row
per score and one tile per sample, from low to high:

```python
import numpy as np
from eigenradiomics import plot_example_gallery, select_examples

examples = select_examples(scores["baseline"], n=3, n_typical=1,
                           covariates=np.log(region_volume), plain=["M3"],
                           eligible=one_main_region)
images = {sample: path_of[sample] for sample in examples["sample"]}  # NIfTI paths
plot_example_gallery(examples, images, colors="classes", groups=groups,
                     subtitles=subtitles, path="examples.png")
```

- An image is a NIfTI path (read with nibabel) or an `(array, spacing)` pair; a
  list gives several images of one sample, for example one file per region. The
  region is the voxels above `padding` (-2048 by default) or the voxels of a mask
  (`masks`), split into connected regions; a tile shows the largest region, or
  the `regions` largest side by side.
- The view is the slice through the centre of the region across its shortest
  extent, its broad face (`view="slice"`), or the mean or maximum projection
  along that axis. The pixels keep their size in mm. All tiles share one mm scale
  with one scale bar, so that the sizes compare; `scale="fit"` fits each tile to
  its region, with its own scale bar in a band under the region (none in a tile
  too small for the bar and its label, then a warning). The number under a tile
  is the value that chose the sample: the residual with `covariates`, else the
  score.
- `colors="grey"` shows the values in one grey window (`window`, by default the
  1st to 99th percentile of the shown pixels) with a colour bar;
  `colors="classes"` shows value classes with a legend, by default the classes of
  coronary plaque (below 30, 30 to 130, 131 to 350 and above 350 HU), in four
  colours from dark to light that stay apart for colour-blind readers and in grey
  print. `histogram=True` adds the value histogram under each tile.

### Texture boxes at the score extremes

Synthetic texture boxes show what can move a score, with no patient data.
`make_texture_box` makes one box: patches of value classes (by default four CT
classes, one in each class of the gallery) from a smoothed white-noise field,
whose ranks give each voxel a class in the given shares, with noise within each
class and a border of padding voxels. `sample_texture_parameters` draws the
parameters of many boxes: Dirichlet shares of the classes, or fixed shares with
only the patch size and the noise free, or a series of box sizes.
`search_texture_extremes` makes the boxes, scores them with your function, and
flags the boxes whose scores all lie within ±`keep_within`. The example uses a
toy score; a real score extracts the features of each box and applies
`apply_prep_parameters` and `apply_module_weights`:

```python
from eigenradiomics import (describe_regions, plot_example_gallery, sample_texture_parameters,
                            search_texture_extremes, select_examples, make_texture_boxes)

def toy_score(boxes):
    """Two toy scores: the mean and the SD of the values, in units of 100."""
    return describe_regions(boxes, classes=())[["Mean", "SD"]] / 100

parameters = sample_texture_parameters(300, seed=1)
found = search_texture_extremes(parameters, toy_score)
examples = select_examples(found[["Mean", "SD"]], mode="extremes", n=1,
                           eligible=found["within"])
images = make_texture_boxes(parameters.loc[examples["sample"].unique()])
plot_example_gallery(examples, images, view="slice", colors="grey")
```

- A score function takes a mapping of box to `(array, spacing)` and returns one
  row per box. With `n_jobs`, each call gets a part of the boxes, so a score must
  use fixed constants, as `apply_module_weights` does.
- Give `make_texture_boxes` the same options (`spacing`, `classes`, `value_range`,
  `padding`, `border`) as `search_texture_extremes`, so that the drawn boxes are
  the scored ones.

## Volcano plots (1 → 3×3)

`plot_volcano` draws one panel per model tier; the grid is chosen from the panel
count (1→1×1, 2→1×2, 3→1×3, 4→2×2, 5–9→3×3) or set with `layout=(rows, cols)`.
FDR-significant points are filled and coloured by a catalog column; the other
points are open grey markers, so significance does not depend on colour. The IBSI
groups (`family_group`) get fixed colours that differ in lightness; other
categories use the package's eight-colour `EIGEN_VIBRANT` palette (`tab20` for more
than eight), or a `palette` you give. Two lines carry direct labels: the FDR cut
(dashed) and the nominal p = 0.05 (dotted). An outlier-aware x-axis keeps one
extreme effect from flattening a panel.

With `marker_by="family"`, each IBSI family gets its own marker shape, and the
legend lists the families under a heading for their large group (Intensity,
Texture, Morphology). The fill shows the large group in the family-group colours
of every figure: Intensity orchid, Shape or Morphology chartreuse, Texture mint. `IBSI_FAMILY_GROUPS` holds this structure with a plain name
for each family; `category_labels` replaces the names.

```python
from eigenradiomics import plot_volcano

fig = plot_volcano(result, color_by="family_group", marker_by="family",
                   x_label="Difference at follow-up (SD)")
```

![Volcano plot](../assets/figures/volcano.png)

`square=True` gives square plot areas. The legend then stands right of the panels
when it fits in the room that they leave free, and else below them.

## Feed the heatmap & export

The per-feature statistics that drive the volcano also annotate the
[cornerstone heatmap](clustered_heatmap.md) and export to Excel:

```python
from eigenradiomics import association_rows, compute_module_membership, plot_clustered_heatmap

# -log10 p with the FDR cut (reference="auto", the default), and the aligned effect:
# coef * sign(kME), the effect in the direction of the feature's module
kme = compute_module_membership(X[names], reducer=reducer)
tracks = [
    result.bar("Adjusted", title=r"$-\log_{10}$ p"),
    result.bar("Adjusted", value="coef", align=kme, title="Aligned\neffect (SD)"),
]
plot_clustered_heatmap(X[names].corr(method="spearman").abs(), linkage=artifacts.linkage,
                       cluster_labels=artifacts.cluster_labels, bottom=tracks)

# a signed Manhattan track, sign(coef) * -log10(p), with the FDR cut on both sides
signed = result.bar("Adjusted", value="signed_neg_log10_p", symmetric=True)

# pale bars where the FDR is 0.05 or more, and thin colour rows, one for each result
faded = result.bar("Adjusted", title=r"$-\log_{10}$ p", fade=True)
rows = association_rows({"Model A": result, "Model B": other_result}, "Adjusted", cap=10)

# a feature × tier effect matrix for the right correlation panel
panel = result.matrix(value="log2_effect")

# a styled workbook (all results + a top-hits sheet)
result.to_excel("feature_models.xlsx")

# one clean workbook: one tier, the chosen columns with a flag, sorted by p, and Table 1
result.to_excel(
    "adjusted.xlsx",
    tiers="Adjusted",
    flags=True,          # "FDR < 0.05"; with leave_out_influential also "robust to one patient"
    sort_by="p_value",
    columns=["feature", "family", "effect", "ci_low", "ci_high", "p_value", "p_fdr", "FDR < 0.05"],
    top_hits_mode=None,  # no top-hits sheet
    extra_sheets={"Table 1": table_1},
)
```

The unsigned `-log10 p` next to the aligned effect is the recommended pair: the
aligned effect shows the direction, and a signed `-log10 p` mixes the directions
inside a module.

The options of `to_excel` act in this order: keep the `tiers`, add the `flags`,
find the top hits, sort by `sort_by`, then keep the `columns`. So `columns` can
name and place the flags, and `sort_by` can use a column that the sheet does not
show. A flag that needs a missing value, for example of a failed fit, gets an
empty cell. The extra sheets come after the result sheets and get the same
styling.

See the [API reference](../api/feature_models.md) for the full signatures.
