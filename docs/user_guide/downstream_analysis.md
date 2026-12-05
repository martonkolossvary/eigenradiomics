# Downstream Statistical Analysis

The reducer turns a wide feature matrix into a handful of **module eigengenes**.
This page shows how to take those eigengenes (and the reduction artifacts) into
statistical analysis: module–trait associations, over-representation analysis,
QC-driven feature selection, and leakage-safe modelling.

```mermaid
flowchart LR
    P[Pipeline<br/>prep · select · reduce] --> Y[Module eigengenes<br/>n_samples × n_modules]
    Y --> MT[compute_module_trait_associations<br/>r · p · FDR]
    Y --> M[Your model<br/>GroupKFold via dataset.groups]
    P --> ORA[get_catalog_enrichment<br/>Fisher ORA · FDR per family]
    QC[(ICC / batch QC)] -.-> S[FeatureScoreSelector] -.-> P
```

---

## Get Labeled Eigengenes

`WGCNAReducer.transform` returns a NumPy array. To carry the **sample index** and
**eigengene names** (`wgcna_blue`, `wgcna_brown`, …, one per module) into downstream stats, opt into
scikit-learn's pandas output:

```python
from eigenradiomics import WGCNAReducer

reducer = WGCNAReducer(soft_power="auto", min_module_size=20, store_tom=True)
reducer.set_output(transform="pandas")          # eigengenes come back as a DataFrame
eigengenes = reducer.fit_transform(X)            # index = samples, columns = wgcna_<module>
```

`set_output(transform="pandas")` works on the whole `Pipeline` too, so the final
step's output keeps its labels.

---

## Module–Trait Relationships

`compute_module_trait_associations` correlates each module eigengene with each
clinical trait and reports the coefficient, its p-value, and a
Benjamini-Hochberg FDR across the table — the standard WGCNA *module–trait
relationship*. Mixed-type traits are encoded automatically.

```python
from eigenradiomics import compute_module_trait_associations

mtr = compute_module_trait_associations(
    eigengenes,                      # samples × modules
    dataset,                         # a RadiomicsDataset (or a traits DataFrame)
    ["Age", "Stage", "Sex", "Event"],
    method="spearman",
)
mtr["r"]       # modules × traits correlation matrix
mtr["p"]       # matching p-values
mtr["p_fdr"]   # Benjamini-Hochberg FDR
```

`mtr["r"]` (with `mtr["p_fdr"]` for significance) is a compact summary linking the
reduced space to outcomes.

`effective_number_of_features(corr, method="li_ji")` gives the effective number
of independent features of a correlation matrix (Li and Ji 2005, or
`method="galwey"` for Galwey 2009), for example for a Bonferroni-type threshold
over correlated features (`0.05 / M_eff`):

```python
from eigenradiomics import effective_number_of_features

m_eff = effective_number_of_features(X.corr(method="spearman"))
```

`plot_module_trait_heatmap` draws it as the classic WGCNA figure: modules ×
traits, r printed in each cell, and a box (with bold text) on each cell with an
FDR below `alpha`. The cells are square and use the azure-to-pink scale of the
correlation panels; the box and the text are white on a dark cell and black on a
light one. Each row gets a colour swatch in the module colours of the clustered
heatmap; pass `module_colors=` for other colours, or `"r"` for the R WGCNA
colours:

```python
from eigenradiomics import plot_module_trait_heatmap

fig = plot_module_trait_heatmap(mtr, alpha=0.05, title="Module-trait relationships")
```

`colorbar_label` is the bold title of the colour bar ("Correlation") and
`colorbar_subtitle` a second heading in normal weight, for example
"at baseline"; the box rule follows it.

`compute_score_correlations` and `plot_score_correlations` put the scores of
any reducer (module eigenfeatures, PCA components, factor scores) into one
table and one figure: the correlations of the scores with each other (the
eigengene network) and with blocks of variables (the module-trait
relationships). Above the diagonal of the score block stand the correlations
at baseline, below it those of the score changes; the diagonal gives the colour
of each score and its number of features. Each block has its own
Benjamini-Hochberg FDR (the two halves of the score block are two blocks), and
each correlation uses the pairwise complete cases:

```python
from eigenradiomics import (compute_score_correlations, plot_score_correlations,
                            write_workbook)

table = compute_score_correlations(
    scores,                                # samples x scores at baseline
    clinical[["age", "female", "bmi", "lesion_volume", "volume_change"]],
    change_scores=followup_scores - scores,
    change_variables=clinical[["volume_change"]],
    groups={"Clinical": ["age", "female", "bmi"], "Volumes": ["lesion_volume"],
            "Change": ["volume_change"]},
)
fig = plot_score_correlations(table, sizes=labels.value_counts(), score_title="Module scores")
write_workbook({"Score correlations": table}, "score_correlations.xlsx")
```

The default `mark="fade"` writes the values with an FDR of `alpha` or more in
grey; `mark="box"` boxes the significant cells, as the module-trait heatmap
does. `order="cluster"` orders the scores by the tree of their correlations.
`score_block="baseline"` or `"change"` fills the score block with one full
symmetric matrix, of the scores at baseline or of their changes, instead of the
two halves; a dense block reads better this way. The note under the figure
names the matrix, and the variable blocks stay the same. `colorbar_label` and
`colorbar_subtitle` give the heading of the colour bar: a bold title and a
subtitle in normal weight. A label "Title (unit)" without a subtitle splits into
the two, as in the legend band of the clustered heatmap.

---

## Feature Hubness and Module Membership

To identify the central drivers representing each module's holistic co-expression score, use:
- **`compute_module_membership`**: Calculates Module Membership ($k_{\text{ME}}$) for every raw feature against the module eigengenes.
- **`identify_hub_features`**: Pinpoints the raw radiomic features that are the absolute most central "hubs" of their assigned modules.

```python
from eigenradiomics import compute_module_membership, identify_hub_features

# Calculate k_ME matrix (features x modules)
k_me = compute_module_membership(X, reducer=reducer)

# Find top hub feature representing each module
hubs_df = identify_hub_features(
    X,
    cluster_labels=reducer.get_reduction_artifacts().cluster_labels,
    reducer=reducer,
    top_n=1,
)
print(hubs_df)  # Columns: cluster, feature, k_ME, rank
```

`plot_module_hubs` shows the hubs of all modules in one figure: a square panel
for each module with the membership (|kME|) against -log10 p of its members, a
strip in the module colour, a grey band for the hub zone (|kME| ≥ 0.8), and the
Spearman rho of each module. The top features (in the hub zone, at FDR < 0.05,
with the lowest p) get numbers in the panel, and their names stand under it:

```python
from eigenradiomics import plot_module_hubs

labels = reducer.get_reduction_artifacts().cluster_labels
fig = plot_module_hubs(
    k_me,
    labels,
    result,                  # a FeatureAssociationResult, or a table with p_value and p_fdr
    tier="Adjusted",
    one_per="feature_name",  # one top feature for each base feature
    path="module_hubs.png",
)
```

The strips take the module colours of `module_color_map`; after a signed heatmap,
pass `module_colors=module_color_map(labels, heatmap=DIVERGING_CMAP)`, so that a
module keeps its colour.

The page is 180 mm wide and at most 170 mm high; more modules make the panels
smaller, down to 30 mm. When the figure still passes the page, the font gets
smaller (10, then 9 and 8 pt), and then a row takes more panels (4 or 5). Of the
font sizes that fit, the one with the largest panels wins (between panels within
2 mm, the larger font), so the figure uses the page width before its panels
shrink. A `fontsize` or `max_columns` that you give stays. Only when the figure
still passes the page, it grows and warns. `signed=True` shows kME with
its sign. The older single-module figure stays available:

```python
from eigenradiomics.plotting import plot_hub_significance

# clinical_assoc: a Series of feature name -> association with a trait (e.g. |r|)
# PyWGCNA chooses the module names, so read them from the fitted reducer
target = reducer.module_names_[0]

# Plot k_ME vs. raw association strength
fig = plot_hub_significance(
    k_me,
    feature_significance=clinical_assoc,
    cluster_labels=reducer.get_reduction_artifacts().cluster_labels,
    target_cluster=target,
    path="accessible_hub_plot.png",
)
```

---

## Radiomics Feature Group Over-Representation Analysis (ORA)

Over-Representation Analysis determines whether features belonging to a particular functional family, filter class, or anatomical compartment are statistically enriched within discovered co-expression modules.

### Using `reducer.get_catalog_enrichment()`

You can query enrichment directly from a fitted reducer or a [`ReductionArtifacts`](../reducers/index.md#reduction-artifacts):

```python
from eigenradiomics import FeatureCatalog, WGCNAReducer

reducer = WGCNAReducer(soft_power=6, min_module_size=20)
reducer.fit(X_df)

catalog = FeatureCatalog.from_csv("feature_catalog.csv")   # Pictologics describe_features() table

# Test enrichment across multiple catalog columns:
enrichment_df = reducer.get_catalog_enrichment(
    catalog,
    columns=["family", "family_group"],
    method="fisher",         # "fisher" | "chi2" | "hypergeometric"
    alternative="greater",   # "greater" (enrichment) | "less" (depletion) | "two-sided"
)
print(enrichment_df.head())
```

### Statistical Methods & Group-Wise FDR Correction

* **`method="fisher"`** (default): Exact Fisher's test on the $2 \times 2$ contingency table.
* **`method="hypergeometric"`**: One-tailed hypergeometric test evaluating the probability of observing $\ge k$ overlaps given background population size $M$.
* **`method="chi2"`**: Fast asymptotic Chi-squared contingency test.
* **Group-Wise FDR**: When multi-column catalogs are passed, Benjamini-Hochberg FDR correction is applied **strictly per `catalog_column` family**, preserving the independence of separate hypothesis spaces.

---

## Eigengene Profiles across Target Groups

To display the level or trajectory of module co-expression throughout disease progression or patient grades:

```python
from eigenradiomics.plotting import plot_eigengene_profiles

# Grouped Boxplot (with accessible hatching and strip overlay)
fig_box = plot_eigengene_profiles(eigengenes, dataset.data["Grade"], trait_name="Grade")

# Continuous Scatter (with regression fit line and Pearson r score annotation)
fig_scatter = plot_eigengene_profiles(
    eigengenes, dataset.data["SurvivalTime"], trait_name="Survival Days"
)
```

---

## Reproducibility Synteny Plot

To visually compare feature reproducibility (e.g. ICC or correlation) between two observers/readers, you can use `plot_reproducibility_synteny`. It displays features along parallel vertical axes with color-coded connection lines representing reproducibility scores:

```python
from eigenradiomics.plotting import plot_reproducibility_synteny

fig = plot_reproducibility_synteny(
    reproducibility_results,    # DataFrame from compute_reproducibility
    catalog=catalog,            # FeatureCatalog for family grouping
    metric="icc",               # Inferred metric to plot
    order=custom_order_names,   # Optional custom ordering
    title="Reproducibility Synteny",
)
```

---

## RWAS Manhattan Plot

The Radiomics Wide Association Study (RWAS) Manhattan plot displays association p-values ($-\log_{10} p$) on the vertical axis against features grouped by their family on the horizontal axis:

```python
from eigenradiomics.feature_models import plot_rwas_manhattan
from eigenradiomics.plotting import Bar, CorrPanel, Strip

# Prepare optional annotation tracks
strip = Strip(catalog.frame.set_index("feature")["family_group"])
bar = Bar(reproducibility_results["ICC"].set_index("feature")["icc_2_1"], title="ICC")
corr_panel = CorrPanel(correlations_df)

# Render Manhattan plot with bottom tracks
fig = plot_rwas_manhattan(
    association_result,
    catalog=catalog,
    tier="Univariable",
    strips=[strip],
    bars=[bar],
    corr_panel=corr_panel,
    title="RWAS Manhattan Plot",
)
```

---

## QC-Driven Feature Selection in a Pipeline

```python
from sklearn.pipeline import Pipeline
from eigenradiomics import (
    FeatureScoreSelector,
    RadiomicsPrepTransformer,
    WGCNAReducer,
    compute_reproducibility,
)

repro = compute_reproducibility([reader1, reader2])          # per-feature ICC
icc = repro["ICC"]                                            # has 'feature' + 'icc_2_1'

pipe = Pipeline([
    ("prep", RadiomicsPrepTransformer().set_output(transform="pandas")),
    ("reliable", FeatureScoreSelector(icc, threshold=0.80, score_column="icc_2_1")),
    ("reduce", WGCNAReducer(soft_power="auto", min_module_size=20)),
]).set_output(transform="pandas")
```

---

## Feeding Eigengenes into a Model (Leakage-Safe CV)

```python
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold, cross_val_score
from sklearn.pipeline import Pipeline
from eigenradiomics import WGCNAReducer

X, y = dataset.to_pipeline_input()
cv = GroupKFold(n_splits=5)
scores = cross_val_score(
    Pipeline([
        ("reduce", WGCNAReducer(soft_power="auto", min_module_size=20)),
        ("clf", LogisticRegression()),
    ]),
    X,
    y,
    groups=dataset.groups,
    cv=cv,
)
```

---

## Module stability

`compute_module_stability` refits a module reducer on subsamples of the patients
and measures how well each module comes back: the Jaccard index with its best
match in each draw (Hennig 2007). A mean of 0.75 or more is stable, and 0.5 or
less means that the module dissolves. Wiwie et al. (2015) found that the
silhouette alone can choose a poor number of modules when groups overlap, so
check the modules of any method this way.

```python
from eigenradiomics import MedoidModuleReducer, compute_module_stability

tables = compute_module_stability(MedoidModuleReducer(), X, n_resamples=100, fraction=0.8)
tables["modules"]    # mean and SD of the Jaccard index, share below 0.5 and above 0.75
tables["features"]   # share of draws in which each feature stays with most of its module
```

---

## Chance correlations

High-dimensional data hold many correlations that come from chance alone
(Clarke et al. 2008). `spurious_correlation_level` shuffles each feature on its
own, so that no feature is linked to another, and reports how high abs(r) then
gets. With 60 patients and 100 unrelated features, the largest abs(Spearman r)
is about 0.49. A module rule below this level, for example
`min_similarity=0.5`, can join two features that have no link.

```python
from eigenradiomics import spurious_correlation_level

levels = spurious_correlation_level(X, correlation_method="spearman", n_permutations=100)
levels   # one row for each quantile: "pair" (one pair) and "largest" (all pairs)
```

Keep `min_similarity` (hierarchical) and `threshold` (transitivity) above the
95% quantile of `largest`. If that is not possible, check the small modules with
`compute_module_stability`.

---

## Compare two module solutions

Each preprocessing step and each correlation can give other modules from the
same data (Clarke et al. 2008). Fit the modules both ways and compare them:

```python
from eigenradiomics import HierarchicalModuleReducer, compare_modules

spearman = HierarchicalModuleReducer().fit(X)
bicor = HierarchicalModuleReducer(correlation_method="bicor").fit(X)
agreement, table = compare_modules(spearman, bicor)
agreement["adjusted_rand_index"]   # 1: the same modules; about 0: chance agreement
table                              # each module, its best match, and the Jaccard index
```

A module with a Jaccard index of 0.75 or more has a clear match (as in
`compute_module_stability`). `compare_modules` also takes a Series of module
labels indexed by the feature names, for example the modules of another cohort.

---

## Compare two component solutions

PCA, factor analysis, ICA, PPCA and MFA give components with loadings. A refit
can change their sign, order and number, so compare them by matching:

```python
from eigenradiomics import FactorAnalysisReducer, compare_components

agreement, table = compare_components(FactorAnalysisReducer().fit(Z_a), FactorAnalysisReducer().fit(Z_b))
agreement["mean_congruence"]    # mean abs(Tucker congruence) of the matched pairs
table                           # each pair; a negative congruence means a flipped sign
```

Lorenzo-Seva and ten Berge (2006) call a congruence of 0.95 or more equal
components, and 0.85 to 0.94 fair similarity.

---

## Check new patients

A frozen model scores any new patient, also one from a new scanner.
`check_new_samples` flags the patients that do not fit:

```python
from eigenradiomics import check_new_samples

checks = check_new_samples(reducer, X_train, X_new)   # reducer fitted on X_train
checks[checks["outside"]]
```

- `t2` (Hotelling's T²) is the distance of the scores from the training scores:
  an extreme patient inside the model.
- `q` is the mean squared difference between the features and their
  reconstruction, in training SDs: a patient that the model cannot describe.
  Reducers without `inverse_transform` give no `q`.
- For a `SubtypeClusterer`, `distance` is the distance to the nearest centre.

The limits are the 99% quantiles of the same statistics for held-out rows,
from refits in 5 folds of the training data. In a simulation, a shift of 3 SD
on every feature of five new patients was flagged by both statistics. A small
change of a few features can stay below the limits.
