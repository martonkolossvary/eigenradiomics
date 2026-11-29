# Best Practices & Pitfalls

A consolidated checklist for using eigenradiomics correctly end-to-end. Each item
links to the guide with the details.

## Workflow order

The steps are designed to run in this order; doing them out of order is the most
common source of trouble.

```mermaid
flowchart LR
    I[Ingest &amp; align] --> Q[QC: reproducibility + batch]
    Q --> P[Preprocess] --> S[Select reliable features] --> R[Reduce] --> D[Downstream stats]
```

1. **Ingest and align first** with [`from_pictologics`](data_ingestion.md#loading-a-pictologics-export) / `merge_tables`, so features and metadata stay index-aligned for everything downstream.
2. **Screen before you model.** Run [reproducibility](reproducibility.md) and [batch-effect](batch_effects.md) QC on the *raw* features — both need information (multiple readers, batch labels) that does not exist inside a single-`X` fit.
3. **Preprocess, then reduce.** Put `RadiomicsPrepTransformer` *before* the reducer, in one `Pipeline`. WGCNA uses correlations, so a change of feature units does not change its result. Winsorizing and Yeo-Johnson do change the correlations: they decrease the effect of outliers and skew. PCA and most other reducers also need the z-score step.

## Leakage safety

- **Fit on train only.** Every transformer learns its mapping in `fit` and replays it in `transform`. Inside cross-validation, put the *whole* pipeline (including the reducer) in the splitter so the reduction is fit per fold — never `fit_transform` the full cohort first.
- **Group by patient.** Use `dataset.groups` with `GroupKFold` so repeated scans of one patient don't straddle train/test. See [Downstream Analysis](downstream_analysis.md#feeding-eigengenes-into-a-model-leakage-safe-cv).
- **Keep labels through the pipeline.** Call `.set_output(transform="pandas")` so eigengenes keep their sample index and their module names (`wgcna_turquoise`, ...) for joining to traits/outcomes.

## Feature identity

- **Prefer DataFrames.** Name-based steps (`RadiomicsFeatureRemover`, `FeatureScoreSelector`, catalog selectors) need column names. Fitting on a DataFrame and transforming an equivalent array is supported (it warns), but a DataFrame end-to-end is safest.
- **The `config__feature_key` convention** is assumed throughout. For observer-paired reproducibility tables (`O1_…`, `O2_…`), pass `observer_prefixes` to `RadiomicsFeatureRemover` and use [`split_observer_tables`](data_ingestion.md#loading-a-pictologics-export).

## QC choices

- **ICC threshold.** ≥ 0.80 is a common "good reliability" cut; judge from the ICC estimate **and its CI vs the threshold**, not the p-value (the ICC p-value only tests whether subjects differ). Drop weak features with [`FeatureScoreSelector`](downstream_analysis.md#qc-driven-feature-selection-in-a-pipeline).
- **Bootstrap CIs need samples.** ICC CIs from only a handful of subjects are unreliable regardless of iterations.
- **ComBat is a sensitivity check, not a default.** `compute_batch_effects` reports how much a result *would* change under ComBat; only harmonize when a real, non-biological batch effect is shown — and do it leakage-safely with [`ComBatHarmonizer`](harmonization.md) (correction fit on train, applied to test).

## Reduction

- **`missing_strategy` choice:**
    - `"pairwise"` is ideal when missingness is low-to-moderate and features are missing at random (MAR): it computes exact pairwise correlations without distorting feature variances.
    - `"floor"` is recommended when missingness represents true biological absence (e.g., non-contrast scans lacking enhancement features): filling with minimum observed values preserves the physical ground truth.
    - `"mean"` / `"median"` or upstream `KNNImputer` / `IterativeImputer` are recommended for general imputation.
- **`orient_eigengenes` in predictive vs longitudinal studies:**
    - `"mean_correlation"` (default) aligns the eigengene positive sign with the overall average feature trajectory of that module, making positive eigengene changes intuitive in longitudinal and phenotype analyses.
    - `"hub_feature"` aligns the eigengene strictly with the single most central hub feature in the module.
- **`soft_power="auto"`** picks the lowest power that meets the scale-free criteria (R², mean connectivity, negative slope); if none does, it uses the WGCNA FAQ power for the number of samples, warns, and sets `soft_power_criteria_met_` to False (`soft_power_fallback="best_r2"` uses the best-R² power, and `"raise"` stops); inspect `wgcna_plot_soft_power()` if modules look off.
- **Module merging** uses `merge_policy="auto"`: signed (`1 - r`) for signed and signed hybrid networks, so modules with opposite eigengenes stay apart.
- **`min_module_size`** controls granularity; too large yields all-grey (no modules → a `(n, 0)` output, with a warning). Lower it or set `include_grey=True`.
- **Constant features** can't enter the network (they're left unassigned with a warning) — drop them upstream.

## High-dimensional data

Radiomic tables often have more features than patients. Clarke et al. (2008)
list the problems of such data. Each problem has a check:

- **Chance correlations.** With 60 patients and 100 unrelated features, the largest abs(r) is about 0.49. [`spurious_correlation_level`](downstream_analysis.md#chance-correlations) gives this level for your data. Keep the module thresholds above it.
- **Distances lose contrast.** In many dimensions, the nearest and the farthest patient are at almost the same distance: in a simulation, nearest / farthest was 0.03 in 2 dimensions and 0.71 in 100. Cluster the patients on module scores, not on raw features. kNN imputation uses distances too.
- **Spurious subtypes.** A silhouette search always finds clusters. Use [`subtype_null_test`](subtypes.md#describe-and-check-the-subtypes), `silhouette_samples_`, `subtype_consensus`, or a Gaussian mixture whose BIC can choose one group.
- **New patients outside the model.** Check them with [`check_new_samples`](downstream_analysis.md#check-new-patients) before you trust their scores.
- **Size modules.** Remove the size, or other known covariates, with [`CovariateAdjuster`](harmonization.md#remove-known-covariates-and-unwanted-variation).
- **Each preprocessing gives another answer.** Compare the modules of two choices with [`compare_modules`](downstream_analysis.md#compare-two-module-solutions).
- **Too few events.** Keep about 10 events per variable in the model on the module scores (Peduzzi et al. 1996). With 60 events, use at most 6 scores and covariates together.
- **Optimistic validation.** The cross-validation score of a pipeline that you also tuned is too high. Use nested cross-validation, and confirm the result in an independent cohort.
- **Lost signals.** A grey feature, or a weak member of a module, can still relate to the outcome. Test it on its own with the feature models before you drop it.
- **Self-fulfilling interpretation.** A family enrichment describes a module. It does not prove a mechanism.

## Figures

- In the clustered heatmap, the sequential scale (`|r|`) rises in lightness in even steps, and the two arms of the diverging scale (`r`) have the same lightness at each step. The module colours come from `module_palette`, which keeps them apart for normal vision and the three colour-vision deficiencies; above 12 modules, colour alone no longer separates them, and the tree and the module strip carry the identity. Family groups and IBSI families get the same three colours in every figure (Intensity orchid, Shape or Morphology chartreuse, Texture mint; a family takes the colour of its group), and a filled point gets an outline in a deeper shade of its own colour, so that it shows on white and on dark backgrounds. Other categories of volcano points use the package's eight-colour `EIGEN_VIBRANT` palette, which is not a published colourblind-safe set; beyond **eight** levels it changes to `tab20`, which is **not** safe. Pass explicit colours (for example, the Okabe-Ito colours) when that matters. See the [Clustered Heatmap](clustered_heatmap.md#colours) guide.

## Performance

- **Nested parallelism.** If a reducer's `n_jobs > 1` runs inside a `GridSearchCV`/`cross_validate` that is *also* parallel, you can oversubscribe cores. Parallelize at one level. See [Scalability](scalability.md).
- **Pre-filter wide tables.** WGCNA builds an \(O(m^2)\) similarity matrix; remove clearly-irrelevant features (by family, or by QC score) before reducing thousands of columns.
