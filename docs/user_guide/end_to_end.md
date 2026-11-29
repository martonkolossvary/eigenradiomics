# End-to-End Workflow

This page wires **every eigenradiomics primitive into one pipeline**, from raw
tables to the cornerstone heatmap. Each step links to its dedicated guide for
the details; here we show how they fit together.

```mermaid
flowchart LR
    A[Raw tables<br/>readers · clinical · catalog] --> B[Ingest &amp; merge]
    B --> C[FeatureCatalog<br/>+ RadiomicsDataset]
    C --> D[QC<br/>reproducibility · batch]
    D --> E[Preprocess<br/>winsor · Yeo-Johnson · z]
    E --> F[WGCNA reduction<br/>+ artifacts]
    F --> G[Clustered heatmap]
    C -. clinical .-> G
    D -. ICC .-> G
```

The complete, runnable version (with synthetic data generation) lives in
[`examples/end_to_end.py`](https://github.com/martonkolossvary/eigenradiomics/blob/main/examples/end_to_end.py):

```bash
poetry run python examples/end_to_end.py
```

## 1. Ingest: normalize IDs, drop duplicates, merge

Real clinical tables have stray whitespace in identifiers and the odd duplicate
row. [Normalize the key](data_ingestion.md#aligning-radiomics-with-clinical-data),
de-duplicate, then merge with a cardinality check that surfaces mismatches.

```python
from eigenradiomics import merge_tables, normalize_id_column, resolve_duplicates

clinical, _ = normalize_id_column(clinical_raw, "PatientID")
clinical, dup_report = resolve_duplicates(clinical, "PatientID", policy="first")
merge = merge_tables(
    radiomics, clinical, left_on="PatientID", right_on="PatientID",
    how="left", validate="1:1",
)
table = merge.merged          # joined features + clinical
merge.right_only              # clinical rows with no matching scan (diagnostic)
```

## 2. Catalog + dataset

Wrap the sidecar catalog and carry features, metadata, and the
[study design](data_ingestion.md#carrying-features-and-metadata-together)
together. The dataset hands a clean feature matrix to scikit-learn while keeping
`group` / `batch` / outcome columns for splitters and QC.

```python
from eigenradiomics import FeatureCatalog, RadiomicsDataset, StudyDesign

catalog = FeatureCatalog(catalog_table)
dataset = RadiomicsDataset(
    table,
    feature_columns=feature_cols,
    catalog=catalog,
    design=StudyDesign(roles={"group": "PatientID", "batch": "Center", "target": "Event"}),
)
```

## 3. Quality control

[Reproducibility](reproducibility.md) across two readers and
[batch effects](batch_effects.md) across centers — before any modelling.

```python
from eigenradiomics import (
    compute_reproducibility, plot_reproducibility_histograms,
    compute_batch_effects, plot_batch_effects,
)

repro = compute_reproducibility([reader1[feature_cols], reader2[feature_cols]])
plot_reproducibility_histograms(repro, "01_reproducibility.png")

batch = compute_batch_effects(dataset.features, dataset.metadata["Center"])
plot_batch_effects(batch, "02_batch_effects.png")

icc = repro["ICC"].set_index("feature")["icc_2_1"]   # reused as a heatmap track below
```

![Two-reader reproducibility](../assets/figures/reproducibility_histograms.png)

![Multi-center batch effects](../assets/figures/batch_effects.png)

## 4. Preprocess

[Winsorize → Yeo-Johnson → z-score](radiomics_preprocessing.md), all behind the
standard `fit_transform` so it drops into a `Pipeline` unchanged.

```python
from eigenradiomics import RadiomicsPrepTransformer

prep = RadiomicsPrepTransformer()
X = prep.fit_transform(dataset.features)        # keep `prep` for the follow-up scans
```

## 5. Reduce with WGCNA

Group co-varying features into [modules](../reducers/wgcna.md) and project to one
eigengene each. `store_tom=True` keeps the similarity matrix so the heatmap can
draw it; `get_reduction_artifacts()` returns the
[structured artifacts](../reducers/index.md#reduction-artifacts) (similarity,
linkage, module labels, ordering) every plot consumes.

The example sets `soft_power=6`, the WGCNA FAQ choice for more than 40 samples.
No power meets the scale-free criteria on these synthetic blocks, so
`soft_power="auto"` also gives 6 here, with a warning (see
[troubleshooting](troubleshooting.md#automatic-soft-power-selection-fails)).

```python
from eigenradiomics import WGCNAReducer

reducer = WGCNAReducer(soft_power=6, min_module_size=10, store_tom=True)
eigengenes = reducer.fit_transform(X)            # samples × modules
artifacts = reducer.get_reduction_artifacts()
```

## 6. Clinical correlations

Associate each feature with the clinical variables for the right-hand panel
(mixed types are encoded and rank-correlated; see
[the heatmap guide](clustered_heatmap.md#right-correlation-panel)).

```python
from eigenradiomics import compute_clinical_correlations

corr = compute_clinical_correlations(
    X, dataset.metadata[["Age", "Biomarker", "Sex", "Stage", "Event"]],
)
```

## 7. The cornerstone heatmap

Everything converges here. The reducer's artifacts supply the tree, the modules
and the order; the data supply the correlation between the features; the catalog
supplies the family strip; QC supplies the reproducibility bar; and the clinical
correlations supply the right panel.

```python
from eigenradiomics import Bar, plot_clustered_heatmap, rename_modules

names = list(artifacts.feature_names)                  # features in the reducer's order
families = catalog.frame.set_index("feature")["family_group"].reindex(names)
families.name = "Family"

fig = plot_clustered_heatmap(
    X[names].corr(),                                        # r: the network uses the sign
    linkage=artifacts.linkage,                              # tree and order
    cluster_labels=rename_modules(artifacts.cluster_labels),  # modules: M1, M2, ... by size
    top=[families],                                         # catalog family-group strip
    bottom=[Bar(icc.reindex(names), title="ICC", reference=0.80)],  # reproducibility
    right=corr,                                             # feature × clinical correlations
    colorbar_label="Pearson r between features",
)
```

![Cornerstone heatmap tying every primitive together](../assets/figures/clustered_heatmap.png)

Each side answers a question — *who?* (left dendrogram + modules), *what kind?*
(top family strip), *how much?* (bottom reproducibility bar), *related to what?*
(right clinical panel) — around the similarity itself. From here, the module
eigengenes (`eigengenes`) feed any downstream model with the leakage-safe
`dataset.groups` for cross-validation.

## 8. Biological Interpretation & Longitudinal Tracking

After unsupervised network reduction, eigenradiomics provides native tools to **functionally annotate modules** and **track paired patient trajectories** over time.

### Functional Catalog Enrichment (ORA)

Determine whether specific image biomarker families (e.g. GLCM texture, intensity histograms) are statistically enriched within discovered WGCNA modules via Fisher's exact test, Chi-square, or hypergeometric test with grouped False Discovery Rate (FDR) control:

```python
# Compute enrichment for all metadata columns in the feature catalog
enrichment_df = reducer.get_catalog_enrichment(catalog)

# Display top enriched biological/imaging terms
top_enrichment = enrichment_df[enrichment_df["fdr_q_value"] < 0.05]
print(top_enrichment[["cluster", "catalog_column", "group", "n_overlap", "p_value", "fdr_q_value"]])
```

### Longitudinal Paired Trajectory Tracking

Track individual patient response between baseline and follow-up scans with sign-aligned module eigengenes, automated index alignment, and trajectory distance metrics.

`align_indices=True` pairs the rows by their index label. Thus, the two tables
must use the same label for the same patient. The method drops each row that
has no partner and gives a warning. If the two tables have no common label,
the call raises an error.

```python
# `followup_features` holds the follow-up scans of the same patients. It has the
# same row index (one label per patient) and the same feature columns as
# `dataset.features`. Apply the preprocessing that was fitted at baseline.
baseline_df = X
followup_df = prep.transform(followup_features[feature_cols])

# Project through the fitted reducer with automated index alignment and trajectory computation
paired = reducer.transform_paired(
    baseline_df,
    followup_df,
    align_indices=True,      # pair the rows by index label
    relative=True,
    compute_distance=True,
)

# Convert to wide tabular format for downstream clinical association analysis
paired_summary = paired.to_dataframe(prefix_mode="suffix")
print(paired_summary[["wgcna_turquoise_baseline", "wgcna_turquoise_followup", "wgcna_turquoise_delta", "trajectory_distance"]].head())
```
