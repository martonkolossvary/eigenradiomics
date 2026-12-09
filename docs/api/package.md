# Package API

`import eigenradiomics` re-exports the public objects below. Full signatures and
docstrings live on the per-area API pages linked in each row.

## Public exports

| Area | Objects | Reference |
|------|---------|-----------|
| Ingestion & datasets | `FeatureCatalog`, `IBSI_FAMILY_GROUPS`, `IBSI_FAMILY_LABELS`, `IBSI_FAMILY_CODES`, `RadiomicsDataset`, `StudyDesign`, `MergeResult`, `normalize_id_column`, `resolve_duplicates`, `merge_tables`, `find_identical_rows`, `pair_observations`, `PairResult`, `split_observer_tables` | [Ingestion & Datasets](ingestion.md) |
| Preprocessing & selection | `RadiomicsPrepTransformer`, `apply_prep_parameters`, `RadiomicsFeatureRemover`, `FeatureScoreSelector`, `RedundantFeatureRemover`, `SizeAdjuster`, `CovariateAdjuster`, `ComBatHarmonizer` | [Preprocessing](preprocessing.md) |
| Reproducibility QC | `compute_reproducibility`, `plot_reproducibility_histograms`, `write_reproducibility_excel` | [Reproducibility](reproducibility.md) |
| Batch-effect QC | `compute_batch_effects`, `plot_batch_effects`, `write_batch_effects_excel` | [Batch Effects](batch_effects.md) |
| Dimensionality reduction | `BaseReducer`, `BaseModuleReducer`, `WGCNAReducer`, `HierarchicalModuleReducer`, `MedoidModuleReducer`, `AffinityModuleReducer`, `DensityPeakModuleReducer`, `PCAReducer`, `RobustPCAReducer`, `SparsePCAReducer`, `FactorAnalysisReducer`, `ICAReducer`, `PPCAReducer`, `MFAReducer`, `make_groupwise_reducer`, `ReductionArtifacts`, `PairedReductionResult` | [Reducers](reducers.md) |
| Visualization | `plot_clustered_heatmap`, `Strip`, `Bar`, `ColorRows`, `CorrPanel`, `plot_module_composition`, `plot_module_trait_heatmap`, `plot_module_hubs`, `module_palette`, `module_color_map`, `rename_modules` | [Plotting](plotting.md) |
| Downstream stats | `compute_clinical_correlations`, `compute_module_trait_associations`, `compute_score_correlations`, `plot_score_correlations`, `compute_group_enrichment`, `identify_hub_features`, `effective_number_of_features`, `encode_clinical_series`, `compute_module_stability`, `spurious_correlation_level`, `compare_modules`, `compare_components`, `embedding_quality`, `check_new_samples` | [Clinical & Module-Trait](clinical.md) |
| Patient subtypes | `SubtypeClusterer`, `describe_subtypes`, `subtype_batch_association`, `subtype_null_test`, `subtype_consensus` | [Patient Subtypes](subtypes.md) |
| Feature models | `compute_feature_associations`, `compute_exposure_effects`, `compare_subgroup_effects`, `FeatureAssociationResult`, `association_rows`, `plot_volcano`, `plot_forest`, `module_scores`, `module_weights`, `apply_module_weights`, `joint_exposure_test` | [Feature Models](feature_models.md) |
| Score examples | `select_examples`, `plot_example_gallery`, `PLAQUE_CLASSES` | [Score Examples](score_examples.md) |
| Region measures | `describe_regions` | [Region Measures](regions.md) |
| Texture boxes | `make_texture_box`, `sample_texture_parameters`, `make_texture_boxes`, `search_texture_extremes`, `TEXTURE_CLASSES` | [Texture Boxes](texture_boxes.md) |
| Result comparison | `significance_overlap`, `plot_volcano_grid`, `plot_significance_upset`, `plot_effect_agreement`, `plot_agreement_overview` | [Comparison](comparison.md) |
| Cohort description | `baseline_table`, `plot_flow_diagram` | [Cohort Description](cohort.md) |
| Mediation & linearity | `compute_mediation_effects`, `MediationResult`, `describe_mediator_overlap`, `plot_mediation_example`, `plot_mediation_geometry`, `plot_miami`, `plot_mediation_summary`, `plot_mediation_map`, `plot_mediation_forest`, `plot_mediation_groups`, `plot_mediation_qq`, `compute_exposure_linearity`, `LinearityResult`, `plot_exposure_curves` | [Mediation & Linearity](mediation_linearity.md) |
| Version | `__version__` | package version string |

```python
from eigenradiomics import (
    # ingestion & datasets
    FeatureCatalog, RadiomicsDataset, StudyDesign,
    normalize_id_column, resolve_duplicates, merge_tables, split_observer_tables,
    # preprocessing & selection
    RadiomicsPrepTransformer, apply_prep_parameters, RadiomicsFeatureRemover, FeatureScoreSelector, RedundantFeatureRemover, SizeAdjuster,
    CovariateAdjuster, ComBatHarmonizer,
    # pre-analysis QC
    compute_reproducibility, compute_batch_effects,
    # dimensionality reduction
    WGCNAReducer, PCAReducer, RobustPCAReducer, SparsePCAReducer, FactorAnalysisReducer, ICAReducer,
    PPCAReducer,
    MFAReducer, make_groupwise_reducer, ReductionArtifacts, PairedReductionResult,
    # visualization
    plot_clustered_heatmap, Strip, Bar, ColorRows, CorrPanel, plot_module_composition,
    plot_module_trait_heatmap, plot_module_hubs, module_palette, module_color_map, rename_modules,
    # downstream statistical analysis
    compute_clinical_correlations, compute_module_trait_associations,
    compute_score_correlations, plot_score_correlations, write_workbook,
    compute_group_enrichment, identify_hub_features, effective_number_of_features,
    # feature-outcome models + volcano
    compute_feature_associations, compute_exposure_effects, compare_subgroup_effects,
    association_rows, plot_volcano,
    plot_forest, module_scores, module_weights, apply_module_weights, joint_exposure_test,
    # score examples
    select_examples, plot_example_gallery, PLAQUE_CLASSES,
    # plain measures of the regions
    describe_regions,
    # synthetic texture boxes
    make_texture_box, sample_texture_parameters, make_texture_boxes, search_texture_extremes,
    TEXTURE_CLASSES,
    # several exposures side by side
    significance_overlap, plot_volcano_grid, plot_significance_upset, plot_effect_agreement,
    plot_agreement_overview,
    # cohort description
    baseline_table, plot_flow_diagram,
    # mediation and the shape of a continuous exposure
    compute_mediation_effects, MediationResult, describe_mediator_overlap,
    plot_mediation_example, plot_mediation_geometry, plot_miami, plot_mediation_summary, plot_mediation_map, plot_mediation_forest,
    plot_mediation_groups, plot_mediation_qq,
    compute_exposure_linearity, plot_exposure_curves,
)
```

`RadiomicsDataset.from_pictologics(...)` loads a Pictologics export directly — see
[Load & align data](../user_guide/data_ingestion.md#loading-a-pictologics-export).
