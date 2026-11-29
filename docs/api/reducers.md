# Reducers API

The reducer framework is centered around a common base class plus reducer-specific implementations.

::: eigenradiomics.reducers.BaseReducer

::: eigenradiomics.reducers.BaseModuleReducer

::: eigenradiomics.reducers.WGCNAReducer

::: eigenradiomics.reducers.HierarchicalModuleReducer

::: eigenradiomics.reducers.MedoidModuleReducer

::: eigenradiomics.reducers.AffinityModuleReducer

::: eigenradiomics.reducers.DensityPeakModuleReducer

::: eigenradiomics.reducers.TransitivityModuleReducer

::: eigenradiomics.reducers.PCAReducer

::: eigenradiomics.reducers.RobustPCAReducer

::: eigenradiomics.reducers.SparsePCAReducer

::: eigenradiomics.reducers.FactorAnalysisReducer

::: eigenradiomics.reducers.ICAReducer

::: eigenradiomics.reducers.PPCAReducer

::: eigenradiomics.reducers.MFAReducer

::: eigenradiomics.reducers.make_groupwise_reducer

## Reduction artifacts

The structured container returned by `BaseReducer.get_reduction_artifacts()`.

::: eigenradiomics.artifacts.ReductionArtifacts

::: eigenradiomics.artifacts.PairedReductionResult