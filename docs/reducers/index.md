# Reducers (Algorithms)

**eigenradiomics** is designed around a modular scaffolding that aggregates diverse dimensionality reduction techniques under a unified scikit-learn compatible interface. The core objective is to compress a wide feature matrix \(X \in \mathbb{R}^{n \times m}\) into a dense subspace \(Y \in \mathbb{R}^{n \times k}\) where \(k \ll m\), while preserving meaningful latent structure and enabling transfer of the learned reduction to new, unseen data.

This is particularly critical when working with high-dimensional radiomic feature tables, such as those produced by [Pictologics](https://github.com/martonkolossvary/pictologics), where hundreds or thousands of correlated features must be distilled into a tractable set of components for downstream predictive modelling.

---

## Unified Reducer Contract

While different algorithms operate under distinct statistical assumptions, all reducers in this package adhere to a shared set of guarantees:

1. **Dense Matrices**: All methods operate on dense NumPy backends.
2. **Prior Scaling**: Dimensionality reduction models are sensitive to scale differences. Continuous features should be preprocessed (winsorized, power-transformed, and \(z\)-scored) prior to passing to a reducer.
3. **Reproducible Loadings & No Leakage**: Inductive reducers fit and cache internal parameters (e.g., eigenvector bases, singular value loadings, module assignments) during `.fit()`. This ensures that `.transform()` on new data produces deterministic mappings without re-computing the reduction, strictly preventing data leakage.
4. **Inverse Transform**: Where mathematically supported, reducers implement `.inverse_transform()` to project from the reduced subspace back to the original feature space.
5. **Full Parameter Exposure**: Every hyperparameter is exposed through the standard `get_params()` / `set_params()` interface for `GridSearchCV` and `Pipeline` compatibility.

---

## Inductive vs. Transductive Reducers

Reducers are categorized based on their ability to project out-of-sample data:

* **Inductive Reducers** (`WGCNAReducer`, `HierarchicalModuleReducer`, `MedoidModuleReducer`, `PCAReducer`, `SparsePCAReducer`, `UMAPReducer`, `IsomapReducer`, `LLEReducer`): Learn parametric or kernel projection operators during `fit()` and can project unseen samples via `transform()` and `transform_paired()`.
* **Transductive Reducers** (`TSNEReducer`, `MDSReducer`, `SpectralReducer`): Optimize low-dimensional coordinates directly for the training set and do not support out-of-sample transformation. Calling `transform()` or `transform_paired()` raises an informative `NotImplementedError`.

---

## Longitudinal & Paired Analysis (`transform_paired`)

Longitudinal imaging studies require comparing baseline ($X_{\text{pre}}$) and follow-up ($X_{\text{post}}$) feature spaces without recalculating latent embeddings. All inductive reducers implement `transform_paired()` on `BaseReducer`:

```mermaid
flowchart LR
    subgraph Inputs ["Input Scans"]
        X_PRE["Baseline Scans X_pre"]
        X_POST["Follow-Up Scans X_post"]
    end

    subgraph Align ["Alignment & Validation"]
        ALIGN{"Index Alignment<br/>common_idx"}
    end

    subgraph Reducer ["Inductive Reducer (Fitted)"]
        TRANSFORM["transform(X) using fixed loadings"]
    end

    subgraph Output ["PairedReductionResult"]
        BASE["baseline (ME_pre)"]
        POST["followup (ME_post)"]
        DELTA["delta (Δ = post - pre)"]
        REL["relative_change (Δ / |pre|)"]
        DIST["trajectory_distance (||Δ||_2)"]
        EFF["effect_size (Cohen's d)"]
    end

    X_PRE --> ALIGN
    X_POST --> ALIGN
    ALIGN --> TRANSFORM
    TRANSFORM --> BASE
    TRANSFORM --> POST
    BASE & POST --> DELTA
    DELTA --> REL
    DELTA --> DIST
    DELTA --> EFF
```

### Example: Paired Treatment Response

```python
from eigenradiomics import PCAReducer, WGCNAReducer

# Fit inductive reducer on baseline scans
reducer = WGCNAReducer(soft_power=6, min_module_size=20)
reducer.fit(X_baseline_df)

# Compute paired longitudinal trajectory metrics
paired = reducer.transform_paired(
    X_pre=X_baseline_df,
    X_post=X_followup_df,
    relative=True,
    compute_distance=True,
)

# Extract aligned metrics
print(paired.delta.head())              # Latent shifts per module
print(paired.trajectory_distance.head()) # Overall Euclidean trajectory length
print(paired.effect_size)                # Cohen's d per module

# Merge into a single wide table for survival / classification models:
wide_df = paired.to_dataframe(prefix_mode="suffix")
print(wide_df.columns)
# -> ['wgcna_blue_baseline', 'wgcna_blue_followup', 'wgcna_blue_delta', 'wgcna_blue_relative_change', ..., 'trajectory_distance']
```

---

## Reduction Artifacts

Beyond the transformed matrix, a reducer can expose **structured intermediate outputs** for downstream plotting and analysis through one uniform interface:

```python
artifacts = reducer.get_reduction_artifacts()
artifacts.available()    # ['similarity', 'linkage', 'cluster_labels', 'feature_order', 'feature_importances']
artifacts.similarity     # feature × feature DataFrame, or None
```

| Element | Meaning |
|---------|---------|
| `feature_names` | Input feature names (always present) |
| `similarity` | Symmetric feature × feature similarity (e.g. WGCNA TOM) |
| `linkage` | SciPy hierarchical-clustering linkage matrix |
| `cluster_labels` | Per-feature cluster / module label |
| `feature_order` | Features in a meaningful display order (e.g. dendrogram leaves) |
| `feature_importances` | Per-feature contribution to the reduction |

---

## Choose the correlation

The module reducers (WGCNA, hierarchical, medoid, affinity, density peak and
transitivity) share `correlation_method`. It sets the correlation r behind the
feature similarity S (`similarity`: |r|, (1 + r)/2 or max(r, 0)). It changes
how the reducer finds the modules. It does not change the scores: the
eigengene loadings always use the data that the reducer gets.

| `correlation_method` | What it measures | Resists outliers | Use it when |
|---|---|---|---|
| `"spearman"` (default; WGCNA: `"pearson"`) | The Pearson r of the ranks | Partly | Links of any monotone shape. A safe default. |
| `"pearson"` | The linear link | No | The features are clean and close to normal, for example after `RadiomicsPrepTransformer`. |
| `"kendall"` | Kendall's tau-b: concordant minus discordant patient pairs | Yes, the most of the rank measures (Croux & Dehon 2010) | Small samples, many ties, or outliers. |
| `"bicor"` | The biweight midcorrelation: a Pearson-type r that gives outliers less weight | Yes | Linear links with some outliers. It is the robust choice of the WGCNA authors. |
| `"gaussian_rank"` | The Pearson r of the normal scores of the ranks (Boudt et al. 2012) | Yes | As Spearman, but as precise as Pearson for normal data. |

- **Kendall's tau is smaller than r** for the same link. For normal data,
  tau = (2/π) arcsin(r): r = 0.7 gives tau = 0.49, and r = 0.9 gives
  tau = 0.71. Use a lower `min_similarity` (hierarchical) or `threshold`
  (transitivity) with Kendall. The other measures are close to r for normal
  data.
- **`"bicor"` is R WGCNA `bicor(x, maxPOutliers = 0.05)`**, the setting that
  the [WGCNA FAQ](https://horvath.genetics.ucla.edu/html/CoexpressionNetwork/Rpackages/WGCNA/faq.html)
  advises. The results equal R within 1e-12. A feature with more than half of
  its values equal has a median absolute deviation (MAD) of 0. bicor then
  uses the Pearson score for it, as R does.
- **Kendall takes more time.** The time grows with the square of the number of
  patients: about 1 second for 500 patients and 1,000 features, against
  0.03 seconds for the other measures.
- **Missing values.** With `missing_strategy="pairwise"`, each feature pair
  uses the rows where both features have a value, as R
  `use = "pairwise.complete.obs"`.
- **Check the choice.** Fit two measures and compare the modules with
  [`compare_modules`](../user_guide/downstream_analysis.md#compare-two-module-solutions).
  [`spurious_correlation_level`](../user_guide/downstream_analysis.md#chance-correlations)
  gives the r that chance reaches for your patients and features.

Not available, and why:

- **Distance correlation, mutual information and MIC** measure any link, but
  they have no sign. A module of features with a link that is not monotone has
  no shared first principal component, so its eigengene is poor. They are also
  slow for many features.
- **Shepherd's pi and skipped correlations** remove the outliers of each pair
  with a robust fit. Thousands of pairs need thousands of fits, which is too
  slow.
- **Percentage bend and winsorized correlations** are close to bicor. A
  winsorized correlation is Pearson after
  `RadiomicsPrepTransformer(skip_yeo_johnson=True)`.

### Preprocess before the correlation

To change the data of both the modules and the scores, put a transformer
before the reducer in a `Pipeline`. The pipeline fits the transformer on the
training rows only, so cross-validation stays free of leakage. A z-score
alone does not change a correlation. Winsorizing, Yeo-Johnson and a log do.

| Step | Transformer |
|---|---|
| Winsorize, Yeo-Johnson and z-score (keeps missing values) | `RadiomicsPrepTransformer` |
| Log of positive features | `FunctionTransformer(np.log1p, feature_names_out="one-to-one")` (scikit-learn) |
| Batch (scanner or centre) | `ComBatHarmonizer`, with the batch through metadata routing |
| Size, scanner settings, other known covariates | `CovariateAdjuster`, with the covariates through metadata routing; `control_features` also removes unwanted variation (RUV-2) |
| Size at paired visits | `SizeAdjuster`, before the pipeline: it fits on a reference set, such as the baseline visit |

```python
from sklearn.pipeline import Pipeline

from eigenradiomics import HierarchicalModuleReducer, RadiomicsPrepTransformer

pipe = Pipeline([
    ("prep", RadiomicsPrepTransformer().set_output(transform="pandas")),
    ("modules", HierarchicalModuleReducer(correlation_method="bicor", missing_strategy="pairwise")),
])
scores = pipe.fit_transform(X_train)   # X_train can have missing values
```

---

## Reducers Directory

| Reducer | Category | Description |
| :--- | :--- | :--- |
| [`WGCNAReducer`](wgcna.md) | Inductive | Weighted Gene Co-expression Network Analysis with missingness & sign alignment. |
| [`HierarchicalModuleReducer`](hierarchical.md) | Inductive | Feature modules from hierarchical clustering of a correlation similarity, with a representative feature for each module. |
| [`MedoidModuleReducer`](medoid.md) | Inductive | Feature modules from partitioning around medoids (PAM), with a silhouette search for the number of modules. |
| [`AffinityModuleReducer`](affinity.md) | Inductive | Feature modules from affinity propagation (AP), with a silhouette search for the preference. |
| [`DensityPeakModuleReducer`](density_peaks.md) | Inductive | Feature modules from clustering by density peaks (CDP), with a decision graph and a silhouette search. |
| [`TransitivityModuleReducer`](transitivity.md) | Inductive (experimental) | Feature modules from transitivity clustering (TC): exact cluster editing for small components, a local search for large ones. |
| [`PCAReducer`](pca.md) | Inductive | Standard linear Principal Component Analysis with full reconstruction support. |
| [`RobustPCAReducer`](robust_pca.md) | Inductive | Spherical PCA (Locantore et al. 1999): a few outlying patients cannot turn the axes. |
| [`FactorAnalysisReducer`](factor_analysis.md) | Inductive | Maximum-likelihood factor analysis with a varimax, quartimax or promax rotation and Horn's parallel analysis. |
| [`ICAReducer`](ica.md) | Inductive | Independent components (FastICA) with an Icasso-type stability over bootstrap runs. |
| [`PPCAReducer`](ppca.md) | Inductive | Probabilistic PCA fitted by EM on the observed values; scores and imputes rows with missing values. |
| [`MFAReducer`](mfa.md) | Inductive | Multiple factor analysis: a PCA in which each block of features (family, filter, region) has equal weight. |
| [`SparsePCAReducer`](pca.md) | Inductive | Sparse PCA with $L_1$ penalty yielding sparse, interpretable loadings. |
| [`UMAPReducer`](../user_guide/embeddings.md) | Inductive | Uniform Manifold Approximation and Projection for non-linear manifold learning. |
| [`IsomapReducer`](../user_guide/embeddings.md) | Inductive | Isometric feature mapping preserving geodesic manifold distances. |
| [`LLEReducer`](../user_guide/embeddings.md) | Inductive | Locally Linear Embedding preserving local neighborhood geometries. |
| [`PaCMAPReducer`](../user_guide/embeddings.md) | Inductive | Pairwise Controlled Manifold Approximation preserving local & global structure. |
| [`TriMAPReducer`](../user_guide/embeddings.md) | Inductive | Triplet-based dimensionality reduction preserving global topology. |
| [`TSNEReducer`](../user_guide/embeddings.md) | Transductive | t-Distributed Stochastic Neighbor Embedding for visualization. |
| [`MDSReducer`](../user_guide/embeddings.md) | Transductive | Multidimensional Scaling on pairwise Euclidean distances. |
| [`SpectralReducer`](../user_guide/embeddings.md) | Transductive | Spectral graph embedding using normalized graph Laplacians. |
