# Medoid Module Reducer (PAM)

`MedoidModuleReducer` groups correlated features with partitioning around
medoids (PAM). PAM chooses k medoid features. Each feature goes into the module
of its nearest medoid. Each module gives one score: its eigengene (the first
principal component of the scaled module features) or its representative
feature. The reducer stores the loadings, so `transform` scores new patients
with the training modules.

Use it when you want each module to have a real feature at its centre, and when
you want the data to choose the number of modules.

```python
from eigenradiomics import MedoidModuleReducer

reducer = MedoidModuleReducer()          # n_modules="auto": silhouette search over k = 2..30
scores_train = reducer.fit_transform(X_train)
scores_test = reducer.transform(X_test)  # no refit on new patients

reducer.medoids_            # module -> its medoid feature
reducer.selection_table_    # the silhouette of each k, and the chosen k
reducer.module_summary_     # size, representative, variance explained, medoid
```

---

## How it works

1. The reducer checks the input, fills missing values (`missing_strategy`), and
   leaves out constant features.
2. It computes the similarity S of each feature pair (`correlation_method`,
   `similarity`) and the distance D = 1 − S.
3. PAM finds k medoids:
    - BUILD takes the feature with the lowest sum of distances, then each time
      the feature that lowers the total distance most;
    - SWAP replaces a medoid with another feature while the swap lowers the
      mean distance to the nearest medoid.
4. With `n_modules="auto"`, step 3 runs for each k in `n_modules_range`, and the
   reducer keeps the k with the highest mean silhouette. For equal values, the
   smaller k wins.
5. A cluster smaller than `min_module_size` is unassigned ("grey").
6. The modules get the names M1, M2, ... by decreasing size.

---

## Choose the parameters

| Parameter | Default | Guidance |
|-----------|---------|----------|
| `n_modules` | `"auto"` | Give an integer when you know the number of modules. "auto" uses the silhouette. |
| `n_modules_range` | `(2, 30)` | The k values for "auto". The reducer stops at the number of non-constant features minus 1. |
| `correlation_method` | `"spearman"` | The correlation behind S. Use `"kendall"`, `"bicor"` or `"gaussian_rank"` when outliers can drive a correlation. See [Choose the correlation](index.md#choose-the-correlation). |
| `similarity` | `"absolute"` | `"absolute"` keeps anti-correlated features in one module. `"signed"` and `"positive"` split them. |
| `min_module_size` | `2` | PAM gives every feature a module. Raise this value to make small clusters grey. |
| `representative_candidates` | `None` | Give, for example, the features with a good ICC, so that a reproducible feature represents each module. |

---

## Interpret the modules

- `medoids_` gives the PAM medoid of each module. Without
  `representative_candidates`, the medoid is also the representative.
- `objective_` gives the mean distance of the features to their nearest medoid.
  A lower value means tighter modules.
- `selection_table_` shows the silhouette of each k. A flat curve means that the
  data supports more than one k; check the modules with more than one k.
- `module_summary_["variance_explained"]` gives the share of the module variance
  in the first eigengene.
- PAM has no tree. For the heatmap and `plot_dendrogram()`, the reducer builds
  one that keeps each module together: a tree inside each module (average
  linkage), then a tree of the modules by their mean distance, as heatmaps with
  row groups do (for example ComplexHeatmap). Each module, and the grey
  features, is one branch, and `get_reduction_artifacts().feature_order` follows
  the leaves.
- With `store_similarity=True`, `plot_clustered_heatmap(reducer.get_reduction_artifacts())`
  draws `|r|` for `similarity="absolute"`, and `r` (azure to pink) for `"signed"` or
  `"positive"`, which use the sign.

---

## Comparison with R

The tests compare the medoids, the partitions and the objectives with R
`cluster::pam(diss = TRUE)` (variants "original" and "f_3") on stored reference
data, and the silhouette widths with R `silhouette()`. All results are equal.
The swap search uses FastPAM1 (Schubert and Rousseeuw 2019), which makes the
same swaps as the original PAM. On 1,000 features, the search over k = 2..30
takes a few seconds.
