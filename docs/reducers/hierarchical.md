# Hierarchical Module Reducer

`HierarchicalModuleReducer` groups correlated features into modules with a
hierarchical clustering tree. Each module gives one score: its eigengene (the
first principal component of the scaled module features) or its representative
feature. The reducer stores the loadings, so `transform` scores new patients
with the training modules.

Use it when you want modules as in WGCNA, but with a rule that is easy to
explain: features join while their similarity stays above a limit.

```python
from eigenradiomics import HierarchicalModuleReducer

reducer = HierarchicalModuleReducer(min_similarity=0.7)  # abs(Spearman r) of 0.7 or more
scores_train = reducer.fit_transform(X_train)
scores_test = reducer.transform(X_test)                  # no refit on new patients

reducer.get_module_sizes()   # {'M1': 24, 'M2': 17, ...}
reducer.representatives_     # module -> its most central feature
reducer.module_summary_      # size, representative, variance explained, mean similarity
```

---

## How it works

1. The reducer checks the input, fills missing values (`missing_strategy`), and
   leaves out constant features.
2. It computes the similarity S of each feature pair (`correlation_method`,
   `similarity`) and the distance D = 1 − S.
3. It builds the tree with `linkage_method` and cuts it:
    - `cut="height"`: groups join while their linkage similarity is at least
      `min_similarity`;
    - `cut="n_modules"`: the tree gives `n_modules` groups;
    - `cut="dynamic"`: the hybrid dynamic tree cut of R `cutreeHybrid`, as in
      WGCNA. It needs no height: it splits the branches by their shape, with
      `min_module_size` as the minimum module size and `deep_split` as the
      sensitivity.
4. A group smaller than `min_module_size` is unassigned ("grey"). With
   `cut="dynamic"`, a feature that the tree cut leaves out is also grey.
5. With `me_diss_threshold`, modules with close eigengenes merge.
6. The modules get the names M1, M2, ... by decreasing size.

---

## Choose the parameters

| Parameter | Default | Guidance |
|-----------|---------|----------|
| `cut` | `"height"` | `"height"` gives a rule that is easy to explain. `"dynamic"` adapts to the tree, so it needs no height. |
| `min_similarity` | `0.7` | For `cut="height"`. A higher value gives smaller and tighter modules. |
| `n_modules` | `None` | For `cut="n_modules"`: the number of groups, or `"auto"` for the number in `n_modules_range` (default 2 to 30) with the highest mean silhouette, the guideline of Wiwie et al. (2015). `selection_table_` shows the silhouette of each number. |
| `deep_split` | `2` | For `cut="dynamic"`: 0 to 4. A higher value gives more and smaller modules. |
| `pam_stage` | `True` | For `cut="dynamic"`: put each feature that the tree cut leaves out into the nearest module, if it is near enough (as R). Set it to False to keep these features grey. |
| `pam_respect_dendro` | `True` | For `cut="dynamic"` with the PAM stage: use only the modules on the feature's own branch of the tree, as R does by default. |
| `linkage_method` | `"average"` | `"average"` is a good default. `"complete"` gives tight modules. `"single"` can chain features into one large module. |
| `correlation_method` | `"spearman"` | The correlation behind S. Use `"kendall"`, `"bicor"` or `"gaussian_rank"` when outliers can drive a correlation. See [Choose the correlation](index.md#choose-the-correlation). |
| `similarity` | `"absolute"` | `"absolute"` keeps anti-correlated features in one module, because the sign of a radiomics feature is often arbitrary. `"signed"` and `"positive"` split them. |
| `min_module_size` | `2` | Raise it to keep only larger modules. |
| `summary` | `"eigengene"` | `"medoid"` scores each module by its z-scored representative feature, which is easy to report. |
| `representative_candidates` | `None` | Give, for example, the features with a good ICC, so that a reproducible feature represents each module. |

---

## Interpret the modules

- `get_module_assignments()` gives the features of each module.
- `get_feature_importances()` gives the loading of each feature in its module.
- `representatives_` gives the medoid of each module: the member with the
  lowest sum of distances to the other members.
- `module_summary_["variance_explained"]` gives the share of the module variance
  in the first eigengene. A high share means a tight module.
- `compute_module_membership(X, reducer=reducer)` gives the correlation of each
  feature with each module score (k_ME).
- With `store_similarity=True`, `plot_clustered_heatmap(reducer.get_reduction_artifacts())`
  draws the heatmap with the tree: `|r|` for `similarity="absolute"`, and `r` (azure to
  pink) for `"signed"` or `"positive"`, which use the sign (see
  [What the heatmap shows](../user_guide/clustered_heatmap.md#what-the-heatmap-shows)).
- `plot_dendrogram()` draws the tree with a module colour bar, in the module colours
  of the heatmap.

---

## Comparison with R

The tests compare the tree heights and the partitions with R `hclust` and
`cutree` (average, complete, single and McQuitty linkage) on stored reference
data. The partitions are equal. With `cut="dynamic"`, the modules and the grey
features equal those of R dynamicTreeCut `cutreeHybrid` (average linkage,
`deepSplit` 0 to 4, with and without the PAM stage, `pamRespectsDendro = FALSE`).
