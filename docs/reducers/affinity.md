# Affinity Module Reducer (AP)

`AffinityModuleReducer` groups correlated features with affinity propagation
(Frey and Dueck 2007). The features pass messages until some of them become
exemplars, and each feature joins the module of its exemplar. Each module gives
one score: its eigengene or its representative feature. The reducer stores the
loadings, so `transform` scores new patients with the training modules.

Use it when you want each module to have a real feature at its centre and you
do not want to give the number of modules. Wiwie et al. (2015) found weaker
results for AP than for hierarchical clustering, PAM and transitivity
clustering, so compare it with them and check the modules with
`compute_module_stability`.

```python
from eigenradiomics import AffinityModuleReducer

reducer = AffinityModuleReducer(random_state=0)  # preference="auto": silhouette search
scores_train = reducer.fit_transform(X_train)
scores_test = reducer.transform(X_test)          # no refit on new patients

reducer.exemplars_          # module -> its exemplar feature
reducer.selection_table_    # the silhouette of each preference, and the chosen one
```

---

## How it works

1. The reducer checks the input, fills missing values (`missing_strategy`), and
   leaves out constant features.
2. It computes the similarity S of each feature pair (`correlation_method`,
   `similarity`) and the distance D = 1 − S.
3. scikit-learn `AffinityPropagation` runs on S with the preference p (the
   similarity of a feature to itself). A higher p gives more modules.
4. With `preference="auto"`, step 3 runs for each quantile in
   `preference_quantiles` (0.00 to 0.50) of the off-diagonal similarities, and
   the reducer keeps the value with the highest mean silhouette. A value that
   does not converge is skipped and recorded.
5. A module smaller than `min_module_size` is unassigned ("grey"). The modules
   get the names M1, M2, ... by decreasing size.

---

## Choose the parameters

| Parameter | Default | Guidance |
|-----------|---------|----------|
| `preference` | `"auto"` | A number on the scale of S, `"median"`, or `"auto"`. |
| `damping` | `0.9` | Raise it (up to 0.99) when the fit does not converge. |
| `max_iter`, `convergence_iter` | `1000`, `50` | As in scikit-learn. |
| `random_state` | `None` | Fix it for the same result on every run. |
| `correlation_method` | `"spearman"` | The correlation behind S. Use `"kendall"`, `"bicor"` or `"gaussian_rank"` when outliers can drive a correlation. See [Choose the correlation](index.md#choose-the-correlation). |
| `similarity` | `"absolute"` | `"absolute"` keeps anti-correlated features in one module. |

---

## Interpret the modules

- `exemplars_` gives the AP exemplar of each module.
- `selection_table_` shows the silhouette and the convergence of each preference.
- AP has no tree: the heatmap and `plot_dendrogram()` use a tree inside each
  module and then a tree of the modules, as for `MedoidModuleReducer`.
- With `store_similarity=True`, `plot_clustered_heatmap(reducer.get_reduction_artifacts())`
  draws `|r|` or `r` by the sign rule of the heatmap.
- scikit-learn's own default preference is the median of all similarities,
  also of the diagonal ones; this reducer uses the off-diagonal ones only.
