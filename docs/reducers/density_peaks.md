# Density Peak Module Reducer (CDP)

`DensityPeakModuleReducer` groups correlated features by clustering by density
peaks (Rodriguez and Laio 2014). A centre is a feature with a high local
density and a large distance to any denser feature; each other feature joins
the module of its nearest denser feature. Each module gives one score: its
eigengene or its representative feature. The reducer stores the loadings, so
`transform` scores new patients with the training modules.

Wiwie et al. (2015) found CDP often among the best methods with ideal settings,
but its results varied when the silhouette chose the settings. Check the choice
with the decision graph and with `compute_module_stability`.

```python
from eigenradiomics import DensityPeakModuleReducer

reducer = DensityPeakModuleReducer()   # n_modules="auto": silhouette search over 2..30
scores_train = reducer.fit_transform(X_train)
fig = reducer.plot_decision_graph()    # rho against delta, with the centres marked

reducer.centers_            # module -> its density peak
reducer.rho_, reducer.delta_, reducer.gamma_
```

---

## How it works

1. The reducer checks the input, fills missing values (`missing_strategy`), and
   leaves out constant features, then computes S and D = 1 − S.
2. The density rho of each feature sums exp(−(d / dc)²) over the other features
   (Gaussian kernel), or counts the features closer than dc (cutoff kernel).
   With `dc="auto"`, dc is the `dc_quantile` (2%) of the off-diagonal distances.
3. The features are sorted by rho (for equal rho, by input order). delta is the
   distance to the nearest denser feature; the densest feature gets its largest
   distance.
4. The densest feature is always a centre; the other k − 1 centres have the
   highest gamma = rho × delta. In rank order, each other feature takes the
   module of its nearest denser feature.
5. With `n_modules="auto"`, the reducer keeps the k in `n_modules_range` with the
   highest mean silhouette. Small modules are grey; the modules get the names
   M1, M2, ... by decreasing size.

---

## Choose the parameters

| Parameter | Default | Guidance |
|-----------|---------|----------|
| `n_modules` | `"auto"` | Give an integer when the decision graph shows a clear gap. |
| `dc`, `dc_quantile` | `"auto"`, `0.02` | About 2% of the pairs closer than dc (Rodriguez and Laio). |
| `kernel` | `"gaussian"` | `"cutoff"` counts the neighbours; it gives more ties. |
| `correlation_method` | `"spearman"` | The correlation behind S. Use `"kendall"`, `"bicor"` or `"gaussian_rank"` when outliers can drive a correlation. See [Choose the correlation](index.md#choose-the-correlation). |
| `min_module_size` | `2` | A noise feature can become a centre; this makes its module grey. |

---

## Interpret the modules

- In the decision graph, the centres should stand apart at the top right.
- CDP has no tree: the heatmap and `plot_dendrogram()` use a tree inside each
  module and then a tree of the modules.
- The tests check a hand-computed example of seven points, both kernels, ties
  and the rule that each feature takes the module of its nearest denser feature.
