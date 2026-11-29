# Factor Analysis Reducer

`FactorAnalysisReducer` fits a maximum-likelihood factor model: x = W'z + mu + e.
The factors z are independent with unit variance, and each feature has a noise
variance of its own (its uniqueness). PCA puts all variance of a feature into
the components; factor analysis keeps the variance that a feature does not
share apart. A varimax rotation then makes each feature load on few factors, so
that a factor is easier to name. Radiomic factors often correlate (size moves
texture); the oblique promax rotation allows this.

```python
from sklearn.pipeline import Pipeline

from eigenradiomics import FactorAnalysisReducer, RadiomicsPrepTransformer

pipe = Pipeline([
    ("prep", RadiomicsPrepTransformer().set_output(transform="pandas")),   # z-scores
    ("factors", FactorAnalysisReducer(random_state=0)),   # parallel analysis, varimax
])
scores = pipe.fit_transform(X_train)          # columns fa_0, fa_1, ...
fa = pipe.named_steps["factors"]
fa.parallel_table_     # each eigenvalue against its 95% threshold
fa.noise_variance_     # the uniqueness of each feature
fa.get_reduction_artifacts().feature_importances   # loadings and the largest abs(loading)
```

---

## How it works

1. With `n_components="parallel"` (the default), Horn's parallel analysis
   chooses the number of factors: it keeps the leading eigenvalues of the
   feature correlation matrix that exceed the 95% quantile of the same
   eigenvalue in data with each feature shuffled on its own.
2. scikit-learn `FactorAnalysis` fits the loadings and the uniquenesses.
3. The rotation (`"varimax"`, `"quartimax"`, `"promax"` or None) turns the
   loadings. It changes neither the fit nor the uniquenesses. Promax is R's
   `promax` with m = 4: a varimax with Kaiser normalization, then a fit to the
   fourth power of its loadings. The loadings are then the pattern (the weight
   of each factor in a feature), and `factor_correlations_` holds the
   correlations of the factors.
4. The factors are sorted by their sum of squared loadings, and each factor has
   its largest abs(loading) positive.
5. `transform` gives the posterior mean of the factors of each row, with the
   factor correlations as their prior; `inverse_transform` gives Y W + mean.

On the stored test data, the uniquenesses and the varimax loadings equal R
`factanal` and `varimax(normalize = FALSE)` within 1e-4 and 1e-3. The promax
loadings and factor correlations equal R `promax` within 1e-3 (with a varimax
stop rule of 1e-12 in R instead of its default 1e-5).

---

## Choose the parameters

| Parameter | Default | Guidance |
|-----------|---------|----------|
| `n_components` | `"parallel"` | Give an integer to fix the number of factors. |
| `rotation` | `"varimax"` | `"varimax"` spreads the variance over the factors; `"quartimax"` favours one general factor; `"promax"` lets the factors correlate and gives simpler loadings; None keeps the unrotated fit. |
| `n_permutations` | `100` | The shuffled data sets of the parallel analysis. |
| `tol`, `max_iter` | `1e-8`, `10000` | The stop rule of the fit. |

Give z-scored features: the loadings are then on the scale of correlations.
Compare the factors of two fits with
[`compare_components`](../user_guide/downstream_analysis.md#compare-two-component-solutions).
