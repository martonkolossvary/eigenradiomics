# Probabilistic PCA Reducer

`PPCAReducer` fits probabilistic PCA (Tipping and Bishop 1999) by EM on the
observed values only (Ilin and Raiko 2010). The fit needs no imputation, and
`transform` scores a new patient from the features that it has. `impute` fills
the missing values with the reconstruction. On complete data, the components
span the leading PCA directions. With `noise="feature"`, the same EM fits
factor analysis with missing values; with `noise="block"`, a patient who lacks
a whole block (for example the PET features) still gets scores.

```python
from sklearn.pipeline import Pipeline

from eigenradiomics import PPCAReducer, RadiomicsPrepTransformer

pipe = Pipeline([
    ("prep", RadiomicsPrepTransformer().set_output(transform="pandas")),  # keeps NaN
    ("ppca", PPCAReducer(random_state=0)),
])
scores = pipe.fit_transform(X_train)        # rows with missing values get scores
filled = pipe.named_steps["ppca"].impute(pipe.named_steps["prep"].transform(X_new))
```

---

## How it works

1. `n_components="parallel"` chooses the number of components by Horn's
   parallel analysis on the pairwise correlations.
2. The model is x = W z + mu + e. The noise has one variance for all features
   (`noise="shared"`), one for each feature (`"feature"`: maximum-likelihood
   factor analysis, by the EM of Rubin and Thayer 1982), or one for each block
   (`"block"`, with `groups`). A noise variance stays at 0.005 times the
   variance of its feature or more, as in R `factanal`.
3. EM starts from the PCA of the mean-filled data. Each step uses only the
   observed values of each row; the log-likelihood never falls.
4. At the end, W turns to orthogonal columns sorted by variance, and each
   column has its largest abs(loading) positive.
5. `transform` gives the posterior mean of the scores from the observed
   features of each row; a row without values gets zero scores.

In a simulation with 15% missing values, the loadings matched the
complete-data loadings (Tucker congruence 0.994), and `impute` had less than
half the error of mean filling. With `noise="feature"` and complete data, the
uniquenesses equal R `factanal` within 1e-4 on the stored test data.

```python
# one noise variance per block: a patient without PET features still gets scores
blocks = {**dict.fromkeys(ct_features, "CT"), **dict.fromkeys(pet_features, "PET")}
ppca = PPCAReducer(n_components=3, noise="block", groups=blocks).fit(Z_train)
scores = ppca.transform(Z_new)     # a row without PET values uses the CT block
ppca.noise_variance_               # one value per feature, equal within a block
```

| Parameter | Default | Guidance |
|-----------|---------|----------|
| `n_components` | `"parallel"` | Must be below the number of features. |
| `noise` | `"shared"` | `"feature"` when the features differ in how much noise they carry; `"block"` for regions or modalities with their own noise level. |
| `groups` | None | For `noise="block"`: the block of each feature, by name, as in `MFAReducer`. |
| `tol`, `max_iter` | `1e-6`, `1000` | The relative change of the log-likelihood that stops EM. |
