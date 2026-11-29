# ICA Reducer

`ICAReducer` finds components with scores that are as independent as possible
(FastICA). Where PCA mixes two sources of variation, for example a scanner
effect and a biological process, ICA can keep them apart, if their scores are
not normally distributed.

```python
from eigenradiomics import ICAReducer

ica = ICAReducer(random_state=0).fit(Z_train)   # Z_train: z-scored features
scores = ica.transform(Z_train)                  # columns ica_0, ica_1, ... (unit variance)
ica.stability_      # one value for each component, from 0 to 1
```

---

## How it works

1. `n_components="parallel"` chooses the number of components by Horn's
   parallel analysis (see [factor analysis](factor_analysis.md)).
2. FastICA runs `n_runs` times on all rows, each run with its own random start,
   and `n_runs` times on bootstrap samples of the rows, as Icasso does
   (Himberg et al. 2004).
3. The stability of a component is the mean, over the bootstrap runs, of its
   best abs(Tucker congruence) with their components.
4. The reducer keeps the run on all rows with the highest mean stability. The
   components are sorted by the variance that they explain, and each has its
   largest abs(loading) positive.

---

## Read the stability

A component that every bootstrap sample finds has a stability near 1. In
simulations, a non-normal source scored 0.96 to 0.99, and two normal sources,
which can rotate into each other from sample to sample, scored 0.85 to 0.94.
Treat a component below about 0.95 with care: it depends on the sample.

| Parameter | Default | Guidance |
|-----------|---------|----------|
| `n_components` | `"parallel"` | Give an integer to fix the number of components. |
| `n_runs` | `20` | Runs on all rows, and also runs on bootstrap samples. |
| `max_iter`, `tol` | `1000`, `1e-4` | A run that does not converge gives one warning with a count. |
