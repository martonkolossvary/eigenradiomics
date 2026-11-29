# Robust PCA Reducer

`RobustPCAReducer` fits spherical principal components (Locantore et al. 1999).
A few outlying patients, for example after a failed segmentation or with an
image artefact, can turn the axes of an ordinary PCA towards themselves.
Spherical PCA gives each patient the same weight, so the axes follow the bulk
of the patients.

```python
from eigenradiomics import RobustPCAReducer

robust = RobustPCAReducer(n_components=5).fit(X_train)
scores = robust.transform(X_new)     # columns robust_pca_0, robust_pca_1, ...
robust.explained_variance_           # the robust variance of each component
robust.center_, robust.scale_        # the spatial median and the MAD of each feature
robust.get_reduction_artifacts().feature_importances   # loadings and the largest abs(loading)
```

---

## How it works

1. Each feature is scaled by its MAD (median absolute deviation, times
   1.4826). A feature with a MAD of 0 (more than half of the patients share one
   value) is scaled by its SD; a constant feature keeps a scale of 1.
2. The centre is the spatial median: the point with the smallest sum of
   distances to the patients (Weiszfeld steps, as in R `rrcov`).
3. Each patient moves onto the unit sphere around the centre. A patient far
   away then pulls no more than a patient close by.
4. The axes are the principal axes of the patients on the sphere. The variance
   of a component is the squared MAD of the patients' projections on its axis,
   and the components are sorted by it. Each axis has its largest abs(loading)
   positive.
5. `transform` centres and scales a new patient with the training values and
   projects it onto the axes, without the sphere step. `inverse_transform`
   maps the scores back to the features.

On the stored test data, the centre, the scales, the loadings, the eigenvalues
and the scores equal R `rrcov::PcaLocantore(x, scale = TRUE, delta = 1e-8)`
within 1e-8. In a simulation where 5% of the patients lie far away in another
direction, the first PCA axis turned towards them; the robust axis stayed on
the main direction.

---

## Choose the parameters

| Parameter | Default | Guidance |
|-----------|---------|----------|
| `n_components` | None | None keeps all components, up to the rank of the data. |

The robust axes protect the components, not the outlying patients: they still
get extreme scores, which makes them easy to find. Use the robust correlations
(`"bicor"`, `"gaussian_rank"`) for the same protection in the feature modules.
ROBPCA (Hubert et al. 2005) is a stronger and larger robust method; it is not
in the package.
