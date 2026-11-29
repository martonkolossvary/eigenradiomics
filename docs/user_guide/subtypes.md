# Find Patient Subtypes

Feature modules group the features. Patient subtypes group the patients: for
example, lesions with a similar radiomic profile. This is a second, separate use
of clustering (Wiwie et al. 2015 compared the methods on both kinds of data).

Cluster the latent scores, not the raw features. Large blocks of correlated raw
features control a raw distance, and distances lose contrast in many dimensions.

```python
from eigenradiomics import (
    MedoidModuleReducer,
    SubtypeClusterer,
    describe_subtypes,
    subtype_batch_association,
    subtype_consensus,
    subtype_null_test,
)

reducer = MedoidModuleReducer().set_output(transform="pandas")
scores = reducer.fit_transform(X_train)   # one score per feature module
clusterer = SubtypeClusterer()            # PAM, n_clusters="auto": silhouette over k = 2..8
labels = clusterer.fit_predict(scores)
new_labels = clusterer.predict(reducer.transform(X_new))  # nearest centre, no refit

clusterer.selection_table_                # the silhouette of each k
clusterer.silhouette_samples_             # each patient: at or below 0 sits between subtypes
result, references = subtype_null_test(SubtypeClusterer(), scores)  # stronger than chance?
table, consensus = subtype_consensus(SubtypeClusterer(), scores)    # stable over subsamples?
drivers = describe_subtypes(X_train, labels)          # which features differ, with FDR
association, table = subtype_batch_association(labels, scanner)  # does a subtype follow the scanner?
```

---

## How it works

1. `SubtypeClusterer` z-scores each score column with the training mean and SD
   (`standardize=True`), so that each score has the same weight.
2. `method="pam"` (the default) runs partitioning around medoids, as R
   `cluster::pam`; the centre of each subtype is a real patient. `method="kmeans"`
   runs scikit-learn `KMeans`. `metric="correlation"` (PAM only) uses 1 − Pearson
   r between two patients.
3. With `n_clusters="auto"`, it keeps the k in `n_clusters_range` with the highest
   mean silhouette.
   `method="gmm"` fits a Gaussian mixture instead: `predict_proba` gives each
   patient a probability for each subtype, and the k with the lowest BIC wins.
   With `n_clusters_range=(1, 8)`, the BIC can also choose one group, that is,
   no subtypes.
4. `predict` z-scores new rows with the stored mean and SD and gives the subtype
   of the nearest centre, so new patients never change the old subtypes.
   `transform` gives the distance to each centre.

---

## Describe and check the subtypes

- `describe_subtypes(X, labels)` tests each feature for a difference between the
  subtypes: the Mann–Whitney U test with the rank-biserial correlation for two
  subtypes, and the Kruskal–Wallis test with epsilon-squared for more, plus the
  median in each subtype and the Benjamini–Hochberg FDR.
- `subtype_batch_association(labels, batch)` gives the chi-square test and
  Cramér's V of subtypes against a batch, for example the scanner. A V near 1
  means that a subtype follows the scanner, not the biology.
- `subtype_null_test(clusterer, scores)` asks whether the subtypes are stronger
  than in data without subtypes. A silhouette search always finds 2 or more
  clusters, also in noise. The test fits the same clusterer on reference data
  from one normal distribution with the mean and covariance of the scores (as
  SigClust, Liu et al. 2008), so the search for k is part of the reference. In
  one simulated normal cloud of 90 patients, the search found 8 "subtypes" with a
  mean silhouette of 0.26, and the test gave p = 0.23. A strongly skewed score
  can also beat the normal reference, so use the other checks as well.
- `silhouette_samples_` gives the silhouette of each patient. A patient at or
  below 0 is as close to another subtype as to its own. Report how many patients
  sit between subtypes.
- `subtype_consensus(clusterer, scores)` refits the clusterer on 100
  subsamples for each k (consensus clustering, Monti et al. 2003) and gives the
  consensus matrix and the PAC: the share of patient pairs that share a subtype
  in 10% to 90% of the subsamples (Şenbabaoğlu et al. 2014). A PAC near 0 means
  stable subtypes. On three clear simulated clusters, the PAC was 0.000 at
  k = 3; on noise, it stayed above 0.3 for every k. Stability is not
  existence, so use it together with the null test.
