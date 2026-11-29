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
)

reducer = MedoidModuleReducer().set_output(transform="pandas")
scores = reducer.fit_transform(X_train)   # one score per feature module
clusterer = SubtypeClusterer()            # PAM, n_clusters="auto": silhouette over k = 2..8
labels = clusterer.fit_predict(scores)
new_labels = clusterer.predict(reducer.transform(X_new))  # nearest centre, no refit

clusterer.selection_table_                # the silhouette of each k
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
- Check the subtypes over subsamples, as `compute_module_stability` does for the
  modules: a subtype that does not come back in most draws is not reliable.
