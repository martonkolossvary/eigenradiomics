# Multiple Factor Analysis and Block-wise Reduction

Radiomic features come in blocks: families, image filters, regions (lesion
components, fat) or modalities. In a plain PCA, a block of 1,000 correlated
texture features outweighs 14 shape features. Two tools give each block its
due weight.

---

## Multiple factor analysis (`MFAReducer`)

Multiple factor analysis (Escofier and Pagès 1994) z-scores each feature (with
the population SD, as FactoMineR does), divides each block by the square root of
the first eigenvalue of its own PCA, and runs one PCA of all blocks. The first
eigenvalue of each weighted block is then 1, so no block can control the first
component alone.

```python
from eigenradiomics import MFAReducer

groups = catalog.frame.set_index("feature")["family_group"]   # or "config" for filters
mfa = MFAReducer(groups, n_components=5).fit(X_train)
scores = mfa.transform(X_train)        # columns mfa_0, mfa_1, ...
mfa.block_weights_                     # 1 / sqrt(first eigenvalue) of each block
mfa.block_contributions_               # the share (%) of each block in each component
mfa.correlations_                      # each feature against each component score
```

In a simulation with a block of 50 texture features and a block of 5 shape
features, the first PCA component was 99.9% texture; in MFA both blocks shaped
the first two components.

| Parameter | Default | Guidance |
|-----------|---------|----------|
| `groups` | None | The block of each feature, by name. Every feature needs a block. None gives one block: a PCA of the z-scored features. |
| `n_components` | `5` | At most the rank of the data. `"parallel"` chooses it by Horn's parallel analysis of the weighted blocks (the block weights stay as fitted). |

---

## One reducer for each block (`make_groupwise_reducer`)

`make_groupwise_reducer` fits one clone of any reducer to each block and puts
the scores side by side. It returns a scikit-learn `ColumnTransformer`, which
needs a DataFrame and drops the features that are in no block.

```python
from eigenradiomics import HierarchicalModuleReducer, make_groupwise_reducer

per_block = make_groupwise_reducer(HierarchicalModuleReducer(), groups)
scores = per_block.set_output(transform="pandas").fit_transform(X_train)
scores.columns        # Intensity__M1, ..., Texture__M1, ...
per_block.named_transformers_["Texture"].get_module_assignments()
```
