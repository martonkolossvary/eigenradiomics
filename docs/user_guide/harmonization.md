# Harmonize Batch Effects (ComBat)

Once [batch-effect diagnostics](batch_effects.md) show a real, non-biological
center/scanner effect, `ComBatHarmonizer` removes it. Unlike running ComBat on a
whole cohort, the harmonizer estimates the correction on the **training** data and
replays it on new data, so it is **leakage-safe** inside a `Pipeline` and
cross-validation.

!!! note "Optional dependency"
    `ComBatHarmonizer` builds on [`inmoose`](https://inmoose.readthedocs.io/).
    Install it with the `combat` extra: `pip install "eigenradiomics[combat]"`.

## Basic usage

`batch` is per-sample batch labels (e.g. scanner/center); features that are
constant in the training data are passed through unchanged.

```python
from eigenradiomics import ComBatHarmonizer

harmonizer = ComBatHarmonizer()
X_train_h = harmonizer.fit_transform(X_train, batch=batch_train)
X_test_h = harmonizer.transform(X_test, batch=batch_test)   # corrected with train parameters
```

Samples whose batch was **seen during `fit`** are corrected with the stored
per-batch parameters. A batch unseen at fit is, by default, passed through with a
warning (`on_unseen_batch="error"` to raise instead). A `reference_batch` is left
unchanged.

## Preserving biological signal (covariates)

Pass `covariates` — a **numeric** model matrix (encode categoricals first, e.g.
with [`encode_clinical_series`](downstream_analysis.md)) — to protect biological
variation from being removed along with the batch effect:

```python
import pandas as pd

covariates = pd.DataFrame({"is_tumour": tumour_flag.astype(float)})
harmonizer.fit(X_train, batch=batch_train, covariates=covariates_train)
```

## In a leakage-safe Pipeline

`batch` (and `covariates`) are sample-aligned metadata, not features. Use
scikit-learn [metadata routing](https://scikit-learn.org/stable/metadata_routing.html)
so they flow through a `Pipeline` and cross-validation, with the correction fit
per training fold:

```python
import sklearn
from sklearn.pipeline import Pipeline
from eigenradiomics import ComBatHarmonizer, RadiomicsPrepTransformer, WGCNAReducer

sklearn.set_config(enable_metadata_routing=True)

harmonizer = ComBatHarmonizer()
harmonizer.set_fit_request(batch=True).set_transform_request(batch=True)

pipe = Pipeline([
    ("prep", RadiomicsPrepTransformer().set_output(transform="pandas")),
    ("harmonize", harmonizer),
    ("reduce", WGCNAReducer(soft_power="auto", min_module_size=20)),
])
pipe.fit(X_train, batch=batch_train)        # batch routed to the harmonizer's fit
```

## Remove known covariates and unwanted variation

`ComBatHarmonizer` needs batch labels. `CovariateAdjuster` removes the linear
effect of continuous or encoded covariates instead, for example the log volume,
the tube voltage or the slice thickness. Many radiomic features follow the size
of the region, and modules then describe the size instead of the biology.

```python
import sklearn
from sklearn.pipeline import Pipeline
from eigenradiomics import CovariateAdjuster, HierarchicalModuleReducer

sklearn.set_config(enable_metadata_routing=True)

adjuster = CovariateAdjuster().set_fit_request(covariates=True).set_transform_request(covariates=True)
pipe = Pipeline([("adjust", adjuster), ("modules", HierarchicalModuleReducer())])
pipe.fit(X_train, covariates=covariates_train)        # for example log volume and kVp
scores_new = pipe.transform(X_new, covariates=covariates_new)
```

Each feature keeps its training mean and its units. With
`control_features=[...]`, the adjuster also removes unwanted variation (RUV-2,
Gagnon-Bartsch and Speed 2012): name features that carry no biology, for
example the features of a reference region that only follow the scanner. Their
leading principal components (`n_control_factors`) join the covariates. A
covariate that moves with the biology also removes biology, so compare the
modules with and without the adjustment
([`compare_modules`](downstream_analysis.md#compare-two-module-solutions)).

## Diagnose, then correct

ComBat correction should follow evidence, not be applied by default — see the
[Best Practices](best_practices.md#qc-choices). The typical loop is:

```mermaid
flowchart LR
    D[compute_batch_effects<br/>diagnose] --> Q{real, non-biological<br/>batch effect?}
    Q -- yes --> H[ComBatHarmonizer<br/>correct leakage-safely]
    Q -- no --> K[leave features as-is]
```
