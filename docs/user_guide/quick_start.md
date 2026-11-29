# Quick Start

This guide gets you from a wide feature matrix to a reduced representation with
minimal setup.

## Install

```bash
pip install 'eigenradiomics[wgcna]'   # WGCNA backend included
```

See [Installation](installation.md) for the `combat` extra and development setup.

## Minimal example

```python
import pandas as pd
from sklearn.feature_selection import VarianceThreshold
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from eigenradiomics import WGCNAReducer

# X is a samples x features table.
X = pd.read_csv("radiomics_features.csv")

pipe = Pipeline(
    [
        ("impute", SimpleImputer(strategy="median")),
        ("var", VarianceThreshold(threshold=0.0)),
        ("scale", StandardScaler()),
        ("reduce", WGCNAReducer(soft_power="auto", min_module_size=30)),
    ]
)

Y = pipe.fit_transform(X)
print(Y.shape)   # (n_samples, n_modules)
```

The output `Y` is an \\(n \\times k\\) matrix with `k << m` and reducer-specific
output names such as `wgcna_blue`, `wgcna_brown`, ... (one per module). Upstream preprocessing stays in
the same pipeline.

!!! tip "Feature scale and WGCNA"
    WGCNA builds its network from correlations. It also standardizes the features
    of each module before it calculates the eigengene. Thus, a positive rescale
    or shift of a feature (for example, a change of units) does not change the
    WGCNA result. The `StandardScaler` step is not necessary for WGCNA, but PCA
    and most other reducers need it. Steps that change the shape of a
    distribution, such as winsorizing or Yeo-Johnson in
    [`RadiomicsPrepTransformer`](radiomics_preprocessing.md), do change the
    correlations.

!!! warning "Missing values"
    PyWGCNA can hang on `NaN`/`Inf`. Impute (e.g. `SimpleImputer`) **before** the
    reducer. A `VarianceThreshold` also removes constant columns that carry no
    signal. See [Troubleshooting](troubleshooting.md).

## Train / test pattern

The core use case is to fit on training data and later apply the same fitted
reducer to unseen samples — without recomputing the network, so no information
leaks from test to train.

```python
from sklearn.model_selection import train_test_split

X_train, X_test = train_test_split(X, test_size=0.2, random_state=42)

pipe.fit(X_train)
Y_train = pipe.transform(X_train)
Y_test = pipe.transform(X_test)
```

If you fit the reducer directly on a pandas DataFrame, later transforms must use
the same feature names in the same order. After upstream sklearn steps convert
the data to an ndarray, validation falls back to feature order. See
[Input Data Model](input_data_model.md).

## Inspect and visualize the fit

```python
reducer = pipe.named_steps["reduce"]

reducer.module_names_                   # module names, e.g. ['blue', 'brown', 'turquoise', ...]
reducer.get_module_sizes()              # {'blue': 35, 'brown': 31, 'turquoise': 38, ...}
reducer.get_module_assignments()        # module -> list of feature names
reducer.wgcna_get_soft_power_table()    # scale-free topology table (soft_power="auto")

fig = reducer.wgcna_plot_dendrogram(figsize=(11, 4))
fig.savefig("dendrogram.png", dpi=150)
```

The dendrogram shows how features cluster into modules (the colour bar):

![WGCNA feature dendrogram with module colour bar](../assets/figures/wgcna_dendrogram.png)

The module names are the R WGCNA colours: turquoise is the largest module, then
blue, brown, yellow and so on. The modules change with the data, so read the
names from `reducer.module_names_`. Do not type them in your code.

The figures draw the modules in the `module_palette` colours, so a name such as
"turquoise" does not match its colour. `rename_modules()` names the modules M1,
M2, ... by size for a figure; `colors="r"` draws the R colours.

These diagnostics make it easier to decide whether to keep the auto-selected
soft power or refit with an explicit value. See the
[WGCNA Reducer](../reducers/wgcna.md) guide for the full diagnostic set.

## Going further

- Load and align radiomics with clinical data → [Data Ingestion & Datasets](data_ingestion.md)
- Screen unreliable features → [Reproducibility](reproducibility.md)
- Check scanner/center effects → [Batch Effects](batch_effects.md)
- Tune the reducer inside model selection → [Pipelines & Grid Search](pipelines_and_grid_search.md)
