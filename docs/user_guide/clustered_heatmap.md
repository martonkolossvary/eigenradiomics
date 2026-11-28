# Clustered Heatmap

`plot_clustered_heatmap` renders a feature-by-feature **similarity heatmap**
ordered by hierarchical clustering, with an aligned left dendrogram, a
per-feature cluster colour strip, optional **categorical annotation strips**
above it, optional **numeric annotation bars** below it, and an optional
**correlation panel** to its right. It is deliberately generic — bring your own
similarity matrix and, optionally, a cluster assignment, linkage, ordering, and
annotation tracks — so it works for a WGCNA TOM or any other symmetric
similarity.

The figure has a memorable, fixed grammar — **each side answers a question**:
the **left** is *who?* (dendrogram + module strip), the **top** is *what kind?*
(categorical strips), the **bottom** is *how much?* (numeric bars), the
**right** is *related to what?* (feature × clinical correlations), and the
**centre** is the similarity itself.

## From a fitted reducer

Any reducer that produces [reduction artifacts](../reducers/index.md#reduction-artifacts)
feeds the heatmap directly:

```python
from eigenradiomics import WGCNAReducer, plot_clustered_heatmap

reducer = WGCNAReducer(soft_power="auto", min_module_size=20, store_tom=True).fit(X)
fig = plot_clustered_heatmap(
    reducer.get_reduction_artifacts(),   # similarity (TOM), linkage, cluster labels, order
    cmap="magma",
    vmin=0.0,
    vmax=1.0,
    below_cutoff_color="#050505",
    colorbar_label="Topological overlap",
)
fig.savefig("wgcna_tom.png", dpi=150)
```

![WGCNA TOM heatmap with dendrogram and module colour strip](../assets/figures/clustered_heatmap.png)

`store_tom=True` is required so the TOM similarity is available in the artifacts.

## Bring your own inputs

You don't need a reducer — pass any symmetric matrix and, optionally, a
per-feature cluster assignment, a SciPy linkage, and/or an explicit order:

```python
from scipy.cluster.hierarchy import linkage
from scipy.spatial.distance import squareform
from eigenradiomics import plot_clustered_heatmap

# `sim` is an (n, n) DataFrame of |correlation|, TOM, kernel similarity, ...
z = linkage(squareform(1 - sim.to_numpy(), checks=False), method="average")

fig = plot_clustered_heatmap(
    sim,
    linkage=z,                # left dendrogram + leaf ordering
    cluster_labels=labels,    # per-feature module/cluster -> left colour strip
)
```

If you omit `linkage`, rows are ordered by `cluster_labels` (or left as given);
omit `cluster_labels` and the colour strip is dropped.

## Signed correlation matrices

A signed matrix (for example Spearman r with `cmap="RdBu_r", vmin=-1, vmax=1`)
has two display options:

- `lower=` draws a second square matrix of the same features below the
  diagonal, for example the correlations of the change, with the main matrix
  above it. `upper_label` and `lower_label` name the two halves.
- `flip=` takes a sign (+1 or -1) for each feature, for example the sign of its
  kME. It multiplies the rows and the columns by these signs, so each module
  block shows one sign. A black mark in a thin column left of the heatmap marks
  each flipped feature. NaN and 0 keep the sign. The right panel and the bottom
  bars keep their own signs.

```python
fig = plot_clustered_heatmap(
    corr_baseline,                       # above the diagonal
    lower=corr_change,                   # below the diagonal
    upper_label="Baseline", lower_label="Change",
    flip=np.sign(kme_own_module),        # one sign in each module block
    linkage=artifacts.linkage, cluster_labels=artifacts.cluster_labels,
    cmap="RdBu_r", vmin=-1, vmax=1,
)
```

## Top annotation strips

Pass up to a few categorical strips via `top`. Each is a per-feature `pandas`
Series (its name becomes the strip title), or a `Strip` for explicit control of
the title and colours. Each strip gets the package's eight-colour
**`EIGEN_VIBRANT`** palette (override with `colors=`) and a titled block in the
stacked right-edge legend:

```python
from eigenradiomics import plot_clustered_heatmap, Strip

fig = plot_clustered_heatmap(
    reducer.get_reduction_artifacts(),
    top=[
        family,                                   # a named Series -> auto Strip
        Strip(region, title="Region",            # explicit control
              colors={"total": "#0072B2", "calcium": "#D55E00"}),
    ],
)
```

The cluster (module) strip on the left also gets a "Module" legend. Set
`show_legend=False` to drop the legend column.

## Module composition

A per-feature family strip is hard to read when there are many features. The
module composition panel shows the same information per module: one stacked bar
for each module (the largest at the top, the unassigned features last) with the
share of each family, and the number of features at the end of the bar. Its
default colours are the colour-blind-safe Okabe-Ito colours:

```python
from eigenradiomics import plot_module_composition

artifacts = reducer.get_reduction_artifacts()
families = catalog.frame.set_index("feature")["family"]
fig = plot_module_composition(artifacts.cluster_labels, families.rename("Family"))
```

Pass `ax=` to draw the panel into an axes of your own figure, `shares=False` for
numbers of features, and `show_unassigned=False` to leave out the unassigned bar.

## Bottom annotation bars

Pass numeric per-feature tracks via `bottom` — a `pandas` Series (its name
becomes the track title) or a `Bar` for explicit control. Each bar is aligned to
the heatmap columns; by default bars are **coloured by module** (matching the
left cluster strip), and you can draw a dashed `reference` line (e.g. the
significance threshold −log10(0.05)). The shared feature tick labels move to the
bottom-most bar:

```python
import numpy as np
from eigenradiomics import plot_clustered_heatmap, Bar

fig = plot_clustered_heatmap(
    reducer.get_reduction_artifacts(),
    bottom=[
        neglog_p,                                       # a named Series -> auto Bar
        Bar(effect_size, title="Effect", color="0.3"), # explicit title / fixed colour
        Bar(neglog_p, title="-log10 p",
            reference=float(-np.log10(0.05))),          # dashed significance line
    ],
)
```

Set `color="by_module"` (the default) to tint each bar by its feature's module,
or pass any Matplotlib colour to use a single fixed colour for the whole track.

`Bar(..., symmetric=True)` draws a signed track: the y axis is symmetric about a
zero line, and the `reference` line is drawn on both sides. A signed Manhattan
track shows `sign(effect) * -log10 p` with the FDR cut; a
`FeatureAssociationResult` makes it in one call:

```python
signed = result.bar("Adjusted", value="signed_neg_log10_p", reference="fdr", symmetric=True)
fig = plot_clustered_heatmap(artifacts, bottom=[signed])
```

`reference="fdr"` is the `-log10` of the largest p-value with an FDR below
`alpha` (default 0.05); with no such feature, there is no line.

## Right correlation panel

Pass a features × variables correlation matrix via `right` to add a panel on the
right — typically *features vs clinical variables* — with its own **diverging**
colourbar (`RdBu_r`, centred at 0). Each row aligns with the heatmap's features;
the columns are the variables.

`compute_clinical_correlations` sources this matrix for you. Clinical variables
are mixed types, so each is numerically encoded (`encode_clinical_series`:
numeric → binary/ordinal tokens → alphabetical ordinal) and then correlated by
rank (Spearman by default):

```python
from eigenradiomics import compute_clinical_correlations, plot_clustered_heatmap

corr = compute_clinical_correlations(
    X,                                  # samples × features (or a RadiomicsDataset)
    clinical,                           # samples × variables (str/binary/continuous)
    method="spearman",
    min_pairs=20,                       # drop variables with too few / no-variance values
)
fig = plot_clustered_heatmap(reducer.get_reduction_artifacts(), right=corr)
```

With a `RadiomicsDataset`, name the metadata columns to pull directly from it:

```python
corr = compute_clinical_correlations(dataset, ["age", "ldl", "sex", "stage"])
```

For explicit control of the colourmap, limits, or colourbar label, wrap it in a
`CorrPanel`:

```python
from eigenradiomics import CorrPanel

fig = plot_clustered_heatmap(
    artifacts,
    right=CorrPanel(corr, cmap="RdBu_r", vmin=-1, vmax=1, label="Spearman r"),
)
```

To group the columns and mark the significant cells, get the p-values and the
Benjamini-Hochberg FDR (over the whole table) with `return_p=True`. Each group
gets a gap and a title, and a dot marks each cell with an FDR below `alpha`:

```python
result = compute_clinical_correlations(X, clinical, min_pairs=20, return_p=True)
panel = CorrPanel(
    result["r"],
    groups={"Clinical": ["age", "ldl", "sex"], "Volumes": ["plaque_volume"]},
    fdr=result["p_fdr"],
    alpha=0.05,
)
fig = plot_clustered_heatmap(artifacts, right=panel)
```

## Accessibility

The continuous colour maps are chosen to stay legible for colourblind readers
and in greyscale:

- **Similarity (`magma`)** — a perceptually-uniform sequential map whose
  luminance increases monotonically, so magnitude reads correctly even in
  greyscale.
- **Correlation (`RdBu_r`)** — a diverging map centred on a near-neutral grey at
  zero, using red↔blue (not red↔green); the two ends remain clearly separable
  under deuteranopia, so the *sign* of a correlation is never lost.
- **Categories (modules / strips)** — the package's eight-colour
  **`EIGEN_VIBRANT`** palette (indigo, rose, teal, amber, emerald, sky blue,
  violet, slate). This palette is not a published colourblind-safe set. For a
  colourblind-safe set, pass explicit `colors=` / `cluster_colors=`, for example
  the Okabe-Ito colours.
- **WGCNA modules** — module labels that are all R WGCNA colours (the
  `WGCNAReducer` modules, such as turquoise and blue) get these colours, so each
  name matches its colour. These colours are not colourblind-safe either; pass
  `cluster_colors=` for another set.

Two compact colourbars sit in the bottom corners (similarity bottom-left,
correlation bottom-right) to keep the central matrix uncluttered.

!!! warning "Beyond eight categories"
    With more than eight categories a strip falls back to Matplotlib's `tab20`,
    which is **not** colourblind-safe, and a warning says so. Prefer ≤ 8
    categories, or pass explicit `colors=` / `cluster_colors=`, for example from
    `eigenradiomics.plotting.OKABE_ITO`.

## Module edges and names

`show_module_edges=True` draws thin lines at the module edges across the
heatmap, the strips, the bottom tracks and the right panel, so a reader can
follow a module from one panel to the next. `show_module_names=True` writes
each module name at the centre of its longest run on the module strip (in white
or black, for contrast), when the name fits there; the unassigned label gets no
name.

```python
fig = plot_clustered_heatmap(artifacts, show_module_edges=True, show_module_names=True)
```

## Final size for a journal

`width_mm=` draws the figure at its final width, for example 180 mm for a
full-width figure. The heatmap is square, all text is 7 pt or more, the
dendrogram lines are thin enough for many features, and a saved file has exactly
this width (it is not cropped), so the text sizes stay true in print:

```python
fig = plot_clustered_heatmap(artifacts, right=panel, bottom=[signed], width_mm=180,
                             path="figure_2.pdf")
```

In every mode, the grid starts right below the title, and the colourbars are
compact.

## Key options

| Argument | Purpose |
|----------|---------|
| `similarity` | symmetric matrix / DataFrame, or a `ReductionArtifacts` |
| `cluster_labels` | per-feature label → colour strip and default ordering |
| `linkage` | SciPy linkage → dendrogram and leaf ordering |
| `order` | explicit feature ordering (overrides the linkage leaves) |
| `cluster_colors` | `{label: colour}` (otherwise the R colours of WGCNA module names, else the `EIGEN_VIBRANT` palette) |
| `unassigned_label` | the label of the features in no module (default `"grey"`); the Module legend lists the modules from the largest to the smallest, and this label last |
| `top` | categorical strips above the heatmap (Series or `Strip`) |
| `bottom` | numeric bars below the heatmap (Series or `Bar`) |
| `right` | feature × variable correlation panel (DataFrame or `CorrPanel`) |
| `width_mm` | final width in mm: square heatmap, text of 7 pt or more, no cropping on save |
| `cmap`, `vmin`, `vmax`, `below_cutoff_color` | similarity colour scaling |
| `show_dendrogram`, `show_cluster_strip`, `show_legend` | toggle the side panels / legend |
| `labels` | `"auto"`, an explicit list, or `None` |

See the [API reference](../api/plotting.md) for the full signature.
