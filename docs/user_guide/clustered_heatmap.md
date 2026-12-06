# Clustered Heatmap

`plot_clustered_heatmap` draws a feature-by-feature **similarity heatmap** in the
order of a hierarchical clustering, with the tree and a module strip on the left,
optional **categorical strips** above, optional **numeric tracks** below, and an
optional **correlation panel** on the right. It is generic: bring any symmetric
matrix and, optionally, a module assignment, a linkage, an order and the
annotation tracks.

Each side answers a question: the **left** is *who?* (tree and module strip), the
**top** is *what kind?* (categorical strips), the **bottom** is *how much?*
(numeric tracks), the **right** is *related to what?* (correlations with clinical
variables), and the **centre** is the similarity itself.

![Clustered heatmap of 200 synthetic features](../assets/figures/clustered_heatmap.png)

## What the heatmap shows

Show the sign only when the method uses it:

- The method ignores the sign (an unsigned WGCNA network, or a module reducer
  with `similarity="absolute"`): show `|r|`. A matrix without negative values gets
  the sequential "lime glow" scale from 0 to 1.
- The method uses the sign (a signed or signed hybrid network, or
  `similarity="signed"` or `"positive"`): show `r`. A matrix with a negative value
  gets the diverging scale from -1 to 1 (azure to hot pink, with a black middle).

The scale follows the matrix, so a matrix that you bring works the same way.
Values beyond the limits widen them; `cmap`, `vmin` and `vmax` set them yourself.
A missing value (for example a pair without enough samples) gets the "No value"
colour, white, not the colour of 0. The topological overlap (TOM) and the
adjacency of WGCNA are expert displays: their values have no plain meaning.

## From a fitted reducer

The reducer supplies the tree, the modules and the order; the data supply the
correlation between the features:

```python
from eigenradiomics import HierarchicalModuleReducer, plot_clustered_heatmap

reducer = HierarchicalModuleReducer(cut="dynamic", similarity="absolute").fit(X)
artifacts = reducer.get_reduction_artifacts()
names = list(artifacts.feature_names)

fig = plot_clustered_heatmap(
    X[names].corr(method="spearman").abs(),   # |r|: the method ignores the sign
    linkage=artifacts.linkage,
    cluster_labels=artifacts.cluster_labels,
    colorbar_label="|Spearman r| between features",
    path="figure_2.pdf",
)
```

A `ReductionArtifacts` with a similarity matrix (`WGCNAReducer(store_tom=True)`
or `store_similarity=True`) can go in directly: `plot_clustered_heatmap(artifacts)`.
`HierarchicalModuleReducer` and `MedoidModuleReducer` then give `|r|` or `r` by the
rule above; `WGCNAReducer` gives its TOM. Every module reducer gives a tree: PAM,
which has none of its own, a tree inside each module and then a tree of the modules.

## Bring your own inputs

Pass any symmetric matrix and, optionally, the module of each feature, a SciPy
linkage, or an order:

```python
from scipy.cluster.hierarchy import linkage
from scipy.spatial.distance import squareform

z = linkage(squareform(1 - sim.to_numpy(), checks=False), method="average")
fig = plot_clustered_heatmap(sim, linkage=z, cluster_labels=labels)
```

Without `linkage`, the rows follow `cluster_labels` (or the given order); without
`cluster_labels`, there is no module strip, and the tree is grey.

## One matrix, or two in one heatmap

A dense heatmap, with hundreds of features, reads best with one matrix: draw
one figure for each matrix, and name the matrix in `colorbar_label`, for example
`"|Spearman r| at baseline"` in one figure and `"|Spearman r| of the changes"`
in the next. One matrix gives no "Heatmap halves" block.

`lower=` draws a second matrix of the same features below the diagonal, for
example the correlations at follow-up; the first matrix fills the diagonal and the
part above it. The heatmap has no text: a "Heatmap halves" block in the legend
names the two halves.

```python
fig = plot_clustered_heatmap(
    corr_baseline.abs(),
    lower=corr_follow_up.abs(),
    upper_label="Baseline", lower_label="Follow-up",
    linkage=artifacts.linkage, cluster_labels=artifacts.cluster_labels,
)
```

## Top strips

Pass categorical strips with `top`: a pandas Series (its name is the title) or a
`Strip` for an explicit title and colours. IBSI family groups get their family
colours (Intensity orchid, Shape or Morphology chartreuse, Texture mint), and an
IBSI family (glcm, histogram, ...) the colour of its group; every figure of the
package colours families this way. Up to
three other categories get the same three light colours; more categories get
further light colours that stay apart from the module colours. Above five
categories, a warning says that colour alone no longer separates them.

```python
from eigenradiomics import Strip

fig = plot_clustered_heatmap(
    sim, linkage=z, cluster_labels=labels,
    top=[family_group,                                   # a named Series
         Strip(region, title="Region", colors={"total": "#0072B2", "calcium": "#D55E00"})],
)
```

## Module composition

A per-feature family strip is hard to read when there are many features. The
module composition panel shows the same information per module: one stacked bar
for each module (the largest at the top, the unassigned features last) with the
share of each family, and the number of features at the end of the bar. Family
groups and IBSI families get the family-group colours, as in the top strip, and
the legend shows the groups. Each segment has an outline and a white gap to the
next one, and an IBSI family segment that is wide enough shows the family code
(GLCM, GLRLM, IH, IVH, ...). Other categories get the colour-blind-safe
Okabe-Ito colours, and explicit `colors=` always win:

```python
from eigenradiomics import plot_module_composition

groups = catalog.frame.set_index("feature")["family_group"]
fig = plot_module_composition(artifacts.cluster_labels, groups)
```

The legend of the groups has the title "Family group". Pass `ax=` to draw the
panel into an axes of your own figure, `shares=False` for numbers of features,
and `show_unassigned=False` to leave out the unassigned bar.

## Bottom tracks

Pass numeric tracks with `bottom`: a pandas Series or a `Bar`. By default, each
bar has the colour of its feature's module, and `reference` draws a dashed line.
The tick numbers are measured, so a track of any value range fits, and a title can
have more than one line.

A `FeatureAssociationResult` makes the two recommended tracks: the unsigned
`-log10 p` with the FDR cut, next to the aligned effect. The aligned effect is
`coef * sign(kME)`, the effect in the direction of the feature's module, so it
shows the direction; a signed `-log10 p` would mix the directions inside a module.

```python
from eigenradiomics import compute_module_membership

kme = compute_module_membership(X[names], reducer=reducer)
fig = plot_clustered_heatmap(
    X[names].corr(method="spearman").abs(),
    linkage=artifacts.linkage, cluster_labels=artifacts.cluster_labels,
    bottom=[
        result.bar("Adjusted", title=r"$-\log_{10}$ p"),                      # with the FDR cut
        result.bar("Adjusted", value="coef", align=kme, title="Aligned\neffect (SD)"),
    ],
)
```

`Bar(..., symmetric=True)` draws a signed track: a y axis symmetric about a zero
line, and the reference line on both sides.

`Bar(..., significant=...)` (True or False for each feature) makes a bar pale
where it is False: its own colour mixed with 72% white, also the grey bar of a
feature in no module. `result.bar(..., fade=True)` fills it with FDR < `alpha`.
The legend band then gets one block of the pale marks: its title says what pale
means, "Not significant" over "FDR ≥ 0.05" (from `fade_label`, split as
"Title (detail)"), with a line for each faded track and a full and a pale bar.

## Colour rows

`ColorRows` draws thin colour rows below the heatmap: one row of 2.5 mm for each
column of a features x rows frame, for example the signed −log10 p of several
comparisons, with the name of each row on the title line. A row takes far less
height than a bar track. `association_rows` builds the rows from several
association results: `sign(coef) * -log10 p` of one tier for each result, and a
pale cell where the FDR is `alpha` or more.

```python
from eigenradiomics import association_rows

rows = association_rows(
    {"Comparison A": res_a, "Comparison B": res_b, "Comparison C": res_c,
     "Comparison D": res_d, "Comparison E": res_e},
    "Adjusted", cap=10, align=kme,      # the aligned signed -log10 p, at most 10
)
fig = plot_clustered_heatmap(
    X[names].corr(method="spearman").abs(),
    linkage=artifacts.linkage, cluster_labels=artifacts.cluster_labels,
    colorbar_label="|Spearman r| at baseline",
    bottom=[res_a.bar("Adjusted", title=r"$-\log_{10}$ p", fade=True), rows],
)
```

- The rows have a scale of their own, `ROWS_CMAP`: lilac to gold with a black
  middle. The panel keeps azure to pink and the heatmap the lime glow, so that a
  reader does not take a row value for a correlation. Both arms have the same
  lightness at each step, and the two ends stay apart for normal vision and the
  three colour-vision deficiencies. `cmap` sets another scale.
- A pale cell is its colour mixed with 80% white. It keeps a fifth of its
  colour, so it is never white: on the black middle of the scale it is light
  grey. White is a missing value ("No value").
- The rows get their own colour bar in the legend band, with "No value" when
  the rows have a missing value. The scale is symmetric about zero; `cap`
  ends it, so that a larger value gets the end colour and the end tick reads
  "≥10". `vmin` and `vmax` set the limits yourself. The scales of all colour
  rows stand side by side, in the order of the tracks. Their pale cells get a
  line with the pale scale in the block of the pale marks.
- `label` is the title of the colour bar, and `subtitle` its second heading,
  for example the unit. Consecutive tracks with one title share it over their
  colour bars, and the subtitle of each scale gives its unit and its rows
  (`list_rows=False` leaves the rows out).
- `align` turns each cell to its module's direction, as `Bar` does. A row name
  follows the rules of a track title.
- Consecutive tracks of colour rows join into one block: no gap, one frame, one
  row pitch, and the same thin white line between all rows, with the row names
  evenly spaced. Each track keeps its own scale, colour bar and pale rule.
  `ColorRows(join=False)` keeps the 2 mm gap, for rows that show another kind of
  value; a bar track between two tracks of rows also keeps them apart.

## Right correlation panel

Pass a features x variables matrix with `right`, typically the correlations of the
features with clinical variables from `compute_clinical_correlations`. Clinical
variables are mixed types, so each one is encoded as a number and then correlated
by rank (Spearman by default):

```python
from eigenradiomics import CorrPanel, compute_clinical_correlations

corr = compute_clinical_correlations(X, clinical, min_pairs=20)
panel = CorrPanel(
    corr,
    groups={"Clinical": ["age", "sex", "bmi"], "Volumes": ["lesion_volume"]},
    align=kme,                       # each row in its module's direction
    label="Aligned Spearman r",
)
fig = plot_clustered_heatmap(sim, linkage=z, cluster_labels=labels, right=panel)
```

- `groups` puts the columns in titled groups with an empty column between them.
  Any number of groups works, also none or groups of one variable. A long title
  wraps or moves, so that titles never overlap or leave the figure.
- `align` turns each row to its module's direction: r times the sign of the
  feature's kME with its own module. Features in no module keep their own
  direction. In an unsigned network, a module then shows one main colour.
- Each variable takes 3 mm. When the panel would take more than 35% of the page,
  the columns get narrower (down to 2.4 mm), and a warning says when that is not
  enough.

## The page and the legend band

Every part has a fixed place in millimetres, and all text is 7 pt (the title 9 pt)
on every page. The heatmap is square; the tree takes 14% of its side, a bottom
track 11% (10 to 16 mm) and a colour row 2.5 mm. All row titles end on one
vertical line. Feature names (up to 40 features, when the rows are at least 7 pt
high) stand right of the heatmap and under the last track.

Two gaps hold the parts apart:

- 0.8 mm between the heatmap and the parts that annotate its rows or columns:
  the tree, the module strip and the top strips.
- 2 mm between two plots: the heatmap and the panel, the heatmap and the first
  bottom track, two bottom tracks (bars or colour rows), and under the title.

Three gaps differ on purpose: an empty panel column (one cell) parts two panel
groups, so that the panel keeps one grid; the feature names stand 1 mm from the
heatmap, as tick labels; and the legend band stands 3 mm (0.12 inch) under the
lowest text of the plots, as in every figure of the package.

`page=` sets the page:

| `page` | Width | Height |
|--------|-------|--------|
| `"full"` (default) | 180 mm | at most 170 mm |
| `"a4-text"` | 160 mm | at most 240 mm |
| `"one-and-half"` | 120 mm | at most 170 mm |
| `"a5-landscape"` | 210 mm | 148 mm (a fixed page) |
| a number | that width | no limit |
| `(width, height)` | that width | that height (a fixed page) |

Above the height limit, the heatmap gets smaller and the parts are centred across
the width. A saved file has exactly the page size, so the text sizes stay true in
print. Every figure of the package saves a PDF or EPS with its fonts embedded as
TrueType (Type 42), whatever `pdf.fonttype` you set: journals accept it, and the
text stays editable. 180 mm fits the full width of most journals (Nature 183 mm, Elsevier
190 mm, Radiology 178 mm).

All legends sit in one band at the bottom, from the left edge of the tree (or of
the row titles, when they reach further) to the right edge of the plots: the
heatmap scale, the heatmap halves, the modules, each top strip, the pale marks,
the scale of each set of colour rows and the panel scale. The band takes one
row: when the blocks do not fit, the colour bars get shorter (from 32 mm down to
18 mm, with fewer ticks on a short bar), and then the swatch blocks take fewer
columns. Only when one row cannot hold them at the smallest size, a second row
follows, and a warning says so. The blocks share the free room of the row
evenly; the scales of the colour rows stay together, 4 mm apart.

Every block has a bold title and an optional subtitle in normal weight:
`colorbar_label` and `colorbar_subtitle` for the heatmap scale, `module_label`
and `module_subtitle` for the modules, and `title`, `label` and `subtitle` on
`Strip`, `ColorRows` and `CorrPanel`. A title "Title (unit)" without a subtitle
splits into the title and the unit; a subtitle you give wins. In one row of the
band, all the titles end on one baseline and the subtitles start on the next
line, so that the bars and the swatches start at one height. A long title or
subtitle wraps, and a term between bars, such as `|Spearman r|`, stays whole. A
colour bar heading stands centred over its bar. The Module block lists the modules in natural order (M1, M2, ..., M10; R WGCNA colours
in R order) with the unassigned label last, and more than 12 entries end with
"+ k more".

## Colours

- **Modules**: without `cluster_colors`, every module gets a `module_palette`
  colour in name order (M1, M2, ..., M10; R WGCNA colour names in R order): the
  brand purple and magenta first, then colours that stay apart for normal vision
  and the three colour-vision deficiencies, and away from the heatmap colours and
  the family colours. The colours follow the names only, so a module gets the
  same colour in every figure of one fit: this heatmap, `plot_module_trait_heatmap`
  and `wgcna_plot_dendrogram` (for a signed heatmap, see below). Above 12 modules,
  a warning says that colour alone no longer separates them. The unassigned
  features are light grey.
- **R colour names**: the `WGCNAReducer` modules have R colour names (turquoise,
  blue, brown, ...). A name such as "turquoise" next to a purple swatch misleads
  the reader, so the figure gives a warning. `rename_modules` names the modules
  M1, M2, ... by size; `cluster_colors="r"` draws the R colours, to match R WGCNA
  figures.
- **Signed heatmaps**: the module colours keep away from the heatmap colours, so
  with the azure to pink scale, modules 3 and up get other colours than in the
  other figures. Pass `module_color_map(labels, heatmap=DIVERGING_CMAP)` to every
  figure (`cluster_colors=`, `module_colors=` or `colors=`), so that each module
  keeps one colour.
- **Tree**: a branch whose features are all in one module takes a darker line
  version of the module colour; branches that join modules are grey, and branches
  of unassigned features light grey.
- **Scales**: `SEQUENTIAL_CMAP`, `DIVERGING_CMAP` and `ROWS_CMAP` (also as
  colour lists, `SEQUENTIAL_COLORS`, `DIVERGING_COLORS` and `ROWS_COLORS`) are
  public in `eigenradiomics.plotting`, for other figures in the same style.

```python
from eigenradiomics import rename_modules

labels = rename_modules(artifacts.cluster_labels)  # turquoise -> M1, blue -> M2, ...
fig = plot_clustered_heatmap(sim, linkage=artifacts.linkage, cluster_labels=labels)
```

## Module edges and names

`show_module_edges=True` draws lines at the module edges across the heatmap, the
strips, the tracks and the panel (up to 12 modules), so that a reader can follow
a module from one part to the next. The heatmap and the panel keep thin white
lines on their dark cells. The top strips and the bottom tracks get strong lines:
0.8 pt, near black, with a thin white halo, so that they show on white, on pale
and dark bars, and on dark and light cells. `show_module_edges="through"` draws
each edge as one unbroken strong line instead, from the top strip, through the
heatmap and the gaps, down to the last bottom track; the panel and the module
strip keep their own lines.
`show_module_names=True` writes each module name at the centre of its longest run
on the module strip, when the name fits there.

## Key options

| Argument | Purpose |
|----------|---------|
| `similarity` | symmetric matrix or DataFrame, or a `ReductionArtifacts` |
| `cluster_labels` | the module of each feature: module strip, tree colours and order |
| `linkage` | SciPy linkage: the tree and the leaf order |
| `order` | an explicit feature order (instead of the linkage leaves) |
| `cluster_colors` | `{module: colour}`, or `"r"` for the R colours of R names (otherwise `module_palette` colours in name order) |
| `unassigned_label` | the label of the features in no module (default `"grey"`) |
| `top`, `bottom`, `right` | categorical strips, numeric tracks (bars or colour rows), correlation panel |
| `lower`, `upper_label`, `lower_label` | a second matrix below the diagonal, and the names of the halves |
| `cmap`, `vmin`, `vmax`, `below_cutoff_color` | the heatmap scale (by default from the sign of the matrix) |
| `colorbar_label`, `colorbar_subtitle`, `module_label`, `module_subtitle` | the titles and subtitles of the heatmap scale and the Module block |
| `page` | the page size (default `"full"`, 180 mm wide) |
| `show_dendrogram`, `show_cluster_strip`, `show_legend` | draw the tree, the module strip and the legend band |
| `show_module_edges`, `show_module_names` | module edge lines (`True` or `"parts"`, or `"through"`) and names on the strip |
| `labels` | `"auto"`, a list of names, or `None` |

See the [API reference](../api/plotting.md) for the full signature.
