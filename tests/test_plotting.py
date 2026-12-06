"""Tests for plot_clustered_heatmap and the module figures."""

from __future__ import annotations

import warnings
from dataclasses import replace

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pytest  # noqa: E402
from matplotlib.colors import Normalize, to_hex, to_rgba  # noqa: E402
from scipy.cluster.hierarchy import leaves_list, linkage  # noqa: E402
from scipy.spatial.distance import squareform  # noqa: E402

from eigenradiomics import (  # noqa: E402
    Bar,
    ColorRows,
    CorrPanel,
    ReductionArtifacts,
    Strip,
    module_color_map,
    module_palette,
    plot_batch_distributions,
    plot_clustered_heatmap,
    plot_eigengene_profiles,
    plot_hub_significance,
    plot_module_composition,
    plot_module_trait_heatmap,
    rename_modules,
)
from eigenradiomics._colors import (  # noqa: E402
    BAR_FADE,
    DIVERGING_CMAP,
    NO_VALUE_COLOR,
    ROW_FADE,
    ROWS_CMAP,
    line_color,
    pale,
)
from eigenradiomics._r_colors import STANDARD_COLORS  # noqa: E402
from eigenradiomics.plotting import _PALE_NEUTRAL, _module_color_map, _module_keys  # noqa: E402


def _values(n: int) -> np.ndarray:
    """Deterministic numeric values for bottom-bar tests."""
    return np.linspace(0.0, 3.0, n)


def _blocks(n_per: int = 10, n_blocks: int = 3):
    """Block-structured similarity matrix, its linkage, and per-feature labels."""
    n = n_per * n_blocks
    sim = np.full((n, n), 0.05)
    labels = []
    for b in range(n_blocks):
        start = b * n_per
        sim[start : start + n_per, start : start + n_per] = 0.85
        labels += [f"block{b}"] * n_per
    np.fill_diagonal(sim, 1.0)
    sim = (sim + sim.T) / 2
    names = [f"f{i}" for i in range(n)]
    df = pd.DataFrame(sim, index=names, columns=names)
    z = linkage(squareform(1.0 - sim, checks=False), method="average")
    return df, z, pd.Series(labels, index=names)


def _legend_titles(fig: plt.Figure) -> list[str]:
    """The titles of the legend blocks (bold 7 pt), in order."""
    return [
        t.get_text() for t in fig.texts if t.get_fontweight() == "bold" and t.get_fontsize() == 7
    ]


def _legend_entries(fig: plt.Figure, title: str) -> list[str]:
    """The entries of the legend block with this title."""
    texts = fig.texts
    start = [
        i for i, t in enumerate(texts) if t.get_text() == title and t.get_fontweight() == "bold"
    ]
    if not start:
        raise AssertionError(f"no legend titled {title!r}")
    entries = []
    for t in texts[start[0] + 1 :]:
        if t.get_fontweight() == "bold":
            break
        entries.append(t.get_text())
    return entries


def _image_axes(fig: plt.Figure, shape: tuple[int, ...]) -> list[plt.Axes]:
    """The axes whose first image has this shape."""
    return [
        ax
        for ax in fig.axes
        if ax.images and ax.images[0].get_array().shape[: len(shape)] == shape
    ]


def _corr_axes(fig: plt.Figure, n_rows: int) -> plt.Axes:
    """The axes of the right panel: its image has one row per feature and several columns."""
    for ax in fig.axes:
        for image in ax.images:
            shape = image.get_array().shape
            if shape[0] == n_rows and len(shape) == 2 and 1 < shape[1] < n_rows:
                return ax
    raise AssertionError("no right panel")


def _track_axes(fig: plt.Figure) -> list[plt.Axes]:
    """The axes of the bottom tracks, from the top."""
    return [ax for ax in fig.axes if ax.containers]


# ---- core behaviour ------------------------------------------------------


def test_raw_array_minimal():
    df, _, _ = _blocks()
    fig = plot_clustered_heatmap(df.to_numpy())  # identity order, no tree/strip
    assert len(fig.axes) == 2  # heatmap + its scale in the legend band
    assert _legend_titles(fig) == ["Similarity"]
    plt.close(fig)


def test_dataframe_with_linkage_and_labels():
    df, z, lab = _blocks()
    colors = {"block0": "#d62728", "block1": "#2ca02c", "block2": "#1f77b4"}
    fig = plot_clustered_heatmap(
        df,
        linkage=z,
        cluster_labels=list(lab),
        cluster_colors=colors,
        below_cutoff_color="black",
        vmin=0.1,
        vmax=1.0,
        labels=list(df.index),
        title="t",
    )
    assert len(fig.axes) == 4  # heatmap, tree, module strip, heatmap scale
    image = fig.axes[0].images[0]
    assert image.get_clim() == (0.1, 1.0)
    assert to_hex(image.cmap.get_under()) == "#000000"
    assert _legend_entries(fig, "Module") == ["block0", "block1", "block2"]
    strip = _image_axes(fig, (30, 1))[0]
    drawn = {to_hex(c) for c in np.asarray(strip.images[0].get_array()).reshape(-1, 4)}
    assert drawn == set(colors.values())
    plt.close(fig)


def test_from_artifacts():
    df, z, lab = _blocks()
    order = [df.index[i] for i in leaves_list(z)]
    art = ReductionArtifacts(
        feature_names=np.asarray(df.index),
        similarity=df,
        linkage=z,
        cluster_labels=lab,
        feature_order=np.asarray(order),
    )
    fig = plot_clustered_heatmap(art)  # everything filled from the artifacts
    assert len(fig.axes) == 4
    plt.close(fig)


def _palette(n: int) -> list[str]:
    """The first n module colours, as to_hex gives them."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return [color.lower() for color in module_palette(n)]


def _no_name_warning(draw) -> plt.Figure:
    """Draw, and check that no warning asks to rename the modules."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        fig = draw()
    assert not [w for w in caught if "rename_modules" in str(w.message)]
    return fig


def test_r_module_names_get_the_palette_colours_in_r_order_by_default():
    df, _, lab = _blocks()
    labels = lab.map({"block0": "green", "block1": "turquoise", "block2": "grey"})
    with pytest.warns(UserWarning, match="rename_modules"):
        fig = plot_clustered_heatmap(df, cluster_labels=labels)
    strip = _image_axes(fig, (30, 1))[0]
    drawn = [to_hex(c) for c in np.asarray(strip.images[0].get_array()).reshape(-1, 4)]
    first, second = _palette(2)
    rows = labels.sort_values(kind="stable")  # the row order without a tree
    assert drawn == rows.map({"turquoise": first, "green": second, "grey": "#dddddd"}).tolist()
    plt.close(fig)


def test_one_colour_rule_for_any_label_set():
    grey, p = "#DDDDDD", module_palette(3)
    # gaps in the R order after close modules merge, with and without the grey module
    gaps = _module_color_map(["green", "grey", "turquoise", "brown"], None, "grey")
    assert gaps == {"turquoise": p[0], "brown": p[1], "green": p[2], "grey": grey}
    assert _module_color_map(["green", "turquoise", "brown"], None, "grey") == {
        "turquoise": p[0], "brown": p[1], "green": p[2],
    }  # fmt: skip
    # R names past the standard list come after it
    repeats = _module_color_map(["turquoise.1", "blue", "turquoise"], None, "grey")
    assert repeats == {"turquoise": p[0], "blue": p[1], "turquoise.1": p[2]}
    # R names with other labels: natural order for all; a missing label has no colour
    mixed = _module_color_map(["turquoise", "M10", np.nan, "M2", "grey"], None, "grey")
    assert mixed == {"M2": p[0], "M10": p[1], "turquoise": p[2], "grey": grey}
    # explicit colours win; "r" gives the R names their R colours, other names the palette
    explicit = _module_color_map(["turquoise", "grey", "M1"], {"turquoise": "#000000"}, "grey")
    assert explicit == {"turquoise": "#000000", "grey": grey, "M1": "lightgrey"}
    r_colors = _module_color_map(["turquoise", "grey", "M1"], "r", "grey")
    assert r_colors == {"turquoise": "#40E0D0", "grey": "#BEBEBE", "M1": p[0]}
    with pytest.warns(UserWarning, match="20 modules"):
        many = _module_color_map(list(STANDARD_COLORS[:20]), None, "grey")
    assert len(set(many.values())) == 20 and many["turquoise"] == p[0]
    with pytest.raises(ValueError, match="mapping, 'r' or None"):
        _module_color_map(["M1"], "R", "grey")


def test_module_color_map_shares_the_colours_of_a_signed_heatmap():
    """A signed heatmap keeps the module colours off its scale; the map shares them."""
    df, _, lab = _blocks(n_blocks=4)
    signed = df.copy()
    signed.iloc[0, -1] = signed.iloc[-1, 0] = -0.5  # a negative value: the diverging scale
    labels = lab.str.replace("block", "M").map({"M0": "M1", "M1": "M2", "M2": "M3", "M3": "M4"})
    fig = plot_clustered_heatmap(signed, cluster_labels=labels)
    strip = _image_axes(fig, (40, 1))[0]
    drawn = [to_hex(c) for c in np.asarray(strip.images[0].get_array()).reshape(-1, 4)]
    plt.close(fig)
    shared = module_color_map(labels, heatmap=DIVERGING_CMAP)
    assert drawn == [shared[m].lower() for m in labels.sort_values(kind="stable")]
    assert list(shared.values()) != module_palette(4)  # other colours from the third module on
    table = pd.DataFrame(0.1, index=["M1", "M2", "M3", "M4"], columns=["t"])
    fig = plot_module_trait_heatmap({"r": table, "p_fdr": table}, module_colors=shared)
    assert _swatches(fig) == [shared[m].lower() for m in ["M1", "M2", "M3", "M4"]]
    plt.close(fig)


def test_rename_modules_names_by_size_with_ties_by_the_first_feature():
    labels = pd.Series(["b", "b", "a", "a", "c", "grey", "c", "c", np.nan], name="module")
    renamed = rename_modules(labels)
    assert renamed.tolist()[:8] == ["M2", "M2", "M3", "M3", "M1", "grey", "M1", "M1"]
    assert pd.isna(renamed.iloc[8]) and renamed.index.equals(labels.index)
    other = rename_modules(list(labels[:8]), unassigned_name="not assigned", prefix="module ")
    assert other.tolist() == [
        "module 2", "module 2", "module 3", "module 3", "module 1", "not assigned", "module 1",
        "module 1",
    ]  # fmt: skip


def test_the_name_warning_only_when_a_colour_name_gets_another_colour():
    df, _, lab = _blocks()
    r_names = lab.map({"block0": "turquoise", "block1": "blue", "block2": "grey"})
    renamed = rename_modules(r_names)
    fig = _no_name_warning(lambda: plot_clustered_heatmap(df, cluster_labels=renamed))
    assert _legend_entries(fig, "Module") == ["M1", "M2", "grey"]
    strip = _image_axes(fig, (30, 1))[0]
    drawn = {to_hex(c) for c in np.asarray(strip.images[0].get_array()).reshape(-1, 4)}
    assert drawn == {*_palette(2), "#dddddd"}  # M1 and M2 keep the colours of turquoise and blue
    plt.close(fig)
    for colors in ("r", {"turquoise": "#000000"}):
        fig = _no_name_warning(
            lambda colors=colors: plot_clustered_heatmap(
                df, cluster_labels=r_names, cluster_colors=colors
            )
        )
        plt.close(fig)


def test_r_option_draws_r_module_names_in_their_r_colours():
    """cluster_colors="r" draws the R WGCNA colour names as R draws them."""
    df, _, lab = _blocks()
    names = {"block0": "turquoise", "block1": "green", "block2": "grey"}
    fig = plot_clustered_heatmap(df, cluster_labels=lab.map(names), cluster_colors="r")
    strips = _image_axes(fig, (30, 1))
    drawn = {
        tuple(np.round(rgba, 6))
        for rgba in np.asarray(strips[0].images[0].get_array()).reshape(-1, 4)
    }
    expected = {tuple(np.round(to_rgba(c), 6)) for c in ("#40E0D0", "#00FF00", "#BEBEBE")}
    assert drawn == expected  # R "green" is #00FF00, and R "grey" is #BEBEBE
    assert _legend_entries(fig, "Module") == ["turquoise", "green", "grey"]  # R order, grey last
    plt.close(fig)


def test_module_legend_is_in_natural_order_with_unassigned_last():
    names = [f"f{i}" for i in range(14)]
    sim = pd.DataFrame(np.eye(14), index=names, columns=names)
    lab = pd.Series(["M10"] * 2 + ["none"] * 3 + ["M2"] * 4 + ["M1"] * 5, index=names)
    fig = plot_clustered_heatmap(sim, cluster_labels=lab, order=names, unassigned_label="none")
    assert _legend_entries(fig, "Module") == ["M1", "M2", "M10", "none"]
    strip = np.asarray(_image_axes(fig, (14, 1))[0].images[0].get_array()).reshape(-1, 4)
    assert to_hex(strip[-1]) == "#7b2cbf"  # the largest module gets the first palette colour
    assert to_hex(strip[2]) == "#dddddd"  # the unassigned features are light grey
    plt.close(fig)


def test_many_modules_end_the_legend_with_more_and_keep_unassigned():
    names = [f"f{i}" for i in range(42)]
    sim = pd.DataFrame(np.eye(42), index=names, columns=names)
    lab = pd.Series([f"M{i + 1}" for i in range(40)] + ["grey", "grey"], index=names)
    with pytest.warns(UserWarning, match="40 modules"):
        fig = plot_clustered_heatmap(sim, cluster_labels=lab, order=names, show_module_edges=True)
    entries = _legend_entries(fig, "Module")
    assert entries == [*(f"M{i}" for i in range(1, 11)), "+ 30 more", "grey"]
    assert not [
        line for line in fig.axes[0].get_lines() if line.get_linewidth() == 0.4
    ]  # no edges
    plt.close(fig)


def test_scale_follows_the_sign_of_the_matrix():
    df, z, _ = _blocks()
    fig = plot_clustered_heatmap(df, linkage=z)
    image = fig.axes[0].images[0]
    assert image.cmap.name.startswith("eigen_sequential") and image.get_clim() == (0.0, 1.0)
    plt.close(fig)
    signed = df.copy()
    signed.iloc[0, 1] = signed.iloc[1, 0] = -0.4
    fig = plot_clustered_heatmap(signed, linkage=z, colorbar_label="r")
    image = fig.axes[0].images[0]
    assert image.cmap.name.startswith("eigen_diverging") and image.get_clim() == (-1.0, 1.0)
    plt.close(fig)
    wide = df * 3.0  # values above 1 widen the scale
    fig = plot_clustered_heatmap(wide, cmap="viridis")
    assert fig.axes[0].images[0].get_clim() == (0.0, 3.0)
    assert fig.axes[0].images[0].cmap.name.startswith("viridis")
    plt.close(fig)


def test_missing_values_get_the_no_value_colour():
    df, z, lab = _blocks()
    df.iloc[0, 5] = df.iloc[5, 0] = np.nan
    corr = pd.DataFrame(0.2, index=df.index, columns=["a", "b"])
    corr.iloc[3, 1] = np.nan
    fig = plot_clustered_heatmap(
        df, linkage=z, cluster_labels=lab, right=CorrPanel(corr, label="r")
    )
    assert to_hex(fig.axes[0].images[0].cmap.get_bad()) == "#ffffff"
    assert to_hex(_corr_axes(fig, 30).images[0].cmap.get_bad()) == "#ffffff"
    assert _legend_entries(fig, "Similarity")[-1] == "No value"
    assert _legend_entries(fig, "r") == ["No value"]
    plt.close(fig)


def test_tree_branches_take_the_module_colours():
    df, z, lab = _blocks()
    lab = lab.replace({"block2": "grey"})
    colors = {"block0": "#C6A848", "block1": "#2794FB", "grey": "#DDDDDD"}
    fig = plot_clustered_heatmap(df, linkage=z, cluster_labels=lab, cluster_colors=colors)
    tree = [ax for ax in fig.axes if ax.collections and not ax.images][0]
    drawn = {to_hex(c) for collection in tree.collections for c in collection.get_colors()}
    expected = {line_color("#C6A848"), line_color("#2794FB"), "#b0b0b0", "#8c8c8c"}
    assert drawn == expected  # module branches, unassigned branches and joining branches
    plt.close(fig)
    fig = plot_clustered_heatmap(df, linkage=z)  # no modules: a grey tree, no strip, no legend
    tree = [ax for ax in fig.axes if ax.collections and not ax.images][0]
    assert {to_hex(c) for collection in tree.collections for c in collection.get_colors()} == {
        "#555555"
    }
    assert not _image_axes(fig, (30, 1)) and "Module" not in _legend_titles(fig)
    plt.close(fig)


def test_corr_panel_groups_get_gaps_and_titles_but_no_dots():
    df, z, lab = _blocks()
    rng = np.random.default_rng(0)
    corr = pd.DataFrame(rng.uniform(-1, 1, (30, 4)), index=df.index, columns=list("abcd"))
    panel = CorrPanel(corr, groups={"Clinical": ["b", "a"], "Empty": [], "Change": ["d"]})
    fig = plot_clustered_heatmap(df, linkage=z, cluster_labels=lab, right=panel)
    ax = _corr_axes(fig, 30)
    assert ax.images[0].get_array().shape == (30, 4)  # b, a, a gap, d
    assert [t.get_text() for t in ax.get_xticklabels()] == ["b", "a", "d"]
    texts = [t.get_text() for t in fig.texts]
    assert "Clinical" in texts and "Change" in texts and "Empty" not in texts
    assert not ax.collections  # no significance dots
    gap = [p for p in ax.patches if to_hex(p.get_facecolor()) == "#ffffff"]
    assert len(gap) == 1 and gap[0].get_x() == pytest.approx(1.5)  # the empty column
    plt.close(fig)


def test_align_turns_rows_and_bars_to_the_module_direction():
    df, z, lab = _blocks()
    lab = lab.replace({"block2": "grey"})
    names = list(df.index)
    order = [names[i] for i in leaves_list(z)]
    rng = np.random.default_rng(1)
    kme = pd.DataFrame(rng.uniform(-1, 1, (30, 2)), index=names, columns=["block0", "block1"])
    corr = pd.DataFrame(rng.uniform(-1, 1, (30, 2)), index=names, columns=["a", "b"])
    effect = pd.Series(rng.normal(size=30), index=names)
    own = pd.Series([kme.at[f, m] if m in kme else np.nan for f, m in lab.items()], index=names)
    sign = np.where(own.reindex(order) < 0, -1.0, 1.0)  # grey features keep their direction
    for align in (kme, own):
        fig = plot_clustered_heatmap(
            df, linkage=z, cluster_labels=lab, right=CorrPanel(corr, align=align),
            bottom=[Bar(effect, title="Aligned effect", align=align)],
        )  # fmt: skip
        shown = np.asarray(_corr_axes(fig, 30).images[0].get_array())
        np.testing.assert_allclose(shown, corr.reindex(order).to_numpy() * sign[:, None])
        heights = [patch.get_height() for patch in _track_axes(fig)[0].patches]
        np.testing.assert_allclose(heights, effect.reindex(order).to_numpy() * sign)
        assert "Aligned correlation" in _legend_titles(fig)
        plt.close(fig)
    assert (sign < 0).any() and (sign > 0).any()
    fig = plot_clustered_heatmap(
        df,
        linkage=z,
        cluster_labels=lab,
        right=CorrPanel(corr, align=kme, label="Aligned Spearman r"),
    )
    assert "Aligned Spearman r" in _legend_titles(fig)
    plt.close(fig)
    with pytest.raises(ValueError, match="needs cluster_labels"):
        plot_clustered_heatmap(df, linkage=z, right=CorrPanel(corr, align=kme))


@pytest.mark.parametrize(
    ("groups", "message"),
    [({"G": ["a", "zz"]}, "unknown columns"), ({"G": ["a"], "H": ["a"]}, "more than once")],
)
def test_corr_panel_group_errors(groups, message):
    df, z, lab = _blocks()
    corr = pd.DataFrame(0.0, index=df.index, columns=["a", "b"])
    with pytest.raises(ValueError, match=message):
        plot_clustered_heatmap(df, right=CorrPanel(corr, groups=groups))


def test_a_narrow_page_narrows_the_panel_cells_and_warns():
    df, z, lab = _blocks()
    corr = pd.DataFrame(0.1, index=df.index, columns=[f"v{i}" for i in range(20)])
    fig = plot_clustered_heatmap(df, linkage=z, right=corr, page="a4-text")  # 20 x 2.8 mm
    width = fig.get_size_inches()[0] * 25.4
    panel = _corr_axes(fig, 30).get_position().width * width
    assert panel == pytest.approx(0.35 * 160, rel=1e-6)
    plt.close(fig)
    with pytest.warns(UserWarning, match="right panel has 20 columns"):
        fig = plot_clustered_heatmap(df, linkage=z, right=corr, page="one-and-half")
    assert _corr_axes(fig, 30).get_position().width * 120 == pytest.approx(20 * 2.4, rel=1e-6)
    plt.close(fig)


@pytest.mark.parametrize(
    ("page", "size"),
    [
        ("full", (180, None)),
        ("a5-landscape", (210, 148)),
        ((200, 150), (200, 150)),
        (130, (130, None)),
    ],
)
def test_pages_set_the_width_and_save_at_this_size(tmp_path, page, size):
    from PIL import Image

    df, z, lab = _blocks()
    fig = plot_clustered_heatmap(
        df, linkage=z, cluster_labels=lab, page=page, path=tmp_path / "f.png", dpi=100
    )
    width, height = fig.get_size_inches() * 25.4
    if size[1] is not None:  # a fixed page keeps its size
        assert (width, height) == pytest.approx(size)
    else:  # at most the page width: as wide as the parts under a height limit
        assert width <= size[0] + 0.01
    assert abs(Image.open(tmp_path / "f.png").size[0] - width / 25.4 * 100) < 1  # not cropped
    plt.close(fig)


@pytest.mark.parametrize("page", ["letter", (50, 100), (100, 30)])
def test_page_errors(page):
    df, _, _ = _blocks()
    with pytest.raises(ValueError, match="page"):
        plot_clustered_heatmap(df, page=page)


def _composition_case():
    names = [f"f{i}" for i in range(10)]
    labels = pd.Series(["b"] * 3 + ["a"] * 5 + ["grey"] * 2, index=names)
    families = pd.Series(list("xyyxxxyzxy"), index=names, name="Family")
    return labels, families


def test_family_strips_composition_and_synteny_use_the_group_colours():
    from matplotlib.patches import Rectangle

    from eigenradiomics.plotting import plot_reproducibility_synteny

    group = {"#ee84e6", "#c9ca15", "#5fecd4"}
    df, _, lab = _blocks()
    families = pd.Series(["glcm", "histogram", "morphology"] * 10, index=df.index, name="Family")
    fig = plot_clustered_heatmap(df, cluster_labels=lab, top=[families])
    strip = _image_axes(fig, (1, 30))[0]
    assert {to_hex(c) for c in np.asarray(strip.images[0].get_array()).reshape(-1, 4)} == group
    assert _legend_entries(fig, "Family") == ["histogram", "morphology", "glcm"]  # group order
    plt.close(fig)

    labels, _ = _composition_case()
    groups = ["Texture", "Shape", "Intensity", "Texture", None, "Intensity", "Texture"]
    groups = pd.Series([*groups, "Shape", "Texture", "Texture"], index=labels.index, name="Group")
    fig = plot_module_composition(labels, groups)
    legend = fig.axes[0].get_legend()
    assert [t.get_text() for t in legend.get_texts()] == [
        "Intensity",
        "Shape",
        "Texture",
        "unknown",
    ]
    colours = [to_hex(h.get_facecolor()) for h in legend.legend_handles]
    assert colours == ["#ee84e6", "#c9ca15", "#5fecd4", "#dddddd"]
    plt.close(fig)

    features = [f"f{i}" for i in range(9)]
    repro = pd.DataFrame({"feature": features, "icc": np.linspace(0.4, 0.95, 9)})
    family = ["intensity"] * 3 + ["glcm"] * 3 + ["glrlm"] * 3
    fig = plot_reproducibility_synteny(
        repro, catalog=pd.DataFrame({"feature": features, "family": family})
    )
    ribbons = [
        p
        for ax in fig.axes
        for p in ax.patches
        if isinstance(p, Rectangle) and p.get_width() == 0.03
    ]
    assert ribbons and {to_hex(p.get_facecolor()) for p in ribbons} == {"#ee84e6", "#5fecd4"}
    assert {to_hex(p.get_edgecolor()) for p in ribbons} == {"#ffffff"}  # families stay apart
    plt.close(fig)


def test_module_composition_draws_the_shares_largest_module_first():
    from eigenradiomics._colors import outline_color

    labels, families = _composition_case()
    fig = plot_module_composition(labels, families)
    ax = fig.axes[0]
    assert [t.get_text() for t in ax.get_yticklabels()] == ["a", "b", "grey"]
    widths = [round(p.get_width(), 6) for p in ax.patches]
    # x (5 features), then y (4), then z (1): a segment for each module with the
    # category, narrower by the white gap of 0.006 between two segments
    shares = [0.6, 0.333333, 0.5, 0.2, 0.666667, 0.5, 0.2]
    assert widths == pytest.approx([share - 0.006 for share in shares], abs=1e-6)
    assert ax.patches[0].get_facecolor() == to_rgba("#E69F00")  # Okabe-Ito orange
    assert to_hex(ax.patches[0].get_edgecolor()) == to_hex(outline_color("#E69F00"))
    assert [t.get_text() for t in ax.get_legend().get_texts()] == ["x", "y", "z"]
    assert ax.get_legend().get_title().get_text() == "Family"  # x, y, z: the name of the series
    assert [t.get_text() for t in ax.texts] == [" 5", " 3", " 2"]
    plt.close(fig)


def test_module_composition_of_families_shows_the_groups_and_the_family_codes():
    names = [f"f{i}" for i in range(40)]
    labels = pd.Series(["M1"] * 30 + ["M2"] * 10, index=names)
    families = ["glcm"] * 14 + ["histogram"] * 10 + ["ngtdm"] + ["morphology"] * 5
    families = pd.Series(families + ["glrlm"] * 10, index=names, name="Family")
    fig = plot_module_composition(labels, families, figsize=(6.0, 1.6))
    ax = fig.axes[0]
    legend = ax.get_legend()
    assert legend.get_title().get_text() == "Family group"  # not the name of the series
    assert [t.get_text() for t in legend.get_texts()] == ["Intensity", "Morphology", "Texture"]
    assert [to_hex(h.get_facecolor()) for h in legend.legend_handles] == [
        "#ee84e6",
        "#c9ca15",
        "#5fecd4",
    ]
    codes = {t.get_text(): t for t in ax.texts if not t.get_text().startswith(" ")}
    assert sorted(codes) == ["GLCM", "GLRLM", "IH", "MORPH"]  # 1 of 30 (NGTDM): too narrow
    assert {t.get_fontsize() for t in codes.values()} == {7.0}  # never under 7 pt
    plt.close(fig)
    fig = plot_module_composition(labels, families, colors={"glcm": "red"})
    legend = fig.axes[0].get_legend()  # explicit colours win: the categories, not the groups
    assert "glcm" in [t.get_text() for t in legend.get_texts()]
    plt.close(fig)


def test_module_composition_counts_into_a_given_axes_without_unassigned():
    labels, families = _composition_case()
    fig, ax = plt.subplots()
    out = plot_module_composition(labels, families, ax=ax, shares=False, show_unassigned=False)
    assert out is fig
    assert [t.get_text() for t in ax.get_yticklabels()] == ["a", "b"]
    gap = 0.006 * 5  # the white gap: 0.6% of the longest bar (5 features)
    assert [p.get_width() for p in ax.patches][:2] == pytest.approx([3.0 - gap, 1.0 - gap])
    plt.close(fig)
    with pytest.raises(ValueError, match="no module"):
        plot_module_composition(labels.iloc[8:], families, show_unassigned=False)


def test_many_categories_warn():
    names = [f"f{i}" for i in range(9)]
    labels = pd.Series(["a"] * 9, index=names)
    families = pd.Series([f"fam{i}" for i in range(9)], index=names)
    with pytest.warns(UserWarning, match="tab20"):
        fig = plot_module_composition(labels, families)
    plt.close(fig)
    sim = pd.DataFrame(np.eye(9), index=names, columns=names)
    with pytest.warns(UserWarning, match="9 categories"):
        fig = plot_clustered_heatmap(sim, top=[families])
    plt.close(fig)


def _signed_case(n: int = 6):
    names = [f"f{i}" for i in range(n)]
    rng = np.random.default_rng(3)
    raw = rng.uniform(-1, 1, (n, n))
    upper = pd.DataFrame((raw + raw.T) / 2, index=names, columns=names)
    np.fill_diagonal(upper.values, 1.0)
    raw = rng.uniform(-1, 1, (n, n))
    lower = pd.DataFrame((raw + raw.T) / 2, index=names, columns=names)
    return names, upper, lower


def test_lower_matrix_fills_the_part_below_the_diagonal():
    names, upper, lower = _signed_case()
    order = names[::-1]
    fig = plot_clustered_heatmap(
        upper, order=order, lower=lower, upper_label="Baseline", lower_label="Change"
    )
    shown = np.asarray(fig.axes[0].images[0].get_array())
    u, low = upper.loc[order, order].to_numpy(), lower.loc[order, order].to_numpy()
    below = np.tril(np.ones((6, 6), dtype=bool), k=-1)
    np.testing.assert_array_equal(shown[below], low[below])
    np.testing.assert_array_equal(shown[~below], u[~below])
    assert not fig.axes[0].texts  # no text on the heatmap
    assert _legend_entries(fig, "Heatmap halves") == ["Baseline", "Change"]
    plt.close(fig)
    # An array follows the order of the similarity matrix; the halves get default names.
    fig = plot_clustered_heatmap(upper, order=order, lower=lower.to_numpy())
    np.testing.assert_array_equal(np.asarray(fig.axes[0].images[0].get_array())[below], low[below])
    assert _legend_entries(fig, "Heatmap halves") == ["Upper", "Lower"]
    plt.close(fig)
    fig = plot_clustered_heatmap(
        upper, order=order, upper_label="Baseline", colorbar_label="|Spearman r| at baseline"
    )
    assert _legend_titles(fig) == ["|Spearman r| at baseline"]  # one matrix: no halves block
    plt.close(fig)


@pytest.mark.parametrize(
    ("lower", "message"),
    [(np.zeros((5, 5)), "shape"), (pd.DataFrame(np.zeros((2, 2))), "lacks")],
)
def test_lower_matrix_errors(lower, message):
    names, upper, _ = _signed_case()
    with pytest.raises(ValueError, match=message):
        plot_clustered_heatmap(upper, lower=lower)


def test_symmetric_bar_draws_the_cut_on_both_sides():
    df, z, lab = _blocks()
    values = pd.Series(np.linspace(-3.0, 2.0, 30), index=df.index)
    bars = [
        Bar(values, title="signed", reference=1.3, symmetric=True),
        Bar(values.abs(), title="p"),
    ]
    fig = plot_clustered_heatmap(df, linkage=z, cluster_labels=lab, bottom=bars)
    ax, plain = _track_axes(fig)
    low, high = ax.get_ylim()
    assert low == pytest.approx(-high) and high == pytest.approx(3.15)
    levels = sorted(round(line.get_ydata()[0], 6) for line in ax.get_lines())
    assert levels == [-1.3, 0.0, 1.3]
    ticks = [t for t in ax.get_yticks() if low <= t <= high]
    assert len(ticks) >= 3 and 0.0 in ticks
    assert [t.get_text() for t in ax.get_yticklabels()][0].startswith("−")
    assert len([t for t in plain.get_yticks() if 0 <= t <= plain.get_ylim()[1]]) >= 3
    assert {"signed", "p"} <= {t.get_text() for t in fig.texts}
    plt.close(fig)


def test_text_is_7_pt_and_the_heatmap_is_square():
    from matplotlib.text import Text

    df, z, lab = _blocks()
    corr = pd.DataFrame(0.3, index=df.index, columns=["Age", "Lab A", "Change: lesion volume"])
    fig = plot_clustered_heatmap(
        df, linkage=z, cluster_labels=lab, top=[Strip(lab.rename("Family group"))],
        bottom=[Bar(pd.Series(_values(30), index=df.index), title="-log10 p\n(Model 3)")],
        right=CorrPanel(corr, groups={"Clinical": ["Age", "Lab A"], "Change": [corr.columns[2]]}),
        title="A title",
    )  # fmt: skip
    width, height = fig.get_size_inches()
    heat = fig.axes[0].get_position()
    assert heat.width * width == pytest.approx(heat.height * height, rel=1e-6)
    sizes = {
        t.get_fontsize() for t in fig.findobj(Text) if t.get_visible() and t.get_text().strip()
    }
    assert sizes == {7.0, 9.0}  # the title is 9 pt, the figure title of the type scale
    plt.close(fig)


def test_module_edges_cross_every_panel_and_names_sit_on_the_strip():
    df, z, lab = _blocks()
    lab = lab.replace({"block2": "grey"})
    order = list(df.index)  # blocks in order: edges after rows 9 and 19
    corr = pd.DataFrame(0.1, index=df.index, columns=["a", "b"])
    fig = plot_clustered_heatmap(
        df, order=order, cluster_labels=lab, top=[lab.rename("top")],
        bottom=[Bar(pd.Series(_values(30), index=df.index), title="bar")], right=corr,
        show_module_edges=True, show_module_names=True,
    )  # fmt: skip

    def levels(ax, horizontal):
        lines = [line for line in ax.get_lines() if line.get_linewidth() in (0.4, 0.8)]
        data = [line.get_ydata() if horizontal else line.get_xdata() for line in lines]
        return sorted(float(d[0]) for d in data if d[0] == d[-1])

    heat = fig.axes[0]
    assert levels(heat, True) == [9.5, 19.5] and levels(heat, False) == [9.5, 19.5]
    assert {line.get_color() for line in heat.get_lines()} == {"white"}  # on dark cells
    assert levels(_track_axes(fig)[0], False) == [9.5, 19.5]
    assert levels(_corr_axes(fig, 30), True) == [9.5, 19.5]
    strip = _image_axes(fig, (30, 1))[0]
    assert levels(strip, True) == [9.5, 19.5]
    assert [t.get_text() for t in strip.texts] == ["block0", "block1"]  # not "grey"
    plt.close(fig)


def test_runs_keep_missing_labels_apart():
    from eigenradiomics.plotting import _runs

    runs = _runs(["a", "a", np.nan, np.nan, "b", "a"])
    assert [(start, stop) for _, start, stop in runs] == [(0, 2), (2, 4), (4, 5), (5, 6)]
    assert runs[0][0] == "a" and pd.isna(runs[1][0]) and runs[2][0] == "b" and runs[3][0] == "a"


def _associations():
    modules = ["blue", "turquoise", "grey"]
    traits = ["Age", "Lab A"]
    r = pd.DataFrame([[0.36, -0.0004], [-0.45, np.nan], [0.1, 0.2]], index=modules, columns=traits)
    p_fdr = pd.DataFrame(
        [[0.01, 0.9], [0.001, np.nan], [0.5, 0.04]], index=modules, columns=traits
    )
    return {"r": r, "p": p_fdr, "p_fdr": p_fdr}


def _swatches(fig: plt.Figure) -> list[str]:
    return [to_hex(line.get_markerfacecolor()) for line in fig.axes[0].get_lines()]


def test_module_trait_heatmap_prints_r_and_boxes_the_significant_cells():
    from matplotlib.patches import Rectangle

    with pytest.warns(UserWarning, match="module_colors='r'"):
        fig = plot_module_trait_heatmap(_associations())
    ax = fig.axes[0]
    cells = {t.get_text(): t.get_fontweight() for t in ax.texts}
    assert cells == {
        "0.36": "bold",
        "0.00": "normal",
        "\u22120.45": "bold",
        "0.10": "normal",
        "0.20": "bold",
    }  # fmt: skip  (the true minus sign, as the ticks)
    boxes = [p for p in ax.patches if isinstance(p, Rectangle) and not p.get_fill()]
    swatches = [line for line in ax.get_lines() if line.get_marker() == "s"]
    assert len(boxes) == 3
    assert len(swatches) == 3
    first, second = _palette(2)
    assert _swatches(fig) == [second, first, "#dddddd"]  # blue, turquoise (R order), grey
    assert [t.get_text() for t in ax.get_yticklabels()] == ["blue", "turquoise", "grey"]
    plt.close(fig)


def test_module_trait_rows_with_a_score_prefix_find_their_modules():
    assoc = {key: frame.rename(index="wgcna_{}".format) for key, frame in _associations().items()}
    with pytest.warns(UserWarning, match="rename_modules"):
        fig = plot_module_trait_heatmap(assoc)
    first, second = _palette(2)
    assert _swatches(fig) == [second, first, "#dddddd"]  # as without the prefix
    plt.close(fig)
    by_name = {"blue": "#000000", "wgcna_turquoise": "#ffffff"}  # by module or by row name
    fig = plot_module_trait_heatmap(assoc, module_colors=by_name)
    assert _swatches(fig) == ["#000000", "#ffffff", "#dddddd"]
    plt.close(fig)
    fig = plot_module_trait_heatmap(assoc, module_colors="r")
    assert _swatches(fig) == ["#0000ff", "#40e0d0", "#bebebe"]
    plt.close(fig)


def test_module_keys_read_prefixes_component_numbers_and_r_eigengene_names():
    components = ["wgcna_turquoise_0", "wgcna_turquoise_1", "wgcna_blue_0", "wgcna_brown_0"]
    assert _module_keys(components) == ["turquoise", "turquoise", "blue", "brown"]
    assert _module_keys(["hc_1_0", "hc_1_1", "hc_2_0"]) == ["1", "1", "2"]
    assert _module_keys(["MEturquoise", "MEgrey", "MEDIUM"]) == ["turquoise", "grey", "MEDIUM"]
    assert _module_keys(["x_1", "y_1"]) == ["x_1", "y_1"]  # no component 0: module names
    assert _module_keys(["M1", "M2"]) == ["M1", "M2"] and _module_keys([0, 1]) == [0, 1]


def _trait_table(rows: list[str]) -> dict[str, pd.DataFrame]:
    table = pd.DataFrame(0.1, index=rows, columns=["trait"])
    return {"r": table, "p_fdr": table}


def test_module_trait_rows_of_one_module_share_its_colour():
    first, second, third = _palette(3)
    eigengenes = ["MEturquoise", "MEblue", "MEbrown", "MEgrey"]  # R eigengene names
    with pytest.warns(UserWarning, match="rename_modules"):
        fig = plot_module_trait_heatmap(_trait_table(eigengenes))
    assert _swatches(fig) == [first, second, third, "#dddddd"]  # R order, as the other figures
    plt.close(fig)
    rows = ["wgcna_turquoise_0", "wgcna_turquoise_1", "wgcna_blue_0", "wgcna_blue_1"]
    with pytest.warns(UserWarning, match="rename_modules"):  # two components per module
        fig = plot_module_trait_heatmap(_trait_table(rows))
    assert _swatches(fig) == [first, first, second, second]
    plt.close(fig)
    by_row = {"turquoise": "#111111", "wgcna_turquoise_1": "#000000"}  # a row name wins
    fig = plot_module_trait_heatmap(_trait_table(rows), module_colors=by_row)
    assert _swatches(fig) == ["#111111", "#000000", "#d3d3d3", "#d3d3d3"]  # lightgrey: no colour
    plt.close(fig)


@pytest.mark.filterwarnings("ignore:A module name")
@pytest.mark.parametrize("figsize", [(3.0, 2.0), (12.0, 2.0)])
def test_module_trait_swatches_never_cover_the_module_names(figsize):
    fig = plot_module_trait_heatmap(_associations(), figsize=figsize)  # narrow and wide cells
    ax = fig.axes[0]
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    names = [t.get_window_extent(renderer) for t in ax.get_yticklabels()]
    for line, name in zip(ax.get_lines(), names, strict=True):
        swatch = line.get_window_extent(renderer)
        assert swatch.x0 > name.x1  # the swatch stands between the name and the cells
        assert swatch.x1 < ax.get_window_extent(renderer).x0
    plt.close(fig)


@pytest.mark.filterwarnings("ignore:A module name")
def test_module_trait_heatmap_uses_the_diverging_scale_square_cells_and_visible_boxes():
    from matplotlib.patches import Rectangle

    rows = ["M1", "M2", "M3"]
    r = pd.DataFrame({"a": [0.02, -0.95, 0.5], "b": [0.95, 0.0, -0.4]}, index=rows)
    fdr = pd.DataFrame(0.001, index=rows, columns=["a", "b"])
    fig = plot_module_trait_heatmap({"r": r, "p_fdr": fdr})
    ax = fig.axes[0]
    assert ax.images[0].get_cmap().name == DIVERGING_CMAP.name
    assert ax.get_aspect() == 1.0  # square cells
    boxes = {
        (round(p.get_x() + p.get_width() / 2), round(p.get_y() + p.get_height() / 2)): to_hex(
            p.get_edgecolor()
        )
        for p in ax.patches
        if isinstance(p, Rectangle) and not p.get_fill()
    }
    assert boxes[(0, 0)] == "#ffffff"  # r near 0: a dark cell gets a white box
    assert boxes[(1, 0)] == "#000000" and boxes[(0, 1)] == "#000000"  # |r| = 0.95: light cells
    width, height = fig.get_size_inches()
    plt.close(fig)
    bigger = plot_module_trait_heatmap(
        {
            "r": pd.concat([r, r.add_suffix("_2")], axis=1),
            "p_fdr": pd.concat([fdr, fdr.add_suffix("_2")], axis=1),
        }
    )
    assert bigger.get_size_inches()[0] > width  # the size follows the number of variables
    plt.close(bigger)


def test_module_trait_heatmap_options_and_errors():
    assoc = _associations()
    assoc = {key: frame.rename(index={"blue": "M1"}) for key, frame in assoc.items()}
    fig, ax = plt.subplots()
    with pytest.warns(UserWarning, match="rename_modules"):  # "turquoise" is a colour name
        out = plot_module_trait_heatmap(assoc, ax=ax, alpha=0.005)
    assert out is fig
    assert sum(1 for p in ax.patches if not p.get_fill()) == 1  # only the cell with 0.001
    assert _swatches(fig) == [*_palette(2), "#dddddd"]  # M1, turquoise (natural order), grey
    plt.close(fig)
    with pytest.raises(ValueError, match="p_fdr"):
        plot_module_trait_heatmap({"r": assoc["r"]})


@pytest.mark.filterwarnings("ignore:A module name")
def test_titles_and_a_module_name_that_does_not_fit():
    labels, families = _composition_case()
    fig = plot_module_composition(labels, families, title="Families")
    assert fig.axes[0].get_title() == "Families"
    plt.close(fig)
    fig = plot_module_trait_heatmap(_associations(), title="Traits")
    assert fig.axes[0].get_title() == "Traits"
    plt.close(fig)
    df, _, lab = _blocks()
    lab = lab.copy()
    lab.iloc[0] = "a_long_module_name"  # one row: the name cannot fit along it
    fig = plot_clustered_heatmap(
        df, order=list(df.index), cluster_labels=lab, show_module_names=True
    )
    strip = _image_axes(fig, (30, 1))[0]
    assert "a_long_module_name" not in [t.get_text() for t in strip.texts]
    assert "block1" in [t.get_text() for t in strip.texts]
    plt.close(fig)


def test_order_from_cluster_labels_only():
    df, _, lab = _blocks()
    fig = plot_clustered_heatmap(df, cluster_labels=lab)  # Series, no linkage/order
    assert len(fig.axes) == 3  # heatmap, module strip, heatmap scale
    plt.close(fig)


def test_labels_none_and_dendrogram_disabled():
    df, z, lab = _blocks()
    fig = plot_clustered_heatmap(
        df, linkage=z, cluster_labels=lab, labels=None, show_dendrogram=False
    )
    assert len(fig.axes) == 3  # heatmap, module strip, heatmap scale
    assert not fig.axes[0].get_yticklabels()
    plt.close(fig)


def test_feature_names_up_to_40_features_with_7_pt_rows():
    rng = np.random.default_rng(2)
    for n, shown in ((40, True), (41, False)):
        names = [f"f{i}" for i in range(n)]
        raw = rng.uniform(0, 0.3, (n, n))
        sim = pd.DataFrame((raw + raw.T) / 2, index=names, columns=names)
        fig = plot_clustered_heatmap(sim, page="a4-text")
        assert bool(fig.axes[0].get_yticklabels()) is shown
        plt.close(fig)
    df, z, _ = _blocks(n_per=20, n_blocks=2)  # 40 features on a small page: rows below 7 pt
    fig = plot_clustered_heatmap(df, linkage=z, page="one-and-half", right=df.iloc[:, :20])
    assert not fig.axes[0].get_yticklabels()
    plt.close(fig)


def test_artifacts_without_similarity_raises():
    art = ReductionArtifacts(feature_names=np.asarray(["a", "b"]))
    with pytest.raises(ValueError, match="no .similarity. matrix"):
        plot_clustered_heatmap(art)


def test_non_square_raises():
    with pytest.raises(ValueError, match="square"):
        plot_clustered_heatmap(np.zeros((3, 4)))
    with pytest.raises(ValueError, match="square"):
        plot_clustered_heatmap(pd.DataFrame(np.zeros((3, 4))))


def test_unknown_order_name_raises():
    df, _, _ = _blocks()
    with pytest.raises(ValueError, match="absent from the similarity index"):
        plot_clustered_heatmap(df, order=[*list(df.index)[:-1], "ghost"])


def test_label_sequence_follows_display_order():
    df, z, _ = _blocks()
    names = list(df.index)
    # Reverse the row and column order, so the linkage order is not the index order.
    df = df.loc[names[::-1], names[::-1]]
    z = linkage(squareform(1.0 - df.to_numpy(), checks=False), method="average")
    labels = [f"L_{name}" for name in df.index]
    fig = plot_clustered_heatmap(df, linkage=z, labels=labels)
    shown = [tick.get_text() for tick in fig.axes[0].get_yticklabels()]
    expected = [f"L_{df.index[i]}" for i in leaves_list(z)]
    assert expected != labels
    assert shown == expected
    plt.close(fig)
    series = pd.Series(labels[::-1], index=list(df.index)[::-1])
    fig = plot_clustered_heatmap(df, linkage=z, labels=series)
    assert [tick.get_text() for tick in fig.axes[0].get_yticklabels()] == expected
    plt.close(fig)
    with pytest.raises(ValueError, match="entries"):
        plot_clustered_heatmap(df, labels=labels[:-1])


def test_subset_order():
    df, z, lab = _blocks()
    order = list(df.index)[:5][::-1]
    fig = plot_clustered_heatmap(df, cluster_labels=lab, order=order)
    heat = fig.axes[0]
    assert heat.images[0].get_array().shape == (5, 5)
    assert [tick.get_text() for tick in heat.get_yticklabels()] == order
    plt.close(fig)
    with pytest.raises(ValueError, match="cannot align"):
        plot_clustered_heatmap(df, linkage=z, order=order)
    fig = plot_clustered_heatmap(df, linkage=z, order=order, show_dendrogram=False)
    plt.close(fig)
    with pytest.raises(ValueError, match="duplicate"):
        plot_clustered_heatmap(df, order=[*order, order[0]])


def test_order_must_match_leaves_when_dendrogram_drawn():
    df, z, _ = _blocks()
    leaves = [df.index[i] for i in leaves_list(z)]
    fig = plot_clustered_heatmap(df, linkage=z, order=leaves)
    plt.close(fig)
    with pytest.raises(ValueError, match="leaf order"):
        plot_clustered_heatmap(df, linkage=z, order=leaves[::-1])
    fig = plot_clustered_heatmap(df, linkage=z, order=leaves[::-1], show_dendrogram=False)
    assert [t.get_text() for t in fig.axes[0].get_yticklabels()] == leaves[::-1]
    plt.close(fig)


def test_all_nan_similarity_raises():
    df, _, _ = _blocks()
    df.loc[:, :] = np.nan
    with pytest.raises(ValueError, match="no finite values"):
        plot_clustered_heatmap(df)


# ---- top annotation strips + legends -------------------------------------


def test_top_strips_and_legends():
    df, z, lab = _blocks(n_per=10, n_blocks=3)
    names = list(df.index)
    families = ["Intensity", "Texture", "Morphology"]
    family = pd.Series([families[i % 3] for i in range(len(names))], index=names, name="Family")
    region = pd.Series(["total" if i % 2 else "calcium" for i in range(len(names))], index=names)
    fig = plot_clustered_heatmap(
        df,
        linkage=z,
        cluster_labels=lab,
        top=[family, Strip(region, title="Region")],  # Series (auto) + Strip (spec)
        title="cornerstone",
    )
    # heatmap, tree, module strip, 2 top strips, heatmap scale
    assert len(fig.axes) == 6
    assert _legend_titles(fig) == ["Similarity", "Module", "Family", "Region"]
    assert _legend_entries(fig, "Family") == ["Intensity", "Morphology", "Texture"]  # family order
    family_axes = _image_axes(fig, (1, 30))[0]
    drawn = {to_hex(c) for c in np.asarray(family_axes.images[0].get_array()).reshape(-1, 4)}
    assert drawn == {"#ee84e6", "#c9ca15", "#5fecd4"}  # the family-group colours
    region_axes = _image_axes(fig, (1, 30))[1]
    drawn = {to_hex(c) for c in np.asarray(region_axes.images[0].get_array()).reshape(-1, 4)}
    assert drawn == {"#ee84e6", "#c9ca15"}  # two categories: the first two light colours
    plt.close(fig)


def test_show_legend_false():
    df, _, lab = _blocks()
    names = list(df.index)
    family = pd.Series(["a", "b"] * (len(names) // 2), index=names, name="Family")
    fig = plot_clustered_heatmap(df, cluster_labels=lab, top=[family], show_legend=False)
    assert len(fig.axes) == 3  # heatmap, module strip, 1 top strip (no legend band)
    assert _legend_titles(fig) == []
    plt.close(fig)


def test_strip_explicit_colors_and_missing_features():
    df, _, lab = _blocks(n_per=10, n_blocks=3)
    names = list(df.index)
    subset = names[:20]  # the strip covers only some features: the rest are white
    region = pd.Series(["total" if i % 2 else "calcium" for i in range(20)], index=subset)
    colors = {"total": "#0072B2", "calcium": "#D55E00"}
    fig = plot_clustered_heatmap(
        df, cluster_labels=lab, top=[Strip(region, title="Region", colors=colors)]
    )
    assert len(fig.axes) == 4  # heatmap, module strip, 1 top strip, heatmap scale
    assert _legend_entries(fig, "Region") == ["total", "calcium"]  # the order of `colors`
    drawn = {
        to_hex(c)
        for c in np.asarray(_image_axes(fig, (1, 30))[0].images[0].get_array()).reshape(-1, 4)
    }
    assert drawn == {"#0072b2", "#d55e00", "#ffffff"}
    plt.close(fig)


def test_four_categories_get_light_colours_apart_from_the_modules():
    df, _, lab = _blocks(n_per=10, n_blocks=3)
    names = list(df.index)
    four = pd.Series([f"c{i % 4}" for i in range(len(names))], index=names, name="Four")
    fig = plot_clustered_heatmap(df, cluster_labels=lab, top=[four])
    drawn = [
        to_hex(c)
        for c in np.asarray(_image_axes(fig, (1, 30))[0].images[0].get_array()).reshape(-1, 4)
    ]
    assert drawn[:4] == ["#ee84e6", "#c9ca15", "#5fecd4", "#edf581"]
    assert _legend_entries(fig, "Four") == ["c0", "c1", "c2", "c3"]
    plt.close(fig)


def test_strip_title_fallback():
    df, _, lab = _blocks()
    names = list(df.index)
    unnamed = pd.Series(["x", "y"] * (len(names) // 2), index=names)  # name is None
    fig = plot_clustered_heatmap(df, cluster_labels=lab, top=[unnamed])
    assert "strip 1" in _legend_titles(fig)
    plt.close(fig)


def test_invalid_top_type_raises():
    df, _, _ = _blocks()
    with pytest.raises(TypeError, match="Series or Strip"):
        plot_clustered_heatmap(df, top=[123])


# ---- bottom annotation bars ----------------------------------------------


def test_bottom_bars_by_module_with_reference_and_labels():
    df, z, lab = _blocks(n_per=10, n_blocks=3)
    names = list(df.index)
    family = pd.Series(["A", "B"] * (len(names) // 2), index=names, name="Family")
    pvals = pd.Series(_values(len(names)), index=names, name="-log10 p")  # Series -> Bar
    effect = Bar(pd.Series(_values(len(names)), index=names), title="Effect", reference=1.3)
    fig = plot_clustered_heatmap(
        df,
        linkage=z,
        cluster_labels=lab,  # by_module colouring + reference line
        top=[family],
        bottom=[pvals, effect],
        labels=list(df.index),  # the names go under the last track
    )
    # heatmap, tree, module strip, 1 top strip, 2 tracks, heatmap scale
    assert len(fig.axes) == 7
    first, last = _track_axes(fig)
    assert not first.get_xticklabels() and len(last.get_xticklabels()) == 30
    assert {round(line.get_ydata()[0], 6) for line in last.get_lines()} == {1.3}
    plt.close(fig)


def test_bottom_bar_fixed_color_no_modules():
    df, _, _ = _blocks()
    names = list(df.index)
    bar = Bar(pd.Series(_values(len(names)), index=names), color="steelblue")  # title=None
    fig = plot_clustered_heatmap(df, bottom=[bar], labels=None)
    assert len(fig.axes) == 3  # heatmap, 1 track, heatmap scale
    assert "bar 1" in {t.get_text() for t in fig.texts}
    plt.close(fig)


def test_bottom_bar_by_module_fallback_when_no_modules():
    df, _, _ = _blocks()
    names = list(df.index)
    # default color="by_module" but no cluster_labels -> single fallback colour
    fig = plot_clustered_heatmap(df, bottom=[pd.Series(_values(len(names)), index=names)])
    assert len(fig.axes) == 3
    plt.close(fig)


def test_invalid_bottom_type_raises():
    df, _, _ = _blocks()
    with pytest.raises(TypeError, match="Series or Bar"):
        plot_clustered_heatmap(df, bottom=[123])
    with pytest.raises(ValueError, match="no column"):
        plot_clustered_heatmap(df, bottom=[ColorRows(pd.DataFrame(index=df.index))])


def test_pale_bars_fade_their_own_colour_with_one_pale_block():
    df, z, lab = _blocks()
    lab = lab.replace({"block2": "grey"})
    names = list(df.index)
    order = [names[i] for i in leaves_list(z)]
    values = pd.Series(_values(30) + 0.5, index=names)
    significant = pd.Series(np.arange(30) % 3 == 0, index=names)

    def faces(**options):
        bar = Bar(values, title="p", **options)
        fig = plot_clustered_heatmap(df, linkage=z, cluster_labels=lab, bottom=[bar])
        colours = np.array([p.get_facecolor() for p in _track_axes(fig)[0].patches])
        return fig, colours

    plain, full = faces()
    assert not {"Not significant", "Pale marks"} & set(_legend_titles(plain))
    fig, shown = faces(significant=significant, fade_label="Not significant (FDR ≥ 0.05)")
    off = ~significant.reindex(order).to_numpy()
    np.testing.assert_allclose(shown[off], pale(full[off], BAR_FADE))
    np.testing.assert_allclose(shown[~off], full[~off])
    assert (off & (lab.reindex(order) == "grey").to_numpy()).any()  # grey bars fade too
    assert _legend_entries(fig, "Not significant") == ["FDR ≥ 0.05", "p"]  # subtitle, line
    neutral = to_rgba(_PALE_NEUTRAL)  # a track coloured by module: a grey full bar
    assert any(np.allclose(p.get_facecolor(), neutral) for p in fig.patches)
    for other in (plain, fig):
        plt.close(other)
    fig, _ = faces(significant=pd.Series(True, index=names))  # no pale bar: no block
    assert "Not significant" not in _legend_titles(fig)
    plt.close(fig)
    rule = Bar(values, title="q", color="#336699", significant=significant, fade_label="q ≥ 0.1")
    fig = plot_clustered_heatmap(df, bottom=[Bar(values, significant=significant), rule])
    assert _legend_entries(fig, "Pale marks") == ["bar 1: Not significant", "q: q ≥ 0.1"]
    swatch = to_hex(pale(to_rgba("#336699"), BAR_FADE))
    assert swatch in {to_hex(p.get_facecolor()) for p in fig.patches}
    plt.close(fig)
    one = Bar(
        values, title="p", significant=significant, fade_label="Not significant (FDR ≥ 0.05)"
    )
    two = Bar(values, title="q", significant=significant, fade_label="Not significant (FDR ≥ 0.1)")
    fig = plot_clustered_heatmap(df, bottom=[one, replace(two, fade_name="Short")])
    assert _legend_entries(fig, "Not significant") == ["p: FDR ≥ 0.05", "Short: FDR ≥ 0.1"]
    plt.close(fig)


def test_color_rows_draw_one_thin_row_per_column():
    df, z, lab = _blocks()
    names = list(df.index)
    order = [names[i] for i in leaves_list(z)]
    data = pd.DataFrame(
        {"First": np.linspace(-14, 14, 30), "Second": np.linspace(3, -3, 30), "Third": 1.0},
        index=names,
    )
    data.iloc[0, 2] = np.nan
    significant = data.abs() > 2
    rows = ColorRows(data, significant=significant, label="Score", fade_label="q ≥ 0.05", cap=10)
    fig = plot_clustered_heatmap(df, linkage=z, cluster_labels=lab, bottom=[rows])
    ax = _image_axes(fig, (3, 30))[0]
    values = data.reindex(order).to_numpy().T
    expected = ROWS_CMAP(Normalize(-10, 10)(values))  # a scale of its own, not the panel's
    off = ~significant.reindex(order).to_numpy().T & np.isfinite(values)
    expected[off] = pale(expected[off], ROW_FADE)
    expected[~np.isfinite(values)] = to_rgba(NO_VALUE_COLOR)
    np.testing.assert_allclose(np.asarray(ax.images[0].get_array()), expected)
    assert (expected[off][:, :3] < 1 - 1e-6).any(axis=1).all()  # a pale cell is never white
    height = ax.get_position().height * fig.get_size_inches()[1] * 25.4
    assert height == pytest.approx(3 * 2.5)
    assert len([line for line in ax.get_lines() if line.get_color() == "white"]) == 2
    assert {"First", "Second", "Third"} <= {t.get_text() for t in fig.texts}
    assert len(ax.get_xticklabels()) == 30  # the feature names under the last track
    assert _legend_entries(fig, "Score") == ["No value"]
    assert _legend_entries(fig, "q ≥ 0.05") == ["Score"]  # the pale cells: a line of their own
    pale_scale = _image_axes(fig, (1, 64))[0].images[0].get_array()
    np.testing.assert_allclose(pale_scale[0, [0, -1]], pale(ROWS_CMAP([0.0, 1.0]), ROW_FADE))
    ticks = {t.get_text() for a in fig.axes for t in a.get_xticklabels()}
    assert {"≤−10", "≥10"} <= ticks  # values past the cap get the end colours
    plt.close(fig)
    turned = ColorRows(data, align=pd.Series(-1.0, index=names))  # all cells full colour
    fig = plot_clustered_heatmap(df, linkage=z, bottom=[turned, data[["First"]]])
    shown = np.asarray(_image_axes(fig, (4, 30))[0].images[0].get_array())  # one joined block
    np.testing.assert_allclose(shown[0], ROWS_CMAP(Normalize(-14, 14)(-values[0])))
    np.testing.assert_allclose(shown[3], ROWS_CMAP(Normalize(-14, 14)(values[0])))  # own scale
    assert {"Aligned value", "Value"} <= set(_legend_titles(fig))
    assert _legend_entries(fig, "Aligned value") == ["No value"]
    plt.close(fig)


# ---- right correlation panel ---------------------------------------------


def _corr_frame(names, n_vars: int = 4) -> pd.DataFrame:
    """A features x variables correlation matrix in [-1, 1]."""
    grid = np.linspace(-0.9, 0.9, len(names) * n_vars).reshape(len(names), n_vars)
    return pd.DataFrame(grid, index=names, columns=[f"var{j}" for j in range(n_vars)])


def test_right_panel_minimal():
    df, _, _ = _blocks()
    fig = plot_clustered_heatmap(df, right=_corr_frame(list(df.index)))
    assert len(fig.axes) == 4  # heatmap, panel and their two scales
    assert _corr_axes(fig, 30).images[0].cmap.name.startswith("eigen_diverging")
    assert _legend_titles(fig) == ["Similarity", "Correlation"]
    plt.close(fig)


def test_right_panel_spec_custom_cmap():
    df, _, _ = _blocks()
    panel = CorrPanel(
        _corr_frame(list(df.index)), cmap="coolwarm", vmin=-0.5, vmax=0.5, label="Spearman r"
    )
    fig = plot_clustered_heatmap(df, right=panel)
    assert len(fig.axes) == 4
    assert _corr_axes(fig, 30).images[0].get_clim() == (-0.5, 0.5)
    assert "Spearman r" in _legend_titles(fig)
    plt.close(fig)


def test_right_panel_full_cornerstone():
    df, z, lab = _blocks(n_per=10, n_blocks=3)
    names = list(df.index)
    family = pd.Series(["A", "B"] * (len(names) // 2), index=names, name="Family")
    pvals = pd.Series(_values(len(names)), index=names, name="-log10 p")
    fig = plot_clustered_heatmap(
        df,
        linkage=z,
        cluster_labels=lab,
        top=[family],
        bottom=[pvals],
        right=_corr_frame(names, n_vars=5),
        labels=names,
    )
    # heatmap, tree, module strip, 1 top strip, 1 track, panel, 2 scales
    assert len(fig.axes) == 8
    plt.close(fig)


def test_invalid_right_type_raises():
    df, _, _ = _blocks()
    with pytest.raises(TypeError, match="DataFrame or CorrPanel"):
        plot_clustered_heatmap(df, right=123)


def test_plot_reproducibility_synteny(tmp_path):
    from eigenradiomics.plotting import plot_reproducibility_synteny

    features = [f"f{i}" for i in range(10)]
    df_repro = pd.DataFrame(
        {
            "feature": features,
            "icc": [0.95, 0.45, 0.82, 0.73, 0.91, 0.33, 0.61, 0.88, 0.79, 0.52],
            "correlation": [0.96, 0.50, 0.85, 0.75, 0.92, 0.38, 0.65, 0.90, 0.82, 0.55],
        }
    )

    catalog = pd.DataFrame({"feature": features, "family": ["firstorder"] * 5 + ["glcm"] * 5})

    fig1 = plot_reproducibility_synteny(df_repro, catalog=catalog)
    assert fig1 is not None
    plt.close(fig1)

    fig2 = plot_reproducibility_synteny(
        df_repro,
        catalog=catalog,
        metric="correlation",
        order=features[::-1],
        title="Synteny test",
        path=tmp_path / "synteny.png",
    )
    assert fig2 is not None
    assert (tmp_path / "synteny.png").exists()
    plt.close(fig2)


def test_plot_reproducibility_synteny_coverage_gaps(tmp_path):
    from eigenradiomics.plotting import plot_reproducibility_synteny

    features = [f"f{i}" for i in range(10)]
    df_repro = pd.DataFrame(
        {
            "feature": features,
            "icc": [0.95, np.nan, 0.82, 0.73, 0.91, 0.33, 0.61, 0.88, 0.79, 0.52],
            "correlation": [0.96, 0.50, 0.85, 0.75, 0.92, 0.38, 0.65, 0.90, 0.82, 0.55],
        }
    )

    # 1. reproducibility_results as dict
    fig = plot_reproducibility_synteny({"ICC": df_repro})
    assert fig is not None
    plt.close(fig)

    fig = plot_reproducibility_synteny({"Spearman": df_repro})
    assert fig is not None
    plt.close(fig)

    fig = plot_reproducibility_synteny({"Pearson": df_repro}, metric="pearson")
    assert fig is not None
    plt.close(fig)

    fig = plot_reproducibility_synteny({"ICC": df_repro, "Pearson": df_repro}, metric="pearson")
    assert fig is not None
    plt.close(fig)

    fig = plot_reproducibility_synteny({"ICC": df_repro, "Spearman": df_repro}, metric="spearman")
    assert fig is not None
    plt.close(fig)

    # DataFrame with custom metric column
    df_custom = pd.DataFrame(
        {
            "feature": features,
            "custom_val": [0.9] * 10,
        }
    )
    fig = plot_reproducibility_synteny({"Pearson": df_custom}, metric="custom_val")
    assert fig is not None
    plt.close(fig)

    # 2. DataFrame without "icc" or "correlation" (inferred_metric = df.columns[1])
    fig = plot_reproducibility_synteny(df_custom)
    assert fig is not None
    plt.close(fig)

    # 2.b DataFrame with "correlation" only (to hit line 1004)
    df_corr_only = pd.DataFrame(
        {
            "feature": features,
            "correlation": [0.9] * 10,
        }
    )
    fig = plot_reproducibility_synteny(df_corr_only)
    assert fig is not None
    plt.close(fig)

    # 3. raise ValueError: metric not found
    with pytest.raises(ValueError, match="Metric column 'missing' not found"):
        plot_reproducibility_synteny(df_repro, metric="missing")

    # 4. raise ValueError: "feature" column not found
    df_no_feat = df_repro.drop(columns=["feature"])
    with pytest.raises(ValueError, match="must contain a 'feature' column"):
        plot_reproducibility_synteny(df_no_feat)

    # 5. group_by not in df columns (fallback to "All Features")
    fig = plot_reproducibility_synteny(df_repro, group_by="missing_family")
    assert fig is not None
    plt.close(fig)

    # 6. Empty dataframe after filtering (n == 0)
    empty_df = pd.DataFrame(columns=["feature", "icc"])
    with pytest.raises(ValueError, match="No features available to plot"):
        plot_reproducibility_synteny(empty_df)

    # 7. n > 50 features (to hit tick_labels is None, etc.)
    features_large = [f"f{i}" for i in range(55)]
    df_large = pd.DataFrame(
        {
            "feature": features_large,
            "icc": [0.9] * 55,
        }
    )
    fig = plot_reproducibility_synteny(df_large)
    assert fig is not None
    plt.close(fig)


def test_plot_reproducibility(tmp_path):
    import numpy as np
    import pandas as pd

    from eigenradiomics.reproducibility import plot_reproducibility

    # Create dummy replicate datasets
    features = [f"f{i}" for i in range(10)]
    df1 = pd.DataFrame(np.random.rand(10, 10), columns=features)
    df2 = pd.DataFrame(df1.values + 0.05 * np.random.rand(10, 10), columns=features)

    # 1. Run with datasets directly
    excel_file = tmp_path / "report.xlsx"
    plot_file = tmp_path / "combined_repro.png"
    csv_dir = tmp_path / "csv_out"

    results, fig = plot_reproducibility(
        datasets=[df1, df2],
        path=plot_file,
        excel_path=excel_file,
        csv_dir=csv_dir,
        compute_kws={"bootstrap_iterations": 5},
        save_pdf=True,
        save_tiff=True,
    )

    assert results is not None
    assert "ICC" in results
    assert "Spearman" in results
    assert "Pearson" in results
    assert fig is not None
    assert plot_file.exists()
    assert excel_file.exists()
    assert csv_dir.exists()
    assert (csv_dir / "ICC.csv").exists()
    assert (csv_dir / "Spearman.csv").exists()
    assert (csv_dir / "Pearson.csv").exists()

    plt.close(fig)

    # 2. Run with precomputed results
    fig2 = plot_reproducibility(
        reproducibility_results=results,
        path=tmp_path / "precomputed_repro.png",
        show_subplot_titles=False,
        title=None,
    )[1]
    assert fig2 is not None
    plt.close(fig2)


def test_plot_reproducibility_options(tmp_path):
    import numpy as np
    import pandas as pd

    from eigenradiomics.reproducibility import plot_reproducibility

    features = [f"f{i}" for i in range(10)]
    df1 = pd.DataFrame(np.random.rand(10, 10), columns=features)
    df2 = pd.DataFrame(df1.values + 0.05 * np.random.rand(10, 10), columns=features)

    # 1. Run 2x2 grid option with legends
    results, fig_grid = plot_reproducibility(
        datasets=[df1, df2],
        path=tmp_path / "grid_2x2_legend.png",
        compute_kws={"bootstrap_iterations": 5},
        grid_2x2=True,
        show_legend=True,
    )
    assert fig_grid is not None
    assert (tmp_path / "grid_2x2_legend.png").exists()
    plt.close(fig_grid)

    # 2. Run 2x2 grid option without legends
    results, fig_grid_noleg = plot_reproducibility(
        reproducibility_results=results,
        path=tmp_path / "grid_2x2_noleg.png",
        grid_2x2=True,
        show_legend=False,
    )
    assert fig_grid_noleg is not None
    assert (tmp_path / "grid_2x2_noleg.png").exists()
    plt.close(fig_grid_noleg)

    results, fig_noleg = plot_reproducibility(
        reproducibility_results=results,
        path=tmp_path / "default_noleg.png",
        grid_2x2=False,
        show_legend=False,
    )
    assert fig_noleg is not None
    assert (tmp_path / "default_noleg.png").exists()
    plt.close(fig_noleg)


class TestSyntenyPlottingCoverageGaps:
    """Targeted tests for remaining uncovered branches in plotting.py."""

    def test_synteny_metric_selection_and_inferences(self):
        from eigenradiomics.plotting import plot_reproducibility_synteny

        features = [f"f{i}" for i in range(10)]

        # 1. Dict with 'ICC' and 'CustomSheet'
        results_custom_sheet = {
            "CustomSheet": pd.DataFrame(
                {
                    "feature": features,
                    "estimate": [0.85] * 10,
                }
            )
        }
        fig1 = plot_reproducibility_synteny(results_custom_sheet, show_legend=False)
        assert isinstance(fig1, plt.Figure)
        plt.close(fig1)

        # 2. Dict with 'Spearman' having 'mean' column
        results_mean = {
            "Spearman": pd.DataFrame(
                {
                    "feature": features,
                    "mean": [0.80] * 10,
                }
            )
        }
        fig2 = plot_reproducibility_synteny(results_mean, metric="spearman")
        assert isinstance(fig2, plt.Figure)
        plt.close(fig2)

        # 3. Direct DataFrame with 'estimate' and 'mean'
        df_est = pd.DataFrame({"feature": features, "estimate": [0.75] * 10})
        fig3 = plot_reproducibility_synteny(df_est)
        plt.close(fig3)

        df_mean = pd.DataFrame({"feature": features, "mean": [0.70] * 10})
        fig4 = plot_reproducibility_synteny(df_mean)
        plt.close(fig4)

        # 4. Metric 'icc' resolving to 'icc_2_1' or 'icc'
        df_icc = pd.DataFrame({"feature": features, "icc_2_1": [0.9] * 10})
        fig5 = plot_reproducibility_synteny(df_icc, metric="icc")
        plt.close(fig5)

    def test_synteny_discretisation_ribbons_counts(self):
        from eigenradiomics.plotting import plot_reproducibility_synteny

        features = [f"f{i}" for i in range(10)]

        # 1 param
        df1 = pd.DataFrame(
            {
                "feature": features,
                "icc": [0.85] * 10,
                "is_discretised": [True] * 10,
                "discretisation_param": [32] * 10,
            }
        )
        fig1 = plot_reproducibility_synteny(df1, show_discretisation_ribbon=True)
        plt.close(fig1)

        # 2 params
        df2 = pd.DataFrame(
            {
                "feature": features,
                "icc": [0.85] * 10,
                "is_discretised": [True, False] * 5,
                "discretisation_param": [16, np.nan] * 5,
            }
        )
        fig2 = plot_reproducibility_synteny(df2, show_discretisation_ribbon=True)
        plt.close(fig2)

        # 3 params
        df3 = pd.DataFrame(
            {
                "feature": features,
                "icc": [0.85] * 10,
                "is_discretised": [True, True, True, False] * 2 + [True, False],
                "discretisation_param": [16, 32, 64, np.nan] * 2 + [16, np.nan],
            }
        )
        fig3 = plot_reproducibility_synteny(df3, show_discretisation_ribbon=True)
        plt.close(fig3)

        # 4+ params
        df4 = pd.DataFrame(
            {
                "feature": features,
                "icc": [0.85] * 10,
                "is_discretised": [True] * 10,
                "discretisation_param": [8, 16, 32, 64, 128] * 2,
            }
        )
        fig4 = plot_reproducibility_synteny(df4, show_discretisation_ribbon=True)
        plt.close(fig4)

    def test_synteny_legend_and_axes_validation(self):
        from eigenradiomics.plotting import plot_reproducibility_synteny

        features = [f"f{i}" for i in range(10)]
        df = pd.DataFrame({"feature": features, "icc": [0.85] * 10})

        # Custom ax with show_legend=True and invalid legend_axes
        fig_main, ax_main = plt.subplots()
        with pytest.raises(ValueError, match="Must provide 3 legend_axes"):
            plot_reproducibility_synteny(df, ax=ax_main, show_legend=True, legend_axes=None)

        fig_dummy, leg_axes = plt.subplots(1, 3)
        fig_custom = plot_reproducibility_synteny(
            df, ax=ax_main, show_legend=True, legend_axes=leg_axes
        )
        assert fig_custom is not None
        plt.close(fig_main)
        plt.close(fig_dummy)

        # Single category cutoff handle
        fig_single = plot_reproducibility_synteny(df, thresholds=[])
        plt.close(fig_single)

        # > 4 thresholds raises (hits line 1184)
        with pytest.raises(ValueError, match="At most 4 thresholds"):
            plot_reproducibility_synteny(df, thresholds=[0.1, 0.2, 0.3, 0.4, 0.5])

        # Dict with 'ICC' and metric='icc' (hits line 1087)
        fig_dict_icc = plot_reproducibility_synteny({"ICC": df}, metric="icc")
        plt.close(fig_dict_icc)

        # Catalog with disc_cols (hits lines 1161-1162)
        from eigenradiomics.catalog import FeatureCatalog

        cat_df = pd.DataFrame(
            {
                "feature": features,
                "family": ["glcm"] * 10,
                "is_discretised": [True] * 10,
                "discretisation_param": [32] * 10,
            }
        )
        fig_cat = plot_reproducibility_synteny(df, catalog=FeatureCatalog(cat_df))
        plt.close(fig_cat)

        # 2 unique non-null discretization parameters (hits lines 1291-1293)
        df_2params = pd.DataFrame(
            {
                "feature": features,
                "icc": [0.85] * 10,
                "is_discretised": [True] * 10,
                "discretisation_param": [16, 32] * 5,
            }
        )
        fig_2p = plot_reproducibility_synteny(df_2params, show_discretisation_ribbon=True)
        plt.close(fig_2p)

        # is_discretised=True with NaN param (hits line 1312)
        df_nan_p = pd.DataFrame(
            {
                "feature": features,
                "icc": [0.85] * 10,
                "is_discretised": [True] * 10,
                "discretisation_param": [np.nan] * 10,
            }
        )
        fig_np = plot_reproducibility_synteny(df_nan_p, show_discretisation_ribbon=True)
        plt.close(fig_np)


# ---- sample pairing and column checks in the analysis plots -------------


def test_hub_significance_column_lookup_and_label():
    names = [f"f{i}" for i in range(6)]
    kme = pd.DataFrame(
        {
            "blue_0": [0.9, 0.8, 0.7, 0.1, 0.2, 0.3],
            "blue_1": [0.0] * 6,
            "brown_0": [0.1, 0.2, 0.3, 0.9, 0.8, 0.7],
        },
        index=names,
    )
    sig = pd.Series([0.6, 0.5, 0.4, 0.3, 0.2, 0.1], index=names)
    modules = pd.Series(["blue"] * 3 + ["brown"] * 3, index=names)
    fig = plot_hub_significance(kme, sig, modules, target_cluster="blue")
    ax = fig.axes[0]
    assert ax.collections[0].get_offsets()[:, 0].tolist() == [0.9, 0.8, 0.7]
    text = " ".join(t.get_text() for t in ax.texts)
    assert "rho" in text
    assert "\np =" not in text
    plt.close(fig)
    with pytest.raises(ValueError, match="not a column"):
        plot_hub_significance(kme, sig, modules, target_cluster="green")


def test_eigengene_profiles_pair_by_index():
    index = [f"s{i}" for i in range(20)]
    eigengenes = pd.DataFrame({"blue": np.arange(20.0)}, index=index)
    trait = pd.Series(np.arange(20.0) * 2.0 + np.sin(np.arange(20.0)), index=index)
    fig = plot_eigengene_profiles(eigengenes, trait.iloc[::-1])
    offsets = fig.axes[0].collections[0].get_offsets()
    np.testing.assert_allclose(offsets[:, 0], trait.to_numpy())
    np.testing.assert_allclose(offsets[:, 1], eigengenes["blue"].to_numpy())
    plt.close(fig)
    with pytest.raises(ValueError, match="same unique index"):
        plot_eigengene_profiles(eigengenes, trait.reset_index(drop=True))
    with pytest.raises(ValueError, match="same number of samples"):
        plot_eigengene_profiles(eigengenes.to_numpy(), trait.to_numpy()[:-1])


def test_batch_distributions_pair_by_index():
    index = [f"s{i}" for i in range(20)]
    values = np.r_[np.linspace(0.0, 1.0, 10), np.linspace(10.0, 11.0, 10)]
    before = pd.DataFrame({"f": values}, index=index)
    batch = pd.Series(["A"] * 10 + ["B"] * 10, index=index)
    fig = plot_batch_distributions(before, before.iloc[::-1], batch.iloc[::-1], "f")
    for ax in fig.axes[:2]:
        line_a = ax.lines[0].get_xdata()
        assert line_a.min() == 0.0
        assert line_a.max() == 1.0
    plt.close(fig)
    with pytest.raises(ValueError, match="same unique index"):
        plot_batch_distributions(before, before, batch.reset_index(drop=True), "f")
    with pytest.raises(ValueError, match="same number of samples"):
        plot_batch_distributions(before.to_numpy(), before.to_numpy(), batch.to_numpy()[:-1], 0)
