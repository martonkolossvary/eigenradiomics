"""plot_module_hubs: the hub plots of all modules in one figure (synthetic data only)."""

from __future__ import annotations

import warnings

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
from matplotlib.colors import to_hex
from matplotlib.text import Annotation

from eigenradiomics import FeatureAssociationResult, module_color_map, plot_module_hubs
from eigenradiomics._stats import _fdr_correct

NAMES = ["Joint average", "Coarseness", "Zone percentage", "Busyness", "Contrast"]


def _case(
    n_modules: int = 6,
    size: int = 30,
    seed: int = 0,
    signed: bool = False,
    quiet: str | None = None,
):
    """kME, labels and a result: in each module, p falls with |kME| (not in the *quiet* module)."""
    rng = np.random.default_rng(seed)
    modules = [f"M{k + 1}" for k in range(n_modules)]
    labels, rows, own = {}, [], {}
    for k, module in enumerate(modules):
        for j in range(max(size - 4 * k, 6)):
            feature = f"{module.lower()}_f{j}"
            x = rng.uniform(0.45, 1.0) * (-1 if signed and j % 3 == 0 else 1)
            y = (
                rng.uniform(0.05, 0.5)
                if module == quiet
                else max(9 * abs(x) ** 3 + rng.normal(), 0.05)
            )
            group = "Texture" if j % 3 else "Intensity"
            rows.append(
                {
                    "feature": feature,
                    "model": "M3",
                    "status": "ok",
                    "p_value": 10**-y,
                    "family_group": group,
                    "family": "glcm" if group == "Texture" else "histogram",
                    "feature_name": NAMES[j % len(NAMES)],
                }
            )
            labels[feature], own[feature] = module, x
    labels["grey_f0"] = "grey"
    rows.append({"feature": "grey_f0", "model": "M3", "status": "ok", "p_value": 0.5})
    table = pd.DataFrame(rows)
    table["p_fdr"] = _fdr_correct(table["p_value"].to_numpy())
    features = list(labels)
    kme = pd.DataFrame(
        rng.uniform(-0.3, 0.3, (len(features), n_modules)), index=features, columns=modules
    )
    for feature, x in own.items():
        kme.at[feature, labels[feature]] = x
    result = FeatureAssociationResult(table=table, outcome_type="continuous", tiers=["M3"])
    return kme, pd.Series(labels), result


def _panels(fig) -> list:
    return [ax for ax in fig.axes if ax.get_title()]


def _numbers(ax) -> list[Annotation]:
    return [t for t in ax.texts if isinstance(t, Annotation)]


def test_one_square_panel_per_module_with_a_strip_and_shared_axes() -> None:
    kme, labels, result = _case()
    fig = plot_module_hubs(kme, labels, result, fontsize=9)
    panels = _panels(fig)
    assert len(panels) == 6
    width, height = (value * 25.4 for value in fig.get_size_inches())
    assert width == pytest.approx(180.0) and height <= 170.0
    table = result.table.set_index("feature")
    for ax, module in zip(panels, [f"M{k}" for k in range(1, 7)], strict=True):
        members = table.loc[labels.index[labels == module]]
        expected = f"{module}: {len(members)} features, {(members['p_fdr'] < 0.05).sum()} at FDR"
        assert ax.get_title().startswith(expected)
        box = ax.get_window_extent()
        assert box.width == pytest.approx(box.height, rel=0.01)  # square
        assert ax.get_xlim() == panels[0].get_xlim() and ax.get_ylim() == panels[0].get_ylim()
    strips = [ax for ax in fig.axes if not ax.get_title()]
    colours = module_color_map(labels)
    assert [to_hex(ax.get_facecolor()) for ax in strips] == [
        to_hex(colours[f"M{k}"]) for k in range(1, 7)
    ]
    assert [bool(ax.get_ylabel()) for ax in panels] == [True, False, False] * 2
    legend = [t.get_text() for t in fig.legends[0].get_texts()]
    assert {"Intensity", "Texture", "FDR < 0.05 (filled)", "Hub zone (|kME| ≥ 0.8)"} <= set(legend)
    plt.close(fig)


def test_the_top_hubs_are_numbered_inside_the_panel_without_overlap() -> None:
    kme, labels, result = _case(seed=1)
    fig = plot_module_hubs(kme, labels, result, top=3)
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    table = result.table.set_index("feature")
    for ax, module in zip(_panels(fig), [f"M{k}" for k in range(1, 7)], strict=True):
        members = table.loc[labels.index[labels == module]].assign(
            kme=[kme.at[f, module] for f in labels.index[labels == module]]
        )
        hubs = members[(members["kme"].abs() >= 0.8) & (members["p_fdr"] < 0.05)]
        expected = (
            hubs.sort_values("p_value")
            .assign(
                name=lambda t: (
                    t["feature_name"]
                    + " ("
                    + t["family"].map({"glcm": "GLCM", "histogram": "IH"})
                    + ")"
                )
            )
            .drop_duplicates("name")
            .head(3)
        )
        numbers = _numbers(ax)
        assert [n.get_text() for n in numbers] == [str(k) for k in range(1, len(expected) + 1)]
        assert [n.xy[0] for n in numbers] == pytest.approx(list(expected["kme"].abs()))
        frame = ax.get_window_extent(renderer)
        rho = next(t for t in ax.texts if t.get_text().startswith("ρ"))
        boxes = [n.get_bbox_patch().get_window_extent(renderer) for n in numbers]
        for k, box in enumerate(boxes):
            assert (
                frame.x0 <= box.x0
                and box.x1 <= frame.x1
                and frame.y0 <= box.y0
                and box.y1 <= frame.y1
            )
            assert not box.overlaps(rho.get_window_extent(renderer))
            assert not any(box.overlaps(other) for other in boxes[k + 1 :])
    plt.close(fig)


def test_the_lists_wrap_to_the_panel_width() -> None:
    kme, labels, result = _case(n_modules=3)
    long = {
        f: f"A very long radiomic feature name that needs several lines {f}" for f in labels.index
    }
    fig = plot_module_hubs(kme, labels, result, labels=long, fontsize=10)
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    panels = _panels(fig)
    lines = [t for t in fig.texts if t.get_text() and t.get_text() != "Module membership |kME|"]
    assert any("A very long radiomic" in t.get_text() for t in lines)
    for text in lines:
        box = text.get_window_extent(renderer)
        home = min(panels, key=lambda ax: abs(ax.get_window_extent(renderer).x0 - box.x0))
        assert box.x1 <= home.get_window_extent(renderer).x1 + 1.0  # within its panel
    plt.close(fig)


def test_a_module_without_hubs_one_per_and_a_signed_network() -> None:
    kme, labels, result = _case(n_modules=3, signed=True, quiet="M2")
    with warnings.catch_warnings():
        warnings.simplefilter("error")  # three modules fit the page
        fig = plot_module_hubs(kme, labels, result, signed=True, one_per=lambda f: "one")
    texts = " ".join(t.get_text() for t in fig.texts)
    assert "No feature with |kME| ≥ 0.8 at FDR < 0.05" in texts.replace("\n", " ").replace(
        "  ", " "
    )
    panels = _panels(fig)
    assert panels[0].get_xlim()[0] < 0  # kME with its sign
    assert all(len(_numbers(ax)) <= 1 for ax in panels)  # one group: one top feature
    assert "Module membership kME" in texts
    plt.close(fig)


def test_one_module_without_colour_groups_and_a_table_of_p_values() -> None:
    kme, labels, result = _case(n_modules=1)
    table = result.table.set_index("feature")[["p_value", "p_fdr"]]
    fig = plot_module_hubs(kme, labels, table, color_by=None, marker_by=None, labels=str.upper)
    (panel,) = _panels(fig)
    width_mm = panel.get_window_extent().width * 25.4 / fig.dpi
    assert width_mm < 60  # the size of one of three columns
    assert any(t.get_text().startswith("M1_F") for t in fig.texts)
    plt.close(fig)


def test_many_modules_shrink_the_panels_and_then_warn() -> None:
    kme, labels, result = _case(n_modules=12, size=50)
    with pytest.warns(UserWarning, match="more than the 170 mm"):
        fig = plot_module_hubs(kme, labels, result)
    sides = {round(ax.get_window_extent().width * 25.4 / fig.dpi) for ax in _panels(fig)}
    assert sides == {30}  # the smallest panel
    plt.close(fig)


def test_kme_columns_with_a_prefix_and_errors() -> None:
    kme, labels, result = _case(n_modules=2)
    fig = plot_module_hubs(kme.add_prefix("wgcna_"), labels, result)
    assert len(_panels(fig)) == 2
    plt.close(fig)
    cases = [
        ({"top": 0}, "top"),
        ({"max_columns": 0}, "max_columns"),
        ({"hub_threshold": 1.5}, "hub_threshold"),
        ({"tier": "M9"}, "unknown tier"),
        ({"one_per": "absent"}, "one_per"),
    ]
    for options, message in cases:
        with pytest.raises(ValueError, match=message):
            plot_module_hubs(kme, labels, result, **options)
    with pytest.raises(ValueError, match="p_value"):
        plot_module_hubs(kme, labels, pd.DataFrame({"p": [0.1]}))
    with pytest.raises(ValueError, match="no column for the module"):
        plot_module_hubs(kme[["M1"]], labels, result)
    fig = plot_module_hubs(kme, pd.Series({"x": "grey"}), result)  # no module: a notice
    assert [t.get_text() for t in fig.texts] == ["No module to show."]
    assert round(fig.get_size_inches()[0] * 25.4) == 180
    plt.close(fig)


def test_a_short_last_row_a_fixed_size_and_the_grouping_options() -> None:
    kme, labels, result = _case(n_modules=4)
    table = result.table.copy()
    table.loc[table["feature"].str.startswith("m1_"), "feature_name"] = None  # no catalog name
    result = FeatureAssociationResult(table=table, outcome_type="continuous", tiers=["M3"])
    fig = plot_module_hubs(kme, labels, result, one_per="feature_name", figsize=(7.0, 6.5))
    assert len(_panels(fig)) == 4  # a row of 3 and a row of 1
    assert [round(value, 1) for value in fig.get_size_inches()] == [7.0, 6.5]
    texts = [t.get_text() for t in fig.texts]
    assert any(text.startswith("m1_f") for text in texts)  # the feature, without a name
    plt.close(fig)
    word = "Averyverylongsinglewordthatnopanelcanholdinonelineofthelist"
    fig = plot_module_hubs(
        kme,
        labels,
        result,
        labels=dict.fromkeys(labels.index, word),
        one_per=dict.fromkeys(labels.index, "g"),
    )
    pieces = [t.get_text() for t in fig.texts if t.get_text() and t.get_text() in word]
    assert len(pieces) > 1 and "".join(pieces[: len(pieces) // 4]) in word  # cut into lines
    assert all(len(_numbers(ax)) <= 1 for ax in _panels(fig))  # one group: one top feature
    plt.close(fig)


def test_a_narrow_page_warns_about_small_panels_and_numbers_that_do_not_fit() -> None:
    kme, labels, result = _case(n_modules=3)
    with pytest.warns(UserWarning) as record:
        fig = plot_module_hubs(kme, labels, result, page=60)
    messages = " ".join(str(w.message) for w in record)
    assert "less than 30 mm" in messages and "Not every number fits" in messages
    plt.close(fig)


def test_the_figure_takes_a_smaller_font_to_fit_the_page() -> None:
    kme, labels, result = _case(n_modules=6, size=40)
    names = {f: f"A long feature name number {k} with more words" for k, f in enumerate(kme.index)}
    with warnings.catch_warnings():
        warnings.simplefilter("error")  # 10 and 9 pt pass the page; 8 pt fits, with no warning
        fig = plot_module_hubs(kme, labels, result, labels=names)
    assert fig.get_size_inches()[1] * 25.4 <= 170.05
    assert {ax.title.get_fontsize() for ax in _panels(fig)} == {8.0}
    plt.close(fig)
    with pytest.warns(UserWarning, match="more than the 170 mm"):  # a given size stays
        fig = plot_module_hubs(kme, labels, result, labels=names, fontsize=10)
    assert {ax.title.get_fontsize() for ax in _panels(fig)} == {10.0}
    plt.close(fig)


def test_more_panels_in_a_row_when_the_smallest_font_still_passes_the_page() -> None:
    kme, labels, result = _case(n_modules=9, size=30)
    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter("always")
        fig = plot_module_hubs(kme, labels, result)  # it fits, with smaller panels
    assert not [w for w in record if "more than the" in str(w.message)]
    assert fig.get_size_inches()[1] * 25.4 <= 170.05
    rows = {round(ax.get_position().y0, 3) for ax in _panels(fig)}
    assert len(rows) < 3  # nine modules in fewer than three rows of three
    plt.close(fig)


def test_the_hub_figure_keeps_the_type_scale_and_a_given_size() -> None:
    kme, labels, result = _case(n_modules=6, size=40)
    names = {f: " ".join(["word"] * 6) + f" {k}" for k, f in enumerate(kme.index)}
    with warnings.catch_warnings():
        warnings.simplefilter("error")  # every try fits: no warning
        fixed = plot_module_hubs(kme, labels, result, labels=names, fontsize=10)
        fig = plot_module_hubs(kme, labels, result, labels=names)

    def side(figure) -> float:
        return max(ax.get_window_extent().width * 25.4 / figure.dpi for ax in _panels(figure))

    assert {ax.title.get_fontsize() for ax in _panels(fixed)} == {10.0}  # a given size stays
    assert {ax.title.get_fontsize() for ax in _panels(fig)} == {8.0}  # the type scale
    assert side(fig) >= side(fixed)  # smaller text: panels at least as large
    assert fig.get_size_inches()[1] * 25.4 <= 170.05
    plt.close(fixed)
    plt.close(fig)


@pytest.mark.parametrize("signed", [False, True])
def test_the_frame_cuts_no_marker_at_the_ends_of_the_axes(signed: bool) -> None:
    """A marker at |kME| = 1 or at -log10 p = 0 stays whole inside its panel."""
    kme, labels, result = _case(n_modules=2, signed=signed)
    first = labels.index[labels == "M1"]
    kme.loc[first[:2], "M1"] = [1.0, -1.0 if signed else 1.0]
    rows = result.table["feature"].isin(first[1:3])
    result.table.loc[rows, ["p_value", "p_fdr"]] = 1.0  # -log10 p = 0
    fig = plot_module_hubs(kme, labels, result, signed=signed)
    fig.canvas.draw()
    for ax in _panels(fig):
        frame = ax.get_window_extent()
        for points in [c for c in ax.collections if len(c.get_offsets())]:
            centres = ax.transData.transform(points.get_offsets())
            reach = (np.sqrt(points.get_sizes().max()) + points.get_linewidths().max()) / 2
            reach *= fig.dpi / 72  # the marker radius with its edge, in pixels
            assert (centres - reach >= [frame.x0 - 0.5, frame.y0 - 0.5]).all()
            assert (centres + reach <= [frame.x1 + 0.5, frame.y1 + 0.5]).all()
    first = _panels(fig)[0]
    labels = [t.get_text() for t in first.get_yticklabels()]
    ticks = dict(zip(first.get_yticks(), labels, strict=False))
    assert ticks.get(0.0) == ""  # the corner rule, as without the margin under 0
    plt.close(fig)
