#!/usr/bin/env python3
"""Generate example output figures for the documentation.

Runs eigenradiomics' own visualization utilities on synthetic-but-realistic
data and saves the resulting figures to ``docs/assets/figures/``. These show the
package's actual output rather than mock-ups. Re-run after changing a plotting
function:

    poetry run python dev/generate_doc_figures.py
"""

from __future__ import annotations

import warnings
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from eigenradiomics import (  # noqa: E402
    CorrPanel,
    FeatureCatalog,
    HierarchicalModuleReducer,
    RadiomicsPrepTransformer,
    Strip,
    WGCNAReducer,
    association_rows,
    compute_batch_effects,
    compute_clinical_correlations,
    compute_feature_associations,
    compute_module_membership,
    compute_reproducibility,
    plot_batch_effects,
    plot_clustered_heatmap,
    plot_reproducibility_histograms,
    plot_volcano,
)

FIG_DIR = Path(__file__).resolve().parent.parent / "docs" / "assets" / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)
RNG = np.random.default_rng(7)


def _save(fig: plt.Figure, name: str) -> None:
    path = FIG_DIR / name
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {path.relative_to(FIG_DIR.parent.parent.parent)}")


def reproducibility_figure() -> None:
    """Two-reader reproducibility with a spread of feature reliabilities."""
    n, n_feat = 90, 45
    cols = [f"original__feat_{i}" for i in range(n_feat)]
    base = RNG.standard_normal((n, n_feat))
    reader1 = pd.DataFrame(base, columns=cols, index=[f"S{i}" for i in range(n)])
    # Reader 2 = reader 1 + per-feature noise whose scale spans high -> low reliability.
    noise_scale = np.linspace(0.1, 2.2, n_feat)
    reader2 = pd.DataFrame(
        base + RNG.standard_normal((n, n_feat)) * noise_scale,
        columns=cols,
        index=reader1.index,
    )
    results = compute_reproducibility([reader1, reader2], bootstrap_iterations=200)
    fig = plot_reproducibility_histograms(results, primary_threshold=0.80)
    _save(fig, "reproducibility_histograms.png")


def batch_effects_figure() -> None:
    """Three-center batch effect, visible in PCA and reduced by ComBat."""
    per_batch = 30
    n_feat = 30
    batches = np.repeat(["Center A", "Center B", "Center C"], per_batch)
    n = len(batches)
    signal = RNG.standard_normal((n, n_feat))
    # Inject a center-specific offset on the first two-thirds of features.
    offset = {"Center A": 0.0, "Center B": 1.6, "Center C": 3.1}
    shift = np.array([offset[b] for b in batches])
    affected = n_feat * 2 // 3
    signal[:, :affected] += shift[:, None] * RNG.uniform(0.6, 1.2, affected)
    cols = [f"original__feat_{i}" for i in range(n_feat)]
    X = pd.DataFrame(signal, columns=cols, index=[f"S{i}" for i in range(n)])
    batch = pd.Series(batches, index=X.index)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        results = compute_batch_effects(
            X, batch, permutations=200, min_valid_samples=10,
            min_valid_per_batch=5, min_batches_per_feature=3, no_combat=False,
        )
        fig = plot_batch_effects(results, primary_alpha=0.05)
    _save(fig, "batch_effects.png")


def _wgcna_matrix() -> np.ndarray:
    """50 samples x 200 features in 5 correlated blocks (+ noise)."""
    n, groups, per = 50, 5, 38
    cols = []
    for _ in range(groups):
        latent = RNG.standard_normal(n)
        for _ in range(per):
            cols.append(latent + RNG.standard_normal(n) * 0.35)
    for _ in range(200 - groups * per):
        cols.append(RNG.standard_normal(n))
    return np.column_stack(cols)


def wgcna_figures() -> None:
    """WGCNA soft-power diagnostic and feature dendrogram."""
    X = _wgcna_matrix()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        reducer = WGCNAReducer(soft_power="auto", min_module_size=20, verbose=0)
        reducer.fit(X)
    _save(reducer.wgcna_plot_soft_power(figsize=(9, 4)), "wgcna_soft_power.png")
    _save(reducer.wgcna_plot_dendrogram(figsize=(11, 4)), "wgcna_dendrogram.png")


def preprocessing_figure() -> None:
    """Before/after of RadiomicsPrepTransformer on a skewed, outlier-laden feature."""
    n = 400
    raw = np.exp(RNG.normal(0.0, 1.0, n))  # right-skewed (log-normal)
    raw[:8] = raw.max() * RNG.uniform(3, 6, 8)  # extreme outliers
    df = pd.DataFrame({"original__skewed": raw})
    transformed = RadiomicsPrepTransformer(winsor_lower=0.01, winsor_upper=0.99).fit_transform(df)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9, 3.6))
    ax1.hist(raw, bins=40, color="#CD5C5C", edgecolor="0.25", linewidth=0.6)
    ax1.set_title("Raw feature", weight="bold")
    ax1.set_xlabel("Value")
    ax1.set_ylabel("Count")
    ax2.hist(
        transformed["original__skewed"], bins=40, color="#4682B4",
        edgecolor="0.25", linewidth=0.6,
    )
    ax2.set_title("After winsorize → Yeo-Johnson → z-score", weight="bold")
    ax2.set_xlabel("Value")
    ax2.set_ylabel("Count")
    fig.tight_layout()
    _save(fig, "preprocessing_before_after.png")


def clustered_heatmap_figure() -> None:
    """The heatmap figure: |r| modules, two tracks, colour rows and an aligned panel."""
    matrix = _wgcna_matrix()
    signs = RNG.choice([-1.0, 1.0], matrix.shape[1])  # a module holds features of both signs
    cols = [f"original__feat_{i}" for i in range(matrix.shape[1])]
    samples = [f"S{i}" for i in range(matrix.shape[0])]
    X = pd.DataFrame(matrix * signs, columns=cols, index=samples)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # the noise features are grey
        reducer = HierarchicalModuleReducer(
            cut="dynamic", correlation_method="pearson", similarity="absolute", min_module_size=20
        ).fit(X)
    artifacts = reducer.get_reduction_artifacts()
    names = list(artifacts.feature_names)
    kme = compute_module_membership(X[names], reducer=reducer, method="pearson")
    families = ["Intensity", "Texture", "Morphology"]
    family = pd.Series([families[i % 3] for i in range(len(names))], index=names)
    signal = matrix[:, :38].mean(axis=1) + RNG.normal(0, 0.8, len(samples))
    outcome = pd.Series(signal, index=samples)
    result = compute_feature_associations(X[names], outcome)
    clinical = pd.DataFrame(
        {
            "Biomarker A": matrix[:, :38].mean(axis=1) + RNG.normal(0, 0.4, len(samples)),
            "Biomarker B": matrix[:, 38:76].mean(axis=1) + RNG.normal(0, 0.4, len(samples)),
            "Age": RNG.normal(60, 9, len(samples)),
            "Sex": RNG.choice(["male", "female"], len(samples)),
            "Score change": matrix[:, 76:114].mean(axis=1) + RNG.normal(0, 0.6, len(samples)),
        },
        index=samples,
    )
    corr = compute_clinical_correlations(X[names], clinical, min_pairs=20)
    groups = {"Biomarkers": ["Biomarker A", "Biomarker B"], "Clinical": ["Age", "Sex"],
              "Change": ["Score change"]}  # fmt: skip
    # Three outcomes: one colour row each, the aligned signed -log10 p.
    noise = RNG.normal(0, 0.8, (2, len(samples)))
    outcomes = {
        "Outcome A": outcome,
        "Outcome B": pd.Series(matrix[:, 38:76].mean(axis=1) + noise[0], index=samples),
        "Outcome C": pd.Series(matrix[:, 114:152].mean(axis=1) + noise[1], index=samples),
    }
    results = {name: compute_feature_associations(X[names], y) for name, y in outcomes.items()}
    fig = plot_clustered_heatmap(
        X[names].corr().abs(),  # |r|: similarity="absolute" ignores the sign
        linkage=artifacts.linkage,
        cluster_labels=artifacts.cluster_labels,
        top=[Strip(family, title="Family group")],
        bottom=[
            result.bar(title="\u2212log10 p", fade=True),  # with the FDR cut; pale: FDR >= 0.05
            result.bar(value="coef", align=kme, title="Aligned\neffect (SD)"),
            association_rows(results, cap=10, align=kme),
        ],
        right=CorrPanel(corr, groups=groups, align=kme, label="Aligned Spearman r"),
        colorbar_label="|Pearson r| between features",
        show_module_edges=True,
        title="200 synthetic features, modules of |r|",
    )
    path = FIG_DIR / "clustered_heatmap.png"
    fig.savefig(path, dpi=150)  # the page size: no cropping
    plt.close(fig)
    print(f"wrote {path.relative_to(FIG_DIR.parent.parent.parent)}")


def volcano_figure() -> None:
    """Two-panel volcano (univariable + adjusted) of feature-outcome associations."""
    n, n_feat = 200, 60
    rng = np.random.default_rng(11)
    cols = [f"original__feat_{i}" for i in range(n_feat)]
    families = ["Intensity", "Texture", "Morphology"]
    signal = rng.standard_normal((n, n_feat))
    age = rng.normal(60, 9, n)
    # the first features carry real association with the outcome; the rest are noise
    beta = np.r_[rng.normal(1.0, 0.2, 12), np.zeros(n_feat - 12)]
    outcome = signal @ beta + 0.03 * age + rng.normal(0, 1, n)
    X = pd.DataFrame(signal, columns=cols, index=[f"S{i}" for i in range(n)])
    clinical = pd.DataFrame({"age": age}, index=X.index)
    catalog = FeatureCatalog(
        pd.DataFrame(
            {
                "config": ["original"] * n_feat,
                "feature_key": [f"feat_{i}" for i in range(n_feat)],
                "family": ["firstorder"] * n_feat,
                "family_group": [families[i % 3] for i in range(n_feat)],
            }
        )
    )
    result = compute_feature_associations(
        X, pd.Series(outcome, index=X.index),
        model_tiers={"Univariable": [], "Adjusted for age": ["age"]},
        covariate_data=clinical, catalog=catalog,
    )
    fig = plot_volcano(result, color_by="family_group", marker_by="family_group", title="")
    _save(fig, "volcano.png")


def main() -> None:
    reproducibility_figure()
    batch_effects_figure()
    wgcna_figures()
    preprocessing_figure()
    clustered_heatmap_figure()
    volcano_figure()
    print("done")


if __name__ == "__main__":
    main()
