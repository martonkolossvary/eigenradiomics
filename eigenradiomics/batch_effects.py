"""Batch effect diagnostics and estimation framework for radiomics."""

from __future__ import annotations

import warnings
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from numpy.typing import NDArray
from scipy.stats import chi2
from sklearn.base import TransformerMixin, clone
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
from sklearn.neighbors import NearestNeighbors

from eigenradiomics._excel import write_styled_workbook
from eigenradiomics._features import resolve_analysis_features
from eigenradiomics._plotting import CVD_MARKERS, OKABE_ITO, apply_science_style
from eigenradiomics._stats import (
    _fdr_correct,
    anova_effect,
    kruskal_effect,
    levene_test,
    permanova_euclidean,
)
from eigenradiomics._utils import _save_figure
from eigenradiomics.preprocessing._feature_remover import _load_catalog
from eigenradiomics.preprocessing._prep import RadiomicsPrepTransformer


def _feature_qc(
    values: pd.DataFrame,
    batch: pd.Series,
    max_missing_fraction: float,
    min_valid_samples: int,
    min_valid_per_batch: int,
    min_batches_per_feature: int,
    min_unique_values: int,
) -> pd.DataFrame:
    """Calculate feature QC flags and missing statistics."""
    rows = []
    batches = sorted(batch.astype(str).unique())
    # A study with fewer batches than min_batches_per_feature needs all of them.
    required_batches = min(min_batches_per_feature, len(batches))

    for feature in values.columns:
        series = pd.to_numeric(values[feature], errors="coerce")
        valid = series.notna()
        per_batch = series.groupby(batch.astype(str)).apply(lambda s: int(s.notna().sum()))
        valid_batches = int((per_batch >= min_valid_per_batch).sum())

        row = {
            "feature": feature,
            "n_samples": int(len(series)),
            "n_valid": int(valid.sum()),
            "missing_fraction": float(1 - valid.mean()),
            "n_unique": int(series.nunique(dropna=True)),
            "valid_batches": valid_batches,
            "min_valid_per_batch": int(per_batch.min()) if not per_batch.empty else 0,
            "keep": bool(
                valid.sum() >= min_valid_samples
                and (1 - valid.mean()) <= max_missing_fraction
                and series.nunique(dropna=True) >= min_unique_values
                and valid_batches >= required_batches
            ),
        }
        for b in batches:
            row[f"n_batch_{b}"] = int(per_batch.get(b, 0))
        rows.append(row)

    return pd.DataFrame(rows)


def _compute_feature_level_stats(
    raw_df: pd.DataFrame,
    trans_df: pd.DataFrame,
    batch_series: pd.Series,
) -> pd.DataFrame:
    """Run ANOVA, Kruskal-Wallis, and Levene tests on a set of features.

    ANOVA (and its ``eta_squared``) is computed on the *transformed* matrix, which
    is closer to the test's normality assumption; the rank-based Kruskal-Wallis
    (``epsilon_squared``) and the Levene variance test use the *raw* matrix. So
    ``eta_squared`` and ``epsilon_squared`` in one row summarize different inputs.
    """
    batches = sorted(batch_series.astype(str).unique())
    features = raw_df.columns.tolist()
    rows = []

    for feature in features:
        raw_series = pd.to_numeric(raw_df[feature], errors="coerce")
        trans_series = pd.to_numeric(trans_df[feature], errors="coerce")

        model_groups = [
            trans_series.loc[batch_series.astype(str) == b].dropna().to_numpy(float)
            for b in batches
        ]
        raw_groups = [
            raw_series.loc[batch_series.astype(str) == b].dropna().to_numpy(float) for b in batches
        ]

        f_stat, anova_p, eta2 = anova_effect(model_groups)
        h_stat, kruskal_p, epsilon2 = kruskal_effect(raw_groups)
        levene_stat, levene_p = levene_test(raw_groups)

        row = {
            "feature": feature,
            "n_valid": int(raw_series.notna().sum()),
            "n_batches": int(sum(len(g) > 0 for g in raw_groups)),
            "anova_f": f_stat,
            "anova_p": anova_p,
            "eta_squared": eta2,
            "kruskal_h": h_stat,
            "kruskal_p": kruskal_p,
            "epsilon_squared": epsilon2,
            "levene_stat": levene_stat,
            "levene_p": levene_p,
        }
        for b in batches:
            vals = raw_series.loc[batch_series.astype(str) == b]
            row[f"center_{b}_n"] = int(vals.notna().sum())
            row[f"center_{b}_mean"] = float(vals.mean()) if vals.notna().any() else np.nan
            row[f"center_{b}_median"] = float(vals.median()) if vals.notna().any() else np.nan
        rows.append(row)

    table = pd.DataFrame(rows)
    for p_col, q_col in [
        ("anova_p", "anova_q"),
        ("kruskal_p", "kruskal_q"),
        ("levene_p", "levene_q"),
    ]:
        if p_col in table.columns:
            table[q_col] = _fdr_correct(table[p_col].to_numpy())

    return table


def _knn_indices(coords: NDArray, k: int) -> NDArray:
    """k nearest-neighbour indices for each row (self excluded)."""
    n = coords.shape[0]
    # Query the fitted points explicitly (not the self-query form, which caps at
    # n_samples - 1); ask for one extra neighbour so we can drop each point's self.
    n_neighbors = int(min(k + 1, n))
    nn = NearestNeighbors(n_neighbors=n_neighbors).fit(coords)
    return np.asarray(nn.kneighbors(coords, return_distance=False)[:, 1:])


def _kbet_rejection_rate(
    coords: NDArray,
    batch: NDArray,
    *,
    k: int | None = None,
    alpha: float = 0.05,
    n_test: int = 500,
    random_state: int = 42,
) -> float:
    """k-nearest-neighbour Batch Effect Test rejection rate (Buttner et al., 2019).

    For a random subset of samples, compare each sample's local batch composition
    (its ``k`` nearest neighbours) against the global batch frequencies with a
    chi-square goodness-of-fit test, and return the fraction of neighbourhoods that
    reject batch homogeneity at ``alpha``. A value near ``alpha`` indicates
    well-mixed batches (no batch effect); values toward 1 indicate strong batch
    separation. ``k`` defaults to ``min(50, max(10, round(0.1 * n)))``.
    """
    labels = np.asarray(batch)
    n = len(labels)
    cats = np.unique(labels)
    if len(cats) < 2 or n <= len(cats):
        return np.nan
    if k is None:
        k = int(min(50, max(10, round(0.1 * n))))
    k = int(min(k, n - 1))
    neigh = _knn_indices(np.asarray(coords, dtype=float), k)
    global_freq = np.array([(labels == c).mean() for c in cats])
    expected = global_freq * k
    rng = np.random.default_rng(random_state)
    test_idx = rng.choice(n, size=int(min(n_test, n)), replace=False)
    rejects = 0
    for i in test_idx:
        observed = np.array([(labels[neigh[i]] == c).sum() for c in cats], dtype=float)
        stat = float(((observed - expected) ** 2 / expected).sum())
        if chi2.sf(stat, df=len(cats) - 1) < alpha:
            rejects += 1
    return float(rejects / len(test_idx))


def _lisi_score(
    coords: NDArray,
    batch: NDArray,
    *,
    k: int = 30,
) -> float:
    """Median batch LISI (local inverse Simpson index; Korsunsky et al., 2019).

    For each sample, ``1 / sum(p_b**2)`` over the batch-label proportions among its
    ``k`` nearest neighbours estimates the effective number of batches represented
    locally (an unweighted kNN approximation of the kernel-weighted original).
    Returns the median across samples: ~1 means single-batch neighbourhoods
    (strong batch effect), ~n_batches means fully mixed (no batch effect).
    """
    labels = np.asarray(batch)
    n = len(labels)
    cats = np.unique(labels)
    if len(cats) < 2 or n <= len(cats):
        return np.nan
    neigh = _knn_indices(np.asarray(coords, dtype=float), k)
    codes = np.searchsorted(cats, labels)
    inv_simpson = np.empty(n)
    for i in range(n):
        counts = np.bincount(codes[neigh[i]], minlength=len(cats)).astype(float)
        p = counts / counts.sum()
        inv_simpson[i] = 1.0 / float(np.sum(p**2))
    return float(np.median(inv_simpson))


def _compute_global_diagnostics(
    X_global: pd.DataFrame,
    batch_series: pd.Series,
    matrix_label: str,
    permanova_components: int,
    permutations: int,
    random_state: int = 42,
) -> tuple[dict[str, Any], pd.DataFrame, PCA]:
    """Calculate PCA explained variances, Silhouette scores, and permutation pseudo-F PERMANOVA."""
    n_samples, n_features = X_global.shape
    max_components = min(permanova_components, n_samples - 1, n_features)

    pca = PCA(n_components=max_components, random_state=random_state)
    scores_arr = pca.fit_transform(X_global)
    scores = pd.DataFrame(
        scores_arr,
        index=X_global.index,
        columns=[f"PC{i + 1}" for i in range(max_components)],
    )

    batch_subset = batch_series.loc[X_global.index]
    f_stat, r2, permanova_p = permanova_euclidean(
        scores,
        batch_subset,
        permutations=permutations,
        random_state=random_state,
    )

    # PC1 and PC2 one-way ANOVA p-values
    groups_pc1 = [
        scores["PC1"].loc[batch_subset.astype(str) == b].dropna().to_numpy(float)
        for b in sorted(batch_subset.astype(str).unique())
    ]
    _, pc1_anova_p, _ = anova_effect(groups_pc1)

    pc2_anova_p = np.nan
    if "PC2" in scores.columns:
        groups_pc2 = [
            scores["PC2"].loc[batch_subset.astype(str) == b].dropna().to_numpy(float)
            for b in sorted(batch_subset.astype(str).unique())
        ]
        _, pc2_anova_p, _ = anova_effect(groups_pc2)

    silhouette = np.nan
    if batch_subset.nunique() > 1 and len(batch_subset) > batch_subset.nunique():
        try:
            silhouette = float(
                silhouette_score(scores.iloc[:, : min(10, scores.shape[1])], batch_subset)
            )
        except ValueError:  # pragma: no cover - only on degenerate label sets QC prevents
            silhouette = np.nan

    # Local batch-mixing metrics on the PCA embedding (complement the global
    # PERMANOVA): kBET rejection rate (high -> batch effect) and median batch
    # LISI (low -> batch effect, high -> well mixed).
    coords = scores.to_numpy()
    batch_arr = batch_subset.astype(str).to_numpy()
    kbet = _kbet_rejection_rate(coords, batch_arr, random_state=random_state)
    lisi = _lisi_score(coords, batch_arr)

    diag_dict = {
        "matrix": matrix_label,
        "n_samples": int(n_samples),
        "n_features": int(n_features),
        "n_batches": int(batch_subset.nunique()),
        "pc_components_used": int(scores.shape[1]),
        "pc1_variance": float(pca.explained_variance_ratio_[0])
        if len(pca.explained_variance_ratio_)
        else np.nan,
        "pc2_variance": float(pca.explained_variance_ratio_[1])
        if len(pca.explained_variance_ratio_) > 1
        else np.nan,
        "pc1_anova_p": pc1_anova_p,
        "pc2_anova_p": pc2_anova_p,
        "permanova_f": f_stat,
        "permanova_r2": r2,
        "permanova_p": permanova_p,
        "silhouette_pc": silhouette,
        "kbet_rejection_rate": kbet,
        "lisi_batch": lisi,
    }

    return diag_dict, scores, pca


def _annotate_features(table: pd.DataFrame, catalog: pd.DataFrame | None) -> pd.DataFrame:
    """Merge catalog descriptors into a feature statistics table if available."""
    if catalog is None or catalog.empty:
        return table

    # Match based on feature name keys. A row without a config (or a catalog
    # without a config column) matches the bare feature key.
    catalog = catalog.copy()
    if "feature" not in catalog.columns:
        if "feature_key" not in catalog.columns:
            return table
        key = catalog["feature_key"].astype(str)
        if "config" in catalog.columns:
            has_config = catalog["config"].notna()
            key = (catalog["config"].astype(str) + "__" + key).where(has_config, key)
        catalog["feature"] = key
    n_duplicates = int(catalog["feature"].duplicated().sum())
    if n_duplicates:
        warnings.warn(
            f"catalog has {n_duplicates} duplicate feature row(s); the first row is used.",
            UserWarning,
            stacklevel=3,
        )
        catalog = catalog.drop_duplicates(subset="feature", keep="first")

    annotated = table.merge(
        catalog,
        left_on="feature",
        right_on="feature",
        how="left",
        suffixes=("", "_catalog"),
    )
    leading = [
        "feature",
        "config",
        "feature_key",
        "feature_name",
        "family",
        "family_group",
    ]
    leading = [col for col in leading if col in annotated.columns]
    other = [col for col in annotated.columns if col not in leading]
    return annotated[leading + other]


def compute_batch_effects(
    X: pd.DataFrame | NDArray,
    batch: Sequence[Any] | NDArray,
    *,
    features: Any = None,
    configs: Any = None,
    families: Any = None,
    family_groups: Any = None,
    catalog: Any = None,
    pipeline: TransformerMixin | None = None,
    max_missing_fraction: float = 0.50,
    min_valid_samples: int = 20,
    min_valid_per_batch: int = 5,
    min_batches_per_feature: int = 3,
    min_unique_values: int = 3,
    global_missing_strategy: str = "complete-features",
    permanova_components: int = 20,
    permutations: int = 999,
    no_combat: bool = False,
    combat_mean_only: bool = False,
    combat_nonparametric: bool = False,
    combat_reference_batch: Any = None,
    combat_covariates: pd.DataFrame | None = None,
    random_state: int = 42,
) -> dict[str, pd.DataFrame]:
    """Evaluate scanner/center-associated batch effects across a radiomics dataset.

    Parameters
    ----------
    X : pd.DataFrame or ndarray of shape (n_samples, n_features)
        Wide-format feature matrix.
    batch : pandas Series or sequence of shape (n_samples,)
        Center/batch identifiers corresponding to each sample. A Series aligns
        to ``X`` by index when ``X`` is a DataFrame; a list or array is
        positional (row ``i`` of ``X`` gets label ``i``). Missing labels raise.
    features, configs, families, family_groups, catalog : selectors
        Standard Pictologics selectors used to isolate target features.
    pipeline : TransformerMixin, default=RadiomicsPrepTransformer()
        Fitted preprocessing pipeline. Safe cloned before fit.
    max_missing_fraction : float, default=0.50
        Maximum permitted fraction of missing samples per feature.
    min_valid_samples : int, default=20
        Minimum overall non-NaN samples required per feature.
    min_valid_per_batch : int, default=5
        Minimum valid non-NaN samples required inside each batch to count as valid.
    min_batches_per_feature : int, default=3
        Minimum number of valid batches required per feature. It is capped at
        the number of batches in the data, so a 2-batch study needs both.
    min_unique_values : int, default=3
        Minimum unique values required per feature.
    global_missing_strategy : {"complete-features", "complete-cases", "median-impute"}
        How to form the complete global matrix required for PCA/PERMANOVA and ComBat.
    permanova_components : int, default=20
        Number of principal components used for PERMANOVA testing.
    permutations : int, default=999
        Number of permutation steps for PERMANOVA p-value calculation.
    no_combat : bool, default=False
        If True, skips the ComBat sensitivity diagnostic.
    combat_mean_only : bool, default=False
        If True, performs location-only ComBat.
    combat_nonparametric : bool, default=False
        If True, estimates ComBat priors non-parametrically.
    combat_reference_batch : Any, default=None
        Optionally specifies a batch to use as reference.
    combat_covariates : pd.DataFrame, default=None
        Covariates to preserve during ComBat, aligned to ``X`` by index. Numeric
        columns are continuous; text, boolean and category columns are
        categorical.
    random_state : int, default=42
        Seed for PCA, the PERMANOVA permutations and kBET.

    Notes
    -----
    Before ComBat, features with (near) zero pooled within-batch variance are
    left out of the correction and counted in ``combat_adjustment_notes``. Such
    a feature differs between batches only; it would make the standardized
    data non-finite or distort the shared empirical-Bayes priors of the other
    features. PERMANOVA permutes single rows, so it assumes independent rows.

    Returns
    -------
    results : dict[str, pd.DataFrame]
        Multi-sheet statistics tables containing batch-effect diagnostics.
    """
    X_df = X if isinstance(X, pd.DataFrame) else pd.DataFrame(X)
    if not X_df.index.is_unique:
        raise ValueError("X has duplicate row index labels; give each sample a unique key.")

    # 1. Quality Control validation and index matching. Only a Series carries
    # keys; a list or array is positional.
    if isinstance(X, pd.DataFrame) and isinstance(batch, pd.Series):
        if not batch.index.is_unique:
            raise ValueError("batch has duplicate index labels.")
        if set(X.index) != set(batch.index):
            missing = list(set(X.index) - set(batch.index))
            unexpected = list(set(batch.index) - set(X.index))
            raise ValueError(
                "Indices of X and batch do not match. "
                f"Missing in batch: {missing[:5]}. Unexpected in batch: {unexpected[:5]}."
            )
        batch_series = batch.reindex(index=X.index)
    else:
        batch_values = np.asarray(batch)
        if batch_values.ndim != 1 or X_df.shape[0] != len(batch_values):
            raise ValueError(
                f"Length of batch ({len(batch_values)}) must match "
                f"number of samples in X ({X_df.shape[0]})."
            )
        batch_series = pd.Series(batch_values, index=X_df.index, name=getattr(batch, "name", None))
    if batch_series.isna().any():
        raise ValueError(f"batch has {int(batch_series.isna().sum())} missing label(s).")

    # Load catalog (DataFrame, FeatureCatalog, or CSV path) — same handling as
    # compute_reproducibility, so dataset.catalog can be passed to either.
    catalog_df = _load_catalog(catalog)

    # 2. Resolve features to analyze (selectors, else every numeric column).
    features_to_analyze = resolve_analysis_features(
        X_df,
        features=features,
        configs=configs,
        families=families,
        family_groups=family_groups,
        catalog=catalog_df,
    )

    if len(features_to_analyze) == 0:
        raise ValueError("No features selected for batch effects analysis.")

    # 3. Fit and Apply Preprocessing Pipeline
    X_subset = X_df[features_to_analyze].copy()
    actual_pipeline = pipeline if pipeline is not None else RadiomicsPrepTransformer()
    clf_pipeline = clone(actual_pipeline)
    X_trans_raw = clf_pipeline.fit_transform(X_subset)

    # Standardize back to DataFrame format if pipeline returns ndarray
    if not isinstance(X_trans_raw, pd.DataFrame):
        X_trans = pd.DataFrame(X_trans_raw, index=X_subset.index, columns=X_subset.columns)
    else:
        X_trans = X_trans_raw

    # 4. Feature QC Checks and Flagging
    qc_table = _feature_qc(
        X_subset,
        batch_series,
        max_missing_fraction,
        min_valid_samples,
        min_valid_per_batch,
        min_batches_per_feature,
        min_unique_values,
    )

    kept_features = qc_table.loc[qc_table["keep"], "feature"].tolist()
    if not kept_features:
        raise ValueError("No features passed QC filtering checks.")

    X_qc_raw = X_subset[kept_features]
    X_qc_trans = X_trans[kept_features]

    # 5. Core Feature-Level Batch effect Statistics
    feature_stats = _compute_feature_level_stats(X_qc_raw, X_qc_trans, batch_series)
    feature_stats_annotated = _annotate_features(feature_stats, catalog_df)

    # 6. Form complete global matrix for PCA and PERMANOVA
    X_clean = X_qc_trans.replace([np.inf, -np.inf], np.nan)
    if global_missing_strategy == "complete-features":
        X_global = X_clean.dropna(axis=1, how="any")
    elif global_missing_strategy == "complete-cases":
        X_global = X_clean.dropna(axis=0, how="any")
    elif global_missing_strategy == "median-impute":
        X_global = X_clean.apply(lambda col: col.fillna(col.median()), axis=0).dropna(
            axis=1, how="any"
        )
    else:
        raise ValueError(f"Unsupported global missing strategy: {global_missing_strategy}")

    # 7. Global Multivariate diagnostics
    global_rows = []
    pca_results = {}
    if X_global.shape[0] >= 3 and X_global.shape[1] >= 2:
        diag, scores, pca_model = _compute_global_diagnostics(
            X_global,
            batch_series,
            "raw_transformed",
            permanova_components,
            permutations,
            random_state,
        )
        global_rows.append(diag)
        pca_results[("raw_transformed", "scores")] = scores
        pca_results[("raw_transformed", "pca")] = pca_model
    else:
        diag = {
            "matrix": "raw_transformed",
            "n_samples": int(X_global.shape[0]),
            "n_features": int(X_global.shape[1]),
            "n_batches": int(batch_series.loc[X_global.index].nunique()) if len(X_global) else 0,
            "pc_components_used": 0,
            "pc1_variance": np.nan,
            "pc2_variance": np.nan,
            "pc1_anova_p": np.nan,
            "pc2_anova_p": np.nan,
            "permanova_f": np.nan,
            "permanova_r2": np.nan,
            "permanova_p": np.nan,
            "silhouette_pc": np.nan,
            "kbet_rejection_rate": np.nan,
            "lisi_batch": np.nan,
        }
        global_rows.append(diag)

    # 8. ComBat Sensitivity Analysis
    combat_stats_annotated = pd.DataFrame()
    combat_replacements = pd.DataFrame()
    combat_input = pd.DataFrame()
    combat_corrected = pd.DataFrame()
    run_combat_sensitivity = not no_combat and (X_global.shape[0] >= 3 and X_global.shape[1] >= 2)

    if run_combat_sensitivity:
        try:
            from inmoose.pycombat import pycombat_norm

            inmoose_installed = True
        except ImportError:
            inmoose_installed = False
            warnings.warn(
                "ComBat sensitivity diagnostics skipped: `inmoose` library not found.",
                UserWarning,
                stacklevel=2,
            )

        batch_sizes = batch_series.loc[X_global.index].astype(str).value_counts()
        if inmoose_installed and (batch_sizes < 2).any():
            inmoose_installed = False
            warnings.warn(
                "ComBat sensitivity diagnostics skipped: ComBat needs at least 2 samples in "
                f"each batch; these batches have 1: "
                f"{', '.join(batch_sizes.index[batch_sizes < 2])}.",
                UserWarning,
                stacklevel=2,
            )

        if inmoose_installed:
            # Check variance in complete matrix. A feature also needs pooled
            # within-batch (residual) variance: one that differs between
            # batches only gives non-finite standardized data and distorts the
            # shared empirical-Bayes priors of all other features.
            total_var = X_global.var(axis=0, ddof=1)
            finite_variance = X_global.std(axis=0) > 1e-12
            batch_global = batch_series.loc[X_global.index].astype(str)
            resid = X_global - X_global.groupby(batch_global).transform("mean")
            dof = max(len(X_global) - batch_global.nunique(), 1)
            pooled_var = (resid**2).sum(axis=0) / dof
            residual_ok = pooled_var > 1e-10 * total_var
            combat_mask = finite_variance & residual_ok
            combat_features = combat_mask[combat_mask].index.tolist()
            skipped_features = int((~finite_variance).sum())
            residual_skipped = finite_variance & ~residual_ok
            if residual_skipped.any():
                names = residual_skipped[residual_skipped].index.tolist()
                warnings.warn(
                    f"{len(names)} feature(s) have no within-batch variance and are left out "
                    f"of ComBat: {', '.join(map(str, names[:5]))}.",
                    UserWarning,
                    stacklevel=2,
                )

            if combat_features:
                covar_mod = None
                if combat_covariates is not None:
                    missing = X_global.index.difference(combat_covariates.index)
                    if len(missing) > 0:
                        raise ValueError(
                            f"combat_covariates is missing {len(missing)} sample(s) present "
                            f"in X (e.g. {list(missing[:3])}); its index must cover X's index."
                        )
                    covar_mod = combat_covariates.loc[X_global.index].copy()
                    for col in covar_mod.columns:
                        if not pd.api.types.is_numeric_dtype(covar_mod[col]) or (
                            pd.api.types.is_bool_dtype(covar_mod[col])
                        ):
                            covar_mod[col] = covar_mod[col].astype("category")
                    # inmoose builds a patsy formula from the column names, so use
                    # plain names (a space, a hyphen or a number breaks it).
                    covar_mod.columns = [f"covariate_{i}" for i in range(covar_mod.shape[1])]

                # Transpose complete matrix for inmoose (features x samples)
                combat_input = X_global[combat_features].T
                corrected_trans = pycombat_norm(
                    combat_input,
                    batch=batch_series.loc[X_global.index].tolist(),
                    covar_mod=covar_mod,
                    par_prior=not combat_nonparametric,
                    mean_only=combat_mean_only,
                    ref_batch=combat_reference_batch,
                )

                if isinstance(corrected_trans, pd.DataFrame):
                    corrected_df = corrected_trans.T
                else:
                    corrected_df = pd.DataFrame(
                        np.asarray(corrected_trans).T,
                        index=X_global.index,
                        columns=combat_features,
                    )

                corrected_df = corrected_df.replace([np.inf, -np.inf], np.nan)
                nonfinite_mask = corrected_df.isna()
                n_vals_replaced = 0
                n_feats_replaced = 0

                if nonfinite_mask.any().any():
                    n_vals_replaced = int(nonfinite_mask.to_numpy().sum())
                    n_feats_replaced = int(nonfinite_mask.any(axis=0).sum())
                    warnings.warn(
                        f"ComBat gave {n_vals_replaced} non-finite value(s) in "
                        f"{n_feats_replaced} feature(s); they keep their uncorrected values.",
                        UserWarning,
                        stacklevel=2,
                    )
                    corrected_df = corrected_df.mask(nonfinite_mask, X_global[combat_features])
                    # Defensive median fill: unreachable in practice because the
                    # complete matrix used for the mask has no missing values.
                    residual_na = corrected_df.columns[corrected_df.isna().any(axis=0)]
                    for f in residual_na:  # pragma: no cover
                        fill_value = corrected_df[f].median(skipna=True)
                        if not np.isfinite(fill_value):
                            fill_value = 0.0
                        corrected_df[f] = corrected_df[f].fillna(float(fill_value))

                combat_replacements = pd.DataFrame(
                    [
                        {
                            "nonfinite_values_replaced": n_vals_replaced,
                            "nonfinite_features_replaced": n_feats_replaced,
                            "zero_variance_features_skipped": skipped_features,
                            "within_batch_constant_features_skipped": int(residual_skipped.sum()),
                        }
                    ]
                )

                # Expose the matched pre-/post-ComBat matrices (same transformed
                # basis) so callers can plot before/after distributions per feature.
                combat_input = X_global[combat_features]
                combat_corrected = corrected_df

                # Re-calculate statistics on the ComBat-corrected matrix. All
                # three tests must run on the corrected data so the "after" table
                # reflects the correction; passing the raw matrix here left the
                # rank (Kruskal/epsilon^2) and variance (Levene) columns identical
                # to the uncorrected table, hiding ComBat's effect on them.
                combat_feature_stats = _compute_feature_level_stats(
                    corrected_df,
                    corrected_df,
                    batch_series,
                )
                combat_stats_annotated = _annotate_features(combat_feature_stats, catalog_df)

                # Re-calculate PCA/PERMANOVA on ComBat corrected matrix
                diag_c, scores_c, pca_c = _compute_global_diagnostics(
                    corrected_df,
                    batch_series,
                    "combat",
                    permanova_components,
                    permutations,
                    random_state,
                )
                global_rows.append(diag_c)
                pca_results[("combat", "scores")] = scores_c
                pca_results[("combat", "pca")] = pca_c

    # 9. Form high-level summary tables
    dataset_summary = pd.DataFrame(
        [
            {
                "n_samples": X_df.shape[0],
                "n_features_raw": X_df.shape[1],
                "n_features_selected": len(features_to_analyze),
                "n_features_kept_qc": len(kept_features),
                "global_missing_strategy": global_missing_strategy,
                "n_samples_global": X_global.shape[0],
                "n_features_global": X_global.shape[1],
                "features_excluded_from_global": len(kept_features) - X_global.shape[1],
                "samples_excluded_from_global": X_df.shape[0] - X_global.shape[0],
                "n_batches": batch_series.nunique(),
                "median_missing_fraction": float(qc_table["missing_fraction"].median()),
                "features_removed_qc": int((~qc_table["keep"]).sum()),
            }
        ]
    )

    batch_counts = batch_series.value_counts().sort_index().reset_index(name="n_samples")
    # Rename positionally: reset_index names the label column after the Series
    # (not "index") whenever the batch Series carries a name, which is the norm.
    batch_counts.columns = ["Batch", "n_samples"]
    global_summary = pd.DataFrame(global_rows)

    feature_summaries = []
    # Raw feature level summary
    feature_summaries.append(
        {
            "matrix": "raw_transformed",
            "n_features": len(feature_stats),
            "median_eta_squared": float(feature_stats["eta_squared"].median()),
            "p90_eta_squared": float(feature_stats["eta_squared"].quantile(0.90)),
            "median_epsilon_squared": float(feature_stats["epsilon_squared"].median()),
            "p90_epsilon_squared": float(feature_stats["epsilon_squared"].quantile(0.90)),
            "anova_q_le_0_05": int((feature_stats["anova_q"] <= 0.05).sum()),
            "kruskal_q_le_0_05": int((feature_stats["kruskal_q"] <= 0.05).sum()),
            "levene_q_le_0_05": int((feature_stats["levene_q"] <= 0.05).sum()),
        }
    )

    if not combat_stats_annotated.empty:
        feature_summaries.append(
            {
                "matrix": "combat",
                "n_features": len(combat_stats_annotated),
                "median_eta_squared": float(combat_stats_annotated["eta_squared"].median()),
                "p90_eta_squared": float(combat_stats_annotated["eta_squared"].quantile(0.90)),
                "median_epsilon_squared": float(
                    combat_stats_annotated["epsilon_squared"].median()
                ),
                "p90_epsilon_squared": float(
                    combat_stats_annotated["epsilon_squared"].quantile(0.90)
                ),
                "anova_q_le_0_05": int((combat_stats_annotated["anova_q"] <= 0.05).sum()),
                "kruskal_q_le_0_05": int((combat_stats_annotated["kruskal_q"] <= 0.05).sum()),
                "levene_q_le_0_05": int((combat_stats_annotated["levene_q"] <= 0.05).sum()),
            }
        )
    feature_summary = pd.DataFrame(feature_summaries)

    results_dict = {
        "dataset_summary": dataset_summary,
        "batch_counts": batch_counts,
        "global_diagnostics": global_summary,
        "feature_summary": feature_summary,
        "feature_qc": qc_table,
        "feature_stats": feature_stats_annotated,
    }

    if not combat_stats_annotated.empty:
        results_dict["combat_feature_stats"] = combat_stats_annotated
        results_dict["combat_adjustment_notes"] = combat_replacements

    # Hidden keys (skipped by the Excel export) for plotting/inspection: the PCA
    # coordinates, the batch labels, and the matched pre-/post-ComBat matrices.
    results_dict["_pca_results"] = pca_results
    results_dict["_batch_series"] = batch_series
    if not combat_corrected.empty:
        results_dict["_combat_input"] = combat_input
        results_dict["_combat_corrected"] = combat_corrected
    return results_dict


def _batch_effects_number_format(col_name: str, val: float) -> str | None:
    """Excel number format for a finite numeric batch-effects cell."""
    if "_p" in col_name or "_q" in col_name:
        return "0.00E+00" if val < 0.0001 else "0.0000"
    if "variance" in col_name or "missing" in col_name or "eta" in col_name:
        return "0.000"
    return "0.00"


def write_batch_effects_excel(results: dict[str, pd.DataFrame], path: str | Path) -> None:
    """Export batch effect analysis results to a highly formatted Excel workbook.

    Parameters
    ----------
    results : dict[str, pd.DataFrame]
        The results dictionary returned by compute_batch_effects.
    path : str or Path
        Target file path for the Excel workbook.
    """
    # Skip internal tracking entries (prefixed with "_").
    sheets = {name: df for name, df in results.items() if not name.startswith("_")}
    write_styled_workbook(sheets, path, _batch_effects_number_format)


def _embed_2d(
    scores: pd.DataFrame, method: str, *, random_state: int = 42
) -> tuple[pd.DataFrame, str]:
    """Return 2D scatter coordinates for a batch-effect plot, plus a method label.

    ``"pca"`` returns the first two principal components (distance-preserving, so
    it matches the quantitative PERMANOVA/kBET/LISI diagnostics). ``"tsne"`` and
    ``"umap"`` are nonlinear, *visualisation-only* embeddings computed on the PCA
    scores: they are not distance-preserving and must not be used to quantify
    batch effects. UMAP needs the optional ``umap-learn`` dependency and falls
    back to PCA (with a warning) when it is missing.
    """
    method = method.lower()
    if method not in ("pca", "tsne", "umap"):
        raise ValueError(f"Unknown embedding {method!r}; choose 'pca', 'tsne', or 'umap'.")

    if method == "pca" or scores.shape[1] < 2:
        xy = scores.iloc[:, :2].copy()
        xy.columns = ["E1", "E2"]
        return xy, "PCA"

    data = scores.to_numpy()
    if method == "tsne":
        from sklearn.manifold import TSNE

        perplexity = float(min(30.0, max(5.0, (len(scores) - 1) / 3.0)))
        emb = TSNE(
            n_components=2, init="pca", perplexity=perplexity, random_state=random_state
        ).fit_transform(data)
        return pd.DataFrame(emb, index=scores.index, columns=["E1", "E2"]), "t-SNE"

    try:
        import umap
    except ImportError:
        warnings.warn(
            "UMAP embedding requires the optional `umap-learn` dependency "
            "(pip install 'eigenradiomics[embedding]'); falling back to PCA.",
            UserWarning,
            stacklevel=2,
        )
        xy = scores.iloc[:, :2].copy()
        xy.columns = ["E1", "E2"]
        return xy, "PCA"
    emb = umap.UMAP(n_components=2, random_state=random_state).fit_transform(data)
    return pd.DataFrame(emb, index=scores.index, columns=["E1", "E2"]), "UMAP"


def plot_batch_effects(
    results: dict[str, pd.DataFrame],
    path: str | Path | None = None,
    primary_alpha: float = 0.05,
    title: str | None = None,
    embedding: str = "pca",
    dpi: int = 300,
    save_pdf: bool = False,
    save_tiff: bool = False,
) -> plt.Figure:
    """Generate accessible, OUP-compliant scientific embedding scatterplots and histograms.

    Parameters
    ----------
    results : dict[str, pd.DataFrame]
        The results dictionary returned by compute_batch_effects.
    path : str or Path, optional
        If provided, saves the figure to the specified path.
    primary_alpha : float
        FDR alpha cutoff displayed on the ANOVA q-value histogram.
    title : str, optional
        Figure title.
    embedding : {"pca", "tsne", "umap"}, default="pca"
        2D embedding for the scatter panels. ``"pca"`` plots PC1/PC2. ``"tsne"``
        and ``"umap"`` are nonlinear, visualisation-only embeddings computed on the
        PCA scores (they do not change the quantitative diagnostics). ``"umap"``
        needs the optional ``umap-learn`` dependency and falls back to PCA if
        unavailable.
    dpi : int, default=300
        The resolution in dots per inch (DPI) for saving the image.
    save_pdf : bool, default=False
        Whether to also save a PDF copy of the plot. Enabled globally by the
        ``SAVE_PDF`` environment variable.
    save_tiff : bool, default=False
        Whether to also save a TIFF copy of the plot. Enabled globally by the
        ``SAVE_TIFF`` environment variable. DPI is set by the ``TIFF_DPI`` environment
        variable (falling back to ``dpi``).

    Returns
    -------
    fig : matplotlib.pyplot.Figure
        The created figure object.
    """
    apply_science_style(figure_titlesize=14)

    pca_results = results.get("_pca_results", {})
    batch_series = results.get("_batch_series", pd.Series(dtype=float))
    feature_stats = results["feature_stats"]

    has_combat = ("combat", "scores") in pca_results
    has_pca = ("raw_transformed", "scores") in pca_results

    n_cols = 1 + int(has_combat) + 1  # PCA panels + ANOVA q-value panel
    fig, axes = plt.subplots(
        1, n_cols, figsize=(4 * n_cols, 4), sharey=False, layout="constrained"
    )
    if n_cols == 1:  # pragma: no cover - always >= 2 panels (PCA + histogram)
        axes = [axes]

    ax_idx = 0
    text_bbox = dict(facecolor="white", edgecolor="0.8", boxstyle="round,pad=0.2", alpha=0.9)

    def _draw_scatter(ax: plt.Axes, scores_df: pd.DataFrame, pca_model: PCA, when: str) -> None:
        batches_subset = batch_series.loc[scores_df.index].astype(str)
        xy, emb_label = _embed_2d(scores_df, embedding)
        # Redundant encoding: each batch gets a distinct marker shape AND an
        # Okabe-Ito colour, so groups stay separable without relying on colour.
        for i, b in enumerate(sorted(batches_subset.unique())):
            mask = (batches_subset == b).to_numpy()
            ax.scatter(
                xy.loc[mask, "E1"],
                xy.loc[mask, "E2"],
                label=f"Batch {b}",
                marker=CVD_MARKERS[i % len(CVD_MARKERS)],
                color=OKABE_ITO[i % len(OKABE_ITO)],
                alpha=0.85,
                edgecolor="0.25",
                linewidth=0.5,
                s=30,
            )
        ax.set_title(f"{emb_label} {when} ComBat", weight="bold", pad=12)
        if emb_label == "PCA":
            ax.set_xlabel(f"PC1 ({pca_model.explained_variance_ratio_[0] * 100:.1f}%)")
            ax.set_ylabel(f"PC2 ({pca_model.explained_variance_ratio_[1] * 100:.1f}%)")
        else:
            ax.set_xlabel(f"{emb_label} 1")
            ax.set_ylabel(f"{emb_label} 2")
        ax.grid(True, linestyle=":", alpha=0.5)

    # 1. Embedding Before ComBat
    if has_pca:
        ax = axes[ax_idx]
        _draw_scatter(
            ax,
            pca_results[("raw_transformed", "scores")],
            pca_results[("raw_transformed", "pca")],
            "Before",
        )
        ax.legend(frameon=True, facecolor="white", fontsize=8, edgecolor="0.8")
        ax_idx += 1

    # 2. Embedding After ComBat
    if has_combat:
        ax = axes[ax_idx]
        _draw_scatter(
            ax,
            pca_results[("combat", "scores")],
            pca_results[("combat", "pca")],
            "After",
        )
        ax_idx += 1

    # 3. ANOVA q-value Histogram
    ax = axes[ax_idx]
    q_vals = feature_stats["anova_q"].dropna().to_numpy()

    ax.hist(
        q_vals,
        bins=np.arange(0.0, 1.05, 0.05),
        color="#CD5C5C",  # Warm Indian Red
        edgecolor="0.25",
        linewidth=0.8,
        alpha=0.85,
    )

    ax.set_title("ANOVA FDR q-values", weight="bold", pad=12)
    ax.set_xlabel("FDR q-value", labelpad=6)
    ax.set_ylabel("Feature Count", labelpad=6)
    ax.grid(True, linestyle=":", alpha=0.5)

    # Summary box
    significant_count = int((q_vals <= primary_alpha).sum())
    percent_sig = (significant_count / len(q_vals)) * 100 if len(q_vals) > 0 else 0.0
    summary_str = (
        f"Features: {len(q_vals)}\nq <= {primary_alpha}: {significant_count} ({percent_sig:.1f}%)"
    )

    ax.text(
        0.95,
        0.95,
        summary_str,
        transform=ax.transAxes,
        fontsize=9,
        verticalalignment="top",
        horizontalalignment="right",
        bbox=text_bbox,
    )

    # Reference cut line
    ax.axvline(primary_alpha, color="#D32F2F", linestyle="--", linewidth=1.5)
    ylim = ax.get_ylim()
    ax.text(
        primary_alpha + 0.03,
        ylim[1] * 0.5,
        f"q = {primary_alpha}",
        color="#D32F2F",
        weight="bold",
        fontsize=9,
        bbox=dict(facecolor="white", edgecolor="#D32F2F", boxstyle="round,pad=0.2", alpha=0.9),
    )

    # Label subfigures (A, B, C ...) to match the reproducibility figures.
    for i, panel_ax in enumerate(axes):
        panel_ax.annotate(
            chr(ord("A") + i),
            xy=(0.0, 1.0),
            xycoords="axes fraction",
            xytext=(-2.0, 6.0),
            textcoords="offset points",
            fontsize=14,
            fontweight="bold",
            va="bottom",
            ha="right",
            annotation_clip=False,
        )

    if title is not None:
        fig.suptitle(title, weight="bold", fontsize=12)

    from eigenradiomics.feature_models import _wrap_wide_text

    _wrap_wide_text(fig)  # a long title or axis title wraps; the layout follows at the save
    # Constrained layout manages spacing; disable bbox_inches="tight" on save so
    # it does not fight the layout engine or clip the out-of-axes panel letters.
    _save_figure(fig, path, dpi, save_pdf, save_tiff, bbox_inches=None)

    return fig
