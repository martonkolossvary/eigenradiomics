"""Post-reduction functional analysis, hub identification, and group enrichment.

Provides transcriptomics-inspired metrics adapted for radiomics features:
- **Module/Component Membership (k_ME)**: Correlation between raw features and eigengenes.
- **Hub Feature Identification**: Extracting physical features representing each module.
- **Group/Family Over-Representation Analysis (ORA)**: Hypergeometric / Fisher's Exact tests
  to identify significant enrichment of feature groups within modules.
"""

from __future__ import annotations

import warnings
from collections.abc import Sequence
from typing import Any

import numpy as np
import pandas as pd
from numpy.typing import NDArray
from scipy import stats

from eigenradiomics._stats import _fdr_correct


def effective_number_of_features(corr: pd.DataFrame | NDArray, method: str = "li_ji") -> float:
    """Return the effective number of independent features of a correlation matrix.

    The eigenvalues of the correlation matrix, clipped at 0, give the number.
    ``"li_ji"`` (Li and Ji, 2005, Heredity 95:221) sums ``1[lambda >= 1] +
    (lambda - floor(lambda))`` over the eigenvalues. ``"galwey"`` (Galwey, 2009,
    Genet Epidemiol 33:559) is ``(sum sqrt(lambda))**2 / sum(lambda)``. The
    eigenvalues are rounded to 10 decimals first, so that floating-point noise
    cannot change ``floor(lambda)``. Use it,
    for example, for a Bonferroni-type threshold over correlated features
    (``0.05 / M_eff``).

    Parameters
    ----------
    corr : DataFrame or ndarray of shape (n_features, n_features)
        A symmetric correlation matrix without missing values.
    method : {"li_ji", "galwey"}, default="li_ji"
        The estimator.

    Returns
    -------
    float
        From 1 (all features perfectly correlated) to ``n_features`` (none
        correlated).
    """
    if method not in {"li_ji", "galwey"}:
        raise ValueError(f"method must be 'li_ji' or 'galwey', got {method!r}.")
    values = np.asarray(corr, dtype=float)
    if values.ndim != 2 or values.shape[0] != values.shape[1]:
        raise ValueError(f"corr must be a square matrix, got shape {values.shape}.")
    if not np.isfinite(values).all():
        raise ValueError("corr has missing or infinite values.")
    if not np.allclose(values, values.T):
        raise ValueError("corr must be symmetric.")
    # Round off floating-point noise, so that an eigenvalue of 4 does not fall to 3 in floor().
    eigenvalues = np.clip(np.round(np.linalg.eigvalsh(values), 10), 0.0, None)
    if method == "li_ji":
        return float(np.sum((eigenvalues >= 1) + eigenvalues - np.floor(eigenvalues)))
    return float(np.sqrt(eigenvalues).sum() ** 2 / eigenvalues.sum())


def compute_module_membership(
    X: pd.DataFrame | NDArray,
    eigengenes: pd.DataFrame | NDArray | None = None,
    *,
    reducer: Any = None,
    method: str = "spearman",
) -> pd.DataFrame:
    """Compute Module Membership (k_ME) for features across eigengenes/components.

    Module Membership (k_ME) is defined as the correlation coefficient between each
    individual feature and the module/component eigengene. This indicates how strongly
    each feature aligns with the holistic representation of each cluster/module.

    Parameters
    ----------
    X : array-like of shape (n_samples, n_features)
        Original feature matrix. Can be a pandas DataFrame or numpy array.
    eigengenes : array-like of shape (n_samples, n_components), optional
        Eigengene/reduced coordinate matrix. If None, `reducer` must be provided.
    reducer : BaseReducer, optional
        Fitted reducer used to compute eigengenes on the fly if `eigengenes` is None.
    method : {"spearman", "pearson", "kendall"}, default="spearman"
        Correlation method. Spearman is recommended for robustness to monotonic non-linearities.

    Returns
    -------
    k_ME : pandas.DataFrame of shape (n_features, n_components)
        Correlation values, indexed by feature name, with columns naming the components.
    """
    if eigengenes is None and reducer is None:
        raise ValueError("Either 'eigengenes' or a fitted 'reducer' must be provided.")
    if method not in {"spearman", "pearson", "kendall"}:
        raise ValueError(f"method must be 'spearman', 'pearson', or 'kendall', got {method!r}.")

    feature_names: Sequence[str] | None = None
    if isinstance(X, pd.DataFrame):
        X_arr = X.to_numpy()
        feature_names = X.columns
    else:
        X_arr = np.asarray(X)

    if reducer is not None:
        if not hasattr(reducer, "transform"):
            raise TypeError("Provided 'reducer' is not a valid scikit-learn estimator.")
        Y = reducer.transform(X)
        if isinstance(X, pd.DataFrame):
            feature_names = X.columns
        elif hasattr(reducer, "feature_names_in_"):
            feature_names = reducer.feature_names_in_

        # Determine column names for components
        if hasattr(reducer, "module_names_") and hasattr(reducer, "module_loadings_"):
            # WGCNAReducer: name each column by its module. A module can have
            # fewer components than requested, so count the stored loadings.
            comp_names = []
            for mod in reducer.module_names_:
                loadings = np.asarray(reducer.module_loadings_[mod])
                n_comp = loadings.shape[1] if loadings.ndim == 2 else 1
                if reducer.n_module_components == 1:
                    comp_names.append(mod)
                else:
                    comp_names.extend(f"{mod}_{comp}" for comp in range(n_comp))
        else:
            comp_names = list(reducer.get_feature_names_out())
    else:
        Y = np.asarray(eigengenes)
        if isinstance(eigengenes, pd.DataFrame):
            comp_names = list(eigengenes.columns)
            if isinstance(X, pd.DataFrame) and len(eigengenes) == len(X):
                # Pair samples by index label, not by row position.
                if not (eigengenes.index.is_unique and X.index.is_unique) or set(
                    eigengenes.index
                ) != set(X.index):
                    raise ValueError(
                        "X and eigengenes must have the same unique index labels; "
                        "pass NumPy arrays for positional pairing."
                    )
                Y = eigengenes.loc[X.index].to_numpy()
        else:
            comp_names = [f"component_{i}" for i in range(Y.shape[1])]

    Y_arr = np.asarray(Y)

    if X_arr.shape[0] != Y_arr.shape[0]:
        raise ValueError(
            f"Row count mismatch: X has {X_arr.shape[0]} samples, "
            f"but eigengenes have {Y_arr.shape[0]} samples."
        )

    n_features = X_arr.shape[1]
    n_components = Y_arr.shape[1]

    k_ME_matrix = np.zeros((n_features, n_components))

    for f_idx in range(n_features):
        x_vals = X_arr[:, f_idx]
        for c_idx in range(n_components):
            y_vals = Y_arr[:, c_idx]
            if method == "pearson":
                corr, _ = stats.pearsonr(x_vals, y_vals)
            elif method == "kendall":
                corr, _ = stats.kendalltau(x_vals, y_vals)
            else:
                corr, _ = stats.spearmanr(x_vals, y_vals)
            k_ME_matrix[f_idx, c_idx] = corr

    if feature_names is None:
        feature_names = [f"feat_{i}" for i in range(n_features)]

    return pd.DataFrame(k_ME_matrix, index=feature_names, columns=comp_names)


def identify_hub_features(
    X: pd.DataFrame | NDArray,
    cluster_labels: pd.Series | dict[str, str | int] | Sequence[Any],
    eigengenes: pd.DataFrame | NDArray | None = None,
    *,
    reducer: Any = None,
    top_n: int = 1,
    method: str = "spearman",
) -> pd.DataFrame:
    """Identify the top hub features for each module/cluster.

    Hub features are defined as the individual features within each cluster
    that have the highest absolute correlation (k_ME) with their assigned
    cluster's eigengene.

    Each cluster label must name an eigengene column: the label itself, or
    ``"<label>_0"`` (the first component of a multi-component WGCNA module).
    A cluster without a matching column is skipped with a warning; the function
    never maps a label to a column by position.

    Parameters
    ----------
    X : array-like of shape (n_samples, n_features)
        Original feature matrix.
    cluster_labels : pd.Series, dict, or sequence of shape (n_features,)
        Module / cluster assignment per feature.
    eigengenes : array-like of shape (n_samples, n_components), optional
        Eigengene coordinates. If None, `reducer` must be provided.
    reducer : BaseReducer, optional
        Fitted reducer used to compute eigengenes on the fly if `eigengenes` is None.
    top_n : int, default=1
        Number of top hub features to return per cluster.
    method : {"spearman", "pearson", "kendall"}, default="spearman"
        Correlation method for module membership estimation.

    Returns
    -------
    hubs : pandas.DataFrame
        DataFrame listing the identified hub features.
        Columns: `cluster`, `feature`, `k_ME`, `rank`.
    """
    k_me = compute_module_membership(X, eigengenes, reducer=reducer, method=method)

    if isinstance(X, pd.DataFrame):
        feature_names = list(X.columns)
    elif reducer is not None and hasattr(reducer, "feature_names_in_"):
        feature_names = list(reducer.feature_names_in_)
    else:
        feature_names = [f"feat_{i}" for i in range(X.shape[1])]

    if isinstance(cluster_labels, pd.Series):
        labels_series = cluster_labels
    else:
        if isinstance(cluster_labels, dict):
            labels_series = pd.Series(cluster_labels)
        else:
            labels_series = pd.Series(cluster_labels, index=feature_names)

    labels_series = labels_series.reindex(k_me.index)

    unique_clusters = sorted(labels_series.dropna().unique())
    hub_records = []
    skipped: list[Any] = []

    for cluster in unique_clusters:
        cluster_mask = labels_series == cluster
        cluster_features = k_me.index[cluster_mask]

        col_name = next(
            (c for c in (cluster, str(cluster), f"{cluster}_0") if c in k_me.columns), None
        )
        if col_name is None:
            skipped.append(cluster)
            continue

        cluster_kme = k_me.loc[cluster_features, col_name]
        sorted_kme = cluster_kme.abs().sort_values(ascending=False)

        top_features = sorted_kme.index[:top_n]
        for rank_idx, feat in enumerate(top_features):
            original_val = cluster_kme.loc[feat]
            hub_records.append(
                {
                    "cluster": cluster,
                    "feature": feat,
                    "k_ME": original_val,
                    "rank": rank_idx + 1,
                }
            )

    if skipped:
        warnings.warn(
            f"{len(skipped)} cluster label(s) have no matching eigengene column and were "
            f"skipped: {', '.join(map(str, skipped[:5]))}.",
            UserWarning,
            stacklevel=2,
        )
    return pd.DataFrame(hub_records, columns=["cluster", "feature", "k_ME", "rank"])


def _single_column_enrichment(
    c_series: pd.Series,
    g_series: pd.Series,
    method: str,
    alternative: str,
) -> pd.DataFrame:
    """Run over-representation analysis between a cluster Series and a group Series."""
    common_idx = c_series.index.intersection(g_series.index)
    if len(common_idx) == 0:
        if len(c_series) == 0 or len(g_series) == 0:
            return pd.DataFrame(
                columns=[
                    "cluster",
                    "group",
                    "n_overlap",
                    "cluster_size",
                    "group_size",
                    "total_features",
                    "p_value",
                    "fdr_q_value",
                    "odds_ratio",
                ]
            )
        raise ValueError(
            "No overlapping feature names between cluster labels and group assignments."
        )

    c_sub = c_series.loc[common_idx]
    g_sub = g_series.loc[common_idx]
    # A feature without a cluster or group label is not part of the universe.
    labelled = c_sub.notna() & g_sub.notna()
    c_sub, g_sub = c_sub[labelled], g_sub[labelled]

    unique_clusters = sorted(c_sub.unique())
    unique_groups = sorted(g_sub.unique())
    total_n = int(labelled.sum())

    records = []

    for cluster in unique_clusters:
        for group in unique_groups:
            cluster_mask = c_sub == cluster
            group_mask = g_sub == group

            a = int((cluster_mask & group_mask).sum())
            b = int((cluster_mask & ~group_mask).sum())
            c = int((~cluster_mask & group_mask).sum())
            d = int((~cluster_mask & ~group_mask).sum())

            table = np.array([[a, b], [c, d]])

            if method == "fisher":
                res = stats.fisher_exact(table, alternative=alternative)
                odds_ratio = float(res.statistic)
                p_val = float(res.pvalue)
            elif method == "chi2":
                odds_ratio = (
                    float((a * d) / (b * c))
                    if (b * c) > 0
                    else (float(np.inf) if a * d > 0 else float(np.nan))
                )
                try:
                    chi2_res = stats.chi2_contingency(table, correction=True)
                    if alternative == "two-sided":
                        p_val = float(chi2_res.pvalue)
                    else:
                        # One-sided test: signed root of the 1-df statistic.
                        z = np.sign(a - chi2_res.expected_freq[0, 0]) * np.sqrt(chi2_res.statistic)
                        p_val = float(
                            stats.norm.sf(z) if alternative == "greater" else stats.norm.cdf(z)
                        )
                except ValueError:
                    p_val = float(np.nan)
            elif method == "hypergeometric":
                odds_ratio = (
                    float((a * d) / (b * c))
                    if (b * c) > 0
                    else (float(np.inf) if a * d > 0 else float(np.nan))
                )
                M = total_n
                n_pop = a + c
                n_draw = a + b
                if alternative == "greater":
                    p_val = float(stats.hypergeom.sf(a - 1, M, n_pop, n_draw))
                elif alternative == "less":
                    p_val = float(stats.hypergeom.cdf(a, M, n_pop, n_draw))
                else:  # two-sided
                    res = stats.fisher_exact(table, alternative="two-sided")
                    p_val = float(res.pvalue)
            else:
                raise ValueError(
                    f"method must be 'fisher', 'chi2', or 'hypergeometric', got {method!r}."
                )

            records.append(
                {
                    "cluster": cluster,
                    "group": group,
                    "n_overlap": a,
                    "cluster_size": a + b,
                    "group_size": a + c,
                    "total_features": total_n,
                    "p_value": p_val,
                    "odds_ratio": odds_ratio,
                }
            )

    return pd.DataFrame(records)


def compute_group_enrichment(
    cluster_labels: pd.Series | dict[str, str | int] | Sequence[Any],
    group_assignments: Any,
    *,
    feature_names: Sequence[str] | None = None,
    columns: str | Sequence[str] | None = None,
    method: str = "fisher",
    alternative: str = "greater",
) -> pd.DataFrame:
    """Perform Over-Representation Analysis (ORA) of groups within clusters.

    Tests whether features belonging to a particular functional group or metadata
    category (e.g., radiomics feature families, filter classes, compartments) are
    statistically enriched within specific modules.

    Parameters
    ----------
    cluster_labels : pd.Series, dict, or sequence
        Module / cluster assignment per feature, or mapping from feature to cluster.
    group_assignments : FeatureCatalog, pd.DataFrame, pd.Series, dict, or sequence
        Group assignments per feature or a catalog table.
    feature_names : sequence of str, optional
        Names of features, used to align inputs if passed as simple sequences.
    columns : str or sequence of str, optional
        When group_assignments is a FeatureCatalog or DataFrame, columns to test
        (e.g., ``["family", "family_group"]``). If None, tests all eligible string columns.
    method : {"fisher", "chi2", "hypergeometric"}, default="fisher"
        Statistical test to evaluate over-representation.
    alternative : {"greater", "less", "two-sided"}, default="greater"
        Alternative hypothesis direction. For ``"chi2"`` a one-sided p-value
        comes from the signed square root of the Yates-corrected statistic.

    Returns
    -------
    enrichment : pandas.DataFrame
        Detailed over-representation results table. Features without a cluster
        or a group label are not part of the background (``total_features``).
        Columns: `cluster`, `group`, `n_overlap`, `cluster_size`, `group_size`,
                 `total_features`, `p_value`, `fdr_q_value`, `odds_ratio`
                 (and `catalog_column` when multi-column/catalog input is used).
    """
    valid_methods = {"fisher", "chi2", "hypergeometric"}
    if method not in valid_methods:
        raise ValueError(f"method must be one of {valid_methods}, got {method!r}.")
    valid_alts = {"greater", "less", "two-sided"}
    if alternative not in valid_alts:
        raise ValueError(f"alternative must be one of {valid_alts}, got {alternative!r}.")

    # Coerce cluster_labels to Series
    if isinstance(cluster_labels, pd.Series):
        c_series = cluster_labels
    elif isinstance(cluster_labels, dict):
        c_series = pd.Series(cluster_labels)
    else:
        if feature_names is None:
            raise ValueError("feature_names is required when cluster_labels is a sequence.")
        c_series = pd.Series(cluster_labels, index=feature_names)

    # Check if group_assignments is a FeatureCatalog or DataFrame
    cat_frame = None
    if hasattr(group_assignments, "frame") and isinstance(group_assignments.frame, pd.DataFrame):
        cat_frame = group_assignments.frame.set_index("feature")
    elif isinstance(group_assignments, pd.DataFrame):
        if "feature" in group_assignments.columns:
            cat_frame = group_assignments.set_index("feature")
        else:
            cat_frame = group_assignments

    if cat_frame is not None:
        if columns is not None:
            cols_to_run = [columns] if isinstance(columns, str) else list(columns)
        else:
            cols_to_run = [
                c
                for c in cat_frame.columns
                if cat_frame[c].dtype == "object"
                or isinstance(cat_frame[c].dtype, pd.CategoricalDtype)
                or cat_frame[c].dtype == "string"
            ]
            if not cols_to_run:
                cols_to_run = list(cat_frame.columns)

        missing_cols = [c for c in cols_to_run if c not in cat_frame.columns]
        if missing_cols:
            raise ValueError(f"Columns not found in catalog: {missing_cols}")

        all_results = []
        for col in cols_to_run:
            g_series = cat_frame[col].dropna()
            col_df = _single_column_enrichment(c_series, g_series, method, alternative)
            if len(col_df) > 0:
                col_df.insert(0, "catalog_column", col)
                col_df["fdr_q_value"] = _fdr_correct(col_df["p_value"].to_numpy())
                all_results.append(col_df)

        if all_results:
            return pd.concat(all_results, ignore_index=True)
        return pd.DataFrame(
            columns=[
                "catalog_column",
                "cluster",
                "group",
                "n_overlap",
                "cluster_size",
                "group_size",
                "total_features",
                "p_value",
                "fdr_q_value",
                "odds_ratio",
            ]
        )

    # Single Series / dict / sequence
    if isinstance(group_assignments, pd.Series):
        g_series = group_assignments
    elif isinstance(group_assignments, dict):
        g_series = pd.Series(group_assignments)
    else:
        if feature_names is None:
            raise ValueError("feature_names is required when group_assignments is a sequence.")
        g_series = pd.Series(group_assignments, index=feature_names)

    df = _single_column_enrichment(c_series, g_series, method, alternative)
    if len(df) > 0:
        df["fdr_q_value"] = _fdr_correct(df["p_value"].to_numpy())
    else:
        df["fdr_q_value"] = np.nan

    return df


def compute_module_stability(
    reducer: Any,
    X: pd.DataFrame | NDArray,
    *,
    n_resamples: int = 100,
    fraction: float = 0.8,
    random_state: int | None = 42,
    n_jobs: int | None = None,
) -> dict[str, pd.DataFrame]:
    """How stable the modules of a module reducer are over subsamples of the patients.

    1. Fit a clone of *reducer* on all rows. Its modules are the reference.
    2. Draw *fraction* of the rows without replacement, *n_resamples* times, and
       fit a clone on each draw. Draws without replacement give no repeated rows,
       which would add ties to the rank correlations.
    3. For each reference module, take the Jaccard index with the best-matching
       module of each draw (Hennig 2007). A module that a draw dissolves gets 0.

    Hennig (2007) calls a mean Jaccard index of 0.75 or more stable, and one of
    0.5 or less dissolved. Wiwie et al. (2015) found that the silhouette alone
    can pick a poor number of modules when groups overlap, so check it here.

    Parameters
    ----------
    reducer : BaseModuleReducer
        A module reducer (fitted or not); only its parameters are used.
    X : DataFrame or array of shape (n_samples, n_features)
        The data of the fit.
    n_resamples : int, default=100
        The number of draws.
    fraction : float, default=0.8
        The share of the rows in each draw, in (0, 1).
    random_state : int, optional, default=42
        The seed of the draws (as in ``compute_reproducibility``).
    n_jobs : int, optional
        Parallel fits (threads).

    Returns
    -------
    tables : dict of DataFrame
        ``"modules"``: for each reference module, its size, the mean and the SD
        of the Jaccard index, and the share of draws below 0.5 and above 0.75.
        ``"features"``: for each module feature, its module and the share of
        draws in which it stays with most of its module (its module in the draw
        holds more than half of the reference members).
    """
    from joblib import Parallel, delayed
    from sklearn.base import clone

    if isinstance(n_resamples, bool) or not isinstance(n_resamples, (int, np.integer)):
        raise ValueError(f"n_resamples must be a positive integer, got {n_resamples!r}.")
    if n_resamples < 1:
        raise ValueError(f"n_resamples must be a positive integer, got {n_resamples!r}.")
    if not isinstance(fraction, (int, float)) or not 0 < fraction < 1:
        raise ValueError(f"fraction must be a number in (0, 1), got {fraction!r}.")
    data = X if isinstance(X, pd.DataFrame) else pd.DataFrame(np.asarray(X))
    n_rows = len(data)
    size = int(round(fraction * n_rows))
    if size < 3:
        raise ValueError(
            f"Each draw needs at least 3 rows; fraction * n_samples gives {size}. "
            "Raise fraction or give more rows."
        )
    rng = np.random.default_rng(random_state)
    draws = [np.sort(rng.choice(n_rows, size=size, replace=False)) for _ in range(n_resamples)]

    def modules_of(rows: NDArray | None) -> dict[str, set[str]]:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            model = clone(reducer).fit(data if rows is None else data.iloc[rows])
        assignments = model.get_module_assignments()
        return {m: set(map(str, f)) for m, f in assignments.items() if m != "grey"}

    reference = modules_of(None)
    fits = Parallel(n_jobs=n_jobs, prefer="threads")(delayed(modules_of)(rows) for rows in draws)
    jaccard: dict[str, list[float]] = {module: [] for module in reference}
    together: dict[tuple[str, str], int] = {}
    for draw in fits:
        module_of = {feature: other for other, members in draw.items() for feature in members}
        for module, members in reference.items():
            jaccard[module].append(
                max((len(members & m) / len(members | m) for m in draw.values()), default=0.0)
            )
            for feature in members:
                home = draw.get(module_of.get(feature, ""), set())
                stays = len(home & members) > len(members) / 2
                together[module, feature] = together.get((module, feature), 0) + int(stays)
    module_rows = []
    for module, values in jaccard.items():
        scores = np.asarray(values)
        module_rows.append(
            {
                "module": module,
                "size": len(reference[module]),
                "mean_jaccard": float(scores.mean()),
                "sd_jaccard": float(scores.std(ddof=1)) if scores.size > 1 else np.nan,
                "share_below_0_5": float((scores < 0.5).mean()),
                "share_above_0_75": float((scores > 0.75).mean()),
            }
        )
    feature_rows = [
        {"feature": feature, "module": module, "share_together": count / n_resamples}
        for (module, feature), count in sorted(together.items())
    ]
    modules = pd.DataFrame(
        module_rows,
        columns=[
            "module",
            "size",
            "mean_jaccard",
            "sd_jaccard",
            "share_below_0_5",
            "share_above_0_75",
        ],
    )
    features = pd.DataFrame(feature_rows, columns=["feature", "module", "share_together"])
    return {"modules": modules, "features": features}


def spurious_correlation_level(
    X: pd.DataFrame | NDArray,
    *,
    correlation_method: str = "spearman",
    n_permutations: int = 100,
    quantiles: Sequence[float] = (0.5, 0.95, 0.99),
    random_state: int | None = 42,
) -> pd.DataFrame:
    """How high abs(r) can be by chance, for these patients and features.

    High-dimensional data hold many spurious correlations (Clarke et al. 2008).
    Each permutation shuffles each feature on its own: the values of each
    feature stay, but no feature is linked to another. The function then
    computes abs(r) of all feature pairs, as the module reducers do.

    Parameters
    ----------
    X : DataFrame or array of shape (n_samples, n_features)
        The data, with at least 3 rows and 2 features. A pair with missing
        values uses the rows where both features have a value.
    correlation_method : str, default="spearman"
        A correlation of the module reducers: "spearman", "pearson",
        "kendall", "bicor" or "gaussian_rank".
    n_permutations : int, default=100
        The number of shuffled data sets.
    quantiles : sequence of float, default=(0.5, 0.95, 0.99)
        The quantiles to report, each in (0, 1).
    random_state : int, optional, default=42
        The seed of the shuffles.

    Returns
    -------
    levels : DataFrame
        One row for each quantile: ``quantile``; ``pair``, the quantile of
        abs(r) over the pairs of a shuffled data set (the mean over the
        permutations); and ``largest``, the quantile of the largest abs(r) of
        a shuffled data set. A module rule below ``largest`` can join features
        that have no link. For ``similarity="signed"``, the matching
        similarity is (1 + r) / 2.
    """
    from eigenradiomics.reducers._modules import CORRELATION_METHODS, _feature_correlation

    if correlation_method not in CORRELATION_METHODS:
        raise ValueError(
            f"correlation_method must be one of {list(CORRELATION_METHODS)}, "
            f"got {correlation_method!r}."
        )
    if isinstance(n_permutations, bool) or not isinstance(n_permutations, (int, np.integer)):
        raise ValueError(f"n_permutations must be a positive integer, got {n_permutations!r}.")
    if n_permutations < 1:
        raise ValueError(f"n_permutations must be a positive integer, got {n_permutations!r}.")
    levels = np.asarray(quantiles, dtype=float)
    if levels.ndim != 1 or levels.size == 0 or not ((levels > 0) & (levels < 1)).all():
        raise ValueError(f"quantiles must be numbers in (0, 1), got {quantiles!r}.")
    values = np.asarray(X, dtype=float)
    if values.ndim != 2 or values.shape[0] < 3 or values.shape[1] < 2:
        raise ValueError(f"X must have at least 3 rows and 2 features, got shape {values.shape}.")
    pairwise = bool(np.isnan(values).any())
    upper = np.triu_indices(values.shape[1], k=1)
    rng = np.random.default_rng(random_state)
    pair_levels, largest = [], []
    for _ in range(n_permutations):
        shuffled = rng.permuted(values, axis=0)  # each column on its own
        r = np.abs(_feature_correlation(shuffled, correlation_method, pairwise)[upper])
        r = r[np.isfinite(r)]
        if r.size == 0:
            raise ValueError("No feature pair has a defined correlation.")
        pair_levels.append(np.quantile(r, levels))
        largest.append(r.max())
    return pd.DataFrame(
        {
            "quantile": levels,
            "pair": np.mean(pair_levels, axis=0),
            "largest": np.quantile(largest, levels),
        }
    )


def _module_labels(solution: Any, name: str) -> pd.Series:
    """Return the module label of each feature of a fitted module reducer or a Series."""
    if isinstance(solution, pd.Series):
        labels = solution.where(solution.notna(), "grey").astype(str)
        labels.index = labels.index.astype(str)
    elif hasattr(solution, "module_labels_"):
        names = np.asarray(solution.feature_names_in_).astype(str)
        labels = pd.Series(solution.module_labels_, index=names, dtype=str)
    else:
        raise ValueError(
            f"{name} must be a fitted module reducer or a Series of module labels, "
            f"got {type(solution).__name__}."
        )
    if not labels.index.is_unique:
        raise ValueError(f"{name} has repeated feature names.")
    return labels


def compare_modules(first: Any, second: Any) -> tuple[dict[str, Any], pd.DataFrame]:
    """How well two module solutions agree.

    Each normalization can give another answer from the same data (Clarke et
    al. 2008). Fit the modules two ways, for example with two correlations or
    with and without a preprocessing step, and compare them here.

    Parameters
    ----------
    first, second : fitted module reducer or Series
        A fitted module reducer, or a Series of module labels indexed by the
        feature names ("grey" or a missing value marks an unassigned feature).
        Only the features in both solutions count.

    Returns
    -------
    agreement : dict
        ``adjusted_rand_index`` of the two labelings over the shared features
        (grey counts as one label; 1 is the same partition, and about 0 is the
        agreement of chance), ``n_features`` (the shared features), and
        ``n_modules_first`` and ``n_modules_second`` (without grey).
    table : DataFrame
        One row for each module of *first*, the largest first: ``module``,
        ``size``, ``match`` (the module of *second* with the highest Jaccard
        index, or None without overlap), ``match_size``, ``shared``,
        ``jaccard``, and ``grey`` (the module features that are grey in
        *second*).
    """
    from sklearn.metrics import adjusted_rand_score

    a, b = _module_labels(first, "first"), _module_labels(second, "second")
    shared = a.index.intersection(b.index, sort=False)
    if shared.empty:
        raise ValueError("first and second have no feature in common.")
    n_only = len(a) + len(b) - 2 * len(shared)
    if n_only:
        warnings.warn(
            f"{n_only} feature(s) are in one solution only; they do not count.", stacklevel=2
        )
    a, b = a[shared], b[shared]
    modules_b = {m: set(b.index[b == m]) for m in pd.unique(b) if m != "grey"}
    rows = []
    for module in pd.unique(a):
        if module == "grey":
            continue
        members = set(a.index[a == module])
        overlap = {m: len(members & others) for m, others in modules_b.items()}
        jaccard = {m: n / len(members | modules_b[m]) for m, n in overlap.items() if n}
        match = max(jaccard, key=lambda m: jaccard[m], default=None)
        rows.append(
            {
                "module": module,
                "size": len(members),
                "match": match,
                "match_size": len(modules_b[match]) if match is not None else 0,
                "shared": overlap[match] if match is not None else 0,
                "jaccard": jaccard[match] if match is not None else 0.0,
                "grey": int((b[list(members)] == "grey").sum()),
            }
        )
    columns = ["module", "size", "match", "match_size", "shared", "jaccard", "grey"]
    table = pd.DataFrame(rows, columns=columns).sort_values("size", ascending=False, kind="stable")
    agreement = {
        "adjusted_rand_index": float(adjusted_rand_score(a.to_numpy(), b.to_numpy())),
        "n_features": len(shared),
        "n_modules_first": len(table),
        "n_modules_second": len(modules_b),
    }
    return agreement, table.reset_index(drop=True)


def _component_loadings(solution: Any, name: str) -> pd.DataFrame:
    """Return the loadings (features by components) of a fitted reducer or a DataFrame."""
    if isinstance(solution, pd.DataFrame):
        loadings = solution.astype(float)
    elif hasattr(solution, "components_") and hasattr(solution, "feature_names_in_"):
        loadings = pd.DataFrame(
            np.asarray(solution.components_, dtype=float).T,
            index=np.asarray(solution.feature_names_in_),
            columns=solution.get_feature_names_out(),
        )
    else:
        raise ValueError(
            f"{name} must be a fitted reducer with components_ or a DataFrame of loadings "
            f"(features by components), got {type(solution).__name__}."
        )
    loadings.index = loadings.index.astype(str)
    if not loadings.index.is_unique:
        raise ValueError(f"{name} has repeated feature names.")
    return loadings


def compare_components(first: Any, second: Any) -> tuple[dict[str, Any], pd.DataFrame]:
    """Match the components of two linear reductions by their loadings.

    A refit can change the sign, the order and the number of the components, so
    compare them by matching, not by column number. The Tucker congruence of two
    loading vectors is sum(a b) / sqrt(sum(a^2) sum(b^2)) over the shared
    features. The Hungarian algorithm pairs the components one to one with the
    highest total abs(congruence). Lorenzo-Seva and ten Berge (2006) call a
    congruence of 0.95 or more equal components, and 0.85 to 0.94 fair similarity.

    Parameters
    ----------
    first, second : fitted reducer or DataFrame
        A reducer with ``components_`` (for example PCA, sparse PCA, factor
        analysis, ICA, PPCA or MFA), or a DataFrame of loadings with the features
        as rows and the components as columns. Only the shared features count.

    Returns
    -------
    agreement : dict
        ``mean_congruence`` (the mean abs(congruence) of the pairs),
        ``n_pairs``, ``n_features`` (the shared features), and
        ``n_components_first`` and ``n_components_second``.
    table : DataFrame
        One row for each pair, in the order of *first*: ``first``, ``second``,
        ``congruence`` (signed: negative when the sign flipped) and
        ``abs_congruence``.
    """
    from scipy.optimize import linear_sum_assignment

    a, b = _component_loadings(first, "first"), _component_loadings(second, "second")
    shared = a.index.intersection(b.index, sort=False)
    if shared.empty:
        raise ValueError("first and second have no feature in common.")
    n_only = len(a) + len(b) - 2 * len(shared)
    if n_only:
        warnings.warn(
            f"{n_only} feature(s) are in one solution only; they do not count.", stacklevel=2
        )
    A, B = a.loc[shared].to_numpy(), b.loc[shared].to_numpy()
    with np.errstate(divide="ignore", invalid="ignore"):
        phi = (A.T @ B) / np.outer(np.linalg.norm(A, axis=0), np.linalg.norm(B, axis=0))
    rows, cols = linear_sum_assignment(-np.abs(np.nan_to_num(phi)))
    table = pd.DataFrame(
        {
            "first": a.columns[rows],
            "second": b.columns[cols],
            "congruence": phi[rows, cols],
            "abs_congruence": np.abs(phi[rows, cols]),
        }
    )
    agreement = {
        "mean_congruence": float(table["abs_congruence"].mean()),
        "n_pairs": len(table),
        "n_features": len(shared),
        "n_components_first": a.shape[1],
        "n_components_second": b.shape[1],
    }
    return agreement, table


def embedding_quality(
    X: pd.DataFrame | NDArray, Y: pd.DataFrame | NDArray, *, n_neighbors: int = 10
) -> pd.Series:
    """How well an embedding Y keeps the structure of the data X.

    An attractive picture can come from the settings of an embedding (Heiser
    and Lau 2020), so check the local and the global structure separately:

    - ``trustworthiness``: the neighbours in Y are also near in X (Venna and
      Kaski 2001); 1 is perfect. A low value means false neighbours in the picture.
    - ``continuity``: the neighbours in X stay near in Y; a low value means
      torn neighbourhoods.
    - ``neighbour_preservation``: the mean share of the ``n_neighbors`` nearest
      neighbours that X and Y have in common.
    - ``distance_correlation``: the Spearman correlation of all pairwise
      distances in X and in Y: the global structure.

    Parameters
    ----------
    X : array-like of shape (n_samples, n_features)
        The data that the embedding got (for example the z-scored features).
    Y : array-like of shape (n_samples, n_components)
        The embedding of the same rows.
    n_neighbors : int, default=10
        The size of a neighbourhood, below n_samples / 2.

    Returns
    -------
    quality : Series
        The four values above.
    """
    from scipy.spatial.distance import pdist
    from sklearn.manifold import trustworthiness
    from sklearn.neighbors import NearestNeighbors

    data, embedding = np.asarray(X, dtype=float), np.asarray(Y, dtype=float)
    if data.ndim != 2 or embedding.ndim != 2 or len(data) != len(embedding):
        raise ValueError(
            "X and Y must be 2-D with the same rows, got shapes "
            f"{data.shape} and {embedding.shape}."
        )
    if not (np.isfinite(data).all() and np.isfinite(embedding).all()):
        raise ValueError("X and Y must have no missing or infinite values.")
    k = n_neighbors
    if isinstance(k, bool) or not isinstance(k, (int, np.integer)) or not 1 <= k < len(data) / 2:
        raise ValueError(
            f"n_neighbors must be an integer from 1 to below n_samples / 2 ({len(data) / 2:g}); "
            f"got {k!r}."
        )
    near_x = NearestNeighbors(n_neighbors=k).fit(data).kneighbors(return_distance=False)
    near_y = NearestNeighbors(n_neighbors=k).fit(embedding).kneighbors(return_distance=False)
    shared = [len(set(a) & set(b)) / k for a, b in zip(near_x, near_y, strict=True)]
    return pd.Series(
        {
            "trustworthiness": float(trustworthiness(data, embedding, n_neighbors=k)),
            "continuity": float(trustworthiness(embedding, data, n_neighbors=k)),
            "neighbour_preservation": float(np.mean(shared)),
            "distance_correlation": float(stats.spearmanr(pdist(data), pdist(embedding))[0]),
        },
        name="quality",
    )
