"""Tests of SubtypeClusterer, describe_subtypes, subtype_batch_association and
subtype_null_test.

All data are synthetic. The parity tests compare with R 4.5.2 and cluster 2.1.8.3,
``pam(diss = TRUE)`` and ``silhouette()``, on the stored patient matrix in
``tests/data/reference`` (Euclidean distance in the units of the data).
"""

from __future__ import annotations

from functools import partial

import numpy as np
import pandas as pd
import pytest
from scipy import stats
from scipy.spatial.distance import cdist
from sklearn.cluster import KMeans
from sklearn.exceptions import ConvergenceWarning
from sklearn.metrics import silhouette_samples, silhouette_score
from sklearn.utils.estimator_checks import parametrize_with_checks

from eigenradiomics import subtypes
from eigenradiomics.reducers._module_utils import _pam
from eigenradiomics.subtypes import (
    SubtypeClusterer,
    describe_subtypes,
    subtype_batch_association,
    subtype_consensus,
    subtype_null_test,
)
from tests.module_cases import R_REFERENCE, reference_features, same_partition

PAM_TABLE = ["n_clusters", "n_groups", "silhouette", "objective", "n_iter", "converged", "chosen"]
KMEANS_TABLE = ["n_clusters", "n_groups", "silhouette", "inertia", "n_iter", "chosen"]


def _patients(
    seed: int = 0,
    sizes: tuple[int, ...] = (30, 30, 30),
    separation: float = 4.0,
    n_new: int = 0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Patients in clusters around random centres, in a space of 4 latent scores.

    The columns have different units, so the z-scores matter. Returns the training
    rows, the new rows and the planted cluster of each training row.
    """
    rng = np.random.default_rng(seed)
    centres = rng.standard_normal((len(sizes), 4))
    centres *= separation / np.linalg.norm(centres, axis=1, keepdims=True)
    truth = np.repeat(np.arange(len(sizes)), sizes)
    units, offsets = np.array([1.0, 10.0, 0.1, 3.0]), np.array([0.0, 5.0, -2.0, 100.0])
    X = (centres[truth] + rng.standard_normal((len(truth), 4))) * units + offsets
    X_new = (rng.standard_normal((n_new, 4)) * 2.0) * units + offsets
    return X, X_new, truth


def _z_scores(X: np.ndarray, rows: np.ndarray) -> np.ndarray:
    """z-score the rows with the mean and SD (n - 1) of X."""
    return (rows - X.mean(axis=0)) / X.std(axis=0, ddof=1)


# ---------------------------------------------------------------------------
# Labels, new rows and distances
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "params",
    [{"method": "pam"}, {"method": "kmeans", "random_state": 0}, {"metric": "correlation"}],
    ids=["pam", "kmeans", "correlation"],
)
def test_predict_on_the_training_rows_equals_labels(params: dict) -> None:
    X, _, _ = _patients(seed=1, separation=1.5)
    model = SubtypeClusterer(n_clusters=3, **params).fit(X)
    assert model.labels_.dtype == np.intp
    np.testing.assert_array_equal(model.predict(X), model.labels_)
    np.testing.assert_array_equal(
        SubtypeClusterer(n_clusters=3, **params).fit_predict(X), model.labels_
    )
    # labels_ is also the partition of the method itself.
    Z = _z_scores(X, X)
    if params.get("method") == "kmeans":
        expected = KMeans(n_clusters=3, n_init=10, random_state=0).fit(Z).labels_
    else:
        expected = _pam(cdist(Z, Z, params.get("metric", "euclidean")), 3).labels
    np.testing.assert_array_equal(model.labels_, expected)


@pytest.mark.parametrize("method", ["pam", "kmeans"])
def test_new_rows_go_to_the_nearest_centre(method: str) -> None:
    """predict equals the nearest centre by a manual computation with the training mean and SD."""
    X, X_new, _ = _patients(seed=2, n_new=40)
    model = SubtypeClusterer(method=method, n_clusters=3, random_state=0).fit(X)
    np.testing.assert_allclose(model.mean_, X.mean(axis=0), rtol=1e-12)
    np.testing.assert_allclose(model.scale_, X.std(axis=0, ddof=1), rtol=1e-12)
    if method == "pam":
        centres = X[model.medoid_indices_]
        np.testing.assert_array_equal(model.cluster_centers_, centres)
    else:  # the centroid of each cluster is the mean of its rows
        centres = np.array([X[model.labels_ == c].mean(axis=0) for c in range(3)])
        np.testing.assert_allclose(model.cluster_centers_, centres, rtol=1e-12, atol=1e-12)
    rows, centres_z = _z_scores(X, X_new), _z_scores(X, centres)
    squared = ((rows[:, None, :] - centres_z[None, :, :]) ** 2).sum(axis=2)
    np.testing.assert_array_equal(model.predict(X_new), squared.argmin(axis=1))
    assert len(np.unique(model.predict(X_new))) == 3


@pytest.mark.parametrize("method", ["pam", "kmeans"])
def test_transform_gives_the_euclidean_distances_to_the_centres(method: str) -> None:
    X, X_new, _ = _patients(seed=3, n_new=25)
    model = SubtypeClusterer(method=method, n_clusters=3, random_state=0).fit(X)
    rows, centres = _z_scores(X, X_new), _z_scores(X, model.cluster_centers_)
    expected = np.sqrt(((rows[:, None, :] - centres[None, :, :]) ** 2).sum(axis=2))
    np.testing.assert_allclose(model.transform(X_new), expected, rtol=1e-12)
    np.testing.assert_allclose(model.fit_transform(X), model.transform(X), rtol=1e-12)


def test_transform_with_correlation_gives_one_minus_the_pearson_r_to_each_medoid() -> None:
    X, X_new, _ = _patients(seed=4, n_new=25)
    model = SubtypeClusterer(metric="correlation", n_clusters=3).fit(X)
    rows, medoids = _z_scores(X, X_new), _z_scores(X, X[model.medoid_indices_])
    expected = 1.0 - np.corrcoef(rows, medoids)[: len(rows), len(rows) :]
    np.testing.assert_allclose(model.transform(X_new), expected, rtol=0, atol=1e-12)
    np.testing.assert_array_equal(model.predict(X_new), expected.argmin(axis=1))


def test_a_constant_row_has_the_correlation_distance_one_to_every_centre() -> None:
    X, _, _ = _patients(seed=5)
    model = SubtypeClusterer(metric="correlation", n_clusters=3, standardize=False).fit(X)
    constant = np.full((1, 4), 2.0)
    np.testing.assert_array_equal(model.transform(constant), np.ones((1, 3)))
    assert model.predict(constant).tolist() == [0]


def test_a_row_at_equal_distance_from_two_centres_goes_to_the_lower_cluster() -> None:
    X = np.array([[0.0], [1.0], [2.0], [10.0], [11.0], [12.0]])
    model = SubtypeClusterer(n_clusters=2, standardize=False).fit(X)
    assert model.medoid_indices_.tolist() == [1, 4]
    assert model.labels_.tolist() == [0, 0, 0, 1, 1, 1]
    assert model.predict(np.array([[6.0]])).tolist() == [0]


# ---------------------------------------------------------------------------
# The number of clusters
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("method", ["pam", "kmeans"])
def test_auto_keeps_the_k_with_the_highest_silhouette(method: str) -> None:
    """The chosen k and the silhouettes equal a direct loop over fixed k values."""
    X, _, _ = _patients(seed=6, sizes=(30, 25, 25, 20))
    params = {"method": method, "random_state": 0}
    auto = SubtypeClusterer(n_clusters_range=(2, 7), **params).fit(X)
    Z = _z_scores(X, X)
    fixed = [SubtypeClusterer(n_clusters=k, **params).fit(X) for k in range(2, 8)]
    scores = [silhouette_score(Z, model.labels_) for model in fixed]
    best = int(np.argmax(scores))
    assert auto.n_clusters_ == best + 2 == 4
    table = auto.selection_table_
    assert list(table.columns) == (PAM_TABLE if method == "pam" else KMEANS_TABLE)
    assert table["n_clusters"].tolist() == list(range(2, 8))
    assert table["chosen"].tolist() == [k == best + 2 for k in range(2, 8)]
    np.testing.assert_allclose(table["silhouette"], scores, rtol=1e-10)
    np.testing.assert_array_equal(auto.labels_, fixed[best].labels_)
    np.testing.assert_allclose(auto.cluster_centers_, fixed[best].cluster_centers_, rtol=1e-12)


def test_auto_range_stops_below_the_number_of_samples() -> None:
    X = np.random.default_rng(7).standard_normal((5, 3))
    assert SubtypeClusterer().fit(X).selection_table_["n_clusters"].tolist() == [2, 3, 4]


@pytest.mark.parametrize("method", ["pam", "kmeans"])
def test_a_fixed_number_of_clusters_has_no_selection_table(method: str) -> None:
    X, _, _ = _patients(seed=8)
    model = SubtypeClusterer(method=method, n_clusters=3, random_state=0).fit(X)
    assert model.selection_table_ is None
    assert model.n_clusters_ == 3
    assert model.cluster_centers_.shape == (3, 4)
    assert (model.medoid_indices_ is None) == (method == "kmeans")


@pytest.mark.parametrize("method", ["pam", "kmeans"])
def test_one_cluster_holds_every_row(method: str) -> None:
    X, _, _ = _patients(seed=9)
    model = SubtypeClusterer(method=method, n_clusters=1, random_state=0).fit(X)
    assert (model.labels_ == 0).all()
    assert model.transform(X).shape == (len(X), 1)


def test_kmeans_with_the_same_seed_gives_the_same_result() -> None:
    X, _, _ = _patients(seed=10, separation=1.5)
    first = SubtypeClusterer(method="kmeans", random_state=3).fit(X)
    second = SubtypeClusterer(method="kmeans", random_state=3).fit(X)
    np.testing.assert_array_equal(first.labels_, second.labels_)
    np.testing.assert_array_equal(first.cluster_centers_, second.cluster_centers_)
    pd.testing.assert_frame_equal(first.selection_table_, second.selection_table_)


def test_pam_without_convergence_gives_one_warning_with_a_count(monkeypatch) -> None:
    X, _, _ = _patients(seed=11, separation=1.5)
    table = SubtypeClusterer().fit(X).selection_table_
    slow = table.loc[table["n_iter"] > 1, "n_clusters"].tolist()  # more than 1 swap round
    assert slow
    monkeypatch.setattr(subtypes, "_pam", partial(_pam, max_iter=1))
    message = rf"{len(slow)} value\(s\) of n_clusters: {', '.join(map(str, slow))}\."
    with pytest.warns(ConvergenceWarning, match=message) as record:
        model = SubtypeClusterer().fit(X)
    assert sum(issubclass(w.category, ConvergenceWarning) for w in record) == 1
    assert model.selection_table_["converged"].tolist() == [k not in slow for k in range(2, 9)]


# ---------------------------------------------------------------------------
# Units, constant columns and feature names
# ---------------------------------------------------------------------------


def test_without_standardization_the_clusterer_uses_the_units_of_x() -> None:
    X, _, _ = _patients(seed=12)
    model = SubtypeClusterer(n_clusters=3, standardize=False).fit(X)
    np.testing.assert_array_equal(model.mean_, np.zeros(4))
    np.testing.assert_array_equal(model.scale_, np.ones(4))
    expected = _pam(cdist(X, X), 3)
    np.testing.assert_array_equal(model.medoid_indices_, expected.medoids)
    np.testing.assert_array_equal(model.labels_, expected.labels)


def test_a_constant_column_gets_scale_one_and_changes_no_label() -> None:
    X, _, _ = _patients(seed=13)
    model = SubtypeClusterer().fit(np.column_stack([X, np.full(len(X), 7.0)]))
    assert model.scale_[-1] == 1.0
    np.testing.assert_array_equal(model.labels_, SubtypeClusterer().fit(X).labels_)


def test_a_dataframe_gives_feature_names_and_predict_checks_them() -> None:
    X, _, _ = _patients(seed=14)
    frame = pd.DataFrame(X, columns=["s0", "s1", "s2", "s3"])
    model = SubtypeClusterer(n_clusters=3).fit(frame)
    assert model.feature_names_in_.tolist() == ["s0", "s1", "s2", "s3"]
    assert model.n_features_in_ == 4
    array_model = SubtypeClusterer(n_clusters=3).fit(X)
    assert not hasattr(array_model, "feature_names_in_")
    np.testing.assert_array_equal(model.predict(frame), array_model.labels_)
    with pytest.raises(ValueError, match="feature names"):
        model.predict(frame[["s1", "s0", "s2", "s3"]])


# ---------------------------------------------------------------------------
# Parity with R
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("k", range(2, 7))
def test_pam_equals_r_pam_on_the_patient_matrix(k: int) -> None:
    """Medoids, partition and objective equal R pam(diss = TRUE) on patients_a, in raw units."""
    X = reference_features("patients_a")
    expected = R_REFERENCE["patients"]["patients_a"]["pam"]["original"][str(k)]
    model = SubtypeClusterer(n_clusters=k, standardize=False).fit(X)
    assert sorted((model.medoid_indices_ + 1).tolist()) == sorted(expected["medoids"])
    assert same_partition(model.labels_.tolist(), expected["clustering"])
    objective = model.transform(X).min(axis=1).mean()  # the mean distance to the nearest medoid
    assert objective == pytest.approx(expected["objective"][1], rel=1e-12)


def test_auto_silhouettes_equal_r_on_the_patient_matrix() -> None:
    """The silhouettes of the search equal R silhouette() of the R pam fits (within 1e-10)."""
    X = reference_features("patients_a")
    model = SubtypeClusterer(n_clusters_range=(2, 6), standardize=False).fit(X)
    reference = R_REFERENCE["patients"]["patients_a"]["pam"]["original"]
    expected = [reference[str(k)]["silhouette"] for k in range(2, 7)]
    np.testing.assert_allclose(model.selection_table_["silhouette"], expected, rtol=0, atol=1e-10)
    assert model.n_clusters_ == int(np.argmax(expected)) + 2


# ---------------------------------------------------------------------------
# scikit-learn estimator checks
# ---------------------------------------------------------------------------

# The row correlation needs at least 3 columns. These checks fit on 2 columns, so
# they cannot pass with metric="correlation". The other settings run them.
TWO_COLUMN_CHECKS = {
    "check_clustering",
    "check_estimators_fit_returns_self",
    "check_estimators_overwrite_params",
    "check_fit_check_is_fitted",
    "check_fit_idempotent",
    "check_n_features_in",
    "check_readonly_memmap_input",
}


@parametrize_with_checks(
    [
        SubtypeClusterer(n_clusters_range=(2, 4)),
        SubtypeClusterer(method="kmeans", n_clusters_range=(2, 4), n_init=2),
        SubtypeClusterer(n_clusters=3, standardize=False),
        SubtypeClusterer(metric="correlation", n_clusters_range=(2, 4)),
        SubtypeClusterer(method="gmm", n_clusters_range=(1, 3), n_init=2, random_state=0),
    ]
)
def test_scikit_learn_estimator_checks(estimator: SubtypeClusterer, check) -> None:
    if estimator.metric == "correlation" and check.func.__name__ in TWO_COLUMN_CHECKS:
        pytest.skip("metric='correlation' needs at least 3 columns; this check fits on 2.")
    check(estimator)


# ---------------------------------------------------------------------------
# Parameter and data errors
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("params", "message"),
    [
        ({"method": "ward"}, r"method must be 'pam', 'kmeans' or 'gmm'; got 'ward'"),
        ({"metric": "cosine"}, r"metric must be 'euclidean' or 'correlation'; got 'cosine'"),
        (
            {"metric": "correlation", "method": "kmeans"},
            r"metric='correlation' needs method='pam'; got method='kmeans'",
        ),
        ({"n_clusters": 0}, r"n_clusters must be 'auto' or a positive integer; got 0"),
        ({"n_clusters": 2.5}, r"n_clusters must be .*; got 2.5"),
        ({"n_clusters": "many"}, r"n_clusters must be .*; got 'many'"),
        ({"n_clusters_range": (1, 5)}, r"n_clusters_range must be .*; got \(1, 5\)"),
        ({"n_clusters_range": (5, 3)}, r"n_clusters_range must be .*; got \(5, 3\)"),
        ({"n_clusters_range": (2,)}, r"n_clusters_range must be .*; got \(2,\)"),
        ({"standardize": "yes"}, r"standardize must be True or False; got 'yes'"),
        ({"n_init": 0}, r"n_init must be a positive integer; got 0"),
        ({"n_init": 1.5}, r"n_init must be a positive integer; got 1.5"),
    ],
)
def test_invalid_parameters_raise_with_their_name_and_value(params: dict, message: str) -> None:
    X, _, _ = _patients(seed=15)
    with pytest.raises(ValueError, match=message):
        SubtypeClusterer(**params).fit(X)


def test_n_clusters_above_the_number_of_samples_raises() -> None:
    X = np.random.default_rng(16).standard_normal((5, 3))
    with pytest.raises(ValueError, match=r"n_clusters must be at most n_samples \(5\); got 6"):
        SubtypeClusterer(n_clusters=6).fit(X)


def test_auto_needs_a_range_start_below_the_number_of_samples() -> None:
    X = np.random.default_rng(17).standard_normal((4, 3))
    with pytest.raises(ValueError, match=r"n_clusters_range\[0\] \(4\) below n_samples \(4\)"):
        SubtypeClusterer(n_clusters_range=(4, 6)).fit(X)


def test_correlation_needs_three_features() -> None:
    X = np.random.default_rng(18).standard_normal((20, 2))
    with pytest.raises(ValueError, match=r"needs at least 3 features; got n_features = 2"):
        SubtypeClusterer(metric="correlation").fit(X)


def test_fit_needs_three_samples() -> None:
    X = np.random.default_rng(19).standard_normal((2, 3))
    with pytest.raises(ValueError, match=r"2 sample\(s\)"):
        SubtypeClusterer(n_clusters=1).fit(X)


# ---------------------------------------------------------------------------
# describe_subtypes
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("n_clusters", [2, 3])
def test_describe_subtypes_finds_the_planted_driver(n_clusters: int) -> None:
    """The driver comes first; the statistics equal SciPy; p_fdr equals a manual BH."""
    rng = np.random.default_rng(20)
    labels = np.repeat(np.arange(n_clusters), 40)
    columns = [f"f{j:02d}" for j in range(30)]
    X = pd.DataFrame(rng.standard_normal((len(labels), 30)), columns=columns)
    X["f07"] += 1.5 * labels  # the driver: higher values in each later cluster
    table = describe_subtypes(X, labels)
    assert table["feature"].iloc[0] == "f07"
    assert (table["p_fdr"] < 0.05).tolist() == [True] + [False] * 29
    assert table["p_value"].is_monotonic_increasing

    row = table.iloc[0]
    driver = [X.loc[labels == c, "f07"].to_numpy() for c in range(n_clusters)]
    if n_clusters == 2:
        expected = stats.mannwhitneyu(*driver)
        assert row["test"] == "Mann-Whitney U"
        assert row["rank_biserial"] == pytest.approx(1.0 - 2.0 * expected.statistic / 1600)
        assert row["rank_biserial"] > 0.5  # the second cluster has the higher values
    else:
        expected = stats.kruskal(*driver)
        assert row["test"] == "Kruskal-Wallis"
        epsilon_squared = (expected.statistic - n_clusters + 1) / (len(labels) - n_clusters)
        assert row["epsilon_squared"] == pytest.approx(epsilon_squared, rel=1e-12)
    assert row["statistic"] == pytest.approx(expected.statistic, rel=1e-12)
    assert row["p_value"] == pytest.approx(expected.pvalue, rel=1e-12)
    for c in range(n_clusters):
        assert row[f"median_{c}"] == pytest.approx(np.median(driver[c]), rel=1e-12)

    # Benjamini-Hochberg by hand on the sorted p-values.
    p = table["p_value"].to_numpy()
    q = np.minimum.accumulate((p * len(p) / np.arange(1, len(p) + 1))[::-1])[::-1]
    np.testing.assert_allclose(table["p_fdr"], np.minimum(q, 1.0), rtol=1e-12)


def test_describe_subtypes_gives_no_test_for_a_constant_column_or_an_empty_cluster() -> None:
    rng = np.random.default_rng(21)
    labels = np.repeat([0, 1], 10)
    X = pd.DataFrame(
        {
            "constant": np.full(20, 1.0),
            "half": np.r_[rng.standard_normal(10), np.full(10, np.nan)],
            "a": rng.standard_normal(20),
        }
    )
    table = describe_subtypes(X, labels)
    assert table["feature"].tolist() == ["a", "constant", "half"]  # no p-value: last
    tests = table.set_index("feature")[["statistic", "p_value", "p_fdr", "rank_biserial"]]
    assert np.isfinite(tests.loc["a"]).all()
    assert tests.loc[["constant", "half"]].isna().all().all()
    medians = table.set_index("feature")
    assert medians.loc["constant", "median_0"] == 1.0
    assert np.isnan(medians.loc["half", "median_1"])


def test_describe_subtypes_aligns_a_series_to_the_rows_of_a_dataframe() -> None:
    rng = np.random.default_rng(22)
    X = pd.DataFrame(rng.standard_normal((30, 3)), index=[f"p{i}" for i in range(30)])
    labels = pd.Series(np.repeat(["A", "B", "C"], 10), index=X.index)
    table = describe_subtypes(X, labels.sample(frac=1.0, random_state=0))
    pd.testing.assert_frame_equal(table, describe_subtypes(X, labels.to_numpy()))
    assert [c for c in table.columns if c.startswith("median_")] == [
        "median_A",
        "median_B",
        "median_C",
    ]
    assert (
        describe_subtypes(X.to_numpy(), labels.to_numpy())["feature"]
        .str.startswith("feature_")
        .all()
    )


@pytest.mark.parametrize(
    ("labels", "message"),
    [
        (np.zeros(20), r"labels must hold at least 2 clusters; got 1"),
        (np.repeat([0, 1], 5), r"labels must hold one label for each of the 20 rows; got shape"),
        (
            np.r_[np.repeat([0.0, 1.0], 9), np.nan, 1.0],
            r"labels must have no missing values; got 1",
        ),
        (pd.Series(np.repeat([0, 1], 10), index=range(100, 120)), r"labels must hold each index"),
    ],
)
def test_describe_subtypes_label_errors(labels: object, message: str) -> None:
    X = pd.DataFrame(np.random.default_rng(23).standard_normal((20, 2)))
    with pytest.raises(ValueError, match=message):
        describe_subtypes(X, labels)


# ---------------------------------------------------------------------------
# subtype_batch_association
# ---------------------------------------------------------------------------


def test_cramers_v_is_one_when_the_subtypes_are_the_batches() -> None:
    batch = np.repeat(["A", "B", "C"], 30)
    labels = np.repeat([2, 0, 1], 30)
    result, table = subtype_batch_association(labels, batch)
    assert result["cramers_v"] == pytest.approx(1.0, rel=1e-12)
    assert result["chi2"] == pytest.approx(90 * 2, rel=1e-12)  # n (min(r, c) - 1)
    assert (result["dof"], result["n_samples"]) == (4, 90)
    assert result["p_value"] < 1e-30
    assert (table.index.name, table.columns.name) == ("subtype", "batch")
    assert table.loc[2, "A"] == 30
    assert table.to_numpy().sum() == 90


def test_cramers_v_is_near_zero_for_independent_labels() -> None:
    rng = np.random.default_rng(24)
    labels = rng.integers(0, 3, 3000)
    batch = rng.choice(["A", "B", "C", "D"], 3000)
    result, table = subtype_batch_association(labels, batch)
    assert result["cramers_v"] < 0.05
    assert table.shape == (3, 4)
    expected = stats.chi2_contingency(table.to_numpy(), correction=False)
    assert result["chi2"] == pytest.approx(expected.statistic, rel=1e-12)
    assert result["p_value"] == pytest.approx(expected.pvalue, rel=1e-12)
    assert result["dof"] == expected.dof == 6


def test_cramers_v_of_a_two_by_two_table_is_the_absolute_phi() -> None:
    a, b, c, d = 20, 10, 5, 15  # subtype 0 in batches A and B, then subtype 1
    labels = np.repeat([0, 1], [a + b, c + d])
    batch = np.repeat(["A", "B", "A", "B"], [a, b, c, d])
    phi = (a * d - b * c) / np.sqrt((a + b) * (c + d) * (a + c) * (b + d))
    result, _ = subtype_batch_association(labels, batch)
    assert result["cramers_v"] == pytest.approx(abs(phi), rel=1e-12)


def test_a_batch_series_aligns_to_a_labels_series() -> None:
    labels = pd.Series(np.repeat([0, 1], 10), index=[f"p{i}" for i in range(20)])
    batch = pd.Series(np.repeat(["A", "B"], 10), index=labels.index)
    result, _ = subtype_batch_association(labels, batch.sample(frac=1.0, random_state=0))
    assert result["cramers_v"] == pytest.approx(1.0, rel=1e-12)


@pytest.mark.parametrize(
    ("labels", "batch", "message"),
    [
        (np.zeros(20), np.repeat(["A", "B"], 10), r"labels must hold at least 2 groups; got 1"),
        (np.repeat([0, 1], 10), np.full(20, "A"), r"batch must hold at least 2 groups; got 1"),
        (
            np.repeat([0, 1], 10),
            np.repeat(["A", "B"], [10, 9]),
            r"batch must hold one label for each of the 20 rows; got shape \(19,\)",
        ),
        (
            np.repeat([0, 1], 10),
            np.r_[np.repeat(["A", "B"], [10, 9]), None],
            r"batch must have no missing values; got 1",
        ),
        (
            pd.Series(np.repeat([0, 1], 10)),
            pd.Series(np.repeat(["A", "B"], 10), index=range(1, 21)),
            r"batch must hold each index label",
        ),
    ],
)
def test_subtype_batch_association_errors(labels: object, batch: object, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        subtype_batch_association(labels, batch)


# ---------------------------------------------------------------------------
# The silhouette of each patient and the null test
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("k", range(2, 7))
def test_patient_silhouettes_equal_r_on_the_patient_matrix(k: int) -> None:
    """silhouette_samples_ equals R silhouette()[, "sil_width"] of the R pam fit."""
    X = reference_features("patients_a")
    entry = R_REFERENCE["patients"]["patients_a"]["pam"]["original"][str(k)]
    model = SubtypeClusterer(n_clusters=k, standardize=False).fit(X)
    np.testing.assert_allclose(model.silhouette_samples_, entry["silhouette_widths"], atol=1e-10)


@pytest.mark.parametrize(
    "params",
    [
        {"n_clusters_range": (2, 5)},
        {"method": "kmeans", "n_clusters": 3, "random_state": 0},
        {"metric": "correlation", "n_clusters": 3},
    ],
)
def test_patient_silhouettes_use_the_distance_of_the_fit(params: dict) -> None:
    X, _, _ = _patients(seed=30)
    model = SubtypeClusterer(**params).fit(X)
    metric = params.get("metric", "euclidean")
    expected = silhouette_samples(_z_scores(X, X), model.labels_, metric=metric)
    np.testing.assert_allclose(model.silhouette_samples_, expected, atol=1e-12)
    if model.selection_table_ is not None:
        table = model.selection_table_
        chosen = table.loc[table["chosen"], "silhouette"].iloc[0]
        assert model.silhouette_samples_.mean() == pytest.approx(chosen)


def test_a_patient_between_two_subtypes_has_a_silhouette_near_zero() -> None:
    rng = np.random.default_rng(31)
    middle = [[0.0, 0.0]]
    X = np.vstack([rng.normal(-5, 0.5, (20, 2)), rng.normal(5, 0.5, (20, 2)), middle])
    model = SubtypeClusterer(n_clusters=2, standardize=False).fit(X)
    assert abs(model.silhouette_samples_[-1]) < 0.1
    assert (model.silhouette_samples_[:-1] > 0.8).all()


def test_one_cluster_has_no_patient_silhouettes() -> None:
    X, _, _ = _patients(seed=32)
    assert SubtypeClusterer(n_clusters=1).fit(X).silhouette_samples_ is None


def test_the_null_test_finds_clear_subtypes() -> None:
    X, _, _ = _patients(seed=33, separation=8.0)
    result, references = subtype_null_test(SubtypeClusterer(), X, n_references=19)
    assert result["n_clusters"] == 3
    assert result["p_value"] == pytest.approx(1 / 20)
    assert (references["silhouette"] < result["silhouette"]).all()
    assert list(references.columns) == ["reference", "n_clusters", "silhouette"]
    assert references["reference"].tolist() == list(range(1, 20))
    assert result["reference_95"] == pytest.approx(references["silhouette"].quantile(0.95))
    assert result["n_references"] == 19


def test_subtypes_in_one_gaussian_cloud_do_not_beat_the_reference() -> None:
    """The silhouette search still finds clusters in one cloud, but not more than chance."""
    rng = np.random.default_rng(34)
    X = rng.multivariate_normal(np.zeros(4), np.eye(4) + 0.4, size=90)
    result, _ = subtype_null_test(SubtypeClusterer(), X, n_references=19)
    assert result["n_clusters"] >= 2
    assert result["p_value"] > 0.2


def test_the_null_test_is_reproducible_and_takes_a_dataframe() -> None:
    X, _, _ = _patients(seed=35)
    frame = pd.DataFrame(X, columns=list("abcd"))
    first = subtype_null_test(SubtypeClusterer(n_clusters=3), frame, n_references=5)
    second = subtype_null_test(SubtypeClusterer(n_clusters=3), X, n_references=5, n_jobs=2)
    assert first[0] == second[0]
    pd.testing.assert_frame_equal(first[1], second[1])


@pytest.mark.parametrize("n_references", [0, 2.5, True])
def test_null_test_needs_a_positive_number_of_references(n_references: object) -> None:
    X, _, _ = _patients(seed=36)
    with pytest.raises(ValueError, match="n_references must be a positive integer"):
        subtype_null_test(SubtypeClusterer(), X, n_references=n_references)


def test_the_null_test_needs_two_or_more_clusters() -> None:
    X, _, _ = _patients(seed=37)
    with pytest.raises(ValueError, match="2 or more clusters"):
        subtype_null_test(SubtypeClusterer(n_clusters=1), X, n_references=3)


# ---------------------------------------------------------------------------
# Gaussian mixture subtypes and consensus clustering
# ---------------------------------------------------------------------------


def test_the_mixture_bic_finds_the_subtypes_and_gives_probabilities() -> None:
    X, _, truth = _patients(seed=33, separation=8.0)  # three well-separated centres
    model = SubtypeClusterer(method="gmm", n_clusters_range=(1, 6), random_state=0).fit(X)
    assert model.n_clusters_ == 3
    assert same_partition(model.labels_.tolist(), truth.tolist())
    table = model.selection_table_
    assert list(table.columns) == [
        "n_clusters",
        "n_groups",
        "bic",
        "converged",
        "n_iter",
        "chosen",
    ]
    assert table.loc[table["chosen"], "bic"].iloc[0] == table["bic"].min()
    probabilities = model.predict_proba(X)
    np.testing.assert_allclose(probabilities.sum(axis=1), 1.0)
    np.testing.assert_array_equal(probabilities.argmax(axis=1), model.predict(X))
    np.testing.assert_array_equal(model.predict(X), model.labels_)
    centres = model.mixture_.means_ * model.scale_ + model.mean_
    np.testing.assert_allclose(model.cluster_centers_, centres)
    assert model.silhouette_samples_ is not None


def test_the_mixture_bic_says_one_group_for_one_cloud() -> None:
    X = np.random.default_rng(41).normal(size=(90, 4))
    model = SubtypeClusterer(method="gmm", n_clusters_range=(1, 6), random_state=0).fit(X)
    assert model.n_clusters_ == 1 and model.silhouette_samples_ is None
    assert (model.labels_ == 0).all()


def test_only_the_mixture_has_probabilities() -> None:
    assert not hasattr(SubtypeClusterer(), "predict_proba")
    assert hasattr(SubtypeClusterer(method="gmm"), "predict_proba")
    X, _, _ = _patients(seed=42)
    assert SubtypeClusterer(method="kmeans", n_clusters=3, random_state=0).fit(X).mixture_ is None


@pytest.mark.parametrize(
    ("params", "message"),
    [
        ({"method": "gmm", "covariance_type": "free"}, "covariance_type"),
        ({"n_clusters_range": (1, 4)}, r"2 <= low <= high"),
        ({"method": "gmm", "n_clusters_range": (0, 4)}, r"1 <= low <= high"),
        ({"method": "gmm", "metric": "correlation"}, "needs method='pam'"),
    ],
)
def test_mixture_parameter_errors(params: dict, message: str) -> None:
    X, _, _ = _patients(seed=43)
    with pytest.raises(ValueError, match=message):
        SubtypeClusterer(**params).fit(X)


def test_consensus_is_clear_at_the_planted_number_of_subtypes() -> None:
    X, _, _ = _patients(seed=33, separation=8.0)
    frame = pd.DataFrame(X, index=[f"p{i}" for i in range(len(X))])
    table, consensus = subtype_consensus(SubtypeClusterer(), frame, n_resamples=20)
    assert table["n_clusters"].tolist() == list(range(2, 9))
    assert table.loc[table["chosen"], "n_clusters"].iloc[0] == 3
    assert table.loc[table["n_clusters"] == 3, "pac"].iloc[0] < 0.01
    matrix = consensus[3]
    assert list(matrix.index) == list(frame.index)
    np.testing.assert_array_equal(matrix.to_numpy(), matrix.to_numpy().T)
    np.testing.assert_array_equal(np.diag(matrix), 1.0)
    assert ((matrix >= 0) & (matrix <= 1)).all().all()


def test_consensus_of_noise_stays_ambiguous() -> None:
    noise = np.random.default_rng(45).normal(size=(90, 4))
    clusterer = SubtypeClusterer(method="kmeans", random_state=0)
    table, _ = subtype_consensus(clusterer, noise, n_clusters_range=(2, 5), n_resamples=20)
    assert table["pac"].min() > 0.2


def test_consensus_is_reproducible_in_parallel_and_works_with_mixtures() -> None:
    X, _, _ = _patients(seed=46)
    clusterer = SubtypeClusterer(method="gmm", random_state=0)
    first = subtype_consensus(clusterer, X, n_clusters_range=(2, 3), n_resamples=5)
    second = subtype_consensus(clusterer, X, n_clusters_range=(2, 3), n_resamples=5, n_jobs=2)
    pd.testing.assert_frame_equal(first[0], second[0])
    pd.testing.assert_frame_equal(first[1][3], second[1][3])


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"n_resamples": 0}, "n_resamples"),
        ({"n_resamples": True}, "n_resamples"),
        ({"fraction": 1.0}, "fraction"),
        ({"n_clusters_range": (1, 3)}, "n_clusters_range"),
        ({"fraction": 0.05}, "not more than the largest k"),
    ],
)
def test_consensus_parameter_errors(kwargs: dict, message: str) -> None:
    X, _, _ = _patients(seed=47)
    with pytest.raises(ValueError, match=message):
        subtype_consensus(SubtypeClusterer(), X, **kwargs)
