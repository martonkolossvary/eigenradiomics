"""Tests of module_scores and joint_exposure_test, on synthetic data only."""

from __future__ import annotations

import copy
import warnings

import numpy as np
import pandas as pd
import pytest
import statsmodels.api as sm

from eigenradiomics.analysis import compute_module_membership
from eigenradiomics.catalog import FeatureCatalog
from eigenradiomics.feature_models import compute_exposure_effects
from eigenradiomics.few_outcomes import (
    _exposure_contributions,
    apply_module_weights,
    joint_exposure_test,
    module_scores,
    module_weights,
)
from eigenradiomics.plotting import rename_modules
from eigenradiomics.reducers import HierarchicalModuleReducer, WGCNAReducer

RESULT_COLUMNS = [
    "tier",
    "n_outcomes",
    "n",
    "statistic",
    "df",
    "p_value",
    "f_statistic",
    "df_denominator",
    "p_f",
]

# ---------------------------------------------------------------------------
# module_scores
# ---------------------------------------------------------------------------


def _visits(seed: int = 0, n: int = 60) -> dict[str, pd.DataFrame]:
    """Two visits of three blocks of correlated features (12, 30 and 20), then 6 noise features.

    The follow-up visit has fewer samples, a shift of 0.5, an extra column and
    another column order, so the function must pick the reducer features.
    """
    rng = np.random.default_rng(seed)
    blocks = []
    for size in (12, 30, 20):
        latent = rng.standard_normal(n)
        blocks.append(latent[:, None] + 0.4 * rng.standard_normal((n, size)))
    blocks.append(rng.standard_normal((n, 6)))
    data = np.hstack(blocks)
    columns = [f"f{j:02d}" for j in range(data.shape[1])]
    baseline = pd.DataFrame(data, index=[f"s{i}" for i in range(n)], columns=columns)
    followup = 0.8 * baseline + 0.3 * rng.standard_normal(baseline.shape) + 0.5
    followup = followup.iloc[: n - 10, ::-1].assign(extra=1.0)
    return {"baseline": baseline, "followup": followup}


@pytest.fixture(scope="module")
def fitted() -> tuple[WGCNAReducer, dict[str, pd.DataFrame]]:
    """A WGCNA reducer with fast settings, fitted on the baseline visit."""
    pytest.importorskip("PyWGCNA", reason="PyWGCNA not installed")
    visits = _visits()
    reducer = WGCNAReducer(
        soft_power=6, min_module_size=8, deep_split=2, me_diss_threshold=0.25, verbose=0
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        reducer.fit(visits["baseline"])
    return reducer, visits


def _raw(reducer: WGCNAReducer, X: pd.DataFrame, label: str) -> np.ndarray:
    """The score of one module from reducer.transform."""
    column = list(reducer.module_names_).index(label)
    return np.asarray(reducer.transform(X[list(reducer.feature_names_in_)])[:, column])


def _members(reducer: WGCNAReducer, label: str) -> list[str]:
    return list(reducer.feature_names_in_[reducer.module_assignments_[label]])


def test_reference_scores_have_mean_0_and_sd_1(fitted):
    reducer, visits = fitted
    scores, modules = module_scores(reducer, visits)
    reference = scores["baseline"]
    assert len(modules) >= 2
    np.testing.assert_allclose(reference.mean(), 0.0, atol=1e-12)
    np.testing.assert_allclose(reference.std(ddof=1), 1.0, rtol=1e-12)
    assert reference.index.equals(visits["baseline"].index)
    assert scores["followup"].index.equals(visits["followup"].index)


def test_a_reducer_with_pandas_output_gives_the_same_scores(fitted):
    reducer, visits = fitted
    expected, modules = module_scores(reducer, visits)
    reducer.set_output(transform="pandas")
    try:
        scores, table = module_scores(reducer, visits)
        assert isinstance(reducer.transform(visits["baseline"]), pd.DataFrame)  # unchanged
    finally:
        reducer.set_output(transform="default")
    for visit in visits:
        pd.testing.assert_frame_equal(scores[visit], expected[visit])
    pd.testing.assert_frame_equal(table, modules)


def test_other_visits_use_the_constants_of_the_reference(fitted):
    reducer, visits = fitted
    scores, modules = module_scores(reducer, visits)
    for row in modules.itertuples():
        sign = -1.0 if row.flipped else 1.0
        before = _raw(reducer, visits["baseline"], row.label)
        after = _raw(reducer, visits["followup"], row.label)
        expected = sign * (after - before.mean()) / before.std(ddof=1)
        np.testing.assert_allclose(scores["followup"][row.module], expected, rtol=1e-12)
    assert (scores["followup"].mean() > 0).all()  # the shift of 0.5 raises each score

    by_followup, _ = module_scores(reducer, visits, reference="followup")
    np.testing.assert_allclose(by_followup["followup"].mean(), 0.0, atol=1e-12)
    np.testing.assert_allclose(by_followup["followup"].std(ddof=1), 1.0, rtol=1e-12)


def test_exported_weights_score_new_rows_as_module_scores(fitted, tmp_path):
    reducer, visits = fitted
    scores, modules = module_scores(reducer, visits)
    weights = module_weights(reducer, modules)
    assert list(weights.columns) == [
        "module", "feature", "center", "scale", "impute", "loading", "score_mean", "score_sd",
        "sign",
    ]  # fmt: skip
    assert list(dict.fromkeys(weights["module"])) == list(modules["module"])
    assert weights.groupby("module", sort=False).size().tolist() == list(modules["n_features"])
    path = tmp_path / "module_weights.csv"
    weights.to_csv(path, index=False)
    saved = pd.read_csv(path)
    for visit, X in visits.items():  # the follow-up has other columns, in another order
        pd.testing.assert_frame_equal(apply_module_weights(X, saved), scores[visit], rtol=1e-10)
    with pytest.raises(ValueError, match="lacks 1 feature"):
        apply_module_weights(visits["baseline"].drop(columns=saved["feature"][0]), saved)
    with pytest.raises(ValueError, match="score_mean"):
        module_weights(reducer, modules.drop(columns="score_mean"))


def test_the_weights_of_a_reducer_that_imputes_score_rows_with_gaps():
    visits = _visits(seed=1)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        reducer = HierarchicalModuleReducer(missing_strategy="floor").fit(visits["baseline"])
    gaps = visits["followup"].copy()
    gaps.loc[gaps.index[::4], ["f05", "f20"]] = np.nan  # in the first and the second block
    scores, modules = module_scores(reducer, {"baseline": visits["baseline"], "followup": gaps})
    weights = module_weights(reducer, modules)
    assert weights["impute"].notna().all() and {"f05", "f20"} <= set(weights["feature"])
    pd.testing.assert_frame_equal(
        apply_module_weights(gaps, weights), scores["followup"], rtol=1e-10
    )


def test_names_and_order_follow_rename_modules(fitted):
    reducer, visits = fitted
    scores, modules = module_scores(reducer, visits)
    labels = list(reducer.module_labels_)
    new_name = dict(zip(labels, rename_modules(labels), strict=True))
    order = [f"M{i}" for i in range(1, len(modules) + 1)]
    assert list(modules["module"]) == order
    assert all(list(frame.columns) == order for frame in scores.values())
    assert [new_name[label] for label in modules["label"]] == order
    assert list(modules["n_features"]) == [labels.count(label) for label in modules["label"]]
    assert modules["n_features"].is_monotonic_decreasing
    assert "grey" not in set(modules["label"])
    # The reducer gives its scores in another order, so this is a real reorder.
    assert list(modules["label"]) != list(reducer.module_names_)


def test_unassigned_features_give_no_score():
    visits = _visits()
    reducer = HierarchicalModuleReducer(correlation_method="pearson", include_grey=True)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        reducer.fit(visits["baseline"])
    assert "grey" in reducer.module_names_
    scores, modules = module_scores(reducer, visits)
    order = [f"M{i}" for i in range(1, len(modules) + 1)]
    assert list(scores["baseline"].columns) == list(modules["module"]) == order
    assert "grey" not in set(modules["label"])


def test_hub_has_the_largest_kme_and_a_positive_sign(fitted):
    reducer, visits = fitted
    scores, modules = module_scores(reducer, visits)
    X = visits["baseline"]
    kme = compute_module_membership(X, eigengenes=scores["baseline"], method="pearson")
    for row in modules.itertuples():
        own = kme.loc[_members(reducer, row.label), row.module]
        assert row.hub_feature == own.abs().idxmax()
        assert own[row.hub_feature] > 0
        assert row.hub_kme == pytest.approx(own[row.hub_feature], abs=1e-12)
        assert row.sign == f"higher score: higher {row.hub_feature}"
        assert 0 < row.variance_explained <= 1
        assert row.variance_explained == pytest.approx((own**2).mean(), abs=1e-12)


def test_flipped_marks_a_negated_transform(fitted):
    reducer, visits = fitted
    scores, modules = module_scores(reducer, visits)
    for row in modules.itertuples():
        sign = -1.0 if row.flipped else 1.0
        raw = _raw(reducer, visits["baseline"], row.label)
        expected = sign * (raw - raw.mean()) / raw.std(ddof=1)
        np.testing.assert_allclose(scores["baseline"][row.module], expected, rtol=1e-12)

    # Negate the loadings of M1: its oriented score stays, and its flag changes.
    turned = copy.deepcopy(reducer)
    label = modules.loc[0, "label"]
    turned.module_loadings_[label] = -turned.module_loadings_[label]
    turned_scores, turned_modules = module_scores(turned, visits)
    for visit, frame in scores.items():
        pd.testing.assert_frame_equal(turned_scores[visit], frame, rtol=1e-12)
    assert turned_modules.loc[0, "flipped"] != modules.loc[0, "flipped"]
    assert turned_modules["flipped"].iloc[1:].tolist() == modules["flipped"].iloc[1:].tolist()


def test_family_mix_counts_the_family_groups(fitted):
    reducer, visits = fitted
    _, modules = module_scores(reducer, visits)
    assert "family_mix" not in modules.columns
    # In each module: 3 Intensity features, 1 Morphology feature, Texture for the rest.
    group = {}
    for label in modules["label"]:
        for position, feature in enumerate(_members(reducer, label)):
            group[feature] = "Intensity" if position < 3 else "Texture"
            if position == 3:
                group[feature] = "Morphology"
    catalog = pd.DataFrame({"feature": list(group), "family_group": list(group.values())})
    for given in (catalog, FeatureCatalog(catalog)):
        _, with_mix = module_scores(reducer, visits, catalog=given)
        for row in with_mix.itertuples():
            assert row.family_mix == f"Texture {row.n_features - 4}, Intensity 3, Morphology 1"

    # A feature that is not in the catalog counts as "unknown".
    last = _members(reducer, modules.loc[0, "label"])[-1]
    _, partial = module_scores(reducer, visits, catalog=catalog[catalog["feature"] != last])
    n_first = modules.loc[0, "n_features"]
    expected = f"Texture {n_first - 5}, Intensity 3, Morphology 1, unknown 1"
    assert partial.loc[0, "family_mix"] == expected


def test_module_scores_errors(fitted):
    reducer, visits = fitted
    with pytest.raises(ValueError, match="'week 12' is not a visit"):
        module_scores(reducer, visits, reference="week 12")
    with pytest.raises(ValueError, match="lacks 1 feature"):
        module_scores(reducer, {"baseline": visits["baseline"].drop(columns="f00")})
    with pytest.raises(ValueError, match="not fitted"):
        module_scores(HierarchicalModuleReducer(), visits)
    with pytest.raises(ValueError, match="empty"):
        module_scores(reducer, {})
    with pytest.raises(ValueError, match="does not vary"):
        module_scores(reducer, {"same": visits["baseline"].iloc[[0, 0, 0]]})
    with pytest.raises(ValueError, match="unassigned_label"):
        module_scores(reducer, visits, unassigned_label="none")
    features = list(reducer.feature_names_in_)
    no_group = pd.DataFrame({"feature": features, "family": "glcm"})
    with pytest.raises(ValueError, match="family_group"):
        module_scores(reducer, visits, catalog=no_group)
    two = HierarchicalModuleReducer(correlation_method="pearson", n_module_components=2)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        two.fit(visits["baseline"])
    with pytest.raises(ValueError, match="n_module_components=1"):
        module_scores(two, visits)


# ---------------------------------------------------------------------------
# joint_exposure_test
# ---------------------------------------------------------------------------


def _trial(
    n: int = 120, seed: int = 0, effect: float = 0.0, continuous: bool = False
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.DataFrame]:
    """Baseline and follow-up values of 4 outcomes with correlated errors.

    The exposure (0/1, or continuous) moves only "y0", by *effect*. Two
    covariates "c1" and "c2" have no effect.
    """
    rng = np.random.default_rng(seed)
    index = pd.Index([f"u{i}" for i in range(n)], name="unit")
    values = rng.normal(size=n) if continuous else rng.integers(0, 2, n).astype(float)
    exposure = pd.Series(values, index=index, name="exposure")
    columns = ["y0", "y1", "y2", "y3"]
    shared = rng.normal(size=(n, 1))
    baseline = pd.DataFrame(rng.normal(size=(n, 4)) + shared, index=index, columns=columns)
    followup = 0.6 * baseline + 0.5 * (rng.normal(size=(n, 4)) + shared)
    followup["y0"] += effect * exposure
    covariates = pd.DataFrame(rng.normal(size=(n, 2)), index=index, columns=["c1", "c2"])
    return baseline, followup, exposure, covariates


@pytest.mark.parametrize("model", ["ancova", "change", "followup"])
def test_one_outcome_gives_the_squared_hc3_t(model):
    baseline, followup, exposure, covariates = _trial(seed=1)
    followup.iloc[:4, 1] = np.nan  # y1 loses 4 samples
    covariates.iloc[10:12, 0] = np.nan  # the adjusted tier loses 2 more
    given = None if model == "followup" else baseline
    options = {"baseline": given, "model": model, "adjust_for": ["c1"]}
    result = compute_exposure_effects(
        followup[["y1"]], exposure, covariate_data=covariates, **options
    )
    for tier in result.tiers:
        row = result.table.set_index("model").loc[tier]
        joint = joint_exposure_test(
            followup[["y1"]], exposure, tier=tier, covariate_data=covariates, **options
        ).iloc[0]
        assert joint["tier"] == tier and joint["n"] == row["n"]
        assert joint["n"] == (116 if tier == "Univariable" else 114)
        k = 2 + (model == "ancova") + (tier == "Adjusted")
        assert joint["df_denominator"] == row["n"] - k
        assert joint["statistic"] == pytest.approx(row["statistic"] ** 2, abs=1e-8)
        assert joint["p_f"] == pytest.approx(row["p_value"], abs=1e-10)


def test_no_effect_gives_p_values_that_are_not_small():
    p_values = []
    for seed in range(20):
        baseline, followup, exposure, _ = _trial(n=80, seed=seed)
        p_values.append(joint_exposure_test(followup, exposure, baseline=baseline).iloc[0])
    table = pd.DataFrame(p_values)
    assert table["p_value"].mean() > 0.3 and table["p_f"].mean() > 0.3
    assert (table["p_value"] < 0.05).mean() <= 0.2


def test_a_clear_effect_gives_a_tiny_p():
    baseline, followup, exposure, _ = _trial(effect=1.0)
    result = joint_exposure_test(followup, exposure, baseline=baseline)
    assert list(result.columns) == RESULT_COLUMNS and len(result) == 1
    joint = result.iloc[0]
    assert joint["p_value"] < 1e-8 and joint["p_f"] < 1e-8
    assert joint["tier"] == "Univariable"
    assert joint["n_outcomes"] == joint["df"] == 4 and joint["n"] == 120
    assert joint["df_denominator"] == 117
    assert joint["f_statistic"] == pytest.approx(joint["statistic"] / 4)


def test_a_continuous_exposure_works():
    baseline, followup, exposure, _ = _trial(effect=0.5, continuous=True)
    assert exposure.nunique() == len(exposure)
    joint = joint_exposure_test(followup, exposure, baseline=baseline).iloc[0]
    assert joint["p_value"] < 1e-8
    one = joint_exposure_test(followup[["y0"]], exposure, baseline=baseline).iloc[0]
    row = compute_exposure_effects(followup[["y0"]], exposure, baseline=baseline).table.iloc[0]
    assert one["statistic"] == pytest.approx(row["statistic"] ** 2, abs=1e-8)


def test_missing_values_leave_the_common_complete_samples():
    baseline, followup, exposure, _ = _trial()
    followup.iloc[:5, 0] = np.nan  # samples 0-4
    baseline.iloc[3:8, 2] = np.nan  # samples 3-7
    exposure.iloc[100] = np.nan
    joint = joint_exposure_test(followup, exposure, baseline=baseline).iloc[0]
    assert joint["n"] == 120 - 9
    kept = followup.index.delete([*range(8), 100])
    direct = joint_exposure_test(
        followup.loc[kept], exposure.loc[kept], baseline=baseline.loc[kept]
    ).iloc[0]
    assert joint["statistic"] == pytest.approx(direct["statistic"], rel=1e-12)


def test_covariate_tiers_give_the_coefficients_of_compute_exposure_effects():
    baseline, followup, exposure, covariates = _trial(seed=3)
    tiers = {"Base": [], "One": ["c1"], "Two": ["c1", "c2"]}
    result = compute_exposure_effects(
        followup, exposure, baseline=baseline, model_tiers=tiers, covariate_data=covariates
    )
    table = result.table.set_index(["model", "feature"])
    for tier, terms in tiers.items():
        name, coef, contributions, k = _exposure_contributions(
            followup,
            exposure,
            baseline=baseline,
            model="ancova",
            tier=tier,
            model_tiers=tiers,
            adjust_for=None,
            covariate_data=covariates,
        )
        assert name == tier and k == 3 + len(terms)
        expected = table.loc[tier].reindex(followup.columns)
        np.testing.assert_allclose(coef, expected["coef"], rtol=1e-10)
        # The diagonal of V is the HC3 variance of each outcome.
        np.testing.assert_allclose(np.sqrt((contributions**2).sum(axis=0)), expected["se"])

    options = {"baseline": baseline, "covariate_data": covariates}
    first = joint_exposure_test(followup, exposure, model_tiers=tiers, **options)
    assert first.loc[0, "tier"] == "Base"  # the default is the first tier
    by_tiers = joint_exposure_test(followup, exposure, tier="Two", model_tiers=tiers, **options)
    by_adjust_for = joint_exposure_test(
        followup, exposure, tier="Adjusted", adjust_for=["c1", "c2"], **options
    )
    assert by_adjust_for.loc[0, "statistic"] == pytest.approx(
        by_tiers.loc[0, "statistic"], rel=1e-12
    )
    assert by_tiers.loc[0, "statistic"] != pytest.approx(first.loc[0, "statistic"])


def test_two_outcomes_match_a_direct_sandwich():
    """V comes from the statsmodels residuals, leverages and (X'X)^-1 of each outcome."""
    baseline, followup, exposure, covariates = _trial(seed=4, effect=0.3)
    coefs, contributions = [], []
    for col in ("y0", "y1"):
        design = sm.add_constant(np.column_stack([exposure, baseline[col], covariates["c1"]]))
        fit = sm.OLS(followup[col].to_numpy(), design).fit()
        leverage = fit.get_influence().hat_matrix_diag
        weight = (design @ fit.normalized_cov_params)[:, 1]
        coefs.append(fit.params[1])
        contributions.append(weight * fit.resid / (1 - leverage))
    psi, b = np.column_stack(contributions), np.array(coefs)
    expected = b @ np.linalg.solve(psi.T @ psi, b)
    joint = joint_exposure_test(
        followup[["y0", "y1"]],
        exposure,
        baseline=baseline,
        tier="Adjusted",
        adjust_for=["c1"],
        covariate_data=covariates,
    ).iloc[0]
    assert joint["statistic"] == pytest.approx(expected, rel=1e-10)


def test_joint_test_errors():
    baseline, followup, exposure, covariates = _trial(n=30)
    with pytest.raises(ValueError, match="'Adjusted' is not a model tier"):
        joint_exposure_test(followup, exposure, baseline=baseline, tier="Adjusted")
    with pytest.raises(ValueError, match="at least 5 samples"):
        joint_exposure_test(followup.iloc[:4], exposure, baseline=baseline)
    twins = followup.assign(y4=followup["y0"])  # the same outcome twice
    with pytest.raises(ValueError, match="singular"):
        joint_exposure_test(twins, exposure, baseline=baseline.assign(y4=baseline["y0"]))
    with pytest.raises(ValueError, match="rank-deficient"):
        joint_exposure_test(followup, exposure * 0, baseline=baseline)
    # The input checks of compute_exposure_effects.
    with pytest.raises(ValueError, match="model must be"):
        joint_exposure_test(followup, exposure, baseline=baseline, model="delta")
    with pytest.raises(ValueError, match="needs the baseline"):
        joint_exposure_test(followup, exposure)
    with pytest.raises(ValueError, match="baseline lacks"):
        joint_exposure_test(followup, exposure, baseline=baseline.drop(columns="y2"))
    with pytest.raises(ValueError, match="covariate_data"):
        joint_exposure_test(followup, exposure, baseline=baseline, adjust_for=["c1"])
    with pytest.raises(KeyError, match="not found"):
        joint_exposure_test(
            followup, exposure, baseline=baseline, adjust_for=["c9"], covariate_data=covariates
        )
    with pytest.raises(ValueError, match="does not cover"):
        joint_exposure_test(followup, exposure.iloc[:10], baseline=baseline)
    with pytest.raises(ValueError, match="one column per outcome"):
        joint_exposure_test(followup[[]], exposure, baseline=baseline)
