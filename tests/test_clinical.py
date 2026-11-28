"""Tests for the feature-vs-clinical correlation helpers."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from eigenradiomics import (
    RadiomicsDataset,
    compute_clinical_correlations,
    compute_module_trait_associations,
    encode_clinical_series,
)


def _eig_traits(n: int = 60):
    """Eigengenes (one tied to a marker) + mixed-type traits, shared index."""
    rng = np.random.default_rng(3)
    idx = [f"S{i}" for i in range(n)]
    m0 = rng.standard_normal(n)
    eig = pd.DataFrame(
        {"wgcna_0": m0, "wgcna_1": rng.standard_normal(n), "wgcna_2": np.full(n, 1.0)},
        index=idx,  # wgcna_2 is constant -> exercises the degenerate-pair skip
    )
    traits = pd.DataFrame(
        {
            "age": 60 + 5 * rng.standard_normal(n),
            "marker": m0 * 1.5 + rng.standard_normal(n),  # tied to wgcna_0
            "sex": rng.choice(["male", "female"], n),
            "flat": ["x"] * n,  # no variance -> dropped
        },
        index=idx,
    )
    return eig, traits


# ---- encode_clinical_series ----------------------------------------------


def test_encode_numeric_passthrough():
    s = pd.Series([1.0, 2.0, np.nan, 4.0])
    out = encode_clinical_series(s)
    assert out.tolist()[:2] == [1.0, 2.0]
    assert np.isnan(out.iloc[2])


def test_encode_numeric_strings():
    out = encode_clinical_series(pd.Series(["3", "1", "2"]))
    assert out.tolist() == [3.0, 1.0, 2.0]


def test_encode_binary_and_ordinal_tokens():
    out = encode_clinical_series(pd.Series(["yes", "no", "Male", "FEMALE", "III"]))
    assert out.tolist() == [1.0, 0.0, 0.0, 1.0, 3.0]


def test_encode_unknown_categories_ordinal_alphabetical():
    out = encode_clinical_series(pd.Series(["beta", "alpha", "gamma", "alpha"]))
    # alphabetical -> alpha=1, beta=2, gamma=3
    assert out.tolist() == [2.0, 1.0, 3.0, 1.0]


def test_encode_mostly_categorical_with_one_numeric_token():
    # A lone parseable token must not flip the column to (mostly-NaN) numeric;
    # it should ordinal-encode every value instead.
    out = encode_clinical_series(pd.Series(["mild", "moderate", "3", "severe"]))
    assert out.notna().all()
    assert out.nunique() == 4


def test_encode_partial_token_match_uses_categories():
    # One token ("no") is in the binary map, but the others are not. The
    # column must use the categorical path, not turn the others into NaN.
    out = encode_clinical_series(pd.Series(["never", "former", "current", "no"]))
    assert out.notna().all()
    assert out.nunique() == 4
    stage = encode_clinical_series(pd.Series(["IIIA", "IIIB", "IIIA", None]))
    assert stage.tolist()[:3] == [1.0, 2.0, 1.0]
    assert np.isnan(stage.iloc[3])


# ---- compute_clinical_correlations ---------------------------------------


def _toy(n: int = 60):
    """Features driven by two latents; clinical vars tied to those latents."""
    rng = np.random.default_rng(0)
    a = rng.standard_normal(n)
    b = rng.standard_normal(n)
    idx = [f"S{i}" for i in range(n)]
    X = pd.DataFrame(
        {
            "original__f0": a + 0.2 * rng.standard_normal(n),
            "original__f1": a + 0.2 * rng.standard_normal(n),
            "original__f2": b + 0.2 * rng.standard_normal(n),
        },
        index=idx,
    )
    clinical = pd.DataFrame(
        {
            "drives_a": a + 0.1 * rng.standard_normal(n),
            "sex": rng.choice(["male", "female"], n),
            "constant": ["x"] * n,  # no variance -> dropped
        },
        index=idx,
    )
    return X, clinical


def test_dataframe_inputs_drop_constant_variable():
    X, clinical = _toy()
    corr = compute_clinical_correlations(X, clinical, method="spearman", min_pairs=20)
    assert list(corr.index) == list(X.columns)
    assert "constant" not in corr.columns  # zero-variance variable dropped
    assert set(corr.columns) == {"drives_a", "sex"}
    # f0/f1 (driven by a) correlate with drives_a more than f2 (driven by b)
    assert corr.loc["original__f0", "drives_a"] > corr.loc["original__f2", "drives_a"]


def test_clinical_name_same_as_feature_name_stays_apart():
    X, clinical = _toy()
    # A clinical variable with the same name as a feature, but other values.
    clinical = clinical.rename(columns={"drives_a": "original__f2"})
    corr = compute_clinical_correlations(X, clinical, min_pairs=20)
    assert corr.shape == (3, 2)
    assert list(corr.index) == list(X.columns)
    assert list(corr.columns) == ["original__f2", "sex"]
    expected = X["original__f2"].corr(clinical["original__f2"], method="spearman")
    assert corr.loc["original__f2", "original__f2"] == pytest.approx(expected)


def test_radiomics_dataset_with_column_names():
    X, clinical = _toy()
    data = pd.concat([X, clinical], axis=1)
    ds = RadiomicsDataset(data, feature_columns=list(X.columns))
    corr = compute_clinical_correlations(ds, ["drives_a", "sex"], min_pairs=20)
    assert list(corr.index) == list(X.columns)
    assert list(corr.columns) == ["drives_a", "sex"]


def test_radiomics_dataset_with_clinical_frame():
    X, clinical = _toy()
    ds = RadiomicsDataset(X, feature_columns=list(X.columns))
    corr = compute_clinical_correlations(ds, clinical[["drives_a"]], min_pairs=20)
    assert list(corr.columns) == ["drives_a"]


def test_no_usable_variable_raises():
    X, _ = _toy()
    clinical = pd.DataFrame({"flat": ["x"] * len(X)}, index=X.index)
    with pytest.raises(ValueError, match="non-missing, varying"):
        compute_clinical_correlations(X, clinical, min_pairs=20)


def test_clinical_must_be_frame_without_dataset():
    X, _ = _toy()
    with pytest.raises(TypeError, match="DataFrame when features"):
        compute_clinical_correlations(X, ["drives_a"], min_pairs=20)


def test_invalid_method_raises():
    X, clinical = _toy()
    with pytest.raises(ValueError, match="spearman.*pearson.*kendall"):
        compute_clinical_correlations(X, clinical, method="cosine")


# ---- compute_module_trait_associations -----------------------------------


def test_module_trait_basic_r_p_fdr():
    eig, traits = _eig_traits()
    mtr = compute_module_trait_associations(eig, traits, min_pairs=20)
    assert set(mtr) == {"r", "p", "p_fdr"}
    assert "flat" not in mtr["r"].columns  # constant trait dropped
    assert list(mtr["r"].index) == ["wgcna_0", "wgcna_1", "wgcna_2"]
    # the tied module/trait pair is strong and significant...
    assert mtr["r"].loc["wgcna_0", "marker"] > 0.5
    assert mtr["p"].loc["wgcna_0", "marker"] < 0.05
    assert (mtr["p_fdr"] >= mtr["p"]).to_numpy()[~np.isnan(mtr["p"].to_numpy())].all()
    # ...and the constant module stays NaN (degenerate pair skipped)
    assert np.isnan(mtr["r"].loc["wgcna_2", "marker"])


def test_module_trait_from_dataset_columns():
    eig, traits = _eig_traits()
    data = pd.concat([eig.rename(columns=lambda c: f"orig__{c}"), traits], axis=1)
    feature_cols = [c for c in data.columns if c.startswith("orig__")]
    ds = RadiomicsDataset(data, feature_columns=feature_cols)
    mtr = compute_module_trait_associations(eig, ds, ["marker", "age"], min_pairs=20)
    assert list(mtr["r"].columns) == ["marker", "age"]


def test_module_trait_from_dataset_metadata():
    eig, traits = _eig_traits()
    data = pd.concat([eig.rename(columns=lambda c: f"orig__{c}"), traits], axis=1)
    ds = RadiomicsDataset(data, feature_columns=[f"orig__{c}" for c in eig.columns])
    mtr = compute_module_trait_associations(eig, ds, min_pairs=20)  # uses ds.metadata
    assert "marker" in mtr["r"].columns


def test_module_trait_index_mismatch_raises():
    eig, traits = _eig_traits()
    traits = traits.copy()
    traits.index = [f"OTHER{i}" for i in range(len(traits))]
    with pytest.raises(ValueError, match="no common index"):
        compute_module_trait_associations(eig, traits, min_pairs=20)


def test_module_trait_no_usable_raises():
    eig, _ = _eig_traits()
    traits = pd.DataFrame({"flat": ["x"] * len(eig)}, index=eig.index)
    with pytest.raises(ValueError, match="non-missing, varying"):
        compute_module_trait_associations(eig, traits, min_pairs=20)


def test_module_trait_invalid_method_raises():
    eig, traits = _eig_traits()
    with pytest.raises(ValueError, match="spearman.*pearson.*kendall"):
        compute_module_trait_associations(eig, traits, method="cosine")


def test_disjoint_index_raises_distinct_error():
    # A pure index mismatch must report itself, not masquerade as "not enough data".
    X, clinical = _toy()
    clinical = clinical.copy()
    clinical.index = [f"OTHER{i}" for i in range(len(clinical))]
    with pytest.raises(ValueError, match="no common index"):
        compute_clinical_correlations(X, clinical, min_pairs=20)


@pytest.mark.parametrize("method", ["spearman", "pearson", "kendall"])
def test_return_p_gives_r_p_and_the_bh_fdr(method):
    from scipy import stats

    from eigenradiomics._stats import _fdr_correct

    X, clinical = _toy()
    X.iloc[:5, 2] = np.nan  # f2 keeps 55 complete rows
    out = compute_clinical_correlations(X, clinical, method=method, min_pairs=20, return_p=True)
    assert set(out) == {"r", "p", "p_fdr"}
    default = compute_clinical_correlations(X, clinical, method=method, min_pairs=20)
    pd.testing.assert_frame_equal(out["r"], default)
    func = {"spearman": stats.spearmanr, "pearson": stats.pearsonr, "kendall": stats.kendalltau}
    keep = X["original__f2"].notna()
    expected = func[method](X.loc[keep, "original__f2"], clinical.loc[keep, "drives_a"])[1]
    assert out["p"].loc["original__f2", "drives_a"] == pytest.approx(expected, rel=1e-12)
    flat = out["p"].to_numpy().ravel()
    np.testing.assert_allclose(out["p_fdr"].to_numpy().ravel(), _fdr_correct(flat))


def test_return_p_leaves_pairs_with_too_few_rows_empty():
    X, clinical = _toy()
    X.iloc[:45, 1] = np.nan  # f1 keeps 15 complete rows, fewer than min_pairs
    out = compute_clinical_correlations(X, clinical, min_pairs=20, return_p=True)
    assert out["r"].loc["original__f1"].isna().all()
    assert out["p"].loc["original__f1"].isna().all()
    assert out["p_fdr"].loc["original__f1"].isna().all()
