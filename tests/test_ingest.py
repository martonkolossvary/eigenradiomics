"""Tests for ingestion primitives."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from eigenradiomics import (
    find_identical_rows,
    merge_tables,
    normalize_id_column,
    pair_observations,
    resolve_duplicates,
)


class TestNormalizeIdColumn:
    def test_strip_and_collapse_whitespace(self) -> None:
        df = pd.DataFrame({"id": [" 001 ", "a  b", "002"]})
        out, changes = normalize_id_column(df, "id")
        assert out["id"].tolist() == ["001", "a b", "002"]
        assert len(changes) == 2

    def test_blank_tokens_masked(self) -> None:
        df = pd.DataFrame({"id": ["", "nan", "NONE", "x"]})
        out, _ = normalize_id_column(df, "id")
        assert out["id"].isna().sum() == 3
        assert out["id"].iloc[3] == "x"

    def test_lower(self) -> None:
        df = pd.DataFrame({"id": ["AbC"]})
        out, _ = normalize_id_column(df, "id", lower=True)
        assert out["id"].iloc[0] == "abc"

    def test_integer_valued_float_ids_match_integer_ids(self) -> None:
        left, _ = normalize_id_column(pd.DataFrame({"id": [1, 2, 3], "f": [1.0, 2.0, 3.0]}), "id")
        right, changes = normalize_id_column(pd.DataFrame({"id": [1.0, 2.0, np.nan]}), "id")
        assert right["id"].tolist()[:2] == ["1", "2"]
        assert changes["before"].tolist() == ["1.0", "2.0"]
        assert changes["reason"].tolist() == ["integer-valued float"] * 2
        result = merge_tables(left, right, left_on="id", right_on="id")
        assert result.n_matched == 2
        decimals, _ = normalize_id_column(pd.DataFrame({"id": [1.5, 2.0]}), "id")
        assert decimals["id"].tolist() == ["1.5", "2"]

    def test_does_not_mutate_input(self) -> None:
        df = pd.DataFrame({"id": [" 1 "]})
        normalize_id_column(df, "id")
        assert df["id"].iloc[0] == " 1 "

    def test_missing_column_raises(self) -> None:
        with pytest.raises(ValueError, match="not found"):
            normalize_id_column(pd.DataFrame({"a": [1]}), "id")


class TestResolveDuplicates:
    def test_no_duplicates_returns_copy(self) -> None:
        df = pd.DataFrame({"k": [1, 2, 3], "v": [1, 2, 3]})
        kept, dropped = resolve_duplicates(df, "k")
        assert len(kept) == 3
        assert len(dropped) == 0

    def test_error_policy_raises(self) -> None:
        df = pd.DataFrame({"k": [1, 1], "v": [1, 2]})
        with pytest.raises(ValueError, match="duplicate"):
            resolve_duplicates(df, "k", policy="error")

    def test_first_last(self) -> None:
        df = pd.DataFrame({"k": [1, 1, 2], "v": [10, 11, 20]})
        kept_first, _ = resolve_duplicates(df, "k", policy="first")
        kept_last, _ = resolve_duplicates(df, "k", policy="last")
        assert kept_first.loc[kept_first["k"] == 1, "v"].iloc[0] == 10
        assert kept_last.loc[kept_last["k"] == 1, "v"].iloc[0] == 11

    def test_most_complete(self) -> None:
        df = pd.DataFrame({"k": [1, 1], "a": [np.nan, 1.0], "b": [np.nan, 2.0]})
        kept, dropped = resolve_duplicates(df, "k", policy="most_complete")
        assert len(kept) == 1
        assert kept["a"].iloc[0] == 1.0
        assert len(dropped) == 1

    def test_min_max_by_order_column(self) -> None:
        df = pd.DataFrame({"k": [1, 1], "date": [2020, 2018], "v": ["new", "old"]})
        kept_min, _ = resolve_duplicates(df, "k", policy="min", order_column="date")
        kept_max, _ = resolve_duplicates(df, "k", policy="max", order_column="date")
        assert kept_min["v"].iloc[0] == "old"  # earliest
        assert kept_max["v"].iloc[0] == "new"  # latest

    def test_min_without_order_column_raises(self) -> None:
        df = pd.DataFrame({"k": [1, 1]})
        with pytest.raises(ValueError, match="order_column"):
            resolve_duplicates(df, "k", policy="min")

    def test_min_order_column_not_found_raises(self) -> None:
        df = pd.DataFrame({"k": [1, 1], "v": [1, 2]})
        with pytest.raises(ValueError, match="order_column 'ghost' not found"):
            resolve_duplicates(df, "k", policy="min", order_column="ghost")

    def test_unknown_policy_raises(self) -> None:
        df = pd.DataFrame({"k": [1, 1]})
        with pytest.raises(ValueError, match="Unknown duplicate policy"):
            resolve_duplicates(df, "k", policy="bogus")

    def test_missing_key_raises(self) -> None:
        with pytest.raises(ValueError, match="Key column"):
            resolve_duplicates(pd.DataFrame({"a": [1]}), "k")

    def test_multicolumn_key(self) -> None:
        df = pd.DataFrame({"p": [1, 1, 1], "m": ["a", "a", "b"], "v": [1, 2, 3]})
        kept, dropped = resolve_duplicates(df, ["p", "m"], policy="first")
        assert len(kept) == 2
        assert len(dropped) == 1


class TestMergeTables:
    def test_matched_and_unmatched(self) -> None:
        left = pd.DataFrame({"PatientID": ["1", "2", "999"], "f": [1.0, 2.0, 3.0]})
        right = pd.DataFrame({"TAJ": ["1", "2", "888"], "age": [60, 70, 80]})
        result = merge_tables(left, right, left_on="PatientID", right_on="TAJ", how="left")
        assert result.n_matched == 2
        assert result.left_only["PatientID"].tolist() == ["999"]
        assert result.right_only["TAJ"].tolist() == ["888"]
        assert result.merged.shape[0] == 3

    def test_validate_one_to_one_violation_raises(self) -> None:
        left = pd.DataFrame({"id": ["1", "1"], "f": [1.0, 2.0]})
        right = pd.DataFrame({"id": ["1"], "age": [60]})
        with pytest.raises(Exception, match="one_to_one|unique|merge"):
            merge_tables(left, right, left_on="id", right_on="id", validate="one_to_one")

    def test_inner_join(self) -> None:
        left = pd.DataFrame({"id": ["1", "2", "3"], "f": [1.0, 2.0, 3.0]})
        right = pd.DataFrame({"id": ["2", "3"], "age": [70, 80]})
        result = merge_tables(left, right, left_on="id", right_on="id", how="inner")
        assert result.merged.shape[0] == 2
        assert result.n_matched == 2

    def test_missing_keys_do_not_match(self) -> None:
        left = pd.DataFrame({"id": ["1", None, np.nan], "f": [1.0, 2.0, 3.0]})
        right = pd.DataFrame({"id": ["1", None], "age": [60, 70]})
        result = merge_tables(left, right, left_on="id", right_on="id", how="left")
        assert result.n_matched == 1
        assert result.left_only["f"].tolist() == [2.0, 3.0]
        assert result.right_only["age"].tolist() == [70]
        assert result.merged.shape[0] == 3
        assert result.merged["age"].tolist()[0] == 60
        assert result.merged["age"].iloc[1:].isna().all()
        assert list(result.merged.columns) == ["id", "f", "age"]
        inner = merge_tables(left, right, left_on="id", right_on="id", how="inner")
        assert inner.merged["f"].tolist() == [1.0]

    def test_mismatched_key_lengths_raises(self) -> None:
        left = pd.DataFrame({"a": [1], "b": [2]})
        right = pd.DataFrame({"c": [1]})
        with pytest.raises(ValueError, match="same number"):
            merge_tables(left, right, left_on=["a", "b"], right_on="c")


def test_id_report_lists_reasons_and_collisions() -> None:
    df = pd.DataFrame({"id": [" A1", "A1", "B  2", "none", "C3"]})
    _, changes = normalize_id_column(df, "id")
    by_before = changes.set_index("before")
    assert by_before.loc[" A1", "reason"] == "whitespace"
    assert bool(by_before.loc[" A1", "collision"]) and bool(by_before.loc["A1", "collision"])
    assert by_before.loc["A1", "reason"] == ""  # unchanged, but it collides
    assert by_before.loc["none", "reason"] == "blank token"
    assert "C3" not in by_before.index


def test_merge_reports_row_counts() -> None:
    left = pd.DataFrame({"id": ["a", "a", "b", None], "v": [1, 2, 3, 4]})
    right = pd.DataFrame({"id": ["a", "b", "b", "c"], "w": [1, 2, 3, 4]})
    result = merge_tables(left, right, left_on="id", right_on="id")
    assert result.n_matched == 2
    assert (result.n_left_matched_rows, result.n_right_matched_rows) == (3, 3)
    assert (result.n_left_missing_keys, result.n_right_missing_keys) == (1, 0)
    assert result.n_merged_rows == len(result.merged) == 5


class TestFindIdenticalRows:
    def test_groups_rows_with_equal_values(self) -> None:
        table = pd.DataFrame({"a": [1.0, 2.0, 1.0, 3.0, 2.0], "b": [5.0, 6.0, 5.0, 7.0, 6.0]})
        groups = find_identical_rows(table, ["a", "b"])
        assert groups.tolist() == [1, 2, 1, pd.NA, 2]

    def test_missing_values_match_and_empty_rows_get_no_label(self) -> None:
        table = pd.DataFrame(
            {"a": [1.0, 1.0, np.nan, np.nan], "b": [np.nan, np.nan, np.nan, np.nan]}
        )
        groups = find_identical_rows(table, ["a", "b"])
        assert groups.tolist() == [1, 1, pd.NA, pd.NA]

    def test_other_columns_do_not_count(self) -> None:
        table = pd.DataFrame({"id": ["x", "y"], "a": [1.0, 1.0]})
        assert find_identical_rows(table, ["a"]).tolist() == [1, 1]

    def test_keeps_the_index_of_the_table(self) -> None:
        table = pd.DataFrame({"a": [1.0, 1.0]}, index=[10, 20])
        assert find_identical_rows(table, ["a"]).index.tolist() == [10, 20]

    def test_no_shared_rows(self) -> None:
        groups = find_identical_rows(pd.DataFrame({"a": [1.0, 2.0]}), ["a"])
        assert groups.isna().all()

    def test_unknown_column(self) -> None:
        with pytest.raises(ValueError, match="not found"):
            find_identical_rows(pd.DataFrame({"a": [1.0]}), ["b"])


class TestPairObservations:
    def table(self) -> pd.DataFrame:
        return pd.DataFrame(
            {
                "case": ["c1", "c1", "c2", "c3", "c3", "c3", "c4", None],
                "reader": [1, 2, 1, 1, 1, 2, 3, 1],
                "image": ["i1", "i2", "i3", "i4", "i5", "i6", "i7", "i8"],
            }
        )

    def test_pairs_unpaired_and_repeated(self) -> None:
        result = pair_observations(
            self.table(), key="case", member="reader", first=1, second=2, id_column="image"
        )
        assert result.pairs.to_dict("records") == [
            {"case": "c1", "image_1": "i1", "image_2": "i2"}
        ]
        assert sorted(result.unpaired["image"]) == ["i3", "i8"]
        assert sorted(result.repeated["image"]) == ["i4", "i5", "i6"]

    def test_other_member_values_are_left_out(self) -> None:
        result = pair_observations(
            self.table(), key="case", member="reader", first=1, second=2, id_column="image"
        )
        seen = set(result.unpaired["image"]) | set(result.repeated["image"])
        assert "i7" not in seen

    def test_several_key_columns_and_text_members(self) -> None:
        table = pd.DataFrame(
            {
                "patient": ["p1", "p1", "p1", "p1"],
                "lesion": ["a", "a", "b", "b"],
                "visit": ["baseline", "followup", "baseline", "followup"],
                "image": ["i1", "i2", "i3", "i4"],
            }
        )
        result = pair_observations(
            table,
            key=["patient", "lesion"],
            member="visit",
            first="baseline",
            second="followup",
            id_column="image",
        )
        assert list(result.pairs.columns) == [
            "patient",
            "lesion",
            "image_baseline",
            "image_followup",
        ]
        assert result.pairs["image_followup"].tolist() == ["i2", "i4"]
        assert result.unpaired.empty and result.repeated.empty

    def test_checks(self) -> None:
        with pytest.raises(ValueError, match="not found"):
            pair_observations(
                self.table(), key="x", member="reader", first=1, second=2, id_column="image"
            )
        with pytest.raises(ValueError, match="different"):
            pair_observations(
                self.table(), key="case", member="reader", first=1, second=1, id_column="image"
            )
