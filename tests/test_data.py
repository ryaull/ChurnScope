"""Tests for churnscope.data.

These run fully offline: they use a 30-row fixture carved out of the real
dataset (including two of the blank-TotalCharges / tenure-0 rows) plus the
synthetic generator. Nothing here touches the network.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from churnscope import config
from churnscope.data import clean, load_raw, make_synthetic, sha256

FIXTURE = Path(__file__).parent / "fixtures" / "telco_sample.csv"


@pytest.fixture
def raw() -> pd.DataFrame:
    return load_raw(FIXTURE)


def test_fixture_has_expected_schema(raw: pd.DataFrame) -> None:
    for column in [*config.FEATURES, config.TARGET, config.ID_COLUMN]:
        assert column in raw.columns, column
    assert len(raw) == 30


def test_clean_produces_integer_target(raw: pd.DataFrame) -> None:
    df = clean(raw)
    assert "churn" in df.columns
    assert config.TARGET not in df.columns
    assert set(df["churn"].unique()) <= {0, 1}
    assert df["churn"].sum() == 12


def test_clean_drops_identifier(raw: pd.DataFrame) -> None:
    assert config.ID_COLUMN not in clean(raw).columns


def test_clean_coerces_numeric_columns(raw: pd.DataFrame) -> None:
    df = clean(raw)
    for column in config.NUMERIC_FEATURES:
        assert pd.api.types.is_numeric_dtype(df[column]), column
        assert not df[column].isna().any(), column


def test_blank_total_charges_becomes_zero(raw: pd.DataFrame) -> None:
    """The 11 tenure-0 customers ship with a blank TotalCharges."""
    blank_mask = raw["TotalCharges"].str.strip() == ""
    assert blank_mask.sum() == 2, "fixture should carry the blank-TotalCharges quirk"

    df = clean(raw)
    affected = df.loc[blank_mask.to_numpy()]
    assert (affected["TotalCharges"] == 0.0).all()
    assert (affected["tenure"] == 0).all()


def test_clean_is_idempotent_in_row_count(raw: pd.DataFrame) -> None:
    assert len(clean(raw)) == len(raw)


def test_clean_rejects_unexpected_target_values(raw: pd.DataFrame) -> None:
    broken = raw.copy()
    broken.loc[0, config.TARGET] = "Maybe"
    with pytest.raises(ValueError, match="unexpected values"):
        clean(broken)


def test_clean_rejects_missing_columns(raw: pd.DataFrame) -> None:
    with pytest.raises(ValueError, match="missing expected columns"):
        clean(raw.drop(columns=["Contract"]))


def test_load_raw_missing_file_is_actionable(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="churnscope.data fetch"):
        load_raw(tmp_path / "nope.csv")


def test_sha256_matches_hashlib(tmp_path: Path) -> None:
    import hashlib

    target = tmp_path / "blob.bin"
    payload = b"churnscope" * 1000
    target.write_bytes(payload)
    assert sha256(target) == hashlib.sha256(payload).hexdigest()


class TestSynthetic:
    def test_schema_matches_raw(self, raw: pd.DataFrame) -> None:
        assert list(make_synthetic(50).columns) == list(raw.columns)

    def test_is_deterministic(self) -> None:
        pd.testing.assert_frame_equal(make_synthetic(100), make_synthetic(100))

    def test_survives_cleaning(self) -> None:
        df = clean(make_synthetic(500))
        assert len(df) == 500
        assert set(df["churn"].unique()) <= {0, 1}

    def test_has_learnable_signal(self) -> None:
        """Month-to-month contracts should churn more than two-year ones."""
        df = clean(make_synthetic(4000))
        monthly = df.loc[df["Contract"] == "Month-to-month", "churn"].mean()
        two_year = df.loc[df["Contract"] == "Two year", "churn"].mean()
        assert monthly > two_year

    def test_reproduces_blank_total_charges_quirk(self) -> None:
        frame = make_synthetic(1000)
        zero_tenure = frame.loc[frame["tenure"] == 0]
        assert len(zero_tenure) > 0
        assert (zero_tenure["TotalCharges"].astype(str).str.strip() == "").all()
