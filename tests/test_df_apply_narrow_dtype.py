import numpy as np
import pandas as pd
import pytest

from libaarhusxyz.xyz import df_apply

ROWS = np.array([True, False, True, False])


def test_df_apply_narrows_wide_int_diff_into_narrow_int_column():
    # Destination uses the library's deliberately narrow dtype (int8); the externally
    # supplied diff defaults to int64. pandas 3 rejects this on width alone before the fix.
    df = pd.DataFrame({"mask": np.array([0, 1, 0, 1], dtype=np.int8)})
    diffdf = pd.DataFrame({"mask": np.array([1, 0], dtype=np.int64)})

    df_apply(df, diffdf, ROWS)

    assert df["mask"].tolist() == [1, 1, 0, 1]
    assert df["mask"].dtype == np.int8


def test_df_apply_narrows_whole_float_diff_into_int_column():
    # An int column round-tripped to float64 (e.g. via CSV/NaN) still carries whole
    # numbers; it must land back in the narrow int8 column, not be rejected.
    df = pd.DataFrame({"mask": np.array([0, 1, 0, 1], dtype=np.int8)})
    diffdf = pd.DataFrame({"mask": np.array([1.0, 0.0], dtype=np.float64)})

    df_apply(df, diffdf, ROWS)

    assert df["mask"].tolist() == [1, 1, 0, 1]
    assert df["mask"].dtype == np.int8


def test_df_apply_int_diff_into_float_column():
    # Reverse round-trip: destination is float64, diff is int64. Must assign cleanly.
    df = pd.DataFrame({"c": np.array([0.0, 1.0, 0.0, 1.0], dtype=np.float64)})
    diffdf = pd.DataFrame({"c": np.array([1, 0], dtype=np.int64)})

    df_apply(df, diffdf, ROWS)

    assert df["c"].tolist() == [1.0, 1.0, 0.0, 1.0]
    assert df["c"].dtype == np.float64


def test_df_apply_narrows_wide_float_diff_into_narrow_float_column():
    df = pd.DataFrame({"c": np.array([0, 1, 0, 1], dtype=np.float32)})
    diffdf = pd.DataFrame({"c": np.array([1.0, 0.0], dtype=np.float64)})

    df_apply(df, diffdf, ROWS)

    assert df["c"].tolist() == [1.0, 1.0, 0.0, 1.0]
    assert df["c"].dtype == np.float32


def test_df_apply_nullable_int_column_with_na():
    # Pandas nullable Int8 column (supports pd.NA); the extension dtype must not be
    # fed to numpy -- pandas narrows the Int64 diff (incl. pd.NA) natively instead.
    df = pd.DataFrame({"mask": pd.array([0, 1, 0, 1], dtype="Int8")})
    diffdf = pd.DataFrame({"mask": pd.array([1, pd.NA], dtype="Int64")})

    df_apply(df, diffdf, ROWS)

    assert df["mask"].dtype == "Int8"
    assert df["mask"].tolist() == [1, 1, pd.NA, 1]


def test_df_apply_wide_nullable_int_diff_into_narrow_numpy_column():
    # A wide *nullable* Int64 diff (no NA) must narrow into numpy int8 just like a
    # plain int64 would -- not be rejected on width.
    df = pd.DataFrame({"mask": np.array([0, 1, 0, 1], dtype=np.int8)})
    diffdf = pd.DataFrame({"mask": pd.array([1, 0], dtype="Int64")})

    df_apply(df, diffdf, ROWS)

    assert df["mask"].tolist() == [1, 1, 0, 1]
    assert df["mask"].dtype == np.int8


def test_df_apply_numpy_int_diff_into_nullable_column():
    # Reverse mix: numpy int8 diff into a nullable Int8 destination.
    df = pd.DataFrame({"mask": pd.array([0, 1, 0, 1], dtype="Int8")})
    diffdf = pd.DataFrame({"mask": np.array([1, 0], dtype=np.int8)})

    df_apply(df, diffdf, ROWS)

    assert df["mask"].dtype == "Int8"
    assert df["mask"].tolist() == [1, 1, 0, 1]


def test_df_apply_nullable_na_into_numpy_int_column_is_rejected():
    # A numpy int8 column physically cannot hold pd.NA; this must raise, not corrupt.
    df = pd.DataFrame({"mask": np.array([0, 1, 0, 1], dtype=np.int8)})
    diffdf = pd.DataFrame({"mask": pd.array([1, pd.NA], dtype="Int8")})

    with pytest.raises((TypeError, ValueError)):
        df_apply(df, diffdf, ROWS)


def test_df_apply_rejects_out_of_range_int_diff():
    # 300 does not fit int8: we must NOT silently wrap it to 44. The value is left for
    # pandas, which refuses the lossy assignment rather than corrupting the column.
    df = pd.DataFrame({"mask": np.array([0, 1, 0, 1], dtype=np.int8)})
    diffdf = pd.DataFrame({"mask": np.array([300, 0], dtype=np.int64)})

    with pytest.raises((TypeError, ValueError)):
        df_apply(df, diffdf, ROWS)


def test_df_apply_rejects_fractional_float_into_int_column():
    # 1.5 is not representable as int8; must not be truncated silently.
    df = pd.DataFrame({"mask": np.array([0, 1, 0, 1], dtype=np.int8)})
    diffdf = pd.DataFrame({"mask": np.array([1.5, 0.0], dtype=np.float64)})

    with pytest.raises((TypeError, ValueError)):
        df_apply(df, diffdf, ROWS)
