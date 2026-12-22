"""Bit-exact parity tests for fast_correlation_threshold against pycytominer."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from cellprofiler_fast.pycytominer_fast import (
    fast_correlation_threshold,
    fast_correlation_threshold_exclude,
)


def test_fast_correlation_threshold_bit_exact_vs_pycytominer() -> None:
    pycytominer = pytest.importorskip("pycytominer")
    from pycytominer.operations import correlation_threshold

    rng = np.random.default_rng(42)
    n_wells, n_base = 30, 120
    base = rng.normal(size=(n_wells, n_base))
    # Create collinear feature clusters + exact duplicates + missingness
    noisy_clones = base[:, :60] + 0.02 * rng.normal(size=(n_wells, 60))
    exact_dups = base[:, :10].copy()
    mat = np.hstack([base, noisy_clones, exact_dups])
    cols = [f"Cells_Feature_{i:03d}" for i in range(mat.shape[1])]
    df = pd.DataFrame(mat, columns=cols)
    df.insert(0, "Metadata_Well", [f"A{i + 1:02d}" for i in range(n_wells)])

    for thr in (0.75, 0.90, 0.99):
        ref_excl = sorted(correlation_threshold(df, features=cols, threshold=thr))
        fast_excl = fast_correlation_threshold(df, features=cols, threshold=thr)
        assert fast_excl == ref_excl, f"Mismatch at threshold={thr}: {set(fast_excl) ^ set(ref_excl)}"

    # Also test NaN handling branch
    df_nan = df.copy()
    df_nan.loc[0, "Cells_Feature_005"] = np.nan
    df_nan.loc[3, "Cells_Feature_125"] = np.nan
    ref_nan = set(correlation_threshold(df_nan, features=cols, threshold=0.9))
    fast_nan = fast_correlation_threshold_exclude(df_nan, cols, threshold=0.9)
    assert fast_nan == ref_nan


def test_fast_correlation_threshold_infer_rejects_image_table_matching_pycytominer() -> None:
    """Regression test: `features='infer'` on Image.csv/Image.parquet must raise ValueError matching Pycytominer."""
    pycytominer = pytest.importorskip("pycytominer")
    from pycytominer.operations import correlation_threshold

    img_df = pd.DataFrame(
        {
            "ImageNumber": [1, 2],
            "Metadata_Plate": ["000123", "000123"],
            "Metadata_Well": ["A01", "B02"],
            "Count_Cells": [120, 140],
            "Count_Nuclei": [120, 140],
            "ExecutionTime_03MeasureImageQuality": [0.42, 0.39],
            "ImageQuality_FocusScore_OrigDNA": [0.18, 0.21],
        }
    )
    with pytest.raises(ValueError, match="No features or metadata found"):
        correlation_threshold(img_df, features="infer")
    with pytest.raises(ValueError, match="No features or metadata found"):
        fast_correlation_threshold(img_df, features="infer")
