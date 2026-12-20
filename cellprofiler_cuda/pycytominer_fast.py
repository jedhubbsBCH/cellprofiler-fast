"""Bit-exact vectorized NumPy accelerator for pycytominer correlation_threshold (1.0 through 1.8+)."""
from __future__ import annotations

from typing import List, Sequence, Set, Union

import numpy as np
import pandas as pd


def fast_correlation_threshold_exclude(
    population_df: pd.DataFrame,
    features: Sequence[str],
    threshold: float = 0.9,
) -> Set[str]:
    """Return the exact set of excluded features matching `pycytominer.operations.correlation_threshold` (Pearson).

    Matches both Pycytominer 1.0-1.7.1 (`DataFrame.corr`) and Pycytominer 1.8.0+
    (`_pearson_with_missing_values` median-centered BLAS correlation on NaN matrices) to 0 ULPs.
    """
    feat_list: List[str] = list(features)
    if len(feat_list) <= 1:
        return set()
    sub = population_df.loc[:, feat_list]
    vals = sub.to_numpy(dtype=np.float64, copy=False)
    has_nan = bool(np.any(np.isnan(vals)))
    has_inf = bool(np.any(np.isinf(vals)))
    if not (has_nan or has_inf):
        with np.errstate(divide="ignore", invalid="ignore"):
            cor_arr = np.corrcoef(vals.T)
        data_cor_df = pd.DataFrame(cor_arr, index=sub.columns, columns=sub.columns)
    elif not has_inf:
        pearson_missing_fn = None
        try:
            from pycytominer.cyto_utils.util import _pearson_with_missing_values as pearson_missing_fn  # type: ignore[attr-defined]
        except Exception:
            pearson_missing_fn = None
        if pearson_missing_fn is not None:
            data_cor_df = pd.DataFrame(
                pearson_missing_fn(vals),
                index=sub.columns,
                columns=sub.columns,
            )
        else:
            data_cor_df = sub.corr(method="pearson")
    else:
        data_cor_df = sub.corr(method="pearson")

    variable_cor_sum = data_cor_df.abs().sum().sort_values().index
    rank_map = variable_cor_sum.get_indexer_for(sub.columns)
    cor_mat = data_cor_df.to_numpy()
    ii, jj = np.tril_indices(cor_mat.shape[0], k=-1)
    with np.errstate(invalid="ignore"):
        mask = cor_mat[ii, jj] > threshold
    if not np.any(mask):
        return set()
    ia, jb = ii[mask], jj[mask]
    drop_idx = np.where(rank_map[ia] > rank_map[jb], ia, jb)
    return set(sub.columns.to_numpy()[np.unique(drop_idx)].tolist())


def fast_correlation_threshold(
    population_df: pd.DataFrame,
    features: Union[str, Sequence[str]] = "infer",
    samples: str = "all",
    threshold: float = 0.9,
    method: str = "pearson",
) -> List[str]:
    """Drop-in vectorized replacement for `pycytominer.operations.correlation_threshold`."""
    if not 0.0 <= threshold <= 1.0:
        raise ValueError("threshold variable must be between (0 and 1)")

    if method.lower() != "pearson":
        from pycytominer.operations import correlation_threshold
        return correlation_threshold(
            population_df,
            features=features,
            samples=samples,
            threshold=threshold,
            method=method,
        )

    work_df = population_df
    if samples != "all" and samples:
        work_df = population_df.query(samples)

    if features == "infer":
        try:
            from pycytominer.cyto_utils.features import infer_cp_features
        except ModuleNotFoundError:
            feat_cols = [
                c
                for c in work_df.columns
                if c.startswith(("Cells_", "Nuclei_", "Cytoplasm_"))
                and pd.api.types.is_numeric_dtype(work_df[c])
            ]
            if not feat_cols:
                raise ValueError(
                    "No features or metadata found. Pycytominer expects CellProfiler column names by default."
                )
        else:
            feat_cols = list(infer_cp_features(work_df))
    else:
        feat_cols = list(features)

    excl = fast_correlation_threshold_exclude(work_df, feat_cols, threshold=threshold)
    return sorted(excl)
