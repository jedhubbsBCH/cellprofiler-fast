"""Deterministic multi-core CSV & Parquet parity verifier against stock CellProfiler 4.2.8."""
from __future__ import annotations

import concurrent.futures as cf
import json
from pathlib import Path
import sys
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.csv as pacsv

from .runtime_resources import get_mp_context

_NON_FEATURE_PREFIXES = (
    "ExecutionTime_",
    "PathName_",
    "URL_",
)


def _read_cp_csv_fast(path: Path) -> pd.DataFrame:
    conv = pacsv.ConvertOptions(
        column_types={"Metadata_Plate": pa.string(), "Metadata_Well": pa.string()}
    )
    tbl = pacsv.read_csv(str(path), convert_options=conv)
    return tbl.to_pandas()


def _build_image_alignment(ref_img: pd.DataFrame, tst_img: pd.DataFrame) -> Dict[int, int]:
    """Map test `ImageNumber` -> reference `ImageNumber` using FileName_* or Metadata_* keys."""
    fn_all = sorted(
        c for c in ref_img.columns if c.startswith("FileName_") and c in tst_img.columns
    )
    fn_non_illum = [c for c in fn_all if not c.startswith("FileName_Illum")]
    fn_cols = fn_non_illum if fn_non_illum else fn_all
    meta_cols = [
        c
        for c in ("Metadata_Plate", "Metadata_Well", "Metadata_Site")
        if c in ref_img.columns and c in tst_img.columns
    ]
    key_cols = fn_cols if fn_cols else meta_cols
    if not key_cols or "ImageNumber" not in ref_img.columns or "ImageNumber" not in tst_img.columns:
        return {int(v): int(v) for v in tst_img.get("ImageNumber", pd.Series(dtype=int)).tolist()}

    ref_map: Dict[Tuple[str, ...], int] = {}
    for _, row in ref_img[key_cols + ["ImageNumber"]].iterrows():
        k = tuple(str(row[c]) for c in key_cols)
        ref_map[k] = int(row["ImageNumber"])

    tst_to_ref: Dict[int, int] = {}
    for _, row in tst_img[key_cols + ["ImageNumber"]].iterrows():
        k = tuple(str(row[c]) for c in key_cols)
        if k not in ref_map:
            raise ValueError(f"Test Image.csv row key {k} not found in reference Image.csv")
        tst_to_ref[int(row["ImageNumber"])] = ref_map[k]
    return tst_to_ref


def _compare_single_table(
    args: Tuple[str, str, str, Dict[int, int], float, float]
) -> Dict[str, Any]:
    table_name, ref_path_s, tst_path_s, tst_to_ref_img, abs_tol, rel_tol = args
    df_ref = _read_cp_csv_fast(Path(ref_path_s))
    df_tst = _read_cp_csv_fast(Path(tst_path_s))

    if len(df_ref) != len(df_tst):
        return {
            "table": table_name,
            "passed": False,
            "error": f"Row count mismatch: ref={len(df_ref)} vs test={len(df_tst)}",
            "n_rows": int(len(df_tst)),
            "n_numeric_columns": 0,
            "n_failed_columns": 1,
        }

    if "ImageNumber" in df_tst.columns and tst_to_ref_img:
        df_tst = df_tst.copy()
        df_tst["ImageNumber"] = df_tst["ImageNumber"].map(lambda x: tst_to_ref_img.get(int(x), int(x)))

    sort_cols = [c for c in ("ImageNumber", "ObjectNumber") if c in df_ref.columns and c in df_tst.columns]
    if sort_cols and len(df_ref) > 0:
        df_ref = df_ref.sort_values(sort_cols).reset_index(drop=True)
        df_tst = df_tst.sort_values(sort_cols).reset_index(drop=True)

    ignore_cols = set(sort_cols)
    num_cols: List[str] = []
    for col in df_ref.columns:
        if col in ignore_cols or col.startswith("Metadata_"):
            continue
        if any(col.startswith(p) for p in _NON_FEATURE_PREFIXES):
            continue
        if col not in df_tst.columns:
            return {
                "table": table_name,
                "passed": False,
                "error": f"Missing column in test output: {col}",
                "n_rows": int(len(df_ref)),
                "n_numeric_columns": 0,
                "n_failed_columns": 1,
            }
        if pd.api.types.is_numeric_dtype(df_ref[col]) or pd.api.types.is_numeric_dtype(df_tst[col]):
            num_cols.append(col)

    failed_cols: List[Dict[str, Any]] = []
    max_abs_table = 0.0
    max_rel_at_max_abs = 0.0
    worst_col: Optional[str] = None
    exact_zero_cols = 0

    for col in num_cols:
        a = pd.to_numeric(df_ref[col], errors="coerce").to_numpy(dtype=np.float64)
        b = pd.to_numeric(df_tst[col], errors="coerce").to_numpy(dtype=np.float64)
        nan_mismatch = int(np.sum(np.isnan(a) != np.isnan(b)))
        valid = ~(np.isnan(a) | np.isnan(b))
        if np.any(valid):
            diff = np.abs(a[valid] - b[valid])
            rel = diff / np.maximum(np.abs(a[valid]), 1e-12)
            m_abs = float(np.max(diff))
            m_rel = float(np.max(rel))
            bad = int(np.sum((diff > abs_tol) & (rel > rel_tol)))
        else:
            m_abs, m_rel, bad = 0.0, 0.0, 0

        if m_abs == 0.0 and nan_mismatch == 0:
            exact_zero_cols += 1
        if m_abs > max_abs_table:
            max_abs_table = m_abs
            max_rel_at_max_abs = m_rel
            worst_col = col
        if nan_mismatch > 0 or bad > 0:
            failed_cols.append(
                {
                    "column": col,
                    "nan_mismatch": nan_mismatch,
                    "violating_rows": bad,
                    "max_abs_diff": m_abs,
                    "max_rel_diff": m_rel,
                }
            )

    return {
        "table": table_name,
        "passed": len(failed_cols) == 0,
        "n_rows": int(len(df_ref)),
        "n_numeric_columns": int(len(num_cols)),
        "n_exact_zero_ulp_columns": int(exact_zero_cols),
        "n_failed_columns": int(len(failed_cols)),
        "max_abs_diff": max_abs_table,
        "max_rel_at_max_abs": max_rel_at_max_abs,
        "worst_column": worst_col,
        "failed_examples": failed_cols[:10],
    }


def verify_csv_directories_parity(
    ref_dir: Path,
    test_dir: Path,
    *,
    abs_tol: float = 1e-4,
    rel_tol: float = 1e-4,
    tables: Optional[Sequence[str]] = None,
) -> Dict[str, Any]:
    """Verify numerical parity across all CellProfiler CSV tables in `ref_dir` vs `test_dir`."""
    ref_dir = Path(ref_dir).resolve()
    test_dir = Path(test_dir).resolve()

    if tables is not None:
        csv_names = list(tables)
    else:
        csv_names = sorted(
            p.name
            for p in ref_dir.glob("*.csv")
            if not p.name.endswith("Experiment.csv")
        )
    if not csv_names:
        raise FileNotFoundError(f"No CellProfiler CSV tables found in {ref_dir}")

    missing = [fn for fn in csv_names if not (test_dir / fn).is_file()]
    if missing:
        raise FileNotFoundError(f"Missing expected CSV tables in {test_dir}: {missing}")

    img_table = "Image.csv" if "Image.csv" in csv_names else next((n for n in csv_names if n.endswith("Image.csv")), None)
    tst_to_ref_img: Dict[int, int] = {}
    if img_table is not None:
        ref_img = _read_cp_csv_fast(ref_dir / img_table)
        tst_img = _read_cp_csv_fast(test_dir / img_table)
        tst_to_ref_img = _build_image_alignment(ref_img, tst_img)

    tasks = [
        (fn, str(ref_dir / fn), str(test_dir / fn), tst_to_ref_img, float(abs_tol), float(rel_tol))
        for fn in csv_names
    ]
    if len(tasks) == 1:
        table_reports = [_compare_single_table(tasks[0])]
    else:
        main_file = getattr(sys.modules.get("__main__"), "__file__", None)
        if main_file and not str(main_file).startswith("<") and Path(str(main_file)).is_file():
            ctx = get_mp_context()
            with cf.ProcessPoolExecutor(max_workers=min(len(tasks), 8), mp_context=ctx) as pool:
                table_reports = list(pool.map(_compare_single_table, tasks))
        else:
            with cf.ThreadPoolExecutor(max_workers=min(len(tasks), 8)) as tpool:
                table_reports = list(tpool.map(_compare_single_table, tasks))

    total_cols = sum(int(r["n_numeric_columns"]) for r in table_reports)
    total_exact = sum(int(r.get("n_exact_zero_ulp_columns", 0)) for r in table_reports)
    total_failed = sum(int(r["n_failed_columns"]) for r in table_reports)
    global_max_abs = max((float(r.get("max_abs_diff", 0.0)) for r in table_reports), default=0.0)
    passed_all = all(bool(r["passed"]) for r in table_reports)

    return {
        "passed": passed_all,
        "abs_tol": float(abs_tol),
        "rel_tol": float(rel_tol),
        "ref_dir": str(ref_dir),
        "test_dir": str(test_dir),
        "total_numeric_columns": total_cols,
        "total_exact_zero_ulp_columns": total_exact,
        "total_failed_columns": total_failed,
        "global_max_abs_diff": global_max_abs,
        "tables": table_reports,
    }
