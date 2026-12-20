"""Tests for zero-CSV discovery, zero-padded plate IDs, incomplete FOV fail-closed guard,
writable & read-only C99 Docker compile mounts, and benchmark table formatting.
"""
from __future__ import annotations

import concurrent.futures as cf
import os
from pathlib import Path
import shutil
import pandas as pd
import pytest

from cellprofiler_cuda.benchmark_suite import (
    BUNDLED_ANALYSIS_5CH,
    BUNDLED_ILLUM_5CH,
    format_benchmark_markdown_table,
)
from cellprofiler_cuda.discovery import build_load_data_csvs, discover_plate_images
from cellprofiler_cuda.runner import (
    CP_ACCEL_SO,
    KERNELS_DIR,
    _read_load_data_csv,
    _resolve_c99_so_target,
    _validate_load_data_against_cppipe,
    ensure_cp_accel_so,
    resolve_cppipe_preset,
)
from cellprofiler_cuda.runtime_resources import make_stage_dir


def test_bundled_presets_resolve_inside_package() -> None:
    assert BUNDLED_ILLUM_5CH.is_file()
    assert BUNDLED_ANALYSIS_5CH.is_file()
    assert resolve_cppipe_preset("jump-5ch", kind="illum") == BUNDLED_ILLUM_5CH
    assert resolve_cppipe_preset("jump-5ch", kind="analysis") == BUNDLED_ANALYSIS_5CH


def test_writable_c99_compile_has_no_duplicate_docker_mount() -> None:
    """Regression test: writable install `ensure_cp_accel_so(force=True)` must not duplicate Docker mounts."""
    so_path = ensure_cp_accel_so(force=True)
    assert so_path.is_file()


def test_readonly_existing_so_force_recompile_falls_back_to_cache(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Regression test: `force=True` when `KERNELS_DIR` is read-only with an existing `.so` routes to cache."""
    monkeypatch.setenv("CP_CUDA_CACHE_DIR", str(tmp_path / "cache"))
    real_access = os.access
    ro_set = {str(KERNELS_DIR), str(KERNELS_DIR.resolve()), str(CP_ACCEL_SO), str(CP_ACCEL_SO.resolve())}

    def _fake_access(p: object, mode: int) -> bool:
        if mode == os.W_OK and (str(p) in ro_set or str(Path(str(p)).resolve()) in ro_set):
            return False
        return real_access(p, mode)  # type: ignore[arg-type]

    monkeypatch.setattr(os, "access", _fake_access)
    expected = tmp_path / "cache" / "cellprofiler-cuda" / "_cp_kernels_cp428.so"
    assert _resolve_c99_so_target(force=True) == expected
    so_out = ensure_cp_accel_so(force=True)
    assert so_out == expected
    assert so_out.is_file()
    # Next ordinary invocation (force=False) MUST select the newer cached rebuild, not the older packaged .so
    assert _resolve_c99_so_target(force=False) == expected
    assert ensure_cp_accel_so(force=False) == expected


def test_zero_padded_numeric_plate_id_preserved_across_load_data(tmp_path: Path) -> None:
    """Regression test: numeric plate IDs like '000123' must never coerce to integer 123."""
    ph_dir = tmp_path / "000123" / "Images"
    ph_dir.mkdir(parents=True)
    for ch in range(1, 6):
        (ph_dir / f"r01c01f01p01-ch{ch}sk1fk1fl1.tiff").write_bytes(b"II*\x00")

    ill_csv, ana_csv, pid, roles, n_fovs = build_load_data_csvs(
        tmp_path / "000123",
        tmp_path / "csvs",
        illum_dir=tmp_path / "illum",
        plate_id="000123",
    )
    assert pid == "000123" and n_fovs == 1
    df_ill = _read_load_data_csv(ill_csv)
    assert df_ill.iloc[0]["Metadata_Plate"] == "000123"
    assert ana_csv is not None
    df_ana = _read_load_data_csv(ana_csv)
    assert df_ana.iloc[0]["Metadata_Plate"] == "000123"
    assert df_ana.iloc[0]["FileName_IllumDNA"] == "000123_IllumDNA.npy"


def test_incomplete_fov_fails_closed_by_default_and_allows_opt_in_skip(tmp_path: Path) -> None:
    """Regression test: FOVs missing one or more channels must raise ValueError unless opted in."""
    ph_dir = tmp_path / "PartialPlate" / "Images"
    ph_dir.mkdir(parents=True)
    # Site 1 has all 5 channels; Site 2 is missing channel 5 (Mito)
    for ch in range(1, 6):
        (ph_dir / f"r02c03f01p01-ch{ch}sk1fk1fl1.tiff").write_bytes(b"II*\x00")
    for ch in range(1, 5):
        (ph_dir / f"r02c03f02p01-ch{ch}sk1fk1fl1.tiff").write_bytes(b"II*\x00")

    with pytest.raises(ValueError, match="incomplete FOV"):
        discover_plate_images(tmp_path / "PartialPlate")

    _, roles, recs = discover_plate_images(tmp_path / "PartialPlate", allow_incomplete_fovs=True)
    assert len(recs) == 1 and recs[0]["Metadata_Site"] == 1 and len(roles) == 5


def test_entire_plate_missing_channel_fails_closed_at_discovery_and_preflight(tmp_path: Path) -> None:
    """Regression test: an entire plate missing Mito across all FOVs must fail closed immediately."""
    ph_dir = tmp_path / "MissingMitoPlate" / "Images"
    ph_dir.mkdir(parents=True)
    for site in (1, 2):
        for ch in range(1, 5):  # ch5 (Mito) omitted on every FOV
            (ph_dir / f"r01c01f0{site}p01-ch{ch}sk1fk1fl1.tiff").write_bytes(b"II*\x00")

    with pytest.raises(ValueError, match="missing expected channel.*Mito"):
        discover_plate_images(tmp_path / "MissingMitoPlate")

    # Explicit 4-channel assay map succeeds for discovery, then fails preflight if fed into a 5-channel .cppipe
    ill_csv, ana_csv, _, roles4, _ = build_load_data_csvs(
        tmp_path / "MissingMitoPlate",
        tmp_path / "csv4",
        illum_dir=tmp_path / "illum4",
        channel_map_spec="DNA=1,ER=2,RNA=3,AGP=4",
    )
    assert roles4 == ["DNA", "ER", "RNA", "AGP"]
    with pytest.raises(ValueError, match="OrigMito"):
        _validate_load_data_against_cppipe(BUNDLED_ILLUM_5CH, pd.read_csv(ill_csv, dtype=str))
    assert ana_csv is not None
    with pytest.raises(ValueError, match="OrigMito"):
        _validate_load_data_against_cppipe(BUNDLED_ANALYSIS_5CH, pd.read_csv(ana_csv, dtype=str))


def test_concurrent_same_process_make_stage_dir_is_collision_free(tmp_path: Path) -> None:
    """Regression test: concurrent threads in the same process must receive unique staging directories."""
    with cf.ThreadPoolExecutor(max_workers=8) as pool:
        results = list(
            pool.map(lambda _: make_stage_dir("illum", "run", fallback_parent=tmp_path), range(8))
        )
    paths = [p for p, _ in results]
    try:
        assert len(set(paths)) == 8
        assert all(p.is_dir() for p in paths)
    finally:
        for p in paths:
            shutil.rmtree(p, ignore_errors=True)


def test_microscope_folder_discovery_phenix_imagexpress_yokogawa(tmp_path: Path) -> None:
    ph_dir = tmp_path / "PhenixPlate" / "Images"
    ph_dir.mkdir(parents=True)
    for ch in range(1, 6):
        (ph_dir / f"r02c03f01p01-ch{ch}sk1fk1fl1.tiff").write_bytes(b"II*\x00")
        (ph_dir / f"r02c03f02p01-ch{ch}sk1fk1fl1.tiff").write_bytes(b"II*\x00")

    ill_csv, ana_csv, pid, roles, n_fovs = build_load_data_csvs(
        tmp_path / "PhenixPlate",
        tmp_path / "out_csv",
        illum_dir=tmp_path / "illum",
    )
    assert pid == "PhenixPlate"
    assert roles == ["DNA", "ER", "RNA", "AGP", "Mito"]
    assert n_fovs == 2
    assert ill_csv.is_file() and ana_csv is not None and ana_csv.is_file()
    ana_txt = ana_csv.read_text(encoding="utf-8")
    assert "FileName_OrigWGPhalloidin" in ana_txt
    assert "PhenixPlate_IllumAGP.npy" in ana_txt

    ix_dir = tmp_path / "IXPlate"
    ix_dir.mkdir()
    for ch in range(1, 6):
        (ix_dir / f"Assay_D05_s1_w{ch}.tif").write_bytes(b"II*\x00")
    _, roles2, recs2 = discover_plate_images(ix_dir)
    assert len(recs2) == 1 and recs2[0]["Metadata_Well"] == "D05" and len(roles2) == 5

    yk_dir = tmp_path / "YokoPlate"
    yk_dir.mkdir()
    for ch in range(1, 6):
        (yk_dir / f"Assay_E07_T0001F003L01A01Z01C0{ch}.tif").write_bytes(b"II*\x00")
    _, _, recs3 = discover_plate_images(yk_dir)
    assert len(recs3) == 1 and recs3[0]["Metadata_Well"] == "E07" and recs3[0]["Metadata_Site"] == 3


def test_benchmark_table_formatter_includes_cpu_fallback_and_cuda() -> None:
    fake_receipt = {
        "n_fovs": 16,
        "illumination": {"stock_wall_seconds": 15.0, "accel_wall_seconds": 1.0, "speedup_vs_stock": 15.0, "all_bit_exact": True},
        "runs": {
            "stock_cp428": {"analysis_wall_seconds": 80.0, "total_wall_seconds": 84.0, "fov_per_second": 0.2},
            "cpu_c99": {"analysis_wall_seconds": 20.0, "total_wall_seconds": 24.0, "fov_per_second": 0.8},
            "gpu_cuda_0": {"analysis_wall_seconds": 15.0, "total_wall_seconds": 19.0, "fov_per_second": 1.07},
        },
        "parity": {
            "cpu_c99": {"passed": True, "total_failed_columns": 0, "total_numeric_columns": 4652},
            "gpu_cuda_0": {"passed": True, "total_failed_columns": 0, "total_numeric_columns": 4652},
        },
    }
    tbl = format_benchmark_markdown_table(fake_receipt)
    assert "cpu_c99" in tbl and "gpu_cuda_0" in tbl and "PASS (0/4652)" in tbl and "3.50x" in tbl
