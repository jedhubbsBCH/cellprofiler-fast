"""Tests for zero-CSV microscope folder discovery, read-only cache fallback, and benchmark formatting."""
from __future__ import annotations

from pathlib import Path

from cellprofiler_cuda.benchmark_suite import (
    BUNDLED_ANALYSIS_5CH,
    BUNDLED_ILLUM_5CH,
    format_benchmark_markdown_table,
)
from cellprofiler_cuda.discovery import build_load_data_csvs, discover_plate_images
from cellprofiler_cuda.runner import resolve_cppipe_preset


def test_bundled_presets_resolve_inside_package() -> None:
    assert BUNDLED_ILLUM_5CH.is_file()
    assert BUNDLED_ANALYSIS_5CH.is_file()
    assert resolve_cppipe_preset("jump-5ch", kind="illum") == BUNDLED_ILLUM_5CH
    assert resolve_cppipe_preset("jump-5ch", kind="analysis") == BUNDLED_ANALYSIS_5CH


def test_microscope_folder_discovery_phenix_imagexpress_yokogawa(tmp_path: Path) -> None:
    # 1. Opera Phenix / Operetta naming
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
    assert ",B03,1," in ana_txt or "B03,1" in ana_txt

    # 2. ImageXpress naming
    ix_dir = tmp_path / "IXPlate"
    ix_dir.mkdir()
    for ch in range(1, 6):
        (ix_dir / f" Assay_D05_s1_w{ch}.tif").write_bytes(b"II*\x00")
    pid2, roles2, recs2 = discover_plate_images(ix_dir)
    assert len(recs2) == 1 and recs2[0]["Metadata_Well"] == "D05" and len(roles2) == 5

    # 3. Yokogawa CV7000/CV8000 naming
    yk_dir = tmp_path / "YokoPlate"
    yk_dir.mkdir()
    for ch in range(1, 6):
        (yk_dir / f"Assay_E07_T0001F003L01A01Z01C0{ch}.tif").write_bytes(b"II*\x00")
    _, roles3, recs3 = discover_plate_images(yk_dir)
    assert len(recs3) == 1 and recs3[0]["Metadata_Well"] == "E07" and recs3[0]["Metadata_Site"] == 3


def test_benchmark_table_formatter_includes_cpu_fallback_and_cuda() -> None:
    fake_receipt = {
        "n_fovs": 16,
        "illumination": {"stock_wall_seconds": 15.0, "accel_wall_seconds": 1.0, "speedup_vs_stock": 15.0, "all_bit_exact": True},
        "runs": {
            "stock_cp428": {"analysis_wall_seconds": 80.0, "fov_per_second": 0.2},
            "cpu_c99": {"analysis_wall_seconds": 20.0, "fov_per_second": 0.8},
            "gpu_cuda_0": {"analysis_wall_seconds": 15.0, "fov_per_second": 1.07},
        },
        "parity": {
            "cpu_c99": {"passed": True, "total_failed_columns": 0, "total_numeric_columns": 4652},
            "gpu_cuda_0": {"passed": True, "total_failed_columns": 0, "total_numeric_columns": 4652},
        },
    }
    tbl = format_benchmark_markdown_table(fake_receipt)
    assert "cpu_c99" in tbl and "gpu_cuda_0" in tbl and "PASS (0/4652)" in tbl
