"""Tests for zero-CSV discovery, zero-padded plate IDs, incomplete FOV fail-closed guard,
writable & read-only C99 Docker compile mounts, and benchmark table formatting.
"""
from __future__ import annotations

import concurrent.futures as cf
import os
from pathlib import Path
import shutil
import stat
import subprocess
import sys
import time
import types
import numpy as np
import pandas as pd
import pytest

import cellprofiler_fast
from cellprofiler_fast.benchmark_suite import (
    BUNDLED_ANALYSIS_5CH,
    BUNDLED_ILLUM_5CH,
    format_benchmark_markdown_table,
    stage_public_jump_fovs,
)
from cellprofiler_fast.discovery import build_load_data_csvs, discover_plate_images
from cellprofiler_fast.kernels import gpu_rpc_server
from cellprofiler_fast.parity import verify_csv_directories_parity
from cellprofiler_fast.pycytominer import correlation_threshold
import cellprofiler_fast.runner as runner_mod
from cellprofiler_fast.runner import (
    CP_ACCEL_SO,
    KERNELS_DIR,
    HardwareTelemetryRecorder,
    _collect_apptainer_binds,
    _docker_shm_flags,
    _parse_illum_cppipe_contract,
    _read_load_data_csv,
    _resolve_c99_so_target,
    _validate_load_data_against_cppipe,
    c99_source_hash,
    ensure_apptainer_sif,
    ensure_cp_accel_so,
    prepare_runtime_cppipe,
    resolve_container_backend,
    resolve_cppipe_preset,
    resolve_gpu_device,
    run_analysis,
    run_illumination,
    run_plate,
)
import cellprofiler_fast.runtime_resources as rr_mod
from cellprofiler_fast.runtime_resources import (
    compute_worker_budget,
    cross_platform_file_lock,
    format_docker_host_path,
    make_stage_dir,
    to_container_path,
)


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
    monkeypatch.setenv("CP_FAST_CACHE_DIR", str(tmp_path / "cache"))
    real_access = os.access
    ro_set = {str(KERNELS_DIR), str(KERNELS_DIR.resolve()), str(CP_ACCEL_SO), str(CP_ACCEL_SO.resolve())}

    def _fake_access(p: object, mode: int) -> bool:
        if mode == os.W_OK and (str(p) in ro_set or str(Path(str(p)).resolve()) in ro_set):
            return False
        return real_access(p, mode)  # type: ignore[arg-type]

    monkeypatch.setattr(os, "access", _fake_access)
    expected = tmp_path / "cache" / "cellprofiler-fast" / f"_cp_kernels_cp428_{c99_source_hash()}.so"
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


def test_cppipe_preflight_covers_colortogray_classifyobjects_radial_heatmap_and_list_consumers(
    tmp_path: Path,
) -> None:
    """Audit #1 regression: preflight must recognize ColorToGray/ClassifyObjects/Radial heatmap outputs
    and reject missing channels referenced via Select images to measure or ImageMath Select the image.
    """
    valid_pipe = tmp_path / "valid_custom.cppipe"
    valid_pipe.write_text(
        """CellProfiler Pipeline: http://www.cellprofiler.org
Version:5
DateRevision:428
GitHash:
ModuleCount:6
HasImagePlaneDetails:False

LoadData:[module_num:1|svn_version:'Unknown'|variable_revision_number:6|show_window:False|notes:[]|batch_state:array([], dtype=uint8)|enabled:True|wants_pause:False]
    Name of the file:load_data.csv

ColorToGray:[module_num:2|svn_version:'Unknown'|variable_revision_number:4|show_window:False|notes:[]|batch_state:array([], dtype=uint8)|enabled:True|wants_pause:False]
    Select the input image:OrigComposite
    Conversion method:Split
    Image name:SplitCh1

ImageMath:[module_num:3|svn_version:'Unknown'|variable_revision_number:5|show_window:False|notes:[]|batch_state:array([], dtype=uint8)|enabled:True|wants_pause:False]
    Operation:Invert
    Name the output image:InvCh1
    Image or measurement?:Image
    Select the image:SplitCh1
    Image or measurement?:Image
    Select the image:InactiveSecondOperandShouldBeIgnored

ClassifyObjects:[module_num:4|svn_version:'Unknown'|variable_revision_number:4|show_window:False|notes:[]|batch_state:array([], dtype=uint8)|enabled:True|wants_pause:False]
    Retain an image of the classified objects?:Yes
    Enter the image name:ClassifiedImg

MeasureObjectIntensityDistribution:[module_num:5|svn_version:'Unknown'|variable_revision_number:6|show_window:False|notes:[]|batch_state:array([], dtype=uint8)|enabled:True|wants_pause:False]
    Select images to measure:SplitCh1, InvCh1
    Save display as image?:Yes
    Output image name:RadialHeatmap

SaveImages:[module_num:6|svn_version:'Unknown'|variable_revision_number:16|show_window:False|notes:[]|batch_state:array([], dtype=uint8)|enabled:True|wants_pause:False]
    Select the image to save:RadialHeatmap
    Select method for constructing file names:Single name
    Select image name for file prefix:InactivePrefixShouldBeIgnored

MeasureImageIntensity:[module_num:7|svn_version:'Unknown'|variable_revision_number:4|show_window:False|notes:[]|batch_state:array([], dtype=uint8)|enabled:True|wants_pause:False]
    Select images to measure:ClassifiedImg
""",
        encoding="utf-8",
    )
    df_ok = pd.DataFrame([{"FileName_OrigComposite": "a.tif", "PathName_OrigComposite": str(tmp_path)}])
    _validate_load_data_against_cppipe(valid_pipe, df_ok)

    # Missing channel referenced ONLY via `Select images to measure` MUST fail closed
    bad_list_pipe = tmp_path / "bad_list.cppipe"
    bad_list_pipe.write_text(
        """CellProfiler Pipeline: http://www.cellprofiler.org
Version:5
DateRevision:428
ModuleCount:2

LoadData:[module_num:1|svn_version:'Unknown'|variable_revision_number:6|show_window:False|notes:[]|batch_state:array([], dtype=uint8)|enabled:True|wants_pause:False]
    Name of the file:load_data.csv

MeasureTexture:[module_num:2|svn_version:'Unknown'|variable_revision_number:7|show_window:False|notes:[]|batch_state:array([], dtype=uint8)|enabled:True|wants_pause:False]
    Select images to measure:OrigComposite, OrigMissingMito
""",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="OrigMissingMito"):
        _validate_load_data_against_cppipe(bad_list_pipe, df_ok)

    # Missing channel referenced ONLY via ImageMath `Select the image` MUST fail closed
    bad_im_pipe = tmp_path / "bad_im.cppipe"
    bad_im_pipe.write_text(
        """CellProfiler Pipeline: http://www.cellprofiler.org
Version:5
DateRevision:428
ModuleCount:2

LoadData:[module_num:1|svn_version:'Unknown'|variable_revision_number:6|show_window:False|notes:[]|batch_state:array([], dtype=uint8)|enabled:True|wants_pause:False]
    Name of the file:load_data.csv

ImageMath:[module_num:2|svn_version:'Unknown'|variable_revision_number:5|show_window:False|notes:[]|batch_state:array([], dtype=uint8)|enabled:True|wants_pause:False]
    Operation:Add
    Name the output image:SumImg
    Image or measurement?:Image
    Select the image:OrigComposite
    Image or measurement?:Image
    Select the image:OrigMissingCh2
""",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="OrigMissingCh2"):
        _validate_load_data_against_cppipe(bad_im_pipe, df_ok)


def test_failed_stock_saveimages_never_reuses_stale_illumination_maps(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Audit #2 regression: if stock CellProfiler exits 0 without writing all expected .npy maps,
    `run_illumination` must raise RuntimeError and leave pre-existing stale maps untouched.
    """
    ph_dir = tmp_path / "000123" / "Images"
    ph_dir.mkdir(parents=True)
    for ch in range(1, 6):
        (ph_dir / f"r01c01f01p01-ch{ch}sk1fk1fl1.tiff").write_bytes(b"II*\x00")
    ill_csv, _, _, _, _ = build_load_data_csvs(tmp_path / "000123", tmp_path / "csv", plate_id="000123")

    out_illum = tmp_path / "illum"
    out_illum.mkdir()
    for role in ("DNA", "ER", "RNA", "AGP", "Mito"):
        (out_illum / f"000123_Illum{role}.npy").write_bytes(b"STALE_OLD_MAP")

    # Simulate stock CellProfiler exiting 0 while SaveImages failed to write Mito (wrote only 4/5 maps)
    def _partial_stock_run(cppipe_p: Path, csv_p: Path, out_d: Path, *args: object, **kwargs: object) -> None:
        for role in ("DNA", "ER", "RNA", "AGP"):
            (out_d / f"123_Illum{role}.npy").write_bytes(b"PARTIAL_NEW")

    monkeypatch.setattr(runner_mod, "run_stock_cellprofiler_container", _partial_stock_run)
    monkeypatch.setattr(runner_mod, "ensure_container_runtime", lambda backend="auto": ("docker", "/usr/bin/docker", None))

    with pytest.raises(RuntimeError, match="000123_IllumMito.npy"):
        run_illumination("jump-5ch", ill_csv, out_illum, accelerated=False)

    # Confirm pre-existing files were not partially corrupted
    for role in ("DNA", "ER", "RNA", "AGP", "Mito"):
        assert (out_illum / f"000123_Illum{role}.npy").read_bytes() == b"STALE_OLD_MAP"


def test_cold_cache_multithreaded_compile_and_cross_version_hash_isolation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Audit #3 & #4 regression: 4 concurrent threads hitting cold cache must not collide,
    and a newer foreign-version `.so` in `~/.cache/cellprofiler-fast` must never win over the hash-matched binary.
    """
    cache_root = tmp_path / "shared_cache"
    monkeypatch.setenv("CP_FAST_CACHE_DIR", str(cache_root))

    # Plant newer dummy binaries from "another version" in the shared cache directory
    cdir = cache_root / "cellprofiler-fast"
    cdir.mkdir(parents=True)
    foreign_c99 = cdir / "_cp_kernels_cp428_deadbeef0000.so"
    legacy_c99 = cdir / "_cp_kernels_cp428.so"
    foreign_cuda = cdir / "_cp_cuda_kernels_deadbeef0000.so"
    for fp in (foreign_c99, legacy_c99, foreign_cuda):
        fp.write_bytes(b"WRONG_VERSION_BINARY")
        future_t = time.time() + 7200.0
        os.utime(fp, (future_t, future_t))

    assert _resolve_c99_so_target(force=False).name == f"_cp_kernels_cp428_{c99_source_hash()}.so"
    assert gpu_rpc_server.resolve_cuda_so_target(force=False).name == f"_cp_cuda_kernels_{gpu_rpc_server.cuda_source_hash()}.so"

    # 4 threads concurrently compiling C99 into cold cache
    with cf.ThreadPoolExecutor(max_workers=4) as pool:
        c99_outs = list(pool.map(lambda _: ensure_cp_accel_so(force=True), range(4)))
    assert len(set(c99_outs)) == 1 and c99_outs[0].is_file()
    assert c99_outs[0] == cdir / f"_cp_kernels_cp428_{c99_source_hash()}.so"

    # If nvcc is available on host, also verify 4 concurrent threads compiling CUDA into cold cache
    try:
        gpu_rpc_server.find_nvcc()
        has_nvcc = True
    except FileNotFoundError:
        has_nvcc = False
    if has_nvcc:
        monkeypatch.setenv("CP_CUDA_ARCHS", "89")
        with cf.ThreadPoolExecutor(max_workers=4) as pool:
            cu_outs = list(pool.map(lambda _: gpu_rpc_server.ensure_cuda_so(force=True), range(4)))
        assert len(set(cu_outs)) == 1 and cu_outs[0].is_file()
        assert cu_outs[0] == cdir / f"_cp_cuda_kernels_{gpu_rpc_server.cuda_source_hash()}.so"


def test_multiplate_illum_contract_validates_grouping_and_expected_maps(tmp_path: Path) -> None:
    """Audit #5 regression: multi-plate LoadData checks grouping and expects per-plate zero-padded maps."""
    df_multi = pd.DataFrame(
        [
            {"Metadata_Plate": "000123", "FileName_OrigDNA": "a.tif", "PathName_OrigDNA": str(tmp_path)},
            {"Metadata_Plate": "000124", "FileName_OrigDNA": "b.tif", "PathName_OrigDNA": str(tmp_path)},
        ]
    )
    plates, chs, expected = _parse_illum_cppipe_contract(BUNDLED_ILLUM_5CH, df_multi, "DNA")
    assert plates == ["000123", "000124"]
    assert chs == ["DNA"]
    assert expected == ["000123_IllumDNA.npy", "000124_IllumDNA.npy"]

    ungrouped = tmp_path / "ungrouped_illum.cppipe"
    ungrouped.write_text(
        BUNDLED_ILLUM_5CH.read_text(encoding="utf-8").replace(
            "Group images by metadata?:Yes", "Group images by metadata?:No"
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="Multi-plate illumination LoadData"):
        _parse_illum_cppipe_contract(ungrouped, df_multi, "DNA")


def test_zero_nvcc_prebuilt_gpu_apptainer_backend_and_pycytominer_api(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify zero-nvcc GPU auto-selection via bundled prebuilt fatbinary, Apptainer backend, and pycytominer API."""
    # 1. Zero-nvcc GPU resolution when prebuilt Linux x86_64 fatbinary is present
    monkeypatch.setenv("CP_FAST_CACHE_DIR", str(tmp_path / "empty_cache"))
    monkeypatch.setattr(
        gpu_rpc_server,
        "find_nvcc",
        lambda: (_ for _ in ()).throw(FileNotFoundError("nvcc intentionally absent")),
    )
    if gpu_rpc_server.has_usable_prebuilt_cuda_so():
        so_p = gpu_rpc_server.ensure_cuda_so(force=False)
        assert so_p.is_file() and gpu_rpc_server.cuda_source_hash() in so_p.name
        if shutil.which("nvidia-smi"):
            assert resolve_gpu_device("auto").startswith("cuda:")

    # 2. Apptainer / Singularity auto-detection & SIF pull when Docker daemon is unavailable
    fake_bin_dir = tmp_path / "bin"
    fake_bin_dir.mkdir()
    fake_apptainer = fake_bin_dir / "apptainer"
    fake_apptainer.write_text(
        "#!/usr/bin/env bash\n"
        "if [ \"$1\" = \"pull\" ]; then\n"
        "  printf 'FAKE_SIF_IMAGE' > \"$2\"\n"
        "  exit 0\n"
        "fi\n"
        "exit 0\n",
        encoding="utf-8",
    )
    fake_apptainer.chmod(fake_apptainer.stat().st_mode | stat.S_IEXEC)
    monkeypatch.setattr(runner_mod, "_DOCKER_DAEMON_CHECKED", False)
    monkeypatch.setenv("PATH", f"{fake_bin_dir}:{os.environ.get('PATH', '')}")
    kind, abin = resolve_container_backend("auto")
    assert kind == "apptainer" and abin == str(fake_apptainer)
    sif = ensure_apptainer_sif(abin)
    assert sif.is_file() and sif.read_bytes() == b"FAKE_SIF_IMAGE"
    binds = _collect_apptainer_binds([tmp_path], [tmp_path / "empty_cache"])
    assert "-B" in binds

    # 3. Clean `cellprofiler_fast.pycytominer.correlation_threshold` & `cellprofiler_fast.run` exports
    assert callable(cellprofiler_fast.run)
    rng = np.random.default_rng(7)
    x = rng.normal(size=(12, 4))
    df_p = pd.DataFrame(
        np.column_stack([x, x[:, :2]]),
        columns=[f"Cells_F{i}" for i in range(6)],
    )
    excl = correlation_threshold(df_p, features=list(df_p.columns), threshold=0.95)
    assert len(excl) == 2


def test_win32_platform_simulation_locks_mounts_and_docker_gpus_detection(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify native Windows (`win32`) compatibility: no `fcntl`, no `os.getloadavg`, msvcrt locks,
    forward-slash Windows Docker mounts, `--shm-size` scaling, and Docker `--gpus all` auto-detection.
    """
    # 1. Subprocess import test with `fcntl` completely blocked (`sys.modules['fcntl'] = None`)
    code = (
        "import sys; sys.modules['fcntl'] = None; "
        "import cellprofiler_fast, cellprofiler_fast.cli, cellprofiler_fast.runner, "
        "cellprofiler_fast.runtime_resources, cellprofiler_fast.kernels.gpu_rpc_server; "
        "print('NO_FCNTL_IMPORT_OK')"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert proc.returncode == 0 and "NO_FCNTL_IMPORT_OK" in proc.stdout, proc.stderr

    # 2. Simulated `msvcrt.locking` path when `_fcntl` is None
    lock_events = []
    fake_msvcrt = types.SimpleNamespace(
        LK_NBLCK=2,
        LK_UNLCK=0,
        locking=lambda fd, mode, nbytes: lock_events.append((mode, nbytes)),
    )
    monkeypatch.setattr(rr_mod, "_fcntl", None)
    monkeypatch.setattr(rr_mod, "_msvcrt", fake_msvcrt)
    lk = tmp_path / "win_locks" / "compile.lock"
    with cross_platform_file_lock(lk):
        assert lk.is_file() and lk.stat().st_size >= 1
    assert lock_events == [(2, 1), (0, 1)]

    # 3. `HardwareTelemetryRecorder` without `os.getloadavg` (absent on Windows)
    monkeypatch.delattr(os, "getloadavg", raising=False)
    rec = HardwareTelemetryRecorder(interval_sec=0.05, gpu_device="cpu")
    rec.start()
    time.sleep(0.12)
    summary = rec.stop_and_summarize()
    assert summary["loadavg_1m"]["samples"] == 0

    # 4. Windows drive & UNC path translation for Docker Desktop `-v` mounts
    assert format_docker_host_path(r"C:\Users\BCH\NeuronPlate01", force_windows=True) == "C:/Users/BCH/NeuronPlate01"
    assert to_container_path(r"C:\Users\BCH\NeuronPlate01", force_windows=True) == "/mnt/host/c/Users/BCH/NeuronPlate01"
    assert format_docker_host_path("D:\\", force_windows=True) == "D:/"
    assert to_container_path(r"\\bch-nas\cellpainting\plate1", force_windows=True) == "/mnt/host_unc/bch-nas/cellpainting/plate1"

    # 5. `--shm-size` flag generation when `/dev/shm` is not bind-mounted (Windows & in-container GPU)
    win_budget = compute_worker_budget(
        host_cpus=16,
        host_ram_gb=32.0,
        docker_ram_gb=16.0,
        docker_cpus=16,
        platform_name="windows",
        avail_shm_gb=0.0,
        probe_docker=False,
    )
    assert win_budget.staging_mode == "disk"
    shm_flags = _docker_shm_flags(9, win_budget, [tmp_path])
    assert len(shm_flags) == 1 and shm_flags[0].startswith("--shm-size=")
    assert _docker_shm_flags(9, win_budget, [tmp_path, Path("/dev/shm")]) == []

    # 6. Windows `resolve_gpu_device` with Docker Desktop `--gpus all` enabled vs disabled
    fake_smi = tmp_path / "nvidia-smi.exe"
    fake_smi.write_text("#!/usr/bin/env bash\necho '0, 15872'\n", encoding="utf-8")
    fake_smi.chmod(fake_smi.stat().st_mode | stat.S_IEXEC)

    monkeypatch.setattr(runner_mod, "is_windows", lambda: True)
    monkeypatch.setattr(runner_mod, "find_nvidia_smi", lambda: str(fake_smi))
    monkeypatch.setattr(runner_mod, "resolve_container_backend", lambda _b="auto": ("docker", "/usr/bin/docker"))
    monkeypatch.setattr(gpu_rpc_server, "has_usable_prebuilt_cuda_so", lambda *, for_container=False: bool(for_container))

    monkeypatch.setattr(runner_mod, "_docker_gpus_usable", lambda: True)
    assert resolve_gpu_device("auto") == "cuda:0"
    assert resolve_gpu_device("cuda:0") == "cuda:0"

    monkeypatch.setattr(runner_mod, "_docker_gpus_usable", lambda: False)
    assert resolve_gpu_device("auto") == "cpu"
    with pytest.raises(RuntimeError, match="docker run --gpus all"):
        resolve_gpu_device("cuda:0")


def test_preflight_overlayoutlines_blank_image_and_complete_cp428_module_catalog(tmp_path: Path) -> None:
    """Verify OverlayOutlines blank-image gating, disable_outlines alignment, conditional subscribers,
    and fail-closed behavior for all 94 CP 4.2.8 modules + legacy aliases (CalculateMath, RunImageJMacro,
    MeasureCorrelation, MeasureNeurons).
    """
    ld_df = pd.DataFrame(
        [{"Metadata_Plate": "P1", "FileName_OrigDNA": "a.tif", "PathName_OrigDNA": str(tmp_path)}]
    )

    # 1. OverlayOutlines with Display outlines on a blank image?:Yes ignores background image even when enabled
    pipe_oo_blank = tmp_path / "adipocytes_blank_outline.cppipe"
    pipe_oo_blank.write_text(
        "CellProfiler Pipeline: http://www.cellprofiler.org\n"
        "Version:5\nDateRevision:428\nGitHash:\nModuleCount:4\nHasImagePlaneDetails:False\n\n"
        "LoadData:[module_num:1|svn_version:'Unknown'|variable_revision_number:6|show_window:False|notes:[]|batch_state:array([], dtype=uint8)|enabled:True|wants_pause:False]\n"
        "    Base image location:None|\n\n"
        "OverlayOutlines:[module_num:2|svn_version:'Unknown'|variable_revision_number:4|show_window:False|notes:[]|batch_state:array([], dtype=uint8)|enabled:True|wants_pause:False]\n"
        "    Display outlines on a blank image?:Yes\n"
        "    Select image on which to display outlines:NonExistentBackground\n"
        "    Name the output image:NucleiOverlay\n\n"
        "MeasureImageAreaOccupied:[module_num:3|svn_version:'Unknown'|variable_revision_number:5|show_window:False|notes:[]|batch_state:array([], dtype=uint8)|enabled:True|wants_pause:False]\n"
        "    Measure the area occupied by:Objects\n"
        "    Select binary images to measure:StaleUnusedBinary\n\n"
        "SaveImages:[module_num:4|svn_version:'Unknown'|variable_revision_number:16|show_window:False|notes:[]|batch_state:array([], dtype=uint8)|enabled:True|wants_pause:False]\n"
        "    Select the image to save:NucleiOverlay\n"
        "    Saved file format:tiff\n",
        encoding="utf-8",
    )
    _validate_load_data_against_cppipe(pipe_oo_blank, ld_df, disable_outlines=False)
    _validate_load_data_against_cppipe(pipe_oo_blank, ld_df, disable_outlines=True)

    # 2. OverlayOutlines with Display outlines on a blank image?:No requires background unless disable_outlines=True
    pipe_oo_bg = tmp_path / "outline_with_bg.cppipe"
    pipe_oo_bg.write_text(
        pipe_oo_blank.read_text(encoding="utf-8").replace(
            "Display outlines on a blank image?:Yes",
            "Display outlines on a blank image?:No",
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="NonExistentBackground"):
        _validate_load_data_against_cppipe(pipe_oo_bg, ld_df, disable_outlines=False)
    _validate_load_data_against_cppipe(pipe_oo_bg, ld_df, disable_outlines=True)

    # 3. Real CP 4.2.8 modules (CalculateMath, RunImageJMacro) & legacy aliases (MeasureCorrelation, MeasureNeurons)
    #    must NOT downgrade missing required channels to a custom-plugin warning
    for extra_mod in (
        "CalculateMath:[module_num:3|svn_version:'Unknown'|variable_revision_number:3|show_window:False|notes:[]|batch_state:array([], dtype=uint8)|enabled:True|wants_pause:False]\n    Name the output measurement:Ratio\n",
        "RunImageJMacro:[module_num:3|svn_version:'Unknown'|variable_revision_number:4|show_window:False|notes:[]|batch_state:array([], dtype=uint8)|enabled:True|wants_pause:False]\n    Select an image to send to your macro:OrigDNA\n",
        "MeasureCorrelation:[module_num:3|svn_version:'Unknown'|variable_revision_number:3|show_window:False|notes:[]|batch_state:array([], dtype=uint8)|enabled:True|wants_pause:False]\n    Select an image to measure:OrigDNA\n",
        "MeasureNeurons:[module_num:3|svn_version:'Unknown'|variable_revision_number:3|show_window:False|notes:[]|batch_state:array([], dtype=uint8)|enabled:True|wants_pause:False]\n    Select the skeletonized image:OrigDNA\n    Export the skeleton graph relationships?:No\n    Intensity image:UnusedGraphIntensity\n",
    ):
        p_mod = tmp_path / "missing_with_known_mod.cppipe"
        p_mod.write_text(
            "CellProfiler Pipeline: http://www.cellprofiler.org\n"
            "Version:5\nDateRevision:428\nGitHash:\nModuleCount:3\nHasImagePlaneDetails:False\n\n"
            "LoadData:[module_num:1|svn_version:'Unknown'|variable_revision_number:6|show_window:False|notes:[]|batch_state:array([], dtype=uint8)|enabled:True|wants_pause:False]\n"
            "    Base image location:None|\n\n"
            "MeasureImageIntensity:[module_num:2|svn_version:'Unknown'|variable_revision_number:4|show_window:False|notes:[]|batch_state:array([], dtype=uint8)|enabled:True|wants_pause:False]\n"
            "    Select images to measure:OrigDNA, OrigMito\n\n"
            + extra_mod,
            encoding="utf-8",
        )
        with pytest.raises(ValueError, match="OrigMito"):
            _validate_load_data_against_cppipe(p_mod, ld_df)


def test_illum_extra_unused_channel_and_32bit_tiff_output_stock_and_accel(tmp_path: Path) -> None:
    """Verify stock & accelerated illumination ignore unused LoadData channels (e.g. OrigBrightfield),
    preserve 32-bit TIFF outputs (not just *.npy), and keep zero-padded plate IDs intact.
    """
    from PIL import Image as PILImage

    img_dir = tmp_path / "imgs"
    img_dir.mkdir()
    rng = np.random.default_rng(123)
    channels = ["DNA", "ER", "RNA", "AGP", "Mito", "Brightfield"]
    row = {"Metadata_Plate": "000123", "Metadata_Well": "A01", "Metadata_Site": "1"}
    for ch in channels:
        arr = rng.integers(100, 3000, size=(80, 80), dtype=np.uint16)
        fn = f"img_{ch}.tif"
        PILImage.fromarray(arr).save(img_dir / fn)
        row[f"FileName_Orig{ch}"] = fn
        row[f"PathName_Orig{ch}"] = str(img_dir)

    ld_csv = tmp_path / "load_data_with_extra_bf.csv"
    pd.DataFrame([row]).to_csv(ld_csv, index=False)

    # Convert bundled 5-channel illumination pipeline to 32-bit floating point TIFF output
    tiff_pipe = tmp_path / "illum_5ch_tiff.cppipe"
    tiff_pipe.write_text(
        BUNDLED_ILLUM_5CH.read_text(encoding="utf-8")
        .replace("Saved file format:npy", "Saved file format:tiff")
        .replace("Image bit depth:8-bit integer", "Image bit depth:32-bit floating point"),
        encoding="utf-8",
    )

    # Contract check: extra OrigBrightfield is excluded, and all 5 expected outputs are .tiff
    plates, chs_stock, exp_stock = _parse_illum_cppipe_contract(
        tiff_pipe, _read_load_data_csv(ld_csv), "auto", accelerated=False
    )
    assert plates == ["000123"]
    assert "Brightfield" not in chs_stock and len(chs_stock) == 5
    assert len(exp_stock) == 5 and all(fn.startswith("000123_") and fn.endswith(".tiff") for fn in exp_stock)

    # Live Stock CP 4.2.8 run with extra OrigBrightfield + 32-bit TIFF + zero-padded plate ID
    out_stock = tmp_path / "out_stock_tiff"
    res_stock = run_illumination(tiff_pipe, ld_csv, out_stock, channels="auto", workers=1, accelerated=False)
    assert sorted(res_stock["outputs"]) == sorted(exp_stock)
    for fn in exp_stock:
        fp = out_stock / fn
        assert fp.is_file() and fp.stat().st_size > 0
        with PILImage.open(fp) as im:
            arr = np.asarray(im)
            assert arr.dtype == np.float32 and arr.shape == (80, 80)

    # Live Accelerated run on same 32-bit TIFF pipeline + extra OrigBrightfield must match Stock bit-identically
    out_accel = tmp_path / "out_accel_tiff"
    res_accel = run_illumination(tiff_pipe, ld_csv, out_accel, channels="auto", workers=1, accelerated=True)
    assert sorted(res_accel["outputs"]) == sorted(exp_stock)
    for fn in exp_stock:
        with PILImage.open(out_stock / fn) as im_s, PILImage.open(out_accel / fn) as im_a:
            assert np.array_equal(np.asarray(im_s), np.asarray(im_a)), f"TIFF mismatch on {fn}"


def test_disable_outlines_preserves_unrelated_png_exports(tmp_path: Path) -> None:
    """Verify `disable_outlines=True` disables OverlayOutlines and its SaveImages modules,
    while keeping unrelated PNG SaveImages exports enabled and preflight-checked.
    """
    pipe_src = tmp_path / "with_png_exports.cppipe"
    pipe_src.write_text(
        "CellProfiler Pipeline: http://www.cellprofiler.org\n"
        "Version:5\nDateRevision:428\nGitHash:\nModuleCount:5\nHasImagePlaneDetails:False\n\n"
        "LoadData:[module_num:1|svn_version:'Unknown'|variable_revision_number:6|show_window:False|notes:[]|batch_state:array([], dtype=uint8)|enabled:True|wants_pause:False]\n"
        "    Base image location:None|\n\n"
        "OverlayOutlines:[module_num:2|svn_version:'Unknown'|variable_revision_number:4|show_window:False|notes:[]|batch_state:array([], dtype=uint8)|enabled:True|wants_pause:False]\n"
        "    Display outlines on a blank image?:Yes\n"
        "    Select image on which to display outlines:None\n"
        "    Name the output image:CellsOverlay\n\n"
        "SaveImages:[module_num:3|svn_version:'Unknown'|variable_revision_number:16|show_window:False|notes:[]|batch_state:array([], dtype=uint8)|enabled:True|wants_pause:False]\n"
        "    Select the image to save:CellsOverlay\n"
        "    Saved file format:png\n"
        "    Overwrite existing files without warning?:No\n\n"
        "SaveImages:[module_num:4|svn_version:'Unknown'|variable_revision_number:16|show_window:False|notes:[]|batch_state:array([], dtype=uint8)|enabled:True|wants_pause:False]\n"
        "    Select the image to save:OrigDNA\n"
        "    Saved file format:png\n"
        "    Overwrite existing files without warning?:No\n\n"
        "SaveImages:[module_num:5|svn_version:'Unknown'|variable_revision_number:16|show_window:False|notes:[]|batch_state:array([], dtype=uint8)|enabled:True|wants_pause:False]\n"
        "    Select the image to save:ColorComposite\n"
        "    Saved file format:png\n"
        "    Overwrite existing files without warning?:No\n",
        encoding="utf-8",
    )
    pipe_rt = prepare_runtime_cppipe(pipe_src, tmp_path / "rt.cppipe", disable_outlines=True)
    rt_text = pipe_rt.read_text(encoding="utf-8")
    assert "OverlayOutlines:[module_num:2|" in rt_text and "module_num:2|" in rt_text
    # Module 2 (OverlayOutlines) and Module 3 (SaveImages of CellsOverlay) must be disabled
    for line in rt_text.splitlines():
        if "module_num:2|" in line or "module_num:3|" in line:
            assert "|enabled:False|" in line, line
        if "module_num:4|" in line or "module_num:5|" in line:
            assert "|enabled:True|" in line, line

    # Preflight with disable_outlines=True must still require ColorComposite for unrelated PNG SaveImages
    ld_missing = pd.DataFrame(
        [{"Metadata_Plate": "P1", "FileName_OrigDNA": "a.tif", "PathName_OrigDNA": str(tmp_path)}]
    )
    with pytest.raises(ValueError, match="ColorComposite"):
        _validate_load_data_against_cppipe(pipe_src, ld_missing, disable_outlines=True)


def test_plate_reconciles_tiff_illum_ignores_stale_npy_and_rejects_unsupported_formats(tmp_path: Path) -> None:
    """Verify `run_plate`:
    1. Rejects unsupported illumination formats (PNG, H5, 8-bit/16-bit integer TIFF) before analysis.
    2. Reconciles `load_data_with_illum.csv` strictly to THIS run's generated 32-bit TIFF maps,
       ignoring poisoned stale `.npy` files in `illum/` and preserving exact cell counts + parity.
    """
    cache_dir = Path(os.environ.get("CP_FAST_JUMP_CACHE", str(tmp_path / "jump_cache")))
    illum_ld_csv, _, n_fovs = stage_public_jump_fovs(cache_dir, n_fovs=1, dl_workers=8)
    assert n_fovs == 1
    ld_row = _read_load_data_csv(illum_ld_csv).iloc[0]

    # Stage 1 real public JUMP-CP FOV into a clean plate folder with standard Phenix channel indices
    plate_in = tmp_path / "plate_input"
    plate_in.mkdir()
    role_order = ["DNA", "ER", "RNA", "AGP", "Mito"]
    for idx, role in enumerate(role_order, start=1):
        src_fp = Path(ld_row[f"PathName_Orig{role}"]) / ld_row[f"FileName_Orig{role}"]
        dst_fp = plate_in / f"r01c01f01p01-ch{idx}sk1fk1fl1.tiff"
        shutil.copy2(src_fp, dst_fp)
    ch_map = "DNA=1,ER=2,RNA=3,AGP=4,Mito=5"

    # 1. Unsupported illumination formats must fail closed before analysis
    base_illum_txt = BUNDLED_ILLUM_5CH.read_text(encoding="utf-8")
    bad_specs = [
        ("png", base_illum_txt.replace("Saved file format:npy", "Saved file format:png"), "Unsupported illumination format"),
        ("h5", base_illum_txt.replace("Saved file format:npy", "Saved file format:h5"), "Unsupported illumination format"),
        ("tiff8", base_illum_txt.replace("Saved file format:npy", "Saved file format:tiff"), "Unsupported TIFF bit depth"),
        (
            "tiff16",
            base_illum_txt.replace("Saved file format:npy", "Saved file format:tiff").replace(
                "Image bit depth:8-bit integer", "Image bit depth:16-bit integer"
            ),
            "Unsupported TIFF bit depth",
        ),
    ]
    for tag, txt, pat in bad_specs:
        bad_pipe = tmp_path / f"bad_illum_{tag}.cppipe"
        bad_pipe.write_text(txt, encoding="utf-8")
        with pytest.raises(ValueError, match=pat):
            run_plate(
                input_dir=plate_in,
                output_dir=tmp_path / f"out_bad_{tag}",
                illum_cppipe=bad_pipe,
                analysis_cppipe="jump-5ch",
                plate_id="000123",
                channel_map=ch_map,
                workers=1,
                gpu="cpu",
                write_parquet=False,
                disable_image_quality=True,
            )

    # 2. Valid 32-bit float TIFF illumination in a directory pre-polluted with poisoned stale `.npy` files
    tiff32_pipe = tmp_path / "illum_32bit_tiff.cppipe"
    tiff32_pipe.write_text(
        base_illum_txt.replace("Saved file format:npy", "Saved file format:tiff").replace(
            "Image bit depth:8-bit integer", "Image bit depth:32-bit floating point"
        ),
        encoding="utf-8",
    )

    out_npy = tmp_path / "plate_out_npy"
    run_plate(
        input_dir=plate_in,
        output_dir=out_npy,
        illum_cppipe="jump-5ch",
        analysis_cppipe="jump-5ch",
        plate_id="000123",
        channel_map=ch_map,
        workers=1,
        gpu="cpu",
        write_parquet=False,
        disable_image_quality=True,
    )

    out_tiff = tmp_path / "plate_out_tiff_with_stale_npy"
    stale_illum_dir = out_tiff / "illum"
    stale_illum_dir.mkdir(parents=True, exist_ok=True)
    # Poison stale .npy maps with extreme values (50.0) that would drastically alter cell segmentation if loaded
    for role in role_order:
        np.save(stale_illum_dir / f"000123_Illum{role}.npy", np.full((1080, 1080), 50.0, dtype=np.float32))

    res_tiff = run_plate(
        input_dir=plate_in,
        output_dir=out_tiff,
        illum_cppipe=tiff32_pipe,
        analysis_cppipe="jump-5ch",
        plate_id="000123",
        channel_map=ch_map,
        workers=1,
        gpu="cpu",
        write_parquet=False,
        disable_image_quality=True,
    )

    # Verify load_data_with_illum.csv points exclusively to THIS run's .tiff maps (zero stale .npy references)
    ld_an = _read_load_data_csv(out_tiff / "load_data" / "load_data_with_illum.csv")
    illum_cols = [c for c in ld_an.columns if c.startswith("FileName_Illum")]
    assert len(illum_cols) == 5
    for col in illum_cols:
        vals = set(ld_an[col].tolist())
        assert all(v.startswith("000123_") and v.endswith(".tiff") for v in vals), (col, vals)
    assert len(res_tiff["illumination"]["outputs"]) == 5

    # Exact cell count & full single-cell parity between fresh NPY and 32-bit TIFF (stale .npy ignored!)
    cells_npy = pd.read_csv(out_npy / "Cells.csv")
    cells_tiff = pd.read_csv(out_tiff / "Cells.csv")
    assert len(cells_tiff) == len(cells_npy) and len(cells_npy) > 0
    rep = verify_csv_directories_parity(out_npy, out_tiff)
    assert rep["passed"], f"TIFF vs NPY plate parity failed: {rep}"


def test_run_analysis_delivers_non_table_saveimages_exports_in_stock_and_accel(tmp_path: Path) -> None:
    """Verify non-outline SaveImages exports (root PNG + subfolder TIFF) reach `output_dir`
    in BOTH stock (`accelerated=False`) and accelerated (`accelerated=True`) analysis runs.
    """
    from PIL import Image as PILImage

    img_dir = tmp_path / "imgs"
    img_dir.mkdir()
    rng = np.random.default_rng(42)
    arr = rng.integers(500, 40000, size=(64, 64), dtype=np.uint16)
    PILImage.fromarray(arr).save(img_dir / "sample_dna.tif")

    ld_csv = tmp_path / "load_data.csv"
    pd.DataFrame(
        [
            {
                "Metadata_Plate": "P1",
                "Metadata_Well": "A01",
                "Metadata_Site": "1",
                "FileName_OrigDNA": "sample_dna.tif",
                "PathName_OrigDNA": str(img_dir),
            }
        ]
    ).to_csv(ld_csv, index=False)

    pipe = tmp_path / "export_png_and_sub_tiff.cppipe"
    pipe.write_text(
        "CellProfiler Pipeline: http://www.cellprofiler.org\n"
        "Version:5\nDateRevision:428\nGitHash:\nModuleCount:4\nHasImagePlaneDetails:False\n\n"
        "LoadData:[module_num:1|svn_version:'Unknown'|variable_revision_number:6|show_window:False|notes:[]|batch_state:array([], dtype=uint8)|enabled:True|wants_pause:False]\n"
        "    Input data file location:Default Input Folder|\n"
        "    Name of the file:load_data.csv\n"
        "    Load images based on this data?:Yes\n"
        "    Base image location:None|\n"
        "    Process just a range of rows?:No\n"
        "    Rows to process:1,100000\n"
        "    Group images by metadata?:No\n"
        "    Select metadata tags for grouping:\n"
        "    Rescale intensities?:Yes\n\n"
        "SaveImages:[module_num:2|svn_version:'Unknown'|variable_revision_number:16|show_window:False|notes:[]|batch_state:array([], dtype=uint8)|enabled:True|wants_pause:False]\n"
        "    Select the type of image to save:Image\n"
        "    Select the image to save:OrigDNA\n"
        "    Select method for constructing file names:Single name\n"
        "    Select image name for file prefix:None\n"
        "    Enter single file name:\\g<Well>_s\\g<Site>_dna_preview\n"
        "    Number of digits:4\n"
        "    Append a suffix to the image file name?:No\n"
        "    Text to append to the image name:\n"
        "    Saved file format:png\n"
        "    Output file location:Default Output Folder|\n"
        "    Image bit depth:8-bit integer\n"
        "    Overwrite existing files without warning?:Yes\n"
        "    When to save:Every cycle\n"
        "    Record the file and path information to the saved image?:No\n"
        "    Create subfolders in the output folder?:No\n"
        "    Base image folder:Elsewhere...|\n"
        "    How to save the series:T (Time)\n"
        "    Save with lossless compression?:Yes\n\n"
        "SaveImages:[module_num:3|svn_version:'Unknown'|variable_revision_number:16|show_window:False|notes:[]|batch_state:array([], dtype=uint8)|enabled:True|wants_pause:False]\n"
        "    Select the type of image to save:Image\n"
        "    Select the image to save:OrigDNA\n"
        "    Select method for constructing file names:Single name\n"
        "    Select image name for file prefix:None\n"
        "    Enter single file name:\\g<Well>_s\\g<Site>_dna_sub\n"
        "    Number of digits:4\n"
        "    Append a suffix to the image file name?:No\n"
        "    Text to append to the image name:\n"
        "    Saved file format:tiff\n"
        "    Output file location:Default Output Folder sub-folder|qa_exports\n"
        "    Image bit depth:16-bit integer\n"
        "    Overwrite existing files without warning?:Yes\n"
        "    When to save:Every cycle\n"
        "    Record the file and path information to the saved image?:No\n"
        "    Create subfolders in the output folder?:No\n"
        "    Base image folder:Elsewhere...|\n"
        "    How to save the series:T (Time)\n"
        "    Save with lossless compression?:Yes\n\n"
        "ExportToSpreadsheet:[module_num:4|svn_version:'Unknown'|variable_revision_number:13|show_window:False|notes:[]|batch_state:array([], dtype=uint8)|enabled:True|wants_pause:False]\n"
        "    Select the column delimiter:Comma (\",\")\n"
        "    Add image metadata columns to your object data file?:No\n"
        "    Add image file and folder names to your object data file?:No\n"
        "    Select the measurements to export:No\n"
        "    Calculate the per-image mean values for object measurements?:No\n"
        "    Calculate the per-image median values for object measurements?:No\n"
        "    Calculate the per-image standard deviation values for object measurements?:No\n"
        "    Output file location:Default Output Folder|\n"
        "    Create a GenePattern GCT file?:No\n"
        "    Select source of sample row name:Metadata\n"
        "    Select the image to use as the identifier:None\n"
        "    Select the metadata to use as the identifier:None\n"
        "    Export all measurement types?:Yes\n"
        "    Press button to select measurements:\n"
        "    Representation of Nan/Inf:NaN\n"
        "    Add a prefix to file names?:No\n"
        "    Filename prefix:\n"
        "    Overwrite existing files without warning?:Yes\n"
        "    Data to export:Do not use\n"
        "    Combine these object measurements with those of the previous object?:No\n"
        "    File name:DATA.csv\n"
        "    Use the object name for the file name?:Yes\n",
        encoding="utf-8",
    )

    expected_exports = ["A01_s1_dna_preview.png", "qa_exports/A01_s1_dna_sub.tiff"]

    out_stock = tmp_path / "out_stock"
    res_stock = run_analysis(pipe, ld_csv, out_stock, workers=1, accelerated=False, disable_outlines=True)
    assert res_stock["exported_files"] == expected_exports
    for rel in expected_exports:
        assert (out_stock / rel).is_file() and (out_stock / rel).stat().st_size > 0

    out_accel = tmp_path / "out_accel"
    res_accel = run_analysis(pipe, ld_csv, out_accel, workers=1, gpu="cpu", accelerated=True, disable_outlines=True)
    assert res_accel["exported_files"] == expected_exports
    for rel in expected_exports:
        assert (out_accel / rel).is_file() and (out_accel / rel).stat().st_size > 0
        with PILImage.open(out_stock / rel) as im_s, PILImage.open(out_accel / rel) as im_a:
            assert np.array_equal(np.asarray(im_s), np.asarray(im_a)), f"Export mismatch on {rel}"


def test_illum_channel_subfolders_and_collision_rejection_stock_and_accel(tmp_path: Path) -> None:
    """Verify channel-specific illumination subfolders (e.g. `<ch>/map.tiff`) stay separate and
    bit-identical to stock CP 4.2.8, while flat filename collisions across channels fail closed.
    """
    from PIL import Image as PILImage

    img_dir = tmp_path / "imgs"
    img_dir.mkdir()
    rng = np.random.default_rng(77)
    channels = ["DNA", "ER", "RNA", "AGP", "Mito"]
    row = {"Metadata_Plate": "P1", "Metadata_Well": "A01", "Metadata_Site": "1"}
    for idx, ch in enumerate(channels, start=1):
        # Distinct spatial gradients per channel so flattening would be immediately detectable
        grad = np.linspace(100 * idx, 4000 * idx, 80, dtype=np.float32)
        arr = np.clip(np.outer(grad, np.linspace(0.5, 1.5, 80)) + rng.integers(0, 50, (80, 80)), 1, 65000).astype(
            np.uint16
        )
        fn = f"img_{ch}.tif"
        PILImage.fromarray(arr).save(img_dir / fn)
        row[f"FileName_Orig{ch}"] = fn
        row[f"PathName_Orig{ch}"] = str(img_dir)

    ld_csv = tmp_path / "ld_illum.csv"
    pd.DataFrame([row]).to_csv(ld_csv, index=False)

    # Rewrite all 5 SaveImages modules in bundled illum pipeline to save `map.tiff` in `<Channel>/` subfolders
    raw_txt = BUNDLED_ILLUM_5CH.read_text(encoding="utf-8")
    sub_txt = (
        raw_txt.replace("Saved file format:npy", "Saved file format:tiff")
        .replace("Image bit depth:8-bit integer", "Image bit depth:32-bit floating point")
    )
    out_lines: list[str] = []
    cur_ch = ""
    for ln in sub_txt.splitlines(keepends=True):
        if "Select the image to save:UpsampledIllum" in ln:
            cur_ch = ln.split("UpsampledIllum", 1)[1].strip()
        if "Enter single file name:" in ln:
            ln = "    Enter single file name:map\n"
        elif "Output file location:Default Output Folder|" in ln and cur_ch:
            ln = f"    Output file location:Default Output Folder sub-folder|{cur_ch}\n"
        out_lines.append(ln)
    sub_pipe = tmp_path / "illum_subfolders.cppipe"
    sub_pipe.write_text("".join(out_lines), encoding="utf-8")

    expected = sorted(f"{ch}/map.tiff" for ch in channels)
    out_stock = tmp_path / "out_stock_sub"
    res_stock = run_illumination(sub_pipe, ld_csv, out_stock, channels="auto", workers=1, accelerated=False)
    assert res_stock["outputs"] == expected

    out_accel = tmp_path / "out_accel_sub"
    res_accel = run_illumination(sub_pipe, ld_csv, out_accel, channels="auto", workers=1, accelerated=True)
    assert res_accel["outputs"] == expected
    assert res_accel["outputs_by_plate_channel"]["P1"] == {ch: f"{ch}/map.tiff" for ch in channels}

    # Every channel subfolder map must match stock bit-identically and remain distinct across channels
    arrays = {}
    for ch in channels:
        rel = f"{ch}/map.tiff"
        with PILImage.open(out_stock / rel) as im_s, PILImage.open(out_accel / rel) as im_a:
            a_s = np.asarray(im_s)
            a_a = np.asarray(im_a)
            assert np.array_equal(a_s, a_a), f"Subfolder illum mismatch on {rel}"
            arrays[ch] = a_a
    # Confirm channels were not collapsed to a single channel's map
    assert not np.array_equal(arrays["DNA"], arrays["RNA"])

    # Flat collision (all 5 channels writing `map.tiff` to root) must fail closed
    flat_pipe = tmp_path / "illum_flat_collision.cppipe"
    flat_pipe.write_text(
        "".join(
            "    Output file location:Default Output Folder|\n"
            if "Output file location:Default Output Folder sub-folder|" in ln
            else ln
            for ln in out_lines
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="collision"):
        run_illumination(flat_pipe, ld_csv, tmp_path / "out_flat_fail", channels="auto", workers=1, accelerated=True)


def test_sequential_saveimages_multiworker_collision_guard_and_path_recording(tmp_path: Path) -> None:
    """Verify:
    1. Two-FOV `Sequential numbers` SaveImages (PNG + subfolder TIFF = 4 files) delivers 4/4 distinct
       bit-identical files for Stock (1w & 2w) and Accelerated (1w & 2w).
    2. Enabling `Record the file and path information to the saved image?:Yes` merges cleanly with
       zero KeyError and rewrites PathName_*/URL_* from deleted staging dirs to `output_dir`.
    3. Constant-filename SaveImages collisions across FOVs fail closed rather than overwriting.
    """
    from PIL import Image as PILImage

    img_dir = tmp_path / "imgs"
    img_dir.mkdir()
    arr1 = np.full((64, 64), 12000, dtype=np.uint16)
    arr1[:32, :] = 35000
    arr2 = np.full((64, 64), 48000, dtype=np.uint16)
    arr2[:, :32] = 6000
    PILImage.fromarray(arr1).save(img_dir / "fov1_dna.tif")
    PILImage.fromarray(arr2).save(img_dir / "fov2_dna.tif")

    ld_csv = tmp_path / "ld_2fov.csv"
    pd.DataFrame(
        [
            {
                "Metadata_Plate": "P1",
                "Metadata_Well": "A01",
                "Metadata_Site": "1",
                "FileName_OrigDNA": "fov1_dna.tif",
                "PathName_OrigDNA": str(img_dir),
            },
            {
                "Metadata_Plate": "P1",
                "Metadata_Well": "A01",
                "Metadata_Site": "2",
                "FileName_OrigDNA": "fov2_dna.tif",
                "PathName_OrigDNA": str(img_dir),
            },
        ]
    ).to_csv(ld_csv, index=False)

    seq_pipe = tmp_path / "seq_exports_with_path_record.cppipe"
    seq_pipe.write_text(
        "CellProfiler Pipeline: http://www.cellprofiler.org\n"
        "Version:5\nDateRevision:428\nGitHash:\nModuleCount:4\nHasImagePlaneDetails:False\n\n"
        "LoadData:[module_num:1|svn_version:'Unknown'|variable_revision_number:6|show_window:False|notes:[]|batch_state:array([], dtype=uint8)|enabled:True|wants_pause:False]\n"
        "    Input data file location:Default Input Folder|\n"
        "    Name of the file:ld_2fov.csv\n"
        "    Load images based on this data?:Yes\n"
        "    Base image location:None|\n"
        "    Process just a range of rows?:No\n"
        "    Rows to process:1,100000\n"
        "    Group images by metadata?:No\n"
        "    Select metadata tags for grouping:\n"
        "    Rescale intensities?:Yes\n\n"
        "SaveImages:[module_num:2|svn_version:'Unknown'|variable_revision_number:16|show_window:False|notes:[]|batch_state:array([], dtype=uint8)|enabled:True|wants_pause:False]\n"
        "    Select the type of image to save:Image\n"
        "    Select the image to save:OrigDNA\n"
        "    Select method for constructing file names:Sequential numbers\n"
        "    Select image name for file prefix:None\n"
        "    Enter single file name:seq_png_\n"
        "    Number of digits:4\n"
        "    Append a suffix to the image file name?:No\n"
        "    Text to append to the image name:\n"
        "    Saved file format:png\n"
        "    Output file location:Default Output Folder|\n"
        "    Image bit depth:8-bit integer\n"
        "    Overwrite existing files without warning?:Yes\n"
        "    When to save:Every cycle\n"
        "    Record the file and path information to the saved image?:Yes\n"
        "    Create subfolders in the output folder?:No\n"
        "    Base image folder:Elsewhere...|\n"
        "    How to save the series:T (Time)\n"
        "    Save with lossless compression?:Yes\n\n"
        "SaveImages:[module_num:3|svn_version:'Unknown'|variable_revision_number:16|show_window:False|notes:[]|batch_state:array([], dtype=uint8)|enabled:True|wants_pause:False]\n"
        "    Select the type of image to save:Image\n"
        "    Select the image to save:OrigDNA\n"
        "    Select method for constructing file names:Sequential numbers\n"
        "    Select image name for file prefix:None\n"
        "    Enter single file name:seq_tif_\n"
        "    Number of digits:4\n"
        "    Append a suffix to the image file name?:No\n"
        "    Text to append to the image name:\n"
        "    Saved file format:tiff\n"
        "    Output file location:Default Output Folder sub-folder|qa_sub\n"
        "    Image bit depth:16-bit integer\n"
        "    Overwrite existing files without warning?:Yes\n"
        "    When to save:Every cycle\n"
        "    Record the file and path information to the saved image?:Yes\n"
        "    Create subfolders in the output folder?:No\n"
        "    Base image folder:Elsewhere...|\n"
        "    How to save the series:T (Time)\n"
        "    Save with lossless compression?:Yes\n\n"
        "ExportToSpreadsheet:[module_num:4|svn_version:'Unknown'|variable_revision_number:13|show_window:False|notes:[]|batch_state:array([], dtype=uint8)|enabled:True|wants_pause:False]\n"
        "    Select the column delimiter:Comma (\",\")\n"
        "    Add image metadata columns to your object data file?:No\n"
        "    Add image file and folder names to your object data file?:No\n"
        "    Select the measurements to export:No\n"
        "    Calculate the per-image mean values for object measurements?:No\n"
        "    Calculate the per-image median values for object measurements?:No\n"
        "    Calculate the per-image standard deviation values for object measurements?:No\n"
        "    Output file location:Default Output Folder|\n"
        "    Create a GenePattern GCT file?:No\n"
        "    Select source of sample row name:Metadata\n"
        "    Select the image to use as the identifier:None\n"
        "    Select the metadata to use as the identifier:None\n"
        "    Export all measurement types?:Yes\n"
        "    Press button to select measurements:\n"
        "    Representation of Nan/Inf:NaN\n"
        "    Add a prefix to file names?:No\n"
        "    Filename prefix:\n"
        "    Overwrite existing files without warning?:Yes\n"
        "    Data to export:Do not use\n"
        "    Combine these object measurements with those of the previous object?:No\n"
        "    File name:DATA.csv\n"
        "    Use the object name for the file name?:Yes\n",
        encoding="utf-8",
    )

    expected = ["qa_sub/seq_tif_0001.tiff", "qa_sub/seq_tif_0002.tiff", "seq_png_0001.png", "seq_png_0002.png"]
    ref_pixels = {}

    for label, accel, w in (
        ("stock_1w", False, 1),
        ("stock_2w", False, 2),
        ("accel_1w", True, 1),
        ("accel_2w", True, 2),
    ):
        out_d = tmp_path / f"out_{label}"
        res = run_analysis(seq_pipe, ld_csv, out_d, workers=w, gpu="cpu", accelerated=accel, disable_outlines=True)
        assert res["exported_files"] == expected, (label, res["exported_files"])
        for rel in expected:
            fp = out_d / rel
            assert fp.is_file() and fp.stat().st_size > 0
            with PILImage.open(fp) as im:
                px = np.asarray(im)
                if label == "stock_1w":
                    ref_pixels[rel] = px
                else:
                    assert np.array_equal(px, ref_pixels[rel]), f"Pixel mismatch ({label}) on {rel}"

        # Confirm FOV 1 and FOV 2 actually have distinct pixel contents
        assert not np.array_equal(ref_pixels["seq_png_0001.png"], ref_pixels["seq_png_0002.png"])
        assert not np.array_equal(ref_pixels["qa_sub/seq_tif_0001.tiff"], ref_pixels["qa_sub/seq_tif_0002.tiff"])

        # Verify Image.csv merged cleanly with global ImageNumber 1..2 and zero deleted temp-dir references
        img_df = pd.read_csv(out_d / "Image.csv")
        assert list(img_df["ImageNumber"]) == [1, 2]
        assert list(img_df["Metadata_Site"]) == [1, 2]
        for col in img_df.columns:
            if col.startswith("PathName_") or col.startswith("URL_"):
                for val in img_df[col].dropna().astype(str):
                    assert "_tmp_w" not in val and "cp_cuda_analysis_run_" not in val and "/shard_" not in val, (
                        label,
                        col,
                        val,
                    )
        # PathName_OrigDNA was recorded by Module 3 (qa_sub), so it must point to existing out_d/qa_sub
        assert all(Path(p).resolve() == (out_d / "qa_sub").resolve() for p in img_df["PathName_OrigDNA"])

    # 3. Constant-filename SaveImages collision across 2 FOVs must fail closed (both 1w and 2w)
    coll_pipe = tmp_path / "const_collision.cppipe"
    coll_pipe.write_text(
        seq_pipe.read_text(encoding="utf-8")
        .replace("Select method for constructing file names:Sequential numbers", "Select method for constructing file names:Single name")
        .replace("Record the file and path information to the saved image?:Yes", "Record the file and path information to the saved image?:No"),
        encoding="utf-8",
    )
    for w in (1, 2):
        with pytest.raises(RuntimeError, match="Export filename collision"):
            run_analysis(coll_pipe, ld_csv, tmp_path / f"out_coll_{w}w", workers=w, gpu="cpu", accelerated=True)


def test_save_subfolder_tag_cleanup_and_single_run_group_measurements(tmp_path: Path) -> None:
    """Sub-folder cleanup keeps a leading `\\g<Tag>`; merged Group_Number/Index/Length reproduce a single
    CellProfiler 4.2.8 run (string-sorted group keys, zero-padded plates kept as text) across shards."""
    clean = runner_mod._clean_save_subdir
    assert clean("\\g<Plate>/maps") == "\\g<Plate>/maps"
    assert clean("/\\g<Plate>/maps/") == "\\g<Plate>/maps"
    assert clean("maps/\\g<Plate>") == "maps/\\g<Plate>"
    assert clean("\\maps\\") == "maps"

    assert runner_mod._cp_metadata_strings(["1", "10", "2"]) == ["1", "10", "2"]
    assert runner_mod._cp_metadata_strings(["000123", "000124"]) == ["000123", "000124"]
    assert runner_mod._cp_metadata_strings(["1", "1.5"]) == ["1.0", "1.5"]
    assert runner_mod._loaddata_grouping_tags(BUNDLED_ANALYSIS_5CH) == ["Plate", "Well", "Site"]

    ld = pd.DataFrame(
        {
            "Metadata_Plate": ["000123"] * 4,
            "Metadata_Well": ["A01", "A01", "A01", "A02"],
            "Metadata_Site": ["1", "2", "10", "1"],
            "FileName_OrigDNA": [f"f{i}.tif" for i in range(1, 5)],
        }
    )
    # Two shards that each numbered (and grouped) their own images from 1
    shard_rows = {"shard_000": [0, 1], "shard_001": [2, 3]}
    shard_dirs, maps = [], {}
    for name, idxs in shard_rows.items():
        sd = tmp_path / name
        sd.mkdir()
        part = ld.iloc[idxs].reset_index(drop=True).copy()
        part.insert(0, "ImageNumber", range(1, len(part) + 1))
        part["Group_Number"] = range(1, len(part) + 1)
        part["Group_Index"] = 1
        part["Group_Length"] = 1
        part.to_csv(sd / "Image.csv", index=False)
        shard_dirs.append(sd)
        maps[str(sd)] = {k: g + 1 for k, g in enumerate(idxs, start=1)}

    def _merged(tags, out_name):
        out = tmp_path / out_name
        runner_mod.merge_shard_csvs(shard_dirs, ld, out, n_workers=1, explicit_shard_maps=maps, group_tags=tags)
        df = pd.read_csv(out / "Image.csv").sort_values("ImageNumber")
        return df[["Group_Number", "Group_Index", "Group_Length"]].values.tolist()

    # Plate,Well,Site keys sort as strings: site '10' < '2', so A01/s10 is group 2 and A01/s2 group 3
    assert _merged(["Plate", "Well", "Site"], "by_site") == [[1, 1, 1], [3, 1, 1], [2, 1, 1], [4, 1, 1]]
    assert _merged(["Plate", "Well"], "by_well") == [[1, 1, 3], [1, 2, 3], [1, 3, 3], [2, 1, 1]]
    assert _merged([], "ungrouped") == [[1, 1, 4], [1, 2, 4], [1, 3, 4], [1, 4, 4]]


def test_illum_metadata_tag_subfolder_zero_padded_plate_stock_and_accel(tmp_path: Path) -> None:
    """`\\g<Plate>` in a SaveImages sub-folder (leading and embedded) renders the zero-padded plate in both
    stock and accelerated illumination, with bit-identical maps."""
    from PIL import Image as PILImage

    img_dir = tmp_path / "imgs"
    img_dir.mkdir()
    rng = np.random.default_rng(5)
    channels = ["DNA", "ER", "RNA", "AGP", "Mito"]
    row = {"Metadata_Plate": "000123", "Metadata_Well": "A01", "Metadata_Site": "1"}
    for idx, ch in enumerate(channels, start=1):
        arr = rng.integers(200 * idx, 3000 * idx, (80, 80)).astype(np.uint16)
        PILImage.fromarray(arr).save(img_dir / f"img_{ch}.tif")
        row[f"FileName_Orig{ch}"] = f"img_{ch}.tif"
        row[f"PathName_Orig{ch}"] = str(img_dir)
    ld_csv = tmp_path / "ld_illum.csv"
    pd.DataFrame([row]).to_csv(ld_csv, index=False)

    raw_txt = BUNDLED_ILLUM_5CH.read_text(encoding="utf-8")
    assert "Output file location:Default Output Folder|" in raw_txt
    tag_pipe = tmp_path / "illum_tag_subfolder.cppipe"
    tag_pipe.write_text(
        raw_txt.replace(
            "Output file location:Default Output Folder|",
            "Output file location:Default Output Folder sub-folder|\\g<Plate>/maps_\\g<Plate>",
        ),
        encoding="utf-8",
    )
    expected = sorted(f"000123/maps_000123/000123_Illum{ch}.npy" for ch in channels)

    def _run(acc: bool):
        out = tmp_path / ("out_acc" if acc else "out_stock")
        return out, run_illumination(tag_pipe, ld_csv, out, channels="auto", workers=1, accelerated=acc)

    with cf.ThreadPoolExecutor(2) as pool:
        (out_s, res_s), (out_a, res_a) = pool.map(_run, [False, True])
    assert res_s["outputs"] == expected
    assert res_a["outputs"] == expected
    for rel in expected:
        assert np.array_equal(np.load(out_s / rel), np.load(out_a / rel)), rel


def test_group_scoped_saveimages_preflight_and_stock_single_shard(tmp_path: Path) -> None:
    """Group-scoped SaveImages (`Last cycle` / `First cycle` / `Movie/Stack`) on multi-FOV groups must
    fail fast in accelerated preflight and collapse to 1 shard in stock mode; 1-FOV groups are allowed."""
    from PIL import Image as PILImage

    img_dir = tmp_path / "imgs"
    img_dir.mkdir()
    rng = np.random.default_rng(11)
    rows = []
    for s in ("1", "2"):
        fn = f"A01_s{s}_DNA.tif"
        PILImage.fromarray(rng.integers(200, 3000, (48, 48), dtype=np.uint16)).save(img_dir / fn)
        rows.append(
            {
                "Metadata_Plate": "000123",
                "Metadata_Well": "A01",
                "Metadata_Site": s,
                "FileName_OrigDNA": fn,
                "PathName_OrigDNA": str(img_dir),
            }
        )
    ld_csv = tmp_path / "ld.csv"
    pd.DataFrame(rows).to_csv(ld_csv, index=False)

    def _make_pipe(when: str, group_tags: str, name_pat: str, fname: str) -> Path:
        p = tmp_path / fname
        p.write_text(
            "CellProfiler Pipeline: http://www.cellprofiler.org\n"
            "Version:5\n"
            "DateRevision:428\n"
            "GitHash:\n"
            "ModuleCount:3\n"
            "HasImagePlaneDetails:False\n\n"
            "LoadData:[module_num:1|svn_version:'Unknown'|variable_revision_number:6|show_window:False|notes:[]|batch_state:array([], dtype=uint8)|enabled:True|wants_pause:False]\n"
            "    Input data file location:Elsewhere|/tmp\n"
            "    Name of the file:ld.csv\n"
            "    Load images based on this data?:Yes\n"
            "    Base image location:Default Input Folder|\n"
            "    Process just a range of rows?:No\n"
            "    Rows to process:1,100000\n"
            "    Group images by metadata?:Yes\n"
            f"    Select metadata tags for grouping:{group_tags}\n"
            "    Rescale intensities?:Yes\n\n"
            "SaveImages:[module_num:2|svn_version:'Unknown'|variable_revision_number:16|show_window:False|notes:[]|batch_state:array([], dtype=uint8)|enabled:True|wants_pause:False]\n"
            "    Select the type of image to save:Image\n"
            "    Select the image to save:OrigDNA\n"
            "    Select method for constructing file names:Single name\n"
            "    Select image name for file prefix:None\n"
            f"    Enter single file name:{name_pat}\n"
            "    Number of digits:4\n"
            "    Append a suffix to the image file name?:No\n"
            "    Text to append to the image name:\n"
            "    Saved file format:png\n"
            "    Output file location:Default Output Folder|\n"
            "    Image bit depth:8-bit integer\n"
            "    Overwrite existing files without warning?:Yes\n"
            f"    When to save:{when}\n"
            "    Record the file and path information to the saved image?:No\n"
            "    Create subfolders in the output folder?:No\n"
            "    Base image folder:Elsewhere|\n"
            "    How to save the series:T (Time)\n"
            "    Save with lossless compression?:No\n\n"
            "ExportToSpreadsheet:[module_num:3|svn_version:'Unknown'|variable_revision_number:13|show_window:False|notes:[]|batch_state:array([], dtype=uint8)|enabled:True|wants_pause:False]\n"
            "    Select the column delimiter:Comma (\",\")\n"
            "    Add image metadata columns to your object data file?:No\n"
            "    Add image file and folder names to your object data file?:No\n"
            "    Select the measurements to export:No\n"
            "    Calculate the per-image mean values for object measurements?:No\n"
            "    Calculate the per-image median values for object measurements?:No\n"
            "    Calculate the per-image standard deviation values for object measurements?:No\n"
            "    Output file location:Default Output Folder|\n"
            "    Create a GenePattern GCT file?:No\n"
            "    Select source of sample row name:Metadata\n"
            "    Select the image to use as the identifier:None\n"
            "    Select the metadata to use as the identifier:None\n"
            "    Export all measurement types?:Yes\n"
            "    Press button to select measurements:\n"
            "    Representation of Nan/Inf:NaN\n"
            "    Add a prefix to file names?:No\n"
            "    Filename prefix:\n"
            "    Overwrite existing files without warning?:Yes\n"
            "    Data to export:Do not use\n"
            "    Combine these object measurements with those of the previous object?:No\n"
            "    File name:DATA.csv\n"
            "    Use the object name for the file name?:Yes\n",
            encoding="utf-8",
        )
        return p

    # 1. Multi-FOV group (Plate -> group size 2) with Last cycle / First cycle must fail fast in accelerated preflight
    pipe_last = _make_pipe("Last cycle", "Plate", "\\g<Plate>_last", "last_plate.cppipe")
    pipe_first = _make_pipe("First cycle", "Plate", "\\g<Plate>_first", "first_plate.cppipe")
    with pytest.raises(ValueError, match="group-scoped SaveImages.*OrigDNA \\(When to save: Last cycle\\)"):
        run_analysis(pipe_last, ld_csv, tmp_path / "out_acc_last", workers=2, gpu="cpu", accelerated=True)
    with pytest.raises(ValueError, match="group-scoped SaveImages.*OrigDNA \\(When to save: First cycle\\)"):
        run_analysis(pipe_first, ld_csv, tmp_path / "out_acc_first", workers=2, gpu="cpu", accelerated=True)

    # 2. Stock mode with workers=2 auto-collapses to 1 shard and delivers exact single-run Last cycle output (site 2)
    out_s1 = tmp_path / "out_stock_1w"
    out_s2 = tmp_path / "out_stock_2w"
    res_s1 = run_analysis(pipe_last, ld_csv, out_s1, workers=1, gpu="cpu", accelerated=False)
    res_s2 = run_analysis(pipe_last, ld_csv, out_s2, workers=2, gpu="cpu", accelerated=False)
    assert res_s1["n_workers"] == 1
    assert res_s2["n_workers"] == 1
    assert res_s1["exported_files"] == ["000123_last.png"]
    assert res_s2["exported_files"] == ["000123_last.png"]
    assert (out_s1 / "000123_last.png").read_bytes() == (out_s2 / "000123_last.png").read_bytes()

    # 3. 1-FOV groups (Plate,Well,Site -> max group size 1) with unique filenames are NOT rejected in accelerated mode
    pipe_per_fov = _make_pipe("Last cycle", "Plate,Well,Site", "\\g<Plate>_s\\g<Site>", "last_per_fov.cppipe")
    res_acc = run_analysis(pipe_per_fov, ld_csv, tmp_path / "out_acc_per_fov", workers=2, gpu="cpu", accelerated=True)
    assert res_acc["exported_files"] == ["000123_s1.png", "000123_s2.png"]


def test_illum_per_well_grouping_npy_and_tiff_parity_and_fail_closed_guards(tmp_path: Path) -> None:
    """`Plate,Well` illumination grouping must produce exact per-well maps (10 maps for 2 wells x 5 ch)
    bit-identical to stock CP 4.2.8 for both `.npy` and 32-bit `.tiff`, and fail closed on unresolved
    metadata tags or colliding templates (never silently writing TIFF bytes under `.npy`)."""
    from PIL import Image as PILImage

    img_dir = tmp_path / "imgs"
    img_dir.mkdir()
    rng = np.random.default_rng(19)
    channels = ["DNA", "ER", "RNA", "AGP", "Mito"]
    rows = []
    for w_idx, well in enumerate(("A01", "P24"), start=1):
        row = {"Metadata_Plate": "000123", "Metadata_Well": well, "Metadata_Site": "01"}
        for c_idx, ch in enumerate(channels, start=1):
            # Distinct intensity levels per well so plate-wide vs per-well maps are visibly different
            base = 400 * c_idx * (1 if w_idx == 1 else 3)
            arr = rng.integers(base, base + 1200, (80, 80), dtype=np.uint16)
            fn = f"{well}_s01_{ch}.tif"
            PILImage.fromarray(arr).save(img_dir / fn)
            row[f"FileName_Orig{ch}"] = fn
            row[f"PathName_Orig{ch}"] = str(img_dir)
        rows.append(row)
    ld_csv = tmp_path / "ld_well_illum.csv"
    pd.DataFrame(rows).to_csv(ld_csv, index=False)

    raw_txt = BUNDLED_ILLUM_5CH.read_text(encoding="utf-8")
    assert "Select metadata tags for grouping:Plate\n" in raw_txt
    well_npy_txt = raw_txt.replace(
        "Select metadata tags for grouping:Plate\n",
        "Select metadata tags for grouping:Plate,Well\n",
    ).replace(
        "Enter single file name:\\g<Plate>_Illum",
        "Enter single file name:\\g<Plate>_\\g<Well>_Illum",
    )
    pipe_npy = tmp_path / "illum_per_well_npy.cppipe"
    pipe_npy.write_text(well_npy_txt, encoding="utf-8")

    well_tiff_txt = well_npy_txt.replace(
        "Saved file format:npy\n",
        "Saved file format:tiff\n",
    ).replace(
        "Image bit depth:8-bit integer\n",
        "Image bit depth:32-bit floating point\n",
    )
    pipe_tiff = tmp_path / "illum_per_well_tiff.cppipe"
    pipe_tiff.write_text(well_tiff_txt, encoding="utf-8")

    expected_npy = sorted(f"000123_{w}_Illum{ch}.npy" for w in ("A01", "P24") for ch in channels)
    expected_tiff = sorted(f"000123_{w}_Illum{ch}.tiff" for w in ("A01", "P24") for ch in channels)

    def _run_illum(args):
        pipe_p, out_p, acc = args
        return out_p, run_illumination(pipe_p, ld_csv, out_p, channels="auto", workers=2, accelerated=acc)

    with cf.ThreadPoolExecutor(4) as pool:
        results = list(
            pool.map(
                _run_illum,
                [
                    (pipe_npy, tmp_path / "npy_stock", False),
                    (pipe_npy, tmp_path / "npy_accel", True),
                    (pipe_tiff, tmp_path / "tiff_stock", False),
                    (pipe_tiff, tmp_path / "tiff_accel", True),
                ],
            )
        )
    (out_ns, res_ns), (out_na, res_na), (out_ts, res_ts), (out_ta, res_ta) = results

    assert res_ns["outputs"] == expected_npy
    assert res_na["outputs"] == expected_npy
    assert res_na["group_tags"] == ["Plate", "Well"]
    assert res_na["n_groups"] == 2
    assert res_ns["workers"] == 1
    for fn in expected_npy:
        a_s = np.load(out_ns / fn)
        a_a = np.load(out_na / fn)
        assert np.array_equal(a_s, a_a), fn
    # Confirm A01 and P24 maps are genuinely distinct (not collapsed to plate-wide)
    assert not np.array_equal(
        np.load(out_na / "000123_A01_IllumDNA.npy"),
        np.load(out_na / "000123_P24_IllumDNA.npy"),
    )

    assert res_ts["outputs"] == expected_tiff
    assert res_ta["outputs"] == expected_tiff
    assert not list(out_ta.glob("*.npy"))
    for fn in expected_tiff:
        with PILImage.open(out_ts / fn) as im_s, PILImage.open(out_ta / fn) as im_a:
            arr_s, arr_a = np.asarray(im_s), np.asarray(im_a)
            assert arr_a.dtype == np.float32
            assert np.array_equal(arr_s, arr_a), fn

    # Fail closed on unresolved metadata tag (never silently fall back to .npy)
    pipe_bad_tag = tmp_path / "illum_bad_tag.cppipe"
    pipe_bad_tag.write_text(
        well_tiff_txt.replace("\\g<Well>", "\\g<MissingTag>"),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="Unresolved metadata tag"):
        run_illumination(pipe_bad_tag, ld_csv, tmp_path / "bad_tag_out", channels="auto", workers=1, accelerated=True)

    # Fail closed on Plate,Well grouping with a colliding Plate-only template
    pipe_collide = tmp_path / "illum_well_collide.cppipe"
    pipe_collide.write_text(
        raw_txt.replace(
            "Select metadata tags for grouping:Plate\n",
            "Select metadata tags for grouping:Plate,Well\n",
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="Illumination SaveImages collision"):
        run_illumination(pipe_collide, ld_csv, tmp_path / "collide_out", channels="auto", workers=1, accelerated=True)


def test_nomerge_path_rewrites_and_zero_padded_site_parquet_preservation(tmp_path: Path) -> None:
    """Zero-padded `Metadata_Site` ('01', '03') must stay UTF-8 text in merged CSV & Parquet; `--no-merge`
    must rewrite recorded `PathName_*`/`URL_*` inside `shards/shard_*/Image.csv` off deleted staging dirs."""
    import pyarrow as pa
    import pyarrow.parquet as pq
    from PIL import Image as PILImage

    img_dir = tmp_path / "imgs"
    img_dir.mkdir()
    rng = np.random.default_rng(23)
    rows = []
    for site in ("01", "03"):
        fn = f"A01_s{site}_DNA.tif"
        PILImage.fromarray(rng.integers(200, 3000, (48, 48), dtype=np.uint16)).save(img_dir / fn)
        rows.append(
            {
                "Metadata_Plate": "000123",
                "Metadata_Well": "A01",
                "Metadata_Site": site,
                "FileName_OrigDNA": fn,
                "PathName_OrigDNA": str(img_dir),
            }
        )
    ld_csv = tmp_path / "ld_zero_site.csv"
    pd.DataFrame(rows).to_csv(ld_csv, index=False)

    pipe = tmp_path / "save_and_record.cppipe"
    pipe.write_text(
        "CellProfiler Pipeline: http://www.cellprofiler.org\n"
        "Version:5\n"
        "DateRevision:428\n"
        "GitHash:\n"
        "ModuleCount:3\n"
        "HasImagePlaneDetails:False\n\n"
        "LoadData:[module_num:1|svn_version:'Unknown'|variable_revision_number:6|show_window:False|notes:[]|batch_state:array([], dtype=uint8)|enabled:True|wants_pause:False]\n"
        "    Input data file location:Elsewhere|/tmp\n"
        "    Name of the file:ld_zero_site.csv\n"
        "    Load images based on this data?:Yes\n"
        "    Base image location:Default Input Folder|\n"
        "    Process just a range of rows?:No\n"
        "    Rows to process:1,100000\n"
        "    Group images by metadata?:Yes\n"
        "    Select metadata tags for grouping:Plate,Well,Site\n"
        "    Rescale intensities?:Yes\n\n"
        "SaveImages:[module_num:2|svn_version:'Unknown'|variable_revision_number:16|show_window:False|notes:[]|batch_state:array([], dtype=uint8)|enabled:True|wants_pause:False]\n"
        "    Select the type of image to save:Image\n"
        "    Select the image to save:OrigDNA\n"
        "    Select method for constructing file names:Single name\n"
        "    Select image name for file prefix:None\n"
        "    Enter single file name:\\g<Plate>_s\\g<Site>_out\n"
        "    Number of digits:4\n"
        "    Append a suffix to the image file name?:No\n"
        "    Text to append to the image name:\n"
        "    Saved file format:png\n"
        "    Output file location:Default Output Folder|\n"
        "    Image bit depth:8-bit integer\n"
        "    Overwrite existing files without warning?:Yes\n"
        "    When to save:Every cycle\n"
        "    Record the file and path information to the saved image?:Yes\n"
        "    Create subfolders in the output folder?:No\n"
        "    Base image folder:Elsewhere|\n"
        "    How to save the series:T (Time)\n"
        "    Save with lossless compression?:No\n\n"
        "ExportToSpreadsheet:[module_num:3|svn_version:'Unknown'|variable_revision_number:13|show_window:False|notes:[]|batch_state:array([], dtype=uint8)|enabled:True|wants_pause:False]\n"
        "    Select the column delimiter:Comma (\",\")\n"
        "    Add image metadata columns to your object data file?:No\n"
        "    Add image file and folder names to your object data file?:No\n"
        "    Select the measurements to export:No\n"
        "    Calculate the per-image mean values for object measurements?:No\n"
        "    Calculate the per-image median values for object measurements?:No\n"
        "    Calculate the per-image standard deviation values for object measurements?:No\n"
        "    Output file location:Default Output Folder|\n"
        "    Create a GenePattern GCT file?:No\n"
        "    Select source of sample row name:Metadata\n"
        "    Select the image to use as the identifier:None\n"
        "    Select the metadata to use as the identifier:None\n"
        "    Export all measurement types?:Yes\n"
        "    Press button to select measurements:\n"
        "    Representation of Nan/Inf:NaN\n"
        "    Add a prefix to file names?:No\n"
        "    Filename prefix:\n"
        "    Overwrite existing files without warning?:Yes\n"
        "    Data to export:Do not use\n"
        "    Combine these object measurements with those of the previous object?:No\n"
        "    File name:DATA.csv\n"
        "    Use the object name for the file name?:Yes\n",
        encoding="utf-8",
    )

    # 1. Merged CSV & Parquet must keep zero-padded Metadata_Site as text ('01', '03')
    out_m = tmp_path / "merged"
    run_analysis(pipe, ld_csv, out_m, workers=2, gpu="cpu", accelerated=True, merge_csv=True, write_parquet=True)
    csv_raw = pd.read_csv(out_m / "Image.csv", dtype=str)
    assert csv_raw["Metadata_Site"].tolist() == ["01", "03"]
    assert csv_raw["Metadata_Plate"].tolist() == ["000123", "000123"]
    pq_tbl = pq.read_table(out_m / "Image.parquet")
    site_t = pq_tbl.schema.field("Metadata_Site").type
    assert pa.types.is_string(site_t) or pa.types.is_large_string(site_t) or (
        hasattr(pa.types, "is_string_view") and pa.types.is_string_view(site_t)
    ), f"Expected Arrow text type for Metadata_Site, got {site_t}"
    assert pq_tbl.column("Metadata_Site").to_pylist() == ["01", "03"]
    assert pq_tbl.column("Metadata_Plate").to_pylist() == ["000123", "000123"]

    # 2. --no-merge in both stock and accelerated must rewrite PathName_*/URL_* off deleted staging dirs
    for tag, acc in (("nomerge_stock", False), ("nomerge_accel", True)):
        out_nm = tmp_path / tag
        res_nm = run_analysis(pipe, ld_csv, out_nm, workers=2, gpu="cpu", accelerated=acc, merge_csv=False)
        shard_csvs = sorted((out_nm / "shards").glob("shard_*/Image.csv"))
        assert len(shard_csvs) == 2
        assert len(res_nm["exported_files"]) == 2
        for sc in shard_csvs:
            sdf = pd.read_csv(sc, dtype=str)
            assert set(sdf["Metadata_Site"].tolist()) <= {"01", "03"}
            path_cols = [c for c in sdf.columns if c.startswith("PathName_")]
            url_cols = [c for c in sdf.columns if c.startswith("URL_")]
            assert path_cols and url_cols
            for pc in path_cols:
                for pval, fname in zip(sdf[pc].tolist(), sdf[pc.replace("PathName_", "FileName_")].tolist()):
                    assert "cp_cuda_analysis_run_" not in pval and "_tmp_w" not in pval
                    assert str(sc.parent.resolve()) == str(Path(pval).resolve())
                    assert (Path(pval) / fname).is_file()
            for uc in url_cols:
                for uval in sdf[uc].tolist():
                    assert "cp_cuda_analysis_run_" not in uval and "_tmp_w" not in uval
                    assert sc.parent.name in uval


def test_accelerated_illum_allowlist_validator_rejects_unsupported_settings(tmp_path: Path) -> None:
    """Centralized accelerated illumination validator must fail fast at preflight on explicit pixel
    Resize, per-image (`Each`) or `All: First cycle` / `Background` illumination, non-Bilinear
    interpolation, `Rescale intensities?: No`, and extra enabled modules — while `--stock` allows them."""
    from PIL import Image as PILImage

    img_dir = tmp_path / "imgs"
    img_dir.mkdir()
    rng = np.random.default_rng(29)
    channels = ["DNA", "ER", "RNA", "AGP", "Mito"]
    row = {"Metadata_Plate": "000123", "Metadata_Well": "A01", "Metadata_Site": "1"}
    for idx, ch in enumerate(channels, start=1):
        arr = rng.integers(300 * idx, 2500 * idx, (64, 64), dtype=np.uint16)
        fn = f"A01_s1_{ch}.tif"
        PILImage.fromarray(arr).save(img_dir / fn)
        row[f"FileName_Orig{ch}"] = fn
        row[f"PathName_Orig{ch}"] = str(img_dir)
    ld_csv = tmp_path / "ld.csv"
    pd.DataFrame([row]).to_csv(ld_csv, index=False)

    base = BUNDLED_ILLUM_5CH.read_text(encoding="utf-8")

    # 1. Explicit 100x100 Resize (`Resize by specifying desired final dimensions`)
    p_explicit = tmp_path / "explicit_resize.cppipe"
    p_explicit.write_text(
        base.replace(
            "Resizing method:Resize by a fraction or multiple of the original size",
            "Resizing method:Resize by specifying desired final dimensions",
            1,
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="Unsupported Resize method.*--stock"):
        run_illumination(p_explicit, ld_csv, tmp_path / "out_explicit", accelerated=True)

    # 2. Per-image illumination (`Each`) and `All: First cycle` and `Background`
    p_each = tmp_path / "each_illum.cppipe"
    p_each.write_text(
        base.replace(
            "Calculate function for each image individually, or based on all images?:All: Across cycles",
            "Calculate function for each image individually, or based on all images?:Each",
            1,
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="Unsupported CorrectIlluminationCalculate averaging.*Each"):
        run_illumination(p_each, ld_csv, tmp_path / "out_each", accelerated=True)

    p_bg = tmp_path / "bg_illum.cppipe"
    p_bg.write_text(
        base.replace(
            "Select how the illumination function is calculated:Regular",
            "Select how the illumination function is calculated:Background",
            1,
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="Unsupported CorrectIlluminationCalculate method.*Background"):
        run_illumination(p_bg, ld_csv, tmp_path / "out_bg", accelerated=True)

    # 3. Non-Bilinear Resize interpolation
    p_nn = tmp_path / "nn_resize.cppipe"
    p_nn.write_text(base.replace("Interpolation method:Bilinear", "Interpolation method:Nearest Neighbor", 1), encoding="utf-8")
    with pytest.raises(ValueError, match="Unsupported Resize interpolation.*Nearest Neighbor"):
        run_illumination(p_nn, ld_csv, tmp_path / "out_nn", accelerated=True)

    # 4. LoadData Rescale intensities?: No
    p_norescale = tmp_path / "no_rescale.cppipe"
    p_norescale.write_text(base.replace("Rescale intensities?:Yes", "Rescale intensities?:No", 1), encoding="utf-8")
    with pytest.raises(ValueError, match="Rescale intensities\\?: No"):
        run_illumination(p_norescale, ld_csv, tmp_path / "out_norescale", accelerated=True)

    # 5. Extra enabled module inserted into illumination pipeline
    p_extra = tmp_path / "extra_mod.cppipe"
    p_extra.write_text(
        base
        + "\nGaussianFilter:[module_num:23|svn_version:'Unknown'|variable_revision_number:1|show_window:False|notes:[]|batch_state:array([], dtype=uint8)|enabled:True|wants_pause:False]\n"
        "    Select the input image:OrigDNA\n"
        "    Name the output image:GaussDNA\n"
        "    Sigma:1.0\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="Unsupported module 'GaussianFilter'"):
        run_illumination(p_extra, ld_csv, tmp_path / "out_extra", accelerated=True)

    # 6. Stock mode still runs explicit 100x100 Resize cleanly and produces 100x100 -> upsampled output
    res_stock = run_illumination(p_explicit, ld_csv, tmp_path / "out_explicit_stock", workers=1, accelerated=False)
    assert len(res_stock["outputs"]) == 5


def test_run_plate_freezes_input_manifest_when_new_fov_arrives_mid_run(tmp_path: Path, monkeypatch) -> None:
    """Simulating an ongoing microscope acquisition: a 3rd FOV written into `input_dir` while
    illumination is running must NOT enter analysis or misbind per-well illumination maps."""
    from PIL import Image as PILImage

    raw_dir = tmp_path / "raw_plate"
    raw_dir.mkdir()
    rng = np.random.default_rng(31)

    def _write_well_site(row_i: int, col_i: int, field_i: int, base_shift: int) -> None:
        for ch_i in range(1, 6):
            arr = rng.integers(300 * ch_i + base_shift, 2000 * ch_i + base_shift, (80, 80), dtype=np.uint16)
            PILImage.fromarray(arr).save(raw_dir / f"r{row_i:02d}c{col_i:02d}f{field_i:02d}p01-ch{ch_i}sk1fk1fl1.tiff")

    # Start with 2 fields: A01 f01 and P24 f01
    _write_well_site(1, 1, 1, 0)
    _write_well_site(16, 24, 1, 1500)

    # Per-well illumination pipeline (`Plate,Well` -> 10 maps for 2 wells)
    illum_pipe = tmp_path / "illum_per_well.cppipe"
    illum_pipe.write_text(
        BUNDLED_ILLUM_5CH.read_text(encoding="utf-8")
        .replace("Select metadata tags for grouping:Plate\n", "Select metadata tags for grouping:Plate,Well\n")
        .replace("Enter single file name:\\g<Plate>_Illum", "Enter single file name:\\g<Plate>_\\g<Well>_Illum"),
        encoding="utf-8",
    )

    # Minimal analysis pipeline verifying every FOV receives its own well's illumination map
    analysis_pipe = tmp_path / "analysis_check.cppipe"
    analysis_pipe.write_text(
        "CellProfiler Pipeline: http://www.cellprofiler.org\n"
        "Version:5\n"
        "DateRevision:428\n"
        "GitHash:\n"
        "ModuleCount:3\n"
        "HasImagePlaneDetails:False\n\n"
        "LoadData:[module_num:1|svn_version:'Unknown'|variable_revision_number:6|show_window:False|notes:[]|batch_state:array([], dtype=uint8)|enabled:True|wants_pause:False]\n"
        "    Input data file location:Elsewhere|/tmp\n"
        "    Name of the file:load_data_with_illum.csv\n"
        "    Load images based on this data?:Yes\n"
        "    Base image location:Default Input Folder|\n"
        "    Process just a range of rows?:No\n"
        "    Rows to process:1,100000\n"
        "    Group images by metadata?:Yes\n"
        "    Select metadata tags for grouping:Plate,Well,Site\n"
        "    Rescale intensities?:Yes\n\n"
        "CorrectIlluminationApply:[module_num:2|svn_version:'Unknown'|variable_revision_number:5|show_window:False|notes:[]|batch_state:array([], dtype=uint8)|enabled:True|wants_pause:False]\n"
        "    Select the input image:OrigDNA\n"
        "    Name the output image:DNA\n"
        "    Select the illumination function:IllumDNA\n"
        "    Select how the illumination function is applied:Divide\n"
        "    Set output image values less than 0 equal to 0?:Yes\n"
        "    Set output image values greater than 1 equal to 1?:Yes\n\n"
        "ExportToSpreadsheet:[module_num:3|svn_version:'Unknown'|variable_revision_number:13|show_window:False|notes:[]|batch_state:array([], dtype=uint8)|enabled:True|wants_pause:False]\n"
        "    Select the column delimiter:Comma (\",\")\n"
        "    Add image metadata columns to your object data file?:No\n"
        "    Add image file and folder names to your object data file?:No\n"
        "    Select the measurements to export:No\n"
        "    Calculate the per-image mean values for object measurements?:No\n"
        "    Calculate the per-image median values for object measurements?:No\n"
        "    Calculate the per-image standard deviation values for object measurements?:No\n"
        "    Output file location:Default Output Folder|\n"
        "    Create a GenePattern GCT file?:No\n"
        "    Select source of sample row name:Metadata\n"
        "    Select the image to use as the identifier:None\n"
        "    Select the metadata to use as the identifier:None\n"
        "    Export all measurement types?:Yes\n"
        "    Press button to select measurements:\n"
        "    Representation of Nan/Inf:NaN\n"
        "    Add a prefix to file names?:No\n"
        "    Filename prefix:\n"
        "    Overwrite existing files without warning?:Yes\n"
        "    Data to export:Do not use\n"
        "    Combine these object measurements with those of the previous object?:No\n"
        "    File name:DATA.csv\n"
        "    Use the object name for the file name?:Yes\n",
        encoding="utf-8",
    )

    # Inject a 3rd field (A01 f02) into raw_dir right as illumination finishes
    real_run_illum = runner_mod.run_illumination

    def _run_illum_then_drop_new_fov(*args, **kwargs):
        res = real_run_illum(*args, **kwargs)
        _write_well_site(1, 1, 2, 50)
        return res

    monkeypatch.setattr(runner_mod, "run_illumination", _run_illum_then_drop_new_fov)

    out_dir = tmp_path / "plate_out"
    res = runner_mod.run_plate(
        input_dir=raw_dir,
        output_dir=out_dir,
        illum_cppipe=illum_pipe,
        analysis_cppipe=analysis_pipe,
        plate_id="000123",
        workers=2,
        gpu="cpu",
        accelerated=True,
        write_parquet=False,
    )
    assert res["n_fovs"] == 2
    assert res["illumination"]["n_fovs"] == 2
    assert res["analysis"]["n_fovs"] == 2
    assert len(res["illumination"]["outputs"]) == 10

    ld_with_illum = pd.read_csv(out_dir / "load_data" / "load_data_with_illum.csv", dtype=str)
    assert len(ld_with_illum) == 2
    by_well = dict(zip(ld_with_illum["Metadata_Well"], ld_with_illum["FileName_IllumDNA"]))
    assert by_well == {"A01": "000123_A01_IllumDNA.npy", "P24": "000123_P24_IllumDNA.npy"}

    img_df = pd.read_csv(out_dir / "Image.csv", dtype=str)
    assert len(img_df) == 2
    assert sorted(img_df["Metadata_Well"].tolist()) == ["A01", "P24"]


def test_input_replacement_deletion_and_fast_worker_abort(tmp_path: Path, monkeypatch) -> None:
    """Replacing or deleting input TIFFs mid-run must abort `run_plate` on content-hash verification,
    and a deleted TIFF in direct `run_analysis` must abort worker pool promptly without hanging."""
    import time
    from PIL import Image as PILImage

    raw_dir = tmp_path / "raw_plate"
    raw_dir.mkdir()
    rng = np.random.default_rng(41)

    def _write_well(row_i: int, col_i: int, shift: int) -> List[Path]:
        written = []
        for ch_i in range(1, 6):
            p = raw_dir / f"r{row_i:02d}c{col_i:02d}f01p01-ch{ch_i}sk1fk1fl1.tiff"
            PILImage.fromarray(rng.integers(300 * ch_i + shift, 2000 * ch_i + shift, (64, 64), dtype=np.uint16)).save(p)
            written.append(p)
        return written

    a01_files = _write_well(1, 1, 0)
    _write_well(16, 24, 500)

    analysis_pipe = tmp_path / "min_analysis.cppipe"
    analysis_pipe.write_text(
        "CellProfiler Pipeline: http://www.cellprofiler.org\n"
        "Version:5\n"
        "DateRevision:428\n"
        "GitHash:\n"
        "ModuleCount:2\n"
        "HasImagePlaneDetails:False\n\n"
        "LoadData:[module_num:1|svn_version:'Unknown'|variable_revision_number:6|show_window:False|notes:[]|batch_state:array([], dtype=uint8)|enabled:True|wants_pause:False]\n"
        "    Input data file location:Elsewhere|/tmp\n"
        "    Name of the file:load_data_with_illum.csv\n"
        "    Load images based on this data?:Yes\n"
        "    Base image location:Default Input Folder|\n"
        "    Process just a range of rows?:No\n"
        "    Rows to process:1,100000\n"
        "    Group images by metadata?:Yes\n"
        "    Select metadata tags for grouping:Plate,Well,Site\n"
        "    Rescale intensities?:Yes\n\n"
        "ExportToSpreadsheet:[module_num:2|svn_version:'Unknown'|variable_revision_number:13|show_window:False|notes:[]|batch_state:array([], dtype=uint8)|enabled:True|wants_pause:False]\n"
        "    Select the column delimiter:Comma (\",\")\n"
        "    Add image metadata columns to your object data file?:No\n"
        "    Add image file and folder names to your object data file?:No\n"
        "    Select the measurements to export:No\n"
        "    Calculate the per-image mean values for object measurements?:No\n"
        "    Calculate the per-image median values for object measurements?:No\n"
        "    Calculate the per-image standard deviation values for object measurements?:No\n"
        "    Output file location:Default Output Folder|\n"
        "    Create a GenePattern GCT file?:No\n"
        "    Select source of sample row name:Metadata\n"
        "    Select the image to use as the identifier:None\n"
        "    Select the metadata to use as the identifier:None\n"
        "    Export all measurement types?:Yes\n"
        "    Press button to select measurements:\n"
        "    Representation of Nan/Inf:NaN\n"
        "    Add a prefix to file names?:No\n"
        "    Filename prefix:\n"
        "    Overwrite existing files without warning?:Yes\n"
        "    Data to export:Do not use\n"
        "    Combine these object measurements with those of the previous object?:No\n"
        "    File name:DATA.csv\n"
        "    Use the object name for the file name?:Yes\n",
        encoding="utf-8",
    )

    real_run_illum = runner_mod.run_illumination

    # 1. Replace A01 TIFFs in-place between illumination and analysis -> must abort on content hash mismatch
    def _replace_after_illum(*args, **kwargs):
        res = real_run_illum(*args, **kwargs)
        _write_well(1, 1, 2500)
        return res

    monkeypatch.setattr(runner_mod, "run_illumination", _replace_after_illum)
    with pytest.raises(RuntimeError, match="Input manifest content changed.*modified file"):
        runner_mod.run_plate(
            input_dir=raw_dir,
            output_dir=tmp_path / "out_replace",
            illum_cppipe="jump-5ch",
            analysis_cppipe=analysis_pipe,
            plate_id="000123",
            workers=2,
            gpu="cpu",
            accelerated=True,
            write_parquet=False,
        )

    # 2. Delete one A01 TIFF between illumination and analysis -> must abort immediately
    def _delete_after_illum(*args, **kwargs):
        res = real_run_illum(*args, **kwargs)
        a01_files[0].unlink()
        return res

    monkeypatch.setattr(runner_mod, "run_illumination", _delete_after_illum)
    with pytest.raises(RuntimeError, match="Input manifest content changed.*deleted file"):
        runner_mod.run_plate(
            input_dir=raw_dir,
            output_dir=tmp_path / "out_delete",
            illum_cppipe="jump-5ch",
            analysis_cppipe=analysis_pipe,
            plate_id="000123",
            workers=2,
            gpu="cpu",
            accelerated=True,
            write_parquet=False,
        )

    # 3. Direct run_analysis with a missing TIFF referenced in LoadData must abort promptly (no hang!)
    ld_missing = tmp_path / "ld_missing.csv"
    pd.DataFrame(
        [
            {
                "Metadata_Plate": "000123",
                "Metadata_Well": "A01",
                "Metadata_Site": "1",
                "FileName_OrigDNA": a01_files[0].name,  # deleted above!
                "PathName_OrigDNA": str(raw_dir),
            },
            {
                "Metadata_Plate": "000123",
                "Metadata_Well": "P24",
                "Metadata_Site": "1",
                "FileName_OrigDNA": "r16c24f01p01-ch1sk1fk1fl1.tiff",
                "PathName_OrigDNA": str(raw_dir),
            },
        ]
    ).to_csv(ld_missing, index=False)
    t0 = time.perf_counter()
    with pytest.raises(RuntimeError, match="FileNotFoundError|Input image file missing"):
        run_analysis(analysis_pipe, ld_missing, tmp_path / "out_direct_missing", workers=2, gpu="cpu", accelerated=True)
    assert (time.perf_counter() - t0) < 30.0


def test_illum_duplicate_saveimages_integer_tiff_preflight_and_createbatchfiles_parity(tmp_path: Path) -> None:
    """Standalone `run_illumination` must reject duplicate SaveImages per channel and 16-bit integer
    TIFF at preflight, while enabled `CreateBatchFiles` must succeed identically in stock and accelerated."""
    from PIL import Image as PILImage

    img_dir = tmp_path / "imgs"
    img_dir.mkdir()
    rng = np.random.default_rng(43)
    channels = ["DNA", "ER", "RNA", "AGP", "Mito"]
    row = {"Metadata_Plate": "000123", "Metadata_Well": "A01", "Metadata_Site": "1"}
    for idx, ch in enumerate(channels, start=1):
        fn = f"A01_s1_{ch}.tif"
        PILImage.fromarray(rng.integers(300 * idx, 2500 * idx, (64, 64), dtype=np.uint16)).save(img_dir / fn)
        row[f"FileName_Orig{ch}"] = fn
        row[f"PathName_Orig{ch}"] = str(img_dir)
    ld_csv = tmp_path / "ld.csv"
    pd.DataFrame([row]).to_csv(ld_csv, index=False)

    base = BUNDLED_ILLUM_5CH.read_text(encoding="utf-8")

    # 1. Duplicate SaveImages for the same channel (UpsampledIllumDNA) must fail fast at preflight
    dup_save = (
        "\nSaveImages:[module_num:23|svn_version:'Unknown'|variable_revision_number:15|show_window:False|notes:[]|batch_state:array([], dtype=uint8)|enabled:True|wants_pause:False]\n"
        "    Select the type of image to save:Image\n"
        "    Select the image to save:UpsampledIllumDNA\n"
        "    Select method for constructing file names:Single name\n"
        "    Select image name for file prefix:None\n"
        "    Enter single file name:\\g<Plate>_IllumDNA_copy\n"
        "    Number of digits:4\n"
        "    Append a suffix to the image file name?:No\n"
        "    Text to append to the image name:\n"
        "    Saved file format:npy\n"
        "    Output file location:Default Output Folder|\n"
        "    Image bit depth:8-bit integer\n"
        "    Overwrite existing files without warning?:Yes\n"
        "    When to save:Last cycle\n"
        "    Record the file and path information to the saved image?:No\n"
        "    Create subfolders in the output folder?:No\n"
        "    Base image folder:Elsewhere|\n"
        "    How to save the series:T (Time)\n"
        "    Save with lossless compression?:No\n"
    )
    p_dup = tmp_path / "dup_save.cppipe"
    p_dup.write_text(base + dup_save, encoding="utf-8")
    with pytest.raises(ValueError, match="Multiple SaveImages modules.*UpsampledIllumDNA"):
        run_illumination(p_dup, ld_csv, tmp_path / "out_dup", accelerated=True)

    # 2. Standalone 16-bit integer TIFF must fail fast at preflight (zero container launch)
    p_int16 = tmp_path / "illum_int16.cppipe"
    p_int16.write_text(
        base.replace("Saved file format:npy", "Saved file format:tiff").replace(
            "Image bit depth:8-bit integer", "Image bit depth:16-bit integer"
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="Unsupported TIFF bit depth"):
        run_illumination(p_int16, ld_csv, tmp_path / "out_int16", accelerated=True)

    # 3. Enabled CreateBatchFiles module (Broad UMUC9/adipocytes/iPSC/SNU761 pattern) works identically
    #    in BOTH stock and accelerated modes and matches the non-CreateBatchFiles pipeline bit-for-bit.
    cbf_mod = (
        "\nCreateBatchFiles:[module_num:23|svn_version:'Unknown'|variable_revision_number:8|show_window:False|notes:[]|batch_state:array([], dtype=uint8)|enabled:True|wants_pause:False]\n"
        "    Store batch files in default output folder?:Yes\n"
        "    Output folder path:/tmp\n"
        "    Are the cluster computers running Windows?:No\n"
        "    Hidden- in batch mode:No\n"
        "    Hidden- in distributed mode:No\n"
        "    Hidden- default input folder at time of save:/tmp\n"
        "    Hidden- revision number:0\n"
        "    Hidden- from old matlab:No\n"
    )
    p_cbf = tmp_path / "illum_with_cbf.cppipe"
    p_cbf.write_text(base + cbf_mod, encoding="utf-8")

    def _run_i(args):
        pp, out, acc = args
        return out, run_illumination(pp, ld_csv, out, workers=2, accelerated=acc)

    with cf.ThreadPoolExecutor(3) as pool:
        (out_ref, res_ref), (out_cs, res_cs), (out_ca, res_ca) = pool.map(
            _run_i,
            [
                (BUNDLED_ILLUM_5CH, tmp_path / "ref_no_cbf", True),
                (p_cbf, tmp_path / "cbf_stock", False),
                (p_cbf, tmp_path / "cbf_accel", True),
            ],
        )
    assert res_cs["outputs"] == res_ref["outputs"]
    assert res_ca["outputs"] == res_ref["outputs"]
    for fn in res_ref["outputs"]:
        ref_arr = np.load(out_ref / fn)
        assert np.array_equal(np.load(out_cs / fn), ref_arr), fn
        assert np.array_equal(np.load(out_ca / fn), ref_arr), fn


def test_run_plate_atomic_publish_preserves_prior_results_on_during_analysis_mutation(
    tmp_path: Path, monkeypatch
) -> None:
    """Mutating input TIFFs during analysis must raise and leave prior `output_dir` results
    byte-for-byte intact (and publish zero files into a fresh `output_dir`), while a successful
    run publishes final paths pointing to `output_dir` with zero leftover staging folders."""
    import hashlib
    from PIL import Image as PILImage

    raw_dir = tmp_path / "raw_plate"
    raw_dir.mkdir()
    rng = np.random.default_rng(53)

    def _write_well(row_i: int, col_i: int, shift: int) -> None:
        for ch_i in range(1, 6):
            p = raw_dir / f"r{row_i:02d}c{col_i:02d}f01p01-ch{ch_i}sk1fk1fl1.tiff"
            PILImage.fromarray(rng.integers(300 * ch_i + shift, 2000 * ch_i + shift, (80, 80), dtype=np.uint16)).save(p)

    _write_well(1, 1, 0)
    _write_well(16, 24, 500)

    analysis_pipe = tmp_path / "min_analysis_illum.cppipe"
    analysis_pipe.write_text(
        "CellProfiler Pipeline: http://www.cellprofiler.org\n"
        "Version:5\n"
        "DateRevision:428\n"
        "GitHash:\n"
        "ModuleCount:3\n"
        "HasImagePlaneDetails:False\n\n"
        "LoadData:[module_num:1|svn_version:'Unknown'|variable_revision_number:6|show_window:False|notes:[]|batch_state:array([], dtype=uint8)|enabled:True|wants_pause:False]\n"
        "    Input data file location:Elsewhere|/tmp\n"
        "    Name of the file:load_data_with_illum.csv\n"
        "    Load images based on this data?:Yes\n"
        "    Base image location:Default Input Folder|\n"
        "    Process just a range of rows?:No\n"
        "    Rows to process:1,100000\n"
        "    Group images by metadata?:Yes\n"
        "    Select metadata tags for grouping:Plate,Well,Site\n"
        "    Rescale intensities?:Yes\n\n"
        "CorrectIlluminationApply:[module_num:2|svn_version:'Unknown'|variable_revision_number:5|show_window:False|notes:[]|batch_state:array([], dtype=uint8)|enabled:True|wants_pause:False]\n"
        "    Select the input image:OrigDNA\n"
        "    Name the output image:DNA\n"
        "    Select the illumination function:IllumDNA\n"
        "    Select how the illumination function is applied:Divide\n"
        "    Set output image values less than 0 equal to 0?:Yes\n"
        "    Set output image values greater than 1 equal to 1?:Yes\n\n"
        "ExportToSpreadsheet:[module_num:3|svn_version:'Unknown'|variable_revision_number:13|show_window:False|notes:[]|batch_state:array([], dtype=uint8)|enabled:True|wants_pause:False]\n"
        "    Select the column delimiter:Comma (\",\")\n"
        "    Add image metadata columns to your object data file?:No\n"
        "    Add image file and folder names to your object data file?:No\n"
        "    Select the measurements to export:No\n"
        "    Calculate the per-image mean values for object measurements?:No\n"
        "    Calculate the per-image median values for object measurements?:No\n"
        "    Calculate the per-image standard deviation values for object measurements?:No\n"
        "    Output file location:Default Output Folder|\n"
        "    Create a GenePattern GCT file?:No\n"
        "    Select source of sample row name:Metadata\n"
        "    Select the image to use as the identifier:None\n"
        "    Select the metadata to use as the identifier:None\n"
        "    Export all measurement types?:Yes\n"
        "    Press button to select measurements:\n"
        "    Representation of Nan/Inf:NaN\n"
        "    Add a prefix to file names?:No\n"
        "    Filename prefix:\n"
        "    Overwrite existing files without warning?:Yes\n"
        "    Data to export:Do not use\n"
        "    Combine these object measurements with those of the previous object?:No\n"
        "    File name:DATA.csv\n"
        "    Use the object name for the file name?:Yes\n",
        encoding="utf-8",
    )

    def _snapshot(root: Path) -> Dict[str, str]:
        return {
            fp.relative_to(root).as_posix(): hashlib.sha256(fp.read_bytes()).hexdigest()
            for fp in sorted(p for p in root.rglob("*") if p.is_file())
        }

    # 1. Clean initial run inside a read-only parent (Docker /output mount scenario) publishes all
    #    outputs with final paths and Parquet schema identical to standalone `run_analysis`.
    ro_parent = tmp_path / "ro_parent"
    out_dir = ro_parent / "plate_out"
    out_dir.mkdir(parents=True)
    user_note = out_dir / "user_notes.txt"
    user_note.write_text("keep-me\n", encoding="utf-8")
    os.chmod(ro_parent, 0o555)
    try:
        runner_mod.run_plate(
            input_dir=raw_dir,
            output_dir=out_dir,
            illum_cppipe="jump-5ch",
            analysis_cppipe=analysis_pipe,
            plate_id="000123",
            workers=2,
            gpu="cpu",
            accelerated=True,
            write_parquet=True,
        )
    finally:
        os.chmod(ro_parent, 0o755)
    assert not list(out_dir.glob(".cp4_plate_*"))
    assert user_note.read_text(encoding="utf-8") == "keep-me\n"
    ld_pub = pd.read_csv(out_dir / "load_data" / "load_data_with_illum.csv", dtype=str)
    img_pub = pd.read_csv(out_dir / "Image.csv", dtype=str)
    for col in ("PathName_IllumDNA",):
        for v in ld_pub[col].tolist() + img_pub[col].tolist():
            assert ".cp4_plate_stage_" not in v
            assert Path(v).resolve() == (out_dir / "illum").resolve()

    # Exact Parquet column schema parity between `run_plate` and standalone `run_analysis`
    import pyarrow.parquet as pq

    standalone_out = tmp_path / "standalone_run_out"
    run_analysis(
        analysis_pipe,
        out_dir / "load_data" / "load_data_with_illum.csv",
        standalone_out,
        workers=2,
        gpu="cpu",
        accelerated=True,
        write_parquet=True,
    )
    plate_schema = {f.name: str(f.type) for f in pq.read_schema(out_dir / "Image.parquet")}
    run_schema = {f.name: str(f.type) for f in pq.read_schema(standalone_out / "Image.parquet")}
    assert plate_schema == run_schema, {
        k: (plate_schema.get(k), run_schema.get(k))
        for k in set(plate_schema) | set(run_schema)
        if plate_schema.get(k) != run_schema.get(k)
    }

    before_snap = _snapshot(out_dir)
    assert "Image.csv" in before_snap and "Image.parquet" in before_snap
    assert "cp4_fast_receipt.json" in before_snap and "cp4_fast_plate_receipt.json" in before_snap

    # 2. Failed publication when existing `load_data/` is read-only -> zero illumination maps or tables replaced
    os.chmod(out_dir / "load_data", 0o555)
    try:
        with pytest.raises(PermissionError, match="read-only managed directory"):
            runner_mod.run_plate(
                input_dir=raw_dir,
                output_dir=out_dir,
                illum_cppipe="jump-5ch",
                analysis_cppipe=analysis_pipe,
                plate_id="000123",
                workers=2,
                gpu="cpu",
                accelerated=True,
                write_parquet=True,
            )
    finally:
        os.chmod(out_dir / "load_data", 0o755)
    assert _snapshot(out_dir) == before_snap
    assert not list(out_dir.glob(".cp4_plate_*"))

    # 3. Failed rerun where A01 TIFFs are mutated during run_analysis -> raises AND preserves 100% of prior results
    real_run_analysis = runner_mod.run_analysis

    def _mutate_during_analysis(*args, **kwargs):
        res = real_run_analysis(*args, **kwargs)
        _write_well(1, 1, 2500)
        return res

    monkeypatch.setattr(runner_mod, "run_analysis", _mutate_during_analysis)
    with pytest.raises(RuntimeError, match="Input manifest content changed \\(during analysis\\)"):
        runner_mod.run_plate(
            input_dir=raw_dir,
            output_dir=out_dir,
            illum_cppipe="jump-5ch",
            analysis_cppipe=analysis_pipe,
            plate_id="000123",
            workers=2,
            gpu="cpu",
            accelerated=True,
            write_parquet=True,
        )
    assert _snapshot(out_dir) == before_snap
    assert not list(out_dir.glob(".cp4_plate_*"))

    # 4. Fresh output_dir with during-analysis mutation publishes zero files
    fresh_out = tmp_path / "fresh_failed_out"
    with pytest.raises(RuntimeError, match="Input manifest content changed \\(during analysis\\)"):
        runner_mod.run_plate(
            input_dir=raw_dir,
            output_dir=fresh_out,
            illum_cppipe="jump-5ch",
            analysis_cppipe=analysis_pipe,
            plate_id="000123",
            workers=2,
            gpu="cpu",
            accelerated=True,
            write_parquet=True,
        )
    assert not fresh_out.exists()

    # 5. Successful rerun with `--no-parquet` (`write_parquet=False`) removes obsolete `Image.parquet`
    #    while preserving unrelated `user_notes.txt`.
    monkeypatch.setattr(runner_mod, "run_analysis", real_run_analysis)
    runner_mod.run_plate(
        input_dir=raw_dir,
        output_dir=out_dir,
        illum_cppipe="jump-5ch",
        analysis_cppipe=analysis_pipe,
        plate_id="000123",
        workers=2,
        gpu="cpu",
        accelerated=True,
        write_parquet=False,
    )
    assert (out_dir / "Image.csv").is_file()
    assert not (out_dir / "Image.parquet").exists()
    assert user_note.read_text(encoding="utf-8") == "keep-me\n"
    assert not list(out_dir.glob(".cp4_plate_*"))


def test_publish_stage_preserves_backup_and_reports_errors_when_rollback_fails(
    tmp_path: Path, monkeypatch
) -> None:
    """If output_dir loses write permission mid-publication so rollback cannot restore original files,
    `_publish_plate_stage` must preserve the backup directory intact and report both the recovery
    path and the failed restoration operations."""
    import shutil as _shutil

    out_dir = tmp_path / "plate_out"
    out_dir.mkdir()
    (out_dir / "illum").mkdir()
    (out_dir / "load_data").mkdir()
    orig_files = {
        "illum/000123_IllumDNA.npy": b"orig-illum-dna",
        "load_data/load_data_with_illum.csv": b"Metadata_Plate\n000123\n",
        "Cells.csv": b"ImageNumber,ObjectNumber\n1,1\n",
        "Cells.parquet": b"orig-parquet-bytes",
        "cp4_fast_receipt.json": b'{"n_fovs": 2}',
        "cp4_fast_plate_receipt.json": b'{"plate_id": "000123", "analysis": {"tables": [{"table": "Cells.csv"}], "exported_files": []}}',
    }
    for rel, data in orig_files.items():
        (out_dir / rel).write_bytes(data)

    run_stage = out_dir / ".cp4_plate_stage_test"
    (run_stage / "illum").mkdir(parents=True)
    (run_stage / "load_data").mkdir(parents=True)
    (run_stage / "illum" / "000123_IllumDNA.npy").write_bytes(b"new-illum-dna")
    (run_stage / "load_data" / "load_data_with_illum.csv").write_bytes(b"Metadata_Plate\n000123\n")
    (run_stage / "Cells.csv").write_bytes(b"ImageNumber,ObjectNumber\n1,1\n1,2\n")
    (run_stage / "cp4_fast_receipt.json").write_bytes(b'{"n_fovs": 1}')
    (run_stage / "cp4_fast_plate_receipt.json").write_bytes(b'{"plate_id": "000123"}')

    real_move = _shutil.move
    revoked = {"done": False}

    def _revoke_mid_publish(src: str, dst: str, *args, **kwargs):
        # Allow Phase 1 backup moves, then revoke write permission on out_dir right before Phase 2 starts
        if not revoked["done"] and str(src).startswith(str(run_stage)):
            revoked["done"] = True
            os.chmod(out_dir, 0o555)
        return real_move(src, dst, *args, **kwargs)

    monkeypatch.setattr(runner_mod.shutil, "move", _revoke_mid_publish)
    try:
        with pytest.raises(RuntimeError) as exc_info:
            runner_mod._publish_plate_stage(run_stage, out_dir)
    finally:
        os.chmod(out_dir, 0o755)

    msg = str(exc_info.value)
    assert "backup preserved for manual recovery" in msg
    assert "Restoration errors:" in msg
    assert ".cp4_plate_backup_" in msg

    backups = list(out_dir.glob(".cp4_plate_backup_*"))
    assert len(backups) == 1
    bdir = backups[0]
    assert str(bdir) in msg
    # Verify every backed-up original file is still present and byte-for-byte recoverable inside backup_dir
    recovered_blobs = {fp.read_bytes() for fp in bdir.rglob("*") if fp.is_file()}
    for rel, data in orig_files.items():
        assert data in recovered_blobs, f"Lost original backup for {rel}"


def test_group_aggregation_modules_and_group_order_image_numbers(tmp_path: Path) -> None:
    """(a) Modules that combine image sets within a LoadData group (CellProfiler `is_aggregation_module`)
    are rejected by per-FOV accelerated analysis and run as one stock CellProfiler process.
    (b) With LoadData grouping, CellProfiler numbers image sets in group order; accelerated and multi-shard
    stock runs must reproduce a single stock run's ImageNumber / Group_* assignment for unsorted rows."""
    import re
    from PIL import Image as PILImage

    # Detection mirrors CellProfiler 4.2.8 is_aggregation_module() (incl. `\x3A`-encoded values)
    src = BUNDLED_ANALYSIS_5CH.read_text(encoding="utf-8").strip()
    blocks = re.split(r"\n\n(?=[A-Za-z]+:\[module_num)", src)
    hdr, mods = blocks[0], blocks[1:]
    pick = lambda pre: next(m for m in mods if m.startswith(pre))
    cic = pick("CorrectIlluminationCalculate:")
    assert "based on all images?:Each" in cic
    assert runner_mod._find_group_aggregation_modules(BUNDLED_ANALYSIS_5CH) == []
    for variant in ("All: First cycle", "All\\x3A Across cycles"):
        p_v = tmp_path / "variant.cppipe"
        p_v.write_text(src.replace("based on all images?:Each", f"based on all images?:{variant}"), encoding="utf-8")
        hits_v = runner_mod._find_group_aggregation_modules(p_v)
        assert [h[0] for h in hits_v] == ["CorrectIlluminationCalculate"] and "All:" in hits_v[0][1]
        # Only "All: Across cycles" was verified identical across run compositions
        assert hits_v[0][2] is (variant != "All: First cycle")

    # 3 wells x 3 sites; LoadData rows site-major, so row order != CellProfiler's group order
    img_dir = tmp_path / "imgs"
    img_dir.mkdir()
    rng = np.random.default_rng(5)
    yy, xx = np.mgrid[:64, :64]
    rows = []
    for site in ("1", "2", "3"):
        for wi, well in enumerate(("A01", "A02", "A03")):
            arr = (800 + 600 * wi + 4 * yy + 2 * xx + rng.integers(0, 400, (64, 64))).astype(np.uint16)
            fn = f"{well}_s{site}_DNA.tif"
            PILImage.fromarray(arr).save(img_dir / fn)
            rows.append({"Metadata_Plate": "P1", "Metadata_Well": well, "Metadata_Site": site,
                         "FileName_OrigDNA": fn, "PathName_OrigDNA": str(img_dir)})
    ld_csv = tmp_path / "ld.csv"
    pd.DataFrame(rows).to_csv(ld_csv, index=False)

    ld_mod = pick("LoadData:").replace(
        "Select metadata tags for grouping:Plate,Well,Site", "Select metadata tags for grouping:Well"
    )
    mii_tpl = (
        "MeasureImageIntensity:[module_num:5|svn_version:'Unknown'|variable_revision_number:4|show_window:False|"
        "notes:[]|batch_state:array([], dtype=uint8)|enabled:True|wants_pause:False]\n"
        "    Select images to measure:{img}\n"
        "    Measure the intensity only from areas enclosed by objects?:No\n"
        "    Select input object sets:\n"
        "    Calculate custom percentiles:No\n"
        "    Specify percentiles to measure:10,90"
    )

    def _write_pipe(name: str, mod_list: List[str]) -> Path:
        mod_list = [re.sub(r"module_num:\d+", f"module_num:{k + 1}", m, count=1) for k, m in enumerate(mod_list)]
        pp = tmp_path / name
        pp.write_text(
            re.sub(r"ModuleCount:\d+", f"ModuleCount:{len(mod_list)}", hdr) + "\n\n" + "\n\n".join(mod_list) + "\n",
            encoding="utf-8",
        )
        return pp

    cic_all = (
        cic.replace("based on all images?:Each", "based on all images?:All: First cycle")
        .replace("calculated:Background", "calculated:Regular")
        .replace("Select the input image:DNA", "Select the input image:OrigDNA")
    )
    cia = (
        pick("CorrectIlluminationApply:[module_num:7|")
        .replace("Select the input image:DNA", "Select the input image:OrigDNA")
        .replace("applied:Subtract", "applied:Divide")
    )
    pipe_agg = _write_pipe("group_all.cppipe", [ld_mod, cic_all, cia, mii_tpl.format(img="CorrBlue"), pick("ExportToSpreadsheet:")])
    pipe_plain = _write_pipe("group_plain.cppipe", [ld_mod, mii_tpl.format(img="OrigDNA"), pick("ExportToSpreadsheet:")])
    assert [h[0] for h in runner_mod._find_group_aggregation_modules(pipe_agg)] == ["CorrectIlluminationCalculate"]
    assert runner_mod._find_group_aggregation_modules(pipe_plain) == []

    # (a) aggregation: accelerated rejects up front; stock collapses to one CellProfiler process
    with pytest.raises(ValueError, match="combine image sets within a LoadData group"):
        run_analysis(pipe_agg, ld_csv, tmp_path / "out_acc_agg", workers=3, gpu="cpu", accelerated=True)

    cols_common = ["ImageNumber", "Metadata_Well", "Metadata_Site", "Group_Number", "Group_Index", "Group_Length"]
    jobs = {
        "agg_s1": (pipe_agg, 1, False), "agg_s3": (pipe_agg, 3, False),
        "plain_s1": (pipe_plain, 1, False), "plain_s3": (pipe_plain, 3, False), "plain_a3": (pipe_plain, 3, True),
    }
    with cf.ThreadPoolExecutor(max_workers=len(jobs)) as ex:
        futs = {
            k: ex.submit(run_analysis, pp, ld_csv, tmp_path / f"out_{k}", workers=w, gpu="cpu", accelerated=acc)
            for k, (pp, w, acc) in jobs.items()
        }
        res = {k: f.result() for k, f in futs.items()}
    assert res["agg_s1"]["n_workers"] == 1 and res["agg_s3"]["n_workers"] == 1
    assert res["plain_s3"]["n_workers"] == 3

    def _img(k: str, extra: str) -> pd.DataFrame:
        return (
            pd.read_csv(tmp_path / f"out_{k}" / "Image.csv", usecols=cols_common + [extra], dtype={"Metadata_Site": str})
            .sort_values("ImageNumber")
            .reset_index(drop=True)
        )

    pd.testing.assert_frame_equal(
        _img("agg_s1", "Intensity_MeanIntensity_CorrBlue"), _img("agg_s3", "Intensity_MeanIntensity_CorrBlue"),
        check_exact=True,
    )

    # (b) single stock run = truth: CellProfiler numbers image sets well by well (group order)
    truth = _img("plain_s1", "Intensity_MeanIntensity_OrigDNA")
    assert truth["Metadata_Well"].tolist() == ["A01"] * 3 + ["A02"] * 3 + ["A03"] * 3
    assert truth["Metadata_Site"].tolist() == ["1", "2", "3"] * 3
    assert truth["Group_Number"].tolist() == [1] * 3 + [2] * 3 + [3] * 3
    assert truth["Group_Index"].tolist() == [1, 2, 3] * 3
    pd.testing.assert_frame_equal(truth, _img("plain_s3", "Intensity_MeanIntensity_OrigDNA"), check_exact=True)
    acc = _img("plain_a3", "Intensity_MeanIntensity_OrigDNA")
    pd.testing.assert_frame_equal(truth[cols_common], acc[cols_common], check_exact=True)
    np.testing.assert_allclose(acc["Intensity_MeanIntensity_OrigDNA"], truth["Intensity_MeanIntensity_OrigDNA"], rtol=1e-12, atol=0)


def test_group_safe_modules_shard_on_whole_groups_matching_single_stock_run(tmp_path: Path) -> None:
    """MakeProjection, TrackObjects and group-scoped SaveImages give identical results whether LoadData groups
    share a CellProfiler run or not: stock runs shard them on whole-group boundaries (all cores) and must
    match a single stock run exactly, including global ImageNumber / Group_* and TrackObjects parent
    ImageNumber references. Accelerated per-FOV analysis rejects them."""
    from PIL import Image as PILImage

    pipe = Path(__file__).resolve().parent / "fixtures" / "group_safe_projection_tracking.cppipe"
    hits = runner_mod._find_group_aggregation_modules(pipe)
    assert sorted(h[0] for h in hits) == ["MakeProjection", "TrackObjects"] and all(h[2] for h in hits)

    # 3 wells x 3 sites (site-major rows); blobs drift between sites so TrackObjects links them
    img_dir = tmp_path / "imgs"
    img_dir.mkdir()
    rng = np.random.default_rng(3)
    yy, xx = np.mgrid[:96, :96]
    centers = {w: rng.integers(15, 81, (6, 2)) for w in ("A01", "A02", "A03")}
    rows = []
    for site in (1, 2, 3):
        for wi, well in enumerate(("A01", "A02", "A03")):
            a = 300 + 100 * wi + rng.integers(0, 80, (96, 96)).astype(float)
            for cy, cx in centers[well]:
                a += (3000 + 500 * site + 300 * wi) * np.exp(-((yy - cy - 2 * site) ** 2 + (xx - cx - site) ** 2) / 32.0)
            fn = f"{well}_s{site}.tif"
            PILImage.fromarray(a.astype(np.uint16)).save(img_dir / fn)
            rows.append({"Metadata_Plate": "P1", "Metadata_Well": well, "Metadata_Site": str(site),
                         "FileName_OrigDNA": fn, "PathName_OrigDNA": str(img_dir)})
    ld_csv = tmp_path / "ld.csv"
    pd.DataFrame(rows).to_csv(ld_csv, index=False)

    with pytest.raises(ValueError, match="group-scoped SaveImages|combine image sets within a LoadData group"):
        run_analysis(pipe, ld_csv, tmp_path / "out_acc", workers=3, gpu="cpu", accelerated=True)

    with cf.ThreadPoolExecutor(max_workers=2) as ex:
        f1 = ex.submit(run_analysis, pipe, ld_csv, tmp_path / "out_w1", workers=1, gpu="cpu", accelerated=False)
        f3 = ex.submit(run_analysis, pipe, ld_csv, tmp_path / "out_w3", workers=3, gpu="cpu", accelerated=False)
        r1, r3 = f1.result(), f3.result()
    assert r1["n_workers"] == 1 and r3["n_workers"] == 3
    assert sorted(r1["exported_files"]) == sorted(r3["exported_files"]) == ["A01_proj.npy", "A02_proj.npy", "A03_proj.npy"]
    for fn in r1["exported_files"]:
        assert (tmp_path / "out_w1" / fn).read_bytes() == (tmp_path / "out_w3" / fn).read_bytes()
    skip = ("ExecutionTime_", "PathName_", "FileName_", "URL_", "ModuleError_", "ProcessingStatus")
    for tname in ("Image.csv", "Nuclei.csv"):
        a = pd.read_csv(tmp_path / "out_w1" / tname, low_memory=False)
        b = pd.read_csv(tmp_path / "out_w3" / tname, low_memory=False)
        keys = ["ImageNumber"] + (["ObjectNumber"] if "ObjectNumber" in a.columns else [])
        a = a.sort_values(keys).reset_index(drop=True)
        b = b.sort_values(keys).reset_index(drop=True)
        cols = [c for c in a.columns if not c.startswith(skip)]
        pd.testing.assert_frame_equal(a[cols], b[cols], check_exact=True)
    nuc = pd.read_csv(tmp_path / "out_w3" / "Nuclei.csv")
    parents = sorted(set(int(v) for v in nuc["TrackObjects_ParentImageNumber_10"].dropna()) - {0})
    assert parents == [1, 2, 4, 5, 7, 8]  # global ImageNumbers of each well's sites 1 and 2


def test_malloc_env_is_accepted_by_container_glibc_limits() -> None:
    """glibc ignores an mmap threshold above HEAP_MAX_SIZE / 2 (32 MiB on 64-bit), which silently sends every large
    NumPy temporary through mmap/munmap. Every launch path must use the shared, accepted value."""
    from cellprofiler_fast import runner

    assert int(runner._MALLOC_ENV["MALLOC_MMAP_THRESHOLD_"]) <= 32 * 1024 * 1024
    env = runner._apptainer_env()
    for k, v in runner._MALLOC_ENV.items():
        assert f"{k}={v}" in runner._MALLOC_DOCKER_FLAGS
        assert env[f"APPTAINERENV_{k}"] == v
        assert runner._local_cp_env()[k] == v
