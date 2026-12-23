"""Tests for native Windows x64 DLL, spawn worker pool parity, local auto-backend, and desktop GUI."""
from __future__ import annotations

import hashlib
import os
from pathlib import Path
import re
import struct
import sys

import numpy as np
from PIL import Image
import pytest

import cellprofiler_fast.gui as gui_mod
import cellprofiler_fast.kernels.cp_patch as cp_patch_mod
import cellprofiler_fast.runner as runner_mod
import cellprofiler_fast.runtime_resources as rr_mod
from cellprofiler_fast.parity import verify_csv_directories_parity
from cellprofiler_fast.runner import (
    c99_source_hash,
    ensure_cp_accel_so,
    has_usable_prebuilt_c99_dll,
    prebuilt_c99_dll_path,
    prebuilt_c99_so_path,
    run_analysis,
    run_illumination,
)


def _parse_pe64_exports_and_imports(dll_path: Path):
    """Minimal pure-Python PE32+ parser to verify Windows x64 DLL exports and imported DLL names."""
    data = dll_path.read_bytes()
    pe_off = struct.unpack_from("<I", data, 0x3C)[0]
    assert data[pe_off : pe_off + 4] == b"PE\x00\x00", "Invalid PE header"
    machine = struct.unpack_from("<H", data, pe_off + 4)[0]
    assert machine == 0x8664, f"Expected AMD64 PE (0x8664), got {machine:#x}"
    num_sec = struct.unpack_from("<H", data, pe_off + 6)[0]
    opt_size = struct.unpack_from("<H", data, pe_off + 20)[0]
    opt_off = pe_off + 24
    magic = struct.unpack_from("<H", data, opt_off)[0]
    assert magic == 0x20B, f"Expected PE32+ (0x20B), got {magic:#x}"

    exp_rva, _ = struct.unpack_from("<II", data, opt_off + 112)
    imp_rva, _ = struct.unpack_from("<II", data, opt_off + 120)
    sec_off = opt_off + opt_size
    sections = []
    for i in range(num_sec):
        s = sec_off + i * 40
        vsize, vrva, rsize, rptr = struct.unpack_from("<IIII", data, s + 8)
        sections.append((vrva, max(vsize, rsize), rptr))

    def rva_to_off(rva: int) -> int:
        for vrva, vsz, rptr in sections:
            if vrva <= rva < vrva + vsz:
                return rptr + (rva - vrva)
        raise ValueError(f"Unmapped RVA {rva:#x}")

    exports = set()
    if exp_rva:
        eo = rva_to_off(exp_rva)
        num_names = struct.unpack_from("<I", data, eo + 24)[0]
        names_rva = struct.unpack_from("<I", data, eo + 32)[0]
        no = rva_to_off(names_rva)
        for i in range(num_names):
            nrva = struct.unpack_from("<I", data, no + 4 * i)[0]
            soff = rva_to_off(nrva)
            end = data.index(b"\x00", soff)
            exports.add(data[soff:end].decode("ascii"))

    imports = set()
    if imp_rva:
        io = rva_to_off(imp_rva)
        while True:
            orig_first, _, _, name_rva, first_thunk = struct.unpack_from("<IIIII", data, io)
            if orig_first == 0 and name_rva == 0 and first_thunk == 0:
                break
            if name_rva:
                soff = rva_to_off(name_rva)
                end = data.index(b"\x00", soff)
                imports.add(data[soff:end].decode("ascii"))
            io += 20

    return exports, imports


def test_prebuilt_windows_x64_dll_exports_and_system_only_imports():
    """Verify bundled Windows x64 DLL matches _cp_kernels.c hash, exports all cp_patch symbols, and needs no extra DLLs."""
    dll = prebuilt_c99_dll_path()
    assert dll.is_file(), f"Missing prebuilt Windows DLL: {dll}"
    assert c99_source_hash() in dll.name

    exports, imports = _parse_pe64_exports_and_imports(dll)
    # Only standard Windows OS DLLs (no external libgcc/libwinpthread/MinGW runtime DLLs)
    non_sys = {d for d in imports if d.lower() not in {"kernel32.dll", "msvcrt.dll", "ucrtbase.dll"}}
    assert not non_sys, f"Unexpected non-system DLL dependencies: {sorted(non_sys)}"

    patch_src = Path(cp_patch_mod.__file__).read_text(encoding="utf-8")
    expected_syms = set(re.findall(r"\blib\.([a-zA-Z_][a-zA-Z0-9_]*)\b", patch_src))
    for m in re.finditer(r'getattr\(lib,\s*f"([^"]+)"\)', patch_src):
        pat = m.group(1)
        if "{suf}" in pat:
            for suf in ("f32", "f64"):
                expected_syms.add(pat.replace("{suf}", suf))
    expected_syms -= {"_handle", "_name", "_func_flags_", "_func_restype_"}
    missing = sorted(expected_syms - exports)
    assert not missing, f"Windows DLL missing symbols required by cp_patch.py: {missing}"


def test_windows_local_backend_dll_resolution_and_env(monkeypatch, tmp_path):
    """On Windows with local CellProfiler, auto-backend selects local + prebuilt .dll + portable JAVA_HOME."""
    fake_py = tmp_path / "bundle" / "python" / "python.exe"
    fake_py.parent.mkdir(parents=True)
    fake_py.write_bytes(b"")
    fake_jvm = tmp_path / "bundle" / "jre" / "bin" / "server" / "jvm.dll"
    fake_jvm.parent.mkdir(parents=True)
    fake_jvm.write_bytes(b"")

    monkeypatch.setenv("CP_LOCAL_PYTHON", str(fake_py))
    monkeypatch.setenv("CP_EXECUTION_MODE", "auto")
    monkeypatch.setenv("CP_FAST_CACHE_DIR", str(tmp_path / "empty_cache"))
    monkeypatch.delenv("JAVA_HOME", raising=False)
    monkeypatch.delenv("CP_FAST_BACKEND", raising=False)
    monkeypatch.setattr(runner_mod, "is_windows", lambda: True)
    monkeypatch.setattr(runner_mod, "resolve_local_cp_python", lambda: fake_py)
    monkeypatch.setattr(runner_mod, "use_local_cellprofiler", lambda: True)
    monkeypatch.setattr(runner_mod.platform, "machine", lambda: "AMD64")

    kind, bin_path = runner_mod.resolve_container_backend("auto")
    assert kind == "local" and bin_path is None

    # Local Windows selects the bundled .dll with zero compiler invocation
    dll_path = ensure_cp_accel_so(force=False, backend="local")
    assert dll_path == prebuilt_c99_dll_path()
    assert dll_path.suffix == ".dll"

    # Docker on Windows still selects the Linux container .so
    monkeypatch.setattr(runner_mod.shutil, "which", lambda name: "/usr/bin/docker" if name == "docker" else None)
    so_path = ensure_cp_accel_so(force=False, backend="docker")
    assert so_path == prebuilt_c99_so_path()
    assert so_path.suffix == ".so"

    # _local_cp_env wires portable jre -> JAVA_HOME and uses os.pathsep
    env = runner_mod._local_cp_env()
    assert env["JAVA_HOME"] == str(tmp_path / "bundle" / "jre")
    assert str(tmp_path / "bundle" / "jre" / "bin" / "server") in env["PATH"]
    assert str(runner_mod.PKG_DIR.parent.resolve()) in env["PYTHONPATH"]


def test_gui_build_plate_command_validation_and_flags(tmp_path):
    """Verify headless GUI command builder validates inputs and constructs exact CLI args."""
    img_dir = tmp_path / "Images"
    img_dir.mkdir()
    out_dir = tmp_path / "out"
    ana_pipe = tmp_path / "custom_analysis.cppipe"
    ill_pipe = tmp_path / "custom_illum.cppipe"
    ana_pipe.write_text("CellProfiler Pipeline: http://www.cellprofiler.org\n", encoding="utf-8")
    ill_pipe.write_text("CellProfiler Pipeline: http://www.cellprofiler.org\n", encoding="utf-8")

    # Default JUMP mode
    cmd = gui_mod.build_plate_command(
        input_dir=str(img_dir),
        output_dir=str(out_dir),
        use_custom_pipeline=False,
        workers="auto",
        write_parquet=True,
        python_executable="/fake/python",
    )
    assert cmd[:5] == ["/fake/python", "-u", "-m", "cellprofiler_fast.cli", "plate"]
    assert "--input-dir" in cmd and str(img_dir) in cmd
    assert "--output-dir" in cmd and str(out_dir) in cmd
    assert "--analysis-cppipe" not in cmd
    assert "--no-parquet" not in cmd
    assert "--stock" not in cmd

    # Custom pipeline + flags
    cmd2 = gui_mod.build_plate_command(
        input_dir=str(img_dir),
        output_dir=str(out_dir),
        use_custom_pipeline=True,
        analysis_cppipe=str(ana_pipe),
        illum_cppipe=str(ill_pipe),
        workers="4",
        write_parquet=False,
        stock=True,
        python_executable="/fake/python",
    )
    assert "--analysis-cppipe" in cmd2 and str(ana_pipe) in cmd2
    assert "--illum-cppipe" in cmd2 and str(ill_pipe) in cmd2
    assert "--workers" in cmd2 and "4" in cmd2
    assert "--no-parquet" in cmd2
    assert "--stock" in cmd2

    # Validation failures
    with pytest.raises(ValueError, match="Images folder"):
        gui_mod.build_plate_command(input_dir="", output_dir=str(out_dir))
    with pytest.raises(ValueError, match="does not exist"):
        gui_mod.build_plate_command(input_dir=str(tmp_path / "missing"), output_dir=str(out_dir))
    with pytest.raises(ValueError, match="Output folder"):
        gui_mod.build_plate_command(input_dir=str(img_dir), output_dir="")
    with pytest.raises(ValueError, match="Workers"):
        gui_mod.build_plate_command(input_dir=str(img_dir), output_dir=str(out_dir), workers="0")
    with pytest.raises(ValueError, match="analysis .cppipe"):
        gui_mod.build_plate_command(input_dir=str(img_dir), output_dir=str(out_dir), use_custom_pipeline=True)


def test_spawn_worker_pool_end_to_end_parity_matches_stock(tmp_path, monkeypatch):
    """Exercise the exact Windows `spawn` multiprocessing path (CP_FAST_MP_START=spawn) in Docker and verify stock parity."""
    if not runner_mod._docker_daemon_usable():
        pytest.skip("Docker daemon unavailable")
    monkeypatch.setenv("CP_FAST_CACHE_DIR", str(tmp_path / "clean_cache"))

    # Create 2 synthetic 5-channel uint16 TIFF FOVs
    rng = np.random.default_rng(20261223)
    img_dir = tmp_path / "Images"
    img_dir.mkdir()
    roles = ["DNA", "ER", "RNA", "AGP", "Mito"]
    rows_illum = []
    for site in (1, 2):
        row = {"Metadata_Plate": "P001", "Metadata_Well": "A01", "Metadata_Site": str(site)}
        yy, xx = np.mgrid[0:200, 0:200]
        for ch_i, role in enumerate(roles):
            base = 400.0 + 180.0 * np.exp(-((yy - 96) ** 2 + (xx - 96) ** 2) / (2 * 65.0**2))
            for cx, cy in ((50 + 5 * site, 55), (125, 70 + 4 * site), (85, 135)):
                base += (9000.0 + 1500.0 * ch_i) * np.exp(-((yy - cy) ** 2 + (xx - cx) ** 2) / (2 * 9.0**2))
            img = np.clip(base + rng.normal(0, 25.0, size=base.shape), 0, 65535).astype(np.uint16)
            fname = f"r01c01f0{site}p01-ch{ch_i + 1}sk1fk1fl1.tiff"
            Image.fromarray(img).save(img_dir / fname)
            row[f"PathName_Orig{role}"] = str(img_dir)
            row[f"FileName_Orig{role}"] = fname
        rows_illum.append(row)

    illum_csv = tmp_path / "load_data_illum.csv"
    hdr = list(rows_illum[0].keys())
    with open(illum_csv, "w", encoding="utf-8") as fh:
        fh.write(",".join(hdr) + "\n")
        for r in rows_illum:
            fh.write(",".join(r[k] for k in hdr) + "\n")

    illum_pipe = runner_mod.PIPELINES_DIR / "jump_cpg0002_illum_5ch.cppipe"
    ana_pipe = runner_mod.PIPELINES_DIR / "jump_cpg0002_analysis_5ch.cppipe"

    # Run illumination under spawn (2 workers) and compare bit-exact against stock
    ill_stock_dir = tmp_path / "illum_stock"
    ill_spawn_dir = tmp_path / "illum_spawn"
    run_illumination(illum_pipe, illum_csv, ill_stock_dir, workers=1, accelerated=False)

    # Inject CP_FAST_MP_START=spawn into the container env via monkeypatching _MALLOC_DOCKER_FLAGS
    orig_flags = list(runner_mod._MALLOC_DOCKER_FLAGS)
    monkeypatch.setattr(runner_mod, "_MALLOC_DOCKER_FLAGS", orig_flags + ["-e", "CP_FAST_MP_START=spawn"])
    run_illumination(illum_pipe, illum_csv, ill_spawn_dir, workers=2, accelerated=True)

    for role in roles:
        a = np.load(ill_stock_dir / f"P001_Illum{role}.npy")
        b = np.load(ill_spawn_dir / f"P001_Illum{role}.npy")
        assert np.array_equal(a, b), f"Spawn illumination mismatch on {role}"

    # Build analysis CSV pointing to illumination maps (with WGA/AGP alias matching bundled JUMP pipeline)
    ana_csv = tmp_path / "load_data_with_illum.csv"
    ana_rows = []
    for r in rows_illum:
        ar = dict(r)
        for role in roles:
            ar[f"PathName_Illum{role}"] = str(ill_spawn_dir)
            ar[f"FileName_Illum{role}"] = f"P001_Illum{role}.npy"
        ar["PathName_OrigWGPhalloidin"] = r["PathName_OrigAGP"]
        ar["FileName_OrigWGPhalloidin"] = r["FileName_OrigAGP"]
        ar["PathName_IllumWGPhalloidin"] = str(ill_spawn_dir)
        ar["FileName_IllumWGPhalloidin"] = "P001_IllumAGP.npy"
        ana_rows.append(ar)
    ahdr = list(ana_rows[0].keys())
    with open(ana_csv, "w", encoding="utf-8") as fh:
        fh.write(",".join(ahdr) + "\n")
        for r in ana_rows:
            fh.write(",".join(r[k] for k in ahdr) + "\n")

    out_stock = tmp_path / "out_stock"
    out_spawn = tmp_path / "out_spawn"
    run_analysis(ana_pipe, ana_csv, out_stock, workers=1, gpu="cpu", accelerated=False)
    run_analysis(ana_pipe, ana_csv, out_spawn, workers=2, gpu="cpu", accelerated=True)

    report = verify_csv_directories_parity(out_stock, out_spawn, abs_tol=1e-4, rel_tol=1e-4)
    assert report["passed"], f"Spawn analysis parity failed: {report}"
