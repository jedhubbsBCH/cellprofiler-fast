#!/usr/bin/env python3
"""End-to-end verification of an unzipped portable Windows x64 `cellprofiler-fast` bundle.

Runs natively inside the bundle's portable Python + bundled OpenJDK JRE (no Docker, no admin)
and checks:
  1. `cp4-fast info` detects `local` backend + prebuilt Windows x64 DLL.
  2. `load_cp_kernels()` loads `_cp_kernels_cp428_*.dll` cleanly and `format_g17_selftest` returns 0 diffs.
  3. Tkinter GUI command builder validates cleanly.
  4. Full 2-FOV synthetic 5-channel JUMP plate: stock CellProfiler 4.2.9 vs accelerated 2-worker `spawn`
     mode passes numerical parity across all exported numeric columns.
"""
from __future__ import annotations

import ctypes
from pathlib import Path
import tempfile

import numpy as np
from PIL import Image

import cellprofiler_fast.gui as gui_mod
import cellprofiler_fast.runner as runner_mod
from cellprofiler_fast.kernels.cp_patch import load_cp_kernels
from cellprofiler_fast.parity import verify_csv_directories_parity


def main() -> int:
    # 1. Verify Windows DLL load and format_g17 parity
    lib = load_cp_kernels()
    print(f"[verify-win] Loaded C99 library: {lib._name}", flush=True)
    fn_g17 = lib.format_g17_selftest
    fn_g17.argtypes = [ctypes.POINTER(ctypes.c_double), ctypes.c_int64]
    fn_g17.restype = ctypes.c_int64
    vals = (ctypes.c_double * 6)(0.0, 1.0, -3.141592653589793, 1e-12, 1.2345678901234567e+20, float("nan"))
    diffs = fn_g17(vals, 6)
    assert diffs == 0, f"format_g17_selftest returned {diffs} diffs"

    # 2. Verify backend auto-resolution picks local on Windows without Docker
    kind, _ = runner_mod.resolve_container_backend("auto")
    print(f"[verify-win] Auto backend: {kind}", flush=True)
    assert kind == "local", f"Expected local backend inside portable bundle, got {kind!r}"

    # 3. Run full 2-FOV 5-channel plate: stock vs accelerated (2 spawn workers)
    with tempfile.TemporaryDirectory(prefix="cp4_win_verify_") as td:
        root = Path(td)
        img_dir = root / "Images"
        img_dir.mkdir()
        rng = np.random.default_rng(20261223)
        yy, xx = np.mgrid[0:200, 0:200]
        for site in (1, 2):
            for ch_i in range(5):
                base = 400.0 + 180.0 * np.exp(-((yy - 96) ** 2 + (xx - 96) ** 2) / (2 * 65.0**2))
                for cx, cy in ((50 + 5 * site, 55), (125, 70 + 4 * site), (85, 135)):
                    base += (9000.0 + 1500.0 * ch_i) * np.exp(-((yy - cy) ** 2 + (xx - cx) ** 2) / (2 * 9.0**2))
                img = np.clip(base + rng.normal(0, 25.0, size=base.shape), 0, 65535).astype(np.uint16)
                Image.fromarray(img).save(img_dir / f"r01c01f0{site}p01-ch{ch_i + 1}sk1fk1fl1.tiff")

        # Verify GUI command builder
        cmd = gui_mod.build_plate_command(input_dir=str(img_dir), output_dir=str(root / "gui_out"))
        assert "plate" in cmd

        out_stock = root / "out_stock"
        out_fast = root / "out_fast"
        runner_mod.run_plate(img_dir, out_stock, workers=1, gpu="cpu", backend="local", accelerated=False)
        runner_mod.run_plate(img_dir, out_fast, workers=2, gpu="cpu", backend="local", accelerated=True)

        report = verify_csv_directories_parity(out_stock, out_fast, abs_tol=1e-4, rel_tol=1e-4)
        print(f"[verify-win] Parity report: {report}", flush=True)
        assert report["passed"], f"Windows native parity failed: {report}"

    print("[verify-win] WINDOWS_PORTABLE_ALL_PASS=OK", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
