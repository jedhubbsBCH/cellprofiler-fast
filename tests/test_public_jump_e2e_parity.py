"""End-to-end 1-FOV public Broad JUMP-CP (`cpg0002`) Stock vs CPU-C99 vs CUDA parity test."""
from __future__ import annotations

from pathlib import Path
import sys

import numpy as np

# Allow importing benchmark staging helper without requiring benchmarks/ to be an installed package
REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from benchmarks.benchmark_public_jump_cp import (
    ANALYSIS_CPPIPE,
    ILLUM_CPPIPE,
    stage_public_jump_fovs,
)
from cellprofiler_cuda.parity import verify_csv_directories_parity
from cellprofiler_cuda.runner import resolve_gpu_device, run_analysis, run_illumination


def test_public_jump_1fov_stock_vs_cpu_and_cuda_e2e_parity(tmp_path: Path) -> None:
    """Download 1 public JUMP-CP FOV over HTTPS and verify Stock vs CPU-C99 vs CUDA CSV parity."""
    cache_dir = REPO_ROOT / "benchmarks" / ".cache" / "cpg0002_CPBroadPhenixC1PlaneP1"
    illum_ld_csv, analysis_ld_csv, n_fovs = stage_public_jump_fovs(cache_dir, n_fovs=1, dl_workers=8)
    assert n_fovs == 1

    # 1. Verify bit-exact 1-FOV illumination calculation (0.0 max_abs_diff)
    ill_stock = tmp_path / "ill_stock"
    ill_accel = tmp_path / "ill_accel"
    r_stock_ill = run_illumination(ILLUM_CPPIPE, illum_ld_csv, ill_stock, workers=1, accelerated=False)
    r_accel_ill = run_illumination(ILLUM_CPPIPE, illum_ld_csv, ill_accel, workers=1, accelerated=True)
    assert len(r_accel_ill["outputs"]) == 5
    for fn in r_accel_ill["outputs"]:
        a = np.load(ill_accel / fn)
        b = np.load(ill_stock / fn)
        assert np.array_equal(a, b), f"Illumination {fn} differed: {np.max(np.abs(a - b))}"

    # 2. Run Stock CP 4.2.8 vs pure-CPU C99 + RAM-HDF5
    out_stock = tmp_path / "out_stock"
    out_cpu = tmp_path / "out_cpu"
    run_analysis(ANALYSIS_CPPIPE, analysis_ld_csv, out_stock, workers=1, accelerated=False)
    run_analysis(ANALYSIS_CPPIPE, analysis_ld_csv, out_cpu, workers=1, gpu="cpu", accelerated=True)

    rep_cpu = verify_csv_directories_parity(out_stock, out_cpu)
    assert rep_cpu["passed"], f"CPU-C99 parity failed: {rep_cpu}"
    assert rep_cpu["total_numeric_columns"] >= 4000

    # 3. If an NVIDIA GPU is present, also verify CUDA RPC parity against Stock CP 4.2.8
    gdev = resolve_gpu_device("auto")
    if gdev != "cpu":
        out_cuda = tmp_path / "out_cuda"
        run_analysis(ANALYSIS_CPPIPE, analysis_ld_csv, out_cuda, workers=1, gpu=gdev, accelerated=True)
        rep_cuda = verify_csv_directories_parity(out_stock, out_cuda)
        assert rep_cuda["passed"], f"CUDA ({gdev}) parity failed: {rep_cuda}"
