"""End-to-end 1-FOV public Broad JUMP-CP (`cpg0002`) Stock vs CPU-C99 vs CUDA parity test."""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np

import cellprofiler_fast
from cellprofiler_fast.benchmark_suite import (
    BUNDLED_ANALYSIS_5CH,
    BUNDLED_ILLUM_5CH,
    stage_public_jump_fovs,
)
from cellprofiler_fast.parity import verify_csv_directories_parity
from cellprofiler_fast.runner import _docker_gpus_usable, resolve_gpu_device, run_analysis, run_illumination


def test_public_jump_1fov_stock_vs_cpu_and_cuda_e2e_parity(tmp_path: Path) -> None:
    """Download 1 public JUMP-CP FOV over HTTPS and verify Stock vs CPU-C99 vs CUDA CSV parity."""
    default_cache = tmp_path / "cpg0002_CPBroadPhenixC1PlaneP1"
    cache_dir = Path(os.environ.get("CP_FAST_JUMP_CACHE", str(default_cache)))
    illum_ld_csv, analysis_ld_csv, n_fovs = stage_public_jump_fovs(cache_dir, n_fovs=1, dl_workers=8)
    assert n_fovs == 1

    # 1. Verify bit-exact 1-FOV illumination calculation (0.0 max_abs_diff)
    ill_stock = tmp_path / "ill_stock"
    ill_accel = tmp_path / "ill_accel"
    r_stock_ill = run_illumination(BUNDLED_ILLUM_5CH, illum_ld_csv, ill_stock, workers=1, accelerated=False)
    r_accel_ill = run_illumination(BUNDLED_ILLUM_5CH, illum_ld_csv, ill_accel, workers=1, accelerated=True)
    assert len(r_accel_ill["outputs"]) == 5
    for fn in r_accel_ill["outputs"]:
        a = np.load(ill_accel / fn)
        b = np.load(ill_stock / fn)
        assert np.array_equal(a, b), f"Illumination {fn} differed: {np.max(np.abs(a - b))}"

    # 2. Run Stock CP 4.2.8 vs pure-CPU C99 + RAM-HDF5
    out_stock = tmp_path / "out_stock"
    out_cpu = tmp_path / "out_cpu"
    run_analysis(BUNDLED_ANALYSIS_5CH, analysis_ld_csv, out_stock, workers=1, accelerated=False)
    run_analysis(BUNDLED_ANALYSIS_5CH, analysis_ld_csv, out_cpu, workers=1, gpu="cpu", accelerated=True)

    rep_cpu = verify_csv_directories_parity(out_stock, out_cpu)
    assert rep_cpu["passed"], f"CPU-C99 parity failed: {rep_cpu}"
    assert rep_cpu["total_numeric_columns"] >= 4000

    # 3. If an NVIDIA GPU is present, also verify CUDA RPC parity against Stock CP 4.2.8
    gdev = resolve_gpu_device("auto")
    if gdev != "cpu":
        target_gpu = os.environ.get("CP_FAST_TEST_GPU", gdev)
        out_cuda = tmp_path / "out_cuda"
        run_analysis(BUNDLED_ANALYSIS_5CH, analysis_ld_csv, out_cuda, workers=1, gpu=target_gpu, accelerated=True)
        rep_cuda = verify_csv_directories_parity(out_stock, out_cuda)
        assert rep_cuda["passed"], f"CUDA ({target_gpu}) parity failed: {rep_cuda}"
        # GPU kernels reproduce the CPU path's arithmetic exactly: CUDA output must equal CPU output bit for bit
        rep_gpu_cpu = verify_csv_directories_parity(out_cpu, out_cuda, abs_tol=0.0, rel_tol=0.0)
        assert rep_gpu_cpu["passed"] and rep_gpu_cpu["total_failed_columns"] == 0, f"CUDA != CPU: {rep_gpu_cpu}"

        # 4. Also verify zero-WSL Windows-style in-container Docker `--gpus all` + `--shm-size` CUDA RPC mode
        if _docker_gpus_usable():
            out_incontainer = tmp_path / "out_cuda_incontainer"
            prev_env = os.environ.get("CP_FAST_IN_CONTAINER_GPU")
            os.environ["CP_FAST_IN_CONTAINER_GPU"] = "1"
            try:
                res_ic = cellprofiler_fast.run(
                    cppipe=BUNDLED_ANALYSIS_5CH,
                    load_data=analysis_ld_csv,
                    output_dir=out_incontainer,
                    workers=1,
                    device=target_gpu,
                )
            finally:
                if prev_env is None:
                    os.environ.pop("CP_FAST_IN_CONTAINER_GPU", None)
                else:
                    os.environ["CP_FAST_IN_CONTAINER_GPU"] = prev_env
            assert res_ic["gpu_rpc_mode"] == "in-container"
            assert res_ic["gpu_rpc"] is not None
            assert sum(int(v) for v in res_ic["gpu_rpc"]["op_counts"].values()) > 0
            rep_ic = verify_csv_directories_parity(out_stock, out_incontainer)
            assert rep_ic["passed"], f"In-container CUDA ({target_gpu}) parity failed: {rep_ic}"
            rep_ic_cpu = verify_csv_directories_parity(out_cpu, out_incontainer, abs_tol=0.0, rel_tol=0.0)
            assert rep_ic_cpu["passed"] and rep_ic_cpu["total_failed_columns"] == 0, f"In-container CUDA != CPU: {rep_ic_cpu}"
