"""Drop-in C99, in-RAM HDF5, and optional CUDA accelerator for CellProfiler 4.2.8.

Uses PEP 562 lazy attribute loading so container-side imports of `cellprofiler_fast.kernels.*`
inside `cellprofiler/cellprofiler:4.2.8` never import host-only packages (`pandas`, `pyarrow`).
"""
from __future__ import annotations

from typing import Any

__version__ = "0.2.0"

__all__ = [
    "__version__",
    "CP_DOCKER_IMAGE",
    "RunResult",
    "build_load_data_csvs",
    "discover_plate_images",
    "ensure_cp_accel_so",
    "fast_correlation_threshold",
    "fast_correlation_threshold_exclude",
    "managed_cuda_rpc_server",
    "prepare_runtime_cppipe",
    "pycytominer",
    "resolve_container_backend",
    "run",
    "run_analysis",
    "run_illumination",
    "run_plate",
    "run_public_jump_benchmark",
    "verify_csv_directories_parity",
]


def __getattr__(name: str) -> Any:
    if name == "verify_csv_directories_parity":
        from .parity import verify_csv_directories_parity
        return verify_csv_directories_parity
    if name in ("build_load_data_csvs", "discover_plate_images"):
        from . import discovery
        return getattr(discovery, name)
    if name == "run_public_jump_benchmark":
        from .benchmark_suite import run_public_jump_benchmark
        return run_public_jump_benchmark
    if name == "pycytominer":
        from . import pycytominer as _pycytominer_mod
        return _pycytominer_mod
    if name in ("fast_correlation_threshold", "fast_correlation_threshold_exclude"):
        from . import pycytominer_fast
        return getattr(pycytominer_fast, name)
    if name in (
        "CP_DOCKER_IMAGE",
        "RunResult",
        "ensure_cp_accel_so",
        "managed_cuda_rpc_server",
        "prepare_runtime_cppipe",
        "resolve_container_backend",
        "run",
        "run_analysis",
        "run_illumination",
        "run_plate",
    ):
        from . import runner
        return getattr(runner, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
