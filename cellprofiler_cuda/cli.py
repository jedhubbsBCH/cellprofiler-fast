"""Command-line interface (`cp4-cuda` / `cellprofiler-cuda`) for CellProfiler 4.2.8 acceleration."""
from __future__ import annotations

import argparse
from dataclasses import asdict
import json
from pathlib import Path
import shutil
import subprocess
import sys
from typing import List, Optional

from . import __version__
from .parity import verify_csv_directories_parity
from .runner import (
    CP_DOCKER_IMAGE,
    ensure_cp_accel_so,
    resolve_gpu_device,
    run_analysis,
    run_illumination,
)
from .runtime_resources import compute_worker_budget


def _cmd_info() -> int:
    budget = compute_worker_budget()
    auto_gpu = resolve_gpu_device("auto")
    gpus: List[dict] = []
    if shutil.which("nvidia-smi"):
        proc = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=index,name,compute_cap,memory.total,memory.free",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        if proc.returncode == 0:
            from .kernels.gpu_rpc_server import recommend_streams_for_vram
            for ln in proc.stdout.strip().splitlines():
                parts = [p.strip() for p in ln.split(",")]
                if len(parts) >= 5:
                    free_mib = float(parts[4])
                    gpus.append(
                        {
                            "device": f"cuda:{parts[0]}",
                            "name": parts[1],
                            "compute_cap": parts[2],
                            "total_vram_mib": float(parts[3]),
                            "free_vram_mib": free_mib,
                            "auto_cuda_streams": recommend_streams_for_vram(free_mib, 0),
                        }
                    )
    nvcc_info = None
    try:
        from .kernels.gpu_rpc_server import detect_nvcc_gencodes, find_nvcc
        nvcc_bin = find_nvcc()
        nvcc_info = {"nvcc": nvcc_bin, "gencodes": detect_nvcc_gencodes(nvcc_bin)}
    except FileNotFoundError:
        nvcc_info = None

    payload = {
        "version": __version__,
        "docker_image": CP_DOCKER_IMAGE,
        "default_backend": auto_gpu,
        "nvcc": nvcc_info,
        "gpus": gpus,
        "worker_budget": asdict(budget),
    }
    print(json.dumps(payload, indent=2))
    return 0


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        prog="cp4-cuda",
        description="Drop-in CUDA + C99 + pure-RAM HDF5 accelerator for CellProfiler 4.2.8 (.cppipe pipelines).",
    )
    parser.add_argument("--version", action="version", version=f"cellprofiler-cuda {__version__}")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_run = sub.add_parser("run", help="Run a CellProfiler 4.2.8 analysis .cppipe pipeline on a LoadData CSV.")
    p_run.add_argument("--cppipe", type=Path, required=True, help="Path to CellProfiler .cppipe pipeline")
    p_run.add_argument("--load-data", type=Path, required=True, help="Path to LoadData CSV")
    p_run.add_argument("--output-dir", type=Path, required=True, help="Output directory for merged CSV/Parquet tables")
    p_run.add_argument("--workers", type=str, default="auto", help="Worker processes ('auto' or integer)")
    p_run.add_argument("--gpu", type=str, default="auto", help="'auto', 'cuda:0', 'cuda:1', or 'cpu' (pure C99)")
    p_run.add_argument("--streams", type=int, default=0, help="Concurrent CUDA streams (0 = auto-scale from free VRAM)")
    p_run.add_argument("--parquet", action="store_true", help="Also write Zstandard-compressed .parquet tables")
    p_run.add_argument("--no-merge", action="store_true", help="Keep raw per-worker shard directories without merging")
    p_run.add_argument("--keep-outlines", action="store_true", help="Keep OverlayOutlines / outline PNG SaveImages enabled")
    p_run.add_argument("--disable-image-quality", action="store_true", help="Disable MeasureImageQuality modules")
    p_run.add_argument("--stock", action="store_true", help="Run unpatched stock CellProfiler 4.2.8 shards for baseline comparison")

    p_ill = sub.add_parser("illum", help="Run multi-core map-reduce CellProfiler 4.2.8 illumination calculation.")
    p_ill.add_argument("--cppipe", type=Path, required=True, help="Path to illumination .cppipe pipeline")
    p_ill.add_argument("--load-data", type=Path, required=True, help="Path to illumination LoadData CSV")
    p_ill.add_argument("--output-dir", type=Path, required=True, help="Output directory for .npy illumination functions")
    p_ill.add_argument("--channels", type=str, default="auto", help="Comma-separated channel names or 'auto'")
    p_ill.add_argument("--workers", type=str, default="auto", help="Worker processes ('auto' or integer)")
    p_ill.add_argument("--stock", action="store_true", help="Run unpatched stock CellProfiler 4.2.8")

    p_par = sub.add_parser("verify-parity", help="Verify numerical parity between stock and accelerated CSV directories.")
    p_par.add_argument("--ref-dir", type=Path, required=True, help="Reference (stock CellProfiler) CSV output directory")
    p_par.add_argument("--test-dir", type=Path, required=True, help="Test (accelerated) CSV output directory")
    p_par.add_argument("--abs-tol", type=float, default=1e-4, help="Absolute difference tolerance (default: 1e-4)")
    p_par.add_argument("--rel-tol", type=float, default=1e-4, help="Relative difference tolerance (default: 1e-4)")
    p_par.add_argument("--json-out", type=Path, default=None, help="Optional JSON parity receipt output path")

    p_cmp = sub.add_parser("compile", help="Pre-compile C99 container library and multi-arch CUDA fatbinary.")
    p_cmp.add_argument("--force", action="store_true", help="Force recompilation even if .so files are up-to-date")
    p_cmp.add_argument("--cpu-only", action="store_true", help="Compile only C99 container kernels (skip nvcc)")

    sub.add_parser("info", help="Display detected CPU/RAM worker budget, NVIDIA GPUs, and nvcc targets.")

    args = parser.parse_args(argv)
    if args.cmd == "info":
        return _cmd_info()

    if args.cmd == "compile":
        c_so = ensure_cp_accel_so(force=args.force)
        out = {"c99_so": str(c_so)}
        if not args.cpu_only:
            from .kernels.gpu_rpc_server import ensure_cuda_so
            cu_so = ensure_cuda_so(force=args.force)
            out["cuda_so"] = str(cu_so)
        print(json.dumps(out, indent=2))
        return 0

    if args.cmd == "illum":
        res = run_illumination(
            cppipe=args.cppipe,
            load_data_csv=args.load_data,
            output_dir=args.output_dir,
            channels=args.channels,
            workers=args.workers,
            accelerated=not args.stock,
        )
        print(json.dumps(res, indent=2))
        return 0

    if args.cmd == "run":
        receipt = run_analysis(
            cppipe=args.cppipe,
            load_data_csv=args.load_data,
            output_dir=args.output_dir,
            workers=args.workers,
            gpu=args.gpu,
            streams=args.streams,
            accelerated=not args.stock,
            merge_csv=not args.no_merge,
            write_parquet=args.parquet,
            disable_outlines=not args.keep_outlines,
            disable_image_quality=args.disable_image_quality,
        )
        print(
            json.dumps(
                {
                    "backend": receipt["backend"],
                    "n_fovs": receipt["n_fovs"],
                    "n_workers": receipt["n_workers"],
                    "analysis_wall_seconds": receipt["analysis_wall_seconds"],
                    "total_wall_seconds": receipt["total_wall_seconds"],
                    "fov_per_second": receipt["fov_per_second"],
                    "receipt_path": str(Path(args.output_dir).resolve() / "cp4_cuda_receipt.json"),
                },
                indent=2,
            )
        )
        return 0

    if args.cmd == "verify-parity":
        report = verify_csv_directories_parity(
            ref_dir=args.ref_dir,
            test_dir=args.test_dir,
            abs_tol=args.abs_tol,
            rel_tol=args.rel_tol,
        )
        if args.json_out is not None:
            args.json_out.parent.mkdir(parents=True, exist_ok=True)
            args.json_out.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(json.dumps(report, indent=2))
        return 0 if report["passed"] else 1

    return 1


if __name__ == "__main__":
    sys.exit(main())
