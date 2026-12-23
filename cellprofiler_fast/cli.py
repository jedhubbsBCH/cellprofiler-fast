"""Command-line interface (`cp4-fast` / `cellprofiler-fast`) for CellProfiler 4.2.8 acceleration."""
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
from .discovery import build_load_data_csvs
from .parity import verify_csv_directories_parity
from .runner import (
    CP_DOCKER_IMAGE,
    ensure_cp_accel_so,
    has_usable_prebuilt_c99_dll,
    has_usable_prebuilt_c99_so,
    resolve_container_backend,
    resolve_gpu_device,
    run_analysis,
    run_illumination,
    run_plate,
)
from .runtime_resources import compute_worker_budget, find_nvidia_smi, is_windows


def _cmd_info() -> int:
    budget = compute_worker_budget()
    auto_gpu = resolve_gpu_device("auto")
    gpus: List[dict] = []
    smi_bin = find_nvidia_smi()
    if smi_bin:
        proc = subprocess.run(
            [
                smi_bin,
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
    from .kernels.gpu_rpc_server import has_usable_prebuilt_cuda_so
    try:
        runtime_kind, runtime_bin = resolve_container_backend("auto")
    except RuntimeError:
        runtime_kind, runtime_bin = "none", None

    payload = {
        "version": __version__,
        "docker_image": CP_DOCKER_IMAGE,
        "container_backend": {"kind": runtime_kind, "binary": runtime_bin},
        "default_backend": auto_gpu,
        "prebuilt_c99_ready": has_usable_prebuilt_c99_so(),
        "prebuilt_c99_win_dll_ready": has_usable_prebuilt_c99_dll(),
        "prebuilt_cuda_fatbinary_ready": has_usable_prebuilt_cuda_so(for_container=is_windows()),
        "cpu_fallback_ready": True,
        "bundled_presets": ["jump-5ch"],
        "nvcc": nvcc_info,
        "gpus": gpus,
        "worker_budget": asdict(budget),
    }
    print(json.dumps(payload, indent=2))
    return 0


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        prog="cp4-fast",
        description="Drop-in CUDA + C99 + pure-RAM HDF5 accelerator for CellProfiler 4.2.8 (.cppipe pipelines).",
    )
    parser.add_argument("--version", action="version", version=f"cellprofiler-fast {__version__}")
    sub = parser.add_subparsers(dest="cmd", required=True)

    # 1. Zero-CSV 1-command plate pipeline (`cp4-fast plate --input-dir ./Images --output-dir ./out`)
    p_plt = sub.add_parser(
        "plate",
        help="One-command raw TIFF folder -> illumination .npy -> single-cell CSV/Parquet (no LoadData CSV needed).",
    )
    p_plt.add_argument("--input-dir", type=Path, required=True, help="Microscope TIFF folder (Phenix, ImageXpress, Yokogawa, or generic)")
    p_plt.add_argument("--output-dir", type=Path, required=True, help="Output directory for illum/, CSVs, and Parquet tables")
    p_plt.add_argument("--illum-cppipe", type=str, default="jump-5ch", help="Illumination .cppipe path or preset ('jump-5ch')")
    p_plt.add_argument("--analysis-cppipe", type=str, default="jump-5ch", help="Analysis .cppipe path or preset ('jump-5ch')")
    p_plt.add_argument("--plate-id", type=str, default=None, help="Optional plate identifier override")
    p_plt.add_argument("--channel-map", type=str, default=None, help="Optional mapping, e.g. 'DNA=1,ER=2,RNA=3,AGP=4,Mito=5'")
    p_plt.add_argument("--workers", type=str, default="auto", help="Worker processes ('auto' or integer)")
    p_plt.add_argument("--gpu", type=str, default="auto", help="'auto', 'cuda:0', 'cuda:1', or 'cpu' (pure C99)")
    p_plt.add_argument("--backend", type=str, default="auto", help="Container runtime: 'auto', 'docker', 'apptainer', or 'local'")
    p_plt.add_argument("--streams", type=int, default=0, help="Concurrent CUDA streams (0 = auto-scale from free VRAM)")
    p_plt.add_argument("--no-parquet", action="store_true", help="Skip writing Zstandard .parquet single-cell tables")
    p_plt.add_argument("--keep-outlines", action="store_true", help="Keep OverlayOutlines / outline PNG SaveImages enabled")
    p_plt.add_argument("--disable-image-quality", action="store_true", help="Disable MeasureImageQuality modules")
    p_plt.add_argument("--allow-incomplete-fovs", action="store_true", help="Skip FOVs missing one or more channels instead of failing")
    p_plt.add_argument("--stock", action="store_true", help="Run unpatched stock CellProfiler 4.2.8")

    # 2. Run an existing `.cppipe` + `LoadData.csv`
    p_run = sub.add_parser("run", help="Run a CellProfiler 4.2.8 analysis .cppipe pipeline on a LoadData CSV.")
    p_run.add_argument("--cppipe", type=str, default="jump-5ch", help="Path to .cppipe pipeline or preset ('jump-5ch')")
    p_run.add_argument("--load-data", type=Path, required=True, help="Path to LoadData CSV")
    p_run.add_argument("--output-dir", type=Path, required=True, help="Output directory for merged CSV/Parquet tables")
    p_run.add_argument("--workers", type=str, default="auto", help="Worker processes ('auto' or integer)")
    p_run.add_argument("--gpu", type=str, default="auto", help="'auto', 'cuda:0', 'cuda:1', or 'cpu' (pure C99)")
    p_run.add_argument("--backend", type=str, default="auto", help="Container runtime: 'auto', 'docker', 'apptainer', or 'local'")
    p_run.add_argument("--streams", type=int, default=0, help="Concurrent CUDA streams (0 = auto-scale from free VRAM)")
    p_run.add_argument("--parquet", action="store_true", help="Also write Zstandard-compressed .parquet tables")
    p_run.add_argument("--no-merge", action="store_true", help="Keep raw per-worker shard directories without merging")
    p_run.add_argument("--keep-outlines", action="store_true", help="Keep OverlayOutlines / outline PNG SaveImages enabled")
    p_run.add_argument("--disable-image-quality", action="store_true", help="Disable MeasureImageQuality modules")
    p_run.add_argument("--stock", action="store_true", help="Run unpatched stock CellProfiler 4.2.8 shards for baseline comparison")

    # 3. Illumination map-reduce
    p_ill = sub.add_parser("illum", help="Run multi-core map-reduce CellProfiler 4.2.8 illumination calculation.")
    p_ill.add_argument("--cppipe", type=str, default="jump-5ch", help="Path to illumination .cppipe or preset ('jump-5ch')")
    p_ill.add_argument("--load-data", type=Path, required=True, help="Path to illumination LoadData CSV")
    p_ill.add_argument("--output-dir", type=Path, required=True, help="Output directory for .npy illumination functions")
    p_ill.add_argument("--channels", type=str, default="auto", help="Comma-separated channel names or 'auto'")
    p_ill.add_argument("--workers", type=str, default="auto", help="Worker processes ('auto' or integer)")
    p_ill.add_argument("--backend", type=str, default="auto", help="Container runtime: 'auto', 'docker', 'apptainer', or 'local'")
    p_ill.add_argument("--stock", action="store_true", help="Run unpatched stock CellProfiler 4.2.8")

    # 4. Auto-generate LoadData CSVs from a folder of TIFFs
    p_mld = sub.add_parser("make-load-data", help="Auto-generate CellProfiler LoadData CSVs from a raw TIFF directory.")
    p_mld.add_argument("--input-dir", type=Path, required=True, help="Microscope TIFF directory")
    p_mld.add_argument("--output-dir", type=Path, required=True, help="Directory to write load_data_illum.csv / load_data_with_illum.csv")
    p_mld.add_argument("--illum-dir", type=Path, default=None, help="Optional illumination .npy directory for load_data_with_illum.csv")
    p_mld.add_argument("--plate-id", type=str, default=None, help="Optional plate identifier override")
    p_mld.add_argument("--channel-map", type=str, default=None, help="Optional mapping, e.g. 'DNA=1,ER=2,RNA=3,AGP=4,Mito=5'")
    p_mld.add_argument("--allow-incomplete-fovs", action="store_true", help="Skip FOVs missing one or more channels instead of failing")
    p_mld.add_argument("--no-jump-alias", action="store_true", help="Keep AGP column named OrigAGP instead of JUMP OrigWGPhalloidin")

    # 5. Built-in public JUMP-CP benchmark (`--gpu cpu` + CUDA + optional Stock)
    p_ben = sub.add_parser(
        "benchmark",
        help="Run public Broad JUMP-CP S3 benchmark comparing Accelerated CPU (--gpu cpu), CUDA, and optional Stock CP 4.2.8.",
    )
    p_ben.add_argument("--n-fovs", type=int, default=16, help="Number of public JUMP-CP FOVs to benchmark (1..1152)")
    p_ben.add_argument("--workers", type=str, default="auto", help="Worker processes ('auto' or integer)")
    p_ben.add_argument("--gpus", type=str, default="auto", help="Comma-separated GPU backends (e.g. 'cuda:0,cuda:1')")
    p_ben.add_argument("--skip-stock", action="store_true", help="Skip slow stock CP 4.2.8 baseline (compare CUDA vs CPU-C99)")
    p_ben.add_argument("--skip-illum-check", action="store_true", help="Skip illumination bit-exactness check")
    p_ben.add_argument("--disable-image-quality", action="store_true", help="Disable MeasureImageQuality module")
    p_ben.add_argument("--cache-dir", type=Path, default=None, help="Optional cache directory for downloaded S3 TIFFs")
    p_ben.add_argument("--json-out", type=Path, default=None, help="Optional path to save JSON benchmark & parity receipt")

    # 6. Verify parity
    p_par = sub.add_parser("verify-parity", help="Verify numerical parity between stock and accelerated CSV directories.")
    p_par.add_argument("--ref-dir", type=Path, required=True, help="Reference (stock CellProfiler) CSV output directory")
    p_par.add_argument("--test-dir", type=Path, required=True, help="Test (accelerated) CSV output directory")
    p_par.add_argument("--abs-tol", type=float, default=1e-4, help="Absolute difference tolerance (default: 1e-4)")
    p_par.add_argument("--rel-tol", type=float, default=1e-4, help="Relative difference tolerance (default: 1e-4)")
    p_par.add_argument("--json-out", type=Path, default=None, help="Optional JSON parity receipt output path")

    # 7. Compile
    p_cmp = sub.add_parser("compile", help="Pre-compile C99 container library and multi-arch CUDA fatbinary.")
    p_cmp.add_argument("--force", action="store_true", help="Force recompilation even if .so files are up-to-date")
    p_cmp.add_argument("--cpu-only", action="store_true", help="Compile only C99 container kernels (skip nvcc)")
    p_cmp.add_argument("--backend", type=str, default="auto", help="Container runtime for C99 build: 'auto', 'docker', 'apptainer', or 'local'")

    # 8. Info
    sub.add_parser("info", help="Display detected CPU/RAM worker budget, NVIDIA GPUs, and nvcc targets.")

    # 9. Desktop GUI launcher
    sub.add_parser("gui", help="Launch the point-and-click desktop window (no command line needed).")

    args = parser.parse_args(argv)
    if args.cmd == "info":
        return _cmd_info()

    if args.cmd == "gui":
        from .gui import launch_gui
        return launch_gui()

    if args.cmd == "compile":
        c_so = ensure_cp_accel_so(force=args.force, backend=args.backend)
        out = {"c99_so": str(c_so)}
        if not args.cpu_only:
            from .kernels.gpu_rpc_server import ensure_cuda_so
            try:
                cu_so = ensure_cuda_so(force=args.force, for_container=is_windows())
                out["cuda_so"] = str(cu_so)
            except FileNotFoundError as exc:
                out["cuda_so"] = None
                out["note"] = str(exc)
        print(json.dumps(out, indent=2))
        return 0

    if args.cmd == "make-load-data":
        ill_csv, ana_csv, pid, roles, n_fovs = build_load_data_csvs(
            input_dir=args.input_dir,
            out_csv_dir=args.output_dir,
            illum_dir=args.illum_dir,
            plate_id=args.plate_id,
            channel_map_spec=args.channel_map,
            use_jump_wgphalloidin_alias=not args.no_jump_alias,
            allow_incomplete_fovs=args.allow_incomplete_fovs,
        )
        print(
            json.dumps(
                {
                    "plate_id": pid,
                    "channels": roles,
                    "n_fovs": n_fovs,
                    "load_data_illum_csv": str(ill_csv),
                    "load_data_with_illum_csv": str(ana_csv) if ana_csv else None,
                },
                indent=2,
            )
        )
        return 0

    if args.cmd == "plate":
        res = run_plate(
            input_dir=args.input_dir,
            output_dir=args.output_dir,
            illum_cppipe=args.illum_cppipe,
            analysis_cppipe=args.analysis_cppipe,
            plate_id=args.plate_id,
            channel_map=args.channel_map,
            workers=args.workers,
            gpu=args.gpu,
            backend=args.backend,
            streams=args.streams,
            accelerated=not args.stock,
            write_parquet=not args.no_parquet,
            disable_outlines=not args.keep_outlines,
            disable_image_quality=args.disable_image_quality,
            allow_incomplete_fovs=args.allow_incomplete_fovs,
        )
        print(
            json.dumps(
                {
                    "plate_id": res["plate_id"],
                    "n_fovs": res["n_fovs"],
                    "backend": res["analysis"]["backend"],
                    "illum_wall_seconds": res["illumination"]["wall_seconds"],
                    "analysis_wall_seconds": res["analysis"]["analysis_wall_seconds"],
                    "end_to_end_wall_seconds": res["end_to_end_wall_seconds"],
                    "receipt_path": str(Path(args.output_dir).resolve() / "cp4_fast_plate_receipt.json"),
                },
                indent=2,
            )
        )
        return 0

    if args.cmd == "illum":
        res = run_illumination(
            cppipe=args.cppipe,
            load_data_csv=args.load_data,
            output_dir=args.output_dir,
            channels=args.channels,
            workers=args.workers,
            accelerated=not args.stock,
            backend=args.backend,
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
            backend=args.backend,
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
                    "receipt_path": str(Path(args.output_dir).resolve() / "cp4_fast_receipt.json"),
                },
                indent=2,
            )
        )
        return 0

    if args.cmd == "benchmark":
        from .benchmark_suite import run_public_jump_benchmark
        run_public_jump_benchmark(
            n_fovs=args.n_fovs,
            workers=args.workers,
            gpus=args.gpus,
            skip_stock=args.skip_stock,
            skip_illum_check=args.skip_illum_check,
            disable_image_quality=args.disable_image_quality,
            cache_dir=args.cache_dir,
            json_out=args.json_out,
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
            args.json_out.parent.mkdir(mkdir=True, exist_ok=True) if False else args.json_out.parent.mkdir(parents=True, exist_ok=True)
            args.json_out.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(json.dumps(report, indent=2))
        return 0 if report["passed"] else 1

    return 1


if __name__ == "__main__":
    sys.exit(main())
