#!/usr/bin/env python3
"""Reproducible 1-command public Broad JUMP-CP (`cpg0002-jump-scope`) parity & speedup benchmark.

Thin wrapper around `cellprofiler_cuda.benchmark_suite` (`cp4-cuda benchmark`).
"""
from __future__ import annotations

import argparse
from pathlib import Path

from cellprofiler_cuda.benchmark_suite import (
    BUNDLED_ANALYSIS_5CH as ANALYSIS_CPPIPE,
    BUNDLED_ILLUM_5CH as ILLUM_CPPIPE,
    run_public_jump_benchmark,
    stage_public_jump_fovs,
)

BENCH_DIR = Path(__file__).resolve().parent

__all__ = [
    "ANALYSIS_CPPIPE",
    "ILLUM_CPPIPE",
    "run_public_jump_benchmark",
    "stage_public_jump_fovs",
]


def main() -> None:
    parser = argparse.ArgumentParser(description="Public Broad JUMP-CP (`cpg0002`) parity & speedup benchmark.")
    parser.add_argument("--n-fovs", type=int, default=16, help="Number of FOVs to benchmark (1..1152)")
    parser.add_argument("--workers", type=str, default="auto", help="Worker processes ('auto' or integer)")
    parser.add_argument("--gpus", type=str, default="auto", help="Comma-separated GPU backends (e.g. 'cuda:0,cuda:1')")
    parser.add_argument("--skip-stock", action="store_true", help="Skip stock CP 4.2.8 baseline (for large N runs)")
    parser.add_argument("--skip-illum-check", action="store_true", help="Skip illumination bit-exactness check")
    parser.add_argument("--disable-image-quality", action="store_true", help="Disable MeasureImageQuality module")
    parser.add_argument(
        "--cache-dir",
        type=Path,
        default=BENCH_DIR / ".cache" / "cpg0002_CPBroadPhenixC1PlaneP1",
        help="Local cache directory for downloaded public JUMP-CP S3 TIFFs",
    )
    parser.add_argument(
        "--json-out",
        type=Path,
        default=BENCH_DIR / "results" / "public_jump_cpg0002_benchmark.json",
        help="Path to write JSON benchmark & parity receipt",
    )
    args = parser.parse_args()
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


if __name__ == "__main__":
    main()
