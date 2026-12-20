#!/usr/bin/env python3
"""Reproducible 1-command public Broad JUMP-CP (`cpg0002-jump-scope`) parity & speedup benchmark.

Downloads unmodified 5-channel 16-bit Opera Phenix TIFFs directly from the public AWS Open Data
Cell Painting Gallery (`https://cellpainting-gallery.s3.amazonaws.com`, zero credentials required),
executes Stock `cellprofiler/cellprofiler:4.2.8` vs `cellprofiler-cuda` (`cpu` and `cuda`),
and verifies numerical parity across `Image.csv`, `Cells.csv`, `Nuclei.csv`, and `Cytoplasm.csv`.
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import csv
import hashlib
import io
import json
import os
from pathlib import Path
import time
import urllib.request
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd

from cellprofiler_cuda.parity import verify_csv_directories_parity
from cellprofiler_cuda.runner import resolve_gpu_device, run_analysis, run_illumination

S3_HTTPS_ROOT = "https://cellpainting-gallery.s3.amazonaws.com"
LOAD_DATA_URL = (
    f"{S3_HTTPS_ROOT}/cpg0002-jump-scope/source_4/workspace/load_data_csv/"
    "2020_11_16_Scope1_PE/CPBroadPhenixC1PlaneP1/load_data_with_illum.csv"
)

BENCH_DIR = Path(__file__).resolve().parent
ILLUM_CPPIPE = BENCH_DIR / "pipelines" / "jump_cpg0002_illum_5ch.cppipe"
ANALYSIS_CPPIPE = BENCH_DIR / "pipelines" / "jump_cpg0002_analysis_5ch.cppipe"

ORIG_ROLES = ("DNA", "ER", "RNA", "WGPhalloidin", "Mito")
ILLUM_CH_MAP = {
    "DNA": "DNA",
    "ER": "ER",
    "RNA": "RNA",
    "AGP": "WGPhalloidin",
    "Mito": "Mito",
}


def _s3_uri_to_https(s3_uri: str) -> str:
    prefix = "s3://cellpainting-gallery/"
    if not s3_uri.startswith(prefix):
        raise ValueError(f"Unexpected S3 URI: {s3_uri}")
    return f"{S3_HTTPS_ROOT}/{s3_uri[len(prefix):]}"


def _download_one(task: Tuple[str, str]) -> Tuple[str, int]:
    url, dst_s = task
    dst = Path(dst_s)
    if dst.is_file() and dst.stat().st_size > 0:
        return dst.name, 0
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_suffix(dst.suffix + f".part.{os.getpid()}")
    for attempt in range(4):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "cellprofiler-cuda-benchmark/0.1"})
            with urllib.request.urlopen(req, timeout=45) as resp:
                data = resp.read()
            tmp.write_bytes(data)
            tmp.replace(dst)
            return dst.name, len(data)
        except Exception:
            tmp.unlink(missing_ok=True)
            if attempt == 3:
                raise
            time.sleep(0.5 * (attempt + 1))
    return dst.name, 0


def stage_public_jump_fovs(cache_dir: Path, n_fovs: int, dl_workers: int = 32) -> Tuple[Path, Path, int]:
    """Download `n_fovs` stratified FOVs + Broad illumination arrays from public JUMP-CP cpg0002."""
    cache_dir = Path(cache_dir).resolve()
    images_dir = cache_dir / "Images"
    broad_illum_dir = cache_dir / "BroadIllum"
    images_dir.mkdir(parents=True, exist_ok=True)
    broad_illum_dir.mkdir(parents=True, exist_ok=True)

    manifest_csv = cache_dir / "cpg0002_load_data_with_illum_remote.csv"
    if not manifest_csv.is_file():
        with urllib.request.urlopen(LOAD_DATA_URL, timeout=45) as resp:
            manifest_csv.write_bytes(resp.read())

    remote_df = pd.read_csv(manifest_csv)
    # Deterministic stride across the 384-well plate so multi-FOV benchmarks span interior & edge wells
    if n_fovs >= len(remote_df):
        sel_df = remote_df.copy().reset_index(drop=True)
    else:
        idxs = np.linspace(0, len(remote_df) - 1, num=n_fovs, dtype=int)
        sel_df = remote_df.iloc[idxs].copy().reset_index(drop=True)

    dl_tasks: Dict[str, Tuple[str, str]] = {}
    for _, row in sel_df.iterrows():
        for role in ORIG_ROLES:
            uri = str(row[f"URL_Orig{role}"])
            fname = uri.rsplit("/", 1)[-1]
            dl_tasks[str(images_dir / fname)] = (_s3_uri_to_https(uri), str(images_dir / fname))
            i_uri = str(row[f"URL_Illum{role}"])
            i_fname = i_uri.rsplit("/", 1)[-1]
            dl_tasks[str(broad_illum_dir / i_fname)] = (_s3_uri_to_https(i_uri), str(broad_illum_dir / i_fname))

    t0 = time.perf_counter()
    new_bytes = 0
    with cf.ThreadPoolExecutor(max_workers=min(max(1, dl_workers), len(dl_tasks))) as pool:
        for _, nb in pool.map(_download_one, list(dl_tasks.values())):
            new_bytes += nb
    dt = time.perf_counter() - t0
    if new_bytes > 0:
        print(
            f"[jump-s3] Downloaded {new_bytes / (1024**2):.1f} MiB from s3://cellpainting-gallery in {dt:.1f}s",
            flush=True,
        )

    # Write local LoadData CSVs for illumination and analysis
    illum_rows: List[Dict[str, Any]] = []
    analysis_rows: List[Dict[str, Any]] = []
    for _, row in sel_df.iterrows():
        plate = str(row["Metadata_Plate"])
        well = str(row["Metadata_Well"])
        site = int(row["Metadata_Site"])
        ir: Dict[str, Any] = {"Metadata_Plate": plate, "Metadata_Well": well, "Metadata_Site": site}
        ar: Dict[str, Any] = {"Metadata_Plate": plate, "Metadata_Well": well, "Metadata_Site": site}
        for illum_ch, analysis_ch in ILLUM_CH_MAP.items():
            fname = str(row[f"URL_Orig{analysis_ch}"]).rsplit("/", 1)[-1]
            ir[f"PathName_Orig{illum_ch}"] = str(images_dir)
            ir[f"FileName_Orig{illum_ch}"] = fname
            ar[f"PathName_Orig{analysis_ch}"] = str(images_dir)
            ar[f"FileName_Orig{analysis_ch}"] = fname
            i_fname = str(row[f"URL_Illum{analysis_ch}"]).rsplit("/", 1)[-1]
            ar[f"PathName_Illum{analysis_ch}"] = str(broad_illum_dir)
            ar[f"FileName_Illum{analysis_ch}"] = i_fname
        illum_rows.append(ir)
        analysis_rows.append(ar)

    illum_ld_csv = cache_dir / f"load_data_illum_{len(sel_df)}fov.csv"
    analysis_ld_csv = cache_dir / f"load_data_analysis_{len(sel_df)}fov.csv"
    pd.DataFrame(illum_rows).to_csv(illum_ld_csv, index=False)
    pd.DataFrame(analysis_rows).to_csv(analysis_ld_csv, index=False)
    return illum_ld_csv, analysis_ld_csv, len(sel_df)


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

    illum_ld_csv, analysis_ld_csv, n_fovs = stage_public_jump_fovs(args.cache_dir, args.n_fovs)
    work_root = args.cache_dir / f"runs_{n_fovs}fov"
    work_root.mkdir(parents=True, exist_ok=True)

    illum_report: Optional[Dict[str, Any]] = None
    if not args.skip_illum_check:
        out_ill_acc = work_root / "illum_accel"
        res_ill_acc = run_illumination(
            ILLUM_CPPIPE, illum_ld_csv, out_ill_acc, workers=args.workers, accelerated=True
        )
        if not args.skip_stock and n_fovs <= 48:
            out_ill_ref = work_root / "illum_stock"
            res_ill_ref = run_illumination(
                ILLUM_CPPIPE, illum_ld_csv, out_ill_ref, workers=args.workers, accelerated=False
            )
            max_illum_diffs: Dict[str, float] = {}
            for npy_name in res_ill_acc["outputs"]:
                a = np.load(out_ill_acc / npy_name)
                b = np.load(out_ill_ref / npy_name)
                max_illum_diffs[npy_name] = float(np.max(np.abs(a - b)))
            illum_report = {
                "stock_wall_seconds": res_ill_ref["wall_seconds"],
                "accel_wall_seconds": res_ill_acc["wall_seconds"],
                "speedup_vs_stock": round(res_ill_ref["wall_seconds"] / max(res_ill_acc["wall_seconds"], 1e-6), 2),
                "max_abs_diff_by_channel": max_illum_diffs,
                "all_bit_exact": all(v == 0.0 for v in max_illum_diffs.values()),
            }
        else:
            illum_report = {"accel_wall_seconds": res_ill_acc["wall_seconds"], "outputs": res_ill_acc["outputs"]}

    runs: Dict[str, Any] = {}
    ref_out_dir: Optional[Path] = None

    if not args.skip_stock:
        ref_out_dir = work_root / "analysis_stock"
        runs["stock_cp428"] = run_analysis(
            ANALYSIS_CPPIPE,
            analysis_ld_csv,
            ref_out_dir,
            workers=args.workers,
            accelerated=False,
            disable_image_quality=args.disable_image_quality,
        )

    cpu_out_dir = work_root / "analysis_cpu_c99"
    runs["cpu_c99"] = run_analysis(
        ANALYSIS_CPPIPE,
        analysis_ld_csv,
        cpu_out_dir,
        workers=args.workers,
        gpu="cpu",
        accelerated=True,
        disable_image_quality=args.disable_image_quality,
    )
    if ref_out_dir is None:
        ref_out_dir = cpu_out_dir

    gpu_targets: List[str] = []
    for tok in [t.strip() for t in args.gpus.split(",") if t.strip()]:
        resolved = resolve_gpu_device(tok)
        if resolved != "cpu" and resolved not in gpu_targets:
            gpu_targets.append(resolved)

    for gdev in gpu_targets:
        tag = f"gpu_{gdev.replace(':', '_')}"
        g_out_dir = work_root / f"analysis_{tag}"
        runs[tag] = run_analysis(
            ANALYSIS_CPPIPE,
            analysis_ld_csv,
            g_out_dir,
            workers=args.workers,
            gpu=gdev,
            accelerated=True,
            disable_image_quality=args.disable_image_quality,
        )

    parity_reports: Dict[str, Any] = {}
    for run_key, rec in runs.items():
        if run_key == "stock_cp428" or (args.skip_stock and run_key == "cpu_c99"):
            continue
        test_dir = work_root / (
            "analysis_cpu_c99" if run_key == "cpu_c99" else f"analysis_{run_key}"
        )
        assert ref_out_dir is not None
        parity_reports[run_key] = verify_csv_directories_parity(ref_out_dir, test_dir)

    stock_sec = runs["stock_cp428"]["analysis_wall_seconds"] if "stock_cp428" in runs else None
    speedups: Dict[str, float] = {}
    if stock_sec is not None:
        for k, r in runs.items():
            speedups[k] = round(float(stock_sec) / max(float(r["analysis_wall_seconds"]), 1e-6), 2)

    final_receipt = {
        "dataset": "Broad Institute JUMP-CP cpg0002-jump-scope (CPBroadPhenixC1PlaneP1, 5-ch 1080x1080 uint16)",
        "source_s3_url": LOAD_DATA_URL,
        "n_fovs": n_fovs,
        "disable_image_quality": bool(args.disable_image_quality),
        "illumination": illum_report,
        "speedup_vs_stock_analysis": speedups,
        "runs": runs,
        "parity": parity_reports,
    }
    args.json_out.parent.mkdir(parents=True, exist_ok=True)
    args.json_out.write_text(json.dumps(final_receipt, indent=2), encoding="utf-8")
    print(json.dumps({"json_out": str(args.json_out), "speedups": speedups, "parity": {k: v["passed"] for k, v in parity_reports.items()}}, indent=2))
    for k, rep in parity_reports.items():
        if not rep["passed"]:
            raise SystemExit(f"Parity check failed for {k}: {rep}")


if __name__ == "__main__":
    main()
