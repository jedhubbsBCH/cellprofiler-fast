"""Built-in public Broad JUMP-CP (`cpg0002`) benchmark & parity suite (`cp4-fast benchmark`).

Benchmarks BOTH the zero-GPU accelerated CPU fallback (`--gpu cpu`, C99 + in-RAM HDF5) and
available NVIDIA CUDA GPUs (`--gpu cuda:N`)—plus optional unpatched Stock `cellprofiler:4.2.8`—on
real 5-channel 16-bit Opera Phenix TIFFs streamed from `s3://cellpainting-gallery` over HTTPS.
"""
from __future__ import annotations

import concurrent.futures as cf
import json
import os
from pathlib import Path
import tempfile
import time
import urllib.request
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from .parity import verify_csv_directories_parity
from .runner import PKG_DIR, resolve_gpu_device, run_analysis, run_illumination

S3_HTTPS_ROOT = "https://cellpainting-gallery.s3.amazonaws.com"
LOAD_DATA_URL = (
    f"{S3_HTTPS_ROOT}/cpg0002-jump-scope/source_4/workspace/load_data_csv/"
    "2020_11_16_Scope1_PE/CPBroadPhenixC1PlaneP1/load_data_with_illum.csv"
)

BUNDLED_PIPELINES_DIR = PKG_DIR / "pipelines"
BUNDLED_ILLUM_5CH = BUNDLED_PIPELINES_DIR / "jump_cpg0002_illum_5ch.cppipe"
BUNDLED_ANALYSIS_5CH = BUNDLED_PIPELINES_DIR / "jump_cpg0002_analysis_5ch.cppipe"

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
            req = urllib.request.Request(url, headers={"User-Agent": "cellprofiler-fast-benchmark/0.1"})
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

    remote_df = pd.read_csv(manifest_csv, dtype=str, keep_default_na=False)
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


def format_benchmark_markdown_table(receipt: Dict[str, Any]) -> str:
    """Format a clean human-readable benchmark & parity summary table with matched timing boundaries."""
    runs = receipt["runs"]
    parity = receipt.get("parity", {})
    base_key = "stock_cp428" if "stock_cp428" in runs else "cpu_c99"
    base_ana = float(runs[base_key]["analysis_wall_seconds"])
    base_tot = float(runs[base_key]["total_wall_seconds"])
    base_label = "vs Stock" if base_key == "stock_cp428" else "vs CPU-C99"

    lines = [
        "",
        f"=== cellprofiler-fast Public JUMP-CP Benchmark ({receipt['n_fovs']} FOVs) ===",
        f"{'Tier / Backend':<22} {'Analysis (s)':>13} {'Total E2E (s)':>14} {('Analysis ' + base_label):>18} {('Total E2E ' + base_label):>19} {'Parity (Failed Cols)':>22}",
        "-" * 114,
    ]
    for key, rec in runs.items():
        wall_a = float(rec["analysis_wall_seconds"])
        wall_t = float(rec["total_wall_seconds"])
        sp_a = base_ana / max(wall_a, 1e-6)
        sp_t = base_tot / max(wall_t, 1e-6)
        if key in parity:
            p = parity[key]
            p_str = f"{'PASS' if p['passed'] else 'FAIL'} ({p['total_failed_columns']}/{p['total_numeric_columns']})"
        else:
            p_str = "REFERENCE"
        lines.append(f"{key:<22} {wall_a:>13.2f} {wall_t:>14.2f} {sp_a:>17.2f}x {sp_t:>18.2f}x {p_str:>22}")
    lines.append("-" * 114)
    if receipt.get("illumination") and "speedup_vs_stock" in receipt["illumination"]:
        ill = receipt["illumination"]
        lines.append(
            f"Illumination (5-ch .npy): stock={ill['stock_wall_seconds']:.2f}s -> "
            f"cp4-fast={ill['accel_wall_seconds']:.2f}s ({ill['speedup_vs_stock']:.2f}x, "
            f"bit_exact={ill['all_bit_exact']})"
        )
    lines.append("")
    return "\n".join(lines)


def run_public_jump_benchmark(
    *,
    n_fovs: int = 16,
    workers: str = "auto",
    gpus: str = "auto",
    skip_stock: bool = False,
    skip_illum_check: bool = False,
    disable_image_quality: bool = False,
    cache_dir: Optional[Path] = None,
    json_out: Optional[Path] = None,
) -> Dict[str, Any]:
    """Execute public JUMP-CP benchmark across Stock (optional), Accelerated CPU (`--gpu cpu`), and CUDA."""
    eff_cache = (
        Path(cache_dir).resolve()
        if cache_dir is not None
        else Path(tempfile.gettempdir()) / "cp4_fast_jump_cpg0002_cache"
    )
    illum_ld_csv, analysis_ld_csv, actual_fovs = stage_public_jump_fovs(eff_cache, n_fovs)
    work_root = eff_cache / f"runs_{actual_fovs}fov"
    work_root.mkdir(parents=True, exist_ok=True)

    illum_report: Optional[Dict[str, Any]] = None
    if not skip_illum_check:
        out_ill_acc = work_root / "illum_accel"
        res_ill_acc = run_illumination(
            BUNDLED_ILLUM_5CH, illum_ld_csv, out_ill_acc, workers=workers, accelerated=True
        )
        if not skip_stock and actual_fovs <= 48:
            out_ill_ref = work_root / "illum_stock"
            res_ill_ref = run_illumination(
                BUNDLED_ILLUM_5CH, illum_ld_csv, out_ill_ref, workers=workers, accelerated=False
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

    if not skip_stock:
        ref_out_dir = work_root / "analysis_stock"
        runs["stock_cp428"] = run_analysis(
            BUNDLED_ANALYSIS_5CH,
            analysis_ld_csv,
            ref_out_dir,
            workers=workers,
            accelerated=False,
            disable_image_quality=disable_image_quality,
        )

    # Always benchmark the accelerated pure-CPU C99 + in-RAM HDF5 tier (`--gpu cpu`)
    cpu_out_dir = work_root / "analysis_cpu_c99"
    runs["cpu_c99"] = run_analysis(
        BUNDLED_ANALYSIS_5CH,
        analysis_ld_csv,
        cpu_out_dir,
        workers=workers,
        gpu="cpu",
        accelerated=True,
        disable_image_quality=disable_image_quality,
    )
    if ref_out_dir is None:
        ref_out_dir = cpu_out_dir

    gpu_targets: List[str] = []
    for tok in [t.strip() for t in gpus.split(",") if t.strip()]:
        resolved = resolve_gpu_device(tok)
        if resolved != "cpu" and resolved not in gpu_targets:
            gpu_targets.append(resolved)

    for gdev in gpu_targets:
        tag = f"gpu_{gdev.replace(':', '_')}"
        g_out_dir = work_root / f"analysis_{tag}"
        runs[tag] = run_analysis(
            BUNDLED_ANALYSIS_5CH,
            analysis_ld_csv,
            g_out_dir,
            workers=workers,
            gpu=gdev,
            accelerated=True,
            disable_image_quality=disable_image_quality,
        )

    parity_reports: Dict[str, Any] = {}
    for run_key in runs:
        if run_key == "stock_cp428" or (skip_stock and run_key == "cpu_c99"):
            continue
        test_dir = work_root / ("analysis_cpu_c99" if run_key == "cpu_c99" else f"analysis_{run_key}")
        assert ref_out_dir is not None
        parity_reports[run_key] = verify_csv_directories_parity(ref_out_dir, test_dir)

    stock_sec = runs["stock_cp428"]["analysis_wall_seconds"] if "stock_cp428" in runs else None
    stock_tot_sec = runs["stock_cp428"]["total_wall_seconds"] if "stock_cp428" in runs else None
    speedups: Dict[str, float] = {}
    speedups_total: Dict[str, float] = {}
    if stock_sec is not None and stock_tot_sec is not None:
        for k, r in runs.items():
            speedups[k] = round(float(stock_sec) / max(float(r["analysis_wall_seconds"]), 1e-6), 2)
            speedups_total[k] = round(float(stock_tot_sec) / max(float(r["total_wall_seconds"]), 1e-6), 2)

    final_receipt = {
        "dataset": "Broad Institute JUMP-CP cpg0002-jump-scope (CPBroadPhenixC1PlaneP1, 5-ch 1080x1080 uint16)",
        "source_s3_url": LOAD_DATA_URL,
        "n_fovs": actual_fovs,
        "disable_image_quality": bool(disable_image_quality),
        "illumination": illum_report,
        "speedup_vs_stock_analysis": speedups,
        "speedup_vs_stock_total_e2e": speedups_total,
        "runs": runs,
        "parity": parity_reports,
    }
    if json_out is not None:
        json_out = Path(json_out).resolve()
        json_out.parent.mkdir(parents=True, exist_ok=True)
        json_out.write_text(json.dumps(final_receipt, indent=2), encoding="utf-8")

    print(format_benchmark_markdown_table(final_receipt), flush=True)
    for k, rep in parity_reports.items():
        if not rep["passed"]:
            raise RuntimeError(f"Parity check failed for {k}: {rep}")
    return final_receipt
