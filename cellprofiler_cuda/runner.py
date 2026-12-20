"""Standalone CellProfiler 4.2.8 CUDA + C99 runner, .cppipe normalizer, shard merger, and telemetry."""
from __future__ import annotations

import codecs
import concurrent.futures as cf
import contextlib
import csv
import json
import os
from pathlib import Path
import platform
import re
import shutil
import subprocess
import sys
import threading
import time
from typing import Any, Dict, Iterable, Iterator, List, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.csv as pacsv
import pyarrow.parquet as pq
from PIL import Image as PILImage

from .runtime_resources import (
    compute_worker_budget,
    docker_user_flags,
    get_mp_context,
    is_windows,
    make_stage_dir,
    select_workers_for_plate,
    to_container_path,
    use_local_cellprofiler,
)

CP_DOCKER_IMAGE = os.environ.get("CP_CUDA_DOCKER_IMAGE", "cellprofiler/cellprofiler:4.2.8")
CP_LOCAL_PYTHON = Path(os.environ.get("CP_LOCAL_PYTHON", "/opt/venv/bin/python3"))
CP_LOCAL_BIN = Path(os.environ.get("CP_LOCAL_BIN", "/opt/venv/bin/cellprofiler"))

PKG_DIR = Path(__file__).resolve().parent
KERNELS_DIR = PKG_DIR / "kernels"
PIPELINES_DIR = PKG_DIR / "pipelines"
CP_ACCEL_SRC = KERNELS_DIR / "_cp_kernels.c"
CP_ACCEL_SO = KERNELS_DIR / "_cp_kernels_cp428.so"
CP_WORKER_POOL_SCRIPT = KERNELS_DIR / "cp_worker_pool.py"
CP_GPU_SERVER_SCRIPT = KERNELS_DIR / "gpu_rpc_server.py"

CONTAINER_PKG_ROOT = "/opt/cp4_cuda"
CONTAINER_PKG_MOUNT = f"{CONTAINER_PKG_ROOT}/cellprofiler_cuda"
CONTAINER_WORKER_POOL = f"{CONTAINER_PKG_MOUNT}/kernels/cp_worker_pool.py"
CONTAINER_SO_CACHE_DIR = "/opt/cp4_cuda_so_cache"

_DOCKER_IMAGE_VERIFIED = False


def resolve_cppipe_preset(spec: Union[str, Path], kind: str = "analysis") -> Path:
    """Resolve a bundled pipeline preset (`'jump-5ch'`) or user `.cppipe` path."""
    raw = str(spec).strip()
    if raw.lower() in ("jump-5ch", "jump", "cpg0002", "cpg0002-5ch"):
        fname = "jump_cpg0002_illum_5ch.cppipe" if kind == "illum" else "jump_cpg0002_analysis_5ch.cppipe"
        p = PIPELINES_DIR / fname
        if not p.is_file():
            raise FileNotFoundError(f"Bundled preset pipeline missing: {p}")
        return p
    p = Path(spec).resolve()
    if not p.is_file():
        raise FileNotFoundError(f"Pipeline .cppipe file not found: {p}")
    return p


def ensure_docker_image() -> None:
    """Verify `cellprofiler/cellprofiler:4.2.8` exists locally; auto-pull on first run if absent."""
    global _DOCKER_IMAGE_VERIFIED
    if _DOCKER_IMAGE_VERIFIED or use_local_cellprofiler():
        return
    if not shutil.which("docker"):
        raise RuntimeError(
            "Docker CLI (`docker`) not found on PATH. Install Docker Engine / Docker Desktop, "
            "or run directly inside a CellProfiler 4.2.8 environment."
        )
    chk = subprocess.run(
        ["docker", "image", "inspect", CP_DOCKER_IMAGE],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        check=False,
    )
    if chk.returncode != 0:
        print(f"[cp4-cuda] Pulling official {CP_DOCKER_IMAGE} Docker image (one-time setup)...", flush=True)
        pull = subprocess.run(["docker", "pull", CP_DOCKER_IMAGE], check=False)
        if pull.returncode != 0:
            raise RuntimeError(f"Failed to pull Docker image {CP_DOCKER_IMAGE}")
    _DOCKER_IMAGE_VERIFIED = True


def _resolve_c99_so_target(force: bool = False) -> Path:
    """Return target path for `_cp_kernels_cp428.so` (honoring newer cached rebuilds when read-only)."""
    src_mtime = CP_ACCEL_SRC.stat().st_mtime
    base = Path(os.environ.get("CP_CUDA_CACHE_DIR") or os.environ.get("XDG_CACHE_HOME") or (Path.home() / ".cache"))
    cache_dir = base / "cellprofiler-cuda"
    cache_so = cache_dir / "_cp_kernels_cp428.so"
    pkg_writable = os.access(KERNELS_DIR, os.W_OK) and (not CP_ACCEL_SO.exists() or os.access(CP_ACCEL_SO, os.W_OK))
    if not force:
        pkg_valid = CP_ACCEL_SO.is_file() and CP_ACCEL_SO.stat().st_mtime >= src_mtime
        cache_valid = cache_so.is_file() and cache_so.stat().st_mtime >= src_mtime
        if pkg_valid and cache_valid:
            return cache_so if cache_so.stat().st_mtime >= CP_ACCEL_SO.stat().st_mtime else CP_ACCEL_SO
        if cache_valid:
            return cache_so
        if pkg_valid:
            return CP_ACCEL_SO
    if pkg_writable:
        return CP_ACCEL_SO
    cache_dir.mkdir(parents=True, exist_ok=True)
    return cache_so

_MODULE_HEADER_RE = re.compile(r"^([A-Za-z0-9_]+):\[module_num:(\d+)\|(.*)\]\s*$")


class HardwareTelemetryRecorder:
    """Samples real Linux `/proc/stat` CPU busy %, 1-min load average, and target GPU `nvidia-smi` telemetry."""

    def __init__(self, interval_sec: float = 1.5, gpu_device: str = "cpu") -> None:
        self.interval_sec = float(interval_sec)
        dev_str = str(gpu_device).strip().lower()
        if dev_str == "cpu" or not dev_str:
            self.gpu_id: Optional[str] = None
        elif dev_str.startswith("cuda:") and dev_str.split(":", 1)[1].isdigit():
            self.gpu_id = dev_str.split(":", 1)[1]
        elif dev_str.isdigit():
            self.gpu_id = dev_str
        else:
            self.gpu_id = "0"
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self.cpu_pct_samples: List[float] = []
        self.load1_samples: List[float] = []
        self.gpu_util_samples: List[float] = []
        self.gpu_vram_mib_samples: List[float] = []
        self.gpu_power_w_samples: List[float] = []

    @staticmethod
    def _read_proc_stat() -> Optional[Tuple[int, int]]:
        try:
            first = Path("/proc/stat").read_text(encoding="utf-8").splitlines()[0]
            parts = [int(x) for x in first.split()[1:]]
            idle = parts[3] + (parts[4] if len(parts) > 4 else 0)
            return sum(parts), idle
        except Exception:
            return None

    def _loop(self) -> None:
        prev = self._read_proc_stat()
        while not self._stop.wait(self.interval_sec):
            cur = self._read_proc_stat()
            if prev is not None and cur is not None and cur[0] > prev[0]:
                dt_tot = cur[0] - prev[0]
                dt_idle = cur[1] - prev[1]
                self.cpu_pct_samples.append(round(100.0 * max(0.0, 1.0 - dt_idle / dt_tot), 2))
            prev = cur
            try:
                self.load1_samples.append(round(os.getloadavg()[0], 2))
            except OSError:
                pass
            if self.gpu_id is not None and shutil.which("nvidia-smi"):
                try:
                    proc = subprocess.run(
                        [
                            "nvidia-smi",
                            f"--id={self.gpu_id}",
                            "--query-gpu=utilization.gpu,memory.used,power.draw",
                            "--format=csv,noheader,nounits",
                        ],
                        capture_output=True,
                        text=True,
                        timeout=2.0,
                        check=False,
                    )
                    if proc.returncode == 0 and proc.stdout.strip():
                        toks = [t.strip() for t in proc.stdout.strip().splitlines()[0].split(",")]
                        if len(toks) >= 3:
                            self.gpu_util_samples.append(float(toks[0]))
                            self.gpu_vram_mib_samples.append(float(toks[1]))
                            if toks[2] not in ("[N/A]", "N/A", ""):
                                self.gpu_power_w_samples.append(float(toks[2]))
                except Exception:
                    pass

    def start(self) -> None:
        self._stop.clear()
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    @staticmethod
    def _summarize(vals: Sequence[float]) -> Dict[str, Any]:
        if not vals:
            return {"samples": 0, "mean": 0.0, "p90": 0.0, "max": 0.0}
        arr = np.asarray(vals, dtype=np.float64)
        return {
            "samples": int(arr.size),
            "mean": round(float(np.mean(arr)), 2),
            "p90": round(float(np.percentile(arr, 90)), 2),
            "max": round(float(np.max(arr)), 2),
        }

    def stop_and_summarize(self) -> Dict[str, Any]:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=3.0)
        out: Dict[str, Any] = {
            "logical_cpu_cores": os.cpu_count() or 1,
            "cpu_busy_pct": self._summarize(self.cpu_pct_samples),
            "loadavg_1m": self._summarize(self.load1_samples),
        }
        if self.gpu_id is not None:
            out["gpu_id"] = self.gpu_id
            out["gpu_sm_util_pct"] = self._summarize(self.gpu_util_samples)
            out["gpu_vram_used_mib"] = self._summarize(self.gpu_vram_mib_samples)
            out["gpu_power_watts"] = self._summarize(self.gpu_power_w_samples)
        return out


def decode_cp3_value(raw_val: str) -> str:
    if "\\xff\\xfe" not in raw_val:
        return raw_val
    decoded_bytes = codecs.escape_decode(raw_val.encode("ascii"))[0]
    if not decoded_bytes.startswith(b"\xff\xfe"):
        raise ValueError(f"Expected UTF-16LE BOM in CP3 value: {raw_val!r}")
    return decoded_bytes[2:].decode("utf-16-le")


def encode_cp3_value(text: str) -> str:
    raw = b"\xff\xfe" + text.encode("utf-16-le")
    out: List[str] = []
    for byte in raw:
        if byte == ord("\\"):
            out.append("\\\\")
        elif byte in (ord("|"), ord(":")):
            out.append(f"\\x{byte:02X}")
        elif 0x20 <= byte <= 0x7E:
            out.append(chr(byte))
        else:
            out.append(f"\\x{byte:02x}")
    return "".join(out)


def _split_cppipe_modules(text: str) -> Tuple[List[str], List[List[str]]]:
    lines = text.splitlines(keepends=True)
    header: List[str] = []
    modules: List[List[str]] = []
    cur: Optional[List[str]] = None
    for ln in lines:
        if _MODULE_HEADER_RE.match(ln.rstrip("\r\n")):
            if cur is not None:
                modules.append(cur)
            cur = [ln]
        elif cur is None:
            header.append(ln)
        else:
            cur.append(ln)
    if cur is not None:
        modules.append(cur)
    return header, modules


def _is_cp3_encoded_pipeline(lines: Sequence[str]) -> bool:
    return any("\\xff\\xfe" in ln for ln in lines[:30])


def _format_param_value(val: str, cp3_encoded: bool) -> str:
    return encode_cp3_value(val) if cp3_encoded else val


def _set_save_images_overwrite_yes(mod_lines: List[str], cp3_enc: bool) -> List[str]:
    out_mod = list(mod_lines)
    for i, ln in enumerate(out_mod):
        if ln.lstrip().startswith("Overwrite existing files without warning?:"):
            indent = ln[: len(ln) - len(ln.lstrip())]
            eol = "\r\n" if ln.endswith("\r\n") else "\n"
            out_mod[i] = f"{indent}Overwrite existing files without warning?:{_format_param_value('Yes', cp3_enc)}{eol}"
    return out_mod


def _normalize_measure_colocalization_module(mod_lines: List[str], cp3_enc: bool) -> List[str]:
    out_mod = list(mod_lines)
    eol = "\r\n" if out_mod[0].endswith("\r\n") else "\n"
    if "variable_revision_number:3" in out_mod[0]:
        out_mod[0] = out_mod[0].replace("variable_revision_number:3", "variable_revision_number:5", 1)
        vals: List[str] = []
        for ln in out_mod[1:]:
            if ln.strip() and ":" in ln:
                _, v = ln.split(":", 1)
                vals.append(decode_cp3_value(v.strip()))
        num_images = int(vals[0])
        num_objects = int(vals[1])
        div_img = 2 + num_images
        div_obj = div_img + 2 + num_objects
        images_str = ", ".join(
            sorted({x.strip() for x in vals[2:div_img] if x.strip() and x.strip() != "None"})
        )
        objects_str = ", ".join(
            sorted({x.strip() for x in vals[div_img + 2 : div_obj] if x.strip() and x.strip() != "None"})
        )
        v5_settings = [
            ("Select images to measure", images_str),
            ("Set threshold as percentage of maximum intensity for the images", vals[div_img]),
            ("Select where to measure correlation", vals[div_img + 1]),
            ("Select objects to measure", objects_str),
            ("Run all metrics?", vals[div_obj + 0]),
            ("Calculate correlation and slope metrics?", vals[div_obj + 1]),
            ("Calculate the Manders coefficients?", vals[div_obj + 2]),
            ("Calculate the Rank Weighted Coloalization coefficients?", vals[div_obj + 3]),
            ("Calculate the Overlap coefficients?", vals[div_obj + 4]),
            ("Calculate the Manders coefficients using Costes auto threshold?", vals[div_obj + 5]),
            ("Method for Costes thresholding", "Faster"),
        ]
        trailing: List[str] = []
        for ln in reversed(out_mod[1:]):
            if not ln.strip():
                trailing.append(ln)
            else:
                break
        trailing.reverse()
        return [out_mod[0]] + [
            f"    {k}:{_format_param_value(v, cp3_enc)}{eol}" for k, v in v5_settings
        ] + trailing

    if "variable_revision_number:4" in out_mod[0] or "variable_revision_number:5" in out_mod[0]:
        for i, ln in enumerate(out_mod[1:], start=1):
            if ":" in ln:
                k, v = ln.split(":", 1)
                ks = k.strip()
                if ks in ("Select images to measure", "Select objects to measure"):
                    indent = ln[: len(ln) - len(ln.lstrip())]
                    ln_eol = "\r\n" if ln.endswith("\r\n") else "\n"
                    decoded = decode_cp3_value(v.strip())
                    sorted_items = ", ".join(
                        sorted({x.strip() for x in decoded.split(",") if x.strip() and x.strip() != "None"})
                    )
                    out_mod[i] = f"{indent}{ks}:{_format_param_value(sorted_items, cp3_enc)}{ln_eol}"
    return out_mod


def prepare_runtime_cppipe(
    src_cppipe: Path,
    dst_cppipe: Path,
    *,
    disable_outlines: bool = True,
    disable_image_quality: bool = False,
) -> Path:
    """Normalize a `.cppipe` file for headless LoadData execution in CellProfiler 4.2.8."""
    raw_text = Path(src_cppipe).read_bytes().decode("utf-8")
    header, modules = _split_cppipe_modules(raw_text)
    cp3_enc = _is_cp3_encoded_pipeline(raw_text.splitlines())

    normalized_modules: List[List[str]] = []
    for mod in modules:
        head_match = _MODULE_HEADER_RE.match(mod[0].rstrip("\r\n"))
        if head_match is None:
            normalized_modules.append(list(mod))
            continue
        mod_name = head_match.group(1)
        out_mod = list(mod)

        if mod_name == "LoadData":
            for i, ln in enumerate(out_mod):
                if ln.lstrip().startswith("Base image location:"):
                    indent = ln[: len(ln) - len(ln.lstrip())]
                    eol = "\r\n" if ln.endswith("\r\n") else "\n"
                    out_mod[i] = f"{indent}Base image location:{_format_param_value('None|', cp3_enc)}{eol}"

        elif mod_name == "ExportToSpreadsheet":
            for i, ln in enumerate(out_mod):
                if ln.lstrip().startswith("Output file location:"):
                    indent = ln[: len(ln) - len(ln.lstrip())]
                    eol = "\r\n" if ln.endswith("\r\n") else "\n"
                    out_mod[i] = f"{indent}Output file location:{_format_param_value('Default Output Folder|', cp3_enc)}{eol}"

        elif mod_name == "MeasureImageQuality" and disable_image_quality:
            out_mod[0] = out_mod[0].replace("|enabled:True|", "|enabled:False|")

        elif mod_name == "MeasureColocalization":
            out_mod = _normalize_measure_colocalization_module(out_mod, cp3_enc)

        elif mod_name == "OverlayOutlines" and disable_outlines:
            out_mod[0] = out_mod[0].replace("|enabled:True|", "|enabled:False|")

        elif mod_name == "SaveImages":
            is_outline_png = False
            for ln in out_mod[1:]:
                if ":" in ln:
                    k, v = ln.split(":", 1)
                    ks = k.strip()
                    vs = decode_cp3_value(v.strip())
                    if ks == "Saved file format" and vs.lower() == "png":
                        is_outline_png = True
                    if ks == "Select the image to save" and "Outline" in vs:
                        is_outline_png = True
            if disable_outlines and is_outline_png:
                out_mod[0] = out_mod[0].replace("|enabled:True|", "|enabled:False|")
            else:
                out_mod = _set_save_images_overwrite_yes(out_mod, cp3_enc)

        normalized_modules.append(out_mod)

    out_text = "".join(header) + "".join("".join(m) for m in normalized_modules)
    dst_cppipe.parent.mkdir(parents=True, exist_ok=True)
    dst_cppipe.write_bytes(out_text.encode("utf-8"))
    return dst_cppipe


_PRODUCED_IMG_KEY_RE = re.compile(
    r"^(?:Name .*\bimage\b|Channel name|Red image name|Green image name|Blue image name)",
    re.IGNORECASE,
)


def _validate_load_data_against_cppipe(cppipe_path: Path, ld_df: pd.DataFrame) -> None:
    """Fail closed before launching Docker if `ld_df` is missing image columns required by `cppipe_path`."""
    raw_text = Path(cppipe_path).read_bytes().decode("utf-8")
    _, modules = _split_cppipe_modules(raw_text)
    has_load_data = False
    produced: set[str] = set()
    required_external: List[str] = []

    for mod in modules:
        if "|enabled:False|" in mod[0]:
            continue
        hm = _MODULE_HEADER_RE.match(mod[0].rstrip("\r\n"))
        if hm is None:
            continue
        if hm.group(1) == "LoadData":
            has_load_data = True
            continue
        for ln in mod[1:]:
            if ":" not in ln:
                continue
            k, v = ln.split(":", 1)
            ks = k.strip()
            val = decode_cp3_value(v.strip()).strip()
            if not val or val in ("None", "Leave this black"):
                continue
            if ks in ("Select the input image", "Select the illumination function"):
                if val not in produced and val not in required_external:
                    required_external.append(val)
            elif _PRODUCED_IMG_KEY_RE.match(ks):
                produced.add(val)

    if not has_load_data or not required_external:
        return
    ld_cols = set(ld_df.columns)
    missing = [
        img
        for img in required_external
        if f"FileName_{img}" not in ld_cols and f"URL_{img}" not in ld_cols
    ]
    if missing:
        raise ValueError(
            f"LoadData CSV is missing image column(s) required by pipeline {Path(cppipe_path).name}: "
            f"{', '.join(missing)} (expected FileName_<Image> or URL_<Image>)."
        )


def ensure_cp_accel_so(force: bool = False) -> Path:
    """Compile `_cp_kernels_cp428.so` against the CellProfiler 4.2.8 container glibc/gcc toolchain."""
    target_so = _resolve_c99_so_target(force=force)
    if not force and target_so.is_file() and target_so.stat().st_mtime >= CP_ACCEL_SRC.stat().st_mtime:
        return target_so

    ensure_docker_image()
    tmp_so = target_so.parent / f"._cp_kernels_cp428_{os.getpid()}.so"
    march = os.environ.get("CP_ACCEL_MARCH", "haswell" if use_local_cellprofiler() else "native").strip()
    extra_cflags = [tok for tok in os.environ.get("CP_ACCEL_EXTRA_CFLAGS", "").split() if tok]
    arch_flags = [f"-march={march}", *extra_cflags]
    if platform.machine().lower() in ("x86_64", "amd64") and "-mno-avx512f" not in arch_flags:
        arch_flags.append("-mno-avx512f")

    if use_local_cellprofiler():
        cmd = [
            "gcc", "-O3", *arch_flags, "-ffp-contract=off", "-fno-math-errno",
            "-Wall", "-Wextra", "-shared", "-fPIC", "-o", str(tmp_so), str(CP_ACCEL_SRC), "-lm",
        ]
    else:
        mounts = ["-v", f"{target_so.parent.resolve()}:{to_container_path(target_so.parent)}:rw"]
        if target_so.parent.resolve() != KERNELS_DIR.resolve():
            mounts.extend(["-v", f"{KERNELS_DIR.resolve()}:{to_container_path(KERNELS_DIR)}:ro"])
        cmd = [
            "docker", "run", "--rm", "--cpus=2", *docker_user_flags(),
            "-e", "HOME=/tmp", *mounts, "--entrypoint", "gcc", CP_DOCKER_IMAGE,
            "-O3", *arch_flags, "-ffp-contract=off", "-fno-math-errno",
            "-Wall", "-Wextra", "-shared", "-fPIC",
            "-o", to_container_path(tmp_so), to_container_path(CP_ACCEL_SRC), "-lm",
        ]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        tmp_so.unlink(missing_ok=True)
        raise RuntimeError(
            f"Failed to compile CellProfiler C99 kernels (exit {proc.returncode}):\n"
            f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
        )
    os.replace(tmp_so, target_so)
    return target_so


def resolve_gpu_device(gpu: Optional[str] = None, *, verbose: bool = False) -> str:
    """Resolve `'auto'`, `'cuda'`, `'cuda:N'`, or `'cpu'` to an explicit target."""
    raw = (gpu if gpu is not None else os.environ.get("CELLPROFILER_GPU_DEVICE", "auto")).strip().lower()
    if raw in ("cpu", "none", "off", "false"):
        return "cpu"
    if raw == "cuda":
        raw = "cuda:0"
    if raw == "auto":
        if is_windows() or sys.platform == "darwin":
            if verbose:
                print("[cp4-cuda] Non-Linux host detected -> using accelerated C99 + in-RAM HDF5 CPU backend (--gpu cpu)", flush=True)
            return "cpu"
        if not shutil.which("nvidia-smi"):
            if verbose:
                print("[cp4-cuda] No NVIDIA GPU detected -> using accelerated C99 + in-RAM HDF5 CPU backend (--gpu cpu)", flush=True)
            return "cpu"
        try:
            from .kernels.gpu_rpc_server import find_nvcc
            find_nvcc()
        except FileNotFoundError:
            if verbose:
                print("[cp4-cuda] CUDA `nvcc` compiler not found -> falling back to accelerated C99 + in-RAM HDF5 CPU backend (--gpu cpu)", flush=True)
            return "cpu"
        proc = subprocess.run(
            ["nvidia-smi", "--query-gpu=index,memory.free", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            check=False,
        )
        if proc.returncode != 0 or not proc.stdout.strip():
            return "cpu"
        first_idx = proc.stdout.strip().splitlines()[0].split(",")[0].strip()
        return f"cuda:{first_idx}"
    return raw


@contextlib.contextmanager
def managed_cuda_rpc_server(
    socket_path: Path,
    n_streams: int = 0,
    stats_out: Optional[Path] = None,
    gpu_device: Optional[str] = None,
) -> Iterator[Path]:
    """Launch host-side CUDA RPC server subprocess isolated to `gpu_device` and tear down cleanly."""
    from .kernels.gpu_rpc_server import ensure_cuda_so

    ensure_cuda_so()
    socket_path = Path(socket_path).resolve()
    socket_path.parent.mkdir(parents=True, exist_ok=True)
    if socket_path.exists():
        socket_path.unlink()

    eff_dev = resolve_gpu_device(gpu_device)
    if eff_dev == "cpu":
        raise ValueError("managed_cuda_rpc_server cannot be launched with gpu_device='cpu'")
    vis_id = eff_dev.split(":", 1)[1] if eff_dev.startswith("cuda:") else (eff_dev if eff_dev.isdigit() else "0")

    env = dict(os.environ)
    env["CUDA_VISIBLE_DEVICES"] = vis_id
    cmd = [
        sys.executable,
        str(CP_GPU_SERVER_SCRIPT.resolve()),
        "--socket",
        str(socket_path),
        "--streams",
        str(int(n_streams)),
        "--gpu-id",
        vis_id,
    ]
    if stats_out is not None:
        cmd.extend(["--stats-out", str(Path(stats_out).resolve())])

    proc = subprocess.Popen(cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    try:
        deadline = time.time() + 20.0
        while time.time() < deadline:
            if socket_path.exists():
                break
            if proc.poll() is not None:
                out, err = proc.communicate(timeout=2.0)
                raise RuntimeError(
                    f"CUDA RPC server exited early (code {proc.returncode}):\nSTDOUT:\n{out}\nSTDERR:\n{err}"
                )
            time.sleep(0.05)
        if not socket_path.exists():
            proc.terminate()
            out, err = proc.communicate(timeout=3.0)
            raise TimeoutError(
                f"Timed out waiting for CUDA RPC socket {socket_path}:\nSTDOUT:\n{out}\nSTDERR:\n{err}"
            )
        yield socket_path
    finally:
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=10.0)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=3.0)
        socket_path.unlink(missing_ok=True)


def _local_cp_env() -> Dict[str, str]:
    env = dict(os.environ)
    env["HOME"] = "/tmp"
    env["MPLCONFIGDIR"] = "/tmp/mpl"
    env["OMP_NUM_THREADS"] = "1"
    env["OPENBLAS_NUM_THREADS"] = "1"
    env["MKL_NUM_THREADS"] = "1"
    env["NUMEXPR_NUM_THREADS"] = "1"
    env["PYTHONHASHSEED"] = "0"
    env["PYTHONUNBUFFERED"] = "1"
    pkg_parent = str(PKG_DIR.parent.resolve())
    existing_pp = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = f"{pkg_parent}:{existing_pp}" if existing_pp else pkg_parent
    env["PATH"] = f"/opt/venv/bin:{env.get('PATH', '')}"
    return env


def _collect_docker_mounts(
    ro_paths: Iterable[Path],
    rw_paths: Iterable[Path],
) -> List[str]:
    ro_resolved = sorted({p.resolve() for p in ro_paths})
    rw_resolved = sorted({p.resolve() for p in rw_paths})

    def _prune(paths: List[Path], already_rw: List[Path]) -> List[Path]:
        kept: List[Path] = []
        for p in paths:
            if str(p) in ("/", "/tmp"):
                continue
            if any(p == parent or parent in p.parents for parent in kept + already_rw):
                continue
            kept.append(p)
        return kept

    rw_kept = _prune(rw_resolved, [])
    ro_kept = _prune(ro_resolved, rw_kept)

    flags: List[str] = ["-v", f"{PKG_DIR.resolve()}:{CONTAINER_PKG_MOUNT}:ro"]
    for p in rw_kept:
        flags.extend(["-v", f"{p}:{to_container_path(p)}:rw"])
    for p in ro_kept:
        flags.extend(["-v", f"{p}:{to_container_path(p)}:ro"])
    return flags


def _extract_ro_dirs_from_load_data(df: pd.DataFrame) -> List[Path]:
    dirs = set()
    for col in df.columns:
        if col.startswith("PathName_"):
            for v in df[col].dropna().unique():
                p = Path(str(v)).resolve()
                if p.is_dir():
                    dirs.add(p)
    return sorted(dirs)


def _probe_image_dims_from_load_data(df: pd.DataFrame) -> Tuple[int, int]:
    for col in df.columns:
        if col.startswith("FileName_"):
            suffix = col[len("FileName_") :]
            pcol = f"PathName_{suffix}"
            if pcol in df.columns and len(df) > 0:
                candidate = Path(str(df.iloc[0][pcol])) / str(df.iloc[0][col])
                if candidate.is_file() and candidate.suffix.lower() in (".tif", ".tiff", ".png"):
                    try:
                        with PILImage.open(candidate) as im:
                            return int(im.size[0]), int(im.size[1])
                    except Exception:
                        pass
    return 1080, 1080


def _read_load_data_csv(path: Path) -> pd.DataFrame:
    """Read a CellProfiler LoadData CSV preserving leading zeros in Metadata_Plate / Metadata_Well / FileName_*."""
    return pd.read_csv(path, dtype=str, keep_default_na=False)


def _write_container_load_data_csv(df: pd.DataFrame, dst_csv: Path) -> None:
    if is_windows():
        out_df = df.copy()
        for col in out_df.columns:
            if col.startswith("PathName_"):
                out_df[col] = out_df[col].map(
                    lambda v: to_container_path(str(v)) if pd.notna(v) and str(v) else v
                )
        out_df.to_csv(dst_csv, index=False)
    else:
        df.to_csv(dst_csv, index=False)


def _run_streaming(cmd: Sequence[str], label: str, env: Optional[Dict[str, str]] = None) -> None:
    proc = subprocess.Popen(
        list(cmd),
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
    )
    tail: List[str] = []
    assert proc.stdout is not None
    for raw_line in proc.stdout:
        ln = raw_line.rstrip()
        if ln:
            tail.append(ln)
            if len(tail) > 120:
                tail = tail[-120:]
            if ln.startswith("[cp_accel]") or ln.startswith("[cp4-cuda]") or "ERROR" in ln or "Traceback" in ln:
                print(ln, flush=True)
    rc = proc.wait()
    if rc != 0:
        raise RuntimeError(f"{label} failed (exit {rc}):\n" + "\n".join(tail[-60:]))


def run_stock_cellprofiler_container(
    cppipe_path: Path,
    load_data_csv: Path,
    out_dir: Path,
    ro_mount_dirs: Sequence[Path],
    rw_mount_dirs: Sequence[Path],
) -> None:
    """Run 1 unpatched stock CellProfiler 4.2.8 worker container."""
    out_dir.mkdir(parents=True, exist_ok=True)
    if use_local_cellprofiler():
        cmd = [
            str(CP_LOCAL_BIN), "-c", "-r",
            "-p", str(cppipe_path.resolve()),
            "--data-file", str(load_data_csv.resolve()),
            "-o", str(out_dir.resolve()),
        ]
        proc = subprocess.run(cmd, env=_local_cp_env(), capture_output=True, text=True, check=False)
    else:
        mount_flags = _collect_docker_mounts(
            ro_paths=list(ro_mount_dirs) + [cppipe_path.parent, load_data_csv.parent],
            rw_paths=list(rw_mount_dirs) + [out_dir],
        )
        cmd = [
            "docker", "run", "--rm", "--cpus=1", *docker_user_flags(),
            "-e", "HOME=/tmp", "-e", "MPLCONFIGDIR=/tmp/mpl",
            "-e", "OMP_NUM_THREADS=1", "-e", "OPENBLAS_NUM_THREADS=1",
            "-e", "MKL_NUM_THREADS=1", "-e", "NUMEXPR_NUM_THREADS=1",
            "-e", "PYTHONHASHSEED=0", "-e", "PYTHONUNBUFFERED=1",
            *mount_flags, CP_DOCKER_IMAGE,
            "-c", "-r",
            "-p", to_container_path(cppipe_path),
            "--data-file", to_container_path(load_data_csv),
            "-o", to_container_path(out_dir),
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        raise RuntimeError(
            f"Stock CellProfiler 4.2.8 failed (exit {proc.returncode}):\n"
            f"STDOUT:\n{proc.stdout[-2000:]}\nSTDERR:\n{proc.stderr[-2000:]}"
        )


def _norm_meta_lookup_val(col: str, val: Any) -> str:
    s = str(val)
    if col == "Metadata_Plate" and s.isdigit():
        return str(int(s))
    return s


def _merge_single_table_worker(
    args: Tuple[str, List[Tuple[str, Dict[int, int]]], str, bool, Dict[int, str]]
) -> Dict[str, Any]:
    table_name, shard_entries, out_dir_s, write_parquet, global_plate_by_img = args
    out_dir = Path(out_dir_s)
    csv_conv = pacsv.ConvertOptions(
        column_types={"Metadata_Plate": pa.string(), "Metadata_Well": pa.string()}
    )
    dfs: List[pd.DataFrame] = []
    for shard_csv_s, local_to_global in shard_entries:
        p = Path(shard_csv_s)
        if not p.is_file() or p.stat().st_size == 0:
            continue
        df = pacsv.read_csv(str(p), convert_options=csv_conv).to_pandas()
        if df.empty:
            dfs.append(df)
            continue
        if "ImageNumber" in df.columns and local_to_global:
            df["ImageNumber"] = df["ImageNumber"].map(lambda v: local_to_global[int(v)])
        dfs.append(df)

    if not dfs:
        return {"table": table_name, "rows": 0, "columns": 0}

    non_empty = [d for d in dfs if not d.empty]
    merged = pd.concat(non_empty, ignore_index=True) if non_empty else dfs[0].iloc[0:0].copy()
    if (
        not merged.empty
        and global_plate_by_img
        and "Metadata_Plate" in merged.columns
        and "ImageNumber" in merged.columns
    ):
        merged["Metadata_Plate"] = merged["ImageNumber"].map(
            lambda v: global_plate_by_img.get(int(v), "")
        )
    sort_cols = [c for c in ("ImageNumber", "ObjectNumber") if c in merged.columns]
    if sort_cols and not merged.empty:
        merged = merged.sort_values(sort_cols, kind="mergesort").reset_index(drop=True)

    out_csv = out_dir / table_name
    pa_tbl = pa.Table.from_pandas(merged, preserve_index=False)
    pacsv.write_csv(pa_tbl, str(out_csv))
    if write_parquet:
        pq.write_table(pa_tbl, str(out_dir / (Path(table_name).stem + ".parquet")), compression="zstd")
    return {"table": table_name, "rows": int(len(merged)), "columns": int(len(merged.columns))}


def merge_shard_csvs(
    shard_dirs: Sequence[Path],
    load_data_df: pd.DataFrame,
    output_dir: Path,
    *,
    write_parquet: bool = False,
    n_workers: int = 8,
) -> List[Dict[str, Any]]:
    """Merge per-worker shard CSV tables into `output_dir` with deterministic global `ImageNumber` `1..N`."""
    output_dir.mkdir(parents=True, exist_ok=True)
    all_tables = sorted(
        {
            p.name
            for sd in shard_dirs
            for p in Path(sd).glob("*.csv")
            if not p.name.endswith("Experiment.csv")
        }
    )
    if not all_tables:
        return []

    img_table = "Image.csv" if "Image.csv" in all_tables else next((t for t in all_tables if t.endswith("Image.csv")), None)
    fn_cols = sorted(c for c in load_data_df.columns if c.startswith("FileName_"))
    meta_cols = [c for c in ("Metadata_Plate", "Metadata_Well", "Metadata_Site") if c in load_data_df.columns]

    shard_maps: Dict[str, Dict[int, int]] = {}
    if img_table is not None:
        sample_img = next((Path(sd) / img_table for sd in shard_dirs if (Path(sd) / img_table).is_file()), None)
        sample_cols = set(pacsv.read_csv(str(sample_img)).column_names) if sample_img else set()
        shared_fn = [c for c in fn_cols if c in sample_cols]
        shared_meta = [c for c in meta_cols if c in sample_cols]
        key_cols = shared_fn if shared_fn else shared_meta

        global_lookup: Dict[Tuple[str, ...], int] = {}
        if key_cols:
            for idx, (_, row) in enumerate(load_data_df[key_cols].iterrows(), start=1):
                global_lookup[tuple(_norm_meta_lookup_val(c, row[c]) for c in key_cols)] = idx

        csv_conv = pacsv.ConvertOptions(
            column_types={"Metadata_Plate": pa.string(), "Metadata_Well": pa.string()}
        )
        running_offset = 0
        for sd in shard_dirs:
            img_p = Path(sd) / img_table
            if not img_p.is_file():
                continue
            sdf = pacsv.read_csv(str(img_p), convert_options=csv_conv).to_pandas()
            l2g: Dict[int, int] = {}
            if key_cols and len(global_lookup) == len(load_data_df):
                for _, row in sdf[key_cols + ["ImageNumber"]].iterrows():
                    k = tuple(_norm_meta_lookup_val(c, row[c]) for c in key_cols)
                    l2g[int(row["ImageNumber"])] = global_lookup[k]
            else:
                for _, row in sdf[["ImageNumber"]].iterrows():
                    running_offset += 1
                    l2g[int(row["ImageNumber"])] = running_offset
            shard_maps[str(sd)] = l2g

    global_plate_by_img: Dict[int, str] = {}
    if "Metadata_Plate" in load_data_df.columns:
        global_plate_by_img = {
            idx: str(val) for idx, val in enumerate(load_data_df["Metadata_Plate"].tolist(), start=1)
        }

    merge_tasks = [
        (
            tbl_name,
            [(str(Path(sd) / tbl_name), shard_maps.get(str(sd), {})) for sd in shard_dirs],
            str(output_dir),
            bool(write_parquet),
            global_plate_by_img,
        )
        for tbl_name in all_tables
    ]
    max_w = min(len(merge_tasks), max(1, int(n_workers)))
    if max_w <= 1:
        return [_merge_single_table_worker(t) for t in merge_tasks]
    main_file = getattr(sys.modules.get("__main__"), "__file__", None)
    if main_file and not str(main_file).startswith("<") and Path(str(main_file)).is_file():
        ctx = get_mp_context()
        with cf.ProcessPoolExecutor(max_workers=max_w, mp_context=ctx) as pool:
            return list(pool.map(_merge_single_table_worker, merge_tasks))
    with cf.ThreadPoolExecutor(max_workers=max_w) as tpool:
        return list(tpool.map(_merge_single_table_worker, merge_tasks))


def run_illumination(
    cppipe: Union[Path, str],
    load_data_csv: Path,
    output_dir: Path,
    *,
    channels: Union[str, Sequence[str]] = "auto",
    workers: Union[int, str] = "auto",
    accelerated: bool = True,
) -> Dict[str, Any]:
    """Execute accelerated multi-core map-reduce (or stock) CellProfiler 4.2.8 illumination pipeline."""
    t0 = time.perf_counter()
    cppipe = resolve_cppipe_preset(cppipe, kind="illum")
    load_data_csv = Path(load_data_csv).resolve()
    output_dir = Path(output_dir).resolve()
    ld_df = _read_load_data_csv(load_data_csv)
    if len(ld_df) == 0:
        raise ValueError(f"LoadData CSV has 0 rows: {load_data_csv}")
    _validate_load_data_against_cppipe(cppipe, ld_df)
    output_dir.mkdir(parents=True, exist_ok=True)
    ensure_docker_image()
    w_px, h_px = _probe_image_dims_from_load_data(ld_df)
    req_workers = 0 if str(workers).lower() == "auto" else int(workers)
    budget = compute_worker_budget()
    eff_workers, _, _ = select_workers_for_plate(
        req_workers, image_width=w_px, image_height=h_px, n_items=len(ld_df), budget=budget
    )

    if isinstance(channels, str):
        ch_arg = channels
    else:
        ch_arg = ",".join(channels)

    stage_dir, staging_mode = make_stage_dir("illum", "run", fallback_parent=output_dir.parent, budget=budget)
    try:
        container_csv = stage_dir / "load_data_illum.csv"
        _write_container_load_data_csv(ld_df, container_csv)
        runtime_pipe = prepare_runtime_cppipe(
            cppipe, stage_dir / "illum_runtime.cppipe", disable_outlines=False, disable_image_quality=False
        )
        ro_dirs = _extract_ro_dirs_from_load_data(ld_df)

        if not accelerated:
            stock_out = stage_dir / "stock_illum_out"
            stock_out.mkdir(parents=True, exist_ok=True)
            run_stock_cellprofiler_container(runtime_pipe, container_csv, stock_out, ro_dirs, [stage_dir, stock_out])
            raw_pid = str(ld_df["Metadata_Plate"].iloc[0]).strip() if ("Metadata_Plate" in ld_df.columns and len(ld_df) > 0) else ""
            zero_padded = len(raw_pid) > 1 and raw_pid[0] == "0" and raw_pid.isdigit()
            stripped_prefix = f"{int(raw_pid)}_" if zero_padded else ""
            for fp in sorted(stock_out.glob("*.npy")):
                dst_name = (
                    f"{raw_pid}_" + fp.name[len(stripped_prefix) :]
                    if (zero_padded and fp.name.startswith(stripped_prefix))
                    else fp.name
                )
                shutil.move(str(fp), str(output_dir / dst_name))
        elif use_local_cellprofiler():
            cmd = [
                str(CP_LOCAL_PYTHON), "-u", str(CP_WORKER_POOL_SCRIPT.resolve()),
                "illumination",
                "--cppipe", str(runtime_pipe),
                "--load-data-csv", str(container_csv),
                "--out-dir", str(output_dir),
                "--channels", ch_arg,
                "--workers", str(eff_workers),
            ]
            _run_streaming(cmd, "Accelerated CellProfiler illumination (local)", env=_local_cp_env())
        else:
            rw_dirs = [stage_dir, output_dir]
            if staging_mode == "shm" and Path("/dev/shm").is_dir():
                rw_dirs.append(Path("/dev/shm"))
            mount_flags = _collect_docker_mounts(ro_paths=ro_dirs, rw_paths=rw_dirs)
            cmd = [
                "docker", "run", "--rm", f"--cpus={eff_workers}", *docker_user_flags(),
                "-e", "HOME=/tmp", "-e", "MPLCONFIGDIR=/tmp/mpl",
                "-e", f"PYTHONPATH={CONTAINER_PKG_ROOT}",
                "-e", "OMP_NUM_THREADS=1", "-e", "OPENBLAS_NUM_THREADS=1",
                "-e", "MKL_NUM_THREADS=1", "-e", "NUMEXPR_NUM_THREADS=1",
                "-e", "PYTHONHASHSEED=0", "-e", "PYTHONUNBUFFERED=1",
                "-e", "MALLOC_MMAP_THRESHOLD_=67108864", "-e", "MALLOC_TRIM_THRESHOLD_=134217728",
                *mount_flags,
                "--entrypoint", "/opt/venv/bin/python3",
                CP_DOCKER_IMAGE,
                "-u", CONTAINER_WORKER_POOL,
                "illumination",
                "--cppipe", to_container_path(runtime_pipe),
                "--load-data-csv", to_container_path(container_csv),
                "--out-dir", to_container_path(output_dir),
                "--channels", ch_arg,
                "--workers", str(eff_workers),
            ]
            _run_streaming(cmd, "Accelerated CellProfiler illumination")

        wall_sec = round(time.perf_counter() - t0, 3)
        npy_files = sorted(p.name for p in output_dir.glob("*.npy"))
        return {
            "n_fovs": int(len(ld_df)),
            "workers": int(eff_workers),
            "accelerated": bool(accelerated),
            "wall_seconds": wall_sec,
            "outputs": npy_files,
        }
    finally:
        shutil.rmtree(stage_dir, ignore_errors=True)


def run_analysis(
    cppipe: Union[Path, str],
    load_data_csv: Path,
    output_dir: Path,
    *,
    workers: Union[int, str] = "auto",
    gpu: str = "auto",
    streams: int = 0,
    accelerated: bool = True,
    merge_csv: bool = True,
    write_parquet: bool = False,
    disable_outlines: bool = True,
    disable_image_quality: bool = False,
) -> Dict[str, Any]:
    """Execute CellProfiler 4.2.8 `.cppipe` analysis with multi-arch CUDA + C99 + pure-RAM HDF5 acceleration."""
    t_total0 = time.perf_counter()
    cppipe = resolve_cppipe_preset(cppipe, kind="analysis")
    load_data_csv = Path(load_data_csv).resolve()
    output_dir = Path(output_dir).resolve()

    ld_df = _read_load_data_csv(load_data_csv)
    n_fovs = len(ld_df)
    if n_fovs == 0:
        raise ValueError(f"LoadData CSV has 0 rows: {load_data_csv}")
    _validate_load_data_against_cppipe(cppipe, ld_df)
    output_dir.mkdir(parents=True, exist_ok=True)
    ensure_docker_image()

    w_px, h_px = _probe_image_dims_from_load_data(ld_df)
    req_workers = 0 if str(workers).lower() == "auto" else int(workers)
    budget = compute_worker_budget()
    eff_workers, was_clamped, _ = select_workers_for_plate(
        req_workers, image_width=w_px, image_height=h_px, n_items=n_fovs, budget=budget
    )
    eff_gpu = resolve_gpu_device(gpu, verbose=True) if accelerated else "cpu"

    if was_clamped:
        print(
            f"[cp4-cuda] Auto-clamped workers {req_workers} -> {eff_workers} for {w_px}x{h_px} ({budget.budget_note})",
            flush=True,
        )
    else:
        print(
            f"[cp4-cuda] Running {n_fovs} FOVs · {eff_workers} workers · backend={'stock-cp428' if not accelerated else eff_gpu} ({budget.staging_mode} staging)",
            flush=True,
        )

    recorder = HardwareTelemetryRecorder(interval_sec=1.5, gpu_device=eff_gpu)
    recorder.start()
    stage_dir, staging_mode = make_stage_dir("analysis", "run", fallback_parent=output_dir.parent, budget=budget)
    try:
        runtime_pipe = prepare_runtime_cppipe(
            cppipe,
            stage_dir / f"{cppipe.stem}_runtime.cppipe",
            disable_outlines=disable_outlines,
            disable_image_quality=disable_image_quality,
        )
        ro_dirs = _extract_ro_dirs_from_load_data(ld_df)
        gpu_rpc_stats: Optional[Dict[str, Any]] = None

        t_cp0 = time.perf_counter()
        if accelerated:
            c99_so_path = ensure_cp_accel_so()
            full_csv = stage_dir / "load_data_full.csv"
            _write_container_load_data_csv(ld_df, full_csv)

            def _launch_pool(active_gpu_socket: str) -> None:
                if use_local_cellprofiler():
                    env_loc = _local_cp_env()
                    env_loc["CP_ACCEL_SO"] = str(c99_so_path.resolve())
                    cmd = [
                        str(CP_LOCAL_PYTHON), "-u", str(CP_WORKER_POOL_SCRIPT.resolve()),
                        "analysis",
                        "--cppipe", str(runtime_pipe),
                        "--load-data-csv", str(full_csv),
                        "--stage-dir", str(stage_dir),
                        "--workers", str(eff_workers),
                    ]
                    if active_gpu_socket:
                        cmd.extend(["--gpu-socket", str(Path(active_gpu_socket).resolve())])
                    _run_streaming(cmd, "Persistent accelerated CellProfiler pool (local)", env=env_loc)
                    return

                rw_dirs: List[Path] = [stage_dir]
                if staging_mode == "shm" and Path("/dev/shm").is_dir():
                    rw_dirs.append(Path("/dev/shm"))
                if active_gpu_socket:
                    rw_dirs.append(Path(active_gpu_socket).resolve().parent)
                mount_flags = _collect_docker_mounts(ro_paths=ro_dirs, rw_paths=rw_dirs)
                extra_env: List[str] = []
                if c99_so_path.resolve().parent != KERNELS_DIR.resolve():
                    mount_flags.extend(["-v", f"{c99_so_path.resolve().parent}:{CONTAINER_SO_CACHE_DIR}:ro"])
                    extra_env.extend(["-e", f"CP_ACCEL_SO={CONTAINER_SO_CACHE_DIR}/{c99_so_path.name}"])
                cmd = [
                    "docker", "run", "--rm", f"--cpus={eff_workers}", *docker_user_flags(),
                    "-e", "HOME=/tmp", "-e", "MPLCONFIGDIR=/tmp/mpl",
                    "-e", f"PYTHONPATH={CONTAINER_PKG_ROOT}",
                    *extra_env,
                    "-e", "OMP_NUM_THREADS=1", "-e", "OPENBLAS_NUM_THREADS=1",
                    "-e", "MKL_NUM_THREADS=1", "-e", "NUMEXPR_NUM_THREADS=1",
                    "-e", "PYTHONHASHSEED=0", "-e", "PYTHONUNBUFFERED=1",
                    "-e", "MALLOC_MMAP_THRESHOLD_=67108864", "-e", "MALLOC_TRIM_THRESHOLD_=134217728",
                    *mount_flags,
                    "--entrypoint", "/opt/venv/bin/python3",
                    CP_DOCKER_IMAGE,
                    "-u", CONTAINER_WORKER_POOL,
                    "analysis",
                    "--cppipe", to_container_path(runtime_pipe),
                    "--load-data-csv", to_container_path(full_csv),
                    "--stage-dir", to_container_path(stage_dir),
                    "--workers", str(eff_workers),
                ]
                if active_gpu_socket:
                    cmd.extend(["--gpu-socket", to_container_path(active_gpu_socket)])
                _run_streaming(cmd, "Persistent accelerated CellProfiler pool")

            if eff_gpu != "cpu":
                sock_path = stage_dir / f"cuda_rpc_{os.getpid()}.sock"
                stats_path = stage_dir / "cuda_rpc_stats.json"
                with managed_cuda_rpc_server(
                    socket_path=sock_path,
                    n_streams=int(streams),
                    stats_out=stats_path,
                    gpu_device=eff_gpu,
                ) as sp:
                    _launch_pool(str(sp))
                if stats_path.is_file():
                    gpu_rpc_stats = json.loads(stats_path.read_text(encoding="utf-8"))
            else:
                _launch_pool("")

            summary = json.loads((stage_dir / "pool_summary.json").read_text(encoding="utf-8"))
            shard_dirs = [stage_dir / s for s in summary["shards"]]
            in_container_wall_sec = float(summary["wall_seconds"])
            cp_wall_sec = round(time.perf_counter() - t_cp0, 3)
        else:
            in_container_wall_sec = None
            n_shards = min(max(1, eff_workers), n_fovs)
            shard_indices = np.array_split(np.arange(n_fovs), n_shards)
            shard_tasks: List[Tuple[Path, Path]] = []
            for sid, idxs in enumerate(shard_indices):
                if len(idxs) == 0:
                    continue
                shard_ld = ld_df.iloc[idxs].reset_index(drop=True)
                csv_p = stage_dir / f"load_data_shard_{sid:03d}.csv"
                _write_container_load_data_csv(shard_ld, csv_p)
                shard_out = stage_dir / f"shard_{sid:03d}"
                shard_out.mkdir(parents=True, exist_ok=True)
                shard_tasks.append((csv_p, shard_out))

            with cf.ThreadPoolExecutor(max_workers=len(shard_tasks)) as pool:
                futs = [
                    pool.submit(
                        run_stock_cellprofiler_container, runtime_pipe, csv_p, shard_out, ro_dirs, [stage_dir]
                    )
                    for csv_p, shard_out in shard_tasks
                ]
                for fut in cf.as_completed(futs):
                    fut.result()
            shard_dirs = [t[1] for t in shard_tasks]
            cp_wall_sec = round(time.perf_counter() - t_cp0, 3)

        t_merge0 = time.perf_counter()
        merged_tables: List[Dict[str, Any]] = []
        if merge_csv:
            merged_tables = merge_shard_csvs(
                shard_dirs,
                ld_df,
                output_dir,
                write_parquet=write_parquet,
                n_workers=min(eff_workers, 16),
            )
        else:
            shards_dst = output_dir / "shards"
            if shards_dst.exists():
                shutil.rmtree(shards_dst)
            shards_dst.mkdir(parents=True, exist_ok=True)
            for sd in shard_dirs:
                shutil.move(str(sd), str(shards_dst / sd.name))
        merge_wall_sec = round(time.perf_counter() - t_merge0, 3)
        telemetry = recorder.stop_and_summarize()
        total_wall_sec = round(time.perf_counter() - t_total0, 3)

        receipt: Dict[str, Any] = {
            "docker_image": CP_DOCKER_IMAGE,
            "accelerated": bool(accelerated),
            "backend": "stock-cp428" if not accelerated else eff_gpu,
            "n_fovs": int(n_fovs),
            "n_workers": int(eff_workers),
            "image_size": [int(w_px), int(h_px)],
            "staging_mode": staging_mode,
            "analysis_wall_seconds": cp_wall_sec,
            "in_container_pool_wall_seconds": in_container_wall_sec,
            "merge_wall_seconds": merge_wall_sec,
            "total_wall_seconds": total_wall_sec,
            "fov_per_second": round(n_fovs / max(cp_wall_sec, 1e-6), 3),
            "tables": merged_tables,
            "gpu_rpc": gpu_rpc_stats,
            "telemetry": telemetry,
        }
        (output_dir / "cp4_cuda_receipt.json").write_text(json.dumps(receipt, indent=2), encoding="utf-8")
        return receipt
    finally:
        recorder.stop_and_summarize()
        shutil.rmtree(stage_dir, ignore_errors=True)


def run_plate(
    input_dir: Path,
    output_dir: Path,
    *,
    illum_cppipe: Union[Path, str] = "jump-5ch",
    analysis_cppipe: Union[Path, str] = "jump-5ch",
    plate_id: Optional[str] = None,
    channel_map: Optional[str] = None,
    workers: Union[int, str] = "auto",
    gpu: str = "auto",
    streams: int = 0,
    accelerated: bool = True,
    write_parquet: bool = True,
    disable_outlines: bool = True,
    disable_image_quality: bool = False,
    allow_incomplete_fovs: bool = False,
) -> Dict[str, Any]:
    """One-command zero-CSV execution: scan raw TIFF folder -> illumination `.npy` -> single-cell analysis."""
    from .discovery import build_load_data_csvs

    t0 = time.perf_counter()
    output_dir = Path(output_dir).resolve()
    illum_dir = output_dir / "illum"
    csv_dir = output_dir / "load_data"
    output_dir.mkdir(parents=True, exist_ok=True)

    is_jump_preset = str(analysis_cppipe).strip().lower() in ("jump-5ch", "jump", "cpg0002", "cpg0002-5ch")
    illum_csv, analysis_csv, resolved_plate, roles, n_fovs = build_load_data_csvs(
        input_dir=Path(input_dir),
        out_csv_dir=csv_dir,
        illum_dir=illum_dir,
        plate_id=plate_id,
        channel_map_spec=channel_map,
        use_jump_wgphalloidin_alias=is_jump_preset,
        allow_incomplete_fovs=allow_incomplete_fovs,
    )
    assert analysis_csv is not None
    print(
        f"[cp4-cuda] Auto-discovered plate={resolved_plate} · {n_fovs} FOVs · channels={','.join(roles)}",
        flush=True,
    )

    illum_res = run_illumination(
        cppipe=illum_cppipe,
        load_data_csv=illum_csv,
        output_dir=illum_dir,
        channels=roles,
        workers=workers,
        accelerated=accelerated,
    )
    analysis_res = run_analysis(
        cppipe=analysis_cppipe,
        load_data_csv=analysis_csv,
        output_dir=output_dir,
        workers=workers,
        gpu=gpu,
        streams=streams,
        accelerated=accelerated,
        merge_csv=True,
        write_parquet=write_parquet,
        disable_outlines=disable_outlines,
        disable_image_quality=disable_image_quality,
    )
    combined = {
        "plate_id": resolved_plate,
        "channels": roles,
        "n_fovs": n_fovs,
        "illumination": illum_res,
        "analysis": analysis_res,
        "end_to_end_wall_seconds": round(time.perf_counter() - t0, 3),
    }
    (output_dir / "cp4_cuda_plate_receipt.json").write_text(json.dumps(combined, indent=2), encoding="utf-8")
    return combined
