"""Standalone CellProfiler 4.2.8 CUDA + C99 runner, .cppipe normalizer, shard merger, and telemetry."""
from __future__ import annotations

from collections.abc import Mapping
import codecs
import concurrent.futures as cf
import contextlib
import csv
from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import platform
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from typing import Any, Dict, Iterable, Iterator, List, Optional, Sequence, Set, Tuple, Union
import urllib.request
import uuid
import warnings

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.csv as pacsv
import pyarrow.parquet as pq
from PIL import Image as PILImage

from .runtime_resources import (
    WorkerBudget,
    compute_worker_budget,
    cross_platform_file_lock,
    docker_user_flags,
    find_nvidia_smi,
    format_docker_host_path,
    get_mp_context,
    is_windows,
    make_stage_dir,
    resolve_local_cp_python,
    select_workers_for_plate,
    to_container_path,
    use_local_cellprofiler,
)

CP_DOCKER_IMAGE = os.environ.get("CP_FAST_DOCKER_IMAGE", "cellprofiler/cellprofiler:4.2.8")
CP_LOCAL_PYTHON = Path(os.environ.get("CP_LOCAL_PYTHON", "/opt/venv/bin/python3"))

PKG_DIR = Path(__file__).resolve().parent
KERNELS_DIR = PKG_DIR / "kernels"
PREBUILT_LINUX_X86_64_DIR = KERNELS_DIR / "prebuilt" / "linux_x86_64"
PREBUILT_WIN_AMD64_DIR = KERNELS_DIR / "prebuilt" / "win_amd64"
PIPELINES_DIR = PKG_DIR / "pipelines"
CP_ACCEL_SRC = KERNELS_DIR / "_cp_kernels.c"
CP_ACCEL_SO = KERNELS_DIR / "_cp_kernels_cp428.so"
CP_WORKER_POOL_SCRIPT = KERNELS_DIR / "cp_worker_pool.py"
CP_GPU_SERVER_SCRIPT = KERNELS_DIR / "gpu_rpc_server.py"

CONTAINER_PKG_ROOT = "/opt/cp4_fast"
CONTAINER_PKG_MOUNT = f"{CONTAINER_PKG_ROOT}/cellprofiler_fast"
CONTAINER_WORKER_POOL = f"{CONTAINER_PKG_MOUNT}/kernels/cp_worker_pool.py"
CONTAINER_SO_CACHE_DIR = "/opt/cp4_fast_so_cache"

_DOCKER_IMAGE_VERIFIED = False
_DOCKER_DAEMON_CHECKED: Optional[bool] = None
_DOCKER_GPUS_CHECKED: Optional[bool] = None
_C99_COMPILE_LOCK = threading.Lock()


@dataclass
class RunResult(Mapping[str, Any]):
    """Structured result returned by `cellprofiler_fast.run()` (supports both attribute and dict access)."""

    wall_seconds: float
    analysis_wall_seconds: float
    output_dir: Path
    output_csvs: Dict[str, Path]
    output_parquets: Dict[str, Path]
    fallback_warnings: List[str]
    device: str
    container_backend: str
    n_fovs: int
    n_workers: int
    receipt: Dict[str, Any]

    def __getitem__(self, key: str) -> Any:
        return self.receipt[key]

    def __iter__(self) -> Iterator[str]:
        return iter(self.receipt)

    def __len__(self) -> int:
        return len(self.receipt)

    def to_dict(self) -> Dict[str, Any]:
        return dict(self.receipt)


def _user_cache_dir(*, create: bool = True) -> Path:
    base = Path(os.environ.get("CP_FAST_CACHE_DIR") or os.environ.get("XDG_CACHE_HOME") or (Path.home() / ".cache"))
    d = base / "cellprofiler-fast"
    if create:
        d.mkdir(parents=True, exist_ok=True)
    return d


def c99_source_hash() -> str:
    """Return 12-hex SHA-256 digest of `_cp_kernels.c` (LF-normalized) for cross-platform cache isolation."""
    return hashlib.sha256(CP_ACCEL_SRC.read_bytes().replace(b"\r\n", b"\n")).hexdigest()[:12]


def prebuilt_c99_so_path() -> Path:
    """Return packaged portable `-march=haswell` container C99 `.so` path for current `.c` hash."""
    return PREBUILT_LINUX_X86_64_DIR / f"_cp_kernels_cp428_{c99_source_hash()}.so"


def prebuilt_c99_dll_path() -> Path:
    """Return packaged portable `-march=haswell` native Windows x64 C99 `.dll` path for current `.c` hash."""
    return PREBUILT_WIN_AMD64_DIR / f"_cp_kernels_cp428_{c99_source_hash()}.dll"


def has_usable_prebuilt_c99_so() -> bool:
    """Return True if a hash-matched precompiled x86_64 container C99 `.so` is bundled."""
    return platform.machine().lower() in ("x86_64", "amd64") and prebuilt_c99_so_path().is_file()


def has_usable_prebuilt_c99_dll() -> bool:
    """Return True if a hash-matched precompiled Windows x64 C99 `.dll` is bundled."""
    return platform.machine().lower() in ("x86_64", "amd64") and prebuilt_c99_dll_path().is_file()


def _local_cp_python() -> str:
    """Return the Python executable to invoke when running under `backend='local'`."""
    resolved = resolve_local_cp_python()
    if resolved is not None:
        return str(resolved)
    if CP_LOCAL_PYTHON.is_file():
        return str(CP_LOCAL_PYTHON)
    return sys.executable


@contextlib.contextmanager
def _file_lock(lock_path: Path, thread_lock: Optional[threading.Lock] = None) -> Iterator[None]:
    with cross_platform_file_lock(lock_path, thread_lock):
        yield


def _docker_daemon_usable() -> bool:
    global _DOCKER_DAEMON_CHECKED
    if _DOCKER_DAEMON_CHECKED is not None:
        return _DOCKER_DAEMON_CHECKED
    if not shutil.which("docker"):
        _DOCKER_DAEMON_CHECKED = False
        return False
    chk = subprocess.run(
        ["docker", "info"],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        check=False,
    )
    _DOCKER_DAEMON_CHECKED = chk.returncode == 0
    return _DOCKER_DAEMON_CHECKED


def _docker_gpus_usable() -> bool:
    """Return True if Docker (`--gpus all`) can expose NVIDIA GPUs inside `CP_DOCKER_IMAGE`."""
    global _DOCKER_GPUS_CHECKED
    if _DOCKER_GPUS_CHECKED is not None:
        return _DOCKER_GPUS_CHECKED
    if not _docker_daemon_usable():
        _DOCKER_GPUS_CHECKED = False
        return False
    try:
        ensure_docker_image()
        chk = subprocess.run(
            ["docker", "run", "--rm", "--gpus", "all", "--entrypoint", "/bin/true", CP_DOCKER_IMAGE],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=25.0,
            check=False,
        )
        _DOCKER_GPUS_CHECKED = chk.returncode == 0
    except Exception:
        _DOCKER_GPUS_CHECKED = False
    return _DOCKER_GPUS_CHECKED


def _docker_shm_flags(eff_workers: int, budget: WorkerBudget, rw_dirs: Sequence[Path]) -> List[str]:
    """Return `['--shm-size=<N>m']` whenever host `/dev/shm` is not bind-mounted into Docker.

    Docker defaults container `/dev/shm` to 64 MiB, whereas each `CudaRpcClient` worker allocates
    an 80 MiB ring buffer and illumination map-reduce uses `/dev/shm` mmap when >= 512 MiB is free.
    """
    if any(str(p) == "/dev/shm" for p in rw_dirs):
        return []
    shm_mib = min(
        max(1024, int(eff_workers) * 160 + 256),
        max(1024, int(budget.effective_ram_gb * 384)),
    )
    return [f"--shm-size={shm_mib}m"]


def resolve_container_backend(backend: Optional[str] = None) -> Tuple[str, Optional[str]]:
    """Resolve `'auto'`, `'docker'`, `'apptainer'`, `'singularity'`, or `'local'` to `(kind, binary_path)`."""
    raw = (backend if backend is not None else os.environ.get("CP_FAST_BACKEND", "auto")).strip().lower()
    if raw == "local":
        return "local", None
    if raw == "docker":
        dbin = shutil.which("docker")
        if not dbin:
            raise RuntimeError("Requested `--backend docker`, but `docker` CLI was not found on PATH.")
        return "docker", dbin
    if raw in ("apptainer", "singularity"):
        abin = shutil.which(raw) or shutil.which("apptainer") or shutil.which("singularity")
        if not abin:
            raise RuntimeError(
                f"Requested `--backend {raw}`, but neither `apptainer` nor `singularity` was found on PATH."
            )
        return "apptainer", abin
    if raw != "auto":
        raise ValueError(f"Unsupported container backend {backend!r}; expected 'auto', 'docker', 'apptainer', or 'local'.")

    if use_local_cellprofiler():
        return "local", None
    if _docker_daemon_usable():
        return "docker", shutil.which("docker")
    abin = shutil.which("apptainer") or shutil.which("singularity")
    if abin:
        return "apptainer", abin
    if shutil.which("docker"):
        return "docker", shutil.which("docker")
    raise RuntimeError(
        "No container runtime found. Install Docker Engine / Docker Desktop, install Apptainer / Singularity "
        "(HPC clusters), or run directly inside a CellProfiler 4.2.8 environment."
    )


def ensure_apptainer_sif(apptainer_bin: Optional[str] = None) -> Path:
    """Return cached Apptainer/Singularity `.sif` image for `cellprofiler/cellprofiler:4.2.8`, pulling if needed."""
    env_sif = os.environ.get("CP_FAST_APPTAINER_SIF", "").strip()
    if env_sif:
        p = Path(env_sif).resolve()
        if not p.is_file():
            raise FileNotFoundError(f"CP_FAST_APPTAINER_SIF does not exist: {p}")
        return p
    abin = apptainer_bin or shutil.which("apptainer") or shutil.which("singularity")
    if not abin:
        raise RuntimeError("Neither `apptainer` nor `singularity` CLI found on PATH.")
    cache_dir = _user_cache_dir(create=True)
    safe_tag = re.sub(r"[^A-Za-z0-9_.-]+", "_", CP_DOCKER_IMAGE)
    sif_path = cache_dir / f"{safe_tag}.sif"
    if sif_path.is_file() and sif_path.stat().st_size > 0:
        return sif_path
    with _file_lock(cache_dir / f".pull_{safe_tag}.lock"):
        if sif_path.is_file() and sif_path.stat().st_size > 0:
            return sif_path
        uri = os.environ.get("CP_FAST_APPTAINER_URI", f"docker://{CP_DOCKER_IMAGE}")
        tmp_sif = cache_dir / f".{safe_tag}_{os.getpid()}_{uuid.uuid4().hex[:8]}.sif"
        print(f"[cp4-fast] Pulling {uri} into Apptainer SIF {sif_path} (one-time setup)...", flush=True)
        proc = subprocess.run([abin, "pull", str(tmp_sif), uri], check=False)
        if proc.returncode != 0 or not tmp_sif.is_file():
            tmp_sif.unlink(missing_ok=True)
            raise RuntimeError(f"Apptainer failed to pull {uri} (exit {proc.returncode})")
        os.replace(tmp_sif, sif_path)
        return sif_path


def ensure_container_runtime(backend: str = "auto") -> Tuple[str, Optional[str], Optional[Path]]:
    """Ensure the selected execution runtime (`local`, `docker`, or `apptainer`) and image are ready."""
    kind, bin_path = resolve_container_backend(backend)
    if kind == "local":
        return "local", None, None
    if kind == "docker":
        ensure_docker_image()
        return "docker", bin_path, None
    sif_path = ensure_apptainer_sif(bin_path)
    return "apptainer", bin_path, sif_path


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
        print(f"[cp4-fast] Pulling official {CP_DOCKER_IMAGE} Docker image (one-time setup)...", flush=True)
        pull = subprocess.run(["docker", "pull", CP_DOCKER_IMAGE], check=False)
        if pull.returncode != 0:
            raise RuntimeError(f"Failed to pull Docker image {CP_DOCKER_IMAGE}")
    _DOCKER_IMAGE_VERIFIED = True


def _resolve_c99_so_target(force: bool = False, *, windows_native: bool = False) -> Path:
    """Return hash-verified target path for `_cp_kernels_cp428_<sha12>.{so,dll}`."""
    h = c99_source_hash()
    ext = "dll" if windows_native else "so"
    cache_so = _user_cache_dir(create=False) / f"_cp_kernels_cp428_{h}.{ext}"
    if not force:
        if cache_so.is_file():
            return cache_so
        if windows_native:
            if has_usable_prebuilt_c99_dll():
                return prebuilt_c99_dll_path()
        elif has_usable_prebuilt_c99_so():
            return prebuilt_c99_so_path()
    return _user_cache_dir(create=True) / f"_cp_kernels_cp428_{h}.{ext}"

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
        self._smi_bin: Optional[str] = find_nvidia_smi() if self.gpu_id is not None else None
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
            if hasattr(os, "getloadavg"):
                try:
                    self.load1_samples.append(round(os.getloadavg()[0], 2))
                except (AttributeError, OSError):
                    pass
            if self.gpu_id is not None and self._smi_bin:
                try:
                    proc = subprocess.run(
                        [
                            self._smi_bin,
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


def _clean_save_subdir(raw: str) -> str:
    """Trim separators from a SaveImages `Default Output Folder sub-folder` path without eating the
    backslash of a leading metadata tag (`\\g<Plate>/maps` must stay `\\g<Plate>/maps`)."""
    s = str(raw).strip("/").rstrip("\\")
    while s.startswith("\\") and not s.startswith("\\g<"):
        s = s[1:].lstrip("/")
    return s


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
    disabled_outline_outputs: Set[str] = set()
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

        elif mod_name == "CreateBatchFiles":
            # CreateBatchFiles.prepare_run writes a batch file and returns False outside batch mode,
            # aborting single-host headless execution in both stock and accelerated runs.
            out_mod[0] = out_mod[0].replace("|enabled:True|", "|enabled:False|")

        elif mod_name == "MeasureImageQuality" and disable_image_quality:
            out_mod[0] = out_mod[0].replace("|enabled:True|", "|enabled:False|")

        elif mod_name == "MeasureColocalization":
            out_mod = _normalize_measure_colocalization_module(out_mod, cp3_enc)

        elif mod_name == "OverlayOutlines" and disable_outlines:
            out_mod[0] = out_mod[0].replace("|enabled:True|", "|enabled:False|")
            for ln in out_mod[1:]:
                if ":" in ln:
                    k, v = ln.split(":", 1)
                    if k.strip() == "Name the output image":
                        out_nm = decode_cp3_value(v.strip()).strip()
                        if out_nm:
                            disabled_outline_outputs.add(out_nm)

        elif mod_name == "SaveImages":
            is_outline_save = False
            for ln in out_mod[1:]:
                if ":" in ln:
                    k, v = ln.split(":", 1)
                    ks = k.strip()
                    vs = decode_cp3_value(v.strip()).strip()
                    if ks == "Select the image to save" and ("Outline" in vs or vs in disabled_outline_outputs):
                        is_outline_save = True
            if disable_outlines and is_outline_save:
                out_mod[0] = out_mod[0].replace("|enabled:True|", "|enabled:False|")
            else:
                out_mod = _set_save_images_overwrite_yes(out_mod, cp3_enc)

        normalized_modules.append(out_mod)

    out_text = "".join(header) + "".join("".join(m) for m in normalized_modules)
    dst_cppipe.parent.mkdir(parents=True, exist_ok=True)
    dst_cppipe.write_bytes(out_text.encode("utf-8"))
    return dst_cppipe


# Official CellProfiler 4.2.8 renamed/legacy module aliases (mirrors cellprofiler_core.utilities.core.modules)
_CP428_RENAMED_MODULES: Dict[str, str] = {
    "ApplyThreshold": "Threshold",
    "CalculateImageOverlap": "MeasureImageOverlap",
    "CropObjects": "SaveCroppedObjects",
    "Dilation": "DilateImage",
    "Erosion": "ErodeImage",
    "MeasureCorrelation": "MeasureColocalization",
    "MeasureNeurons": "MeasureObjectSkeleton",
    "MeasureObjectRadialDistribution": "MeasureObjectIntensityDistribution",
    "NoiseReduction": "ReduceNoise",
    "ReassignObjectNumbers": "SplitOrMergeObjects",
    "SplitIntoContiguousObjects": "SplitOrMergeObjects",
}

# Complete 94-module CellProfiler 4.2.8 catalog + official renamed/replaced legacy aliases
_CP428_KNOWN_MODULES: Set[str] = {
    "Align", "CalculateMath", "CalculateStatistics", "ClassifyObjects", "Closing", "ColorToGray",
    "CombineObjects", "ConvertImageToObjects", "ConvertObjectsToImage", "CorrectIlluminationApply",
    "CorrectIlluminationCalculate", "CreateBatchFiles", "Crop", "DefineGrid", "DilateImage",
    "DilateObjects", "DisplayDataOnImage", "DisplayDensityPlot", "DisplayHistogram", "DisplayPlatemap",
    "DisplayScatterPlot", "EditObjectsManually", "EnhanceEdges", "EnhanceOrSuppressFeatures",
    "ErodeImage", "ErodeObjects", "ExpandOrShrinkObjects", "ExportToDatabase", "ExportToSpreadsheet",
    "FillObjects", "FilterObjects", "FindMaxima", "FlagImage", "FlipAndRotate", "GaussianFilter",
    "GrayToColor", "Groups", "IdentifyDeadWorms", "IdentifyObjectsInGrid", "IdentifyObjectsManually",
    "IdentifyPrimaryObjects", "IdentifySecondaryObjects", "IdentifyTertiaryObjects", "ImageMath",
    "Images", "InvertForPrinting", "LabelImages", "LoadData", "MakeProjection", "MaskImage",
    "MaskObjects", "MatchTemplate", "MeasureColocalization", "MeasureGranularity",
    "MeasureImageAreaOccupied", "MeasureImageIntensity", "MeasureImageOverlap", "MeasureImageQuality",
    "MeasureImageSkeleton", "MeasureObjectIntensity", "MeasureObjectIntensityDistribution",
    "MeasureObjectNeighbors", "MeasureObjectOverlap", "MeasureObjectSizeShape", "MeasureObjectSkeleton",
    "MeasureTexture", "MedialAxis", "MedianFilter", "Metadata", "Morph", "MorphologicalSkeleton",
    "NamesAndTypes", "Opening", "OverlayObjects", "OverlayOutlines", "ReduceNoise", "RelateObjects",
    "RemoveHoles", "RescaleIntensity", "Resize", "ResizeObjects", "RunImageJMacro",
    "SaveCroppedObjects", "SaveImages", "ShrinkToObjectCenters", "Smooth", "SplitOrMergeObjects",
    "StraightenWorms", "Threshold", "Tile", "TrackObjects", "UnmixColors", "UntangleWorms",
    "Watershed",
    # Official CP 4.2.8 replaced_modules & deprecated aliases
    "FileNameMetadata", "GroupMovieFrames", "IdentifyPrimLoG", "LoadImageDirectory", "LoadImages",
    "LoadSingleImage",
    *_CP428_RENAMED_MODULES.keys(),
}

_CP428_IMAGE_PROVIDERS: Set[str] = {
    "Enter the image name",
    "Name the averaged image",
    "Name the blue image",
    "Name the branchpoint image",
    "Name the dilated image",
    "Name the first output image",
    "Name the green image",
    "Name the inverted color image",
    "Name the non-overlapped outlines image",
    "Name the output image",
    "Name the output image that has the measurements displayed",
    "Name the output straightened image",
    "Name the overlapped outline image",
    "Name the red image",
    "Name the second output image",
    "Name to assign these images",
    "Name to assign this image",
    "Output",
    "Output image name",
    "Select the input binary image",
    "What should CellProfiler call the loaded image?",
    "Channel name",
    "Red image name",
    "Green image name",
    "Blue image name",
}

_CP428_SINGLE_CONSUMERS: Set[str] = {
    "Image",
    "Image to crop",
    "Input",
    "Intensity image",
    "Markers",
    "Mask",
    "Reference Image",
    "Select an additional image to tile",
    "Select an image to measure",
    "Select an image to send to your macro",
    "Select an input image",
    "Select an input image to straighten",
    "Select image for mask",
    "Select image on which to display outlines",
    "Select image to match in maximum intensity",
    "Select the additional image",
    "Select the additional image?",
    "Select the blue image",
    "Select the color image",
    "Select the first image",
    "Select the first input image",
    "Select the grayscale image to guide merging",
    "Select the green image",
    "Select the guiding image",
    "Select the illumination function",
    "Select the image",
    "Select the image on which to display the grid",
    "Select the image on which to display the measurements",
    "Select the image that determines brightness",
    "Select the image to be colored blue",
    "Select the image to be colored cyan",
    "Select the image to be colored green",
    "Select the image to be colored magenta",
    "Select the image to be colored red",
    "Select the image to be colored yellow",
    "Select the image to be used as the ground truth basis for calculating the amount of overlap",
    "Select the image to be used to test for overlap",
    "Select the image to display when drawing",
    "Select the image to save",
    "Select the image to use as a mask",
    "Select the image to use as the identifier",
    "Select the image with a cropping mask",
    "Select the image with the desired dimensions",
    "Select the input color image",
    "Select the input image",
    "Select the masking image",
    "Select the red image",
    "Select the second image",
    "Select the second input image",
    "Select the skeletonized image",
    "Select the third image",
}

_CP428_LIST_CONSUMERS: Set[str] = {
    "Select binary images to measure",
    "Select images to measure",
    "Select the images to measure",
}

_IMAGEMATH_UNARY_OPS: Set[str] = {
    "Invert",
    "Log transform (base 2)",
    "Log transform (legacy)",
    "Not",
}

_IGNORED_IMAGE_TOKENS: Set[str] = {
    "",
    "None",
    "Leave blank",
    "Leave this black",
    "Do not use",
    "From image filename",
}


def _validate_load_data_against_cppipe(
    cppipe_path: Path,
    ld_df: pd.DataFrame,
    *,
    disable_outlines: bool = False,
    disable_image_quality: bool = False,
) -> None:
    """Fail closed before container launch if `ld_df` is missing image columns required by `cppipe_path`."""
    raw_text = Path(cppipe_path).read_bytes().decode("utf-8")
    _, modules = _split_cppipe_modules(raw_text)
    has_load_data = False
    has_unknown_plugin_module = False
    produced: Set[str] = set()
    disabled_outline_outputs: Set[str] = set()
    required_external: List[str] = []

    for mod in modules:
        if "|enabled:False|" in mod[0]:
            continue
        hm = _MODULE_HEADER_RE.match(mod[0].rstrip("\r\n"))
        if hm is None:
            continue
        raw_mod_name = hm.group(1)
        if raw_mod_name == "LoadData":
            has_load_data = True
            continue
        if raw_mod_name not in _CP428_KNOWN_MODULES:
            has_unknown_plugin_module = True
        mod_name = _CP428_RENAMED_MODULES.get(raw_mod_name, raw_mod_name)

        # First pass over module settings to capture conditional GUI toggle values
        parsed_pairs: List[Tuple[str, str]] = []
        mod_kv: Dict[str, str] = {}
        for ln in mod[1:]:
            if ":" not in ln:
                continue
            k, v = ln.split(":", 1)
            ks = k.strip()
            val = decode_cp3_value(v.strip()).strip()
            parsed_pairs.append((ks, val))
            mod_kv[ks] = val

        # Mirror prepare_runtime_cppipe module disabling when called from run_analysis
        if mod_name == "MeasureImageQuality" and disable_image_quality:
            continue
        if mod_name == "OverlayOutlines" and disable_outlines:
            out_nm = mod_kv.get("Name the output image", "")
            if out_nm:
                disabled_outline_outputs.add(out_nm)
            continue
        if mod_name == "SaveImages" and disable_outlines:
            saved_img = mod_kv.get("Select the image to save", "")
            is_outline_save = "Outline" in saved_img or saved_img in disabled_outline_outputs
            if is_outline_save:
                continue

        mod_produced: Set[str] = set()
        mod_consumed: List[str] = []

        # Sequential state for repeated ImageMath operand pairs
        im_operation = mod_kv.get("Operation", "")
        im_operand_kind = "Image"
        im_select_idx = 0

        for ks, val in parsed_pairs:
            # Module-specific conditional visibility gating (exact CP 4.2.8 visible_settings() rules)
            if mod_name == "OverlayOutlines":
                if (
                    ks == "Select image on which to display outlines"
                    and mod_kv.get("Display outlines on a blank image?", "No").lower() == "yes"
                ):
                    continue
            elif mod_name == "ImageMath":
                if ks == "Operation":
                    im_operation = val
                    continue
                if ks == "Image or measurement?":
                    im_operand_kind = val
                    continue
                if ks == "Select the image":
                    im_select_idx += 1
                    if im_operation in _IMAGEMATH_UNARY_OPS and im_select_idx > 1:
                        continue
                    if im_operand_kind != "Image":
                        continue
            elif mod_name == "MeasureImageQuality":
                if (
                    ks in _CP428_LIST_CONSUMERS
                    and mod_kv.get("Calculate metrics for which images?", "Select...") == "All loaded images"
                ):
                    continue
            elif mod_name == "MeasureImageAreaOccupied":
                if (
                    ks == "Select binary images to measure"
                    and mod_kv.get("Measure the area occupied by", "Binary Image") == "Objects"
                ):
                    continue
            elif mod_name == "SaveImages":
                if ks in ("Select image name for file prefix", "Select image name to use as a prefix"):
                    if (
                        mod_kv.get("Select method for constructing file names", "") == "From image filename"
                        and val not in _IGNORED_IMAGE_TOKENS
                    ):
                        mod_consumed.append(val)
                    continue
            elif mod_name == "SaveCroppedObjects":
                if (
                    ks == "Image to crop"
                    and mod_kv.get("Do you want to save cropped images or object masks?", "Images") != "Images"
                ):
                    continue
                if ks in ("Select image name for file prefix", "Select image name to use as a prefix"):
                    if (
                        mod_kv.get("Prefix saved crop image name with input image name?", "No").lower() == "yes"
                        and val not in _IGNORED_IMAGE_TOKENS
                    ):
                        mod_consumed.append(val)
                    continue
            elif mod_name == "Crop":
                shape = mod_kv.get("Select the cropping shape", "Rectangle")
                if ks == "Select the masking image" and shape != "Image":
                    continue
                if ks == "Select the image with a cropping mask" and shape != "Previous cropping":
                    continue
            elif mod_name == "DefineGrid":
                if ks == "Select the image to display when drawing":
                    if not (
                        mod_kv.get("Select the method to define the grid", "Automatic") == "Manual"
                        and mod_kv.get("Select the method to define the grid manually", "Mouse") == "Mouse"
                    ):
                        continue
            elif mod_name == "EditObjectsManually":
                if (
                    ks == "Select the guiding image"
                    and mod_kv.get("Display a guiding image?", "Yes").lower() != "yes"
                ):
                    continue
            elif mod_name == "ExportToSpreadsheet":
                if ks == "Select the image to use as the identifier":
                    if not (
                        mod_kv.get("Create a GenePattern GCT file?", "No").lower() == "yes"
                        and mod_kv.get("Select source of sample row name", "Metadata") == "Image filename"
                    ):
                        continue
            elif mod_name == "FindMaxima":
                if (
                    ks == "Select the image to use as a mask"
                    and mod_kv.get("Method for excluding background", "Threshold") != "Mask"
                ):
                    continue
            elif mod_name == "GrayToColor":
                scheme = mod_kv.get("Select a color scheme", "RGB")
                if ks in (
                    "Select the image to be colored red",
                    "Select the image to be colored green",
                    "Select the image to be colored blue",
                ) and scheme != "RGB":
                    continue
                if ks in (
                    "Select the image to be colored cyan",
                    "Select the image to be colored magenta",
                    "Select the image to be colored yellow",
                    "Select the image that determines brightness",
                ) and scheme != "CMYK":
                    continue
                if ks == "Image name" and scheme not in ("Stack", "Composite"):
                    continue
            elif mod_name == "InvertForPrinting":
                in_type = mod_kv.get("Input image type", "Color")
                if ks == "Select the color image" and in_type != "Color":
                    continue
                if ks == "Select the red image" and not (
                    in_type == "Grayscale" and mod_kv.get("Use a red image?", "Yes").lower() == "yes"
                ):
                    continue
                if ks == "Select the green image" and not (
                    in_type == "Grayscale" and mod_kv.get("Use a green image?", "Yes").lower() == "yes"
                ):
                    continue
                if ks == "Select the blue image" and not (
                    in_type == "Grayscale" and mod_kv.get("Use a blue image?", "Yes").lower() == "yes"
                ):
                    continue
            elif mod_name == "MaskImage":
                if (
                    ks == "Select image for mask"
                    and mod_kv.get("Use objects or an image as a mask?", "Objects") != "Image"
                ):
                    continue
            elif mod_name == "MaskObjects":
                if (
                    ks == "Select the masking image"
                    and mod_kv.get(
                        "Mask using a region defined by other objects or by binary image?", "Objects"
                    )
                    != "Image"
                ):
                    continue
            elif mod_name == "MeasureObjectSkeleton":
                if (
                    ks == "Intensity image"
                    and mod_kv.get("Export the skeleton graph relationships?", "No").lower() != "yes"
                ):
                    continue
            elif mod_name == "RescaleIntensity":
                if (
                    ks == "Select image to match in maximum intensity"
                    and mod_kv.get("Rescaling method", "")
                    != "Match the image's maximum to another image's maximum"
                ):
                    continue
            elif mod_name == "Resize":
                if ks == "Select the image with the desired dimensions":
                    if not (
                        mod_kv.get("Resizing method", "") == "Resize by specifying desired final dimensions"
                        and mod_kv.get("Method to specify the dimensions", "Manual") == "Image"
                    ):
                        continue
            elif mod_name == "ResizeObjects":
                if (
                    ks == "Select the image with the desired dimensions"
                    and mod_kv.get("Method", "Factor") != "Match Image"
                ):
                    continue
            elif mod_name == "SplitOrMergeObjects":
                if ks == "Select the grayscale image to guide merging":
                    if not (
                        mod_kv.get("Operation", "Merge") == "Merge"
                        and mod_kv.get("Merging method", "Distance") == "Distance"
                        and mod_kv.get("Merge using a grayscale image?", "No").lower() == "yes"
                    ):
                        continue
            elif mod_name == "Watershed":
                if ks in ("Markers", "Mask") and mod_kv.get("Generate from", "Distance") != "Markers":
                    continue
                if ks == "Reference Image":
                    if not (
                        mod_kv.get("Use advanced settings?", "No").lower() == "yes"
                        and mod_kv.get("Declump method", "Shape") == "Intensity"
                    ):
                        continue

            if val in _IGNORED_IMAGE_TOKENS:
                continue

            if ks == "Image name":
                if mod_name == "ColorToGray":
                    mod_produced.add(val)
                elif mod_name == "GrayToColor":
                    mod_consumed.append(val)
            elif ks in _CP428_IMAGE_PROVIDERS:
                mod_produced.add(val)
            elif ks in _CP428_LIST_CONSUMERS:
                for item in val.split(","):
                    tok = item.strip()
                    if tok not in _IGNORED_IMAGE_TOKENS:
                        mod_consumed.append(tok)
            elif ks in _CP428_SINGLE_CONSUMERS:
                mod_consumed.append(val)

        for img_name in mod_consumed:
            if img_name not in produced and img_name not in required_external:
                required_external.append(img_name)
        produced.update(mod_produced)

    if not has_load_data or not required_external:
        return
    ld_cols = set(ld_df.columns)
    missing = [
        img
        for img in required_external
        if f"FileName_{img}" not in ld_cols and f"URL_{img}" not in ld_cols
    ]
    if missing:
        msg = (
            f"LoadData CSV is missing image column(s) required by pipeline {Path(cppipe_path).name}: "
            f"{', '.join(missing)} (expected FileName_<Image> or URL_<Image>)."
        )
        if has_unknown_plugin_module:
            warnings.warn(f"[cp4-fast] Custom plugin module detected; {msg}", RuntimeWarning, stacklevel=2)
            return
        raise ValueError(msg)


def ensure_cp_accel_so(force: bool = False, *, backend: str = "auto") -> Path:
    """Return prebuilt or cached `_cp_kernels_cp428_<sha12>.{so,dll}`, compiling if needed."""
    h = c99_source_hash()
    windows_native = False
    if is_windows():
        try:
            resolved_kind, _ = resolve_container_backend(backend)
            windows_native = resolved_kind == "local"
        except RuntimeError:
            windows_native = False

    if not force:
        target_so = _resolve_c99_so_target(force=False, windows_native=windows_native)
        if target_so.is_file():
            return target_so

    lock_file = _user_cache_dir(create=True) / f".compile_c99_{h}.lock"
    with _file_lock(lock_file, _C99_COMPILE_LOCK):
        if not force:
            target_so = _resolve_c99_so_target(force=False, windows_native=windows_native)
            if target_so.is_file():
                return target_so
        ext = "dll" if windows_native else "so"
        target_so = _user_cache_dir(create=True) / f"_cp_kernels_cp428_{h}.{ext}"

        kind, bin_path, sif_path = ensure_container_runtime(backend)
        windows_native = is_windows() and kind == "local"
        ext = "dll" if windows_native else "so"
        target_so = _user_cache_dir(create=True) / f"_cp_kernels_cp428_{h}.{ext}"
        tmp_so = target_so.parent / f"._cp_kernels_cp428_{h}_{os.getpid()}_{uuid.uuid4().hex[:8]}.{ext}"
        march = os.environ.get("CP_ACCEL_MARCH", "haswell").strip()
        extra_cflags = [tok for tok in os.environ.get("CP_ACCEL_EXTRA_CFLAGS", "").split() if tok]
        arch_flags = [f"-march={march}", *extra_cflags]
        if platform.machine().lower() in ("x86_64", "amd64") and "-mno-avx512f" not in arch_flags:
            arch_flags.append("-mno-avx512f")

        if kind == "local":
            if windows_native:
                cmd = [
                    "gcc", "-O3", *arch_flags, "-ffp-contract=off", "-fno-math-errno",
                    "-D__USE_MINGW_ANSI_STDIO=1", "-Wall", "-Wextra", "-shared",
                    "-static-libgcc", "-Wl,--export-all-symbols",
                    "-o", str(tmp_so), str(CP_ACCEL_SRC), "-lm",
                ]
            else:
                cmd = [
                    "gcc", "-O3", *arch_flags, "-ffp-contract=off", "-fno-math-errno",
                    "-Wall", "-Wextra", "-shared", "-fPIC", "-o", str(tmp_so), str(CP_ACCEL_SRC), "-lm",
                ]
            proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
        elif kind == "apptainer":
            assert bin_path is not None and sif_path is not None
            binds = ["-B", f"{target_so.parent.resolve()}:{to_container_path(target_so.parent)}:rw"]
            if target_so.parent.resolve() != KERNELS_DIR.resolve():
                binds.extend(["-B", f"{KERNELS_DIR.resolve()}:{to_container_path(KERNELS_DIR)}:ro"])
            cmd = [
                bin_path, "exec", "--cleanenv", *binds, str(sif_path),
                "gcc", "-O3", *arch_flags, "-ffp-contract=off", "-fno-math-errno",
                "-Wall", "-Wextra", "-shared", "-fPIC",
                "-o", to_container_path(tmp_so), to_container_path(CP_ACCEL_SRC), "-lm",
            ]
            proc = subprocess.run(cmd, env=_apptainer_env(), capture_output=True, text=True, check=False)
        else:
            mounts = ["-v", f"{format_docker_host_path(target_so.parent)}:{to_container_path(target_so.parent)}:rw"]
            if target_so.parent.resolve() != KERNELS_DIR.resolve():
                mounts.extend(["-v", f"{format_docker_host_path(KERNELS_DIR)}:{to_container_path(KERNELS_DIR)}:ro"])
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
    """Resolve `'auto'`, `'cuda'`, `'cuda:N'`, or `'cpu'` to an explicit target (Linux & native Windows)."""
    raw = (gpu if gpu is not None else os.environ.get("CELLPROFILER_GPU_DEVICE", "auto")).strip().lower()
    if raw in ("cpu", "none", "off", "false"):
        return "cpu"
    if raw == "cuda":
        raw = "cuda:0"
    if sys.platform == "darwin":
        if raw == "auto":
            if verbose:
                print("[cp4-fast] macOS host detected -> using accelerated C99 + in-RAM HDF5 CPU backend (--gpu cpu)", flush=True)
            return "cpu"
        raise RuntimeError(
            f"Requested CUDA GPU backend ({raw}) on macOS, where NVIDIA CUDA is unavailable. Use `--gpu cpu`."
        )

    from .kernels.gpu_rpc_server import find_nvcc, has_usable_prebuilt_cuda_so, resolve_cuda_so_target

    if is_windows():
        if raw != "auto":
            if not has_usable_prebuilt_cuda_so(for_container=True):
                raise RuntimeError(
                    f"Requested CUDA GPU backend ({raw}) on Windows, but no prebuilt Linux x86_64 CUDA fatbinary is bundled."
                )
            if not _docker_gpus_usable():
                raise RuntimeError(
                    f"Requested CUDA GPU backend ({raw}) on Windows, but `docker run --gpus all` failed. "
                    "Enable Docker Desktop WSL2 GPU support with an NVIDIA Windows driver, or use `--gpu cpu`."
                )
            return raw

        smi_bin = find_nvidia_smi()
        if not smi_bin:
            if verbose:
                print("[cp4-fast] No NVIDIA GPU detected on Windows -> using accelerated C99 + in-RAM HDF5 CPU backend (--gpu cpu)", flush=True)
            return "cpu"
        if not has_usable_prebuilt_cuda_so(for_container=True):
            if verbose:
                print("[cp4-fast] Windows host without x86_64 prebuilt CUDA fatbinary -> falling back to CPU backend (--gpu cpu)", flush=True)
            return "cpu"
        proc = subprocess.run(
            [smi_bin, "--query-gpu=index,memory.free", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            check=False,
        )
        if proc.returncode != 0 or not proc.stdout.strip():
            return "cpu"
        try:
            b_kind, _ = resolve_container_backend("auto")
        except RuntimeError:
            b_kind = "none"
        if b_kind != "docker" or not _docker_gpus_usable():
            if verbose:
                print(
                    "[cp4-fast] Windows NVIDIA GPU detected, but Docker Desktop `--gpus all` is unavailable "
                    "-> falling back to accelerated C99 + in-RAM HDF5 CPU backend (--gpu cpu)",
                    flush=True,
                )
            return "cpu"
        first_idx = proc.stdout.strip().splitlines()[0].split(",")[0].strip()
        if verbose:
            print(
                f"[cp4-fast] Windows NVIDIA GPU detected -> enabling zero-WSL Docker `--gpus all` CUDA backend (cuda:{first_idx})",
                flush=True,
            )
        return f"cuda:{first_idx}"

    if raw == "auto":
        smi_bin = find_nvidia_smi()
        if not smi_bin:
            if verbose:
                print("[cp4-fast] No NVIDIA GPU detected -> using accelerated C99 + in-RAM HDF5 CPU backend (--gpu cpu)", flush=True)
            return "cpu"
        if not (has_usable_prebuilt_cuda_so() or resolve_cuda_so_target(force=False).is_file()):
            try:
                find_nvcc()
            except FileNotFoundError:
                if verbose:
                    print("[cp4-fast] No prebuilt CUDA fatbinary and `nvcc` not found -> falling back to accelerated C99 + in-RAM HDF5 CPU backend (--gpu cpu)", flush=True)
                return "cpu"
        proc = subprocess.run(
            [smi_bin, "--query-gpu=index,memory.free", "--format=csv,noheader,nounits"],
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
    env["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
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


# Keep freed image-sized arrays in the heap instead of returning them to the OS after every NumPy temporary.
# glibc rejects an mmap threshold above HEAP_MAX_SIZE / 2 = 32 MiB (and setting only the trim threshold would switch
# off its adaptive threshold, leaving 128 KiB), so 32 MiB is the largest value that works.
_MALLOC_ENV = {"MALLOC_MMAP_THRESHOLD_": "33554432", "MALLOC_TRIM_THRESHOLD_": "134217728"}
_MALLOC_DOCKER_FLAGS = [x for k, v in _MALLOC_ENV.items() for x in ("-e", f"{k}={v}")]


def _local_cp_env() -> Dict[str, str]:
    env = dict(os.environ)
    env["OMP_NUM_THREADS"] = "1"
    env["OPENBLAS_NUM_THREADS"] = "1"
    env["MKL_NUM_THREADS"] = "1"
    env["NUMEXPR_NUM_THREADS"] = "1"
    env["PYTHONHASHSEED"] = "0"
    env["PYTHONUNBUFFERED"] = "1"
    pkg_parent = str(PKG_DIR.parent.resolve())
    existing_pp = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = f"{pkg_parent}{os.pathsep}{existing_pp}" if existing_pp else pkg_parent
    if is_windows():
        mpl_dir = Path(tempfile.gettempdir()) / "cp4_fast_mpl"
        mpl_dir.mkdir(parents=True, exist_ok=True)
        env.setdefault("MPLCONFIGDIR", str(mpl_dir))
        # Auto-wire portable OpenJDK bundled alongside Python inside cellprofiler-fast-win64.zip
        py_dir = Path(_local_cp_python()).resolve().parent
        bundled_jre: Optional[Path] = None
        for cand_base in (py_dir, py_dir.parent):
            for jname in ("jre", "jdk", "Library"):
                jdir = cand_base / jname
                if (jdir / "bin" / "server" / "jvm.dll").is_file() or (jdir / "bin" / "java.exe").is_file():
                    bundled_jre = jdir
                    break
            if bundled_jre is not None:
                break
        if bundled_jre is not None:
            jstr = str(bundled_jre)
            env["JAVA_HOME"] = jstr
            env["CP_JAVA_HOME"] = jstr
            env["JDK_HOME"] = jstr
            j_bins = [str(bundled_jre / "bin")]
            if (bundled_jre / "bin" / "server").is_dir():
                j_bins.append(str(bundled_jre / "bin" / "server"))
            env["PATH"] = os.pathsep.join(j_bins + [env.get("PATH", "")])
        elif env.get("JAVA_HOME"):
            # python-javabridge's find_jdk() on Windows checks JDK_HOME (ignoring JAVA_HOME)
            env.setdefault("JDK_HOME", env["JAVA_HOME"])
            env.setdefault("CP_JAVA_HOME", env["JAVA_HOME"])
    else:
        env["HOME"] = "/tmp"
        env["MPLCONFIGDIR"] = "/tmp/mpl"
        env.update(_MALLOC_ENV)
        if Path("/opt/venv/bin").is_dir():
            env["PATH"] = f"/opt/venv/bin:{env.get('PATH', '')}"
    return env


def _apptainer_env(extra: Optional[Dict[str, str]] = None) -> Dict[str, str]:
    env = dict(os.environ)
    defaults = {
        "HOME": "/tmp",
        "MPLCONFIGDIR": "/tmp/mpl",
        "PYTHONPATH": CONTAINER_PKG_ROOT,
        "OMP_NUM_THREADS": "1",
        "OPENBLAS_NUM_THREADS": "1",
        "MKL_NUM_THREADS": "1",
        "NUMEXPR_NUM_THREADS": "1",
        "PYTHONHASHSEED": "0",
        "PYTHONUNBUFFERED": "1",
        **_MALLOC_ENV,
    }
    if extra:
        defaults.update(extra)
    for k, v in defaults.items():
        env[f"APPTAINERENV_{k}"] = v
        env[f"SINGULARITYENV_{k}"] = v
    return env


def _prune_mount_sets(
    ro_paths: Iterable[Path],
    rw_paths: Iterable[Path],
) -> Tuple[List[Path], List[Path]]:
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
    return ro_kept, rw_kept


def _collect_docker_mounts(
    ro_paths: Iterable[Path],
    rw_paths: Iterable[Path],
) -> List[str]:
    ro_kept, rw_kept = _prune_mount_sets(ro_paths, rw_paths)
    flags: List[str] = ["-v", f"{format_docker_host_path(PKG_DIR)}:{CONTAINER_PKG_MOUNT}:ro"]
    for p in rw_kept:
        flags.extend(["-v", f"{format_docker_host_path(p)}:{to_container_path(p)}:rw"])
    for p in ro_kept:
        flags.extend(["-v", f"{format_docker_host_path(p)}:{to_container_path(p)}:ro"])
    return flags


def _collect_apptainer_binds(
    ro_paths: Iterable[Path],
    rw_paths: Iterable[Path],
) -> List[str]:
    ro_kept, rw_kept = _prune_mount_sets(ro_paths, rw_paths)
    flags: List[str] = ["-B", f"{PKG_DIR.resolve()}:{CONTAINER_PKG_MOUNT}:ro"]
    for p in rw_kept:
        flags.extend(["-B", f"{p}:{to_container_path(p)}:rw"])
    for p in ro_kept:
        flags.extend(["-B", f"{p}:{to_container_path(p)}:ro"])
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


def _coerce_load_data_df(load_data: Union[Path, str, pd.DataFrame]) -> pd.DataFrame:
    """Accept either a LoadData CSV path (`Path` / `str`) or an in-memory `pandas.DataFrame`."""
    if isinstance(load_data, pd.DataFrame):
        df = load_data.copy()
        for col in df.columns:
            df[col] = df[col].map(lambda v: "" if pd.isna(v) else str(v))
        return df.reset_index(drop=True)
    p = Path(load_data).resolve()
    if not p.is_file():
        raise FileNotFoundError(f"LoadData CSV file not found: {p}")
    return _read_load_data_csv(p)


def _write_container_load_data_csv(df: pd.DataFrame, dst_csv: Path, *, backend_kind: str = "docker") -> None:
    if is_windows() and backend_kind != "local":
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
            if ln.startswith("[cp_accel]") or ln.startswith("[cp4-fast]") or "ERROR" in ln or "Traceback" in ln:
                print(ln, flush=True)
    rc = proc.wait()
    if rc != 0:
        raise RuntimeError(f"{label} failed (exit {rc}):\n" + "\n".join(tail[-60:]))


# Stock CellProfiler entry point with exactly one change: LoadData keeps zero-padded digit strings
# ('000123', '01') as text instead of coercing them to int. This mirrors
# `cp_worker_pool._preserve_leading_zero_loaddata_strings` so `\g<Plate>` renders identically
# (e.g. `000123`) in stock and accelerated SaveImages filenames *and* sub-folders. Only metadata
# typing is affected; no image or measurement code path is patched.
_STOCK_CP_BOOTSTRAP = (
    "import sys\n"
    "import cellprofiler_core.preferences as _cpprefs\n"
    "_cpprefs.set_headless()\n"
    "import cellprofiler_core.modules.loaddata as _ld_mod\n"
    "import cellprofiler_core.utilities.core.modules.load_data as _ld_util\n"
    "from cellprofiler_core.constants.measurement import COLTYPE_VARCHAR\n"
    "_orig = _ld_util.get_loaddata_type\n"
    "def _safe(x):\n"
    "    if isinstance(x, str) and len(x) > 1 and x[0] == '0' and x.isdigit():\n"
    "        return COLTYPE_VARCHAR\n"
    "    return _orig(x)\n"
    "_ld_util.get_loaddata_type = _safe\n"
    "_ld_mod.get_loaddata_type = _safe\n"
    "from cellprofiler.__main__ import main\n"
    "sys.argv = ['cellprofiler'] + sys.argv[1:]\n"
    "sys.exit(main())\n"
)


def run_stock_cellprofiler_container(
    cppipe_path: Path,
    load_data_csv: Path,
    out_dir: Path,
    ro_mount_dirs: Sequence[Path],
    rw_mount_dirs: Sequence[Path],
    *,
    backend: str = "auto",
) -> None:
    """Run 1 stock CellProfiler 4.2.8 worker container (`local`, `docker`, or `apptainer`).

    No image-processing or measurement code is patched; only LoadData's metadata typing keeps
    zero-padded identifiers as strings (see `_STOCK_CP_BOOTSTRAP`).
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    kind, bin_path, sif_path = ensure_container_runtime(backend)
    if kind == "local":
        cmd = [
            _local_cp_python(), "-c", _STOCK_CP_BOOTSTRAP, "-c", "-r",
            "-p", str(cppipe_path.resolve()),
            "--data-file", str(load_data_csv.resolve()),
            "-o", str(out_dir.resolve()),
        ]
        proc = subprocess.run(cmd, env=_local_cp_env(), capture_output=True, text=True, check=False)
    elif kind == "apptainer":
        assert bin_path is not None and sif_path is not None
        bind_flags = _collect_apptainer_binds(
            ro_paths=list(ro_mount_dirs) + [cppipe_path.parent, load_data_csv.parent],
            rw_paths=list(rw_mount_dirs) + [out_dir],
        )
        cmd = [
            bin_path, "exec", "--cleanenv", *bind_flags, str(sif_path),
            "/opt/venv/bin/python3", "-c", _STOCK_CP_BOOTSTRAP, "-c", "-r",
            "-p", to_container_path(cppipe_path),
            "--data-file", to_container_path(load_data_csv),
            "-o", to_container_path(out_dir),
        ]
        proc = subprocess.run(cmd, env=_apptainer_env(), capture_output=True, text=True, check=False)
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
            *mount_flags,
            "--entrypoint", "/opt/venv/bin/python3",
            CP_DOCKER_IMAGE,
            "-c", _STOCK_CP_BOOTSTRAP, "-c", "-r",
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


def _has_sequential_save_images(cppipe_path: Path) -> bool:
    """Return True if an enabled `SaveImages` module uses `Sequential numbers` file naming."""
    raw_text = Path(cppipe_path).read_bytes().decode("utf-8")
    _, modules = _split_cppipe_modules(raw_text)
    for mod in modules:
        if "|enabled:False|" in mod[0]:
            continue
        hm = _MODULE_HEADER_RE.match(mod[0].rstrip("\r\n"))
        if hm is None or hm.group(1) != "SaveImages":
            continue
        for ln in mod[1:]:
            if ":" in ln:
                k, v = ln.split(":", 1)
                if k.strip() == "Select method for constructing file names":
                    if decode_cp3_value(v.strip()).strip() == "Sequential numbers":
                        return True
    return False


def _find_group_scoped_save_images(
    cppipe_path: Path,
    *,
    disable_outlines: bool = False,
) -> List[Tuple[str, str]]:
    """Return `[(image_name, reason), ...]` for enabled `SaveImages` modules that require multi-FOV
    group state (`When to save: First cycle / Last cycle` or `Select the type of image to save: Movie/Stack`)."""
    raw_text = Path(cppipe_path).read_bytes().decode("utf-8")
    _, modules = _split_cppipe_modules(raw_text)
    disabled_outline_outputs: Set[str] = set()
    hits: List[Tuple[str, str]] = []
    for mod in modules:
        if "|enabled:False|" in mod[0]:
            continue
        hm = _MODULE_HEADER_RE.match(mod[0].rstrip("\r\n"))
        if hm is None:
            continue
        mod_name = hm.group(1)
        kv: Dict[str, str] = {}
        for ln in mod[1:]:
            if ":" in ln:
                k, v = ln.split(":", 1)
                kv[k.strip()] = decode_cp3_value(v.strip()).strip()
        if mod_name == "OverlayOutlines" and disable_outlines:
            out_nm = kv.get("Name the output image", "")
            if out_nm:
                disabled_outline_outputs.add(out_nm)
            continue
        if mod_name != "SaveImages":
            continue
        saved_img = kv.get("Select the image to save", "") or "<unnamed>"
        if disable_outlines and ("Outline" in saved_img or saved_img in disabled_outline_outputs):
            continue
        save_type = kv.get("Select the type of image to save", "Image")
        when_save = kv.get("When to save", "Every cycle")
        if save_type == "Movie/Stack":
            hits.append((saved_img, "Select the type of image to save: Movie/Stack"))
        elif when_save in ("First cycle", "Last cycle"):
            hits.append((saved_img, f"When to save: {when_save}"))
    return hits


def _find_group_aggregation_modules(cppipe_path: Path) -> List[Tuple[str, str, bool]]:
    """Return `[(module, reason, per_group_safe), ...]` for enabled modules that combine image sets within a
    LoadData group.

    Mirrors CellProfiler 4.2.8 `Module.is_aggregation_module()` for every module that overrides it
    (SaveImages is reported separately by `_find_group_scoped_save_images`). Accelerated per-FOV execution
    rejects all of them. `per_group_safe` marks modules whose results were verified to be identical whether
    groups share one CellProfiler run or run in separate ones (MakeProjection, TrackObjects, Tile across
    cycles, CorrectIlluminationCalculate "All: Across cycles"): stock runs may shard those on whole-group
    boundaries. Modules that re-run the pipeline over the group inside `prepare_group`
    (CorrectIlluminationCalculate "All: First cycle", RescaleIntensity all-images) give different results
    for the second and later groups of a run, and UntangleWorms training is unverified, so stock runs those
    as a single CellProfiler process.
    """
    raw_text = Path(cppipe_path).read_bytes().decode("utf-8")
    _, modules = _split_cppipe_modules(raw_text)
    hits: List[Tuple[str, str, bool]] = []
    for mod in modules:
        if "|enabled:False|" in mod[0]:
            continue
        hm = _MODULE_HEADER_RE.match(mod[0].rstrip("\r\n"))
        if hm is None:
            continue
        mod_name = _CP428_RENAMED_MODULES.get(hm.group(1), hm.group(1))
        kv: Dict[str, str] = {}
        for ln in mod[1:]:
            if ":" in ln:
                k, v = ln.split(":", 1)
                kv.setdefault(k.strip(), decode_cp3_value(v.strip()).strip().replace("\\x3A", ":"))
        if mod_name in ("TrackObjects", "MakeProjection"):
            hits.append((mod_name, "combines all image sets in a group", True))
        elif mod_name == "CorrectIlluminationCalculate":
            eoa = kv.get("Calculate function for each image individually, or based on all images?", "Each")
            if eoa != "Each":
                hits.append((mod_name, f"illumination function calculated on '{eoa}'", eoa == "All: Across cycles"))
        elif mod_name == "RescaleIntensity":
            lo = kv.get("Method to calculate the minimum intensity", "")
            hi = kv.get("Method to calculate the maximum intensity", "")
            if lo == "Minimum of all images" or hi == "Maximum of all images":
                hits.append((mod_name, "rescales using the minimum/maximum of all images in a group", False))
        elif mod_name == "Tile":
            if kv.get("Tile assembly method", "") == "Across cycles":
                hits.append((mod_name, "tiles across cycles", True))
        elif mod_name == "UntangleWorms":
            if kv.get("Train or untangle worms?", "") == "Train":
                hits.append((mod_name, "trains a worm model across a group", False))
    return hits


def _partition_groups_for_shards(groups: Sequence[Sequence[int]], n_shards: int) -> List[np.ndarray]:
    """Assign whole LoadData groups to at most `n_shards` stock shards (largest group first, onto the least
    loaded shard; deterministic). Each shard's rows keep their LoadData order."""
    n_shards = max(1, min(int(n_shards), len(groups)))
    loads = [0] * n_shards
    members: List[List[int]] = [[] for _ in range(n_shards)]
    for gi in sorted(range(len(groups)), key=lambda g: (-len(groups[g]), g)):
        tgt = min(range(n_shards), key=lambda si: (loads[si], si))
        members[tgt].extend(int(r) for r in groups[gi])
        loads[tgt] += len(groups[gi])
    return [np.array(sorted(m), dtype=np.int64) for m in members if m]


def _build_stage_path_rewrites(
    stage_dir: Optional[Path],
    output_dir: Path,
    *,
    publish_output_dir: Optional[Path] = None,
) -> Tuple[Optional[str], Optional[str], str, str]:
    """Return `(path_regex_pattern, url_regex_pattern, dst_path_str, dst_url_prefix)` to replace
    ephemeral per-worker/per-shard staging directories (and optional `run_plate` staging root)
    with the final published output directory in a single pass during `merge_shard_csvs`.
    """
    target_dir = Path(publish_output_dir).resolve() if publish_output_dir is not None else Path(output_dir).resolve()
    out_resolved = str(target_dir).rstrip("/\\")
    out_url = "file:" + urllib.request.pathname2url(out_resolved).rstrip("/")

    path_clauses: List[str] = []
    url_clauses: List[str] = []

    if stage_dir is not None:
        path_prefixes = sorted({str(Path(stage_dir).resolve()).rstrip("/\\"), to_container_path(stage_dir).rstrip("/")})
        path_alt = "|".join(re.escape(p) for p in path_prefixes if p)
        if path_alt:
            path_clauses.append(rf"(?:{path_alt})[\\/](?:_tmp_w\d+[\\/]out|shard_\d+)(?=[\\/]|$)")
        url_prefixes = sorted(
            {
                urllib.request.pathname2url(str(Path(stage_dir).resolve())).rstrip("/"),
                urllib.request.pathname2url(to_container_path(stage_dir)).rstrip("/"),
            }
        )
        url_alt = "|".join(re.escape(u) for u in url_prefixes if u)
        if url_alt:
            url_clauses.append(rf"file:(?:{url_alt})/(?:_tmp_w\d+/out|shard_\d+)(?=/|$)")

    if publish_output_dir is not None and Path(output_dir).resolve() != target_dir:
        run_stage_prefixes = sorted(
            {str(Path(output_dir).resolve()).rstrip("/\\"), to_container_path(output_dir).rstrip("/")},
            key=len,
            reverse=True,
        )
        rs_path_alt = "|".join(re.escape(p) for p in run_stage_prefixes if p)
        if rs_path_alt:
            path_clauses.append(rf"(?:{rs_path_alt})(?=[\\/]|$)")
        rs_url_prefixes = sorted(
            {
                urllib.request.pathname2url(str(Path(output_dir).resolve())).rstrip("/"),
                urllib.request.pathname2url(to_container_path(output_dir)).rstrip("/"),
            },
            key=len,
            reverse=True,
        )
        rs_url_alt = "|".join(re.escape(u) for u in rs_url_prefixes if u)
        if rs_url_alt:
            url_clauses.append(rf"file:(?:{rs_url_alt})(?=/|$)")

    if not path_clauses or not url_clauses:
        return None, None, "", ""
    path_pat = "^(?:" + "|".join(path_clauses) + ")"
    url_pat = "^(?:" + "|".join(url_clauses) + ")"
    return path_pat, url_pat, out_resolved, out_url


def _loaddata_grouping_tags(cppipe_path: Path) -> List[str]:
    """Return the LoadData `Select metadata tags for grouping` tags in setting order, or `[]` when the
    pipeline does not group (CellProfiler then treats the whole run as a single group)."""
    raw_text = Path(cppipe_path).read_bytes().decode("utf-8")
    _, modules = _split_cppipe_modules(raw_text)
    for mod in modules:
        if "|enabled:False|" in mod[0]:
            continue
        hm = _MODULE_HEADER_RE.match(mod[0].rstrip("\r\n"))
        if hm is None or hm.group(1) != "LoadData":
            continue
        kv: Dict[str, str] = {}
        for ln in mod[1:]:
            if ":" in ln:
                k, v = ln.split(":", 1)
                kv[k.strip()] = decode_cp3_value(v.strip()).strip()
        if kv.get("Load images based on this data?", "Yes").lower() != "yes":
            return []
        if kv.get("Group images by metadata?", "No").lower() != "yes":
            return []
        return [t.strip() for t in kv.get("Select metadata tags for grouping", "").split(",") if t.strip()]
    return []


def _cp_metadata_col_type_and_strings(values: Sequence[Any]) -> Tuple[str, List[str]]:
    """Classify and render a LoadData metadata column the way CellProfiler 4.2.8 stores it and
    `str()`s it for grouping: whole-column int32 -> int, else float -> float, else text;
    zero-padded digit strings stay text (matching both stock and accelerated runs)."""
    i32 = (-(2**31), 2**31 - 1)

    def _ldtype(x: str) -> str:
        if len(x) > 1 and x[0] == "0" and x.isdigit():
            return "str"
        try:
            iv = int(x)
            return "int" if i32[0] <= iv <= i32[1] else "str"
        except ValueError:
            try:
                float(x)
                return "float"
            except ValueError:
                return "str"

    svals = ["" if v is None else str(v) for v in values]
    col_t = "int"
    for s in svals:
        lt = _ldtype(s)
        if col_t == "int" or (col_t == "float" and lt != "int"):
            col_t = lt
        if col_t == "str":
            break
    if col_t == "int":
        return col_t, [str(int(s)) for s in svals]
    if col_t == "float":
        return col_t, [str(float(s)) for s in svals]
    return col_t, svals


def _cp_metadata_strings(values: Sequence[Any]) -> List[str]:
    """Render a LoadData metadata column the way CellProfiler 4.2.8 stores it and `str()`s it for grouping."""
    _, rendered = _cp_metadata_col_type_and_strings(values)
    return rendered


def _cp_string_metadata_columns(load_data_df: pd.DataFrame) -> List[str]:
    """Return all `Metadata_*` columns that should be read/written as UTF-8 strings (always including
    `Metadata_Plate` and `Metadata_Well`, plus any metadata column whose CP 4.2.8 type is text such
    as zero-padded `Metadata_Site` like `'01'`, `'03'`)."""
    str_cols: List[str] = ["Metadata_Plate", "Metadata_Well"]
    for col in load_data_df.columns:
        if not col.startswith("Metadata_") or col in str_cols:
            continue
        col_t, _ = _cp_metadata_col_type_and_strings(load_data_df[col].tolist())
        if col_t == "str":
            str_cols.append(col)
    return str_cols


def _cp_group_rows(
    load_data_df: pd.DataFrame,
    group_tags: Sequence[str],
    *,
    strict: bool = True,
) -> List[Tuple[Tuple[str, ...], List[int]]]:
    """Group 0-based row indices of `load_data_df` using CellProfiler 4.2.8 `Measurements.get_groupings`
    rules (string-tuple sorted group keys; empty `group_tags` -> single group of all rows)."""
    n = len(load_data_df)
    if n == 0:
        return []
    cols = [f"Metadata_{t}" for t in group_tags]
    missing = [c for c in cols if c not in load_data_df.columns]
    if missing:
        if strict:
            raise ValueError(
                f"Pipeline groups by {list(group_tags)}, but LoadData CSV is missing column(s): {missing}"
            )
        return []
    rendered = [_cp_metadata_strings(load_data_df[c].tolist()) for c in cols]
    groups: Dict[Tuple[str, ...], List[int]] = {}
    for i in range(n):
        groups.setdefault(tuple(r[i] for r in rendered), []).append(i)
    return [(key, groups[key]) for key in sorted(groups.keys())]


def _cp_group_measurements(load_data_df: pd.DataFrame, group_tags: Sequence[str]) -> Dict[int, Tuple[int, int, int]]:
    """Reproduce CellProfiler 4.2.8 `Group_Number`/`Group_Index`/`Group_Length` for a single run over the
    full LoadData table (global `ImageNumber` = row index + 1). Groups are ordered by the sorted tuple of
    `str()` metadata values (`Measurements.get_groupings`); images within a group keep `ImageNumber` order."""
    grouped = _cp_group_rows(load_data_df, group_tags, strict=False)
    out: Dict[int, Tuple[int, int, int]] = {}
    for g_num, (_key, row_idxs) in enumerate(grouped, start=1):
        for g_idx, r_idx in enumerate(row_idxs, start=1):
            out[r_idx + 1] = (g_num, g_idx, len(row_idxs))
    return out


_MERGE_IO_THREADS = max(1, min(12, (os.cpu_count() or 1) // 4))


def _write_csv_parallel(pa_tbl: "pa.Table", out_csv: Path, min_rows_per_chunk: int = 1024) -> None:
    """`pyarrow.csv.write_csv(pa_tbl, out_csv)`, with row slices encoded on threads and written in order.

    Each row is formatted on its own and only the first slice carries the header, so the file is
    byte-identical to a single write_csv call."""
    n_rows = int(pa_tbl.num_rows)
    n_chunks = min(_MERGE_IO_THREADS, n_rows // max(1, min_rows_per_chunk))
    if n_chunks <= 1:
        pacsv.write_csv(pa_tbl, str(out_csv))
        return
    bounds = [n_rows * i // n_chunks for i in range(n_chunks + 1)]

    def _encode(i: int) -> "pa.Buffer":
        sink = pa.BufferOutputStream()
        pacsv.write_csv(
            pa_tbl.slice(bounds[i], bounds[i + 1] - bounds[i]),
            sink,
            write_options=pacsv.WriteOptions(include_header=(i == 0)),
        )
        return sink.getvalue()

    with cf.ThreadPoolExecutor(max_workers=n_chunks) as tpool:
        parts = list(tpool.map(_encode, range(n_chunks)))
    with open(out_csv, "wb") as fh:
        for part in parts:
            fh.write(memoryview(part))


def _merge_single_table_worker(
    args: Tuple[
        str,
        List[Tuple[str, Dict[int, int]]],
        str,
        bool,
        Dict[int, str],
        Tuple[Optional[str], Optional[str], str, str],
        Dict[int, Tuple[int, int, int]],
        List[str],
    ]
) -> Dict[str, Any]:
    (
        table_name,
        shard_entries,
        out_dir_s,
        write_parquet,
        global_plate_by_img,
        path_rewrite,
        group_by_img,
        string_meta_cols,
    ) = args
    out_dir = Path(out_dir_s)
    csv_conv = pacsv.ConvertOptions(
        column_types={c: pa.string() for c in string_meta_cols}
    )
    present = [
        (shard_csv_s, local_to_global)
        for shard_csv_s, local_to_global in shard_entries
        if Path(shard_csv_s).is_file() and Path(shard_csv_s).stat().st_size > 0
    ]
    # pyarrow parses outside the GIL: read the shard files concurrently, then process them in shard order.
    n_read_threads = max(1, min(len(present), _MERGE_IO_THREADS))
    # One single-threaded parse per file on our own threads: many small files parse far faster this way than
    # through pyarrow's shared pool. Block size (and so per-block type inference) is pyarrow's default.
    read_opts = pacsv.ReadOptions(use_threads=n_read_threads <= 1)

    def _read(entry: Tuple[str, Dict[int, int]]) -> pd.DataFrame:
        return pacsv.read_csv(entry[0], read_options=read_opts, convert_options=csv_conv).to_pandas()

    if n_read_threads > 1:
        with cf.ThreadPoolExecutor(max_workers=n_read_threads) as tpool:
            read_dfs = list(tpool.map(_read, present))
    else:
        read_dfs = [_read(e) for e in present]
    dfs: List[pd.DataFrame] = []
    for (shard_csv_s, local_to_global), df in zip(present, read_dfs):
        if df.empty:
            dfs.append(df)
            continue
        if "ImageNumber" in df.columns and local_to_global:
            df["ImageNumber"] = df["ImageNumber"].map(lambda v: local_to_global[int(v)])
            # TrackObjects records parents by ImageNumber (0 = no parent): translate them the same way
            for ref_col in [c for c in df.columns if c.startswith("TrackObjects_ParentImageNumber_")]:
                df[ref_col] = df[ref_col].map(
                    lambda v: local_to_global.get(int(v), int(v)) if pd.notna(v) and int(v) > 0 else v
                )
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

    # Per-FOV accelerated runs and per-shard stock runs each see only part of the experiment, so their
    # Group_* values are local; restore the single-run CellProfiler values from the global LoadData.
    if not merged.empty and group_by_img and "ImageNumber" in merged.columns:
        img_nums = merged["ImageNumber"].astype(int)
        for j, col in enumerate(("Group_Number", "Group_Index", "Group_Length")):
            if col in merged.columns:
                fixed = img_nums.map({k: v[j] for k, v in group_by_img.items()})
                merged[col] = fixed.where(fixed.notna(), merged[col]).astype(merged[col].dtype)

    path_pat, url_pat, dst_path_s, dst_url_s = path_rewrite
    if not merged.empty and path_pat and url_pat:
        path_re = re.compile(path_pat)
        url_re = re.compile(url_pat)
        for col in merged.columns:
            if col.startswith("PathName_"):
                merged[col] = merged[col].map(
                    lambda v: path_re.sub(lambda _m: dst_path_s, v) if isinstance(v, str) else v
                )
            elif col.startswith("URL_"):
                merged[col] = merged[col].map(
                    lambda v: url_re.sub(lambda _m: dst_url_s, v) if isinstance(v, str) else v
                )

    sort_cols = [c for c in ("ImageNumber", "ObjectNumber") if c in merged.columns]
    if sort_cols and not merged.empty:
        merged = merged.sort_values(sort_cols, kind="mergesort").reset_index(drop=True)

    out_csv = out_dir / table_name
    pa_tbl = pa.Table.from_pandas(merged, preserve_index=False)
    _write_csv_parallel(pa_tbl, out_csv)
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
    explicit_shard_maps: Optional[Dict[str, Dict[int, int]]] = None,
    preserve_image_numbers: bool = False,
    stage_dir: Optional[Path] = None,
    group_tags: Optional[Sequence[str]] = None,
    publish_output_dir: Optional[Path] = None,
) -> List[Dict[str, Any]]:
    """Merge per-worker shard CSV tables into `output_dir` with deterministic global `ImageNumber` `1..N`.

    `group_tags` (LoadData grouping tags, `[]` = ungrouped) rewrites `Group_Number`/`Group_Index`/
    `Group_Length` to single-run CellProfiler values; `None` leaves them as the shards wrote them.
    """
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

    string_meta_cols = _cp_string_metadata_columns(load_data_df)
    shard_maps: Dict[str, Dict[int, int]] = {}
    if explicit_shard_maps is not None:
        shard_maps = dict(explicit_shard_maps)
    elif preserve_image_numbers:
        shard_maps = {}
    elif img_table is not None:
        sample_img = next((Path(sd) / img_table for sd in shard_dirs if (Path(sd) / img_table).is_file()), None)
        sample_cols = set(pacsv.read_csv(str(sample_img)).column_names) if sample_img else set()
        shared_fn = [c for c in fn_cols if c in sample_cols]
        shared_meta = [c for c in meta_cols if c in sample_cols]

        csv_conv = pacsv.ConvertOptions(
            column_types={c: pa.string() for c in string_meta_cols}
        )
        shard_dfs: List[Tuple[str, pd.DataFrame]] = []
        for sd in shard_dirs:
            img_p = Path(sd) / img_table
            if img_p.is_file():
                shard_dfs.append((str(sd), pacsv.read_csv(str(img_p), convert_options=csv_conv).to_pandas()))

        # Try shared FileName_* first, falling back to Metadata_* if SaveImages path-recording overwrote FileName_*
        candidate_key_sets: List[List[str]] = []
        if shared_fn:
            candidate_key_sets.append(shared_fn)
        if shared_meta:
            candidate_key_sets.append(shared_meta)

        matched = False
        for key_cols in candidate_key_sets:
            global_lookup: Dict[Tuple[str, ...], int] = {}
            for idx, (_, row) in enumerate(load_data_df[key_cols].iterrows(), start=1):
                global_lookup[tuple(_norm_meta_lookup_val(c, row[c]) for c in key_cols)] = idx
            if len(global_lookup) != len(load_data_df):
                continue
            cand_maps: Dict[str, Dict[int, int]] = {}
            ok = True
            for sd_s, sdf in shard_dfs:
                l2g: Dict[int, int] = {}
                for _, row in sdf[key_cols + ["ImageNumber"]].iterrows():
                    k = tuple(_norm_meta_lookup_val(c, row[c]) for c in key_cols)
                    if k not in global_lookup:
                        ok = False
                        break
                    l2g[int(row["ImageNumber"])] = global_lookup[k]
                if not ok:
                    break
                cand_maps[sd_s] = l2g
            if ok:
                shard_maps = cand_maps
                matched = True
                break

        if not matched:
            running_offset = 0
            for sd_s, sdf in shard_dfs:
                l2g = {}
                for _, row in sdf[["ImageNumber"]].iterrows():
                    running_offset += 1
                    l2g[int(row["ImageNumber"])] = running_offset
                shard_maps[sd_s] = l2g

    global_plate_by_img: Dict[int, str] = {}
    if "Metadata_Plate" in load_data_df.columns:
        global_plate_by_img = {
            idx: str(val) for idx, val in enumerate(load_data_df["Metadata_Plate"].tolist(), start=1)
        }

    path_rewrite = _build_stage_path_rewrites(stage_dir, output_dir, publish_output_dir=publish_output_dir)
    group_by_img = _cp_group_measurements(load_data_df, group_tags) if group_tags is not None else {}
    merge_tasks = [
        (
            tbl_name,
            [(str(Path(sd) / tbl_name), shard_maps.get(str(sd), {})) for sd in shard_dirs],
            str(output_dir),
            bool(write_parquet),
            global_plate_by_img,
            path_rewrite,
            group_by_img,
            string_meta_cols,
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


def _rewrite_unmerged_shard_paths(
    stage_dir: Path,
    shard_dst: Path,
    string_meta_cols: Sequence[str],
) -> None:
    """Rewrite recorded `PathName_*`/`URL_*` references inside unmerged `--no-merge` shard CSVs from
    deleted staging directories to the moved shard folder `shard_dst`."""
    path_pat, url_pat, dst_path_s, dst_url_s = _build_stage_path_rewrites(stage_dir, shard_dst)
    if not path_pat or not url_pat:
        return
    path_re = re.compile(path_pat)
    url_re = re.compile(url_pat)
    csv_conv = pacsv.ConvertOptions(column_types={c: pa.string() for c in string_meta_cols})
    for csv_fp in sorted(shard_dst.glob("*.csv")):
        if not csv_fp.is_file() or csv_fp.stat().st_size == 0 or csv_fp.name.endswith("Experiment.csv"):
            continue
        df = pacsv.read_csv(str(csv_fp), convert_options=csv_conv).to_pandas()
        if df.empty:
            continue
        changed = False
        for col in df.columns:
            if col.startswith("PathName_"):
                new_col = df[col].map(lambda v: path_re.sub(lambda _m: dst_path_s, v) if isinstance(v, str) else v)
                if not new_col.equals(df[col]):
                    df[col] = new_col
                    changed = True
            elif col.startswith("URL_"):
                new_col = df[col].map(lambda v: url_re.sub(lambda _m: dst_url_s, v) if isinstance(v, str) else v)
                if not new_col.equals(df[col]):
                    df[col] = new_col
                    changed = True
        if changed:
            pa_tbl = pa.Table.from_pandas(df, preserve_index=False)
            pacsv.write_csv(pa_tbl, str(csv_fp))


def _collect_shard_exported_files(shard_dirs: Sequence[Path], output_dir: Path) -> List[str]:
    """Move non-table outputs (e.g. SaveImages PNG/TIFF/NPY/H5, subfolders) from shard dirs into `output_dir`,
    failing closed if multiple shards collide on the same relative output path.
    """
    unique_moves: Dict[str, Tuple[Path, Path, str]] = {}
    for sd in shard_dirs:
        sd_p = Path(sd)
        if not sd_p.is_dir():
            continue
        for fp in sorted(p for p in sd_p.rglob("*") if p.is_file()):
            if fp.parent == sd_p and fp.suffix.lower() == ".csv":
                continue
            rel = fp.relative_to(sd_p)
            rel_s = rel.as_posix()
            if rel_s in unique_moves:
                raise RuntimeError(
                    f"Export filename collision across shards on {rel_s!r}: multiple FOVs wrote the same "
                    "SaveImages output path. Use unique metadata tags (e.g. \\g<Well>_s\\g<Site>), "
                    "'From image filename', or 'Sequential numbers'."
                )
            unique_moves[rel_s] = (fp, output_dir / rel, rel_s)

    moves = list(unique_moves.values())
    if not moves:
        return []

    def _move_one(item: Tuple[Path, Path, str]) -> str:
        src, dst, rel_s = item
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(src), str(dst))
        return rel_s

    if len(moves) <= 16:
        for item in moves:
            _move_one(item)
    else:
        with cf.ThreadPoolExecutor(max_workers=min(16, len(moves))) as pool:
            list(pool.map(_move_one, moves))
    return sorted(unique_moves.keys())


_ALLOWED_ACCEL_ILLUM_MODULES = frozenset(
    {"LoadData", "Resize", "CorrectIlluminationCalculate", "SaveImages", "CreateBatchFiles"}
)


def _validate_accelerated_illum_pipeline(
    cppipe_path: Path,
    modules: Sequence[List[str]],
    resolved_channels: Sequence[str],
    ld_df: pd.DataFrame,
) -> None:
    """Strict single-source-of-truth allowlist validator for accelerated illumination map-reduce.

    Rejects any module or setting outside the verified `LoadData -> Resize(factor, Bilinear) ->
    CorrectIlluminationCalculate(Regular, All: Across cycles) -> Resize(factor, Bilinear) ->
    SaveImages(Image, Single name, Last cycle, npy or 32-bit float tiff)` contract before launching
    any container, directing callers to `--stock` (`accelerated=False`).
    """
    parsed_mods: List[Tuple[str, Dict[str, str]]] = []
    for mod in modules:
        if "|enabled:False|" in mod[0]:
            continue
        hm = _MODULE_HEADER_RE.match(mod[0].rstrip("\r\n"))
        if hm is None:
            continue
        mname = _CP428_RENAMED_MODULES.get(hm.group(1), hm.group(1))
        if mname == "CreateBatchFiles":
            # Disabled automatically by prepare_runtime_cppipe for both stock and accelerated runs
            continue
        kv: Dict[str, str] = {}
        for ln in mod[1:]:
            if ":" in ln:
                k, v = ln.split(":", 1)
                kv[k.strip()] = decode_cp3_value(v.strip()).strip()
        if mname not in _ALLOWED_ACCEL_ILLUM_MODULES:
            raise ValueError(
                f"Unsupported module {mname!r} in accelerated illumination pipeline {Path(cppipe_path).name}. "
                "Accelerated illumination supports only LoadData -> Resize -> CorrectIlluminationCalculate -> "
                "Resize -> SaveImages; pass `--stock` (`accelerated=False`) for custom pipelines."
            )
        if mname == "LoadData":
            if kv.get("Process just a range of rows?", "No").lower() == "yes":
                raise ValueError(
                    f"LoadData row-range filtering is unsupported in accelerated illumination "
                    f"({Path(cppipe_path).name}); pass `--stock` (`accelerated=False`)."
                )
            if kv.get("Rescale intensities?", "Yes").lower() != "yes":
                raise ValueError(
                    f"LoadData `Rescale intensities?: No` is unsupported in accelerated illumination "
                    f"({Path(cppipe_path).name}); pass `--stock` (`accelerated=False`)."
                )
        elif mname == "Resize":
            sz_m = kv.get("Resizing method", "Resize by a fraction or multiple of the original size")
            if sz_m != "Resize by a fraction or multiple of the original size":
                raise ValueError(
                    f"Unsupported Resize method {sz_m!r} in accelerated illumination ({Path(cppipe_path).name}); "
                    "only factor-based resizing is supported. Pass `--stock` (`accelerated=False`)."
                )
            interp = kv.get("Interpolation method", "Nearest Neighbor")
            if interp != "Bilinear":
                raise ValueError(
                    f"Unsupported Resize interpolation {interp!r} in accelerated illumination "
                    f"({Path(cppipe_path).name}); only 'Bilinear' is supported. Pass `--stock` (`accelerated=False`)."
                )
            add_cnt = kv.get("Additional image count", "0")
            if add_cnt not in ("", "0"):
                raise ValueError(
                    f"Resize with Additional image count={add_cnt!r} is unsupported in accelerated illumination "
                    f"({Path(cppipe_path).name}); pass `--stock` (`accelerated=False`)."
                )
        elif mname == "CorrectIlluminationCalculate":
            ic = kv.get("Select how the illumination function is calculated", "Regular")
            if ic != "Regular":
                raise ValueError(
                    f"Unsupported CorrectIlluminationCalculate method {ic!r} in accelerated illumination "
                    f"({Path(cppipe_path).name}); only 'Regular' is supported. Pass `--stock` (`accelerated=False`)."
                )
            eoa = kv.get("Calculate function for each image individually, or based on all images?", "Each")
            if eoa != "All: Across cycles":
                raise ValueError(
                    f"Unsupported CorrectIlluminationCalculate averaging {eoa!r} in accelerated illumination "
                    f"({Path(cppipe_path).name}); only 'All: Across cycles' is supported. "
                    "Pass `--stock` (`accelerated=False`)."
                )
        elif mname == "SaveImages":
            save_type = kv.get("Select the type of image to save", "Image")
            when_save = kv.get("When to save", "Every cycle")
            method = kv.get("Select method for constructing file names", "Single name")
            if save_type != "Image" or when_save != "Last cycle" or method != "Single name":
                raise ValueError(
                    f"Unsupported illumination SaveImages mode in {Path(cppipe_path).name} for accelerated "
                    f"map-reduce (type={save_type!r}, when={when_save!r}, method={method!r}). "
                    "Pass `--stock` (`accelerated=False`) for non-standard SaveImages modes."
                )
        parsed_mods.append((mname, kv))

    # Verify every pipeline Resize(Orig*)->Calc->Resize chain and every resolved channel
    pipeline_chain_up_outs: Set[str] = set()
    all_orig_chs = list(
        dict.fromkeys(
            kv.get("Select the input image", "")[len("Orig") :]
            for mname, kv in parsed_mods
            if mname == "Resize" and kv.get("Select the input image", "").startswith("Orig")
        )
    )
    resolved_set = set(resolved_channels)
    for ch in list(dict.fromkeys(list(resolved_channels) + all_orig_chs)):
        orig_name = f"Orig{ch}"
        if ch in resolved_set and (
            f"FileName_{orig_name}" not in ld_df.columns or f"PathName_{orig_name}" not in ld_df.columns
        ):
            raise ValueError(
                f"Accelerated illumination channel {ch!r} requires FileName_{orig_name} and PathName_{orig_name} in LoadData."
            )
        down_out: Optional[str] = None
        calc_out: Optional[str] = None
        up_out: Optional[str] = None
        for mname, kv in parsed_mods:
            if mname == "Resize" and kv.get("Select the input image", "") == orig_name:
                down_out = kv.get("Name the output image", "")
            elif (
                mname == "CorrectIlluminationCalculate"
                and down_out
                and kv.get("Select the input image", "") == down_out
            ):
                calc_out = kv.get("Name the output image", "")
            elif mname == "Resize" and calc_out and kv.get("Select the input image", "") == calc_out:
                up_out = kv.get("Name the output image", "")
        if down_out and calc_out and up_out:
            pipeline_chain_up_outs.add(up_out)
        elif ch in resolved_set:
            raise ValueError(
                f"Accelerated illumination could not resolve Resize->CorrectIlluminationCalculate->Resize chain "
                f"for channel {ch!r} in {Path(cppipe_path).name}; pass `--stock` (`accelerated=False`)."
            )

    save_counts: Dict[str, int] = {}
    for mname, kv in parsed_mods:
        if mname == "SaveImages":
            saved_img = kv.get("Select the image to save", "?")
            if saved_img not in pipeline_chain_up_outs:
                raise ValueError(
                    f"SaveImages of {saved_img!r} in {Path(cppipe_path).name} is not bound to an accelerated "
                    "Resize->CorrectIlluminationCalculate->Resize chain; pass `--stock` (`accelerated=False`)."
                )
            save_counts[saved_img] = save_counts.get(saved_img, 0) + 1
            if save_counts[saved_img] > 1:
                raise ValueError(
                    f"Multiple SaveImages modules ({save_counts[saved_img]}) for illumination image "
                    f"{saved_img!r} in {Path(cppipe_path).name}; accelerated illumination supports exactly "
                    "one SaveImages per channel. Pass `--stock` (`accelerated=False`)."
                )


def _inspect_illum_cppipe_contract(
    cppipe_path: Path,
    ld_df: pd.DataFrame,
    channels: Union[str, Sequence[str]],
    *,
    accelerated: bool = True,
) -> Dict[str, Any]:
    """Parse illumination `.cppipe` contract: LoadData grouping, plates, channels, expected per-group
    filenames, per-row channel maps, and `SaveImages` format/bit-depth metadata.
    """
    if "Metadata_Plate" in ld_df.columns:
        unique_plates = [str(p).strip() or "Plate" for p in dict.fromkeys(ld_df["Metadata_Plate"].tolist())]
    else:
        unique_plates = ["Plate"]

    if isinstance(channels, str):
        ch_tokens = [c.strip() for c in channels.split(",") if c.strip()]
    else:
        ch_tokens = [str(c).strip() for c in channels if str(c).strip()]
    explicit_channels = bool(ch_tokens) and not (len(ch_tokens) == 1 and ch_tokens[0].lower() == "auto")

    raw_text = Path(cppipe_path).read_bytes().decode("utf-8")
    _, modules = _split_cppipe_modules(raw_text)
    group_tags = _loaddata_grouping_tags(cppipe_path)

    # Track image-to-channel lineage across Resize, CorrectIlluminationCalculate, and intermediate transforms
    img_to_channel: Dict[str, str] = {}
    for col in ld_df.columns:
        if col.startswith("FileName_"):
            img_nm = col[len("FileName_") :]
            img_to_channel[img_nm] = img_nm[len("Orig") :] if img_nm.startswith("Orig") else img_nm

    calc_channels: List[str] = []
    # (linked_ch, method, sfn, ext, bit_depth, sub_dir, when_save, save_type)
    save_specs: List[Tuple[Optional[str], str, str, str, str, str, str, str]] = []
    save_tmpl: Dict[str, Tuple[str, str, str]] = {}  # ch -> (sfn, ext, sub_dir)
    save_formats: Dict[str, Tuple[str, str]] = {}  # ch_or_img -> (ext, bit_depth)

    for mod in modules:
        if "|enabled:False|" in mod[0]:
            continue
        hm = _MODULE_HEADER_RE.match(mod[0].rstrip("\r\n"))
        if hm is None:
            continue
        mname = _CP428_RENAMED_MODULES.get(hm.group(1), hm.group(1))
        kv: Dict[str, str] = {}
        for ln in mod[1:]:
            if ":" in ln:
                k, v = ln.split(":", 1)
                kv[k.strip()] = decode_cp3_value(v.strip()).strip()
        if mname == "Resize":
            inp = kv.get("Select the input image", "")
            out = kv.get("Name the output image", "")
            if out:
                if inp in img_to_channel:
                    img_to_channel[out] = img_to_channel[inp]
                elif inp.startswith("Orig"):
                    img_to_channel[out] = inp[len("Orig") :]
        elif mname == "CorrectIlluminationCalculate":
            inp = kv.get("Select the input image", "")
            out = kv.get("Name the output image", "")
            ch = img_to_channel.get(inp) or (inp[len("Orig") :] if inp.startswith("Orig") else "")
            if ch:
                if ch not in calc_channels:
                    calc_channels.append(ch)
                if out:
                    img_to_channel[out] = ch
        elif mname == "SaveImages":
            inp = kv.get("Select the image to save", "")
            save_type = kv.get("Select the type of image to save", "Image")
            when_save = kv.get("When to save", "Every cycle")
            method = kv.get("Select method for constructing file names", "Single name")
            sfn = kv.get("Enter single file name", "")
            ext = kv.get("Saved file format", "npy").lower()
            bit_depth = kv.get("Image bit depth", "")
            out_loc = kv.get("Output file location", "")
            sub_dir = ""
            if out_loc.startswith("Default Output Folder sub-folder|"):
                sub_dir = _clean_save_subdir(out_loc.split("|", 1)[1])
            ch = img_to_channel.get(inp)
            save_specs.append((ch, method, sfn, ext, bit_depth, sub_dir, when_save, save_type))
            save_formats[ch or inp or f"save_{len(save_specs)}"] = (ext, bit_depth)
            if ch and method == "Single name" and sfn:
                save_tmpl[ch] = (sfn, ext, sub_dir)
        else:
            inp = kv.get("Select the input image", "")
            out = kv.get("Name the output image", "")
            if inp in img_to_channel and out:
                img_to_channel[out] = img_to_channel[inp]

    if len(unique_plates) > 1 and "Plate" not in group_tags:
        raise ValueError(
            f"Multi-plate illumination LoadData ({unique_plates}) requires `Group images by metadata?: Yes` "
            f"with `Plate` in `Select metadata tags for grouping` in {Path(cppipe_path).name}, "
            "or separate per-plate LoadData CSVs."
        )

    illum_groups = _cp_group_rows(ld_df, group_tags, strict=True)

    if explicit_channels:
        resolved_channels = ch_tokens
    else:
        saved_chs = [ch for ch, *_rest in save_specs if ch]
        if saved_chs:
            resolved_channels = list(dict.fromkeys(saved_chs))
        elif calc_channels:
            resolved_channels = list(dict.fromkeys(calc_channels))
        else:
            resolved_channels = [
                col[len("FileName_Orig") :]
                for col in ld_df.columns
                if col.startswith("FileName_Orig") and f"PathName_Orig{col[len('FileName_Orig'):]}" in ld_df.columns
            ]
    if not resolved_channels:
        raise ValueError("Could not infer illumination channels from pipeline or LoadData.")

    if accelerated:
        _validate_accelerated_illum_pipeline(cppipe_path, modules, resolved_channels, ld_df)
        _validate_plate_illum_pipeline_formats(save_formats, cppipe_path)

    meta_cols = [c for c in ld_df.columns if c.startswith("Metadata_")]
    rendered_meta: Dict[str, List[str]] = {
        mc: _cp_metadata_strings(ld_df[mc].tolist()) for mc in meta_cols
    }

    def _group_meta_for_row(row_idx: int) -> Dict[str, str]:
        gm = {mc[len("Metadata_") :]: rendered_meta[mc][row_idx] for mc in meta_cols}
        if not gm.get("Plate"):
            gm["Plate"] = "Plate"
        return gm

    def _render_save_filename(
        tmpl: str,
        ext: str,
        gm: Dict[str, str],
        sub_dir: str,
        g_key: Tuple[str, ...],
        ch_label: str,
        *,
        strict: bool,
    ) -> Optional[str]:
        rendered = tmpl
        rendered_sub = sub_dir
        for tag, val in gm.items():
            rendered = rendered.replace(f"\\g<{tag}>", val)
            if rendered_sub:
                rendered_sub = rendered_sub.replace(f"\\g<{tag}>", val)
        if not rendered or "\\g<" in rendered or "\\g<" in rendered_sub:
            if strict:
                raise ValueError(
                    f"Unresolved metadata tag in illumination SaveImages path {tmpl!r} "
                    f"(sub-folder={sub_dir!r}) for channel {ch_label}, group {g_key} "
                    f"(available tags: {sorted(gm.keys())})."
                )
            return None
        fname = rendered if rendered.endswith(f".{ext}") else f"{rendered}.{ext}"
        return f"{rendered_sub}/{fname}" if rendered_sub else fname

    expected: List[str] = []
    expected_by_row_channel: List[Dict[str, str]] = [{} for _ in range(len(ld_df))]
    expected_by_plate_channel: Dict[str, Dict[str, str]] = {pid: {} for pid in unique_plates}
    seen_expected_paths: Dict[str, Tuple[Tuple[str, ...], str]] = {}

    if not accelerated and save_specs:
        # Stock CP executes every enabled SaveImages step once per group (on Last cycle)
        for g_key, row_idxs in illum_groups:
            gm = _group_meta_for_row(row_idxs[-1])
            pid = gm["Plate"]
            for ch, method, sfn, ext, _bit_depth, sub_dir, _when, _stype in save_specs:
                if method == "Single name" and sfn:
                    fn = _render_save_filename(sfn, ext, gm, sub_dir, g_key, ch or "?", strict=False)
                    if fn is not None:
                        if fn in seen_expected_paths:
                            p_g, p_ch = seen_expected_paths[fn]
                            raise ValueError(
                                f"Illumination SaveImages collision on {fn!r} between "
                                f"(group={p_g}, channel={p_ch}) and (group={g_key}, channel={ch or '?'})"
                            )
                        seen_expected_paths[fn] = (g_key, ch or "?")
                        expected.append(fn)
                        if ch:
                            for r_i in row_idxs:
                                expected_by_row_channel[r_i][ch] = fn
                            expected_by_plate_channel.setdefault(pid, {})[ch] = fn
    else:
        for g_key, row_idxs in illum_groups:
            gm = _group_meta_for_row(row_idxs[-1])
            pid = gm["Plate"]
            for ch in resolved_channels:
                if ch in save_tmpl:
                    tmpl, ext, sub_dir = save_tmpl[ch]
                    fn = _render_save_filename(tmpl, ext, gm, sub_dir, g_key, ch, strict=True)
                    assert fn is not None
                    fname = fn
                else:
                    suffix = "_".join(g_key) if len(g_key) > 1 else pid
                    fname = f"{suffix}_Illum{ch}.npy"
                if fname in seen_expected_paths:
                    p_g, p_ch = seen_expected_paths[fname]
                    raise ValueError(
                        f"Illumination SaveImages collision on {fname!r} between "
                        f"(group={p_g}, channel={p_ch}) and (group={g_key}, channel={ch})"
                    )
                seen_expected_paths[fname] = (g_key, ch)
                expected.append(fname)
                for r_i in row_idxs:
                    expected_by_row_channel[r_i][ch] = fname
                expected_by_plate_channel.setdefault(pid, {})[ch] = fname

    return {
        "group_tags": group_tags,
        "n_groups": len(illum_groups),
        "unique_plates": unique_plates,
        "resolved_channels": resolved_channels,
        "expected_filenames": expected,
        "expected_by_plate_channel": expected_by_plate_channel,
        "expected_by_row_channel": expected_by_row_channel,
        "save_formats": save_formats,
    }


def _parse_illum_cppipe_contract(
    cppipe_path: Path,
    ld_df: pd.DataFrame,
    channels: Union[str, Sequence[str]],
    *,
    accelerated: bool = True,
) -> Tuple[List[str], List[str], List[str]]:
    """Resolve `(unique_plates, resolved_channels, expected_filenames)` from pipeline `SaveImages` steps
    and validate multi-plate grouping.

    Extra unused `Orig*` columns in `ld_df` (e.g. `OrigBrightfield` when the pipeline only calculates
    and saves fluorescence channels) are excluded automatically.
    """
    c = _inspect_illum_cppipe_contract(cppipe_path, ld_df, channels, accelerated=accelerated)
    return c["unique_plates"], c["resolved_channels"], c["expected_filenames"]


def _validate_plate_illum_pipeline_formats(save_formats: Dict[str, Tuple[str, str]], cppipe_path: Path) -> None:
    """Reject unsupported illumination formats / integer bit depths before launching `plate`."""
    for ch, (ext, bit_depth) in save_formats.items():
        fmt = ext.lower().strip()
        if fmt not in ("npy", "tiff", "tif"):
            raise ValueError(
                f"Unsupported illumination format {fmt!r} (channel {ch}) in {Path(cppipe_path).name} for `plate`: "
                "downstream illumination correction requires '.npy' or 32-bit floating point '.tiff'."
            )
        if fmt in ("tiff", "tif"):
            bd = bit_depth.strip().lower()
            if bd and bd not in ("32-bit floating point", "no conversion"):
                raise ValueError(
                    f"Unsupported TIFF bit depth {bit_depth!r} (channel {ch}) in {Path(cppipe_path).name} for `plate`: "
                    "integer TIFFs clip illumination factors > 1.0. Use '32-bit floating point' TIFF or 'npy'."
                )


def _validate_illumination_file_for_analysis(fp: Path) -> None:
    """Validate that a generated illumination map is a readable, finite 2D floating-point `.npy` or `.tiff`."""
    if not fp.is_file() or fp.stat().st_size == 0:
        raise ValueError(f"Generated illumination map is missing or empty: {fp}")
    suf = fp.suffix.lower()
    if suf == ".npy":
        arr = np.load(fp)
    elif suf in (".tif", ".tiff"):
        with PILImage.open(fp) as im:
            arr = np.asarray(im)
    else:
        raise ValueError(
            f"Unsupported illumination file format {suf!r} at {fp}: "
            "`plate` analysis requires 2D floating-point '.npy' or 32-bit floating point '.tiff'."
        )
    if arr.ndim != 2 or not np.issubdtype(arr.dtype, np.floating):
        raise ValueError(
            f"Unsupported illumination array dtype/shape ({arr.dtype}, shape={arr.shape}) in {fp}: "
            "expected a 2D floating-point illumination map (float32/float64)."
        )
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"Illumination map contains NaN/Inf values: {fp}")


def run_illumination(
    cppipe: Union[Path, str],
    load_data_csv: Union[Path, str, pd.DataFrame],
    output_dir: Union[Path, str],
    *,
    channels: Union[str, Sequence[str]] = "auto",
    workers: Union[int, str] = "auto",
    accelerated: bool = True,
    backend: str = "auto",
) -> Dict[str, Any]:
    """Execute accelerated multi-core map-reduce (or stock) CellProfiler 4.2.8 illumination pipeline."""
    t0 = time.perf_counter()
    cppipe = resolve_cppipe_preset(cppipe, kind="illum")
    output_dir = Path(output_dir).resolve()
    ld_df = _coerce_load_data_df(load_data_csv)
    if len(ld_df) == 0:
        raise ValueError("LoadData has 0 rows")
    _validate_load_data_against_cppipe(cppipe, ld_df)
    contract = _inspect_illum_cppipe_contract(cppipe, ld_df, channels, accelerated=accelerated)
    unique_plates: List[str] = contract["unique_plates"]
    resolved_channels: List[str] = contract["resolved_channels"]
    expected_filenames: List[str] = contract["expected_filenames"]
    expected_by_plate_channel: Dict[str, Dict[str, str]] = contract["expected_by_plate_channel"]
    expected_by_row_channel: List[Dict[str, str]] = contract["expected_by_row_channel"]
    output_dir.mkdir(parents=True, exist_ok=True)
    kind, bin_path, sif_path = ensure_container_runtime(backend)
    w_px, h_px = _probe_image_dims_from_load_data(ld_df)
    req_workers = 0 if str(workers).lower() == "auto" else int(workers)
    budget = compute_worker_budget()
    eff_workers, _, _ = select_workers_for_plate(
        req_workers, image_width=w_px, image_height=h_px, n_items=len(ld_df), budget=budget
    )
    ch_arg = ",".join(resolved_channels)

    stage_dir, staging_mode = make_stage_dir("illum", "run", fallback_parent=output_dir.parent, budget=budget)
    try:
        container_csv = stage_dir / "load_data_illum.csv"
        _write_container_load_data_csv(ld_df, container_csv, backend_kind=kind)
        runtime_pipe = prepare_runtime_cppipe(
            cppipe, stage_dir / "illum_runtime.cppipe", disable_outlines=False, disable_image_quality=False
        )
        ro_dirs = _extract_ro_dirs_from_load_data(ld_df)
        stage_out = stage_dir / "illum_out"
        stage_out.mkdir(parents=True, exist_ok=True)

        if not accelerated:
            run_stock_cellprofiler_container(
                runtime_pipe, container_csv, stage_out, ro_dirs, [stage_dir, stage_out], backend=kind
            )
        elif kind == "local":
            cmd = [
                _local_cp_python(), "-u", str(CP_WORKER_POOL_SCRIPT.resolve()),
                "illumination",
                "--cppipe", str(runtime_pipe),
                "--load-data-csv", str(container_csv),
                "--out-dir", str(stage_out),
                "--channels", ch_arg,
                "--workers", str(eff_workers),
            ]
            _run_streaming(cmd, "Accelerated CellProfiler illumination (local)", env=_local_cp_env())
        elif kind == "apptainer":
            assert bin_path is not None and sif_path is not None
            rw_dirs = [stage_dir, stage_out]
            if staging_mode == "shm" and Path("/dev/shm").is_dir():
                rw_dirs.append(Path("/dev/shm"))
            bind_flags = _collect_apptainer_binds(ro_paths=ro_dirs, rw_paths=rw_dirs)
            cmd = [
                bin_path, "exec", "--cleanenv", *bind_flags, str(sif_path),
                "/opt/venv/bin/python3", "-u", CONTAINER_WORKER_POOL,
                "illumination",
                "--cppipe", to_container_path(runtime_pipe),
                "--load-data-csv", to_container_path(container_csv),
                "--out-dir", to_container_path(stage_out),
                "--channels", ch_arg,
                "--workers", str(eff_workers),
            ]
            _run_streaming(cmd, "Accelerated CellProfiler illumination (apptainer)", env=_apptainer_env())
        else:
            rw_dirs = [stage_dir, stage_out]
            if staging_mode == "shm" and Path("/dev/shm").is_dir():
                rw_dirs.append(Path("/dev/shm"))
            shm_flags = _docker_shm_flags(eff_workers, budget, rw_dirs)
            mount_flags = _collect_docker_mounts(ro_paths=ro_dirs, rw_paths=rw_dirs)
            cmd = [
                "docker", "run", "--rm", f"--cpus={eff_workers}", *shm_flags, *docker_user_flags(),
                "-e", "HOME=/tmp", "-e", "MPLCONFIGDIR=/tmp/mpl",
                "-e", f"PYTHONPATH={CONTAINER_PKG_ROOT}",
                "-e", "OMP_NUM_THREADS=1", "-e", "OPENBLAS_NUM_THREADS=1",
                "-e", "MKL_NUM_THREADS=1", "-e", "NUMEXPR_NUM_THREADS=1",
                "-e", "PYTHONHASHSEED=0", "-e", "PYTHONUNBUFFERED=1",
                *_MALLOC_DOCKER_FLAGS,
                *mount_flags,
                "--entrypoint", "/opt/venv/bin/python3",
                CP_DOCKER_IMAGE,
                "-u", CONTAINER_WORKER_POOL,
                "illumination",
                "--cppipe", to_container_path(runtime_pipe),
                "--load-data-csv", to_container_path(container_csv),
                "--out-dir", to_container_path(stage_out),
                "--channels", ch_arg,
                "--workers", str(eff_workers),
            ]
            _run_streaming(cmd, "Accelerated CellProfiler illumination")

        missing_maps = [
            fn for fn in expected_filenames if not (stage_out / fn).is_file() or (stage_out / fn).stat().st_size == 0
        ]
        if missing_maps:
            raise RuntimeError(
                f"Illumination calculation failed to write {len(missing_maps)}/{len(expected_filenames)} "
                f"expected map(s): {missing_maps}. Existing files in {output_dir} were left untouched."
            )

        written_names: List[str] = []
        staged_files = sorted(p for p in stage_out.rglob("*") if p.is_file())
        if not staged_files:
            raise RuntimeError(
                f"Illumination calculation completed without writing any output files. "
                f"Existing files in {output_dir} were left untouched."
            )
        for fp in staged_files:
            rel = fp.relative_to(stage_out)
            dst_fp = output_dir / rel
            dst_fp.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(str(fp), str(dst_fp))
            written_names.append(rel.as_posix())

        written_set = set(written_names)
        outputs_by_plate_channel: Dict[str, Dict[str, str]] = {}
        for pid, ch_map in expected_by_plate_channel.items():
            outputs_by_plate_channel[pid] = {
                ch: fn for ch, fn in ch_map.items() if fn in written_set
            }
        outputs_by_row_channel: List[Dict[str, str]] = [
            {ch: fn for ch, fn in r_map.items() if fn in written_set}
            for r_map in expected_by_row_channel
        ]

        wall_sec = round(time.perf_counter() - t0, 3)
        return {
            "n_fovs": int(len(ld_df)),
            "plates": unique_plates,
            "group_tags": list(contract["group_tags"]),
            "n_groups": int(contract["n_groups"]),
            "workers": 1 if not accelerated else int(eff_workers),
            "accelerated": bool(accelerated),
            "container_backend": kind,
            "wall_seconds": wall_sec,
            "outputs": sorted(written_names),
            "outputs_by_plate_channel": outputs_by_plate_channel,
            "outputs_by_row_channel": outputs_by_row_channel,
        }
    finally:
        shutil.rmtree(stage_dir, ignore_errors=True)


def run_analysis(
    cppipe: Union[Path, str],
    load_data_csv: Union[Path, str, pd.DataFrame],
    output_dir: Union[Path, str],
    *,
    workers: Union[int, str] = "auto",
    gpu: str = "auto",
    backend: str = "auto",
    streams: int = 0,
    accelerated: bool = True,
    merge_csv: bool = True,
    write_parquet: bool = False,
    disable_outlines: bool = True,
    disable_image_quality: bool = False,
    _publish_output_dir: Optional[Path] = None,
) -> Dict[str, Any]:
    """Execute CellProfiler 4.2.8 `.cppipe` analysis with multi-arch CUDA + C99 + pure-RAM HDF5 acceleration."""
    t_total0 = time.perf_counter()
    cppipe = resolve_cppipe_preset(cppipe, kind="analysis")
    output_dir = Path(output_dir).resolve()

    ld_df = _coerce_load_data_df(load_data_csv)
    n_fovs = len(ld_df)
    if n_fovs == 0:
        raise ValueError("LoadData has 0 rows")
    _validate_load_data_against_cppipe(
        cppipe,
        ld_df,
        disable_outlines=disable_outlines,
        disable_image_quality=disable_image_quality,
    )
    analysis_group_tags = _loaddata_grouping_tags(cppipe)
    if analysis_group_tags:
        # With LoadData grouping, CellProfiler numbers image sets in group order (sorted group keys, LoadData
        # row order within a group), not row order. Put the rows in that order up front so accelerated
        # per-FOV numbering, stock shard maps and the Group_* / plate rewrites all match a single stock run.
        group_order = [r for _key, rows in _cp_group_rows(ld_df, analysis_group_tags, strict=False) for r in rows]
        if len(group_order) == n_fovs and group_order != list(range(n_fovs)):
            ld_df = ld_df.iloc[group_order].reset_index(drop=True)
            print(
                f"[cp4-fast] Ordered LoadData rows by metadata group ({','.join(analysis_group_tags)}) to match "
                "CellProfiler's ImageNumber order",
                flush=True,
            )
    analysis_group_map = _cp_group_measurements(ld_df, analysis_group_tags)
    max_group_len = max((v[2] for v in analysis_group_map.values()), default=n_fovs)
    group_scoped_saves = _find_group_scoped_save_images(cppipe, disable_outlines=disable_outlines)
    group_agg_modules = _find_group_aggregation_modules(cppipe)
    if accelerated and max_group_len > 1 and group_scoped_saves:
        detail = "; ".join(f"{img} ({why})" for img, why in group_scoped_saves)
        raise ValueError(
            f"Pipeline {cppipe.name} has group-scoped SaveImages module(s) incompatible with per-FOV "
            f"accelerated analysis (max group size={max_group_len}): {detail}. "
            "Use `cp4-fast illum` for illumination pipelines, pass `--stock` (`accelerated=False`), "
            "or switch `When to save` to `Every cycle` with unique per-FOV metadata filenames."
        )
    if accelerated and max_group_len > 1 and group_agg_modules:
        detail = "; ".join(f"{mn} ({why})" for mn, why, _safe in group_agg_modules)
        raise ValueError(
            f"Pipeline {cppipe.name} has module(s) that combine image sets within a LoadData group, which "
            f"per-FOV accelerated analysis cannot reproduce (max group size={max_group_len}): {detail}. "
            "Pass `--stock` (`accelerated=False`); stock runs keep every group inside one CellProfiler run."
        )
    output_dir.mkdir(parents=True, exist_ok=True)
    kind, bin_path, sif_path = ensure_container_runtime(backend)

    w_px, h_px = _probe_image_dims_from_load_data(ld_df)
    req_workers = 0 if str(workers).lower() == "auto" else int(workers)
    budget = compute_worker_budget()
    eff_workers, was_clamped, _ = select_workers_for_plate(
        req_workers, image_width=w_px, image_height=h_px, n_items=n_fovs, budget=budget
    )
    eff_gpu = resolve_gpu_device(gpu, verbose=True) if accelerated else "cpu"

    if was_clamped:
        print(
            f"[cp4-fast] Auto-clamped workers {req_workers} -> {eff_workers} for {w_px}x{h_px} ({budget.budget_note})",
            flush=True,
        )
    else:
        print(
            f"[cp4-fast] Running {n_fovs} FOVs · {eff_workers} workers · backend={'stock-cp428' if not accelerated else eff_gpu} · runtime={kind} ({budget.staging_mode} staging)",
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
        fallback_warnings: List[str] = []

        t_cp0 = time.perf_counter()
        use_in_container_gpu = False
        if accelerated:
            c99_so_path = ensure_cp_accel_so(backend=kind)
            full_csv = stage_dir / "load_data_full.csv"
            _write_container_load_data_csv(ld_df, full_csv, backend_kind=kind)
            in_container_gpu_env = os.environ.get("CP_FAST_IN_CONTAINER_GPU", "").strip().lower() in (
                "1",
                "true",
                "yes",
            )
            use_in_container_gpu = (eff_gpu != "cpu") and (is_windows() or in_container_gpu_env)
            vis_id = (
                eff_gpu.split(":", 1)[1]
                if eff_gpu.startswith("cuda:")
                else (eff_gpu if eff_gpu.isdigit() else "0")
            )
            stats_path = stage_dir / "cuda_rpc_stats.json"

            def _container_so_env_and_mounts() -> Tuple[str, Optional[Path]]:
                so_res = c99_so_path.resolve()
                pkg_res = PKG_DIR.resolve()
                if pkg_res in so_res.parents:
                    rel = so_res.relative_to(pkg_res).as_posix()
                    return f"{CONTAINER_PKG_MOUNT}/{rel}", None
                return f"{CONTAINER_SO_CACHE_DIR}/{so_res.name}", so_res.parent

            def _launch_pool(active_gpu_socket: str) -> None:
                if kind == "local":
                    env_loc = _local_cp_env()
                    env_loc["CP_ACCEL_SO"] = str(c99_so_path.resolve())
                    cmd = [
                        _local_cp_python(), "-u", str(CP_WORKER_POOL_SCRIPT.resolve()),
                        "analysis",
                        "--cppipe", str(runtime_pipe),
                        "--load-data-csv", str(full_csv),
                        "--stage-dir", str(stage_dir),
                        "--workers", str(eff_workers),
                    ]
                    if use_in_container_gpu:
                        env_loc["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
                        env_loc["CUDA_VISIBLE_DEVICES"] = vis_id
                        cmd.extend(
                            [
                                "--in-container-gpu",
                                "--gpu-streams",
                                str(int(streams)),
                                "--gpu-stats-out",
                                str(stats_path.resolve()),
                            ]
                        )
                    elif active_gpu_socket:
                        cmd.extend(["--gpu-socket", str(Path(active_gpu_socket).resolve())])
                    _run_streaming(cmd, "Persistent accelerated CellProfiler pool (local)", env=env_loc)
                    return

                rw_dirs: List[Path] = [stage_dir]
                if (
                    not use_in_container_gpu
                    and (staging_mode == "shm" or bool(active_gpu_socket))
                    and Path("/dev/shm").is_dir()
                ):
                    rw_dirs.append(Path("/dev/shm"))
                if active_gpu_socket:
                    rw_dirs.append(Path(active_gpu_socket).resolve().parent)
                container_so_str, extra_so_dir = _container_so_env_and_mounts()

                if kind == "apptainer":
                    assert bin_path is not None and sif_path is not None
                    bind_flags = _collect_apptainer_binds(ro_paths=ro_dirs, rw_paths=rw_dirs)
                    if extra_so_dir is not None:
                        bind_flags.extend(["-B", f"{extra_so_dir}:{CONTAINER_SO_CACHE_DIR}:ro"])
                    nv_flags = ["--nv"] if use_in_container_gpu else []
                    appt_extra_env = {"CP_ACCEL_SO": container_so_str}
                    if use_in_container_gpu:
                        appt_extra_env["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
                        appt_extra_env["CUDA_VISIBLE_DEVICES"] = vis_id
                    cmd = [
                        bin_path, "exec", "--cleanenv", *nv_flags, *bind_flags, str(sif_path),
                        "/opt/venv/bin/python3", "-u", CONTAINER_WORKER_POOL,
                        "analysis",
                        "--cppipe", to_container_path(runtime_pipe),
                        "--load-data-csv", to_container_path(full_csv),
                        "--stage-dir", to_container_path(stage_dir),
                        "--workers", str(eff_workers),
                    ]
                    if use_in_container_gpu:
                        cmd.extend(
                            [
                                "--in-container-gpu",
                                "--gpu-streams",
                                str(int(streams)),
                                "--gpu-stats-out",
                                to_container_path(stats_path),
                            ]
                        )
                    elif active_gpu_socket:
                        cmd.extend(["--gpu-socket", to_container_path(active_gpu_socket)])
                    _run_streaming(
                        cmd,
                        "Persistent accelerated CellProfiler pool (apptainer)",
                        env=_apptainer_env(appt_extra_env),
                    )
                    return

                shm_flags = _docker_shm_flags(eff_workers, budget, rw_dirs)
                gpu_docker_flags = (
                    [
                        "--gpus",
                        "all",
                        "-e",
                        "NVIDIA_VISIBLE_DEVICES=all",
                        "-e",
                        "CUDA_DEVICE_ORDER=PCI_BUS_ID",
                        "-e",
                        f"CUDA_VISIBLE_DEVICES={vis_id}",
                    ]
                    if use_in_container_gpu
                    else []
                )
                mount_flags = _collect_docker_mounts(ro_paths=ro_dirs, rw_paths=rw_dirs)
                if extra_so_dir is not None:
                    mount_flags.extend(["-v", f"{format_docker_host_path(extra_so_dir)}:{CONTAINER_SO_CACHE_DIR}:ro"])
                cmd = [
                    "docker", "run", "--rm", f"--cpus={eff_workers}", *shm_flags, *gpu_docker_flags, *docker_user_flags(),
                    "-e", "HOME=/tmp", "-e", "MPLCONFIGDIR=/tmp/mpl",
                    "-e", f"PYTHONPATH={CONTAINER_PKG_ROOT}",
                    "-e", f"CP_ACCEL_SO={container_so_str}",
                    "-e", "OMP_NUM_THREADS=1", "-e", "OPENBLAS_NUM_THREADS=1",
                    "-e", "MKL_NUM_THREADS=1", "-e", "NUMEXPR_NUM_THREADS=1",
                    "-e", "PYTHONHASHSEED=0", "-e", "PYTHONUNBUFFERED=1",
                    *_MALLOC_DOCKER_FLAGS,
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
                if use_in_container_gpu:
                    cmd.extend(
                        [
                            "--in-container-gpu",
                            "--gpu-streams",
                            str(int(streams)),
                            "--gpu-stats-out",
                            to_container_path(stats_path),
                        ]
                    )
                elif active_gpu_socket:
                    cmd.extend(["--gpu-socket", to_container_path(active_gpu_socket)])
                _run_streaming(cmd, "Persistent accelerated CellProfiler pool")

            if eff_gpu != "cpu" and use_in_container_gpu:
                _launch_pool("")
                if stats_path.is_file():
                    gpu_rpc_stats = json.loads(stats_path.read_text(encoding="utf-8"))
            elif eff_gpu != "cpu":
                sock_path = stage_dir / f"cuda_rpc_{os.getpid()}_{uuid.uuid4().hex[:8]}.sock"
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
            fallback_warnings = list(summary.get("fallback_warnings", []))
            in_container_wall_sec = float(summary["wall_seconds"])
            executed_workers = int(eff_workers)
            cp_wall_sec = round(time.perf_counter() - t_cp0, 3)
        else:
            in_container_wall_sec = None
            n_shards = min(max(1, eff_workers), n_fovs)
            if n_shards > 1 and _has_sequential_save_images(runtime_pipe):
                print(
                    "[cp4-fast] Stock pipeline uses `Sequential numbers` SaveImages -> running 1 stock shard "
                    "to preserve global 1..N export numbering without overwrites",
                    flush=True,
                )
                n_shards = 1
            group_dependent = [f"SaveImages {img} ({why})" for img, why in group_scoped_saves] + [
                f"{mn} ({why})" for mn, why, _safe in group_agg_modules
            ]
            shard_indices = None
            if n_shards > 1 and max_group_len > 1 and group_dependent:
                unsafe = [f"{mn} ({why})" for mn, why, safe in group_agg_modules if not safe]
                if unsafe:
                    print(
                        f"[cp4-fast] Stock pipeline has module(s) whose results depend on which groups share a "
                        f"CellProfiler run ({'; '.join(unsafe)}) -> running 1 stock shard to reproduce a single run",
                        flush=True,
                    )
                    n_shards = 1
                else:
                    stock_groups = [rows for _key, rows in _cp_group_rows(ld_df, analysis_group_tags, strict=False)]
                    shard_indices = _partition_groups_for_shards(stock_groups, n_shards)
                    print(
                        f"[cp4-fast] Stock pipeline combines image sets within groups ({'; '.join(group_dependent)}); "
                        f"max group size={max_group_len} -> {len(shard_indices)} stock shard(s) holding whole groups",
                        flush=True,
                    )
            if shard_indices is None:
                shard_indices = np.array_split(np.arange(n_fovs), n_shards)
            shard_tasks: List[Tuple[Path, Path]] = []
            stock_shard_maps: Dict[str, Dict[int, int]] = {}
            for sid, idxs in enumerate(shard_indices):
                if len(idxs) == 0:
                    continue
                shard_ld = ld_df.iloc[idxs].reset_index(drop=True)
                csv_p = stage_dir / f"load_data_shard_{sid:03d}.csv"
                _write_container_load_data_csv(shard_ld, csv_p, backend_kind=kind)
                shard_out = stage_dir / f"shard_{sid:03d}"
                shard_out.mkdir(parents=True, exist_ok=True)
                shard_tasks.append((csv_p, shard_out))
                stock_shard_maps[str(shard_out)] = {
                    local_k: int(global_idx) + 1 for local_k, global_idx in enumerate(idxs, start=1)
                }

            with cf.ThreadPoolExecutor(max_workers=len(shard_tasks)) as pool:
                futs = [
                    pool.submit(
                        run_stock_cellprofiler_container,
                        runtime_pipe,
                        csv_p,
                        shard_out,
                        ro_dirs,
                        [stage_dir],
                        backend=kind,
                    )
                    for csv_p, shard_out in shard_tasks
                ]
                for fut in cf.as_completed(futs):
                    fut.result()
            shard_dirs = [t[1] for t in shard_tasks]
            executed_workers = len(shard_tasks)
            cp_wall_sec = round(time.perf_counter() - t_cp0, 3)

        t_merge0 = time.perf_counter()
        merged_tables: List[Dict[str, Any]] = []
        exported_files: List[str] = []
        if merge_csv:
            merged_tables = merge_shard_csvs(
                shard_dirs,
                ld_df,
                output_dir,
                write_parquet=write_parquet,
                n_workers=min(eff_workers, 16),
                explicit_shard_maps=None if accelerated else stock_shard_maps,
                preserve_image_numbers=bool(accelerated),
                stage_dir=stage_dir,
                group_tags=_loaddata_grouping_tags(runtime_pipe),
                publish_output_dir=_publish_output_dir,
            )
            exported_files = _collect_shard_exported_files(shard_dirs, output_dir)
        else:
            shards_dst = output_dir / "shards"
            if shards_dst.exists():
                shutil.rmtree(shards_dst)
            shards_dst.mkdir(parents=True, exist_ok=True)
            string_meta_cols = _cp_string_metadata_columns(ld_df)
            for sd in shard_dirs:
                dst_sd = shards_dst / sd.name
                shutil.move(str(sd), str(dst_sd))
                _rewrite_unmerged_shard_paths(stage_dir, dst_sd, string_meta_cols)
                for fp in sorted(p for p in dst_sd.rglob("*") if p.is_file()):
                    if fp.parent == dst_sd and fp.suffix.lower() == ".csv":
                        continue
                    exported_files.append(fp.relative_to(output_dir).as_posix())
            exported_files.sort()
        merge_wall_sec = round(time.perf_counter() - t_merge0, 3)
        telemetry = recorder.stop_and_summarize()
        total_wall_sec = round(time.perf_counter() - t_total0, 3)

        receipt: Dict[str, Any] = {
            "docker_image": CP_DOCKER_IMAGE,
            "container_backend": kind,
            "accelerated": bool(accelerated),
            "backend": "stock-cp428" if not accelerated else eff_gpu,
            "n_fovs": int(n_fovs),
            "n_workers": int(executed_workers),
            "image_size": [int(w_px), int(h_px)],
            "staging_mode": staging_mode,
            "analysis_wall_seconds": cp_wall_sec,
            "in_container_pool_wall_seconds": in_container_wall_sec,
            "merge_wall_seconds": merge_wall_sec,
            "total_wall_seconds": total_wall_sec,
            "fov_per_second": round(n_fovs / max(cp_wall_sec, 1e-6), 3),
            "tables": merged_tables,
            "exported_files": exported_files,
            "fallback_warnings": fallback_warnings,
            "gpu_rpc_mode": (
                ("in-container" if use_in_container_gpu else "host-shm")
                if (accelerated and eff_gpu != "cpu")
                else None
            ),
            "gpu_rpc": gpu_rpc_stats,
            "telemetry": telemetry,
        }
        (output_dir / "cp4_fast_receipt.json").write_text(json.dumps(receipt, indent=2), encoding="utf-8")
        return receipt
    finally:
        recorder.stop_and_summarize()
        shutil.rmtree(stage_dir, ignore_errors=True)


def run(
    cppipe: Union[Path, str] = "jump-5ch",
    load_data: Union[Path, str, pd.DataFrame] = "",
    output_dir: Union[Path, str] = "",
    *,
    device: str = "auto",
    gpu: Optional[str] = None,
    backend: str = "auto",
    workers: Union[int, str] = "auto",
    streams: int = 0,
    accelerated: bool = True,
    merge_csv: bool = True,
    write_parquet: bool = False,
    disable_outlines: bool = True,
    disable_image_quality: bool = False,
) -> RunResult:
    """High-level notebook & script API: run a `.cppipe` pipeline on a LoadData CSV or `pandas.DataFrame`."""
    if isinstance(load_data, str) and not load_data.strip():
        raise ValueError("`load_data` (CSV path or pandas.DataFrame) is required.")
    if not str(output_dir).strip():
        raise ValueError("`output_dir` is required.")
    out_p = Path(output_dir).resolve()
    chosen_dev = gpu if gpu is not None else device
    receipt = run_analysis(
        cppipe=cppipe,
        load_data_csv=load_data,
        output_dir=out_p,
        workers=workers,
        gpu=chosen_dev,
        backend=backend,
        streams=streams,
        accelerated=accelerated,
        merge_csv=merge_csv,
        write_parquet=write_parquet,
        disable_outlines=disable_outlines,
        disable_image_quality=disable_image_quality,
    )
    output_csvs: Dict[str, Path] = {}
    output_parquets: Dict[str, Path] = {}
    for tbl in receipt.get("tables", []):
        tname = str(tbl.get("table", ""))
        stem = Path(tname).stem
        csv_fp = out_p / tname
        if csv_fp.is_file():
            output_csvs[stem] = csv_fp
        pq_fp = out_p / f"{stem}.parquet"
        if pq_fp.is_file():
            output_parquets[stem] = pq_fp
    return RunResult(
        wall_seconds=float(receipt["total_wall_seconds"]),
        analysis_wall_seconds=float(receipt["analysis_wall_seconds"]),
        output_dir=out_p,
        output_csvs=output_csvs,
        output_parquets=output_parquets,
        fallback_warnings=list(receipt.get("fallback_warnings", [])),
        device=str(receipt["backend"]),
        container_backend=str(receipt.get("container_backend", "docker")),
        n_fovs=int(receipt["n_fovs"]),
        n_workers=int(receipt["n_workers"]),
        receipt=receipt,
    )


def _hash_single_file(path_str: str) -> Tuple[str, Optional[str]]:
    p = Path(path_str)
    if not p.is_file():
        return path_str, None
    h = hashlib.sha256()
    with p.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return path_str, h.hexdigest()


def _hash_manifest_inputs(ld_df: pd.DataFrame) -> Dict[str, str]:
    """Compute SHA-256 digests in parallel for every unique local input file in a LoadData manifest."""
    unique_paths: Set[str] = set()
    for col in ld_df.columns:
        if not col.startswith("FileName_"):
            continue
        pcol = "PathName_" + col[len("FileName_") :]
        if pcol not in ld_df.columns:
            continue
        for p_val, f_val in zip(ld_df[pcol].tolist(), ld_df[col].tolist()):
            ps, fs = str(p_val).strip(), str(f_val).strip()
            if not ps or not fs or ps.lower().startswith(("http://", "https://", "ftp://", "s3://", "omero:")):
                continue
            unique_paths.add(str((Path(ps) / fs).resolve()))
    if not unique_paths:
        return {}
    sorted_paths = sorted(unique_paths)
    max_w = min(len(sorted_paths), max(1, min(32, os.cpu_count() or 8)))
    hashes: Dict[str, str] = {}
    missing: List[str] = []
    if max_w <= 1:
        results = [_hash_single_file(p) for p in sorted_paths]
    else:
        with cf.ThreadPoolExecutor(max_workers=max_w) as pool:
            results = list(pool.map(_hash_single_file, sorted_paths))
    for p_str, digest in results:
        if digest is None:
            missing.append(p_str)
        else:
            hashes[p_str] = digest
    if missing:
        raise FileNotFoundError(
            f"Input manifest references {len(missing)} missing file(s): {missing[:5]}"
        )
    return hashes


def _verify_manifest_inputs(expected_hashes: Dict[str, str], stage_label: str) -> None:
    """Verify every input file still exists and matches its frozen SHA-256 digest."""
    if not expected_hashes:
        return
    sorted_paths = sorted(expected_hashes.keys())
    max_w = min(len(sorted_paths), max(1, min(32, os.cpu_count() or 8)))
    if max_w <= 1:
        results = [_hash_single_file(p) for p in sorted_paths]
    else:
        with cf.ThreadPoolExecutor(max_workers=max_w) as pool:
            results = list(pool.map(_hash_single_file, sorted_paths))
    missing: List[str] = []
    modified: List[str] = []
    for p_str, cur_digest in results:
        if cur_digest is None:
            missing.append(p_str)
        elif cur_digest != expected_hashes[p_str]:
            modified.append(p_str)
    if missing or modified:
        parts: List[str] = []
        if missing:
            parts.append(f"{len(missing)} deleted file(s): {missing[:5]}")
        if modified:
            parts.append(f"{len(modified)} modified file(s): {modified[:5]}")
        raise RuntimeError(
            f"Input manifest content changed ({stage_label}): {'; '.join(parts)}. "
            "Refusing to publish inconsistent illumination/analysis results."
        )


def _rewrite_plate_load_data_stage_refs(run_stage: Path, output_dir: Path) -> None:
    """Rewrite staged `run_stage` path/URL prefixes to `output_dir` inside `load_data_with_illum.csv`.

    Analysis CSV/Parquet tables already receive final `output_dir` paths directly during
    `merge_shard_csvs(..., publish_output_dir=output_dir)` so Parquet column schemas stay bit-identical
    to standalone `run_analysis` without any second CSV re-parse.
    """
    ld_with_illum = run_stage / "load_data" / "load_data_with_illum.csv"
    if not ld_with_illum.is_file():
        return
    stage_prefixes = sorted(
        {str(run_stage.resolve()).rstrip("/\\"), to_container_path(run_stage).rstrip("/")},
        key=len,
        reverse=True,
    )
    out_resolved = str(output_dir.resolve()).rstrip("/\\")
    stage_url_prefixes = sorted(
        {
            "file:" + urllib.request.pathname2url(str(run_stage.resolve())).rstrip("/"),
            "file:" + urllib.request.pathname2url(to_container_path(run_stage)).rstrip("/"),
        },
        key=len,
        reverse=True,
    )
    out_url = "file:" + urllib.request.pathname2url(out_resolved).rstrip("/")

    def _sub_path(v: Any) -> Any:
        if not isinstance(v, str):
            return v
        for sp in stage_prefixes:
            if sp and v.startswith(sp) and (len(v) == len(sp) or v[len(sp)] in ("/", "\\")):
                return out_resolved + v[len(sp) :]
        return v

    def _sub_url(v: Any) -> Any:
        if not isinstance(v, str):
            return v
        for su in stage_url_prefixes:
            if su and v.startswith(su) and (len(v) == len(su) or v[len(su)] == "/"):
                return out_url + v[len(su) :]
        return v

    ldf = _read_load_data_csv(ld_with_illum)
    changed = False
    for col in ldf.columns:
        if col.startswith("PathName_"):
            nc = ldf[col].map(_sub_path)
            if not nc.equals(ldf[col]):
                ldf[col] = nc
                changed = True
        elif col.startswith("URL_"):
            nc = ldf[col].map(_sub_url)
            if not nc.equals(ldf[col]):
                ldf[col] = nc
                changed = True
    if changed:
        ldf.to_csv(ld_with_illum, index=False)


def _check_dir_tree_removable(root: Path) -> None:
    """Verify `root` and every subdirectory within it can be unlinked/removed before publishing."""
    if not os.access(root.parent, os.W_OK | os.X_OK):
        raise PermissionError(f"Directory parent is not writable: {root.parent}")
    for dirpath, _dirnames, _filenames in os.walk(root):
        dp = Path(dirpath)
        if not os.access(dp, os.W_OK | os.X_OK):
            raise PermissionError(
                f"Cannot replace read-only managed directory {dp} during publish; prior outputs preserved."
            )


def _publish_plate_stage(run_stage: Path, output_dir: Path) -> None:
    """Transactionally publish all verified outputs from `run_stage` into `output_dir`.

    - Pre-checks writability of every managed directory/target BEFORE modifying `output_dir`.
    - Moves replaced and obsolete managed artifacts (e.g. stale `.parquet` files when rerunning with
      `--no-parquet`) into a backup folder inside `output_dir` while leaving unrelated user files intact.
    - Rolls back all moves automatically if any error occurs mid-publish, then deletes the backup
      only after every staged output is safely in place.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    if not os.access(output_dir, os.W_OK | os.X_OK):
        raise PermissionError(f"Output directory is not writable: {output_dir}")

    managed_subdirs = ("illum", "load_data")
    staged_rel_files: List[Path] = []
    for fp in sorted(p for p in run_stage.rglob("*") if p.is_file()):
        rel = fp.relative_to(run_stage)
        if rel.parts and rel.parts[0] in managed_subdirs:
            continue
        staged_rel_files.append(rel)

    # Identify all previously managed files to clean up on rerun (never touching unrelated user files)
    managed_rel_files: Set[Path] = set(staged_rel_files)
    managed_rel_files.add(Path("cp4_fast_receipt.json"))
    managed_rel_files.add(Path("cp4_fast_plate_receipt.json"))
    for rel in staged_rel_files:
        if len(rel.parts) == 1 and rel.suffix.lower() == ".csv":
            managed_rel_files.add(Path(f"{rel.stem}.parquet"))

    prior_plate_rcpt = output_dir / "cp4_fast_plate_receipt.json"
    if prior_plate_rcpt.is_file():
        try:
            prev = json.loads(prior_plate_rcpt.read_text(encoding="utf-8"))
            prev_an = prev.get("analysis", {}) if isinstance(prev, dict) else {}
            for tbl in prev_an.get("tables", []) if isinstance(prev_an, dict) else []:
                tname = str(tbl.get("table", "")).strip()
                if tname and "/" not in tname and "\\" not in tname:
                    managed_rel_files.add(Path(tname))
                    managed_rel_files.add(Path(f"{Path(tname).stem}.parquet"))
            for exp_rel in prev_an.get("exported_files", []) if isinstance(prev_an, dict) else []:
                ep = Path(str(exp_rel))
                if not ep.is_absolute() and ".." not in ep.parts:
                    managed_rel_files.add(ep)
        except Exception:
            pass

    # Phase 0: Pre-flight writability check BEFORE touching any file in `output_dir`
    for sub_name in managed_subdirs:
        dst_sub = output_dir / sub_name
        if dst_sub.is_dir():
            _check_dir_tree_removable(dst_sub)
        elif dst_sub.exists() and not os.access(dst_sub.parent, os.W_OK | os.X_OK):
            raise PermissionError(f"Cannot replace {dst_sub} during publish; prior outputs preserved.")

    for rel in sorted(managed_rel_files):
        dst_fp = output_dir / rel
        if dst_fp.is_dir():
            _check_dir_tree_removable(dst_fp)
        elif dst_fp.exists():
            if not os.access(dst_fp.parent, os.W_OK | os.X_OK):
                raise PermissionError(
                    f"Cannot replace managed output {dst_fp} (parent directory not writable); prior outputs preserved."
                )
        else:
            # Check nearest existing ancestor directory is writable when creating nested export subdirs
            anc = dst_fp.parent
            while not anc.exists() and anc != output_dir and anc != anc.parent:
                anc = anc.parent
            if anc.exists() and not os.access(anc, os.W_OK | os.X_OK):
                raise PermissionError(
                    f"Cannot publish into read-only directory {anc}; prior outputs preserved."
                )

    backup_dir = output_dir / f".cp4_plate_backup_{os.getpid()}_{uuid.uuid4().hex[:8]}"
    backup_dir.mkdir(parents=True, exist_ok=False)
    moved_to_backup: List[Tuple[Path, Path]] = []
    published_items: List[Path] = []
    backup_idx = 0

    def _backup_existing(dst_path: Path) -> None:
        nonlocal backup_idx
        if not dst_path.exists() and not dst_path.is_symlink():
            return
        b_loc = backup_dir / f"b{backup_idx:05d}_{dst_path.name}"
        backup_idx += 1
        shutil.move(str(dst_path), str(b_loc))
        moved_to_backup.append((dst_path, b_loc))

    try:
        # Phase 1: Move existing managed subdirs & managed files (including obsolete Parquets) into backup
        for sub_name in managed_subdirs:
            _backup_existing(output_dir / sub_name)
        for rel in sorted(managed_rel_files):
            _backup_existing(output_dir / rel)

        # Phase 2: Move every verified staged subdir & file from `run_stage` into `output_dir`
        for sub_name in managed_subdirs:
            src_sub = run_stage / sub_name
            if src_sub.is_dir():
                dst_sub = output_dir / sub_name
                shutil.move(str(src_sub), str(dst_sub))
                published_items.append(dst_sub)
        for rel in staged_rel_files:
            src_fp = run_stage / rel
            dst_fp = output_dir / rel
            dst_fp.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(str(src_fp), str(dst_fp))
            published_items.append(dst_fp)
    except BaseException as publish_exc:
        # Roll back Phase 2 then restore Phase 1; NEVER delete `backup_dir` if any restoration fails.
        rollback_errors: List[str] = []
        for pub_p in reversed(published_items):
            try:
                if pub_p.is_dir() and not pub_p.is_symlink():
                    shutil.rmtree(pub_p)
                elif pub_p.exists() or pub_p.is_symlink():
                    pub_p.unlink()
                anc = pub_p.parent
                while anc != output_dir and anc.is_dir():
                    try:
                        anc.rmdir()
                    except OSError:
                        break
                    anc = anc.parent
            except Exception as rb_exc:
                rollback_errors.append(f"remove staged {pub_p}: {rb_exc}")
        for orig_dst, b_loc in reversed(moved_to_backup):
            try:
                orig_dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.move(str(b_loc), str(orig_dst))
            except Exception as rb_exc:
                rollback_errors.append(f"restore {b_loc} -> {orig_dst}: {rb_exc}")

        backup_has_remaining = backup_dir.is_dir() and any(backup_dir.iterdir())
        if not rollback_errors and not backup_has_remaining:
            shutil.rmtree(backup_dir, ignore_errors=True)
            raise
        raise RuntimeError(
            f"Publication into {output_dir} failed ({type(publish_exc).__name__}: {publish_exc}) and "
            f"rollback could not restore {len(rollback_errors)} item(s); backup preserved for manual "
            f"recovery at {backup_dir}. Restoration errors: {'; '.join(rollback_errors[:5])}"
        ) from publish_exc

    # Phase 3: Commit complete — remove backup and prune empty parent dirs left by deleted prior exports
    shutil.rmtree(backup_dir, ignore_errors=True)
    for orig_dst, _ in moved_to_backup:
        anc = orig_dst.parent
        while anc != output_dir and anc.is_dir():
            try:
                anc.rmdir()
            except OSError:
                break
            anc = anc.parent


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
    backend: str = "auto",
    streams: int = 0,
    accelerated: bool = True,
    write_parquet: bool = True,
    disable_outlines: bool = True,
    disable_image_quality: bool = False,
    allow_incomplete_fovs: bool = False,
) -> Dict[str, Any]:
    """One-command zero-CSV execution: scan raw TIFF folder -> illumination -> single-cell analysis.

    All intermediate and final artifacts are staged inside a hidden folder in `output_dir` (requiring
    no write permission on `output_dir.parent`), verified against frozen SHA-256 input hashes, and
    published transactionally with rollback and obsolete-artifact cleanup so a failed run never
    overwrites or leaves contradictory results in `output_dir`.
    """
    from .discovery import JUMP_ILLUM_TO_ANALYSIS_ROLE, build_load_data_csvs

    t0 = time.perf_counter()
    output_dir = Path(output_dir).resolve()
    existed_before = output_dir.exists()
    output_dir.mkdir(parents=True, exist_ok=True)
    run_stage = output_dir / f".cp4_plate_stage_{os.getpid()}_{uuid.uuid4().hex[:8]}"
    run_stage.mkdir(parents=True, exist_ok=False)
    illum_dir = run_stage / "illum"
    csv_dir = run_stage / "load_data"

    try:
        illum_cppipe_resolved = resolve_cppipe_preset(illum_cppipe, kind="illum")
        analysis_cppipe_resolved = resolve_cppipe_preset(analysis_cppipe, kind="analysis")
        is_jump_preset = str(analysis_cppipe).strip().lower() in ("jump-5ch", "jump", "cpg0002", "cpg0002-5ch")

        # Step 1: Discover raw images ONCE into staging manifest (do not assume .npy before illum runs)
        illum_csv, _, resolved_plate, roles, n_fovs = build_load_data_csvs(
            input_dir=Path(input_dir),
            out_csv_dir=csv_dir,
            illum_dir=None,
            plate_id=plate_id,
            channel_map_spec=channel_map,
            use_jump_wgphalloidin_alias=is_jump_preset,
            allow_incomplete_fovs=allow_incomplete_fovs,
        )
        print(
            f"[cp4-fast] Auto-discovered plate={resolved_plate} · {n_fovs} FOVs · channels={','.join(roles)}",
            flush=True,
        )

        # Step 2: Fail fast if illum_cppipe uses an unsupported format or integer bit depth for analysis,
        # and freeze SHA-256 content hashes for every input file in the Step-1 manifest.
        illum_df = _read_load_data_csv(illum_csv)
        pre_contract = _inspect_illum_cppipe_contract(
            illum_cppipe_resolved, illum_df, "auto", accelerated=accelerated
        )
        _validate_plate_illum_pipeline_formats(pre_contract["save_formats"], illum_cppipe_resolved)
        manifest_hashes = _hash_manifest_inputs(illum_df)

        # Step 3: Execute illumination into staging dir and reconcile strictly against THIS run's generated files
        illum_res = run_illumination(
            cppipe=illum_cppipe_resolved,
            load_data_csv=illum_csv,
            output_dir=illum_dir,
            channels="auto",
            workers=workers,
            accelerated=accelerated,
            backend=backend,
        )
        _verify_manifest_inputs(manifest_hashes, "between illumination and analysis")

        generated_rel_set = set(illum_res.get("outputs", []))
        by_row = illum_res.get("outputs_by_row_channel", [])
        if len(by_row) != len(illum_df):
            raise RuntimeError(
                f"Illumination output row mapping length ({len(by_row)}) does not match frozen plate manifest "
                f"({len(illum_df)} FOVs)."
            )
        generated_abs_paths: Set[Path] = set()
        validated_cache: Dict[str, Path] = {}

        def _validate_rel(ch: str, rel_fn: str) -> Path:
            if rel_fn not in generated_rel_set:
                raise RuntimeError(
                    f"Illumination channel {ch} expected {rel_fn!r}, which was not written in this run ({sorted(generated_rel_set)})."
                )
            if rel_fn not in validated_cache:
                abs_fp = (illum_dir / rel_fn).resolve()
                _validate_illumination_file_for_analysis(abs_fp)
                validated_cache[rel_fn] = abs_fp
                generated_abs_paths.add(abs_fp)
            return validated_cache[rel_fn]

        for row_map in by_row:
            for ch, rel_fn in row_map.items():
                _validate_rel(ch, rel_fn)

        if not generated_abs_paths:
            raise ValueError(
                f"Illumination step for plate {resolved_plate} produced no channel-mapped outputs usable by analysis "
                f"(outputs={illum_res.get('outputs', [])})."
            )

        # Step 4: Build load_data_with_illum.csv strictly from the frozen Step-1 manifest (`illum_df`) and
        # per-row validated illumination maps — never re-scan `input_dir`.
        analysis_rows: List[Dict[str, str]] = []
        for r_idx in range(len(illum_df)):
            src_row = illum_df.iloc[r_idx]
            ar: Dict[str, str] = {
                col: str(src_row[col])
                for col in illum_df.columns
                if col.startswith("Metadata_")
            }
            row_illum = by_row[r_idx]
            for r in roles:
                cp_role = JUMP_ILLUM_TO_ANALYSIS_ROLE.get(r, r) if is_jump_preset else r
                ar[f"PathName_Orig{cp_role}"] = str(src_row[f"PathName_Orig{r}"])
                ar[f"FileName_Orig{cp_role}"] = str(src_row[f"FileName_Orig{r}"])
                if r in row_illum:
                    abs_fp = validated_cache[row_illum[r]]
                    ar[f"PathName_Illum{cp_role}"] = str(abs_fp.parent)
                    ar[f"FileName_Illum{cp_role}"] = abs_fp.name
            for ch, rel_fn in row_illum.items():
                cp_role = JUMP_ILLUM_TO_ANALYSIS_ROLE.get(ch, ch) if is_jump_preset else ch
                if f"FileName_Illum{cp_role}" not in ar:
                    abs_fp = validated_cache[rel_fn]
                    ar[f"PathName_Illum{cp_role}"] = str(abs_fp.parent)
                    ar[f"FileName_Illum{cp_role}"] = abs_fp.name
            analysis_rows.append(ar)

        analysis_csv = csv_dir / "load_data_with_illum.csv"
        analysis_df = pd.DataFrame(analysis_rows, dtype=str)
        analysis_df.to_csv(analysis_csv, index=False)
        for col in analysis_df.columns:
            if col.startswith("FileName_Illum"):
                pcol = "PathName_" + col[len("FileName_") :]
                if pcol not in analysis_df.columns:
                    raise ValueError(f"Generated analysis LoadData missing {pcol} for {col}")
                for p_val, f_val in set(zip(analysis_df[pcol].tolist(), analysis_df[col].tolist())):
                    ref_fp = (Path(p_val) / f_val).resolve()
                    if ref_fp not in generated_abs_paths:
                        raise RuntimeError(
                            f"Refusing to run analysis with stale or unverified illumination file {ref_fp}; "
                            f"expected one of {sorted(str(p) for p in generated_abs_paths)}"
                        )
        _validate_load_data_against_cppipe(
            analysis_cppipe_resolved,
            analysis_df,
            disable_outlines=disable_outlines,
            disable_image_quality=disable_image_quality,
        )

        # Step 5: Execute analysis into staging directory (rewriting paths directly to `output_dir`
        # during `merge_shard_csvs` so Parquet schemas match standalone `run_analysis` identically).
        analysis_res = run_analysis(
            cppipe=analysis_cppipe_resolved,
            load_data_csv=analysis_csv,
            output_dir=run_stage,
            workers=workers,
            gpu=gpu,
            backend=backend,
            streams=streams,
            accelerated=accelerated,
            merge_csv=True,
            write_parquet=write_parquet,
            disable_outlines=disable_outlines,
            disable_image_quality=disable_image_quality,
            _publish_output_dir=output_dir,
        )
        _verify_manifest_inputs(manifest_hashes, "during analysis")

        # Rewrite staged `run_stage` prefixes inside load_data_with_illum.csv before transactional publish
        _rewrite_plate_load_data_stage_refs(run_stage, output_dir)
        combined = {
            "plate_id": resolved_plate,
            "channels": roles,
            "n_fovs": n_fovs,
            "illumination": illum_res,
            "analysis": analysis_res,
            "end_to_end_wall_seconds": round(time.perf_counter() - t0, 3),
        }
        (run_stage / "cp4_fast_plate_receipt.json").write_text(json.dumps(combined, indent=2), encoding="utf-8")
        _publish_plate_stage(run_stage, output_dir)
        return combined
    finally:
        shutil.rmtree(run_stage, ignore_errors=True)
        if not existed_before and output_dir.is_dir():
            try:
                output_dir.rmdir()
            except OSError:
                pass
