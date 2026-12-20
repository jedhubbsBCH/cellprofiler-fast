"""Host-side multi-stream NVIDIA CUDA RPC server for CellProfiler 4.2.8 acceleration.

Compiles a multi-architecture CUDA fatbinary (sm_75 Turing through sm_120 Blackwell,
including consumer RTX 20/30/40/50-series and data-center T4/A100/L40S/H100/B200/PRO 6000)
and auto-scales concurrent CUDA streams from live free VRAM (`cudaMemGetInfo`) so all
container CPU workers share one CUDA context over zero-copy `/dev/shm` mmap without OOM.
"""
from __future__ import annotations

import argparse
import contextlib
import ctypes
import glob
import hashlib
import json
import math
import mmap
import os
from pathlib import Path
import platform
import queue
import re
import shutil
import signal
import socket
import socketserver
import struct
import subprocess
import sys
import threading
import time
import uuid
from typing import Dict, Iterator, List, Optional, Tuple

try:
    import fcntl as _fcntl
except ImportError:  # pragma: no cover - native Windows
    _fcntl = None  # type: ignore[assignment]

try:
    import msvcrt as _msvcrt
except ImportError:  # pragma: no cover - POSIX
    _msvcrt = None  # type: ignore[assignment]

import numpy as np
import scipy.stats

CP_ACCEL_DIR = Path(__file__).resolve().parent
CUDA_SRC = CP_ACCEL_DIR / "_cp_cuda_kernels.cu"
CUDA_SO = CP_ACCEL_DIR / "_cp_cuda_kernels.so"
PREBUILT_LINUX_X86_64_DIR = CP_ACCEL_DIR / "prebuilt" / "linux_x86_64"
DEFAULT_TARGET_ARCHS = ("75", "80", "86", "89", "90", "100", "120")
_CUDA_COMPILE_LOCK = threading.Lock()


def cuda_source_hash() -> str:
    """Return 12-hex SHA-256 digest of `_cp_cuda_kernels.cu` for cross-version cache isolation."""
    return hashlib.sha256(CUDA_SRC.read_bytes()).hexdigest()[:12]


def prebuilt_cuda_so_path() -> Path:
    """Return packaged `manylinux2014` 7-arch `--cudart static` fatbinary path for current `.cu` hash."""
    return PREBUILT_LINUX_X86_64_DIR / f"_cp_cuda_kernels_{cuda_source_hash()}.so"


def has_usable_prebuilt_cuda_so(*, for_container: bool = False) -> bool:
    """Return True if a hash-matched precompiled Linux x86_64 CUDA fatbinary is bundled.

    When `for_container=True` (e.g. native Windows AMD64 hosts running GPU RPC inside a Linux Docker
    container via `--gpus all`), verifies x86_64/AMD64 architecture and bundled `.so` presence.
    """
    arch_ok = platform.machine().lower() in ("x86_64", "amd64")
    os_ok = True if for_container else sys.platform.startswith("linux")
    return os_ok and arch_ok and prebuilt_cuda_so_path().is_file()

# Wire protocol constants (shared with gpu_rpc_client.py)
OP_INIT = 0
OP_COSTES_BISECT_F32 = 1
OP_RWC_RANKS_F32 = 2
OP_ZERNIKE_2D = 3
OP_ENHANCE_SPECKLES_F32 = 4
OP_HARALICK_IMAGE_U8 = 5
OP_GRANULARITY_SPMV_F64 = 6
OP_RADIAL_ACCUM_F32 = 7
OP_DISK_OPEN_F32 = 8
OP_GRANULARITY_SPECTRUM_F32 = 9
OP_GRANULARITY_SPECTRUM_F64 = 10
OP_EDT_2D_COLORS_F64 = 11
OP_ILLUM_BG_GAUSS_F64 = 12
OP_GRANULARITY_FULL_BATCH_F32 = 13
OP_STATS = 99

HDR_FMT = "<IIQQQQQQdddd"
HDR_SIZE = struct.calcsize(HDR_FMT)
REP_FMT = "<iiqqdddd"
REP_SIZE = struct.calcsize(REP_FMT)


def find_nvcc() -> str:
    """Locate nvcc binary across env overrides, PATH, and standard /usr/local/cuda* installs."""
    env_nvcc = os.environ.get("CP_CUDA_NVCC", "").strip()
    if env_nvcc and Path(env_nvcc).is_file():
        return env_nvcc
    cuda_home = os.environ.get("CUDA_HOME", "").strip() or os.environ.get("CUDA_PATH", "").strip()
    if cuda_home and (Path(cuda_home) / "bin" / "nvcc").is_file():
        return str(Path(cuda_home) / "bin" / "nvcc")
    which_nvcc = shutil.which("nvcc")
    if which_nvcc:
        return which_nvcc
    candidates = sorted(glob.glob("/usr/local/cuda*/bin/nvcc"), reverse=True)
    for cand in candidates:
        if Path(cand).is_file():
            return cand
    raise FileNotFoundError(
        "Could not locate `nvcc` compiler. Install the NVIDIA CUDA Toolkit, set CUDA_HOME, "
        "or run with `--gpu cpu` for pure-C99 CPU acceleration."
    )


def detect_nvcc_gencodes(nvcc_bin: str) -> List[str]:
    """Intersect desired GPU architectures (sm_75..sm_120) with `nvcc --list-gpu-arch` + PTX."""
    env_archs = os.environ.get("CP_CUDA_ARCHS", "").strip()
    desired = (
        tuple(a.strip().lstrip("sm_").lstrip("compute_") for a in env_archs.split(",") if a.strip())
        if env_archs
        else DEFAULT_TARGET_ARCHS
    )
    supported: set[str] = set()
    proc = subprocess.run([nvcc_bin, "--list-gpu-arch"], capture_output=True, text=True, check=False)
    if proc.returncode == 0:
        for line in proc.stdout.splitlines():
            m = re.match(r"^compute_(\d+[a-z]?)$", line.strip())
            if m:
                supported.add(m.group(1))

    chosen = [a for a in desired if (not supported or a in supported)]
    if not chosen and supported:
        numeric = sorted(supported, key=lambda s: int(re.sub(r"[^0-9]", "", s) or "0"))
        chosen = [numeric[-1]]
    if not chosen:
        chosen = ["89"]

    flags: List[str] = []
    for arch in chosen:
        flags.append(f"-gencode=arch=compute_{arch},code=sm_{arch}")
    highest = chosen[-1]
    flags.append(f"-gencode=arch=compute_{highest},code=compute_{highest}")
    return flags


def _user_cache_dir(*, create: bool = True) -> Path:
    base = Path(os.environ.get("CP_CUDA_CACHE_DIR") or os.environ.get("XDG_CACHE_HOME") or (Path.home() / ".cache"))
    d = base / "cellprofiler-cuda"
    if create:
        d.mkdir(parents=True, exist_ok=True)
    return d


@contextlib.contextmanager
def _cuda_compile_lock(lock_path: Path) -> Iterator[None]:
    with _CUDA_COMPILE_LOCK:
        lock_path.parent.mkdir(parents=True, exist_ok=True)
        with open(lock_path, "a+b") as lfh:
            if _fcntl is not None:
                _fcntl.flock(lfh.fileno(), _fcntl.LOCK_EX)
                try:
                    yield
                finally:
                    _fcntl.flock(lfh.fileno(), _fcntl.LOCK_UN)
            elif _msvcrt is not None:
                lfh.seek(0, os.SEEK_END)
                if lfh.tell() == 0:
                    lfh.write(b"\0")
                    lfh.flush()
                deadline = time.monotonic() + 300.0
                while True:
                    lfh.seek(0)
                    try:
                        _msvcrt.locking(lfh.fileno(), _msvcrt.LK_NBLCK, 1)
                        break
                    except OSError:
                        if time.monotonic() >= deadline:
                            raise
                        time.sleep(0.05)
                try:
                    yield
                finally:
                    lfh.seek(0)
                    try:
                        _msvcrt.locking(lfh.fileno(), _msvcrt.LK_UNLCK, 1)
                    except OSError:
                        pass
            else:
                yield


def resolve_cuda_so_target(force: bool = False, *, for_container: bool = False) -> Path:
    """Return hash-verified target path for `_cp_cuda_kernels_<sha12>.so`."""
    h = cuda_source_hash()
    env_so = os.environ.get("CP_CUDA_SO", "").strip()
    if not force and env_so and Path(env_so).is_file():
        return Path(env_so)
    cache_so = _user_cache_dir(create=False) / f"_cp_cuda_kernels_{h}.so"
    prebuilt_so = prebuilt_cuda_so_path()
    if not force:
        if cache_so.is_file() and (not for_container or sys.platform.startswith("linux")):
            return cache_so
        if has_usable_prebuilt_cuda_so(for_container=for_container):
            return prebuilt_so
    return _user_cache_dir(create=True) / f"_cp_cuda_kernels_{h}.so"


def ensure_cuda_so(force: bool = False, *, for_container: bool = False) -> Path:
    """Return prebuilt or cached multi-architecture `_cp_cuda_kernels_<sha12>.so`, compiling via `nvcc` if needed."""
    h = cuda_source_hash()
    if not force:
        target_so = resolve_cuda_so_target(force=False, for_container=for_container)
        if target_so.is_file():
            return target_so

    lock_file = _user_cache_dir(create=True) / f".compile_cuda_{h}.lock"
    with _cuda_compile_lock(lock_file):
        if not force:
            target_so = resolve_cuda_so_target(force=False)
            if target_so.is_file():
                return target_so
        target_so = _user_cache_dir(create=True) / f"_cp_cuda_kernels_{h}.so"

        nvcc = find_nvcc()
        gencode_flags = detect_nvcc_gencodes(nvcc)
        cuda_root = Path(nvcc).resolve().parent.parent
        arch_dir = f"{platform.machine()}-linux"
        inc_flags: List[str] = []
        for cand_inc in (
            cuda_root / "targets" / arch_dir / "include" / "cccl",
            cuda_root / "include" / "cccl",
        ):
            if cand_inc.is_dir():
                inc_flags.append(f"-I{cand_inc}")
                break

        tmp_so = target_so.parent / f"._cp_cuda_kernels_{h}_{os.getpid()}_{uuid.uuid4().hex[:8]}.so"
        cmd = [
            nvcc,
            "-std=c++17",
            "-O3",
            "--cudart",
            "static",
            *gencode_flags,
            "--fmad=false",
            *inc_flags,
            "--compiler-options",
            "-fPIC -O3 -ffp-contract=off -fno-math-errno",
            "-shared",
            "-o",
            str(tmp_so),
            str(CUDA_SRC),
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if proc.returncode != 0:
            tmp_so.unlink(missing_ok=True)
            raise RuntimeError(
                f"nvcc compilation failed (exit {proc.returncode}):\n"
                f"CMD: {' '.join(cmd)}\n"
                f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
            )
        os.replace(tmp_so, target_so)
        return target_so


def load_cuda_kernels(so_path: Optional[Path] = None) -> ctypes.CDLL:
    """Load compiled multi-arch CUDA shared library and bind ctypes prototypes."""
    path = Path(so_path) if so_path is not None else ensure_cuda_so()
    lib = ctypes.CDLL(str(path))

    c_vp = ctypes.c_void_p
    c_f64_p = ctypes.POINTER(ctypes.c_double)
    c_i32_p = ctypes.POINTER(ctypes.c_int32)
    c_i64_p = ctypes.POINTER(ctypes.c_int64)
    c_sz_p = ctypes.POINTER(ctypes.c_size_t)

    lib.gpu_init.argtypes = [ctypes.c_int, ctypes.c_int]
    lib.gpu_init.restype = ctypes.c_int

    lib.gpu_get_mem_info.argtypes = [c_sz_p, c_sz_p]
    lib.gpu_get_mem_info.restype = ctypes.c_int

    lib.gpu_get_device_info.argtypes = [
        ctypes.c_char_p, ctypes.c_int, c_i32_p, c_i32_p, c_sz_p
    ]
    lib.gpu_get_device_info.restype = ctypes.c_int

    lib.gpu_shutdown.argtypes = []
    lib.gpu_shutdown.restype = None

    lib.gpu_costes_upload_f32.argtypes = [ctypes.c_int, c_vp, c_vp, ctypes.c_int64]
    lib.gpu_costes_upload_f32.restype = ctypes.c_int

    lib.gpu_costes_eval_step_f32.argtypes = [
        ctypes.c_int, ctypes.c_int64,
        ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double,
        c_i64_p, c_f64_p,
    ]
    lib.gpu_costes_eval_step_f32.restype = ctypes.c_int

    lib.gpu_costes_bisect_run_f32.argtypes = [
        ctypes.c_int, ctypes.c_int64,
        ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double,
        c_f64_p,
    ]
    lib.gpu_costes_bisect_run_f32.restype = ctypes.c_int

    lib.gpu_rwc_dense_ranks_f32.argtypes = [ctypes.c_int, c_vp, ctypes.c_int64, c_vp, c_i32_p]
    lib.gpu_rwc_dense_ranks_f32.restype = ctypes.c_int

    lib.gpu_zernike_score_2d.argtypes = [
        ctypes.c_int, c_vp, ctypes.c_int32, ctypes.c_int32,
        c_vp, ctypes.c_int32, c_vp, c_vp, ctypes.c_int32,
        c_vp, c_vp, c_vp, ctypes.c_int32, ctypes.c_int32, c_vp,
    ]
    lib.gpu_zernike_score_2d.restype = ctypes.c_int

    lib.gpu_enhance_speckles_disk_f32.argtypes = [
        ctypes.c_int, c_vp, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, c_vp, c_vp,
    ]
    lib.gpu_enhance_speckles_disk_f32.restype = ctypes.c_int

    lib.gpu_haralick_image_2d_u8.argtypes = [
        ctypes.c_int, c_vp, ctypes.c_int32, ctypes.c_int32, c_vp, ctypes.c_int32, c_vp,
    ]
    lib.gpu_haralick_image_2d_u8.restype = ctypes.c_int

    lib.gpu_granularity_csr_matvec_f64.argtypes = [
        ctypes.c_int, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
        c_vp, c_vp, c_vp, c_vp, c_vp, c_vp,
    ]
    lib.gpu_granularity_csr_matvec_f64.restype = ctypes.c_int

    lib.gpu_radial_dist_accum_f32.argtypes = [
        ctypes.c_int, c_vp, ctypes.c_int64,
        c_vp, c_vp, c_vp, c_vp, ctypes.c_int64,
        ctypes.c_int32, ctypes.c_int32, c_vp, c_vp,
    ]
    lib.gpu_radial_dist_accum_f32.restype = ctypes.c_int

    lib.gpu_disk_open_f32.argtypes = [
        ctypes.c_int, c_vp, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, c_vp, c_vp,
    ]
    lib.gpu_disk_open_f32.restype = ctypes.c_int

    lib.gpu_granularity_spectrum_f32.argtypes = [
        ctypes.c_int, c_vp, c_vp,
        ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
        c_vp, c_vp, c_vp, c_vp, c_vp, c_vp,
    ]
    lib.gpu_granularity_spectrum_f32.restype = ctypes.c_int

    lib.gpu_granularity_spectrum_f64.argtypes = [
        ctypes.c_int, c_vp, c_vp,
        ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
        c_vp, c_vp, c_vp, c_vp, c_vp, c_vp,
    ]
    lib.gpu_granularity_spectrum_f64.restype = ctypes.c_int

    lib.gpu_edt_2d_colors_f64.argtypes = [
        ctypes.c_int, c_vp, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, c_vp,
    ]
    lib.gpu_edt_2d_colors_f64.restype = ctypes.c_int

    lib.gpu_illum_bg_gauss_f64.argtypes = [
        ctypes.c_int, c_vp, c_vp,
        ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
        c_vp, ctypes.c_int32, c_vp,
    ]
    lib.gpu_illum_bg_gauss_f64.restype = ctypes.c_int

    lib.gpu_granularity_full_batch_f32.argtypes = [
        ctypes.c_int, c_vp,
        ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
        ctypes.c_double, ctypes.c_double, ctypes.c_int32, c_vp,
        ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
        c_vp, c_vp, c_vp, c_vp,
        c_vp, c_vp, c_vp,
    ]
    lib.gpu_granularity_full_batch_f32.restype = ctypes.c_int

    return lib


def _recv_exact(sock: socket.socket, n: int) -> Optional[bytes]:
    buf = bytearray()
    while len(buf) < n:
        chunk = sock.recv(n - len(buf))
        if not chunk:
            return None
        buf.extend(chunk)
    return bytes(buf)


def recommend_streams_for_vram(free_vram_mib: float, requested_slots: int = 0) -> int:
    """Scale concurrent CUDA streams safely from live free VRAM (protects 6-12 GB consumer GPUs)."""
    # Reserve 1.5 GiB for CUDA context + desktop compositor; budget ~320 MiB per concurrent stream
    usable_mib = max(0.0, float(free_vram_mib) - 1536.0)
    vram_cap = max(2, min(24, int(usable_mib // 320.0)))
    if requested_slots <= 0:
        return vram_cap
    return max(1, min(int(requested_slots), vram_cap, 32))


class CudaGpuEngine:
    """Thread-safe multi-stream CUDA execution engine with VRAM auto-budgeting & call telemetry."""

    def __init__(self, n_slots: int = 0, gpu_id: Optional[str] = None) -> None:
        os.environ.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
        if gpu_id is not None:
            os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
        else:
            os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")
        self._visible_gpu = os.environ.get("CUDA_VISIBLE_DEVICES", "0")
        self.lib = load_cuda_kernels()

        free_b = ctypes.c_size_t(0)
        tot_b = ctypes.c_size_t(0)
        rc_mem = self.lib.gpu_get_mem_info(ctypes.byref(free_b), ctypes.byref(tot_b))
        if rc_mem != 0:
            raise RuntimeError(f"gpu_get_mem_info failed with CUDA code {rc_mem}")
        self.free_vram_at_init_mib = round(free_b.value / (1024.0 * 1024.0), 1)
        self.n_slots = recommend_streams_for_vram(self.free_vram_at_init_mib, requested_slots=int(n_slots))

        rc = self.lib.gpu_init(0, self.n_slots)
        if rc != 0:
            raise RuntimeError(f"gpu_init(device=0, n_slots={self.n_slots}) failed with CUDA code {rc}")

        name_buf = ctypes.create_string_buffer(256)
        maj = ctypes.c_int32(0)
        minv = ctypes.c_int32(0)
        tot = ctypes.c_size_t(0)
        self.lib.gpu_get_device_info(name_buf, 256, ctypes.byref(maj), ctypes.byref(minv), ctypes.byref(tot))
        self.device_name = name_buf.value.decode("utf-8", errors="replace")
        self.compute_cap = f"{maj.value}.{minv.value}"
        self.total_vram_mib = round(tot.value / (1024.0 * 1024.0), 1)

        self._slot_q: "queue.Queue[int]" = queue.Queue()
        for s in range(self.n_slots):
            self._slot_q.put(s)

        self._stats_lock = threading.Lock()
        self._op_counts: Dict[str, int] = {}
        self._op_seconds: Dict[str, float] = {}
        self._costes_fallbacks = 0
        # Brief bounded wait (default 150 ms) absorbs synchronized 48-worker bursts on fast GPUs
        # without dumping 800 ms work onto CPU, while still co-scheduling onto 0-ULP C99 if a small
        # consumer GPU queue backs up >150 ms.
        self._gran_sem = threading.Semaphore(self.n_slots)
        self._cosched_timeout_sec = max(
            0.0, float(os.environ.get("CP_CUDA_COSCHED_TIMEOUT_MS", "150.0")) / 1000.0
        )

    def _record_op(self, name: str, dt: float) -> None:
        with self._stats_lock:
            self._op_counts[name] = self._op_counts.get(name, 0) + 1
            self._op_seconds[name] = self._op_seconds.get(name, 0.0) + dt

    def stats(self) -> Dict[str, object]:
        with self._stats_lock:
            return {
                "device_id": 0,
                "visible_gpu": self._visible_gpu,
                "device_name": self.device_name,
                "compute_cap": self.compute_cap,
                "total_vram_mib": self.total_vram_mib,
                "free_vram_at_init_mib": self.free_vram_at_init_mib,
                "n_streams": self.n_slots,
                "cosched_timeout_ms": round(self._cosched_timeout_sec * 1000.0, 1),
                "op_counts": dict(self._op_counts),
                "op_seconds": {k: round(v, 4) for k, v in self._op_seconds.items()},
                "costes_scipy_fallbacks": self._costes_fallbacks,
            }

    def close(self) -> None:
        self.lib.gpu_shutdown()

    def execute_costes_bisect_f32(
        self, base_addr: int, mm: mmap.mmap, n: int, off_si: int, scale_max: int,
        a: float, b: float, xmean: float, ymean: float,
    ) -> Tuple[int, float, float, int, int]:
        t0 = time.perf_counter()
        slot = self._slot_q.get()
        n_fb = 0
        try:
            rc = self.lib.gpu_costes_upload_f32(slot, base_addr, base_addr + off_si, n)
            if rc != 0:
                return rc, 0.0, 0.0, 1, 0

            left = 1.0
            right = float(scale_max)
            mid = float(((scale_max - 1) // (6 / 5)) + 1)
            lastmid = 0.0
            valid = 1.0
            state = (ctypes.c_double * 5)(left, right, mid, lastmid, valid)

            fi_view = None
            si_view = None

            while True:
                rc = self.lib.gpu_costes_bisect_run_f32(
                    slot, n, float(scale_max), a, b, xmean, ymean, state
                )
                if rc == 0:
                    break
                if rc != 1:
                    return rc, 0.0, 0.0, 1, n_fb

                # Trap #1 guardrail: |r| < 1e-4 or non-finite -> exact scipy.stats.pearsonr step
                n_fb += 1
                left, right, mid, lastmid, valid = [float(state[i]) for i in range(5)]
                if fi_view is None:
                    fi_view = np.frombuffer(mm, dtype=np.float32, count=n, offset=0)
                    si_view = np.frombuffer(mm, dtype=np.float32, count=n, offset=off_si)
                thr_fi = mid / float(scale_max)
                thr_si = (a * thr_fi) + b
                combt = (fi_view < np.float32(thr_fi)) | (si_view < np.float32(thr_si))
                if int(np.count_nonzero(combt)) <= 2:
                    left = mid - 1.0
                else:
                    try:
                        r_val, _ = scipy.stats.pearsonr(fi_view[combt], si_view[combt])
                        if r_val < 0:
                            left = mid - 1.0
                        elif r_val >= 0:
                            right = mid + 1.0
                            valid = mid
                    except ValueError:
                        left = mid - 1.0
                lastmid = mid
                if right - left > 6.0:
                    mid = ((right - left) // (6 / 5)) + left
                else:
                    mid = ((right - left) // 2) + left
                state[0], state[1], state[2], state[3], state[4] = left, right, mid, lastmid, valid

            valid_final = float(state[4])
            thr_fi_c = (valid_final - 1.0) / float(scale_max)
            thr_si_c = (a * thr_fi_c) + b
            if n_fb > 0:
                with self._stats_lock:
                    self._costes_fallbacks += n_fb
            return 0, thr_fi_c, thr_si_c, int(valid_final), n_fb
        finally:
            self._slot_q.put(slot)
            self._record_op("costes_bisect_f32", time.perf_counter() - t0)

    def execute_rwc_ranks_f32(self, base_addr: int, n: int, off_out: int) -> Tuple[int, int]:
        t0 = time.perf_counter()
        slot = self._slot_q.get()
        try:
            c_max = ctypes.c_int32(0)
            rc = self.lib.gpu_rwc_dense_ranks_f32(
                slot, base_addr, n, base_addr + off_out, ctypes.byref(c_max)
            )
            return rc, int(c_max.value)
        finally:
            self._slot_q.put(slot)
            self._record_op("rwc_ranks_f32", time.perf_counter() - t0)

    def execute_zernike_2d(self, base_addr: int, mm: mmap.mmap) -> int:
        t0 = time.perf_counter()
        meta = struct.unpack_from("<iiiiiiQQQQQQQQ", mm, 0)
        H, W, max_label, n_obj, lut_stride, n_z = meta[:6]
        off_lbl, off_rev, off_ctr, off_rad, off_zn, off_zm, off_lut, off_out = meta[6:]
        slot = self._slot_q.get()
        try:
            return self.lib.gpu_zernike_score_2d(
                slot,
                base_addr + off_lbl, H, W,
                base_addr + off_rev, max_label,
                base_addr + off_ctr, base_addr + off_rad, n_obj,
                base_addr + off_zn, base_addr + off_zm,
                base_addr + off_lut, lut_stride, n_z,
                base_addr + off_out,
            )
        finally:
            self._slot_q.put(slot)
            self._record_op("zernike_2d", time.perf_counter() - t0)

    def execute_enhance_speckles_f32(
        self, base_addr: int, H: int, W: int, radius: int, off_src: int, off_dx: int, off_dst: int
    ) -> int:
        t0 = time.perf_counter()
        slot = self._slot_q.get()
        try:
            return self.lib.gpu_enhance_speckles_disk_f32(
                slot, base_addr + off_src, H, W, radius, base_addr + off_dx, base_addr + off_dst
            )
        finally:
            self._slot_q.put(slot)
            self._record_op("enhance_speckles_f32", time.perf_counter() - t0)

    def execute_haralick_image_u8(
        self, base_addr: int, H: int, W: int, n_scales: int, off_img: int, off_scales: int, off_out: int
    ) -> int:
        t0 = time.perf_counter()
        slot = self._slot_q.get()
        try:
            return self.lib.gpu_haralick_image_2d_u8(
                slot, base_addr + off_img, H, W, base_addr + off_scales, n_scales, base_addr + off_out
            )
        finally:
            self._slot_q.put(slot)
            self._record_op("haralick_image_u8", time.perf_counter() - t0)

    def execute_granularity_spmv_f64(self, base_addr: int, mm: mmap.mmap) -> int:
        t0 = time.perf_counter()
        meta = struct.unpack_from("<iiiQQQQQQ", mm, 0)
        n_obj, nnz, n_sub = meta[:3]
        off_ip, off_idx, off_dat, off_rec, off_ar, off_out = meta[3:]
        slot = self._slot_q.get()
        try:
            return self.lib.gpu_granularity_csr_matvec_f64(
                slot, n_obj, nnz, n_sub,
                base_addr + off_ip, base_addr + off_idx, base_addr + off_dat,
                base_addr + off_rec, base_addr + off_ar, base_addr + off_out,
            )
        finally:
            self._slot_q.put(slot)
            self._record_op("granularity_spmv_f64", time.perf_counter() - t0)

    def execute_radial_accum_f32(self, base_addr: int, mm: mmap.mmap) -> int:
        t0 = time.perf_counter()
        meta = struct.unpack_from("<QQiiQQQQQQQ", mm, 0)
        n_img, n_good, n_obj, n_bins_tot = meta[:4]
        off_img, off_gp, off_go, off_gb, off_gw, off_hist, off_wedge = meta[4:]
        slot = self._slot_q.get()
        try:
            return self.lib.gpu_radial_dist_accum_f32(
                slot,
                base_addr + off_img, n_img,
                base_addr + off_gp, base_addr + off_go, base_addr + off_gb, base_addr + off_gw,
                n_good, n_obj, n_bins_tot,
                base_addr + off_hist, base_addr + off_wedge,
            )
        finally:
            self._slot_q.put(slot)
            self._record_op("radial_accum_f32", time.perf_counter() - t0)

    def execute_disk_open_f32(
        self, base_addr: int, H: int, W: int, radius: int, off_src: int, off_dx: int, off_dst: int
    ) -> int:
        t0 = time.perf_counter()
        slot = self._slot_q.get()
        try:
            return self.lib.gpu_disk_open_f32(
                slot, base_addr + off_src, H, W, radius, base_addr + off_dx, base_addr + off_dst
            )
        finally:
            self._slot_q.put(slot)
            self._record_op("disk_open_f32", time.perf_counter() - t0)

    def execute_granularity_spectrum(self, base_addr: int, mm: mmap.mmap, use_f32: bool) -> int:
        t0 = time.perf_counter()
        meta = struct.unpack_from("<iiiiiiQQQQQQQQ", mm, 0)
        H, W, ng, total_obj, total_nnz, has_mask = meta[:6]
        off_pix, off_msk, off_ip, off_idx, off_dat, off_ar, off_img_m, off_obj_m = meta[6:]
        slot = self._slot_q.get()
        fn = self.lib.gpu_granularity_spectrum_f32 if use_f32 else self.lib.gpu_granularity_spectrum_f64
        op_name = "granularity_spectrum_f32" if use_f32 else "granularity_spectrum_f64"
        try:
            return fn(
                slot,
                base_addr + off_pix,
                (base_addr + off_msk) if has_mask else 0,
                H, W, ng, total_obj, total_nnz,
                base_addr + off_ip, base_addr + off_idx, base_addr + off_dat, base_addr + off_ar,
                base_addr + off_img_m, base_addr + off_obj_m,
            )
        finally:
            self._slot_q.put(slot)
            self._record_op(op_name, time.perf_counter() - t0)

    def execute_edt_2d_colors_f64(
        self, base_addr: int, H: int, W: int, max_color: int, off_colors: int, off_out: int
    ) -> int:
        t0 = time.perf_counter()
        slot = self._slot_q.get()
        try:
            return self.lib.gpu_edt_2d_colors_f64(
                slot, base_addr + off_colors, H, W, max_color, base_addr + off_out
            )
        finally:
            self._slot_q.put(slot)
            self._record_op("edt_2d_colors_f64", time.perf_counter() - t0)

    def execute_illum_bg_gauss_f64(self, base_addr: int, mm: mmap.mmap) -> int:
        t0 = time.perf_counter()
        meta = struct.unpack_from("<iiiiiiQQQQ", mm, 0)
        H, W, block_h, block_w, rad, has_mask = meta[:6]
        off_src, off_msk, off_kern, off_dst = meta[6:]
        slot = self._slot_q.get()
        try:
            return self.lib.gpu_illum_bg_gauss_f64(
                slot,
                base_addr + off_src,
                (base_addr + off_msk) if has_mask else 0,
                H, W, block_h, block_w,
                base_addr + off_kern, rad,
                base_addr + off_dst,
            )
        finally:
            self._slot_q.put(slot)
            self._record_op("illum_bg_gauss_f64", time.perf_counter() - t0)

    def execute_granularity_full_batch_f32(self, base_addr: int, mm: mmap.mmap) -> int:
        acquired = (
            self._gran_sem.acquire(blocking=True, timeout=self._cosched_timeout_sec)
            if self._cosched_timeout_sec > 0.0
            else self._gran_sem.acquire(blocking=False)
        )
        if not acquired:
            self._record_op("granularity_cpu_cosched", 0.0)
            return 2
        t0 = time.perf_counter()
        try:
            meta = struct.unpack_from("<iiiiiiiddQQQQQQQQQ", mm, 0)
            C, H, W, radius, ng, total_obj, total_nnz, sub_sz, img_sz = meta[:9]
            off_imgs, off_dx, off_ip, off_idx, off_dat, off_ar, off_sm, off_im, off_om = meta[9:]
            slot = self._slot_q.get()
            try:
                return self.lib.gpu_granularity_full_batch_f32(
                    slot,
                    base_addr + off_imgs,
                    C, H, W,
                    sub_sz, img_sz, radius,
                    base_addr + off_dx,
                    ng, total_obj, total_nnz,
                    base_addr + off_ip, base_addr + off_idx, base_addr + off_dat, base_addr + off_ar,
                    base_addr + off_sm, base_addr + off_im, base_addr + off_om,
                )
            finally:
                self._slot_q.put(slot)
                self._record_op("granularity_full_batch_f32", time.perf_counter() - t0)
        finally:
            self._gran_sem.release()


class _GpuRpcRequestHandler(socketserver.BaseRequestHandler):
    def handle(self) -> None:
        engine: BlackwellGpuEngine = self.server.engine  # type: ignore[attr-defined]
        sock: socket.socket = self.request
        mm: Optional[mmap.mmap] = None
        fd_obj = None
        last_shm_path: Optional[str] = None
        base_addr = 0
        # Hold numpy buffer view to get stable raw pointer to mmap without copying
        mm_arr: Optional[np.ndarray] = None

        try:
            while True:
                raw_hdr = _recv_exact(sock, HDR_SIZE)
                if raw_hdr is None:
                    break
                op, _flags, p0, p1, p2, p3, p4, p5, d0, d1, d2, d3 = struct.unpack(HDR_FMT, raw_hdr)

                if op == OP_INIT:
                    path_bytes = _recv_exact(sock, int(p0))
                    if path_bytes is None:
                        break
                    shm_path = path_bytes.decode("utf-8")
                    last_shm_path = shm_path
                    if mm is not None:
                        del mm_arr
                        mm.close()
                        fd_obj.close()
                    fd_obj = open(shm_path, "r+b")
                    mm = mmap.mmap(fd_obj.fileno(), 0)
                    mm_arr = np.frombuffer(mm, dtype=np.uint8)
                    base_addr = int(mm_arr.ctypes.data)
                    sock.sendall(struct.pack(REP_FMT, 0, 0, len(mm), 0, 0.0, 0.0, 0.0, 0.0))
                elif op == OP_STATS:
                    payload = json.dumps(engine.stats()).encode("utf-8")
                    sock.sendall(struct.pack(REP_FMT, 0, len(payload), 0, 0, 0.0, 0.0, 0.0, 0.0))
                    sock.sendall(payload)
                elif mm is None:
                    sock.sendall(struct.pack(REP_FMT, -99, 0, 0, 0, 0.0, 0.0, 0.0, 0.0))
                elif op == OP_COSTES_BISECT_F32:
                    rc, t1, t2, valid, n_fb = engine.execute_costes_bisect_f32(
                        base_addr, mm, int(p0), int(p1), int(p2), d0, d1, d2, d3
                    )
                    sock.sendall(struct.pack(REP_FMT, rc, 0, valid, n_fb, t1, t2, 0.0, 0.0))
                elif op == OP_RWC_RANKS_F32:
                    rc, max_rank = engine.execute_rwc_ranks_f32(base_addr, int(p0), int(p1))
                    sock.sendall(struct.pack(REP_FMT, rc, 0, max_rank, 0, 0.0, 0.0, 0.0, 0.0))
                elif op == OP_ZERNIKE_2D:
                    rc = engine.execute_zernike_2d(base_addr, mm)
                    sock.sendall(struct.pack(REP_FMT, rc, 0, 0, 0, 0.0, 0.0, 0.0, 0.0))
                elif op == OP_ENHANCE_SPECKLES_F32:
                    rc = engine.execute_enhance_speckles_f32(
                        base_addr, int(p0), int(p1), int(p2), int(p3), int(p4), int(p5)
                    )
                    sock.sendall(struct.pack(REP_FMT, rc, 0, 0, 0, 0.0, 0.0, 0.0, 0.0))
                elif op == OP_HARALICK_IMAGE_U8:
                    rc = engine.execute_haralick_image_u8(
                        base_addr, int(p0), int(p1), int(p2), int(p3), int(p4), int(p5)
                    )
                    sock.sendall(struct.pack(REP_FMT, rc, 0, 0, 0, 0.0, 0.0, 0.0, 0.0))
                elif op == OP_GRANULARITY_SPMV_F64:
                    rc = engine.execute_granularity_spmv_f64(base_addr, mm)
                    sock.sendall(struct.pack(REP_FMT, rc, 0, 0, 0, 0.0, 0.0, 0.0, 0.0))
                elif op == OP_RADIAL_ACCUM_F32:
                    rc = engine.execute_radial_accum_f32(base_addr, mm)
                    sock.sendall(struct.pack(REP_FMT, rc, 0, 0, 0, 0.0, 0.0, 0.0, 0.0))
                elif op == OP_DISK_OPEN_F32:
                    rc = engine.execute_disk_open_f32(
                        base_addr, int(p0), int(p1), int(p2), int(p3), int(p4), int(p5)
                    )
                    sock.sendall(struct.pack(REP_FMT, rc, 0, 0, 0, 0.0, 0.0, 0.0, 0.0))
                elif op == OP_GRANULARITY_SPECTRUM_F32:
                    rc = engine.execute_granularity_spectrum(base_addr, mm, use_f32=True)
                    sock.sendall(struct.pack(REP_FMT, rc, 0, 0, 0, 0.0, 0.0, 0.0, 0.0))
                elif op == OP_GRANULARITY_SPECTRUM_F64:
                    rc = engine.execute_granularity_spectrum(base_addr, mm, use_f32=False)
                    sock.sendall(struct.pack(REP_FMT, rc, 0, 0, 0, 0.0, 0.0, 0.0, 0.0))
                elif op == OP_EDT_2D_COLORS_F64:
                    rc = engine.execute_edt_2d_colors_f64(
                        base_addr, int(p0), int(p1), int(p2), int(p3), int(p4)
                    )
                    sock.sendall(struct.pack(REP_FMT, rc, 0, 0, 0, 0.0, 0.0, 0.0, 0.0))
                elif op == OP_ILLUM_BG_GAUSS_F64:
                    rc = engine.execute_illum_bg_gauss_f64(base_addr, mm)
                    sock.sendall(struct.pack(REP_FMT, rc, 0, 0, 0, 0.0, 0.0, 0.0, 0.0))
                elif op == OP_GRANULARITY_FULL_BATCH_F32:
                    rc = engine.execute_granularity_full_batch_f32(base_addr, mm)
                    sock.sendall(struct.pack(REP_FMT, rc, 0, 0, 0, 0.0, 0.0, 0.0, 0.0))
                else:
                    sock.sendall(struct.pack(REP_FMT, -98, 0, 0, 0, 0.0, 0.0, 0.0, 0.0))
        finally:
            if mm_arr is not None:
                del mm_arr
            if mm is not None:
                mm.close()
            if fd_obj is not None:
                fd_obj.close()
            if last_shm_path and last_shm_path.startswith("/dev/shm/cp_gpu_cli_"):
                Path(last_shm_path).unlink(missing_ok=True)


class CudaRpcServer(socketserver.ThreadingUnixStreamServer):
    allow_reuse_address = True
    daemon_threads = True
    request_queue_size = 128

    def __init__(self, socket_path: Path, n_slots: int = 0, gpu_id: Optional[str] = None) -> None:
        self.socket_path = Path(socket_path)
        if self.socket_path.exists():
            self.socket_path.unlink()
        self.socket_path.parent.mkdir(parents=True, exist_ok=True)
        self.engine = CudaGpuEngine(n_slots=n_slots, gpu_id=gpu_id)
        super().__init__(str(self.socket_path), _GpuRpcRequestHandler)
        os.chmod(self.socket_path, 0o660)

    def server_close(self) -> None:
        super().server_close()
        self.engine.close()
        if self.socket_path.exists():
            self.socket_path.unlink(missing_ok=True)


BlackwellGpuEngine = CudaGpuEngine
BlackwellGpuRpcServer = CudaRpcServer


def run_server_blocking(
    socket_path: Path, n_slots: int = 0, stats_out: Optional[Path] = None, gpu_id: Optional[str] = None
) -> None:
    server = CudaRpcServer(socket_path=socket_path, n_slots=n_slots, gpu_id=gpu_id)

    def _stop_handler(_signum, _frame):
        threading.Thread(target=server.shutdown, daemon=True).start()

    signal.signal(signal.SIGTERM, _stop_handler)
    signal.signal(signal.SIGINT, _stop_handler)
    try:
        server.serve_forever(poll_interval=0.2)
    finally:
        st = server.engine.stats()
        if stats_out is not None:
            stats_out.write_text(json.dumps(st, indent=2), encoding="utf-8")
        server.server_close()


def main() -> None:
    parser = argparse.ArgumentParser(description="Multi-arch NVIDIA CUDA zero-copy SHM RPC server.")
    parser.add_argument("--socket", type=Path, required=True)
    parser.add_argument("--streams", type=int, default=0, help="Concurrent CUDA streams (0 = auto from free VRAM)")
    parser.add_argument("--gpu-id", type=str, default=None)
    parser.add_argument("--stats-out", type=Path, default=None)
    args = parser.parse_args()
    run_server_blocking(
        socket_path=args.socket, n_slots=args.streams, stats_out=args.stats_out, gpu_id=args.gpu_id
    )


if __name__ == "__main__":
    main()
