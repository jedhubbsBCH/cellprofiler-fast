"""Cross-platform host + Docker Engine resource introspection, automatic worker budgeting,
staging-directory selection, and Windows <-> Linux container path translation.

Ensures zero-config, OOM-free execution across both high-RAM Linux servers (e.g. 503 GB / 48 cores)
and 32 GB Windows 11 workstations running Docker Desktop (WSL2 default 50% RAM cap or custom `.wslconfig`).
"""
from __future__ import annotations

import contextlib
import ctypes
from dataclasses import asdict, dataclass
import multiprocessing as mp
import os
from pathlib import Path, PurePosixPath
import platform
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import uuid
from typing import Any, Dict, Iterator, List, Optional, Tuple

try:
    import fcntl as _fcntl
except ImportError:  # pragma: no cover - native Windows
    _fcntl = None  # type: ignore[assignment]

try:
    import msvcrt as _msvcrt
except ImportError:  # pragma: no cover - POSIX
    _msvcrt = None  # type: ignore[assignment]


# Empirically measured private per-worker CellProfiler 4.2.8 (cp_accel) memory footprints:
#   - 1080x1080 (5-ch, 1.17 MP): 724 MB median / 904 MB peak PSS -> 1.20 GB safe budget/worker
#   - 2160x2160 (5-ch, 4.67 MP): ~2.20 GB safe budget/worker (4x pixel area)
WORKER_RAM_GB_STANDARD = 1.20
WORKER_RAM_GB_HIRES = 2.20
HIRES_PIXEL_THRESHOLD = 1_600_000  # > ~1265x1265 switches to hi-res per-worker budget

# /dev/shm staging consumes ~2.3 GB (30-well) to ~4.5 GB (60-well) of RAM;
# only use /dev/shm on Linux hosts with >= 64 GB effective RAM and >= 12 GB free in /dev/shm.
SHM_MIN_EFFECTIVE_RAM_GB = 64.0
SHM_MIN_FREE_GB = 12.0

_DOCKER_CACHE_TTL_SEC = 60.0
_DOCKER_CACHE: Optional[Tuple[float, Optional[float], Optional[int], Optional[str]]] = None


def is_windows() -> bool:
    return os.name == "nt" or sys.platform.startswith("win")


def find_nvidia_smi() -> Optional[str]:
    """Locate `nvidia-smi` across Linux/WSL PATH and standard Windows driver install directories."""
    found = shutil.which("nvidia-smi")
    if found:
        return found
    if is_windows():
        found_exe = shutil.which("nvidia-smi.exe")
        if found_exe:
            return found_exe
        candidates = [
            Path(os.environ.get("SystemRoot", r"C:\Windows")) / "System32" / "nvidia-smi.exe",
            Path(os.environ.get("ProgramFiles", r"C:\Program Files"))
            / "NVIDIA Corporation"
            / "NVSMI"
            / "nvidia-smi.exe",
        ]
        for cand in candidates:
            if cand.is_file():
                return str(cand)
    elif Path("/usr/bin/nvidia-smi").is_file():
        return "/usr/bin/nvidia-smi"
    return None


@contextlib.contextmanager
def cross_platform_file_lock(
    lock_path: Path,
    thread_lock: Optional[threading.Lock] = None,
    timeout_sec: float = 300.0,
) -> Iterator[None]:
    """Cross-process + in-process thread lock (`fcntl.flock` on POSIX, `msvcrt.locking` on Windows)."""
    cm = thread_lock if thread_lock is not None else contextlib.nullcontext()
    with cm:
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
                deadline = time.monotonic() + float(timeout_sec)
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


def in_docker_container() -> bool:
    """Return True when running inside a Linux Docker/OCI container."""
    env_flag = os.environ.get("CP_FAST_IN_CONTAINER", "").strip().lower()
    if env_flag in ("1", "true", "yes"):
        return True
    if env_flag in ("0", "false", "no"):
        return False
    if Path("/.dockerenv").exists():
        return True
    try:
        cg = Path("/proc/1/cgroup").read_text(encoding="utf-8", errors="ignore")
        if any(tok in cg for tok in ("docker", "containerd", "kubepods", "podman")):
            return True
    except OSError:
        pass
    return False


def resolve_local_cp_python() -> Optional[Path]:
    """Locate a local Python executable that has `cellprofiler` and `cellprofiler_core` installed.

    Resolution order:
      1. `CP_LOCAL_PYTHON` env override (if it exists on disk).
      2. In-container `/opt/venv/bin/python3` when `/opt/venv/bin/cellprofiler` is present.
      3. Current `sys.executable` when `cellprofiler` and `cellprofiler_core` are importable
         (for portable Windows/macOS bundles and local conda/pip installs without Docker).
    """
    env_py = os.environ.get("CP_LOCAL_PYTHON", "").strip()
    if env_py:
        p = Path(env_py)
        if p.is_file():
            return p
    cp_py = Path("/opt/venv/bin/python3")
    cp_bin = Path(os.environ.get("CP_LOCAL_BIN", "/opt/venv/bin/cellprofiler"))
    if cp_py.is_file() and cp_bin.is_file():
        return cp_py
    try:
        import importlib.util

        if (
            importlib.util.find_spec("cellprofiler_core") is not None
            and importlib.util.find_spec("cellprofiler") is not None
        ):
            return Path(sys.executable)
    except Exception:
        pass
    return None


def use_local_cellprofiler() -> bool:
    """Return True when CellProfiler 4.2.8/4.2.9 should be executed locally (in-container `/opt/venv`
    or a native Python environment with `cellprofiler` installed) rather than shelling out to Docker."""
    mode = os.environ.get("CP_EXECUTION_MODE", "auto").strip().lower()
    if mode == "local":
        return True
    if mode == "docker":
        return False
    return resolve_local_cp_python() is not None


def cgroup_memory_limit_gb() -> Optional[float]:
    """Read Linux container cgroup v2/v1 memory ceiling in GiB, or None if unlimited/not Linux."""
    if is_windows():
        return None
    # cgroup v2
    v2 = Path("/sys/fs/cgroup/memory.max")
    try:
        if v2.is_file():
            raw = v2.read_text(encoding="utf-8").strip()
            if raw and raw != "max":
                val = int(raw)
                # Ignore absurdly high sentinel values (> 128 TiB)
                if 0 < val < (128 * (1024**4)):
                    return round(val / (1024.0**3), 1)
    except Exception:
        pass
    # cgroup v1
    v1 = Path("/sys/fs/cgroup/memory/memory.limit_in_bytes")
    try:
        if v1.is_file():
            raw = v1.read_text(encoding="utf-8").strip()
            if raw:
                val = int(raw)
                if 0 < val < (128 * (1024**4)):
                    return round(val / (1024.0**3), 1)
    except Exception:
        pass
    return None


def cgroup_cpu_limit() -> Optional[int]:
    """Read Linux container cgroup v2/v1 CPU quota as an integer core count, or None if unlimited."""
    if is_windows():
        return None
    v2 = Path("/sys/fs/cgroup/cpu.max")
    try:
        if v2.is_file():
            parts = v2.read_text(encoding="utf-8").strip().split()
            if len(parts) == 2 and parts[0] != "max":
                quota, period = int(parts[0]), int(parts[1])
                if quota > 0 and period > 0:
                    return max(1, int(quota // period))
    except Exception:
        pass
    try:
        q_p = Path("/sys/fs/cgroup/cpu/cpu.cfs_quota_us")
        p_p = Path("/sys/fs/cgroup/cpu/cpu.cfs_period_us")
        if q_p.is_file() and p_p.is_file():
            quota = int(q_p.read_text(encoding="utf-8").strip())
            period = int(p_p.read_text(encoding="utf-8").strip())
            if quota > 0 and period > 0:
                return max(1, int(quota // period))
    except Exception:
        pass
    return None


def get_mp_context(prefer: str = "forkserver") -> mp.context.BaseContext:
    """Return a safe multiprocessing context (`forkserver` on POSIX, `spawn` on Windows)."""
    avail = mp.get_all_start_methods()
    if prefer in avail:
        return mp.get_context(prefer)
    if "spawn" in avail:
        return mp.get_context("spawn")
    return mp.get_context()


def docker_user_flags() -> List[str]:
    """Return `--user uid:gid` on POSIX hosts; empty list on Windows (Docker Desktop manages NTFS perms)."""
    if hasattr(os, "getuid") and hasattr(os, "getgid"):
        return ["--user", f"{os.getuid()}:{os.getgid()}"]
    return []


def format_docker_host_path(host_path: Path | str, *, force_windows: bool = False) -> str:
    """Format a host path for Docker `-v <host>:<container>` mounts (forward-slash drive paths on Windows)."""
    raw = str(host_path)
    if force_windows or is_windows():
        s = raw if force_windows else str(Path(raw).resolve())
        m = re.match(r"^([A-Za-z]):[\\/](.*)$", s)
        if m:
            rest = m.group(2).replace("\\", "/").strip("/")
            return f"{m.group(1)}:/{rest}" if rest else f"{m.group(1)}:/"
        m_root = re.match(r"^([A-Za-z]):$", s)
        if m_root:
            return f"{m_root.group(1)}:/"
        return s
    return str(Path(raw).resolve())


def to_container_path(host_path: Path | str, *, force_windows: bool = False) -> str:
    """Translate a host path into a valid Linux container POSIX path.

    - On POSIX hosts: identity mount (`str(Path(host_path).resolve())`).
    - On Windows hosts: maps `C:\\Users\\foo\\bar` -> `/mnt/host/c/Users/foo/bar`
      and UNC `\\\\server\\share\\x` -> `/mnt/host_unc/server/share/x`.
    """
    raw = str(host_path)
    if force_windows or is_windows():
        s = raw if force_windows else str(Path(raw).resolve())
        # Windows drive path: C:\... or C:/...
        m = re.match(r"^([A-Za-z]):[\\/](.*)$", s)
        if m:
            drive = m.group(1).lower()
            rest = m.group(2).replace("\\", "/").strip("/")
            return f"/mnt/host/{drive}/{rest}" if rest else f"/mnt/host/{drive}"
        m_root = re.match(r"^([A-Za-z]):$", s)
        if m_root:
            return f"/mnt/host/{m_root.group(1).lower()}"
        # UNC path: \\server\share\...
        if s.startswith("\\\\") or s.startswith("//"):
            rest = s.lstrip("\\/").replace("\\", "/")
            return f"/mnt/host_unc/{rest}"
        return PurePosixPath(s.replace("\\", "/")).as_posix()
    return str(Path(raw).resolve())


def host_total_ram_gb() -> float:
    """Cross-platform physical host RAM detection in GiB (Windows, Linux, macOS)."""
    # 1. Windows native GlobalMemoryStatusEx (no psutil dependency required)
    if is_windows():
        try:
            class _MEMORYSTATUSEX(ctypes.Structure):
                _fields_ = [
                    ("dwLength", ctypes.c_ulong),
                    ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong),
                    ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong),
                    ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong),
                    ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
                ]

            st = _MEMORYSTATUSEX()
            st.dwLength = ctypes.sizeof(_MEMORYSTATUSEX)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(st)):  # type: ignore[attr-defined]
                return round(float(st.ullTotalPhys) / (1024.0**3), 1)
        except Exception:
            pass

    # 2. Linux /proc/meminfo
    try:
        with open("/proc/meminfo", encoding="utf-8") as fh:
            for line in fh:
                if line.startswith("MemTotal:"):
                    return round(int(line.split()[1]) / (1024.0 * 1024.0), 1)
    except Exception:
        pass

    # 3. POSIX sysconf (Linux/macOS)
    if hasattr(os, "sysconf"):
        try:
            pages = os.sysconf("SC_PHYS_PAGES")
            page_size = os.sysconf("SC_PAGE_SIZE")
            if pages > 0 and page_size > 0:
                return round((pages * page_size) / (1024.0**3), 1)
        except Exception:
            pass

    # 4. macOS sysctl fallback
    if sys.platform == "darwin":
        try:
            out = subprocess.check_output(["sysctl", "-n", "hw.memsize"], timeout=2.0).decode().strip()
            return round(int(out) / (1024.0**3), 1)
        except Exception:
            pass

    return 0.0


def query_docker_engine_limits(force_refresh: bool = False) -> Tuple[Optional[float], Optional[int], Optional[str]]:
    """Query Docker Engine's live MemTotal (GiB), NCPU, and OperatingSystem string.

    Critical on Windows + Docker Desktop (WSL2): even on a 32 GB Windows PC, stock WSL2
    caps Docker's VM at 16 GB (50% of host RAM). Querying `docker info` discovers the true
    ceiling automatically without requiring any user configuration.
    """
    global _DOCKER_CACHE
    now = time.monotonic()
    if not force_refresh and _DOCKER_CACHE is not None and (now - _DOCKER_CACHE[0]) < _DOCKER_CACHE_TTL_SEC:
        _, mem_gb, ncpu, os_str = _DOCKER_CACHE
        return mem_gb, ncpu, os_str

    mem_gb: Optional[float] = None
    ncpu: Optional[int] = None
    os_str: Optional[str] = None
    try:
        proc = subprocess.run(
            ["docker", "info", "--format", "{{.MemTotal}}|{{.NCPU}}|{{.OperatingSystem}}"],
            capture_output=True,
            text=True,
            timeout=3.0,
            check=False,
        )
        if proc.returncode == 0 and proc.stdout.strip():
            parts = proc.stdout.strip().splitlines()[0].split("|")
            if len(parts) >= 2:
                mem_bytes = int(parts[0].strip())
                if mem_bytes > 0:
                    mem_gb = round(mem_bytes / (1024.0**3), 1)
                c = int(parts[1].strip())
                if c > 0:
                    ncpu = c
            if len(parts) >= 3:
                os_str = parts[2].strip() or None
    except Exception:
        pass

    _DOCKER_CACHE = (now, mem_gb, ncpu, os_str)
    return mem_gb, ncpu, os_str


def shm_free_gb() -> float:
    """Return available GiB in `/dev/shm` on POSIX, or 0.0 on Windows/unavailable."""
    if is_windows():
        return 0.0
    shm = Path("/dev/shm")
    if not shm.is_dir() or not os.access(shm, os.W_OK):
        return 0.0
    try:
        return round(shutil.disk_usage(shm).free / (1024.0**3), 1)
    except Exception:
        return 0.0


@dataclass(frozen=True)
class WorkerBudget:
    platform: str
    logical_cpus: int
    ram_gb: float
    docker_ram_gb: Optional[float]
    docker_cpus: Optional[int]
    docker_os: Optional[str]
    effective_cpus: int
    effective_ram_gb: float
    usable_ram_gb: float
    staging_mode: str  # "shm" | "disk"
    recommended_workers: int
    recommended_workers_hires: int
    safe_max_workers: int
    safe_max_workers_hires: int
    budget_note: str

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def compute_worker_budget(
    *,
    host_cpus: Optional[int] = None,
    host_ram_gb: Optional[float] = None,
    docker_ram_gb: Optional[float] = None,
    docker_cpus: Optional[int] = None,
    docker_os: Optional[str] = None,
    platform_name: Optional[str] = None,
    avail_shm_gb: Optional[float] = None,
    probe_docker: bool = True,
    in_container: Optional[bool] = None,
) -> WorkerBudget:
    """Deterministically compute safe CellProfiler worker budgets and staging mode.

    Pure function when explicit overrides are supplied (ideal for deterministic unit tests);
    probes live host, container cgroups, or Docker Engine limits otherwise.
    """
    plat = (platform_name or ("windows" if is_windows() else platform.system().lower())).lower()
    h_cpus = max(1, int(host_cpus if host_cpus is not None else (os.cpu_count() or 1)))
    h_ram = float(host_ram_gb if host_ram_gb is not None else host_total_ram_gb())
    running_in_container = (
        bool(in_container)
        if in_container is not None
        else (in_docker_container() if (platform_name is None and docker_ram_gb is None and docker_cpus is None) else False)
    )

    d_ram = docker_ram_gb
    d_cpus = docker_cpus
    d_os = docker_os
    if running_in_container:
        cg_ram = cgroup_memory_limit_gb()
        cg_cpus = cgroup_cpu_limit()
        if d_ram is None:
            d_ram = min(h_ram, cg_ram) if (cg_ram is not None and h_ram > 0) else (cg_ram or (h_ram if h_ram > 0 else None))
        if d_cpus is None:
            d_cpus = min(h_cpus, cg_cpus) if cg_cpus is not None else h_cpus
        if d_os is None:
            d_os = "Docker Container (Local CP 4.2.8)"
    elif probe_docker and d_ram is None and d_cpus is None:
        d_ram, d_cpus, d_os = query_docker_engine_limits()

    eff_cpus = min(h_cpus, int(d_cpus)) if (d_cpus is not None and d_cpus > 0) else h_cpus
    eff_cpus = max(1, eff_cpus)

    # Detect whether Docker is running inside a memory-capped VM (Windows Docker Desktop / WSL2 / macOS)
    is_vm_docker = (
        plat.startswith("win")
        or plat == "darwin"
        or (d_ram is not None and h_ram > 0 and d_ram < h_ram * 0.90)
        or bool(d_os and any(tok in d_os.lower() for tok in ("docker desktop", "wsl")))
    )

    if d_ram is not None and d_ram > 0:
        eff_ram = min(h_ram, d_ram) if h_ram > 0 else d_ram
    elif h_ram > 0:
        # On Windows without `docker info` reachable yet, assume stock WSL2 50% RAM cap so we NEVER OOM.
        eff_ram = round(h_ram * 0.5, 1) if plat.startswith("win") else h_ram
    else:
        eff_ram = 16.0  # conservative unknown fallback

    # Decide staging mode: only use /dev/shm on native Linux hosts with ample RAM & free /dev/shm.
    free_shm = float(avail_shm_gb) if avail_shm_gb is not None else (0.0 if plat.startswith("win") else shm_free_gb())
    use_shm = (
        not plat.startswith("win")
        and plat != "darwin"
        and not is_vm_docker
        and eff_ram >= SHM_MIN_EFFECTIVE_RAM_GB
        and free_shm >= SHM_MIN_FREE_GB
    )
    staging_mode = "shm" if use_shm else "disk"

    # Compute usable worker RAM after reserving OS / Docker VM / parent overhead.
    if is_vm_docker or (running_in_container and eff_ram < SHM_MIN_EFFECTIVE_RAM_GB):
        # Inside Docker Desktop / WSL2 VM or memory-bounded container:
        # reserve max(2.2 GB, 15% of container/VM RAM) for viz_engine + Linux page cache.
        vm_reserve = max(2.2, 0.15 * eff_ram)
        usable_in_vm = max(1.5, eff_ram - vm_reserve)
        if not running_in_container and h_ram > 0:
            usable_on_host = max(1.5, h_ram - 5.5)
            usable_ram = min(usable_in_vm, usable_on_host)
        else:
            usable_ram = usable_in_vm
    else:
        # Native Linux host: reserve max(4.5 GB, 12% of RAM) for OS, viz_engine, browser, page cache,
        # plus 5 GB if /dev/shm staging is active.
        os_reserve = max(4.5, 0.12 * eff_ram) + (5.0 if use_shm else 0.0)
        usable_ram = max(1.5, eff_ram - os_reserve)

    # Recommended (conservative, ~1.20 GB/worker @ 1080px, ~2.20 GB/worker @ 2160px)
    # and hard safe ceiling (~1.05 GB/worker @ 1080px, ~1.95 GB/worker @ 2160px).
    rec_std = max(1, min(eff_cpus, int(usable_ram // WORKER_RAM_GB_STANDARD)))
    max_std = max(rec_std, min(eff_cpus, int(usable_ram // 1.05)))
    rec_hi = max(1, min(eff_cpus, int(usable_ram // WORKER_RAM_GB_HIRES)))
    max_hi = max(rec_hi, min(eff_cpus, int(usable_ram // 1.95)))

    if running_in_container:
        note = (
            f"Auto-tuned for {eff_cpus} cores · {eff_ram:.0f} GB container RAM "
            f"({'/dev/shm' if use_shm else 'local disk'} staging)"
        )
    elif plat.startswith("win") or is_vm_docker:
        if d_ram is not None:
            note = (
                f"Auto-tuned for {eff_ram:.0f} GB Docker VM limit "
                f"({h_ram:.0f} GB host RAM, disk staging)"
                if h_ram > 0
                else f"Auto-tuned for {eff_ram:.0f} GB Docker VM limit (disk staging)"
            )
        else:
            note = f"Auto-tuned for Windows WSL2 (~{eff_ram:.0f} GB Docker cap of {h_ram:.0f} GB RAM, disk staging)"
    elif use_shm:
        note = f"Auto-tuned for {eff_cpus} cores · {eff_ram:.0f} GB RAM (/dev/shm staging)"
    else:
        note = f"Auto-tuned for {eff_ram:.0f} GB RAM (disk staging to maximize worker headroom)"

    return WorkerBudget(
        platform=plat,
        logical_cpus=h_cpus,
        ram_gb=round(h_ram, 1),
        docker_ram_gb=round(d_ram, 1) if d_ram is not None else None,
        docker_cpus=int(d_cpus) if d_cpus is not None else None,
        docker_os=d_os,
        effective_cpus=eff_cpus,
        effective_ram_gb=round(eff_ram, 1),
        usable_ram_gb=round(usable_ram, 1),
        staging_mode=staging_mode,
        recommended_workers=rec_std,
        recommended_workers_hires=rec_hi,
        safe_max_workers=max_std,
        safe_max_workers_hires=max_hi,
        budget_note=note,
    )


def select_workers_for_plate(
    requested_workers: Optional[int],
    *,
    image_width: int = 0,
    image_height: int = 0,
    n_items: Optional[int] = None,
    budget: Optional[WorkerBudget] = None,
) -> Tuple[int, bool, WorkerBudget]:
    """Return `(effective_workers, was_clamped, budget)` enforcing the host/Docker RAM safety ceiling."""
    b = budget if budget is not None else compute_worker_budget()
    pixels = int(image_width or 0) * int(image_height or 0)
    is_hires = pixels > HIRES_PIXEL_THRESHOLD
    rec = b.recommended_workers_hires if is_hires else b.recommended_workers
    ceiling = b.safe_max_workers_hires if is_hires else b.safe_max_workers

    if requested_workers is None or int(requested_workers) <= 0:
        chosen = rec
        clamped = False
    else:
        req = int(requested_workers)
        clamped = req > ceiling
        chosen = max(1, min(req, ceiling))

    if n_items is not None and n_items > 0:
        chosen = min(chosen, int(n_items))
    return max(1, chosen), clamped, b


def make_stage_dir(
    plate_id: str,
    stage: str,
    *,
    fallback_parent: Optional[Path] = None,
    budget: Optional[WorkerBudget] = None,
) -> Tuple[Path, str]:
    """Create a CellProfiler staging directory in `/dev/shm` (high-RAM Linux only)
    or on local NVMe/temp disk (Windows, macOS, or <= 64 GB RAM machines).

    Returns `(stage_dir, staging_mode)` where `staging_mode` is `'shm'` or `'disk'`.
    """
    b = budget if budget is not None else compute_worker_budget()
    safe_plate = re.sub(r"[^A-Za-z0-9_.-]+", "_", plate_id)
    folder_name = f"cp_cuda_{safe_plate}_{stage}_{os.getpid()}_{uuid.uuid4().hex[:8]}"

    if b.staging_mode == "shm" and Path("/dev/shm").is_dir():
        stage_dir = Path("/dev/shm") / folder_name
        mode = "shm"
    else:
        env_stage = os.environ.get("CP_FAST_STAGE_DIR", "").strip()
        if env_stage:
            base = Path(env_stage)
        elif in_docker_container():
            # Inside Docker Desktop (WSL2), container `/tmp` is native Linux ext4 and 5-10x faster
            # than NTFS bind-mounted `/app/outputs` for thousands of temporary shard CSVs.
            tmp_base = Path(tempfile.gettempdir()) / "cp_cuda_stage"
            tmp_free_gb = 0.0
            try:
                tmp_free_gb = shutil.disk_usage(tempfile.gettempdir()).free / (1024.0**3)
            except OSError:
                pass
            if tmp_free_gb >= 10.0 or fallback_parent is None:
                base = tmp_base
            else:
                base = Path(fallback_parent) / "_cp_stage"
        elif fallback_parent is not None:
            base = Path(fallback_parent) / "_cp_stage"
        else:
            base = Path(tempfile.gettempdir()) / "cp_cuda_stage"
        base.mkdir(parents=True, exist_ok=True)
        stage_dir = base / folder_name
        mode = "disk"

    if stage_dir.exists():
        shutil.rmtree(stage_dir)
    stage_dir.mkdir(parents=True, exist_ok=True)
    return stage_dir, mode
