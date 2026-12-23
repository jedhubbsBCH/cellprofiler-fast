"""Persistent multi-worker CellProfiler 4.2.8 executor (runs inside CP 4.2.8 container).

Eliminates per-shard Docker/JVM cold starts and static-shard stragglers via:
  1. `illumination`: Multi-core map-reduce for CorrectIlluminationCalculate (All mode),
     using exact CP 4.2.8 skimage.transform.resize + centrosome strel_disk + skimage median.
  2. `analysis`: Single persistent container with N worker processes dynamically pulling
     1 FOV at a time from a shared work queue and streaming exact ExportToSpreadsheet
     tables into per-worker shard directories.
"""
from __future__ import annotations

import argparse
import contextlib
import csv
import json
import multiprocessing as mp
import os
from pathlib import Path
import queue
import shutil
import subprocess
import sys
import threading
import time
from typing import Dict, Iterator, List, Optional, Sequence, Set, Tuple
import uuid

import numpy as np
from PIL import Image as PILImage

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def _mp_start_method() -> str:
    """Return 'spawn' on Windows (or when CP_FAST_MP_START=spawn), else 'fork' on POSIX."""
    override = os.environ.get("CP_FAST_MP_START", "").strip().lower()
    if override in ("spawn", "fork", "forkserver"):
        return override
    if sys.platform == "win32" or "fork" not in mp.get_all_start_methods():
        return "spawn"
    return "fork"


def _close_memmap(mm: object) -> None:
    """Flush and release underlying mmap handle so Windows permits immediate temp-dir cleanup."""
    try:
        if hasattr(mm, "flush"):
            mm.flush()  # type: ignore[attr-defined]
        raw_mm = getattr(mm, "_mmap", None)
        if raw_mm is not None:
            raw_mm.close()
    except Exception:
        pass


def _set_single_thread_env() -> None:
    for var in (
        "OMP_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "MKL_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
        "VECLIB_MAXIMUM_THREADS",
    ):
        os.environ[var] = "1"


def _read_uint16_tiff_as_cp_float32(path: str) -> np.ndarray:
    """Read a 2D single-frame uint16 TIFF bit-identically to CellProfiler BioFormats rescale=True."""
    with PILImage.open(path) as im:
        n_frames = getattr(im, "n_frames", 1)
        if n_frames != 1:
            raise ValueError(f"Multi-frame TIFF ({n_frames} frames) not supported by fast PIL loader: {path}")
        raw = np.asarray(im)
    if raw.ndim != 2 or raw.dtype != np.uint16:
        raise ValueError(f"Expected 2D uint16 TIFF, got shape={raw.shape} dtype={raw.dtype} for {path}")
    return raw.astype(np.float32) / np.float32(65535.0)


# ---------------------------------------------------------------------------
# Subcommand 1: 48-core Bit-Exact Map-Reduce Illumination Calculation
# ---------------------------------------------------------------------------
def _illum_resize_worker(
    args: Tuple[
        List[Tuple[int, Dict[str, str]]],
        List[Tuple[str, Tuple[int, int], str]],
        int,
    ]
) -> int:
    """Map worker: load FOV TIFFs, apply exact CP 4.2.8 skimage.transform.resize, write float32 tiles into mmap."""
    import skimage.transform

    _set_single_thread_env()
    indexed_rows, ch_specs, n_total = args
    mmaps = {
        ch: np.memmap(mm_path, dtype=np.float32, mode="r+", shape=(n_total, sh, sw))
        for ch, (sh, sw), mm_path in ch_specs
    }
    try:
        for row_idx, row in indexed_rows:
            for ch, (sh, sw), _ in ch_specs:
                fpath = os.path.join(row[f"PathName_Orig{ch}"], row[f"FileName_Orig{ch}"])
                img = _read_uint16_tiff_as_cp_float32(fpath)
                small = skimage.transform.resize(img, (sh, sw), order=1, mode="symmetric")
                mmaps[ch][row_idx] = small.astype(np.float32, copy=False)
        return len(indexed_rows)
    finally:
        for mm in mmaps.values():
            _close_memmap(mm)
        mmaps.clear()


def run_illumination_mapreduce(
    cppipe_path: Path,
    load_data_csv: Path,
    out_dir: Path,
    channels: Sequence[str],
    n_workers: int,
) -> None:
    """Execute bit-exact 48-core map-reduce CellProfiler 4.2.8 illumination calculation.

    All 48 workers decode & resize TIFFs in parallel into pre-allocated float32 memmaps,
    then the parent reduces tiles in exact sequential float32 order (0..N-1) matching
    CorrectIlluminationImageProvider.add_image bit-for-bit so uint16 median-filter
    quantization boundaries are 100% identical to stock CellProfiler 4.2.8.
    """
    import cellprofiler_core.preferences as cpprefs
    cpprefs.set_headless()
    import cellprofiler_core.pipeline as cppipe
    import cellprofiler_core.modules
    import cellprofiler.modules
    import skimage.io
    import skimage.transform
    import skimage.util
    from cellprofiler_core.image import Image as CPImage

    _set_single_thread_env()
    out_dir.mkdir(parents=True, exist_ok=True)

    with open(load_data_csv, "r", encoding="utf-8", newline="") as fh:
        rows = list(csv.DictReader(fh))
    if not rows:
        raise ValueError(f"Empty illumination LoadData CSV: {load_data_csv}")

    # Load actual CP pipeline to read exact LoadData grouping, Resize, CorrectIlluminationCalculate & SaveImages objects
    pipeline = cppipe.Pipeline()
    pipeline.load(str(cppipe_path))
    modules = list(pipeline.modules())

    _ALLOWED_ACCEL_ILLUM_MODULES = {"LoadData", "Resize", "CorrectIlluminationCalculate", "SaveImages", "CreateBatchFiles"}
    for m in modules:
        if not m.enabled:
            continue
        if m.module_name == "CreateBatchFiles":
            continue
        if m.module_name not in _ALLOWED_ACCEL_ILLUM_MODULES:
            raise ValueError(
                f"Unsupported module {m.module_name!r} in accelerated illumination pipeline {cppipe_path.name}; "
                "pass `--stock` (`accelerated=False`) for non-standard illumination pipelines."
            )
        if m.module_name == "LoadData":
            if bool(getattr(getattr(m, "wants_rows", None), "value", False)):
                raise ValueError(
                    f"LoadData row-range filtering is unsupported in accelerated illumination ({cppipe_path.name}); "
                    "pass `--stock` (`accelerated=False`)."
                )
            if not bool(getattr(getattr(m, "rescale", None), "value", True)):
                raise ValueError(
                    f"LoadData `Rescale intensities?: No` is unsupported in accelerated illumination ({cppipe_path.name}); "
                    "pass `--stock` (`accelerated=False`)."
                )
        elif m.module_name == "Resize":
            sz_m = str(getattr(getattr(m, "size_method", None), "value", ""))
            if sz_m != "Resize by a fraction or multiple of the original size":
                raise ValueError(
                    f"Unsupported Resize method {sz_m!r} in accelerated illumination ({cppipe_path.name}); "
                    "pass `--stock` (`accelerated=False`)."
                )
            if m.spline_order() != 1:
                raise ValueError(
                    f"Unsupported Resize interpolation {getattr(getattr(m, 'interpolation', None), 'value', '')!r} "
                    f"in accelerated illumination ({cppipe_path.name}); only Bilinear is supported (use `--stock`)."
                )
            if int(getattr(getattr(m, "additional_image_count", None), "value", 0)) != 0:
                raise ValueError(
                    f"Resize with additional images is unsupported in accelerated illumination ({cppipe_path.name}); "
                    "pass `--stock` (`accelerated=False`)."
                )
        elif m.module_name == "CorrectIlluminationCalculate":
            ic = str(getattr(getattr(m, "intensity_choice", None), "value", ""))
            eoa = str(getattr(getattr(m, "each_or_all", None), "value", ""))
            if ic != "Regular":
                raise ValueError(
                    f"Unsupported CorrectIlluminationCalculate method {ic!r} in accelerated illumination "
                    f"({cppipe_path.name}); only 'Regular' is supported (use `--stock`)."
                )
            if eoa != "All: Across cycles":
                raise ValueError(
                    f"Unsupported CorrectIlluminationCalculate averaging {eoa!r} in accelerated illumination "
                    f"({cppipe_path.name}); only 'All: Across cycles' is supported (use `--stock`)."
                )
        elif m.module_name == "SaveImages":
            save_type = str(getattr(getattr(m, "save_image_or_figure", None), "value", "Image"))
            when_save = str(getattr(getattr(m, "when_to_save", None), "value", "Last cycle"))
            fn_method = str(getattr(getattr(m, "file_name_method", None), "value", "Single name"))
            if save_type != "Image" or when_save != "Last cycle" or fn_method != "Single name":
                raise ValueError(
                    f"Unsupported illumination SaveImages mode in {cppipe_path.name} "
                    f"(type={save_type!r}, when={when_save!r}, method={fn_method!r}); use `--stock`."
                )
            fmt = str(getattr(getattr(m, "file_format", None), "value", "npy")).lower().strip()
            if fmt not in ("npy", "tiff", "tif"):
                raise ValueError(
                    f"Unsupported illumination format {fmt!r} in {cppipe_path.name}; "
                    "accelerated illumination requires '.npy' or 32-bit floating point '.tiff' (use `--stock`)."
                )
            if fmt in ("tiff", "tif"):
                bd = str(m.get_bit_depth() if hasattr(m, "get_bit_depth") else "").strip().lower()
                if bd and bd not in ("32-bit floating point", "no conversion"):
                    raise ValueError(
                        f"Unsupported TIFF bit depth {bd!r} in {cppipe_path.name}; "
                        "use '32-bit floating point' TIFF or 'npy' (or `--stock`)."
                    )

    # Exact CellProfiler 4.2.8 LoadData grouping (supports Plate, Plate+Well, arbitrary tags, or ungrouped)
    group_tags: List[str] = []
    for m in modules:
        if not m.enabled:
            continue
        if m.module_name == "LoadData":
            if bool(m.wants_images.value) and bool(m.wants_image_groupings.value):
                group_tags = [str(t).strip() for t in m.metadata_fields.selections if str(t).strip()]
            break

    def _cp_meta_strings(vals: Sequence[str]) -> List[str]:
        i32_min, i32_max = -(2**31), 2**31 - 1
        col_t = "int"
        for s in vals:
            if len(s) > 1 and s[0] == "0" and s.isdigit():
                lt = "str"
            else:
                try:
                    iv = int(s)
                    lt = "int" if i32_min <= iv <= i32_max else "str"
                except ValueError:
                    try:
                        float(s)
                        lt = "float"
                    except ValueError:
                        lt = "str"
            if col_t == "int" or (col_t == "float" and lt != "int"):
                col_t = lt
            if col_t == "str":
                break
        if col_t == "int":
            return [str(int(s)) for s in vals]
        if col_t == "float":
            return [str(float(s)) for s in vals]
        return list(vals)

    meta_cols = [c for c in rows[0].keys() if c.startswith("Metadata_")]
    missing_group_cols = [f"Metadata_{t}" for t in group_tags if f"Metadata_{t}" not in rows[0]]
    if missing_group_cols:
        raise ValueError(
            f"Illumination pipeline groups by {group_tags}, but LoadData CSV is missing {missing_group_cols}"
        )
    rendered_meta: Dict[str, List[str]] = {
        mc: _cp_meta_strings([str(r.get(mc, "")) for r in rows]) for mc in meta_cols
    }
    group_buckets: Dict[Tuple[str, ...], List[int]] = {}
    for r_idx in range(len(rows)):
        g_key = tuple(rendered_meta[f"Metadata_{t}"][r_idx] for t in group_tags)
        group_buckets.setdefault(g_key, []).append(r_idx)
    illum_groups: List[Tuple[Tuple[str, ...], List[int]]] = [
        (g_key, group_buckets[g_key]) for g_key in sorted(group_buckets.keys())
    ]

    auto_channels = not channels or (len(channels) == 1 and channels[0].lower() == "auto")
    if auto_channels:
        # Derive channels from enabled Resize(Orig*) pipelines first so unused CSV columns are ignored
        pipe_chs: List[str] = []
        for m in modules:
            if not m.enabled:
                continue
            if m.module_name == "Resize" and str(m.x_name.value).startswith("Orig"):
                ch_nm = str(m.x_name.value)[len("Orig") :]
                if (
                    ch_nm not in pipe_chs
                    and f"FileName_Orig{ch_nm}" in rows[0]
                    and f"PathName_Orig{ch_nm}" in rows[0]
                ):
                    pipe_chs.append(ch_nm)
        channels = pipe_chs or [
            col[len("FileName_Orig") :]
            for col in rows[0].keys()
            if col.startswith("FileName_Orig") and f"PathName_Orig{col[len('FileName_Orig'):]}" in rows[0]
        ]
    if not channels:
        raise ValueError(f"Could not infer Orig<Channel> columns from {load_data_csv}")

    # Resolve per-channel Resize(down) -> CorrectIlluminationCalculate -> Resize(up) [-> SaveImages] chain
    chains: Dict[str, Tuple[object, object, object, Optional[object]]] = {}
    for ch in channels:
        orig_name = f"Orig{ch}"
        mod_down = mod_calc = mod_up = mod_save = None
        for m in modules:
            if not m.enabled:
                continue
            if m.module_name == "Resize" and m.x_name.value == orig_name:
                mod_down = m
            elif m.module_name == "CorrectIlluminationCalculate" and mod_down is not None and m.image_name.value == mod_down.y_name.value:
                mod_calc = m
            elif m.module_name == "Resize" and mod_calc is not None and m.x_name.value == mod_calc.illumination_image_name.value:
                mod_up = m
            elif m.module_name == "SaveImages" and mod_up is not None and m.image_name.value == mod_up.y_name.value:
                if mod_save is not None:
                    raise ValueError(
                        f"Multiple SaveImages modules for illumination channel {ch!r} ({mod_up.y_name.value!r}) "
                        f"in {cppipe_path.name}; accelerated illumination supports exactly one SaveImages per channel (use `--stock`)."
                    )
                mod_save = m
        if mod_down is None or mod_calc is None or mod_up is None:
            raise ValueError(f"Could not resolve Resize->Calc->Resize chain for channel {ch} in {cppipe_path}")
        chains[ch] = (mod_down, mod_calc, mod_up, mod_save)

    # Verify every enabled SaveImages in the pipeline is bound to a valid Resize(Orig*)->Calc->Resize chain
    valid_up_names = {str(mu.y_name.value) for (_, _, mu, _) in chains.values()}
    for m in modules:
        if m.enabled and m.module_name == "Resize" and str(m.x_name.value).startswith("Orig"):
            down_nm = str(m.y_name.value)
            calc_nm = None
            for m2 in modules:
                if m2.enabled and m2.module_name == "CorrectIlluminationCalculate" and str(m2.image_name.value) == down_nm:
                    calc_nm = str(m2.illumination_image_name.value)
                elif m2.enabled and m2.module_name == "Resize" and calc_nm is not None and str(m2.x_name.value) == calc_nm:
                    valid_up_names.add(str(m2.y_name.value))
    for m in modules:
        if m.enabled and m.module_name == "SaveImages" and str(m.image_name.value) not in valid_up_names:
            raise ValueError(
                f"SaveImages of {getattr(getattr(m, 'image_name', None), 'value', '?')!r} in {cppipe_path.name} "
                "is not bound to an accelerated Resize->CorrectIlluminationCalculate->Resize chain; use `--stock`."
            )

    def _group_meta_for_last_row(row_idx: int) -> Dict[str, str]:
        gm: Dict[str, str] = {}
        for mc in meta_cols:
            gm[mc[len("Metadata_") :]] = rendered_meta[mc][row_idx]
        if not gm.get("Plate"):
            gm["Plate"] = "Plate"
        return gm

    def _render_illum_relpath(ch: str, g_key: Tuple[str, ...], last_row_idx: int, mod_save: Optional[object]) -> Path:
        gm = _group_meta_for_last_row(last_row_idx)
        if mod_save is None:
            pid = gm.get("Plate", "Plate") or "Plate"
            suffix = "_".join(g_key) if len(g_key) > 1 else pid
            return Path(f"{suffix}_Illum{ch}.npy")
        ext = str(getattr(getattr(mod_save, "file_format", None), "value", "npy")).lower()
        tmpl = str(getattr(getattr(mod_save, "single_file_name", None), "value", "")).strip()
        rendered = tmpl
        for tag, val in gm.items():
            rendered = rendered.replace(f"\\g<{tag}>", val)
        if not rendered or "\\g<" in rendered:
            raise ValueError(
                f"Unresolved metadata tag in illumination SaveImages filename {tmpl!r} for channel {ch}, "
                f"group {g_key} (available tags: {sorted(gm.keys())})."
            )
        out_fname = rendered if rendered.endswith(f".{ext}") else f"{rendered}.{ext}"
        sub_dir = ""
        if hasattr(mod_save, "pathname"):
            pn = mod_save.pathname
            if getattr(pn, "dir_choice", "") == "Default Output Folder sub-folder":
                # Keep the backslash of a leading `\g<Tag>` (mirrors runner._clean_save_subdir)
                raw_sub = str(getattr(pn, "custom_path", "")).strip("/").rstrip("\\")
                while raw_sub.startswith("\\") and not raw_sub.startswith("\\g<"):
                    raw_sub = raw_sub[1:].lstrip("/")
                for tag, val in gm.items():
                    raw_sub = raw_sub.replace(f"\\g<{tag}>", val)
                if "\\g<" in raw_sub:
                    raise ValueError(
                        f"Unresolved metadata tag in illumination SaveImages sub-folder {raw_sub!r} "
                        f"for channel {ch}, group {g_key} (available tags: {sorted(gm.keys())})."
                    )
                sub_dir = raw_sub
        return (Path(sub_dir) / out_fname) if sub_dir else Path(out_fname)

    # Probe image dimensions from first FOV
    first_ch = channels[0]
    sample_path = os.path.join(rows[0][f"PathName_Orig{first_ch}"], rows[0][f"FileName_Orig{first_ch}"])
    with PILImage.open(sample_path) as im0:
        orig_w, orig_h = im0.size

    n_total = len(rows)
    est_bytes = 0
    for ch in channels:
        mod_down = chains[ch][0]
        sh_est = int(np.round(float(orig_h) * float(mod_down.resizing_factor_y.value)))
        sw_est = int(np.round(float(orig_w) * float(mod_down.resizing_factor_x.value)))
        est_bytes += n_total * sh_est * sw_est * 4

    use_shm_mm = False
    if Path("/dev/shm").is_dir():
        try:
            shm_free = shutil.disk_usage("/dev/shm").free
            use_shm_mm = shm_free >= max(512 * 1024 * 1024, int(est_bytes * 2.2))
        except OSError:
            use_shm_mm = False

    tmp_base = Path("/tmp") if Path("/tmp").is_dir() and os.access("/tmp", os.W_OK) else out_dir
    mmap_dir = (
        Path(f"/dev/shm/cp_illum_mm_{os.getpid()}_{int(time.time() * 1e6)}")
        if use_shm_mm
        else (tmp_base / f".cp_illum_mm_{os.getpid()}_{int(time.time() * 1e6)}")
    )
    mmap_dir.mkdir(parents=True, exist_ok=True)
    print(
        f"[cp_accel] Illumination map-reduce: {n_total} FOVs × {len(channels)} ch "
        f"({n_workers} workers, {'/dev/shm' if use_shm_mm else 'disk'} mmap)",
        flush=True,
    )

    try:
        ch_specs: List[Tuple[str, Tuple[int, int], str]] = []
        for ch in channels:
            mod_down = chains[ch][0]
            fy = float(mod_down.resizing_factor_y.value)
            fx = float(mod_down.resizing_factor_x.value)
            sh = int(np.round(float(orig_h) * fy))
            sw = int(np.round(float(orig_w) * fx))
            mm_path = str(mmap_dir / f"tiles_{ch}.f32")
            mm = np.memmap(mm_path, dtype=np.float32, mode="w+", shape=(n_total, sh, sw))
            mm.flush()
            del mm
            ch_specs.append((ch, (sh, sw), mm_path))

        workers = min(max(1, int(n_workers)), n_total, os.cpu_count() or 48)
        indexed = list(enumerate(rows))
        splits = [indexed[i::workers] for i in range(workers)]
        splits = [s for s in splits if s]
        tasks = [(s, ch_specs, n_total) for s in splits]

        total_count = 0
        if len(tasks) == 1:
            total_count = _illum_resize_worker(tasks[0])
        else:
            ctx = mp.get_context(_mp_start_method())
            with ctx.Pool(processes=len(tasks)) as pool:
                for cnt in pool.map(_illum_resize_worker, tasks):
                    total_count += cnt
        if total_count != n_total:
            raise RuntimeError(f"Expected {n_total} illumination FOVs processed, got {total_count}")

        # Exact per-group sequential float32 accumulation (matches CorrectIlluminationImageProvider.add_image bit-exact)
        written_rel_paths: Dict[str, Tuple[Tuple[str, ...], str]] = {}
        for ch, (sh, sw), mm_path in ch_specs:
            _, mod_calc, mod_up, mod_save = chains[ch]
            tiles = np.memmap(mm_path, dtype=np.float32, mode="r", shape=(n_total, sh, sw))
            try:
                for g_key, row_idxs in illum_groups:
                    mask_count = np.int32(len(row_idxs))
                    img_sum = np.zeros((sh, sw), dtype=np.float32)
                    for idx in row_idxs:
                        img_sum = img_sum + tiles[idx]
                    avg_pixels = (img_sum / mask_count).astype(np.float32)
                    mask = np.ones((sh, sw), dtype=bool)
                    avg_img = CPImage(avg_pixels, mask=mask)
                    dilated_img = mod_calc.apply_dilation(avg_img)
                    smoothed_img = mod_calc.apply_smoothing(dilated_img)
                    scaled_img = mod_calc.apply_scaling(smoothed_img)

                    up_factor_y = float(mod_up.resizing_factor_y.value)
                    up_factor_x = float(mod_up.resizing_factor_x.value)
                    up_shape = (
                        int(np.round(float(scaled_img.pixel_data.shape[0]) * up_factor_y)),
                        int(np.round(float(scaled_img.pixel_data.shape[1]) * up_factor_x)),
                    )
                    upsampled = skimage.transform.resize(scaled_img.pixel_data, up_shape, order=1, mode="symmetric")
                    rel_path = _render_illum_relpath(ch, g_key, row_idxs[-1], mod_save)
                    rel_key = rel_path.as_posix()
                    if rel_key in written_rel_paths:
                        prev_g, prev_ch = written_rel_paths[rel_key]
                        raise ValueError(
                            f"Illumination output filename collision on {rel_key!r} between "
                            f"(group={prev_g}, channel={prev_ch}) and (group={g_key}, channel={ch})."
                        )
                    written_rel_paths[rel_key] = (g_key, ch)
                    out_path = out_dir / rel_path
                    out_path.parent.mkdir(parents=True, exist_ok=True)
                    fmt = (
                        str(mod_save.file_format.value).lower()
                        if (mod_save is not None and hasattr(mod_save, "file_format"))
                        else "npy"
                    )
                    if fmt == "npy":
                        np.save(str(out_path), upsampled)
                    else:
                        pixels = upsampled
                        bit_depth = mod_save.get_bit_depth() if (mod_save is not None and hasattr(mod_save, "get_bit_depth")) else ""
                        if bit_depth == "8-bit integer":
                            pixels = skimage.util.img_as_ubyte(pixels)
                        elif bit_depth == "16-bit integer":
                            pixels = skimage.util.img_as_uint(pixels)
                        elif bit_depth == "32-bit floating point":
                            pixels = skimage.util.img_as_float32(pixels)
                        save_kwargs = {}
                        if fmt == "tiff" and mod_save is not None and getattr(getattr(mod_save, "tiff_compress", None), "value", False):
                            save_kwargs["compress"] = 6
                        if fmt == "h5":
                            from cellprofiler.modules.saveimages import save_h5
                            save_h5(str(out_path), pixels, volumetric=False)
                        else:
                            skimage.io.imsave(str(out_path), pixels, **save_kwargs)
            finally:
                _close_memmap(tiles)
                del tiles
    finally:
        shutil.rmtree(mmap_dir, ignore_errors=True)


# ---------------------------------------------------------------------------
# Subcommand 2: Persistent Dynamic Work-Stealing Analysis Pool
# ---------------------------------------------------------------------------
_WORKER_PIPE_PATH: str = ""
_WORKER_HEADER: List[str] = []
_WORKER_ROWS: List[List[str]] = []
_WORKER_STAGE_DIR: str = ""
_WORKER_ACCEL: bool = True
_WORKER_GPU_SOCKET: str = ""


def _append_cp_csv_rewriting_imgnum(
    src_csv: Path,
    dst_csv: Path,
    new_image_number: int,
    write_header: bool,
) -> bool:
    """Append a single-FOV ExportToSpreadsheet CSV into the worker's shard CSV with monotonic ImageNumber."""
    if not src_csv.is_file() or src_csv.stat().st_size == 0:
        return write_header
    mode = "w" if write_header else "a"
    with open(src_csv, "r", encoding="utf-8", newline="") as fin:
        header_line = fin.readline()
        if not header_line:
            return write_header
        cols = header_line.rstrip("\r\n").split(",")
        img_col_idx = cols.index("ImageNumber") if "ImageNumber" in cols else -1
        with open(dst_csv, mode, encoding="utf-8", newline="") as fout:
            if write_header:
                fout.write(header_line)
            if img_col_idx == 0:
                prefix = f"{new_image_number},"
                for line in fin:
                    if not line.strip():
                        continue
                    comma = line.find(",")
                    if comma < 0:
                        continue
                    fout.write(prefix)
                    fout.write(line[comma + 1 :])
            elif img_col_idx > 0:
                reader = csv.reader(fin)
                writer = csv.writer(fout, lineterminator="\n")
                for row in reader:
                    if not row:
                        continue
                    row[img_col_idx] = str(new_image_number)
                    writer.writerow(row)
            else:
                for line in fin:
                    if line.strip():
                        fout.write(line)
    return False


def _preserve_leading_zero_loaddata_strings() -> None:
    """Prevent CellProfiler 4.2.8 LoadData from coercing zero-padded strings like '000123' to int 123."""
    import cellprofiler_core.modules.loaddata as _ld_mod
    import cellprofiler_core.utilities.core.modules.load_data as _ld_util
    from cellprofiler_core.constants.measurement import COLTYPE_VARCHAR

    orig_fn = _ld_util.get_loaddata_type
    if getattr(orig_fn, "_cp4_fast_zero_pad_safe", False):
        return

    def _safe_get_loaddata_type(x: object) -> str:
        if isinstance(x, str) and len(x) > 1 and x[0] == "0" and x.isdigit():
            return COLTYPE_VARCHAR
        return orig_fn(x)

    _safe_get_loaddata_type._cp4_fast_zero_pad_safe = True  # type: ignore[attr-defined]
    _ld_util.get_loaddata_type = _safe_get_loaddata_type
    _ld_mod.get_loaddata_type = _safe_get_loaddata_type


def _analysis_worker_loop(
    worker_id: int,
    task_q: "mp.Queue[Optional[int]]",
    result_q: "mp.Queue[Tuple[int, int, float, Optional[str], List[str]]]",
    done_counter: object = None,
    worker_cfg: Optional[Tuple[str, List[str], List[List[str]], str, bool, str]] = None,
) -> None:
    """Persistent worker loop: pulls 1 FOV index at a time, runs CP pipeline, streams into shard_{worker_id:03d}."""
    global _WORKER_PIPE_PATH, _WORKER_HEADER, _WORKER_ROWS, _WORKER_STAGE_DIR, _WORKER_ACCEL, _WORKER_GPU_SOCKET
    if worker_cfg is not None:
        (
            _WORKER_PIPE_PATH,
            _WORKER_HEADER,
            _WORKER_ROWS,
            _WORKER_STAGE_DIR,
            _WORKER_ACCEL,
            _WORKER_GPU_SOCKET,
        ) = worker_cfg
    _set_single_thread_env()
    import cellprofiler_core.preferences as cpprefs
    cpprefs.set_headless()
    _preserve_leading_zero_loaddata_strings()
    import cellprofiler_core.pipeline as cppipe
    import cellprofiler_core.utilities.java as cpjava
    from cellprofiler_fast.kernels.cp_patch import (
        apply_cp_accel_patches,
        clear_fallback_warnings,
        get_fallback_warnings,
        set_direct_shard_sink,
        set_gpu_backend,
    )
    clear_fallback_warnings()

    if _WORKER_ACCEL:
        apply_cp_accel_patches(enable_fast_tiff=True)
    else:
        cpjava.start_java()

    gpu_client = None
    if _WORKER_GPU_SOCKET:
        from cellprofiler_fast.kernels.gpu_rpc_client import CudaRpcClient
        gpu_client = CudaRpcClient(_WORKER_GPU_SOCKET)
        set_gpu_backend(gpu_client)

    stage_dir = Path(_WORKER_STAGE_DIR)
    shard_dir = stage_dir / f"shard_{worker_id:03d}"
    tmp_dir = stage_dir / f"_tmp_w{worker_id:03d}"
    shard_dir.mkdir(parents=True, exist_ok=True)
    tmp_dir.mkdir(parents=True, exist_ok=True)
    tmp_csv = tmp_dir / "load_one.csv"
    tmp_out = tmp_dir / "out"
    tmp_out.mkdir(parents=True, exist_ok=True)

    cpprefs.set_default_output_directory(str(tmp_out))
    # Patch SaveImages sequential numbering so per-FOV execution writes exact global 1..N sequence numbers
    import cellprofiler.modules.saveimages as _si_mod

    _seq_ctx = [0, len(_WORKER_ROWS)]
    _orig_si_get_filename = _si_mod.SaveImages.get_filename

    def _global_seq_get_filename(self, workspace, make_dirs=True, check_overwrite=True):
        if self.file_name_method == _si_mod.FN_SEQUENTIAL and _seq_ctx[0] > 0:
            g_num, g_tot = _seq_ctx[0], _seq_ctx[1]
            orig_method = self.file_name_method.value
            orig_sfn = self.single_file_name.value
            ndigits = max(int(np.ceil(np.log10(g_tot + 1))), int(self.number_of_digits.value))
            padded = str(g_num).zfill(ndigits)
            self.file_name_method.value = _si_mod.FN_SINGLE_NAME
            self.single_file_name.value = f"{orig_sfn}{padded}"
            try:
                return _orig_si_get_filename(self, workspace, make_dirs=make_dirs, check_overwrite=check_overwrite)
            finally:
                self.file_name_method.value = orig_method
                self.single_file_name.value = orig_sfn
        return _orig_si_get_filename(self, workspace, make_dirs=make_dirs, check_overwrite=check_overwrite)

    _si_mod.SaveImages.get_filename = _global_seq_get_filename

    pipeline = cppipe.Pipeline()
    pipeline.load(_WORKER_PIPE_PATH)
    load_mod = pipeline.modules()[0]
    load_mod.csv_directory.dir_choice = "Elsewhere..."
    load_mod.csv_directory.custom_path = str(tmp_dir)
    load_mod.csv_file_name.value = tmp_csv.name

    need_header: Dict[str, bool] = {}
    local_img_num = 0
    plate_col = _WORKER_HEADER.index("Metadata_Plate") if "Metadata_Plate" in _WORKER_HEADER else -1
    well_col = _WORKER_HEADER.index("Metadata_Well") if "Metadata_Well" in _WORKER_HEADER else -1
    site_col = _WORKER_HEADER.index("Metadata_Site") if "Metadata_Site" in _WORKER_HEADER else -1
    im_col_cache: Optional[Tuple[int, int, int]] = None
    t_start = time.perf_counter()

    try:
        while True:
            row_idx = task_q.get()
            if row_idx is None:
                break
            local_img_num += 1
            global_img_num = int(row_idx) + 1
            _seq_ctx[0] = global_img_num
            cur_row = _WORKER_ROWS[row_idx]
            # Fail fast before invoking CellProfiler if any local input file was deleted on disk
            for col_i, col_name in enumerate(_WORKER_HEADER):
                if col_name.startswith("FileName_"):
                    pcol_name = "PathName_" + col_name[len("FileName_") :]
                    if pcol_name in _WORKER_HEADER:
                        p_val = str(cur_row[_WORKER_HEADER.index(pcol_name)]).strip()
                        f_val = str(cur_row[col_i]).strip()
                        if p_val and f_val and not p_val.lower().startswith(("http://", "https://", "ftp://", "s3://", "omero:")):
                            full_p = os.path.join(p_val, f_val)
                            if not os.path.isfile(full_p):
                                raise FileNotFoundError(f"Input image file missing before analysis: {full_p}")
            with open(tmp_csv, "w", encoding="utf-8", newline="") as fh:
                w = csv.writer(fh)
                w.writerow(_WORKER_HEADER)
                w.writerow(cur_row)

            for old_fp in tmp_out.glob("*.csv"):
                old_fp.unlink()

            if _WORKER_ACCEL:
                set_direct_shard_sink((shard_dir, global_img_num, need_header))
            try:
                pipeline.run(image_set_start=1, image_set_end=1)
            finally:
                if _WORKER_ACCEL:
                    set_direct_shard_sink(None)

            # Fail-closed guard: CellProfiler's run_with_yield catches module exceptions
            # and cancels the image set without raising; verify Image.csv (or *Image.csv) emitted 1 row!
            img_candidates = [tmp_out / "Image.csv"] + sorted(
                p for p in tmp_out.glob("*Image.csv") if p.name != "Image.csv"
            )
            img_csv = next((p for p in img_candidates if p.is_file() and p.stat().st_size > 0), tmp_out / "Image.csv")
            if not img_csv.is_file() or img_csv.stat().st_size == 0:
                fov_label = (
                    f"{cur_row[well_col]} site {cur_row[site_col]}"
                    if well_col >= 0 and site_col >= 0
                    else f"row_idx={row_idx}"
                )
                raise RuntimeError(
                    f"CellProfiler silently dropped FOV {fov_label}: Image.csv was not written"
                )
            with open(img_csv, "r", encoding="utf-8", newline="") as imf:
                rdr = csv.reader(imf)
                im_hdr = next(rdr, None)
                im_data_rows = [r for r in rdr if r]
            if not im_hdr or len(im_data_rows) != 1:
                raise RuntimeError(
                    f"CellProfiler Image.csv expected 1 row for row_idx={row_idx}, got {len(im_data_rows)}"
                )
            if im_col_cache is None:
                im_col_cache = (
                    im_hdr.index("Metadata_Well") if "Metadata_Well" in im_hdr else -1,
                    im_hdr.index("Metadata_Site") if "Metadata_Site" in im_hdr else -1,
                    im_hdr.index("Metadata_Plate") if "Metadata_Plate" in im_hdr else -1,
                )
            im_well_i, im_site_i, im_plate_i = im_col_cache
            im_row0 = im_data_rows[0]
            if well_col >= 0 and 0 <= im_well_i < len(im_row0):
                if str(im_row0[im_well_i]) != str(cur_row[well_col]):
                    raise RuntimeError(
                        f"Image.csv well mismatch: expected {cur_row[well_col]}, got {im_row0[im_well_i]}"
                    )
            if site_col >= 0 and 0 <= im_site_i < len(im_row0):
                if int(float(im_row0[im_site_i])) != int(float(cur_row[site_col])):
                    raise RuntimeError(
                        f"Image.csv site mismatch: expected {cur_row[site_col]}, got {im_row0[im_site_i]}"
                    )
            if plate_col >= 0 and 0 <= im_plate_i < len(im_row0):
                if str(im_row0[im_plate_i]) != str(cur_row[plate_col]):
                    raise RuntimeError(
                        f"Image.csv plate mismatch: expected {cur_row[plate_col]}, got {im_row0[im_plate_i]}"
                    )

            for fp in sorted(tmp_out.glob("*.csv")):
                fn = fp.name
                if fn.endswith("Experiment.csv"):
                    continue
                need_header[fn] = _append_cp_csv_rewriting_imgnum(
                    fp,
                    shard_dir / fn,
                    global_img_num,
                    need_header.get(fn, True),
                )
            # Preserve any non-table exports written by SaveImages / SaveCroppedObjects / etc.,
            # failing closed on intra-run filename collisions rather than silently overwriting earlier FOVs.
            for fp in sorted(p for p in tmp_out.rglob("*") if p.is_file()):
                if fp.parent == tmp_out and fp.suffix.lower() == ".csv":
                    continue
                rel = fp.relative_to(tmp_out)
                dst_fp = shard_dir / rel
                if dst_fp.exists():
                    raise RuntimeError(
                        f"Export filename collision on {rel.as_posix()!r}: multiple FOVs wrote the same "
                        "SaveImages output path. Use unique metadata tags (e.g. \\g<Well>_s\\g<Site>), "
                        "'From image filename', or 'Sequential numbers'."
                    )
                dst_fp.parent.mkdir(parents=True, exist_ok=True)
                shutil.move(str(fp), str(dst_fp))
            if done_counter is not None:
                with done_counter.get_lock():  # type: ignore[attr-defined]
                    done_counter.value += 1  # type: ignore[attr-defined]
        result_q.put((worker_id, local_img_num, time.perf_counter() - t_start, None, get_fallback_warnings()))
    except Exception as exc:
        import traceback
        result_q.put((worker_id, local_img_num, time.perf_counter() - t_start, traceback.format_exc(), get_fallback_warnings()))
    finally:
        if gpu_client is not None:
            gpu_client.close()
        shutil.rmtree(tmp_dir, ignore_errors=True)
        if not _WORKER_ACCEL:
            try:
                cpjava.stop_java()
            except Exception:
                pass


@contextlib.contextmanager
def _managed_in_container_cuda_server(n_streams: int = 0, stats_out: str = "") -> Iterator[str]:
    """Spawn `gpu_rpc_server.py` inside the container (`--gpus all`) using a native `/tmp` Unix socket.

    Placing the `AF_UNIX` socket in container `/tmp` (rather than bind-mounted `stage_dir`) avoids
    Windows Docker Desktop 9P/DrvFs socket-bind restrictions on `/mnt/host/<drive>/...` mounts.
    """
    uid = f"{os.getpid()}_{uuid.uuid4().hex[:8]}"
    sock_path = Path(f"/tmp/cp_cuda_incontainer_{uid}.sock")
    log_path = Path(f"/tmp/cp_cuda_incontainer_{uid}.log")
    sock_path.unlink(missing_ok=True)
    server_script = Path(__file__).resolve().parent / "gpu_rpc_server.py"
    cmd = [
        sys.executable,
        str(server_script),
        "--socket",
        str(sock_path),
        "--streams",
        str(int(n_streams)),
    ]
    if stats_out:
        cmd.extend(["--stats-out", str(stats_out)])

    env = dict(os.environ)
    env.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
    log_fh = open(log_path, "w+", encoding="utf-8")
    proc = subprocess.Popen(cmd, env=env, stdout=log_fh, stderr=subprocess.STDOUT, text=True)
    try:
        deadline = time.time() + 25.0
        while time.time() < deadline:
            if sock_path.exists():
                break
            if proc.poll() is not None:
                log_fh.flush()
                log_fh.seek(0)
                out = log_fh.read()
                raise RuntimeError(
                    f"In-container CUDA RPC server exited early (code {proc.returncode}):\n{out}"
                )
            time.sleep(0.05)
        if not sock_path.exists():
            proc.terminate()
            try:
                proc.wait(timeout=3.0)
            except subprocess.TimeoutExpired:
                proc.kill()
            log_fh.flush()
            log_fh.seek(0)
            out = log_fh.read()
            raise RuntimeError(
                f"Timed out waiting for in-container CUDA RPC socket {sock_path}:\n{out}"
            )
        print(
            f"[cp_accel] In-container CUDA RPC server ready at {sock_path} "
            f"(CUDA_VISIBLE_DEVICES={env.get('CUDA_VISIBLE_DEVICES', '0')})",
            flush=True,
        )
        yield str(sock_path)
    finally:
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=8.0)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=2.0)
        log_fh.close()
        sock_path.unlink(missing_ok=True)
        log_path.unlink(missing_ok=True)


def run_analysis_pool(
    cppipe_path: Path,
    load_data_csv: Path,
    stage_dir: Path,
    n_workers: int,
    accelerated: bool = True,
    gpu_socket: str = "",
    *,
    in_container_gpu: bool = False,
    gpu_streams: int = 0,
    gpu_stats_out: str = "",
) -> Dict[str, object]:
    """Run persistent N-worker dynamic work-stealing CellProfiler analysis inside one container."""
    if accelerated and in_container_gpu and not gpu_socket:
        with _managed_in_container_cuda_server(n_streams=gpu_streams, stats_out=gpu_stats_out) as active_sock:
            return run_analysis_pool(
                cppipe_path=cppipe_path,
                load_data_csv=load_data_csv,
                stage_dir=stage_dir,
                n_workers=n_workers,
                accelerated=accelerated,
                gpu_socket=active_sock,
                in_container_gpu=False,
            )

    global _WORKER_PIPE_PATH, _WORKER_HEADER, _WORKER_ROWS, _WORKER_STAGE_DIR, _WORKER_ACCEL, _WORKER_GPU_SOCKET

    _set_single_thread_env()
    start_method = _mp_start_method()
    if start_method == "fork":
        # Pre-import CellProfiler modules once before fork so all workers share read-only pages via COW!
        import cellprofiler_core.preferences as cpprefs
        cpprefs.set_headless()
        import cellprofiler_core.pipeline  # noqa: F401
        import cellprofiler_core.modules  # noqa: F401
        import cellprofiler.modules  # noqa: F401
        if accelerated:
            from cellprofiler_fast.kernels.cp_patch import apply_cp_accel_patches
            apply_cp_accel_patches(enable_fast_tiff=True)

    with open(load_data_csv, "r", encoding="utf-8", newline="") as fh:
        reader = csv.reader(fh)
        header = next(reader)
        rows = [r for r in reader if r]

    stage_dir.mkdir(parents=True, exist_ok=True)
    n_fovs = len(rows)
    if n_fovs == 0:
        return {"n_fovs": 0, "n_workers": 0, "shards": []}

    eff_workers = min(max(1, int(n_workers)), n_fovs, os.cpu_count() or 48)
    _WORKER_PIPE_PATH = str(cppipe_path.resolve())
    _WORKER_HEADER = header
    _WORKER_ROWS = rows
    _WORKER_STAGE_DIR = str(stage_dir.resolve())
    _WORKER_ACCEL = bool(accelerated)
    _WORKER_GPU_SOCKET = str(gpu_socket)
    worker_cfg = (
        None
        if start_method == "fork"
        else (_WORKER_PIPE_PATH, _WORKER_HEADER, _WORKER_ROWS, _WORKER_STAGE_DIR, _WORKER_ACCEL, _WORKER_GPU_SOCKET)
    )

    t0 = time.perf_counter()
    ctx = mp.get_context(start_method)
    task_q: "mp.Queue[Optional[int]]" = ctx.Queue()
    result_q: "mp.Queue[Tuple[int, int, float, Optional[str], List[str]]]" = ctx.Queue()
    done_counter = ctx.Value("i", 0)

    for idx in range(n_fovs):
        task_q.put(idx)
    for _ in range(eff_workers):
        task_q.put(None)

    print(
        f"[cp_accel] Starting CellProfiler 4.2 analysis: {n_fovs} FOVs across {eff_workers} workers ({start_method})",
        flush=True,
    )
    procs = [
        ctx.Process(target=_analysis_worker_loop, args=(wid, task_q, result_q, done_counter, worker_cfg))
        for wid in range(eff_workers)
    ]
    for p in procs:
        p.start()

    stop_prog = threading.Event()

    def _report_progress() -> None:
        while not stop_prog.wait(15.0):
            done_now = int(done_counter.value)
            el = time.perf_counter() - t0
            pct = 100.0 * done_now / max(1, n_fovs)
            eta_str = ""
            if done_now > 0 and done_now < n_fovs:
                eta_s = el * (n_fovs - done_now) / done_now
                eta_str = f" · ETA ~{eta_s / 60.0:.1f}m" if eta_s >= 90 else f" · ETA ~{eta_s:.0f}s"
            print(
                f"[cp_accel] {done_now}/{n_fovs} FOVs ({pct:.1f}%) · {eff_workers}w · {el:.0f}s elapsed{eta_str}",
                flush=True,
            )

    prog_thread = threading.Thread(target=_report_progress, daemon=True)
    prog_thread.start()

    worker_stats: List[Dict[str, object]] = []
    errors: List[str] = []
    all_fallbacks: Set[str] = set()
    reported_wids: Set[int] = set()
    try:
        import queue as _pyqueue

        while len(reported_wids) < eff_workers:
            try:
                wid, n_done, elapsed, err, w_fb = result_q.get(timeout=0.5)
                reported_wids.add(int(wid))
                worker_stats.append({"worker_id": wid, "fovs": n_done, "seconds": round(elapsed, 3)})
                all_fallbacks.update(w_fb)
                if err is not None:
                    errors.append(f"Worker {wid}:\n{err}")
                    # Abort remaining workers promptly on first failure instead of waiting for queues/locks
                    for p in procs:
                        if p.is_alive():
                            p.terminate()
                    break
            except _pyqueue.Empty:
                # Drain any results that arrived right at the timeout boundary before checking dead workers
                drained_any = False
                while len(reported_wids) < eff_workers:
                    try:
                        wid, n_done, elapsed, err, w_fb = result_q.get_nowait()
                        drained_any = True
                        reported_wids.add(int(wid))
                        worker_stats.append({"worker_id": wid, "fovs": n_done, "seconds": round(elapsed, 3)})
                        all_fallbacks.update(w_fb)
                        if err is not None:
                            errors.append(f"Worker {wid}:\n{err}")
                            for p in procs:
                                if p.is_alive():
                                    p.terminate()
                            break
                    except _pyqueue.Empty:
                        break
                if errors or len(reported_wids) >= eff_workers or drained_any:
                    if errors:
                        break
                    continue
                # Detect workers that exited/crashed without reporting to result_q
                dead_unreported = [
                    (idx, p)
                    for idx, p in enumerate(procs)
                    if idx not in reported_wids and not p.is_alive()
                ]
                if dead_unreported:
                    # Give clean-exit workers a brief grace drain for mp.Queue feeder thread flush
                    if all(p.exitcode == 0 for _, p in dead_unreported):
                        time.sleep(0.05)
                        got_late = False
                        while len(reported_wids) < eff_workers:
                            try:
                                wid, n_done, elapsed, err, w_fb = result_q.get_nowait()
                                got_late = True
                                reported_wids.add(int(wid))
                                worker_stats.append({"worker_id": wid, "fovs": n_done, "seconds": round(elapsed, 3)})
                                all_fallbacks.update(w_fb)
                                if err is not None:
                                    errors.append(f"Worker {wid}:\n{err}")
                                    for p in procs:
                                        if p.is_alive():
                                            p.terminate()
                                    break
                            except _pyqueue.Empty:
                                break
                        if errors:
                            break
                        if got_late:
                            continue
                        dead_unreported = [
                            (idx, p)
                            for idx, p in enumerate(procs)
                            if idx not in reported_wids and not p.is_alive()
                        ]
                        if not dead_unreported:
                            continue
                    for idx, p in dead_unreported:
                        errors.append(
                            f"Worker {idx} (pid={p.pid}) exited unexpectedly with code {p.exitcode}"
                        )
                    for p in procs:
                        if p.is_alive():
                            p.terminate()
                    break

        for p in procs:
            p.join(timeout=5.0)
            if p.is_alive():
                p.kill()
                p.join(timeout=2.0)
            if p.exitcode != 0 and not errors:
                errors.append(f"Worker pid={p.pid} exited with code {p.exitcode}")
    finally:
        stop_prog.set()
        prog_thread.join(timeout=2.0)

    if errors:
        raise RuntimeError("Persistent CP analysis pool failed:\n" + "\n---\n".join(errors[:3]))

    total_done = sum(int(s["fovs"]) for s in worker_stats)
    if total_done != n_fovs:
        raise RuntimeError(f"Expected {n_fovs} FOVs completed, got {total_done}")

    wall_sec = round(time.perf_counter() - t0, 3)
    print(
        f"[cp_accel] Completed {total_done}/{n_fovs} FOVs (100.0%) across {eff_workers} workers in {wall_sec:.1f}s",
        flush=True,
    )

    active_shards = sorted(
        f"shard_{int(s['worker_id']):03d}" for s in worker_stats if int(s["fovs"]) > 0
    )
    summary = {
        "n_fovs": n_fovs,
        "n_workers": eff_workers,
        "accelerated": bool(accelerated),
        "gpu_socket": gpu_socket or None,
        "wall_seconds": round(time.perf_counter() - t0, 3),
        "worker_min_sec": round(min(float(s["seconds"]) for s in worker_stats), 3),
        "worker_max_sec": round(max(float(s["seconds"]) for s in worker_stats), 3),
        "shards": active_shards,
        "fallback_warnings": sorted(all_fallbacks),
    }
    (stage_dir / "pool_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Persistent multi-worker CellProfiler 4.2.8 engine.")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_ill = sub.add_parser("illumination")
    p_ill.add_argument("--cppipe", type=Path, required=True)
    p_ill.add_argument("--load-data-csv", type=Path, required=True)
    p_ill.add_argument("--out-dir", type=Path, required=True)
    p_ill.add_argument("--channels", type=str, default="auto")
    p_ill.add_argument("--workers", type=int, default=48)

    p_an = sub.add_parser("analysis")
    p_an.add_argument("--cppipe", type=Path, required=True)
    p_an.add_argument("--load-data-csv", type=Path, required=True)
    p_an.add_argument("--stage-dir", type=Path, required=True)
    p_an.add_argument("--workers", type=int, default=48)
    p_an.add_argument("--no-accel", action="store_true")
    p_an.add_argument("--gpu-socket", type=str, default="")
    p_an.add_argument("--in-container-gpu", action="store_true")
    p_an.add_argument("--gpu-streams", type=int, default=0)
    p_an.add_argument("--gpu-stats-out", type=str, default="")

    args = parser.parse_args()
    if args.cmd == "illumination":
        chs = [c.strip() for c in args.channels.split(",") if c.strip()]
        run_illumination_mapreduce(
            cppipe_path=args.cppipe,
            load_data_csv=args.load_data_csv,
            out_dir=args.out_dir,
            channels=chs,
            n_workers=args.workers,
        )
    elif args.cmd == "analysis":
        run_analysis_pool(
            cppipe_path=args.cppipe,
            load_data_csv=args.load_data_csv,
            stage_dir=args.stage_dir,
            n_workers=args.workers,
            accelerated=not args.no_accel,
            gpu_socket=args.gpu_socket,
            in_container_gpu=bool(args.in_container_gpu),
            gpu_streams=int(args.gpu_streams),
            gpu_stats_out=str(args.gpu_stats_out),
        )


if __name__ == "__main__":
    main()
