"""Runtime monkey-patcher for CellProfiler 4.2.8 inside cellprofiler/cellprofiler:4.2.8.

Applies exact CPU C-kernel accelerations (and optional Phase-2 Blackwell GPU 0 hooks)
while preserving 100% bit-exact segmentation masks, integer features, and Costes `valid`
thresholds, plus `< 1e-12` numerical parity on float features.

NOTE: Runs inside the CellProfiler 4.2.8 container (Python 3.8, NumPy 1.24, SciPy 1.9,
scikit-image 0.18.3, centrosome 1.2.3).
"""
from __future__ import annotations

import ctypes
import hashlib
import math
import os
import sys
from pathlib import Path
from typing import Any, Callable, Dict, Optional, Tuple

import numpy as np
import scipy.ndimage
import scipy.stats
import skimage.exposure
import skimage.morphology
import skimage.util

_LIB: Optional[ctypes.CDLL] = None
_PATCHED = False
_GPU_BACKEND: Optional[Any] = None
_FALLBACK_WARNINGS: set = set()


def record_fallback_warning(message: str) -> None:
    """Record a deduplicated runtime notice when a module falls back to stock CellProfiler."""
    _FALLBACK_WARNINGS.add(str(message))


def get_fallback_warnings() -> list:
    """Return sorted deduplicated fallback notices observed in this worker process."""
    return sorted(_FALLBACK_WARNINGS)


def clear_fallback_warnings() -> None:
    _FALLBACK_WARNINGS.clear()


def _default_so_path() -> Path:
    env_path = os.environ.get("CP_ACCEL_SO")
    if env_path:
        return Path(env_path)
    kdir = Path(__file__).resolve().parent
    c_src = kdir / "_cp_kernels.c"
    is_win = sys.platform == "win32"
    ext = "dll" if is_win else "so"
    plat_dir = "win_amd64" if is_win else "linux_x86_64"
    if c_src.is_file():
        h = hashlib.sha256(c_src.read_bytes().replace(b"\r\n", b"\n")).hexdigest()[:12]
        prebuilt = kdir / "prebuilt" / plat_dir / f"_cp_kernels_cp428_{h}.{ext}"
        if prebuilt.is_file():
            return prebuilt
    return kdir / f"_cp_kernels_cp428.{ext}"


def load_cp_kernels(so_path: Optional[Path] = None) -> ctypes.CDLL:
    """Load compiled _cp_kernels_cp428.so and declare ctypes argument signatures."""
    global _LIB
    if _LIB is not None:
        return _LIB
    path = Path(so_path) if so_path is not None else _default_so_path()
    if not path.is_file():
        raise FileNotFoundError(f"Missing compiled CP acceleration library: {path}")
    lib = ctypes.CDLL(str(path))

    c_f32_p = ctypes.POINTER(ctypes.c_float)
    c_f64_p = ctypes.POINTER(ctypes.c_double)
    c_i32_p = ctypes.POINTER(ctypes.c_int32)
    c_u32_p = ctypes.POINTER(ctypes.c_uint32)
    c_i64_p = ctypes.POINTER(ctypes.c_int64)
    c_u8_p = ctypes.POINTER(ctypes.c_uint8)

    # 1. Costes
    for suf, ptr in (("f32", c_f32_p), ("f64", c_f64_p)):
        fn_ortho = getattr(lib, f"costes_ortho_stats_{suf}")
        fn_ortho.argtypes = [ptr, ptr, ctypes.c_int64, c_f64_p]
        fn_ortho.restype = ctypes.c_int

        fn_mp = getattr(lib, f"costes_masked_pearson_{suf}")
        fn_mp.argtypes = [
            ptr, ptr, ctypes.c_int64,
            ctypes.c_double, ctypes.c_double,
            ctypes.c_double, ctypes.c_double,
            c_i64_p, c_f64_p,
        ]
        fn_mp.restype = None

        fn_rwc = getattr(lib, f"rwc_dense_ranks_{suf}")
        fn_rwc.argtypes = [ptr, ctypes.c_int64, c_i32_p, c_i32_p]
        fn_rwc.restype = ctypes.c_int

        fn_coloc = getattr(lib, f"coloc_pair_objects_{suf}")
        fn_coloc.argtypes = [
            ptr, ptr, c_i32_p, ctypes.c_int64, ctypes.c_int32, ctypes.c_double,
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
            c_i32_p, c_i32_p, ctypes.c_int32, ctypes.c_double, ctypes.c_double,
            c_f64_p, c_f64_p, c_f64_p, c_f64_p, c_f64_p,
            c_f64_p, c_f64_p, c_f64_p, c_f64_p, c_f64_p,
        ]
        fn_coloc.restype = ctypes.c_int

        fn_int = getattr(lib, f"measure_object_intensity_2d_{suf}")
        fn_int.argtypes = [
            ptr, ctypes.c_int32, ctypes.c_int32,
            c_i32_p, c_i32_p, c_i32_p, c_i32_p, c_f64_p,
        ]
        fn_int.restype = ctypes.c_int

        fn_rad = getattr(lib, f"radial_dist_accum_{suf}")
        fn_rad.argtypes = [
            ptr, c_i32_p, c_i32_p, c_i32_p, c_i32_p,
            ctypes.c_int64, ctypes.c_int32, ctypes.c_int32,
            ptr, ptr,
        ]
        fn_rad.restype = None

    # 4. Granularity CSR + morphology
    lib.granularity_build_csr.argtypes = [
        c_i32_p, ctypes.c_int32, ctypes.c_int32,
        ctypes.c_int32, ctypes.c_int32,
        ctypes.c_double, ctypes.c_double, ctypes.c_int32,
        c_i32_p, c_i32_p, c_f64_p, c_i64_p,
    ]
    lib.granularity_build_csr.restype = ctypes.c_int

    lib.granularity_csr_matvec_f64.argtypes = [
        ctypes.c_int32, c_i32_p, c_i32_p, c_f64_p, c_f64_p, c_i32_p, c_f64_p,
    ]
    lib.granularity_csr_matvec_f64.restype = None

    lib.granularity_csr_matvec_f32.argtypes = [
        ctypes.c_int32, c_i32_p, c_i32_p, c_f64_p, c_f32_p, c_i32_p, c_f64_p,
    ]
    lib.granularity_csr_matvec_f32.restype = None

    lib.morph_erode_cross_f64.argtypes = [c_f64_p, ctypes.c_int32, ctypes.c_int32, c_f64_p]
    lib.morph_erode_cross_f64.restype = None

    lib.morph_reconstruct_cross_f64.argtypes = [c_f64_p, c_f64_p, ctypes.c_int32, ctypes.c_int32, c_f64_p]
    lib.morph_reconstruct_cross_f64.restype = ctypes.c_int

    # 5. EnhanceOrSuppressFeatures disk filter
    lib.disk_rank_filter_f32.argtypes = [
        c_f32_p, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, c_i32_p, ctypes.c_int, c_f32_p,
    ]
    lib.disk_rank_filter_f32.restype = ctypes.c_int

    # 6. Haralick texture
    lib.haralick_objects_2d_u8.argtypes = [
        c_u8_p, c_i32_p, ctypes.c_int32, ctypes.c_int32,
        ctypes.c_int32, c_i32_p, ctypes.c_int32,
        c_i32_p, ctypes.c_int32, c_f64_p,
    ]
    lib.haralick_objects_2d_u8.restype = ctypes.c_int

    lib.haralick_image_2d_u8.argtypes = [
        c_u8_p, ctypes.c_int32, ctypes.c_int32,
        c_i32_p, ctypes.c_int32, c_f64_p,
    ]
    lib.haralick_image_2d_u8.restype = ctypes.c_int
    lib.haralick_image_feats_from_directed_cmats.argtypes = [
        c_i32_p, ctypes.c_int32, ctypes.c_int32, c_f64_p,
    ]
    lib.haralick_image_feats_from_directed_cmats.restype = ctypes.c_int

    # 7. Zernike
    lib.zernike_score_2d.argtypes = [
        c_i32_p, ctypes.c_int32, ctypes.c_int32,
        c_i32_p, ctypes.c_int32, c_f64_p, c_f64_p, ctypes.c_int32,
        c_i32_p, c_i32_p, c_f64_p, ctypes.c_int32, ctypes.c_int32, c_f64_p,
    ]
    lib.zernike_score_2d.restype = ctypes.c_int

    # 12. MeasureImageQuality exact hot paths
    c_vp = ctypes.c_void_p
    lib.haralick_quantize_single_f32.argtypes = [c_vp, ctypes.c_int64, ctypes.c_int32, c_vp]
    lib.haralick_quantize_single_f32.restype = ctypes.c_int
    lib.haralick_cooc_single_i8.argtypes = [
        c_vp, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, c_vp,
    ]
    lib.haralick_cooc_single_i8.restype = ctypes.c_int64
    lib.miq_grid_stats_f32.argtypes = [
        c_vp, c_vp, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, c_vp, c_vp, c_vp,
    ]
    lib.miq_grid_stats_f32.restype = ctypes.c_int
    lib.miq_grid_stats_multi_f32.argtypes = [
        c_vp, c_vp, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, c_vp, c_vp, c_vp, c_vp, c_vp,
    ]
    lib.miq_grid_stats_multi_f32.restype = ctypes.c_int
    lib.median_f32_exact.argtypes = [c_vp, ctypes.c_int64, c_vp]
    lib.median_f32_exact.restype = ctypes.c_int
    lib.watershed_raveled_exact.argtypes = [c_vp, c_vp, ctypes.c_int64, c_vp, ctypes.c_int64, c_vp, c_vp, ctypes.c_int64]
    lib.watershed_raveled_exact.restype = ctypes.c_int
    lib.nd_select_labels_f64.argtypes = [c_vp, c_vp, ctypes.c_int64, ctypes.c_int64, c_vp, c_vp, c_vp, c_vp, c_vp]
    lib.nd_select_labels_f64.restype = ctypes.c_int
    lib.correlate1d_sym_2d.argtypes = [
        c_vp, ctypes.c_int, ctypes.c_int64, ctypes.c_int64, ctypes.c_int, c_vp, ctypes.c_int64,
        ctypes.c_int, ctypes.c_double, c_vp, ctypes.c_int,
    ]
    lib.correlate1d_sym_2d.restype = ctypes.c_int
    lib.pairwise_sum_f32.argtypes = [c_vp, ctypes.c_int64, ctypes.c_int, ctypes.c_float]
    lib.pairwise_sum_f32.restype = ctypes.c_float
    lib.minmax_f32.argtypes = [c_vp, ctypes.c_int64, c_vp]
    lib.minmax_f32.restype = ctypes.c_int
    lib.count_equal2_f32.argtypes = [c_vp, ctypes.c_int64, ctypes.c_float, ctypes.c_float, c_vp]
    lib.count_equal2_f32.restype = None
    lib.quot_minus_f32.argtypes = [c_vp, ctypes.c_int64, ctypes.c_float, ctypes.c_float, c_vp]
    lib.quot_minus_f32.restype = None
    lib.median_term_f32.argtypes = [c_vp, ctypes.c_int64, ctypes.c_int, ctypes.c_float, c_vp]
    lib.median_term_f32.restype = ctypes.c_int
    lib.otsu_sorted_runs_f32.argtypes = [c_vp, ctypes.c_int64, c_vp, c_vp, c_vp]
    lib.otsu_sorted_runs_f32.restype = ctypes.c_int64
    lib.otsu_runs_f64.argtypes = [c_vp, c_vp, ctypes.c_int64, ctypes.c_int64, ctypes.c_int, c_vp]
    lib.otsu_runs_f64.restype = ctypes.c_int
    for _nm in ("label_com_2d_i32", "label_com_2d_i64"):
        getattr(lib, _nm).argtypes = [c_vp, ctypes.c_int32, ctypes.c_int32, ctypes.c_int64, c_vp, c_vp, c_vp]
        getattr(lib, _nm).restype = ctypes.c_int

    # 8. Object pixel CSR
    lib.build_object_pixel_csr.argtypes = [
        c_i32_p, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
        c_i32_p, c_i32_p, c_i32_p, c_i32_p, c_i64_p,
    ]
    lib.build_object_pixel_csr.restype = ctypes.c_int

    # 10. Fast 2D label primitives + MeasureObjectNeighbors overlap
    lib.centers_of_labels_2d_i32.argtypes = [
        c_i32_p, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, c_f64_p, c_f64_p,
    ]
    lib.centers_of_labels_2d_i32.restype = None

    lib.maximum_position_2d_f64.argtypes = [
        c_f64_p, c_i32_p, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, c_i32_p, c_i32_p,
    ]
    lib.maximum_position_2d_f64.restype = None

    lib.outline_2d_i32.argtypes = [
        c_i32_p, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, c_i32_p, c_i32_p,
    ]
    lib.outline_2d_i32.restype = None

    lib.color_labels_2d_i32.argtypes = [
        c_i32_p, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, c_i32_p, c_i32_p,
    ]
    lib.color_labels_2d_i32.restype = ctypes.c_int

    lib.radial_geom_extract_2d.argtypes = [
        c_i32_p, c_i32_p, c_f64_p, c_f64_p, c_f64_p, c_u8_p,
        ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
        c_i32_p, c_i32_p, c_i32_p, c_i32_p,
    ]
    lib.radial_geom_extract_2d.restype = ctypes.c_int64

    lib.neighbors_overlap_2d_i32.argtypes = [
        c_i32_p, c_i32_p, c_i32_p,
        ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
        c_i32_p, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
        ctypes.c_int32, c_i32_p, c_i32_p,
        ctypes.c_int32, c_i32_p, c_i32_p,
        c_f64_p, c_f64_p,
        ctypes.c_int32, c_i32_p, c_i32_p, c_i32_p,
    ]
    lib.neighbors_overlap_2d_i32.restype = ctypes.c_int

    # 13. Round-3 kernels
    lib.unique_pos_labels_i32.argtypes = [c_i32_p, ctypes.c_int64, c_i32_p, ctypes.c_int32]
    lib.unique_pos_labels_i32.restype = ctypes.c_int32

    lib.haralick_build_obj_csr_2d.argtypes = [
        c_i32_p, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
        c_i32_p, ctypes.c_int32, c_i32_p, c_i32_p, c_i32_p,
    ]
    lib.haralick_build_obj_csr_2d.restype = ctypes.c_int64

    lib.haralick_objects_csr_2d_u8.argtypes = [
        c_u8_p, c_i32_p, ctypes.c_int32, ctypes.c_int32,
        c_i32_p, ctypes.c_int32, c_i32_p, c_i32_p, c_i32_p,
        c_i32_p, ctypes.c_int32, c_f64_p,
    ]
    lib.haralick_objects_csr_2d_u8.restype = ctypes.c_int

    lib.propagate_zero_within_labels_2d.argtypes = [
        c_i32_p, c_i32_p, ctypes.c_int32, ctypes.c_int32, c_i32_p, c_f64_p,
    ]
    lib.propagate_zero_within_labels_2d.restype = ctypes.c_int

    lib.propagate_zero_mask_2d.argtypes = [
        c_i32_p, c_u8_p, ctypes.c_int32, ctypes.c_int32, c_i32_p, c_f64_p,
    ]
    lib.propagate_zero_mask_2d.restype = ctypes.c_int

    lib.smooth_with_noise_f64.argtypes = [c_f64_p, c_f64_p, ctypes.c_int64, ctypes.c_double, c_f64_p]
    lib.smooth_with_noise_f64.restype = None

    lib.sum_of_entropies_prep_f64.argtypes = [
        c_f64_p, c_u8_p, c_u8_p, c_f64_p, ctypes.c_int64, ctypes.c_double,
        c_f64_p, c_f64_p, c_i64_p, c_f64_p,
    ]
    lib.sum_of_entropies_prep_f64.restype = ctypes.c_int

    lib.edt_binary_2d_f64.argtypes = [c_u8_p, ctypes.c_int32, ctypes.c_int32, c_f64_p]
    lib.edt_binary_2d_f64.restype = ctypes.c_int

    lib.min_pos_diff_f32.argtypes = [c_f32_p, ctypes.c_int64, c_f32_p]
    lib.min_pos_diff_f32.restype = ctypes.c_int

    lib.separable_conv2d_edge_norm_f64.argtypes = [
        c_f64_p, ctypes.c_int32, ctypes.c_int32, c_f64_p, ctypes.c_int32, c_f64_p,
    ]
    lib.separable_conv2d_edge_norm_f64.restype = ctypes.c_int

    lib.fill_holes_label_bg_2d_i32.argtypes = [
        c_i32_p, c_u8_p, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
        c_i32_p, c_i32_p, c_i64_p,
    ]
    lib.fill_holes_label_bg_2d_i32.restype = ctypes.c_int

    lib.fill_holes_extract_graph_2d_i32.argtypes = [
        c_i32_p, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
        c_u32_p, c_u32_p, c_u32_p, c_u32_p, c_u8_p, c_u32_p, c_i64_p, c_i32_p,
    ]
    lib.fill_holes_extract_graph_2d_i32.restype = ctypes.c_int

    lib.sizeshape_core_2d_i32.argtypes = [
        c_i32_p, ctypes.c_int32, ctypes.c_int32, c_i32_p, ctypes.c_int32, c_f64_p,
    ]
    lib.sizeshape_core_2d_i32.restype = ctypes.c_int

    lib.cp_li_prep_f32.argtypes = [c_f32_p, ctypes.c_int64, c_f32_p, c_f32_p, c_f64_p]
    lib.cp_li_prep_f32.restype = ctypes.c_int
    lib.cp_li_part_f32.argtypes = [c_f32_p, ctypes.c_int64, ctypes.c_float, c_f32_p, c_f32_p]
    lib.cp_li_part_f32.restype = ctypes.c_int64

    lib.cp_li_prep_f64.argtypes = [c_f64_p, ctypes.c_int64, c_f64_p, c_f64_p, c_f64_p]
    lib.cp_li_prep_f64.restype = ctypes.c_int
    lib.cp_li_part_f64.argtypes = [c_f64_p, ctypes.c_int64, ctypes.c_double, c_f64_p, c_f64_p]
    lib.cp_li_part_f64.restype = ctypes.c_int64

    lib.bincount_multich_2d_f32.argtypes = [
        c_i32_p, c_f32_p, ctypes.c_int32, ctypes.c_int64, ctypes.c_int32, c_f64_p,
    ]
    lib.bincount_multich_2d_f32.restype = None

    lib.c99_granularity_full_batch_f32.argtypes = [
        c_f32_p,
        ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
        ctypes.c_double, ctypes.c_double, ctypes.c_int32, c_i32_p,
        ctypes.c_int32, ctypes.c_int32,
        c_i32_p, c_i32_p, c_f64_p, c_i32_p,
        c_f64_p, c_f64_p, c_f64_p,
    ]
    lib.c99_granularity_full_batch_f32.restype = ctypes.c_int

    lib.extract_ijv_2d_i32.argtypes = [c_i32_p, ctypes.c_int32, ctypes.c_int32, c_i32_p]
    lib.extract_ijv_2d_i32.restype = ctypes.c_int64

    lib.write_object_csv_f64_i64.argtypes = [
        ctypes.c_char_p,
        ctypes.c_int32,
        ctypes.c_char_p,
        ctypes.c_int32,
        ctypes.c_int32,
        c_i32_p,
        c_i32_p,
        c_f64_p,
        c_i64_p,
        ctypes.POINTER(ctypes.c_char_p),
        ctypes.c_int32,
    ]
    lib.write_object_csv_f64_i64.restype = ctypes.c_int

    _LIB = lib
    return lib


def set_gpu_backend(backend: Optional[Any]) -> None:
    """Register an optional Phase-2 Blackwell GPU backend object."""
    global _GPU_BACKEND
    _GPU_BACKEND = backend


_GPU_FALLBACK_WARNED: set = set()


def _call_gpu_safe(method_name: str, *args: Any) -> Any:
    """Invoke optional GPU backend with fail-safe CPU fallback on any exception (never drops FOV)."""
    if _GPU_BACKEND is None:
        return None
    fn = getattr(_GPU_BACKEND, method_name, None)
    if fn is None:
        return None
    try:
        return fn(*args)
    except Exception as exc:
        if method_name not in _GPU_FALLBACK_WARNED:
            _GPU_FALLBACK_WARNED.add(method_name)
            import sys
            sys.stderr.write(f"[cp_patch] GPU backend '{method_name}' raised {exc!r}; falling back to CPU\n")
            sys.stderr.flush()
        return None


def _as_ptr_f32(arr: np.ndarray):
    return arr.ctypes.data_as(ctypes.POINTER(ctypes.c_float))


def _as_ptr_f64(arr: np.ndarray):
    return arr.ctypes.data_as(ctypes.POINTER(ctypes.c_double))


def _as_ptr_i32(arr: np.ndarray):
    return arr.ctypes.data_as(ctypes.POINTER(ctypes.c_int32))


def _as_ptr_u32(arr: np.ndarray):
    return arr.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32))


def _as_ptr_u8(arr: np.ndarray):
    return arr.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8))


def _as_ptr_i64(arr: np.ndarray):
    return arr.ctypes.data_as(ctypes.POINTER(ctypes.c_int64))


# ---------------------------------------------------------------------------
# Patch 1: Fast bit-exact PIL uint16 single-frame TIFF & NPY loading
# ---------------------------------------------------------------------------
def _patch_file_image() -> None:
    import hashlib
    from PIL import Image as PILImage
    from cellprofiler_core.image import Image as CPImage
    from cellprofiler_core.image.abstract_image.file._file_image import FileImage

    orig_set_image = FileImage._FileImage__set_image
    orig_get_md5 = FileImage.get_md5_hash
    _md5_cache: Dict[Tuple[str, int, int], str] = {}

    def _is_remote_url(p: str) -> bool:
        low_p = p.lower()
        return low_p.startswith(("http://", "https://", "ftp://", "s3://", "omero:"))

    def fast_get_md5_hash(self, measurements):
        path = self.get_full_name()
        if path:
            if not _is_remote_url(path) and not os.path.isfile(path):
                raise FileNotFoundError(f"Input image file missing: {path}")
            if os.path.isfile(path):
                st = os.stat(path)
                key = (path, st.st_mtime_ns, st.st_size)
                cached = _md5_cache.get(key)
                if cached is not None:
                    return cached
                h = hashlib.md5()
                with open(path, "rb") as fd:
                    for chunk in iter(lambda: fd.read(1 << 20), b""):
                        h.update(chunk)
                digest = h.hexdigest()
                if len(_md5_cache) > 4096:
                    _md5_cache.clear()
                _md5_cache[key] = digest
                return digest
        return orig_get_md5(self, measurements)

    def fast_set_image(self):
        full_path = self.get_full_name()
        if full_path and not _is_remote_url(full_path) and not os.path.isfile(full_path):
            raise FileNotFoundError(f"Input image file missing: {full_path}")
        if (
            not self._FileImage__volume
            and self.channel is None
            and (self.series is None or self.series == 0)
            and (self.index is None or self.index == 0)
        ):
            fname = self._FileImage__filename or ""
            low = fname.lower()
            if low.endswith(".npy") and os.path.isfile(full_path):
                img = np.load(full_path)
                self.scale = 1.0
                if isinstance(self.rescale, float):
                    img = img.astype(np.float32) / self.rescale
                self._FileImage__image = CPImage(
                    img,
                    path_name=self.get_pathname(),
                    file_name=self.get_filename(),
                    scale=self.scale,
                    channelstack=img.ndim == 3 and img.shape[-1] > 3,
                )
                return
            if (low.endswith(".tif") or low.endswith(".tiff") or low.endswith(".png")) and os.path.isfile(full_path):
                raw = None
                try:
                    with PILImage.open(full_path) as im:
                        n_frames = getattr(im, "n_frames", 1)
                        if n_frames == 1:
                            raw = np.asarray(im)
                except Exception:
                    raw = None
                if raw is None and (low.endswith(".tif") or low.endswith(".tiff")):
                    try:
                        import tifffile

                        with tifffile.TiffFile(full_path) as tf:
                            if len(tf.pages) == 1:
                                raw = tf.pages[0].asarray()
                    except Exception:
                        raw = None
                if raw is not None and raw.ndim == 2 and raw.dtype in (np.uint16, np.uint8, np.float32, np.float64):
                    if raw.dtype == np.uint16:
                        self.scale = 65535
                    elif raw.dtype == np.uint8:
                        self.scale = 255
                    else:
                        self.scale = 1
                    if isinstance(self.rescale, float):
                        img = raw.astype(np.float32) / np.float32(self.rescale)
                    elif self.rescale:
                        img = (
                            raw.astype(np.float32, copy=False)
                            if self.scale == 1
                            else (raw.astype(np.float32) / np.float32(self.scale))
                        )
                    else:
                        img = raw
                    self._FileImage__image = CPImage(
                        img,
                        path_name=self.get_pathname(),
                        file_name=self.get_filename(),
                        scale=self.scale,
                        channelstack=False,
                    )
                    return
        # Lazily start JVM if an exotic format (e.g. multi-series OME-TIFF/ND2/CZI) falls back to BioFormats
        try:
            import javabridge

            if javabridge.get_env() is None:
                from cellprofiler_core.utilities.java import start_java

                start_java()
        except Exception:
            pass
        return orig_set_image(self)

    FileImage._FileImage__set_image = fast_set_image
    FileImage.get_md5_hash = fast_get_md5_hash


# ---------------------------------------------------------------------------
# Patch 2: EnhanceOrSuppressFeatures.enhance_speckles exact disk(r) filter
# ---------------------------------------------------------------------------
def _patch_enhance_speckles(lib: ctypes.CDLL) -> None:
    import cellprofiler.modules.enhanceorsuppressfeatures as eosf

    orig_enhance_speckles = eosf.EnhanceOrSuppressFeatures.enhance_speckles

    def fast_enhance_speckles(self, image, radius, accuracy):
        if image.volumetric or accuracy == "Slow" or radius <= 3:
            if image.volumetric:
                record_fallback_warning("EnhanceOrSuppressFeatures: fell back to stock CellProfiler on 3D volumetric image")
            return orig_enhance_speckles(self, image, radius, accuracy)

        data = self._EnhanceOrSuppressFeatures__mask(image.pixel_data, image.mask)
        if data.ndim != 2 or data.dtype != np.float32:
            return orig_enhance_speckles(self, image, radius, accuracy)

        selem = self._EnhanceOrSuppressFeatures__structuring_element(radius, False)
        H, W = data.shape
        r = int(radius)
        if selem.shape != (2 * r + 1, 2 * r + 1):
            return orig_enhance_speckles(self, image, radius, accuracy)

        # Verify selem rows are symmetric contiguous chords around column r
        dx_by_dy = np.full(2 * r + 1, -1, dtype=np.int32)
        symmetric_chords = True
        for i in range(2 * r + 1):
            nz = np.flatnonzero(selem[i])
            if nz.size == 0:
                continue
            lo, hi = int(nz[0]), int(nz[-1])
            if (hi - lo + 1) != nz.size or (r - lo) != (hi - r):
                symmetric_chords = False
                break
            dx_by_dy[i] = hi - r
        if not symmetric_chords:
            return orig_enhance_speckles(self, image, radius, accuracy)

        data_c = np.ascontiguousarray(data, dtype=np.float32)

        result = _call_gpu_safe("enhance_speckles_disk_f32", data_c, r, dx_by_dy)
        if result is not None:
            return self._EnhanceOrSuppressFeatures__unmask(result, image.pixel_data, image.mask)

        min_buf = np.empty_like(data_c)
        max_buf = np.empty_like(data_c)
        rc1 = lib.disk_rank_filter_f32(
            _as_ptr_f32(data_c), H, W, r, _as_ptr_i32(dx_by_dy), 0, _as_ptr_f32(min_buf)
        )
        rc2 = lib.disk_rank_filter_f32(
            _as_ptr_f32(min_buf), H, W, r, _as_ptr_i32(dx_by_dy), 1, _as_ptr_f32(max_buf)
        )
        if rc1 != 0 or rc2 != 0:
            return orig_enhance_speckles(self, image, radius, accuracy)
        result = data_c - max_buf
        return self._EnhanceOrSuppressFeatures__unmask(result, image.pixel_data, image.mask)

    eosf.EnhanceOrSuppressFeatures.enhance_speckles = fast_enhance_speckles


# ---------------------------------------------------------------------------
# Patch 3: MeasureColocalization (Costes cache + zero-malloc C/GPU reduction +
#          RWC cache + exact O(N) Radix Sort + fused object passes)
# ---------------------------------------------------------------------------
def _patch_measure_colocalization(lib: ctypes.CDLL) -> None:
    import cellprofiler.modules.measurecolocalization as mc
    from cellprofiler_core.utilities.core.object import size_similarly

    orig_run = mc.MeasureColocalization.run
    orig_bisection = mc.MeasureColocalization.bisection_costes
    orig_pair_objects = mc.MeasureColocalization.run_image_pair_objects

    def fast_bisection_costes(self, fi, si, scale_max=255):
        fi_c = np.ascontiguousarray(fi)
        si_c = np.ascontiguousarray(si)
        if fi_c.ndim != 1 or si_c.ndim != 1 or fi_c.shape != si_c.shape:
            return orig_bisection(self, fi, si, scale_max)
        if fi_c.dtype == np.float32 and si_c.dtype == np.float32:
            is_f32 = True
        elif fi_c.dtype == np.float64 and si_c.dtype == np.float64:
            is_f32 = False
        else:
            fi_c = np.ascontiguousarray(fi_c, dtype=np.float64)
            si_c = np.ascontiguousarray(si_c, dtype=np.float64)
            is_f32 = False

        n = int(fi_c.size)

        # Compute orthogonal regression parameters (a, b) with exact stock NumPy
        # dtype semantics (float32 when fi/si are float32) so (a, b) are bit-exact
        # even when covar is tiny (~1e-5). Fast-path strictly positive images to avoid
        # fancy-indexing copies.
        if (fi_c.size > 0) and (fi_c.min() > 0 or si_c.min() > 0):
            fi_nz = fi_c
            si_nz = si_c
        else:
            non_zero = (fi_c > 0) | (si_c > 0)
            if not np.any(non_zero):
                return orig_bisection(self, fi, si, scale_max)
            fi_nz = fi_c[non_zero]
            si_nz = si_c[non_zero]

        xvar = np.var(fi_nz, axis=0, ddof=1)
        yvar = np.var(si_nz, axis=0, ddof=1)
        xmean = np.mean(fi_nz, axis=0)
        ymean = np.mean(si_nz, axis=0)
        zvar = np.var(fi_nz + si_nz, axis=0, ddof=1)

        covar = 0.5 * (zvar - (xvar + yvar))
        denom = 2 * covar
        if denom == 0.0 or not math.isfinite(float(denom)):
            return orig_bisection(self, fi, si, scale_max)
        num = (yvar - xvar) + np.sqrt((yvar - xvar) * (yvar - xvar) + 4 * (covar * covar))
        a = num / denom
        b = ymean - a * xmean

        # Optional Blackwell GPU 0 fast path (Trap #1: exact Python state machine + |r|<1e-6 fallback)
        if is_f32:
            res = _call_gpu_safe(
                "bisection_costes_f32",
                fi_c, si_c, int(scale_max), float(a), float(b), float(xmean), float(ymean),
            )
            if res is not None:
                return res

        # Trap #1: preserve EXACT CellProfiler 4.2.8 float-floor-division schedule
        left = 1
        right = scale_max
        mid = ((right - left) // (6 / 5)) + left
        lastmid = 0
        valid = 1

        c_cnt = ctypes.c_int64(0)
        c_r = ctypes.c_double(0.0)
        fn_mp = lib.costes_masked_pearson_f32 if is_f32 else lib.costes_masked_pearson_f64
        p_fi = _as_ptr_f32(fi_c) if is_f32 else _as_ptr_f64(fi_c)
        p_si = _as_ptr_f32(si_c) if is_f32 else _as_ptr_f64(si_c)

        while lastmid != mid:
            thr_fi_c = mid / scale_max
            thr_si_c = (a * thr_fi_c) + b
            fn_mp(
                p_fi, p_si, n,
                float(thr_fi_c), float(thr_si_c),
                float(xmean), float(ymean),
                ctypes.byref(c_cnt), ctypes.byref(c_r),
            )
            cnt = c_cnt.value
            if cnt <= 2:
                left = mid - 1
            else:
                r_val = c_r.value
                # Guardrail (unified with GPU at 1e-6): fallback to stock scipy.stats.pearsonr
                if (not math.isfinite(r_val)) or abs(r_val) < 1e-6:
                    combt = (fi_c < thr_fi_c) | (si_c < thr_si_c)
                    try:
                        r_val, _ = scipy.stats.pearsonr(fi_c[combt], si_c[combt])
                    except ValueError:
                        left = mid - 1
                        r_val = None
                if r_val is not None:
                    if r_val < 0:
                        left = mid - 1
                    elif r_val >= 0:
                        right = mid + 1
                        valid = mid
            lastmid = mid
            if right - left > 6:
                mid = ((right - left) // (6 / 5)) + left
            else:
                mid = ((right - left) // 2) + left

        thr_fi_c = (valid - 1) / scale_max
        thr_si_c = (a * thr_fi_c) + b
        return thr_fi_c, thr_si_c

    def _compute_rwc_ranks(vals: np.ndarray, labels_1d: np.ndarray) -> Tuple[np.ndarray, int]:
        n = int(vals.size)
        if n == 0:
            return np.zeros(0, dtype=np.int32), 0
        vals_c = np.ascontiguousarray(vals)
        if vals_c.dtype == np.float32:
            res = _call_gpu_safe("rwc_dense_ranks_f32", vals_c)
            if res is not None:
                return res
        out_ranks = np.empty(n, dtype=np.int32)
        c_max = ctypes.c_int32(0)
        if vals_c.dtype == np.float32:
            rc = lib.rwc_dense_ranks_f32(_as_ptr_f32(vals_c), n, _as_ptr_i32(out_ranks), ctypes.byref(c_max))
        elif vals_c.dtype == np.float64:
            rc = lib.rwc_dense_ranks_f64(_as_ptr_f64(vals_c), n, _as_ptr_i32(out_ranks), ctypes.byref(c_max))
        else:
            vals_f64 = np.ascontiguousarray(vals_c, dtype=np.float64)
            rc = lib.rwc_dense_ranks_f64(_as_ptr_f64(vals_f64), n, _as_ptr_i32(out_ranks), ctypes.byref(c_max))
        if rc != 0:
            # Exact stock fallback (e.g. if NaNs exist)
            [r_ord] = np.lexsort(([labels_1d], [vals_c]))
            r_u = np.hstack([[False], vals_c[r_ord[:-1]] != vals_c[r_ord[1:]]])
            r_s = np.cumsum(r_u).astype(np.int32)
            out_ranks = np.zeros(vals_c.shape, dtype=np.int32)
            out_ranks[r_ord] = r_s
            return out_ranks, int(out_ranks.max())
        return out_ranks, int(c_max.value)

    def fast_run(self, workspace):
        # Per-FOV caches attached transiently to self for this run() call
        self._cp_accel_costes_cache = {}
        self._cp_accel_rwc_cache = {}
        self._cp_accel_img_obj_cache = {}
        try:
            return orig_run(self, workspace)
        finally:
            self._cp_accel_costes_cache = {}
            self._cp_accel_rwc_cache = {}
            self._cp_accel_img_obj_cache = {}

    def fast_run_image_pair_objects(self, workspace, first_image_name, second_image_name, object_name):
        first_image = workspace.image_set.get_image(first_image_name, must_be_grayscale=True)
        second_image = workspace.image_set.get_image(second_image_name, must_be_grayscale=True)
        objects = workspace.object_set.get_objects(object_name)

        labels = objects.segmented
        if labels.ndim != 2:
            record_fallback_warning(f"MeasureColocalization: fell back to stock CellProfiler on 3D objects '{object_name}'")
            return orig_pair_objects(self, workspace, first_image_name, second_image_name, object_name)

        try:
            first_pixels_2d = objects.crop_image_similarly(first_image.pixel_data)
            first_mask_2d = objects.crop_image_similarly(first_image.mask)
        except ValueError:
            first_pixels_2d, m1 = size_similarly(labels, first_image.pixel_data)
            first_mask_2d, m1 = size_similarly(labels, first_image.mask)
            first_mask_2d = first_mask_2d.copy()
            first_mask_2d[~m1] = False
        try:
            second_pixels_2d = objects.crop_image_similarly(second_image.pixel_data)
            second_mask_2d = objects.crop_image_similarly(second_image.mask)
        except ValueError:
            second_pixels_2d, m1 = size_similarly(labels, second_image.pixel_data)
            second_mask_2d, m1 = size_similarly(labels, second_image.mask)
            second_mask_2d = second_mask_2d.copy()
            second_mask_2d[~m1] = False

        # Fast-path when neither image has a custom mask (standard Cell Painting)
        no_img_mask = (not first_image.has_mask) and (not second_image.has_mask) and (
            first_pixels_2d.shape == labels.shape and second_pixels_2d.shape == labels.shape
        )
        obj_cache = getattr(self, "_cp_accel_img_obj_cache", {})
        if no_img_mask:
            fg_key = ("fg", object_name)
            if fg_key not in obj_cache:
                fg_mask = labels > 0
                fg_labels = np.ascontiguousarray(labels[fg_mask], dtype=np.int32)
                obj_cache[fg_key] = (fg_mask, fg_labels)
            mask, labels_1d = obj_cache[fg_key]
            ch1_key = ("px", object_name, first_image_name)
            if ch1_key not in obj_cache:
                obj_cache[ch1_key] = np.ascontiguousarray(first_pixels_2d[mask])
            ch2_key = ("px", object_name, second_image_name)
            if ch2_key not in obj_cache:
                obj_cache[ch2_key] = np.ascontiguousarray(second_pixels_2d[mask])
            first_pixels = obj_cache[ch1_key]
            second_pixels = obj_cache[ch2_key]
        else:
            mask = (labels > 0) & first_mask_2d & second_mask_2d
            first_pixels = np.ascontiguousarray(first_pixels_2d[mask])
            second_pixels = np.ascontiguousarray(second_pixels_2d[mask])
            labels_1d = np.ascontiguousarray(labels[mask], dtype=np.int32)

        # Check full-image mask parity (matches lines 660-683)
        first_pixel_data = first_image.pixel_data
        first_mask_full = first_image.mask
        second_pixel_data = second_image.pixel_data
        second_mask_full = second_image.mask
        first_pixel_count = first_pixel_data.size
        second_pixel_count = second_pixel_data.size
        if first_pixel_count < second_pixel_count:
            second_pixel_data = first_image.crop_image_similarly(second_pixel_data)
            second_mask_full = first_image.crop_image_similarly(second_mask_full)
        elif second_pixel_count < first_pixel_count:
            first_pixel_data = second_image.crop_image_similarly(first_pixel_data)
            first_mask_full = second_image.crop_image_similarly(first_mask_full)

        # Cache full-image (fi, si, has_any) per image pair across compartments
        pair_key = (first_image_name, second_image_name)
        full_key = ("full", pair_key)
        if full_key not in obj_cache:
            if (not first_image.has_mask) and (not second_image.has_mask) and (
                first_pixel_data.shape == second_pixel_data.shape
            ):
                if (not np.isnan(first_pixel_data).any()) and (not np.isnan(second_pixel_data).any()):
                    fi_full = np.ascontiguousarray(first_pixel_data.ravel())
                    si_full = np.ascontiguousarray(second_pixel_data.ravel())
                    has_full_mask = fi_full.size > 0
                else:
                    fmask = (~np.isnan(first_pixel_data)) & (~np.isnan(second_pixel_data))
                    has_full_mask = bool(np.any(fmask))
                    fi_full = np.ascontiguousarray(first_pixel_data[fmask]) if has_full_mask else np.empty(0, dtype=first_pixel_data.dtype)
                    si_full = np.ascontiguousarray(second_pixel_data[fmask]) if has_full_mask else np.empty(0, dtype=second_pixel_data.dtype)
            else:
                fmask = first_mask_full & second_mask_full & (~np.isnan(first_pixel_data)) & (~np.isnan(second_pixel_data))
                has_full_mask = bool(np.any(fmask))
                fi_full = np.ascontiguousarray(first_pixel_data[fmask]) if has_full_mask else np.empty(0, dtype=first_pixel_data.dtype)
                si_full = np.ascontiguousarray(second_pixel_data[fmask]) if has_full_mask else np.empty(0, dtype=second_pixel_data.dtype)
            obj_cache[full_key] = (has_full_mask, fi_full, si_full)
        has_full_mask, fi_full, si_full = obj_cache[full_key]

        n_objects = int(objects.count)
        result = []
        if n_objects == 0:
            corr = overlap = K1 = K2 = M1 = M2 = RWC1 = RWC2 = C1 = C2 = np.zeros((0,))
        elif not has_full_mask:
            corr = np.full((n_objects,), np.nan, dtype=np.float64)
            overlap = K1 = K2 = M1 = M2 = RWC1 = RWC2 = C1 = C2 = corr
        else:
            do_corr = bool(self.do_corr_and_slope)
            do_manders = bool(self.do_manders)
            do_rwc = bool(self.do_rwc)
            do_overlap = bool(self.do_overlap)
            do_costes = bool(self.do_costes)

            # 1. Cached Costes thresholds (3x cut: computed once per image pair across all compartments)
            thr_fi_c = 0.0
            thr_si_c = 0.0
            if do_costes:
                costes_cache = getattr(self, "_cp_accel_costes_cache", {})
                if pair_key not in costes_cache:
                    scale = mc.get_scale(first_image.scale, second_image.scale)
                    if self.fast_costes == mc.M_FASTER:
                        costes_cache[pair_key] = self.bisection_costes(fi_full, si_full, scale)
                    else:
                        costes_cache[pair_key] = self.linear_costes(fi_full, si_full, scale)
                thr_fi_c, thr_si_c = costes_cache[pair_key]

            # 2. Cached RWC dense ranks (5x cut when channel masks match)
            rank1 = np.empty(1, dtype=np.int32)
            rank2 = np.empty(1, dtype=np.int32)
            R_rwc = 1
            if do_rwc:
                rwc_cache = getattr(self, "_cp_accel_rwc_cache", {})
                if no_img_mask:
                    rk1 = (object_name, first_image_name)
                    rk2 = (object_name, second_image_name)
                    if rk1 not in rwc_cache:
                        rwc_cache[rk1] = _compute_rwc_ranks(first_pixels, labels_1d)
                    if rk2 not in rwc_cache:
                        rwc_cache[rk2] = _compute_rwc_ranks(second_pixels, labels_1d)
                    rank1, rmax1 = rwc_cache[rk1]
                    rank2, rmax2 = rwc_cache[rk2]
                else:
                    rank1, rmax1 = _compute_rwc_ranks(first_pixels, labels_1d)
                    rank2, rmax2 = _compute_rwc_ranks(second_pixels, labels_1d)
                R_rwc = max(rmax1, rmax2) + 1

            # 3. Fused 2-pass C per-object computation
            corr = np.zeros(n_objects, dtype=np.float64)
            M1 = np.zeros(n_objects, dtype=np.float64)
            M2 = np.zeros(n_objects, dtype=np.float64)
            RWC1 = np.zeros(n_objects, dtype=np.float64)
            RWC2 = np.zeros(n_objects, dtype=np.float64)
            overlap = np.zeros(n_objects, dtype=np.float64)
            K1 = np.zeros(n_objects, dtype=np.float64)
            K2 = np.zeros(n_objects, dtype=np.float64)
            C1 = np.zeros(n_objects, dtype=np.float64)
            C2 = np.zeros(n_objects, dtype=np.float64)

            if first_pixels.dtype == np.float32 and second_pixels.dtype == np.float32:
                rc = lib.coloc_pair_objects_f32(
                    _as_ptr_f32(first_pixels), _as_ptr_f32(second_pixels), _as_ptr_i32(labels_1d),
                    int(labels_1d.size), n_objects, float(self.thr.value),
                    int(do_corr), int(do_manders), int(do_rwc), int(do_overlap), int(do_costes),
                    _as_ptr_i32(rank1), _as_ptr_i32(rank2), int(R_rwc),
                    float(thr_fi_c), float(thr_si_c),
                    _as_ptr_f64(corr), _as_ptr_f64(M1), _as_ptr_f64(M2),
                    _as_ptr_f64(RWC1), _as_ptr_f64(RWC2),
                    _as_ptr_f64(overlap), _as_ptr_f64(K1), _as_ptr_f64(K2),
                    _as_ptr_f64(C1), _as_ptr_f64(C2),
                )
            else:
                fp64 = np.ascontiguousarray(first_pixels, dtype=np.float64)
                sp64 = np.ascontiguousarray(second_pixels, dtype=np.float64)
                rc = lib.coloc_pair_objects_f64(
                    _as_ptr_f64(fp64), _as_ptr_f64(sp64), _as_ptr_i32(labels_1d),
                    int(labels_1d.size), n_objects, float(self.thr.value),
                    int(do_corr), int(do_manders), int(do_rwc), int(do_overlap), int(do_costes),
                    _as_ptr_i32(rank1), _as_ptr_i32(rank2), int(R_rwc),
                    float(thr_fi_c), float(thr_si_c),
                    _as_ptr_f64(corr), _as_ptr_f64(M1), _as_ptr_f64(M2),
                    _as_ptr_f64(RWC1), _as_ptr_f64(RWC2),
                    _as_ptr_f64(overlap), _as_ptr_f64(K1), _as_ptr_f64(K2),
                    _as_ptr_f64(C1), _as_ptr_f64(C2),
                )
            if rc != 0:
                return orig_pair_objects(self, workspace, first_image_name, second_image_name, object_name)

        # Record measurements identically to CP 4.2.8 lines 1150-1203
        if self.do_corr_and_slope:
            workspace.measurements.add_measurement(
                object_name,
                "Correlation_Correlation_%s_%s" % (first_image_name, second_image_name),
                corr,
            )
        if self.do_manders:
            workspace.measurements.add_measurement(
                object_name, mc.F_MANDERS_FORMAT % (first_image_name, second_image_name), M1
            )
            workspace.measurements.add_measurement(
                object_name, mc.F_MANDERS_FORMAT % (second_image_name, first_image_name), M2
            )
        if self.do_rwc:
            workspace.measurements.add_measurement(
                object_name, mc.F_RWC_FORMAT % (first_image_name, second_image_name), RWC1
            )
            workspace.measurements.add_measurement(
                object_name, mc.F_RWC_FORMAT % (second_image_name, first_image_name), RWC2
            )
        if self.do_overlap:
            workspace.measurements.add_measurement(
                object_name, mc.F_OVERLAP_FORMAT % (first_image_name, second_image_name), overlap
            )
            workspace.measurements.add_measurement(
                object_name, mc.F_K_FORMAT % (first_image_name, second_image_name), K1
            )
            workspace.measurements.add_measurement(
                object_name, mc.F_K_FORMAT % (second_image_name, first_image_name), K2
            )
        if self.do_costes:
            workspace.measurements.add_measurement(
                object_name, mc.F_COSTES_FORMAT % (first_image_name, second_image_name), C1
            )
            workspace.measurements.add_measurement(
                object_name, mc.F_COSTES_FORMAT % (second_image_name, first_image_name), C2
            )

        return result

    mc.MeasureColocalization.run = fast_run
    mc.MeasureColocalization.bisection_costes = fast_bisection_costes
    mc.MeasureColocalization.run_image_pair_objects = fast_run_image_pair_objects


# ---------------------------------------------------------------------------
# Patch 4: MeasureGranularity (cached CSR bilinear-upsample-and-mean operator
#          matching Trap #4 endpoint convention + exact Vincent reconstruction)
# ---------------------------------------------------------------------------
def _patch_measure_granularity(lib: ctypes.CDLL) -> None:
    import cellprofiler.modules.measuregranularity as mg
    from centrosome.cpmorphology import fixup_scipy_ndimage_result as fix

    orig_run = mg.MeasureGranularity.run
    orig_run_on_image = mg.MeasureGranularity.run_on_image_setting

    def fast_run(self, workspace):
        # Fast batched GPU + 0-ULP C99 Vincent-1993 co-scheduled path: when all channels are 2D unmasked float32
        # with identical shape, run ALL C channels (resample + disk opening + 16-step recon + CSR SpMV) in ONE batch!
        if not self.show_window:
            image_names = list(self.images_list.value)
            if 1 <= len(image_names) <= 16:
                ims = [workspace.image_set.get_image(n, must_be_grayscale=True) for n in image_names]
                s0 = ims[0].pixel_data.shape
                if all(
                    (im.dimensions == 2 and not im.has_mask and im.pixel_data.dtype == np.float32 and im.pixel_data.shape == s0)
                    for im in ims
                ):
                    H, W = int(s0[0]), int(s0[1])
                    sub_sz = float(self.subsample_size.value)
                    img_sz = float(self.image_sample_size.value)
                    radius = int(self.element_size.value)
                    ng = int(self.granular_spectrum_length.value)
                    if not (0.0 < sub_sz <= 1.0 and 0.0 < img_sz <= 1.0 and radius >= 1 and ng >= 1):
                        return orig_run(self, workspace)
                    new_h_f = (H * sub_sz) if sub_sz < 1.0 else float(H)
                    new_w_f = (W * sub_sz) if sub_sz < 1.0 else float(W)
                    rec_h = int(math.ceil(new_h_f)) if sub_sz < 1.0 else H
                    rec_w = int(math.ceil(new_w_f)) if sub_sz < 1.0 else W

                    # Build stacked CSR once across all compartments
                    obj_names = list(self.objects_list.value) if self.wants_objects.value else []
                    obj_records = []
                    ip_parts = [np.zeros(1, dtype=np.int32)]
                    idx_parts = []
                    dat_parts = []
                    ar_parts = []
                    obj_slices = []
                    total_obj = 0
                    nnz_off = 0
                    csr_ok = True
                    for obj_name in obj_names:
                        obj_inst = workspace.object_set.get_objects(obj_name)
                        raw_labels = obj_inst.segmented
                        if obj_inst.volumetric or raw_labels.ndim != 2 or raw_labels.shape != (H, W):
                            csr_ok = False
                            break
                        nobjects = int(np.max(raw_labels))
                        obj_slices.append((total_obj, total_obj + nobjects))
                        if nobjects == 0:
                            obj_records.append((obj_name, 0, None, None))
                            continue
                        lbl_i32 = np.ascontiguousarray(raw_labels, dtype=np.int32)
                        areas = np.bincount(lbl_i32.ravel(), minlength=nobjects + 1)[1 : nobjects + 1].astype(np.int32)
                        indptr = np.empty(nobjects + 1, dtype=np.int32)
                        c_nnz = ctypes.c_int64(0)
                        rc1 = lib.granularity_build_csr(
                            _as_ptr_i32(lbl_i32), H, W, rec_h, rec_w,
                            float(new_h_f), float(new_w_f), nobjects,
                            _as_ptr_i32(indptr), None, None, ctypes.byref(c_nnz),
                        )
                        if rc1 != 0:
                            csr_ok = False
                            break
                        nnz = int(c_nnz.value)
                        indices = np.empty(max(nnz, 1), dtype=np.int32)
                        data = np.empty(max(nnz, 1), dtype=np.float64)
                        rc2 = lib.granularity_build_csr(
                            _as_ptr_i32(lbl_i32), H, W, rec_h, rec_w,
                            float(new_h_f), float(new_w_f), nobjects,
                            _as_ptr_i32(indptr), _as_ptr_i32(indices), _as_ptr_f64(data), ctypes.byref(c_nnz),
                        )
                        if rc2 != 0:
                            csr_ok = False
                            break
                        ip_parts.append(indptr[1 : nobjects + 1] + nnz_off)
                        if nnz > 0:
                            idx_parts.append(indices[:nnz])
                            dat_parts.append(data[:nnz])
                        ar_parts.append(areas)
                        nnz_off += nnz
                        total_obj += nobjects
                        obj_records.append((obj_name, nobjects, lbl_i32, areas))

                    if csr_ok and radius >= 1:
                        st_indptr = np.ascontiguousarray(np.concatenate(ip_parts), dtype=np.int32)
                        st_indices = np.ascontiguousarray(np.concatenate(idx_parts), dtype=np.int32) if idx_parts else np.zeros(1, dtype=np.int32)
                        st_data = np.ascontiguousarray(np.concatenate(dat_parts), dtype=np.float64) if dat_parts else np.zeros(1, dtype=np.float64)
                        st_areas = np.ascontiguousarray(np.concatenate(ar_parts), dtype=np.int32) if ar_parts else np.zeros(1, dtype=np.int32)
                        dx_tbl = np.array(
                            [int(math.floor(math.sqrt(radius * radius - dy * dy))) for dy in range(-radius, radius + 1)],
                            dtype=np.int32,
                        )
                        imgs_stack = np.ascontiguousarray(np.stack([im.pixel_data for im in ims], axis=0), dtype=np.float32)
                        batch_res = None
                        if _GPU_BACKEND is not None:
                            batch_res = _call_gpu_safe(
                                "granularity_full_batch_f32",
                                imgs_stack, sub_sz, img_sz, radius, dx_tbl, ng, total_obj,
                                st_indptr, st_indices, st_data, st_areas,
                            )
                        if batch_res is None:
                            n_ch_c = int(len(image_names))
                            sm_c = np.empty(n_ch_c, dtype=np.float64)
                            im_c = np.empty((ng, n_ch_c), dtype=np.float64)
                            om_c = np.empty((ng, n_ch_c, max(total_obj, 1)), dtype=np.float64)
                            rc_c99 = lib.c99_granularity_full_batch_f32(
                                _as_ptr_f32(imgs_stack), n_ch_c, H, W,
                                float(sub_sz), float(img_sz), int(radius), _as_ptr_i32(dx_tbl),
                                int(ng), int(total_obj),
                                _as_ptr_i32(st_indptr), _as_ptr_i32(st_indices),
                                _as_ptr_f64(st_data), _as_ptr_i32(st_areas),
                                _as_ptr_f64(sm_c), _as_ptr_f64(im_c), _as_ptr_f64(om_c),
                            )
                            if rc_c99 == 0:
                                batch_res = (sm_c, im_c, om_c[:, :, :total_obj])
                        if batch_res is not None:
                            start_means, img_means, obj_means = batch_res
                            measurements = workspace.measurements
                            eps_f = float(np.finfo(float).eps)
                            n_ch_b = int(len(image_names))
                            n_pix_b = int(H * W)
                            # Precompute exact per-object initial means across ALL C channels in 1 C99 scan per compartment!
                            comp_init_means = []
                            for (obj_name, nobjects, lbl_i32, areas), (s0_o, s1_o) in zip(obj_records, obj_slices):
                                if nobjects > 0:
                                    sums_mc = np.empty((n_ch_b, nobjects), dtype=np.float64)
                                    lib.bincount_multich_2d_f32(
                                        _as_ptr_i32(lbl_i32), _as_ptr_f32(imgs_stack),
                                        n_ch_b, n_pix_b, nobjects, _as_ptr_f64(sums_mc),
                                    )
                                    with np.errstate(divide="ignore", invalid="ignore"):
                                        cm_all = np.where(areas[None, :] > 0, sums_mc / areas[None, :], np.nan)
                                    sm_all = np.maximum(cm_all, eps_f)
                                    comp_init_means.append((obj_name, nobjects, s0_o, s1_o, cm_all, sm_all))
                                else:
                                    comp_init_means.append((obj_name, 0, s0_o, s1_o, None, None))

                            for c_idx, (image_name, im) in enumerate(zip(image_names, ims)):
                                cur_im = float(start_means[c_idx])
                                st_im = max(cur_im, eps_f)
                                obj_state = []
                                for obj_name, nobjects, s0_o, s1_o, cm_all, sm_all in comp_init_means:
                                    if nobjects > 0:
                                        obj_state.append([obj_name, nobjects, s0_o, s1_o, cm_all[c_idx].copy(), sm_all[c_idx]])
                                    else:
                                        obj_state.append([obj_name, 0, s0_o, s1_o, None, None])

                                for step in range(1, ng + 1):
                                    prev_im = cur_im
                                    cur_im = float(img_means[step - 1, c_idx])
                                    gs = (prev_im - cur_im) * 100.0 / st_im
                                    feature = self.granularity_feature(step, image_name)
                                    measurements.add_image_measurement(feature, gs)
                                    for st_entry in obj_state:
                                        obj_name, nobjects, s0_o, s1_o, cm, sm = st_entry
                                        if nobjects > 0:
                                            nm = obj_means[step - 1, c_idx, s0_o:s1_o].copy()
                                            gss = (cm - nm) * 100.0 / sm
                                            st_entry[4] = nm
                                        else:
                                            gss = np.zeros((0,))
                                        measurements.add_measurement(obj_name, feature, gss)
                            return

        self._cp_accel_csr_cache = {}
        self._cp_accel_grid_cache = {}
        try:
            return orig_run(self, workspace)
        finally:
            self._cp_accel_csr_cache = {}
            self._cp_accel_grid_cache = {}

    def fast_run_on_image(self, workspace, image_name):
        im = workspace.image_set.get_image(image_name, must_be_grayscale=True)
        if im.dimensions != 2:
            record_fallback_warning(f"MeasureGranularity: fell back to stock CellProfiler on 3D image '{image_name}'")
            return orig_run_on_image(self, workspace, image_name)

        measurements = workspace.measurements
        orig_shape = im.pixel_data.shape
        H, W = int(orig_shape[0]), int(orig_shape[1])
        grid_cache = getattr(self, "_cp_accel_grid_cache", {})
        csr_cache = getattr(self, "_cp_accel_csr_cache", {})

        # 1. Downsample image and mask (cache mgrid across channels!)
        new_shape = np.array(orig_shape, dtype=float)
        if self.subsample_size.value < 1:
            new_shape = new_shape * self.subsample_size.value
            gkey = ("sub", H, W, float(self.subsample_size.value))
            if gkey not in grid_cache:
                i, j = np.mgrid[0 : new_shape[0], 0 : new_shape[1]].astype(float) / self.subsample_size.value
                grid_cache[gkey] = (i, j)
            i, j = grid_cache[gkey]
            pixels = scipy.ndimage.map_coordinates(im.pixel_data, (i, j), order=1)
            if not im.has_mask:
                mask = np.ones(pixels.shape, dtype=bool)
            else:
                mask = scipy.ndimage.map_coordinates(im.mask.astype(float), (i, j)) > 0.9
        else:
            pixels = im.pixel_data.copy()
            mask = im.mask.copy()

        # 2. Background tophat opening
        if self.image_sample_size.value < 1:
            back_shape = new_shape * self.image_sample_size.value
            bkey = ("back", float(new_shape[0]), float(new_shape[1]), float(self.image_sample_size.value))
            if bkey not in grid_cache:
                bi, bj = np.mgrid[0 : back_shape[0], 0 : back_shape[1]].astype(float) / self.image_sample_size.value
                ui, uj = np.mgrid[0 : new_shape[0], 0 : new_shape[1]].astype(float)
                ui *= float(back_shape[0] - 1) / float(new_shape[0] - 1)
                uj *= float(back_shape[1] - 1) / float(new_shape[1] - 1)
                grid_cache[bkey] = (bi, bj, ui, uj)
            bi, bj, ui, uj = grid_cache[bkey]
            back_pixels = scipy.ndimage.map_coordinates(pixels, (bi, bj), order=1)
            if not im.has_mask:
                back_mask = np.ones(back_pixels.shape, dtype=bool)
            else:
                back_mask = scipy.ndimage.map_coordinates(mask.astype(float), (bi, bj)) > 0.9
        else:
            back_pixels = pixels
            back_mask = mask
            back_shape = new_shape
            ui = uj = None

        radius = int(self.element_size.value)
        all_back_unmasked = bool(np.all(back_mask))
        if all_back_unmasked and back_pixels.dtype == np.float32 and radius >= 1:
            bp_f32 = np.ascontiguousarray(back_pixels, dtype=np.float32)
            dx_key = ("dx_table", radius)
            if dx_key not in grid_cache:
                grid_cache[dx_key] = np.array(
                    [int(math.floor(math.sqrt(radius * radius - dy * dy))) for dy in range(-radius, radius + 1)],
                    dtype=np.int32,
                )
            dx_tbl = grid_cache[dx_key]
            gpu_open = _call_gpu_safe("disk_open_f32", bp_f32, radius, dx_tbl)
            if gpu_open is not None:
                back_pixels = gpu_open
            else:
                bh, bw = int(bp_f32.shape[0]), int(bp_f32.shape[1])
                tmp_er = np.empty_like(bp_f32)
                tmp_di = np.empty_like(bp_f32)
                rc1 = lib.disk_rank_filter_f32(_as_ptr_f32(bp_f32), bh, bw, radius, _as_ptr_i32(dx_tbl), 0, _as_ptr_f32(tmp_er))
                rc2 = lib.disk_rank_filter_f32(_as_ptr_f32(tmp_er), bh, bw, radius, _as_ptr_i32(dx_tbl), 1, _as_ptr_f32(tmp_di)) if rc1 == 0 else rc1
                if rc1 == 0 and rc2 == 0:
                    back_pixels = tmp_di
                else:
                    selem = skimage.morphology.disk(radius, dtype=bool)
                    back_pixels = skimage.morphology.dilation(skimage.morphology.erosion(bp_f32, selem=selem), selem=selem)
        else:
            selem = skimage.morphology.disk(radius, dtype=bool)
            back_pixels_mask = np.zeros_like(back_pixels)
            back_pixels_mask[back_mask] = back_pixels[back_mask]
            back_pixels = skimage.morphology.erosion(back_pixels_mask, selem=selem)
            back_pixels_mask = np.zeros_like(back_pixels)
            back_pixels_mask[back_mask] = back_pixels[back_mask]
            back_pixels = skimage.morphology.dilation(back_pixels_mask, selem=selem)
        if self.image_sample_size.value < 1:
            back_pixels = scipy.ndimage.map_coordinates(back_pixels, (ui, uj), order=1)

        pixels_diff = pixels - back_pixels
        pixels_is_f32 = (pixels_diff.dtype == np.float32)
        if pixels_is_f32:
            pixels_f32 = np.ascontiguousarray(pixels_diff, dtype=np.float32)
            pixels_f32[pixels_f32 < 0.0] = 0.0
            pixels = pixels_f32.astype(np.float64)
        else:
            pixels_f32 = None
            pixels = np.ascontiguousarray(pixels_diff, dtype=np.float64)
            pixels[pixels < 0.0] = 0.0

        rec_h, rec_w = int(pixels.shape[0]), int(pixels.shape[1])

        # 3. Build / reuse per-compartment CSR bilinear-upsample-and-mean operator W_comp
        #    Note: object initial mean uses full-res im.pixel_data (exact CP 4.2.8 line 384).
        obj_records = []
        im_pd = np.ascontiguousarray(im.pixel_data)
        for obj_name in self.objects_list.value:
            obj_inst = workspace.object_set.get_objects(obj_name)
            raw_labels = obj_inst.segmented
            if self.show_window or obj_inst.volumetric or raw_labels.ndim != 2 or raw_labels.shape != (H, W):
                return orig_run_on_image(self, workspace, image_name)
            nobjects = int(np.max(raw_labels))
            if nobjects == 0:
                obj_records.append((obj_name, 0, None, None, None, None, None, None))
                continue

            if not im.has_mask:
                ckey = (obj_name, H, W, rec_h, rec_w, float(new_shape[0]), float(new_shape[1]), None)
                if ckey not in csr_cache:
                    lbl_i32 = np.ascontiguousarray(raw_labels, dtype=np.int32)
                    areas = np.bincount(lbl_i32.ravel(), minlength=nobjects + 1)[1 : nobjects + 1].astype(np.int32)
                    indptr = np.empty(nobjects + 1, dtype=np.int32)
                    c_nnz = ctypes.c_int64(0)
                    rc1 = lib.granularity_build_csr(
                        _as_ptr_i32(lbl_i32), H, W, rec_h, rec_w,
                        float(new_shape[0]), float(new_shape[1]), nobjects,
                        _as_ptr_i32(indptr), None, None, ctypes.byref(c_nnz),
                    )
                    if rc1 != 0:
                        return orig_run_on_image(self, workspace, image_name)
                    nnz = int(c_nnz.value)
                    indices = np.empty(max(nnz, 1), dtype=np.int32)
                    data = np.empty(max(nnz, 1), dtype=np.float64)
                    rc2 = lib.granularity_build_csr(
                        _as_ptr_i32(lbl_i32), H, W, rec_h, rec_w,
                        float(new_shape[0]), float(new_shape[1]), nobjects,
                        _as_ptr_i32(indptr), _as_ptr_i32(indices), _as_ptr_f64(data), ctypes.byref(c_nnz),
                    )
                    if rc2 != 0:
                        return orig_run_on_image(self, workspace, image_name)
                    csr_cache[ckey] = (lbl_i32, areas, indptr, indices, data)
                lbl_i32, areas, indptr, indices, data = csr_cache[ckey]
            else:
                lbl_i32 = np.ascontiguousarray(raw_labels, dtype=np.int32).copy()
                lbl_i32[~im.mask] = 0
                areas = np.bincount(lbl_i32.ravel(), minlength=nobjects + 1)[1 : nobjects + 1].astype(np.int32)
                indptr = np.empty(nobjects + 1, dtype=np.int32)
                c_nnz = ctypes.c_int64(0)
                rc1 = lib.granularity_build_csr(
                    _as_ptr_i32(lbl_i32), H, W, rec_h, rec_w,
                    float(new_shape[0]), float(new_shape[1]), nobjects,
                    _as_ptr_i32(indptr), None, None, ctypes.byref(c_nnz),
                )
                if rc1 != 0:
                    return orig_run_on_image(self, workspace, image_name)
                nnz = int(c_nnz.value)
                indices = np.empty(max(nnz, 1), dtype=np.int32)
                data = np.empty(max(nnz, 1), dtype=np.float64)
                rc2 = lib.granularity_build_csr(
                    _as_ptr_i32(lbl_i32), H, W, rec_h, rec_w,
                    float(new_shape[0]), float(new_shape[1]), nobjects,
                    _as_ptr_i32(indptr), _as_ptr_i32(indices), _as_ptr_f64(data), ctypes.byref(c_nnz),
                )
                if rc2 != 0:
                    return orig_run_on_image(self, workspace, image_name)

            # Fast exact initial per-object mean via bincount (matches scipy.ndimage.mean)
            sums = np.bincount(lbl_i32.ravel(), weights=im_pd.ravel(), minlength=nobjects + 1)[1 : nobjects + 1]
            with np.errstate(divide="ignore", invalid="ignore"):
                cur_mean = np.where(areas > 0, sums / areas, np.nan)
            start_mean = np.maximum(cur_mean, np.finfo(float).eps)
            obj_records.append([obj_name, nobjects, areas, indptr, indices, data, cur_mean, start_mean])

        # 4. 16-step granular spectrum: try full GPU-resident kernel first (0-ULP geodesic recon + CSR SpMV)
        ng = int(self.granular_spectrum_length.value)
        all_unmasked = bool(np.all(mask))
        startmean = float(np.mean(pixels)) if all_unmasked else float(np.mean(pixels[mask]))
        currentmean = startmean
        startmean = max(startmean, float(np.finfo(float).eps))
        statistics = [image_name]

        gpu_spec = None
        if _GPU_BACKEND is not None:
            # Stack all non-empty compartments' CSRs into one flat CSR (cached per FOV when unmasked)
            stack_key = ("__stacked_csr__", H, W, rec_h, rec_w, tuple(r[0] for r in obj_records)) if not im.has_mask else None
            if stack_key is not None and stack_key in csr_cache:
                total_obj, st_indptr, st_indices, st_data, st_areas, obj_slices = csr_cache[stack_key]
            else:
                obj_slices = []
                total_obj = 0
                ip_parts = [np.zeros(1, dtype=np.int32)]
                idx_parts = []
                dat_parts = []
                ar_parts = []
                nnz_off = 0
                for rec_entry in obj_records:
                    nobj = rec_entry[1]
                    obj_slices.append((total_obj, total_obj + nobj))
                    if nobj > 0:
                        areas_i, indptr_i, indices_i, data_i = rec_entry[2], rec_entry[3], rec_entry[4], rec_entry[5]
                        nnz_i = int(indptr_i[nobj])
                        ip_parts.append(indptr_i[1 : nobj + 1] + nnz_off)
                        if nnz_i > 0:
                            idx_parts.append(indices_i[:nnz_i])
                            dat_parts.append(data_i[:nnz_i])
                        ar_parts.append(areas_i)
                        nnz_off += nnz_i
                        total_obj += nobj
                st_indptr = np.ascontiguousarray(np.concatenate(ip_parts), dtype=np.int32)
                st_indices = np.ascontiguousarray(np.concatenate(idx_parts), dtype=np.int32) if idx_parts else np.zeros(1, dtype=np.int32)
                st_data = np.ascontiguousarray(np.concatenate(dat_parts), dtype=np.float64) if dat_parts else np.zeros(1, dtype=np.float64)
                st_areas = np.ascontiguousarray(np.concatenate(ar_parts), dtype=np.int32) if ar_parts else np.zeros(1, dtype=np.int32)
                if stack_key is not None:
                    csr_cache[stack_key] = (total_obj, st_indptr, st_indices, st_data, st_areas, obj_slices)

            mask_u8 = None if all_unmasked else np.ascontiguousarray(mask, dtype=np.uint8)
            pix_in = pixels_f32 if pixels_is_f32 else pixels
            gpu_spec = _call_gpu_safe(
                "granularity_spectrum",
                pix_in, mask_u8, ng, total_obj,
                st_indptr, st_indices, st_data, st_areas,
                pixels_is_f32,
            )

        if gpu_spec is not None:
            img_means, obj_means_all = gpu_spec
            for step in range(1, ng + 1):
                prevmean = currentmean
                currentmean = float(img_means[step - 1])
                gs = (prevmean - currentmean) * 100.0 / startmean
                statistics.append("%.2f" % gs)
                feature = self.granularity_feature(step, image_name)
                measurements.add_image_measurement(feature, gs)

                for rec_entry, (s0, s1) in zip(obj_records, obj_slices):
                    obj_name = rec_entry[0]
                    nobjects = rec_entry[1]
                    if nobjects > 0:
                        cur_mean, start_mean = rec_entry[6], rec_entry[7]
                        new_mean = obj_means_all[step - 1, s0:s1].copy()
                        gss = (cur_mean - new_mean) * 100.0 / start_mean
                        rec_entry[6] = new_mean
                    else:
                        gss = np.zeros((0,))
                    measurements.add_measurement(obj_name, feature, gss)
            return statistics

        ero = pixels.copy()
        if not all_unmasked:
            ero[~mask] = 0.0
        ero_next = np.empty_like(ero)
        rec = np.empty_like(ero)

        for step in range(1, ng + 1):
            prevmean = currentmean
            if not all_unmasked:
                ero_in = np.zeros_like(ero)
                ero_in[mask] = ero[mask]
            else:
                ero_in = ero
            lib.morph_erode_cross_f64(_as_ptr_f64(ero_in), rec_h, rec_w, _as_ptr_f64(ero_next))
            # Swap ero <- ero_next
            ero, ero_next = ero_next, ero
            rc = lib.morph_reconstruct_cross_f64(_as_ptr_f64(ero), _as_ptr_f64(pixels), rec_h, rec_w, _as_ptr_f64(rec))
            if rc != 0:
                return orig_run_on_image(self, workspace, image_name)

            currentmean = float(np.mean(rec)) if all_unmasked else float(np.mean(rec[mask]))
            gs = (prevmean - currentmean) * 100.0 / startmean
            statistics.append("%.2f" % gs)
            feature = self.granularity_feature(step, image_name)
            measurements.add_image_measurement(feature, gs)

            for rec_entry in obj_records:
                obj_name = rec_entry[0]
                nobjects = rec_entry[1]
                if nobjects > 0:
                    areas, indptr, indices, data, cur_mean, start_mean = rec_entry[2:]
                    new_mean = np.empty(nobjects, dtype=np.float64)
                    lib.granularity_csr_matvec_f64(
                        nobjects,
                        _as_ptr_i32(indptr),
                        _as_ptr_i32(indices),
                        _as_ptr_f64(data),
                        _as_ptr_f64(rec),
                        _as_ptr_i32(areas),
                        _as_ptr_f64(new_mean),
                    )
                    gss = (cur_mean - new_mean) * 100.0 / start_mean
                    rec_entry[6] = new_mean
                else:
                    gss = np.zeros((0,))
                measurements.add_measurement(obj_name, feature, gss)

        return statistics

    mg.MeasureGranularity.run = fast_run
    mg.MeasureGranularity.run_on_image_setting = fast_run_on_image


# ---------------------------------------------------------------------------
# Patch 5: MeasureTexture (exact sparse-nonzero Haralick across all scales)
# ---------------------------------------------------------------------------
def _patch_measure_texture(lib: ctypes.CDLL) -> None:
    import cellprofiler.modules.measuretexture as mt
    from cellprofiler_core.utilities.core.object import size_similarly

    orig_run = mt.MeasureTexture.run

    def fast_run(self, workspace):
        if workspace.pipeline.volumetric():
            record_fallback_warning("MeasureTexture: fell back to stock CellProfiler on 3D volumetric pipeline")
            return orig_run(self, workspace)

        gray_levels = int(self.gray_levels.value)
        if gray_levels < 1 or gray_levels > 256:
            record_fallback_warning(f"MeasureTexture: fell back to stock CellProfiler for gray_levels={gray_levels}")
            return orig_run(self, workspace)
        for image_name in self.images_list.value:
            im_chk = workspace.image_set.get_image(image_name, must_be_grayscale=True)
            if im_chk.volumetric or im_chk.pixel_data.ndim != 2 or im_chk.has_mask:
                reason = "masked image" if im_chk.has_mask else "3D volumetric image"
                record_fallback_warning(f"MeasureTexture: fell back to stock CellProfiler on {reason} '{image_name}'")
                return orig_run(self, workspace)

        workspace.display_data.col_labels = ["Image", "Object", "Measurement", "Scale", "Value"]
        statistics = []
        scales = np.array([int(sg.scale.value) for sg in self.scale_groups], dtype=np.int32)
        n_scales = int(scales.size)
        wants_img = self.wants_image_measurements()
        wants_obj = self.wants_object_measurements()

        # Precompute object metadata + foreground CSR once per compartment (eliminates 27/30 full-image scans!)
        obj_meta = {}
        if wants_obj:
            for obj_name in self.objects_list.value:
                objects = workspace.get_objects(obj_name)
                if objects.volumetric or objects.segmented.ndim != 2:
                    return orig_run(self, workspace)
                labels = np.ascontiguousarray(objects.segmented, dtype=np.int32)
                H_l, W_l = labels.shape
                tmp_u = np.empty(262145, dtype=np.int32)
                nu = int(lib.unique_pos_labels_i32(_as_ptr_i32(labels), int(labels.size), _as_ptr_i32(tmp_u), 262145))
                if nu >= 0 and nu <= 262144:
                    unique_labels = np.ascontiguousarray(tmp_u[:nu], dtype=np.int32)
                else:
                    unique_labels = np.unique(labels)
                    if unique_labels.size > 0 and unique_labels[0] == 0:
                        unique_labels = unique_labels[1:]
                    unique_labels = np.ascontiguousarray(unique_labels, dtype=np.int32)
                max_lbl = int(unique_labels[-1]) if unique_labels.size > 0 else 0
                obj_off_c = None
                px_r_c = None
                px_c_c = None
                if unique_labels.size > 0:
                    obj_off_c = np.empty(unique_labels.size + 1, dtype=np.int32)
                    tot_fg = int(
                        lib.haralick_build_obj_csr_2d(
                            _as_ptr_i32(labels), H_l, W_l, max_lbl,
                            _as_ptr_i32(unique_labels), int(unique_labels.size),
                            _as_ptr_i32(obj_off_c), None, None,
                        )
                    )
                    if tot_fg >= 0:
                        px_r_c = np.empty(max(tot_fg, 1), dtype=np.int32)
                        px_c_c = np.empty(max(tot_fg, 1), dtype=np.int32)
                        rc_csr = int(
                            lib.haralick_build_obj_csr_2d(
                                _as_ptr_i32(labels), H_l, W_l, max_lbl,
                                _as_ptr_i32(unique_labels), int(unique_labels.size),
                                _as_ptr_i32(obj_off_c), _as_ptr_i32(px_r_c), _as_ptr_i32(px_c_c),
                            )
                        )
                        if rc_csr < 0:
                            obj_off_c = None
                    else:
                        obj_off_c = None
                obj_meta[obj_name] = (objects, labels, unique_labels, max_lbl, obj_off_c, px_r_c, px_c_c)

        for image_name in self.images_list.value:
            image = workspace.image_set.get_image(image_name, must_be_grayscale=True)
            img_u8_full = skimage.util.img_as_ubyte(image.pixel_data)
            if gray_levels != 256:
                img_u8_full = skimage.exposure.rescale_intensity(
                    img_u8_full, in_range=(0, 255), out_range=(0, gray_levels - 1)
                ).astype(np.uint8)
            img_u8_full = np.ascontiguousarray(img_u8_full, dtype=np.uint8)

            if wants_img:
                H, W = img_u8_full.shape
                img_feats = None
                # GPU counts the co-occurrence matrices; features always come from the container's C99
                # code (same libm as CPU mode), so GPU and CPU results are bit-identical.
                gpu_glcm = _call_gpu_safe("haralick_image_glcm_u8", img_u8_full, scales)
                if gpu_glcm is not None:
                    cmats, glcm_maxv = gpu_glcm
                    cmats = np.ascontiguousarray(cmats, dtype=np.int32)
                    feats_buf = np.empty((n_scales, 4, 13), dtype=np.float64)
                    if lib.haralick_image_feats_from_directed_cmats(
                        _as_ptr_i32(cmats), int(cmats.shape[0]), int(glcm_maxv), _as_ptr_f64(feats_buf)
                    ) == 0:
                        img_feats = feats_buf
                if img_feats is None:
                    img_feats = np.empty((n_scales, 4, 13), dtype=np.float64)
                    rc = lib.haralick_image_2d_u8(
                        _as_ptr_u8(img_u8_full), H, W, _as_ptr_i32(scales), n_scales, _as_ptr_f64(img_feats)
                    )
                    if rc != 0:
                        return orig_run(self, workspace)
                for si, scale in enumerate(scales):
                    for direction in range(4):
                        scale_str = "{:d}_{:02d}".format(int(scale), direction)
                        for fi_idx, feature_name in enumerate(mt.F_HARALICK):
                            val = float(img_feats[si, direction, fi_idx])
                            if not math.isfinite(val):
                                val = 0.0
                            feature = "{}_{}_{}_{}_{}".format(
                                mt.TEXTURE, feature_name, image_name, scale_str, str(gray_levels)
                            )
                            workspace.measurements.add_image_measurement(feature, val)

            if wants_obj:
                for obj_name in self.objects_list.value:
                    objects, labels, unique_labels, max_lbl, obj_off_c, px_r_c, px_c_c = obj_meta[obj_name]
                    n_unique = int(unique_labels.size)
                    if n_unique == 0:
                        for scale in scales:
                            for direction in range(4):
                                scale_str = "{:d}_{:02d}".format(int(scale), direction)
                                for feature_name in mt.F_HARALICK:
                                    workspace.add_measurement(
                                        obj_name,
                                        "{}_{}_{}_{}_{}".format(
                                            mt.TEXTURE, feature_name, image_name, scale_str, str(gray_levels)
                                        ),
                                        np.zeros((0,)),
                                    )
                        continue

                    if (not image.has_mask) and image.pixel_data.shape == labels.shape:
                        obj_u8 = img_u8_full
                    else:
                        try:
                            mask = image.mask if image.has_mask else np.ones_like(image.pixel_data, dtype=bool)
                            pd_crop = objects.crop_image_similarly(image.pixel_data).copy()
                        except ValueError:
                            pd_crop, m1 = size_similarly(labels, image.pixel_data)
                            pd_crop = pd_crop.copy()
                            if np.any(~m1):
                                if image.has_mask:
                                    mask, m2 = size_similarly(labels, image.mask)
                                    mask = mask.copy()
                                    mask[~m2] = False
                                else:
                                    mask = m1
                            else:
                                mask = image.mask if image.has_mask else np.ones_like(pd_crop, dtype=bool)
                        pd_crop[~mask] = 0
                        obj_u8 = skimage.util.img_as_ubyte(pd_crop)
                        if gray_levels != 256:
                            obj_u8 = skimage.exposure.rescale_intensity(
                                obj_u8, in_range=(0, 255), out_range=(0, gray_levels - 1)
                            ).astype(np.uint8)
                        obj_u8 = np.ascontiguousarray(obj_u8, dtype=np.uint8)

                    H, W = labels.shape
                    obj_feats = np.empty((n_scales, 4, 13, n_unique), dtype=np.float64)
                    if obj_off_c is not None and px_r_c is not None and px_c_c is not None:
                        rc = lib.haralick_objects_csr_2d_u8(
                            _as_ptr_u8(obj_u8), _as_ptr_i32(labels), H, W,
                            _as_ptr_i32(unique_labels), n_unique,
                            _as_ptr_i32(obj_off_c), _as_ptr_i32(px_r_c), _as_ptr_i32(px_c_c),
                            _as_ptr_i32(scales), n_scales, _as_ptr_f64(obj_feats),
                        )
                    else:
                        rc = lib.haralick_objects_2d_u8(
                            _as_ptr_u8(obj_u8), _as_ptr_i32(labels), H, W,
                            max_lbl, _as_ptr_i32(unique_labels), n_unique,
                            _as_ptr_i32(scales), n_scales, _as_ptr_f64(obj_feats),
                        )
                    if rc != 0:
                        return orig_run(self, workspace)

                    for si, scale in enumerate(scales):
                        for direction in range(4):
                            scale_str = "{:d}_{:02d}".format(int(scale), direction)
                            for fi_idx, feature_name in enumerate(mt.F_HARALICK):
                                arr = obj_feats[si, direction, fi_idx].copy()
                                arr[~np.isfinite(arr)] = 0.0
                                workspace.add_measurement(
                                    obj_name,
                                    "{}_{}_{}_{}_{}".format(
                                        mt.TEXTURE, feature_name, image_name, scale_str, str(gray_levels)
                                    ),
                                    arr,
                                )

        if self.show_window:
            workspace.display_data.statistics = statistics

    mt.MeasureTexture.run = fast_run


# ---------------------------------------------------------------------------
# Patch 6: centrosome.zernike.zernike (fused zero-malloc C / Blackwell GPU 0)
# ---------------------------------------------------------------------------
def _patch_zernike(lib: ctypes.CDLL) -> None:
    import centrosome.zernike as cz
    from centrosome.cpmorphology import minimum_enclosing_circle

    orig_zernike = cz.zernike

    def fast_zernike(zernike_indexes, labels, indexes):
        if labels.ndim != 2:
            return orig_zernike(zernike_indexes, labels, indexes)
        idx_arr = np.asarray(indexes, dtype=np.int32)
        n_obj = int(idx_arr.size)
        z_idx = np.asarray(zernike_indexes, dtype=np.int32)
        n_z = int(z_idx.shape[0])
        if n_obj == 0 or n_z == 0:
            return np.zeros((n_obj, n_z), dtype=np.float64)

        max_lbl = int(np.max(idx_arr))
        rev_idx = np.full(max_lbl + 1, -1, dtype=np.int32)
        rev_idx[idx_arr] = np.arange(n_obj, dtype=np.int32)

        centers, radii = minimum_enclosing_circle(labels, idx_arr)
        centers_c = np.ascontiguousarray(centers, dtype=np.float64)
        radii_c = np.ascontiguousarray(radii, dtype=np.float64)
        lut = np.ascontiguousarray(cz.construct_zernike_lookuptable(z_idx), dtype=np.float64)
        zn = np.ascontiguousarray(z_idx[:, 0], dtype=np.int32)
        zm = np.ascontiguousarray(z_idx[:, 1], dtype=np.int32)
        labels_c = np.ascontiguousarray(labels, dtype=np.int32)

        gpu_res = _call_gpu_safe("zernike_score_2d", labels_c, rev_idx, centers_c, radii_c, zn, zm, lut)
        if gpu_res is not None:
            return gpu_res

        H, W = labels_c.shape
        out_scores = np.empty((n_obj, n_z), dtype=np.float64)
        rc = lib.zernike_score_2d(
            _as_ptr_i32(labels_c), H, W,
            _as_ptr_i32(rev_idx), max_lbl,
            _as_ptr_f64(centers_c), _as_ptr_f64(radii_c), n_obj,
            _as_ptr_i32(zn), _as_ptr_i32(zm),
            _as_ptr_f64(lut), int(lut.shape[1]), n_z,
            _as_ptr_f64(out_scores),
        )
        if rc != 0:
            return orig_zernike(zernike_indexes, labels, indexes)
        return out_scores

    cz.zernike = fast_zernike


# ---------------------------------------------------------------------------
# Patch 7: MeasureObjectIntensity (precomputed per-compartment CSR + fused C)
# ---------------------------------------------------------------------------
def _patch_measure_object_intensity(lib: ctypes.CDLL) -> None:
    import centrosome.cpmorphology
    import scipy.ndimage
    import cellprofiler.modules.measureobjectintensity as moi

    orig_run = moi.MeasureObjectIntensity.run

    def fast_run(self, workspace):
        if self.show_window or len(self.images_list.value) == 0 or len(self.objects_list.value) == 0:
            return orig_run(self, workspace)

        # Verify all images are 2D unmasked and all objects are non-overlapping 2D
        images = {}
        for image_name in self.images_list.value:
            im = workspace.image_set.get_image(image_name, must_be_grayscale=True)
            if im.dimensions != 2 or im.has_mask or im.pixel_data.ndim != 2:
                reason = "masked image" if im.has_mask else "3D volumetric image"
                record_fallback_warning(f"MeasureObjectIntensity: fell back to stock CellProfiler on {reason} '{image_name}'")
                return orig_run(self, workspace)
            images[image_name] = im

        obj_csrs = {}
        for obj_name in self.objects_list.value:
            if obj_name not in workspace.object_set.object_names:
                return orig_run(self, workspace)
            objects = workspace.object_set.get_objects(obj_name)
            if objects.overlapping():
                return orig_run(self, workspace)
            labels = objects.segmented
            if labels.ndim != 2:
                return orig_run(self, workspace)
            nobjects = int(objects.count)
            # Check all images match labels.shape (standard Cell Painting)
            for im in images.values():
                if im.pixel_data.shape != labels.shape:
                    return orig_run(self, workspace)
            if nobjects == 0:
                obj_csrs[obj_name] = (0, labels.shape[1], None, None, None, None, None)
                continue
            lbl_c = np.ascontiguousarray(labels, dtype=np.int32)
            H, W = lbl_c.shape
            o_indptr = np.empty(nobjects + 1, dtype=np.int32)
            e_indptr = np.empty(nobjects + 1, dtype=np.int32)
            totals = np.empty(2, dtype=np.int64)
            rc1 = lib.build_object_pixel_csr(
                _as_ptr_i32(lbl_c), H, W, nobjects,
                _as_ptr_i32(o_indptr), None, _as_ptr_i32(e_indptr), None, _as_ptr_i64(totals),
            )
            if rc1 != 0:
                return orig_run(self, workspace)
            o_pix = np.empty(max(int(totals[0]), 1), dtype=np.int32)
            e_pix = np.empty(max(int(totals[1]), 1), dtype=np.int32)
            rc2 = lib.build_object_pixel_csr(
                _as_ptr_i32(lbl_c), H, W, nobjects,
                _as_ptr_i32(o_indptr), _as_ptr_i32(o_pix),
                _as_ptr_i32(e_indptr), _as_ptr_i32(e_pix), _as_ptr_i64(totals),
            )
            if rc2 != 0:
                return orig_run(self, workspace)
            obj_csrs[obj_name] = (nobjects, W, lbl_c, o_indptr, o_pix, e_indptr, e_pix)

        m = workspace.measurements
        feature_slots = (
            (moi.INTENSITY, moi.INTEGRATED_INTENSITY, 0),
            (moi.INTENSITY, moi.MEAN_INTENSITY, 1),
            (moi.INTENSITY, moi.STD_INTENSITY, 2),
            (moi.INTENSITY, moi.MIN_INTENSITY, 3),
            (moi.INTENSITY, moi.MAX_INTENSITY, 4),
            (moi.INTENSITY, moi.INTEGRATED_INTENSITY_EDGE, 5),
            (moi.INTENSITY, moi.MEAN_INTENSITY_EDGE, 6),
            (moi.INTENSITY, moi.STD_INTENSITY_EDGE, 7),
            (moi.INTENSITY, moi.MIN_INTENSITY_EDGE, 8),
            (moi.INTENSITY, moi.MAX_INTENSITY_EDGE, 9),
            (moi.INTENSITY, moi.MASS_DISPLACEMENT, 10),
            (moi.INTENSITY, moi.LOWER_QUARTILE_INTENSITY, 11),
            (moi.INTENSITY, moi.MEDIAN_INTENSITY, 12),
            (moi.INTENSITY, moi.MAD_INTENSITY, 13),
            (moi.INTENSITY, moi.UPPER_QUARTILE_INTENSITY, 14),
            (moi.C_LOCATION, moi.LOC_CMI_X, 15),
            (moi.C_LOCATION, moi.LOC_CMI_Y, 16),
            (moi.C_LOCATION, moi.LOC_CMI_Z, -1),
            (moi.C_LOCATION, moi.LOC_MAX_X, 17),
            (moi.C_LOCATION, moi.LOC_MAX_Y, 18),
            (moi.C_LOCATION, moi.LOC_MAX_Z, -1),
        )

        for image_name, im in images.items():
            px = np.ascontiguousarray(im.pixel_data)
            is_f32 = px.dtype == np.float32
            if not is_f32:
                px = np.ascontiguousarray(px, dtype=np.float64)
            for obj_name in self.objects_list.value:
                nobjects, W, lbl_c, o_indptr, o_pix, e_indptr, e_pix = obj_csrs[obj_name]
                if nobjects == 0:
                    zeros = np.zeros((0,), dtype=np.float64)
                    for cat, fname, _ in feature_slots:
                        m.add_measurement(obj_name, "{}_{}_{}".format(cat, fname, image_name), zeros)
                    continue
                out_mat = np.empty((19, nobjects), dtype=np.float64)
                if is_f32:
                    rc = lib.measure_object_intensity_2d_f32(
                        _as_ptr_f32(px), W, nobjects,
                        _as_ptr_i32(o_indptr), _as_ptr_i32(o_pix),
                        _as_ptr_i32(e_indptr), _as_ptr_i32(e_pix),
                        _as_ptr_f64(out_mat),
                    )
                else:
                    rc = lib.measure_object_intensity_2d_f64(
                        _as_ptr_f64(px), W, nobjects,
                        _as_ptr_i32(o_indptr), _as_ptr_i32(o_pix),
                        _as_ptr_i32(e_indptr), _as_ptr_i32(e_pix),
                        _as_ptr_f64(out_mat),
                    )
                if rc < 0:
                    return orig_run(self, workspace)
                if rc == 1 and lbl_c is not None:
                    # Match scipy.ndimage.maximum_position unstable intro-quicksort tie-breaking 0-ULP bit-exact
                    raw_px = im.pixel_data
                    lmask = (lbl_c > (0 & np.isfinite(raw_px)))
                    if np.any(lmask):
                        present = np.bincount(lbl_c[lmask], minlength=nobjects + 1)[1 : nobjects + 1] > 0
                        if np.any(present):
                            lindexes = np.arange(1, nobjects + 1, dtype=np.int32)[present]
                            mpos = np.asarray(
                                centrosome.cpmorphology.fixup_scipy_ndimage_result(
                                    scipy.ndimage.maximum_position(raw_px[lmask], lbl_c[lmask], lindexes)
                                ),
                                dtype=np.intp,
                            ).reshape(-1)
                            ys, xs = np.nonzero(lmask)
                            out_mat[17, lindexes - 1] = xs[mpos]
                            out_mat[18, lindexes - 1] = ys[mpos]
                zeros_n = np.zeros((nobjects,), dtype=np.float64)
                for cat, fname, slot in feature_slots:
                    arr = zeros_n.copy() if slot < 0 else out_mat[slot].copy()
                    m.add_measurement(obj_name, "{}_{}_{}".format(cat, fname, image_name), arr)

    moi.MeasureObjectIntensity.run = fast_run


# ---------------------------------------------------------------------------
# Patch 8: MeasureObjectIntensityDistribution (cached geometry + fused C accum;
#          preserves Trap #5 centrosome EDT + maximum_position_of_labels exactly!)
# ---------------------------------------------------------------------------
def _patch_measure_intensity_distribution(lib: ctypes.CDLL) -> None:
    import centrosome.cpmorphology
    import centrosome.propagate
    import cellprofiler.modules.measureobjectintensitydistribution as moid
    from cellprofiler_core.utilities.core.object import crop_labels_and_image, size_similarly

    orig_do_measurements = moid.MeasureObjectIntensityDistribution.do_measurements

    def fast_do_measurements(
        self,
        workspace,
        image_name,
        object_name,
        center_object_name,
        center_choice,
        bin_count_settings,
        dd,
    ):
        if len(self.heatmaps) > 0 or self.show_window:
            return orig_do_measurements(
                self, workspace, image_name, object_name, center_object_name, center_choice, bin_count_settings, dd
            )

        bin_count = int(bin_count_settings.bin_count.value)
        wants_scaled = bool(bin_count_settings.wants_scaled.value)
        maximum_radius = float(bin_count_settings.maximum_radius.value)

        image = workspace.image_set.get_image(image_name, must_be_grayscale=True)
        objects = workspace.object_set.get_objects(object_name)
        if image.volumetric or image.has_mask or image.pixel_data.ndim != 2 or objects.volumetric:
            reason = "masked image" if image.has_mask else "3D volumetric input"
            record_fallback_warning(f"MeasureObjectIntensityDistribution: fell back to stock CellProfiler on {reason} '{image_name}'")
            return orig_do_measurements(
                self, workspace, image_name, object_name, center_object_name, center_choice, bin_count_settings, dd
            )
        if center_object_name is not None:
            c_obj_chk = workspace.object_set.get_objects(center_object_name)
            if c_obj_chk.volumetric or c_obj_chk.segmented.ndim != 2:
                return orig_do_measurements(
                    self, workspace, image_name, object_name, center_object_name, center_choice, bin_count_settings, dd
                )
        labels, pixel_data = crop_labels_and_image(objects.segmented, image.pixel_data)
        if labels.ndim != 2 or pixel_data.ndim != 2:
            return orig_do_measurements(
                self, workspace, image_name, object_name, center_object_name, center_choice, bin_count_settings, dd
            )

        nobjects = int(np.max(objects.segmented))
        measurements = workspace.measurements
        if nobjects == 0:
            for bin_index in range(1, bin_count + 1):
                for feature in (moid.F_FRAC_AT_D, moid.F_MEAN_FRAC, moid.F_RADIAL_CV):
                    feature_name = (feature + moid.FF_GENERIC) % (image_name, bin_index, bin_count)
                    measurements.add_measurement(object_name, "_".join([moid.M_CATEGORY, feature_name]), np.zeros(0))
                    if not wants_scaled:
                        measurement_name = "_".join([moid.M_CATEGORY, feature, image_name, moid.FF_OVERFLOW])
                        measurements.add_measurement(object_name, measurement_name, np.zeros(0))
            return [(image_name, object_name, "no objects", "-", "-", "-", "-")]

        # Cache full geometry (including Trap #5 bit-exact centrosome EDT + center tie-breaking)
        geom_key = (
            "__cp_accel_geom__",
            object_name,
            center_object_name,
            center_choice,
            bin_count,
            wants_scaled,
            maximum_radius,
            labels.shape,
        )
        if geom_key not in dd:
            base_name = object_name if center_object_name is None else "{}_{}".format(object_name, center_object_name)
            H, W = labels.shape
            if base_name in dd:
                normalized_distance, cl_i32, ic_f64, jc_f64, good_mask_u8 = dd[base_name]
            else:
                # Exact stock CP 4.2.8 EDT + center selection + propagation (Trap #5 100% preserved)
                # Fast C99 8-connected proper graph coloring (computed ONCE, 0-ULP invariant for EDT & propagate)
                lbl_i32 = np.ascontiguousarray(labels, dtype=np.int32)
                colors_i32 = np.empty((H, W), dtype=np.int32)
                c_max_col = ctypes.c_int32(0)
                rc_col = lib.color_labels_2d_i32(
                    _as_ptr_i32(lbl_i32), H, W, nobjects, _as_ptr_i32(colors_i32), ctypes.byref(c_max_col)
                )
                if rc_col != 0:
                    colors_i32 = np.ascontiguousarray(centrosome.cpmorphology.color_labels(labels), dtype=np.int32)
                    ncolors = int(np.max(colors_i32))
                else:
                    ncolors = int(c_max_col.value)
                if ncolors == 0:
                    d_to_edge = np.zeros(labels.shape, dtype=np.float64)
                else:
                    d_to_edge = _call_gpu_safe("edt_2d_colors_f64", colors_i32, ncolors)
                    if d_to_edge is None:
                        d_to_edge = np.zeros(labels.shape, dtype=np.float64)
                        for ci in range(1, ncolors + 1):
                            cm = colors_i32 == ci
                            d_to_edge[cm] = scipy.ndimage.distance_transform_edt(cm)[cm]
                colors = colors_i32
                if center_object_name is not None:
                    center_objects = workspace.object_set.get_objects(center_object_name)
                    center_labels, _ = size_similarly(labels, center_objects.segmented)
                    pixel_counts = centrosome.cpmorphology.fixup_scipy_ndimage_result(
                        scipy.ndimage.sum(
                            np.ones(center_labels.shape),
                            center_labels,
                            np.arange(1, np.max(center_labels) + 1, dtype=np.int32),
                        )
                    )
                    good = pixel_counts > 0
                    ic, jc = (centrosome.cpmorphology.centers_of_labels(center_labels) + 0.5).astype(int)
                    ig, jg = ic[good], jc[good]
                    lg = np.arange(1, len(ic) + 1)[good]
                    if center_choice == moid.C_CENTERS_OF_OTHER:
                        center_labels = np.zeros(center_labels.shape, dtype=np.int32)
                        center_labels[ig, jg] = lg
                    cl_c = np.empty((H, W), dtype=np.int32)
                    d_c = np.empty((H, W), dtype=np.float64)
                    cl_seed = np.ascontiguousarray(center_labels, dtype=np.int32)
                    m_u8 = np.ascontiguousarray(labels != 0, dtype=np.uint8)
                    rc_p = lib.propagate_zero_mask_2d(
                        _as_ptr_i32(cl_seed), _as_ptr_u8(m_u8), H, W, _as_ptr_i32(cl_c), _as_ptr_f64(d_c)
                    )
                    if rc_p == 0:
                        cl, d_from_center = cl_c, d_c
                    else:
                        cl, d_from_center = centrosome.propagate.propagate(
                            np.zeros(center_labels.shape), center_labels, labels != 0, 1
                        )
                    cl[labels == 0] = 0
                    missing_mask = (labels != 0) & (cl == 0)
                    missing_labels = np.unique(labels[missing_mask])
                    if len(missing_labels):
                        all_centers = centrosome.cpmorphology.centers_of_labels(labels)
                        mic, mjc = all_centers[:, missing_labels - 1]
                        di = mic[:, np.newaxis] - ig[np.newaxis, :]
                        dj = mjc[:, np.newaxis] - jg[np.newaxis, :]
                        missing_best = lg[np.argsort(di * di + dj * dj)[:, 0]]
                        best = np.zeros(np.max(labels) + 1, int)
                        best[missing_labels] = missing_best
                        cl[missing_mask] = best[labels[missing_mask]]
                        iii, jjj = np.mgrid[0 : labels.shape[0], 0 : labels.shape[1]]
                        di = iii[missing_mask] - ic[cl[missing_mask] - 1]
                        dj = jjj[missing_mask] - jc[cl[missing_mask] - 1]
                        d_from_center[missing_mask] = np.sqrt(di * di + dj * dj)
                else:
                    ic, jc = centrosome.cpmorphology.maximum_position_of_labels(d_to_edge, labels, objects.indices)
                    center_labels = np.zeros(labels.shape, dtype=np.int32)
                    center_labels[ic, jc] = lbl_i32[ic, jc]
                    cl_c = np.empty((H, W), dtype=np.int32)
                    d_c = np.empty((H, W), dtype=np.float64)
                    rc_p = lib.propagate_zero_within_labels_2d(
                        _as_ptr_i32(lbl_i32), _as_ptr_i32(center_labels), H, W,
                        _as_ptr_i32(cl_c), _as_ptr_f64(d_c),
                    )
                    if rc_p == 0:
                        cl, d_from_center = cl_c, d_c
                    else:
                        d_from_center = np.zeros(labels.shape)
                        cl = np.zeros(labels.shape, int)
                        for color in range(1, ncolors + 1):
                            cmask = colors == color
                            l_prop, d_prop = centrosome.propagate.propagate(
                                np.zeros(center_labels.shape), center_labels, cmask, 1
                            )
                            d_from_center[cmask] = d_prop[cmask]
                            cl[cmask] = l_prop[cmask]

                good_mask = cl > 0
                if center_choice == moid.C_EDGES_OF_OTHER:
                    good_mask = good_mask & (center_labels == 0)
                normalized_distance = np.zeros(labels.shape, dtype=np.float64)
                if wants_scaled:
                    total_distance = d_from_center + d_to_edge
                    normalized_distance[good_mask] = d_from_center[good_mask] / (total_distance[good_mask] + 0.001)
                else:
                    normalized_distance[good_mask] = d_from_center[good_mask] / maximum_radius
                cl_i32 = np.ascontiguousarray(cl, dtype=np.int32)
                ic_f64 = np.ascontiguousarray(ic, dtype=np.float64)
                jc_f64 = np.ascontiguousarray(jc, dtype=np.float64)
                good_mask_u8 = np.ascontiguousarray(good_mask, dtype=np.uint8)
                dd[base_name] = [normalized_distance, cl_i32, ic_f64, jc_f64, good_mask_u8]

            lbl_i32_g = np.ascontiguousarray(labels, dtype=np.int32)
            n_good = int(
                lib.radial_geom_extract_2d(
                    _as_ptr_i32(lbl_i32_g), _as_ptr_i32(cl_i32),
                    _as_ptr_f64(ic_f64), _as_ptr_f64(jc_f64),
                    _as_ptr_f64(normalized_distance), _as_ptr_u8(good_mask_u8),
                    H, W, bin_count, None, None, None, None,
                )
            )
            good_pix_idx = np.empty(n_good, dtype=np.int32)
            good_obj_idx = np.empty(n_good, dtype=np.int32)
            good_bin = np.empty(n_good, dtype=np.int32)
            good_wedge = np.empty(n_good, dtype=np.int32)
            if n_good > 0:
                lib.radial_geom_extract_2d(
                    _as_ptr_i32(lbl_i32_g), _as_ptr_i32(cl_i32),
                    _as_ptr_f64(ic_f64), _as_ptr_f64(jc_f64),
                    _as_ptr_f64(normalized_distance), _as_ptr_u8(good_mask_u8),
                    H, W, bin_count,
                    _as_ptr_i32(good_pix_idx), _as_ptr_i32(good_obj_idx),
                    _as_ptr_i32(good_bin), _as_ptr_i32(good_wedge),
                )

            n_bins_tot = bin_count + 1
            # Precompute image-independent bin & wedge counts once!
            ones_f64 = np.ones(H * W, dtype=np.float64)
            num_at_dist = np.empty((nobjects, n_bins_tot), dtype=np.float64)
            wedge_cnt = np.empty((n_bins_tot, nobjects, 8), dtype=np.float64)
            lib.radial_dist_accum_f64(
                _as_ptr_f64(ones_f64),
                _as_ptr_i32(good_pix_idx),
                _as_ptr_i32(good_obj_idx),
                _as_ptr_i32(good_bin),
                _as_ptr_i32(good_wedge),
                int(good_pix_idx.size),
                nobjects,
                n_bins_tot,
                _as_ptr_f64(num_at_dist),
                _as_ptr_f64(wedge_cnt),
            )
            sum_cnt_by_obj = np.sum(num_at_dist, axis=1, keepdims=True)
            with np.errstate(divide="ignore", invalid="ignore"):
                fraction_at_bin = num_at_dist / sum_cnt_by_obj
            wedge_zero_mask = wedge_cnt == 0
            wedge_nonempty_cnt = np.sum(~wedge_zero_mask, axis=2)  # shape (n_bins_tot, nobjects)
            dd[geom_key] = (
                good_pix_idx,
                good_obj_idx,
                good_bin,
                good_wedge,
                fraction_at_bin,
                wedge_cnt,
                wedge_zero_mask,
                wedge_nonempty_cnt,
            )

        (
            good_pix_idx,
            good_obj_idx,
            good_bin,
            good_wedge,
            fraction_at_bin,
            wedge_cnt,
            wedge_zero_mask,
            wedge_nonempty_cnt,
        ) = dd[geom_key]

        n_bins_tot = bin_count + 1
        px = np.ascontiguousarray(pixel_data)
        # Match stock scipy.sparse.coo_matrix.toarray() native dtype & sequential raster order:
        # float32 pixel_data accumulates in float32 (zero FP64 atomicAdd drift / 0-ULP vs stock).
        if px.dtype == np.float32:
            histogram = np.empty((nobjects, n_bins_tot), dtype=np.float32)
            radial_values = np.empty((n_bins_tot, nobjects, 8), dtype=np.float32)
            lib.radial_dist_accum_f32(
                _as_ptr_f32(px),
                _as_ptr_i32(good_pix_idx),
                _as_ptr_i32(good_obj_idx),
                _as_ptr_i32(good_bin),
                _as_ptr_i32(good_wedge),
                int(good_pix_idx.size),
                nobjects,
                n_bins_tot,
                _as_ptr_f32(histogram),
                _as_ptr_f32(radial_values),
            )
        else:
            histogram = np.empty((nobjects, n_bins_tot), dtype=np.float64)
            radial_values = np.empty((n_bins_tot, nobjects, 8), dtype=np.float64)
            px64 = np.ascontiguousarray(px, dtype=np.float64)
            lib.radial_dist_accum_f64(
                _as_ptr_f64(px64),
                _as_ptr_i32(good_pix_idx),
                _as_ptr_i32(good_obj_idx),
                _as_ptr_i32(good_bin),
                _as_ptr_i32(good_wedge),
                int(good_pix_idx.size),
                nobjects,
                n_bins_tot,
                _as_ptr_f64(histogram),
                _as_ptr_f64(radial_values),
            )

        sum_by_obj = np.sum(histogram, axis=1, keepdims=True)
        with np.errstate(divide="ignore", invalid="ignore"):
            fraction_at_distance = histogram / sum_by_obj
            mean_pixel_fraction = fraction_at_distance / (fraction_at_bin + np.finfo(float).eps)
            radial_means_all = np.ma.masked_array(radial_values / wedge_cnt, wedge_zero_mask)

        n_emit_bins = bin_count + (0 if wants_scaled else 1)
        for b in range(n_emit_bins):
            rm_b = radial_means_all[b]
            with np.errstate(divide="ignore", invalid="ignore"):
                radial_cv = np.std(rm_b, axis=1) / np.mean(rm_b, axis=1)
            radial_cv = np.array(radial_cv, dtype=np.float64)
            radial_cv[wedge_nonempty_cnt[b] == 0] = 0.0

            for measurement, feature, overflow_feature in (
                (fraction_at_distance[:, b].copy(), moid.MF_FRAC_AT_D, moid.OF_FRAC_AT_D),
                (mean_pixel_fraction[:, b].copy(), moid.MF_MEAN_FRAC, moid.OF_MEAN_FRAC),
                (radial_cv, moid.MF_RADIAL_CV, moid.OF_RADIAL_CV),
            ):
                if b == bin_count:
                    measurement_name = overflow_feature % image_name
                else:
                    measurement_name = feature % (image_name, b + 1, bin_count)
                measurements.add_measurement(object_name, measurement_name, measurement)

        return []

    moid.MeasureObjectIntensityDistribution.do_measurements = fast_do_measurements


# ---------------------------------------------------------------------------
# 9. CorrectIlluminationCalculate (Each + Background + Gaussian Filter) on GPU 0
# ---------------------------------------------------------------------------
def _patch_correct_illumination_calculate() -> None:
    import cellprofiler.modules.correctilluminationcalculate as cic
    from cellprofiler_core.image import Image as CPImage
    from scipy.ndimage._filters import _gaussian_kernel1d

    orig_run = cic.CorrectIlluminationCalculate.run
    kern_cache: Dict[Tuple[float, int], np.ndarray] = {}

    def fast_run(self, workspace):
        if (
            _GPU_BACKEND is None
            or self.each_or_all != cic.EA_EACH
            or self.intensity_choice != cic.IC_BACKGROUND
            or self.dilate_objects.value
            or self.smoothing_method != cic.SM_GAUSSIAN_FILTER
            or self.rescale_option.value != "No"
            or self.save_average_image.value
            or self.save_dilated_image.value
            or self.show_window
        ):
            return orig_run(self, workspace)

        orig_image = workspace.image_set.get_image(self.image_name.value)
        pixels = orig_image.pixel_data
        if pixels.ndim != 2 or pixels.dtype != np.float32:
            return orig_run(self, workspace)

        sigma = float(self.smoothing_filter_size(pixels.shape)) / 2.35
        rad = int(4.0 * sigma + 0.5)
        if rad < 0 or rad > 256:
            return orig_run(self, workspace)

        ckey = (sigma, rad)
        k1d = kern_cache.get(ckey)
        if k1d is None:
            k1d = np.ascontiguousarray(_gaussian_kernel1d(sigma, 0, rad), dtype=np.float64)
            kern_cache[ckey] = k1d
        # The GPU kernel reproduces scipy.ndimage.correlate1d's symmetric-weights branch exactly; any
        # other kernel would take a different scipy code path, so leave it to stock CellProfiler.
        if not np.array_equal(k1d, k1d[::-1]):
            return orig_run(self, workspace)

        mask_u8 = (
            np.ascontiguousarray(orig_image.mask, dtype=np.uint8)
            if (orig_image.has_mask and not bool(np.all(orig_image.mask)))
            else None
        )
        bs = int(self.block_size.value)
        gpu_out = _call_gpu_safe("illum_bg_gauss_f64", np.ascontiguousarray(pixels, dtype=np.float32), mask_u8, bs, bs, k1d, rad)
        if gpu_out is None:
            return orig_run(self, workspace)

        output_image = CPImage(gpu_out, parent_image=orig_image)
        output_image.mask = np.ones(output_image.pixel_data.shape[:2], bool)
        workspace.image_set.add(self.illumination_image_name.value, output_image)

    cic.CorrectIlluminationCalculate.run = fast_run


# ---------------------------------------------------------------------------
# 10. Fast 2D Centrosome Primitives (centers_of_labels, maximum_position, outline)
# ---------------------------------------------------------------------------
def _patch_centrosome_primitives(lib: ctypes.CDLL) -> None:
    import centrosome.cpmorphology as cpm
    import centrosome.outline as cout

    orig_centers = cpm.centers_of_labels
    orig_maxpos = cpm.maximum_position_of_labels
    orig_outline = cout.outline

    def fast_centers_of_labels(labels):
        arr = np.asarray(labels)
        if arr.ndim != 2:
            return orig_centers(labels)
        max_lbl = int(np.max(arr))
        if max_lbl <= 0:
            return np.zeros((2, 0), int)
        H, W = arr.shape
        lbl_i32 = np.ascontiguousarray(arr, dtype=np.int32)
        cy = np.empty(max_lbl, dtype=np.float64)
        cx = np.empty(max_lbl, dtype=np.float64)
        lib.centers_of_labels_2d_i32(_as_ptr_i32(lbl_i32), H, W, max_lbl, _as_ptr_f64(cy), _as_ptr_f64(cx))
        return np.vstack((cy, cx))

    def fast_maximum_position_of_labels(image, labels, indices):
        if len(indices) == 0:
            return np.zeros((2, 0), int)
        img_a = np.asarray(image)
        lbl_a = np.asarray(labels)
        if img_a.ndim != 2 or lbl_a.ndim != 2 or img_a.shape != lbl_a.shape:
            return orig_maxpos(image, labels, indices)
        idx_a = np.asarray(indices, dtype=np.int64)
        max_lbl = int(max(int(np.max(lbl_a)), int(np.max(idx_a))))
        if max_lbl <= 0:
            return np.zeros((2, len(indices)), int)
        H, W = lbl_a.shape
        img_f64 = np.ascontiguousarray(img_a, dtype=np.float64)
        lbl_i32 = np.ascontiguousarray(lbl_a, dtype=np.int32)
        oy = np.empty(max_lbl, dtype=np.int32)
        ox = np.empty(max_lbl, dtype=np.int32)
        lib.maximum_position_2d_f64(
            _as_ptr_f64(img_f64), _as_ptr_i32(lbl_i32), H, W, max_lbl, _as_ptr_i32(oy), _as_ptr_i32(ox)
        )
        sel = idx_a - 1
        out = np.zeros((2, len(idx_a)), dtype=int)
        valid = (sel >= 0) & (sel < max_lbl)
        if np.any(valid):
            out[0, valid] = oy[sel[valid]]
            out[1, valid] = ox[sel[valid]]
        return out

    def fast_outline(labels):
        arr = np.asarray(labels)
        if arr.ndim != 2:
            return orig_outline(labels)
        H, W = arr.shape
        lbl_i32 = np.ascontiguousarray(arr, dtype=np.int32)
        out_i32 = np.empty((H, W), dtype=np.int32)
        lib.outline_2d_i32(_as_ptr_i32(lbl_i32), H, W, 0, _as_ptr_i32(out_i32), None)
        return out_i32.astype(arr.dtype, copy=False)

    cpm.centers_of_labels = fast_centers_of_labels
    # Keep stock maximum_position_of_labels (scipy.ndimage._select uses unstable argsort for tied EDT maxima, Trap #5)
    cout.outline = fast_outline
    cpm.outline = fast_outline


# ---------------------------------------------------------------------------
# 11. MeasureObjectNeighbors (exact 0-ULP C99 overlap + C99 centroids & outlines)
# ---------------------------------------------------------------------------
def _patch_measure_object_neighbors(lib: ctypes.CDLL) -> None:
    import cellprofiler.modules.measureobjectneighbors as mon
    import centrosome.cpmorphology as cpm

    orig_run = mon.MeasureObjectNeighbors.run
    strel_cache: Dict[float, Tuple[np.ndarray, np.ndarray]] = {}

    def _get_disk_offsets(rad: float) -> Tuple[np.ndarray, np.ndarray]:
        res = strel_cache.get(rad)
        if res is None:
            ir = int(rad)
            r2 = rad * rad
            dys, dxs = [], []
            for dy in range(-ir, ir + 1):
                for dx in range(-ir, ir + 1):
                    if dy * dy + dx * dx <= r2:
                        dys.append(dy)
                        dxs.append(dx)
            res = (np.array(dys, dtype=np.int32), np.array(dxs, dtype=np.int32))
            strel_cache[rad] = res
        return res

    def fast_run(self, workspace):
        if (
            self.wants_count_image.value
            or self.wants_percent_touching_image.value
            or self.show_window
        ):
            return orig_run(self, workspace)

        objects = workspace.object_set.get_objects(self.object_name.value)
        neighbor_objects = workspace.object_set.get_objects(self.neighbors_name.value)
        if objects.volumetric or neighbor_objects.volumetric:
            return orig_run(self, workspace)

        if self.distance_method == mon.D_WITHIN:
            distance = int(self.distance.value)
        elif self.distance_method == mon.D_ADJACENT:
            distance = 1
        elif self.distance_method == mon.D_EXPAND:
            distance = 1
        else:
            return orig_run(self, workspace)

        if distance > 5:
            return orig_run(self, workspace)

        labels = np.ascontiguousarray(objects.small_removed_segmented, dtype=np.int32)
        if labels.ndim != 2:
            return orig_run(self, workspace)
        kept_labels = objects.segmented
        has_pixels = objects.areas > 0
        H, W = labels.shape

        neighbor_labels_raw = np.ascontiguousarray(neighbor_objects.small_removed_segmented, dtype=np.int32)
        if neighbor_labels_raw.shape != labels.shape:
            return orig_run(self, workspace)
        neighbor_kept_labels = neighbor_objects.segmented
        if not self.wants_excluded_objects.value:
            neighbor_labels = neighbor_labels_raw.copy()
            neighbor_labels[neighbor_kept_labels <= 0] = 0
        else:
            neighbor_labels = neighbor_labels_raw

        nobjects = int(np.max(labels))
        nkept_objects = int(len(objects.indices))
        nneighbors = int(np.max(neighbor_labels))

        _, object_numbers = objects.relate_labels(labels, kept_labels)
        if self.neighbors_are_objects:
            neighbor_numbers = object_numbers
            neighbor_has_pixels = has_pixels
        else:
            _, neighbor_numbers = neighbor_objects.relate_labels(neighbor_labels, neighbor_kept_labels)
            neighbor_has_pixels = np.bincount(neighbor_kept_labels.ravel())[1:] > 0

        neighbor_count = np.zeros((nobjects,), dtype=np.float64)
        pixel_count = np.zeros((nobjects,), dtype=np.float64)
        first_object_number = np.zeros((nobjects,), dtype=int)
        second_object_number = np.zeros((nobjects,), dtype=int)
        first_x_vector = np.zeros((nobjects,), dtype=np.float64)
        second_x_vector = np.zeros((nobjects,), dtype=np.float64)
        first_y_vector = np.zeros((nobjects,), dtype=np.float64)
        second_y_vector = np.zeros((nobjects,), dtype=np.float64)
        angle = np.zeros((nobjects,), dtype=np.float64)
        percent_touching = np.zeros((nobjects,), dtype=np.float64)
        first_objects = np.zeros((0,), dtype=int)
        second_objects = np.zeros((0,), dtype=int)

        if self.distance_method == mon.D_EXPAND:
            i_edt, j_edt = scipy.ndimage.distance_transform_edt(
                labels == 0, return_distances=False, return_indices=True
            )
            labels = np.ascontiguousarray(labels[i_edt, j_edt], dtype=np.int32)
            if self.neighbors_are_objects:
                neighbor_labels = labels.copy()
                nneighbors = int(np.max(neighbor_labels))

        if nneighbors > (1 if self.neighbors_are_objects else 0):
            # Exact C99 centroids on unexpanded small_removed_segmented (matching stock L77-80)
            oc_src = np.ascontiguousarray(objects.small_removed_segmented, dtype=np.int32)
            ocy = np.empty(nobjects, dtype=np.float64)
            ocx = np.empty(nobjects, dtype=np.float64)
            lib.centers_of_labels_2d_i32(_as_ptr_i32(oc_src), H, W, nobjects, _as_ptr_f64(ocy), _as_ptr_f64(ocx))
            ocenters = np.column_stack((ocy, ocx))

            if self.neighbors_are_objects:
                ncenters = ocenters
            else:
                n_raw_max = int(np.max(neighbor_labels_raw))
                ncy = np.empty(n_raw_max, dtype=np.float64)
                ncx = np.empty(n_raw_max, dtype=np.float64)
                lib.centers_of_labels_2d_i32(
                    _as_ptr_i32(neighbor_labels_raw), H, W, n_raw_max, _as_ptr_f64(ncy), _as_ptr_f64(ncx)
                )
                ncenters = np.column_stack((ncy, ncx))

            # Exact C99 outline + perimeters
            out_lbl = np.empty((H, W), dtype=np.int32)
            perim_i32 = np.empty(nobjects, dtype=np.int32)
            lib.outline_2d_i32(_as_ptr_i32(labels), H, W, nobjects, _as_ptr_i32(out_lbl), _as_ptr_i32(perim_i32))
            perimeters = perim_i32.astype(np.float64)

            # First pass: nearest-neighbor vectors & angle over all nobjects x nneighbors
            # Vectorized pairwise distance matrix (exact match to stock L96-120)
            nc_sub = ncenters[:nneighbors]
            dy_m = ocenters[:, 0:1] - nc_sub[np.newaxis, :, 0]
            dx_m = ocenters[:, 1:2] - nc_sub[np.newaxis, :, 1]
            dr_m = np.sqrt(dy_m * dy_m + dx_m * dx_m)
            k_part = min(nneighbors, 3)
            part_keys = tuple(range(k_part))
            order = np.argpartition(dr_m, part_keys, axis=1)[:, :k_part].astype(np.uint32)

            first_neighbor = 1 if self.neighbors_are_objects else 0
            first_x_vector = nc_sub[order[:, first_neighbor], 1] - ocenters[:, 1]
            first_y_vector = nc_sub[order[:, first_neighbor], 0] - ocenters[:, 0]
            if nneighbors > first_neighbor + 1:
                second_x_vector = nc_sub[order[:, first_neighbor + 1], 1] - ocenters[:, 1]
                second_y_vector = nc_sub[order[:, first_neighbor + 1], 0] - ocenters[:, 0]
                v1 = np.array((first_x_vector, first_y_vector))
                v2 = np.array((second_x_vector, second_y_vector))
                with np.errstate(divide="ignore", invalid="ignore"):
                    good_v = np.sum(v1 * v2, 0) / np.sqrt(np.sum(v1 ** 2, 0) * np.sum(v2 ** 2, 0))
                    angle = np.arccos(good_v) * 180.0 / np.pi

            # C99 exact neighbor counts, touching outline pixels, and relate edges
            s_dy, s_dx = _get_disk_offsets(float(distance))
            st_dy, st_dx = _get_disk_offsets(float(distance) + 0.5)
            obj_nums_i32 = np.ascontiguousarray(object_numbers, dtype=np.int32)
            is_dist1_self = 1 if (distance == 1 and self.neighbors_are_objects) else 0

            max_edges = max(4096, nobjects * 16)
            edge_f = np.empty(max_edges, dtype=np.int32)
            edge_s = np.empty(max_edges, dtype=np.int32)
            c_nedges = ctypes.c_int32(0)
            rc = lib.neighbors_overlap_2d_i32(
                _as_ptr_i32(labels), _as_ptr_i32(neighbor_labels), _as_ptr_i32(out_lbl),
                H, W, nobjects, nneighbors,
                _as_ptr_i32(obj_nums_i32), int(obj_nums_i32.size),
                1 if self.neighbors_are_objects else 0, is_dist1_self,
                int(s_dy.size), _as_ptr_i32(s_dy), _as_ptr_i32(s_dx),
                int(st_dy.size), _as_ptr_i32(st_dy), _as_ptr_i32(st_dx),
                _as_ptr_f64(neighbor_count), _as_ptr_f64(pixel_count),
                max_edges, _as_ptr_i32(edge_f), _as_ptr_i32(edge_s), ctypes.byref(c_nedges),
            )
            if rc == 1:
                # Edge buffer too small; retry once with exact size
                max_edges = int(c_nedges.value)
                edge_f = np.empty(max_edges, dtype=np.int32)
                edge_s = np.empty(max_edges, dtype=np.int32)
                neighbor_count.fill(0.0)
                pixel_count.fill(0.0)
                rc = lib.neighbors_overlap_2d_i32(
                    _as_ptr_i32(labels), _as_ptr_i32(neighbor_labels), _as_ptr_i32(out_lbl),
                    H, W, nobjects, nneighbors,
                    _as_ptr_i32(obj_nums_i32), int(obj_nums_i32.size),
                    1 if self.neighbors_are_objects else 0, is_dist1_self,
                    int(s_dy.size), _as_ptr_i32(s_dy), _as_ptr_i32(s_dx),
                    int(st_dy.size), _as_ptr_i32(st_dy), _as_ptr_i32(st_dx),
                    _as_ptr_f64(neighbor_count), _as_ptr_f64(pixel_count),
                    max_edges, _as_ptr_i32(edge_f), _as_ptr_i32(edge_s), ctypes.byref(c_nedges),
                )
            if rc != 0:
                return orig_run(self, workspace)

            n_edges = int(c_nedges.value)
            if n_edges > 0:
                reverse_object_numbers = np.zeros(max(nobjects, nneighbors) + 1, int)
                reverse_object_numbers[object_numbers] = np.arange(len(object_numbers)) + 1
                if self.neighbors_are_objects:
                    reverse_neighbor_numbers = reverse_object_numbers
                else:
                    reverse_neighbor_numbers = np.zeros(max(nobjects, nneighbors) + 1, int)
                    reverse_neighbor_numbers[neighbor_numbers] = np.arange(len(neighbor_numbers)) + 1
                fo = reverse_object_numbers[edge_f[:n_edges]]
                so = reverse_neighbor_numbers[edge_s[:n_edges]]
                keep_e = (fo > 0) & (so > 0)
                first_objects = fo[keep_e]
                second_objects = so[keep_e]

            with np.errstate(divide="ignore", invalid="ignore"):
                percent_touching = pixel_count * 100.0 / perimeters

            object_indexes = object_numbers - 1
            neighbor_indexes = neighbor_numbers - 1

            # Second pass: kept-only closest object numbers (exact match to stock L317-346)
            first_object_number = np.zeros((nkept_objects,), dtype=int)
            second_object_number = np.zeros((nkept_objects,), dtype=int)
            if nkept_objects > (1 if self.neighbors_are_objects else 0):
                di_k = ocenters[object_indexes, 0][:, np.newaxis] - ncenters[neighbor_indexes, 0][np.newaxis, :]
                dj_k = ocenters[object_indexes, 1][:, np.newaxis] - ncenters[neighbor_indexes, 1][np.newaxis, :]
                dm = np.sqrt(di_k * di_k + dj_k * dj_k)
                dm[~has_pixels, :] = np.inf
                dm[:, ~neighbor_has_pixels] = np.inf
                ord_k = np.lexsort([dm])
                if self.neighbors_are_objects:
                    first_object_number[has_pixels] = ord_k[has_pixels, 1] + 1
                    if nkept_objects > 2:
                        second_object_number[has_pixels] = ord_k[has_pixels, 2] + 1
                else:
                    first_object_number[has_pixels] = ord_k[has_pixels, 0] + 1
                    if ord_k.shape[1] > 1:
                        second_object_number[has_pixels] = ord_k[has_pixels, 1] + 1
        else:
            object_indexes = object_numbers - 1

        neighbor_count = neighbor_count[object_indexes]
        neighbor_count[~has_pixels] = 0
        percent_touching = percent_touching[object_indexes]
        percent_touching[~has_pixels] = 0
        first_x_vector = first_x_vector[object_indexes]
        second_x_vector = second_x_vector[object_indexes]
        first_y_vector = first_y_vector[object_indexes]
        second_y_vector = second_y_vector[object_indexes]
        angle = angle[object_indexes]

        m = workspace.measurements
        obj_name = self.object_name.value
        m.add_measurement(obj_name, self.get_measurement_name(mon.M_NUMBER_OF_NEIGHBORS), neighbor_count)
        m.add_measurement(obj_name, self.get_measurement_name(mon.M_FIRST_CLOSEST_OBJECT_NUMBER), first_object_number)
        m.add_measurement(
            obj_name,
            self.get_measurement_name(mon.M_FIRST_CLOSEST_DISTANCE),
            np.sqrt(first_x_vector ** 2 + first_y_vector ** 2),
        )
        m.add_measurement(obj_name, self.get_measurement_name(mon.M_SECOND_CLOSEST_OBJECT_NUMBER), second_object_number)
        m.add_measurement(
            obj_name,
            self.get_measurement_name(mon.M_SECOND_CLOSEST_DISTANCE),
            np.sqrt(second_x_vector ** 2 + second_y_vector ** 2),
        )
        m.add_measurement(obj_name, self.get_measurement_name(mon.M_ANGLE_BETWEEN_NEIGHBORS), angle)
        m.add_measurement(obj_name, self.get_measurement_name(mon.M_PERCENT_TOUCHING), percent_touching)

        if len(first_objects) > 0:
            image_number = workspace.measurements.image_set_number
            m.add_relate_measurement(
                self.module_num,
                mon.NEIGHBORS,
                obj_name,
                obj_name if self.neighbors_are_objects else self.neighbors_name.value,
                np.ones(first_objects.shape, int) * image_number,
                first_objects,
                np.ones(second_objects.shape, int) * image_number,
                second_objects,
            )

    mon.MeasureObjectNeighbors.run = fast_run


# ---------------------------------------------------------------------------
# 12. Round-3 Segmentation, Thresholding, EDT & MeasureObjectSizeShape Patches
# ---------------------------------------------------------------------------
_SEED0_NORMAL_CACHE: Dict[Tuple[int, ...], np.ndarray] = {}


def _get_seed0_normal(shape: Tuple[int, ...]) -> np.ndarray:
    arr = _SEED0_NORMAL_CACHE.get(shape)
    if arr is None:
        rr = np.random.RandomState()
        rr.seed(0)
        arr = np.ascontiguousarray(rr.normal(size=shape), dtype=np.float64)
        if len(_SEED0_NORMAL_CACHE) < 16:
            _SEED0_NORMAL_CACHE[shape] = arr
    return arr


def _patch_segmentation_and_threshold(lib: ctypes.CDLL) -> None:
    import centrosome.cpmorphology as cpm
    import centrosome.smooth as cs
    import centrosome.threshold as ct
    import cellprofiler.modules.identifyprimaryobjects as ipo
    import cellprofiler.modules.threshold as cmt
    import skimage.filters
    import skimage.filters.thresholding as skt

    orig_smooth_noise = cs.smooth_with_noise
    orig_sum_entropies = ct.sum_of_entropies
    orig_fill_holes = cpm.fill_labeled_holes
    orig_edt = scipy.ndimage.distance_transform_edt
    orig_li = skt.threshold_li
    orig_ipo_smooth = ipo.IdentifyPrimaryObjects.smooth_image
    orig_get_global_thresh = cmt.Threshold.get_global_threshold

    def fast_smooth_with_noise(image, bits):
        im = np.asarray(image)
        if im.ndim != 2 or im.size == 0:
            return orig_smooth_noise(image, bits)
        r_noise = _get_seed0_normal(im.shape)
        im_f64 = np.ascontiguousarray(im, dtype=np.float64)
        out = np.empty(im.shape, dtype=np.float64)
        delta = float(pow(2.0, -bits))
        lib.smooth_with_noise_f64(_as_ptr_f64(im_f64), _as_ptr_f64(r_noise), int(im.size), delta, _as_ptr_f64(out))
        return out

    def fast_sum_of_entropies(image, mask, binary_image):
        im = np.asarray(image)
        m = np.asarray(mask, dtype=bool)
        b = np.asarray(binary_image, dtype=bool)
        if im.ndim != 2 or im.shape != m.shape or im.shape != b.shape or im.size == 0:
            return orig_sum_entropies(image, mask, binary_image)
        im_f64 = np.ascontiguousarray(im, dtype=np.float64)
        m_u8 = np.ascontiguousarray(m, dtype=np.uint8)
        if not np.any(m_u8):
            return 0
        # Fast max over mask (if any NaN exists anywhere in image, fall back to stock)
        max_masked = float(np.max(im_f64[m]))
        if math.isnan(max_masked):
            return orig_sum_entropies(image, mask, binary_image)
        minval = max_masked / 256.0
        if minval == 0.0:
            return 0
        r_noise = _get_seed0_normal(im.shape)
        b_u8 = np.ascontiguousarray(b, dtype=np.uint8)
        n_tot = int(im.size)
        log_fg = np.empty(n_tot, dtype=np.float64)
        log_bg = np.empty(n_tot, dtype=np.float64)
        counts = np.empty(2, dtype=np.int64)
        bounds = np.empty(2, dtype=np.float64)
        rc = lib.sum_of_entropies_prep_f64(
            _as_ptr_f64(im_f64), _as_ptr_u8(m_u8), _as_ptr_u8(b_u8),
            _as_ptr_f64(r_noise), n_tot, minval,
            _as_ptr_f64(log_fg), _as_ptr_f64(log_bg),
            _as_ptr_i64(counts), _as_ptr_f64(bounds),
        )
        if rc != 0:
            return orig_sum_entropies(image, mask, binary_image)
        n_fg, n_bg = int(counts[0]), int(counts[1])
        im_min, im_max = float(bounds[0]), float(bounds[1])
        upper = np.log2(im_max)
        lower = np.log2(im_min)
        if upper == lower:
            return math.log(int(np.sum(m_u8)), 2)
        if n_fg == 0 or n_bg == 0:
            return 0
        hfg = np.histogram(log_fg[:n_fg], 256, range=(lower, upper), weights=None)[0]
        hbg = np.histogram(log_bg[:n_bg], 256, range=(lower, upper), weights=None)[0]
        hfg = hfg[hfg > 0]
        hbg = hbg[hbg > 0]
        if hfg.size == 0:
            hfg = np.ones((1,), int)
        if hbg.size == 0:
            hbg = np.ones((1,), int)
        hfg_f = hfg.astype(float) / float(np.sum(hfg))
        hbg_f = hbg.astype(float) / float(np.sum(hbg))
        return np.sum(hfg_f * np.log2(hfg_f)) + np.sum(hbg_f * np.log2(hbg_f))

    def fast_fill_labeled_holes(labels, mask=None, size_fn=None):
        arr = np.asarray(labels)
        if size_fn is not None or arr.ndim != 2 or arr.size == 0:
            return orig_fill_holes(labels, mask=mask, size_fn=size_fn)
        labels_type = arr.dtype
        lcount = int(np.max(arr))
        if lcount < 0:
            return orig_fill_holes(labels, mask=mask, size_fn=size_fn)
        H, W = arr.shape
        lbl_i32 = np.ascontiguousarray(arr, dtype=np.int32)
        m_ptr = None
        m_u8 = None
        if mask is not None:
            m_u8 = np.ascontiguousarray(np.asarray(mask, dtype=bool), dtype=np.uint8)
            if m_u8.shape != (H, W):
                return orig_fill_holes(labels, mask=mask, size_fn=size_fn)
            m_ptr = _as_ptr_u8(m_u8)

        work = np.empty((H, W), dtype=np.int32)
        c_bg = ctypes.c_int32(0)
        c_tr = ctypes.c_int64(0)
        rc1 = lib.fill_holes_label_bg_2d_i32(
            _as_ptr_i32(lbl_i32), m_ptr, H, W, lcount,
            _as_ptr_i32(work), ctypes.byref(c_bg), ctypes.byref(c_tr),
        )
        if rc1 != 0:
            return orig_fill_holes(labels, mask=mask, size_fn=size_fn)
        lmax = lcount + int(c_bg.value) + 1
        raw_tr = int(c_tr.value)
        is_not_hole = np.zeros(lmax + 1, dtype=np.uint8)
        adjacent_non_hole = np.zeros(lmax + 1, dtype=np.uint32)
        if raw_tr > 0:
            out_i = np.empty(raw_tr, dtype=np.uint32)
            out_j = np.empty(raw_tr, dtype=np.uint32)
            fwd_idx = np.empty(lmax + 1, dtype=np.uint32)
            i_count = np.empty(lmax + 1, dtype=np.uint32)
            to_do = np.empty(lmax + 1, dtype=np.uint32)
            c_ned = ctypes.c_int64(0)
            c_tdc = ctypes.c_int32(0)
            rc2 = lib.fill_holes_extract_graph_2d_i32(
                _as_ptr_i32(work), H, W, lmax,
                _as_ptr_u32(out_i), _as_ptr_u32(out_j),
                _as_ptr_u32(fwd_idx), _as_ptr_u32(i_count),
                _as_ptr_u8(is_not_hole), _as_ptr_u32(to_do),
                ctypes.byref(c_ned), ctypes.byref(c_tdc),
            )
            if rc2 != 0:
                return orig_fill_holes(labels, mask=mask, size_fn=size_fn)
            ned = int(c_ned.value)
            tdc = int(c_tdc.value)
            if ned > 0:
                cpm.fill_labeled_holes_loop(
                    out_i[:ned], out_j[:ned], fwd_idx, i_count,
                    is_not_hole, adjacent_non_hole, to_do, lcount, tdc,
                )
        else:
            # Single constant label across entire image; check border
            u0 = int(work[0, 0])
            if u0 != 0:
                is_not_hole[u0] = 1

        new_indexes = np.arange(lmax + 1, dtype=np.uint32)
        new_indexes[(lcount + 1) :] = 0
        inh_bool = is_not_hole.astype(bool)
        new_indexes[~inh_bool] = adjacent_non_hole[~inh_bool]
        if mask is not None:
            m_bool = m_u8.astype(bool)
            out_lbl = lbl_i32.copy()
            out_lbl[m_bool] = new_indexes[work[m_bool]]
            return out_lbl.astype(labels_type, copy=False)
        return new_indexes[work].astype(labels_type, copy=False)

    def fast_edt(input, sampling=None, return_distances=True, return_indices=False, distances=None, indices=None):
        if (
            sampling is None
            and return_distances
            and not return_indices
            and distances is None
            and indices is None
        ):
            arr = np.asarray(input)
            if arr.ndim == 2 and arr.size > 0:
                H, W = arr.shape
                m_u8 = np.ascontiguousarray(arr != 0, dtype=np.uint8)
                out = np.empty((H, W), dtype=np.float64)
                rc = lib.edt_binary_2d_f64(_as_ptr_u8(m_u8), H, W, _as_ptr_f64(out))
                if rc == 0:
                    return out
        return orig_edt(
            input,
            sampling=sampling,
            return_distances=return_distances,
            return_indices=return_indices,
            distances=distances,
            indices=indices,
        )

    def fast_threshold_li(image, *, tolerance=None, initial_guess=None, iter_callback=None):
        if tolerance is None and initial_guess is None and iter_callback is None:
            arr = np.asarray(image)
            if arr.dtype == np.float32 and arr.size > 1:
                flat = np.ascontiguousarray(arr).ravel()
                fmin = float(np.min(flat))
                fmax = float(np.max(flat))
                if math.isfinite(fmin) and math.isfinite(fmax) and fmax > fmin:
                    shifted = flat - np.float32(fmin)
                    c_md = ctypes.c_float(0.0)
                    rc = lib.min_pos_diff_f32(_as_ptr_f32(shifted), int(shifted.size), ctypes.byref(c_md))
                    if rc == 0 and c_md.value > 0.0:
                        tol = float(np.float32(c_md.value) / np.float32(2.0))
                        t_next = np.mean(shifted)
                        t_curr = -2.0 * tol
                        while abs(t_next - t_curr) > tol:
                            t_curr = t_next
                            fg = shifted > t_curr
                            mean_fore = np.mean(shifted[fg])
                            mean_back = np.mean(shifted[~fg])
                            t_next = (mean_back - mean_fore) / (np.log(mean_back) - np.log(mean_fore))
                        return t_next + np.float32(fmin)
        return orig_li(image, tolerance=tolerance, initial_guess=initial_guess, iter_callback=iter_callback)

    def fast_ipo_smooth_image(self, image, mask):
        filter_size = self.calc_smoothing_filter_size()
        if filter_size == 0:
            return image
        im = np.asarray(image)
        m = np.asarray(mask, dtype=bool)
        if im.ndim == 2 and im.shape == m.shape and im.size > 0 and bool(np.all(m)):
            sigma = filter_size / 2.35
            r_half = max(int(float(filter_size) / 2.0), 1)
            f = (
                1.0
                / np.sqrt(2.0 * np.pi)
                / sigma
                * np.exp(-0.5 * np.arange(-r_half, r_half + 1) ** 2 / sigma ** 2)
            )
            f_c = np.ascontiguousarray(f, dtype=np.float64)
            im_c = np.ascontiguousarray(im, dtype=np.float64)
            H, W = im_c.shape
            out = np.empty((H, W), dtype=np.float64)
            rc = lib.separable_conv2d_edge_norm_f64(
                _as_ptr_f64(im_c), H, W, _as_ptr_f64(f_c), int(r_half), _as_ptr_f64(out)
            )
            if rc == 0:
                return out.astype(im.dtype, copy=False) if im.dtype == np.float64 else out
        return orig_ipo_smooth(self, image, mask)

    _li_buf_cache: Dict[Tuple[int, Any], Tuple[np.ndarray, np.ndarray, np.ndarray]] = {}

    def _get_li_bufs(n: int, dtype: Any) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        key = (n, dtype)
        bufs = _li_buf_cache.get(key)
        if bufs is None:
            if len(_li_buf_cache) >= 4:
                _li_buf_cache.clear()
            bufs = (np.empty(n, dtype=dtype), np.empty(n, dtype=dtype), np.empty(n, dtype=dtype))
            _li_buf_cache[key] = bufs
        return bufs

    def fast_get_global_threshold(self, image, mask, automatic=False):
        if automatic or self.threshold_operation in (cmt.TM_LI, cmt.TM_SAUVOLA):
            im = np.asarray(image)
            m = np.asarray(mask, dtype=bool)
            if im.shape == m.shape and im.size > 0:
                if bool(np.all(m)):
                    image_data = np.ascontiguousarray(im).ravel()
                else:
                    image_data = np.ascontiguousarray(im[m])
                n = int(image_data.size)
                if n == 0:
                    return 0.0
                if image_data.dtype == np.float32:
                    sh, fg, bg = _get_li_bufs(n, np.float32)
                    c_vmin = ctypes.c_float(0.0)
                    c_tol = ctypes.c_double(0.0)
                    rc = lib.cp_li_prep_f32(
                        _as_ptr_f32(image_data), n, _as_ptr_f32(sh), ctypes.byref(c_vmin), ctypes.byref(c_tol)
                    )
                    if rc == 1:
                        return np.float32(c_vmin.value)
                    if rc == 0:
                        tol = float(c_tol.value)
                        vmin = np.float32(c_vmin.value)
                        t_next = np.mean(sh)
                        t_curr = -2.0 * tol
                        p_sh, p_fg, p_bg = _as_ptr_f32(sh), _as_ptr_f32(fg), _as_ptr_f32(bg)
                        guard = 0
                        while abs(t_next - t_curr) > tol and guard < 10000:
                            guard += 1
                            t_curr = t_next
                            nf = int(lib.cp_li_part_f32(p_sh, n, float(np.float32(t_curr)), p_fg, p_bg))
                            if nf <= 0 or nf >= n:
                                return orig_get_global_thresh(self, image, mask, automatic=automatic)
                            mf = np.mean(fg[:nf])
                            mb = np.mean(bg[: n - nf])
                            t_next = (mb - mf) / (np.log(mb) - np.log(mf))
                        if guard < 10000 and math.isfinite(float(t_next)):
                            return t_next + vmin
                elif image_data.dtype == np.float64:
                    sh, fg, bg = _get_li_bufs(n, np.float64)
                    c_vmin64 = ctypes.c_double(0.0)
                    c_tol = ctypes.c_double(0.0)
                    rc = lib.cp_li_prep_f64(
                        _as_ptr_f64(image_data), n, _as_ptr_f64(sh), ctypes.byref(c_vmin64), ctypes.byref(c_tol)
                    )
                    if rc == 1:
                        return float(c_vmin64.value)
                    if rc == 0:
                        tol = float(c_tol.value)
                        vmin64 = float(c_vmin64.value)
                        t_next = np.mean(sh)
                        t_curr = -2.0 * tol
                        p_sh, p_fg, p_bg = _as_ptr_f64(sh), _as_ptr_f64(fg), _as_ptr_f64(bg)
                        guard = 0
                        while abs(t_next - t_curr) > tol and guard < 10000:
                            guard += 1
                            t_curr = t_next
                            nf = int(lib.cp_li_part_f64(p_sh, n, float(t_curr), p_fg, p_bg))
                            if nf <= 0 or nf >= n:
                                return orig_get_global_thresh(self, image, mask, automatic=automatic)
                            mf = np.mean(fg[:nf])
                            mb = np.mean(bg[: n - nf])
                            t_next = (mb - mf) / (np.log(mb) - np.log(mf))
                        if guard < 10000 and math.isfinite(float(t_next)):
                            return float(t_next + vmin64)
        return orig_get_global_thresh(self, image, mask, automatic=automatic)

    cs.smooth_with_noise = fast_smooth_with_noise
    ct.smooth_with_noise = fast_smooth_with_noise
    ct.sum_of_entropies = fast_sum_of_entropies
    cpm.fill_labeled_holes = fast_fill_labeled_holes
    scipy.ndimage.distance_transform_edt = fast_edt
    skt.threshold_li = fast_threshold_li
    skimage.filters.threshold_li = fast_threshold_li
    ipo.IdentifyPrimaryObjects.smooth_image = fast_ipo_smooth_image
    cmt.Threshold.get_global_threshold = fast_get_global_threshold


def _patch_measure_object_size_shape(lib: ctypes.CDLL) -> None:
    import cellprofiler.modules.measureobjectsizeshape as moss
    import centrosome.cpmorphology as cpm
    import centrosome.zernike as cz
    import skimage.measure._moments as sk_moments

    orig_analyze = moss.MeasureObjectSizeShape.analyze_objects

    def _exact_skimage_orient_deg(crop_u8: np.ndarray) -> float:
        M = sk_moments.moments(crop_u8, 3)
        area_m = float(M[0, 0])
        if area_m == 0.0:
            return 0.0
        mu = sk_moments.moments_central(crop_u8, (M[1, 0] / area_m, M[0, 1] / area_m), order=3)
        T = sk_moments.inertia_tensor(crop_u8, mu)
        a_t, b_t, _, c_t = T.flat
        if a_t - c_t == 0.0:
            rad = -0.25 * math.pi if b_t < 0.0 else 0.25 * math.pi
        else:
            rad = 0.5 * math.atan2(-2.0 * b_t, c_t - a_t)
        return rad * (180.0 / math.pi)

    def fast_analyze_objects(self, objects, desired_properties):
        if len(objects.shape) != 2 or self.calculate_advanced.value:
            reason = "advanced Zernike/3D properties" if self.calculate_advanced.value else "3D volumetric objects"
            record_fallback_warning(f"MeasureObjectSizeShape: fell back to stock CellProfiler for {reason}")
            return orig_analyze(self, objects, desired_properties)

        labels = objects.segmented
        indices = np.ascontiguousarray(objects.indices, dtype=np.int32)
        nobjects = int(indices.size)
        if nobjects == 0:
            return orig_analyze(self, objects, desired_properties)

        lbl_i32 = np.ascontiguousarray(labels, dtype=np.int32)
        H, W = lbl_i32.shape
        tmp_u = np.empty(nobjects + 2, dtype=np.int32)
        nu = int(lib.unique_pos_labels_i32(_as_ptr_i32(lbl_i32), int(lbl_i32.size), _as_ptr_i32(tmp_u), nobjects + 2))
        if nu != nobjects or not np.array_equal(tmp_u[:nu], indices):
            return orig_analyze(self, objects, desired_properties)

        core = np.empty((21, nobjects), dtype=np.float64)
        rc = lib.sizeshape_core_2d_i32(
            _as_ptr_i32(lbl_i32), H, W, _as_ptr_i32(indices), nobjects, _as_ptr_f64(core)
        )
        if rc != 0:
            return orig_analyze(self, objects, desired_properties)

        areas = core[0]
        orient_arr = core[5]
        near_diag = np.flatnonzero(
            (np.abs(np.abs(orient_arr) - 45.0) < 1e-2) | ((core[2] - core[3]) < 1e-5)
        )
        if near_diag.size > 0:
            orient_arr = orient_arr.copy()
            for idx_o in near_diag.tolist():
                r0_o, r1_o = int(core[11, idx_o]), int(core[12, idx_o])
                c0_o, c1_o = int(core[9, idx_o]), int(core[10, idx_o])
                crop_o = np.ascontiguousarray(lbl_i32[r0_o:r1_o, c0_o:c1_o] == int(indices[idx_o]), dtype=np.uint8)
                orient_arr[idx_o] = _exact_skimage_orient_deg(crop_o)
            core[5] = orient_arr
        convex_area = core[20]
        solidity = areas / convex_area
        equiv_diam = np.sqrt(4.0 * areas / np.pi)

        zernike_numbers = self.get_zernike_numbers()
        zf = {}
        if self.calculate_zernikes.value:
            zf_l = cz.zernike(zernike_numbers, labels, objects.indices)
            for (n, m), z in zip(zernike_numbers, zf_l.transpose()):
                zf[(n, m)] = z

        chulls, chull_counts = cpm.convex_hull_ijv(objects.ijv, objects.indices)
        min_feret, max_feret = cpm.feret_diameter(chulls, chull_counts, objects.indices)

        features_to_record = {
            moss.F_AREA: areas,
            moss.F_PERIMETER: core[1],
            moss.F_MAJOR_AXIS_LENGTH: core[2],
            moss.F_MINOR_AXIS_LENGTH: core[3],
            moss.F_ECCENTRICITY: core[4],
            moss.F_ORIENTATION: core[5],
            moss.F_CENTER_X: core[6],
            moss.F_CENTER_Y: core[7],
            moss.F_BBOX_AREA: core[8],
            moss.F_MIN_X: core[9],
            moss.F_MAX_X: core[10],
            moss.F_MIN_Y: core[11],
            moss.F_MAX_Y: core[12],
            moss.F_FORM_FACTOR: core[13],
            moss.F_EXTENT: core[14],
            moss.F_SOLIDITY: solidity,
            moss.F_COMPACTNESS: core[15],
            moss.F_EULER_NUMBER: core[16],
            moss.F_MAXIMUM_RADIUS: core[17],
            moss.F_MEAN_RADIUS: core[18],
            moss.F_MEDIAN_RADIUS: core[19],
            moss.F_CONVEX_AREA: convex_area,
            moss.F_MIN_FERET_DIAMETER: min_feret,
            moss.F_MAX_FERET_DIAMETER: max_feret,
            moss.F_EQUIVALENT_DIAMETER: equiv_diam,
        }
        if self.calculate_zernikes.value:
            features_to_record.update(
                {self.get_zernike_name((n, m)): zf[(n, m)] for n, m in zernike_numbers}
            )
        return features_to_record

    moss.MeasureObjectSizeShape.analyze_objects = fast_analyze_objects


_DIRECT_SHARD_SINK: Optional[Tuple[Path, int, Dict[str, bool]]] = None


def set_direct_shard_sink(sink: Optional[Tuple[Path, int, Dict[str, bool]]]) -> None:
    """Configure optional zero-temp-file direct shard CSV streaming for cp_worker_pool."""
    global _DIRECT_SHARD_SINK
    _DIRECT_SHARD_SINK = sink


def _patch_cellprofiler_objects(lib: ctypes.CDLL) -> None:
    import cellprofiler_core.object as cpo
    from cellprofiler_core.object._segmentation import Segmentation

    orig_seg_init = Segmentation.__init__
    orig_set_dense = Segmentation._Segmentation__set_dense
    orig_indices_prop = cpo.Objects.indices
    orig_count_prop = cpo.Objects.count
    orig_areas_prop = cpo.Objects.areas
    orig_get_ijv = cpo.Objects.get_ijv
    orig_set_ijv = cpo.Objects.set_ijv

    _tmp_u_buf = np.empty(262145, dtype=np.int32)

    def _fast_dense_indices(dense) -> List[np.ndarray]:
        out: List[np.ndarray] = []
        for d in dense:
            if d.dtype.kind in ("i", "u") and d.size > 0:
                if d.dtype == np.uint8:
                    bc = np.bincount(d.ravel())
                    out.append((np.flatnonzero(bc[1:]) + 1).astype(np.uint8))
                    continue
                if d.dtype in (np.int32, np.uint16, np.int16):
                    d_i32 = np.ascontiguousarray(d, dtype=np.int32)
                    nu = int(lib.unique_pos_labels_i32(_as_ptr_i32(d_i32), int(d_i32.size), _as_ptr_i32(_tmp_u_buf), 262145))
                    if 0 <= nu <= 262144:
                        out.append(_tmp_u_buf[:nu].astype(d.dtype, copy=True))
                        continue
            u = np.unique(d)
            if u.size > 0 and u[0] == 0:
                u = u[1:]
            out.append(u)
        return out

    def fast_seg_init(self, dense=None, sparse=None, shape=None):
        if dense is None:
            return orig_seg_init(self, dense=dense, sparse=sparse, shape=shape)
        self._Segmentation__dense = dense
        self._Segmentation__sparse = sparse
        if shape is not None:
            self._Segmentation__shape = shape
            self._Segmentation__explicit_shape = True
        else:
            self._Segmentation__shape = None
            self._Segmentation__explicit_shape = False
        self._Segmentation__indices = _fast_dense_indices(dense)

    def fast_set_dense(self, dense, indices=None):
        self._Segmentation__dense = dense
        self._cp_cached_ijv = None
        if indices is not None:
            self._Segmentation__indices = indices
        else:
            self._Segmentation__indices = _fast_dense_indices(dense)
        return dense, self._Segmentation__indices

    def fast_indices_fget(self):
        seg = self._Objects__segmented
        if seg is not None and seg.has_dense():
            _, idx_list = seg.get_dense()
            max_label = 0
            for ix in idx_list:
                if ix.size > 0:
                    ml = int(ix[-1])
                    if ml > max_label:
                        max_label = ml
            if max_label == 0:
                return np.zeros(0, np.int32)
            return np.arange(1, max_label + 1, dtype=np.int32)
        return orig_indices_prop.fget(self)

    def fast_count_fget(self):
        seg = self._Objects__segmented
        if seg is not None and seg.has_dense():
            _, idx_list = seg.get_dense()
            max_label = 0
            for ix in idx_list:
                if ix.size > 0:
                    ml = int(ix[-1])
                    if ml > max_label:
                        max_label = ml
            return max_label
        return orig_count_prop.fget(self)

    def fast_areas_fget(self):
        seg = self._Objects__segmented
        if seg is not None and seg.has_dense():
            dense, idx_list = seg.get_dense()
            if len(dense) == 1:
                max_label = int(idx_list[0][-1]) if idx_list[0].size > 0 else 0
                if max_label == 0:
                    return np.zeros(0, int)
                return np.bincount(dense[0].ravel(), minlength=max_label + 1)[1 : max_label + 1]
        return orig_areas_prop.fget(self)

    def fast_get_ijv(self):
        seg = self._Objects__segmented
        if seg is not None and seg.has_dense():
            cached = getattr(seg, "_cp_cached_ijv", None)
            if cached is not None:
                return cached
            dense, idx_list = seg.get_dense()
            if len(dense) == 1 and dense.shape[1] == 1 and dense.shape[2] == 1 and dense.shape[3] == 1:
                d2 = np.ascontiguousarray(dense[0, 0, 0, 0], dtype=np.int32)
                H, W = int(d2.shape[0]), int(d2.shape[1])
                nnz = int(lib.extract_ijv_2d_i32(_as_ptr_i32(d2), H, W, None))
                ijv_i32 = np.empty((nnz, 3), dtype=np.int32)
                if nnz > 0:
                    lib.extract_ijv_2d_i32(_as_ptr_i32(d2), H, W, _as_ptr_i32(ijv_i32))
                max_lbl = int(idx_list[0][-1]) if idx_list[0].size > 0 else 0
                if max(H, W) < 65536 and max_lbl < 65536:
                    ijv_out = ijv_i32.astype(np.uint16)
                else:
                    ijv_out = ijv_i32.astype(np.uint32) if max_lbl >= 0 else ijv_i32
                seg._cp_cached_ijv = ijv_out
                return ijv_out
        return orig_get_ijv(self)

    Segmentation.__init__ = fast_seg_init
    Segmentation._Segmentation__set_dense = fast_set_dense
    cpo.Objects.indices = property(fast_indices_fget)
    cpo.Objects.count = property(fast_count_fget)
    cpo.Objects.areas = property(fast_areas_fget)
    cpo.Objects.get_ijv = fast_get_ijv
    cpo.Objects.ijv = property(fast_get_ijv, orig_set_ijv)


def _patch_export_to_spreadsheet(lib: ctypes.CDLL) -> None:
    import cellprofiler.modules.exporttospreadsheet as ets

    orig_make_object_file = ets.ExportToSpreadsheet.make_object_file
    _feat_cache: Dict[Tuple[Any, ...], Tuple[List[Tuple[str, str]], str]] = {}

    def _csv_quote(s: str) -> str:
        if "," in s or '"' in s or "\n" in s or "\r" in s:
            return '"' + s.replace('"', '""') + '"'
        return s

    def fast_make_object_file(self, object_names, image_set_numbers, workspace, settings_group=None):
        if len(object_names) != 1 or self.delimiter_char != ",":
            return orig_make_object_file(self, object_names, image_set_numbers, workspace, settings_group=settings_group)

        m = workspace.measurements
        obj_primary = object_names[0]
        file_name = self.make_objects_file_name(obj_primary, workspace, image_set_numbers[0], settings_group)

        cache_key = (
            id(workspace.pipeline),
            len(workspace.pipeline.modules()),
            id(self),
            obj_primary,
            bool(self.add_metadata.value),
            bool(self.add_filepath.value),
            id(settings_group),
        )
        cached = _feat_cache.get(cache_key)
        if cached is None:
            features = [(ets.IMAGE, ets.IMAGE_NUMBER), (obj_primary, ets.OBJECT_NUMBER)]
            columns = [c[:2] for c in workspace.pipeline.get_measurement_columns()]
            if self.add_metadata.value:
                mdfeatures = [
                    (ets.IMAGE, name)
                    for object_name, name in columns
                    if name.startswith("Metadata_") and object_name == ets.IMAGE
                ]
                mdfeatures.sort()
                features += mdfeatures
            if self.add_filepath.value:
                filefeatures = [
                    (ets.IMAGE, name)
                    for object_name, name in columns
                    if name.startswith(("PathName_", "FileName_")) and object_name == ets.IMAGE
                ]
                filefeatures.sort()
                features += filefeatures
            ofeatures = [feature for col_object, feature in columns if col_object == obj_primary]
            ofeatures = self.filter_columns(ofeatures, obj_primary)
            ofeatures = [(obj_primary, feature_name) for feature_name in ofeatures]
            ofeatures.sort()
            features += ofeatures
            header_line = ",".join(_csv_quote(x[1]) for x in features) + "\n"
            if len(_feat_cache) > 64:
                _feat_cache.clear()
            _feat_cache[cache_key] = (features, header_line)
        else:
            features, header_line = cached

        nans_as_nulls = self.nan_representation == ets.NANS_AS_NULLS

        # Fast C99 single-fwrite path when exporting 1 image set (100% of cp_worker_pool & 1-FOV runs)
        if len(image_set_numbers) == 1:
            img_number = image_set_numbers[0]
            target_path = file_name
            append_mode = 0
            write_hdr = True
            eff_img_number = int(img_number)

            sink = _DIRECT_SHARD_SINK
            if sink is not None:
                shard_dir, override_img_num, need_hdr_map = sink
                base_fn = os.path.basename(file_name)
                target_path = str(shard_dir / base_fn)
                write_hdr = bool(need_hdr_map.get(base_fn, True))
                append_mode = 0 if write_hdr else 1
                eff_img_number = int(override_img_num)

            raw_cnt = m.get_measurement(ets.IMAGE, "Count_%s" % obj_primary, img_number)
            try:
                object_count = int(raw_cnt) if (raw_cnt is not None and raw_cnt and not np.isnan(raw_cnt)) else 0
            except TypeError:
                object_count = 0

            n_cols = len(features)
            if object_count <= 0:
                if write_hdr:
                    with open(target_path, "ab" if append_mode else "wb") as f0:
                        f0.write(header_line.encode("utf-8"))
                    if sink is not None:
                        sink[2][os.path.basename(file_name)] = False
                return

            col_types = np.empty(n_cols, dtype=np.int32)
            col_slots = np.empty(n_cols, dtype=np.int32)
            f64_buf = np.empty((n_cols, object_count), dtype=np.float64)
            i64_list: List[np.ndarray] = []
            str_bytes_list: List[bytes] = []
            n_f64 = 0

            for j, (object_name, feature_name) in enumerate(features):
                if feature_name == ets.IMAGE_NUMBER:
                    col_types[j] = 2
                    col_slots[j] = len(str_bytes_list)
                    str_bytes_list.append(str(eff_img_number).encode("utf-8"))
                elif feature_name == ets.OBJECT_NUMBER:
                    col_types[j] = 1
                    col_slots[j] = len(i64_list)
                    i64_list.append(np.arange(1, object_count + 1, dtype=np.int64))
                elif not m.has_feature(object_name, feature_name):
                    col_types[j] = 2
                    col_slots[j] = len(str_bytes_list)
                    str_bytes_list.append(b"" if nans_as_nulls else b"nan")
                elif object_name == ets.IMAGE:
                    val = m.get_measurement(ets.IMAGE, feature_name, img_number)
                    if val is None:
                        s_val = "" if nans_as_nulls else "None"
                    elif isinstance(val, (float, np.floating)):
                        fv = float(val)
                        s_val = ("" if nans_as_nulls else "nan") if not math.isfinite(fv) else str(val)
                    else:
                        s_val = _csv_quote(str(val))
                    col_types[j] = 2
                    col_slots[j] = len(str_bytes_list)
                    str_bytes_list.append(s_val.encode("utf-8"))
                else:
                    arr = m.get_measurement(object_name, feature_name, img_number)
                    if arr is None:
                        col_types[j] = 2
                        col_slots[j] = len(str_bytes_list)
                        str_bytes_list.append(b"" if nans_as_nulls else b"nan")
                        continue
                    arr_np = np.asarray(arr)
                    if arr_np.ndim == 0:
                        arr_np = arr_np.reshape(1)
                    k_take = min(int(arr_np.shape[0]), object_count)
                    kind = arr_np.dtype.kind
                    if kind in ("i", "u") and k_take == object_count:
                        col_types[j] = 1
                        col_slots[j] = len(i64_list)
                        i64_list.append(np.ascontiguousarray(arr_np[:object_count], dtype=np.int64))
                    elif kind in ("f", "i", "u"):
                        col_types[j] = 0
                        col_slots[j] = n_f64
                        f64_buf[n_f64, :k_take] = arr_np[:k_take]
                        if k_take < object_count:
                            f64_buf[n_f64, k_take:] = np.nan
                        n_f64 += 1
                    else:
                        # Rare string/bool object column fallback: only if constant across objects, else Python fallback
                        col_types[j] = -1
                        break

            if not np.any(col_types == -1):
                i64_buf = np.ascontiguousarray(np.vstack(i64_list), dtype=np.int64) if i64_list else np.zeros((1, object_count), dtype=np.int64)
                n_str = len(str_bytes_list)
                str_arr_type = ctypes.c_char_p * max(n_str, 1)
                c_strs = str_arr_type(*(str_bytes_list if n_str > 0 else [b""]))
                hdr_bytes = header_line.encode("utf-8") if write_hdr else b""
                rc_w = lib.write_object_csv_f64_i64(
                    target_path.encode("utf-8"),
                    int(append_mode),
                    hdr_bytes if write_hdr else None,
                    int(object_count),
                    int(n_cols),
                    _as_ptr_i32(col_types),
                    _as_ptr_i32(col_slots),
                    _as_ptr_f64(f64_buf),
                    _as_ptr_i64(i64_buf),
                    c_strs,
                    1 if nans_as_nulls else 0,
                )
                if rc_w == 0:
                    if sink is not None:
                        sink[2][os.path.basename(file_name)] = False
                    return

        # Fallback multi-image-set or non-numeric object column path
        return orig_make_object_file(self, object_names, image_set_numbers, workspace, settings_group=settings_group)

    ets.ExportToSpreadsheet.make_object_file = fast_make_object_file


# ---------------------------------------------------------------------------
# 12. MeasureImageQuality: Haralick correlation + focus scores (exact, C99)
# ---------------------------------------------------------------------------
def _patch_measure_image_quality(lib: ctypes.CDLL) -> None:
    """Exact C99 replacements for the MeasureImageQuality hot paths.

    * centrosome Haralick (used for the blur "Correlation" at each scale): for a single object covering the
      whole image (MeasureImageQuality's unmasked case) the quantized image and the co-occurrence counts are
      computed in C with NumPy's exact arithmetic; centrosome's own Haralick.__init__ / H3 then run unchanged
      on those inputs. Any other input (masks, multiple objects, non-float32, non-finite) uses centrosome.
    * calculate_focus_scores: CellProfiler's code verbatim, with the two scipy.ndimage grid reductions
      (np.bincount: sequential double accumulation in row-major order) done in C.
    """
    import centrosome.cpmorphology
    import centrosome.haralick as ch
    import cellprofiler.modules.measureimagequality as miq
    orig_init = ch.Haralick.__init__

    def _single_object(labels: np.ndarray) -> bool:
        return labels.ndim == 2 and labels.size > 0 and int(labels.min()) == 1 and int(labels.max()) == 1

    def _fast_eligible(image, labels, nlevels, mask) -> bool:
        return (
            mask is None
            and isinstance(image, np.ndarray)
            and image.ndim == 2
            and image.dtype == np.float32
            and isinstance(labels, np.ndarray)
            and labels.shape == image.shape
            and np.issubdtype(labels.dtype, np.integer)
            and 0 < int(nlevels) <= 127
            and _single_object(labels)
        )

    def _quantize_single(image, nlevels):
        img_c = np.ascontiguousarray(image)
        q = np.empty(img_c.shape, dtype=np.int8)
        if lib.haralick_quantize_single_f32(img_c.ctypes.data, int(img_c.size), int(nlevels), q.ctypes.data) != 0:
            return None
        return q

    def _init_from_quantized(self, image, labels, scale_i, scale_j, nlevels, q) -> bool:
        """Run centrosome's Haralick.__init__ with C-computed quantized image and co-occurrence counts."""
        H, W = q.shape
        nl = q.max() + 1  # same numpy scalar type centrosome.cooccurrence derives
        nl_i = int(nl)
        counts = np.zeros(nl_i * nl_i, dtype=np.int64)
        npairs = int(lib.haralick_cooc_single_i8(q.ctypes.data, H, W, int(scale_i), int(scale_j), nl_i, counts.ctypes.data))
        if npairs < 0:
            return False
        if npairs == 0:
            cooc = (np.zeros((1, nl, nl)), nl)
        else:
            P = counts.reshape(1, nl_i, nl_i)
            pixel_count = np.tile(np.array([float(npairs)])[:, np.newaxis, np.newaxis], (1, nl_i, nl_i))
            cooc = (P.astype(float) / pixel_count.astype(float), nl)
        saved = (ch.normalized_per_object, ch.quantize, ch.cooccurrence)
        ch.normalized_per_object = lambda _image, _labels: None
        ch.quantize = lambda _normalized, _nlevels: q
        ch.cooccurrence = lambda _q, _labels, _si=3, _sj=0: cooc
        try:
            orig_init(self, image, labels, scale_i, scale_j, nlevels, None)
        finally:
            ch.normalized_per_object, ch.quantize, ch.cooccurrence = saved
        return True

    def fast_haralick_init(self, image, labels, scale_i, scale_j, nlevels=8, mask=None):
        if not _fast_eligible(image, labels, nlevels, mask):
            return orig_init(self, image, labels, scale_i, scale_j, nlevels, mask)
        q = _quantize_single(image, nlevels)
        if q is None or not _init_from_quantized(self, image, labels, scale_i, scale_j, nlevels, q):
            return orig_init(self, image, labels, scale_i, scale_j, nlevels, mask)

    ch.Haralick.__init__ = fast_haralick_init

    def fast_calculate_correlation(self, image_group, workspace):
        """CellProfiler's calculate_correlation, quantizing each unmasked image once for all scales."""
        result = []
        for image_name in self.images_to_process(image_group, workspace):
            image = workspace.image_set.get_image(image_name, must_be_grayscale=True)
            pixel_data = image.pixel_data

            image_labels = np.ones(pixel_data.shape, int)
            if image.has_mask:
                image_labels[~image.mask] = 0
            q = _quantize_single(pixel_data, 8) if _fast_eligible(pixel_data, image_labels, 8, None) else None
            for scale_group in image_group.scale_groups:
                scale = scale_group.scale.value

                h = ch.Haralick.__new__(ch.Haralick)
                if q is None or not _init_from_quantized(h, pixel_data, image_labels, 0, scale, 8, q):
                    h = ch.Haralick(pixel_data, image_labels, 0, scale)
                value = h.H3()

                if len(value) != 1 or not np.isfinite(value[0]):
                    value = 0.0
                else:
                    value = float(value)

                workspace.add_measurement(
                    "Image",
                    "{}_{}_{}_{:d}".format(miq.C_IMAGE_QUALITY, miq.F_CORRELATION, image_name, scale),
                    float(value),
                )
                result += [["{} {} @{:d}".format(image_name, miq.F_CORRELATION, scale), "{:.2f}".format(float(value))]]
        return result

    miq.MeasureImageQuality.calculate_correlation = fast_calculate_correlation

    class _F32Stats:
        """NumPy 1.24 statistics of one float32 pixel array (scalars as numpy.float32), each computed once.

        Every method follows the matching NumPy routine's arithmetic: sums are pairwise in float32, _mean divides the
        sum as float64 and rounds, _var divides a float32 array. `ok` is False for data left to NumPy."""

        def __init__(self, pixels):
            self.src = pixels
            self.c = np.ascontiguousarray(pixels)
            self.n = int(self.c.size)
            mm = np.zeros(2, np.float32)
            self.ok = self.n > 0 and lib.minmax_f32(self.c.ctypes.data, self.n, mm.ctypes.data) == 0
            self.min, self.max = mm[0], mm[1]
            self._sq, self._med, self._mean = {}, {}, None
            if self.ok:
                self.sum = np.float32(lib.pairwise_sum_f32(self.c.ctypes.data, self.n, 0, 0.0))

        def mean(self):
            if self._mean is None:
                self._mean = np.float32(self.sum / np.intp(self.n))
            return self._mean

        def sum_sq_dev(self, center):
            """numpy.sum((x - center) ** 2)"""
            k = float(center)
            if k not in self._sq:
                self._sq[k] = np.float32(lib.pairwise_sum_f32(self.c.ctypes.data, self.n, 1, k))
            return self._sq[k]

        def std(self):
            m = np.full((1, 1), self.sum, np.float32)
            np.true_divide(m, np.intp(self.n), out=m, casting="unsafe")
            var = np.float32(self.sum_sq_dev(m[0, 0]) / np.intp(self.n))
            return np.float32(np.sqrt(var))

        def median(self, center=None):
            """numpy.median(x), or numpy.median(abs(x - center))"""
            k = None if center is None else float(center)
            if k not in self._med:
                out = np.zeros(1, np.float32)
                if lib.median_term_f32(self.c.ctypes.data, self.n, int(k is not None), k or 0.0, out.ctypes.data) == 0:
                    self._med[k] = out[0]
                else:
                    self._med[k] = _median(self.c if k is None else np.abs(self.c - center))
            return self._med[k]

        def count_extremes(self):
            out = np.zeros(2, np.int64)
            lib.count_equal2_f32(self.c.ctypes.data, self.n, self.max, self.min, out.ctypes.data)
            return out[0], out[1]

    def _image_stats(image):
        """_F32Stats of an unmasked float32 image, kept on the Image object while its pixel array is the same."""
        px = image.pixel_data
        if image.has_mask or type(px) is not np.ndarray or px.dtype != np.float32 or not px.flags.c_contiguous or px.size == 0:
            return None
        st = getattr(image, "_cp_cuda_f32_stats", None)
        if st is None or st.src is not px:
            st = _F32Stats(px)
            image._cp_cuda_f32_stats = st
        return st if st.ok else None

    orig_saturation = miq.MeasureImageQuality.calculate_saturation

    def fast_calculate_saturation(self, image_group, workspace):
        """CellProfiler's calculate_saturation with the extremes and their counts from the shared statistics."""
        names = list(self.images_to_process(image_group, workspace))
        stats = [_image_stats(workspace.image_set.get_image(nm, must_be_grayscale=True)) for nm in names]
        if any(st is None for st in stats):
            return orig_saturation(self, image_group, workspace)
        result = []
        for image_name, st in zip(names, stats):
            n_max, n_min = st.count_extremes()
            percent_maximal = 100.0 * float(n_max) / float(st.n)
            percent_minimal = 100.0 * float(n_min) / float(st.n)
            for feature, value in ((miq.F_PERCENT_MAXIMAL, percent_maximal), (miq.F_PERCENT_MINIMAL, percent_minimal)):
                workspace.add_measurement(
                    "Image", "{}_{}_{}".format(miq.C_IMAGE_QUALITY, feature, image_name), value
                )
            result += [
                ["{} maximal".format(image_name), "{:.1f} %".format(percent_maximal)],
                ["{} minimal".format(image_name), "{:.1f} %".format(percent_minimal)],
            ]
        return result

    miq.MeasureImageQuality.calculate_saturation = fast_calculate_saturation

    orig_focus = miq.MeasureImageQuality.calculate_focus_scores
    fix = centrosome.cpmorphology.fixup_scipy_ndimage_result

    def fast_calculate_focus_scores(self, image_group, workspace):
        images = []
        for image_name in self.images_to_process(image_group, workspace):
            image = workspace.image_set.get_image(image_name, must_be_grayscale=True)
            if image.dimensions != 2 or image.pixel_data.ndim != 2 or image.pixel_data.dtype != np.float32:
                return orig_focus(self, image_group, workspace)
            images.append((image_name, image))

        result = []
        for image_name, image in images:
            pixel_data = image.pixel_data
            shape = image.pixel_data.shape
            full_c = np.ascontiguousarray(image.pixel_data)
            mask_c = np.ascontiguousarray(image.mask, dtype=np.uint8) if image.has_mask else None
            if image.has_mask:
                pixel_data = pixel_data[image.mask]

            # Image-wide focus score: identical for every scale, computed exactly as CellProfiler does
            focus_score = 0
            st = _image_stats(image)
            if st is not None:
                mean_image_value = st.mean()
                if mean_image_value > 0:
                    focus_score = st.sum_sq_dev(mean_image_value) / (np.product(pixel_data.shape) * mean_image_value)
            elif len(pixel_data):
                mean_image_value = np.mean(pixel_data)
                squared_normalized_image = (pixel_data - mean_image_value) ** 2
                if mean_image_value > 0:
                    focus_score = np.sum(squared_normalized_image) / (np.product(pixel_data.shape) * mean_image_value)

            # Grid sums for every scale in one pass over the image (same per-label accumulation order as
            # np.bincount for each scale), then CellProfiler's per-scale arithmetic unchanged.
            scales = [scale_group.scale.value for scale_group in image_group.scale_groups]
            grids = []
            for scale in scales:
                m, n = (np.array(shape) + scale - 1) // scale
                n_lab = int(m * n + 1)
                grids.append((int(m), int(n), n_lab, np.arange(0, m * n + 1, dtype=np.int32),
                              np.zeros(n_lab, dtype=np.float64), np.zeros(n_lab, dtype=np.int64),
                              np.zeros(n_lab, dtype=np.float64)))
            k = len(grids)
            mask_ptr = mask_c.ctypes.data if mask_c is not None else None
            ms_arr = np.array([g[0] for g in grids], dtype=np.int32)
            ns_arr = np.array([g[1] for g in grids], dtype=np.int32)
            # Pointer tables stay referenced (local names) for the duration of each C call
            sum_ptrs = (ctypes.c_void_p * max(k, 1))(*[g[4].ctypes.data for g in grids])
            cnt_ptrs = (ctypes.c_void_p * max(k, 1))(*[g[5].ctypes.data for g in grids])
            sq_ptrs = (ctypes.c_void_p * max(k, 1))(*[g[6].ctypes.data for g in grids])
            if k and lib.miq_grid_stats_multi_f32(
                full_c.ctypes.data, mask_ptr, int(shape[0]), int(shape[1]), k,
                ms_arr.ctypes.data, ns_arr.ctypes.data, None, ctypes.addressof(sum_ptrs), ctypes.addressof(cnt_ptrs),
            ) != 0:
                return orig_focus(self, image_group, workspace)
            lms = []
            for (_m, _n, _nl, grid_range, sums, cnts, _sq) in grids:
                # scipy.ndimage.mean: bincount sums / bincount counts as float64 (0/0 -> nan for empty labels)
                with np.errstate(invalid="ignore", divide="ignore"):
                    lms.append(fix(sums[grid_range] / np.asanyarray(cnts[grid_range]).astype(np.float64)))
            lm_cs = [np.ascontiguousarray(lm, dtype=np.float64) for lm in lms]
            lm_ptrs = (ctypes.c_void_p * max(k, 1))(*[lm.ctypes.data for lm in lm_cs])
            if k and lib.miq_grid_stats_multi_f32(
                full_c.ctypes.data, mask_ptr, int(shape[0]), int(shape[1]), k,
                ms_arr.ctypes.data, ns_arr.ctypes.data, ctypes.addressof(lm_ptrs), ctypes.addressof(sq_ptrs), None,
            ) != 0:
                return orig_focus(self, image_group, workspace)

            local_focus_score = []
            for (_m, _n, _nl, grid_range, _sums, cnts, sq_sums), local_means in zip(grids, lms):
                grid_mask = (local_means != 0) & ~np.isnan(local_means)
                nz_grid_range = grid_range[grid_mask]
                if len(nz_grid_range) and nz_grid_range[0] == 0:
                    nz_grid_range = nz_grid_range[1:]
                    local_means = local_means[1:]
                    grid_mask = grid_mask[1:]
                local_focus_score += [0]
                if len(nz_grid_range):
                    lsums = fix(sq_sums[nz_grid_range])
                    pixel_counts = fix(cnts[nz_grid_range].astype(np.float64))
                    local_norm_var = lsums / (pixel_counts * local_means[grid_mask])
                    local_norm_median = np.median(local_norm_var)
                    if np.isfinite(local_norm_median) and local_norm_median > 0:
                        local_focus_score[-1] = np.var(local_norm_var) / local_norm_median
            scale = scales[-1] if scales else None

            focus_score_name = "{}_{}_{}".format(miq.C_IMAGE_QUALITY, miq.F_FOCUS_SCORE, image_name)
            workspace.add_measurement("Image", focus_score_name, focus_score)
            result += [["{} focus score @{:d}".format(image_name, scale), focus_score]]
            for idx, scale_group in enumerate(image_group.scale_groups):
                scale = scale_group.scale.value
                local_focus_score_name = "{}_{}_{}_{:d}".format(
                    miq.C_IMAGE_QUALITY, miq.F_LOCAL_FOCUS_SCORE, image_name, scale
                )
                workspace.add_measurement("Image", local_focus_score_name, local_focus_score[idx])
                result += [["{} local focus score @{:d}".format(image_name, scale), local_focus_score[idx]]]
        return result

    miq.MeasureImageQuality.calculate_focus_scores = fast_calculate_focus_scores

    def _median(a):
        """numpy.median, with float32 arrays free of NaN and -0.0 done by exact selection in C."""
        if isinstance(a, np.ndarray) and a.dtype == np.float32 and a.size > 0:
            c = np.ascontiguousarray(a)
            out = np.zeros(1, dtype=np.float32)
            if lib.median_f32_exact(c.ctypes.data, int(c.size), out.ctypes.data) == 0:
                return out[0]
        return np.median(a)

    def _more_than_one_unique(a) -> bool:
        """len(numpy.unique(a)) > 1 without sorting (NumPy 1.24 unique collapses all NaNs into one)."""
        a = np.asarray(a)
        if a.size < 2:
            return False
        if a.dtype.kind == "c":
            return len(np.unique(a)) > 1
        if a.dtype.kind == "f":
            nan = np.isnan(a)
            if nan.any():
                return not bool(nan.all())
        return bool(a.min() != a.max())

    _rps_cache = {}

    def _rps_selection(shape):
        """Pixels (ravel order) whose radius label is one of rps()'s summed labels, and those labels."""
        hit = _rps_cache.get(shape)
        if hit is None:
            radii2 = (np.arange(shape[0]).reshape((shape[0], 1)) ** 2) + (np.arange(shape[1]) ** 2)
            radii2 = np.minimum(radii2, np.flipud(radii2))
            radii2 = np.minimum(radii2, np.fliplr(radii2))
            radii = (np.floor(np.sqrt(radii2)).astype(int) + 1).ravel()
            maxwidth = min(shape[0], shape[1]) / 8.0
            labels = np.arange(2, np.floor(maxwidth)).astype(int).tolist()
            if labels:
                sel = np.flatnonzero((radii >= labels[0]) & (radii <= labels[-1]))
                hit = (labels, sel, radii[sel], labels[-1] + 1)
            else:
                hit = (labels, None, None, 0)
            if len(_rps_cache) > 8:
                _rps_cache.clear()
            _rps_cache[shape] = hit
        return hit

    def fast_rps(img, st=None):
        """centrosome.radial_power_spectrum.rps. Only pixels in the summed radius labels are binned; np.bincount
        adds each label's values in ravel order either way, so the sums are identical."""
        assert img.ndim == 2
        labels, sel, rsel, minlength = _rps_selection(tuple(img.shape))
        scale = st.median(st.mean()) if st is not None and st.max > st.min else 0
        if scale > 0:
            # (img / scale) - mean(img / scale) without the two intermediate images
            m = np.float32(np.float32(lib.pairwise_sum_f32(st.c.ctypes.data, st.n, 2, scale)) / np.intp(st.n))
            centered = np.empty(img.shape, np.float32)
            lib.quot_minus_f32(st.c.ctypes.data, st.n, scale, m, centered.ctypes.data)
            f = rps_mod.fft2(centered)
        else:
            if img.ptp() > 0:
                img = img / _median(abs(img - img.mean()))  # intensity invariant
            f = rps_mod.fft2(img - np.mean(img))
        if len(labels) > 0:
            mag = abs(f.ravel()[sel])
            power = mag ** 2
            magsum = np.bincount(rsel, weights=mag, minlength=minlength)[labels]
            powersum = np.bincount(rsel, weights=power, minlength=minlength)[labels]
            return np.array(labels), np.array(magsum), np.array(powersum)
        return [2], [0], [0]

    import centrosome.radial_power_spectrum as rps_mod
    import scipy.linalg

    def fast_calculate_power_spectrum(self, image_group, workspace):
        result = []
        for image_name in self.images_to_process(image_group, workspace):
            image = workspace.image_set.get_image(image_name, must_be_grayscale=True)

            if image.dimensions == 3:
                continue

            pixel_data = image.pixel_data

            if image.has_mask:
                pixel_data = np.array(pixel_data)  # make a copy
                masked_pixels = pixel_data[image.mask]
                pixel_count = np.product(masked_pixels.shape)
                if pixel_count > 0:
                    pixel_data[~image.mask] = np.mean(masked_pixels)
                else:
                    pixel_data[~image.mask] = 0

            st = _image_stats(image)
            radii, magnitude, power = fast_rps(pixel_data, st)
            if sum(magnitude) > 0 and (st.max != st.min if st is not None else _more_than_one_unique(pixel_data)):
                valid = magnitude > 0
                radii = radii[valid].reshape((-1, 1))
                power = power[valid].reshape((-1, 1))
                if radii.shape[0] > 1:
                    idx = np.isfinite(np.log(power))
                    powerslope = scipy.linalg.basic.lstsq(
                        np.hstack(
                            (
                                np.log(radii)[idx][:, np.newaxis],
                                np.ones(radii.shape)[idx][:, np.newaxis],
                            )
                        ),
                        np.log(power)[idx][:, np.newaxis],
                    )[0][0]
                else:
                    powerslope = 0
            else:
                powerslope = 0

            workspace.add_measurement(
                "Image",
                "{}_{}_{}".format(miq.C_IMAGE_QUALITY, miq.F_POWER_SPECTRUM_SLOPE, image_name),
                powerslope,
            )
            result += [["{} {}".format(image_name, miq.F_POWER_SPECTRUM_SLOPE), "{:.1f}".format(float(powerslope))]]
        return result

    miq.MeasureImageQuality.calculate_power_spectrum = fast_calculate_power_spectrum

    def fast_run_intensity_measurement(self, image_name, workspace):
        """CellProfiler's run_intensity_measurement with the two medians done by exact selection."""
        image = workspace.image_set.get_image(image_name, must_be_grayscale=True)
        pixels = image.pixel_data
        if image.has_mask:
            pixels = pixels[image.mask]

        volumetric = workspace.pipeline.volumetric()
        area_text, area_measurement = (
            ("Volume", miq.F_TOTAL_VOLUME) if volumetric else ("Area", miq.F_TOTAL_AREA)
        )

        pixel_count = np.product(pixels.shape)
        if pixel_count == 0:
            pixel_sum = 0
            pixel_mean = 0
            pixel_std = 0
            pixel_mad = 0
            pixel_median = 0
            pixel_min = 0
            pixel_max = 0
        elif _image_stats(image) is not None:
            st = _image_stats(image)
            pixel_sum = st.sum
            pixel_mean = pixel_sum / float(pixel_count)
            pixel_std = st.std()
            pixel_median = st.median()
            pixel_mad = st.median(pixel_median)
            pixel_min = st.min
            pixel_max = st.max
        else:
            pixel_sum = np.sum(pixels)
            pixel_mean = pixel_sum / float(pixel_count)
            pixel_std = np.std(pixels)
            pixel_median = _median(pixels)
            pixel_mad = _median(np.abs(pixels - pixel_median))
            pixel_min = np.min(pixels)
            pixel_max = np.max(pixels)

        m = workspace.measurements
        for feature, value in (
            (area_measurement, pixel_count),
            (miq.F_TOTAL_INTENSITY, pixel_sum),
            (miq.F_MEAN_INTENSITY, pixel_mean),
            (miq.F_MEDIAN_INTENSITY, pixel_median),
            (miq.F_STD_INTENSITY, pixel_std),
            (miq.F_MAD_INTENSITY, pixel_mad),
            (miq.F_MAX_INTENSITY, pixel_max),
            (miq.F_MIN_INTENSITY, pixel_min),
        ):
            m.add_image_measurement("_".join((miq.C_IMAGE_QUALITY, feature, image_name)), value)

        return [
            ["{} {}".format(image_name, feature_name), "{:.2f}".format(value)]
            for feature_name, value in (
                ("Total intensity", pixel_sum),
                ("Mean intensity", pixel_mean),
                ("Median intensity", pixel_median),
                ("Std intensity", pixel_std),
                ("MAD intensity", pixel_mad),
                ("Min intensity", pixel_min),
                ("Max intensity", pixel_max),
                ("Total {}".format(area_text), pixel_count),
            )
        ]

    miq.MeasureImageQuality.run_intensity_measurement = fast_run_intensity_measurement


def _patch_object_relations(lib: ctypes.CDLL) -> None:
    """Exact replacements for CellProfiler's object bookkeeping, used by every Identify module.

    * Objects.histogram_from_ijv / histogram_from_labels: per-pixel (parent, child) overlap counts. The
      originals multiply / densify float64 sparse matrices of ones; the entries are integer counts, so a dense
      parent map plus np.bincount gives identical float64 values.
    * Objects.center_of_mass and identify.add_object_location_measurements: scipy.ndimage.center_of_mass on an
      all-ones image sums integer coordinates (exact in any order below 2^53); one C pass gives the same
      counts and sums, and float64 division gives the same centers. np.unique(labels) becomes label presence.
    Anything unusual (overlapping parents, 3-D, negative or very sparse labels) uses CellProfiler's code.
    """
    import cellprofiler_core.object as cpo
    import cellprofiler_core.utilities.core.module.identify as cp_identify
    from cellprofiler_core.constants.measurement import M_LOCATION_CENTER_X, M_LOCATION_CENTER_Y, M_NUMBER_OBJECT_NUMBER

    orig_hist_ijv = cpo.Objects.histogram_from_ijv
    orig_hist_labels = cpo.Objects.histogram_from_labels
    orig_com = cpo.Objects.center_of_mass
    orig_add_loc = cp_identify.add_object_location_measurements

    def fast_histogram_from_ijv(parent_ijv, child_ijv):
        parent_count = 0 if (parent_ijv.shape[0] == 0) else np.max(parent_ijv[:, 2])
        child_count = 0 if (child_ijv.shape[0] == 0) else np.max(child_ijv[:, 2])
        if parent_count == 0 or child_count == 0:
            return orig_hist_ijv(parent_ijv, child_ijv)
        if not (np.issubdtype(parent_ijv.dtype, np.integer) and np.issubdtype(child_ijv.dtype, np.integer)):
            return orig_hist_ijv(parent_ijv, child_ijv)
        if parent_ijv.min() < 0 or child_ijv.min() < 0 or parent_ijv[:, 2].min() < 1 or child_ijv[:, 2].min() < 1:
            return orig_hist_ijv(parent_ijv, child_ijv)
        dim_i = int(max(np.max(parent_ijv[:, 0]), np.max(child_ijv[:, 0]))) + 1
        dim_j = int(max(np.max(parent_ijv[:, 1]), np.max(child_ijv[:, 1]))) + 1
        n_pix = dim_i * dim_j
        P, C = int(parent_count) + 1, int(child_count) + 1
        if n_pix > 64 * (parent_ijv.shape[0] + child_ijv.shape[0]) + 4096 or P * C > 50_000_000:
            return orig_hist_ijv(parent_ijv, child_ijv)
        lin_p = parent_ijv[:, 0].astype(np.int64) * dim_j + parent_ijv[:, 1]
        pmap = np.zeros(n_pix, dtype=np.int64)
        pmap[lin_p] = parent_ijv[:, 2]
        if np.count_nonzero(pmap) != parent_ijv.shape[0]:
            return orig_hist_ijv(parent_ijv, child_ijv)  # a pixel carries more than one parent entry
        pc = pmap[child_ijv[:, 0].astype(np.int64) * dim_j + child_ijv[:, 1]]
        keep = pc > 0
        flat = pc[keep] * C + child_ijv[keep, 2].astype(np.int64)
        return np.bincount(flat, minlength=P * C).reshape(P, C).astype(np.float64)

    def fast_histogram_from_labels(parent_labels, child_labels):
        if parent_labels.ndim != 2 or child_labels.ndim != 2 or not (
            np.issubdtype(parent_labels.dtype, np.integer) and np.issubdtype(child_labels.dtype, np.integer)
        ) or np.uint64 in (parent_labels.dtype, child_labels.dtype):
            return orig_hist_labels(parent_labels, child_labels)
        parent_count = np.max(parent_labels)
        child_count = np.max(child_labels)
        if parent_count < 0 or child_count < 0 or (int(parent_count) + 1) * (int(child_count) + 1) > 50_000_000:
            return orig_hist_labels(parent_labels, child_labels)
        common_shape = np.minimum(parent_labels.shape, child_labels.shape)
        parent_labels = parent_labels[0 : common_shape[0], 0 : common_shape[1]]
        child_labels = child_labels[0 : common_shape[0], 0 : common_shape[1]]
        not_zero = (parent_labels > 0) & (child_labels > 0)
        P, C = int(parent_count) + 1, int(child_count) + 1
        flat = parent_labels[not_zero].astype(np.int64) * C + child_labels[not_zero].astype(np.int64)
        return np.bincount(flat, minlength=P * C).reshape(P, C).astype(np.float64)

    def _label_sums(labels):
        """(count, sum_i, sum_j) per label value 0..max, or None to use SciPy."""
        if labels.ndim != 2 or labels.size == 0 or labels.dtype.kind not in "iu":
            return None
        if labels.dtype in (np.int32, np.int64):
            lab = np.ascontiguousarray(labels)
        elif labels.dtype.itemsize < 4 or (labels.dtype == np.uint32 and int(labels.max()) < 2 ** 31):
            lab = labels.astype(np.int32)
        elif labels.dtype.kind == "u" and int(labels.max()) >= 2 ** 63:
            return None
        else:
            lab = labels.astype(np.int64)
        nlab = int(lab.max()) + 1
        if nlab > 4 * lab.size + 1024:
            return None
        cnt = np.empty(nlab, np.int64); si = np.empty(nlab, np.int64); sj = np.empty(nlab, np.int64)
        fn = lib.label_com_2d_i32 if lab.dtype == np.int32 else lib.label_com_2d_i64
        if fn(lab.ctypes.data, int(lab.shape[0]), int(lab.shape[1]), nlab, cnt.ctypes.data, si.ctypes.data, sj.ctypes.data) != 0:
            return None
        return cnt, si, sj

    def _centers(sums, index):
        cnt, si, sj = sums
        idx = np.asarray(index, dtype=np.int64)
        inside = (idx >= 0) & (idx < cnt.size)
        n = np.where(inside, cnt[np.where(inside, idx, 0)], 0).astype(np.float64)
        yi = np.where(inside, si[np.where(inside, idx, 0)], 0).astype(np.float64)
        xj = np.where(inside, sj[np.where(inside, idx, 0)], 0).astype(np.float64)
        with np.errstate(invalid="ignore", divide="ignore"):
            return np.stack([yi / n, xj / n], axis=1)

    def fast_center_of_mass(self):
        labels = self.segmented
        sums = _label_sums(labels)
        if sums is None or sums[0].min() < 0:
            return orig_com(self)
        index = np.flatnonzero(sums[0])
        if index.size and index[0] == 0:
            index = index[1:]
        if index.size == 0:
            return orig_com(self)
        return _centers(sums, index)

    def fast_add_object_location_measurements(measurements, object_name, labels, object_count=None):
        if object_count is None:
            object_count = np.max(labels)
        sums = _label_sums(labels) if object_count else None
        if sums is None:
            return orig_add_loc(measurements, object_name, labels, object_count)
        centers = _centers(sums, list(range(1, object_count + 1))).reshape((object_count, 2))
        number = np.arange(1, object_count + 1)
        measurements.add_measurement(object_name, M_LOCATION_CENTER_X, centers[:, 1])
        measurements.add_measurement(object_name, M_LOCATION_CENTER_Y, centers[:, 0])
        measurements.add_measurement(object_name, M_NUMBER_OBJECT_NUMBER, number)

    cpo.Objects.histogram_from_ijv = staticmethod(fast_histogram_from_ijv)
    cpo.Objects.histogram_from_labels = staticmethod(fast_histogram_from_labels)
    cpo.Objects.center_of_mass = fast_center_of_mass
    cp_identify.add_object_location_measurements = fast_add_object_location_measurements
    import importlib
    for mod_name in (
        "cellprofiler.modules.identifytertiaryobjects", "cellprofiler.modules.maskobjects",
        "cellprofiler.modules.combineobjects", "cellprofiler.modules.expandorshrinkobjects",
        "cellprofiler.modules.untangleworms", "cellprofiler.modules.splitormergeobjects",
        "cellprofiler.modules.identifyobjectsmanually", "cellprofiler.modules.identifyobjectsingrid",
        "cellprofiler.modules.straightenworms", "cellprofiler_core.modules.namesandtypes",
        "cellprofiler_core.modules.loaddata",
    ):
        try:
            m = importlib.import_module(mod_name)
        except Exception:
            continue
        if getattr(m, "add_object_location_measurements", None) is orig_add_loc:
            m.add_object_location_measurements = fast_add_object_location_measurements


def _patch_centrosome_otsu(lib: ctypes.CDLL) -> None:
    """Exact replacement for centrosome.threshold.get_otsu_threshold (weighted variance).

    Stock sorts every pixel after log-transforming it. Here the float32 pixels are radix-sorted and
    collapsed into runs of equal values first; centrosome's own log_transform runs on the distinct
    values (it is elementwise apart from min/max, so this gives the same numbers), and the C kernel
    replays otsu/otsu3 (running variance, cumulative sums, score grid, first argmin) over the runs
    in the same order and precision. If the transformed values are not non-decreasing, or anything
    is not finite, the stock function runs instead.
    """
    try:
        import centrosome.threshold as cth
    except Exception:
        return
    orig = cth.get_otsu_threshold
    if getattr(orig, "_cp_cuda_exact", False):
        return
    bufs: Dict[int, Tuple[np.ndarray, np.ndarray]] = {}

    def fast_get_otsu_threshold(
        image, mask=None, two_class_otsu=True, use_weighted_variance=True, assign_middle_to_foreground=True
    ):
        if use_weighted_variance and isinstance(image, np.ndarray) and image.dtype == np.float32:
            data = image[mask] if mask is not None else image.ravel()
            data = np.ascontiguousarray(data, dtype=np.float32)
            n_in = int(data.size)
            b = bufs.get(n_in)
            if b is None:
                if len(bufs) >= 4:
                    bufs.clear()
                b = (np.empty(max(n_in, 1), np.float32), np.empty(max(n_in, 1), np.int64))
                bufs[n_in] = b
            uniq, counts = b
            nu = ctypes.c_int64(0)
            n = int(lib.otsu_sorted_runs_f32(data.ctypes.data, n_in, uniq.ctypes.data, counts.ctypes.data,
                                             ctypes.byref(nu)))
            if n == 0:
                return 1
            if n >= 2:
                k = int(nu.value)
                y, d = cth.log_transform(uniq[:k].copy())
                y = np.ascontiguousarray(y, dtype=np.float64)
                out = np.zeros(2, np.float64)
                if lib.otsu_runs_f64(y.ctypes.data, counts.ctypes.data, k, n, 0 if two_class_otsu else 1,
                                     out.ctypes.data) == 0:
                    if two_class_otsu or assign_middle_to_foreground:
                        threshold = out[0]
                    else:
                        threshold = out[1]
                    return cth.inverse_log_transform(threshold, d)
        return orig(image, mask, two_class_otsu=two_class_otsu, use_weighted_variance=use_weighted_variance,
                    assign_middle_to_foreground=assign_middle_to_foreground)

    fast_get_otsu_threshold.args = orig.args
    fast_get_otsu_threshold._cp_cuda_exact = True
    fast_get_otsu_threshold._cp_cuda_orig = orig
    cth.get_otsu_threshold = fast_get_otsu_threshold


def _patch_scipy_ndimage(lib: ctypes.CDLL) -> None:
    """Exact C paths for two scipy.ndimage 1.9 internals used all over CellProfiler and centrosome.

    `_measurements._select` (minimum/maximum/extrema and their positions per label) argsorts the whole image; ties
    between equal extremes are resolved by NumPy 1.24's introsort, which the C kernel replays. `_filters.correlate1d`
    (every Gaussian filter) with symmetric weights keeps SciPy's order of additions. Anything else (medians, scalar or
    missing index, NaN, -0.0, 3-D, other dtypes or border modes) goes to SciPy.
    """
    import scipy
    import scipy.ndimage._filters as flt
    import scipy.ndimage._measurements as mea

    if not scipy.__version__.startswith("1.9.") or getattr(mea._select, "_cp_cuda_exact", False):
        return
    orig_select, orig_corr = mea._select, flt.correlate1d
    replay_ok = np.__version__.startswith("1.24.")

    def _select(input, labels=None, index=None, find_min=False, find_max=False,
                find_min_positions=False, find_max_positions=False, find_median=False):
        find_pos = find_min_positions or find_max_positions
        if (
            not find_median and labels is not None and index is not None and not np.isscalar(index)
            and type(input) is np.ndarray and type(labels) is np.ndarray and input.dtype.char in "fd"
            and labels.dtype.kind in "iu" and labels.dtype.isnative and input.shape == labels.shape
            and 0 < input.size < 2 ** 31 and (replay_ok or not find_pos)
        ):
            lmax = int(labels.max())
            if lmax <= labels.size and (labels.dtype.kind == "u" or int(labels.min()) >= 0):
                idxs = np.asanyarray(index, np.int_).copy()
                found = (idxs >= 0) & (idxs <= lmax)
                idxs[~found] = lmax + 1
                nlab = lmax + 2
                v = np.ascontiguousarray(input, dtype=np.float64)
                lb = np.ascontiguousarray(labels, dtype=np.int32)
                need = np.zeros(nlab, np.uint8)
                need[idxs] = 1
                mins, maxs = np.zeros(nlab), np.zeros(nlab)
                minpos = np.zeros(nlab, np.int64) if find_min_positions else None
                maxpos = np.zeros(nlab, np.int64) if find_max_positions else None
                if lib.nd_select_labels_f64(
                    v.ctypes.data, lb.ctypes.data, v.size, nlab, need.ctypes.data, mins.ctypes.data, maxs.ctypes.data,
                    minpos.ctypes.data if find_min_positions else None,
                    maxpos.ctypes.data if find_max_positions else None,
                ) == 0:
                    result = []
                    if find_min:
                        result += [mins.astype(input.dtype)[idxs]]
                    if find_min_positions:
                        result += [minpos[idxs]]
                    if find_max:
                        result += [maxs.astype(input.dtype)[idxs]]
                    if find_max_positions:
                        result += [maxpos[idxs]]
                    return result
        return orig_select(input, labels, index, find_min, find_max, find_min_positions, find_max_positions, find_median)

    def correlate1d(input, weights, axis=-1, output=None, mode="reflect", cval=0.0, origin=0):
        code = {"nearest": 0, "reflect": 2, "grid-mirror": 2, "constant": 4}.get(mode) if isinstance(mode, str) else None
        if (
            code is not None and origin == 0 and type(input) is np.ndarray and input.ndim == 2 and input.size > 0
            and input.dtype.char in "fd" and input.dtype.isnative and input.flags.c_contiguous
            and axis in (0, 1, -1, -2)
            and (output is None or (
                type(output) is np.ndarray and output.shape == input.shape and output.dtype.char in "fd"
                and output.dtype.isnative and output.flags.c_contiguous and output.flags.writeable
                and (output is input or not np.may_share_memory(output, input))))
        ):
            w = np.asarray(weights)
            if w.ndim == 1 and w.size % 2 == 1 and w.dtype.kind in "fiu":
                w = np.ascontiguousarray(w, dtype=np.float64)
                out = np.empty_like(input) if output is None else output
                if lib.correlate1d_sym_2d(
                    input.ctypes.data, int(input.dtype.char == "f"), input.shape[0], input.shape[1], axis % 2,
                    w.ctypes.data, w.size, code, float(cval), out.ctypes.data, int(out.dtype.char == "f"),
                ) == 0:
                    return out
        return orig_corr(input, weights, axis, output, mode, cval, origin)

    _select._cp_cuda_exact = True
    correlate1d.__doc__ = orig_corr.__doc__
    mea._select = _select
    flt.correlate1d = correlate1d
    scipy.ndimage.correlate1d = correlate1d


def _patch_skimage_watershed(lib: ctypes.CDLL) -> None:
    """Replace scikit-image 0.18's Cython watershed_raveled with an exact C replica (same binary heap and
    (value, age) ordering, so identical labels including ties between equal-valued markers). Only the plain
    case (compactness 0, no watershed lines) is replaced; skimage's own Python wrapper still pads, ravels and
    builds the neighbor offsets. Used by IdentifyPrimaryObjects declumping and IdentifySecondaryObjects."""
    import types
    import skimage
    import skimage.segmentation._watershed as wsmod

    if not skimage.__version__.startswith("0.18."):
        return
    orig_cy = wsmod._watershed_cy
    if getattr(orig_cy, "_cp_cuda_exact", False):
        return

    def watershed_raveled(image, marker_locations, structure, mask, strides, compactness, output, wsl):
        out = output
        if (
            compactness > 0 or wsl or not isinstance(out, np.ndarray) or out.dtype != np.int32
            or not out.flags.c_contiguous or not out.flags.writeable
        ):
            return orig_cy.watershed_raveled(image, marker_locations, structure, mask, strides, compactness, output, wsl)
        im = np.ascontiguousarray(image, dtype=np.float64)
        ml = np.ascontiguousarray(marker_locations, dtype=np.int64)
        st = np.ascontiguousarray(structure, dtype=np.int64)
        mk = np.ascontiguousarray(mask, dtype=np.bool_).view(np.uint8)
        if lib.watershed_raveled_exact(im.ctypes.data, ml.ctypes.data, int(ml.size), st.ctypes.data, int(st.size),
                                       mk.ctypes.data, out.ctypes.data, int(im.size)) != 0:
            raise MemoryError("watershed heap allocation failed")

    wsmod._watershed_cy = types.SimpleNamespace(watershed_raveled=watershed_raveled, _cp_cuda_exact=True)


def apply_cp_accel_patches(
    so_path: Optional[Path] = None,
    enable_fast_tiff: bool = True,
    enable_fast_measurements: bool = True,
) -> ctypes.CDLL:
    """Install all exact CellProfiler 4.2.8 CPU/GPU acceleration patches (idempotent)."""
    global _PATCHED
    lib = load_cp_kernels(so_path)
    if _PATCHED:
        return lib
    if enable_fast_tiff:
        _patch_file_image()
    if enable_fast_measurements:
        from .fast_measurements import patch_fast_measurements
        patch_fast_measurements()
    _patch_cellprofiler_objects(lib)
    _patch_centrosome_primitives(lib)
    _patch_enhance_speckles(lib)
    _patch_correct_illumination_calculate()
    _patch_measure_colocalization(lib)
    _patch_measure_granularity(lib)
    _patch_measure_texture(lib)
    _patch_zernike(lib)
    _patch_measure_object_intensity(lib)
    _patch_measure_intensity_distribution(lib)
    _patch_measure_object_neighbors(lib)
    _patch_segmentation_and_threshold(lib)
    _patch_measure_object_size_shape(lib)
    _patch_export_to_spreadsheet(lib)
    _patch_measure_image_quality(lib)
    _patch_object_relations(lib)
    _patch_skimage_watershed(lib)
    _patch_centrosome_otsu(lib)
    _patch_scipy_ndimage(lib)
    _PATCHED = True
    return lib
