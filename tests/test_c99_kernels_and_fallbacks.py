"""Container C99 kernel parity, IEEE-754 Trap #1-#5 regression, and 3D/masked fallback guard tests."""
from __future__ import annotations

import os
from pathlib import Path
import subprocess

from cellprofiler_cuda.runner import (
    CONTAINER_PKG_MOUNT,
    CONTAINER_PKG_ROOT,
    CP_DOCKER_IMAGE,
    PKG_DIR,
    c99_source_hash,
    ensure_cp_accel_so,
)
from cellprofiler_cuda.runtime_resources import docker_user_flags


def test_c99_kernels_traps_and_non_jump_fallbacks_in_container() -> None:
    """Verify C99 kernels, Traps #1-#5, 0-ULP Li threshold, and 3D/masked fallbacks inside CP 4.2.8."""
    so_path = ensure_cp_accel_so()
    assert so_path.is_file() and c99_source_hash() in so_path.name

    script = r"""
import ctypes, sys
import numpy as np
import scipy.ndimage
import skimage.filters
import skimage.morphology
import mahotas.features.texture as mht

import cellprofiler_core.preferences as cpprefs
cpprefs.set_headless()
from cellprofiler_core.image import Image as CPImage, ImageSet
from cellprofiler_core.object import Objects, ObjectSet
from cellprofiler_core.pipeline import Pipeline
from cellprofiler_core.workspace import Workspace
from cellprofiler_core.measurement import Measurements
import centrosome.zernike as cz
from centrosome.cpmorphology import distance_to_edge, maximum_position_of_labels
import cellprofiler.modules.measurecolocalization as mc
import cellprofiler.modules.measuretexture as mt
import cellprofiler.modules.measuregranularity as mg
import cellprofiler.modules.measureobjectintensitydistribution as moid

from cellprofiler_cuda.kernels.cp_patch import (
    load_cp_kernels, apply_cp_accel_patches,
    _as_ptr_f32, _as_ptr_f64, _as_ptr_i32, _as_ptr_u8,
)

lib = load_cp_kernels()
rng = np.random.default_rng(12345)

# Capture unpatched references before installing monkey-patches
orig_bis = mc.MeasureColocalization.bisection_costes
cz_orig_fn = cz.zernike
orig_li = skimage.filters.threshold_li

apply_cp_accel_patches(enable_fast_tiff=False)

# 1. Trap #1: bisection_costes exact valid & thresholds on float32 with rational uint16 boundary ties
fi = rng.uniform(0.001, 0.25, size=200000).astype(np.float32)
si = (0.4 * fi + rng.uniform(0.001, 0.15, size=200000)).astype(np.float32)
fi[:2000] = np.float32(346.0 / 65535.0)
mod_mc = mc.MeasureColocalization()
t_orig = orig_bis(mod_mc, fi, si, 65535)
t_fast = mc.MeasureColocalization.bisection_costes(mod_mc, fi, si, 65535)
assert t_orig == t_fast, f"Costes mismatch: {t_orig} vs {t_fast}"

# 2. Trap #3: RWC dense ranks C-order stability & exact parity vs np.lexsort
vals = (rng.integers(0, 50, size=50000).astype(np.float32)) / np.float32(50.0)
lbls = rng.integers(1, 20, size=50000, dtype=np.int32)
[r_ord] = np.lexsort(([lbls], [vals]))
r_u = np.hstack([[False], vals[r_ord[:-1]] != vals[r_ord[1:]]])
ref_ranks = np.zeros(vals.shape, dtype=np.int32)
ref_ranks[r_ord] = np.cumsum(r_u).astype(np.int32)
out_ranks = np.empty(vals.size, dtype=np.int32)
c_max = ctypes.c_int32(0)
assert lib.rwc_dense_ranks_f32(_as_ptr_f32(vals), vals.size, _as_ptr_i32(out_ranks), ctypes.byref(c_max)) == 0
assert np.array_equal(out_ranks, ref_ranks) and int(c_max.value) == int(ref_ranks.max())

# 3. Trap #4: Granularity CSR endpoint convention < 1e-14 vs scipy.ndimage.map_coordinates
H, W = 256, 256
sub = 0.25
new_shape = np.array([H, W], dtype=float) * sub
rec_h, rec_w = int(np.ceil(new_shape[0])), int(np.ceil(new_shape[1]))
labels = np.zeros((H, W), dtype=np.int32)
for k in range(1, 25):
    cy = 15 + ((k - 1) // 6) * 55
    cx = 15 + ((k - 1) % 6) * 40
    labels[cy:cy+25, cx:cx+20] = k
rec_sub = rng.uniform(0.0, 1.0, size=(rec_h, rec_w)).astype(np.float64)
ii, jj = np.mgrid[0:H, 0:W].astype(float)
ii *= float(new_shape[0] - 1) / float(H - 1)
jj *= float(new_shape[1] - 1) / float(W - 1)
rec_full = scipy.ndimage.map_coordinates(rec_sub, (ii, jj), order=1)
ref_means = np.asarray(scipy.ndimage.mean(rec_full, labels, np.arange(1, 25)), dtype=np.float64)
indptr = np.empty(25, dtype=np.int32)
c_nnz = ctypes.c_int64(0)
assert lib.granularity_build_csr(_as_ptr_i32(labels), H, W, rec_h, rec_w, float(new_shape[0]), float(new_shape[1]), 24, _as_ptr_i32(indptr), None, None, ctypes.byref(c_nnz)) == 0
indices = np.empty(c_nnz.value, dtype=np.int32)
data = np.empty(c_nnz.value, dtype=np.float64)
assert lib.granularity_build_csr(_as_ptr_i32(labels), H, W, rec_h, rec_w, float(new_shape[0]), float(new_shape[1]), 24, _as_ptr_i32(indptr), _as_ptr_i32(indices), _as_ptr_f64(data), ctypes.byref(c_nnz)) == 0
areas = np.bincount(labels.ravel(), minlength=25)[1:25].astype(np.int32)
out_means = np.empty(24, dtype=np.float64)
lib.granularity_csr_matvec_f64(24, _as_ptr_i32(indptr), _as_ptr_i32(indices), _as_ptr_f64(data), _as_ptr_f64(rec_sub), _as_ptr_i32(areas), _as_ptr_f64(out_means))
assert np.max(np.abs(out_means - ref_means)) < 1e-14

# 4. 0-ULP bit-exact threshold_li on float32
img_li = rng.uniform(0.001, 0.9, size=(256, 256)).astype(np.float32)
assert orig_li(img_li) == skimage.filters.threshold_li(img_li)

# 5. Trap #2: Zernike zero-FMA parity (< 1e-12) against stock centrosome.zernike
z_lbl = np.zeros((256, 256), dtype=np.int32)
k = 1
for gy in range(4):
    for gx in range(4):
        cy, cx = 32 + gy * 60, 32 + gx * 60
        rad = 10 + ((gy * 4 + gx) % 11)
        yy, xx = np.ogrid[:256, :256]
        z_lbl[(yy - cy)**2 + (xx - cx)**2 <= rad**2] = k
        k += 1
z_idx = cz.get_zernike_indexes(10)
idx_arr = np.arange(1, k, dtype=np.int32)
assert np.max(np.abs(cz_orig_fn(z_idx, z_lbl, idx_arr) - cz.zernike(z_idx, z_lbl, idx_arr))) < 1e-12

# 6. Fallback guards: Masked 2D image in MeasureTexture & MeasureObjectIntensityDistribution must fall back cleanly
pipe = Pipeline()
m_meas = Measurements()
im_set = ImageSet(0, {}, False)
mask_2d = np.ones((64, 64), dtype=bool)
mask_2d[:16, :16] = False
px_2d = rng.uniform(0.0, 1.0, size=(64, 64)).astype(np.float32)
im_set.add("MaskedDNA", CPImage(px_2d, mask=mask_2d))

obj_set = ObjectSet()
objs = Objects()
seg_2d = np.zeros((64, 64), dtype=np.int32)
seg_2d[10:30, 10:30] = 1
seg_2d[35:55, 35:55] = 2
objs.segmented = seg_2d
obj_set.add_objects(objs, "Cells")

mod_mt = mt.MeasureTexture()
mod_mt.images_list.value = "MaskedDNA"
mod_mt.objects_list.value = "Cells"
mod_mt.gray_levels.value = 256
ws_mt = Workspace(pipe, mod_mt, im_set, obj_set, m_meas, None)
mod_mt.run(ws_mt)
assert m_meas.has_feature("Image", "Texture_AngularSecondMoment_MaskedDNA_3_00_256")

# Also verify non-256 gray_levels (64) and 3D volumetric fallback guard
im_set.add("UnmaskedDNA", CPImage(px_2d))
mod_mt64 = mt.MeasureTexture()
mod_mt64.images_list.value = "UnmaskedDNA"
mod_mt64.objects_list.value = "Cells"
mod_mt64.gray_levels.value = 64
ws_mt64 = Workspace(pipe, mod_mt64, im_set, obj_set, m_meas, None)
mod_mt64.run(ws_mt64)
assert m_meas.has_feature("Image", "Texture_AngularSecondMoment_UnmaskedDNA_3_00_64")

px_3d = rng.uniform(0.0, 1.0, size=(4, 24, 24)).astype(np.float32)
im_set.add("Vol3DDNA", CPImage(px_3d, dimensions=3))
mod_mt3d = mt.MeasureTexture()
mod_mt3d.images_list.value = "Vol3DDNA"
mod_mt3d.images_or_objects.value = mt.IO_IMAGES
ws_mt3d = Workspace(pipe, mod_mt3d, im_set, obj_set, m_meas, None)
mod_mt3d.run(ws_mt3d)
assert any("Vol3DDNA" in f for f in m_meas.get_feature_names("Image"))

mod_moid = moid.MeasureObjectIntensityDistribution()
mod_moid.images_list.value = "MaskedDNA"
mod_moid.objects[0].object_name.value = "Cells"
ws_moid = Workspace(pipe, mod_moid, im_set, obj_set, m_meas, None)
mod_moid.run(ws_moid)
assert m_meas.has_feature("Cells", "RadialDistribution_FracAtD_MaskedDNA_1of4")

print("ALL_CONTAINER_C99_AND_FALLBACK_TESTS_PASSED")
"""
    cmd = [
        "docker", "run", "--rm", "--cpus=2", *docker_user_flags(),
        "-e", "HOME=/tmp",
        "-e", "MPLCONFIGDIR=/tmp/mpl",
        "-e", f"PYTHONPATH={CONTAINER_PKG_ROOT}",
        "-e", "PYTHONHASHSEED=0",
        "-v", f"{PKG_DIR.resolve()}:{CONTAINER_PKG_MOUNT}:ro",
        "--entrypoint", "/opt/venv/bin/python3",
        CP_DOCKER_IMAGE,
        "-c", script,
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    assert proc.returncode == 0, f"Container test failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    assert "ALL_CONTAINER_C99_AND_FALLBACK_TESTS_PASSED" in proc.stdout
