"""Container C99 kernel parity, IEEE-754 Trap #1-#5 regression, and 3D/masked fallback guard tests."""
from __future__ import annotations

import os
from pathlib import Path
import subprocess

from cellprofiler_fast.runner import (
    CONTAINER_PKG_MOUNT,
    CONTAINER_PKG_ROOT,
    CP_DOCKER_IMAGE,
    PKG_DIR,
    c99_source_hash,
    ensure_cp_accel_so,
)
from cellprofiler_fast.runtime_resources import docker_user_flags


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

from cellprofiler_fast.kernels.cp_patch import (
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


def test_measure_image_quality_exact_in_container() -> None:
    """The exact MeasureImageQuality paths (Haralick correlation, focus scores, power spectrum, intensity
    medians) must reproduce CellProfiler 4.2.8 bit for bit: every ImageQuality measurement (same type and
    bytes) and every centrosome Haralick feature."""
    so_path = ensure_cp_accel_so()
    assert so_path.is_file() and c99_source_hash() in so_path.name
    script = r"""
import numpy as np
import cellprofiler_core.preferences as cpprefs
cpprefs.set_headless()
from cellprofiler_core.image import Image as CPImage, ImageSetList
from cellprofiler_core.measurement import Measurements
from cellprofiler_core.object import ObjectSet
from cellprofiler_core.pipeline import Pipeline
from cellprofiler_core.workspace import Workspace
import centrosome.haralick as ch
import cellprofiler.modules.measureimagequality as miq
from cellprofiler_fast.kernels.cp_patch import load_cp_kernels, _patch_measure_image_quality

orig = {k: getattr(miq.MeasureImageQuality, k) for k in (
    "calculate_focus_scores", "calculate_correlation", "calculate_power_spectrum", "run_intensity_measurement")}
orig_init = ch.Haralick.__init__
_patch_measure_image_quality(load_cp_kernels())
patched = {k: getattr(miq.MeasureImageQuality, k) for k in orig}
patched_init = ch.Haralick.__init__

rng = np.random.default_rng(7)
yy, xx = np.mgrid[:311, :257]
smooth = ((yy * 0.002 + xx * 0.001 + rng.normal(0, 0.05, yy.shape)) % 1.0).astype(np.float32)
masked = rng.uniform(0, 1, (200, 180)).astype(np.float32)
mask = np.ones(masked.shape, bool); mask[:, :37] = False; mask[150:, :] = False
images = {
    "Smooth": (smooth, None),
    "Masked": (masked, mask),
    "Constant": (np.full((64, 96), 0.25, np.float32), None),
    "Tiny": (rng.uniform(0, 1, (30, 41)).astype(np.float32), None),
    "Camera": ((rng.integers(0, 4096, (270, 333)) / 65535).astype(np.float32), None),
    "CameraMasked": ((rng.integers(0, 4096, (270, 333)) / 65535).astype(np.float32), rng.random((270, 333)) > 0.2),
    "Signed": (np.where(rng.random((96, 97)) < 0.3, -0.0, rng.normal(0, 1, (96, 97))).astype(np.float32), None),
    "WithNaN": (np.where(rng.random((80, 81)) < 0.01, np.nan, rng.random((80, 81))).astype(np.float32), None),
    "Float64": (rng.uniform(0, 1, (64, 65)), None),
}

def measure(variant):
    for k, fn in variant.items():
        setattr(miq.MeasureImageQuality, k, fn)
    ch.Haralick.__init__ = orig_init if variant is orig else patched_init
    module = miq.MeasureImageQuality()
    module.set_module_num(1)
    module.images_choice.value = miq.O_ALL_LOADED
    grp = module.image_groups[0]
    grp.check_blur.value = True
    grp.check_saturation.value = True
    grp.check_intensity.value = True
    for sg_scale, sg in zip((5, 10, 20, 50), [grp.scale_groups[0]] + [None] * 3):
        if sg is None:
            module.add_scale_group(grp)
        grp.scale_groups[-1 if sg is None else 0].scale.value = sg_scale
    pipeline = Pipeline()
    pipeline.add_module(module)
    isl = ImageSetList()
    image_set = isl.get_image_set(0)
    m = Measurements()
    for name, (px, mk) in images.items():
        image_set.add(name, CPImage(px, mask=mk) if mk is not None else CPImage(px))
    module.images_to_process = lambda image_group, workspace, pipeline=None: list(images)
    ws = Workspace(pipeline, module, image_set, ObjectSet(), m, isl)
    module.run(ws)
    return {f: m.get_current_image_measurement(f) for f in m.get_feature_names("Image") if f.startswith("ImageQuality_")}

a = measure(orig)
b = measure(patched)
assert set(a) == set(b) and len(a) >= 4 * 12, (len(a), sorted(set(a) ^ set(b))[:5])
diff = [f for f in a if not (type(a[f]) is type(b[f]) and np.asarray(a[f]).tobytes() == np.asarray(b[f]).tobytes())]
assert not diff, [(f, a[f], b[f]) for f in diff[:5]]
assert any("Correlation_Smooth_5" in f for f in a) and any("LocalFocusScore_Masked_50" in f for f in a)
assert any("PowerLogLogSlope_Camera" in f for f in a) and any("MADIntensity_CameraMasked" in f for f in a)

feats = ["H%d" % i for i in range(1, 14)]
n_cases = 0
for px in (smooth, masked, np.full((40, 40), 0.7, np.float32)):
    lab = np.ones(px.shape, int)
    for si, sj in [(0, 1), (0, 5), (0, 50), (3, 0), (3, 3), (3, -3)]:
        res = []
        for init in (orig_init, patched_init):
            ch.Haralick.__init__ = init
            h = ch.Haralick(px, lab, si, sj)
            res.append([np.asarray(getattr(h, f)()) for f in feats])
        assert all(np.array_equal(x, y, equal_nan=True) and x.dtype == y.dtype for x, y in zip(*res)), (si, sj)
        n_cases += 1
print("MIQ_EXACT_OK", len(a), "measurements,", n_cases, "haralick cases")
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
    assert "MIQ_EXACT_OK" in proc.stdout


def test_object_relations_and_watershed_exact_in_container() -> None:
    """Object bookkeeping (parent/child histograms, centers of mass, location measurements) and the C replica of
    scikit-image 0.18's watershed must match CellProfiler / scikit-image bit for bit, including tie-heavy inputs
    (equal-valued markers, quantized images) and fallback cases (overlapping ijv, uint16 labels)."""
    so_path = ensure_cp_accel_so()
    assert so_path.is_file() and c99_source_hash() in so_path.name
    script = r"""
import numpy as np, warnings, types
warnings.simplefilter("ignore")
import scipy.ndimage as ndi
import cellprofiler_core.preferences as cpprefs
cpprefs.set_headless()
import cellprofiler_core.object as cpo
import cellprofiler_core.utilities.core.module.identify as idm
from cellprofiler_core.measurement import Measurements
import skimage.segmentation._watershed as wsmod
O = dict(h_ijv=cpo.Objects.histogram_from_ijv, h_lab=cpo.Objects.histogram_from_labels,
         com=cpo.Objects.center_of_mass, loc=idm.add_object_location_measurements)
orig_cy = wsmod._watershed_cy
from cellprofiler_fast.kernels.cp_patch import load_cp_kernels, _patch_object_relations, _patch_skimage_watershed
lib = load_cp_kernels()
_patch_object_relations(lib)
_patch_skimage_watershed(lib)
fast_cy = wsmod._watershed_cy
assert fast_cy is not orig_cy
F = dict(h_ijv=cpo.Objects.histogram_from_ijv, h_lab=cpo.Objects.histogram_from_labels,
         com=cpo.Objects.center_of_mass, loc=idm.add_object_location_measurements)
import cellprofiler.modules.identifytertiaryobjects as ito
assert ito.add_object_location_measurements is F["loc"]

def same(a, b):
    a, b = np.asarray(a), np.asarray(b)
    return a.dtype == b.dtype and a.shape == b.shape and a.tobytes() == b.tobytes()

def blobs(h, w, thr, dtype, seed):
    r = np.random.default_rng(seed)
    lab, _ = ndi.label(ndi.gaussian_filter(r.random((h, w)), 3) > thr)
    return lab.astype(dtype)

n = 0
cases = []
for s in range(15):
    h, w = [(400, 380), (300, 257), (64, 64), (17, 300), (5, 5)][s % 5]
    par = blobs(h, w, 0.53, np.int32 if s % 2 else np.int64, s)
    chi = ndi.grey_dilation(par, size=(5, 5)) if s % 3 else blobs(h, w, 0.5, par.dtype, s + 100)
    if s % 4 == 0 and par.max() > 3:
        par = np.where(par == 2, 0, par)
    cases.append((par, chi))
cases.append((np.ones((50, 50), np.int32), blobs(50, 50, 0.5, np.int32, 7)))
cases.append((blobs(100, 120, 0.52, np.uint16, 9), blobs(100, 120, 0.5, np.uint16, 10)))
for i, dt in enumerate((np.int16, np.int8, np.uint8, np.uint32, np.uint64)):
    cases.append((blobs(160, 150, 0.53, dt, 20 + i), blobs(160, 150, 0.5, dt, 30 + i)))

def call(f, *a):
    try:
        return f(*a)
    except Exception as e:  # stock raises on some label dtypes (uint64): the fast path must raise the same
        return e

def same_or_same_error(a, b):
    if isinstance(a, Exception) or isinstance(b, Exception):
        return type(a) is type(b)
    return same(a, b)

for par, chi in cases:
    po, co = cpo.Objects(), cpo.Objects()
    po.segmented = par
    co.segmented = chi
    for k, args in (("h_ijv", (po.ijv, co.ijv)), ("h_lab", (par, chi)), ("h_lab", (par, chi[:-2, 1:]))):
        assert same_or_same_error(call(O[k], *args), call(F[k], *args)), (k, par.shape, par.dtype)
        n += 1
    for obj in (po, co):
        if obj.segmented.max():
            assert same_or_same_error(call(O["com"], obj), call(F["com"], obj)), ("com", par.shape, par.dtype)
            n += 1
    for oc in (None, int(par.max()), int(par.max()) + 3):
        m1, m2 = Measurements(), Measurements()
        e1, e2 = call(O["loc"], m1, "X", par, oc), call(F["loc"], m2, "X", par, oc)
        if isinstance(e1, Exception) or isinstance(e2, Exception):
            assert type(e1) is type(e2), ("loc", par.dtype, e1, e2)
            continue
        f1, f2 = sorted(m1.get_feature_names("X")), sorted(m2.get_feature_names("X"))
        assert f1 == f2 and all(same(m1.get_measurement("X", f, 1), m2.get_measurement("X", f, 1)) for f in f1)
        n += 1
ijv_p = np.array([[1, 1, 1], [1, 1, 2], [2, 2, 2], [3, 3, 1]])
ijv_c = np.array([[1, 1, 1], [2, 2, 1], [3, 3, 2], [3, 3, 3]])
assert same(O["h_ijv"](ijv_p, ijv_c), F["h_ijv"](ijv_p, ijv_c))

rng = np.random.default_rng(3)
nw = 0
for s in range(40):
    h, w = [(64, 64), (97, 131), (300, 300), (16, 400)][s % 4]
    img = rng.integers(0, [2, 4, 16, 65536][s % 4], (h, w)) / 7.0
    if s % 8 >= 4:  # exact float32 values take the integer-key heap, others the double-key heap
        img = img.astype(np.float32).astype(np.float64) - (0.25 if s % 3 else 0.0)
    if s % 5 == 0:
        img[:] = 0.5
    markers = np.zeros((h, w), np.int32)
    k = [3, 20, 200, 1000][s % 4]
    markers[rng.integers(0, h, k), rng.integers(0, w, k)] = rng.integers(1, 40, k)
    if s % 3 == 0:
        markers[h // 3 : h // 3 + 5, w // 4 : w // 4 + 7] = 7
    mask = rng.random((h, w)) > [0.0, 0.2, 0.5][s % 3]
    for conn in (np.ones((3, 3), bool), 1):
        wsmod._watershed_cy = orig_cy
        r1 = wsmod.watershed(img, markers, connectivity=conn, mask=mask if s % 2 else None)
        wsmod._watershed_cy = fast_cy
        r2 = wsmod.watershed(img, markers, connectivity=conn, mask=mask if s % 2 else None)
        assert r1.dtype == r2.dtype and np.array_equal(r1, r2), (s, conn)
        nw += 1
# the 32-byte heap (images of 2**31 pixels or more) must match the 16-byte one
import ctypes
for s in range(12):
    h, w = 120, 90
    im = (rng.integers(0, [2, 4, 65536][s % 3], (h, w)) / 7.0).ravel()
    mk = np.ones(h * w, np.uint8)
    mk[:w] = mk[-w:] = 0
    mk[::w] = mk[w - 1 :: w] = 0
    lab0 = np.zeros(h * w, np.int32)
    locs = np.flatnonzero(mk)[rng.integers(0, int(mk.sum()), 60)]
    locs = np.unique(locs)
    lab0[locs] = rng.integers(1, 9, locs.size)
    locs = locs.astype(np.int64)
    st = np.array([-w - 1, -w, -w + 1, -1, 1, w - 1, w, w + 1], np.int64)
    outs = []
    for npix in (h * w, 0):
        out = lab0.copy()
        assert lib.watershed_raveled_exact(im.ctypes.data, locs.ctypes.data, locs.size, st.ctypes.data, st.size,
                                           mk.ctypes.data, out.ctypes.data, npix) == 0
        outs.append(out)
    assert np.array_equal(outs[0], outs[1]), s
    nw += 1
print("OBJ_WS_EXACT_OK", n, "object cases,", nw, "watershed cases")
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
    assert "OBJ_WS_EXACT_OK" in proc.stdout


def test_centrosome_otsu_exact_in_container() -> None:
    """centrosome.threshold.get_otsu_threshold (MeasureImageQuality thresholds): the radix-sort + run-length C path
    must return the same value and type as stock for two- and three-class Otsu, with and without masks, on
    quantized and continuous images, tiny inputs, -0.0/NaN/Inf, and constant images."""
    so_path = ensure_cp_accel_so()
    assert so_path.is_file() and c99_source_hash() in so_path.name
    script = r"""
import numpy as np, warnings
warnings.simplefilter("ignore")
import centrosome.threshold as cth
orig = cth.get_otsu_threshold
from cellprofiler_fast.kernels.cp_patch import load_cp_kernels, _patch_centrosome_otsu
_patch_centrosome_otsu(load_cp_kernels())
fast = cth.get_otsu_threshold
assert fast is not orig and fast.args == orig.args

def run(f, *a, **k):
    try:
        r = f(*a, **k)
        return ("ok", type(r).__name__, np.asarray(r).dtype.str, np.asarray(r).tobytes())
    except Exception as e:
        return ("err", type(e).__name__)

rng = np.random.default_rng(1)
imgs = []
for s in range(6):
    raw = (rng.integers(0, 4096, (300, 280)) + (np.arange(280) * 7)).astype(np.float32) / 65535
    imgs.append(raw)
    imgs.append(raw / (0.5 + rng.random((1, 280))).astype(np.float32))
for size in [2, 3, 5, 128, 129, 255, 256, 257, 513, 4097, 40001]:
    imgs += [rng.random(size).astype(np.float32), (rng.integers(0, 4, size) / 3).astype(np.float32),
             rng.standard_normal(size).astype(np.float32), np.full(size, 0.3, np.float32),
             np.full(size, 2.5, np.float32), np.zeros(size, np.float32), (rng.random(size) * 1e4).astype(np.float32)]
    a = rng.random(size).astype(np.float32); a[::3] = -0.0; imgs.append(a)
    a = rng.random(size).astype(np.float32); a[::5] = np.nan; imgs.append(a)
    a = rng.random(size).astype(np.float32); a[size // 2] = np.inf; imgs.append(a)
imgs += [np.zeros(0, np.float32), np.array([-1.0], np.float32), np.array([0.5], np.float32),
         rng.random((40, 40))]
n = 0
for im in imgs:
    for mask in ([None, rng.random(im.shape) > 0.3] if im.ndim == 2 else [None]):
        for kw in (dict(two_class_otsu=True), dict(two_class_otsu=False, assign_middle_to_foreground=True),
                   dict(two_class_otsu=False, assign_middle_to_foreground=False),
                   dict(two_class_otsu=True, use_weighted_variance=False)):
            a, b = run(orig, im, mask, **kw), run(fast, im, mask, **kw)
            assert a == b, (im.shape, im.dtype, kw, a, b)
            n += 1
print("OTSU_EXACT_OK", n)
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
    assert "OTSU_EXACT_OK" in proc.stdout


def test_scipy_select_gaussian_and_fast_kernels_exact_in_container() -> None:
    """The per-label extrema replay (including introsort tie order), the vectorized Gaussian, and the reworked
    propagation, texture, object-intensity and granularity kernels must match SciPy, centrosome, scikit-image or an
    independent kernel bit for bit."""
    so_path = ensure_cp_accel_so()
    assert so_path.is_file() and c99_source_hash() in so_path.name
    script = r"""
import ctypes, warnings
import numpy as np
warnings.simplefilter("ignore")
import scipy.ndimage as ndi
import scipy.ndimage._filters as flt
import scipy.ndimage._measurements as mea
import centrosome.propagate
import skimage.morphology
S0, C0 = mea._select, flt.correlate1d
from cellprofiler_fast.kernels.cp_patch import load_cp_kernels, _patch_scipy_ndimage
lib = load_cp_kernels()
_patch_scipy_ndimage(lib)
S1, C1 = mea._select, flt.correlate1d
assert S1 is not S0 and C1 is not C0
rng = np.random.default_rng(5)
P = lambda a, t: a.ctypes.data_as(ctypes.POINTER(t))
i32, f32, f64, u8 = ctypes.c_int32, ctypes.c_float, ctypes.c_double, ctypes.c_uint8

def same(a, b):
    return a.dtype == b.dtype and a.shape == b.shape and a.tobytes() == b.tobytes()

# --- scipy _select: tied extremes follow NumPy's introsort
kws = [dict(find_max_positions=True), dict(find_min_positions=True), dict(find_min=True), dict(find_max=True),
       dict(find_min=True, find_max=True, find_min_positions=True, find_max_positions=True)]
n = 0
for s in range(18):
    h, w = [(600, 500), (300, 257), (64, 64), (17, 300), (3, 5), (1, 17)][s % 6]
    lab, k = ndi.label(ndi.gaussian_filter(rng.random((h, w)), [3, 8, 1][s % 3]) > [0.5, 0.52][s % 2])
    edt = ndi.distance_transform_edt(lab)
    for v in (edt, edt.astype(np.float32), rng.integers(0, [2, 5, 300][s % 3], (h, w)) / 7.0, rng.random((h, w)),
              np.where(rng.random((h, w)) > 0.99, np.nan, edt), -edt):
        for dt in (np.int32, np.int16):
            idx = [np.arange(1, k + 1), np.arange(0, k + 4), rng.permutation(k + 1)][s % 3]
            for kw in kws:
                a, b = S0(v, lab.astype(dt), idx, **kw), S1(v, lab.astype(dt), idx, **kw)
                assert len(a) == len(b) and all(same(x, y) for x, y in zip(a, b)), (h, w, v.dtype, dt, kw)
                n += 1
# --- correlate1d through gaussian_filter
for s in range(12):
    h, w = [(257, 300), (40, 33), (7, 90), (2, 3)][s % 4]
    im = rng.random((h, w)) * 10 ** rng.uniform(-6, 3)
    for sig in (0.4, 1.3, 5.0, 30.0):
        for mode in ("reflect", "constant", "nearest", "mirror"):
            for a in (im, im.astype(np.float32)):
                flt.correlate1d = C0
                r0 = ndi.gaussian_filter(a, sig, mode=mode, cval=0.7)
                flt.correlate1d = C1
                assert same(r0, ndi.gaussian_filter(a, sig, mode=mode, cval=0.7)), (h, w, sig, mode, a.dtype)
                n += 1

for s in range(8):
    h, w = [(260, 240), (90, 131), (33, 40), (12, 200)][s % 4]
    lab, k = ndi.label(ndi.gaussian_filter(rng.random((h, w)), [3, 6][s % 2]) > 0.5)
    lab = lab.astype(np.int32)
    if k == 0:
        continue
    # --- shortest-path propagation within labels vs centrosome, one label at a time
    seeds = np.where(rng.random((h, w)) > 0.97, lab, 0).astype(np.int32)
    cl, d = np.empty((h, w), np.int32), np.empty((h, w))
    assert lib.propagate_zero_within_labels_2d(P(lab, i32), P(seeds, i32), h, w, P(cl, i32), P(d, f64)) == 0
    for l in range(1, min(k, 12) + 1):
        m = lab == l
        rl, rd = centrosome.propagate.propagate(np.zeros((h, w)), np.where(m, seeds, 0), m, 1)
        assert np.array_equal(rl[m], cl[m]) and np.array_equal(rd[m], d[m]), ("propagate", s, l)
        n += 1
    # --- texture: CSR kernel vs the label-image kernel
    gray = [4, 30, 256][s % 3]
    im8 = rng.integers(0, gray, (h, w)).astype(np.uint8)
    if s % 2:
        im8 = np.ascontiguousarray(ndi.uniform_filter(im8, 5))
    uq = np.unique(lab[lab > 0]).astype(np.int32)
    off = np.zeros(uq.size + 1, np.int32)
    nf = int((lab > 0).sum())
    pr, pc = np.empty(nf, np.int32), np.empty(nf, np.int32)
    for q in (None, 1):
        lib.haralick_build_obj_csr_2d(P(lab, i32), h, w, k, P(uq, i32), uq.size, P(off, i32),
                                      P(pr, i32) if q else None, P(pc, i32) if q else None)
    sc = np.array([1, 3, 10], np.int32)
    o1, o2 = np.empty((3, 4, 13, uq.size)), np.empty((3, 4, 13, uq.size))
    assert lib.haralick_objects_2d_u8(P(im8, u8), P(lab, i32), h, w, k, P(uq, i32), uq.size, P(sc, i32), 3, P(o1, f64)) == 0
    assert lib.haralick_objects_csr_2d_u8(P(im8, u8), P(lab, i32), h, w, P(uq, i32), uq.size, P(off, i32), P(pr, i32),
                                          P(pc, i32), P(sc, i32), 3, P(o2, f64)) == 0
    assert same(o1, o2), ("haralick", s)
    n += 1
    # --- object intensity: radix-sorted float32 kernel vs the quickselect float64 kernel on the same values
    im = [rng.random((h, w)), rng.integers(0, 6, (h, w)) / 5.0, rng.standard_normal((h, w))][s % 3].astype(np.float32)
    im[im == 0] = 0.0
    if s % 4 == 3:
        im[rng.random((h, w)) > 0.95] = np.nan
    oi, ei, tot = np.empty(k + 1, np.int32), np.empty(k + 1, np.int32), np.empty(2, np.int64)
    P64 = P(tot, ctypes.c_int64)
    assert lib.build_object_pixel_csr(P(lab, i32), h, w, k, P(oi, i32), None, P(ei, i32), None, P64) == 0
    op, ep = np.empty(int(tot[0]), np.int32), np.empty(int(tot[1]), np.int32)
    assert lib.build_object_pixel_csr(P(lab, i32), h, w, k, P(oi, i32), P(op, i32), P(ei, i32), P(ep, i32), P64) == 0
    m1, m2, im64 = np.empty((19, k)), np.empty((19, k)), im.astype(np.float64)
    r1 = lib.measure_object_intensity_2d_f32(P(im, f32), w, k, P(oi, i32), P(op, i32), P(ei, i32), P(ep, i32), P(m1, f64))
    r2 = lib.measure_object_intensity_2d_f64(P(im64, f64), w, k, P(oi, i32), P(op, i32), P(ei, i32), P(ep, i32), P(m2, f64))
    assert r1 == r2 and np.array_equal(m1, m2, equal_nan=True), ("intensity", s)
    n += 1
    # --- granularity: max-tree reconstruction vs scikit-image, no subsampling
    g = np.abs(im64).astype(np.float32)
    g[~np.isfinite(g)] = 0
    dx = np.zeros(3, np.int32)
    dx[1] = 1
    ng = 6
    st, im_m, obj = np.empty(1), np.empty((ng, 1)), np.empty((ng, 1, 0))
    z = np.zeros(1, np.int32)
    zf = np.zeros(1)
    assert lib.c99_granularity_full_batch_f32(P(g, f32), 1, h, w, 1.0, 1.0, 1, P(dx, i32), ng, 0, P(z, i32), P(z, i32),
                                              P(zf, f64), P(z, i32), P(st, f64), P(im_m, f64), P(zf, f64)) == 0
    cross = skimage.morphology.disk(1)
    bg = ndi.grey_dilation(ndi.grey_erosion(g, footprint=cross, mode="constant", cval=np.inf), footprint=cross,
                           mode="constant", cval=-np.inf)
    mask = np.maximum(g - bg, 0).astype(np.float32)
    ero = mask
    for step in range(ng):
        ero = ndi.grey_erosion(ero, footprint=cross, mode="constant", cval=np.inf)
        rec = skimage.morphology.reconstruction(ero, mask, selem=cross)
        acc = np.cumsum(rec.ravel().astype(np.float64))[-1] * (1.0 / rec.size)
        assert acc == im_m[step, 0], ("granularity", s, step, acc, im_m[step, 0])
        n += 1
# --- CSV numbers: same text as snprintf("%.17g")
lib.format_g17_selftest.restype = ctypes.c_int64
lib.format_g17_selftest.argtypes = [ctypes.c_void_p, ctypes.c_int64]
p10 = [float("1e%d" % e) for e in range(-307, 309)]
for v in (rng.random(200000), 10 ** rng.uniform(-300, 300, 200000), rng.integers(0, 2 ** 63, 200000, dtype=np.uint64).view(np.float64),
          rng.integers(-(10 ** 7), 10 ** 7, 200000) / 8.0, np.array(p10 + [np.nextafter(x, 0) for x in p10]),
          np.array([0.0, -0.0, 5e-324, 1.7976931348623157e308, 1e16, 1e17, 1e-4, 1e-5, 1 / 3])):
    v = v[np.isfinite(v)].copy()
    assert lib.format_g17_selftest(v.ctypes.data, v.size) == 0
    n += 1
# --- MeasureImageQuality statistics vs NumPy (value and type), across NumPy's 8192-element reduction chunks
import cellprofiler_core.preferences as cpprefs
cpprefs.set_headless()
from cellprofiler_fast.kernels.cp_patch import _patch_measure_image_quality
_patch_measure_image_quality(lib)
import cellprofiler.modules.measureimagequality as miq
cells = lambda f: {k: c.cell_contents for k, c in zip(f.__code__.co_freevars, f.__closure__ or ())}
Stats = cells(cells(miq.MeasureImageQuality.calculate_saturation)["_image_stats"])["_F32Stats"]
for sz in [1, 2, 7, 8, 9, 127, 128, 129, 137, 1000, 8191, 8192, 8193, 20000, (300, 257)]:
    for x in (rng.random(sz), rng.standard_normal(sz), rng.integers(0, 3, sz) * 1.0, np.full(sz, 0.3), np.exp(rng.standard_normal(sz) * 6)):
        x = x.astype(np.float32)
        st = Stats(x)
        assert st.ok
        med, m = np.median(x), np.mean(x)
        ref = [np.sum(x), m, np.std(x), np.min(x), np.max(x), med, np.median(np.abs(x - med)), np.sum((x - m) ** 2),
               np.sum(x == np.max(x)), np.sum(x == np.min(x))]
        got = [st.sum, st.mean(), st.std(), st.min, st.max, st.median(), st.median(st.median()), st.sum_sq_dev(st.mean()),
               *st.count_extremes()]
        assert all(same(np.asarray(a), np.asarray(b)) for a, b in zip(ref, got)), (sz, ref, got)
        n += 1
assert not Stats(np.array([1.0, np.nan], np.float32)).ok and not Stats(np.array([1.0, -0.0], np.float32)).ok
print("FAST_KERNELS_EXACT_OK", n)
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
    assert "FAST_KERNELS_EXACT_OK" in proc.stdout
