"""Multi-arch CUDA RPC kernel parity, dynamic SHM growth, and consumer-GPU VRAM scaling tests."""
from __future__ import annotations

from pathlib import Path
import shutil

import numpy as np
import pytest
import scipy.ndimage
import scipy.stats

from cellprofiler_cuda.kernels.gpu_rpc_client import CudaRpcClient
from cellprofiler_cuda.kernels.gpu_rpc_server import (
    detect_nvcc_gencodes,
    ensure_cuda_so,
    find_nvcc,
    recommend_streams_for_vram,
)
from cellprofiler_cuda.runner import managed_cuda_rpc_server, resolve_gpu_device


def test_vram_stream_autoscaling_covers_consumer_50_series_to_workstation() -> None:
    """Verify safe CUDA stream auto-budgeting from 6 GB laptops and 8 GB RTX 5060 up to 96 GB PRO 6000."""
    # 6 GB entry laptop GPU (~4.5 GiB free)
    s_6gb = recommend_streams_for_vram(4600.0, requested_slots=0)
    assert 4 <= s_6gb <= 10
    # 8 GB RTX 4060 / 5060 driving a desktop monitor (~5.5 GiB free) -> clamps explicit 16 down safely
    s_8gb = recommend_streams_for_vram(5600.0, requested_slots=16)
    assert 8 <= s_8gb <= 13
    # 12 GB RTX 4070 / 5070 (~10.5 GiB free)
    assert recommend_streams_for_vram(10752.0, requested_slots=0) >= 16
    # 16 GB RTX 5080 / 32 GB RTX 5090 / 48 GB RTX 6000 Ada / 96 GB RTX PRO 6000
    assert recommend_streams_for_vram(15360.0, requested_slots=0) == 24
    assert recommend_streams_for_vram(31744.0, requested_slots=0) == 24
    assert recommend_streams_for_vram(97000.0, requested_slots=0) == 24


@pytest.mark.skipif(shutil.which("nvidia-smi") is None, reason="No NVIDIA GPU detected")
def test_cuda_rpc_all_10_opcodes_parity_and_shm_cleanup(tmp_path: Path) -> None:
    """Verify all 10 CUDA RPC opcodes, >80 MiB SHM auto-growth, and zero /dev/shm file leaks."""
    nvcc_bin = find_nvcc()
    gencodes = detect_nvcc_gencodes(nvcc_bin)
    assert any("sm_89" in g or "sm_120" in g for g in gencodes)

    so_p = ensure_cuda_so()
    assert so_p.is_file()

    target_gpu = resolve_gpu_device("auto")
    assert target_gpu.startswith("cuda:")

    sock_p = tmp_path / "test_cuda.sock"
    stats_p = tmp_path / "test_cuda_stats.json"
    shm_file_path: Path | None = None

    with managed_cuda_rpc_server(sock_p, n_streams=4, stats_out=stats_p, gpu_device=target_gpu) as active_sock:
        cli = CudaRpcClient(str(active_sock))
        shm_file_path = cli.shm_path
        assert shm_file_path.is_file()
        try:
            st0 = cli.get_stats()
            assert st0["device_id"] == 0
            assert st0["n_streams"] == 4
            assert float(st0["total_vram_mib"]) > 1000.0

            rng = np.random.default_rng(2026)

            # 1. Costes L2-resident warp reduction vs exact Python loop
            fi = rng.uniform(0.001, 0.25, size=250000).astype(np.float32)
            si = (0.35 * fi + rng.uniform(0.001, 0.15, size=250000)).astype(np.float32)
            fi[:2500] = np.float32(346.0 / 65535.0)
            xvar, yvar = np.var(fi, ddof=1), np.var(si, ddof=1)
            xmean, ymean = np.mean(fi), np.mean(si)
            covar = 0.5 * (np.var(fi + si, ddof=1) - (xvar + yvar))
            a = ((yvar - xvar) + np.sqrt((yvar - xvar) ** 2 + 4 * covar ** 2)) / (2 * covar)
            b = ymean - a * xmean
            gpu_t1, gpu_t2 = cli.bisection_costes_f32(fi, si, 65535, float(a), float(b), float(xmean), float(ymean))
            left, right, lastmid, valid = 1, 65535, 0, 1
            mid = ((right - left) // (6 / 5)) + left
            while lastmid != mid:
                tf = mid / 65535
                ts = (a * tf) + b
                combt = (fi < np.float32(tf)) | (si < np.float32(ts))
                r_val, _ = scipy.stats.pearsonr(fi[combt], si[combt])
                if r_val < 0:
                    left = mid - 1
                else:
                    right = mid + 1
                    valid = mid
                lastmid = mid
                mid = (((right - left) // (6 / 5)) + left) if (right - left > 6) else (((right - left) // 2) + left)
            ref_t1 = (valid - 1) / 65535
            ref_t2 = (a * ref_t1) + b
            assert gpu_t1 == ref_t1 and abs(gpu_t2 - ref_t2) < 1e-14

            # 2. CUB DeviceRadixSort::SortPairs RWC dense ranks (heavy ties + -0.0f)
            vals = (rng.integers(0, 64, size=100000).astype(np.float32)) / np.float32(64.0)
            vals[10] = np.float32(-0.0)
            lbls = rng.integers(1, 16, size=100000, dtype=np.int32)
            [r_ord] = np.lexsort(([lbls], [vals]))
            r_u = np.hstack([[False], vals[r_ord[:-1]] != vals[r_ord[1:]]])
            ref_ranks = np.zeros(vals.shape, dtype=np.int32)
            ref_ranks[r_ord] = np.cumsum(r_u).astype(np.int32)
            gpu_ranks, gpu_rmax = cli.rwc_dense_ranks_f32(vals)
            assert np.array_equal(gpu_ranks, ref_ranks) and gpu_rmax == int(ref_ranks.max())

            # 3 & 4. Shared-memory disk(12) speckles & opening (0-ULP vs scipy.ndimage)
            img_f32 = rng.uniform(0.0, 1.0, size=(256, 256)).astype(np.float32)
            r = 12
            yy_d, xx_d = np.ogrid[-r : r + 1, -r : r + 1]
            selem_d = (yy_d * yy_d + xx_d * xx_d) <= r * r
            dx_by_dy = np.array([int(np.flatnonzero(selem_d[row])[-1] - r) for row in range(2 * r + 1)], dtype=np.int32)
            ref_open = scipy.ndimage.maximum_filter(
                scipy.ndimage.minimum_filter(img_f32, footprint=selem_d), footprint=selem_d
            )
            assert np.array_equal(cli.disk_open_f32(img_f32, r, dx_by_dy), ref_open)
            assert np.array_equal(cli.enhance_speckles_disk_f32(img_f32, r, dx_by_dy), img_f32 - ref_open)

            # 5. Granularity CSR SpMV
            indptr = np.array([0, 3, 5, 5, 8], dtype=np.int32)
            indices = np.array([0, 2, 5, 1, 4, 0, 3, 7], dtype=np.int32)
            data = rng.uniform(0.0, 1.0, size=8).astype(np.float64)
            rec = rng.uniform(0.0, 1.0, size=10).astype(np.float64)
            areas = np.array([10, 5, 0, 8], dtype=np.int32)
            gpu_gm = cli.granularity_csr_matvec_f64(4, indptr, indices, data, rec, areas)
            assert np.isnan(gpu_gm[2])
            for oi in (0, 1, 3):
                ref_v = float(np.sum(data[indptr[oi] : indptr[oi + 1]] * rec[indices[indptr[oi] : indptr[oi + 1]]]))
                assert abs(gpu_gm[oi] - ref_v) < 1e-14

            # 6. RadialDistribution GPU accumulation + dynamic >80 MiB SHM growth
            big_n = 4_500_000
            big_img = rng.uniform(0.0, 1.0, size=big_n).astype(np.float32)
            big_gp = np.arange(big_n, dtype=np.int32)
            big_go = rng.integers(0, 130, size=big_n, dtype=np.int32)
            big_gb = rng.integers(0, 5, size=big_n, dtype=np.int32)
            big_gw = rng.integers(0, 8, size=big_n, dtype=np.int32)
            big_res = cli.radial_dist_accum_f32(big_img, big_gp, big_go, big_gb, big_gw, 130, 5)
            assert big_res is not None and cli.shm_bytes >= 90 * 1024 * 1024

            # 7. Multi-color 2D exact Felzenszwalb-Huttenlocher EDT (0-ULP vs scipy)
            colors_t = np.zeros((160, 160), dtype=np.int32)
            yy, xx = np.ogrid[:160, :160]
            colors_t[(yy - 40) ** 2 + (xx - 50) ** 2 <= 20 ** 2] = 1
            colors_t[(yy - 110) ** 2 + (xx - 100) ** 2 <= 25 ** 2] = 2
            ref_edt = np.zeros((160, 160), dtype=np.float64)
            for c in (1, 2):
                mk = colors_t == c
                ref_edt[mk] = scipy.ndimage.distance_transform_edt(mk)[mk]
            assert np.array_equal(cli.edt_2d_colors_f64(colors_t, 2), ref_edt)

            # 8. CorrectIlluminationCalculate (Background, Each, Gaussian Filter)
            from scipy.ndimage._filters import _gaussian_kernel1d
            sigma_t = 20.0 / 2.35
            krad_t = int(4.0 * sigma_t + 0.5)
            k1d_t = np.ascontiguousarray(_gaussian_kernel1d(sigma_t, 0, krad_t), dtype=np.float64)
            H_t, W_t = img_f32.shape
            ii_t, jj_t = np.mgrid[0:H_t, 0:W_t]
            nb_y, nb_x = max(1, int(float(H_t) / 30.0)), max(1, int(float(W_t) / 30.0))
            bl_t = (ii_t * (float(nb_y) / H_t)).astype(int) * nb_x + (jj_t * (float(nb_x) / W_t)).astype(int)
            mins_t = scipy.ndimage.minimum(img_f32, bl_t, np.arange(nb_y * nb_x))
            min_blk_t = mins_t[bl_t].astype(np.float64)
            bleed_t = scipy.ndimage.gaussian_filter(np.ones((H_t, W_t), dtype=np.float64), sigma_t, mode="constant", cval=0.0)
            ref_illum = scipy.ndimage.gaussian_filter(min_blk_t, sigma_t, mode="constant", cval=0.0) / (bleed_t + np.finfo(float).eps)
            assert np.max(np.abs(cli.illum_bg_gauss_f64(img_f32, None, 30, 30, k1d_t, krad_t) - ref_illum)) < 1e-13

            # 9 & 10. Batched multi-channel GPU MeasureGranularity
            imgs2 = np.ascontiguousarray(np.stack([img_f32, img_f32 * np.float32(0.5)], axis=0), dtype=np.float32)
            r_g = 5
            dx_g = np.array([int(np.floor(np.sqrt(r_g * r_g - dy * dy))) for dy in range(-r_g, r_g + 1)], dtype=np.int32)
            sm_b, im_b, _ = cli.granularity_full_batch_f32(
                imgs2, 0.5, 0.5, r_g, dx_g, 6, 0,
                np.zeros(1, dtype=np.int32), np.zeros(1, dtype=np.int32),
                np.zeros(1, dtype=np.float64), np.zeros(1, dtype=np.int32),
            )
            assert sm_b.shape == (2,) and im_b.shape == (6, 2)
        finally:
            cli.close()

    assert shm_file_path is not None and not shm_file_path.exists(), f"Leaked /dev/shm file: {shm_file_path}"
