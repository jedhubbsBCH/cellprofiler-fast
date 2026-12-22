"""Container-side zero-copy SHM RPC client for host CUDA GPU acceleration.

Pure Python 3.8 + stdlib (socket, mmap, struct) + NumPy. Requires ZERO CUDA/PyTorch
inside cellprofiler/cellprofiler:4.2.8. Implements the _GPU_BACKEND interface in cp_patch.py.
"""
from __future__ import annotations

import atexit
import json
import mmap
import os
from pathlib import Path
import socket
import struct
from typing import Dict, Optional, Tuple

import numpy as np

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


def _align64(x: int) -> int:
    return (x + 63) & ~63


def _recv_exact(sock: socket.socket, n: int) -> bytes:
    buf = bytearray()
    while len(buf) < n:
        chunk = sock.recv(n - len(buf))
        if not chunk:
            raise ConnectionError("CUDA RPC server closed connection unexpectedly")
        buf.extend(chunk)
    return bytes(buf)


class CudaRpcClient:
    """Zero-copy /dev/shm mmap client talking to host CudaRpcServer over Unix socket."""

    MAX_SHM_BYTES = 256 * 1024 * 1024  # 256 MiB dynamic growth cap per worker

    def __init__(self, socket_path: str, shm_bytes: int = 80 * 1024 * 1024) -> None:
        self.socket_path = str(socket_path)
        self.shm_bytes = int(shm_bytes)
        self.shm_path = Path(f"/dev/shm/cp_gpu_cli_{os.getpid()}_{id(self) & 0xFFFF:x}.bin")
        with open(self.shm_path, "wb") as fh:
            fh.truncate(self.shm_bytes)
        self._fd = open(self.shm_path, "r+b")
        self._mm = mmap.mmap(self._fd.fileno(), self.shm_bytes)

        self._sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        self._sock.connect(self.socket_path)
        self._send_init_handshake()
        atexit.register(self.close)

    def _send_init_handshake(self) -> None:
        path_b = str(self.shm_path).encode("utf-8")
        hdr = struct.pack(HDR_FMT, OP_INIT, 0, len(path_b), 0, 0, 0, 0, 0, 0.0, 0.0, 0.0, 0.0)
        self._sock.sendall(hdr + path_b)
        rc, _, mapped_sz, _, _, _, _, _ = struct.unpack(REP_FMT, _recv_exact(self._sock, REP_SIZE))
        if rc != 0 or mapped_sz < self.shm_bytes:
            self.close()
            raise RuntimeError(f"GPU RPC INIT handshake failed: rc={rc} mapped_sz={mapped_sz}")

    def _ensure_shm_capacity(self, needed_bytes: int) -> bool:
        """Dynamically grow /dev/shm buffer up to MAX_SHM_BYTES before writing any payload.

        Returns False (without raising or mutating buffers) if needed_bytes exceeds MAX_SHM_BYTES
        so callers cleanly fall back to the CPU path.
        """
        if needed_bytes <= self.shm_bytes:
            return True
        if needed_bytes > self.MAX_SHM_BYTES:
            return False
        new_size = self.shm_bytes
        while new_size < needed_bytes:
            new_size = min(self.MAX_SHM_BYTES, max(new_size * 2, _align64(needed_bytes)))
        self._mm.close()
        self._fd.truncate(new_size)
        self._fd.flush()
        self._mm = mmap.mmap(self._fd.fileno(), new_size)
        self.shm_bytes = new_size
        self._send_init_handshake()
        return True

    @staticmethod
    def _estimate_layout(start_off: int, arrays: Tuple[np.ndarray, ...], tail_bytes: int = 0) -> int:
        off = start_off
        for arr in arrays:
            off = _align64(off + max(int(arr.nbytes), 1))
        return off + tail_bytes

    def close(self) -> None:
        try:
            self._sock.close()
        except Exception:
            pass
        try:
            self._mm.close()
        except Exception:
            pass
        try:
            self._fd.close()
        except Exception:
            pass
        try:
            if self.shm_path.exists():
                self.shm_path.unlink()
        except Exception:
            pass

    def _call(
        self,
        op: int,
        p0: int = 0, p1: int = 0, p2: int = 0, p3: int = 0, p4: int = 0, p5: int = 0,
        d0: float = 0.0, d1: float = 0.0, d2: float = 0.0, d3: float = 0.0,
    ) -> Tuple[int, int, int, int, float, float, float, float]:
        self._sock.sendall(struct.pack(HDR_FMT, op, 0, p0, p1, p2, p3, p4, p5, d0, d1, d2, d3))
        return struct.unpack(REP_FMT, _recv_exact(self._sock, REP_SIZE))

    def _write_arr(self, offset: int, arr: np.ndarray) -> int:
        c_arr = np.ascontiguousarray(arr)
        nbytes = int(c_arr.nbytes)
        if offset + nbytes > self.shm_bytes:
            raise BufferError(f"SHM overflow: need {offset + nbytes} > {self.shm_bytes}")
        if nbytes > 0:
            dst = np.frombuffer(self._mm, dtype=c_arr.dtype, count=c_arr.size, offset=offset)
            np.copyto(dst, c_arr.ravel())
        return _align64(offset + max(nbytes, 1))

    def get_stats(self) -> Dict[str, object]:
        rc, pay_len, _, _, _, _, _, _ = self._call(OP_STATS)
        if rc != 0:
            raise RuntimeError(f"GPU RPC OP_STATS failed: rc={rc}")
        raw = _recv_exact(self._sock, pay_len)
        return json.loads(raw.decode("utf-8"))

    # --- _GPU_BACKEND methods invoked by cp_patch.py ---

    def bisection_costes_f32(
        self, fi_c: np.ndarray, si_c: np.ndarray, scale_max: int,
        a: float, b: float, xmean: float, ymean: float,
    ) -> Optional[Tuple[float, float]]:
        n = int(fi_c.size)
        off_si = _align64(max(n * 4, 1))
        if not self._ensure_shm_capacity(off_si + n * 4):
            return None
        self._write_arr(0, fi_c)
        self._write_arr(off_si, si_c)
        rc, _, _, _, thr_fi, thr_si, _, _ = self._call(
            OP_COSTES_BISECT_F32,
            p0=n, p1=off_si, p2=int(scale_max),
            d0=float(a), d1=float(b), d2=float(xmean), d3=float(ymean),
        )
        if rc == -3:
            # A near-zero-r step needs scipy.stats.pearsonr: the caller reruns this bisection on the
            # container's CPU path (same result as CPU mode)
            return None
        if rc != 0:
            raise RuntimeError(f"GPU bisection_costes_f32 failed with rc={rc}")
        return float(thr_fi), float(thr_si)

    def rwc_dense_ranks_f32(self, vals_c: np.ndarray) -> Optional[Tuple[np.ndarray, int]]:
        n = int(vals_c.size)
        if n < 65536:
            # Small arrays stay on CPU (avoid RPC latency when CPU LSD radix takes <0.5ms)
            return None
        off_out = _align64(max(n * 4, 1))
        if not self._ensure_shm_capacity(off_out + n * 4):
            return None
        self._write_arr(0, vals_c)
        rc, _, max_rank, _, _, _, _, _ = self._call(OP_RWC_RANKS_F32, p0=n, p1=off_out)
        if rc == -2:
            # NaN detected: caller falls back to exact np.lexsort
            return None
        if rc != 0:
            raise RuntimeError(f"GPU rwc_dense_ranks_f32 failed with rc={rc}")
        out = np.frombuffer(self._mm, dtype=np.int32, count=n, offset=off_out).copy()
        return out, int(max_rank)

    def zernike_score_2d(
        self,
        labels_c: np.ndarray,
        rev_idx: np.ndarray,
        centers_c: np.ndarray,
        radii_c: np.ndarray,
        zn: np.ndarray,
        zm: np.ndarray,
        lut: np.ndarray,
    ) -> Optional[np.ndarray]:
        H, W = int(labels_c.shape[0]), int(labels_c.shape[1])
        max_label = int(rev_idx.size) - 1
        n_obj = int(radii_c.size)
        n_z = int(zn.size)
        lut_stride = int(lut.shape[1])

        out_bytes = n_obj * n_z * 8
        needed = self._estimate_layout(128, (labels_c, rev_idx, centers_c, radii_c, zn, zm, lut), out_bytes)
        if not self._ensure_shm_capacity(needed):
            return None

        off = 128
        off_lbl = off; off = self._write_arr(off, labels_c)
        off_rev = off; off = self._write_arr(off, rev_idx)
        off_ctr = off; off = self._write_arr(off, centers_c)
        off_rad = off; off = self._write_arr(off, radii_c)
        off_zn = off; off = self._write_arr(off, zn)
        off_zm = off; off = self._write_arr(off, zm)
        off_lut = off; off = self._write_arr(off, lut)
        off_out = off

        struct.pack_into(
            "<iiiiiiQQQQQQQQ", self._mm, 0,
            H, W, max_label, n_obj, lut_stride, n_z,
            off_lbl, off_rev, off_ctr, off_rad, off_zn, off_zm, off_lut, off_out,
        )
        rc, _, _, _, _, _, _, _ = self._call(OP_ZERNIKE_2D)
        if rc != 0:
            raise RuntimeError(f"GPU zernike_score_2d failed with rc={rc}")
        return np.frombuffer(self._mm, dtype=np.float64, count=n_obj * n_z, offset=off_out).reshape(n_obj, n_z).copy()

    def enhance_speckles_disk_f32(
        self, data_c: np.ndarray, radius: int, dx_by_dy: np.ndarray
    ) -> Optional[np.ndarray]:
        H, W = int(data_c.shape[0]), int(data_c.shape[1])
        needed = self._estimate_layout(0, (data_c, dx_by_dy), H * W * 4)
        if not self._ensure_shm_capacity(needed):
            return None
        off_src = 0
        off_dx = self._write_arr(off_src, data_c)
        off_dst = self._write_arr(off_dx, dx_by_dy)
        rc, _, _, _, _, _, _, _ = self._call(
            OP_ENHANCE_SPECKLES_F32,
            p0=H, p1=W, p2=int(radius), p3=off_src, p4=off_dx, p5=off_dst,
        )
        if rc != 0:
            raise RuntimeError(f"GPU enhance_speckles_disk_f32 failed with rc={rc}")
        return np.frombuffer(self._mm, dtype=np.float32, count=H * W, offset=off_dst).reshape(H, W).copy()

    def haralick_image_glcm_u8(
        self, img_u8: np.ndarray, scales: np.ndarray
    ) -> Optional[Tuple[np.ndarray, int]]:
        """Count image-level directed co-occurrence matrices on the GPU.

        Returns `(cmats, maxv)` with `cmats` shaped `(n_scales * 4, 65536)` int32; the caller computes
        Haralick features with the container's C99 library so GPU and CPU modes are bit-identical.
        """
        H, W = int(img_u8.shape[0]), int(img_u8.shape[1])
        n_scales = int(scales.size)
        if n_scales <= 0 or n_scales > 4:
            return None
        n_cmat_elems = n_scales * 4 * 65536
        needed = self._estimate_layout(0, (img_u8, scales), n_cmat_elems * 4 + 64)
        if not self._ensure_shm_capacity(needed):
            return None
        off_img = 0
        off_scales = self._write_arr(off_img, img_u8)
        off_out = self._write_arr(off_scales, scales)
        rc, _, _, _, _, _, _, _ = self._call(
            OP_HARALICK_IMAGE_U8,
            p0=H, p1=W, p2=n_scales, p3=off_img, p4=off_scales, p5=off_out,
        )
        if rc != 0:
            raise RuntimeError(f"GPU haralick_image_glcm_u8 failed with rc={rc}")
        cmats = np.frombuffer(self._mm, dtype=np.int32, count=n_cmat_elems, offset=off_out).reshape(n_scales * 4, 65536).copy()
        maxv = int(np.frombuffer(self._mm, dtype=np.int32, count=1, offset=off_out + n_cmat_elems * 4)[0])
        return cmats, maxv

    def granularity_csr_matvec_f64(
        self,
        n_obj: int,
        indptr: np.ndarray,
        indices: np.ndarray,
        data: np.ndarray,
        rec_flat: np.ndarray,
        areas: np.ndarray,
    ) -> Optional[np.ndarray]:
        nnz = int(indptr[n_obj])
        n_sub = int(rec_flat.size)
        ip_s = indptr[: n_obj + 1]
        idx_s = indices[: max(nnz, 1)]
        dat_s = data[: max(nnz, 1)]
        ar_s = areas[:n_obj]
        needed = self._estimate_layout(128, (ip_s, idx_s, dat_s, rec_flat, ar_s), n_obj * 8)
        if not self._ensure_shm_capacity(needed):
            return None
        off = 128
        off_ip = off; off = self._write_arr(off, ip_s)
        off_idx = off; off = self._write_arr(off, idx_s)
        off_dat = off; off = self._write_arr(off, dat_s)
        off_rec = off; off = self._write_arr(off, rec_flat)
        off_ar = off; off = self._write_arr(off, ar_s)
        off_out = off
        struct.pack_into(
            "<iiiQQQQQQ", self._mm, 0,
            n_obj, nnz, n_sub, off_ip, off_idx, off_dat, off_rec, off_ar, off_out,
        )
        rc, _, _, _, _, _, _, _ = self._call(OP_GRANULARITY_SPMV_F64)
        if rc != 0:
            raise RuntimeError(f"GPU granularity_csr_matvec_f64 failed with rc={rc}")
        return np.frombuffer(self._mm, dtype=np.float64, count=n_obj, offset=off_out).copy()

    def radial_dist_accum_f32(
        self,
        img_flat: np.ndarray,
        good_pix: np.ndarray,
        good_obj: np.ndarray,
        good_bin: np.ndarray,
        good_wedge: np.ndarray,
        n_obj: int,
        n_bins_tot: int,
    ) -> Optional[Tuple[np.ndarray, np.ndarray]]:
        n_img = int(img_flat.size)
        n_good = int(good_pix.size)
        if n_good < 100000:
            return None
        sz_hist = n_obj * n_bins_tot
        sz_wedge = sz_hist * 8
        off_inputs_end = self._estimate_layout(128, (img_flat, good_pix, good_obj, good_bin, good_wedge))
        off_wedge_est = _align64(off_inputs_end + max(sz_hist * 8, 1))
        if not self._ensure_shm_capacity(off_wedge_est + sz_wedge * 8):
            return None
        off = 128
        off_img = off; off = self._write_arr(off, img_flat)
        off_gp = off; off = self._write_arr(off, good_pix)
        off_go = off; off = self._write_arr(off, good_obj)
        off_gb = off; off = self._write_arr(off, good_bin)
        off_gw = off; off = self._write_arr(off, good_wedge)
        off_hist = off
        off_wedge = _align64(off_hist + max(sz_hist * 8, 1))
        struct.pack_into(
            "<QQiiQQQQQQQ", self._mm, 0,
            n_img, n_good, n_obj, n_bins_tot,
            off_img, off_gp, off_go, off_gb, off_gw, off_hist, off_wedge,
        )
        rc, _, _, _, _, _, _, _ = self._call(OP_RADIAL_ACCUM_F32)
        if rc != 0:
            raise RuntimeError(f"GPU radial_dist_accum_f32 failed with rc={rc}")
        hist = np.frombuffer(self._mm, dtype=np.float64, count=sz_hist, offset=off_hist).reshape(n_obj, n_bins_tot).copy()
        wedge = np.frombuffer(self._mm, dtype=np.float64, count=sz_wedge, offset=off_wedge).reshape(n_bins_tot, n_obj, 8).copy()
        return hist, wedge

    def disk_open_f32(self, src_f32: np.ndarray, radius: int, dx_table: np.ndarray) -> Optional[np.ndarray]:
        H, W = int(src_f32.shape[0]), int(src_f32.shape[1])
        n = H * W
        needed = self._estimate_layout(0, (src_f32, dx_table), n * 4)
        if not self._ensure_shm_capacity(needed):
            return None
        off_src = 0
        off_dx = self._write_arr(off_src, src_f32)
        off_dst = self._write_arr(off_dx, dx_table)
        rc, _, _, _, _, _, _, _ = self._call(
            OP_DISK_OPEN_F32,
            p0=H, p1=W, p2=radius, p3=off_src, p4=off_dx, p5=off_dst,
        )
        if rc != 0:
            raise RuntimeError(f"GPU disk_open_f32 failed with rc={rc}")
        return np.frombuffer(self._mm, dtype=np.float32, count=n, offset=off_dst).reshape(H, W).copy()

    def granularity_spectrum(
        self,
        pixels: np.ndarray,
        mask_u8: Optional[np.ndarray],
        ng: int,
        total_obj: int,
        indptr: np.ndarray,
        indices: np.ndarray,
        csr_data: np.ndarray,
        areas: np.ndarray,
        use_f32: bool = True,
    ) -> Optional[Tuple[np.ndarray, np.ndarray]]:
        H, W = int(pixels.shape[0]), int(pixels.shape[1])
        pix_arr = np.ascontiguousarray(pixels, dtype=np.float32 if use_f32 else np.float64)
        has_mask = 1 if mask_u8 is not None else 0
        msk_arr = np.ascontiguousarray(mask_u8, dtype=np.uint8) if has_mask else np.zeros(1, dtype=np.uint8)
        total_nnz = int(indptr[total_obj]) if total_obj > 0 else 0
        ip_s = np.ascontiguousarray(indptr[: total_obj + 1], dtype=np.int32)
        idx_s = np.ascontiguousarray(indices[: max(total_nnz, 1)], dtype=np.int32)
        dat_s = np.ascontiguousarray(csr_data[: max(total_nnz, 1)], dtype=np.float64)
        ar_s = np.ascontiguousarray(areas[: max(total_obj, 1)], dtype=np.int32)

        out_img_bytes = max(ng * 8, 8)
        out_obj_cnt = ng * max(total_obj, 1)
        out_obj_bytes = out_obj_cnt * 8
        off_in_end = self._estimate_layout(128, (pix_arr, msk_arr, ip_s, idx_s, dat_s, ar_s))
        off_obj_est = _align64(off_in_end + out_img_bytes)
        if not self._ensure_shm_capacity(off_obj_est + out_obj_bytes):
            return None

        off = 128
        off_pix = off; off = self._write_arr(off, pix_arr)
        off_msk = off; off = self._write_arr(off, msk_arr)
        off_ip = off; off = self._write_arr(off, ip_s)
        off_idx = off; off = self._write_arr(off, idx_s)
        off_dat = off; off = self._write_arr(off, dat_s)
        off_ar = off; off = self._write_arr(off, ar_s)
        off_img_m = off
        off_obj_m = _align64(off_img_m + out_img_bytes)

        struct.pack_into(
            "<iiiiiiQQQQQQQQ", self._mm, 0,
            H, W, ng, total_obj, total_nnz, has_mask,
            off_pix, off_msk, off_ip, off_idx, off_dat, off_ar, off_img_m, off_obj_m,
        )
        op = OP_GRANULARITY_SPECTRUM_F32 if use_f32 else OP_GRANULARITY_SPECTRUM_F64
        rc, _, _, _, _, _, _, _ = self._call(op)
        if rc != 0:
            raise RuntimeError(f"GPU granularity_spectrum(f32={use_f32}) failed with rc={rc}")
        img_means = np.frombuffer(self._mm, dtype=np.float64, count=ng, offset=off_img_m).copy()
        if total_obj > 0:
            obj_means = np.frombuffer(self._mm, dtype=np.float64, count=ng * total_obj, offset=off_obj_m).reshape(ng, total_obj).copy()
        else:
            obj_means = np.empty((ng, 0), dtype=np.float64)
        return img_means, obj_means

    def edt_2d_colors_f64(self, colors_i32: np.ndarray, max_color: int) -> Optional[np.ndarray]:
        H, W = int(colors_i32.shape[0]), int(colors_i32.shape[1])
        c_arr = np.ascontiguousarray(colors_i32, dtype=np.int32)
        n = H * W
        needed = self._estimate_layout(0, (c_arr,), n * 8)
        if not self._ensure_shm_capacity(needed):
            return None
        off_c = 0
        off_out = self._write_arr(off_c, c_arr)
        rc, _, _, _, _, _, _, _ = self._call(
            OP_EDT_2D_COLORS_F64,
            p0=H, p1=W, p2=max_color, p3=off_c, p4=off_out,
        )
        if rc != 0:
            raise RuntimeError(f"GPU edt_2d_colors_f64 failed with rc={rc}")
        return np.frombuffer(self._mm, dtype=np.float64, count=n, offset=off_out).reshape(H, W).copy()

    def illum_bg_gauss_f64(
        self,
        src_f32: np.ndarray,
        mask_u8: Optional[np.ndarray],
        block_h: int,
        block_w: int,
        kernel_1d: np.ndarray,
        rad: int,
    ) -> Optional[np.ndarray]:
        H, W = int(src_f32.shape[0]), int(src_f32.shape[1])
        n = H * W
        src_arr = np.ascontiguousarray(src_f32, dtype=np.float32)
        has_mask = 1 if mask_u8 is not None else 0
        msk_arr = np.ascontiguousarray(mask_u8, dtype=np.uint8) if has_mask else np.zeros(1, dtype=np.uint8)
        kern_arr = np.ascontiguousarray(kernel_1d, dtype=np.float64)
        needed = self._estimate_layout(128, (src_arr, msk_arr, kern_arr), n * 8)
        if not self._ensure_shm_capacity(needed):
            return None
        off = 128
        off_src = off; off = self._write_arr(off, src_arr)
        off_msk = off; off = self._write_arr(off, msk_arr)
        off_kern = off; off = self._write_arr(off, kern_arr)
        off_dst = off
        struct.pack_into(
            "<iiiiiiQQQQ", self._mm, 0,
            H, W, block_h, block_w, rad, has_mask,
            off_src, off_msk, off_kern, off_dst,
        )
        rc, _, _, _, _, _, _, _ = self._call(OP_ILLUM_BG_GAUSS_F64)
        if rc != 0:
            raise RuntimeError(f"GPU illum_bg_gauss_f64 failed with rc={rc}")
        return np.frombuffer(self._mm, dtype=np.float64, count=n, offset=off_dst).reshape(H, W).copy()

    def granularity_full_batch_f32(
        self,
        imgs_f32: np.ndarray,  # (C, H, W) contiguous float32
        subsample_size: float,
        image_sample_size: float,
        radius: int,
        dx_table: np.ndarray,
        ng: int,
        total_obj: int,
        indptr: np.ndarray,
        indices: np.ndarray,
        csr_data: np.ndarray,
        areas: np.ndarray,
    ) -> Optional[Tuple[np.ndarray, np.ndarray, np.ndarray]]:
        C, H, W = int(imgs_f32.shape[0]), int(imgs_f32.shape[1]), int(imgs_f32.shape[2])
        if C <= 0 or C > 16:
            return None
        imgs_arr = np.ascontiguousarray(imgs_f32, dtype=np.float32)
        dx_arr = np.ascontiguousarray(dx_table, dtype=np.int32)
        total_nnz = int(indptr[total_obj]) if total_obj > 0 else 0
        ip_s = np.ascontiguousarray(indptr[: total_obj + 1], dtype=np.int32)
        idx_s = np.ascontiguousarray(indices[: max(total_nnz, 1)], dtype=np.int32)
        dat_s = np.ascontiguousarray(csr_data[: max(total_nnz, 1)], dtype=np.float64)
        ar_s = np.ascontiguousarray(areas[: max(total_obj, 1)], dtype=np.int32)

        sm_bytes = max(C * 8, 8)
        im_bytes = max(ng * C * 8, 8)
        om_cnt = ng * C * max(total_obj, 1)
        om_bytes = om_cnt * 8
        off_in_end = self._estimate_layout(192, (imgs_arr, dx_arr, ip_s, idx_s, dat_s, ar_s))
        off_im_est = _align64(off_in_end + sm_bytes)
        off_om_est = _align64(off_im_est + im_bytes)
        if not self._ensure_shm_capacity(off_om_est + om_bytes):
            return None

        off = 192
        off_imgs = off; off = self._write_arr(off, imgs_arr)
        off_dx = off; off = self._write_arr(off, dx_arr)
        off_ip = off; off = self._write_arr(off, ip_s)
        off_idx = off; off = self._write_arr(off, idx_s)
        off_dat = off; off = self._write_arr(off, dat_s)
        off_ar = off; off = self._write_arr(off, ar_s)
        off_sm = off
        off_im = _align64(off_sm + sm_bytes)
        off_om = _align64(off_im + im_bytes)

        struct.pack_into(
            "<iiiiiiiddQQQQQQQQQ", self._mm, 0,
            C, H, W, radius, ng, total_obj, total_nnz,
            float(subsample_size), float(image_sample_size),
            off_imgs, off_dx, off_ip, off_idx, off_dat, off_ar, off_sm, off_im, off_om,
        )
        rc, _, _, _, _, _, _, _ = self._call(OP_GRANULARITY_FULL_BATCH_F32)
        if rc == 2:
            # GPU SMs already saturated by active granularity streams; co-schedule onto worker's 0-ULP C99 core!
            return None
        if rc != 0:
            raise RuntimeError(f"GPU granularity_full_batch_f32 failed with rc={rc}")
        start_means = np.frombuffer(self._mm, dtype=np.float64, count=C, offset=off_sm).copy()
        img_means = np.frombuffer(self._mm, dtype=np.float64, count=ng * C, offset=off_im).reshape(ng, C).copy()
        if total_obj > 0:
            obj_means = np.frombuffer(self._mm, dtype=np.float64, count=ng * C * total_obj, offset=off_om).reshape(ng, C, total_obj).copy()
        else:
            obj_means = np.empty((ng, C, 0), dtype=np.float64)
        return start_means, img_means, obj_means


BlackwellGpuRpcClient = CudaRpcClient
