/* Multi-architecture NVIDIA CUDA acceleration kernels for CellProfiler 4.2.8.
 *
 * Targets sm_75 (Turing), sm_80/86 (Ampere), sm_89 (Ada / RTX 40-series),
 * sm_90 (Hopper), sm_100 (Blackwell B200), and sm_120 (Blackwell RTX 50-series / PRO 6000)
 * with --fmad=false and strict IEEE-754 rounding for CellProfiler 4.2.8 numerical parity:
 *   Trap #1: Costes L2-resident warp reduction with NumPy 1.24 float32 threshold comparison,
 *            exact Python ((right - left) // (6/5)) + left schedule, and |r| < 1e-4 fallback hook.
 *   Trap #2: Zero-transcendental LUT Zernike & RadialDistribution keeping pixel_data in float32
 *            until casting to FP64 in registers (respecting 1:64 FP64:FP32 consumer/workstation ratios)
 *            with explicit non-FMA __dmul_rn / __dadd_rn on r2 <= 1.0 boundary checks.
 *   Trap #3: cub::DeviceRadixSort::SortPairs RWC dense ranking with strict row-major C-order
 *            index initialization and -0.0f normalization.
 *   Trap #4: Exact CSR bilinear-upsample SpMV matching scipy.ndimage.map_coordinates endpoint grid.
 *   Trap #5: RadialDistribution GPU accumulation preserves exact centrosome EDT center & bin maps.
 */

#include <cuda_runtime.h>
#include <cub/device/device_radix_sort.cuh>
#include <cub/device/device_scan.cuh>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <vector>

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

#define MAX_GPU_SLOTS 32

struct GpuSlot {
    cudaStream_t stream = nullptr;
    bool initialized = false;

    float *d_f32_a = nullptr;
    size_t cap_f32_a = 0;
    float *d_f32_b = nullptr;
    size_t cap_f32_b = 0;

    uint32_t *d_u32_a = nullptr;
    size_t cap_u32_a = 0;
    uint32_t *d_u32_b = nullptr;
    size_t cap_u32_b = 0;

    int32_t *d_i32_a = nullptr;
    size_t cap_i32_a = 0;
    int32_t *d_i32_b = nullptr;
    size_t cap_i32_b = 0;
    int32_t *d_i32_c = nullptr;
    size_t cap_i32_c = 0;
    int32_t *d_i32_d = nullptr;
    size_t cap_i32_d = 0;
    int32_t *d_i32_e = nullptr;
    size_t cap_i32_e = 0;

    uint8_t *d_u8_a = nullptr;
    size_t cap_u8_a = 0;

    double *d_f64_a = nullptr;
    size_t cap_f64_a = 0;
    double *d_f64_b = nullptr;
    size_t cap_f64_b = 0;
    double *d_f64_c = nullptr;
    size_t cap_f64_c = 0;
    double *d_f64_d = nullptr;
    size_t cap_f64_d = 0;
    double *d_f64_e = nullptr;
    size_t cap_f64_e = 0;
    double *d_f64_f = nullptr;
    size_t cap_f64_f = 0;
    double *d_f64_g = nullptr;
    size_t cap_f64_g = 0;
    double *d_f64_h = nullptr;
    size_t cap_f64_h = 0;

    void *d_cub_tmp = nullptr;
    size_t cap_cub_tmp = 0;

    /* Pinned host scratch for small scalar/histogram readbacks */
    double *h_pinned_f64 = nullptr;
    int32_t *h_pinned_i32 = nullptr;

    /* Unmasked CorrectIlluminationCalculate bleed-over image (Gaussian of an all-ones mask): depends
     * only on (H, W, kernel), so it is computed once per slot and reused */
    double *d_bleed_cache = nullptr;
    size_t cap_bleed_cache = 0;
    int32_t bleed_H = -1;
    int32_t bleed_W = -1;
    std::vector<double> bleed_kernel;
};

static GpuSlot g_slots[MAX_GPU_SLOTS];
static std::mutex g_init_mutex;

template <typename T>
static int ensure_dev_buf(T **ptr, size_t *cap, size_t need) {
    if (need == 0) need = 1;
    if (*cap >= need && *ptr != nullptr) return 0;
    if (*ptr != nullptr) {
        cudaFree(*ptr);
        *ptr = nullptr;
        *cap = 0;
    }
    size_t alloc_n = need + (need / 8); /* 12.5% headroom to minimize reallocs */
    cudaError_t err = cudaMalloc(reinterpret_cast<void **>(ptr), alloc_n * sizeof(T));
    if (err != cudaSuccess) {
        *ptr = nullptr;
        *cap = 0;
        return static_cast<int>(err);
    }
    *cap = alloc_n;
    return 0;
}

static int ensure_void_buf(void **ptr, size_t *cap, size_t need_bytes) {
    if (need_bytes == 0) need_bytes = 256;
    if (*cap >= need_bytes && *ptr != nullptr) return 0;
    if (*ptr != nullptr) {
        cudaFree(*ptr);
        *ptr = nullptr;
        *cap = 0;
    }
    size_t alloc_b = need_bytes + (need_bytes / 8);
    cudaError_t err = cudaMalloc(ptr, alloc_b);
    if (err != cudaSuccess) {
        *ptr = nullptr;
        *cap = 0;
        return static_cast<int>(err);
    }
    *cap = alloc_b;
    return 0;
}

/* --------------------------------------------------------------------------
 * Kernel 1: Costes L2-resident fused warp-reduction masked Pearson (Trap #1)
 * -------------------------------------------------------------------------- */

__device__ __forceinline__ double warp_reduce_sum_f64(double val) {
    unsigned mask = 0xFFFFFFFFu;
    for (int offset = 16; offset > 0; offset >>= 1) {
        val += __shfl_down_sync(mask, val, offset);
    }
    return val;
}

__device__ __forceinline__ unsigned long long warp_reduce_sum_u64(unsigned long long val) {
    unsigned mask = 0xFFFFFFFFu;
    for (int offset = 16; offset > 0; offset >>= 1) {
        val += __shfl_down_sync(mask, val, offset);
    }
    return val;
}

__global__ void k_costes_masked_pearson_f32(
    const float *__restrict__ fi,
    const float *__restrict__ si,
    int64_t n,
    float thr_fi,
    float thr_si,
    double mx0,
    double my0,
    double *__restrict__ out_acc /* [sx, sy, sxx, syy, sxy, count_as_f64] */
) {
    unsigned long long l_cnt = 0ULL;
    double l_sx = 0.0, l_sy = 0.0, l_sxx = 0.0, l_syy = 0.0, l_sxy = 0.0;

    int64_t tid = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;

    for (int64_t k = tid; k < n; k += stride) {
        float xf = fi[k];
        float yf = si[k];
        if ((xf < thr_fi) || (yf < thr_si)) {
            double dx = static_cast<double>(xf) - mx0;
            double dy = static_cast<double>(yf) - my0;
            l_sx += dx;
            l_sy += dy;
            l_sxx += dx * dx;
            l_syy += dy * dy;
            l_sxy += dx * dy;
            l_cnt += 1ULL;
        }
    }

    l_sx = warp_reduce_sum_f64(l_sx);
    l_sy = warp_reduce_sum_f64(l_sy);
    l_sxx = warp_reduce_sum_f64(l_sxx);
    l_syy = warp_reduce_sum_f64(l_syy);
    l_sxy = warp_reduce_sum_f64(l_sxy);
    l_cnt = warp_reduce_sum_u64(l_cnt);

    __shared__ double s_buf[5][8];
    __shared__ unsigned long long s_cnt[8];
    int lane = threadIdx.x & 31;
    int warp = threadIdx.x >> 5;
    int n_warps = blockDim.x >> 5;

    if (lane == 0) {
        s_buf[0][warp] = l_sx;
        s_buf[1][warp] = l_sy;
        s_buf[2][warp] = l_sxx;
        s_buf[3][warp] = l_syy;
        s_buf[4][warp] = l_sxy;
        s_cnt[warp] = l_cnt;
    }
    __syncthreads();

    if (warp == 0) {
        double v0 = (lane < n_warps) ? s_buf[0][lane] : 0.0;
        double v1 = (lane < n_warps) ? s_buf[1][lane] : 0.0;
        double v2 = (lane < n_warps) ? s_buf[2][lane] : 0.0;
        double v3 = (lane < n_warps) ? s_buf[3][lane] : 0.0;
        double v4 = (lane < n_warps) ? s_buf[4][lane] : 0.0;
        unsigned long long vc = (lane < n_warps) ? s_cnt[lane] : 0ULL;

        v0 = warp_reduce_sum_f64(v0);
        v1 = warp_reduce_sum_f64(v1);
        v2 = warp_reduce_sum_f64(v2);
        v3 = warp_reduce_sum_f64(v3);
        v4 = warp_reduce_sum_f64(v4);
        vc = warp_reduce_sum_u64(vc);

        if (lane == 0 && vc > 0ULL) {
            atomicAdd(&out_acc[0], v0);
            atomicAdd(&out_acc[1], v1);
            atomicAdd(&out_acc[2], v2);
            atomicAdd(&out_acc[3], v3);
            atomicAdd(&out_acc[4], v4);
            atomicAdd(&out_acc[5], static_cast<double>(vc));
        }
    }
}

/* --------------------------------------------------------------------------
 * Kernel 2: RWC exact dense ranks via cub::DeviceRadixSort::SortPairs (Trap #3)
 * -------------------------------------------------------------------------- */

__global__ void k_rwc_prep_keys_f32(
    const float *__restrict__ vals,
    int64_t n,
    uint32_t *__restrict__ out_keys,
    int32_t *__restrict__ out_idx,
    int32_t *__restrict__ out_has_nan
) {
    int64_t tid = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
    for (int64_t i = tid; i < n; i += stride) {
        float v = vals[i];
        if (isnan(v)) {
            atomicExch(out_has_nan, 1);
            out_keys[i] = 0u;
            out_idx[i] = static_cast<int32_t>(i);
            continue;
        }
        uint32_t u = __float_as_uint(v);
        if (u == 0x80000000u) u = 0u; /* normalize -0.0f -> +0.0f */
        uint32_t mask = (u & 0x80000000u) ? 0xFFFFFFFFu : 0x80000000u;
        out_keys[i] = u ^ mask;
        out_idx[i] = static_cast<int32_t>(i); /* strict C-order raster index */
    }
}

__global__ void k_rwc_mark_diffs(
    const uint32_t *__restrict__ sorted_keys,
    int64_t n,
    int32_t *__restrict__ out_diff
) {
    int64_t tid = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
    for (int64_t i = tid; i < n; i += stride) {
        out_diff[i] = (i > 0 && sorted_keys[i] != sorted_keys[i - 1]) ? 1 : 0;
    }
}

__global__ void k_rwc_scatter_ranks(
    const int32_t *__restrict__ sorted_idx,
    const int32_t *__restrict__ sorted_ranks,
    int64_t n,
    int32_t *__restrict__ out_ranks
) {
    int64_t tid = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
    for (int64_t i = tid; i < n; i += stride) {
        out_ranks[sorted_idx[i]] = sorted_ranks[i];
    }
}

/* --------------------------------------------------------------------------
 * Kernel 3: Zero-transcendental LUT Zernike (Trap #2, exact non-FMA r2 <= 1.0)
 * -------------------------------------------------------------------------- */

/* Deterministic two-phase Zernike accumulation, bit-identical to the C99 zernike_score_2d loop.
 * The C99 path adds each object's pixel terms in global row-major order. Here the host lists every
 * object's pixels in that order (CSR `entries`); phase 1 computes all per-pixel terms in parallel with
 * the C99 path's exact non-FMA arithmetic, and phase 2 adds each object's terms sequentially in CSR
 * order. Same terms, same order -> same doubles, with no floating-point atomics (run-to-run stable).
 * Skipped pixels (r2 > 1) and the absent imaginary part of m == 0 terms contribute +0.0, which is an
 * exact identity for these accumulators (they start at +0.0 and round-to-nearest never yields -0.0). */
/* Radix keys for the CSR build: key = object index (n_obj for background/unused labels), value =
 * linear pixel index. cub's LSD radix sort is stable, so each object's pixels stay in row-major order.
 * Integer atomics count pixels per object (order-independent). */
__global__ void k_zernike_csr_keys(
    const int32_t *__restrict__ labels, int32_t n_pix, const int32_t *__restrict__ rev_idx, int32_t max_label,
    int32_t n_obj, uint32_t *__restrict__ keys, int32_t *__restrict__ vals, int32_t *__restrict__ counts
) {
    int32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n_pix) return;
    int32_t lbl = labels[i];
    int32_t oi = (lbl > 0 && lbl <= max_label) ? rev_idx[lbl] : -1;
    if (oi < 0 || oi >= n_obj) oi = n_obj;
    keys[i] = static_cast<uint32_t>(oi);
    vals[i] = i;
    if (oi < n_obj) atomicAdd(&counts[oi], 1);
}

__global__ void k_zernike_terms(
    const int32_t *__restrict__ entries,  /* linear pixel index per CSR entry */
    const uint32_t *__restrict__ entry_obj,/* object index per CSR entry (sorted radix keys) */
    const int32_t *__restrict__ n_entries, /* device scalar: number of foreground entries */
    int32_t e0,
    int32_t n_e,
    int32_t W,
    const double *__restrict__ centers_yx,
    const double *__restrict__ radii,
    const int32_t *__restrict__ zn,
    const int32_t *__restrict__ zm,
    const double *__restrict__ lut,
    int32_t lut_stride,
    int32_t n_z,
    int32_t m_max,
    int32_t chunk_cap,
    double *__restrict__ terms_re,        /* (chunk_cap, n_z): entry-major so phase 2 reads coalesce */
    double *__restrict__ terms_im         /* (chunk_cap, n_z) */
) {
    int32_t le = blockIdx.x * blockDim.x + threadIdx.x;
    if (le >= n_e) return;
    int32_t e = e0 + le;
    if (e >= *n_entries) return;
    int32_t pix = entries[e];
    int32_t oi = static_cast<int32_t>(entry_obj[e]);
    int32_t y = pix / W;
    int32_t x = pix - y * W;
    double r = radii[oi];
    double cy = centers_yx[2 * oi + 0];
    double cx = centers_yx[2 * oi + 1];
    double yn = __ddiv_rn(__dsub_rn(static_cast<double>(y), cy), r);
    double xn = __ddiv_rn(__dsub_rn(static_cast<double>(x), cx), r);
    double r2 = __dadd_rn(__dmul_rn(xn, xn), __dmul_rn(yn, yn));
    if (r2 > 1.0) {
        for (int32_t idx = 0; idx < n_z; ++idx) {
            terms_re[static_cast<size_t>(le) * n_z + idx] = 0.0;
            terms_im[static_cast<size_t>(le) * n_z + idx] = 0.0;
        }
        return;
    }
    double zr[32], zi[32];
    zr[0] = 1.0;
    zi[0] = 0.0;
    for (int32_t m = 1; m <= m_max; ++m) {
        double pr = zr[m - 1];
        double pi = zi[m - 1];
        zr[m] = __dsub_rn(__dmul_rn(pr, yn), __dmul_rn(pi, xn));
        zi[m] = __dadd_rn(__dmul_rn(pr, xn), __dmul_rn(pi, yn));
    }
    for (int32_t idx = 0; idx < n_z; ++idx) {
        int32_t n = zn[idx];
        int32_t m = zm[idx];
        int32_t nk = (n - m) / 2 + 1;
        const double *lrow = lut + static_cast<size_t>(idx) * static_cast<size_t>(lut_stride);
        double sv = 0.0;
        for (int32_t k = 0; k < nk; ++k) {
            sv = __dadd_rn(__dmul_rn(sv, r2), lrow[k]);
        }
        double tre, tim;
        if (m == 0) {
            tre = sv;
            tim = 0.0;
        } else {
            tre = __dmul_rn(sv, zr[m]);
            tim = __dmul_rn(sv, zi[m]);
        }
        terms_re[static_cast<size_t>(le) * n_z + idx] = tre;
        terms_im[static_cast<size_t>(le) * n_z + idx] = tim;
    }
}

__global__ void k_zernike_ordered_sum(
    const int32_t *__restrict__ obj_start, /* (n_obj + 1) CSR offsets */
    int32_t o_lo,
    int32_t o_cnt,
    int32_t e0,
    int32_t e1,
    int32_t n_z,
    int32_t chunk_cap,
    const double *__restrict__ terms_re,
    const double *__restrict__ terms_im,
    double *__restrict__ acc_re,           /* (n_obj, n_z), continued across chunks */
    double *__restrict__ acc_im
) {
    int64_t t = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (t >= static_cast<int64_t>(o_cnt) * n_z) return;
    int32_t oi = o_lo + static_cast<int32_t>(t / n_z);
    int32_t idx = static_cast<int32_t>(t % n_z);
    int32_t b = obj_start[oi] > e0 ? obj_start[oi] : e0;
    int32_t eend = obj_start[oi + 1] < e1 ? obj_start[oi + 1] : e1;
    if (b >= eend) return;
    size_t out_i = static_cast<size_t>(oi) * n_z + idx;
    double sre = acc_re[out_i];
    double sim = acc_im[out_i];
    const double *tr = terms_re + idx;
    const double *ti = terms_im + idx;
#pragma unroll 8
    for (int32_t e = b; e < eend; ++e) {
        size_t off = static_cast<size_t>(e - e0) * n_z;
        sre = __dadd_rn(sre, tr[off]);
        sim = __dadd_rn(sim, ti[off]);
    }
    acc_re[out_i] = sre;
    acc_im[out_i] = sim;
}

__global__ void k_zernike_finalize(
    const double *__restrict__ acc_re,
    const double *__restrict__ acc_im,
    const double *__restrict__ radii,
    int32_t n_obj,
    int32_t n_z,
    double *__restrict__ out_scores
) {
    int32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    int32_t total = n_obj * n_z;
    if (idx >= total) return;
    int32_t oi = idx / n_z;
    double r = radii[oi];
    /* Same operation order as the C99 path: (M_PI * r) * r, sqrt(re*re + im*im) / area */
    double area = __dmul_rn(__dmul_rn(M_PI, r), r);
    double re = acc_re[idx];
    double im = acc_im[idx];
    out_scores[idx] = __ddiv_rn(__dsqrt_rn(__dadd_rn(__dmul_rn(re, re), __dmul_rn(im, im))), area);
}

/* --------------------------------------------------------------------------
 * Kernel 4: EnhanceOrSuppressFeatures exact 0-ULP disk(r) min/max filter
 * -------------------------------------------------------------------------- */

__device__ __forceinline__ int32_t d_reflect_idx(int32_t i, int32_t N) {
    if (N <= 1) return 0;
    while (i < 0 || i >= N) {
        if (i < 0) i = -i - 1;
        if (i >= N) i = 2 * N - 1 - i;
    }
    return i;
}

__global__ void k_disk_rank_filter_tiled_f32(
    const float *__restrict__ src,
    int32_t H,
    int32_t W,
    int32_t radius,
    const int32_t *__restrict__ dx_by_dy,
    int32_t is_max,
    float *__restrict__ dst
) {
    /* Shared-memory tile for 16x16 output block with radius <= 24 halo (max 64x64 = 16 KB) */
    __shared__ float s_tile[64][64];
    int32_t bx = blockIdx.x * 16;
    int32_t by = blockIdx.y * 16;
    int32_t tile_dim = 16 + 2 * radius;
    int32_t tid = threadIdx.y * 16 + threadIdx.x;
    int32_t total = tile_dim * tile_dim;

    for (int32_t idx = tid; idx < total; idx += 256) {
        int32_t ty = idx / tile_dim;
        int32_t tx = idx - ty * tile_dim;
        int32_t sy = d_reflect_idx(by + ty - radius, H);
        int32_t sx = d_reflect_idx(bx + tx - radius, W);
        s_tile[ty][tx] = src[static_cast<int64_t>(sy) * W + sx];
    }
    __syncthreads();

    int32_t x = bx + threadIdx.x;
    int32_t y = by + threadIdx.y;
    if (x >= W || y >= H) return;

    int32_t cy = threadIdx.y + radius;
    int32_t cx = threadIdx.x + radius;
    int32_t K = 2 * radius + 1;
    float best = is_max ? -INFINITY : INFINITY;

    if (!is_max) {
        for (int32_t i = 0; i < K; ++i) {
            int32_t h = dx_by_dy[i];
            if (h < 0) continue;
            const float *srow = s_tile[cy + i - radius];
            for (int32_t dx = -h; dx <= h; ++dx) {
                float v = srow[cx + dx];
                if (v < best) best = v;
            }
        }
    } else {
        for (int32_t i = 0; i < K; ++i) {
            int32_t h = dx_by_dy[i];
            if (h < 0) continue;
            const float *srow = s_tile[cy + i - radius];
            for (int32_t dx = -h; dx <= h; ++dx) {
                float v = srow[cx + dx];
                if (v > best) best = v;
            }
        }
    }
    dst[static_cast<int64_t>(y) * W + x] = best;
}

__global__ void k_disk_rank_filter_f32(
    const float *__restrict__ src,
    int32_t H,
    int32_t W,
    int32_t radius,
    const int32_t *__restrict__ dx_by_dy,
    int32_t is_max,
    float *__restrict__ dst
) {
    int32_t x = blockIdx.x * blockDim.x + threadIdx.x;
    int32_t y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= W || y >= H) return;

    float best = is_max ? -INFINITY : INFINITY;
    int32_t K = 2 * radius + 1;

    /* Fast path for strictly interior pixels (no boundary reflection) */
    if (y >= radius && y < H - radius && x >= radius && x < W - radius) {
        if (!is_max) {
            for (int32_t i = 0; i < K; ++i) {
                int32_t h = dx_by_dy[i];
                if (h < 0) continue;
                const float *row = src + static_cast<int64_t>(y + i - radius) * W;
                for (int32_t dx = -h; dx <= h; ++dx) {
                    float v = row[x + dx];
                    if (v < best) best = v;
                }
            }
        } else {
            for (int32_t i = 0; i < K; ++i) {
                int32_t h = dx_by_dy[i];
                if (h < 0) continue;
                const float *row = src + static_cast<int64_t>(y + i - radius) * W;
                for (int32_t dx = -h; dx <= h; ++dx) {
                    float v = row[x + dx];
                    if (v > best) best = v;
                }
            }
        }
    } else {
        for (int32_t i = 0; i < K; ++i) {
            int32_t h = dx_by_dy[i];
            if (h < 0) continue;
            int32_t sy = d_reflect_idx(y + i - radius, H);
            const float *row = src + static_cast<int64_t>(sy) * W;
            for (int32_t dx = -h; dx <= h; ++dx) {
                int32_t sx = d_reflect_idx(x + dx, W);
                float v = row[sx];
                if (!is_max) {
                    if (v < best) best = v;
                } else {
                    if (v > best) best = v;
                }
            }
        }
    }
    dst[static_cast<int64_t>(y) * W + x] = best;
}

__global__ void k_sub_f32(const float *__restrict__ a, const float *__restrict__ b, int64_t n, float *__restrict__ out) {
    int64_t tid = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
    for (int64_t i = tid; i < n; i += stride) {
        out[i] = a[i] - b[i];
    }
}

/* --------------------------------------------------------------------------
 * Kernel 5: MeasureTexture whole-image L2-resident GLCM across all scales & 4 dirs
 * -------------------------------------------------------------------------- */

__global__ void k_haralick_image_glcm_u8(
    const uint8_t *__restrict__ img_u8,
    int32_t H,
    int32_t W,
    const int32_t *__restrict__ scales,
    int32_t n_scales,
    int32_t *__restrict__ cmats, /* shape (n_scales * 4, 65536) */
    int32_t *__restrict__ out_maxv
) {
    int32_t x = blockIdx.x * blockDim.x + threadIdx.x;
    int32_t y = blockIdx.y * blockDim.y + threadIdx.y;
    bool in_bounds = (x < W && y < H);
    uint8_t a = in_bounds ? img_u8[static_cast<int64_t>(y) * W + x] : 0u;

    /* Full-warp max reduction (all 32 lanes active, safe for arbitrary H, W) */
    unsigned int val = static_cast<unsigned int>(a);
    for (int offset = 16; offset > 0; offset >>= 1) {
        unsigned int other = __shfl_down_sync(0xFFFFFFFFu, val, offset);
        if (other > val) val = other;
    }
    int lane = (threadIdx.y * blockDim.x + threadIdx.x) & 31;
    if (lane == 0 && val > 0u) {
        atomicMax(out_maxv, static_cast<int32_t>(val));
    }
    if (!in_bounds) return;

    int32_t a_hi = static_cast<int32_t>(a) << 8;
    for (int32_t si = 0; si < n_scales; ++si) {
        int32_t d = scales[si];
        int32_t *base = cmats + static_cast<size_t>(si * 4) * 65536;
        /* dir 0: (0, +d) */
        if (x + d < W) {
            uint8_t b = img_u8[static_cast<int64_t>(y) * W + (x + d)];
            atomicAdd(&base[0 * 65536 + (a_hi | static_cast<int32_t>(b))], 1);
        }
        if (y + d < H) {
            const uint8_t *row2 = img_u8 + static_cast<int64_t>(y + d) * W;
            /* dir 1: (+d, +d) */
            if (x + d < W) {
                atomicAdd(&base[1 * 65536 + (a_hi | static_cast<int32_t>(row2[x + d]))], 1);
            }
            /* dir 2: (+d, 0) */
            atomicAdd(&base[2 * 65536 + (a_hi | static_cast<int32_t>(row2[x]))], 1);
            /* dir 3: (+d, -d) */
            if (x >= d) {
                atomicAdd(&base[3 * 65536 + (a_hi | static_cast<int32_t>(row2[x - d]))], 1);
            }
        }
    }
}

/* Exact host-side Haralick 13-feature computation from exact GPU integer GLCM */

/* --------------------------------------------------------------------------
 * Kernel 6: Granularity CSR SpMV (Trap #4 exact endpoint convention)
 * -------------------------------------------------------------------------- */

__global__ void k_granularity_csr_matvec_f64(
    int32_t n_obj,
    const int32_t *__restrict__ indptr,
    const int32_t *__restrict__ indices,
    const double *__restrict__ data,
    const double *__restrict__ rec_flat,
    const int32_t *__restrict__ areas,
    double *__restrict__ out_means
) {
    int32_t l = blockIdx.x * blockDim.x + threadIdx.x;
    if (l >= n_obj) return;
    if (areas[l] <= 0) {
        out_means[l] = NAN;
        return;
    }
    double s = 0.0;
    int32_t start = indptr[l];
    int32_t end = indptr[l + 1];
    for (int32_t k = start; k < end; ++k) {
        s = __dadd_rn(s, __dmul_rn(data[k], rec_flat[indices[k]]));
    }
    out_means[l] = s;
}

/* --------------------------------------------------------------------------
 * Kernel 7: RadialDistribution GPU accumulation (Traps #2 & #5)
 * -------------------------------------------------------------------------- */

__global__ void k_radial_dist_accum_f32(
    const float *__restrict__ img_flat,
    const int32_t *__restrict__ good_pix_idx,
    const int32_t *__restrict__ good_obj_idx,
    const int32_t *__restrict__ good_bin,
    const int32_t *__restrict__ good_wedge,
    int64_t n_good,
    int32_t n_obj,
    int32_t n_bins_tot,
    double *__restrict__ out_hist,
    double *__restrict__ out_wedge
) {
    int64_t tid = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
    for (int64_t k = tid; k < n_good; k += stride) {
        /* Trap #2: keep pixel_data in float32 until casting to FP64 in registers */
        double v = static_cast<double>(img_flat[good_pix_idx[k]]);
        int32_t oi = good_obj_idx[k];
        int32_t b = good_bin[k];
        int32_t w = good_wedge[k];
        atomicAdd(&out_hist[static_cast<size_t>(oi) * static_cast<size_t>(n_bins_tot) + static_cast<size_t>(b)], v);
        atomicAdd(&out_wedge[(static_cast<size_t>(b) * static_cast<size_t>(n_obj) + static_cast<size_t>(oi)) * 8 + static_cast<size_t>(w)], v);
    }
}

/* --------------------------------------------------------------------------
 * Kernel 8: Full GPU-Resident MeasureGranularity Spectrum (0-ULP Geodesic Reconstruction)
 *   - 32x32 bank-conflict-free shared-memory transpose
 *   - 4-connected cross erosion (exact match to skimage.morphology.erosion(disk(1)))
 *   - Coalesced alternating column/transposed-row sweeps to exact lattice fixed point
 *   - Masked/unmasked image sum + stacked multi-compartment CSR SpMV
 * -------------------------------------------------------------------------- */

__global__ void k_transpose_f32(
    const float *__restrict__ src,
    float *__restrict__ dst,
    int32_t H,
    int32_t W
) {
    __shared__ float tile[32][33];
    int32_t x = blockIdx.x * 32 + threadIdx.x;
    int32_t y = blockIdx.y * 32 + threadIdx.y;
    if (x < W && y < H) {
        tile[threadIdx.y][threadIdx.x] = src[static_cast<size_t>(y) * W + x];
    }
    __syncthreads();
    int32_t ox = blockIdx.y * 32 + threadIdx.x;
    int32_t oy = blockIdx.x * 32 + threadIdx.y;
    if (ox < H && oy < W) {
        dst[static_cast<size_t>(oy) * H + ox] = tile[threadIdx.x][threadIdx.y];
    }
}

__global__ void k_erode_cross_f32(
    const float *__restrict__ src,
    const uint8_t *__restrict__ valid_mask,
    int32_t H,
    int32_t W,
    float *__restrict__ dst
) {
    int32_t x = blockIdx.x * blockDim.x + threadIdx.x;
    int32_t y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= W || y >= H) return;
    auto read_val = [&](int32_t r, int32_t c) -> float {
        size_t idx = static_cast<size_t>(r) * W + c;
        if (valid_mask != nullptr && valid_mask[idx] == 0) return 0.0f;
        return src[idx];
    };
    float m = read_val(y, x);
    if (y > 0)     m = fminf(m, read_val(y - 1, x));
    if (y + 1 < H) m = fminf(m, read_val(y + 1, x));
    if (x > 0)     m = fminf(m, read_val(y, x - 1));
    if (x + 1 < W) m = fminf(m, read_val(y, x + 1));
    dst[static_cast<size_t>(y) * W + x] = m;
}

__global__ void k_geodesic_col_sweep_f32(
    float *__restrict__ rec,
    const float *__restrict__ mask_img,
    int32_t H,
    int32_t W,
    int32_t *__restrict__ d_changed
) {
    int32_t x = blockIdx.x * blockDim.x + threadIdx.x;
    if (x >= W) return;

    int changed = 0;
    size_t idx = static_cast<size_t>(x);
    float prev = fminf(rec[idx], mask_img[idx]);
    if (prev != rec[idx]) {
        rec[idx] = prev;
        changed = 1;
    }
    for (int32_t y = 1; y < H; ++y) {
        idx += static_cast<size_t>(W);
        float cur = rec[idx];
        float m = mask_img[idx];
        float cand = fminf(m, fmaxf(cur, prev));
        if (cand > cur) {
            rec[idx] = cand;
            changed = 1;
        }
        prev = cand;
    }
    float next_v = prev;
    for (int32_t y = H - 2; y >= 0; --y) {
        idx -= static_cast<size_t>(W);
        float cur = rec[idx];
        float m = mask_img[idx];
        float cand = fminf(m, fmaxf(cur, next_v));
        if (cand > cur) {
            rec[idx] = cand;
            changed = 1;
        }
        next_v = cand;
    }
    if (changed && d_changed != nullptr) {
        *d_changed = 1;
    }
}

/* 32x32 shared-memory tile local geodesic relaxation: converges arbitrarily twisted
 * local spirals/hooks inside each 32x32 tile in on-chip SRAM with zero DRAM traffic. */
__global__ void k_geodesic_tile_relax_f32(
    float *__restrict__ rec,
    const float *__restrict__ mask_img,
    int32_t H,
    int32_t W,
    int32_t *__restrict__ d_changed
) {
    /* 16x16 block handling a 16x16 tile + 1-px halo (18x18 shared array) */
    __shared__ float s_rec[18][18];
    int32_t tx = threadIdx.x;
    int32_t ty = threadIdx.y;
    int32_t x0 = blockIdx.x * 16;
    int32_t y0 = blockIdx.y * 16;
    int32_t gx = x0 + tx;
    int32_t gy = y0 + ty;
    int32_t sx = tx + 1;
    int32_t sy = ty + 1;

    float init_v = (gx < W && gy < H) ? rec[static_cast<size_t>(gy) * W + gx] : -INFINITY;
    float m_v = (gx < W && gy < H) ? mask_img[static_cast<size_t>(gy) * W + gx] : -INFINITY;
    s_rec[sy][sx] = init_v;

    /* Load 1-px halo borders */
    if (ty == 0) {
        int32_t hy = y0 - 1;
        s_rec[0][sx] = (hy >= 0 && gx < W) ? rec[static_cast<size_t>(hy) * W + gx] : -INFINITY;
    }
    if (ty == 15) {
        int32_t hy = y0 + 16;
        s_rec[17][sx] = (hy < H && gx < W) ? rec[static_cast<size_t>(hy) * W + gx] : -INFINITY;
    }
    if (tx == 0) {
        int32_t hx = x0 - 1;
        s_rec[sy][0] = (hx >= 0 && gy < H) ? rec[static_cast<size_t>(gy) * W + hx] : -INFINITY;
    }
    if (tx == 15) {
        int32_t hx = x0 + 16;
        s_rec[sy][17] = (hx < W && gy < H) ? rec[static_cast<size_t>(gy) * W + hx] : -INFINITY;
    }
    __syncthreads();

    int any_tile_change = 0;
    for (int it = 0; it < 32; ++it) {
        int local_chg = 0;
        if (gx < W && gy < H) {
            float cur = s_rec[sy][sx];
            float nb = fmaxf(fmaxf(s_rec[sy - 1][sx], s_rec[sy + 1][sx]),
                             fmaxf(s_rec[sy][sx - 1], s_rec[sy][sx + 1]));
            float cand = fminf(m_v, fmaxf(cur, nb));
            if (cand > cur) {
                s_rec[sy][sx] = cand;
                local_chg = 1;
                any_tile_change = 1;
            }
        }
        if (!__syncthreads_or(local_chg)) break;
    }

    if (any_tile_change && gx < W && gy < H) {
        float final_v = s_rec[sy][sx];
        if (final_v > init_v) {
            rec[static_cast<size_t>(gy) * W + gx] = final_v;
            if (d_changed != nullptr) *d_changed = 1;
        }
    }
}

__global__ void k_sum_f32_to_f64_masked(
    const float *__restrict__ arr,
    const uint8_t *__restrict__ valid_mask,
    int64_t n,
    double *__restrict__ out_sum
) {
    __shared__ double s_sum[8];
    int64_t tid = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
    double acc = 0.0;
    if (valid_mask == nullptr) {
        for (int64_t i = tid; i < n; i += stride) {
            acc += static_cast<double>(arr[i]);
        }
    } else {
        for (int64_t i = tid; i < n; i += stride) {
            if (valid_mask[i]) acc += static_cast<double>(arr[i]);
        }
    }
    unsigned m = 0xFFFFFFFFu;
    for (int off = 16; off > 0; off >>= 1) {
        acc += __shfl_down_sync(m, acc, off);
    }
    int lane = threadIdx.x & 31;
    int warp = threadIdx.x >> 5;
    if (lane == 0) s_sum[warp] = acc;
    __syncthreads();
    if (warp == 0) {
        double v = (lane < (blockDim.x >> 5)) ? s_sum[lane] : 0.0;
        for (int off = 16; off > 0; off >>= 1) {
            v += __shfl_down_sync(m, v, off);
        }
        if (lane == 0) atomicAdd(out_sum, v);
    }
}

__global__ void k_granularity_csr_matvec_f32_to_f64(
    int32_t n_obj,
    const int32_t *__restrict__ indptr,
    const int32_t *__restrict__ indices,
    const double *__restrict__ data,
    const float *__restrict__ rec_flat,
    const int32_t *__restrict__ areas,
    double *__restrict__ out_means
) {
    int32_t l = blockIdx.x * blockDim.x + threadIdx.x;
    if (l >= n_obj) return;
    if (areas[l] <= 0) {
        out_means[l] = NAN;
        return;
    }
    double s = 0.0;
    int32_t start = indptr[l];
    int32_t end = indptr[l + 1];
    for (int32_t k = start; k < end; ++k) {
        s = __dadd_rn(s, __dmul_rn(data[k], static_cast<double>(rec_flat[indices[k]])));
    }
    out_means[l] = s;
}

__global__ void k_transpose_f64(
    const double *__restrict__ src,
    double *__restrict__ dst,
    int32_t H,
    int32_t W
) {
    __shared__ double tile[32][33];
    int32_t x = blockIdx.x * 32 + threadIdx.x;
    int32_t y = blockIdx.y * 32 + threadIdx.y;
    if (x < W && y < H) {
        tile[threadIdx.y][threadIdx.x] = src[static_cast<size_t>(y) * W + x];
    }
    __syncthreads();
    int32_t ox = blockIdx.y * 32 + threadIdx.x;
    int32_t oy = blockIdx.x * 32 + threadIdx.y;
    if (ox < H && oy < W) {
        dst[static_cast<size_t>(oy) * H + ox] = tile[threadIdx.x][threadIdx.y];
    }
}

__global__ void k_erode_cross_f64(
    const double *__restrict__ src,
    const uint8_t *__restrict__ valid_mask, /* nullptr if all unmasked */
    int32_t H,
    int32_t W,
    double *__restrict__ dst
) {
    int32_t x = blockIdx.x * blockDim.x + threadIdx.x;
    int32_t y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= W || y >= H) return;

    auto read_val = [&](int32_t r, int32_t c) -> double {
        size_t idx = static_cast<size_t>(r) * W + c;
        if (valid_mask != nullptr && valid_mask[idx] == 0) return 0.0;
        return src[idx];
    };

    double m = read_val(y, x);
    if (y > 0)     m = fmin(m, read_val(y - 1, x));
    if (y + 1 < H) m = fmin(m, read_val(y + 1, x));
    if (x > 0)     m = fmin(m, read_val(y, x - 1));
    if (x + 1 < W) m = fmin(m, read_val(y, x + 1));
    dst[static_cast<size_t>(y) * W + x] = m;
}

__global__ void k_geodesic_col_sweep_f64(
    double *__restrict__ rec,
    const double *__restrict__ mask_img,
    int32_t H,
    int32_t W,
    int32_t *__restrict__ d_changed /* nullptr if change tracking not needed */
) {
    int32_t x = blockIdx.x * blockDim.x + threadIdx.x;
    if (x >= W) return;

    int changed = 0;
    size_t idx = static_cast<size_t>(x);
    double prev = fmin(rec[idx], mask_img[idx]);
    if (prev != rec[idx]) {
        rec[idx] = prev;
        changed = 1;
    }

    /* Forward sweep y = 1 .. H - 1 */
    for (int32_t y = 1; y < H; ++y) {
        idx += static_cast<size_t>(W);
        double cur = rec[idx];
        double m = mask_img[idx];
        double cand = fmin(m, fmax(cur, prev));
        if (cand > cur) {
            rec[idx] = cand;
            changed = 1;
        }
        prev = cand;
    }

    /* Backward sweep y = H - 2 .. 0 */
    double next_v = prev;
    for (int32_t y = H - 2; y >= 0; --y) {
        idx -= static_cast<size_t>(W);
        double cur = rec[idx];
        double m = mask_img[idx];
        double cand = fmin(m, fmax(cur, next_v));
        if (cand > cur) {
            rec[idx] = cand;
            changed = 1;
        }
        next_v = cand;
    }

    if (changed && d_changed != nullptr) {
        *d_changed = 1;
    }
}

__global__ void k_sum_f64_masked(
    const double *__restrict__ arr,
    const uint8_t *__restrict__ valid_mask, /* nullptr if all unmasked */
    int64_t n,
    double *__restrict__ out_sum
) {
    __shared__ double s_sum[8];
    int64_t tid = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
    double acc = 0.0;
    if (valid_mask == nullptr) {
        for (int64_t i = tid; i < n; i += stride) {
            acc += arr[i];
        }
    } else {
        for (int64_t i = tid; i < n; i += stride) {
            if (valid_mask[i]) acc += arr[i];
        }
    }
    unsigned m = 0xFFFFFFFFu;
    for (int off = 16; off > 0; off >>= 1) {
        acc += __shfl_down_sync(m, acc, off);
    }
    int lane = threadIdx.x & 31;
    int warp = threadIdx.x >> 5;
    if (lane == 0) s_sum[warp] = acc;
    __syncthreads();
    if (warp == 0) {
        double v = (lane < (blockDim.x >> 5)) ? s_sum[lane] : 0.0;
        for (int off = 16; off > 0; off >>= 1) {
            v += __shfl_down_sync(m, v, off);
        }
        if (lane == 0) atomicAdd(out_sum, v);
    }
}

/* --------------------------------------------------------------------------
 * Kernel 9: Exact 2-Pass Felzenszwalb-Huttenlocher 2D EDT for multi-color labels
 *   Replaces centrosome.cpmorphology.distance_to_edge(labels) across all colors in 1 call.
 * -------------------------------------------------------------------------- */

__global__ void k_edt_pass1_colors_i32(
    const int32_t *__restrict__ colors,
    int32_t H,
    int32_t W,
    int32_t max_color,
    int32_t *__restrict__ d_g2 /* shape: (max_color, H, W) */
) {
    int32_t x = blockIdx.x * blockDim.x + threadIdx.x;
    int32_t c_idx = blockIdx.y; /* 0 .. max_color - 1 -> color = c_idx + 1 */
    if (x >= W || c_idx >= max_color) return;
    int32_t color = c_idx + 1;
    const int32_t INF_D = H + W + 1;
    size_t slice_off = static_cast<size_t>(c_idx) * static_cast<size_t>(H) * static_cast<size_t>(W);

    /* Forward scan y = 0 .. H - 1 */
    int32_t d = INF_D;
    for (int32_t y = 0; y < H; ++y) {
        size_t pos = static_cast<size_t>(y) * W + x;
        if (colors[pos] != color) {
            d = 0;
        } else if (d < INF_D) {
            d += 1;
        }
        d_g2[slice_off + pos] = d;
    }

    /* Backward scan y = H - 1 .. 0 -> store exact squared distance d*d */
    d = INF_D;
    for (int32_t y = H - 1; y >= 0; --y) {
        size_t pos = static_cast<size_t>(y) * W + x;
        int32_t fwd = d_g2[slice_off + pos];
        if (fwd == 0) {
            d = 0;
        } else if (d < INF_D) {
            d += 1;
        }
        int32_t best = (fwd < d) ? fwd : d;
        d_g2[slice_off + pos] = (best >= INF_D) ? (1 << 29) : (best * best);
    }
}

__global__ void k_edt_pass2_colors_f64(
    const int32_t *__restrict__ colors,
    const int32_t *__restrict__ d_g2, /* shape: (max_color, H, W) */
    int32_t H,
    int32_t W,
    int32_t max_color,
    int32_t *__restrict__ d_v,        /* scratch: (max_color * H) * W */
    double *__restrict__ d_z,         /* scratch: (max_color * H) * (W + 1) */
    double *__restrict__ out_dist     /* output: (H, W) zero-initialized */
) {
    int32_t y = blockIdx.x * blockDim.x + threadIdx.x;
    int32_t c_idx = blockIdx.y;
    if (y >= H || c_idx >= max_color) return;
    int32_t color = c_idx + 1;

    size_t row_id = static_cast<size_t>(c_idx) * static_cast<size_t>(H) + static_cast<size_t>(y);
    const int32_t *f = d_g2 + row_id * static_cast<size_t>(W);
    int32_t *v = d_v + row_id * static_cast<size_t>(W);
    double *z = d_z + row_id * static_cast<size_t>(W + 1);
    const int32_t *crow = colors + static_cast<size_t>(y) * static_cast<size_t>(W);
    double *orow = out_dist + static_cast<size_t>(y) * static_cast<size_t>(W);

    /* Quick skip: if no pixel in this row has this color, nothing to do */
    int has_any = 0;
    for (int32_t x = 0; x < W; ++x) {
        if (crow[x] == color) {
            has_any = 1;
            break;
        }
    }
    if (!has_any) return;

    const double INF_Z = 1.0e30;
    int32_t k = 0;
    v[0] = 0;
    z[0] = -INF_Z;
    z[1] = INF_Z;

    for (int32_t q = 1; q < W; ++q) {
        double fq = static_cast<double>(f[q]) + static_cast<double>(q) * static_cast<double>(q);
        int32_t vk = v[k];
        double fvk = static_cast<double>(f[vk]) + static_cast<double>(vk) * static_cast<double>(vk);
        double s = (fq - fvk) / (2.0 * static_cast<double>(q - vk));
        while (s <= z[k]) {
            --k;
            vk = v[k];
            fvk = static_cast<double>(f[vk]) + static_cast<double>(vk) * static_cast<double>(vk);
            s = (fq - fvk) / (2.0 * static_cast<double>(q - vk));
        }
        ++k;
        v[k] = q;
        z[k] = s;
        z[k + 1] = INF_Z;
    }

    k = 0;
    for (int32_t q = 0; q < W; ++q) {
        double qd = static_cast<double>(q);
        while (z[k + 1] < qd) {
            ++k;
        }
        if (crow[q] == color) {
            int32_t vk = v[k];
            int64_t dx = static_cast<int64_t>(q - vk);
            int64_t d2 = dx * dx + static_cast<int64_t>(f[vk]);
            orow[q] = sqrt(static_cast<double>(d2));
        }
    }
}

/* --------------------------------------------------------------------------
 * Kernel 10: Exact CorrectIlluminationCalculate (Background, Each, Gaussian Filter)
 *   Matches centrosome.cpmorphology.block + scipy.ndimage.minimum +
 *   centrosome.smooth.smooth_with_function_and_mask(gaussian_filter(mode="constant", cval=0)).
 * -------------------------------------------------------------------------- */

__global__ void k_block_min_f32_to_f64(
    const float *__restrict__ src,
    const uint8_t *__restrict__ valid_mask, /* nullptr if all unmasked */
    int32_t H,
    int32_t W,
    int32_t nb_y,
    int32_t nb_x,
    double *__restrict__ dst
) {
    int32_t bx = blockIdx.x;
    int32_t by = blockIdx.y;
    if (bx >= nb_x || by >= nb_y) return;

    double mult_y = static_cast<double>(nb_y) / static_cast<double>(H);
    double mult_x = static_cast<double>(nb_x) / static_cast<double>(W);

    /* Compute exact inclusive-exclusive pixel bounds for (by, bx) matching int(i * mult) == b */
    int32_t y0 = static_cast<int32_t>(ceil(static_cast<double>(by) / mult_y));
    while (y0 > 0 && static_cast<int32_t>(static_cast<double>(y0 - 1) * mult_y) == by) --y0;
    while (y0 < H && static_cast<int32_t>(static_cast<double>(y0) * mult_y) < by) ++y0;
    int32_t y1 = static_cast<int32_t>(ceil(static_cast<double>(by + 1) / mult_y));
    if (y1 > H) y1 = H;
    while (y1 > y0 && static_cast<int32_t>(static_cast<double>(y1 - 1) * mult_y) > by) --y1;
    while (y1 < H && static_cast<int32_t>(static_cast<double>(y1) * mult_y) == by) ++y1;

    int32_t x0 = static_cast<int32_t>(ceil(static_cast<double>(bx) / mult_x));
    while (x0 > 0 && static_cast<int32_t>(static_cast<double>(x0 - 1) * mult_x) == bx) --x0;
    while (x0 < W && static_cast<int32_t>(static_cast<double>(x0) * mult_x) < bx) ++x0;
    int32_t x1 = static_cast<int32_t>(ceil(static_cast<double>(bx + 1) / mult_x));
    if (x1 > W) x1 = W;
    while (x1 > x0 && static_cast<int32_t>(static_cast<double>(x1 - 1) * mult_x) > bx) --x1;
    while (x1 < W && static_cast<int32_t>(static_cast<double>(x1) * mult_x) == bx) ++x1;

    __shared__ double s_min[256];
    int32_t tid = threadIdx.x;
    int32_t bw = x1 - x0;
    int32_t bh = y1 - y0;
    int32_t total = bh * bw;

    double local_min = INFINITY;
    for (int32_t t = tid; t < total; t += blockDim.x) {
        int32_t r = y0 + (t / bw);
        int32_t c = x0 + (t % bw);
        size_t idx = static_cast<size_t>(r) * W + c;
        if (valid_mask == nullptr || valid_mask[idx] != 0) {
            double v = static_cast<double>(src[idx]);
            if (v < local_min) local_min = v;
        }
    }
    s_min[tid] = local_min;
    __syncthreads();
    for (int32_t stride = blockDim.x >> 1; stride > 0; stride >>= 1) {
        if (tid < stride) {
            double o = s_min[tid + stride];
            if (o < s_min[tid]) s_min[tid] = o;
        }
        __syncthreads();
    }
    double bmin = isfinite(s_min[0]) ? s_min[0] : 0.0;
    for (int32_t t = tid; t < total; t += blockDim.x) {
        int32_t r = y0 + (t / bw);
        int32_t c = x0 + (t % bw);
        size_t idx = static_cast<size_t>(r) * W + c;
        dst[idx] = (valid_mask == nullptr || valid_mask[idx] != 0) ? bmin : 0.0;
    }
}

/* scipy.ndimage.correlate1d (SciPy 1.9 NI_Correlate1D, symmetric-weights branch, mode="constant",
 * cval=0) along one axis, reproduced operation for operation so results are bit-identical:
 *     out = in[0] * w[0];  for j = -rad .. -1:  out += (in[j] + in[-j]) * w[j]
 * `axis_y` != 0 filters along rows (axis 0), else along columns (axis 1). Out-of-range taps read 0.
 * `round_f32` != 0 rounds each output to float32, as scipy does when filtering a float32 array (it
 * accumulates each line in double and casts on write). */
__global__ void k_scipy_corr1d_sym_const0_f64(
    const double *__restrict__ src,
    int32_t H,
    int32_t W,
    const double *__restrict__ kernel, /* length 2 * rad + 1, exactly symmetric */
    int32_t rad,
    int32_t axis_y,
    int32_t round_f32,
    double *__restrict__ dst
) {
    int32_t x = blockIdx.x * blockDim.x + threadIdx.x;
    int32_t y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= W || y >= H) return;
    const int32_t pos = axis_y ? y : x;
    const int32_t len = axis_y ? H : W;
    const size_t stride = axis_y ? static_cast<size_t>(W) : 1u;
    const double *line = src + (axis_y ? static_cast<size_t>(x) : static_cast<size_t>(y) * W);
    double acc = __dmul_rn(line[static_cast<size_t>(pos) * stride], kernel[rad]);
    for (int32_t jj = -rad; jj < 0; ++jj) {
        const int32_t lo = pos + jj;
        const int32_t hi = pos - jj;
        const double a = (lo >= 0) ? line[static_cast<size_t>(lo) * stride] : 0.0;
        const double b = (hi < len) ? line[static_cast<size_t>(hi) * stride] : 0.0;
        acc = __dadd_rn(acc, __dmul_rn(__dadd_rn(a, b), kernel[rad + jj]));
    }
    if (round_f32) acc = static_cast<double>(__double2float_rn(acc));
    dst[static_cast<size_t>(y) * W + x] = acc;
}

/* centrosome.smooth.smooth_with_function_and_mask epilogue: smoothed / (bleed_over + eps) */
__global__ void k_div_bleed_eps_f64(
    const double *__restrict__ smoothed,
    const double *__restrict__ bleed,
    size_t n,
    double *__restrict__ dst
) {
    size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) return;
    dst[i] = __ddiv_rn(smoothed[i], __dadd_rn(bleed[i], 2.220446049250313e-16));
}

/* mask.astype(float): 1.0 where valid (or everywhere when no mask), else 0.0 */
__global__ void k_mask_to_f64(const uint8_t *__restrict__ mask, size_t n, double *__restrict__ dst) {
    size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) return;
    dst[i] = (mask == nullptr || mask[i] != 0) ? 1.0 : 0.0;
}

/* --------------------------------------------------------------------------
 * Kernel 11: Full Batched Multi-Channel GPU MeasureGranularity Pipeline (FP32 exact lattice)
 *   Runs ALL C channels of a FOV in ONE RPC call:
 *     1. Bilinear downsample (H, W) -> (sub_h, sub_w)  [0-ULP vs scipy map_coordinates(order=1)]
 *     2. Bilinear downsample (sub_h, sub_w) -> (back_h, back_w)
 *     3. Morphological opening disk(radius): erosion + dilation
 *     4. Bilinear upsample (back_h, back_w) -> (sub_h, sub_w) fused with max(sub - back, 0)
 *     5. start_mean[C] + ng steps of 4-conn erosion, 32x32 tile+sweep geodesic recon (per-channel early exit),
 *        img_means[C, ng], and stacked CSR SpMV obj_means[C, ng, total_obj].
 * -------------------------------------------------------------------------- */

__global__ void k_bilinear_resample_batch_f32(
    const float *__restrict__ src, /* (C, src_h, src_w) */
    float *__restrict__ dst,       /* (C, dst_h, dst_w) */
    int32_t C,
    int32_t src_h,
    int32_t src_w,
    int32_t dst_h,
    int32_t dst_w,
    double scale_y, /* coord_y = y * scale_y */
    double scale_x  /* coord_x = x * scale_x */
) {
    int32_t c = blockIdx.z;
    int32_t x = blockIdx.x * blockDim.x + threadIdx.x;
    int32_t y = blockIdx.y * blockDim.y + threadIdx.y;
    if (c >= C || x >= dst_w || y >= dst_h) return;

    const float *sp = src + static_cast<size_t>(c) * static_cast<size_t>(src_h) * static_cast<size_t>(src_w);
    double cy = static_cast<double>(y) * scale_y;
    double cx = static_cast<double>(x) * scale_x;

    float out_v = 0.0f;
    if (cy >= 0.0 && cx >= 0.0 && cy <= static_cast<double>(src_h - 1) && cx <= static_cast<double>(src_w - 1)) {
        int32_t y0 = static_cast<int32_t>(floor(cy));
        int32_t x0 = static_cast<int32_t>(floor(cx));
        int32_t y1 = (y0 + 1 < src_h) ? (y0 + 1) : (src_h - 1);
        int32_t x1 = (x0 + 1 < src_w) ? (x0 + 1) : (src_w - 1);
        double fy = cy - static_cast<double>(y0);
        double fx = cx - static_cast<double>(x0);
        double om_fy = 1.0 - fy;
        double om_fx = 1.0 - fx;
        double p00 = static_cast<double>(sp[static_cast<size_t>(y0) * src_w + x0]);
        double p01 = static_cast<double>(sp[static_cast<size_t>(y0) * src_w + x1]);
        double p10 = static_cast<double>(sp[static_cast<size_t>(y1) * src_w + x0]);
        double p11 = static_cast<double>(sp[static_cast<size_t>(y1) * src_w + x1]);
        double row0 = __dadd_rn(__dmul_rn(om_fx, p00), __dmul_rn(fx, p01));
        double row1 = __dadd_rn(__dmul_rn(om_fx, p10), __dmul_rn(fx, p11));
        out_v = static_cast<float>(__dadd_rn(__dmul_rn(om_fy, row0), __dmul_rn(fy, row1)));
    }
    dst[static_cast<size_t>(c) * static_cast<size_t>(dst_h) * static_cast<size_t>(dst_w) + static_cast<size_t>(y) * dst_w + x] = out_v;
}

__global__ void k_bilinear_upsample_sub_clamp_batch_f32(
    const float *__restrict__ sub_img,  /* (C, sub_h, sub_w) */
    const float *__restrict__ back_img, /* (C, back_h, back_w) */
    float *__restrict__ dst,            /* (C, sub_h, sub_w) */
    int32_t C,
    int32_t back_h,
    int32_t back_w,
    int32_t sub_h,
    int32_t sub_w,
    double scale_y,
    double scale_x
) {
    int32_t c = blockIdx.z;
    int32_t x = blockIdx.x * blockDim.x + threadIdx.x;
    int32_t y = blockIdx.y * blockDim.y + threadIdx.y;
    if (c >= C || x >= sub_w || y >= sub_h) return;

    const float *bp = back_img + static_cast<size_t>(c) * static_cast<size_t>(back_h) * static_cast<size_t>(back_w);
    double cy = static_cast<double>(y) * scale_y;
    double cx = static_cast<double>(x) * scale_x;

    float b_val = 0.0f;
    if (cy >= 0.0 && cx >= 0.0 && cy <= static_cast<double>(back_h - 1) && cx <= static_cast<double>(back_w - 1)) {
        int32_t y0 = static_cast<int32_t>(floor(cy));
        int32_t x0 = static_cast<int32_t>(floor(cx));
        int32_t y1 = (y0 + 1 < back_h) ? (y0 + 1) : (back_h - 1);
        int32_t x1 = (x0 + 1 < back_w) ? (x0 + 1) : (back_w - 1);
        double fy = cy - static_cast<double>(y0);
        double fx = cx - static_cast<double>(x0);
        double om_fy = 1.0 - fy;
        double om_fx = 1.0 - fx;
        double p00 = static_cast<double>(bp[static_cast<size_t>(y0) * back_w + x0]);
        double p01 = static_cast<double>(bp[static_cast<size_t>(y0) * back_w + x1]);
        double p10 = static_cast<double>(bp[static_cast<size_t>(y1) * back_w + x0]);
        double p11 = static_cast<double>(bp[static_cast<size_t>(y1) * back_w + x1]);
        double row0 = __dadd_rn(__dmul_rn(om_fx, p00), __dmul_rn(fx, p01));
        double row1 = __dadd_rn(__dmul_rn(om_fx, p10), __dmul_rn(fx, p11));
        b_val = static_cast<float>(__dadd_rn(__dmul_rn(om_fy, row0), __dmul_rn(fy, row1)));
    }
    size_t idx = static_cast<size_t>(c) * static_cast<size_t>(sub_h) * static_cast<size_t>(sub_w) + static_cast<size_t>(y) * sub_w + x;
    float diff = sub_img[idx] - b_val;
    dst[idx] = (diff < 0.0f) ? 0.0f : diff;
}

__global__ void k_sub_clamp_batch_f32(
    const float *__restrict__ sub_img,
    const float *__restrict__ back_img,
    float *__restrict__ dst,
    int64_t n_total
) {
    int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n_total) return;
    float diff = sub_img[i] - back_img[i];
    dst[i] = (diff < 0.0f) ? 0.0f : diff;
}

__global__ void k_disk_rank_filter_batch_f32(
    const float *__restrict__ src, /* (C, H, W) */
    int32_t C,
    int32_t H,
    int32_t W,
    int32_t radius,
    const int32_t *__restrict__ dx_table,
    int32_t is_max,
    float *__restrict__ dst
) {
    int32_t c = blockIdx.z;
    int32_t x = blockIdx.x * blockDim.x + threadIdx.x;
    int32_t y = blockIdx.y * blockDim.y + threadIdx.y;
    if (c >= C) return;

    const float *sp = src + static_cast<size_t>(c) * static_cast<size_t>(H) * static_cast<size_t>(W);
    float *dp = dst + static_cast<size_t>(c) * static_cast<size_t>(H) * static_cast<size_t>(W);

    if (radius <= 24) {
        __shared__ float s_tile[64][64];
        int32_t x0 = blockIdx.x * 16 - radius;
        int32_t y0 = blockIdx.y * 16 - radius;
        int32_t tile_dim = 16 + 2 * radius;
        for (int32_t ty = threadIdx.y; ty < tile_dim; ty += 16) {
            int32_t gy = y0 + ty;
            if (gy < 0) gy = 0;
            else if (gy >= H) gy = H - 1;
            const float *row = sp + static_cast<size_t>(gy) * W;
            for (int32_t tx = threadIdx.x; tx < tile_dim; tx += 16) {
                int32_t gx = x0 + tx;
                if (gx < 0) gx = 0;
                else if (gx >= W) gx = W - 1;
                s_tile[ty][tx] = row[gx];
            }
        }
        __syncthreads();
        if (x >= W || y >= H) return;
        int32_t cy = threadIdx.y + radius;
        int32_t cx = threadIdx.x + radius;
        float best = s_tile[cy][cx];
        if (is_max) {
            for (int32_t dy = -radius; dy <= radius; ++dy) {
                int32_t dx_m = dx_table[dy + radius];
                const float *srow = s_tile[cy + dy];
                for (int32_t dx = -dx_m; dx <= dx_m; ++dx) {
                    float v = srow[cx + dx];
                    if (v > best) best = v;
                }
            }
        } else {
            for (int32_t dy = -radius; dy <= radius; ++dy) {
                int32_t dx_m = dx_table[dy + radius];
                const float *srow = s_tile[cy + dy];
                for (int32_t dx = -dx_m; dx <= dx_m; ++dx) {
                    float v = srow[cx + dx];
                    if (v < best) best = v;
                }
            }
        }
        dp[static_cast<size_t>(y) * W + x] = best;
    } else {
        if (x >= W || y >= H) return;
        float best = sp[static_cast<size_t>(y) * W + x];
        for (int32_t dy = -radius; dy <= radius; ++dy) {
            int32_t gy = y + dy;
            if (gy < 0) gy = 0; else if (gy >= H) gy = H - 1;
            int32_t dx_m = dx_table[dy + radius];
            const float *row = sp + static_cast<size_t>(gy) * W;
            for (int32_t dx = -dx_m; dx <= dx_m; ++dx) {
                int32_t gx = x + dx;
                if (gx < 0) gx = 0; else if (gx >= W) gx = W - 1;
                float v = row[gx];
                if (is_max ? (v > best) : (v < best)) best = v;
            }
        }
        dp[static_cast<size_t>(y) * W + x] = best;
    }
}

__global__ void k_transpose_batch_f32(
    const float *__restrict__ src,
    float *__restrict__ dst,
    int32_t C,
    int32_t H,
    int32_t W,
    const int32_t *__restrict__ done
) {
    int32_t c = blockIdx.z;
    if (c >= C || (done != nullptr && done[c])) return;
    __shared__ float tile[32][33];
    size_t off = static_cast<size_t>(c) * static_cast<size_t>(H) * static_cast<size_t>(W);
    int32_t x = blockIdx.x * 32 + threadIdx.x;
    int32_t y = blockIdx.y * 32 + threadIdx.y;
    if (x < W && y < H) tile[threadIdx.y][threadIdx.x] = src[off + static_cast<size_t>(y) * W + x];
    __syncthreads();
    int32_t ox = blockIdx.y * 32 + threadIdx.x;
    int32_t oy = blockIdx.x * 32 + threadIdx.y;
    if (ox < H && oy < W) dst[off + static_cast<size_t>(oy) * H + ox] = tile[threadIdx.x][threadIdx.y];
}

__global__ void k_erode_cross_batch_f32(
    const float *__restrict__ src,
    int32_t C,
    int32_t H,
    int32_t W,
    float *__restrict__ dst
) {
    int32_t c = blockIdx.z;
    int32_t x = blockIdx.x * blockDim.x + threadIdx.x;
    int32_t y = blockIdx.y * blockDim.y + threadIdx.y;
    if (c >= C || x >= W || y >= H) return;
    size_t off = static_cast<size_t>(c) * static_cast<size_t>(H) * static_cast<size_t>(W);
    const float *sp = src + off;
    float m = sp[static_cast<size_t>(y) * W + x];
    if (y > 0)     m = fminf(m, sp[static_cast<size_t>(y - 1) * W + x]);
    if (y + 1 < H) m = fminf(m, sp[static_cast<size_t>(y + 1) * W + x]);
    if (x > 0)     m = fminf(m, sp[static_cast<size_t>(y) * W + x - 1]);
    if (x + 1 < W) m = fminf(m, sp[static_cast<size_t>(y) * W + x + 1]);
    dst[off + static_cast<size_t>(y) * W + x] = m;
}

__global__ void k_tile32_relax_batch_f32(
    float *__restrict__ rec,
    const float *__restrict__ msk,
    int32_t C,
    int32_t H,
    int32_t W,
    const int32_t *__restrict__ done,
    int32_t max_sub
) {
    int32_t c = blockIdx.z;
    if (c >= C || (done != nullptr && done[c])) return;
    __shared__ float sr[34][34];
    int32_t tx = threadIdx.x;
    int32_t ty = threadIdx.y;
    int32_t x0 = blockIdx.x * 32;
    int32_t y0 = blockIdx.y * 32;
    int32_t gx = x0 + tx;
    int32_t gy0 = y0 + ty;
    int32_t gy1 = y0 + ty + 16;
    int32_t sx = tx + 1;
    size_t off = static_cast<size_t>(c) * static_cast<size_t>(H) * static_cast<size_t>(W);
    const float *m = msk + off;
    float *r = rec + off;

    float iv0 = (gx < W && gy0 < H) ? r[static_cast<size_t>(gy0) * W + gx] : -INFINITY;
    float mv0 = (gx < W && gy0 < H) ? m[static_cast<size_t>(gy0) * W + gx] : -INFINITY;
    float iv1 = (gx < W && gy1 < H) ? r[static_cast<size_t>(gy1) * W + gx] : -INFINITY;
    float mv1 = (gx < W && gy1 < H) ? m[static_cast<size_t>(gy1) * W + gx] : -INFINITY;
    sr[ty + 1][sx] = iv0;
    sr[ty + 17][sx] = iv1;

    if (ty == 0)  sr[0][sx]  = (y0 > 0 && gx < W) ? r[static_cast<size_t>(y0 - 1) * W + gx] : -INFINITY;
    if (ty == 15) sr[33][sx] = (y0 + 32 < H && gx < W) ? r[static_cast<size_t>(y0 + 32) * W + gx] : -INFINITY;
    if (tx == 0) {
        sr[ty + 1][0]  = (x0 > 0 && gy0 < H) ? r[static_cast<size_t>(gy0) * W + x0 - 1] : -INFINITY;
        sr[ty + 17][0] = (x0 > 0 && gy1 < H) ? r[static_cast<size_t>(gy1) * W + x0 - 1] : -INFINITY;
    }
    if (tx == 31) {
        sr[ty + 1][33]  = (x0 + 32 < W && gy0 < H) ? r[static_cast<size_t>(gy0) * W + x0 + 32] : -INFINITY;
        sr[ty + 17][33] = (x0 + 32 < W && gy1 < H) ? r[static_cast<size_t>(gy1) * W + x0 + 32] : -INFINITY;
    }
    __syncthreads();

    int any = 0;
    for (int it = 0; it < max_sub; ++it) {
        int lc = 0;
        if (gx < W && gy0 < H) {
            float cur = sr[ty + 1][sx];
            float nb = fmaxf(fmaxf(sr[ty][sx], sr[ty + 2][sx]), fmaxf(sr[ty + 1][sx - 1], sr[ty + 1][sx + 1]));
            float cand = fminf(mv0, fmaxf(cur, nb));
            if (cand > cur) { sr[ty + 1][sx] = cand; lc = 1; any = 1; }
        }
        if (gx < W && gy1 < H) {
            float cur = sr[ty + 17][sx];
            float nb = fmaxf(fmaxf(sr[ty + 16][sx], sr[ty + 18][sx]), fmaxf(sr[ty + 17][sx - 1], sr[ty + 17][sx + 1]));
            float cand = fminf(mv1, fmaxf(cur, nb));
            if (cand > cur) { sr[ty + 17][sx] = cand; lc = 1; any = 1; }
        }
        if (!__syncthreads_or(lc)) break;
    }
    if (any) {
        if (gx < W && gy0 < H && sr[ty + 1][sx] > iv0) r[static_cast<size_t>(gy0) * W + gx] = sr[ty + 1][sx];
        if (gx < W && gy1 < H && sr[ty + 17][sx] > iv1) r[static_cast<size_t>(gy1) * W + gx] = sr[ty + 17][sx];
    }
}

__global__ void k_col_sweep_batch_f32(
    float *__restrict__ rec,
    const float *__restrict__ msk,
    int32_t C,
    int32_t H,
    int32_t W,
    const int32_t *__restrict__ done,
    int32_t *__restrict__ chg
) {
    int32_t c = blockIdx.y;
    if (c >= C || (done != nullptr && done[c])) return;
    int32_t x = blockIdx.x * blockDim.x + threadIdx.x;
    if (x >= W) return;

    size_t off = static_cast<size_t>(c) * static_cast<size_t>(H) * static_cast<size_t>(W);
    float *r = rec + off;
    const float *m = msk + off;
    int lc = 0;
    size_t idx = static_cast<size_t>(x);
    float prev = fminf(r[idx], m[idx]);
    if (prev != r[idx]) { r[idx] = prev; lc = 1; }
    for (int32_t y = 1; y < H; ++y) {
        idx += static_cast<size_t>(W);
        float cur = r[idx];
        float cand = fminf(m[idx], fmaxf(cur, prev));
        if (cand > cur) { r[idx] = cand; lc = 1; }
        prev = cand;
    }
    float nv = prev;
    for (int32_t y = H - 2; y >= 0; --y) {
        idx -= static_cast<size_t>(W);
        float cur = r[idx];
        float cand = fminf(m[idx], fmaxf(cur, nv));
        if (cand > cur) { r[idx] = cand; lc = 1; }
        nv = cand;
    }
    if (lc && chg != nullptr) chg[c] = 1;
}

__global__ void k_sum_batch_f32_to_f64(
    const float *__restrict__ arr, /* (C, n_pix) */
    int32_t C,
    int64_t n_pix,
    double *__restrict__ out_sums  /* (C,) */
) {
    __shared__ double s_sum[8];
    int32_t c = blockIdx.y;
    if (c >= C) return;
    const float *p = arr + static_cast<size_t>(c) * static_cast<size_t>(n_pix);
    int64_t tid = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
    double acc = 0.0;
    for (int64_t i = tid; i < n_pix; i += stride) {
        acc += static_cast<double>(p[i]);
    }
    unsigned m = 0xFFFFFFFFu;
    for (int off = 16; off > 0; off >>= 1) acc += __shfl_down_sync(m, acc, off);
    int lane = threadIdx.x & 31;
    int warp = threadIdx.x >> 5;
    if (lane == 0) s_sum[warp] = acc;
    __syncthreads();
    if (warp == 0) {
        double v = (lane < (blockDim.x >> 5)) ? s_sum[lane] : 0.0;
        for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(m, v, off);
        if (lane == 0) atomicAdd(out_sums + c, v);
    }
}

__global__ void k_granularity_csr_matvec_batch_f32(
    int32_t C,
    int32_t n_obj,
    int64_t n_sub,
    const int32_t *__restrict__ indptr,
    const int32_t *__restrict__ indices,
    const double *__restrict__ data,
    const float *__restrict__ rec_batch, /* (C, n_sub) */
    const int32_t *__restrict__ areas,
    double *__restrict__ out_means       /* (C, n_obj) */
) {
    int32_t c = blockIdx.y;
    int32_t l = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C || l >= n_obj) return;
    double *om = out_means + static_cast<size_t>(c) * static_cast<size_t>(n_obj);
    if (areas[l] <= 0) {
        om[l] = NAN;
        return;
    }
    const float *rec = rec_batch + static_cast<size_t>(c) * static_cast<size_t>(n_sub);
    double s = 0.0;
    int32_t start = indptr[l];
    int32_t end = indptr[l + 1];
    for (int32_t k = start; k < end; ++k) {
        s = __dadd_rn(s, __dmul_rn(data[k], static_cast<double>(rec[indices[k]])));
    }
    om[l] = s;
}

/* Single-launch 1-block-per-channel zero-PCIe-sync fused 16-step MeasureGranularity kernel */
__launch_bounds__(512)
__global__ void k_granularity_all_steps_fused_f32(
    const float *__restrict__ d_mask_img, /* (C, sub_h, sub_w) */
    const float *__restrict__ d_mask_T,   /* (C, sub_w, sub_h) */
    float *__restrict__ d_ero,            /* (C, sub_h, sub_w), initialized to d_mask_img */
    float *__restrict__ d_ero_next,       /* (C, sub_h, sub_w) */
    float *__restrict__ d_rec,            /* (C, sub_h, sub_w) */
    float *__restrict__ d_rec_T,          /* (C, sub_w, sub_h) */
    int32_t C,
    int32_t sub_h,
    int32_t sub_w,
    int32_t ng,
    int32_t total_obj,
    const int32_t *__restrict__ d_indptr,
    const int32_t *__restrict__ d_indices,
    const double *__restrict__ d_csr_data,
    const int32_t *__restrict__ d_areas,
    double *__restrict__ d_start_sums,    /* (C,) */
    double *__restrict__ d_step_sums,     /* (ng, C) */
    double *__restrict__ d_obj_means      /* (ng, C, total_obj) */
) {
    int32_t c = blockIdx.x;
    if (c >= C) return;

    __shared__ float s_tile[32][33];
    __shared__ double s_sum[16];

    int32_t tid = threadIdx.x;
    int32_t tx = tid & 31;
    int32_t ty = tid >> 5; /* 0..15 for 512 threads */
    int32_t n1 = sub_h * sub_w;
    size_t ch_off = static_cast<size_t>(c) * static_cast<size_t>(n1);

    const float *msk   = d_mask_img + ch_off;
    const float *msk_T = d_mask_T   + ch_off;
    float *ero_a       = d_ero      + ch_off;
    float *ero_b       = d_ero_next + ch_off;
    float *rec         = d_rec      + ch_off;
    float *rec_T       = d_rec_T    + ch_off;

    auto block_reduce_sum = [&](const float *arr, double *out_dst) {
        double acc = 0.0;
        for (int32_t i = tid; i < n1; i += 512) {
            acc += static_cast<double>(arr[i]);
        }
        unsigned mask = 0xFFFFFFFFu;
        for (int off = 16; off > 0; off >>= 1) {
            acc += __shfl_down_sync(mask, acc, off);
        }
        if (tx == 0) s_sum[ty] = acc;
        __syncthreads();
        if (ty == 0) {
            double v = (tx < 16) ? s_sum[tx] : 0.0;
            for (int off = 16; off > 0; off >>= 1) {
                v += __shfl_down_sync(mask, v, off);
            }
            if (tx == 0) *out_dst = v;
        }
        __syncthreads();
    };

    auto block_transpose = [&](const float *src, float *dst, int32_t H_in, int32_t W_in) {
        for (int32_t by0 = 0; by0 < H_in; by0 += 32) {
            for (int32_t bx0 = 0; bx0 < W_in; bx0 += 32) {
                int32_t gx = bx0 + tx;
                int32_t gy0 = by0 + ty;
                int32_t gy1 = by0 + ty + 16;
                if (gx < W_in && gy0 < H_in) s_tile[ty][tx] = src[gy0 * W_in + gx];
                if (gx < W_in && gy1 < H_in) s_tile[ty + 16][tx] = src[gy1 * W_in + gx];
                __syncthreads();
                int32_t ox = by0 + tx;
                int32_t oy0 = bx0 + ty;
                int32_t oy1 = bx0 + ty + 16;
                if (ox < H_in && oy0 < W_in) dst[oy0 * H_in + ox] = s_tile[tx][ty];
                if (ox < H_in && oy1 < W_in) dst[oy1 * H_in + ox] = s_tile[tx][ty + 16];
                __syncthreads();
            }
        }
    };

    /* Initial image sum on d_mask_img */
    block_reduce_sum(msk, d_start_sums + c);

    const int32_t max_iters = n1 + 64;
    for (int32_t step = 0; step < ng; ++step) {
        /* 1. 4-connected cross erosion + initialize rec */
        for (int32_t idx = tid; idx < n1; idx += 512) {
            int32_t y = idx / sub_w;
            int32_t x = idx - y * sub_w;
            float m = ero_a[idx];
            if (y > 0)         m = fminf(m, ero_a[idx - sub_w]);
            if (y + 1 < sub_h) m = fminf(m, ero_a[idx + sub_w]);
            if (x > 0)         m = fminf(m, ero_a[idx - 1]);
            if (x + 1 < sub_w) m = fminf(m, ero_a[idx + 1]);
            ero_b[idx] = m;
            rec[idx] = m;
        }
        float *swp = ero_a; ero_a = ero_b; ero_b = swp;
        __syncthreads();

        /* 2. Coalesced alternating column & transposed-row sweeps to exact lattice fixed point */
        for (int32_t iter = 0; iter < max_iters; ++iter) {
            for (int32_t x = tid; x < sub_w; x += 512) {
                int32_t idx = x;
                float prev = fminf(rec[idx], msk[idx]);
                if (prev != rec[idx]) rec[idx] = prev;
                for (int32_t y = 1; y < sub_h; ++y) {
                    idx += sub_w;
                    float cur = rec[idx];
                    float cand = fminf(msk[idx], fmaxf(cur, prev));
                    if (cand > cur) rec[idx] = cand;
                    prev = cand;
                }
                float nv = prev;
                for (int32_t y = sub_h - 2; y >= 0; --y) {
                    idx -= sub_w;
                    float cur = rec[idx];
                    float cand = fminf(msk[idx], fmaxf(cur, nv));
                    if (cand > cur) rec[idx] = cand;
                    nv = cand;
                }
            }
            __syncthreads();

            block_transpose(rec, rec_T, sub_h, sub_w);

            int row_chg = 0;
            for (int32_t y = tid; y < sub_h; y += 512) {
                int32_t idx = y;
                float prev = fminf(rec_T[idx], msk_T[idx]);
                if (prev != rec_T[idx]) { rec_T[idx] = prev; row_chg = 1; }
                for (int32_t x = 1; x < sub_w; ++x) {
                    idx += sub_h;
                    float cur = rec_T[idx];
                    float cand = fminf(msk_T[idx], fmaxf(cur, prev));
                    if (cand > cur) { rec_T[idx] = cand; row_chg = 1; }
                    prev = cand;
                }
                float nv = prev;
                for (int32_t x = sub_w - 2; x >= 0; --x) {
                    idx -= sub_h;
                    float cur = rec_T[idx];
                    float cand = fminf(msk_T[idx], fmaxf(cur, nv));
                    if (cand > cur) { rec_T[idx] = cand; row_chg = 1; }
                    nv = cand;
                }
            }
            if (!__syncthreads_or(row_chg)) {
                /* Zero horizontal updates after full vertical fixed-point sweep => exact 2D fixed point in rec! */
                break;
            }
            block_transpose(rec_T, rec, sub_w, sub_h);
        }

        /* 3. Image sum + stacked CSR SpMV */
        block_reduce_sum(rec, d_step_sums + static_cast<size_t>(step) * static_cast<size_t>(C) + c);

        if (total_obj > 0) {
            double *om = d_obj_means + (static_cast<size_t>(step) * static_cast<size_t>(C) + static_cast<size_t>(c)) * static_cast<size_t>(total_obj);
            for (int32_t l = tid; l < total_obj; l += 512) {
                if (d_areas[l] <= 0) {
                    om[l] = NAN;
                } else {
                    double s = 0.0;
                    int32_t st_k = d_indptr[l];
                    int32_t en_k = d_indptr[l + 1];
                    for (int32_t k = st_k; k < en_k; ++k) {
                        s = __dadd_rn(s, __dmul_rn(d_csr_data[k], static_cast<double>(rec[d_indices[k]])));
                    }
                    om[l] = s;
                }
            }
            __syncthreads();
        }
    }
}

/* --------------------------------------------------------------------------
 * C ABI exports for host Python RPC server (device isolated via CUDA_VISIBLE_DEVICES)
 * -------------------------------------------------------------------------- */

extern "C" {

int gpu_init(int device_id, int n_slots) {
    std::lock_guard<std::mutex> lock(g_init_mutex);
    if (device_id != 0) {
        return -100;
    }
    if (n_slots < 1) n_slots = 1;
    if (n_slots > MAX_GPU_SLOTS) n_slots = MAX_GPU_SLOTS;

    cudaError_t err = cudaSetDevice(0);
    if (err != cudaSuccess) return static_cast<int>(err);

    for (int s = 0; s < n_slots; ++s) {
        if (!g_slots[s].initialized) {
            err = cudaStreamCreateWithFlags(&g_slots[s].stream, cudaStreamNonBlocking);
            if (err != cudaSuccess) return static_cast<int>(err);
            err = cudaHostAlloc(reinterpret_cast<void **>(&g_slots[s].h_pinned_f64), 64 * sizeof(double), cudaHostAllocDefault);
            if (err != cudaSuccess) return static_cast<int>(err);
            err = cudaHostAlloc(reinterpret_cast<void **>(&g_slots[s].h_pinned_i32), 16 * 65536 * sizeof(int32_t), cudaHostAllocDefault);
            if (err != cudaSuccess) return static_cast<int>(err);
            g_slots[s].initialized = true;
        }
    }
    return 0;
}

int gpu_get_mem_info(size_t *out_free_bytes, size_t *out_total_bytes) {
    cudaError_t err = cudaSetDevice(0);
    if (err != cudaSuccess) return static_cast<int>(err);
    size_t free_b = 0, total_b = 0;
    err = cudaMemGetInfo(&free_b, &total_b);
    if (err != cudaSuccess) return static_cast<int>(err);
    *out_free_bytes = free_b;
    *out_total_bytes = total_b;
    return 0;
}

int gpu_get_device_info(char *out_name, int name_len, int *out_major, int *out_minor, size_t *out_total_bytes) {
    cudaDeviceProp prop;
    cudaError_t err = cudaGetDeviceProperties(&prop, 0);
    if (err != cudaSuccess) return static_cast<int>(err);
    snprintf(out_name, static_cast<size_t>(name_len), "%s", prop.name);
    *out_major = prop.major;
    *out_minor = prop.minor;
    *out_total_bytes = prop.totalGlobalMem;
    return 0;
}

void gpu_shutdown() {
    std::lock_guard<std::mutex> lock(g_init_mutex);
    for (int s = 0; s < MAX_GPU_SLOTS; ++s) {
        if (!g_slots[s].initialized) continue;
        cudaStreamSynchronize(g_slots[s].stream);
        cudaFree(g_slots[s].d_f32_a); g_slots[s].d_f32_a = nullptr; g_slots[s].cap_f32_a = 0;
        cudaFree(g_slots[s].d_f32_b); g_slots[s].d_f32_b = nullptr; g_slots[s].cap_f32_b = 0;
        cudaFree(g_slots[s].d_u32_a); g_slots[s].d_u32_a = nullptr; g_slots[s].cap_u32_a = 0;
        cudaFree(g_slots[s].d_u32_b); g_slots[s].d_u32_b = nullptr; g_slots[s].cap_u32_b = 0;
        cudaFree(g_slots[s].d_i32_a); g_slots[s].d_i32_a = nullptr; g_slots[s].cap_i32_a = 0;
        cudaFree(g_slots[s].d_i32_b); g_slots[s].d_i32_b = nullptr; g_slots[s].cap_i32_b = 0;
        cudaFree(g_slots[s].d_i32_c); g_slots[s].d_i32_c = nullptr; g_slots[s].cap_i32_c = 0;
        cudaFree(g_slots[s].d_i32_d); g_slots[s].d_i32_d = nullptr; g_slots[s].cap_i32_d = 0;
        cudaFree(g_slots[s].d_i32_e); g_slots[s].d_i32_e = nullptr; g_slots[s].cap_i32_e = 0;
        cudaFree(g_slots[s].d_u8_a);  g_slots[s].d_u8_a = nullptr;  g_slots[s].cap_u8_a = 0;
        cudaFree(g_slots[s].d_f64_a); g_slots[s].d_f64_a = nullptr; g_slots[s].cap_f64_a = 0;
        cudaFree(g_slots[s].d_f64_b); g_slots[s].d_f64_b = nullptr; g_slots[s].cap_f64_b = 0;
        cudaFree(g_slots[s].d_f64_c); g_slots[s].d_f64_c = nullptr; g_slots[s].cap_f64_c = 0;
        cudaFree(g_slots[s].d_f64_d); g_slots[s].d_f64_d = nullptr; g_slots[s].cap_f64_d = 0;
        cudaFree(g_slots[s].d_f64_e); g_slots[s].d_f64_e = nullptr; g_slots[s].cap_f64_e = 0;
        cudaFree(g_slots[s].d_f64_f); g_slots[s].d_f64_f = nullptr; g_slots[s].cap_f64_f = 0;
        cudaFree(g_slots[s].d_f64_g); g_slots[s].d_f64_g = nullptr; g_slots[s].cap_f64_g = 0;
        cudaFree(g_slots[s].d_f64_h); g_slots[s].d_f64_h = nullptr; g_slots[s].cap_f64_h = 0;
        cudaFree(g_slots[s].d_bleed_cache); g_slots[s].d_bleed_cache = nullptr; g_slots[s].cap_bleed_cache = 0;
        g_slots[s].bleed_H = -1; g_slots[s].bleed_W = -1; g_slots[s].bleed_kernel.clear();
        cudaFree(g_slots[s].d_cub_tmp); g_slots[s].d_cub_tmp = nullptr; g_slots[s].cap_cub_tmp = 0;
        if (g_slots[s].h_pinned_f64) { cudaFreeHost(g_slots[s].h_pinned_f64); g_slots[s].h_pinned_f64 = nullptr; }
        if (g_slots[s].h_pinned_i32) { cudaFreeHost(g_slots[s].h_pinned_i32); g_slots[s].h_pinned_i32 = nullptr; }
        cudaStreamDestroy(g_slots[s].stream); g_slots[s].stream = nullptr;
        g_slots[s].initialized = false;
    }
}

/* Upload (fi, si) once into GPU 0 L2-resident buffers for Costes bisection */
int gpu_costes_upload_f32(int slot_id, const float *h_fi, const float *h_si, int64_t n) {
    if (slot_id < 0 || slot_id >= MAX_GPU_SLOTS || !g_slots[slot_id].initialized) return -1;
    cudaSetDevice(0);
    GpuSlot &sl = g_slots[slot_id];
    int rc = ensure_dev_buf(&sl.d_f32_a, &sl.cap_f32_a, static_cast<size_t>(n));
    if (rc) return rc;
    rc = ensure_dev_buf(&sl.d_f32_b, &sl.cap_f32_b, static_cast<size_t>(n));
    if (rc) return rc;
    rc = ensure_dev_buf(&sl.d_f64_a, &sl.cap_f64_a, 8);
    if (rc) return rc;
    cudaError_t err = cudaMemcpyAsync(sl.d_f32_a, h_fi, static_cast<size_t>(n) * sizeof(float), cudaMemcpyHostToDevice, sl.stream);
    if (err != cudaSuccess) return static_cast<int>(err);
    err = cudaMemcpyAsync(sl.d_f32_b, h_si, static_cast<size_t>(n) * sizeof(float), cudaMemcpyHostToDevice, sl.stream);
    if (err != cudaSuccess) return static_cast<int>(err);
    return 0;
}

/* Single L2-resident Costes masked Pearson evaluation on already-uploaded (fi, si) */
int gpu_costes_eval_step_f32(
    int slot_id,
    int64_t n,
    double thr_fi,
    double thr_si,
    double mx0,
    double my0,
    int64_t *out_cnt,
    double *out_r
) {
    if (slot_id < 0 || slot_id >= MAX_GPU_SLOTS || !g_slots[slot_id].initialized) return -1;
    cudaSetDevice(0);
    GpuSlot &sl = g_slots[slot_id];
    cudaError_t err = cudaMemsetAsync(sl.d_f64_a, 0, 6 * sizeof(double), sl.stream);
    if (err != cudaSuccess) return static_cast<int>(err);

    int threads = 256;
    int blocks = static_cast<int>((n + threads * 8 - 1) / (threads * 8));
    if (blocks < 1) blocks = 1;
    if (blocks > 1024) blocks = 1024;

    k_costes_masked_pearson_f32<<<blocks, threads, 0, sl.stream>>>(
        sl.d_f32_a, sl.d_f32_b, n,
        static_cast<float>(thr_fi), static_cast<float>(thr_si),
        mx0, my0, sl.d_f64_a
    );
    err = cudaMemcpyAsync(sl.h_pinned_f64, sl.d_f64_a, 6 * sizeof(double), cudaMemcpyDeviceToHost, sl.stream);
    if (err != cudaSuccess) return static_cast<int>(err);
    err = cudaStreamSynchronize(sl.stream);
    if (err != cudaSuccess) return static_cast<int>(err);

    double sx = sl.h_pinned_f64[0];
    double sy = sl.h_pinned_f64[1];
    double sxx = sl.h_pinned_f64[2];
    double syy = sl.h_pinned_f64[3];
    double sxy = sl.h_pinned_f64[4];
    int64_t cnt = static_cast<int64_t>(llround(sl.h_pinned_f64[5]));
    *out_cnt = cnt;
    if (cnt <= 2) {
        *out_r = NAN;
        return 0;
    }
    double inv_n = 1.0 / static_cast<double>(cnt);
    double vx = sxx - sx * sx * inv_n;
    double vy = syy - sy * sy * inv_n;
    double cov = sxy - sx * sy * inv_n;
    if (vx <= 0.0 || vy <= 0.0) {
        *out_r = NAN;
        return 0;
    }
    *out_r = cov / sqrt(vx * vy);
    return 0;
}

/* Full Trap #1 Costes bisection in L2 cache (returns 0 on exact completion, 1 if |r|<1e-4 needs scipy fallback) */
int gpu_costes_bisect_run_f32(
    int slot_id,
    int64_t n,
    double scale_max,
    double a,
    double b,
    double mx0,
    double my0,
    double *io_state /* [left, right, mid, lastmid, valid] */
) {
    double left = io_state[0];
    double right = io_state[1];
    double mid = io_state[2];
    double lastmid = io_state[3];
    double valid = io_state[4];

    const double ratio = 6.0 / 5.0;
    while (lastmid != mid) {
        double thr_fi = mid / scale_max;
        double thr_si = (a * thr_fi) + b;
        int64_t cnt = 0;
        double r_val = NAN;
        int rc = gpu_costes_eval_step_f32(slot_id, n, thr_fi, thr_si, mx0, my0, &cnt, &r_val);
        if (rc != 0) return rc;

        if (cnt <= 2) {
            left = mid - 1.0;
        } else {
            if (!std::isfinite(r_val) || fabs(r_val) < 1e-6) {
                /* Trap #1 guardrail: hand exact state back to Python for scipy.stats.pearsonr */
                io_state[0] = left;
                io_state[1] = right;
                io_state[2] = mid;
                io_state[3] = lastmid;
                io_state[4] = valid;
                return 1;
            }
            if (r_val < 0.0) {
                left = mid - 1.0;
            } else {
                right = mid + 1.0;
                valid = mid;
            }
        }
        lastmid = mid;
        if ((right - left) > 6.0) {
            mid = floor((right - left) / ratio) + left;
        } else {
            mid = floor((right - left) / 2.0) + left;
        }
    }

    io_state[0] = left;
    io_state[1] = right;
    io_state[2] = mid;
    io_state[3] = lastmid;
    io_state[4] = valid;
    return 0;
}

/* Trap #3: RWC dense ranks via cub::DeviceRadixSort::SortPairs */
int gpu_rwc_dense_ranks_f32(
    int slot_id,
    const float *h_vals,
    int64_t n,
    int32_t *h_out_ranks,
    int32_t *out_max_rank
) {
    if (n <= 0) {
        *out_max_rank = 0;
        return 0;
    }
    if (slot_id < 0 || slot_id >= MAX_GPU_SLOTS || !g_slots[slot_id].initialized) return -1;
    cudaSetDevice(0);
    GpuSlot &sl = g_slots[slot_id];

    int rc = ensure_dev_buf(&sl.d_f32_a, &sl.cap_f32_a, static_cast<size_t>(n)); if (rc) return rc;
    rc = ensure_dev_buf(&sl.d_u32_a, &sl.cap_u32_a, static_cast<size_t>(n)); if (rc) return rc;
    rc = ensure_dev_buf(&sl.d_u32_b, &sl.cap_u32_b, static_cast<size_t>(n)); if (rc) return rc;
    rc = ensure_dev_buf(&sl.d_i32_a, &sl.cap_i32_a, static_cast<size_t>(n)); if (rc) return rc;
    rc = ensure_dev_buf(&sl.d_i32_b, &sl.cap_i32_b, static_cast<size_t>(n)); if (rc) return rc;
    rc = ensure_dev_buf(&sl.d_i32_c, &sl.cap_i32_c, static_cast<size_t>(n)); if (rc) return rc;
    rc = ensure_dev_buf(&sl.d_i32_d, &sl.cap_i32_d, 4); if (rc) return rc;

    cudaError_t err = cudaMemcpyAsync(sl.d_f32_a, h_vals, static_cast<size_t>(n) * sizeof(float), cudaMemcpyHostToDevice, sl.stream);
    if (err != cudaSuccess) return static_cast<int>(err);
    err = cudaMemsetAsync(sl.d_i32_d, 0, sizeof(int32_t), sl.stream);
    if (err != cudaSuccess) return static_cast<int>(err);

    int threads = 256;
    int blocks = static_cast<int>((n + threads - 1) / threads);
    if (blocks > 2048) blocks = 2048;

    k_rwc_prep_keys_f32<<<blocks, threads, 0, sl.stream>>>(
        sl.d_f32_a, n, sl.d_u32_a, sl.d_i32_a, sl.d_i32_d
    );
    int32_t has_nan = 0;
    err = cudaMemcpyAsync(&has_nan, sl.d_i32_d, sizeof(int32_t), cudaMemcpyDeviceToHost, sl.stream);
    if (err != cudaSuccess) return static_cast<int>(err);
    err = cudaStreamSynchronize(sl.stream);
    if (err != cudaSuccess) return static_cast<int>(err);
    if (has_nan) return -2; /* NaN present: caller uses exact np.lexsort fallback */

    size_t sort_bytes = 0, scan_bytes = 0;
    cub::DeviceRadixSort::SortPairs(
        nullptr, sort_bytes, sl.d_u32_a, sl.d_u32_b, sl.d_i32_a, sl.d_i32_b,
        static_cast<int>(n), 0, 32, sl.stream
    );
    cub::DeviceScan::InclusiveSum(
        nullptr, scan_bytes, sl.d_i32_a, sl.d_i32_c, static_cast<int>(n), sl.stream
    );
    size_t need_bytes = (sort_bytes > scan_bytes) ? sort_bytes : scan_bytes;
    rc = ensure_void_buf(&sl.d_cub_tmp, &sl.cap_cub_tmp, need_bytes);
    if (rc) return rc;

    err = cub::DeviceRadixSort::SortPairs(
        sl.d_cub_tmp, sort_bytes, sl.d_u32_a, sl.d_u32_b, sl.d_i32_a, sl.d_i32_b,
        static_cast<int>(n), 0, 32, sl.stream
    );
    if (err != cudaSuccess) return static_cast<int>(err);

    /* Mark distinct sorted keys in sl.d_i32_a, InclusiveSum into sl.d_i32_c */
    k_rwc_mark_diffs<<<blocks, threads, 0, sl.stream>>>(sl.d_u32_b, n, sl.d_i32_a);
    err = cub::DeviceScan::InclusiveSum(
        sl.d_cub_tmp, scan_bytes, sl.d_i32_a, sl.d_i32_c, static_cast<int>(n), sl.stream
    );
    if (err != cudaSuccess) return static_cast<int>(err);

    /* Scatter dense ranks back into original raster positions (reuse sl.d_i32_a as output) */
    k_rwc_scatter_ranks<<<blocks, threads, 0, sl.stream>>>(sl.d_i32_b, sl.d_i32_c, n, sl.d_i32_a);

    err = cudaMemcpyAsync(h_out_ranks, sl.d_i32_a, static_cast<size_t>(n) * sizeof(int32_t), cudaMemcpyDeviceToHost, sl.stream);
    if (err != cudaSuccess) return static_cast<int>(err);
    err = cudaMemcpyAsync(out_max_rank, sl.d_i32_c + (n - 1), sizeof(int32_t), cudaMemcpyDeviceToHost, sl.stream);
    if (err != cudaSuccess) return static_cast<int>(err);
    err = cudaStreamSynchronize(sl.stream);
    return (err == cudaSuccess) ? 0 : static_cast<int>(err);
}

/* Trap #2: Zero-transcendental LUT Zernike on GPU 0 */
int gpu_zernike_score_2d(
    int slot_id,
    const int32_t *h_labels,
    int32_t H,
    int32_t W,
    const int32_t *h_rev_idx,
    int32_t max_label,
    const double *h_centers_yx,
    const double *h_radii,
    int32_t n_obj,
    const int32_t *h_zn,
    const int32_t *h_zm,
    const double *h_lut,
    int32_t lut_stride,
    int32_t n_z,
    double *h_out_scores
) {
    if (n_obj <= 0 || n_z <= 0) return 0;
    if (slot_id < 0 || slot_id >= MAX_GPU_SLOTS || !g_slots[slot_id].initialized) return -1;
    int32_t m_max = 0;
    for (int32_t i = 0; i < n_z; ++i) {
        if (h_zm[i] > m_max) m_max = h_zm[i];
    }
    if (m_max >= 32) return -2;

    cudaSetDevice(0);
    GpuSlot &sl = g_slots[slot_id];
    size_t n_pix = static_cast<size_t>(H) * static_cast<size_t>(W);
    size_t sz_out = static_cast<size_t>(n_obj) * static_cast<size_t>(n_z);
    size_t sz_lut = static_cast<size_t>(n_z) * static_cast<size_t>(lut_stride);
    size_t sz_meta_i = static_cast<size_t>(max_label + 1) + static_cast<size_t>(2 * n_z);
    size_t sz_meta_d = static_cast<size_t>(3 * n_obj) + sz_lut;

    int rc = ensure_dev_buf(&sl.d_i32_b, &sl.cap_i32_b, sz_meta_i); if (rc) return rc;
    rc = ensure_dev_buf(&sl.d_f64_a, &sl.cap_f64_a, sz_meta_d); if (rc) return rc;
    rc = ensure_dev_buf(&sl.d_f64_b, &sl.cap_f64_b, 2 * sz_out); if (rc) return rc;
    rc = ensure_dev_buf(&sl.d_f64_c, &sl.cap_f64_c, sz_out); if (rc) return rc;

    int32_t *d_rev = sl.d_i32_b;
    int32_t *d_zn = d_rev + (max_label + 1);
    int32_t *d_zm = d_zn + n_z;
    double *d_centers = sl.d_f64_a;
    double *d_radii = d_centers + (2 * n_obj);
    double *d_lut = d_radii + n_obj;
    double *d_acc_re = sl.d_f64_b;
    double *d_acc_im = d_acc_re + sz_out;

    cudaError_t err;
    err = cudaMemcpyAsync(d_rev, h_rev_idx, static_cast<size_t>(max_label + 1) * sizeof(int32_t), cudaMemcpyHostToDevice, sl.stream); if (err) return err;
    err = cudaMemcpyAsync(d_zn, h_zn, static_cast<size_t>(n_z) * sizeof(int32_t), cudaMemcpyHostToDevice, sl.stream); if (err) return err;
    err = cudaMemcpyAsync(d_zm, h_zm, static_cast<size_t>(n_z) * sizeof(int32_t), cudaMemcpyHostToDevice, sl.stream); if (err) return err;
    err = cudaMemcpyAsync(d_centers, h_centers_yx, static_cast<size_t>(2 * n_obj) * sizeof(double), cudaMemcpyHostToDevice, sl.stream); if (err) return err;
    err = cudaMemcpyAsync(d_radii, h_radii, static_cast<size_t>(n_obj) * sizeof(double), cudaMemcpyHostToDevice, sl.stream); if (err) return err;
    err = cudaMemcpyAsync(d_lut, h_lut, sz_lut * sizeof(double), cudaMemcpyHostToDevice, sl.stream); if (err) return err;
    /* GPU CSR: each object's pixels in global row-major order (the C99 accumulation order) */
    int rc2 = ensure_dev_buf(&sl.d_i32_a, &sl.cap_i32_a, n_pix); if (rc2) return rc2;
    rc2 = ensure_dev_buf(&sl.d_u32_a, &sl.cap_u32_a, 2 * n_pix); if (rc2) return rc2;
    rc2 = ensure_dev_buf(&sl.d_i32_c, &sl.cap_i32_c, 2 * n_pix + 2 * (static_cast<size_t>(n_obj) + 1)); if (rc2) return rc2;
    uint32_t *d_keys_in = sl.d_u32_a;
    uint32_t *d_keys_out = sl.d_u32_a + n_pix;
    int32_t *d_vals_in = sl.d_i32_c;
    int32_t *d_entries = sl.d_i32_c + n_pix;
    int32_t *d_counts = sl.d_i32_c + 2 * n_pix;
    int32_t *d_obj_start = d_counts + (n_obj + 1);
    err = cudaMemcpyAsync(sl.d_i32_a, h_labels, n_pix * sizeof(int32_t), cudaMemcpyHostToDevice, sl.stream); if (err) return err;
    err = cudaMemsetAsync(d_counts, 0, (static_cast<size_t>(n_obj) + 1) * sizeof(int32_t), sl.stream); if (err) return err;
    const int32_t n_pix_i = static_cast<int32_t>(n_pix);
    k_zernike_csr_keys<<<(n_pix_i + 255) / 256, 256, 0, sl.stream>>>(
        sl.d_i32_a, n_pix_i, d_rev, max_label, n_obj, d_keys_in, d_vals_in, d_counts
    );
    int end_bit = 1;
    while ((1u << end_bit) <= static_cast<uint32_t>(n_obj)) ++end_bit;
    size_t sort_bytes = 0, scan_bytes = 0;
    cub::DeviceRadixSort::SortPairs(nullptr, sort_bytes, d_keys_in, d_keys_out, d_vals_in, d_entries, n_pix_i, 0, end_bit, sl.stream);
    cub::DeviceScan::ExclusiveSum(nullptr, scan_bytes, d_counts, d_obj_start, n_obj + 1, sl.stream);
    rc2 = ensure_void_buf(&sl.d_cub_tmp, &sl.cap_cub_tmp, (sort_bytes > scan_bytes) ? sort_bytes : scan_bytes); if (rc2) return rc2;
    err = cub::DeviceRadixSort::SortPairs(sl.d_cub_tmp, sort_bytes, d_keys_in, d_keys_out, d_vals_in, d_entries, n_pix_i, 0, end_bit, sl.stream); if (err) return err;
    err = cub::DeviceScan::ExclusiveSum(sl.d_cub_tmp, scan_bytes, d_counts, d_obj_start, n_obj + 1, sl.stream); if (err) return err;
    /* The foreground entry count (obj_start[n_obj]) stays on the device: chunks are planned over the
     * n_pix upper bound and kernels ignore entries past it, so the call has a single host sync. */
    const int32_t n_entries = n_pix_i;
    const int32_t *d_n_entries = d_obj_start + n_obj;

    /* Bound per-slot scratch to ~128 MiB of terms (re + im); typical images need one or two chunks */
    int32_t CHUNK = static_cast<int32_t>((static_cast<size_t>(128) << 20) / (16u * static_cast<size_t>(n_z)));
    if (CHUNK < 65536) CHUNK = 65536;
    const int32_t chunk_cap = (n_entries < CHUNK) ? (n_entries > 0 ? n_entries : 1) : CHUNK;
    rc2 = ensure_dev_buf(&sl.d_f64_d, &sl.cap_f64_d, 2 * static_cast<size_t>(n_z) * static_cast<size_t>(chunk_cap)); if (rc2) return rc2;
    double *d_terms_re = sl.d_f64_d;
    double *d_terms_im = d_terms_re + static_cast<size_t>(n_z) * static_cast<size_t>(chunk_cap);
    err = cudaMemsetAsync(sl.d_f64_b, 0, 2 * sz_out * sizeof(double), sl.stream); if (err) return err;
    const uint32_t *d_entry_obj = d_keys_out;

    for (int32_t e0 = 0; e0 < n_entries; e0 += chunk_cap) {
        int32_t e1 = (n_entries - e0 > chunk_cap) ? e0 + chunk_cap : n_entries;
        int32_t n_e = e1 - e0;
        k_zernike_terms<<<(n_e + 127) / 128, 128, 0, sl.stream>>>(
            d_entries, d_entry_obj, d_n_entries, e0, n_e, W, d_centers, d_radii,
            d_zn, d_zm, d_lut, lut_stride, n_z, m_max, chunk_cap, d_terms_re, d_terms_im
        );
        /* Threads whose object has no entries in [e0, e1) exit immediately */
        int64_t n_thr = static_cast<int64_t>(n_obj) * n_z;
        k_zernike_ordered_sum<<<static_cast<int>((n_thr + 127) / 128), 128, 0, sl.stream>>>(
            d_obj_start, 0, n_obj, e0, e1, n_z, chunk_cap, d_terms_re, d_terms_im, d_acc_re, d_acc_im
        );
    }
    int fin_blk = 256;
    int fin_grd = static_cast<int>((sz_out + fin_blk - 1) / fin_blk);
    k_zernike_finalize<<<fin_grd, fin_blk, 0, sl.stream>>>(
        d_acc_re, d_acc_im, d_radii, n_obj, n_z, sl.d_f64_c
    );
    err = cudaMemcpyAsync(h_out_scores, sl.d_f64_c, sz_out * sizeof(double), cudaMemcpyDeviceToHost, sl.stream); if (err) return err;
    err = cudaStreamSynchronize(sl.stream);
    return (err == cudaSuccess) ? 0 : static_cast<int>(err);
}

/* Exact 0-ULP EnhanceOrSuppressFeatures speckles tophat: src - max_disk(min_disk(src)) */
int gpu_enhance_speckles_disk_f32(
    int slot_id,
    const float *h_src,
    int32_t H,
    int32_t W,
    int32_t radius,
    const int32_t *h_dx_by_dy,
    float *h_dst
) {
    if (slot_id < 0 || slot_id >= MAX_GPU_SLOTS || !g_slots[slot_id].initialized) return -1;
    cudaSetDevice(0);
    GpuSlot &sl = g_slots[slot_id];
    size_t n_pix = static_cast<size_t>(H) * static_cast<size_t>(W);
    size_t K = static_cast<size_t>(2 * radius + 1);

    int rc = ensure_dev_buf(&sl.d_f32_a, &sl.cap_f32_a, n_pix); if (rc) return rc;
    rc = ensure_dev_buf(&sl.d_f32_b, &sl.cap_f32_b, n_pix); if (rc) return rc;
    rc = ensure_dev_buf(&sl.d_u32_a, &sl.cap_u32_a, n_pix); if (rc) return rc; /* reuse as float* d_max */
    rc = ensure_dev_buf(&sl.d_i32_d, &sl.cap_i32_d, K); if (rc) return rc;

    float *d_src = sl.d_f32_a;
    float *d_min = sl.d_f32_b;
    float *d_max = reinterpret_cast<float *>(sl.d_u32_a);

    cudaError_t err;
    err = cudaMemcpyAsync(d_src, h_src, n_pix * sizeof(float), cudaMemcpyHostToDevice, sl.stream); if (err) return err;
    err = cudaMemcpyAsync(sl.d_i32_d, h_dx_by_dy, K * sizeof(int32_t), cudaMemcpyHostToDevice, sl.stream); if (err) return err;

    dim3 blk(16, 16);
    dim3 grd((W + 15) / 16, (H + 15) / 16);
    if (radius <= 24) {
        k_disk_rank_filter_tiled_f32<<<grd, blk, 0, sl.stream>>>(d_src, H, W, radius, sl.d_i32_d, 0, d_min);
        k_disk_rank_filter_tiled_f32<<<grd, blk, 0, sl.stream>>>(d_min, H, W, radius, sl.d_i32_d, 1, d_max);
    } else {
        k_disk_rank_filter_f32<<<grd, blk, 0, sl.stream>>>(d_src, H, W, radius, sl.d_i32_d, 0, d_min);
        k_disk_rank_filter_f32<<<grd, blk, 0, sl.stream>>>(d_min, H, W, radius, sl.d_i32_d, 1, d_max);
    }
    int sub_blk = 256;
    int sub_grd = static_cast<int>((n_pix + sub_blk - 1) / sub_blk);
    if (sub_grd > 4096) sub_grd = 4096;
    k_sub_f32<<<sub_grd, sub_blk, 0, sl.stream>>>(d_src, d_max, static_cast<int64_t>(n_pix), d_min);

    err = cudaMemcpyAsync(h_dst, d_min, n_pix * sizeof(float), cudaMemcpyDeviceToHost, sl.stream); if (err) return err;
    err = cudaStreamSynchronize(sl.stream);
    return (err == cudaSuccess) ? 0 : static_cast<int>(err);
}

/* Whole-image Haralick texture across all scales & 4 dirs via L2-resident GPU GLCM */
/* Image-level Haralick co-occurrence counting on the GPU. Returns the directed (non-symmetrized)
 * integer count matrices and maxv; features are computed inside the CP 4.2.8 container by the same
 * C99 code as CPU mode (haralick_image_feats_from_directed_cmats), so GPU and CPU modes share one
 * libm and are bit-identical regardless of the host's glibc. Integer atomics are order-independent. */
int gpu_haralick_image_glcm_u8(
    int slot_id,
    const uint8_t *h_img_u8,
    int32_t H,
    int32_t W,
    const int32_t *h_scales,
    int32_t n_scales,
    int32_t *h_out_cmats, /* shape (n_scales * 4, 65536) */
    int32_t *h_out_maxv   /* shape (1,): max(img) + 1 */
) {
    if (n_scales <= 0 || n_scales > 4) return -2;
    if (slot_id < 0 || slot_id >= MAX_GPU_SLOTS || !g_slots[slot_id].initialized) return -1;
    cudaSetDevice(0);
    GpuSlot &sl = g_slots[slot_id];

    size_t n_pix = static_cast<size_t>(H) * static_cast<size_t>(W);
    size_t n_cmats = static_cast<size_t>(n_scales * 4);
    size_t cmat_elems = n_cmats * 65536;

    int rc = ensure_dev_buf(&sl.d_u8_a, &sl.cap_u8_a, n_pix); if (rc) return rc;
    rc = ensure_dev_buf(&sl.d_i32_a, &sl.cap_i32_a, cmat_elems); if (rc) return rc;
    rc = ensure_dev_buf(&sl.d_i32_d, &sl.cap_i32_d, static_cast<size_t>(n_scales) + 4); if (rc) return rc;

    int32_t *d_scales = sl.d_i32_d;
    int32_t *d_maxv = sl.d_i32_d + n_scales;

    cudaError_t err;
    err = cudaMemcpyAsync(sl.d_u8_a, h_img_u8, n_pix * sizeof(uint8_t), cudaMemcpyHostToDevice, sl.stream); if (err) return err;
    err = cudaMemcpyAsync(d_scales, h_scales, static_cast<size_t>(n_scales) * sizeof(int32_t), cudaMemcpyHostToDevice, sl.stream); if (err) return err;
    err = cudaMemsetAsync(d_maxv, 0, sizeof(int32_t), sl.stream); if (err) return err;
    err = cudaMemsetAsync(sl.d_i32_a, 0, cmat_elems * sizeof(int32_t), sl.stream); if (err) return err;

    dim3 blk(16, 16);
    dim3 grd((W + 15) / 16, (H + 15) / 16);
    k_haralick_image_glcm_u8<<<grd, blk, 0, sl.stream>>>(
        sl.d_u8_a, H, W, d_scales, n_scales, sl.d_i32_a, d_maxv
    );

    /* DMA into the slot's pinned scratch (capacity 16 x 65536 int32 >= n_scales * 4 matrices), then copy
     * into the caller's (shared-memory, pageable) output buffer */
    int32_t max_u8 = 0;
    err = cudaMemcpyAsync(sl.h_pinned_i32, sl.d_i32_a, cmat_elems * sizeof(int32_t), cudaMemcpyDeviceToHost, sl.stream); if (err) return err;
    err = cudaMemcpyAsync(&max_u8, d_maxv, sizeof(int32_t), cudaMemcpyDeviceToHost, sl.stream); if (err) return err;
    err = cudaStreamSynchronize(sl.stream);
    if (err != cudaSuccess) return static_cast<int>(err);
    std::memcpy(h_out_cmats, sl.h_pinned_i32, cmat_elems * sizeof(int32_t));
    h_out_maxv[0] = max_u8 + 1;
    return 0;
}

/* Trap #4: Granularity CSR SpMV on GPU 0 */
int gpu_granularity_csr_matvec_f64(
    int slot_id,
    int32_t n_obj,
    int32_t nnz,
    int32_t n_sub,
    const int32_t *h_indptr,
    const int32_t *h_indices,
    const double *h_data,
    const double *h_rec_flat,
    const int32_t *h_areas,
    double *h_out_means
) {
    if (n_obj <= 0) return 0;
    if (slot_id < 0 || slot_id >= MAX_GPU_SLOTS || !g_slots[slot_id].initialized) return -1;
    cudaSetDevice(0);
    GpuSlot &sl = g_slots[slot_id];

    int rc = ensure_dev_buf(&sl.d_i32_a, &sl.cap_i32_a, static_cast<size_t>(n_obj + 1)); if (rc) return rc;
    rc = ensure_dev_buf(&sl.d_i32_b, &sl.cap_i32_b, static_cast<size_t>(nnz > 0 ? nnz : 1)); if (rc) return rc;
    rc = ensure_dev_buf(&sl.d_i32_c, &sl.cap_i32_c, static_cast<size_t>(n_obj)); if (rc) return rc;
    rc = ensure_dev_buf(&sl.d_f64_a, &sl.cap_f64_a, static_cast<size_t>(nnz > 0 ? nnz : 1)); if (rc) return rc;
    rc = ensure_dev_buf(&sl.d_f64_b, &sl.cap_f64_b, static_cast<size_t>(n_sub)); if (rc) return rc;
    rc = ensure_dev_buf(&sl.d_f64_c, &sl.cap_f64_c, static_cast<size_t>(n_obj)); if (rc) return rc;

    cudaError_t err;
    err = cudaMemcpyAsync(sl.d_i32_a, h_indptr, static_cast<size_t>(n_obj + 1) * sizeof(int32_t), cudaMemcpyHostToDevice, sl.stream); if (err) return err;
    if (nnz > 0) {
        err = cudaMemcpyAsync(sl.d_i32_b, h_indices, static_cast<size_t>(nnz) * sizeof(int32_t), cudaMemcpyHostToDevice, sl.stream); if (err) return err;
        err = cudaMemcpyAsync(sl.d_f64_a, h_data, static_cast<size_t>(nnz) * sizeof(double), cudaMemcpyHostToDevice, sl.stream); if (err) return err;
    }
    err = cudaMemcpyAsync(sl.d_i32_c, h_areas, static_cast<size_t>(n_obj) * sizeof(int32_t), cudaMemcpyHostToDevice, sl.stream); if (err) return err;
    err = cudaMemcpyAsync(sl.d_f64_b, h_rec_flat, static_cast<size_t>(n_sub) * sizeof(double), cudaMemcpyHostToDevice, sl.stream); if (err) return err;

    int blk = 128;
    int grd = (n_obj + blk - 1) / blk;
    k_granularity_csr_matvec_f64<<<grd, blk, 0, sl.stream>>>(
        n_obj, sl.d_i32_a, sl.d_i32_b, sl.d_f64_a, sl.d_f64_b, sl.d_i32_c, sl.d_f64_c
    );
    err = cudaMemcpyAsync(h_out_means, sl.d_f64_c, static_cast<size_t>(n_obj) * sizeof(double), cudaMemcpyDeviceToHost, sl.stream); if (err) return err;
    err = cudaStreamSynchronize(sl.stream);
    return (err == cudaSuccess) ? 0 : static_cast<int>(err);
}

/* Traps #2 & #5: RadialDistribution GPU accumulation (FP32 -> FP64 register cast) */
int gpu_radial_dist_accum_f32(
    int slot_id,
    const float *h_img_flat,
    int64_t n_img,
    const int32_t *h_good_pix,
    const int32_t *h_good_obj,
    const int32_t *h_good_bin,
    const int32_t *h_good_wedge,
    int64_t n_good,
    int32_t n_obj,
    int32_t n_bins_tot,
    double *h_out_hist,
    double *h_out_wedge
) {
    size_t sz_hist = static_cast<size_t>(n_obj) * static_cast<size_t>(n_bins_tot);
    size_t sz_wedge = sz_hist * 8;
    if (n_good <= 0 || n_obj <= 0) {
        memset(h_out_hist, 0, sz_hist * sizeof(double));
        memset(h_out_wedge, 0, sz_wedge * sizeof(double));
        return 0;
    }
    if (slot_id < 0 || slot_id >= MAX_GPU_SLOTS || !g_slots[slot_id].initialized) return -1;
    cudaSetDevice(0);
    GpuSlot &sl = g_slots[slot_id];

    int rc = ensure_dev_buf(&sl.d_f32_a, &sl.cap_f32_a, static_cast<size_t>(n_img)); if (rc) return rc;
    rc = ensure_dev_buf(&sl.d_i32_a, &sl.cap_i32_a, static_cast<size_t>(n_good)); if (rc) return rc;
    rc = ensure_dev_buf(&sl.d_i32_b, &sl.cap_i32_b, static_cast<size_t>(n_good)); if (rc) return rc;
    rc = ensure_dev_buf(&sl.d_i32_c, &sl.cap_i32_c, static_cast<size_t>(n_good)); if (rc) return rc;
    rc = ensure_dev_buf(&sl.d_i32_d, &sl.cap_i32_d, static_cast<size_t>(n_good)); if (rc) return rc;
    rc = ensure_dev_buf(&sl.d_f64_b, &sl.cap_f64_b, sz_hist); if (rc) return rc;
    rc = ensure_dev_buf(&sl.d_f64_c, &sl.cap_f64_c, sz_wedge); if (rc) return rc;

    cudaError_t err;
    err = cudaMemcpyAsync(sl.d_f32_a, h_img_flat, static_cast<size_t>(n_img) * sizeof(float), cudaMemcpyHostToDevice, sl.stream); if (err) return err;
    err = cudaMemcpyAsync(sl.d_i32_a, h_good_pix, static_cast<size_t>(n_good) * sizeof(int32_t), cudaMemcpyHostToDevice, sl.stream); if (err) return err;
    err = cudaMemcpyAsync(sl.d_i32_b, h_good_obj, static_cast<size_t>(n_good) * sizeof(int32_t), cudaMemcpyHostToDevice, sl.stream); if (err) return err;
    err = cudaMemcpyAsync(sl.d_i32_c, h_good_bin, static_cast<size_t>(n_good) * sizeof(int32_t), cudaMemcpyHostToDevice, sl.stream); if (err) return err;
    err = cudaMemcpyAsync(sl.d_i32_d, h_good_wedge, static_cast<size_t>(n_good) * sizeof(int32_t), cudaMemcpyHostToDevice, sl.stream); if (err) return err;
    err = cudaMemsetAsync(sl.d_f64_b, 0, sz_hist * sizeof(double), sl.stream); if (err) return err;
    err = cudaMemsetAsync(sl.d_f64_c, 0, sz_wedge * sizeof(double), sl.stream); if (err) return err;

    int blk = 256;
    int grd = static_cast<int>((n_good + blk - 1) / blk);
    if (grd > 4096) grd = 4096;
    k_radial_dist_accum_f32<<<grd, blk, 0, sl.stream>>>(
        sl.d_f32_a, sl.d_i32_a, sl.d_i32_b, sl.d_i32_c, sl.d_i32_d,
        n_good, n_obj, n_bins_tot, sl.d_f64_b, sl.d_f64_c
    );
    err = cudaMemcpyAsync(h_out_hist, sl.d_f64_b, sz_hist * sizeof(double), cudaMemcpyDeviceToHost, sl.stream); if (err) return err;
    err = cudaMemcpyAsync(h_out_wedge, sl.d_f64_c, sz_wedge * sizeof(double), cudaMemcpyDeviceToHost, sl.stream); if (err) return err;
    err = cudaStreamSynchronize(sl.stream);
    return (err == cudaSuccess) ? 0 : static_cast<int>(err);
}

/* Kernel 8a: Exact 0-ULP morphological opening (erosion + dilation with disk(radius)) */
int gpu_disk_open_f32(
    int slot_id,
    const float *h_src,
    int32_t H,
    int32_t W,
    int32_t radius,
    const int32_t *h_dx_table,
    float *h_dst
) {
    if (H <= 0 || W <= 0) return 0;
    if (slot_id < 0 || slot_id >= MAX_GPU_SLOTS || !g_slots[slot_id].initialized) return -1;
    cudaSetDevice(0);
    GpuSlot &sl = g_slots[slot_id];

    size_t n = static_cast<size_t>(H) * static_cast<size_t>(W);
    size_t dx_len = static_cast<size_t>(2 * radius + 1);
    int rc = ensure_dev_buf(&sl.d_f32_a, &sl.cap_f32_a, n); if (rc) return rc;
    rc = ensure_dev_buf(&sl.d_f32_b, &sl.cap_f32_b, n); if (rc) return rc;
    rc = ensure_dev_buf(&sl.d_i32_a, &sl.cap_i32_a, dx_len); if (rc) return rc;

    cudaError_t err;
    err = cudaMemcpyAsync(sl.d_f32_a, h_src, n * sizeof(float), cudaMemcpyHostToDevice, sl.stream); if (err) return err;
    err = cudaMemcpyAsync(sl.d_i32_a, h_dx_table, dx_len * sizeof(int32_t), cudaMemcpyHostToDevice, sl.stream); if (err) return err;

    dim3 blk(16, 16);
    dim3 grd((W + 15) / 16, (H + 15) / 16);
    if (radius <= 24) {
        k_disk_rank_filter_tiled_f32<<<grd, blk, 0, sl.stream>>>(sl.d_f32_a, H, W, radius, sl.d_i32_a, 0, sl.d_f32_b);
        k_disk_rank_filter_tiled_f32<<<grd, blk, 0, sl.stream>>>(sl.d_f32_b, H, W, radius, sl.d_i32_a, 1, sl.d_f32_a);
    } else {
        k_disk_rank_filter_f32<<<grd, blk, 0, sl.stream>>>(sl.d_f32_a, H, W, radius, sl.d_i32_a, 0, sl.d_f32_b);
        k_disk_rank_filter_f32<<<grd, blk, 0, sl.stream>>>(sl.d_f32_b, H, W, radius, sl.d_i32_a, 1, sl.d_f32_a);
    }
    err = cudaMemcpyAsync(h_dst, sl.d_f32_a, n * sizeof(float), cudaMemcpyDeviceToHost, sl.stream); if (err) return err;
    err = cudaStreamSynchronize(sl.stream);
    return (err == cudaSuccess) ? 0 : static_cast<int>(err);
}

/* Kernel 8b: Full GPU-resident 16-step MeasureGranularity spectrum (0-ULP geodesic recon + CSR SpMV) */
int gpu_granularity_spectrum_f64(
    int slot_id,
    const double *h_pixels,
    const uint8_t *h_mask, /* nullptr if all unmasked */
    int32_t H,
    int32_t W,
    int32_t ng,
    int32_t total_obj,
    int32_t total_nnz,
    const int32_t *h_indptr,
    const int32_t *h_indices,
    const double *h_csr_data,
    const int32_t *h_areas,
    double *h_out_img_means,
    double *h_out_obj_means
) {
    if (H <= 0 || W <= 0 || ng <= 0) return 0;
    if (slot_id < 0 || slot_id >= MAX_GPU_SLOTS || !g_slots[slot_id].initialized) return -1;
    cudaSetDevice(0);
    GpuSlot &sl = g_slots[slot_id];

    size_t n_pix = static_cast<size_t>(H) * static_cast<size_t>(W);
    size_t out_obj_sz = static_cast<size_t>(ng) * static_cast<size_t>(total_obj > 0 ? total_obj : 1);

    /* Device buffers:
     *   d_f64_a = mask_img (pixels)
     *   d_f64_b = mask_T   (transposed pixels)
     *   d_f64_c = ero
     *   d_f64_d = ero_next
     *   d_f64_e = rec
     *   d_f64_f = rec_T
     *   d_f64_g = csr_data
     *   d_f64_h = [img_sums (ng) | obj_means (ng * total_obj)]
     */
    int rc = ensure_dev_buf(&sl.d_f64_a, &sl.cap_f64_a, n_pix); if (rc) return rc;
    rc = ensure_dev_buf(&sl.d_f64_b, &sl.cap_f64_b, n_pix); if (rc) return rc;
    rc = ensure_dev_buf(&sl.d_f64_c, &sl.cap_f64_c, n_pix); if (rc) return rc;
    rc = ensure_dev_buf(&sl.d_f64_d, &sl.cap_f64_d, n_pix); if (rc) return rc;
    rc = ensure_dev_buf(&sl.d_f64_e, &sl.cap_f64_e, n_pix); if (rc) return rc;
    rc = ensure_dev_buf(&sl.d_f64_f, &sl.cap_f64_f, n_pix); if (rc) return rc;
    rc = ensure_dev_buf(&sl.d_f64_g, &sl.cap_f64_g, static_cast<size_t>(total_nnz > 0 ? total_nnz : 1)); if (rc) return rc;
    rc = ensure_dev_buf(&sl.d_f64_h, &sl.cap_f64_h, static_cast<size_t>(ng) + out_obj_sz); if (rc) return rc;

    rc = ensure_dev_buf(&sl.d_i32_a, &sl.cap_i32_a, static_cast<size_t>(total_obj + 1)); if (rc) return rc;
    rc = ensure_dev_buf(&sl.d_i32_b, &sl.cap_i32_b, static_cast<size_t>(total_nnz > 0 ? total_nnz : 1)); if (rc) return rc;
    rc = ensure_dev_buf(&sl.d_i32_c, &sl.cap_i32_c, static_cast<size_t>(total_obj > 0 ? total_obj : 1)); if (rc) return rc;
    rc = ensure_dev_buf(&sl.d_i32_d, &sl.cap_i32_d, 4); if (rc) return rc; /* d_changed */

    uint8_t *d_valid_mask = nullptr;
    double mask_count = static_cast<double>(n_pix);
    cudaError_t err;
    if (h_mask != nullptr) {
        rc = ensure_dev_buf(&sl.d_u8_a, &sl.cap_u8_a, n_pix); if (rc) return rc;
        err = cudaMemcpyAsync(sl.d_u8_a, h_mask, n_pix * sizeof(uint8_t), cudaMemcpyHostToDevice, sl.stream); if (err) return err;
        d_valid_mask = sl.d_u8_a;
        int64_t mc = 0;
        for (size_t i = 0; i < n_pix; ++i) mc += (h_mask[i] != 0);
        mask_count = static_cast<double>(mc > 0 ? mc : 1);
    }

    err = cudaMemcpyAsync(sl.d_f64_a, h_pixels, n_pix * sizeof(double), cudaMemcpyHostToDevice, sl.stream); if (err) return err;
    err = cudaMemcpyAsync(sl.d_f64_c, sl.d_f64_a, n_pix * sizeof(double), cudaMemcpyDeviceToDevice, sl.stream); if (err) return err;
    if (total_obj > 0) {
        err = cudaMemcpyAsync(sl.d_i32_a, h_indptr, static_cast<size_t>(total_obj + 1) * sizeof(int32_t), cudaMemcpyHostToDevice, sl.stream); if (err) return err;
        err = cudaMemcpyAsync(sl.d_i32_c, h_areas, static_cast<size_t>(total_obj) * sizeof(int32_t), cudaMemcpyHostToDevice, sl.stream); if (err) return err;
        if (total_nnz > 0) {
            err = cudaMemcpyAsync(sl.d_i32_b, h_indices, static_cast<size_t>(total_nnz) * sizeof(int32_t), cudaMemcpyHostToDevice, sl.stream); if (err) return err;
            err = cudaMemcpyAsync(sl.d_f64_g, h_csr_data, static_cast<size_t>(total_nnz) * sizeof(double), cudaMemcpyHostToDevice, sl.stream); if (err) return err;
        }
    }
    err = cudaMemsetAsync(sl.d_f64_h, 0, static_cast<size_t>(ng) * sizeof(double), sl.stream); if (err) return err;

    /* Transpose mask_img ONCE before the 16-step loop */
    dim3 t_blk(32, 32);
    dim3 t_grd_hw((W + 31) / 32, (H + 31) / 32);
    dim3 t_grd_wh((H + 31) / 32, (W + 31) / 32);
    k_transpose_f64<<<t_grd_hw, t_blk, 0, sl.stream>>>(sl.d_f64_a, sl.d_f64_b, H, W);

    dim3 e_blk(16, 16);
    dim3 e_grd((W + 15) / 16, (H + 15) / 16);
    int c_blk = 256;
    int c_grd_w = (W + c_blk - 1) / c_blk;
    int c_grd_h = (H + c_blk - 1) / c_blk;
    int sum_grd = static_cast<int>((n_pix + 255) / 256);
    if (sum_grd > 512) sum_grd = 512;

    double *d_ero = sl.d_f64_c;
    double *d_ero_next = sl.d_f64_d;
    double *d_rec = sl.d_f64_e;
    double *d_rec_T = sl.d_f64_f;
    double *d_img_sums = sl.d_f64_h;
    double *d_obj_means = sl.d_f64_h + ng;
    int32_t *d_changed = sl.d_i32_d;

    for (int32_t step = 0; step < ng; ++step) {
        /* 1. 4-connected erosion */
        k_erode_cross_f64<<<e_grd, e_blk, 0, sl.stream>>>(d_ero, d_valid_mask, H, W, d_ero_next);
        double *tmp = d_ero; d_ero = d_ero_next; d_ero_next = tmp;

        /* 2. Exact 0-ULP geodesic reconstruction R_{mask}(d_ero) */
        err = cudaMemcpyAsync(d_rec, d_ero, n_pix * sizeof(double), cudaMemcpyDeviceToDevice, sl.stream); if (err) return err;

        const int max_iters = 512;
        for (int iter = 0; iter < max_iters; ++iter) {
            /* Pass A: coalesced column fwd+bwd on (H, W) */
            k_geodesic_col_sweep_f64<<<c_grd_w, c_blk, 0, sl.stream>>>(d_rec, sl.d_f64_a, H, W, nullptr);
            /* Transpose rec (H, W) -> rec_T (W, H) */
            k_transpose_f64<<<t_grd_hw, t_blk, 0, sl.stream>>>(d_rec, d_rec_T, H, W);
            /* Clear changed flag & run Pass B: coalesced row fwd+bwd on transposed (W, H) */
            err = cudaMemsetAsync(d_changed, 0, sizeof(int32_t), sl.stream); if (err) return err;
            k_geodesic_col_sweep_f64<<<c_grd_h, c_blk, 0, sl.stream>>>(d_rec_T, sl.d_f64_b, W, H, d_changed);

            /* Check convergence: if Pass B changed 0 pixels, d_rec is ALREADY exact fixed point! */
            err = cudaMemcpyAsync(sl.h_pinned_i32, d_changed, sizeof(int32_t), cudaMemcpyDeviceToHost, sl.stream); if (err) return err;
            err = cudaStreamSynchronize(sl.stream); if (err) return err;
            if (sl.h_pinned_i32[0] == 0) {
                break;
            }
            /* Transpose rec_T (W, H) -> rec (H, W) for next iteration */
            k_transpose_f64<<<t_grd_wh, t_blk, 0, sl.stream>>>(d_rec_T, d_rec, W, H);
        }

        /* 3. Image sum + stacked multi-compartment CSR SpMV */
        k_sum_f64_masked<<<sum_grd, 256, 0, sl.stream>>>(d_rec, d_valid_mask, static_cast<int64_t>(n_pix), d_img_sums + step);
        if (total_obj > 0) {
            int ob_blk = 128;
            int ob_grd = (total_obj + ob_blk - 1) / ob_blk;
            k_granularity_csr_matvec_f64<<<ob_grd, ob_blk, 0, sl.stream>>>(
                total_obj, sl.d_i32_a, sl.d_i32_b, sl.d_f64_g, d_rec, sl.d_i32_c,
                d_obj_means + static_cast<size_t>(step) * static_cast<size_t>(total_obj)
            );
        }
    }

    err = cudaMemcpyAsync(sl.h_pinned_f64, d_img_sums, static_cast<size_t>(ng) * sizeof(double), cudaMemcpyDeviceToHost, sl.stream); if (err) return err;
    if (total_obj > 0) {
        err = cudaMemcpyAsync(
            h_out_obj_means, d_obj_means,
            static_cast<size_t>(ng) * static_cast<size_t>(total_obj) * sizeof(double),
            cudaMemcpyDeviceToHost, sl.stream
        ); if (err) return err;
    }
    err = cudaStreamSynchronize(sl.stream);
    if (err != cudaSuccess) return static_cast<int>(err);

    for (int32_t step = 0; step < ng; ++step) {
        h_out_img_means[step] = sl.h_pinned_f64[step] / mask_count;
    }
    return 0;
}

/* Kernel 8c: Fast exact-lattice FP32 GPU-resident MeasureGranularity spectrum
 * Uses Blackwell full-rate FP32 fminf/fmaxf + 16x16 shared-mem tile relaxation +
 * blockDim=32 alternating coalesced col/row sweeps. 0-ULP bit-identical to FP64
 * whenever input pixels originate from float32! */
int gpu_granularity_spectrum_f32(
    int slot_id,
    const float *h_pixels,
    const uint8_t *h_mask,
    int32_t H,
    int32_t W,
    int32_t ng,
    int32_t total_obj,
    int32_t total_nnz,
    const int32_t *h_indptr,
    const int32_t *h_indices,
    const double *h_csr_data,
    const int32_t *h_areas,
    double *h_out_img_means,
    double *h_out_obj_means
) {
    if (H <= 0 || W <= 0 || ng <= 0) return 0;
    if (slot_id < 0 || slot_id >= MAX_GPU_SLOTS || !g_slots[slot_id].initialized) return -1;
    cudaSetDevice(0);
    GpuSlot &sl = g_slots[slot_id];

    size_t n_pix = static_cast<size_t>(H) * static_cast<size_t>(W);
    size_t out_obj_sz = static_cast<size_t>(ng) * static_cast<size_t>(total_obj > 0 ? total_obj : 1);

    /* Pack all 6 FP32 image buffers contiguously inside d_f32_a (6 * n_pix floats) */
    int rc = ensure_dev_buf(&sl.d_f32_a, &sl.cap_f32_a, 6 * n_pix); if (rc) return rc;
    rc = ensure_dev_buf(&sl.d_f64_g, &sl.cap_f64_g, static_cast<size_t>(total_nnz > 0 ? total_nnz : 1)); if (rc) return rc;
    rc = ensure_dev_buf(&sl.d_f64_h, &sl.cap_f64_h, static_cast<size_t>(ng) + out_obj_sz); if (rc) return rc;
    rc = ensure_dev_buf(&sl.d_i32_a, &sl.cap_i32_a, static_cast<size_t>(total_obj + 1)); if (rc) return rc;
    rc = ensure_dev_buf(&sl.d_i32_b, &sl.cap_i32_b, static_cast<size_t>(total_nnz > 0 ? total_nnz : 1)); if (rc) return rc;
    rc = ensure_dev_buf(&sl.d_i32_c, &sl.cap_i32_c, static_cast<size_t>(total_obj > 0 ? total_obj : 1)); if (rc) return rc;
    rc = ensure_dev_buf(&sl.d_i32_d, &sl.cap_i32_d, 4); if (rc) return rc;

    float *d_mask_img = sl.d_f32_a;
    float *d_mask_T   = sl.d_f32_a + n_pix;
    float *d_ero      = sl.d_f32_a + 2 * n_pix;
    float *d_ero_next = sl.d_f32_a + 3 * n_pix;
    float *d_rec      = sl.d_f32_a + 4 * n_pix;
    float *d_rec_T    = sl.d_f32_a + 5 * n_pix;

    uint8_t *d_valid_mask = nullptr;
    double mask_count = static_cast<double>(n_pix);
    cudaError_t err;
    if (h_mask != nullptr) {
        rc = ensure_dev_buf(&sl.d_u8_a, &sl.cap_u8_a, n_pix); if (rc) return rc;
        err = cudaMemcpyAsync(sl.d_u8_a, h_mask, n_pix * sizeof(uint8_t), cudaMemcpyHostToDevice, sl.stream); if (err) return err;
        d_valid_mask = sl.d_u8_a;
        int64_t mc = 0;
        for (size_t i = 0; i < n_pix; ++i) mc += (h_mask[i] != 0);
        mask_count = static_cast<double>(mc > 0 ? mc : 1);
    }

    err = cudaMemcpyAsync(d_mask_img, h_pixels, n_pix * sizeof(float), cudaMemcpyHostToDevice, sl.stream); if (err) return err;
    err = cudaMemcpyAsync(d_ero, d_mask_img, n_pix * sizeof(float), cudaMemcpyDeviceToDevice, sl.stream); if (err) return err;
    if (total_obj > 0) {
        err = cudaMemcpyAsync(sl.d_i32_a, h_indptr, static_cast<size_t>(total_obj + 1) * sizeof(int32_t), cudaMemcpyHostToDevice, sl.stream); if (err) return err;
        err = cudaMemcpyAsync(sl.d_i32_c, h_areas, static_cast<size_t>(total_obj) * sizeof(int32_t), cudaMemcpyHostToDevice, sl.stream); if (err) return err;
        if (total_nnz > 0) {
            err = cudaMemcpyAsync(sl.d_i32_b, h_indices, static_cast<size_t>(total_nnz) * sizeof(int32_t), cudaMemcpyHostToDevice, sl.stream); if (err) return err;
            err = cudaMemcpyAsync(sl.d_f64_g, h_csr_data, static_cast<size_t>(total_nnz) * sizeof(double), cudaMemcpyHostToDevice, sl.stream); if (err) return err;
        }
    }
    err = cudaMemsetAsync(sl.d_f64_h, 0, static_cast<size_t>(ng) * sizeof(double), sl.stream); if (err) return err;

    dim3 t_blk(32, 32);
    dim3 t_grd_hw((W + 31) / 32, (H + 31) / 32);
    dim3 t_grd_wh((H + 31) / 32, (W + 31) / 32);
    k_transpose_f32<<<t_grd_hw, t_blk, 0, sl.stream>>>(d_mask_img, d_mask_T, H, W);

    dim3 e_blk(16, 16);
    dim3 e_grd((W + 15) / 16, (H + 15) / 16);
    /* Use 32 threads/block on column sweeps -> 8x more SMs active on Blackwell! */
    int c_blk = 32;
    int c_grd_w = (W + c_blk - 1) / c_blk;
    int c_grd_h = (H + c_blk - 1) / c_blk;
    int sum_grd = static_cast<int>((n_pix + 255) / 256);
    if (sum_grd > 512) sum_grd = 512;

    double *d_img_sums = sl.d_f64_h;
    double *d_obj_means = sl.d_f64_h + ng;
    int32_t *d_changed = sl.d_i32_d;

    for (int32_t step = 0; step < ng; ++step) {
        k_erode_cross_f32<<<e_grd, e_blk, 0, sl.stream>>>(d_ero, d_valid_mask, H, W, d_ero_next);
        float *tmp = d_ero; d_ero = d_ero_next; d_ero_next = tmp;

        err = cudaMemcpyAsync(d_rec, d_ero, n_pix * sizeof(float), cudaMemcpyDeviceToDevice, sl.stream); if (err) return err;

        const int max_iters = 512;
        for (int iter = 0; iter < max_iters; ++iter) {
            /* 16x16 shared-mem tile relaxation first kills local spirals/loops across all 188 SMs */
            k_geodesic_tile_relax_f32<<<e_grd, e_blk, 0, sl.stream>>>(d_rec, d_mask_img, H, W, nullptr);
            /* Global vertical propagation */
            k_geodesic_col_sweep_f32<<<c_grd_w, c_blk, 0, sl.stream>>>(d_rec, d_mask_img, H, W, nullptr);
            k_transpose_f32<<<t_grd_hw, t_blk, 0, sl.stream>>>(d_rec, d_rec_T, H, W);
            err = cudaMemsetAsync(d_changed, 0, sizeof(int32_t), sl.stream); if (err) return err;
            /* Global horizontal propagation + exact fixed-point convergence check */
            k_geodesic_col_sweep_f32<<<c_grd_h, c_blk, 0, sl.stream>>>(d_rec_T, d_mask_T, W, H, d_changed);

            err = cudaMemcpyAsync(sl.h_pinned_i32, d_changed, sizeof(int32_t), cudaMemcpyDeviceToHost, sl.stream); if (err) return err;
            err = cudaStreamSynchronize(sl.stream); if (err) return err;
            if (sl.h_pinned_i32[0] == 0) {
                break;
            }
            k_transpose_f32<<<t_grd_wh, t_blk, 0, sl.stream>>>(d_rec_T, d_rec, W, H);
        }

        k_sum_f32_to_f64_masked<<<sum_grd, 256, 0, sl.stream>>>(d_rec, d_valid_mask, static_cast<int64_t>(n_pix), d_img_sums + step);
        if (total_obj > 0) {
            int ob_blk = 128;
            int ob_grd = (total_obj + ob_blk - 1) / ob_blk;
            k_granularity_csr_matvec_f32_to_f64<<<ob_grd, ob_blk, 0, sl.stream>>>(
                total_obj, sl.d_i32_a, sl.d_i32_b, sl.d_f64_g, d_rec, sl.d_i32_c,
                d_obj_means + static_cast<size_t>(step) * static_cast<size_t>(total_obj)
            );
        }
    }

    err = cudaMemcpyAsync(sl.h_pinned_f64, d_img_sums, static_cast<size_t>(ng) * sizeof(double), cudaMemcpyDeviceToHost, sl.stream); if (err) return err;
    if (total_obj > 0) {
        err = cudaMemcpyAsync(
            h_out_obj_means, d_obj_means,
            static_cast<size_t>(ng) * static_cast<size_t>(total_obj) * sizeof(double),
            cudaMemcpyDeviceToHost, sl.stream
        ); if (err) return err;
    }
    err = cudaStreamSynchronize(sl.stream);
    if (err != cudaSuccess) return static_cast<int>(err);

    for (int32_t step = 0; step < ng; ++step) {
        h_out_img_means[step] = sl.h_pinned_f64[step] / mask_count;
    }
    return 0;
}

/* Kernel 9: Exact 2-Pass Felzenszwalb-Huttenlocher 2D EDT for multi-color labels */
int gpu_edt_2d_colors_f64(
    int slot_id,
    const int32_t *h_colors,
    int32_t H,
    int32_t W,
    int32_t max_color,
    double *h_out_dist
) {
    size_t n_pix = static_cast<size_t>(H) * static_cast<size_t>(W);
    if (H <= 0 || W <= 0 || max_color <= 0) {
        if (n_pix > 0) memset(h_out_dist, 0, n_pix * sizeof(double));
        return 0;
    }
    if (slot_id < 0 || slot_id >= MAX_GPU_SLOTS || !g_slots[slot_id].initialized) return -1;
    cudaSetDevice(0);
    GpuSlot &sl = g_slots[slot_id];

    size_t c_pix = static_cast<size_t>(max_color) * n_pix;
    size_t c_z = static_cast<size_t>(max_color) * static_cast<size_t>(H) * static_cast<size_t>(W + 1);

    int rc = ensure_dev_buf(&sl.d_i32_a, &sl.cap_i32_a, n_pix); if (rc) return rc;
    rc = ensure_dev_buf(&sl.d_i32_b, &sl.cap_i32_b, c_pix); if (rc) return rc; /* d_g2 */
    rc = ensure_dev_buf(&sl.d_i32_c, &sl.cap_i32_c, c_pix); if (rc) return rc; /* d_v */
    rc = ensure_dev_buf(&sl.d_f64_a, &sl.cap_f64_a, c_z); if (rc) return rc;   /* d_z */
    rc = ensure_dev_buf(&sl.d_f64_b, &sl.cap_f64_b, n_pix); if (rc) return rc; /* out_dist */

    cudaError_t err;
    err = cudaMemcpyAsync(sl.d_i32_a, h_colors, n_pix * sizeof(int32_t), cudaMemcpyHostToDevice, sl.stream); if (err) return err;
    err = cudaMemsetAsync(sl.d_f64_b, 0, n_pix * sizeof(double), sl.stream); if (err) return err;

    dim3 blk1(256, 1);
    dim3 grd1((W + 255) / 256, max_color);
    k_edt_pass1_colors_i32<<<grd1, blk1, 0, sl.stream>>>(sl.d_i32_a, H, W, max_color, sl.d_i32_b);

    dim3 blk2(256, 1);
    dim3 grd2((H + 255) / 256, max_color);
    k_edt_pass2_colors_f64<<<grd2, blk2, 0, sl.stream>>>(
        sl.d_i32_a, sl.d_i32_b, H, W, max_color, sl.d_i32_c, sl.d_f64_a, sl.d_f64_b
    );

    err = cudaMemcpyAsync(h_out_dist, sl.d_f64_b, n_pix * sizeof(double), cudaMemcpyDeviceToHost, sl.stream); if (err) return err;
    err = cudaStreamSynchronize(sl.stream);
    return (err == cudaSuccess) ? 0 : static_cast<int>(err);
}

/* Kernel 10: Exact CorrectIlluminationCalculate (Background, Each, Gaussian Filter) */
int gpu_illum_bg_gauss_f64(
    int slot_id,
    const float *h_src,
    const uint8_t *h_mask, /* nullptr if all unmasked */
    int32_t H,
    int32_t W,
    int32_t block_h,
    int32_t block_w,
    const double *h_kernel_1d,
    int32_t rad,
    double *h_dst
) {
    if (H <= 0 || W <= 0 || block_h <= 0 || block_w <= 0 || rad < 0) return -1;
    if (slot_id < 0 || slot_id >= MAX_GPU_SLOTS || !g_slots[slot_id].initialized) return -1;
    cudaSetDevice(0);
    GpuSlot &sl = g_slots[slot_id];

    size_t n_pix = static_cast<size_t>(H) * static_cast<size_t>(W);
    int32_t klen = 2 * rad + 1;
    int32_t nb_y = static_cast<int32_t>(static_cast<double>(H) / static_cast<double>(block_h));
    int32_t nb_x = static_cast<int32_t>(static_cast<double>(W) / static_cast<double>(block_w));
    if (nb_y < 1) nb_y = 1;
    if (nb_x < 1) nb_x = 1;

    int rc = ensure_dev_buf(&sl.d_f32_a, &sl.cap_f32_a, n_pix); if (rc) return rc;
    rc = ensure_dev_buf(&sl.d_f64_a, &sl.cap_f64_a, n_pix); if (rc) return rc; /* min_block */
    rc = ensure_dev_buf(&sl.d_f64_b, &sl.cap_f64_b, n_pix); if (rc) return rc; /* tmp_x */
    rc = ensure_dev_buf(&sl.d_f64_c, &sl.cap_f64_c, n_pix); if (rc) return rc; /* dst */
    rc = ensure_dev_buf(&sl.d_f64_d, &sl.cap_f64_d, static_cast<size_t>(klen)); if (rc) return rc; /* kernel */

    cudaError_t err;
    err = cudaMemcpyAsync(sl.d_f32_a, h_src, n_pix * sizeof(float), cudaMemcpyHostToDevice, sl.stream); if (err) return err;
    err = cudaMemcpyAsync(sl.d_f64_d, h_kernel_1d, static_cast<size_t>(klen) * sizeof(double), cudaMemcpyHostToDevice, sl.stream); if (err) return err;

    uint8_t *d_valid_mask = nullptr;
    if (h_mask != nullptr) {
        rc = ensure_dev_buf(&sl.d_u8_a, &sl.cap_u8_a, n_pix); if (rc) return rc;
        err = cudaMemcpyAsync(sl.d_u8_a, h_mask, n_pix * sizeof(uint8_t), cudaMemcpyHostToDevice, sl.stream); if (err) return err;
        d_valid_mask = sl.d_u8_a;
    }

    dim3 bm_grd(nb_x, nb_y);
    k_block_min_f32_to_f64<<<bm_grd, 256, 0, sl.stream>>>(
        sl.d_f32_a, d_valid_mask, H, W, nb_y, nb_x, sl.d_f64_a
    );

    /* CellProfiler 4.2.8 stores the block-minimum image as float32 (cellprofiler_core Image), so
     * scipy.ndimage.gaussian_filter(img, sigma, mode="constant", cval=0) filters it as float32: axis 0
     * then axis 1, each pass accumulated in double and rounded to float32. centrosome
     * smooth_with_function_and_mask filters mask.astype(float) in float64 and divides in float64. */
    rc = ensure_dev_buf(&sl.d_f64_e, &sl.cap_f64_e, n_pix); if (rc) return rc; /* mask as f64 */
    rc = ensure_dev_buf(&sl.d_f64_f, &sl.cap_f64_f, n_pix); if (rc) return rc; /* mask tmp */
    rc = ensure_dev_buf(&sl.d_f64_g, &sl.cap_f64_g, n_pix); if (rc) return rc; /* bleed_over */

    dim3 c_blk(16, 16);
    dim3 c_grd((W + 15) / 16, (H + 15) / 16);
    const int lin_blk = 256;
    const unsigned int lin_grd = static_cast<unsigned int>((n_pix + lin_blk - 1) / lin_blk);

    /* smoothed = f32(G_x(f32(G_y(min_block)))) */
    k_scipy_corr1d_sym_const0_f64<<<c_grd, c_blk, 0, sl.stream>>>(sl.d_f64_a, H, W, sl.d_f64_d, rad, 1, 1, sl.d_f64_b);
    k_scipy_corr1d_sym_const0_f64<<<c_grd, c_blk, 0, sl.stream>>>(sl.d_f64_b, H, W, sl.d_f64_d, rad, 0, 1, sl.d_f64_c);
    /* bleed_over = G_x(G_y(mask)) in float64; the unmasked result is cached per (H, W, kernel) */
    const double *d_bleed = nullptr;
    if (h_mask == nullptr) {
        bool hit = (sl.d_bleed_cache != nullptr && sl.bleed_H == H && sl.bleed_W == W &&
                    sl.bleed_kernel.size() == static_cast<size_t>(klen) &&
                    std::memcmp(sl.bleed_kernel.data(), h_kernel_1d, static_cast<size_t>(klen) * sizeof(double)) == 0);
        if (!hit) {
            sl.bleed_H = -1;
            rc = ensure_dev_buf(&sl.d_bleed_cache, &sl.cap_bleed_cache, n_pix); if (rc) return rc;
            k_mask_to_f64<<<lin_grd, lin_blk, 0, sl.stream>>>(nullptr, n_pix, sl.d_f64_e);
            k_scipy_corr1d_sym_const0_f64<<<c_grd, c_blk, 0, sl.stream>>>(sl.d_f64_e, H, W, sl.d_f64_d, rad, 1, 0, sl.d_f64_f);
            k_scipy_corr1d_sym_const0_f64<<<c_grd, c_blk, 0, sl.stream>>>(sl.d_f64_f, H, W, sl.d_f64_d, rad, 0, 0, sl.d_bleed_cache);
            sl.bleed_kernel.assign(h_kernel_1d, h_kernel_1d + klen);
            sl.bleed_H = H;
            sl.bleed_W = W;
        }
        d_bleed = sl.d_bleed_cache;
    } else {
        k_mask_to_f64<<<lin_grd, lin_blk, 0, sl.stream>>>(d_valid_mask, n_pix, sl.d_f64_e);
        k_scipy_corr1d_sym_const0_f64<<<c_grd, c_blk, 0, sl.stream>>>(sl.d_f64_e, H, W, sl.d_f64_d, rad, 1, 0, sl.d_f64_f);
        k_scipy_corr1d_sym_const0_f64<<<c_grd, c_blk, 0, sl.stream>>>(sl.d_f64_f, H, W, sl.d_f64_d, rad, 0, 0, sl.d_f64_g);
        d_bleed = sl.d_f64_g;
    }
    /* out = smoothed / (bleed_over + eps) */
    k_div_bleed_eps_f64<<<lin_grd, lin_blk, 0, sl.stream>>>(sl.d_f64_c, d_bleed, n_pix, sl.d_f64_b);

    err = cudaMemcpyAsync(h_dst, sl.d_f64_b, n_pix * sizeof(double), cudaMemcpyDeviceToHost, sl.stream); if (err) return err;
    err = cudaStreamSynchronize(sl.stream);
    return (err == cudaSuccess) ? 0 : static_cast<int>(err);
}

/* Kernel 11: Full Batched Multi-Channel GPU MeasureGranularity (resample + disk_open + 16-step spectrum) */
int gpu_granularity_full_batch_f32(
    int slot_id,
    const float *h_imgs_full, /* (C, H, W) contiguous float32 */
    int32_t C,
    int32_t H,
    int32_t W,
    double subsample_size,
    double image_sample_size,
    int32_t radius,
    const int32_t *h_dx_table,
    int32_t ng,
    int32_t total_obj,
    int32_t total_nnz,
    const int32_t *h_indptr,
    const int32_t *h_indices,
    const double *h_csr_data,
    const int32_t *h_areas,
    double *h_out_start_means, /* (C,) */
    double *h_out_img_means,   /* (ng, C) */
    double *h_out_obj_means    /* (ng, C, total_obj) */
) {
    if (C <= 0 || C > 16 || H <= 0 || W <= 0 || ng <= 0) return -1;
    if (slot_id < 0 || slot_id >= MAX_GPU_SLOTS || !g_slots[slot_id].initialized) return -1;
    cudaSetDevice(0);
    GpuSlot &sl = g_slots[slot_id];

    int32_t sub_h = (subsample_size < 1.0) ? static_cast<int32_t>(ceil(static_cast<double>(H) * subsample_size)) : H;
    int32_t sub_w = (subsample_size < 1.0) ? static_cast<int32_t>(ceil(static_cast<double>(W) * subsample_size)) : W;
    double new_h_f = (subsample_size < 1.0) ? (static_cast<double>(H) * subsample_size) : static_cast<double>(H);
    double new_w_f = (subsample_size < 1.0) ? (static_cast<double>(W) * subsample_size) : static_cast<double>(W);
    int32_t back_h = (image_sample_size < 1.0) ? static_cast<int32_t>(ceil(new_h_f * image_sample_size)) : sub_h;
    int32_t back_w = (image_sample_size < 1.0) ? static_cast<int32_t>(ceil(new_w_f * image_sample_size)) : sub_w;
    double back_h_f = (image_sample_size < 1.0) ? (new_h_f * image_sample_size) : new_h_f;
    double back_w_f = (image_sample_size < 1.0) ? (new_w_f * image_sample_size) : new_w_f;

    size_t n_full = static_cast<size_t>(C) * static_cast<size_t>(H) * static_cast<size_t>(W);
    size_t n_sub_1 = static_cast<size_t>(sub_h) * static_cast<size_t>(sub_w);
    size_t n_sub = static_cast<size_t>(C) * n_sub_1;
    size_t n_back = static_cast<size_t>(C) * static_cast<size_t>(back_h) * static_cast<size_t>(back_w);
    size_t dx_len = static_cast<size_t>(2 * radius + 1);

    /* Device float32 pool:
     *   d_f32_a: full_imgs (n_full) [reused as tmp after downsample]
     *   d_f32_b: 6 * n_sub + 2 * n_back:
     *            [0]: d_mask_img (n_sub)
     *            [1]: d_mask_T   (n_sub)
     *            [2]: d_ero      (n_sub)
     *            [3]: d_ero_next (n_sub)
     *            [4]: d_rec      (n_sub)
     *            [5]: d_rec_T    (n_sub)
     *            [6]: d_back_a   (n_back)
     *            [7]: d_back_b   (n_back)
     */
    int rc = ensure_dev_buf(&sl.d_f32_a, &sl.cap_f32_a, n_full > n_sub ? n_full : n_sub); if (rc) return rc;
    rc = ensure_dev_buf(&sl.d_f32_b, &sl.cap_f32_b, 6 * n_sub + 2 * n_back); if (rc) return rc;

    size_t out_sums_sz = static_cast<size_t>(ng + 1) * static_cast<size_t>(C);
    size_t out_obj_sz = static_cast<size_t>(ng) * static_cast<size_t>(C) * static_cast<size_t>(total_obj > 0 ? total_obj : 1);
    rc = ensure_dev_buf(&sl.d_f64_g, &sl.cap_f64_g, static_cast<size_t>(total_nnz > 0 ? total_nnz : 1)); if (rc) return rc;
    rc = ensure_dev_buf(&sl.d_f64_h, &sl.cap_f64_h, out_sums_sz + out_obj_sz); if (rc) return rc;

    rc = ensure_dev_buf(&sl.d_i32_a, &sl.cap_i32_a, static_cast<size_t>(total_obj + 1)); if (rc) return rc;
    rc = ensure_dev_buf(&sl.d_i32_b, &sl.cap_i32_b, static_cast<size_t>(total_nnz > 0 ? total_nnz : 1)); if (rc) return rc;
    rc = ensure_dev_buf(&sl.d_i32_c, &sl.cap_i32_c, static_cast<size_t>(total_obj > 0 ? total_obj : 1)); if (rc) return rc;
    rc = ensure_dev_buf(&sl.d_i32_d, &sl.cap_i32_d, dx_len + 64); if (rc) return rc; /* dx_table | done[16] | chg[16] */

    float *d_mask_img = sl.d_f32_b;
    float *d_mask_T   = sl.d_f32_b + n_sub;
    float *d_ero      = sl.d_f32_b + 2 * n_sub;
    float *d_ero_next = sl.d_f32_b + 3 * n_sub;
    float *d_rec      = sl.d_f32_b + 4 * n_sub;
    float *d_rec_T    = sl.d_f32_b + 5 * n_sub;
    float *d_back_a   = sl.d_f32_b + 6 * n_sub;
    float *d_back_b   = d_back_a + n_back;

    int32_t *d_dx   = sl.d_i32_d;
    int32_t *d_done = sl.d_i32_d + dx_len;
    int32_t *d_chg  = d_done + 16;

    cudaError_t err;
    err = cudaMemcpyAsync(sl.d_f32_a, h_imgs_full, n_full * sizeof(float), cudaMemcpyHostToDevice, sl.stream); if (err) return err;
    err = cudaMemcpyAsync(d_dx, h_dx_table, dx_len * sizeof(int32_t), cudaMemcpyHostToDevice, sl.stream); if (err) return err;
    if (total_obj > 0) {
        err = cudaMemcpyAsync(sl.d_i32_a, h_indptr, static_cast<size_t>(total_obj + 1) * sizeof(int32_t), cudaMemcpyHostToDevice, sl.stream); if (err) return err;
        err = cudaMemcpyAsync(sl.d_i32_c, h_areas, static_cast<size_t>(total_obj) * sizeof(int32_t), cudaMemcpyHostToDevice, sl.stream); if (err) return err;
        if (total_nnz > 0) {
            err = cudaMemcpyAsync(sl.d_i32_b, h_indices, static_cast<size_t>(total_nnz) * sizeof(int32_t), cudaMemcpyHostToDevice, sl.stream); if (err) return err;
            err = cudaMemcpyAsync(sl.d_f64_g, h_csr_data, static_cast<size_t>(total_nnz) * sizeof(double), cudaMemcpyHostToDevice, sl.stream); if (err) return err;
        }
    }
    err = cudaMemsetAsync(sl.d_f64_h, 0, out_sums_sz * sizeof(double), sl.stream); if (err) return err;

    dim3 b16(16, 16);
    /* Step 1: Downsample full -> sub (into d_ero temporarily as sub_raw) */
    if (subsample_size < 1.0) {
        dim3 g_sub((sub_w + 15) / 16, (sub_h + 15) / 16, C);
        k_bilinear_resample_batch_f32<<<g_sub, b16, 0, sl.stream>>>(
            sl.d_f32_a, d_ero, C, H, W, sub_h, sub_w, 1.0 / subsample_size, 1.0 / subsample_size
        );
    } else {
        err = cudaMemcpyAsync(d_ero, sl.d_f32_a, n_sub * sizeof(float), cudaMemcpyDeviceToDevice, sl.stream); if (err) return err;
    }

    /* Step 2: Downsample sub -> back (into d_back_a) */
    if (image_sample_size < 1.0) {
        dim3 g_back((back_w + 15) / 16, (back_h + 15) / 16, C);
        k_bilinear_resample_batch_f32<<<g_back, b16, 0, sl.stream>>>(
            d_ero, d_back_a, C, sub_h, sub_w, back_h, back_w, 1.0 / image_sample_size, 1.0 / image_sample_size
        );
    } else {
        err = cudaMemcpyAsync(d_back_a, d_ero, n_back * sizeof(float), cudaMemcpyDeviceToDevice, sl.stream); if (err) return err;
    }

    /* Step 3: Morphological opening disk(radius) on back (erosion -> d_back_b, dilation -> d_back_a) */
    dim3 g_back((back_w + 15) / 16, (back_h + 15) / 16, C);
    k_disk_rank_filter_batch_f32<<<g_back, b16, 0, sl.stream>>>(d_back_a, C, back_h, back_w, radius, d_dx, 0, d_back_b);
    k_disk_rank_filter_batch_f32<<<g_back, b16, 0, sl.stream>>>(d_back_b, C, back_h, back_w, radius, d_dx, 1, d_back_a);

    /* Step 4: Upsample back -> sub fused with pixels = max(sub_raw - back_up, 0) into d_mask_img */
    if (image_sample_size < 1.0) {
        dim3 g_sub((sub_w + 15) / 16, (sub_h + 15) / 16, C);
        double up_sy = (back_h_f - 1.0) / (new_h_f - 1.0);
        double up_sx = (back_w_f - 1.0) / (new_w_f - 1.0);
        k_bilinear_upsample_sub_clamp_batch_f32<<<g_sub, b16, 0, sl.stream>>>(
            d_ero, d_back_a, d_mask_img, C, back_h, back_w, sub_h, sub_w, up_sy, up_sx
        );
    } else {
        int blk_sc = 256;
        int grd_sc = static_cast<int>((n_sub + blk_sc - 1) / blk_sc);
        k_sub_clamp_batch_f32<<<grd_sc, blk_sc, 0, sl.stream>>>(d_ero, d_back_a, d_mask_img, static_cast<int64_t>(n_sub));
    }

    /* Initialize d_ero = d_mask_img, transpose d_mask_img -> d_mask_T ONCE, compute start_sums[C] */
    err = cudaMemcpyAsync(d_ero, d_mask_img, n_sub * sizeof(float), cudaMemcpyDeviceToDevice, sl.stream); if (err) return err;

    dim3 t_blk(32, 32);
    dim3 t_grd_hw((sub_w + 31) / 32, (sub_h + 31) / 32, C);
    dim3 t_grd_wh((sub_h + 31) / 32, (sub_w + 31) / 32, C);
    dim3 e_grd((sub_w + 15) / 16, (sub_h + 15) / 16, C);
    dim3 r32_blk(32, 16);
    dim3 r32_grd((sub_w + 31) / 32, (sub_h + 31) / 32, C);
    int c_blk = 32;
    dim3 c_grd_w((sub_w + c_blk - 1) / c_blk, C);
    dim3 c_grd_h((sub_h + c_blk - 1) / c_blk, C);
    int sum_gx = static_cast<int>((n_sub_1 + 255) / 256);
    if (sum_gx > 256) sum_gx = 256;
    dim3 sum_grd(sum_gx, C);

    k_transpose_batch_f32<<<t_grd_hw, t_blk, 0, sl.stream>>>(d_mask_img, d_mask_T, C, sub_h, sub_w, nullptr);

    double *d_start_sums = sl.d_f64_h;
    double *d_step_sums  = sl.d_f64_h + C;
    double *d_obj_means  = sl.d_f64_h + out_sums_sz;

    k_sum_batch_f32_to_f64<<<sum_grd, 256, 0, sl.stream>>>(d_mask_img, C, static_cast<int64_t>(n_sub_1), d_start_sums);

    /* Step 5: 16-step batched geodesic reconstruction (32x32 SRAM tile relax + coalesced sweeps, batched sync) */
    int32_t h_done[16];
    for (int32_t step = 0; step < ng; ++step) {
        k_erode_cross_batch_f32<<<e_grd, b16, 0, sl.stream>>>(d_ero, C, sub_h, sub_w, d_ero_next);
        float *tmp = d_ero; d_ero = d_ero_next; d_ero_next = tmp;

        err = cudaMemcpyAsync(d_rec, d_ero, n_sub * sizeof(float), cudaMemcpyDeviceToDevice, sl.stream); if (err) return err;
        for (int32_t c = 0; c < C; ++c) h_done[c] = 0;
        err = cudaMemsetAsync(d_done, 0, static_cast<size_t>(C) * sizeof(int32_t), sl.stream); if (err) return err;

        const int max_iters = 512;
        for (int iter = 0; iter < max_iters; ++iter) {
            k_tile32_relax_batch_f32<<<r32_grd, r32_blk, 0, sl.stream>>>(d_rec, d_mask_img, C, sub_h, sub_w, d_done, 20);
            k_col_sweep_batch_f32<<<c_grd_w, c_blk, 0, sl.stream>>>(d_rec, d_mask_img, C, sub_h, sub_w, d_done, nullptr);
            k_transpose_batch_f32<<<t_grd_hw, t_blk, 0, sl.stream>>>(d_rec, d_rec_T, C, sub_h, sub_w, d_done);
            err = cudaMemsetAsync(d_chg, 0, static_cast<size_t>(C) * sizeof(int32_t), sl.stream); if (err) return err;
            k_col_sweep_batch_f32<<<c_grd_h, c_blk, 0, sl.stream>>>(d_rec_T, d_mask_T, C, sub_w, sub_h, d_done, d_chg);

            err = cudaMemcpyAsync(sl.h_pinned_i32, d_chg, static_cast<size_t>(C) * sizeof(int32_t), cudaMemcpyDeviceToHost, sl.stream); if (err) return err;
            err = cudaStreamSynchronize(sl.stream); if (err) return err;

            int any_active = 0;
            int newly_done = 0;
            for (int32_t c = 0; c < C; ++c) {
                if (!h_done[c] && sl.h_pinned_i32[c] == 0) {
                    h_done[c] = 1;
                    newly_done = 1;
                }
                if (!h_done[c]) any_active = 1;
            }
            if (!any_active) break;
            if (newly_done) {
                err = cudaMemcpyAsync(d_done, h_done, static_cast<size_t>(C) * sizeof(int32_t), cudaMemcpyHostToDevice, sl.stream); if (err) return err;
            }
            k_transpose_batch_f32<<<t_grd_wh, t_blk, 0, sl.stream>>>(d_rec_T, d_rec, C, sub_w, sub_h, d_done);
        }

        k_sum_batch_f32_to_f64<<<sum_grd, 256, 0, sl.stream>>>(
            d_rec, C, static_cast<int64_t>(n_sub_1), d_step_sums + static_cast<size_t>(step) * static_cast<size_t>(C)
        );
        if (total_obj > 0) {
            int ob_blk = 128;
            dim3 ob_grd((total_obj + ob_blk - 1) / ob_blk, C);
            k_granularity_csr_matvec_batch_f32<<<ob_grd, ob_blk, 0, sl.stream>>>(
                C, total_obj, static_cast<int64_t>(n_sub_1),
                sl.d_i32_a, sl.d_i32_b, sl.d_f64_g, d_rec, sl.d_i32_c,
                d_obj_means + static_cast<size_t>(step) * static_cast<size_t>(C) * static_cast<size_t>(total_obj)
            );
        }
    }

    std::vector<double> h_sums(out_sums_sz);
    err = cudaMemcpyAsync(h_sums.data(), sl.d_f64_h, out_sums_sz * sizeof(double), cudaMemcpyDeviceToHost, sl.stream); if (err) return err;
    if (total_obj > 0) {
        err = cudaMemcpyAsync(
            h_out_obj_means, d_obj_means,
            static_cast<size_t>(ng) * static_cast<size_t>(C) * static_cast<size_t>(total_obj) * sizeof(double),
            cudaMemcpyDeviceToHost, sl.stream
        ); if (err) return err;
    }
    err = cudaStreamSynchronize(sl.stream);
    if (err != cudaSuccess) return static_cast<int>(err);

    double inv_n = 1.0 / static_cast<double>(n_sub_1);
    for (int32_t c = 0; c < C; ++c) {
        h_out_start_means[c] = h_sums[c] * inv_n;
    }
    for (int32_t step = 0; step < ng; ++step) {
        for (int32_t c = 0; c < C; ++c) {
            h_out_img_means[static_cast<size_t>(step) * C + c] = h_sums[static_cast<size_t>(step + 1) * C + c] * inv_n;
        }
    }
    return 0;
}

} /* extern "C" */
