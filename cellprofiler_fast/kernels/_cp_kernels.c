/* Exact C99 CPU acceleration kernels for CellProfiler 4.2.8.
 *
 * Compiled inside cellprofiler/cellprofiler:4.2.8 with:
 *   gcc -O3 -march=native -mno-avx512f -ffp-contract=off -fno-math-errno -shared -fPIC \
 *       -o _cp_kernels_cp428.so _cp_kernels.c -lm
 *
 * Notes:
 *   - -mno-avx512f avoids a GCC 7.5.0 (Ubuntu 18.04 container) AVX-512 auto-vectorization
 *     miscompilation on uint8_t max-reduction loops on Sapphire Rapids.
 *   - -ffp-contract=off preserves exact IEEE-754 rounding without FMA contraction so
 *     Zernike minimum-enclosing-circle boundary tests (r2 <= 1.0) match NumPy bit-exact.
 *   - Never uses -ffast-math so IEEE-754 NaN/Inf/sign semantics are strictly preserved.
 */
#include <inttypes.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#ifdef __AVX2__
#include <immintrin.h>
#endif

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

/* --------------------------------------------------------------------------
 * 1. MeasureColocalization: Costes orthogonal regression & masked Pearson
 * -------------------------------------------------------------------------- */

int costes_ortho_stats_f32(
    const float *fi,
    const float *si,
    int64_t n,
    double *out_stats /* [xvar, yvar, xmean, ymean, zvar, count] */
) {
    int64_t nz = 0;
    double sx = 0.0, sy = 0.0;
    for (int64_t k = 0; k < n; ++k) {
        float x = fi[k];
        float y = si[k];
        if ((x > 0.0f) || (y > 0.0f)) {
            sx += (double)x;
            sy += (double)y;
            ++nz;
        }
    }
    if (nz <= 1) {
        out_stats[0] = NAN;
        out_stats[1] = NAN;
        out_stats[2] = (nz == 1) ? sx : NAN;
        out_stats[3] = (nz == 1) ? sy : NAN;
        out_stats[4] = NAN;
        out_stats[5] = (double)nz;
        return 0;
    }
    double mx = sx / (double)nz;
    double my = sy / (double)nz;
    double mz = mx + my;
    double sxx = 0.0, syy = 0.0, szz = 0.0;
    for (int64_t k = 0; k < n; ++k) {
        float x = fi[k];
        float y = si[k];
        if ((x > 0.0f) || (y > 0.0f)) {
            double dx = (double)x - mx;
            double dy = (double)y - my;
            double dz = ((double)x + (double)y) - mz;
            sxx += dx * dx;
            syy += dy * dy;
            szz += dz * dz;
        }
    }
    double denom = (double)(nz - 1);
    out_stats[0] = sxx / denom;
    out_stats[1] = syy / denom;
    out_stats[2] = mx;
    out_stats[3] = my;
    out_stats[4] = szz / denom;
    out_stats[5] = (double)nz;
    return 1;
}

int costes_ortho_stats_f64(
    const double *fi,
    const double *si,
    int64_t n,
    double *out_stats
) {
    int64_t nz = 0;
    double sx = 0.0, sy = 0.0;
    for (int64_t k = 0; k < n; ++k) {
        double x = fi[k];
        double y = si[k];
        if ((x > 0.0) || (y > 0.0)) {
            sx += x;
            sy += y;
            ++nz;
        }
    }
    if (nz <= 1) {
        out_stats[0] = NAN;
        out_stats[1] = NAN;
        out_stats[2] = (nz == 1) ? sx : NAN;
        out_stats[3] = (nz == 1) ? sy : NAN;
        out_stats[4] = NAN;
        out_stats[5] = (double)nz;
        return 0;
    }
    double mx = sx / (double)nz;
    double my = sy / (double)nz;
    double mz = mx + my;
    double sxx = 0.0, syy = 0.0, szz = 0.0;
    for (int64_t k = 0; k < n; ++k) {
        double x = fi[k];
        double y = si[k];
        if ((x > 0.0) || (y > 0.0)) {
            double dx = x - mx;
            double dy = y - my;
            double dz = (x + y) - mz;
            sxx += dx * dx;
            syy += dy * dy;
            szz += dz * dz;
        }
    }
    double denom = (double)(nz - 1);
    out_stats[0] = sxx / denom;
    out_stats[1] = syy / denom;
    out_stats[2] = mx;
    out_stats[3] = my;
    out_stats[4] = szz / denom;
    out_stats[5] = (double)nz;
    return 1;
}

void costes_masked_pearson_f32(
    const float *fi,
    const float *si,
    int64_t n,
    double thr_fi,
    double thr_si,
    double mx0,
    double my0,
    int64_t *out_count,
    double *out_r
) {
    int64_t cnt = 0;
    double sx = 0.0, sy = 0.0, sxx = 0.0, syy = 0.0, sxy = 0.0;
    /* Match NumPy 1.24 float32_array < float64_scalar comparison semantics */
    float t_fi = (float)thr_fi;
    float t_si = (float)thr_si;
    for (int64_t k = 0; k < n; ++k) {
        float xf = fi[k];
        float yf = si[k];
        if ((xf < t_fi) || (yf < t_si)) {
            double dx = (double)xf - mx0;
            double dy = (double)yf - my0;
            sx += dx;
            sy += dy;
            sxx += dx * dx;
            syy += dy * dy;
            sxy += dx * dy;
            ++cnt;
        }
    }
    *out_count = cnt;
    if (cnt <= 2) {
        *out_r = NAN;
        return;
    }
    double inv_n = 1.0 / (double)cnt;
    double vx = sxx - sx * sx * inv_n;
    double vy = syy - sy * sy * inv_n;
    double cov = sxy - sx * sy * inv_n;
    if (vx <= 0.0 || vy <= 0.0) {
        *out_r = NAN;
        return;
    }
    *out_r = cov / sqrt(vx * vy);
}

void costes_masked_pearson_f64(
    const double *fi,
    const double *si,
    int64_t n,
    double thr_fi,
    double thr_si,
    double mx0,
    double my0,
    int64_t *out_count,
    double *out_r
) {
    int64_t cnt = 0;
    double sx = 0.0, sy = 0.0, sxx = 0.0, syy = 0.0, sxy = 0.0;
    for (int64_t k = 0; k < n; ++k) {
        double x = fi[k];
        double y = si[k];
        if ((x < thr_fi) || (y < thr_si)) {
            double dx = x - mx0;
            double dy = y - my0;
            sx += dx;
            sy += dy;
            sxx += dx * dx;
            syy += dy * dy;
            sxy += dx * dy;
            ++cnt;
        }
    }
    *out_count = cnt;
    if (cnt <= 2) {
        *out_r = NAN;
        return;
    }
    double inv_n = 1.0 / (double)cnt;
    double vx = sxx - sx * sx * inv_n;
    double vy = syy - sy * sy * inv_n;
    double cov = sxy - sx * sy * inv_n;
    if (vx <= 0.0 || vy <= 0.0) {
        *out_r = NAN;
        return;
    }
    *out_r = cov / sqrt(vx * vy);
}

/* --------------------------------------------------------------------------
 * 2. MeasureColocalization: RWC exact O(N) stable LSD Radix Sort dense ranks
 * -------------------------------------------------------------------------- */

static inline uint32_t f32_to_sortable_u32(float v) {
    uint32_t u;
    memcpy(&u, &v, sizeof(uint32_t));
    if (u == 0x80000000u) u = 0u; /* normalize -0.0f -> +0.0f */
    uint32_t mask = (u & 0x80000000u) ? 0xFFFFFFFFu : 0x80000000u;
    return u ^ mask;
}

static inline uint64_t f64_to_sortable_u64(double v) {
    uint64_t u;
    memcpy(&u, &v, sizeof(uint64_t));
    if (u == 0x8000000000000000ULL) u = 0ULL;
    uint64_t mask = (u & 0x8000000000000000ULL) ? 0xFFFFFFFFFFFFFFFFULL : 0x8000000000000000ULL;
    return u ^ mask;
}

/* Returns 0 on success, -1 if any NaN detected (caller falls back to np.lexsort), -2 on OOM. */
int rwc_dense_ranks_f32(
    const float *vals,
    int64_t n,
    int32_t *out_ranks,
    int32_t *out_max_rank
) {
    if (n <= 0) {
        *out_max_rank = 0;
        return 0;
    }
    /* (key << 32 | index), three stable 11-bit passes; ranks depend only on the key order */
    uint64_t *a = (uint64_t *)malloc((size_t)n * sizeof(uint64_t));
    uint64_t *b = (uint64_t *)malloc((size_t)n * sizeof(uint64_t));
    if (!a || !b) { free(a); free(b); return -2; }
    uint32_t hist[3][2048];
    memset(hist, 0, sizeof(hist));
    for (int64_t i = 0; i < n; ++i) {
        float v = vals[i];
        if (isnan(v)) { free(a); free(b); return -1; }
        uint32_t k = f32_to_sortable_u32(v);
        a[i] = ((uint64_t)k << 32) | (uint32_t)i;
        hist[0][k & 2047u]++;
        hist[1][(k >> 11) & 2047u]++;
        hist[2][k >> 22]++;
    }
    uint64_t *src = a, *dst = b;
    for (int pass = 0; pass < 3; ++pass) {
        int shift = 32 + pass * 11;
        uint32_t *h = hist[pass];
        if (h[(src[0] >> shift) & 2047u] == (uint32_t)n) continue;
        uint32_t acc = 0;
        for (int d = 0; d < 2048; ++d) { uint32_t c = h[d]; h[d] = acc; acc += c; }
        for (int64_t i = 0; i < n; ++i) {
            uint64_t e = src[i];
            dst[h[(e >> shift) & 2047u]++] = e;
        }
        uint64_t *t = src; src = dst; dst = t;
    }
    int32_t rank = 0;
    uint32_t prev = (uint32_t)(src[0] >> 32);
    for (int64_t t = 0; t < n; ++t) {
        uint32_t cur = (uint32_t)(src[t] >> 32);
        rank += (cur != prev);
        prev = cur;
        out_ranks[(uint32_t)src[t]] = rank;
    }
    *out_max_rank = rank;
    free(a); free(b);
    return 0;
}

int rwc_dense_ranks_f64(
    const double *vals,
    int64_t n,
    int32_t *out_ranks,
    int32_t *out_max_rank
) {
    if (n <= 0) {
        *out_max_rank = 0;
        return 0;
    }
    uint64_t *keys_a = (uint64_t *)malloc((size_t)n * sizeof(uint64_t));
    uint64_t *keys_b = (uint64_t *)malloc((size_t)n * sizeof(uint64_t));
    int32_t *idx_a = (int32_t *)malloc((size_t)n * sizeof(int32_t));
    int32_t *idx_b = (int32_t *)malloc((size_t)n * sizeof(int32_t));
    if (!keys_a || !keys_b || !idx_a || !idx_b) {
        free(keys_a); free(keys_b); free(idx_a); free(idx_b);
        return -2;
    }
    int has_nan = 0;
    for (int64_t i = 0; i < n; ++i) {
        double v = vals[i];
        if (isnan(v)) {
            has_nan = 1;
            break;
        }
        keys_a[i] = f64_to_sortable_u64(v);
        idx_a[i] = (int32_t)i;
    }
    if (has_nan) {
        free(keys_a); free(keys_b); free(idx_a); free(idx_b);
        return -1;
    }

    uint32_t hist[8][256];
    memset(hist, 0, sizeof(hist));
    for (int64_t i = 0; i < n; ++i) {
        uint64_t k = keys_a[i];
        for (int p = 0; p < 8; ++p) {
            hist[p][(k >> (p * 8)) & 0xFFu]++;
        }
    }

    uint64_t *src_k = keys_a, *dst_k = keys_b;
    int32_t *src_i = idx_a, *dst_i = idx_b;
    for (int pass = 0; pass < 8; ++pass) {
        int shift = pass * 8;
        int skip = 0;
        for (int b = 0; b < 256; ++b) {
            if (hist[pass][b] == (uint32_t)n) {
                skip = 1;
                break;
            }
        }
        if (skip) continue;
        uint32_t offsets[256];
        uint32_t acc = 0;
        for (int b = 0; b < 256; ++b) {
            offsets[b] = acc;
            acc += hist[pass][b];
        }
        for (int64_t i = 0; i < n; ++i) {
            uint64_t k = src_k[i];
            uint32_t bucket = (uint32_t)((k >> shift) & 0xFFu);
            uint32_t pos = offsets[bucket]++;
            dst_k[pos] = k;
            dst_i[pos] = src_i[i];
        }
        uint64_t *tk = src_k; src_k = dst_k; dst_k = tk;
        int32_t *ti = src_i; src_i = dst_i; dst_i = ti;
    }

    int32_t rank = 0;
    out_ranks[src_i[0]] = 0;
    uint64_t prev = src_k[0];
    for (int64_t t = 1; t < n; ++t) {
        uint64_t cur = src_k[t];
        if (cur != prev) {
            ++rank;
            prev = cur;
        }
        out_ranks[src_i[t]] = rank;
    }
    *out_max_rank = rank;

    free(keys_a); free(keys_b); free(idx_a); free(idx_b);
    return 0;
}

/* --------------------------------------------------------------------------
 * 3. MeasureColocalization: Fused per-object metrics (Corr, Manders, RWC,
 *    Overlap/K1/K2, Costes) in 2 linear passes with zero temporary copies.
 * -------------------------------------------------------------------------- */

#define DEFINE_COLOC_PAIR_OBJECTS(SUFFIX, T)                                   \
int coloc_pair_objects_##SUFFIX(                                               \
    const T *first_px,                                                         \
    const T *second_px,                                                        \
    const int32_t *labels,                                                     \
    int64_t n_pix,                                                             \
    int32_t n_obj,                                                             \
    double thr_pct,                                                            \
    int do_corr,                                                               \
    int do_manders,                                                            \
    int do_rwc,                                                                \
    int do_overlap,                                                            \
    int do_costes,                                                             \
    const int32_t *rank1,                                                      \
    const int32_t *rank2,                                                      \
    int32_t R_rwc,                                                             \
    double thr_fi_c,                                                           \
    double thr_si_c,                                                           \
    double *out_corr,                                                          \
    double *out_m1,                                                            \
    double *out_m2,                                                            \
    double *out_rwc1,                                                          \
    double *out_rwc2,                                                          \
    double *out_overlap,                                                       \
    double *out_k1,                                                            \
    double *out_k2,                                                            \
    double *out_c1,                                                            \
    double *out_c2                                                             \
) {                                                                            \
    if (n_obj <= 0) return 0;                                                  \
    int need_thr = (do_manders || do_rwc || do_overlap);                       \
    int64_t *cnt = (int64_t *)calloc((size_t)n_obj, sizeof(int64_t));          \
    double *sum1 = (double *)calloc((size_t)n_obj, sizeof(double));            \
    double *sum2 = (double *)calloc((size_t)n_obj, sizeof(double));            \
    T *max1 = (T *)malloc((size_t)n_obj * sizeof(T));                          \
    T *max2 = (T *)malloc((size_t)n_obj * sizeof(T));                          \
    double *ss1 = (double *)calloc((size_t)n_obj, sizeof(double));             \
    double *ss2 = (double *)calloc((size_t)n_obj, sizeof(double));             \
    double *s12 = (double *)calloc((size_t)n_obj, sizeof(double));             \
    double *tot_f = (double *)calloc((size_t)n_obj, sizeof(double));           \
    double *tot_s = (double *)calloc((size_t)n_obj, sizeof(double));           \
    double *sum_f_ct = (double *)calloc((size_t)n_obj, sizeof(double));        \
    double *sum_s_ct = (double *)calloc((size_t)n_obj, sizeof(double));        \
    double *rwc_f = (double *)calloc((size_t)n_obj, sizeof(double));           \
    double *rwc_s = (double *)calloc((size_t)n_obj, sizeof(double));           \
    double *ov_ff = (double *)calloc((size_t)n_obj, sizeof(double));           \
    double *ov_ss = (double *)calloc((size_t)n_obj, sizeof(double));           \
    double *ov_fs = (double *)calloc((size_t)n_obj, sizeof(double));           \
    double *tot_f_c = (double *)calloc((size_t)n_obj, sizeof(double));         \
    double *tot_s_c = (double *)calloc((size_t)n_obj, sizeof(double));         \
    double *sum_f_cc = (double *)calloc((size_t)n_obj, sizeof(double));        \
    double *sum_s_cc = (double *)calloc((size_t)n_obj, sizeof(double));        \
    if (!cnt || !sum1 || !sum2 || !max1 || !max2 || !ss1 || !ss2 || !s12 ||    \
        !tot_f || !tot_s || !sum_f_ct || !sum_s_ct || !rwc_f || !rwc_s ||      \
        !ov_ff || !ov_ss || !ov_fs || !tot_f_c || !tot_s_c || !sum_f_cc ||     \
        !sum_s_cc) {                                                           \
        free(cnt); free(sum1); free(sum2); free(max1); free(max2);             \
        free(ss1); free(ss2); free(s12); free(tot_f); free(tot_s);             \
        free(sum_f_ct); free(sum_s_ct); free(rwc_f); free(rwc_s);              \
        free(ov_ff); free(ov_ss); free(ov_fs); free(tot_f_c); free(tot_s_c);   \
        free(sum_f_cc); free(sum_s_cc);                                        \
        return -1;                                                             \
    }                                                                          \
    for (int32_t l = 0; l < n_obj; ++l) {                                      \
        max1[l] = (T)(-INFINITY);                                              \
        max2[l] = (T)(-INFINITY);                                              \
    }                                                                          \
    /* Pass 1: count, mean, max per object. Pixels come in raster order, so equal labels form\
     * runs: accumulate a run in locals (same additions, same order), then store. */\
    for (int64_t k = 0; k < n_pix;) {                                          \
        int32_t lb = labels[k];                                                \
        int64_t ke = k + 1;                                                    \
        while (ke < n_pix && labels[ke] == lb) ++ke;                           \
        int32_t l = lb - 1;                                                    \
        if (l < 0 || l >= n_obj) { k = ke; continue; }                         \
        double a1 = sum1[l], a2 = sum2[l];                                     \
        T m1 = max1[l], m2 = max2[l];                                          \
        cnt[l] += ke - k;                                                      \
        for (; k < ke; ++k) {                                                  \
            T raw1 = first_px[k];                                              \
            T raw2 = second_px[k];                                             \
            a1 += (double)raw1;                                                \
            a2 += (double)raw2;                                                \
            m1 = (raw1 > m1) ? raw1 : m1;                                      \
            m2 = (raw2 > m2) ? raw2 : m2;                                      \
        }                                                                      \
        sum1[l] = a1; sum2[l] = a2;                                            \
        max1[l] = m1; max2[l] = m2;                                            \
    }                                                                          \
    /* Match NumPy 1.24 (thr/100) * scipy.ndimage.maximum(px) native dtype */  \
    T thr_frac_t = (T)(thr_pct / 100.0);                                       \
    for (int32_t l = 0; l < n_obj; ++l) {                                      \
        if (cnt[l] > 0) {                                                      \
            sum1[l] /= (double)cnt[l];                                         \
            sum2[l] /= (double)cnt[l];                                         \
            max1[l] = (T)(max1[l] * thr_frac_t); /* reuse max1 as tff */       \
            max2[l] = (T)(max2[l] * thr_frac_t); /* reuse max2 as tss */       \
        } else {                                                               \
            sum1[l] = 0.0;                                                     \
            sum2[l] = 0.0;                                                     \
            max1[l] = (T)0;                                                    \
            max2[l] = (T)0;                                                    \
        }                                                                      \
    }                                                                          \
    /* Pass 2: all sums in one sequential sweep */                             \
    int any_ct = 0;                                                            \
    int any_fi_gt = 0, any_si_gt = 0, any_comb_c = 0;                          \
    double inv_R = (R_rwc > 0) ? (1.0 / (double)R_rwc) : 0.0;                  \
    /* Match NumPy 1.24 native-dtype scalar comparison semantics */            \
    const T t_fi_c = (T)thr_fi_c;                                              \
    const T t_si_c = (T)thr_si_c;                                              \
    /* Below-threshold pixels add +0.0, which leaves a running sum that starts at +0.0 unchanged,\
     * so every conditional sum becomes a branch-free select. */               \
    for (int64_t k = 0; k < n_pix;) {                                          \
        int32_t lb = labels[k];                                                \
        int64_t ks = k, ke = k + 1;                                            \
        while (ke < n_pix && labels[ke] == lb) ++ke;                           \
        k = ke;                                                                \
        int32_t l = lb - 1;                                                    \
        if (l < 0 || l >= n_obj) continue;                                     \
        if (do_corr) {                                                         \
            double u1 = sum1[l], u2 = sum2[l], q1 = ss1[l], q2 = ss2[l], q12 = s12[l];\
            for (int64_t i = ks; i < ke; ++i) {                                \
                double d1 = (double)first_px[i] - u1;                          \
                double d2 = (double)second_px[i] - u2;                         \
                q1 += d1 * d1;                                                 \
                q2 += d2 * d2;                                                 \
                q12 += d1 * d2;                                                \
            }                                                                  \
            ss1[l] = q1; ss2[l] = q2; s12[l] = q12;                            \
        }                                                                      \
        if (need_thr) {                                                        \
            const T h1 = max1[l], h2 = max2[l];                                \
            double t1 = tot_f[l], t2 = tot_s[l], c1 = sum_f_ct[l], c2 = sum_s_ct[l];\
            double o11 = ov_ff[l], o22 = ov_ss[l], o12 = ov_fs[l];             \
            double w1 = rwc_f[l], w2 = rwc_s[l];                               \
            for (int64_t i = ks; i < ke; ++i) {                                \
                T raw1 = first_px[i];                                          \
                T raw2 = second_px[i];                                         \
                double v1 = (double)raw1, v2 = (double)raw2;                   \
                int a_ge = (raw1 >= h1), b_ge = (raw2 >= h2), both = a_ge & b_ge;\
                t1 += a_ge ? v1 : 0.0;                                         \
                t2 += b_ge ? v2 : 0.0;                                         \
                double g1 = both ? v1 : 0.0, g2 = both ? v2 : 0.0;             \
                any_ct |= both;                                                \
                c1 += g1;                                                      \
                c2 += g2;                                                      \
                o11 += g1 * g1;                                                \
                o22 += g2 * g2;                                                \
                o12 += g1 * g2;                                                \
                if (do_rwc) {                                                  \
                    int32_t d_rank = rank1[i] - rank2[i];                      \
                    d_rank = (d_rank < 0) ? -d_rank : d_rank;                  \
                    double w = (double)(R_rwc - d_rank) * inv_R;               \
                    w1 += g1 * w;                                              \
                    w2 += g2 * w;                                              \
                }                                                              \
            }                                                                  \
            tot_f[l] = t1; tot_s[l] = t2; sum_f_ct[l] = c1; sum_s_ct[l] = c2;  \
            ov_ff[l] = o11; ov_ss[l] = o22; ov_fs[l] = o12;                    \
            rwc_f[l] = w1; rwc_s[l] = w2;                                      \
        }                                                                      \
        if (do_costes) {                                                       \
            double t1 = tot_f_c[l], t2 = tot_s_c[l], c1 = sum_f_cc[l], c2 = sum_s_cc[l];\
            for (int64_t i = ks; i < ke; ++i) {                                \
                T raw1 = first_px[i];                                          \
                T raw2 = second_px[i];                                         \
                double v1 = (double)raw1, v2 = (double)raw2;                   \
                int f_gt = (raw1 > t_fi_c), s_gt = (raw2 > t_si_c), both = f_gt & s_gt;\
                any_fi_gt |= f_gt;                                             \
                any_si_gt |= s_gt;                                             \
                any_comb_c |= both;                                            \
                t1 += (raw1 >= t_fi_c) ? v1 : 0.0;                             \
                t2 += (raw2 >= t_si_c) ? v2 : 0.0;                             \
                c1 += both ? v1 : 0.0;                                         \
                c2 += both ? v2 : 0.0;                                         \
            }                                                                  \
            tot_f_c[l] = t1; tot_s_c[l] = t2; sum_f_cc[l] = c1; sum_s_cc[l] = c2;\
        }                                                                      \
    }                                                                          \
    /* Finalize per-object results matching CP 4.2.8 exact semantics */        \
    for (int32_t l = 0; l < n_obj; ++l) {                                      \
        if (do_corr) {                                                         \
            if (cnt[l] == 0) {                                                 \
                out_corr[l] = NAN;                                             \
            } else {                                                           \
                double denom = sqrt(ss1[l]) * sqrt(ss2[l]);                    \
                out_corr[l] = s12[l] / denom;                                  \
            }                                                                  \
        }                                                                      \
        if (do_manders) {                                                      \
            if (any_ct) {                                                      \
                out_m1[l] = sum_f_ct[l] / tot_f[l];                            \
                out_m2[l] = sum_s_ct[l] / tot_s[l];                            \
            } else {                                                           \
                out_m1[l] = 0.0;                                               \
                out_m2[l] = 0.0;                                               \
            }                                                                  \
        }                                                                      \
        if (do_rwc) {                                                          \
            if (any_ct) {                                                      \
                out_rwc1[l] = rwc_f[l] / tot_f[l];                             \
                out_rwc2[l] = rwc_s[l] / tot_s[l];                             \
            } else {                                                           \
                out_rwc1[l] = 0.0;                                             \
                out_rwc2[l] = 0.0;                                             \
            }                                                                  \
        }                                                                      \
        if (do_overlap) {                                                      \
            if (any_ct) {                                                      \
                double pdt = sqrt(ov_ff[l] * ov_ss[l]);                        \
                out_overlap[l] = ov_fs[l] / pdt;                               \
                out_k1[l] = ov_fs[l] / ov_ff[l];                               \
                out_k2[l] = ov_fs[l] / ov_ss[l];                               \
            } else {                                                           \
                out_overlap[l] = 0.0;                                          \
                out_k1[l] = 0.0;                                               \
                out_k2[l] = 0.0;                                               \
            }                                                                  \
        }                                                                      \
        if (do_costes) {                                                       \
            if (any_comb_c) {                                                  \
                double tf = any_fi_gt ? tot_f_c[l] : 0.0;                      \
                double ts = any_si_gt ? tot_s_c[l] : 0.0;                      \
                out_c1[l] = sum_f_cc[l] / tf;                                  \
                out_c2[l] = sum_s_cc[l] / ts;                                  \
            } else {                                                           \
                out_c1[l] = 0.0;                                               \
                out_c2[l] = 0.0;                                               \
            }                                                                  \
        }                                                                      \
    }                                                                          \
    free(cnt); free(sum1); free(sum2); free(max1); free(max2);                 \
    free(ss1); free(ss2); free(s12); free(tot_f); free(tot_s);                 \
    free(sum_f_ct); free(sum_s_ct); free(rwc_f); free(rwc_s);                  \
    free(ov_ff); free(ov_ss); free(ov_fs); free(tot_f_c); free(tot_s_c);       \
    free(sum_f_cc); free(sum_s_cc);                                            \
    return 0;                                                                  \
}

DEFINE_COLOC_PAIR_OBJECTS(f32, float)
DEFINE_COLOC_PAIR_OBJECTS(f64, double)

/* --------------------------------------------------------------------------
 * 4. MeasureGranularity: Exact CSR bilinear upsample + per-object mean,
 *    plus exact 4-connected disk(1) erosion & Vincent hybrid reconstruction.
 * -------------------------------------------------------------------------- */

/* Builds exact sparse CSR operator W (shape n_obj x (rec_h * rec_w)) matching:
 *   i = row * (new_h_f - 1.0) / (H - 1.0)
 *   j = col * (new_w_f - 1.0) / (W - 1.0)
 *   rec_full = scipy.ndimage.map_coordinates(rec_sub, (i, j), order=1)
 *   means = scipy.ndimage.mean(rec_full, labels, 1..n_obj)
 *
 * Call once with out_indices == NULL to get exact nnz into *out_nnz,
 * then allocate out_indices[nnz], out_data[nnz] and call again to populate.
 */
int granularity_build_csr(
    const int32_t *labels,
    int32_t H,
    int32_t W,
    int32_t rec_h,
    int32_t rec_w,
    double new_h_f,
    double new_w_f,
    int32_t n_obj,
    int32_t *out_indptr,  /* length n_obj + 1 */
    int32_t *out_indices, /* NULL on sizing pass, else length nnz */
    double *out_data,     /* NULL on sizing pass, else length nnz */
    int64_t *out_nnz
) {
    if (n_obj <= 0) {
        if (out_indptr) out_indptr[0] = 0;
        *out_nnz = 0;
        return 0;
    }
    int64_t n_sub = (int64_t)rec_h * (int64_t)rec_w;
    int64_t n_pix = (int64_t)H * (int64_t)W;

    /* Precompute 1D bilinear indices and weights for rows and cols */
    int32_t *ry0 = (int32_t *)malloc((size_t)H * sizeof(int32_t));
    int32_t *ry1 = (int32_t *)malloc((size_t)H * sizeof(int32_t));
    double *wy0 = (double *)malloc((size_t)H * sizeof(double));
    double *wy1 = (double *)malloc((size_t)H * sizeof(double));
    int32_t *cx0 = (int32_t *)malloc((size_t)W * sizeof(int32_t));
    int32_t *cx1 = (int32_t *)malloc((size_t)W * sizeof(int32_t));
    double *wx0 = (double *)malloc((size_t)W * sizeof(double));
    double *wx1 = (double *)malloc((size_t)W * sizeof(double));

    int64_t *obj_cnt = (int64_t *)calloc((size_t)n_obj, sizeof(int64_t));
    int64_t *obj_off = (int64_t *)malloc((size_t)(n_obj + 1) * sizeof(int64_t));
    if (!ry0 || !ry1 || !wy0 || !wy1 || !cx0 || !cx1 || !wx0 || !wx1 || !obj_cnt || !obj_off) {
        free(ry0); free(ry1); free(wy0); free(wy1);
        free(cx0); free(cx1); free(wx0); free(wx1);
        free(obj_cnt); free(obj_off);
        return -1;
    }

    double scale_y = (H > 1) ? ((new_h_f - 1.0) / (double)(H - 1)) : 0.0;
    double scale_x = (W > 1) ? ((new_w_f - 1.0) / (double)(W - 1)) : 0.0;

    for (int32_t r = 0; r < H; ++r) {
        double fi = (double)r * scale_y;
        if (fi < 0.0 || fi > (double)(rec_h - 1)) {
            ry0[r] = -1; ry1[r] = -1; wy0[r] = 0.0; wy1[r] = 0.0;
        } else if (rec_h == 1) {
            ry0[r] = 0; ry1[r] = 0; wy0[r] = 1.0; wy1[r] = 0.0;
        } else {
            int32_t i0 = (int32_t)floor(fi);
            double di = fi - (double)i0;
            if (i0 >= rec_h - 1) {
                i0 = rec_h - 2;
                di = 1.0;
            }
            ry0[r] = i0;
            ry1[r] = i0 + 1;
            wy0[r] = 1.0 - di;
            wy1[r] = di;
        }
    }
    for (int32_t c = 0; c < W; ++c) {
        double fj = (double)c * scale_x;
        if (fj < 0.0 || fj > (double)(rec_w - 1)) {
            cx0[c] = -1; cx1[c] = -1; wx0[c] = 0.0; wx1[c] = 0.0;
        } else if (rec_w == 1) {
            cx0[c] = 0; cx1[c] = 0; wx0[c] = 1.0; wx1[c] = 0.0;
        } else {
            int32_t j0 = (int32_t)floor(fj);
            double dj = fj - (double)j0;
            if (j0 >= rec_w - 1) {
                j0 = rec_w - 2;
                dj = 1.0;
            }
            cx0[c] = j0;
            cx1[c] = j0 + 1;
            wx0[c] = 1.0 - dj;
            wx1[c] = dj;
        }
    }

    int64_t total_fg = 0;
    for (int64_t k = 0; k < n_pix; ++k) {
        int32_t l = labels[k] - 1;
        if (l >= 0 && l < n_obj) {
            obj_cnt[l]++;
            total_fg++;
        }
    }
    obj_off[0] = 0;
    for (int32_t l = 0; l < n_obj; ++l) {
        obj_off[l + 1] = obj_off[l] + obj_cnt[l];
    }

    int32_t *px_r = (int32_t *)malloc((size_t)(total_fg > 0 ? total_fg : 1) * sizeof(int32_t));
    int32_t *px_c = (int32_t *)malloc((size_t)(total_fg > 0 ? total_fg : 1) * sizeof(int32_t));
    int64_t *cur_off = (int64_t *)malloc((size_t)n_obj * sizeof(int64_t));
    double *acc = (double *)calloc((size_t)n_sub, sizeof(double));
    int32_t *stamp = (int32_t *)calloc((size_t)n_sub, sizeof(int32_t));
    int32_t *touched = (int32_t *)malloc((size_t)n_sub * sizeof(int32_t));
    if (!px_r || !px_c || !cur_off || !acc || !stamp || !touched) {
        free(ry0); free(ry1); free(wy0); free(wy1);
        free(cx0); free(cx1); free(wx0); free(wx1);
        free(obj_cnt); free(obj_off);
        free(px_r); free(px_c); free(cur_off); free(acc); free(stamp); free(touched);
        return -1;
    }

    memcpy(cur_off, obj_off, (size_t)n_obj * sizeof(int64_t));
    for (int32_t r = 0; r < H; ++r) {
        const int32_t *lrow = labels + (int64_t)r * W;
        for (int32_t c = 0; c < W; ++c) {
            int32_t l = lrow[c] - 1;
            if (l >= 0 && l < n_obj) {
                int64_t pos = cur_off[l]++;
                px_r[pos] = r;
                px_c[pos] = c;
            }
        }
    }

    int64_t nnz = 0;
    if (out_indptr) out_indptr[0] = 0;

    for (int32_t l = 0; l < n_obj; ++l) {
        int32_t mark = l + 1;
        int64_t start = obj_off[l];
        int64_t end = obj_off[l + 1];
        int32_t n_touch = 0;
        for (int64_t p = start; p < end; ++p) {
            int32_t r = px_r[p];
            int32_t c = px_c[p];
            int32_t i0 = ry0[r];
            int32_t j0 = cx0[c];
            if (i0 < 0 || j0 < 0) continue;
            int32_t i1 = ry1[r];
            int32_t j1 = cx1[c];
            double a0 = wy0[r], a1 = wy1[r];
            double b0 = wx0[c], b1 = wx1[c];
            int32_t idxs[4] = {
                i0 * rec_w + j0,
                i0 * rec_w + j1,
                i1 * rec_w + j0,
                i1 * rec_w + j1
            };
            double ws[4] = { a0 * b0, a0 * b1, a1 * b0, a1 * b1 };
            for (int q = 0; q < 4; ++q) {
                if (ws[q] == 0.0) continue;
                int32_t si = idxs[q];
                if (stamp[si] != mark) {
                    stamp[si] = mark;
                    acc[si] = ws[q];
                    touched[n_touch++] = si;
                } else {
                    acc[si] += ws[q];
                }
            }
        }
        if (out_indices && out_data && obj_cnt[l] > 0) {
            double inv_area = 1.0 / (double)obj_cnt[l];
            for (int32_t t = 0; t < n_touch; ++t) {
                int32_t si = touched[t];
                out_indices[nnz + t] = si;
                out_data[nnz + t] = acc[si] * inv_area;
            }
        }
        nnz += n_touch;
        if (out_indptr) out_indptr[l + 1] = (int32_t)nnz;
    }

    *out_nnz = nnz;
    free(ry0); free(ry1); free(wy0); free(wy1);
    free(cx0); free(cx1); free(wx0); free(wx1);
    free(obj_cnt); free(obj_off);
    free(px_r); free(px_c); free(cur_off); free(acc); free(stamp); free(touched);
    return 0;
}

void granularity_csr_matvec_f64(
    int32_t n_obj,
    const int32_t *indptr,
    const int32_t *indices,
    const double *data,
    const double *rec_flat,
    const int32_t *areas,
    double *out_means
) {
    for (int32_t l = 0; l < n_obj; ++l) {
        if (areas[l] <= 0) {
            out_means[l] = NAN;
            continue;
        }
        double s = 0.0;
        int32_t start = indptr[l];
        int32_t end = indptr[l + 1];
        for (int32_t k = start; k < end; ++k) {
            s += data[k] * rec_flat[indices[k]];
        }
        out_means[l] = s;
    }
}

void granularity_csr_matvec_f32(
    int32_t n_obj,
    const int32_t *indptr,
    const int32_t *indices,
    const double *data,
    const float *rec_flat,
    const int32_t *areas,
    double *out_means
) {
    for (int32_t l = 0; l < n_obj; ++l) {
        if (areas[l] <= 0) {
            out_means[l] = NAN;
            continue;
        }
        double s = 0.0;
        int32_t start = indptr[l];
        int32_t end = indptr[l + 1];
        for (int32_t k = start; k < end; ++k) {
            s += data[k] * (double)rec_flat[indices[k]];
        }
        out_means[l] = s;
    }
}

/* Exact 2D 4-connected (disk(1)) grayscale erosion matching skimage.morphology.erosion */
void morph_erode_cross_f64(
    const double *src,
    int32_t H,
    int32_t W,
    double *dst
) {
    for (int32_t r = 0; r < H; ++r) {
        int32_t r_up = (r > 0) ? (r - 1) : 0;
        int32_t r_dn = (r + 1 < H) ? (r + 1) : (H - 1);
        const double *row_c = src + (int64_t)r * W;
        const double *row_u = src + (int64_t)r_up * W;
        const double *row_d = src + (int64_t)r_dn * W;
        double *out = dst + (int64_t)r * W;
        for (int32_t c = 0; c < W; ++c) {
            double v = row_c[c];
            double vu = row_u[c];
            double vd = row_d[c];
            double vl = (c > 0) ? row_c[c - 1] : v;
            double vr = (c + 1 < W) ? row_c[c + 1] : v;
            if (vu < v) v = vu;
            if (vd < v) v = vd;
            if (vl < v) v = vl;
            if (vr < v) v = vr;
            out[c] = v;
        }
    }
}

/* Exact Vincent (1993) hybrid grayscale dilation reconstruction with 4-connected disk(1).
 * Matches skimage.morphology.reconstruction(seed, mask, method='dilation', selem=disk(1)) bit-exact.
 */
int morph_reconstruct_cross_f64(
    const double *seed,
    const double *mask,
    int32_t H,
    int32_t W,
    double *out
) {
    int64_t N = (int64_t)H * (int64_t)W;
    if (N <= 0) return 0;
    memcpy(out, seed, (size_t)N * sizeof(double));
    for (int64_t i = 0; i < N; ++i) {
        if (out[i] > mask[i]) out[i] = mask[i];
    }

    /* 1. Raster scan (top-left -> bottom-right) */
    for (int32_t r = 0; r < H; ++r) {
        int64_t row = (int64_t)r * W;
        for (int32_t c = 0; c < W; ++c) {
            int64_t idx = row + c;
            double v = out[idx];
            if (r > 0) {
                double u = out[idx - W];
                if (u > v) v = u;
            }
            if (c > 0) {
                double l = out[idx - 1];
                if (l > v) v = l;
            }
            double m = mask[idx];
            out[idx] = (v < m) ? v : m;
        }
    }

    /* Ring buffer FIFO queue (capacity = next power of 2 >= 2*N) */
    size_t qcap = 1024;
    while (qcap < (size_t)(N + 16)) qcap <<= 1;
    int32_t *queue = (int32_t *)malloc(qcap * sizeof(int32_t));
    uint8_t *in_q = (uint8_t *)calloc((size_t)N, sizeof(uint8_t));
    if (!queue || !in_q) {
        free(queue); free(in_q);
        return -1;
    }
    size_t qmask = qcap - 1;
    size_t qhead = 0, qtail = 0;

    /* 2. Anti-raster scan (bottom-right -> top-left) + enqueue active frontier */
    for (int32_t r = H - 1; r >= 0; --r) {
        int64_t row = (int64_t)r * W;
        for (int32_t c = W - 1; c >= 0; --c) {
            int64_t idx = row + c;
            double v = out[idx];
            if (r + 1 < H) {
                double d = out[idx + W];
                if (d > v) v = d;
            }
            if (c + 1 < W) {
                double ri = out[idx + 1];
                if (ri > v) v = ri;
            }
            double m = mask[idx];
            if (v > m) v = m;
            out[idx] = v;

            int push = 0;
            if (r + 1 < H) {
                int64_t nb = idx + W;
                if (out[nb] < v && out[nb] < mask[nb]) push = 1;
            }
            if (!push && c + 1 < W) {
                int64_t nb = idx + 1;
                if (out[nb] < v && out[nb] < mask[nb]) push = 1;
            }
            if (push) {
                queue[qtail & qmask] = (int32_t)idx;
                qtail++;
                in_q[idx] = 1;
            }
        }
    }

    /* 3. FIFO propagation */
    while (qhead != qtail) {
        int32_t idx = queue[qhead & qmask];
        qhead++;
        in_q[idx] = 0;
        double v = out[idx];
        int32_t r = idx / W;
        int32_t c = idx - r * W;

        int32_t nbs[4];
        int n_nb = 0;
        if (r > 0) nbs[n_nb++] = idx - W;
        if (r + 1 < H) nbs[n_nb++] = idx + W;
        if (c > 0) nbs[n_nb++] = idx - 1;
        if (c + 1 < W) nbs[n_nb++] = idx + 1;

        for (int k = 0; k < n_nb; ++k) {
            int32_t nb = nbs[k];
            double onb = out[nb];
            double mnb = mask[nb];
            if (onb < v && onb < mnb) {
                out[nb] = (v < mnb) ? v : mnb;
                if (!in_q[nb]) {
                    queue[qtail & qmask] = nb;
                    qtail++;
                    in_q[nb] = 1;
                }
            }
        }
    }

    free(queue);
    free(in_q);
    return 0;
}

/* --------------------------------------------------------------------------
 * 5. EnhanceOrSuppressFeatures: Exact 0-ULP disk(r) min/max filter using
 *    1D van Herk / Gil-Werman per unique chord half-width (L1-resident).
 * -------------------------------------------------------------------------- */

static inline int32_t reflect_idx(int32_t i, int32_t N) {
    if (N <= 1) return 0;
    while (i < 0 || i >= N) {
        if (i < 0) i = -i - 1;
        if (i >= N) i = 2 * N - 1 - i;
    }
    return i;
}

static void van_herk_1d_f32(
    const float *row_in,
    int32_t W,
    int32_t h, /* half-width; window size L = 2*h + 1 */
    int is_max,
    float *pad,    /* length >= W + 2*h + 2*L */
    float *prefix, /* length >= W + 2*h + 2*L */
    float *suffix, /* length >= W + 2*h + 2*L */
    float *row_out
) {
    if (h == 0) {
        memcpy(row_out, row_in, (size_t)W * sizeof(float));
        return;
    }
    int32_t L = 2 * h + 1;
    int32_t n_pad = W + 2 * h;
    int32_t n_blk = ((n_pad + L - 1) / L) * L;
    for (int32_t i = 0; i < h; ++i) {
        pad[i] = row_in[reflect_idx(i - h, W)];
    }
    memcpy(pad + h, row_in, (size_t)W * sizeof(float));
    for (int32_t i = 0; i < n_blk - (h + W); ++i) {
        pad[h + W + i] = row_in[reflect_idx(W + i, W)];
    }

    if (!is_max) {
        for (int32_t b = 0; b < n_blk; b += L) {
            float acc = pad[b];
            prefix[b] = acc;
            for (int32_t k = 1; k < L; ++k) {
                float v = pad[b + k];
                if (v < acc) acc = v;
                prefix[b + k] = acc;
            }
            acc = pad[b + L - 1];
            suffix[b + L - 1] = acc;
            for (int32_t k = L - 2; k >= 0; --k) {
                float v = pad[b + k];
                if (v < acc) acc = v;
                suffix[b + k] = acc;
            }
        }
        for (int32_t x = 0; x < W; ++x) {
            float a = suffix[x];
            float b = prefix[x + L - 1];
            row_out[x] = (a < b) ? a : b;
        }
    } else {
        for (int32_t b = 0; b < n_blk; b += L) {
            float acc = pad[b];
            prefix[b] = acc;
            for (int32_t k = 1; k < L; ++k) {
                float v = pad[b + k];
                if (v > acc) acc = v;
                prefix[b + k] = acc;
            }
            acc = pad[b + L - 1];
            suffix[b + L - 1] = acc;
            for (int32_t k = L - 2; k >= 0; --k) {
                float v = pad[b + k];
                if (v > acc) acc = v;
                suffix[b + k] = acc;
            }
        }
        for (int32_t x = 0; x < W; ++x) {
            float a = suffix[x];
            float b = prefix[x + L - 1];
            row_out[x] = (a > b) ? a : b;
        }
    }
}

int disk_rank_filter_f32(
    const float *src,
    int32_t H,
    int32_t W,
    int32_t radius,
    const int32_t *dx_by_dy, /* length 2*radius + 1 */
    int is_max,
    float *dst
) {
    int32_t K = 2 * radius + 1;
    int32_t max_h = 0;
    for (int32_t i = 0; i < K; ++i) {
        if (dx_by_dy[i] > max_h) max_h = dx_by_dy[i];
    }
    int32_t max_L = 2 * max_h + 1;
    size_t scratch_len = (size_t)(W + 2 * max_h + 2 * max_L);
    float *pad = (float *)malloc(scratch_len * sizeof(float));
    float *prefix = (float *)malloc(scratch_len * sizeof(float));
    float *suffix = (float *)malloc(scratch_len * sizeof(float));
    float *hrow = (float *)malloc((size_t)W * sizeof(float));
    int32_t *u_dx = (int32_t *)malloc((size_t)K * sizeof(int32_t));
    if (!pad || !prefix || !suffix || !hrow || !u_dx) {
        free(pad); free(prefix); free(suffix); free(hrow); free(u_dx);
        return -1;
    }

    int64_t N = (int64_t)H * (int64_t)W;
    float init_val = is_max ? -INFINITY : INFINITY;
    for (int64_t i = 0; i < N; ++i) dst[i] = init_val;

    /* Extract unique non-negative dx values */
    int32_t n_unique = 0;
    for (int32_t i = 0; i < K; ++i) {
        int32_t h = dx_by_dy[i];
        if (h < 0) continue;
        int found = 0;
        for (int32_t u = 0; u < n_unique; ++u) {
            if (u_dx[u] == h) { found = 1; break; }
        }
        if (!found) u_dx[n_unique++] = h;
    }

    int32_t *dys_for_u = (int32_t *)malloc((size_t)K * sizeof(int32_t));
    if (!dys_for_u) {
        free(pad); free(prefix); free(suffix); free(hrow); free(u_dx);
        return -1;
    }

    for (int32_t u = 0; u < n_unique; ++u) {
        int32_t h = u_dx[u];
        int32_t n_dy = 0;
        for (int32_t i = 0; i < K; ++i) {
            if (dx_by_dy[i] == h) {
                dys_for_u[n_dy++] = i - radius;
            }
        }
        /* Loop over every source row index sy in [-radius, H + radius) */
        for (int32_t sy = -radius; sy < H + radius; ++sy) {
            /* Check if any ty = sy - dy lies in [0, H) */
            int any_valid = 0;
            for (int32_t d = 0; d < n_dy; ++d) {
                int32_t ty = sy - dys_for_u[d];
                if (ty >= 0 && ty < H) { any_valid = 1; break; }
            }
            if (!any_valid) continue;

            int32_t ref_y = reflect_idx(sy, H);
            van_herk_1d_f32(src + (int64_t)ref_y * W, W, h, is_max, pad, prefix, suffix, hrow);

            if (!is_max) {
                for (int32_t d = 0; d < n_dy; ++d) {
                    int32_t ty = sy - dys_for_u[d];
                    if (ty < 0 || ty >= H) continue;
                    float *out_row = dst + (int64_t)ty * W;
                    for (int32_t x = 0; x < W; ++x) {
                        float v = hrow[x];
                        if (v < out_row[x]) out_row[x] = v;
                    }
                }
            } else {
                for (int32_t d = 0; d < n_dy; ++d) {
                    int32_t ty = sy - dys_for_u[d];
                    if (ty < 0 || ty >= H) continue;
                    float *out_row = dst + (int64_t)ty * W;
                    for (int32_t x = 0; x < W; ++x) {
                        float v = hrow[x];
                        if (v > out_row[x]) out_row[x] = v;
                    }
                }
            }
        }
    }

    free(dys_for_u);
    free(pad); free(prefix); free(suffix); free(hrow); free(u_dx);
    return 0;
}

/* --------------------------------------------------------------------------
 * 6. MeasureTexture: Exact sparse-nonzero Haralick matching mahotas 1.4.18
 * -------------------------------------------------------------------------- */

static void compute_haralick_13_from_sparse(
    const int32_t *cmat,
    const int32_t *touched,
    int32_t n_touch,
    int32_t maxv,
    int64_t T,
    double *out13
) {
    double px[256];
    double log2_px[256];
    double px_plus_y[512];
    double px_minus_y[256];

    memset(px, 0, (size_t)maxv * sizeof(double));
    memset(px_plus_y, 0, (size_t)(2 * maxv) * sizeof(double));
    memset(px_minus_y, 0, (size_t)maxv * sizeof(double));

    double dT = (double)T;
    double f0_asm = 0.0;
    double f4_idm = 0.0;
    double f8_ent = 0.0;
    double sum_ij_p = 0.0;

    for (int32_t t = 0; t < n_touch; ++t) {
        int32_t code = touched[t];
        int32_t cnt = cmat[code];
        if (cnt <= 0) continue;
        int32_t i = code >> 8;
        int32_t j = code & 0xFF;
        /* Exact division (matches mahotas p = cmat / float(T)) so cnt == T gives p == 1.0 exactly */
        double p = (double)cnt / dT;
        px[i] += p;
        px_plus_y[i + j] += p;
        int32_t diff = i - j;
        if (diff < 0) diff = -diff;
        px_minus_y[diff] += p;

        f0_asm += p * p;
        f4_idm += p / (1.0 + (double)(diff * diff));
        f8_ent -= p * log2(p);
        sum_ij_p += (double)(i * j) * p;
    }

    double ux = 0.0, ux2 = 0.0, HX = 0.0;
    for (int32_t i = 0; i < maxv; ++i) {
        double pi = px[i];
        if (pi > 0.0) {
            ux += pi * (double)i;
            ux2 += pi * (double)(i * i);
            double l2 = log2(pi);
            log2_px[i] = l2;
            HX -= pi * l2;
        } else {
            log2_px[i] = 0.0;
        }
    }
    double vx = ux2 - ux * ux;
    double sx = (vx > 0.0) ? sqrt(vx) : 0.0;

    double f1_con = 0.0;
    double f10_dent = 0.0;
    double sum_dm = 0.0, sum_dm2 = 0.0;
    for (int32_t k = 0; k < maxv; ++k) {
        double pk = px_minus_y[k];
        sum_dm += pk;
        sum_dm2 += pk * pk;
        if (pk > 0.0) {
            f1_con += (double)(k * k) * pk;
            f10_dent -= pk * log2(pk);
        }
    }
    double mean_dm = sum_dm / (double)maxv;
    double f9_dvar = (sum_dm2 / (double)maxv) - mean_dm * mean_dm;

    double f5_savg = 0.0, sum_tk2_p = 0.0, f7_sent = 0.0;
    for (int32_t k = 0; k < 2 * maxv; ++k) {
        double pk = px_plus_y[k];
        if (pk > 0.0) {
            f5_savg += (double)k * pk;
            sum_tk2_p += (double)(k * k) * pk;
            f7_sent -= pk * log2(pk);
        }
    }
    double f6_svar = sum_tk2_p - f5_savg * f5_savg;

    double HXY1 = 0.0;
    for (int32_t t = 0; t < n_touch; ++t) {
        int32_t code = touched[t];
        int32_t cnt = cmat[code];
        if (cnt <= 0) continue;
        int32_t i = code >> 8;
        int32_t j = code & 0xFF;
        double p = (double)cnt / dT;
        HXY1 -= p * (log2_px[i] + log2_px[j]);
    }
    /* For symmetric GLCM, px == py => HXY2 = -sum_{i,j} px[i]px[j] log2(px[i]px[j]) = 2 * HX */
    double HXY2 = 2.0 * HX;

    double f2_corr = (sx == 0.0) ? 1.0 : ((1.0 / sx / sx) * (sum_ij_p - ux * ux));
    double f11_im1 = (HX == 0.0) ? (f8_ent - HXY1) : ((f8_ent - HXY1) / HX);
    double arg12 = 1.0 - exp(-2.0 * (HXY2 - f8_ent));
    double f12_im2 = (arg12 > 0.0) ? sqrt(arg12) : 0.0;

    out13[0] = isfinite(f0_asm) ? f0_asm : 0.0;
    out13[1] = isfinite(f1_con) ? f1_con : 0.0;
    out13[2] = isfinite(f2_corr) ? f2_corr : 0.0;
    out13[3] = isfinite(vx) ? vx : 0.0;
    out13[4] = isfinite(f4_idm) ? f4_idm : 0.0;
    out13[5] = isfinite(f5_savg) ? f5_savg : 0.0;
    out13[6] = isfinite(f6_svar) ? f6_svar : 0.0;
    out13[7] = isfinite(f7_sent) ? f7_sent : 0.0;
    out13[8] = isfinite(f8_ent) ? f8_ent : 0.0;
    out13[9] = isfinite(f9_dvar) ? f9_dvar : 0.0;
    out13[10] = isfinite(f10_dent) ? f10_dent : 0.0;
    out13[11] = isfinite(f11_im1) ? f11_im1 : 0.0;
    out13[12] = isfinite(f12_im2) ? f12_im2 : 0.0;
}

/* Compute Haralick features for all unique objects across multiple scales at once.
 * Uses foreground pixel CSR per object (avoiding wasted bounding-box scans on
 * elongated neuronal morphologies) + branchless directed GLCM symmetrization.
 * Output shape: (n_scales, 4, 13, n_unique) stored C-contiguous.
 */
int haralick_objects_2d_u8(
    const uint8_t *img_u8,
    const int32_t *labels,
    int32_t H,
    int32_t W,
    int32_t max_label,
    const int32_t *unique_labels,
    int32_t n_unique,
    const int32_t *scales,
    int32_t n_scales,
    double *out_feats /* size = n_scales * 4 * 13 * n_unique */
) {
    if (n_unique <= 0 || n_scales <= 0) return 0;

    int32_t *rev = (int32_t *)malloc((size_t)(max_label + 1) * sizeof(int32_t));
    int32_t *obj_cnt = (int32_t *)calloc((size_t)n_unique, sizeof(int32_t));
    int32_t *obj_off = (int32_t *)malloc((size_t)(n_unique + 1) * sizeof(int32_t));
    uint8_t *obj_maxv = (uint8_t *)calloc((size_t)n_unique, sizeof(uint8_t));
    int32_t *cmat = (int32_t *)calloc(65536, sizeof(int32_t));
    int32_t *touched = (int32_t *)malloc(65536 * sizeof(int32_t));
    if (!rev || !obj_cnt || !obj_off || !obj_maxv || !cmat || !touched) {
        free(rev); free(obj_cnt); free(obj_off); free(obj_maxv); free(cmat); free(touched);
        return -1;
    }
    for (int32_t i = 0; i <= max_label; ++i) rev[i] = -1;
    for (int32_t u = 0; u < n_unique; ++u) rev[unique_labels[u]] = u;

    int64_t total_nz = 0;
    for (int32_t r = 0; r < H; ++r) {
        const int32_t *lrow = labels + (int64_t)r * W;
        const uint8_t *irow = img_u8 + (int64_t)r * W;
        for (int32_t c = 0; c < W; ++c) {
            int32_t lbl = lrow[c];
            if (lbl <= 0 || lbl > max_label) continue;
            int32_t u = rev[lbl];
            if (u < 0) continue;
            uint8_t v = irow[c];
            if (v > obj_maxv[u]) obj_maxv[u] = v;
            if (v != 0) {
                obj_cnt[u]++;
                total_nz++;
            }
        }
    }

    obj_off[0] = 0;
    for (int32_t u = 0; u < n_unique; ++u) {
        obj_off[u + 1] = obj_off[u] + obj_cnt[u];
    }

    int32_t *px_r = (int32_t *)malloc((size_t)(total_nz > 0 ? total_nz : 1) * sizeof(int32_t));
    int32_t *px_c = (int32_t *)malloc((size_t)(total_nz > 0 ? total_nz : 1) * sizeof(int32_t));
    uint8_t *px_v = (uint8_t *)malloc((size_t)(total_nz > 0 ? total_nz : 1) * sizeof(uint8_t));
    int32_t *cur = (int32_t *)malloc((size_t)n_unique * sizeof(int32_t));
    if (!px_r || !px_c || !px_v || !cur) {
        free(rev); free(obj_cnt); free(obj_off); free(obj_maxv); free(cmat); free(touched);
        free(px_r); free(px_c); free(px_v); free(cur);
        return -1;
    }
    memcpy(cur, obj_off, (size_t)n_unique * sizeof(int32_t));

    for (int32_t r = 0; r < H; ++r) {
        const int32_t *lrow = labels + (int64_t)r * W;
        const uint8_t *irow = img_u8 + (int64_t)r * W;
        for (int32_t c = 0; c < W; ++c) {
            int32_t lbl = lrow[c];
            if (lbl <= 0 || lbl > max_label) continue;
            uint8_t v = irow[c];
            if (v == 0) continue;
            int32_t u = rev[lbl];
            if (u < 0) continue;
            int32_t pos = cur[u]++;
            px_r[pos] = r;
            px_c[pos] = c;
            px_v[pos] = v;
        }
    }

    size_t total_out = (size_t)n_scales * 4 * 13 * (size_t)n_unique;
    memset(out_feats, 0, total_out * sizeof(double));

    for (int32_t u = 0; u < n_unique; ++u) {
        int32_t lbl = unique_labels[u];
        int32_t mv = (int32_t)obj_maxv[u];
        int32_t p_start = obj_off[u];
        int32_t p_end = obj_off[u + 1];
        if (mv == 0 || p_end <= p_start) continue;
        int32_t maxv = mv + 1;

        for (int32_t si = 0; si < n_scales; ++si) {
            int32_t d = scales[si];
            const int32_t drs[4] = {0, d, d, d};
            const int32_t dcs[4] = {d, d, 0, -d};
            double tmp_feats[4][13];
            int all_ok = 1;

            for (int dir = 0; dir < 4; ++dir) {
                int32_t dr = drs[dir];
                int32_t dc = dcs[dir];
                int32_t n_touch = 0;
                int64_t T = 0;

                for (int32_t p = p_start; p < p_end; ++p) {
                    int32_t r2 = px_r[p] + dr;
                    int32_t c2 = px_c[p] + dc;
                    if (r2 >= H || c2 < 0 || c2 >= W) continue;
                    int64_t idx2 = (int64_t)r2 * W + c2;
                    if (labels[idx2] != lbl) continue;
                    uint8_t b = img_u8[idx2];
                    if (b == 0) continue;
                    uint8_t a = px_v[p];
                    int32_t c1_idx = ((int32_t)a << 8) | (int32_t)b;
                    if (cmat[c1_idx] == 0) touched[n_touch++] = c1_idx;
                    cmat[c1_idx]++;
                    int32_t c2_idx = ((int32_t)b << 8) | (int32_t)a;
                    if (cmat[c2_idx] == 0) touched[n_touch++] = c2_idx;
                    cmat[c2_idx]++;
                    T += 2;
                }

                if (T == 0) {
                    all_ok = 0;
                    for (int32_t t = 0; t < n_touch; ++t) cmat[touched[t]] = 0;
                    break;
                }
                compute_haralick_13_from_sparse(cmat, touched, n_touch, maxv, T, tmp_feats[dir]);
                for (int32_t t = 0; t < n_touch; ++t) cmat[touched[t]] = 0;
            }

            if (all_ok) {
                for (int dir = 0; dir < 4; ++dir) {
                    for (int f = 0; f < 13; ++f) {
                        size_t idx = ((((size_t)si * 4 + (size_t)dir) * 13 + (size_t)f) * (size_t)n_unique) + (size_t)u;
                        out_feats[idx] = tmp_feats[dir][f];
                    }
                }
            }
        }
    }

    free(rev); free(obj_cnt); free(obj_off); free(obj_maxv); free(cmat); free(touched);
    free(px_r); free(px_c); free(px_v); free(cur);
    return 0;
}

/* Symmetrize the compact maxv x maxv block of a directed co-occurrence matrix in place, compute the
 * 13 Haralick features (left untouched when the matrix is empty), then zero the touched entries. */
static void haralick_13_from_directed_cmat(int32_t *cmat, int32_t *touched, int32_t maxv, double *out13) {
    int32_t n_touch = 0;
    int64_t T = 0;
    for (int32_t i = 0; i < maxv; ++i) {
        int32_t base = i << 8;
        int32_t diag = cmat[base | i];
        if (diag > 0) {
            int32_t v = diag * 2;
            cmat[base | i] = v;
            touched[n_touch++] = base | i;
            T += v;
        }
        for (int32_t j = i + 1; j < maxv; ++j) {
            int32_t ij = base | j;
            int32_t ji = (j << 8) | i;
            int32_t s = cmat[ij] + cmat[ji];
            if (s > 0) {
                cmat[ij] = s;
                cmat[ji] = s;
                touched[n_touch++] = ij;
                touched[n_touch++] = ji;
                T += 2 * (int64_t)s;
            }
        }
    }
    if (T > 0) {
        compute_haralick_13_from_sparse(cmat, touched, n_touch, maxv, T, out13);
    }
    for (int32_t t = 0; t < n_touch; ++t) cmat[touched[t]] = 0;
}

int haralick_image_2d_u8(
    const uint8_t *img_u8,
    int32_t H,
    int32_t W,
    const int32_t *scales,
    int32_t n_scales,
    double *out_feats /* shape (n_scales, 4, 13) */
) {
    uint8_t mv = 0;
    int64_t N = (int64_t)H * (int64_t)W;
    for (int64_t i = 0; i < N; ++i) {
        if (img_u8[i] > mv) mv = img_u8[i];
    }
    int32_t maxv = (int32_t)mv + 1;
    int32_t *cmat = (int32_t *)calloc(65536, sizeof(int32_t));
    int32_t *touched = (int32_t *)malloc(65536 * sizeof(int32_t));
    if (!cmat || !touched) {
        free(cmat); free(touched);
        return -1;
    }

    memset(out_feats, 0, (size_t)n_scales * 4 * 13 * sizeof(double));
    for (int32_t si = 0; si < n_scales; ++si) {
        int32_t d = scales[si];
        const int32_t drs[4] = {0, d, d, d};
        const int32_t dcs[4] = {d, d, 0, -d};
        for (int dir = 0; dir < 4; ++dir) {
            int32_t dr = drs[dir];
            int32_t dc = dcs[dir];
            int32_t r_start = 0;
            int32_t r_end = H - dr;
            int32_t c_start = (dc < 0) ? -dc : 0;
            int32_t c_end = (dc > 0) ? (W - dc) : W;
            /* Branchless directed accumulation (1 write per pixel pair) */
            for (int32_t r = r_start; r < r_end; ++r) {
                const uint8_t *ir1 = img_u8 + (int64_t)r * W;
                const uint8_t *ir2 = img_u8 + (int64_t)(r + dr) * W;
                for (int32_t c = c_start; c < c_end; ++c) {
                    cmat[((int32_t)ir1[c] << 8) | (int32_t)ir2[c + dc]]++;
                }
            }
            haralick_13_from_directed_cmat(
                cmat, touched, maxv, out_feats + ((size_t)si * 4 + (size_t)dir) * 13
            );
        }
    }

    free(cmat);
    free(touched);
    return 0;
}

/* Haralick features for directed image-level co-occurrence matrices counted elsewhere (e.g. on the
 * GPU). Runs the exact symmetrize + feature code path of haralick_image_2d_u8 inside the CP 4.2.8
 * container so CPU and GPU modes share one libm and produce bit-identical features.
 *   cmats: (n_cmats, 65536) directed counts, indexed (a << 8) | b; modified in place (zeroed on return)
 *   out_feats: (n_cmats, 13), zero-filled for empty matrices */
int haralick_image_feats_from_directed_cmats(
    int32_t *cmats,
    int32_t n_cmats,
    int32_t maxv,
    double *out_feats
) {
    if (n_cmats < 0 || maxv < 1 || maxv > 256) return -1;
    int32_t *touched = (int32_t *)malloc(65536 * sizeof(int32_t));
    if (!touched) return -1;
    memset(out_feats, 0, (size_t)n_cmats * 13 * sizeof(double));
    for (int32_t ci = 0; ci < n_cmats; ++ci) {
        haralick_13_from_directed_cmat(cmats + (size_t)ci * 65536, touched, maxv, out_feats + (size_t)ci * 13);
    }
    free(touched);
    return 0;
}

/* --------------------------------------------------------------------------
 * 7. MeasureObjectSizeShape: Fused zero-malloc Zernike scoring
 *    Exact match to centrosome.zernike.construct_zernike_polynomials + score_zernike
 * -------------------------------------------------------------------------- */

int zernike_score_2d(
    const int32_t *labels,
    int32_t H,
    int32_t W,
    const int32_t *rev_idx,   /* length max_label + 1, -1 if unused */
    int32_t max_label,
    const double *centers_yx, /* shape (n_obj, 2) */
    const double *radii,      /* shape (n_obj,) */
    int32_t n_obj,
    const int32_t *zn,        /* shape (n_z,) */
    const int32_t *zm,        /* shape (n_z,) */
    const double *lut,        /* shape (n_z, lut_stride) */
    int32_t lut_stride,
    int32_t n_z,
    double *out_scores        /* shape (n_obj, n_z) */
) {
    if (n_obj <= 0 || n_z <= 0) return 0;
    int32_t m_max = 0;
    for (int32_t i = 0; i < n_z; ++i) {
        if (zm[i] > m_max) m_max = zm[i];
    }
    if (m_max > 64) return -1;

    size_t sz = (size_t)n_obj * (size_t)n_z;
    double *acc_re = (double *)calloc(sz, sizeof(double));
    double *acc_im = (double *)calloc(sz, sizeof(double));
    if (!acc_re || !acc_im) {
        free(acc_re); free(acc_im);
        return -1;
    }

    double zr[65], zi[65];
    zr[0] = 1.0;
    zi[0] = 0.0;

    for (int32_t y = 0; y < H; ++y) {
        const int32_t *lrow = labels + (int64_t)y * W;
        for (int32_t x = 0; x < W; ++x) {
            int32_t lbl = lrow[x];
            if (lbl <= 0 || lbl > max_label) continue;
            int32_t oi = rev_idx[lbl];
            if (oi < 0) continue;

            double r = radii[oi];
            double cy = centers_yx[2 * oi + 0];
            double cx = centers_yx[2 * oi + 1];
            double yn = ((double)y - cy) / r;
            double xn = ((double)x - cx) / r;
            double r2 = xn * xn + yn * yn;
            if (r2 > 1.0) continue;

            /* z = yn + i * xn; compute z^m for m = 1..m_max */
            for (int32_t m = 1; m <= m_max; ++m) {
                double pr = zr[m - 1];
                double pi = zi[m - 1];
                zr[m] = pr * yn - pi * xn;
                zi[m] = pr * xn + pi * yn;
            }

            double *ore = acc_re + (size_t)oi * (size_t)n_z;
            double *oim = acc_im + (size_t)oi * (size_t)n_z;
            for (int32_t idx = 0; idx < n_z; ++idx) {
                int32_t n = zn[idx];
                int32_t m = zm[idx];
                int32_t nk = (n - m) / 2 + 1;
                const double *lrow_k = lut + (size_t)idx * (size_t)lut_stride;
                double s = 0.0;
                for (int32_t k = 0; k < nk; ++k) {
                    s = s * r2 + lrow_k[k];
                }
                if (m == 0) {
                    ore[idx] += s;
                } else {
                    ore[idx] += s * zr[m];
                    oim[idx] += s * zi[m];
                }
            }
        }
    }

    for (int32_t oi = 0; oi < n_obj; ++oi) {
        double area = M_PI * radii[oi] * radii[oi];
        double *ore = acc_re + (size_t)oi * (size_t)n_z;
        double *oim = acc_im + (size_t)oi * (size_t)n_z;
        double *dst = out_scores + (size_t)oi * (size_t)n_z;
        for (int32_t idx = 0; idx < n_z; ++idx) {
            dst[idx] = sqrt(ore[idx] * ore[idx] + oim[idx] * oim[idx]) / area;
        }
    }

    free(acc_re);
    free(acc_im);
    return 0;
}

/* --------------------------------------------------------------------------
 * 8. MeasureObjectIntensity: Per-compartment CSR grouping + fused 21-feature
 *    extractor (including exact CP 4.2.8 Q25/Median/Q75/MAD & edge stats).
 * -------------------------------------------------------------------------- */

static inline void swap_f64(double *a, double *b) {
    double t = *a;
    *a = *b;
    *b = t;
}

/* 3-way Dutch-National-Flag quickselect: partitions arr[left..right] so arr[k]
 * is the exact k-th smallest element (0-indexed), handles heavy ties in O(n).
 */
static void nth_3way_f64(double *arr, int32_t left, int32_t right, int32_t k) {
    while (left < right) {
        int32_t mid = left + ((right - left) >> 1);
        if (arr[mid] < arr[left]) swap_f64(&arr[left], &arr[mid]);
        if (arr[right] < arr[left]) swap_f64(&arr[left], &arr[right]);
        if (arr[right] < arr[mid]) swap_f64(&arr[mid], &arr[right]);
        double pivot = arr[mid];

        int32_t lt = left, i = left, gt = right;
        while (i <= gt) {
            double v = arr[i];
            if (v < pivot) {
                swap_f64(&arr[lt], &arr[i]);
                ++lt;
                ++i;
            } else if (v > pivot) {
                swap_f64(&arr[i], &arr[gt]);
                --gt;
            } else {
                ++i;
            }
        }
        if (k < lt) {
            right = lt - 1;
        } else if (k > gt) {
            left = gt + 1;
        } else {
            return;
        }
    }
}

static inline double cp_quantile_subrange(double *arr, int32_t left, int32_t right, int32_t n, double frac) {
    double qidx = (double)n * frac;
    int32_t qi = (int32_t)floor(qidx);
    double qf = qidx - (double)qi;
    if (qi >= n - 1) {
        int32_t k = n - 1;
        if (k >= left && k <= right) nth_3way_f64(arr, left, right, k);
        return arr[k];
    }
    nth_3way_f64(arr, left, right, qi);
    if (qf == 0.0) return arr[qi];
    double v_next = arr[qi + 1];
    for (int32_t j = qi + 2; j <= right; ++j) {
        if (arr[j] < v_next) v_next = arr[j];
    }
    return arr[qi] * (1.0 - qf) + v_next * qf;
}

static inline double cpm_exact_median_f64(double *arr, int32_t n) {
    if (n <= 0) return NAN;
    int32_t mid_lo = (n - 1) / 2;
    nth_3way_f64(arr, 0, n - 1, mid_lo);
    if ((n & 1) == 1) {
        return arr[mid_lo];
    }
    double v_hi = arr[mid_lo + 1];
    for (int32_t j = mid_lo + 2; j < n; ++j) {
        if (arr[j] < v_hi) v_hi = arr[j];
    }
    return 0.5 * (arr[mid_lo] + v_hi);
}

/* Build 2D inner-boundary mask (matching skimage.segmentation.find_boundaries(labels, mode='inner', connectivity=1))
 * and group interior + edge pixel offsets by label (1..n_obj).
 */
int build_object_pixel_csr(
    const int32_t *labels,
    int32_t H,
    int32_t W,
    int32_t n_obj,
    int32_t *obj_indptr,   /* n_obj + 1 */
    int32_t *obj_pix_idx,  /* NULL on count pass, else size total_obj */
    int32_t *edge_indptr,  /* n_obj + 1 */
    int32_t *edge_pix_idx, /* NULL on count pass, else size total_edge */
    int64_t *out_totals    /* [total_obj, total_edge] */
) {
    if (n_obj <= 0) {
        if (obj_indptr) obj_indptr[0] = 0;
        if (edge_indptr) edge_indptr[0] = 0;
        out_totals[0] = 0;
        out_totals[1] = 0;
        return 0;
    }
    int32_t *ocnt = (int32_t *)calloc((size_t)n_obj, sizeof(int32_t));
    int32_t *ecnt = (int32_t *)calloc((size_t)n_obj, sizeof(int32_t));
    if (!ocnt || !ecnt) { free(ocnt); free(ecnt); return -1; }

    /* Note: skimage.segmentation.find_boundaries(labels.reshape(1, H, W), mode='inner')
     * uses 1-connectivity (4-neighbors in 2D slice; border pixels of image are NOT boundary unless adjacent to a different label).
     */
    for (int32_t r = 0; r < H; ++r) {
        const int32_t *row = labels + (int64_t)r * W;
        const int32_t *row_u = (r > 0) ? (row - W) : row;
        const int32_t *row_d = (r + 1 < H) ? (row + W) : row;
        for (int32_t c = 0; c < W; ++c) {
            int32_t lbl = row[c];
            if (lbl <= 0 || lbl > n_obj) continue;
            ocnt[lbl - 1]++;
            int is_edge = 0;
            if (r > 0 && row_u[c] != lbl) is_edge = 1;
            else if (r + 1 < H && row_d[c] != lbl) is_edge = 1;
            else if (c > 0 && row[c - 1] != lbl) is_edge = 1;
            else if (c + 1 < W && row[c + 1] != lbl) is_edge = 1;
            if (is_edge) ecnt[lbl - 1]++;
        }
    }

    int64_t tot_o = 0, tot_e = 0;
    obj_indptr[0] = 0;
    edge_indptr[0] = 0;
    for (int32_t l = 0; l < n_obj; ++l) {
        tot_o += ocnt[l];
        tot_e += ecnt[l];
        obj_indptr[l + 1] = (int32_t)tot_o;
        edge_indptr[l + 1] = (int32_t)tot_e;
    }
    out_totals[0] = tot_o;
    out_totals[1] = tot_e;

    if (obj_pix_idx && edge_pix_idx) {
        int32_t *ocur = (int32_t *)malloc((size_t)n_obj * sizeof(int32_t));
        int32_t *ecur = (int32_t *)malloc((size_t)n_obj * sizeof(int32_t));
        if (!ocur || !ecur) {
            free(ocnt); free(ecnt); free(ocur); free(ecur);
            return -1;
        }
        memcpy(ocur, obj_indptr, (size_t)n_obj * sizeof(int32_t));
        memcpy(ecur, edge_indptr, (size_t)n_obj * sizeof(int32_t));
        for (int32_t r = 0; r < H; ++r) {
            const int32_t *row = labels + (int64_t)r * W;
            const int32_t *row_u = (r > 0) ? (row - W) : row;
            const int32_t *row_d = (r + 1 < H) ? (row + W) : row;
            int32_t base = r * W;
            for (int32_t c = 0; c < W; ++c) {
                int32_t lbl = row[c];
                if (lbl <= 0 || lbl > n_obj) continue;
                int32_t l = lbl - 1;
                int32_t pidx = base + c;
                obj_pix_idx[ocur[l]++] = pidx;
                int is_edge = 0;
                if (r > 0 && row_u[c] != lbl) is_edge = 1;
                else if (r + 1 < H && row_d[c] != lbl) is_edge = 1;
                else if (c > 0 && row[c - 1] != lbl) is_edge = 1;
                else if (c + 1 < W && row[c + 1] != lbl) is_edge = 1;
                if (is_edge) edge_pix_idx[ecur[l]++] = pidx;
            }
        }
        free(ocur);
        free(ecur);
    }

    free(ocnt);
    free(ecnt);
    return 0;
}

/* Output layout: 19 arrays of length n_obj (z features are always 0 in 2D):
 *   0: integrated, 1: mean, 2: std, 3: min, 4: max,
 *   5: integrated_edge, 6: mean_edge, 7: std_edge, 8: min_edge, 9: max_edge,
 *  10: mass_disp, 11: lower_q, 12: median, 13: mad, 14: upper_q,
 *  15: cmi_x, 16: cmi_y, 17: max_x, 18: max_y
 */
#define DEFINE_MEASURE_INTENSITY_2D(SUFFIX, T)                                 \
int measure_object_intensity_2d_##SUFFIX(                                      \
    const T *img_flat,                                                         \
    int32_t W,                                                                 \
    int32_t n_obj,                                                             \
    const int32_t *obj_indptr,                                                 \
    const int32_t *obj_pix_idx,                                                \
    const int32_t *edge_indptr,                                                \
    const int32_t *edge_pix_idx,                                               \
    double *out_mat /* shape (19, n_obj) */                                    \
) {                                                                            \
    if (n_obj <= 0) return 0;                                                  \
    int32_t max_area = 0;                                                      \
    for (int32_t l = 0; l < n_obj; ++l) {                                      \
        int32_t a = obj_indptr[l + 1] - obj_indptr[l];                         \
        if (a > max_area) max_area = a;                                        \
    }                                                                          \
    double *buf = (double *)malloc((size_t)(max_area > 0 ? max_area : 1) * sizeof(double)); \
    double *mbuf = (double *)malloc((size_t)(max_area > 0 ? max_area : 1) * sizeof(double)); \
    if (!buf || !mbuf) { free(buf); free(mbuf); return -1; }                   \
    memset(out_mat, 0, (size_t)19 * (size_t)n_obj * sizeof(double));           \
    int any_max_tie = 0;                                                       \
    for (int32_t l = 0; l < n_obj; ++l) {                                      \
        int32_t os = obj_indptr[l], oe = obj_indptr[l + 1];                    \
        int32_t cnt = 0;                                                       \
        double sum_v = 0.0, vmin = INFINITY, vmax = -INFINITY;                 \
        double sum_x = 0.0, sum_y = 0.0, sum_ix = 0.0, sum_iy = 0.0;           \
        int32_t best_x = 0, best_y = 0;                                        \
        int32_t max_ties = 0;                                                  \
        for (int32_t k = os; k < oe; ++k) {                                    \
            int32_t pidx = obj_pix_idx[k];                                     \
            double v = (double)img_flat[pidx];                                 \
            if (!isfinite(v)) continue;                                        \
            int32_t y = pidx / W;                                              \
            int32_t x = pidx - y * W;                                          \
            buf[cnt++] = v;                                                    \
            sum_v += v;                                                        \
            if (v < vmin) vmin = v;                                            \
            if (v > vmax) { vmax = v; best_x = x; best_y = y; max_ties = 1; }  \
            else if (v == vmax) { max_ties++; }                                \
            sum_x += (double)x;                                                \
            sum_y += (double)y;                                                \
            sum_ix += (double)x * v;                                           \
            sum_iy += (double)y * v;                                           \
        }                                                                      \
        if (max_ties > 1) any_max_tie = 1;                                     \
        if (cnt > 0) {                                                         \
            double mean_v = sum_v / (double)cnt;                               \
            double ssq = 0.0;                                                  \
            for (int32_t i = 0; i < cnt; ++i) {                                \
                double d = buf[i] - mean_v;                                    \
                ssq += d * d;                                                  \
            }                                                                  \
            double std_v = sqrt(ssq / (double)cnt);                            \
            double cm_x = sum_x / (double)cnt;                                 \
            double cm_y = sum_y / (double)cnt;                                 \
            double cmi_x = sum_ix / sum_v;                                     \
            double cmi_y = sum_iy / sum_v;                                     \
            double dx = cm_x - cmi_x;                                          \
            double dy = cm_y - cmi_y;                                          \
            double med = cp_quantile_subrange(buf, 0, cnt - 1, cnt, 0.50);     \
            int32_t qi50 = (int32_t)floor((double)cnt * 0.50);                 \
            if (qi50 >= cnt) qi50 = cnt - 1;                                   \
            int32_t ub25 = (qi50 > 0 && (int32_t)floor((double)cnt * 0.25) < qi50) ? qi50 : (cnt - 1); \
            double q25 = cp_quantile_subrange(buf, 0, ub25, cnt, 0.25);        \
            double q75 = cp_quantile_subrange(buf, qi50, cnt - 1, cnt, 0.75);  \
            for (int32_t i = 0; i < cnt; ++i) mbuf[i] = fabs(buf[i] - med);    \
            double mad = cp_quantile_subrange(mbuf, 0, cnt - 1, cnt, 0.50);                  \
            out_mat[0 * n_obj + l] = sum_v;                                    \
            out_mat[1 * n_obj + l] = mean_v;                                   \
            out_mat[2 * n_obj + l] = std_v;                                    \
            out_mat[3 * n_obj + l] = vmin;                                     \
            out_mat[4 * n_obj + l] = vmax;                                     \
            out_mat[10 * n_obj + l] = sqrt(dx * dx + dy * dy);                 \
            out_mat[11 * n_obj + l] = q25;                                     \
            out_mat[12 * n_obj + l] = med;                                     \
            out_mat[13 * n_obj + l] = mad;                                     \
            out_mat[14 * n_obj + l] = q75;                                     \
            out_mat[15 * n_obj + l] = cmi_x;                                   \
            out_mat[16 * n_obj + l] = cmi_y;                                   \
            out_mat[17 * n_obj + l] = (double)best_x;                          \
            out_mat[18 * n_obj + l] = (double)best_y;                          \
        }                                                                      \
        int32_t es = edge_indptr[l], ee = edge_indptr[l + 1];                  \
        int32_t ecnt = 0;                                                      \
        double esum = 0.0, emin = INFINITY, emax = -INFINITY;                  \
        for (int32_t k = es; k < ee; ++k) {                                    \
            double v = (double)img_flat[edge_pix_idx[k]];                      \
            esum += v;                                                         \
            if (v < emin) emin = v;                                            \
            if (v > emax) emax = v;                                            \
            ecnt++;                                                            \
        }                                                                      \
        if (ecnt > 0) {                                                        \
            double emean = esum / (double)ecnt;                                \
            double essq = 0.0;                                                 \
            for (int32_t k = es; k < ee; ++k) {                                \
                double d = (double)img_flat[edge_pix_idx[k]] - emean;          \
                essq += d * d;                                                 \
            }                                                                  \
            out_mat[5 * n_obj + l] = esum;                                     \
            out_mat[6 * n_obj + l] = emean;                                    \
            out_mat[7 * n_obj + l] = sqrt(essq / (double)ecnt);                \
            out_mat[8 * n_obj + l] = emin;                                     \
            out_mat[9 * n_obj + l] = emax;                                     \
        }                                                                      \
    }                                                                          \
    free(buf); free(mbuf);                                                     \
    return any_max_tie;                                                        \
}


/* i-th smallest (0-based) of fabs((double)v[k] - med) over ascending v[0..n-1]: the values left of med, read
 * backwards, and those right of it are two ascending sequences, so select from the two by bisection. */
static double kth_absdev_sorted_f32(const float *v, int32_t n, int32_t split, double med, int32_t i) {
    int32_t nl = split, nr = n - split, want = i + 1;
    int32_t lo = (want > nr) ? want - nr : 0, hi = (want < nl) ? want : nl;
#define DEV_L(k) fabs((double)v[split - 1 - (k)] - med)
#define DEV_R(k) fabs((double)v[split + (k)] - med)
    while (lo < hi) {
        int32_t a = lo + ((hi - lo) >> 1), b = want - a; /* a from the left, b from the right */
        if (b > 0 && a < nl && DEV_L(a) < DEV_R(b - 1)) lo = a + 1;
        else hi = a;
    }
    int32_t a = lo, b = want - lo;
    double r = -INFINITY;
    if (a > 0) r = DEV_L(a - 1);
    if (b > 0 && DEV_R(b - 1) > r) r = DEV_R(b - 1);
#undef DEV_L
#undef DEV_R
    return r;
}

static inline double quantile_sorted_f32(const float *v, int32_t n, double frac) {
    double qidx = (double)n * frac;
    int32_t qi = (int32_t)floor(qidx);
    double qf = qidx - (double)qi;
    if (qi >= n - 1) return (double)v[n - 1];
    if (qf == 0.0) return (double)v[qi];
    return (double)v[qi] * (1.0 - qf) + (double)v[qi + 1] * qf;
}

/* float32 version of the kernel above: the quantiles and the MAD come from one radix sort of the object's pixels
 * instead of four quickselects. Order statistics are unique values, and the interpolation is the same expression.
 * Sums run over the pixels in the same order; the integer coordinate sums are exact. */
int measure_object_intensity_2d_f32(
    const float *img_flat,
    int32_t W,
    int32_t n_obj,
    const int32_t *obj_indptr,
    const int32_t *obj_pix_idx,
    const int32_t *edge_indptr,
    const int32_t *edge_pix_idx,
    double *out_mat /* shape (19, n_obj) */
) {
    if (n_obj <= 0) return 0;
    int32_t max_area = 1;
    for (int32_t l = 0; l < n_obj; ++l) {
        int32_t a = obj_indptr[l + 1] - obj_indptr[l];
        if (a > max_area) max_area = a;
    }
    float *v0 = (float *)malloc((size_t)max_area * sizeof(float));
    float *v1 = (float *)malloc((size_t)max_area * sizeof(float));
    uint32_t *k0 = (uint32_t *)malloc((size_t)max_area * sizeof(uint32_t));
    uint32_t *k1 = (uint32_t *)malloc((size_t)max_area * sizeof(uint32_t));
    if (!v0 || !v1 || !k0 || !k1) { free(v0); free(v1); free(k0); free(k1); return -1; }
    memset(out_mat, 0, (size_t)19 * (size_t)n_obj * sizeof(double));
    int any_max_tie = 0;
    for (int32_t l = 0; l < n_obj; ++l) {
        int32_t os = obj_indptr[l], oe = obj_indptr[l + 1];
        int32_t cnt = 0;
        double sum_v = 0.0, sum_ix = 0.0, sum_iy = 0.0;
        int64_t sum_x = 0, sum_y = 0;
        float vmin = INFINITY, vmax = -INFINITY;
        int32_t best_p = 0, max_ties = 0;
        int32_t y = (oe > os) ? obj_pix_idx[os] / W : 0;
        int32_t row0 = y * W;
        for (int32_t k = os; k < oe; ++k) {
            int32_t pidx = obj_pix_idx[k];
            if ((uint32_t)(pidx - row0) >= (uint32_t)W) {
                y = pidx / W;
                row0 = y * W;
            }
            float f = img_flat[pidx];
            if (!isfinite(f)) continue;
            int32_t x = pidx - row0;
            double v = (double)f;
            v0[cnt++] = f;
            sum_v += v;
            vmin = (f < vmin) ? f : vmin;
            if (f > vmax) { vmax = f; best_p = pidx; max_ties = 1; }
            else if (f == vmax) { max_ties++; }
            sum_x += x;
            sum_y += y;
            sum_ix += (double)x * v;
            sum_iy += (double)y * v;
        }
        if (max_ties > 1) any_max_tie = 1;
        if (cnt > 0) {
            double mean_v = sum_v / (double)cnt;
            double ssq = 0.0;
            for (int32_t i = 0; i < cnt; ++i) {
                double d = (double)v0[i] - mean_v;
                ssq += d * d;
            }
            double std_v = sqrt(ssq / (double)cnt);
            double cm_x = (double)sum_x / (double)cnt;
            double cm_y = (double)sum_y / (double)cnt;
            double cmi_x = sum_ix / sum_v;
            double cmi_y = sum_iy / sum_v;
            double dx = cm_x - cmi_x;
            double dy = cm_y - cmi_y;

            /* sort: LSD radix on (key - min key), 3 digits sized to the object's key range */
            uint32_t kmin = f32_to_sortable_u32(vmin), range = f32_to_sortable_u32(vmax);
            for (int32_t i = 0; i < cnt; ++i) { /* -0.0 sorts below 0.0, so the extremes come from the keys */
                uint32_t key = f32_to_sortable_u32(v0[i]);
                k0[i] = key;
                if (key < kmin) kmin = key;
                if (key > range) range = key;
            }
            range -= kmin;
            int bits = range ? 32 - __builtin_clz(range) : 0;
            int digit = (bits + 2) / 3;
            if (digit < 1) digit = 1;
            uint32_t hist[3][2048];
            uint32_t nb = 1u << digit, mask = nb - 1u;
            for (int q = 0; q < 3; ++q) memset(hist[q], 0, nb * sizeof(uint32_t));
            for (int32_t i = 0; i < cnt; ++i) {
                uint32_t key = k0[i] - kmin;
                k0[i] = key;
                hist[0][key & mask]++;
                hist[1][(key >> digit) & mask]++;
                hist[2][(key >> (2 * digit)) & mask]++;
            }
            uint32_t *ks = k0, *kd = k1;
            for (int q = 0; q < 3; ++q) {
                int sh = q * digit;
                uint32_t *h = hist[q], acc = 0;
                if (h[(ks[0] >> sh) & mask] == (uint32_t)cnt) continue;
                for (uint32_t b = 0; b < nb; ++b) { uint32_t c = h[b]; h[b] = acc; acc += c; }
                for (int32_t i = 0; i < cnt; ++i) {
                    uint32_t key = ks[i];
                    kd[h[(key >> sh) & mask]++] = key;
                }
                uint32_t *t = ks; ks = kd; kd = t;
            }
            for (int32_t i = 0; i < cnt; ++i) {
                uint32_t u = ks[i] + kmin;
                u = (u & 0x80000000u) ? (u ^ 0x80000000u) : ~u;
                memcpy(&v1[i], &u, sizeof(float));
            }

            double med = quantile_sorted_f32(v1, cnt, 0.50);
            int32_t split = 0, hi = cnt; /* first index with value > med */
            while (split < hi) {
                int32_t m = split + ((hi - split) >> 1);
                if ((double)v1[m] <= med) split = m + 1; else hi = m;
            }
            double mq = (double)cnt * 0.50;
            int32_t mi = (int32_t)floor(mq);
            double mf = mq - (double)mi, mad;
            if (mi >= cnt - 1) mad = kth_absdev_sorted_f32(v1, cnt, split, med, cnt - 1);
            else if (mf == 0.0) mad = kth_absdev_sorted_f32(v1, cnt, split, med, mi);
            else mad = kth_absdev_sorted_f32(v1, cnt, split, med, mi) * (1.0 - mf)
                     + kth_absdev_sorted_f32(v1, cnt, split, med, mi + 1) * mf;

            out_mat[0 * n_obj + l] = sum_v;
            out_mat[1 * n_obj + l] = mean_v;
            out_mat[2 * n_obj + l] = std_v;
            out_mat[3 * n_obj + l] = (double)vmin;
            out_mat[4 * n_obj + l] = (double)vmax;
            out_mat[10 * n_obj + l] = sqrt(dx * dx + dy * dy);
            out_mat[11 * n_obj + l] = quantile_sorted_f32(v1, cnt, 0.25);
            out_mat[12 * n_obj + l] = med;
            out_mat[13 * n_obj + l] = mad;
            out_mat[14 * n_obj + l] = quantile_sorted_f32(v1, cnt, 0.75);
            out_mat[15 * n_obj + l] = cmi_x;
            out_mat[16 * n_obj + l] = cmi_y;
            out_mat[17 * n_obj + l] = (double)(best_p % W);
            out_mat[18 * n_obj + l] = (double)(best_p / W);
        }
        int32_t es = edge_indptr[l], ee = edge_indptr[l + 1];
        if (ee > es) {
            double esum = 0.0, emin = INFINITY, emax = -INFINITY;
            for (int32_t k = es; k < ee; ++k) {
                double v = (double)img_flat[edge_pix_idx[k]];
                esum += v;
                if (v < emin) emin = v;
                if (v > emax) emax = v;
            }
            double emean = esum / (double)(ee - es);
            double essq = 0.0;
            for (int32_t k = es; k < ee; ++k) {
                double d = (double)img_flat[edge_pix_idx[k]] - emean;
                essq += d * d;
            }
            out_mat[5 * n_obj + l] = esum;
            out_mat[6 * n_obj + l] = emean;
            out_mat[7 * n_obj + l] = sqrt(essq / (double)(ee - es));
            out_mat[8 * n_obj + l] = emin;
            out_mat[9 * n_obj + l] = emax;
        }
    }
    free(v0); free(v1); free(k0); free(k1);
    return any_max_tie;
}
DEFINE_MEASURE_INTENSITY_2D(f64, double)

/* --------------------------------------------------------------------------
 * 9. MeasureObjectIntensityDistribution: Fused histogram & 8-wedge accumulation
 *    (Preserves centrosome EDT & maximum_position_of_labels tie-breaking 100%;
 *     accumulates in native dtype T matching scipy.sparse.coo_matrix.toarray())
 * -------------------------------------------------------------------------- */

#define DEFINE_RADIAL_ACCUM(SUFFIX, T)                                         \
void radial_dist_accum_##SUFFIX(                                               \
    const T *img_flat,                                                         \
    const int32_t *good_pix_idx,                                               \
    const int32_t *good_obj_idx, /* 0..n_obj-1 */                              \
    const int32_t *good_bin,     /* 0..n_bins_tot-1 */                         \
    const int32_t *good_wedge,   /* 0..7 */                                    \
    int64_t n_good,                                                            \
    int32_t n_obj,                                                             \
    int32_t n_bins_tot, /* bin_count + 1 */                                    \
    T *out_hist,        /* shape (n_obj, n_bins_tot) */                        \
    T *out_wedge        /* shape (n_bins_tot, n_obj, 8) */                     \
) {                                                                            \
    memset(out_hist, 0, (size_t)n_obj * (size_t)n_bins_tot * sizeof(T));       \
    memset(out_wedge, 0, (size_t)n_bins_tot * (size_t)n_obj * 8 * sizeof(T));  \
    for (int64_t k = 0; k < n_good; ++k) {                                     \
        T v = img_flat[good_pix_idx[k]];                                       \
        int32_t oi = good_obj_idx[k];                                          \
        int32_t b = good_bin[k];                                               \
        int32_t w = good_wedge[k];                                             \
        out_hist[(size_t)oi * (size_t)n_bins_tot + (size_t)b] += v;            \
        out_wedge[((size_t)b * (size_t)n_obj + (size_t)oi) * 8 + (size_t)w] += v; \
    }                                                                          \
}

DEFINE_RADIAL_ACCUM(f32, float)
DEFINE_RADIAL_ACCUM(f64, double)

/* --------------------------------------------------------------------------
 * 10. Fast 2D Label Primitives: centers_of_labels, maximum_position, outline,
 *     color_labels, radial_geom_extract, and MeasureObjectNeighbors overlap
 * -------------------------------------------------------------------------- */

void centers_of_labels_2d_i32(
    const int32_t *labels,
    int32_t H,
    int32_t W,
    int32_t max_label,
    double *out_cy, /* length max_label */
    double *out_cx  /* length max_label */
) {
    if (max_label <= 0) return;
    double *sy = (double *)calloc((size_t)max_label, sizeof(double));
    double *sx = (double *)calloc((size_t)max_label, sizeof(double));
    int64_t *cnt = (int64_t *)calloc((size_t)max_label, sizeof(int64_t));
    if (!sy || !sx || !cnt) {
        free(sy); free(sx); free(cnt);
        for (int32_t i = 0; i < max_label; ++i) { out_cy[i] = NAN; out_cx[i] = NAN; }
        return;
    }
    for (int32_t y = 0; y < H; ++y) {
        const int32_t *row = labels + (size_t)y * (size_t)W;
        double yd = (double)y;
        for (int32_t x = 0; x < W; ++x) {
            int32_t l = row[x];
            if (l > 0 && l <= max_label) {
                int32_t idx = l - 1;
                sy[idx] += yd;
                sx[idx] += (double)x;
                cnt[idx] += 1;
            }
        }
    }
    for (int32_t i = 0; i < max_label; ++i) {
        if (cnt[i] > 0) {
            double inv = 1.0 / (double)cnt[i];
            out_cy[i] = sy[i] * inv;
            out_cx[i] = sx[i] * inv;
        } else {
            out_cy[i] = NAN;
            out_cx[i] = NAN;
        }
    }
    free(sy); free(sx); free(cnt);
}

/* Exact match to scipy.ndimage.maximum_position(img, labels, 1..max_label):
 * uses >= in C-order (last tied maximum pixel wins), returns (0, 0) for empty labels. */
void maximum_position_2d_f64(
    const double *img,
    const int32_t *labels,
    int32_t H,
    int32_t W,
    int32_t max_label,
    int32_t *out_y, /* length max_label */
    int32_t *out_x  /* length max_label */
) {
    if (max_label <= 0) return;
    double *best = (double *)malloc((size_t)max_label * sizeof(double));
    uint8_t *seen = (uint8_t *)calloc((size_t)max_label, 1);
    if (!best || !seen) {
        free(best); free(seen);
        memset(out_y, 0, (size_t)max_label * sizeof(int32_t));
        memset(out_x, 0, (size_t)max_label * sizeof(int32_t));
        return;
    }
    for (int32_t i = 0; i < max_label; ++i) {
        best[i] = -INFINITY;
        out_y[i] = 0;
        out_x[i] = 0;
    }
    for (int32_t y = 0; y < H; ++y) {
        const int32_t *lrow = labels + (size_t)y * (size_t)W;
        const double *irow = img + (size_t)y * (size_t)W;
        for (int32_t x = 0; x < W; ++x) {
            int32_t l = lrow[x];
            if (l > 0 && l <= max_label) {
                int32_t idx = l - 1;
                double v = irow[x];
                if (!seen[idx] || v >= best[idx]) {
                    seen[idx] = 1;
                    best[idx] = v;
                    out_y[idx] = y;
                    out_x[idx] = x;
                }
            }
        }
    }
    free(best); free(seen);
}

/* Exact match to centrosome.outline.outline(labels) + per-label perimeter counts */
void outline_2d_i32(
    const int32_t *labels,
    int32_t H,
    int32_t W,
    int32_t max_label,
    int32_t *out_outline,    /* shape (H, W) */
    int32_t *out_perimeters  /* optional, length max_label */
) {
    if (out_perimeters && max_label > 0) {
        memset(out_perimeters, 0, (size_t)max_label * sizeof(int32_t));
    }
    for (int32_t y = 0; y < H; ++y) {
        const int32_t *row = labels + (size_t)y * (size_t)W;
        const int32_t *row_u = (y > 0) ? (row - W) : NULL;
        const int32_t *row_d = (y + 1 < H) ? (row + W) : NULL;
        int32_t *orow = out_outline + (size_t)y * (size_t)W;
        for (int32_t x = 0; x < W; ++x) {
            int32_t l = row[x];
            if (l == 0) {
                orow[x] = 0;
                continue;
            }
            int is_out = (y == 0 || y == H - 1 || x == 0 || x == W - 1);
            if (!is_out) {
                is_out = (row_u[x - 1] != l || row_u[x] != l || row_u[x + 1] != l ||
                          row[x - 1]   != l ||                   row[x + 1]   != l ||
                          row_d[x - 1] != l || row_d[x] != l || row_d[x + 1] != l);
            }
            if (is_out) {
                orow[x] = l;
                if (out_perimeters && l > 0 && l <= max_label) {
                    out_perimeters[l - 1] += 1;
                }
            } else {
                orow[x] = 0;
            }
        }
    }
}

/* Fast 8-connected label graph coloring in C99 (proper coloring so no two 8-adjacent
 * labels share a color; produces 0-ULP identical EDT & propagate results to centrosome). */
int color_labels_2d_i32(
    const int32_t *labels,
    int32_t H,
    int32_t W,
    int32_t max_label,
    int32_t *out_colors,    /* shape (H, W) */
    int32_t *out_max_color
) {
    if (max_label <= 0) {
        memset(out_colors, 0, (size_t)H * (size_t)W * sizeof(int32_t));
        *out_max_color = 0;
        return 0;
    }
    /* Build compact adjacency list using flat edge array with dynamic growth */
    size_t cap_edges = (size_t)max_label * 12 + 64;
    int32_t *eu = (int32_t *)malloc(cap_edges * sizeof(int32_t));
    int32_t *ev = (int32_t *)malloc(cap_edges * sizeof(int32_t));
    if (!eu || !ev) { free(eu); free(ev); return -1; }
    size_t n_edges = 0;

    /* Check forward 4 of 8 neighbors: (0,+1), (+1,-1), (+1,0), (+1,+1) */
    for (int32_t y = 0; y < H; ++y) {
        const int32_t *row = labels + (size_t)y * (size_t)W;
        const int32_t *row_d = (y + 1 < H) ? (row + W) : NULL;
        for (int32_t x = 0; x < W; ++x) {
            int32_t a = row[x];
            if (a <= 0 || a > max_label) continue;
            int32_t nbs[4] = {0, 0, 0, 0};
            int k = 0;
            if (x + 1 < W && row[x + 1] > 0 && row[x + 1] != a) nbs[k++] = row[x + 1];
            if (row_d) {
                if (x > 0 && row_d[x - 1] > 0 && row_d[x - 1] != a) nbs[k++] = row_d[x - 1];
                if (row_d[x] > 0 && row_d[x] != a) nbs[k++] = row_d[x];
                if (x + 1 < W && row_d[x + 1] > 0 && row_d[x + 1] != a) nbs[k++] = row_d[x + 1];
            }
            for (int j = 0; j < k; ++j) {
                int32_t b = nbs[j];
                if (b > max_label) continue;
                if (n_edges + 2 >= cap_edges) {
                    cap_edges *= 2;
                    int32_t *eu2 = (int32_t *)realloc(eu, cap_edges * sizeof(int32_t));
                    int32_t *ev2 = (int32_t *)realloc(ev, cap_edges * sizeof(int32_t));
                    if (!eu2 || !ev2) { free(eu2 ? eu2 : eu); free(ev2 ? ev2 : ev); return -1; }
                    eu = eu2; ev = ev2;
                }
                /* Quick local dedup against last pushed edge */
                if (n_edges > 0 && eu[n_edges - 1] == a && ev[n_edges - 1] == b) continue;
                eu[n_edges] = a; ev[n_edges] = b; ++n_edges;
            }
        }
    }

    int32_t *deg = (int32_t *)calloc((size_t)(max_label + 1), sizeof(int32_t));
    int32_t *head = (int32_t *)malloc((size_t)(max_label + 2) * sizeof(int32_t));
    int32_t *lcolor = (int32_t *)calloc((size_t)(max_label + 1), sizeof(int32_t));
    if (!deg || !head || !lcolor) {
        free(eu); free(ev); free(deg); free(head); free(lcolor); return -1;
    }
    for (size_t e = 0; e < n_edges; ++e) {
        deg[eu[e]]++;
        deg[ev[e]]++;
    }
    head[0] = 0;
    for (int32_t i = 1; i <= max_label + 1; ++i) head[i] = head[i - 1] + deg[i - 1];
    int32_t *adj = (int32_t *)malloc((size_t)(head[max_label + 1] + 1) * sizeof(int32_t));
    int32_t *cur = (int32_t *)malloc((size_t)(max_label + 1) * sizeof(int32_t));
    if (!adj || !cur) {
        free(eu); free(ev); free(deg); free(head); free(lcolor); free(adj); free(cur); return -1;
    }
    memcpy(cur, head, (size_t)(max_label + 1) * sizeof(int32_t));
    for (size_t e = 0; e < n_edges; ++e) {
        adj[cur[eu[e]]++] = ev[e];
        adj[cur[ev[e]]++] = eu[e];
    }
    free(eu); free(ev); free(deg); free(cur);

    /* Greedy coloring (highest-first or sequential with used-color stamp) */
    int32_t *used = (int32_t *)calloc((size_t)(max_label + 2), sizeof(int32_t));
    if (!used) { free(head); free(lcolor); free(adj); return -1; }
    int32_t max_c = 0;
    for (int32_t u = 1; u <= max_label; ++u) {
        int32_t s = head[u], e = head[u + 1];
        for (int32_t p = s; p < e; ++p) {
            int32_t c = lcolor[adj[p]];
            if (c > 0) used[c] = u;
        }
        int32_t c = 1;
        while (used[c] == u) ++c;
        lcolor[u] = c;
        if (c > max_c) max_c = c;
    }
    free(used); free(head); free(adj);

    size_t n_pix = (size_t)H * (size_t)W;
    for (size_t i = 0; i < n_pix; ++i) {
        int32_t l = labels[i];
        out_colors[i] = (l > 0 && l <= max_label) ? lcolor[l] : 0;
    }
    free(lcolor);
    *out_max_color = max_c;
    return 0;
}

/* Fused 1-pass RadialDistribution geometry extraction: replaces np.nonzero + 8 temp arrays */
int64_t radial_geom_extract_2d(
    const int32_t *labels,
    const int32_t *cl,
    const double *ic,
    const double *jc,
    const double *norm_dist,
    const uint8_t *good_mask,
    int32_t H,
    int32_t W,
    int32_t bin_count,
    int32_t *out_pix_idx,
    int32_t *out_obj_idx,
    int32_t *out_bin,
    int32_t *out_wedge
) {
    int64_t k = 0;
    for (int32_t y = 0; y < H; ++y) {
        size_t row_off = (size_t)y * (size_t)W;
        for (int32_t x = 0; x < W; ++x) {
            size_t pos = row_off + (size_t)x;
            if (!good_mask[pos]) continue;
            if (out_pix_idx != NULL) {
                int32_t c_lbl = cl[pos] - 1;
                double icy = ic[c_lbl];
                double jcx = jc[c_lbl];
                int32_t b = (int32_t)(norm_dist[pos] * (double)bin_count);
                if (b > bin_count) b = bin_count;
                int32_t im = (y > icy) ? 1 : 0;
                int32_t jm = (x > jcx) ? 2 : 0;
                int32_t am = (fabs((double)y - icy) > fabs((double)x - jcx)) ? 4 : 0;
                out_pix_idx[k] = (int32_t)pos;
                out_obj_idx[k] = labels[pos] - 1;
                out_bin[k] = b;
                out_wedge[k] = im + jm + am;
            }
            ++k;
        }
    }
    return k;
}

/* Exact 0-ULP C99 kernel for MeasureObjectNeighbors (2D, distance <= 5):
 * Computes exact neighbor_count, percent_touching numerator (pixel_count),
 * and sorted deduplicated (first_obj, second_obj) relate edges in 1 pass. */
int neighbors_overlap_2d_i32(
    const int32_t *labels,
    const int32_t *neighbor_labels,
    const int32_t *outline,
    int32_t H,
    int32_t W,
    int32_t nobjects,
    int32_t nneighbors,
    const int32_t *object_numbers, /* length n_obj_nums, values in 0..nobjects */
    int32_t n_obj_nums,
    int32_t neighbors_are_objects,
    int32_t is_dist1_self,         /* 1 if distance==1 and neighbors_are_objects -> only outline can reach */
    int32_t n_strel,
    const int32_t *strel_dy,
    const int32_t *strel_dx,
    int32_t n_strel_t,
    const int32_t *strel_t_dy,
    const int32_t *strel_t_dx,
    double *out_neighbor_counts,   /* length nobjects, zeroed by caller */
    double *out_pixel_counts,      /* length nobjects, zeroed by caller */
    int32_t max_edges,
    int32_t *out_edge_first,
    int32_t *out_edge_second,
    int32_t *out_n_edges
) {
    if (nobjects <= 0 || nneighbors <= 0 || n_obj_nums <= 0) {
        *out_n_edges = 0;
        return 0;
    }
    /* Map 1-based label L -> compact active index 0..n_active-1 (-1 if not in object_numbers) */
    int32_t *lbl_to_act = (int32_t *)malloc((size_t)(nobjects + 1) * sizeof(int32_t));
    if (!lbl_to_act) return -1;
    for (int32_t i = 0; i <= nobjects; ++i) lbl_to_act[i] = -1;
    int32_t n_active = 0;
    for (int32_t i = 0; i < n_obj_nums; ++i) {
        int32_t l = object_numbers[i];
        if (l > 0 && l <= nobjects && lbl_to_act[l] < 0) {
            lbl_to_act[l] = n_active++;
        }
    }
    if (n_active == 0) {
        free(lbl_to_act);
        *out_n_edges = 0;
        return 0;
    }

    size_t row_words = (size_t)((nneighbors + 64) >> 6);
    size_t adj_bytes = (size_t)n_active * row_words * sizeof(uint64_t);
    if (adj_bytes > 64ULL * 1024ULL * 1024ULL) {
        free(lbl_to_act);
        return -2; /* Fallback to Python for ultra-dense >20k object FOV */
    }
    uint64_t *adj_bits = (uint64_t *)calloc((size_t)n_active * row_words, sizeof(uint64_t));
    if (!adj_bits) {
        free(lbl_to_act);
        return -1;
    }

    /* When objects are their own neighbors, a non-outline pixel whose whole search disk carries its own label adds
     * nothing. run[i] = equal-label pixels up to and including i along the row; hw[dy] = disk half-width. */
    int32_t dmax = -1;
    int32_t *run = NULL, *hw = NULL;
    if (neighbors_are_objects && !is_dist1_self &&
        (labels == neighbor_labels || memcmp(labels, neighbor_labels, (size_t)H * (size_t)W * sizeof(int32_t)) == 0)) {
        dmax = 0;
        for (int32_t k = 0; k < n_strel; ++k) {
            int32_t ady = strel_dy[k] < 0 ? -strel_dy[k] : strel_dy[k];
            if (ady > dmax) dmax = ady;
        }
        run = (int32_t *)malloc((size_t)H * (size_t)W * sizeof(int32_t));
        hw = (int32_t *)calloc((size_t)(2 * dmax + 1), sizeof(int32_t));
        if (!run || !hw) {
            free(run); free(hw); free(adj_bits); free(lbl_to_act);
            return -1;
        }
        for (int32_t k = 0; k < n_strel; ++k) {
            int32_t adx = strel_dx[k] < 0 ? -strel_dx[k] : strel_dx[k];
            if (adx > hw[strel_dy[k] + dmax]) hw[strel_dy[k] + dmax] = adx;
        }
        for (int32_t y = 0; y < H; ++y) {
            const int32_t *lr = labels + (size_t)y * (size_t)W;
            int32_t *rr = run + (size_t)y * (size_t)W;
            int32_t c = 0;
            for (int32_t x = 0; x < W; ++x) {
                c = (x > 0 && lr[x] == lr[x - 1]) ? c + 1 : 1;
                rr[x] = c;
            }
        }
    }

    for (int32_t y = 0; y < H; ++y) {
        size_t yw = (size_t)y * (size_t)W;
        const int32_t *lrow = labels + yw;
        const int32_t *orow = outline + yw;
        for (int32_t x = 0; x < W; ++x) {
            int32_t L = lrow[x];
            if (L <= 0 || L > nobjects) continue;
            int32_t act = lbl_to_act[L];
            if (act < 0) continue;

            int is_out = (orow[x] == L);
            if (dmax >= 0 && !is_out) {
                int uniform = 1;
                for (int32_t dy = -dmax; dy <= dmax; ++dy) {
                    int32_t ny = y + dy;
                    if ((uint32_t)ny >= (uint32_t)H) continue;
                    int32_t h = hw[dy + dmax];
                    int32_t xr = (x + h < W) ? x + h : W - 1;
                    int32_t xl = (x - h > 0) ? x - h : 0;
                    size_t e = (size_t)ny * (size_t)W + (size_t)xr;
                    if (labels[e] != L || run[e] < xr - xl + 1) { uniform = 0; break; }
                }
                if (uniform) continue;
            }

            /* 1. Neighbor count & edge detection via symmetric strel_disk(distance) */
            if (!is_dist1_self || is_out) {
                uint64_t *bits = adj_bits + (size_t)act * row_words;
                for (int32_t k = 0; k < n_strel; ++k) {
                    int32_t ny = y + strel_dy[k];
                    int32_t nx = x + strel_dx[k];
                    if ((uint32_t)ny >= (uint32_t)H || (uint32_t)nx >= (uint32_t)W) continue;
                    int32_t N = neighbor_labels[(size_t)ny * (size_t)W + (size_t)nx];
                    if (N > 0 && N <= nneighbors && (!neighbors_are_objects || N != L)) {
                        bits[(size_t)N >> 6] |= (1ULL << (N & 63));
                    }
                }
            }

            /* 2. Touching outline pixel count via symmetric strel_disk(distance + 0.5) */
            if (is_out) {
                int hit = 0;
                if (neighbors_are_objects) {
                    for (int32_t k = 0; k < n_strel_t; ++k) {
                        int32_t ny = y + strel_t_dy[k];
                        int32_t nx = x + strel_t_dx[k];
                        if ((uint32_t)ny >= (uint32_t)H || (uint32_t)nx >= (uint32_t)W) continue;
                        int32_t v = labels[(size_t)ny * (size_t)W + (size_t)nx];
                        if (v != 0 && v != L) { hit = 1; break; }
                    }
                } else {
                    for (int32_t k = 0; k < n_strel_t; ++k) {
                        int32_t ny = y + strel_t_dy[k];
                        int32_t nx = x + strel_t_dx[k];
                        if ((uint32_t)ny >= (uint32_t)H || (uint32_t)nx >= (uint32_t)W) continue;
                        if (neighbor_labels[(size_t)ny * (size_t)W + (size_t)nx] != 0) { hit = 1; break; }
                    }
                }
                if (hit) out_pixel_counts[L - 1] += 1.0;
            }
        }
    }

    /* Emit counts & sorted edges in exact object_numbers iteration order */
    int32_t n_edges = 0;
    for (int32_t i = 0; i < n_obj_nums; ++i) {
        int32_t L = object_numbers[i];
        if (L <= 0 || L > nobjects) continue;
        int32_t act = lbl_to_act[L];
        const uint64_t *bits = adj_bits + (size_t)act * row_words;
        int32_t nc = 0;
        for (size_t w = 0; w < row_words; ++w) {
            uint64_t word = bits[w];
            while (word) {
                int bit = __builtin_ctzll(word);
                int32_t N = (int32_t)(w * 64 + (size_t)bit);
                if (N > 0 && N <= nneighbors) {
                    ++nc;
                    if (n_edges < max_edges) {
                        out_edge_first[n_edges] = L;
                        out_edge_second[n_edges] = N;
                    }
                    ++n_edges;
                }
                word &= (word - 1);
            }
        }
        out_neighbor_counts[L - 1] = (double)nc;
    }

    free(run);
    free(hw);
    free(adj_bits);
    free(lbl_to_act);
    *out_n_edges = n_edges;
    return (n_edges <= max_edges) ? 0 : 1; /* 1 = caller should retry with larger edge buffer */
}

/* --------------------------------------------------------------------------
 * 13. Round-3 Kernels:
 *     - unique_pos_labels_i32 + haralick_build_obj_csr_2d / haralick_objects_csr_2d_u8
 *     - propagate_zero_within_labels_2d / propagate_zero_mask_2d (exact 8-conn Dijkstra)
 *     - smooth_with_noise_f64 / sum_of_entropies_prep_f64 (cached seed-0 Gaussian)
 *     - edt_binary_2d_f64 (exact 2-pass Felzenszwalb-Huttenlocher 2D binary EDT)
 *     - min_pos_diff_f32 (4-pass radix sort for skimage.filters.threshold_li tolerance)
 *     - fill_holes_prep_2d_i32 (fast 4-conn background CC + graph builder for fill_labeled_holes)
 *     - separable_conv2d_edge_norm_f64 (fused IdentifyPrimaryObjects.smooth_image)
 *     - sizeshape_core_2d_i32 (MeasureObjectSizeShape moments, perimeter, Euler, EDT radii)
 * -------------------------------------------------------------------------- */

int32_t unique_pos_labels_i32(
    const int32_t *labels,
    int64_t N,
    int32_t *out_unique,
    int32_t max_out
) {
    int32_t max_lbl = 0;
    for (int64_t i = 0; i < N; ++i) {
        int32_t v = labels[i];
        if (v < 0) return -1;
        if (v > max_lbl) max_lbl = v;
    }
    if (max_lbl == 0) return 0;
    if (max_lbl > 262144) return -2;
    uint8_t *seen = (uint8_t *)calloc((size_t)(max_lbl + 1), sizeof(uint8_t));
    if (!seen) return -1;
    for (int64_t i = 0; i < N; ++i) {
        int32_t v = labels[i];
        if (v > 0) seen[v] = 1;
    }
    int32_t cnt = 0;
    for (int32_t l = 1; l <= max_lbl; ++l) {
        if (seen[l]) {
            if (out_unique && cnt < max_out) out_unique[cnt] = l;
            ++cnt;
        }
    }
    free(seen);
    return cnt;
}

int64_t haralick_build_obj_csr_2d(
    const int32_t *labels,
    int32_t H,
    int32_t W,
    int32_t max_label,
    const int32_t *unique_labels,
    int32_t n_unique,
    int32_t *out_obj_off, /* n_unique + 1 */
    int32_t *out_px_r,    /* NULL on count pass, else total_fg */
    int32_t *out_px_c     /* NULL on count pass, else total_fg */
) {
    if (n_unique <= 0) {
        if (out_obj_off) out_obj_off[0] = 0;
        return 0;
    }
    int32_t *rev = (int32_t *)malloc((size_t)(max_label + 1) * sizeof(int32_t));
    int32_t *cnt = (int32_t *)calloc((size_t)n_unique, sizeof(int32_t));
    if (!rev || !cnt) { free(rev); free(cnt); return -1; }
    for (int32_t i = 0; i <= max_label; ++i) rev[i] = -1;
    for (int32_t u = 0; u < n_unique; ++u) rev[unique_labels[u]] = u;

    int64_t total_fg = 0;
    for (int32_t r = 0; r < H; ++r) {
        const int32_t *lrow = labels + (int64_t)r * W;
        for (int32_t c = 0; c < W; ++c) {
            int32_t lbl = lrow[c];
            if (lbl <= 0 || lbl > max_label) continue;
            int32_t u = rev[lbl];
            if (u >= 0) {
                cnt[u]++;
                total_fg++;
            }
        }
    }
    out_obj_off[0] = 0;
    for (int32_t u = 0; u < n_unique; ++u) {
        out_obj_off[u + 1] = out_obj_off[u] + cnt[u];
    }
    if (out_px_r && out_px_c && total_fg > 0) {
        int32_t *cur = (int32_t *)malloc((size_t)n_unique * sizeof(int32_t));
        if (!cur) { free(rev); free(cnt); return -1; }
        memcpy(cur, out_obj_off, (size_t)n_unique * sizeof(int32_t));
        for (int32_t r = 0; r < H; ++r) {
            const int32_t *lrow = labels + (int64_t)r * W;
            for (int32_t c = 0; c < W; ++c) {
                int32_t lbl = lrow[c];
                if (lbl <= 0 || lbl > max_label) continue;
                int32_t u = rev[lbl];
                if (u >= 0) {
                    int32_t pos = cur[u]++;
                    out_px_r[pos] = r;
                    out_px_c[pos] = c;
                }
            }
        }
        free(cur);
    }
    free(rev);
    free(cnt);
    return total_fg;
}

/* compute_haralick_13_from_sparse for a symmetric matrix given as unordered pairs in first-touch order.
 * Entry t stands for code (i, j) followed by (j, i), each with count cnt[t]; for i == j it is the single diagonal
 * entry with count 2 * cnt[t]. Every sum receives the same terms in the same order as the entry-by-entry version. */
static void compute_haralick_13_from_pairs(
    const uint16_t *code,
    const int32_t *cnt,
    int32_t n_pairs,
    int32_t maxv,
    int64_t T,
    double *out13
) {
    double px[256], log2_px[256], px_plus_y[512], px_minus_y[256];
    memset(px, 0, (size_t)maxv * sizeof(double));
    memset(px_plus_y, 0, (size_t)(2 * maxv) * sizeof(double));
    memset(px_minus_y, 0, (size_t)maxv * sizeof(double));

    double dT = (double)T;
    /* cnt / T and p * log2(p) depend only on the count: compute them once for the common small counts */
    double p_small[64], plogp_small[64];
    uint64_t have = 0;
    double f0_asm = 0.0, f4_idm = 0.0, f8_ent = 0.0, sum_ij_p = 0.0;
    for (int32_t t = 0; t < n_pairs; ++t) {
        int32_t i = code[t] >> 8, j = code[t] & 0xFF;
        int32_t c = (i == j) ? 2 * cnt[t] : cnt[t];
        double p, plogp;
        if (c < 64) {
            if (!((have >> c) & 1u)) {
                double q = (double)c / dT;
                p_small[c] = q;
                plogp_small[c] = q * log2(q);
                have |= (uint64_t)1 << c;
            }
            p = p_small[c];
            plogp = plogp_small[c];
        } else {
            p = (double)c / dT;
            plogp = p * log2(p);
        }
        int32_t diff = (i > j) ? i - j : j - i;
        double pp = p * p;
        double idm = p / (1.0 + (double)(diff * diff));
        double ijp = (double)(i * j) * p;
        px[i] += p;
        px_plus_y[i + j] += p;
        px_minus_y[diff] += p;
        f0_asm += pp;
        f4_idm += idm;
        f8_ent -= plogp;
        sum_ij_p += ijp;
        if (i != j) {
            px[j] += p;
            px_plus_y[i + j] += p;
            px_minus_y[diff] += p;
            f0_asm += pp;
            f4_idm += idm;
            f8_ent -= plogp;
            sum_ij_p += ijp;
        }
    }

    double ux = 0.0, ux2 = 0.0, HX = 0.0;
    for (int32_t i = 0; i < maxv; ++i) {
        double pi = px[i];
        if (pi > 0.0) {
            ux += pi * (double)i;
            ux2 += pi * (double)(i * i);
            double l2 = log2(pi);
            log2_px[i] = l2;
            HX -= pi * l2;
        } else {
            log2_px[i] = 0.0;
        }
    }
    double vx = ux2 - ux * ux;
    double sx = (vx > 0.0) ? sqrt(vx) : 0.0;

    double f1_con = 0.0, f10_dent = 0.0, sum_dm = 0.0, sum_dm2 = 0.0;
    for (int32_t k = 0; k < maxv; ++k) {
        double pk = px_minus_y[k];
        sum_dm += pk;
        sum_dm2 += pk * pk;
        if (pk > 0.0) {
            f1_con += (double)(k * k) * pk;
            f10_dent -= pk * log2(pk);
        }
    }
    double mean_dm = sum_dm / (double)maxv;
    double f9_dvar = (sum_dm2 / (double)maxv) - mean_dm * mean_dm;

    double f5_savg = 0.0, sum_tk2_p = 0.0, f7_sent = 0.0;
    for (int32_t k = 0; k < 2 * maxv; ++k) {
        double pk = px_plus_y[k];
        if (pk > 0.0) {
            f5_savg += (double)k * pk;
            sum_tk2_p += (double)(k * k) * pk;
            f7_sent -= pk * log2(pk);
        }
    }
    double f6_svar = sum_tk2_p - f5_savg * f5_savg;

    double HXY1 = 0.0;
    for (int32_t t = 0; t < n_pairs; ++t) {
        int32_t i = code[t] >> 8, j = code[t] & 0xFF;
        int32_t c = (i == j) ? 2 * cnt[t] : cnt[t];
        double p = (c < 64) ? p_small[c] : (double)c / dT;
        double term = p * (log2_px[i] + log2_px[j]);
        HXY1 -= term;
        if (i != j) HXY1 -= term;
    }
    double HXY2 = 2.0 * HX;

    double f2_corr = (sx == 0.0) ? 1.0 : ((1.0 / sx / sx) * (sum_ij_p - ux * ux));
    double f11_im1 = (HX == 0.0) ? (f8_ent - HXY1) : ((f8_ent - HXY1) / HX);
    double arg12 = 1.0 - exp(-2.0 * (HXY2 - f8_ent));
    double f12_im2 = (arg12 > 0.0) ? sqrt(arg12) : 0.0;

    const double f[13] = {f0_asm, f1_con, f2_corr, vx, f4_idm, f5_savg, f6_svar, f7_sent, f8_ent, f9_dvar, f10_dent,
                          f11_im1, f12_im2};
    for (int k = 0; k < 13; ++k) out13[k] = isfinite(f[k]) ? f[k] : 0.0;
}

/* Pair keys for one pixel run: key = min << 8 | max (< 256 when either value is 0).
 * May read a/b and write key up to 31 elements past the run; every buffer is padded for that. */
static inline void pair_keys_u8(const uint8_t *a, const uint8_t *b, int32_t n, uint16_t *key) {
#ifdef __AVX2__
    for (int32_t i = 0; i < n; i += 32) {
        __m256i x = _mm256_loadu_si256((const __m256i *)(a + i)), y = _mm256_loadu_si256((const __m256i *)(b + i));
        __m256i lo = _mm256_permute4x64_epi64(_mm256_min_epu8(x, y), 0xD8);
        __m256i hi = _mm256_permute4x64_epi64(_mm256_max_epu8(x, y), 0xD8);
        _mm256_storeu_si256((__m256i *)(key + i), _mm256_unpacklo_epi8(hi, lo));
        _mm256_storeu_si256((__m256i *)(key + i + 16), _mm256_unpackhi_epi8(hi, lo));
    }
#else
    for (int32_t i = 0; i < n; ++i) {
        uint8_t x = a[i], y = b[i], lo = (x < y) ? x : y, hi = (x < y) ? y : x;
        key[i] = (uint16_t)(((uint16_t)lo << 8) | hi);
    }
#endif
}

int haralick_objects_csr_2d_u8(
    const uint8_t *img_u8,
    const int32_t *labels,
    int32_t H,
    int32_t W,
    const int32_t *unique_labels,
    int32_t n_unique,
    const int32_t *obj_off,
    const int32_t *px_r,
    const int32_t *px_c,
    const int32_t *scales,
    int32_t n_scales,
    double *out_feats /* shape (n_scales, 4, 13, n_unique) */
) {
    (void)labels; (void)unique_labels;
    if (n_unique <= 0 || n_scales <= 0) return 0;
    int32_t dmax = 0, max_px = 0;
    for (int32_t si = 0; si < n_scales; ++si) {
        if (scales[si] < 0) return -1;
        if (scales[si] > dmax) dmax = scales[si];
    }
    if (dmax > H && dmax > W) dmax = (H > W) ? H : W; /* larger offsets never land in the image */
    for (int32_t u = 0; u < n_unique; ++u) {
        int32_t k = obj_off[u + 1] - obj_off[u];
        if (k > max_px) max_px = k;
    }
    /* Each object is copied into a zero-filled patch with a dmax margin. A zero neighbor then means "outside the
     * object, outside the image, or gray level 0", which are exactly the pairs that are skipped, so no bounds or
     * label checks are needed. The symmetric matrix is counted as unordered pairs, in 4 interleaved sub-histograms
     * (neighboring pixels often hit the same cell). Counting backwards leaves each pair's first occurrence in
     * `pos`; its order and orientation fix the order in which the two matrix entries are summed. */
    size_t patch_cap = ((size_t)H + (size_t)dmax) * ((size_t)W + 2 * (size_t)dmax);
    int32_t (*cm)[4] = (int32_t (*)[4])calloc(65536, sizeof(*cm));
    int32_t *pos = (int32_t *)malloc(65536 * sizeof(int32_t));
    int32_t *first = (int32_t *)malloc(65538 * sizeof(int32_t));
    uint16_t *touched = (uint16_t *)malloc(65538 * sizeof(uint16_t));
    int32_t *pair_cnt = (int32_t *)malloc(65538 * sizeof(int32_t));
    uint8_t *patch = (uint8_t *)calloc(patch_cap + 64, 1);
    int32_t *off = (int32_t *)malloc(((size_t)max_px + 1) * sizeof(int32_t));
    int32_t *run_o = (int32_t *)malloc(((size_t)max_px + 1) * sizeof(int32_t));
    int32_t *run_n = (int32_t *)malloc(((size_t)max_px + 1) * sizeof(int32_t));
    uint16_t *key = (uint16_t *)malloc(((size_t)max_px + 64) * sizeof(uint16_t));
    int rc = -1;
    if (!cm || !pos || !first || !touched || !pair_cnt || !patch || !off || !run_o || !run_n || !key) goto done;

    size_t total_out = (size_t)n_scales * 4 * 13 * (size_t)n_unique;
    memset(out_feats, 0, total_out * sizeof(double));

    for (int32_t u = 0; u < n_unique; ++u) {
        int32_t p_start = obj_off[u];
        int32_t p_end = obj_off[u + 1];
        if (p_end <= p_start) continue;

        int32_t r0 = px_r[p_start], c0 = W, c1 = 0; /* CSR pixels are in raster order */
        for (int32_t p = p_start; p < p_end; ++p) {
            if (px_c[p] < c0) c0 = px_c[p];
            if (px_c[p] > c1) c1 = px_c[p];
        }
        int32_t stride = (c1 - c0 + 1) + 2 * dmax;
        int32_t n_px = p_end - p_start, n_run = 0, prev = -2;
        uint8_t mv = 0;
        for (int32_t p = p_start; p < p_end; ++p) {
            uint8_t v = img_u8[(int64_t)px_r[p] * W + px_c[p]];
            if (v > mv) mv = v;
            int32_t o = (px_r[p] - r0) * stride + (px_c[p] - c0) + dmax;
            patch[o] = v;
            off[p - p_start] = o;
            if (o != prev + 1) { run_o[n_run] = o; run_n[n_run++] = 0; }
            run_n[n_run - 1]++;
            prev = o;
        }

        for (int32_t si = 0; si < n_scales && mv > 0; ++si) {
            int32_t d = scales[si];
            const int32_t drs[4] = {0, d, d, d};
            const int32_t dcs[4] = {d, d, 0, -d};
            double tmp_feats[4][13];
            int all_ok = (d <= dmax);

            for (int dir = 0; dir < 4 && all_ok; ++dir) {
                int64_t delta = (int64_t)drs[dir] * stride + dcs[dir];
                int32_t m = 0;
                for (int32_t q = 0; q < n_run; ++q) {
                    pair_keys_u8(patch + run_o[q], patch + run_o[q] + delta, run_n[q], key + m);
                    m += run_n[q];
                }
                for (int32_t t = n_px - 1; t >= 0; --t) {
                    uint32_t k = key[t];
                    cm[k][t & 3]++;
                    pos[k] = t;
                }
                int32_t n_first = 0;
                for (int32_t t = 0; t < n_px; ++t) {
                    first[n_first] = t;
                    n_first += (pos[key[t]] == t);
                }
                int32_t n_touch = 0;
                int64_t T = 0;
                for (int32_t t = 0; t < n_first; ++t) {
                    uint32_t k = key[first[t]];
                    int32_t c = cm[k][0] + cm[k][1] + cm[k][2] + cm[k][3];
                    memset(cm[k], 0, sizeof(cm[k]));
                    if (k < 256) continue; /* one side is 0 or outside */
                    int32_t o = off[first[t]];
                    touched[n_touch] = (uint16_t)(((uint16_t)patch[o] << 8) | patch[o + delta]);
                    pair_cnt[n_touch++] = c;
                    T += 2 * (int64_t)c;
                }
                if (T == 0) {
                    all_ok = 0;
                    break;
                }
                compute_haralick_13_from_pairs(touched, pair_cnt, n_touch, (int32_t)mv + 1, T, tmp_feats[dir]);
            }

            if (all_ok) {
                for (int dir = 0; dir < 4; ++dir) {
                    for (int f = 0; f < 13; ++f) {
                        size_t idx = ((((size_t)si * 4 + (size_t)dir) * 13 + (size_t)f) * (size_t)n_unique) + (size_t)u;
                        out_feats[idx] = tmp_feats[dir][f];
                    }
                }
            }
        }
        for (int32_t q = 0; q < n_run; ++q) memset(patch + run_o[q], 0, (size_t)run_n[q]);
    }
    rc = 0;
done:
    free(cm); free(pos); free(first); free(touched); free(pair_cnt); free(patch); free(off);
    free(run_o); free(run_n); free(key);
    return rc;
}

typedef struct {
    double dist;
    int32_t label;
    int32_t y;
    int32_t x;
} PropNode;

static inline int prop_node_less(PropNode a, PropNode b) {
    if (a.dist != b.dist) return a.dist < b.dist;
    if (a.label != b.label) return a.label < b.label;
    if (a.y != b.y) return a.y < b.y;
    return a.x < b.x;
}

static inline void prop_heap_push(PropNode *heap, int64_t *sz, PropNode val) {
    int64_t i = (*sz)++;
    while (i > 0) {
        int64_t p = (i - 1) >> 1;
        if (!prop_node_less(val, heap[p])) break;
        heap[i] = heap[p];
        i = p;
    }
    heap[i] = val;
}

static inline PropNode prop_heap_pop(PropNode *heap, int64_t *sz) {
    PropNode res = heap[0];
    int64_t n = --(*sz);
    if (n > 0) {
        PropNode last = heap[n];
        int64_t i = 0;
        for (;;) {
            int64_t l = (i << 1) + 1;
            if (l >= n) break;
            int64_t r = l + 1;
            int64_t best = (r < n && prop_node_less(heap[r], heap[l])) ? r : l;
            if (!prop_node_less(heap[best], last)) break;
            heap[i] = heap[best];
            i = best;
        }
        heap[i] = last;
    }
    return res;
}

typedef struct {
    int32_t *v;
    int64_t n, cap;
} IdxBucket;

static inline int idx_bucket_push(IdxBucket *b, int32_t x) {
    if (b->n == b->cap) {
        int64_t nc = b->cap ? b->cap * 2 : 4096;
        int32_t *nv = (int32_t *)realloc(b->v, (size_t)nc * sizeof(int32_t));
        if (!nv) return -1;
        b->v = nv;
        b->cap = nc;
    }
    b->v[b->n++] = x;
    return 0;
}

/* Exact 0-ULP replacement for the ncolors loop of centrosome.propagate(zeros, center_labels, cmask, 1)
 * when center_object_name is None (each label L propagates strictly within labels == L).
 *
 * The result is the shortest 8-connected path length (steps 1 and sqrt(2), summed left to right) to a seed of the
 * same label. Rounded addition is monotone, so that minimum does not depend on the order in which equal or nearby
 * nodes are settled. Every step is >= 1, so nodes whose distances share an integer part cannot improve each other:
 * they are settled as a batch, and new distances land at most two integer buckets ahead. */
int propagate_zero_within_labels_2d(
    const int32_t *labels,
    const int32_t *seed_labels,
    int32_t H,
    int32_t W,
    int32_t *out_cl,
    double *out_dist
) {
    int64_t N = (int64_t)H * (int64_t)W;
    if (N <= 0) return 0;
    int64_t PW = (int64_t)W + 2, PN = PW * ((int64_t)H + 2);
    if (PN > INT32_MAX) return -1;
    /* lab: label with a zero border; set to 0 once a pixel is settled */
    int32_t *lab = (int32_t *)calloc((size_t)PN, sizeof(int32_t));
    double *best = (double *)malloc((size_t)PN * sizeof(double));
    IdxBucket bk[3] = {{NULL, 0, 0}, {NULL, 0, 0}, {NULL, 0, 0}};
    int rc = -1;
    if (!lab || !best) goto done;
    for (int64_t i = 0; i < PN; ++i) best[i] = INFINITY;
    for (int32_t y = 0; y < H; ++y) {
        const int32_t *lr = labels + (int64_t)y * W, *sr = seed_labels + (int64_t)y * W;
        int64_t po = ((int64_t)y + 1) * PW + 1;
        for (int32_t x = 0; x < W; ++x) {
            int32_t l = lr[x];
            if (l <= 0) continue;
            lab[po + x] = l;
            if (sr[x] == l) {
                best[po + x] = 0.0;
                if (idx_bucket_push(&bk[0], (int32_t)(po + x)) != 0) goto done;
            }
        }
    }

    const double SQRT2 = 1.41421356237309504880;
    const int64_t nb_off[8] = {-PW - 1, -PW, -PW + 1, -1, 1, PW - 1, PW, PW + 1};
    const double nb_w[8] = {SQRT2, 1.0, SQRT2, 1.0, 1.0, SQRT2, 1.0, SQRT2};
    for (int64_t level = 0; bk[0].n + bk[1].n + bk[2].n > 0; ++level) {
        IdxBucket *cur = &bk[level % 3];
        for (int64_t t = 0; t < cur->n; ++t) {
            int32_t idx = cur->v[t];
            int32_t l = lab[idx];
            if (l == 0) continue; /* already settled from a shorter entry */
            lab[idx] = 0;
            double d = best[idx];
            for (int k = 0; k < 8; ++k) {
                int64_t ni = idx + nb_off[k];
                if (lab[ni] != l) continue;
                double nd = d + nb_w[k];
                if (nd < best[ni]) {
                    best[ni] = nd;
                    if (idx_bucket_push(&bk[(int64_t)nd % 3], (int32_t)ni) != 0) goto done;
                }
            }
        }
        cur->n = 0;
    }

    for (int32_t y = 0; y < H; ++y) {
        const int32_t *lr = labels + (int64_t)y * W;
        const double *br = best + ((int64_t)y + 1) * PW + 1;
        int32_t *cr = out_cl + (int64_t)y * W;
        double *dr = out_dist + (int64_t)y * W;
        for (int32_t x = 0; x < W; ++x) {
            int reached = br[x] != INFINITY;
            cr[x] = reached ? lr[x] : 0;
            dr[x] = reached ? br[x] : (lr[x] > 0 ? -1.0 : 0.0);
        }
    }
    rc = 0;
done:
    free(lab); free(best); free(bk[0].v); free(bk[1].v); free(bk[2].v);
    return rc;
}

/* Exact 0-ULP replacement for centrosome.propagate(zeros, seed_labels, mask, 1) */
int propagate_zero_mask_2d(
    const int32_t *seed_labels,
    const uint8_t *mask,
    int32_t H,
    int32_t W,
    int32_t *out_cl,
    double *out_dist
) {
    int64_t N = (int64_t)H * (int64_t)W;
    int64_t n_fg = 0;
    for (int64_t i = 0; i < N; ++i) {
        if (mask[i]) ++n_fg;
    }
    memset(out_cl, 0, (size_t)N * sizeof(int32_t));
    for (int64_t i = 0; i < N; ++i) {
        out_dist[i] = (seed_labels[i] > 0) ? 0.0 : -1.0;
        if (seed_labels[i] > 0) out_cl[i] = seed_labels[i];
    }
    if (n_fg == 0) return 0;

    double *best_d = (double *)malloc((size_t)N * sizeof(double));
    int32_t *best_l = (int32_t *)malloc((size_t)N * sizeof(int32_t));
    uint8_t *settled = (uint8_t *)calloc((size_t)N, sizeof(uint8_t));
    int64_t heap_cap = n_fg * 4 + 16;
    PropNode *heap = (PropNode *)malloc((size_t)heap_cap * sizeof(PropNode));
    if (!best_d || !best_l || !settled || !heap) {
        free(best_d); free(best_l); free(settled); free(heap);
        return -1;
    }
    for (int64_t i = 0; i < N; ++i) {
        best_d[i] = INFINITY;
        best_l[i] = INT32_MAX;
    }

    int64_t hsz = 0;
    for (int32_t y = 0; y < H; ++y) {
        int64_t base = (int64_t)y * W;
        for (int32_t x = 0; x < W; ++x) {
            int64_t idx = base + x;
            int32_t sl = seed_labels[idx];
            if (sl != 0 && mask[idx]) {
                best_d[idx] = 0.0;
                best_l[idx] = sl;
                PropNode nd = {0.0, sl, y, x};
                prop_heap_push(heap, &hsz, nd);
            }
        }
    }

    const double SQRT2 = 1.41421356237309504880;
    while (hsz > 0) {
        PropNode cur = prop_heap_pop(heap, &hsz);
        int64_t idx = (int64_t)cur.y * W + cur.x;
        if (settled[idx]) continue;
        settled[idx] = 1;
        out_cl[idx] = cur.label;
        out_dist[idx] = cur.dist;

        for (int32_t dy = -1; dy <= 1; ++dy) {
            int32_t ny = cur.y + dy;
            if ((uint32_t)ny >= (uint32_t)H) continue;
            for (int32_t dx = -1; dx <= 1; ++dx) {
                if (dy == 0 && dx == 0) continue;
                int32_t nx = cur.x + dx;
                if ((uint32_t)nx >= (uint32_t)W) continue;
                int64_t nidx = (int64_t)ny * W + nx;
                if (settled[nidx] || !mask[nidx]) continue;
                double ndist = cur.dist + ((dy != 0 && dx != 0) ? SQRT2 : 1.0);
                if (ndist < best_d[nidx] || (ndist == best_d[nidx] && cur.label < best_l[nidx])) {
                    best_d[nidx] = ndist;
                    best_l[nidx] = cur.label;
                    if (hsz >= heap_cap) {
                        heap_cap *= 2;
                        PropNode *nh = (PropNode *)realloc(heap, (size_t)heap_cap * sizeof(PropNode));
                        if (!nh) { free(best_d); free(best_l); free(settled); free(heap); return -1; }
                        heap = nh;
                    }
                    PropNode nxt = {ndist, cur.label, ny, nx};
                    prop_heap_push(heap, &hsz, nxt);
                }
            }
        }
    }
    /* Match centrosome.propagate line 72: labels_out[labels > 0] = labels[labels > 0] */
    for (int64_t i = 0; i < N; ++i) {
        if (seed_labels[i] > 0) out_cl[i] = seed_labels[i];
    }

    free(best_d);
    free(best_l);
    free(settled);
    free(heap);
    return 0;
}

void smooth_with_noise_f64(
    const double *image,
    const double *r_noise,
    int64_t N,
    double delta,
    double *out_result
) {
    for (int64_t i = 0; i < N; ++i) {
        double c = image[i];
        if (c < delta) c = delta;
        else if (c > 1.0) c = 1.0;
        double r = r_noise[i];
        double v = exp2(log2(c + delta) * r + (1.0 - r) * log2(c));
        if (v > 1.0) v = 1.0;
        else if (v < 0.0) v = 0.0;
        out_result[i] = v;
    }
}

/* Single-pass preparation for centrosome.threshold.sum_of_entropies (bits = 8, delta = 1/256).
 * Returns -1 if any NaN is encountered (fallback to stock Python).
 */
int sum_of_entropies_prep_f64(
    const double *image,
    const uint8_t *mask,
    const uint8_t *binary_img,
    const double *r_noise,
    int64_t N,
    double minval,
    double *out_log_fg,
    double *out_log_bg,
    int64_t *out_counts, /* [n_fg, n_bg] */
    double *out_bounds   /* [im_min, im_max] */
) {
    const double delta = 1.0 / 256.0;
    double c_min = (minval < delta) ? delta : ((minval > 1.0) ? 1.0 : minval);
    const double lc0_min = log2(c_min);
    const double lc1_min = log2(c_min + delta);

    double min_E = INFINITY;
    double max_E = -INFINITY;
    int64_t n_fg = 0, n_bg = 0;

    for (int64_t i = 0; i < N; ++i) {
        double x = image[i];
        if (isnan(x)) return -1;
        double lc0, lc1;
        if (x <= minval) {
            lc0 = lc0_min;
            lc1 = lc1_min;
        } else {
            double c = (x < delta) ? delta : ((x > 1.0) ? 1.0 : x);
            lc0 = log2(c);
            lc1 = log2(c + delta);
        }
        double r = r_noise[i];
        double E = lc1 * r + (1.0 - r) * lc0;
        if (E < min_E) min_E = E;
        if (E > max_E) max_E = E;
        if (mask[i]) {
            double lv = (E >= 0.0) ? 0.0 : E;
            if (binary_img[i]) {
                out_log_fg[n_fg++] = lv;
            } else {
                out_log_bg[n_bg++] = lv;
            }
        }
    }
    out_counts[0] = n_fg;
    out_counts[1] = n_bg;
    out_bounds[0] = (min_E >= 0.0) ? 1.0 : ((min_E < -1074.0) ? 0.0 : exp2(min_E));
    out_bounds[1] = (max_E >= 0.0) ? 1.0 : ((max_E < -1074.0) ? 0.0 : exp2(max_E));
    return 0;
}

/* Exact 0-ULP 2-pass Felzenszwalb-Huttenlocher 2D binary Euclidean Distance Transform.
 * Returns -2 if no zero (background) pixel exists in mask (fallback to scipy).
 */
int edt_binary_2d_f64(
    const uint8_t *mask,
    int32_t H,
    int32_t W,
    double *out_edt
) {
    int64_t N = (int64_t)H * (int64_t)W;
    int has_zero = 0;
    for (int64_t i = 0; i < N; ++i) {
        if (mask[i] == 0) { has_zero = 1; break; }
    }
    if (!has_zero) return -2;

    const int64_t INF_D2 = (int64_t)H * (int64_t)H + (int64_t)W * (int64_t)W + 1;
    int64_t *g = (int64_t *)malloc((size_t)N * sizeof(int64_t));
    int32_t *v = (int32_t *)malloc((size_t)(W + 1) * sizeof(int32_t));
    double *z = (double *)malloc((size_t)(W + 2) * sizeof(double));
    if (!g || !v || !z) { free(g); free(v); free(z); return -1; }

    /* Pass 1: exact vertical 1D squared distance along columns */
    for (int32_t x = 0; x < W; ++x) {
        int64_t d = INF_D2;
        for (int32_t y = 0; y < H; ++y) {
            int64_t idx = (int64_t)y * W + x;
            if (mask[idx] == 0) d = 0;
            else if (d < INF_D2) d += 1;
            g[idx] = (d >= INF_D2) ? INF_D2 : (d * d);
        }
        d = INF_D2;
        for (int32_t y = H - 1; y >= 0; --y) {
            int64_t idx = (int64_t)y * W + x;
            if (mask[idx] == 0) d = 0;
            else if (d < INF_D2) d += 1;
            int64_t d2 = (d >= INF_D2) ? INF_D2 : (d * d);
            if (d2 < g[idx]) g[idx] = d2;
        }
    }

    /* Pass 2: lower envelope of parabolas along each row */
    for (int32_t y = 0; y < H; ++y) {
        const int64_t *grow = g + (int64_t)y * W;
        double *orow = out_edt + (int64_t)y * W;
        int32_t k = -1;
        for (int32_t q = 0; q < W; ++q) {
            if (grow[q] >= INF_D2) continue;
            if (k < 0) {
                k = 0;
                v[0] = q;
                z[0] = -1e30;
                z[1] = 1e30;
                continue;
            }
            double fq = (double)(grow[q] + (int64_t)q * (int64_t)q);
            double s = 0.0;
            while (k >= 0) {
                int32_t vk = v[k];
                double fvk = (double)(grow[vk] + (int64_t)vk * (int64_t)vk);
                s = (fq - fvk) / (double)(2 * (q - vk));
                if (s > z[k]) break;
                --k;
            }
            ++k;
            v[k] = q;
            z[k] = s;
            z[k + 1] = 1e30;
        }
        int32_t cur = 0;
        for (int32_t q = 0; q < W; ++q) {
            if (mask[(int64_t)y * W + q] == 0) {
                orow[q] = 0.0;
                continue;
            }
            while (z[cur + 1] < (double)q) ++cur;
            int64_t dx = (int64_t)q - (int64_t)v[cur];
            orow[q] = sqrt((double)(dx * dx + grow[v[cur]]));
        }
    }

    free(g);
    free(v);
    free(z);
    return 0;
}

/* Exact 0-ULP 4-pass radix sort for np.min(np.diff(np.unique(arr_f32))) in threshold_li */
int min_pos_diff_f32(
    const float *vals,
    int64_t N,
    float *out_min_diff
) {
    if (N <= 1) return -1;
    uint32_t *a = (uint32_t *)malloc((size_t)N * sizeof(uint32_t));
    uint32_t *b = (uint32_t *)malloc((size_t)N * sizeof(uint32_t));
    if (!a || !b) { free(a); free(b); return -1; }

    for (int64_t i = 0; i < N; ++i) {
        uint32_t bits;
        memcpy(&bits, &vals[i], sizeof(uint32_t));
        /* Canonicalize -0.0f -> +0.0f so duplicates coalesce identically to float == */
        if (bits == 0x80000000u) bits = 0u;
        a[i] = (bits & 0x80000000u) ? (~bits) : (bits ^ 0x80000000u);
    }

    int64_t hist[256];
    uint32_t *src = a, *dst = b;
    for (int shift = 0; shift < 32; shift += 8) {
        memset(hist, 0, sizeof(hist));
        for (int64_t i = 0; i < N; ++i) {
            hist[(src[i] >> shift) & 0xFFu]++;
        }
        int64_t sum = 0;
        for (int k = 0; k < 256; ++k) {
            int64_t c = hist[k];
            hist[k] = sum;
            sum += c;
        }
        for (int64_t i = 0; i < N; ++i) {
            uint32_t x = src[i];
            dst[hist[(x >> shift) & 0xFFu]++] = x;
        }
        uint32_t *tmp = src; src = dst; dst = tmp;
    }

    float prev;
    {
        uint32_t u0 = src[0];
        uint32_t b0 = (u0 & 0x80000000u) ? (u0 ^ 0x80000000u) : (~u0);
        memcpy(&prev, &b0, sizeof(float));
    }
    float best = INFINITY;
    int found = 0;
    for (int64_t i = 1; i < N; ++i) {
        if (src[i] == src[i - 1]) continue;
        uint32_t ui = src[i];
        uint32_t bi = (ui & 0x80000000u) ? (ui ^ 0x80000000u) : (~ui);
        float cur;
        memcpy(&cur, &bi, sizeof(float));
        float df = cur - prev;
        if (df > 0.0f && df < best) {
            best = df;
            found = 1;
        }
        prev = cur;
    }
    free(a);
    free(b);
    if (!found) return -2;
    *out_min_diff = best;
    return 0;
}

/* Fused separable 2D 1D-Gaussian + rank-1 edge normalization for IdentifyPrimaryObjects.smooth_image
 * when mask is all-True (zero masked pixels). Matches scipy.ndimage.convolve1d(..., mode='constant').
 */
int separable_conv2d_edge_norm_f64(
    const double *img,
    int32_t H,
    int32_t W,
    const double *kernel, /* length 2*R + 1, symmetric */
    int32_t R,
    double *out_img
) {
    int64_t N = (int64_t)H * (int64_t)W;
    double *tmp = (double *)malloc((size_t)N * sizeof(double));
    double *edge_r = (double *)malloc((size_t)H * sizeof(double));
    double *edge_c = (double *)malloc((size_t)W * sizeof(double));
    if (!tmp || !edge_r || !edge_c) { free(tmp); free(edge_r); free(edge_c); return -1; }

    for (int32_t r = 0; r < H; ++r) {
        double s = 0.0;
        for (int32_t k = -R; k <= R; ++k) {
            int32_t rr = r - k;
            if (rr >= 0 && rr < H) s += kernel[k + R];
        }
        edge_r[r] = s;
    }
    for (int32_t c = 0; c < W; ++c) {
        double s = 0.0;
        for (int32_t k = -R; k <= R; ++k) {
            int32_t cc = c - k;
            if (cc >= 0 && cc < W) s += kernel[k + R];
        }
        edge_c[c] = s;
    }

    /* Axis 0 (vertical) */
    for (int32_t r = 0; r < H; ++r) {
        double *trow = tmp + (int64_t)r * W;
        memset(trow, 0, (size_t)W * sizeof(double));
        for (int32_t k = -R; k <= R; ++k) {
            int32_t rr = r - k;
            if (rr < 0 || rr >= H) continue;
            double kv = kernel[k + R];
            const double *srow = img + (int64_t)rr * W;
            for (int32_t c = 0; c < W; ++c) {
                trow[c] += srow[c] * kv;
            }
        }
    }

    /* Axis 1 (horizontal) + divide by (edge_r[r] * edge_c[c]) */
    for (int32_t r = 0; r < H; ++r) {
        const double *trow = tmp + (int64_t)r * W;
        double *orow = out_img + (int64_t)r * W;
        double er = edge_r[r];
        for (int32_t c = 0; c < W; ++c) {
            double acc = 0.0;
            for (int32_t k = -R; k <= R; ++k) {
                int32_t cc = c - k;
                if (cc >= 0 && cc < W) {
                    acc += trow[cc] * kernel[k + R];
                }
            }
            orow[c] = acc / (er * edge_c[c]);
        }
    }

    free(tmp);
    free(edge_r);
    free(edge_c);
    return 0;
}

static int cmp_u64_asc(const void *a, const void *b) {
    uint64_t ua = *(const uint64_t *)a;
    uint64_t ub = *(const uint64_t *)b;
    return (ua > ub) - (ua < ub);
}

/* Fast C99 4-connected background CC + compact sorted edge list builder for fill_labeled_holes.
 * Two-stage usage:
 *   1) fill_holes_label_bg_2d_i32 labels 4-connected background into work[H*W] (lcount+2 .. lmax)
 *      and counts raw boundary transitions so caller allocates edge buffers.
 *   2) fill_holes_extract_graph_2d_i32 emits deduplicated sorted (i_arr, j_arr, fwd_idx, i_count,
 *      is_not_hole, to_do) ready for centrosome._cpmorphology2.fill_labeled_holes_loop!
 */
int fill_holes_label_bg_2d_i32(
    const int32_t *labels,
    const uint8_t *mask_or_null,
    int32_t H,
    int32_t W,
    int32_t lcount,
    int32_t *out_work,     /* H * W */
    int32_t *out_bg_count, /* count of 4-conn bg components */
    int64_t *out_raw_transitions
) {
    int64_t N = (int64_t)H * (int64_t)W;
    int32_t *q = (int32_t *)malloc((size_t)N * sizeof(int32_t));
    if (!q) return -1;

    for (int64_t i = 0; i < N; ++i) {
        int32_t v = labels[i];
        if (v != 0) {
            out_work[i] = v;
        } else if (!mask_or_null || mask_or_null[i]) {
            out_work[i] = -1; /* unvisited background */
        } else {
            out_work[i] = 0;  /* masked-out background */
        }
    }

    int32_t bg_id = 0;
    for (int32_t r = 0; r < H; ++r) {
        for (int32_t c = 0; c < W; ++c) {
            int64_t idx = (int64_t)r * W + c;
            if (out_work[idx] != -1) continue;
            ++bg_id;
            int32_t lbl_val = lcount + 1 + bg_id;
            out_work[idx] = lbl_val;
            int64_t qh = 0, qt = 0;
            q[qt++] = (int32_t)idx;
            while (qh < qt) {
                int32_t cur = q[qh++];
                int32_t cy = cur / W;
                int32_t cx = cur - cy * W;
                if (cy > 0 && out_work[cur - W] == -1) { out_work[cur - W] = lbl_val; q[qt++] = cur - W; }
                if (cy + 1 < H && out_work[cur + W] == -1) { out_work[cur + W] = lbl_val; q[qt++] = cur + W; }
                if (cx > 0 && out_work[cur - 1] == -1) { out_work[cur - 1] = lbl_val; q[qt++] = cur - 1; }
                if (cx + 1 < W && out_work[cur + 1] == -1) { out_work[cur + 1] = lbl_val; q[qt++] = cur + 1; }
            }
        }
    }
    free(q);

    int64_t raw_tr = 0;
    for (int32_t r = 0; r < H; ++r) {
        const int32_t *wrow = out_work + (int64_t)r * W;
        for (int32_t c = 0; c < W; ++c) {
            int32_t u = wrow[c];
            if (r + 1 < H && wrow[c + W] != u) raw_tr += 2;
            if (c + 1 < W && wrow[c + 1] != u) raw_tr += 2;
        }
    }
    *out_bg_count = bg_id;
    *out_raw_transitions = raw_tr;
    return 0;
}

int fill_holes_extract_graph_2d_i32(
    const int32_t *work,
    int32_t H,
    int32_t W,
    int32_t lmax,
    uint32_t *out_i,           /* capacity >= raw_transitions */
    uint32_t *out_j,           /* capacity >= raw_transitions */
    uint32_t *out_fwd_idx,     /* lmax + 1 */
    uint32_t *out_i_count,     /* lmax + 1 */
    uint8_t *out_is_not_hole,  /* lmax + 1 */
    uint32_t *out_to_do,       /* lmax + 1 */
    int64_t *out_n_edges,
    int32_t *out_to_do_count
) {
    memset(out_i_count, 0, (size_t)(lmax + 1) * sizeof(uint32_t));
    memset(out_is_not_hole, 0, (size_t)(lmax + 1) * sizeof(uint8_t));
    memset(out_to_do, 0, (size_t)(lmax + 1) * sizeof(uint32_t));

    /* Mark 4 image borders in is_not_hole and emit sorted unique to_do */
    for (int32_t c = 0; c < W; ++c) {
        int32_t u0 = work[c];
        int32_t u1 = work[(int64_t)(H - 1) * W + c];
        if (u0 != 0) out_is_not_hole[u0] = 1;
        if (u1 != 0) out_is_not_hole[u1] = 1;
    }
    for (int32_t r = 0; r < H; ++r) {
        int32_t u0 = work[(int64_t)r * W];
        int32_t u1 = work[(int64_t)r * W + (W - 1)];
        if (u0 != 0) out_is_not_hole[u0] = 1;
        if (u1 != 0) out_is_not_hole[u1] = 1;
    }
    int32_t td_cnt = 0;
    for (int32_t l = 1; l <= lmax; ++l) {
        if (out_is_not_hole[l]) out_to_do[td_cnt++] = (uint32_t)l;
    }
    *out_to_do_count = td_cnt;

    /* Collect symmetric 4-connected transitions as packed uint64 ((u << 32) | v), skipping inline run-duplicates */
    int64_t cap = 0;
    for (int32_t r = 0; r < H; ++r) {
        const int32_t *wrow = work + (int64_t)r * W;
        for (int32_t c = 0; c < W; ++c) {
            int32_t u = wrow[c];
            if (r + 1 < H && wrow[c + W] != u) cap += 2;
            if (c + 1 < W && wrow[c + 1] != u) cap += 2;
        }
    }
    if (cap == 0) {
        memset(out_fwd_idx, 0, (size_t)(lmax + 1) * sizeof(uint32_t));
        *out_n_edges = 0;
        return 0;
    }

    uint64_t *pairs = (uint64_t *)malloc((size_t)cap * sizeof(uint64_t));
    if (!pairs) return -1;
    int64_t m = 0;
    uint64_t last_uv = UINT64_MAX;
    for (int32_t r = 0; r < H; ++r) {
        const int32_t *wrow = work + (int64_t)r * W;
        for (int32_t c = 0; c < W; ++c) {
            uint32_t u = (uint32_t)wrow[c];
            if (r + 1 < H) {
                uint32_t v = (uint32_t)wrow[c + W];
                if (u != v) {
                    uint64_t p1 = ((uint64_t)u << 32) | (uint64_t)v;
                    if (p1 != last_uv) {
                        pairs[m++] = p1;
                        pairs[m++] = ((uint64_t)v << 32) | (uint64_t)u;
                        last_uv = p1;
                    }
                }
            }
            if (c + 1 < W) {
                uint32_t v = (uint32_t)wrow[c + 1];
                if (u != v) {
                    uint64_t p1 = ((uint64_t)u << 32) | (uint64_t)v;
                    if (p1 != last_uv) {
                        pairs[m++] = p1;
                        pairs[m++] = ((uint64_t)v << 32) | (uint64_t)u;
                        last_uv = p1;
                    }
                }
            }
        }
    }

    qsort(pairs, (size_t)m, sizeof(uint64_t), cmp_u64_asc);
    int64_t u_edges = 0;
    for (int64_t e = 0; e < m; ++e) {
        if (e > 0 && pairs[e] == pairs[e - 1]) continue;
        uint32_t u = (uint32_t)(pairs[e] >> 32);
        uint32_t v = (uint32_t)(pairs[e] & 0xFFFFFFFFu);
        out_i[u_edges] = u;
        out_j[u_edges] = v;
        if (u <= (uint32_t)lmax) out_i_count[u]++;
        u_edges++;
    }
    free(pairs);

    uint32_t pref = 0;
    for (int32_t l = 0; l <= lmax; ++l) {
        out_fwd_idx[l] = pref;
        pref += out_i_count[l];
    }
    *out_n_edges = u_edges;
    return 0;
}

typedef struct { int32_t x, y; } pt2i_t;

static int cmp_pt2i(const void *a, const void *b) {
    const pt2i_t *pa = (const pt2i_t *)a;
    const pt2i_t *pb = (const pt2i_t *)b;
    if (pa->x != pb->x) return (pa->x > pb->x) - (pa->x < pb->x);
    return (pa->y > pb->y) - (pa->y < pb->y);
}

static inline int64_t cross_pt2i(pt2i_t o, pt2i_t a, pt2i_t b) {
    return (int64_t)(a.x - o.x) * (int64_t)(b.y - o.y) - (int64_t)(a.y - o.y) * (int64_t)(b.x - o.x);
}

/* MeasureObjectSizeShape 2D non-Zernike core kernel (21 features per object):
 * Out layout shape (21, n_obj) C-contiguous:
 *   0: Area, 1: Perimeter, 2: MajorAxisLength, 3: MinorAxisLength,
 *   4: Eccentricity, 5: Orientation (deg), 6: Center_X, 7: Center_Y,
 *   8: BoundingBoxArea, 9: BoundingBoxMinimum_X, 10: BoundingBoxMaximum_X,
 *  11: BoundingBoxMinimum_Y, 12: BoundingBoxMaximum_Y, 13: FormFactor,
 *  14: Extent, 15: Compactness, 16: EulerNumber, 17: MaximumRadius,
 *  18: MeanRadius, 19: MedianRadius, 20: ConvexArea.
 */
int sizeshape_core_2d_i32(
    const int32_t *labels,
    int32_t H,
    int32_t W,
    const int32_t *indices, /* sorted unique positive labels, length n_obj */
    int32_t n_obj,
    double *out_feats       /* shape (21, n_obj) */
) {
    if (n_obj <= 0) return 0;
    int32_t max_lbl = 0;
    for (int32_t i = 0; i < n_obj; ++i) {
        if (indices[i] > max_lbl) max_lbl = indices[i];
    }
    if (max_lbl <= 0) return -1;

    int32_t *rev = (int32_t *)malloc((size_t)(max_lbl + 1) * sizeof(int32_t));
    int64_t *cnt = (int64_t *)calloc((size_t)n_obj, sizeof(int64_t));
    double *sum_r = (double *)calloc((size_t)n_obj, sizeof(double));
    double *sum_c = (double *)calloc((size_t)n_obj, sizeof(double));
    int32_t *min_r = (int32_t *)malloc((size_t)n_obj * sizeof(int32_t));
    int32_t *max_r = (int32_t *)malloc((size_t)n_obj * sizeof(int32_t));
    int32_t *min_c = (int32_t *)malloc((size_t)n_obj * sizeof(int32_t));
    int32_t *max_c = (int32_t *)malloc((size_t)n_obj * sizeof(int32_t));
    int32_t *off = (int32_t *)malloc((size_t)(n_obj + 1) * sizeof(int32_t));
    if (!rev || !cnt || !sum_r || !sum_c || !min_r || !max_r || !min_c || !max_c || !off) {
        free(rev); free(cnt); free(sum_r); free(sum_c);
        free(min_r); free(max_r); free(min_c); free(max_c); free(off);
        return -1;
    }
    for (int32_t l = 0; l <= max_lbl; ++l) rev[l] = -1;
    for (int32_t u = 0; u < n_obj; ++u) {
        rev[indices[u]] = u;
        min_r[u] = H; max_r[u] = -1;
        min_c[u] = W; max_c[u] = -1;
    }

    int64_t tot_px = 0;
    for (int32_t r = 0; r < H; ++r) {
        const int32_t *lrow = labels + (int64_t)r * W;
        for (int32_t c = 0; c < W; ++c) {
            int32_t lbl = lrow[c];
            if (lbl <= 0 || lbl > max_lbl) continue;
            int32_t u = rev[lbl];
            if (u < 0) continue;
            cnt[u]++;
            tot_px++;
            sum_r[u] += (double)r;
            sum_c[u] += (double)c;
            if (r < min_r[u]) min_r[u] = r;
            if (r > max_r[u]) max_r[u] = r;
            if (c < min_c[u]) min_c[u] = c;
            if (c > max_c[u]) max_c[u] = c;
        }
    }

    off[0] = 0;
    int64_t max_pad_area = 16;
    int32_t max_pad_w = 8;
    int32_t max_bh = 4;
    int32_t max_bw = 4;
    int64_t max_obj_area = 16;
    for (int32_t u = 0; u < n_obj; ++u) {
        off[u + 1] = off[u] + (int32_t)cnt[u];
        if (cnt[u] > 0) {
            int32_t bh = max_r[u] - min_r[u] + 1;
            int32_t bw = max_c[u] - min_c[u] + 1;
            int32_t ph = bh + 2;
            int32_t pw = bw + 2;
            int64_t pa = (int64_t)ph * (int64_t)pw;
            if (pa > max_pad_area) max_pad_area = pa;
            if (pw > max_pad_w) max_pad_w = pw;
            if (bh > max_bh) max_bh = bh;
            if (bw > max_bw) max_bw = bw;
            if (cnt[u] > max_obj_area) max_obj_area = cnt[u];
        }
    }

    int32_t *px_r = (int32_t *)malloc((size_t)(tot_px > 0 ? tot_px : 1) * sizeof(int32_t));
    int32_t *px_c = (int32_t *)malloc((size_t)(tot_px > 0 ? tot_px : 1) * sizeof(int32_t));
    int32_t *cur_p = (int32_t *)malloc((size_t)n_obj * sizeof(int32_t));
    uint8_t *pad_m = (uint8_t *)calloc((size_t)max_pad_area, sizeof(uint8_t));
    uint8_t *bord_m = (uint8_t *)calloc((size_t)max_pad_area, sizeof(uint8_t));
    int64_t *edt_g = (int64_t *)malloc((size_t)max_pad_area * sizeof(int64_t));
    int32_t *edt_v = (int32_t *)malloc((size_t)(max_pad_w + 2) * sizeof(int32_t));
    double *edt_z = (double *)malloc((size_t)(max_pad_w + 3) * sizeof(double));
    double *dist_buf = (double *)malloc((size_t)max_obj_area * sizeof(double));
    int32_t *row_cnt = (int32_t *)malloc((size_t)max_bh * sizeof(int32_t));
    int32_t *col_cnt = (int32_t *)malloc((size_t)max_bw * sizeof(int32_t));
    double *col_s1 = (double *)malloc((size_t)max_bw * sizeof(double));
    int32_t *row_cmin = (int32_t *)malloc((size_t)max_bh * sizeof(int32_t));
    int32_t *row_cmax = (int32_t *)malloc((size_t)max_bh * sizeof(int32_t));
    pt2i_t *hull_pts = (pt2i_t *)malloc((size_t)(8 * max_bh + 16) * sizeof(pt2i_t));
    pt2i_t *hull_out = (pt2i_t *)malloc((size_t)(16 * max_bh + 32) * sizeof(pt2i_t));
    if (!px_r || !px_c || !cur_p || !pad_m || !bord_m || !edt_g || !edt_v || !edt_z || !dist_buf ||
        !row_cnt || !col_cnt || !col_s1 || !row_cmin || !row_cmax || !hull_pts || !hull_out) {
        free(rev); free(cnt); free(sum_r); free(sum_c);
        free(min_r); free(max_r); free(min_c); free(max_c); free(off);
        free(px_r); free(px_c); free(cur_p); free(pad_m); free(bord_m);
        free(edt_g); free(edt_v); free(edt_z); free(dist_buf);
        free(row_cnt); free(col_cnt); free(col_s1); free(row_cmin); free(row_cmax);
        free(hull_pts); free(hull_out);
        return -1;
    }
    memcpy(cur_p, off, (size_t)n_obj * sizeof(int32_t));
    for (int32_t r = 0; r < H; ++r) {
        const int32_t *lrow = labels + (int64_t)r * W;
        for (int32_t c = 0; c < W; ++c) {
            int32_t lbl = lrow[c];
            if (lbl <= 0 || lbl > max_lbl) continue;
            int32_t u = rev[lbl];
            if (u < 0) continue;
            int32_t pos = cur_p[u]++;
            px_r[pos] = r;
            px_c[pos] = c;
        }
    }

    double perim_w[50];
    memset(perim_w, 0, sizeof(perim_w));
    const double SQRT2 = 1.41421356237309504880;
    const double HALF_1_SQRT2 = 0.5 * (1.0 + SQRT2);
    perim_w[5] = perim_w[7] = perim_w[15] = perim_w[17] = perim_w[25] = perim_w[27] = 1.0;
    perim_w[21] = perim_w[33] = SQRT2;
    perim_w[13] = perim_w[23] = HALF_1_SQRT2;

    static const int32_t EULER8[16] = {0, 0, 0, 0, 0, 0, -1, 0, 1, 0, 0, 0, 0, 0, -1, 0};

    memset(out_feats, 0, (size_t)21 * (size_t)n_obj * sizeof(double));

    for (int32_t u = 0; u < n_obj; ++u) {
        int64_t area_i = cnt[u];
        if (area_i <= 0) continue;
        double area = (double)area_i;
        int32_t r0 = min_r[u], r1 = max_r[u] + 1;
        int32_t c0 = min_c[u], c1 = max_c[u] + 1;
        int32_t bh = r1 - r0, bw = c1 - c0;
        int32_t ph = bh + 2, pw = bw + 2;
        double bbox_area = (double)bh * (double)bw;
        double cy = sum_r[u] / area;
        double cx = sum_c[u] / area;

        memset(row_cnt, 0, (size_t)bh * sizeof(int32_t));
        memset(col_cnt, 0, (size_t)bw * sizeof(int32_t));
        memset(col_s1, 0, (size_t)bw * sizeof(double));
        for (int32_t lr = 0; lr < bh; ++lr) {
            row_cmin[lr] = bw;
            row_cmax[lr] = -1;
        }

        /* Populate 1-px padded binary crop + row/col marginals in local crop coordinates */
        int64_t sum_lr = 0, sum_lc = 0;
        int32_t ps = off[u], pe = off[u + 1];
        for (int32_t p = ps; p < pe; ++p) {
            int32_t lr = px_r[p] - r0;
            int32_t lc = px_c[p] - c0;
            pad_m[(int64_t)(lr + 1) * pw + (lc + 1)] = 1;
            row_cnt[lr]++;
            col_cnt[lc]++;
            if (lc < row_cmin[lr]) row_cmin[lr] = lc;
            if (lc > row_cmax[lr]) row_cmax[lr] = lc;
            sum_lr += (int64_t)lr;
            sum_lc += (int64_t)lc;
        }

        /* Separable central 2nd moments in local crop coordinates (0-ULP match to skimage moments_central) */
        double lcy = (double)sum_lr / area;
        double lcx = (double)sum_lc / area;
        double mu20 = 0.0, mu02 = 0.0, mu11 = 0.0;
        for (int32_t lr = 0; lr < bh; ++lr) {
            if (row_cnt[lr] > 0) {
                double dr = (double)lr - lcy;
                mu20 += (double)row_cnt[lr] * (dr * dr);
            }
        }
        for (int32_t p = ps; p < pe; ++p) {
            int32_t lr = px_r[p] - r0;
            int32_t lc = px_c[p] - c0;
            col_s1[lc] += ((double)lr - lcy);
        }
        for (int32_t lc = 0; lc < bw; ++lc) {
            if (col_cnt[lc] > 0) {
                double dc = (double)lc - lcx;
                mu02 += (double)col_cnt[lc] * (dc * dc);
                mu11 += col_s1[lc] * dc;
            }
        }

        /* Inertia tensor T = [[mu02/area, -mu11/area], [-mu11/area, mu20/area]] */
        double a_t = mu02 / area;
        double b_t = -mu11 / area;
        double c_t = mu20 / area;
        double tr_half = 0.5 * (a_t + c_t);
        double rad = hypot(0.5 * (a_t - c_t), b_t);
        double l1 = tr_half + rad;
        double l2 = tr_half - rad;
        if (l1 < 0.0) l1 = 0.0;
        if (l2 < 0.0) l2 = 0.0;
        double maj_len = 4.0 * sqrt(l1);
        double min_len = 4.0 * sqrt(l2);
        double ecc = (l1 == 0.0) ? 0.0 : sqrt(1.0 - l2 / l1);
        double orient_rad;
        if (a_t - c_t == 0.0) {
            orient_rad = (b_t < 0.0) ? (-0.25 * M_PI) : (0.25 * M_PI);
        } else {
            orient_rad = 0.5 * atan2(-2.0 * b_t, c_t - a_t);
        }
        double orient_deg = orient_rad * (180.0 / M_PI);

        /* Exact integer 2D diamond convex hull + closed half-plane scanline pixel count (ConvexArea) */
        int32_t n_pts = 0;
        for (int32_t lr = 0; lr < bh; ++lr) {
            int32_t c_lo_r = row_cmin[lr];
            if (c_lo_r >= bw) continue;
            int32_t c_hi_r = row_cmax[lr];
            int32_t y2 = 2 * lr;
            int32_t x2 = 2 * c_lo_r;
            hull_pts[n_pts++] = (pt2i_t){x2 - 1, y2};
            hull_pts[n_pts++] = (pt2i_t){x2 + 1, y2};
            hull_pts[n_pts++] = (pt2i_t){x2, y2 - 1};
            hull_pts[n_pts++] = (pt2i_t){x2, y2 + 1};
            if (c_hi_r != c_lo_r) {
                x2 = 2 * c_hi_r;
                hull_pts[n_pts++] = (pt2i_t){x2 - 1, y2};
                hull_pts[n_pts++] = (pt2i_t){x2 + 1, y2};
                hull_pts[n_pts++] = (pt2i_t){x2, y2 - 1};
                hull_pts[n_pts++] = (pt2i_t){x2, y2 + 1};
            }
        }
        qsort(hull_pts, (size_t)n_pts, sizeof(pt2i_t), cmp_pt2i);
        int32_t n_uniq = 0;
        for (int32_t i = 0; i < n_pts; ++i) {
            if (i == 0 || hull_pts[i].x != hull_pts[i - 1].x || hull_pts[i].y != hull_pts[i - 1].y) {
                hull_pts[n_uniq++] = hull_pts[i];
            }
        }
        int32_t hk = 0;
        for (int32_t i = 0; i < n_uniq; ++i) {
            while (hk >= 2 && cross_pt2i(hull_out[hk - 2], hull_out[hk - 1], hull_pts[i]) <= 0) --hk;
            hull_out[hk++] = hull_pts[i];
        }
        for (int32_t i = n_uniq - 2, ht = hk + 1; i >= 0; --i) {
            while (hk >= ht && cross_pt2i(hull_out[hk - 2], hull_out[hk - 1], hull_pts[i]) <= 0) --hk;
            hull_out[hk++] = hull_pts[i];
        }
        int32_t H_cnt = hk - 1;
        int64_t conv_cnt = 0;
        for (int32_t lr = 0; lr < bh; ++lr) {
            int64_t y2 = 2 * (int64_t)lr;
            int64_t c_lo = 0, c_hi = (int64_t)(bw - 1);
            for (int32_t e = 0; e < H_cnt; ++e) {
                pt2i_t pa = hull_out[e];
                pt2i_t pb = hull_out[(e + 1 == H_cnt) ? 0 : (e + 1)];
                int64_t dx = (int64_t)pb.x - pa.x;
                int64_t dy = (int64_t)pb.y - pa.y;
                int64_t rhs = dx * (y2 - pa.y) + dy * (int64_t)pa.x;
                if (dy == 0) {
                    if (rhs < 0) { c_lo = 1; c_hi = 0; break; }
                } else if (dy > 0) {
                    int64_t den = 2 * dy;
                    int64_t hi_e = (rhs >= 0) ? (rhs / den) : -((-rhs + den - 1) / den);
                    if (hi_e < c_hi) c_hi = hi_e;
                } else {
                    int64_t den = -2 * dy;
                    int64_t num = -rhs;
                    int64_t lo_e = (num >= 0) ? ((num + den - 1) / den) : -((-num) / den);
                    if (lo_e > c_lo) c_lo = lo_e;
                }
                if (c_lo > c_hi) break;
            }
            if (c_lo <= c_hi) conv_cnt += (c_hi - c_lo + 1);
        }

        /* 4-border image (mini_image - binary_erosion(mini_image, STREL_4, border_value=0)) */
        for (int32_t p = ps; p < pe; ++p) {
            int32_t pr = (px_r[p] - r0) + 1;
            int32_t pc = (px_c[p] - c0) + 1;
            int64_t pidx = (int64_t)pr * pw + pc;
            uint8_t er = pad_m[pidx - pw] & pad_m[pidx + pw] & pad_m[pidx - 1] & pad_m[pidx + 1];
            bord_m[pidx] = (uint8_t)(1u - er);
        }

        /* Exact skimage 0.18.3 perimeter over unpadded bh x bw crop with constant=0 border
         * (note: bord_m is surrounded by a 1-px ring of 0s, so 3x3 stencil inside 1..bh, 1..bw IS mode='constant', cval=0!)
         */
        int64_t phist[50];
        memset(phist, 0, sizeof(phist));
        for (int32_t pr = 1; pr <= bh; ++pr) {
            const uint8_t *ru = bord_m + (int64_t)(pr - 1) * pw;
            const uint8_t *rm = bord_m + (int64_t)pr * pw;
            const uint8_t *rd = bord_m + (int64_t)(pr + 1) * pw;
            for (int32_t pc = 1; pc <= bw; ++pc) {
                int32_t code = 10 * ((int32_t)ru[pc - 1] + (int32_t)ru[pc + 1] + (int32_t)rd[pc - 1] + (int32_t)rd[pc + 1])
                             +  2 * ((int32_t)ru[pc] + (int32_t)rm[pc - 1] + (int32_t)rm[pc + 1] + (int32_t)rd[pc])
                             +  (int32_t)rm[pc];
                phist[code]++;
            }
        }
        double perim = 0.0;
        for (int k = 0; k < 50; ++k) {
            if (phist[k] > 0 && perim_w[k] != 0.0) {
                perim += (double)phist[k] * perim_w[k];
            }
        }
        double formfactor = (perim > 0.0) ? (4.0 * M_PI * area / (perim * perim)) : INFINITY;
        double denom_c = 4.0 * M_PI * area;
        if (denom_c < 1.0) denom_c = 1.0;
        double compactness = (perim * perim) / denom_c;

        /* Exact skimage 0.18.3 Euler number (2D connectivity=2 -> EULER_COEFS2D_8 on 1-px zero-padded image)
         * ndi.convolve(padded_image, [[0,0,0],[0,1,4],[0,2,8]]) flips kernel by 180 deg:
         * XF[r, c] = 1*I[r, c] + 4*I[r, c-1] + 2*I[r-1, c] + 8*I[r-1, c-1] over r=1..ph-1, c=1..pw-1!
         */
        int64_t euler = 0;
        for (int32_t pr = 1; pr < ph; ++pr) {
            const uint8_t *rm = pad_m + (int64_t)pr * pw;
            const uint8_t *ru = pad_m + (int64_t)(pr - 1) * pw;
            for (int32_t pc = 1; pc < pw; ++pc) {
                int32_t xf = (int32_t)rm[pc]
                           | ((int32_t)ru[pc] << 1)
                           | ((int32_t)rm[pc - 1] << 2)
                           | ((int32_t)ru[pc - 1] << 3);
                euler += (int64_t)EULER8[xf];
            }
        }

        /* Exact 2-pass Felzenszwalb-Huttenlocher 2D EDT on 1-px zero-padded crop ph x pw */
        const int64_t INF_D2 = (int64_t)ph * (int64_t)ph + (int64_t)pw * (int64_t)pw + 1;
        for (int32_t x = 0; x < pw; ++x) {
            int64_t d = 0; /* row 0 is guaranteed 0 */
            for (int32_t y = 0; y < ph; ++y) {
                int64_t idx = (int64_t)y * pw + x;
                if (pad_m[idx] == 0) d = 0;
                else d += 1;
                edt_g[idx] = d * d;
            }
            d = 0; /* row ph-1 is guaranteed 0 */
            for (int32_t y = ph - 1; y >= 0; --y) {
                int64_t idx = (int64_t)y * pw + x;
                if (pad_m[idx] == 0) d = 0;
                else d += 1;
                int64_t d2 = d * d;
                if (d2 < edt_g[idx]) edt_g[idx] = d2;
            }
        }

        int32_t d_cnt = 0;
        double max_rad = 0.0, sum_rad = 0.0;
        for (int32_t y = 1; y <= bh; ++y) {
            const int64_t *grow = edt_g + (int64_t)y * pw;
            const uint8_t *mrow = pad_m + (int64_t)y * pw;
            int32_t k = -1;
            for (int32_t q = 0; q < pw; ++q) {
                if (grow[q] >= INF_D2) continue;
                if (k < 0) {
                    k = 0; edt_v[0] = q; edt_z[0] = -1e30; edt_z[1] = 1e30;
                    continue;
                }
                double fq = (double)(grow[q] + (int64_t)q * (int64_t)q);
                double s = 0.0;
                while (k >= 0) {
                    int32_t vk = edt_v[k];
                    double fvk = (double)(grow[vk] + (int64_t)vk * (int64_t)vk);
                    s = (fq - fvk) / (double)(2 * (q - vk));
                    if (s > edt_z[k]) break;
                    --k;
                }
                ++k; edt_v[k] = q; edt_z[k] = s; edt_z[k + 1] = 1e30;
            }
            int32_t cur = 0;
            for (int32_t q = 1; q <= bw; ++q) {
                if (!mrow[q]) continue;
                while (edt_z[cur + 1] < (double)q) ++cur;
                int64_t dx = (int64_t)q - (int64_t)edt_v[cur];
                double dv = sqrt((double)(dx * dx + grow[edt_v[cur]]));
                dist_buf[d_cnt++] = dv;
                sum_rad += dv;
                if (dv > max_rad) max_rad = dv;
            }
        }
        double mean_rad = sum_rad / area;
        double med_rad = cpm_exact_median_f64(dist_buf, d_cnt);

        /* Clean up only the touched pixels in pad_m and bord_m (O(area) instead of O(max_pad_area)!) */
        for (int32_t p = ps; p < pe; ++p) {
            int64_t pidx = (int64_t)((px_r[p] - r0) + 1) * pw + ((px_c[p] - c0) + 1);
            pad_m[pidx] = 0;
            bord_m[pidx] = 0;
        }

        out_feats[0 * n_obj + u] = area;
        out_feats[1 * n_obj + u] = perim;
        out_feats[2 * n_obj + u] = maj_len;
        out_feats[3 * n_obj + u] = min_len;
        out_feats[4 * n_obj + u] = ecc;
        out_feats[5 * n_obj + u] = orient_deg;
        out_feats[6 * n_obj + u] = cx;
        out_feats[7 * n_obj + u] = cy;
        out_feats[8 * n_obj + u] = bbox_area;
        out_feats[9 * n_obj + u] = (double)c0;
        out_feats[10 * n_obj + u] = (double)c1;
        out_feats[11 * n_obj + u] = (double)r0;
        out_feats[12 * n_obj + u] = (double)r1;
        out_feats[13 * n_obj + u] = formfactor;
        out_feats[14 * n_obj + u] = area / bbox_area;
        out_feats[15 * n_obj + u] = compactness;
        out_feats[16 * n_obj + u] = (double)euler;
        out_feats[17 * n_obj + u] = max_rad;
        out_feats[18 * n_obj + u] = mean_rad;
        out_feats[19 * n_obj + u] = med_rad;
        out_feats[20 * n_obj + u] = (double)conv_cnt;
    }

    free(rev); free(cnt); free(sum_r); free(sum_c);
    free(min_r); free(max_r); free(min_c); free(max_c); free(off);
    free(px_r); free(px_c); free(cur_p); free(pad_m); free(bord_m);
    free(edt_g); free(edt_v); free(edt_z); free(dist_buf);
    free(row_cnt); free(col_cnt); free(col_s1); free(row_cmin); free(row_cmax);
    free(hull_pts); free(hull_out);
    return 0;
}

/* Exact 0-ULP O(1)-expected pigeonhole tol + single-pass 2-way partition for Threshold.get_global_threshold (Li):
 *   tol = max(np.min(np.diff(np.unique(image_data))) / 2.0, 0.5 / 65536.0)
 *   Partitioning into contiguous fg[] and bg[] arrays preserves exact index order so NumPy's SIMD np.mean
 *   produces 0.0-ULP bit-identical thresholds across both float32 and float64 images.
 */
#define DEFINE_FAST_CP_LI_HELPERS(SUFFIX, T)                                   \
int cp_li_prep_##SUFFIX(                                                       \
    const T *vals,                                                             \
    int64_t N,                                                                 \
    T *out_shifted,                                                            \
    T *out_vmin,                                                               \
    double *out_tol                                                            \
) {                                                                            \
    if (N <= 0) return -1;                                                     \
    T vmin = vals[0], vmax = vals[0];                                          \
    for (int64_t i = 0; i < N; ++i) {                                          \
        T v = vals[i];                                                         \
        if (!isfinite((double)v)) return -1;                                   \
        if (v < vmin) vmin = v;                                                \
        if (v > vmax) vmax = v;                                                \
    }                                                                          \
    *out_vmin = vmin;                                                          \
    if (vmin == vmax) { *out_tol = 0.0; return 1; }                            \
    double span = (double)vmax - (double)vmin;                                 \
    if (span > 8.0) return -1;                                                 \
    const double FLOOR_TOL = 0.5 / 65536.0;                                    \
    double tol = FLOOR_TOL;                                                    \
    int64_t nb = (int64_t)ceil(span * 65536.0) + 3;                            \
    uint8_t *occ = (uint8_t *)calloc((size_t)nb, sizeof(uint8_t));             \
    T *bval = (T *)malloc((size_t)nb * sizeof(T));                             \
    if (!occ || !bval) { free(occ); free(bval); return -1; }                   \
    int hit_floor = 0;                                                         \
    for (int64_t i = 0; i < N; ++i) {                                          \
        T v = vals[i];                                                         \
        int64_t b = (int64_t)floor(((double)v - (double)vmin) * 65536.0);      \
        if (!occ[b]) {                                                         \
            occ[b] = 1;                                                        \
            bval[b] = v;                                                       \
        } else if (bval[b] != v) {                                             \
            hit_floor = 1;                                                     \
            break;                                                             \
        }                                                                      \
    }                                                                          \
    if (!hit_floor) {                                                          \
        int have_prev = 0;                                                     \
        T prev_v = vmin;                                                       \
        double min_d = INFINITY;                                               \
        for (int64_t b = 0; b < nb; ++b) {                                     \
            if (!occ[b]) continue;                                             \
            T cur_v = bval[b];                                                 \
            if (have_prev) {                                                   \
                double df = (double)(cur_v - prev_v);                          \
                if (df > 0.0 && df < min_d) min_d = df;                        \
            }                                                                  \
            prev_v = cur_v;                                                    \
            have_prev = 1;                                                     \
        }                                                                      \
        if (isfinite(min_d) && 0.5 * min_d > FLOOR_TOL) {                      \
            tol = 0.5 * min_d;                                                 \
        }                                                                      \
    }                                                                          \
    free(occ);                                                                 \
    free(bval);                                                                \
    for (int64_t i = 0; i < N; ++i) {                                          \
        out_shifted[i] = vals[i] - vmin;                                       \
    }                                                                          \
    *out_tol = tol;                                                            \
    return 0;                                                                  \
}                                                                              \
                                                                               \
int64_t cp_li_part_##SUFFIX(                                                   \
    const T *shifted,                                                          \
    int64_t N,                                                                 \
    T t_curr,                                                                  \
    T *out_fg,                                                                 \
    T *out_bg                                                                  \
) {                                                                            \
    int64_t nf = 0, nb = 0;                                                    \
    for (int64_t i = 0; i < N; ++i) {                                          \
        T v = shifted[i];                                                      \
        if (v > t_curr) out_fg[nf++] = v;                                      \
        else out_bg[nb++] = v;                                                 \
    }                                                                          \
    return nf;                                                                 \
}

DEFINE_FAST_CP_LI_HELPERS(f32, float)
DEFINE_FAST_CP_LI_HELPERS(f64, double)

/* Multi-channel per-object initial sums for MeasureGranularity (1 label scan per compartment instead of C scans) */
void bincount_multich_2d_f32(
    const int32_t *labels,
    const float *imgs_stack, /* shape (C, N_pix) */
    int32_t C,
    int64_t N_pix,
    int32_t nobjects,
    double *out_sums         /* shape (C, nobjects) */
) {
    memset(out_sums, 0, (size_t)C * (size_t)nobjects * sizeof(double));
    if (nobjects <= 0 || C <= 0) return;
    for (int64_t i = 0; i < N_pix; ++i) {
        int32_t l = labels[i];
        if (l <= 0 || l > nobjects) continue;
        int32_t u = l - 1;
        for (int32_t c = 0; c < C; ++c) {
            out_sums[(size_t)c * (size_t)nobjects + (size_t)u] += (double)imgs_stack[(int64_t)c * N_pix + i];
        }
    }
}

/* Exact 0-ULP Luc Vincent (1993) Fast Hybrid Grayscale Reconstruction by Dilation (4-connected) on HxW float32 */
static void vincent_reconstruct_4conn_f32(
    float *marker,
    const float *mask,
    int32_t H,
    int32_t W,
    int32_t *q,
    uint8_t *in_q
) {
    int32_t N = H * W;
    int32_t QCAP = N + 1;
    /* 1. Raster scan */
    for (int32_t r = 0; r < H; ++r) {
        int32_t row_off = r * W;
        for (int32_t c = 0; c < W; ++c) {
            int32_t idx = row_off + c;
            float v = marker[idx];
            if (r > 0) { float u = marker[idx - W]; if (u > v) v = u; }
            if (c > 0) { float l = marker[idx - 1]; if (l > v) v = l; }
            float m = mask[idx];
            if (v > m) v = m;
            marker[idx] = v;
        }
    }
    /* 2. Anti-raster scan + FIFO seed */
    memset(in_q, 0, (size_t)N);
    int32_t qh = 0, qt = 0;
    for (int32_t r = H - 1; r >= 0; --r) {
        int32_t row_off = r * W;
        for (int32_t c = W - 1; c >= 0; --c) {
            int32_t idx = row_off + c;
            float v = marker[idx];
            if (r + 1 < H) { float d = marker[idx + W]; if (d > v) v = d; }
            if (c + 1 < W) { float rg = marker[idx + 1]; if (rg > v) v = rg; }
            float m = mask[idx];
            if (v > m) v = m;
            marker[idx] = v;

            int need = 0;
            if (r + 1 < H) {
                int32_t ni = idx + W;
                float nv = marker[ni], nm = mask[ni];
                if (nv < v && nv < nm) need = 1;
            }
            if (!need && c + 1 < W) {
                int32_t ni = idx + 1;
                float nv = marker[ni], nm = mask[ni];
                if (nv < v && nv < nm) need = 1;
            }
            if (need) {
                q[qt++] = idx;
                if (qt == QCAP) qt = 0;
                in_q[idx] = 1;
            }
        }
    }
    /* 3. FIFO propagation to exact lattice fixed point */
    while (qh != qt) {
        int32_t idx = q[qh++];
        if (qh == QCAP) qh = 0;
        in_q[idx] = 0;
        float v = marker[idx];
        int32_t r = idx / W;
        int32_t c = idx - r * W;

        if (r > 0) {
            int32_t ni = idx - W;
            float nv = marker[ni], nm = mask[ni];
            if (nv < v && nv != nm) {
                float cand = (v < nm) ? v : nm;
                if (cand > nv) {
                    marker[ni] = cand;
                    if (!in_q[ni]) { q[qt++] = ni; if (qt == QCAP) qt = 0; in_q[ni] = 1; }
                }
            }
        }
        if (r + 1 < H) {
            int32_t ni = idx + W;
            float nv = marker[ni], nm = mask[ni];
            if (nv < v && nv != nm) {
                float cand = (v < nm) ? v : nm;
                if (cand > nv) {
                    marker[ni] = cand;
                    if (!in_q[ni]) { q[qt++] = ni; if (qt == QCAP) qt = 0; in_q[ni] = 1; }
                }
            }
        }
        if (c > 0) {
            int32_t ni = idx - 1;
            float nv = marker[ni], nm = mask[ni];
            if (nv < v && nv != nm) {
                float cand = (v < nm) ? v : nm;
                if (cand > nv) {
                    marker[ni] = cand;
                    if (!in_q[ni]) { q[qt++] = ni; if (qt == QCAP) qt = 0; in_q[ni] = 1; }
                }
            }
        }
        if (c + 1 < W) {
            int32_t ni = idx + 1;
            float nv = marker[ni], nm = mask[ni];
            if (nv < v && nv != nm) {
                float cand = (v < nm) ? v : nm;
                if (cand > nv) {
                    marker[ni] = cand;
                    if (!in_q[ni]) { q[qt++] = ni; if (qt == QCAP) qt = 0; in_q[ni] = 1; }
                }
            }
        }
    }
}

static void bilinear_resample_2d_exact_f32(
    const float *src,
    int32_t src_h,
    int32_t src_w,
    float *dst,
    int32_t dst_h,
    int32_t dst_w,
    double scale_y,
    double scale_x
) {
    for (int32_t y = 0; y < dst_h; ++y) {
        double cy = (double)y * scale_y;
        int in_y = (cy >= 0.0 && cy <= (double)(src_h - 1));
        int32_t y0 = in_y ? (int32_t)floor(cy) : 0;
        int32_t y1 = (y0 + 1 < src_h) ? (y0 + 1) : (src_h - 1);
        double fy = cy - (double)y0;
        double om_fy = 1.0 - fy;
        const float *r0 = src + (size_t)y0 * (size_t)src_w;
        const float *r1 = src + (size_t)y1 * (size_t)src_w;
        float *drow = dst + (size_t)y * (size_t)dst_w;
        for (int32_t x = 0; x < dst_w; ++x) {
            double cx = (double)x * scale_x;
            if (!in_y || cx < 0.0 || cx > (double)(src_w - 1)) {
                drow[x] = 0.0f;
                continue;
            }
            int32_t x0 = (int32_t)floor(cx);
            int32_t x1 = (x0 + 1 < src_w) ? (x0 + 1) : (src_w - 1);
            double fx = cx - (double)x0;
            double om_fx = 1.0 - fx;
            double row0 = om_fx * (double)r0[x0] + fx * (double)r0[x1];
            double row1 = om_fx * (double)r1[x0] + fx * (double)r1[x1];
            drow[x] = (float)(om_fy * row0 + fy * row1);
        }
    }
}

/* Max-tree of `mask` (4-connected) for repeated grayscale reconstructions under one mask.
 * order[k]: pixels by decreasing mask value; par[k]: rank of the parent (par[k] > k, or k for a root); lev[k]: value.
 * Returns 0, or -1 when mask has NaN (the caller then uses vincent_reconstruct_4conn_f32). */
static int maxtree_build_4conn_f32(
    const float *mask, int32_t H, int32_t W,
    int32_t *order, int32_t *par, float *lev,
    int32_t *rank, int32_t *zpar, uint64_t *ka, uint64_t *kb
) {
    int32_t N = H * W;
    uint32_t hist[3][2048];
    memset(hist, 0, sizeof(hist));
    for (int32_t i = 0; i < N; ++i) {
        if (isnan(mask[i])) return -1;
        uint32_t k = ~f32_to_sortable_u32(mask[i]); /* descending */
        ka[i] = ((uint64_t)k << 32) | (uint32_t)i;
        hist[0][k & 2047u]++;
        hist[1][(k >> 11) & 2047u]++;
        hist[2][k >> 22]++;
    }
    uint64_t *src = ka, *dst = kb;
    for (int pass = 0; pass < 3; ++pass) {
        int sh = 32 + 11 * pass;
        uint32_t *h = hist[pass], acc = 0;
        if (h[(src[0] >> sh) & 2047u] == (uint32_t)N) continue;
        for (int d = 0; d < 2048; ++d) { uint32_t c = h[d]; h[d] = acc; acc += c; }
        for (int32_t i = 0; i < N; ++i) {
            uint64_t e = src[i];
            dst[h[(e >> sh) & 2047u]++] = e;
        }
        uint64_t *t = src; src = dst; dst = t;
    }
    for (int32_t k = 0; k < N; ++k) {
        int32_t p = (int32_t)(uint32_t)src[k];
        order[k] = p;
        lev[k] = mask[p];
    }
    /* Union-find over pixels, by size; zpar < 0 marks a set root holding -(size). top[root] is the rank of the set's
     * lowest node so far, which is the one that gets the new parent. A neighbor counts once it has been processed. */
    int32_t *top = rank; /* rank[] is only needed for the "processed" test, which zpar == 0 encodes instead */
    memset(zpar, 0, (size_t)N * sizeof(int32_t));
    for (int32_t k = 0; k < N; ++k) {
        int32_t p = order[k], c = p % W;
        int32_t nb[4], n = 0;
        if (p >= W) nb[n++] = p - W;
        if (p < N - W) nb[n++] = p + W;
        if (c > 0) nb[n++] = p - 1;
        if (c + 1 < W) nb[n++] = p + 1;
        par[k] = k;
        zpar[p] = -1;
        top[p] = k;
        int32_t root = p;
        for (int32_t j = 0; j < n; ++j) {
            int32_t q = nb[j];
            if (zpar[q] == 0) continue;
            while (zpar[q] > 0) { /* links are stored as pixel + 1 */
                int32_t u = zpar[q] - 1;
                if (zpar[u] > 0) zpar[q] = zpar[u];
                q = u;
            }
            if (q == root) continue;
            par[top[q]] = k;
            if (zpar[q] < zpar[root]) { int32_t u = q; q = root; root = u; }
            zpar[root] += zpar[q];
            zpar[q] = root + 1;
            top[root] = k;
        }
    }
    return 0;
}

/* Reconstruction by dilation of `marker` under the tree's mask: a pixel's value is the maximum over its ancestors A
 * (itself included) of min(level(A), max marker in A's component). Only selections of input values, so it equals the
 * unique fixed point that vincent_reconstruct_4conn_f32 computes. m is scratch (N). */
static void maxtree_reconstruct_f32(
    const float *marker, int32_t N, const int32_t *order, const int32_t *par, const float *lev, float *m, float *out
) {
    for (int32_t k = 0; k < N; ++k) m[k] = marker[order[k]];
    for (int32_t k = 0; k < N; ++k) {
        int32_t q = par[k];
        float v = m[k], u = m[q];
        m[q] = (v > u) ? v : u;
    }
    for (int32_t k = N - 1; k >= 0; --k) {
        float v = m[k], t = lev[k], u = (par[k] == k) ? -INFINITY : m[par[k]];
        v = (v < t) ? v : t;
        v = (u > v) ? u : v;
        m[k] = v;
        out[order[k]] = v;
    }
}

/* dst = min over the 4-neighborhood (and the pixel itself), ignoring neighbors outside the image */
static void erode_cross_f32(const float *restrict src, float *restrict dst, int32_t H, int32_t W) {
    for (int32_t r = 0; r < H; ++r) {
        const float *c = src + (int64_t)r * W;
        const float *u = (r > 0) ? c - W : c, *d = (r + 1 < H) ? c + W : c;
        float *o = dst + (int64_t)r * W;
        for (int32_t x = 0; x < W; ++x) {
            float m = c[x];
            m = (u[x] < m) ? u[x] : m;
            o[x] = (d[x] < m) ? d[x] : m;
        }
        for (int32_t x = 1; x < W; ++x) o[x] = (c[x - 1] < o[x]) ? c[x - 1] : o[x];
        for (int32_t x = 0; x + 1 < W; ++x) o[x] = (c[x + 1] < o[x]) ? c[x + 1] : o[x];
    }
}

/* Full C99 batched MeasureGranularity pipeline (0-ULP match to gpu_granularity_full_batch_f32 & stock CP 4.2.8) */
int c99_granularity_full_batch_f32(
    const float *imgs_full,   /* (C, H, W) */
    int32_t C,
    int32_t H,
    int32_t W,
    double subsample_size,
    double image_sample_size,
    int32_t radius,
    const int32_t *dx_table,
    int32_t ng,
    int32_t total_obj,
    const int32_t *indptr,
    const int32_t *indices,
    const double *csr_data,
    const int32_t *areas,
    double *out_start_means,  /* (C,) */
    double *out_img_means,    /* (ng, C) */
    double *out_obj_means     /* (ng, C, total_obj) */
) {
    if (C <= 0 || H <= 0 || W <= 0 || ng <= 0 || radius < 1) return -1;
    int32_t sub_h = (subsample_size < 1.0) ? (int32_t)ceil((double)H * subsample_size) : H;
    int32_t sub_w = (subsample_size < 1.0) ? (int32_t)ceil((double)W * subsample_size) : W;
    double new_h_f = (subsample_size < 1.0) ? ((double)H * subsample_size) : (double)H;
    double new_w_f = (subsample_size < 1.0) ? ((double)W * subsample_size) : (double)W;
    int32_t back_h = (image_sample_size < 1.0) ? (int32_t)ceil(new_h_f * image_sample_size) : sub_h;
    int32_t back_w = (image_sample_size < 1.0) ? (int32_t)ceil(new_w_f * image_sample_size) : sub_w;
    double back_h_f = (image_sample_size < 1.0) ? (new_h_f * image_sample_size) : new_h_f;
    double back_w_f = (image_sample_size < 1.0) ? (new_w_f * image_sample_size) : new_w_f;

    size_t n_full_1 = (size_t)H * (size_t)W;
    size_t n_sub_1 = (size_t)sub_h * (size_t)sub_w;
    size_t n_back_1 = (size_t)back_h * (size_t)back_w;
    double inv_n_sub = 1.0 / (double)n_sub_1;

    float *sub_raw = (float *)malloc(n_sub_1 * sizeof(float));
    float *mask_img = (float *)malloc(n_sub_1 * sizeof(float));
    float *ero_a = (float *)malloc(n_sub_1 * sizeof(float));
    float *ero_b = (float *)malloc(n_sub_1 * sizeof(float));
    float *rec = (float *)malloc(n_sub_1 * sizeof(float));
    float *back_a = (float *)malloc(n_back_1 * sizeof(float));
    float *back_b = (float *)malloc(n_back_1 * sizeof(float));
    float *back_up = (float *)malloc(n_sub_1 * sizeof(float));
    int32_t *q_buf = (int32_t *)malloc((n_sub_1 + 2) * sizeof(int32_t));
    uint8_t *inq_buf = (uint8_t *)malloc(n_sub_1);
    int32_t *tree_i = (int32_t *)malloc(4 * n_sub_1 * sizeof(int32_t)); /* order, par, rank, zpar */
    float *tree_f = (float *)malloc(2 * n_sub_1 * sizeof(float));        /* lev, scratch */
    uint64_t *tree_k = (uint64_t *)malloc(2 * n_sub_1 * sizeof(uint64_t));

    if (!tree_i || !tree_f || !tree_k || !sub_raw || !mask_img || !ero_a || !ero_b || !rec || !back_a || !back_b || !back_up || !q_buf || !inq_buf) {
        free(sub_raw); free(mask_img); free(ero_a); free(ero_b); free(rec);
        free(back_a); free(back_b); free(back_up); free(q_buf); free(inq_buf);
        free(tree_i); free(tree_f); free(tree_k);
        return -1;
    }

    for (int32_t c = 0; c < C; ++c) {
        const float *src_ch = imgs_full + (size_t)c * n_full_1;
        if (subsample_size < 1.0) {
            bilinear_resample_2d_exact_f32(src_ch, H, W, sub_raw, sub_h, sub_w, 1.0 / subsample_size, 1.0 / subsample_size);
        } else {
            memcpy(sub_raw, src_ch, n_sub_1 * sizeof(float));
        }

        if (image_sample_size < 1.0) {
            bilinear_resample_2d_exact_f32(sub_raw, sub_h, sub_w, back_a, back_h, back_w, 1.0 / image_sample_size, 1.0 / image_sample_size);
        } else {
            memcpy(back_a, sub_raw, n_back_1 * sizeof(float));
        }

        if (disk_rank_filter_f32(back_a, back_h, back_w, radius, dx_table, 0, back_b) != 0 ||
            disk_rank_filter_f32(back_b, back_h, back_w, radius, dx_table, 1, back_a) != 0) {
            free(sub_raw); free(mask_img); free(ero_a); free(ero_b); free(rec);
            free(back_a); free(back_b); free(back_up); free(q_buf); free(inq_buf);
        free(tree_i); free(tree_f); free(tree_k);
            return -1;
        }

        if (image_sample_size < 1.0) {
            double up_sy = (back_h_f - 1.0) / (new_h_f - 1.0);
            double up_sx = (back_w_f - 1.0) / (new_w_f - 1.0);
            bilinear_resample_2d_exact_f32(back_a, back_h, back_w, back_up, sub_h, sub_w, up_sy, up_sx);
            for (size_t i = 0; i < n_sub_1; ++i) {
                float d = sub_raw[i] - back_up[i];
                mask_img[i] = (d < 0.0f) ? 0.0f : d;
            }
        } else {
            for (size_t i = 0; i < n_sub_1; ++i) {
                float d = sub_raw[i] - back_a[i];
                mask_img[i] = (d < 0.0f) ? 0.0f : d;
            }
        }

        double s_init = 0.0;
        for (size_t i = 0; i < n_sub_1; ++i) {
            s_init += (double)mask_img[i];
            ero_a[i] = mask_img[i];
        }
        out_start_means[c] = s_init * inv_n_sub;

        /* The mask is the same for every step: build its max-tree once, then each reconstruction is two linear passes */
        int has_tree = maxtree_build_4conn_f32(mask_img, sub_h, sub_w, tree_i, tree_i + n_sub_1, tree_f,
                                               tree_i + 2 * n_sub_1, tree_i + 3 * n_sub_1, tree_k, tree_k + n_sub_1) == 0;

        for (int32_t step = 0; step < ng; ++step) {
            erode_cross_f32(ero_a, ero_b, sub_h, sub_w);
            float *swp = ero_a; ero_a = ero_b; ero_b = swp;

            if (has_tree) {
                maxtree_reconstruct_f32(ero_a, (int32_t)n_sub_1, tree_i, tree_i + n_sub_1, tree_f, tree_f + n_sub_1, rec);
            } else {
                memcpy(rec, ero_a, n_sub_1 * sizeof(float));
                vincent_reconstruct_4conn_f32(rec, mask_img, sub_h, sub_w, q_buf, inq_buf);
            }

            double s_step = 0.0;
            for (size_t i = 0; i < n_sub_1; ++i) {
                s_step += (double)rec[i];
            }
            out_img_means[(size_t)step * (size_t)C + (size_t)c] = s_step * inv_n_sub;

            if (total_obj > 0) {
                double *om = out_obj_means + ((size_t)step * (size_t)C + (size_t)c) * (size_t)total_obj;
                for (int32_t l = 0; l < total_obj; ++l) {
                    if (areas[l] <= 0) {
                        om[l] = NAN;
                    } else {
                        double acc = 0.0;
                        int32_t k0 = indptr[l], k1 = indptr[l + 1];
                        for (int32_t k = k0; k < k1; ++k) {
                            acc += csr_data[k] * (double)rec[indices[k]];
                        }
                        om[l] = acc;
                    }
                }
            }
        }
    }

    free(sub_raw); free(mask_img); free(ero_a); free(ero_b); free(rec);
    free(back_a); free(back_b); free(back_up); free(q_buf); free(inq_buf);
        free(tree_i); free(tree_f); free(tree_k);
    return 0;
}

/* Fast single-pass 2D IJV extractor for cellprofiler_core Objects.get_ijv (avoids Segmentation.sparse record array) */
int64_t extract_ijv_2d_i32(
    const int32_t *labels,
    int32_t H,
    int32_t W,
    int32_t *out_ijv /* NULL -> count nonzero; non-NULL -> shape (nnz, 3) C-contiguous (y, x, label) */
) {
    int64_t nnz = 0;
    if (!out_ijv) {
        int64_t N = (int64_t)H * (int64_t)W;
        for (int64_t i = 0; i < N; ++i) {
            if (labels[i] != 0) ++nnz;
        }
        return nnz;
    }
    for (int32_t r = 0; r < H; ++r) {
        const int32_t *row = labels + (int64_t)r * W;
        for (int32_t c = 0; c < W; ++c) {
            int32_t v = row[c];
            if (v != 0) {
                int64_t off = nnz * 3;
                out_ijv[off + 0] = r;
                out_ijv[off + 1] = c;
                out_ijv[off + 2] = v;
                ++nnz;
            }
        }
    }
    return nnz;
}

/* snprintf(out, 40, "%.17g", v) for finite v, same bytes. The 17 digits are round(|v| * 10^(16 - e)) computed in
 * 80-bit extended precision: two roundings of at most 2^-64 relative, i.e. an absolute error below 0.011 for a value
 * under 1e17. If the fraction is within 0.02 of one half (or the scaled value within 1 of a power of ten), or v is
 * subnormal, or long double is not the x87 format, snprintf decides. */
static int format_g17(double v, char *out) {
#if defined(__x86_64__) && !defined(_WIN32) && defined(__LDBL_MANT_DIG__) && (__LDBL_MANT_DIG__ == 64)
    static long double p10[640]; /* 10^(k - 310) */
    static int ready = 0;
    if (!ready) {
        for (int k = 0; k < 640; ++k) {
            char t[16];
            snprintf(t, sizeof(t), "1e%d", k - 310);
            p10[k] = strtold(t, NULL);
        }
        __atomic_store_n(&ready, 1, __ATOMIC_RELEASE);
    }
    uint64_t bits;
    memcpy(&bits, &v, 8);
    int be = (int)((bits >> 52) & 0x7FF);
    if (be == 0) {
        if (!(bits << 1)) { int n = 0; if (bits >> 63) out[n++] = '-'; out[n++] = '0'; return n; }
        return snprintf(out, 40, "%.17g", v);
    }
    long double x = (long double)fabs(v);
    int e = (int)floor((be - 1023) * 0.30102999566398120); /* floor(log10 |v|) or one less */
    long double y = x * p10[16 - e + 310];
    if (y >= 1e17L) { ++e; y = x * p10[16 - e + 310]; }
    if (!(y > 1e16L + 1.0L && y < 1e17L - 1.0L)) {
        /* exact powers of ten in the range where 10^k is exact need no fallback */
        if (!(y == 1e16L && 16 - e >= 0 && 16 - e <= 27)) return snprintf(out, 40, "%.17g", v);
    }
    uint64_t q = (uint64_t)y;
    double f = (double)(y - (long double)q);
    if (f > 0.48 && f < 0.52) return snprintf(out, 40, "%.17g", v);
    if (f > 0.5) ++q;

    static const char D2[201] =
        "00010203040506070809101112131415161718192021222324252627282930313233343536373839404142434445464748495051525354"
        "5556575859606162636465666768697071727374757677787980818283848586878889909192939495969798990";
    char d[17];
    uint32_t hi = (uint32_t)(q / 100000000u), lo = (uint32_t)(q % 100000000u); /* 9 + 8 digits */
    for (int k = 15; k >= 9; k -= 2) { memcpy(d + k, D2 + 2 * (lo % 100u), 2); lo /= 100u; }
    for (int k = 7; k >= 1; k -= 2) { memcpy(d + k, D2 + 2 * (hi % 100u), 2); hi /= 100u; }
    d[0] = (char)('0' + hi);
    int nd = 17;
    while (nd > 1 && d[nd - 1] == '0') --nd;
    int n = 0;
    if (bits >> 63) out[n++] = '-';
    if (e < -4 || e >= 17) {
        out[n++] = d[0];
        if (nd > 1) { out[n++] = '.'; memcpy(out + n, d + 1, (size_t)(nd - 1)); n += nd - 1; }
        out[n++] = 'e';
        out[n++] = e < 0 ? '-' : '+';
        int ae = e < 0 ? -e : e;
        if (ae >= 100) { out[n++] = (char)('0' + ae / 100); ae %= 100; }
        memcpy(out + n, D2 + 2 * ae, 2);
        n += 2;
    } else if (e >= 0) {
        if (nd <= e + 1) {
            memcpy(out + n, d, (size_t)nd);
            memset(out + n + nd, '0', (size_t)(e + 1 - nd));
            n += e + 1;
        } else {
            memcpy(out + n, d, (size_t)(e + 1));
            n += e + 1;
            out[n++] = '.';
            memcpy(out + n, d + e + 1, (size_t)(nd - e - 1));
            n += nd - e - 1;
        }
    } else {
        out[n++] = '0';
        out[n++] = '.';
        for (int k = -1; k > e; --k) out[n++] = '0';
        memcpy(out + n, d, (size_t)nd);
        n += nd;
    }
    return n;
#else
    return snprintf(out, 40, "%.17g", v);
#endif
}

/* Test hook: formats n doubles with format_g17 and snprintf; returns the number that differ. */
int64_t format_g17_selftest(const double *v, int64_t n) {
    int64_t bad = 0;
    for (int64_t i = 0; i < n; ++i) {
        char a[48], b[48];
        int la = format_g17(v[i], a), lb = snprintf(b, sizeof(b), "%.17g", v[i]);
        bad += (la != lb) || memcmp(a, b, (size_t)la) != 0;
    }
    return bad;
}

/* Fast buffered C99 CSV formatter for ExportToSpreadsheet.make_object_file (0-ULP %.17g round-trip)
 * col_types[j]:
 *   0 = float64 column at f64_cols[col_slots[j] * n_rows + r]
 *   1 = int64   column at i64_cols[col_slots[j] * n_rows + r]
 *   2 = constant string str_cols[col_slots[j]] (already CSV-quoted)
 */
int write_object_csv_f64_i64(
    const char *filepath,
    int32_t append_mode,
    const char *header_or_null,
    int32_t n_rows,
    int32_t n_cols,
    const int32_t *col_types,
    const int32_t *col_slots,
    const double *f64_cols,
    const int64_t *i64_cols,
    const char **str_cols,
    int32_t nans_as_nulls
) {
    FILE *fp = fopen(filepath, append_mode ? "ab" : "wb");
    if (!fp) return -1;

    if (header_or_null && header_or_null[0] != '\0') {
        size_t hlen = strlen(header_or_null);
        if (fwrite(header_or_null, 1, hlen, fp) != hlen) {
            fclose(fp);
            return -2;
        }
    }
    if (n_rows <= 0 || n_cols <= 0) {
        fclose(fp);
        return 0;
    }

    const size_t BUF_CAP = 512 * 1024;
    char *buf = (char *)malloc(BUF_CAP);
    size_t *str_lens = (size_t *)malloc((size_t)n_cols * sizeof(size_t));
    if (!buf || !str_lens) {
        free(buf);
        free(str_lens);
        fclose(fp);
        return -3;
    }
    for (int32_t j = 0; j < n_cols; ++j) {
        if (col_types[j] == 2) {
            const char *s = str_cols[col_slots[j]];
            str_lens[j] = s ? strlen(s) : 0;
        } else {
            str_lens[j] = 0;
        }
    }

    size_t pos = 0;
    for (int32_t r = 0; r < n_rows; ++r) {
        for (int32_t j = 0; j < n_cols; ++j) {
            int32_t ct = col_types[j];
            int32_t sl = col_slots[j];
            size_t need = (ct == 2) ? (str_lens[j] + 8) : 48;
            if (pos + need >= BUF_CAP) {
                if (fwrite(buf, 1, pos, fp) != pos) {
                    free(buf); free(str_lens); fclose(fp);
                    return -4;
                }
                pos = 0;
            }
            if (ct == 0) {
                double v = f64_cols[(size_t)sl * (size_t)n_rows + (size_t)r];
                if (isfinite(v)) {
                    /* Normalize -0.0 -> 0.0 */
                    if (v == 0.0) v = 0.0;
                    int n = format_g17(v, buf + pos);
                    if (n > 0) {
                        int has_dot_or_exp = 0;
                        for (int k = 0; k < n; ++k) {
                            char ch = buf[pos + (size_t)k];
                            if (ch == '.' || ch == 'e' || ch == 'E') {
                                has_dot_or_exp = 1;
                                break;
                            }
                        }
                        pos += (size_t)n;
                        if (!has_dot_or_exp) {
                            buf[pos++] = '.';
                            buf[pos++] = '0';
                        }
                    }
                } else if (!nans_as_nulls) {
                    int n = snprintf(buf + pos, 16, "%s", isnan(v) ? "nan" : (v < 0 ? "-inf" : "inf"));
                    if (n > 0) pos += (size_t)n;
                }
            } else if (ct == 1) {
                int64_t iv = i64_cols[(size_t)sl * (size_t)n_rows + (size_t)r];
                int n = snprintf(buf + pos, 32, "%" PRId64, iv);
                if (n > 0) pos += (size_t)n;
            } else if (ct == 2) {
                size_t slen = str_lens[j];
                if (slen > 0) {
                    if (slen >= BUF_CAP / 2) {
                        if (pos > 0 && fwrite(buf, 1, pos, fp) != pos) {
                            free(buf); free(str_lens); fclose(fp);
                            return -4;
                        }
                        pos = 0;
                        if (fwrite(str_cols[sl], 1, slen, fp) != slen) {
                            free(buf); free(str_lens); fclose(fp);
                            return -4;
                        }
                    } else {
                        memcpy(buf + pos, str_cols[sl], slen);
                        pos += slen;
                    }
                }
            }
            if (j + 1 < n_cols) {
                buf[pos++] = ',';
            } else {
                buf[pos++] = '\n';
            }
        }
    }
    if (pos > 0) {
        if (fwrite(buf, 1, pos, fp) != pos) {
            free(buf); free(str_lens); fclose(fp);
            return -5;
        }
    }
    free(buf);
    free(str_lens);
    fclose(fp);
    return 0;
}

/* --------------------------------------------------------------------------
 * 12. MeasureImageQuality: exact replicas of the NumPy/SciPy hot paths
 *
 *  (a) centrosome.haralick normalized_per_object + quantize for a single object covering the whole image
 *      (labels == 1 everywhere), producing the identical int8 quantized image.
 *  (b) centrosome.haralick.cooccurrence integer pair counts for that single object.
 *  (c) Focus-score block statistics: scipy.ndimage.mean / sum over the CellProfiler grid labels, which
 *      reduce to np.bincount (sequential double accumulation in row-major order).
 * -------------------------------------------------------------------------- */

/* numpy 1.24 npy_divmod quotient (floor division of doubles), operation for operation */
static inline double npy_floor_divide_f64(double a, double b) {
    double mod = fmod(a, b);
    if (b == 0.0) return a / b;
    double div = (a - mod) / b;
    if (mod != 0.0) {
        if ((b < 0) != (mod < 0)) {
            div -= 1.0;
        }
    }
    double floordiv;
    if (div != 0.0) {
        floordiv = floor(div);
        if (div - floordiv > 0.5) floordiv += 1.0;
    } else {
        floordiv = copysign(0.0, a / b);
    }
    return floordiv;
}

/* normalized_per_object(image, labels) with labels == 1 everywhere, then quantize(normalized, nlevels):
 *   lmin, lmax  = float32 extrema of the image
 *   divisor     = (double)(float)(lmax - lmin) if lmax > lmin else 1.0
 *   normalized  = (double)(float)(img - lmin) / divisor
 *   q           = clip((int8) floor_divide(normalized, 1.0 / nlevels), 0, nlevels - 1)
 * Returns 0, or -1 if any pixel is non-finite (caller falls back to centrosome). */
int haralick_quantize_single_f32(const float *img, int64_t n, int32_t nlevels, int8_t *out_q) {
    if (n <= 0 || nlevels <= 0 || nlevels > 127) return -1;
    float lmin = img[0], lmax = img[0];
    int bad = 0;
    for (int64_t i = 0; i < n; ++i) bad |= !(fabsf(img[i]) <= 3.4028234663852886e38f);
    if (bad) return -1;
#ifdef __AVX2__
    if (n >= 8) {
        __m256 l = _mm256_loadu_ps(img), m = l;
        for (int64_t i = 8; i + 8 <= n; i += 8) {
            __m256 v = _mm256_loadu_ps(img + i);
            l = _mm256_min_ps(l, v);
            m = _mm256_max_ps(m, v);
        }
        float t[16];
        _mm256_storeu_ps(t, l);
        _mm256_storeu_ps(t + 8, m);
        for (int k = 0; k < 16; ++k) { if (t[k] < lmin) lmin = t[k]; if (t[k] > lmax) lmax = t[k]; }
        for (int64_t i = n - n % 8; i < n; ++i) { if (img[i] < lmin) lmin = img[i]; if (img[i] > lmax) lmax = img[i]; }
    } else
#endif
    for (int64_t i = 0; i < n; ++i) {
        float v = img[i];
        if (v < lmin) lmin = v;
        if (v > lmax) lmax = v;
    }
    double divisor = 1.0;
    if (lmax > lmin) {
        float d = lmax - lmin;
        divisor = (double)d;
    }
    const double step = 1.0 / (double)nlevels;
    /* For a power-of-two nlevels, step is an exact power of two and 0 <= normalized <= 1, so NumPy's
     * floor_divide(normalized, step) (fmod-based npy_divmod) is exactly floor(normalized * nlevels):
     * fmod is exact, normalized - fmod(normalized, step) is an exact multiple of step, and scaling by a
     * power of two is exact. Other nlevels use the operation-for-operation replica. */
    if ((nlevels & (nlevels - 1)) == 0) {
        const double scale = (double)nlevels;
        int64_t i = 0;
#ifdef __AVX2__
        /* normalized >= 0, so truncation is floor */
        const __m128 vmin = _mm_set1_ps(lmin);
        const __m256d vdiv = _mm256_set1_pd(divisor), vsc = _mm256_set1_pd(scale);
        const __m128i top = _mm_set1_epi32(nlevels - 1);
        for (; i + 8 <= n; i += 8) {
            __m256d a = _mm256_cvtps_pd(_mm_sub_ps(_mm_loadu_ps(img + i), vmin));
            __m256d b = _mm256_cvtps_pd(_mm_sub_ps(_mm_loadu_ps(img + i + 4), vmin));
            __m128i qa = _mm_min_epi32(_mm256_cvttpd_epi32(_mm256_mul_pd(_mm256_div_pd(a, vdiv), vsc)), top);
            __m128i qb = _mm_min_epi32(_mm256_cvttpd_epi32(_mm256_mul_pd(_mm256_div_pd(b, vdiv), vsc)), top);
            __m128i w = _mm_packs_epi32(qa, qb);
            _mm_storel_epi64((__m128i *)(out_q + i), _mm_packs_epi16(w, w));
        }
#endif
        for (; i < n; ++i) {
            float diff = img[i] - lmin;
            double normalized = (double)diff / divisor;
            int32_t qi = (int32_t)floor(normalized * scale);
            if (qi < 0) qi = 0;
            if (qi > nlevels - 1) qi = nlevels - 1;
            out_q[i] = (int8_t)qi;
        }
        return 0;
    }
    for (int64_t i = 0; i < n; ++i) {
        float diff = img[i] - lmin;
        double normalized = (double)diff / divisor;
        double qd = npy_floor_divide_f64(normalized, step);
        int8_t q = (int8_t)qd;
        if (q < 0) q = 0;
        if (q > nlevels - 1) q = (int8_t)(nlevels - 1);
        out_q[i] = q;
    }
    return 0;
}

/* centrosome.haralick.cooccurrence pair counts for one object covering the image.
 * Pairs (a, b) follow the same slicing as centrosome for each (scale_i, scale_j) sign case.
 * out_counts: nlevels * nlevels int64 (row = level of a, col = level of b); returns number of pairs. */
int64_t haralick_cooc_single_i8(
    const int8_t *q, int32_t H, int32_t W, int32_t scale_i, int32_t scale_j, int32_t nlevels, int64_t *out_counts
) {
    for (int32_t k = 0; k < nlevels * nlevels; ++k) out_counts[k] = 0;
    if (scale_i < 0) {
        scale_i = -scale_i;
        scale_j = -scale_j;
    }
    int32_t ay0, ax0, by0, bx0, rows, cols;
    if (scale_i == 0 && scale_j > 0) {
        ay0 = 0; ax0 = 0; by0 = 0; bx0 = scale_j; rows = H; cols = W - scale_j;
    } else if (scale_i > 0 && scale_j == 0) {
        ay0 = 0; ax0 = 0; by0 = scale_i; bx0 = 0; rows = H - scale_i; cols = W;
    } else if (scale_i > 0 && scale_j > 0) {
        ay0 = 0; ax0 = 0; by0 = scale_i; bx0 = scale_j; rows = H - scale_i; cols = W - scale_j;
    } else if (scale_i > 0 && scale_j < 0) {
        ay0 = 0; ax0 = -scale_j; by0 = scale_i; bx0 = 0; rows = H - scale_i; cols = W + scale_j;
    } else {
        return -1; /* (0, <= 0) is not a valid centrosome offset; caller falls back */
    }
    if (rows <= 0 || cols <= 0) return 0;
    /* Four interleaved sub-histograms break the increment dependency on runs of identical pairs;
     * integer counts are exact in any order. */
    const int32_t nb = nlevels * nlevels;
    int64_t *sub = (int64_t *)calloc((size_t)nb * 4, sizeof(int64_t));
    if (!sub) return -1;
    int64_t npairs = 0;
    for (int32_t r = 0; r < rows; ++r) {
        const int8_t *ra = q + (int64_t)(ay0 + r) * W + ax0;
        const int8_t *rb = q + (int64_t)(by0 + r) * W + bx0;
        int32_t c = 0;
        for (; c + 4 <= cols; c += 4) {
            sub[(int32_t)ra[c] * nlevels + (int32_t)rb[c]]++;
            sub[nb + (int32_t)ra[c + 1] * nlevels + (int32_t)rb[c + 1]]++;
            sub[2 * nb + (int32_t)ra[c + 2] * nlevels + (int32_t)rb[c + 2]]++;
            sub[3 * nb + (int32_t)ra[c + 3] * nlevels + (int32_t)rb[c + 3]]++;
        }
        for (; c < cols; ++c) sub[(int32_t)ra[c] * nlevels + (int32_t)rb[c]]++;
        npairs += cols;
    }
    for (int32_t k = 0; k < nb; ++k) out_counts[k] = sub[k] + sub[nb + k] + sub[2 * nb + k] + sub[3 * nb + k];
    free(sub);
    return npairs;
}

/* CellProfiler MeasureImageQuality focus-score grid: label(i, j) = int(i * m / H) * n + int(j * n / W) + 1,
 * or 0 where mask == 0. Sums follow np.bincount: one sequential double accumulation per label in
 * row-major pixel order.
 *   pass 1 (lm == NULL): out_sum[label] += (double)img, out_cnt[label] += 1
 *   pass 2 (lm != NULL): out_sum[label] += ((double)img - lm[label])^2   (labels > 0 only)
 * out arrays have m * n + 1 entries and must be zeroed by the caller. */
int miq_grid_stats_f32(
    const float *img, const uint8_t *mask, int32_t H, int32_t W, int32_t m, int32_t n,
    const double *lm, double *out_sum, int64_t *out_cnt
) {
    if (H <= 0 || W <= 0 || m <= 0 || n <= 0) return -1;
    int32_t *jlab = (int32_t *)malloc((size_t)W * sizeof(int32_t));
    if (!jlab) return -1;
    for (int32_t j = 0; j < W; ++j) jlab[j] = (int32_t)(((double)j * (double)n) / (double)W);
    for (int32_t i = 0; i < H; ++i) {
        int32_t ilab = (int32_t)(((double)i * (double)m) / (double)H);
        const float *row = img + (int64_t)i * W;
        const uint8_t *mrow = mask ? mask + (int64_t)i * W : NULL;
        for (int32_t j = 0; j < W; ++j) {
            int32_t lab = (mrow && !mrow[j]) ? 0 : ilab * n + jlab[j] + 1;
            double v = (double)row[j];
            if (lm == NULL) {
                out_sum[lab] += v;
                if (out_cnt) out_cnt[lab] += 1;
            } else if (lab > 0) {
                double d = v - lm[lab];
                out_sum[lab] += d * d;
            }
        }
    }
    free(jlab);
    return 0;
}

/* Unmasked focus grid for one scale. Within an image row each grid cell covers one contiguous run of
 * columns, so a cell's running sum is loaded once, advanced pixel by pixel in column order and stored back:
 * the same sequence of double additions as np.bincount (rows in order, columns in order). Four cells of a
 * row are advanced together (independent chains). Counts are integers. */
static int grid_runs_unmasked_f32(
    const float *img, int32_t H, int32_t W, int32_t m, int32_t n, const double *lm, double *out_sum, int64_t *out_cnt
) {
    int32_t *start = (int32_t *)malloc(((size_t)n + 1) * sizeof(int32_t));
    if (!start) return -1;
    /* run r = columns with int(j * n / W) == r; labels are increasing in j and every r in [0, n) occurs */
    int32_t r = 0;
    start[0] = 0;
    for (int32_t j = 0; j < W; ++j) {
        int32_t lab = (int32_t)(((double)j * (double)n) / (double)W);
        while (r < lab) start[++r] = j;
    }
    while (r < n) start[++r] = W;
    for (int32_t i = 0; i < H; ++i) {
        const int32_t base = (int32_t)(((double)i * (double)m) / (double)H) * n + 1;
        const float *row = img + (int64_t)i * W;
        int32_t g = 0;
        for (; g + 4 <= n; g += 4) {
            const int32_t s0 = start[g], s1 = start[g + 1], s2 = start[g + 2], s3 = start[g + 3], e3 = start[g + 4];
            const int32_t l0 = s1 - s0, l1 = s2 - s1, l2 = s3 - s2, l3 = e3 - s3;
            int32_t lmin = l0;
            if (l1 < lmin) lmin = l1;
            if (l2 < lmin) lmin = l2;
            if (l3 < lmin) lmin = l3;
            double a0 = out_sum[base + g], a1 = out_sum[base + g + 1], a2 = out_sum[base + g + 2], a3 = out_sum[base + g + 3];
            if (lm == NULL) {
                int32_t t = 0;
                for (; t < lmin; ++t) {
                    a0 += (double)row[s0 + t];
                    a1 += (double)row[s1 + t];
                    a2 += (double)row[s2 + t];
                    a3 += (double)row[s3 + t];
                }
                for (int32_t u = t; u < l0; ++u) a0 += (double)row[s0 + u];
                for (int32_t u = t; u < l1; ++u) a1 += (double)row[s1 + u];
                for (int32_t u = t; u < l2; ++u) a2 += (double)row[s2 + u];
                for (int32_t u = t; u < l3; ++u) a3 += (double)row[s3 + u];
                out_cnt[base + g] += l0;
                out_cnt[base + g + 1] += l1;
                out_cnt[base + g + 2] += l2;
                out_cnt[base + g + 3] += l3;
            } else {
                const double m0 = lm[base + g], m1 = lm[base + g + 1], m2 = lm[base + g + 2], m3 = lm[base + g + 3];
                int32_t t = 0;
                for (; t < lmin; ++t) {
                    double d0 = (double)row[s0 + t] - m0, d1 = (double)row[s1 + t] - m1;
                    double d2 = (double)row[s2 + t] - m2, d3 = (double)row[s3 + t] - m3;
                    a0 += d0 * d0;
                    a1 += d1 * d1;
                    a2 += d2 * d2;
                    a3 += d3 * d3;
                }
                for (int32_t u = t; u < l0; ++u) { double d = (double)row[s0 + u] - m0; a0 += d * d; }
                for (int32_t u = t; u < l1; ++u) { double d = (double)row[s1 + u] - m1; a1 += d * d; }
                for (int32_t u = t; u < l2; ++u) { double d = (double)row[s2 + u] - m2; a2 += d * d; }
                for (int32_t u = t; u < l3; ++u) { double d = (double)row[s3 + u] - m3; a3 += d * d; }
            }
            out_sum[base + g] = a0;
            out_sum[base + g + 1] = a1;
            out_sum[base + g + 2] = a2;
            out_sum[base + g + 3] = a3;
        }
        for (; g < n; ++g) {
            double a = out_sum[base + g];
            if (lm == NULL) {
                for (int32_t j = start[g]; j < start[g + 1]; ++j) a += (double)row[j];
                out_cnt[base + g] += start[g + 1] - start[g];
            } else {
                const double mm = lm[base + g];
                for (int32_t j = start[g]; j < start[g + 1]; ++j) { double d = (double)row[j] - mm; a += d * d; }
            }
            out_sum[base + g] = a;
        }
    }
    free(start);
    return 0;
}

/* Focus-score grid statistics for several scales in one pass over the image. Each scale's labels, sums
 * and counts are exactly those of miq_grid_stats_f32 (same per-label sequential row-major accumulation);
 * the scales only share the pixel reads, giving independent accumulation chains.
 *   ms, ns: per-scale grid sizes; lms: per-scale local means (NULL for pass 1) or NULL array;
 *   sums: per-scale zeroed double[m*n+1]; cnts: per-scale zeroed int64[m*n+1] (pass 1) or NULL array. */
int miq_grid_stats_multi_f32(
    const float *img, const uint8_t *mask, int32_t H, int32_t W, int32_t ns_scales,
    const int32_t *ms, const int32_t *ns, const double *const *lms, double *const *sums, int64_t *const *cnts
) {
    if (H <= 0 || W <= 0 || ns_scales <= 0 || ns_scales > 16) return -1;
    for (int32_t s = 0; s < ns_scales; ++s) if (ms[s] <= 0 || ns[s] <= 0) return -1;
    if (mask == NULL) {
        for (int32_t s = 0; s < ns_scales; ++s)
            if (grid_runs_unmasked_f32(img, H, W, ms[s], ns[s], lms ? lms[s] : NULL, sums[s], lms ? NULL : cnts[s]) != 0)
                return -1;
        return 0;
    }
    int32_t *jlab = (int32_t *)malloc((size_t)W * (size_t)ns_scales * sizeof(int32_t));
    if (!jlab) return -1;
    for (int32_t s = 0; s < ns_scales; ++s)
        for (int32_t j = 0; j < W; ++j)
            jlab[(int64_t)s * W + j] = (int32_t)(((double)j * (double)ns[s]) / (double)W);
    int32_t ilab[16];
    const int pass2 = (lms != NULL);
    for (int32_t i = 0; i < H; ++i) {
        for (int32_t s = 0; s < ns_scales; ++s)
            ilab[s] = (int32_t)(((double)i * (double)ms[s]) / (double)H) * ns[s] + 1;
        const float *row = img + (int64_t)i * W;
        const uint8_t *mrow = mask ? mask + (int64_t)i * W : NULL;
        for (int32_t j = 0; j < W; ++j) {
            const int masked = (mrow && !mrow[j]);
            const double v = (double)row[j];
            for (int32_t s = 0; s < ns_scales; ++s) {
                const int32_t lab = masked ? 0 : ilab[s] + jlab[(int64_t)s * W + j];
                if (!pass2) {
                    sums[s][lab] += v;
                    cnts[s][lab] += 1;
                } else if (lab > 0) {
                    const double d = v - lms[s][lab];
                    sums[s][lab] += d * d;
                }
            }
        }
    }
    free(jlab);
    return 0;
}

/* numpy.median of a float32 array (any shape, flattened), reproduced exactly:
 *   odd n:  the (n/2)-th order statistic;  even n: float32((float32)(lo + hi) / 2) of the two middle ones
 * (np.mean of the two partitioned float32 values). Order statistics are algorithm-independent except for
 * signed zeros, so arrays containing -0.0 or NaN return -1 and the caller uses NumPy. */
static inline uint32_t f32_key(float f) {
    uint32_t u;
    memcpy(&u, &f, 4);
    return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}
static inline float f32_from_key(uint32_t k) {
    uint32_t u = (k & 0x80000000u) ? (k & 0x7FFFFFFFu) : ~k;
    float f;
    memcpy(&f, &u, 4);
    return f;
}
/* k-th smallest key (0-based) among keys[0..n), plus count of keys <= it. Two 16-bit histogram passes. */
static int select_key_u32(const float *x, int64_t n, int64_t k, uint32_t *out_key, int64_t *out_le) {
    int64_t *hist = (int64_t *)calloc(65536, sizeof(int64_t));
    if (!hist) return -1;
    for (int64_t i = 0; i < n; ++i) hist[f32_key(x[i]) >> 16]++;
    int64_t below = 0;
    uint32_t hi = 0;
    for (uint32_t b = 0; b < 65536; ++b) {
        if (below + hist[b] > k) { hi = b; break; }
        below += hist[b];
    }
    memset(hist, 0, 65536 * sizeof(int64_t));
    for (int64_t i = 0; i < n; ++i) {
        uint32_t key = f32_key(x[i]);
        if ((key >> 16) == hi) hist[key & 0xFFFFu]++;
    }
    int64_t kk = k - below, acc = 0;
    uint32_t lo = 0;
    for (uint32_t b = 0; b < 65536; ++b) {
        if (acc + hist[b] > kk) { lo = b; acc += hist[b]; break; }
        acc += hist[b];
    }
    free(hist);
    *out_key = (hi << 16) | lo;
    *out_le = below + acc;
    return 0;
}
int median_f32_exact(const float *x, int64_t n, float *out) {
    if (n <= 0) return -1;
    for (int64_t i = 0; i < n; ++i) {
        uint32_t u;
        memcpy(&u, &x[i], 4);
        if (isnan(x[i]) || u == 0x80000000u) return -1;
    }
    const int64_t k2 = n / 2;
    if (n % 2 == 1) {
        uint32_t key; int64_t le;
        if (select_key_u32(x, n, k2, &key, &le) != 0) return -1;
        *out = f32_from_key(key);
        return 0;
    }
    uint32_t key1; int64_t le1;
    if (select_key_u32(x, n, k2 - 1, &key1, &le1) != 0) return -1;
    uint32_t key2 = key1;
    if (le1 <= k2) {
        key2 = 0xFFFFFFFFu;
        for (int64_t i = 0; i < n; ++i) {
            uint32_t key = f32_key(x[i]);
            if (key > key1 && key < key2) key2 = key;
        }
    }
    volatile float s = f32_from_key(key1) + f32_from_key(key2);
    volatile float m = s / 2.0f;
    *out = m;
    return 0;
}

/* --------------------------------------------------------------------------
 * 13. Object bookkeeping: per-label pixel counts and integer coordinate sums of a 2-D label image.
 *     scipy.ndimage.center_of_mass(ones, labels, index) sums integer-valued doubles, which is exact in
 *     any order below 2^53, so (double)sum / (double)count reproduces it bit for bit.
 *     Labels must lie in [0, nlab); returns -1 otherwise (caller falls back to SciPy).
 * -------------------------------------------------------------------------- */
#define LABEL_COM_BODY                                                         \
    for (int64_t k = 0; k < nlab; ++k) { cnt[k] = 0; si[k] = 0; sj[k] = 0; } \
    for (int32_t i = 0; i < H; ++i) {                                          \
        const int64_t off = (int64_t)i * W;                                    \
        for (int32_t j = 0; j < W; ++j) {                                      \
            const int64_t l = (int64_t)labels[off + j];                        \
            if (l < 0 || l >= nlab) return -1;                                 \
            cnt[l] += 1; si[l] += i; sj[l] += j;                               \
        }                                                                      \
    }                                                                          \
    return 0;
int label_com_2d_i32(const int32_t *labels, int32_t H, int32_t W, int64_t nlab, int64_t *cnt, int64_t *si, int64_t *sj) {
    LABEL_COM_BODY
}
int label_com_2d_i64(const int64_t *labels, int32_t H, int32_t W, int64_t nlab, int64_t *cnt, int64_t *si, int64_t *sj) {
    LABEL_COM_BODY
}
#undef LABEL_COM_BODY

/* --------------------------------------------------------------------------
 * 14. scikit-image 0.18 watershed_raveled (compactness == 0, no watershed lines), replicated exactly.
 *
 *  Same binary heap as skimage's heap_general.pxi / heap_watershed.pxi: items ordered by
 *  (value, age) with `smaller(a, b) = a.value != b.value ? a.value < b.value : a.age < b.age`; push sifts
 *  up while strictly smaller than the parent; pop moves the last item to the root and sifts down, preferring
 *  the left child, then the right child only if strictly smaller than the current smallest. Markers are
 *  pushed in marker_locations order with age 0 (so ties among equal-valued markers are resolved by this exact
 *  heap mechanics); every other push gets a fresh age. Pixels are labeled when pushed.
 *  Items are moved instead of pointer-swapped, which yields the same positions after every operation.
 * -------------------------------------------------------------------------- */
typedef struct {
    double value;
    int64_t age;
    int64_t index;
    int64_t source;
} ws_item;

static inline int ws_smaller(const ws_item *a, const ws_item *b) {
    if (a->value != b->value) return a->value < b->value;
    return a->age < b->age;
}

typedef struct {
    ws_item *data;
    int64_t items, space;
} ws_heap;

static int ws_push(ws_heap *h, const ws_item *e) {
    if (h->items == h->space) {
        int64_t ns = h->space * 2;
        ws_item *nd = (ws_item *)realloc(h->data, (size_t)ns * sizeof(ws_item));
        if (!nd) return -1;
        h->data = nd;
        h->space = ns;
    }
    int64_t child = h->items++;
    ws_item *d = h->data;
    while (child > 0) {
        int64_t parent = (child + 1) / 2 - 1;
        if (ws_smaller(e, &d[parent])) {
            d[child] = d[parent];
            child = parent;
        } else {
            break;
        }
    }
    d[child] = *e;
    return 0;
}

static void ws_pop(ws_heap *h, ws_item *dest) {
    ws_item *d = h->data;
    *dest = d[0];
    h->items -= 1;
    if (h->items == 0) return;
    const ws_item last = d[h->items];
    const int64_t n = h->items;
    int64_t i = 0;
    for (;;) {
        int64_t l = 2 * i + 1, r = 2 * i + 2;
        if (l >= n) break;
        const ws_item *smallest = &last;
        int64_t si = i;
        if (ws_smaller(&d[l], smallest)) { smallest = &d[l]; si = l; }
        if (r < n && ws_smaller(&d[r], smallest)) { smallest = &d[r]; si = r; }
        if (si == i) break;
        d[i] = d[si];
        i = si;
    }
    d[i] = last;
}

/* 16-byte item for images with fewer than 2^32 pixels: key = age << 32 | index. Comparisons use only
 * (value, age), exactly as above, so every push/pop moves the same items to the same positions. */
typedef struct {
    double value;
    uint64_t key;
} ws16_item;

static inline int ws16_smaller(const ws16_item *a, const ws16_item *b) {
    if (a->value != b->value) return a->value < b->value;
    return (a->key >> 32) < (b->key >> 32);
}

typedef struct {
    ws16_item *data;
    int64_t items, space;
} ws16_heap;

static int ws16_push(ws16_heap *h, ws16_item e) {
    if (h->items == h->space) {
        int64_t ns = h->space * 2;
        ws16_item *nd = (ws16_item *)realloc(h->data, (size_t)ns * sizeof(ws16_item));
        if (!nd) return -1;
        h->data = nd;
        h->space = ns;
    }
    int64_t child = h->items++;
    ws16_item *d = h->data;
    while (child > 0) {
        int64_t parent = (child + 1) / 2 - 1;
        if (ws16_smaller(&e, &d[parent])) {
            d[child] = d[parent];
            child = parent;
        } else {
            break;
        }
    }
    d[child] = e;
    return 0;
}

static ws16_item ws16_pop(ws16_heap *h) {
    ws16_item *d = h->data;
    ws16_item top = d[0];
    h->items -= 1;
    if (h->items == 0) return top;
    const ws16_item last = d[h->items];
    const int64_t n = h->items;
    int64_t i = 0;
    for (;;) {
        int64_t l = 2 * i + 1, r = 2 * i + 2;
        if (l >= n) break;
        const ws16_item *smallest = &last;
        int64_t si = i;
        if (ws16_smaller(&d[l], smallest)) { smallest = &d[l]; si = l; }
        if (r < n && ws16_smaller(&d[r], smallest)) { smallest = &d[r]; si = r; }
        if (si == i) break;
        d[i] = d[si];
        i = si;
    }
    d[i] = last;
    return top;
}

static int watershed_raveled_exact16(
    const double *image, const int64_t *marker_locations, int64_t n_markers,
    const int64_t *structure, int64_t nneighbors, const uint8_t *mask, int32_t *output
) {
    ws16_heap h;
    h.space = 1000;
    h.items = 0;
    h.data = (ws16_item *)malloc((size_t)h.space * sizeof(ws16_item));
    if (!h.data) return -1;
    ws16_item e;
    for (int64_t k = 0; k < n_markers; ++k) {
        uint64_t index = (uint64_t)marker_locations[k];
        e.value = image[index];
        e.key = index;
        if (ws16_push(&h, e) != 0) { free(h.data); return -1; }
    }
    uint64_t age = 1;
    while (h.items > 0) {
        ws16_item top = ws16_pop(&h);
        int64_t cidx = (int64_t)(top.key & 0xffffffffu);
        int32_t lab = output[cidx];
        for (int64_t k = 0; k < nneighbors; ++k) {
            int64_t nidx = structure[k] + cidx;
            if (!mask[nidx]) continue;
            if (output[nidx]) continue;
            age += 1;
            output[nidx] = lab;
            e.value = image[nidx];
            e.key = (age << 32) | (uint64_t)nidx;
            if (ws16_push(&h, e) != 0) { free(h.data); return -1; }
        }
    }
    free(h.data);
    return 0;
}

/* Integer-key item for images whose values are all exact float32 values (camera images and their corrections):
 * key = order-preserving value bits << 32 | age, so (value, age) is one unsigned comparison. */
typedef struct {
    uint64_t key;
    int64_t index;
} wsk_item;

/* Same final heap as ws16_pop. The hole always moves to the smaller child (the left one on ties) and `last` stops at
 * the first path element that is not smaller than it. Walking the hole to a leaf first and moving `last` back up
 * finds the same place with a branch-free descent. */
static inline wsk_item wsk_pop(wsk_item *d, int64_t *items) {
    const wsk_item top = d[0];
    const int64_t n = --(*items);
    if (n == 0) return top;
    const wsk_item last = d[n];
    int64_t i = 0, c = 1;
    while (c + 1 < n) {
        __builtin_prefetch(&d[4 * c + 3]);
        __builtin_prefetch(&d[4 * c + 7]);
        c += (d[c + 1].key < d[c].key);
        d[i] = d[c];
        i = c;
        c = 2 * i + 1;
    }
    if (c < n) { d[i] = d[c]; i = c; }
    while (i > 0) {
        int64_t p = (i - 1) >> 1;
        if (d[p].key < last.key) break;
        d[i] = d[p];
        i = p;
    }
    d[i] = last;
    return top;
}

/* Returns 1 if the inputs do not qualify (nothing written), -1 on allocation failure, 0 when done. */
static int watershed_raveled_exact_f32keys(
    const double *image, const int64_t *marker_locations, int64_t n_markers,
    const int64_t *structure, int64_t nneighbors, const uint8_t *mask, int32_t *output, int64_t npix
) {
    uint32_t *vk = (uint32_t *)malloc((size_t)npix * sizeof(uint32_t));
    if (!vk) return -1;
    int bad = 0;
    int64_t cap = n_markers + 1;
    for (int64_t i = 0; i < npix; ++i) {
        float f = (float)image[i];
        bad |= ((double)f != image[i]); /* also catches NaN */
        vk[i] = f32_to_sortable_u32(f);
        cap += (mask[i] != 0);
    }
    wsk_item *d = bad ? NULL : (wsk_item *)malloc((size_t)cap * sizeof(wsk_item));
    if (!d) { free(vk); return bad ? 1 : -1; }
    int64_t n = 0;
#define WSK_PUSH(k_, x_) do { \
        uint64_t key_ = (k_); int64_t ch_ = n++; \
        while (ch_ > 0) { \
            int64_t p_ = (ch_ - 1) >> 1; \
            if (!(key_ < d[p_].key)) break; \
            d[ch_] = d[p_]; ch_ = p_; \
        } \
        d[ch_].key = key_; d[ch_].index = (x_); \
    } while (0)
    for (int64_t k = 0; k < n_markers; ++k) WSK_PUSH((uint64_t)vk[marker_locations[k]] << 32, marker_locations[k]);
    uint64_t age = 1;
    while (n > 0) {
        const wsk_item top = wsk_pop(d, &n);
        const int32_t lab = output[top.index];
        for (int64_t k = 0; k < nneighbors; ++k) {
            const int64_t x = structure[k] + top.index;
            if (!mask[x] || output[x]) continue;
            age += 1;
            output[x] = lab;
            WSK_PUSH(((uint64_t)vk[x] << 32) | age, x);
        }
    }
#undef WSK_PUSH
    free(d);
    free(vk);
    return 0;
}

int watershed_raveled_exact(
    const double *image, const int64_t *marker_locations, int64_t n_markers,
    const int64_t *structure, int64_t nneighbors, const uint8_t *mask, int32_t *output, int64_t npix
) {
    if (npix > 0 && npix < ((int64_t)1 << 31) && n_markers < ((int64_t)1 << 31)) {
        int rc = watershed_raveled_exact_f32keys(image, marker_locations, n_markers, structure, nneighbors, mask, output, npix);
        if (rc <= 0) return rc;
        return watershed_raveled_exact16(image, marker_locations, n_markers, structure, nneighbors, mask, output);
    }
    ws_heap h;
    h.space = 1000;
    h.items = 0;
    h.data = (ws_item *)malloc((size_t)h.space * sizeof(ws_item));
    if (!h.data) return -1;
    ws_item elem, ne;
    for (int64_t k = 0; k < n_markers; ++k) {
        int64_t index = marker_locations[k];
        elem.value = image[index];
        elem.age = 0;
        elem.index = index;
        elem.source = index;
        if (ws_push(&h, &elem) != 0) { free(h.data); return -1; }
    }
    int64_t age = 1;
    while (h.items > 0) {
        ws_pop(&h, &elem);
        for (int64_t k = 0; k < nneighbors; ++k) {
            int64_t nidx = structure[k] + elem.index;
            if (!mask[nidx]) continue;
            if (output[nidx]) continue;
            age += 1;
            output[nidx] = output[elem.index];
            ne.value = image[nidx];
            ne.age = age;
            ne.index = nidx;
            ne.source = elem.source;
            if (ws_push(&h, &ne) != 0) { free(h.data); return -1; }
        }
    }
    free(h.data);
    return 0;
}

/* --------------------------------------------------------------------------
 * 15. centrosome.threshold.get_otsu_threshold (weighted variance, two- and three-class),
 *     replicated exactly. The caller keeps NumPy's own log_transform/inverse_log_transform;
 *     these kernels only replace the sort and centrosome.otsu.otsu/otsu3 arithmetic.
 * -------------------------------------------------------------------------- */

/* Keep the values >= 0 (NaN dropped; -0.0 stored as +0.0, which log_transform clamps to the
 * same noise floor), sort them with an LSD radix sort on their bit patterns and collapse equal
 * values into runs. Returns the number of kept values, or -1 for +Inf or allocation failure. */
int64_t otsu_sorted_runs_f32(const float *in, int64_t n, float *uniq, int64_t *counts, int64_t *n_uniq) {
    *n_uniq = 0;
    if (n <= 0) return 0;
    uint32_t *a = (uint32_t *)malloc((size_t)n * sizeof(uint32_t));
    uint32_t *b = (uint32_t *)malloc((size_t)n * sizeof(uint32_t));
    if (!a || !b) { free(a); free(b); return -1; }
    int64_t m = 0;
    static const int shift[3] = {0, 11, 22};
    int64_t hist[3][2048];
    memset(hist, 0, sizeof(hist));
    for (int64_t k = 0; k < n; ++k) {
        float v = in[k];
        if (v >= 0.0f) {
            uint32_t u;
            memcpy(&u, &v, 4);
            u &= 0x7fffffffu;
            if (u >= 0x7f800000u) { free(a); free(b); return -1; }
            a[m++] = u;
            hist[0][u & 2047u]++;
            hist[1][(u >> 11) & 2047u]++;
            hist[2][u >> 22]++;
        }
    }
    uint32_t *src = a, *dst = b;
    for (int p = 0; p < 3; ++p) {
        int64_t *h = hist[p];
        int skip = 0;
        for (int d = 0; d < 2048; ++d) {
            if (h[d] == m) { skip = 1; break; }
            if (h[d]) break;
        }
        if (skip) continue;
        int64_t off = 0;
        for (int d = 0; d < 2048; ++d) { int64_t c = h[d]; h[d] = off; off += c; }
        int s = shift[p];
        for (int64_t k = 0; k < m; ++k) {
            uint32_t u = src[k];
            dst[h[(u >> s) & 2047u]++] = u;
        }
        uint32_t *t = src; src = dst; dst = t;
    }
    int64_t nu = 0;
    for (int64_t k = 0; k < m;) {
        uint32_t u = src[k];
        int64_t j = k + 1;
        while (j < m && src[j] == u) ++j;
        float f;
        memcpy(&f, &u, 4);
        uniq[nu] = f;
        counts[nu] = j - k;
        ++nu;
        k = j;
    }
    *n_uniq = nu;
    free(a);
    free(b);
    return m;
}

/* centrosome.otsu.running_variance over the run-length expanded sequence, sampled.
 * Forward (reverse == 0): var[i] for i = first, first + step, ... (i < n).
 * Reverse (reverse == 1): running_variance(flipud(x))[i] at those i.
 * Also fills cs/cs2 (cumsum of x and x**2 at the sampled i) and xs (x at the sampled i)
 * when non-NULL. */
static void otsu_running_var_sampled(const double *y, const int64_t *cnt, int64_t k, int64_t n, int reverse,
                                     int64_t first, int64_t step, double *var_out, double *cs_out,
                                     double *cs2_out, double *xs_out) {
    int64_t i = 0, next = first, a = 0;
    double cs = 0.0, cs2 = 0.0, mprev = 0.0, s = 0.0;
    for (int64_t rr = 0; rr < k; ++rr) {
        int64_t r = reverse ? (k - 1 - rr) : rr;
        double x = y[r];
        double x2 = x * x;
        for (int64_t c = cnt[r]; c > 0; --c, ++i) {
            if (i == 0) {
                cs = x;
                cs2 = x2;
                mprev = cs / 1.0;
            } else {
                cs = cs + x;
                cs2 = cs2 + x2;
                double mi = cs / (double)(i + 1);
                double prod = (x - mprev) * (x - mi);
                s = (i == 1) ? prod : s + prod;
                mprev = mi;
            }
            if (i == next) {
                var_out[a] = (i == 0) ? 0.0 : s / (double)i;
                if (cs_out) cs_out[a] = cs;
                if (cs2_out) cs2_out[a] = cs2;
                if (xs_out) xs_out[a] = x;
                ++a;
                next += step;
            }
        }
    }
}

/* y: stretched log values of the sorted runs (must be non-decreasing), cnt: run lengths, n: total.
 * three_class == 0: centrosome.otsu.otsu(bins=256) -> out[0].
 * three_class == 1: centrosome.otsu.otsu3(bins=128) -> out[0], out[1].
 * Returns 0, or 1 when the caller must fall back to the stock code. */
int otsu_runs_f64(const double *y, const int64_t *cnt, int64_t k, int64_t n, int three_class, double *out) {
    if (k < 1 || n < 2) return 1;
    if (!(y[0] == y[0])) return 1;
    for (int64_t r = 1; r < k; ++r)
        if (!(y[r] >= y[r - 1])) return 1;
    if (!three_class) {
        int64_t bins = 256;
        if (bins > n) bins = n;
        int64_t step = n / bins;
        int64_t L = (n - 1 + step - 1) / step;
        double *buf = (double *)malloc((size_t)(3 * L + 3) * sizeof(double));
        if (!buf) return 1;
        double *var = buf, *rv = buf + L + 1, *th = buf + 2 * L + 2;
        /* var at 0, step, ...; thresholds = data[1::step] */
        otsu_running_var_sampled(y, cnt, k, n, 0, 0, step, var, NULL, NULL, NULL);
        {
            int64_t pos = 0, next = 1, a = 0;
            for (int64_t r = 0; r < k && a < L; ++r) {
                int64_t end = pos + cnt[r];
                while (next < end && a < L) { th[a++] = y[r]; next += step; }
                pos = end;
            }
        }
        /* rvar[q] = running_variance(flip)[n-1-q] for q = 1 + a*step; reverse index i = n-2-a*step */
        int64_t qlast = 1 + (L - 1) * step;
        int64_t ifirst = n - 1 - qlast;
        otsu_running_var_sampled(y, cnt, k, n, 1, ifirst, step, rv, NULL, NULL, NULL);
        double best = 0.0;
        int64_t bi = -1;
        int has_nan = 0;
        for (int64_t a = 0; a < L; ++a) {
            double lo = var[a] * (double)(a * step);
            double hi = rv[L - 1 - a] * (double)(n - (1 + a * step));
            double sc = lo + hi;
            if (sc != sc) { has_nan = 1; break; }
            if (bi < 0 || sc < best) { best = sc; bi = a; }
        }
        double t;
        if (has_nan) {
            t = th[0];
        } else {
            int64_t il = bi == 0 ? 0 : bi - 1;
            int64_t ih = bi == L - 1 ? L - 1 : bi + 1;
            t = (th[il] + th[ih]) / 2.0;
        }
        out[0] = t;
        free(buf);
        return 0;
    } else {
        int64_t bins = 128;
        if (bins > n) bins = n;
        int64_t bl = n / bins;
        int64_t L = (n - 1) / bl + 1;
        double *buf = (double *)malloc((size_t)(7 * L) * sizeof(double));
        if (!buf) return 1;
        double *var = buf, *rv = buf + L, *cs = buf + 2 * L, *cs2 = buf + 3 * L, *th = buf + 4 * L;
        double *slo = buf + 5 * L, *shi = buf + 6 * L;
        otsu_running_var_sampled(y, cnt, k, n, 0, 0, bl, var, cs, cs2, th);
        int64_t ifirst = n - 1 - (L - 1) * bl;
        otsu_running_var_sampled(y, cnt, k, n, 1, ifirst, bl, rv, NULL, NULL, NULL);
        for (int64_t a = 0; a < L; ++a) {
            int64_t p = a * bl;
            slo[a] = var[a] * (double)p;
            shi[a] = rv[L - 1 - a] * (double)(n - p);
        }
        double best = 0.0;
        int64_t ba = -1, bb = -1;
        for (int64_t a = 0; a < L; ++a) {
            int64_t pa = a * bl;
            double lo = slo[(pa * bins) / n];
            for (int64_t b = 0; b < L; ++b) {
                int64_t pb = b * bl;
                double sm;
                if (a >= b) {
                    sm = INFINITY;
                } else {
                    double diff = (double)(pb - pa);
                    double mean = (cs[b] - cs[a]) / diff;
                    double mean2 = (cs2[b] - cs2[a]) / diff;
                    sm = diff * (mean2 - mean * mean);
                }
                double sc = (lo + sm) + shi[(pb * bins) / n];
                if (sc != sc) { free(buf); return 1; }
                if (ba < 0 || sc < best) { best = sc; ba = a; bb = b; }
            }
        }
        out[0] = th[ba];
        out[1] = th[bb];
        free(buf);
        return 0;
    }
}

/* --------------------------------------------------------------------------
 * 16. scipy.ndimage._measurements._select (per-label min/max and their positions), replicated exactly.
 *
 *  SciPy argsorts the whole image and lets the last (first) sorted element of a label win, so among tied extremes
 *  the winner depends on NumPy's introsort. Labels whose extreme is unique need no sort. For the rest, the kernel
 *  replays NumPy 1.24's aquicksort (median of 3, larger side pushed, insertion sort at <= 16 elements) and skips partitions
 *  whose value range contains no tied extreme: partitions are disjoint, so skipping one changes no other.
 * -------------------------------------------------------------------------- */
typedef struct {
    double v;
    int64_t i;
} sel_item;

#define SEL_SWAP(a, b) do { sel_item t_ = (a); (a) = (b); (b) = t_; } while (0)

static int cmp_f64_asc(const void *a, const void *b) {
    double x = *(const double *)a, y = *(const double *)b;
    return (x > y) - (x < y);
}

/* 1 if a marked value lies in [lo, hi] */
static inline int sel_has_mark(const double *mk, int64_t n, double lo, double hi) {
    int64_t a = 0, b = n;
    while (a < b) {
        int64_t m = (a + b) >> 1;
        if (mk[m] < lo) a = m + 1; else b = m;
    }
    return a < n && mk[a] <= hi;
}

static int sel_replay_quicksort(sel_item *s, int64_t num, const double *mk, int64_t n_mk) {
    sel_item *pl = s, *pr = s + num - 1;
    struct { sel_item *l, *r; int depth; double lo, hi; } stack[128];
    int sp = 0;
    int cdepth = (num > 0) ? (63 - __builtin_clzll((unsigned long long)num)) * 2 : 0;
    double lo = -INFINITY, hi = INFINITY;
    for (;;) {
        if (cdepth < 0) return -1; /* NumPy switches to heapsort: leave it to NumPy */
        int skip = !sel_has_mark(mk, n_mk, lo, hi);
        while (!skip && (pr - pl) > 15) {
            sel_item *pm = pl + ((pr - pl) >> 1);
            if (pm->v < pl->v) SEL_SWAP(*pm, *pl);
            if (pr->v < pm->v) SEL_SWAP(*pr, *pm);
            if (pm->v < pl->v) SEL_SWAP(*pm, *pl);
            double vp = pm->v;
            sel_item *pi = pl, *pj = pr - 1;
            SEL_SWAP(*pm, *pj);
            for (;;) {
                do { ++pi; } while (pi->v < vp);
                do { --pj; } while (vp < pj->v);
                if (pi >= pj) break;
                SEL_SWAP(*pi, *pj);
            }
            SEL_SWAP(*pi, *(pr - 1));
            --cdepth;
            if (sp >= 128) return -1;
            stack[sp].depth = cdepth;
            if (pi - pl < pr - pi) {
                stack[sp].l = pi + 1; stack[sp].r = pr; stack[sp].lo = vp; stack[sp].hi = hi;
                pr = pi - 1;
                hi = vp;
            } else {
                stack[sp].l = pl; stack[sp].r = pi - 1; stack[sp].lo = lo; stack[sp].hi = vp;
                pl = pi + 1;
                lo = vp;
            }
            ++sp;
            skip = !sel_has_mark(mk, n_mk, lo, hi);
        }
        if (!skip) {
            for (sel_item *pi = pl + 1; pi <= pr; ++pi) {
                sel_item x = *pi, *pj = pi;
                while (pj > pl && x.v < (pj - 1)->v) { *pj = *(pj - 1); --pj; }
                *pj = x;
            }
        }
        if (sp == 0) return 0;
        --sp;
        pl = stack[sp].l; pr = stack[sp].r; cdepth = stack[sp].depth; lo = stack[sp].lo; hi = stack[sp].hi;
    }
}

/* labels in 0..nlab-1. need[L] != 0: positions are wanted for label L. minpos/maxpos may be NULL.
 * mins/maxs/minpos/maxpos have nlab entries, preset by the caller to the value for absent labels.
 * Returns 0, or -1 (NaN, -0.0, heapsort depth, or allocation failure): use SciPy. */
int nd_select_labels_f64(const double *v, const int32_t *labels, int64_t n, int64_t nlab, const uint8_t *need,
                         double *mins, double *maxs, int64_t *minpos, int64_t *maxpos) {
    int rc = -1;
    int64_t want_pos = (minpos || maxpos) ? nlab : 1;
    double *lo = (double *)malloc((size_t)nlab * sizeof(double));
    double *hi = (double *)malloc((size_t)nlab * sizeof(double));
    int64_t *plo = (int64_t *)malloc((size_t)want_pos * sizeof(int64_t));
    int64_t *phi = (int64_t *)malloc((size_t)want_pos * sizeof(int64_t));
    uint8_t *tie = (uint8_t *)calloc((size_t)nlab, 1); /* bit 0: tied min, bit 1: tied max */
    double *mk = (double *)malloc((size_t)(2 * nlab) * sizeof(double));
    sel_item *s = NULL;
    if (!lo || !hi || !plo || !phi || !tie || !mk) goto done;
    for (int64_t l = 0; l < nlab; ++l) { lo[l] = INFINITY; hi[l] = -INFINITY; }
    int bad = 0;
    if (minpos || maxpos) {
        for (int64_t l = 0; l < nlab; ++l) plo[l] = phi[l] = -1;
        for (int64_t k = 0; k < n; ++k) {
            double x = v[k];
            int32_t l = labels[k];
            bad |= (x != x) | (x == 0.0 && signbit(x));
            if (x < lo[l] || plo[l] < 0) { lo[l] = x; plo[l] = k; tie[l] &= 2; }
            else if (x == lo[l]) tie[l] |= 1;
            if (x > hi[l] || phi[l] < 0) { hi[l] = x; phi[l] = k; tie[l] &= 1; }
            else if (x == hi[l]) tie[l] |= 2;
        }
    } else {
        uint8_t *present = tie;
        for (int64_t k = 0; k < n; ++k) {
            double x = v[k];
            int32_t l = labels[k];
            bad |= (x != x) | (x == 0.0 && signbit(x));
            lo[l] = (x < lo[l]) ? x : lo[l];
            hi[l] = (x > hi[l]) ? x : hi[l];
            present[l] = 1;
        }
        if (bad) goto done;
        for (int64_t l = 0; l < nlab; ++l) {
            if (!present[l]) continue;
            if (mins) mins[l] = lo[l];
            if (maxs) maxs[l] = hi[l];
        }
        rc = 0;
        goto done;
    }
    if (bad) goto done;
    int64_t n_mk = 0;
    for (int64_t l = 0; l < nlab; ++l) {
        if (phi[l] < 0) { tie[l] = 0; continue; }
        if (mins) mins[l] = lo[l];
        if (maxs) maxs[l] = hi[l];
        if (minpos) minpos[l] = plo[l];
        if (maxpos) maxpos[l] = phi[l];
        if (!need[l]) { tie[l] = 0; continue; }
        if (!minpos) tie[l] &= 2;
        if (!maxpos) tie[l] &= 1;
        if (tie[l] & 1) mk[n_mk++] = lo[l];
        if (tie[l] & 2) mk[n_mk++] = hi[l];
    }
    if (n_mk > 0) {
        qsort(mk, (size_t)n_mk, sizeof(double), cmp_f64_asc);
        s = (sel_item *)malloc((size_t)n * sizeof(sel_item));
        if (!s) goto done;
        for (int64_t k = 0; k < n; ++k) { s[k].v = v[k]; s[k].i = k; }
        if (sel_replay_quicksort(s, n, mk, n_mk) != 0) goto done;
        for (int64_t k = 0; k < n; ++k) {
            int32_t l = labels[s[k].i];
            if ((tie[l] & 2) && s[k].v == hi[l]) maxpos[l] = s[k].i; /* last one wins */
        }
        for (int64_t k = n - 1; minpos && k >= 0; --k) {
            int32_t l = labels[s[k].i];
            if ((tie[l] & 1) && s[k].v == lo[l]) minpos[l] = s[k].i; /* first one wins */
        }
    }
    rc = 0;
done:
    free(lo); free(hi); free(plo); free(phi); free(tie); free(mk); free(s);
    return rc;
}

/* --------------------------------------------------------------------------
 * 17. scipy.ndimage.correlate1d on 2-D float images with symmetric weights, replicated exactly: each output is
 *     x[0]*w[0] + (x[-r]+x[r])*w[-r] + ... + (x[-1]+x[1])*w[-1], added in that order in double precision.
 *     Several outputs are computed side by side; no output's own additions are reordered.
 * -------------------------------------------------------------------------- */
#define CORR_LANES 16

/* x points at the first of CORR_LANES centers; elements x[t + j*stride] hold offset j. fw[-j] = weight at offset -j */
static inline void corr_sym_block(const double *x, int64_t stride, const double *fw, int64_t r, double *out) {
#ifdef __AVX2__
    const __m256d w0 = _mm256_set1_pd(fw[0]);
    __m256d a0 = _mm256_mul_pd(_mm256_loadu_pd(x), w0), a1 = _mm256_mul_pd(_mm256_loadu_pd(x + 4), w0);
    __m256d a2 = _mm256_mul_pd(_mm256_loadu_pd(x + 8), w0), a3 = _mm256_mul_pd(_mm256_loadu_pd(x + 12), w0);
    for (int64_t j = r; j >= 1; --j) {
        const double *m = x - j * stride, *p = x + j * stride;
        const __m256d w = _mm256_set1_pd(fw[-j]);
        a0 = _mm256_add_pd(a0, _mm256_mul_pd(_mm256_add_pd(_mm256_loadu_pd(m), _mm256_loadu_pd(p)), w));
        a1 = _mm256_add_pd(a1, _mm256_mul_pd(_mm256_add_pd(_mm256_loadu_pd(m + 4), _mm256_loadu_pd(p + 4)), w));
        a2 = _mm256_add_pd(a2, _mm256_mul_pd(_mm256_add_pd(_mm256_loadu_pd(m + 8), _mm256_loadu_pd(p + 8)), w));
        a3 = _mm256_add_pd(a3, _mm256_mul_pd(_mm256_add_pd(_mm256_loadu_pd(m + 12), _mm256_loadu_pd(p + 12)), w));
    }
    _mm256_storeu_pd(out, a0); _mm256_storeu_pd(out + 4, a1);
    _mm256_storeu_pd(out + 8, a2); _mm256_storeu_pd(out + 12, a3);
#else
    for (int t = 0; t < CORR_LANES; ++t) {
        double a = x[t] * fw[0];
        for (int64_t j = r; j >= 1; --j) a += (x[t - j * stride] + x[t + j * stride]) * fw[-j];
        out[t] = a;
    }
#endif
}

/* source index for position i outside 0..n-1, or -1 for the constant value. SciPy codes: 0 nearest, 2 reflect, 4 constant */
static inline int64_t corr_ext_index(int64_t i, int64_t n, int mode) {
    if (i >= 0 && i < n) return i;
    if (mode == 4) return -1;
    if (mode == 0) return i < 0 ? 0 : n - 1;
    int64_t p = 2 * n;
    i %= p;
    if (i < 0) i += p;
    return i < n ? i : p - 1 - i;
}

/* in/out: is_f32 flags select float32 or float64 storage. `in` and `out` may be the same array. */
int correlate1d_sym_2d(const void *in, int in_f32, int64_t H, int64_t W, int axis, const double *weights, int64_t nw,
                       int mode, double cval, void *out, int out_f32) {
    if (H <= 0 || W <= 0 || nw < 1 || !(nw & 1) || (mode != 0 && mode != 2 && mode != 4)) return -1;
    const int64_t r = nw / 2;
    const double *fw = weights + r;
    for (int64_t j = 1; j <= r; ++j)
        if (!(fabs(fw[j] - fw[-j]) <= 2.220446049250313e-16)) return -1;
#define CORR_GET(idx) (in_f32 ? (double)((const float *)in)[idx] : ((const double *)in)[idx])
#define CORR_PUT(idx, val) do { if (out_f32) ((float *)out)[idx] = (float)(val); else ((double *)out)[idx] = (val); } while (0)
    double res[CORR_LANES];
    if (axis == 1) {
        double *line = (double *)malloc((size_t)(W + 2 * r + CORR_LANES) * sizeof(double));
        if (!line) return -1;
        for (int64_t k = W + 2 * r; k < W + 2 * r + CORR_LANES; ++k) line[k] = 0.0;
        for (int64_t y = 0; y < H; ++y) {
            const int64_t base = y * W;
            for (int64_t x = 0; x < W; ++x) line[r + x] = CORR_GET(base + x);
            for (int64_t k = 1; k <= r; ++k) {
                int64_t a = corr_ext_index(-k, W, mode), b = corr_ext_index(W - 1 + k, W, mode);
                line[r - k] = a < 0 ? cval : line[r + a];
                line[r + W - 1 + k] = b < 0 ? cval : line[r + b];
            }
            for (int64_t x = 0; x < W; x += CORR_LANES) {
                corr_sym_block(line + r + x, 1, fw, r, res);
                int64_t m = (W - x < CORR_LANES) ? W - x : CORR_LANES;
                for (int64_t t = 0; t < m; ++t) CORR_PUT(base + x + t, res[t]);
            }
        }
        free(line);
    } else {
        double *cols = (double *)malloc((size_t)(H + 2 * r) * CORR_LANES * sizeof(double));
        if (!cols) return -1;
        for (int64_t x = 0; x < W; x += CORR_LANES) {
            int64_t m = (W - x < CORR_LANES) ? W - x : CORR_LANES;
            for (int64_t y = 0; y < H; ++y) {
                double *c = cols + (r + y) * CORR_LANES;
                for (int64_t t = 0; t < m; ++t) c[t] = CORR_GET(y * W + x + t);
                for (int64_t t = m; t < CORR_LANES; ++t) c[t] = 0.0;
            }
            for (int64_t k = 1; k <= r; ++k) {
                for (int side = 0; side < 2; ++side) {
                    int64_t at = side ? H - 1 + k : -k, a = corr_ext_index(at, H, mode);
                    double *c = cols + (r + at) * CORR_LANES;
                    if (a < 0) for (int64_t t = 0; t < CORR_LANES; ++t) c[t] = cval;
                    else memcpy(c, cols + (r + a) * CORR_LANES, CORR_LANES * sizeof(double));
                }
            }
            for (int64_t y = 0; y < H; ++y) {
                corr_sym_block(cols + (r + y) * CORR_LANES, CORR_LANES, fw, r, res);
                for (int64_t t = 0; t < m; ++t) CORR_PUT(y * W + x + t, res[t]);
            }
        }
        free(cols);
    }
#undef CORR_GET
#undef CORR_PUT
    return 0;
}

/* --------------------------------------------------------------------------
 * 18. MeasureImageQuality whole-image statistics on float32 pixels, replicating NumPy 1.24:
 *     np.sum uses pairwise summation (8 accumulators per block of at most 128 values, halves rounded down to a
 *     multiple of 8) within 8192-element chunks; medians are order statistics. Terms are computed on the fly instead of through temporaries.
 * -------------------------------------------------------------------------- */
enum { TERM_X = 0, TERM_SQDEV = 1, TERM_QUOT = 2 };

static inline float stat_term(float x, int kind, float c) {
    if (kind == TERM_SQDEV) { float d = x - c; return d * d; }
    if (kind == TERM_QUOT) return x / c;
    return x;
}

static inline __attribute__((always_inline)) float pairwise_term_f32(const float *a, int64_t n, int kind, float c) {
    /* iterative form of NumPy's recursion: an explicit stack of (offset, length) with partial sums */
    struct { int64_t off, n; int state; float left; } st[64];
    int sp = 0;
    st[0].off = 0; st[0].n = n; st[0].state = 0; st[0].left = 0.0f;
    float ret = 0.0f;
    for (;;) {
        if (st[sp].state == 0) {
            const int64_t m = st[sp].n;
            const float *p = a + st[sp].off;
            if (m > 128) {
                int64_t h = m / 2;
                h -= h % 8;
                st[sp].state = 1;
                st[sp + 1].off = st[sp].off; st[sp + 1].n = h; st[sp + 1].state = 0;
                ++sp;
                continue;
            }
            if (m < 8) {
                ret = 0.0f;
                for (int64_t i = 0; i < m; ++i) ret += stat_term(p[i], kind, c);
            } else {
                float r[8];
                int64_t i = 8;
#ifdef __AVX2__
                const __m256 vc = _mm256_set1_ps(c);
#define VTERM(v) (kind == TERM_SQDEV ? _mm256_mul_ps(_mm256_sub_ps(v, vc), _mm256_sub_ps(v, vc)) \
                  : kind == TERM_QUOT ? _mm256_div_ps(v, vc) : (v))
                __m256 v0 = _mm256_loadu_ps(p), acc = VTERM(v0);
                for (; i < m - (m % 8); i += 8) {
                    __m256 v = _mm256_loadu_ps(p + i);
                    acc = _mm256_add_ps(acc, VTERM(v));
                }
#undef VTERM
                _mm256_storeu_ps(r, acc);
#else
                for (int k = 0; k < 8; ++k) r[k] = stat_term(p[k], kind, c);
                for (; i < m - (m % 8); i += 8)
                    for (int k = 0; k < 8; ++k) r[k] += stat_term(p[i + k], kind, c);
#endif
                ret = ((r[0] + r[1]) + (r[2] + r[3])) + ((r[4] + r[5]) + (r[6] + r[7]));
                for (; i < m; ++i) ret += stat_term(p[i], kind, c);
            }
        } else if (st[sp].state == 1) {
            int64_t h = st[sp].n / 2;
            h -= h % 8;
            st[sp].left = ret;
            st[sp].state = 2;
            st[sp + 1].off = st[sp].off + h; st[sp + 1].n = st[sp].n - h; st[sp + 1].state = 0;
            ++sp;
            continue;
        } else {
            ret = st[sp].left + ret;
        }
        if (sp == 0) return ret;
        --sp;
    }
}

/* np.sum of x (kind 0), (x - c) * (x - c) (kind 1) or x / c (kind 2), all in float32. NumPy's reduction feeds the
 * pairwise loop one 8192-element iterator buffer at a time and adds the chunk sums in sequence. */
float pairwise_sum_f32(const float *x, int64_t n, int kind, float c) {
    float acc = 0.0f;
    for (int64_t s = 0; s < n; s += 8192) {
        int64_t m = (n - s < 8192) ? n - s : 8192;
        if (kind == TERM_SQDEV) acc += pairwise_term_f32(x + s, m, TERM_SQDEV, c);
        else if (kind == TERM_QUOT) acc += pairwise_term_f32(x + s, m, TERM_QUOT, c);
        else acc += pairwise_term_f32(x + s, m, TERM_X, c);
    }
    return acc;
}

/* out[0], out[1] = min, max. Returns 1 if x holds NaN, Inf or -0.0 (order statistics are then left to NumPy). */
int minmax_f32(const float *x, int64_t n, float *out) {
    if (n <= 0) return 1;
    float lo = x[0], hi = x[0];
    int bad = 0;
    int64_t i = 0;
#ifdef __AVX2__
    if (n >= 8) {
        __m256 l = _mm256_loadu_ps(x), h = l;
        const __m256 amask = _mm256_castsi256_ps(_mm256_set1_epi32(0x7fffffff)), fmax = _mm256_set1_ps(3.4028234663852886e38f);
        const __m256i nz = _mm256_set1_epi32((int)0x80000000u);
        __m256i b = _mm256_setzero_si256();
        for (; i + 8 <= n; i += 8) {
            __m256 v = _mm256_loadu_ps(x + i);
            l = _mm256_min_ps(l, v);
            h = _mm256_max_ps(h, v);
            b = _mm256_or_si256(b, _mm256_castps_si256(_mm256_cmp_ps(_mm256_and_ps(v, amask), fmax, _CMP_NLE_UQ)));
            b = _mm256_or_si256(b, _mm256_cmpeq_epi32(_mm256_castps_si256(v), nz));
        }
        bad = !_mm256_testz_si256(b, b);
        float t[8];
        _mm256_storeu_ps(t, l);
        for (int k = 0; k < 8; ++k) lo = t[k] < lo ? t[k] : lo;
        _mm256_storeu_ps(t, h);
        for (int k = 0; k < 8; ++k) hi = t[k] > hi ? t[k] : hi;
    }
#endif
    for (; i < n; ++i) {
        float v = x[i];
        bad |= !isfinite(v) || (v == 0.0f && signbit(v));
        lo = v < lo ? v : lo;
        hi = v > hi ? v : hi;
    }
    out[0] = lo;
    out[1] = hi;
    return bad;
}

void count_equal2_f32(const float *x, int64_t n, float a, float b, int64_t *out) {
    int64_t ca = 0, cb = 0;
    for (int64_t s = 0; s < n; s += 1 << 20) {
        int64_t e = (n - s > (1 << 20)) ? s + (1 << 20) : n;
        int32_t u = 0, v = 0;
        for (int64_t i = s; i < e; ++i) { u += (x[i] == a); v += (x[i] == b); }
        ca += u;
        cb += v;
    }
    out[0] = ca;
    out[1] = cb;
}

/* out = x / q - m in float32 */
void quot_minus_f32(const float *restrict x, int64_t n, float q, float m, float *restrict out) {
    for (int64_t i = 0; i < n; ++i) { float t = x[i] / q; out[i] = t - m; }
}

static void sort_f32_small(float *v, int32_t n) { /* finite, no -0.0; n <= 8192 */
    uint32_t a[8192], b[8192];
    uint32_t h[3][2048];
    memset(h, 0, sizeof(h));
    for (int32_t i = 0; i < n; ++i) {
        uint32_t k = f32_to_sortable_u32(v[i]);
        a[i] = k;
        h[0][k & 2047u]++; h[1][(k >> 11) & 2047u]++; h[2][k >> 22]++;
    }
    uint32_t *s = a, *d = b;
    for (int q = 0; q < 3; ++q) {
        uint32_t acc = 0;
        for (int k = 0; k < 2048; ++k) { uint32_t c = h[q][k]; h[q][k] = acc; acc += c; }
        for (int32_t i = 0; i < n; ++i) d[h[q][(s[i] >> (11 * q)) & 2047u]++] = s[i];
        uint32_t *t = s; s = d; d = t;
    }
    for (int32_t i = 0; i < n; ++i) {
        uint32_t u = (s[i] & 0x80000000u) ? (s[i] ^ 0x80000000u) : ~s[i];
        memcpy(&v[i], &u, sizeof(float));
    }
}

/* Values y = x (absdev 0) or |x - c| (absdev 1). Writes those in [lo, hi] to out and returns their number;
 * *n_less = count of y < lo. out needs n + 8 elements and may equal x. */
static int64_t bracket_f32(const float *x, int64_t n, int absdev, float c, float lo, float hi, float *out, int64_t *n_less) {
    int64_t m = 0, less = 0, i = 0;
#ifdef __AVX2__
    int32_t lut[256][8];
    for (int q = 0; q < 256; ++q) {
        int w = 0;
        for (int k = 0; k < 8; ++k) if ((q >> k) & 1) lut[q][w++] = k;
        while (w < 8) lut[q][w++] = 0;
    }
    const __m256 vl = _mm256_set1_ps(lo), vh = _mm256_set1_ps(hi), vc = _mm256_set1_ps(c);
    const __m256 amask = _mm256_castsi256_ps(_mm256_set1_epi32(0x7fffffff));
    for (; i + 8 <= n; i += 8) {
        __m256 v = _mm256_loadu_ps(x + i);
        if (absdev) v = _mm256_and_ps(_mm256_sub_ps(v, vc), amask);
        int lt = _mm256_movemask_ps(_mm256_cmp_ps(v, vl, _CMP_LT_OQ));
        int in = _mm256_movemask_ps(_mm256_cmp_ps(v, vh, _CMP_LE_OQ)) & ~lt;
        less += __builtin_popcount((unsigned)lt);
        _mm256_storeu_ps(out + m, _mm256_permutevar8x32_ps(v, _mm256_loadu_si256((const __m256i *)lut[in])));
        m += __builtin_popcount((unsigned)in);
    }
#endif
    for (; i < n; ++i) {
        float v = absdev ? fabsf(x[i] - c) : x[i];
        int lt = v < lo;
        less += lt;
        out[m] = v;
        m += (!lt && v <= hi);
    }
    *n_less = less;
    return m;
}

/* np.median of y = x (absdev 0) or |x - c| (absdev 1) for finite float32 x without -0.0.
 * A sorted sample brackets the middle ranks; one pass keeps the values inside the bracket and counts those below,
 * which proves whether the wanted ranks are inside. Returns 0, or -1 to let NumPy do it. */
int median_term_f32(const float *x, int64_t n, int absdev, float c, float *result) {
    if (n <= 0) return -1;
    float *buf = (float *)malloc(((size_t)n + 8) * sizeof(float));
    if (!buf) return -1;
    int64_t k0 = (n % 2) ? n / 2 : n / 2 - 1, k1 = n / 2; /* wanted ranks among the current values */
    const float *cur = x;
    int64_t m = n;
    int rc = -1;
    float samp[4096];
    while (m > 8192) {
        const int64_t S = 4096;
        for (int64_t i = 0; i < S; ++i) {
            float v = cur[(int64_t)(((double)i + 0.5) * (double)m / (double)S)];
            samp[i] = absdev ? fabsf(v - c) : v;
        }
        sort_f32_small(samp, (int32_t)S);
        double pos = (double)k0 / (double)m * (double)S;
        int64_t a = (int64_t)pos - 130, b = (int64_t)pos + 132; /* about 4 standard deviations of the sample rank */
        float lo = a < 0 ? -INFINITY : samp[a], hi = b >= S ? INFINITY : samp[b];
        int64_t less, kept = bracket_f32(cur, m, absdev, c, lo, hi, buf, &less);
        if (k0 < less || k1 >= less + kept) goto done; /* sample was misleading */
        k0 -= less;
        k1 -= less;
        if (lo == hi) { buf[0] = lo; m = 1; k0 = k1 = 0; absdev = 0; cur = buf; break; }
        if (kept > m - m / 4) goto done; /* dominated by a few repeated values */
        cur = buf;
        m = kept;
        absdev = 0;
    }
    if (cur == x) {
        for (int64_t i = 0; i < m; ++i) buf[i] = absdev ? fabsf(x[i] - c) : x[i];
    }
    if (m > 1) sort_f32_small(buf, (int32_t)m);
    if (n % 2) {
        *result = buf[k1];
    } else {
        volatile float s = buf[k0] + buf[k1];
        volatile float h = s / 2.0f;
        *result = h;
    }
    rc = 0;
done:
    free(buf);
    return rc;
}
