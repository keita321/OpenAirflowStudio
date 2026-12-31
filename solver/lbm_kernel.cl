// Ultra-fast Zero-Sync GPU Thermal-Fluid LBM Solver v2.1 (OpenCL C)
// D3Q19 Regularized-TRT (Lambda=3/16) LBM + Vreman (2004) SGS LES [default; Smag+3D-EDT / WALE selectable]
// + Actuator-Disk Fans (9-knot P-Q + Rankine-Core Swirl) + Anisotropic Porous Media + Boussinesq Buoyancy
// + Mass-Consistent 3rd-Order Koren TVD Energy + Exact Backward-Euler Calorimetric HX & Wall Loss
// + Optional Shifted-FP16 (df = f - wt) population storage (-DOAF_FP16) for ~2x bandwidth & 50% VRAM

#define Q 19
#define W0 (1.0f / 3.0f)
#define W1 (1.0f / 18.0f)
#define W2 (1.0f / 36.0f)

#ifndef OAF_SGS_MODE
#define OAF_SGS_MODE 1   // 0 = Smagorinsky + 3D-EDT Van Driest, 1 = Vreman (2004) [default], 2 = WALE (1999)
#endif
#ifndef OAF_TRT_MODE
#define OAF_TRT_MODE 0   // 0 = Hybrid Reg-TRT (dtau blend), 1 = Always-on TRT (clamped), 2 = Wall-adjacent TRT
#endif
#ifndef OAF_GRAD_MODE
#define OAF_GRAD_MODE 0  // 0 = central w/ 0 in solid, 1 = 2nd-order half-way bounce-back one-sided
#endif
#ifndef OAF_FAN_CORE_MODE
#define OAF_FAN_CORE_MODE 0 // 0 = 1.5*dx cell floor (r2>=2.25), 1 = physical hub/core radius
#endif
#ifndef OAF_FAN_LOAD
#define OAF_FAN_LOAD 0   // 0 = uniform axial thrust, 1 = radial blade loading (mean-preserving)
#endif
#ifndef OAF_HX_MODEL
#define OAF_HX_MODEL 0   // 0 = lumped isothermal node, 1 = Kays-London eps-NTU effectiveness ceiling
#endif
#ifndef OAF_FP16_NATIVE
#define OAF_FP16_NATIVE 0 // 0 = vload_half/vstore_half, 1 = cl_khr_fp16 native half load/store
#endif
#ifndef OAF_SGS_EVERY
#define OAF_SGS_EVERY 1   // 1 = every step, 2/4 = recompute eddy viscosity only when compute_sgs==1
#endif
#ifndef OAF_OPT_KERNEL
#define OAF_OPT_KERNEL 1  // 1 = skip dead qq sqrt & redundant interior fl[] loads (exact), 0 = legacy
#endif
#ifndef OAF_AA_PATTERN
#define OAF_AA_PATTERN 1  // 1 = single-grid AA-pattern (default, 50% pop VRAM, +50-65% MLUPS), 0 = two-grid ping-pong
#endif
#ifndef OAF_PACK_META
#define OAF_PACK_META 0   // 1 = pack solid/zn/qs/interior2/hx metadata into lm[c] bits 19..30
#endif
#define LM_SOLID     (1u << 19)
#define LM_HAS_QS    (1u << 28)
#define LM_INTERIOR2 (1u << 29)
#define LM_HAS_HX    (1u << 30)
#ifndef OAF_DIAG_NOATOMIC
#define OAF_DIAG_NOATOMIC 1 // 1 = lock-free deterministic per-workgroup diag accumulation (default)
#endif

#ifdef OAF_FP16
#if OAF_FP16_NATIVE
#pragma OPENCL EXTENSION cl_khr_fp16 : enable
typedef half pop_t;
#define LD_F(buf, idx, w) ((float)((buf)[(idx)]) + (w))
#define ST_F(buf, idx, val, w) ((buf)[(idx)] = (half)((val) - (w)))
#else
typedef half pop_t;
#define LD_F(buf, idx, w) (vload_half((size_t)(idx), (buf)) + (w))
#define ST_F(buf, idx, val, w) vstore_half((val) - (w), (size_t)(idx), (buf))
#endif
#else
typedef float pop_t;
#define LD_F(buf, idx, w) ((buf)[(idx)])
#define ST_F(buf, idx, val, w) ((buf)[(idx)] = (val))
#endif

__constant int cx[Q] = {0, 1,-1, 0, 0, 0, 0, 1,-1, 1,-1, 1,-1, 1,-1, 0, 0, 0, 0};
__constant int cy[Q] = {0, 0, 0, 1,-1, 0, 0, 1,-1,-1, 1, 0, 0, 0, 0, 1,-1, 1,-1};
__constant int cz[Q] = {0, 0, 0, 0, 0, 1,-1, 0, 0, 0, 0, 1,-1,-1, 1, 1,-1,-1, 1};
__constant int op[Q] = {0, 2, 1, 4, 3, 6, 5, 8, 7,10, 9,12,11,14,13,16,15,18,17};
__constant float wt[Q] = {
    1.0f/3.0f,
    1.0f/18.0f, 1.0f/18.0f, 1.0f/18.0f, 1.0f/18.0f, 1.0f/18.0f, 1.0f/18.0f,
    1.0f/36.0f, 1.0f/36.0f, 1.0f/36.0f, 1.0f/36.0f, 1.0f/36.0f, 1.0f/36.0f,
    1.0f/36.0f, 1.0f/36.0f, 1.0f/36.0f, 1.0f/36.0f, 1.0f/36.0f, 1.0f/36.0f
};

typedef struct {
    float C[3];
    float D[3];
    int fan;
    int pad;
} ZoneCL;

typedef struct {
    float Qmax, Pmax, a, kex;
    float A, L, om, eta;
    float c0, c1, c2, pad0;
    float n0, n1, n2, pad1;
    int sgn, fcnt, use_pq, pad3;
    float pq[12]; // 9 normalized P/Pmax knots at qv=0, 1/8, ..., 1 (padded to 12 for 16-byte alignment)
} FanSpecCL;

typedef struct {
    float c0, c1, c2, r_core2;
    float n0, n1, n2, r_outer;
    float zf, zs;
    int sgn, pad2;
} FanDynCL;

inline float grad1d_wall2(float uc, float um, float up, uchar sm, uchar sp) {
    if (sm && sp) return 0.0f;
    if (sm) return uc + (1.0f / 3.0f) * up;
    if (sp) return -uc - (1.0f / 3.0f) * um;
    return 0.5f * (up - um);
}

inline long id3(int x, int y, int z, int nx, int ny) {
    return (long)x + (long)nx * ((long)y + (long)ny * (long)z);
}

inline void atomic_add_f(__global float* addr, float val) {
    union { unsigned int u32; float f32; } next, expected, current;
    current.f32 = *addr;
    do {
        expected.f32 = current.f32;
        next.f32 = expected.f32 + val;
        current.u32 = atomic_cmpxchg((volatile __global unsigned int*)addr, expected.u32, next.u32);
    } while (current.u32 != expected.u32);
}

__kernel void init_fields(
    const int nx, const int ny, const int nz, const long P,
    __global const uchar* restrict fl,
    __global const uchar* restrict dw_in,
    __global uint* restrict lm,
    __global pop_t* restrict f0,
    __global pop_t* restrict f1,
    __global float* restrict ux,
    __global float* restrict uy,
    __global float* restrict uz,
    __global float* restrict rh,
    __global float* restrict nt,
    const int has_ini,
    const int heat_on,
    __global const uchar* restrict zn,
    __global const uchar* restrict hx,
    __global const float* restrict qs
) {
    int x = get_global_id(0);
    int y = get_global_id(1);
    int z = get_global_id(2);
    if (x >= nx || y >= ny || z >= nz) return;
    long c = id3(x, y, z, nx, ny);
    const long sy = (long)nx;
    const long sz = sy * (long)ny;

    uint mask = 0u;
    uchar is_sol = fl[c];
    if (is_sol) mask |= LM_SOLID;
    if (!is_sol && x > 0 && y > 0 && z > 0 && x < nx - 1 && y < ny - 1 && z < nz - 1) {
        for (int i = 0; i < Q; i++) {
            long nb = id3(x - cx[i], y - cy[i], z - cz[i], nx, ny);
            int blocked = (fl[nb] == 1);
            // A diagonal link that squeezes between two edge-touching solid cells would leak
            // through staircase walls (tilted baffles, curved corners): bounce it back too.
            if (!blocked) {
                int s = 0, nz_ = 0;
                if (cx[i]) { nz_++; s += (fl[id3(x - cx[i], y, z, nx, ny)] == 1); }
                if (cy[i]) { nz_++; s += (fl[id3(x, y - cy[i], z, nx, ny)] == 1); }
                if (cz[i]) { nz_++; s += (fl[id3(x, y, z - cz[i], nx, ny)] == 1); }
                blocked = (nz_ == 2 && s == 2);
            }
            if (blocked) mask |= (1u << i);
        }
#if OAF_SGS_MODE == 0
        uint meta8 = (uint)dw_in[c];
#else
        uint meta8 = (uint)zn[c];
#endif
        mask |= (meta8 << 20);
        if (heat_on) {
            if (qs[c] != 0.0f) mask |= LM_HAS_QS;
            if (hx[c] != 0) mask |= LM_HAS_HX;
        }
        if (x >= 2 && x <= nx - 3 && y >= 2 && y <= ny - 3 && z >= 2 && z <= nz - 3) {
            if (!fl[c + 1L] && !fl[c - 1L] && !fl[c + sy] && !fl[c - sy] && !fl[c + sz] && !fl[c - sz] &&
                !fl[c + 2L] && !fl[c - 2L] && !fl[c + 2L * sy] && !fl[c - 2L * sy] && !fl[c + 2L * sz] && !fl[c - 2L * sz]) {
                mask |= LM_INTERIOR2;
            }
        }
    }
    lm[c] = mask;
    nt[c] = 0.0f;

    float a = 0.0f, b = 0.0f, d = 0.0f;
    if (has_ini && !fl[c]) {
        a = ux[c]; b = uy[c]; d = uz[c];
    } else {
        ux[c] = 0.0f; uy[c] = 0.0f; uz[c] = 0.0f;
    }
    rh[c] = 1.0f;
    float s = 1.5f * (a * a + b * b + d * d);
    for (int i = 0; i < Q; i++) {
        float e = 3.0f * (cx[i] * a + cy[i] * b + cz[i] * d);
        float feq = wt[i] * (1.0f + e + 0.5f * e * e - s);
        ST_F(f0, (long)i * P + c, feq, wt[i]);
#if !OAF_AA_PATTERN
        ST_F(f1, (long)i * P + c, feq, wt[i]);
#endif
    }
}

// Shared collision + streaming core (aa_mode is compile-time constant: 0=two-grid, 1=AA-even, 2=AA-odd)
inline void lbm_step_impl(
    const int aa_mode,
    const int nx, const int ny, const int nz, const long P,
    const float t0f, const float cs18, const float gbl,
    const int sponge,
    const int bc0, const int bc1, const int bc2, const int bc3, const int bc4, const int bc5,
    const int mac, const int do_avg,
    __global const pop_t* src,
    __global pop_t* dst,
    __global const uchar* restrict fl,
    __global const uchar* restrict zn,
    __global const uint* restrict lm,
    __global const float* restrict T,
    __constant const ZoneCL* restrict Z,
    __global const FanDynCL* restrict FD,
    __global float* restrict ux,
    __global float* restrict uy,
    __global float* restrict uz,
    __global float* restrict rh,
    __global float* restrict nt,
    __global float* restrict A0,
    __global float* restrict A1,
    __global float* restrict A2,
    __global float* restrict A3
) {
    int x = get_global_id(0) + 1;
    int y = get_global_id(1) + 1;
    int z = get_global_id(2) + 1;
    if (x >= nx - 1 || y >= ny - 1 || z >= nz - 1) return;

    long c = id3(x, y, z, nx, ny);
#if OAF_PACK_META
    const uint m = lm[c];
    if (m & LM_SOLID) return;
#else
    if (fl[c]) return;
    const uint m = lm[c];
#endif
    const long sy = (long)nx;
    const long sz = sy * (long)ny;

    float g0, g1, g2, g3, g4, g5, g6, g7, g8, g9, g10, g11, g12, g13, g14, g15, g16, g17, g18;
    if (aa_mode == 1) {
        // AA-even: 100% local coalesced reads at cell c (zero neighbor indexing, zero bounce-back branches)
        g0  = LD_F(dst,  0L * P + c, W0);
        g1  = LD_F(dst,  1L * P + c, W1); g2  = LD_F(dst,  2L * P + c, W1);
        g3  = LD_F(dst,  3L * P + c, W1); g4  = LD_F(dst,  4L * P + c, W1);
        g5  = LD_F(dst,  5L * P + c, W1); g6  = LD_F(dst,  6L * P + c, W1);
        g7  = LD_F(dst,  7L * P + c, W2); g8  = LD_F(dst,  8L * P + c, W2);
        g9  = LD_F(dst,  9L * P + c, W2); g10 = LD_F(dst, 10L * P + c, W2);
        g11 = LD_F(dst, 11L * P + c, W2); g12 = LD_F(dst, 12L * P + c, W2);
        g13 = LD_F(dst, 13L * P + c, W2); g14 = LD_F(dst, 14L * P + c, W2);
        g15 = LD_F(dst, 15L * P + c, W2); g16 = LD_F(dst, 16L * P + c, W2);
        g17 = LD_F(dst, 17L * P + c, W2); g18 = LD_F(dst, 18L * P + c, W2);
    } else if (aa_mode == 2) {
        // AA-odd: pull from neighbor's swapped slot op[i] (or local slot i if blocked by bounce-back)
        if ((m & 0x7FFFFu) == 0u) {
            g0  = LD_F(dst,  0L * P + c, W0);
            g1  = LD_F(dst,  2L * P + c - 1L, W1);      g2  = LD_F(dst,  1L * P + c + 1L, W1);
            g3  = LD_F(dst,  4L * P + c - sy, W1);      g4  = LD_F(dst,  3L * P + c + sy, W1);
            g5  = LD_F(dst,  6L * P + c - sz, W1);      g6  = LD_F(dst,  5L * P + c + sz, W1);
            g7  = LD_F(dst,  8L * P + c - 1L - sy, W2); g8  = LD_F(dst,  7L * P + c + 1L + sy, W2);
            g9  = LD_F(dst, 10L * P + c - 1L + sy, W2); g10 = LD_F(dst,  9L * P + c + 1L - sy, W2);
            g11 = LD_F(dst, 12L * P + c - 1L - sz, W2); g12 = LD_F(dst, 11L * P + c + 1L + sz, W2);
            g13 = LD_F(dst, 14L * P + c - 1L + sz, W2); g14 = LD_F(dst, 13L * P + c + 1L - sz, W2);
            g15 = LD_F(dst, 16L * P + c - sy - sz, W2); g16 = LD_F(dst, 15L * P + c + sy + sz, W2);
            g17 = LD_F(dst, 18L * P + c - sy + sz, W2); g18 = LD_F(dst, 17L * P + c + sy - sz, W2);
        } else {
            #define LD_AA(i, j, off, w) ((m & (1u << (i))) ? LD_F(dst, (long)(i) * P + c, (w)) : LD_F(dst, (long)(j) * P + c - (off), (w)))
            g0  = LD_F(dst, 0L * P + c, W0);
            g1  = LD_AA( 1,  2,  1L,       W1); g2  = LD_AA( 2,  1, -1L,       W1);
            g3  = LD_AA( 3,  4,  sy,       W1); g4  = LD_AA( 4,  3, -sy,       W1);
            g5  = LD_AA( 5,  6,  sz,       W1); g6  = LD_AA( 6,  5, -sz,       W1);
            g7  = LD_AA( 7,  8,  1L + sy,  W2); g8  = LD_AA( 8,  7, -1L - sy,  W2);
            g9  = LD_AA( 9, 10,  1L - sy,  W2); g10 = LD_AA(10,  9, -1L + sy,  W2);
            g11 = LD_AA(11, 12,  1L + sz,  W2); g12 = LD_AA(12, 11, -1L - sz,  W2);
            g13 = LD_AA(13, 14,  1L - sz,  W2); g14 = LD_AA(14, 13, -1L + sz,  W2);
            g15 = LD_AA(15, 16,  sy + sz,  W2); g16 = LD_AA(16, 15, -sy - sz,  W2);
            g17 = LD_AA(17, 18,  sy - sz,  W2); g18 = LD_AA(18, 17, -sy + sz,  W2);
            #undef LD_AA
        }
    } else if ((m & 0x7FFFFu) == 0u) {
        // Fast interior path (90%+ of fluid cells): zero per-link branching, pure constant-stride coalesced loads
        g0  = LD_F(src,  0L * P + c, W0);
        g1  = LD_F(src,  1L * P + c - 1L, W1);
        g2  = LD_F(src,  2L * P + c + 1L, W1);
        g3  = LD_F(src,  3L * P + c - sy, W1);
        g4  = LD_F(src,  4L * P + c + sy, W1);
        g5  = LD_F(src,  5L * P + c - sz, W1);
        g6  = LD_F(src,  6L * P + c + sz, W1);
        g7  = LD_F(src,  7L * P + c - 1L - sy, W2);
        g8  = LD_F(src,  8L * P + c + 1L + sy, W2);
        g9  = LD_F(src,  9L * P + c - 1L + sy, W2);
        g10 = LD_F(src, 10L * P + c + 1L - sy, W2);
        g11 = LD_F(src, 11L * P + c - 1L - sz, W2);
        g12 = LD_F(src, 12L * P + c + 1L + sz, W2);
        g13 = LD_F(src, 13L * P + c - 1L + sz, W2);
        g14 = LD_F(src, 14L * P + c + 1L - sz, W2);
        g15 = LD_F(src, 15L * P + c - sy - sz, W2);
        g16 = LD_F(src, 16L * P + c + sy + sz, W2);
        g17 = LD_F(src, 17L * P + c - sy + sz, W2);
        g18 = LD_F(src, 18L * P + c + sy - sz, W2);
    } else {
        #define LD_LNK(i, j, off, w) ((m & (1u << (i))) ? LD_F(src, (long)(j) * P + c, (w)) : LD_F(src, (long)(i) * P + c - (off), (w)))
        g0  = LD_F(src, 0L * P + c, W0);
        g1  = LD_LNK( 1,  2,  1L,       W1);
        g2  = LD_LNK( 2,  1, -1L,       W1);
        g3  = LD_LNK( 3,  4,  sy,       W1);
        g4  = LD_LNK( 4,  3, -sy,       W1);
        g5  = LD_LNK( 5,  6,  sz,       W1);
        g6  = LD_LNK( 6,  5, -sz,       W1);
        g7  = LD_LNK( 7,  8,  1L + sy,  W2);
        g8  = LD_LNK( 8,  7, -1L - sy,  W2);
        g9  = LD_LNK( 9, 10,  1L - sy,  W2);
        g10 = LD_LNK(10,  9, -1L + sy,  W2);
        g11 = LD_LNK(11, 12,  1L + sz,  W2);
        g12 = LD_LNK(12, 11, -1L - sz,  W2);
        g13 = LD_LNK(13, 14,  1L - sz,  W2);
        g14 = LD_LNK(14, 13, -1L + sz,  W2);
        g15 = LD_LNK(15, 16,  sy + sz,  W2);
        g16 = LD_LNK(16, 15, -sy - sz,  W2);
        g17 = LD_LNK(17, 18,  sy - sz,  W2);
        g18 = LD_LNK(18, 17, -sy + sz,  W2);
        #undef LD_LNK
    }

    // Immediate even/odd pair reduction: cuts 10 live registers (only 9 d_ij survive to writeback)
    // and avoids re-summing all 19 populations across moments and stress tensor.
    float s12 = g1 + g2, d12 = g1 - g2;
    float s34 = g3 + g4, d34 = g3 - g4;
    float s56 = g5 + g6, d56 = g5 - g6;
    float s78 = g7 + g8, d78 = g7 - g8;
    float s910 = g9 + g10, d910 = g9 - g10;
    float s1112 = g11 + g12, d1112 = g11 - g12;
    float s1314 = g13 + g14, d1314 = g13 - g14;
    float s1516 = g15 + g16, d1516 = g15 - g16;
    float s1718 = g17 + g18, d1718 = g17 - g18;

    float r = g0 + s12 + s34 + s56 + s78 + s910 + s1112 + s1314 + s1516 + s1718;
    float ax_m = d12 + d78 + d910 + d1112 + d1314;
    float ay_m = d34 + d78 - d910 + d1516 + d1718;
    float az_m = d56 + d1112 - d1314 + d1516 - d1718;

    float pxx = s12 + s78 + s910 + s1112 + s1314;
    float pyy = s34 + s78 + s910 + s1516 + s1718;
    float pzz = s56 + s1112 + s1314 + s1516 + s1718;
    float pxy = s78 - s910;
    float pxz = s1112 - s1314;
    float pyz = s1516 - s1718;

    float ir = 1.0f / fmax(r, 1e-6f);
    float fx_l = 0.0f, fy_l = 0.0f, fz_l = (gbl != 0.0f) ? (gbl * T[c]) : 0.0f;
    float vx = ax_m * ir;
    float vy = ay_m * ir;
    float vz = az_m * ir + 0.5f * fz_l;

#if OAF_PACK_META && (OAF_SGS_MODE != 0)
    int zi = (int)((m >> 20) & 0xFFu);
#else
    int zi = (int)zn[c];
#endif
    if (zi != 0) {
        ZoneCL zz = Z[zi];
        if (zz.fan >= 0) {
            FanDynCL fa = FD[zz.fan];
            float px = (float)x - fa.c0;
            float py = (float)y - fa.c1;
            float pz = (float)z - fa.c2;
            float pn = px * fa.n0 + py * fa.n1 + pz * fa.n2;
            px -= pn * fa.n0; py -= pn * fa.n1; pz -= pn * fa.n2;
            float r2 = px * px + py * py + pz * pz;
#if OAF_FAN_CORE_MODE == 1
            float rc2 = fmax(fa.r_core2, 0.5625f);
#else
            float rc2 = 2.25f;
#endif
            float tg = (float)fa.sgn * fa.zs / fmax(r2, rc2);
#if OAF_FAN_LOAD == 1
            float r_norm = (fa.r_outer > 0.5f) ? (sqrt(r2) / fa.r_outer) : 0.7f;
            float zf_eff = fa.zf * clamp(0.42f + 0.80f * r_norm, 0.35f, 1.25f);
#else
            float zf_eff = fa.zf;
#endif
            float ex = zf_eff * fa.n0 + tg * (fa.n1 * pz - fa.n2 * py);
            float ey = zf_eff * fa.n1 + tg * (fa.n2 * px - fa.n0 * pz);
            float ez = zf_eff * fa.n2 + tg * (fa.n0 * py - fa.n1 * px);
            fx_l += ex; fy_l += ey; fz_l += ez;
            vx += 0.5f * ex; vy += 0.5f * ey; vz += 0.5f * ez;
        }
        if (zz.C[0] + zz.C[1] + zz.C[2] + zz.D[0] + zz.D[1] + zz.D[2] > 0.0f) {
            float C0 = 0.5f * zz.C[0], D0 = 1.0f + 0.5f * zz.D[0];
            float C1 = 0.5f * zz.C[1], D1 = 1.0f + 0.5f * zz.D[1];
            float C2 = 0.5f * zz.C[2], D2 = 1.0f + 0.5f * zz.D[2];
            float ux_n = vx * 2.0f / (D0 + sqrt(D0 * D0 + 4.0f * C0 * fabs(vx)));
            float uy_n = vy * 2.0f / (D1 + sqrt(D1 * D1 + 4.0f * C1 * fabs(vy)));
            float uz_n = vz * 2.0f / (D2 + sqrt(D2 * D2 + 4.0f * C2 * fabs(vz)));
            fx_l += 2.0f * (ux_n - vx);
            fy_l += 2.0f * (uy_n - vy);
            fz_l += 2.0f * (uz_n - vz);
            vx = ux_n; vy = uy_n; vz = uz_n;
        }
    }

    float sp = 0.0f;
    if (sponge > 0) {
        int e = 999;
        if (bc0 == 1 && x < e) e = x;
        if (bc1 == 1 && nx - 1 - x < e) e = nx - 1 - x;
        if (bc2 == 1 && y < e) e = y;
        if (bc3 == 1 && ny - 1 - y < e) e = ny - 1 - y;
        if (bc4 == 1 && z < e) e = z;
        if (bc5 == 1 && nz - 1 - z < e) e = nz - 1 - z;
        if (e < sponge) sp = 0.15f * (1.0f - (float)e / (float)sponge);
    }

    float fx = fx_l * r, fy = fy_l * r, fz = fz_l * r;
    float r3 = r * (1.0f / 3.0f);
    pxx -= r * vx * vx + r3 - vx * fx;
    pyy -= r * vy * vy + r3 - vy * fy;
    pzz -= r * vz * vz + r3 - vz * fz;
    pxy -= r * vx * vy - 0.5f * (vx * fy + vy * fx);
    pxz -= r * vx * vz - 0.5f * (vx * fz + vz * fx);
    pyz -= r * vy * vz - 0.5f * (vy * fz + vz * fy);

#if !OAF_OPT_KERNEL || OAF_SGS_MODE == 0
    float qq = sqrt(pxx*pxx + pyy*pyy + pzz*pzz + 2.0f*(pxy*pxy + pxz*pxz + pyz*pyz));
#endif
    float nut = 0.0f, tt = 0.0f;
#if OAF_SGS_EVERY > 1
    if (!mac) {
        nut = nt[c];
        tt = 3.0f * nut;
    } else {
#endif
#if OAF_SGS_MODE == 0
    // Exact 3D Euclidean-distance Van Driest wall damping (A+ = 26):
    // dw_q = round(d_wall_cells * 8) packed in bits 20..27 -> continuous y+ up to 31.875 cells!
    uint dw_q = (m >> 20) & 0xFFu;
    float fd = 1.0f;
    if (dw_q > 0u && dw_q < 255u) {
        float yw = fmax((float)dw_q * 0.125f - 0.5f, 0.0f);
        float nu0 = fmax((t0f - 0.5f) * (1.0f / 3.0f), 1e-6f);
        float smag = 1.5f * qq * ir / fmax(t0f, 0.5f);
        float yplus = yw * sqrt(smag / nu0);
        fd = 1.0f - exp(-yplus * (1.0f / 26.0f));
    }
    float cs18_w = cs18 * (fd * fd);
    tt = 0.5f * (sqrt(t0f * t0f + cs18_w * qq * ir) - t0f);
    nut = fmin(tt * (1.0f / 3.0f), 0.03f);
#else
    // Velocity-gradient tensor alpha[i][j] = d(u_j)/d(x_i) in lattice units (dx=1)
    float a11, a21, a31, a12, a22, a32, a13, a23, a33;
#if OAF_OPT_KERNEL
    if ((m & 0x7FFFFu) == 0u) {
        // Interior fast path: all 6 axial neighbors are guaranteed fluid -> zero fl[] loads & zero branches
        a11 = 0.5f * (ux[c + 1L] - ux[c - 1L]);
        a21 = 0.5f * (ux[c + sy] - ux[c - sy]);
        a31 = 0.5f * (ux[c + sz] - ux[c - sz]);
        a12 = 0.5f * (uy[c + 1L] - uy[c - 1L]);
        a22 = 0.5f * (uy[c + sy] - uy[c - sy]);
        a32 = 0.5f * (uy[c + sz] - uy[c - sz]);
        a13 = 0.5f * (uz[c + 1L] - uz[c - 1L]);
        a23 = 0.5f * (uz[c + sy] - uz[c - sy]);
        a33 = 0.5f * (uz[c + sz] - uz[c - sz]);
    } else
#endif
    {
#if OAF_GRAD_MODE == 1
        uchar sxp = fl[c + 1L], sxm = fl[c - 1L], syp = fl[c + sy], sym = fl[c - sy], szp = fl[c + sz], szm = fl[c - sz];
        float uxc = ux[c], uyc = uy[c], uzc = uz[c];
        a11 = grad1d_wall2(uxc, sxm ? 0.0f : ux[c - 1L], sxp ? 0.0f : ux[c + 1L], sxm, sxp);
        a21 = grad1d_wall2(uxc, sym ? 0.0f : ux[c - sy], syp ? 0.0f : ux[c + sy], sym, syp);
        a31 = grad1d_wall2(uxc, szm ? 0.0f : ux[c - sz], szp ? 0.0f : ux[c + sz], szm, szp);
        a12 = grad1d_wall2(uyc, sxm ? 0.0f : uy[c - 1L], sxp ? 0.0f : uy[c + 1L], sxm, sxp);
        a22 = grad1d_wall2(uyc, sym ? 0.0f : uy[c - sy], syp ? 0.0f : uy[c + sy], sym, syp);
        a32 = grad1d_wall2(uyc, szm ? 0.0f : uy[c - sz], szp ? 0.0f : uy[c + sz], szm, szp);
        a13 = grad1d_wall2(uzc, sxm ? 0.0f : uz[c - 1L], sxp ? 0.0f : uz[c + 1L], sxm, sxp);
        a23 = grad1d_wall2(uzc, sym ? 0.0f : uz[c - sy], syp ? 0.0f : uz[c + sy], sym, syp);
        a33 = grad1d_wall2(uzc, szm ? 0.0f : uz[c - sz], szp ? 0.0f : uz[c + sz], szm, szp);
#else
        uchar sxp = fl[c + 1L], sxm = fl[c - 1L], syp = fl[c + sy], sym = fl[c - sy], szp = fl[c + sz], szm = fl[c - sz];
        float g_xp = sxp ? 0.0f : ux[c + 1L], g_xm = sxm ? 0.0f : ux[c - 1L];
        float g_yp = syp ? 0.0f : ux[c + sy], g_ym = sym ? 0.0f : ux[c - sy];
        float g_zp = szp ? 0.0f : ux[c + sz], g_zm = szm ? 0.0f : ux[c - sz];
        a11 = 0.5f * (g_xp - g_xm); a21 = 0.5f * (g_yp - g_ym); a31 = 0.5f * (g_zp - g_zm);
        float vy_xp = sxp ? 0.0f : uy[c + 1L], vy_xm = sxm ? 0.0f : uy[c - 1L];
        float vy_yp = syp ? 0.0f : uy[c + sy], vy_ym = sym ? 0.0f : uy[c - sy];
        float vy_zp = szp ? 0.0f : uy[c + sz], vy_zm = szm ? 0.0f : uy[c - sz];
        a12 = 0.5f * (vy_xp - vy_xm); a22 = 0.5f * (vy_yp - vy_ym); a32 = 0.5f * (vy_zp - vy_zm);
        float vz_xp = sxp ? 0.0f : uz[c + 1L], vz_xm = sxm ? 0.0f : uz[c - 1L];
        float vz_yp = syp ? 0.0f : uz[c + sy], vz_ym = sym ? 0.0f : uz[c - sy];
        float vz_zp = szp ? 0.0f : uz[c + sz], vz_zm = szm ? 0.0f : uz[c - sz];
        a13 = 0.5f * (vz_xp - vz_xm); a23 = 0.5f * (vz_yp - vz_ym); a33 = 0.5f * (vz_zp - vz_zm);
#endif
    }
    nut = 0.0f;
    // Scale c_V = 2.5 * Cs^2 directly from runtime Cs (passed via cs18 = 18*sqrt(2)*Cs^2)
    float cs2 = cs18 * (1.0f / (18.0f * 1.41421356f));
    if (cs2 > 0.0f) {
#if OAF_SGS_MODE == 1
        // Vreman (2004), Phys. Fluids 16(10):3670 — identically zero in pure shear & at walls!
        float b11 = a11*a11 + a21*a21 + a31*a31;
        float b22 = a12*a12 + a22*a22 + a32*a32;
        float b33 = a13*a13 + a23*a23 + a33*a33;
        float b12 = a11*a12 + a21*a22 + a31*a32;
        float b13 = a11*a13 + a21*a23 + a31*a33;
        float b23 = a12*a13 + a22*a23 + a32*a33;
        float Bb = b11*b22 - b12*b12 + b11*b33 - b13*b13 + b22*b33 - b23*b23;
        float a2 = b11 + b22 + b33;
        float cv = 2.5f * cs2;
        nut = (a2 > 1e-18f && Bb > 0.0f) ? (cv * sqrt(Bb / a2)) : 0.0f;
#elif OAF_SGS_MODE == 2
        // WALE (Nicoud & Ducros 1999), Flow Turbul. Combust. 62:183 — O(y^3) near-wall scaling
        // g_ij = d(u_i)/d(x_j) = a_ji
        float g2_11 = a11*a11 + a21*a12 + a31*a13;
        float g2_22 = a12*a21 + a22*a22 + a32*a23;
        float g2_33 = a13*a31 + a23*a32 + a33*a33;
        float g2_12 = a11*a21 + a21*a22 + a31*a23;
        float g2_21 = a12*a11 + a22*a12 + a32*a13;
        float g2_13 = a11*a31 + a21*a32 + a31*a33;
        float g2_31 = a13*a11 + a23*a12 + a33*a13;
        float g2_23 = a12*a31 + a22*a32 + a32*a33;
        float g2_32 = a13*a21 + a23*a22 + a33*a23;
        float tr_g2 = (g2_11 + g2_22 + g2_33) * (1.0f / 3.0f);
        float sd11 = g2_11 - tr_g2, sd22 = g2_22 - tr_g2, sd33 = g2_33 - tr_g2;
        float sd12 = 0.5f * (g2_12 + g2_21);
        float sd13 = 0.5f * (g2_13 + g2_31);
        float sd23 = 0.5f * (g2_23 + g2_32);
        float sd2 = sd11*sd11 + sd22*sd22 + sd33*sd33 + 2.0f*(sd12*sd12 + sd13*sd13 + sd23*sd23);
        float s12 = 0.5f * (a21 + a12), s13 = 0.5f * (a31 + a13), s23 = 0.5f * (a32 + a23);
        float S2 = a11*a11 + a22*a22 + a33*a33 + 2.0f*(s12*s12 + s13*s13 + s23*s23);
        float cw2 = 0.325f * 0.325f;
        float sd2_32 = sd2 * sqrt(fmax(sd2, 0.0f));
        float S2_52 = S2 * S2 * sqrt(fmax(S2, 0.0f));
        float sd2_54 = pow(fmax(sd2, 0.0f), 1.25f);
        float den = S2_52 + sd2_54;
        nut = (den > 1e-18f && sd2 > 0.0f) ? (cw2 * sd2_32 / den) : 0.0f;
#endif
    }
    nut = fmin(nut, 0.03f);
    tt = 3.0f * nut;
#endif
#if OAF_SGS_EVERY > 1
    }
#endif
    float tau = t0f + tt + sp;
    float om = 1.0f / tau;
    float k1 = 4.5f * (1.0f - om);
    float k2 = 0.5f;
    // Hybrid Regularized-TRT: exact Ginzburg Lambda = 3/16 for viscous/laminar wall accuracy
    float dtau = fmax(tau - 0.5f, 1e-4f);
    float om_odd = clamp(1.0f / (0.5f + 0.1875f / dtau), 0.65f, 1.92f);
#if OAF_TRT_MODE == 1
    float trt_w = 1.0f;
#elif OAF_TRT_MODE == 2
    float trt_w = ((m & 0x7FFFFu) != 0u) ? 1.0f : clamp((dtau - 0.005f) / 0.025f, 0.0f, 1.0f);
#else
    float trt_w = clamp((dtau - 0.005f) / 0.025f, 0.0f, 1.0f);
#endif
    float k_odd = (1.0f - om_odd) * trt_w * fmax(0.0f, 1.0f - sp * 6.0f);

    float tr = (pxx + pyy + pzz) * (1.0f / 3.0f);
    pxx -= tr; pyy -= tr; pzz -= tr;
    float us2 = 1.5f * (vx * vx + vy * vy + vz * vz);
    float uf = 3.0f * (vx * fx + vy * fy + vz * fz);

    ST_F(dst, 0L * P + c, W0 * (r * (1.0f - us2) - k2 * uf), W0);
    // Paired opposite-link write: even (hydrodynamic) part is exact, odd (ghost) mode gets
    // an independent TRT relaxation with Lambda = 3/16 -> wall-slip / bounce-back accuracy.
    if (aa_mode == 1) {
        // AA-even: write locally at c with opposite-link swap (i <-> j)
        #define WR_PAIR(i, j, dij, wi, cu, cf, H) { \
            float e_ = 3.0f * (cu); \
            float ev_ = r * (1.0f + 0.5f * e_ * e_ - us2) + k1 * (H) + k2 * (3.0f * (cf) * e_ - uf); \
            float od_ = r * e_ + k2 * (3.0f * (cf)); \
            float f_odd_ = 0.5f * (dij) - (wi) * (3.0f * r * (cu) - 1.5f * (cf)); \
            float add_ = k_odd * f_odd_; \
            ST_F(dst, (long)(j) * P + c, (wi) * (ev_ + od_) + add_, (wi)); \
            ST_F(dst, (long)(i) * P + c, (wi) * (ev_ - od_) - add_, (wi)); \
        }
        WR_PAIR( 1,  2, d12,   W1, vx,    fx,    pxx)
        WR_PAIR( 3,  4, d34,   W1, vy,    fy,    pyy)
        WR_PAIR( 5,  6, d56,   W1, vz,    fz,    pzz)
        WR_PAIR( 7,  8, d78,   W2, vx+vy, fx+fy, pxx+pyy+2.0f*pxy)
        WR_PAIR( 9, 10, d910,  W2, vx-vy, fx-fy, pxx+pyy-2.0f*pxy)
        WR_PAIR(11, 12, d1112, W2, vx+vz, fx+fz, pxx+pzz+2.0f*pxz)
        WR_PAIR(13, 14, d1314, W2, vx-vz, fx-fz, pxx+pzz-2.0f*pxz)
        WR_PAIR(15, 16, d1516, W2, vy+vz, fy+fz, pyy+pzz+2.0f*pyz)
        WR_PAIR(17, 18, d1718, W2, vy-vz, fy-fz, pyy+pzz-2.0f*pyz)
        #undef WR_PAIR
    } else if (aa_mode == 2) {
        // AA-odd: push to exact same addresses read above (100% cache-line hit & race-free!)
        if ((m & 0x7FFFFu) == 0u) {
            #define WR_PAIR_AAI(i, j, off, dij, wi, cu, cf, H) { \
                float e_ = 3.0f * (cu); \
                float ev_ = r * (1.0f + 0.5f * e_ * e_ - us2) + k1 * (H) + k2 * (3.0f * (cf) * e_ - uf); \
                float od_ = r * e_ + k2 * (3.0f * (cf)); \
                float f_odd_ = 0.5f * (dij) - (wi) * (3.0f * r * (cu) - 1.5f * (cf)); \
                float add_ = k_odd * f_odd_; \
                ST_F(dst, (long)(i) * P + c + (off), (wi) * (ev_ + od_) + add_, (wi)); \
                ST_F(dst, (long)(j) * P + c - (off), (wi) * (ev_ - od_) - add_, (wi)); \
            }
            WR_PAIR_AAI( 1,  2,  1L,      d12,   W1, vx,    fx,    pxx)
            WR_PAIR_AAI( 3,  4,  sy,      d34,   W1, vy,    fy,    pyy)
            WR_PAIR_AAI( 5,  6,  sz,      d56,   W1, vz,    fz,    pzz)
            WR_PAIR_AAI( 7,  8,  1L + sy, d78,   W2, vx+vy, fx+fy, pxx+pyy+2.0f*pxy)
            WR_PAIR_AAI( 9, 10,  1L - sy, d910,  W2, vx-vy, fx-fy, pxx+pyy-2.0f*pxy)
            WR_PAIR_AAI(11, 12,  1L + sz, d1112, W2, vx+vz, fx+fz, pxx+pzz+2.0f*pxz)
            WR_PAIR_AAI(13, 14,  1L - sz, d1314, W2, vx-vz, fx-fz, pxx+pzz-2.0f*pxz)
            WR_PAIR_AAI(15, 16,  sy + sz, d1516, W2, vy+vz, fy+fz, pyy+pzz+2.0f*pyz)
            WR_PAIR_AAI(17, 18,  sy - sz, d1718, W2, vy-vz, fy-fz, pyy+pzz-2.0f*pyz)
            #undef WR_PAIR_AAI
        } else {
            #define WR_PAIR_AAB(i, j, off, dij, wi, cu, cf, H) { \
                float e_ = 3.0f * (cu); \
                float ev_ = r * (1.0f + 0.5f * e_ * e_ - us2) + k1 * (H) + k2 * (3.0f * (cf) * e_ - uf); \
                float od_ = r * e_ + k2 * (3.0f * (cf)); \
                float f_odd_ = 0.5f * (dij) - (wi) * (3.0f * r * (cu) - 1.5f * (cf)); \
                float add_ = k_odd * f_odd_; \
                long ai_ = (m & (1u << (j))) ? ((long)(j) * P + c) : ((long)(i) * P + c + (off)); \
                long aj_ = (m & (1u << (i))) ? ((long)(i) * P + c) : ((long)(j) * P + c - (off)); \
                ST_F(dst, ai_, (wi) * (ev_ + od_) + add_, (wi)); \
                ST_F(dst, aj_, (wi) * (ev_ - od_) - add_, (wi)); \
            }
            WR_PAIR_AAB( 1,  2,  1L,      d12,   W1, vx,    fx,    pxx)
            WR_PAIR_AAB( 3,  4,  sy,      d34,   W1, vy,    fy,    pyy)
            WR_PAIR_AAB( 5,  6,  sz,      d56,   W1, vz,    fz,    pzz)
            WR_PAIR_AAB( 7,  8,  1L + sy, d78,   W2, vx+vy, fx+fy, pxx+pyy+2.0f*pxy)
            WR_PAIR_AAB( 9, 10,  1L - sy, d910,  W2, vx-vy, fx-fy, pxx+pyy-2.0f*pxy)
            WR_PAIR_AAB(11, 12,  1L + sz, d1112, W2, vx+vz, fx+fz, pxx+pzz+2.0f*pxz)
            WR_PAIR_AAB(13, 14,  1L - sz, d1314, W2, vx-vz, fx-fz, pxx+pzz-2.0f*pxz)
            WR_PAIR_AAB(15, 16,  sy + sz, d1516, W2, vy+vz, fy+fz, pyy+pzz+2.0f*pyz)
            WR_PAIR_AAB(17, 18,  sy - sz, d1718, W2, vy-vz, fy-fz, pyy+pzz-2.0f*pyz)
            #undef WR_PAIR_AAB
        }
    } else {
        #define WR_PAIR(i, j, dij, wi, cu, cf, H) { \
            float e_ = 3.0f * (cu); \
            float ev_ = r * (1.0f + 0.5f * e_ * e_ - us2) + k1 * (H) + k2 * (3.0f * (cf) * e_ - uf); \
            float od_ = r * e_ + k2 * (3.0f * (cf)); \
            float f_odd_ = 0.5f * (dij) - (wi) * (3.0f * r * (cu) - 1.5f * (cf)); \
            float add_ = k_odd * f_odd_; \
            ST_F(dst, (long)(i) * P + c, (wi) * (ev_ + od_) + add_, (wi)); \
            ST_F(dst, (long)(j) * P + c, (wi) * (ev_ - od_) - add_, (wi)); \
        }
        WR_PAIR( 1,  2, d12,   W1, vx,    fx,    pxx)
        WR_PAIR( 3,  4, d34,   W1, vy,    fy,    pyy)
        WR_PAIR( 5,  6, d56,   W1, vz,    fz,    pzz)
        WR_PAIR( 7,  8, d78,   W2, vx+vy, fx+fy, pxx+pyy+2.0f*pxy)
        WR_PAIR( 9, 10, d910,  W2, vx-vy, fx-fy, pxx+pyy-2.0f*pxy)
        WR_PAIR(11, 12, d1112, W2, vx+vz, fx+fz, pxx+pzz+2.0f*pxz)
        WR_PAIR(13, 14, d1314, W2, vx-vz, fx-fz, pxx+pzz-2.0f*pxz)
        WR_PAIR(15, 16, d1516, W2, vy+vz, fy+fz, pyy+pzz+2.0f*pyz)
        WR_PAIR(17, 18, d1718, W2, vy-vz, fy-fz, pyy+pzz-2.0f*pyz)
        #undef WR_PAIR
    }

    if (mac) {
        ux[c] = vx; uy[c] = vy; uz[c] = vz;
        rh[c] = r; nt[c] = nut;
        if (do_avg) {
            A0[c] += vx; A1[c] += vy; A2[c] += vz;
            A3[c] += (r - 1.0f);
        }
    }
}

#define LBM_KERNEL_ARGS \
    const int nx, const int ny, const int nz, const long P, \
    const float t0f, const float cs18, const float gbl, \
    const int sponge, \
    const int bc0, const int bc1, const int bc2, const int bc3, const int bc4, const int bc5, \
    const int mac, const int do_avg, \
    __global const pop_t* restrict src, \
    __global pop_t* restrict dst, \
    __global const uchar* restrict fl, \
    __global const uchar* restrict zn, \
    __global const uint* restrict lm, \
    __global const float* restrict T, \
    __constant const ZoneCL* restrict Z, \
    __global const FanDynCL* restrict FD, \
    __global float* restrict ux, \
    __global float* restrict uy, \
    __global float* restrict uz, \
    __global float* restrict rh, \
    __global float* restrict nt, \
    __global float* restrict A0, \
    __global float* restrict A1, \
    __global float* restrict A2, \
    __global float* restrict A3

__kernel void lbm_step(LBM_KERNEL_ARGS) {
    lbm_step_impl(0, nx, ny, nz, P, t0f, cs18, gbl, sponge, bc0, bc1, bc2, bc3, bc4, bc5,
                  mac, do_avg, src, dst, fl, zn, lm, T, Z, FD, ux, uy, uz, rh, nt, A0, A1, A2, A3);
}
__kernel void lbm_step_aa_even(
    const int nx, const int ny, const int nz, const long P,
    const float t0f, const float cs18, const float gbl,
    const int sponge,
    const int bc0, const int bc1, const int bc2, const int bc3, const int bc4, const int bc5,
    const int mac, const int do_avg,
    __global pop_t* dst,
    __global const uchar* restrict fl,
    __global const uchar* restrict zn,
    __global const uint* restrict lm,
    __global const float* restrict T,
    __constant const ZoneCL* restrict Z,
    __global const FanDynCL* restrict FD,
    __global float* restrict ux,
    __global float* restrict uy,
    __global float* restrict uz,
    __global float* restrict rh,
    __global float* restrict nt,
    __global float* restrict A0,
    __global float* restrict A1,
    __global float* restrict A2,
    __global float* restrict A3
) {
    lbm_step_impl(1, nx, ny, nz, P, t0f, cs18, gbl, sponge, bc0, bc1, bc2, bc3, bc4, bc5,
                  mac, do_avg, dst, dst, fl, zn, lm, T, Z, FD, ux, uy, uz, rh, nt, A0, A1, A2, A3);
}
__kernel void lbm_step_aa_odd(
    const int nx, const int ny, const int nz, const long P,
    const float t0f, const float cs18, const float gbl,
    const int sponge,
    const int bc0, const int bc1, const int bc2, const int bc3, const int bc4, const int bc5,
    const int mac, const int do_avg,
    __global pop_t* dst,
    __global const uchar* restrict fl,
    __global const uchar* restrict zn,
    __global const uint* restrict lm,
    __global const float* restrict T,
    __constant const ZoneCL* restrict Z,
    __global const FanDynCL* restrict FD,
    __global float* restrict ux,
    __global float* restrict uy,
    __global float* restrict uz,
    __global float* restrict rh,
    __global float* restrict nt,
    __global float* restrict A0,
    __global float* restrict A1,
    __global float* restrict A2,
    __global float* restrict A3
) {
    lbm_step_impl(2, nx, ny, nz, P, t0f, cs18, gbl, sponge, bc0, bc1, bc2, bc3, bc4, bc5,
                  mac, do_avg, dst, dst, fl, zn, lm, T, Z, FD, ux, uy, uz, rh, nt, A0, A1, A2, A3);
}
#undef LBM_KERNEL_ARGS

// Shared shell boundary condition implementation (aa_mode: 0=two-grid, 1=AA-even, 2=AA-odd)
inline void lbm_bc_impl(
    const int aa_mode,
    const int n_bc, const int nx, const int ny, const int nz, const long P,
    const int bc0, const int bc1, const int bc2, const int bc3, const int bc4, const int bc5,
    const float uin0, const float uin1, const float uin2,
    const int mac,
    __global const int* restrict bc_xyz,
    __global pop_t* dst,
    __global const uchar* restrict fl,
    __global const uint* lm,
    __global float* restrict ux,
    __global float* restrict uy,
    __global float* restrict uz,
    __global float* restrict rh,
    __global float* restrict nt
) {
    int idx = get_global_id(0);
    if (idx >= n_bc) return;
    int x = bc_xyz[3 * idx + 0], y = bc_xyz[3 * idx + 1], z = bc_xyz[3 * idx + 2];
    long c = id3(x, y, z, nx, ny);
    if (fl[c] == 1) return;

    int bc[6] = {bc0, bc1, bc2, bc3, bc4, bc5};
    int X1 = x, Y1 = y, Z1 = z;
    if (x == 0 && bc[0] == 2) X1 = nx - 2; else if (x == nx - 1 && bc[1] == 2) X1 = 1;
    if (y == 0 && bc[2] == 2) Y1 = ny - 2; else if (y == ny - 1 && bc[3] == 2) Y1 = 1;
    if (z == 0 && bc[4] == 2) Z1 = nz - 2; else if (z == nz - 1 && bc[5] == 2) Z1 = 1;

    int face = -1;
    if (X1 == 0) { X1 = 1; face = 0; }
    if (X1 == nx - 1) { X1 = nx - 2; face = 1; }
    if (Y1 == 0) { Y1 = 1; face = 2; }
    if (Y1 == ny - 1) { Y1 = ny - 2; face = 3; }
    if (Z1 == 0) { Z1 = 1; face = 4; }
    if (Z1 == nz - 1) { Z1 = nz - 2; face = 5; }

    long nb = id3(X1, Y1, Z1, nx, ny);
#ifdef OAF_FP16
    #define COPY_POP_SLOT(dst_idx, src_idx) (((__global ushort*)dst)[(dst_idx)] = ((__global const ushort*)dst)[(src_idx)])
#else
    #define COPY_POP_SLOT(dst_idx, src_idx) (dst[(dst_idx)] = dst[(src_idx)])
#endif

    if (face < 0) {
        if (aa_mode == 0) {
            for (int i = 0; i < Q; i++) COPY_POP_SLOT((long)i * P + c, (long)i * P + nb);
        } else if (aa_mode == 1) {
            #pragma unroll
            for (int i = 1; i < Q; i++) {
                int tx = x + cx[i], ty_ = y + cy[i], tz = z + cz[i];
                if (tx >= 1 && tx <= nx - 2 && ty_ >= 1 && ty_ <= ny - 2 && tz >= 1 && tz <= nz - 2) {
                    int oi = op[i];
                    COPY_POP_SLOT((long)oi * P + c, (long)oi * P + nb);
                }
            }
        } else {
            if (!fl[nb]) {
                uint m_nb = lm[nb];
                for (int i = 1; i < Q; i++) {
                    int sx = x - cx[i], sy_ = y - cy[i], sz_ = z - cz[i];
                    if (sx >= 1 && sx <= nx - 2 && sy_ >= 1 && sy_ <= ny - 2 && sz_ >= 1 && sz_ <= nz - 2) {
                        long src_c = id3(sx, sy_, sz_, nx, ny);
                        if (!fl[src_c] && !(m_nb & (1u << i))) COPY_POP_SLOT((long)i * P + nb, (long)i * P + c);
                    }
                }
            }
        }
        if (mac) { ux[c] = ux[nb]; uy[c] = uy[nb]; uz[c] = uz[nb]; nt[c] = nt[nb]; rh[c] = rh[nb]; }
        return;
    }
    #undef COPY_POP_SLOT

    if (fl[nb] == 1) {
        if (aa_mode == 0) {
            for (int i = 0; i < Q; i++) ST_F(dst, (long)i * P + c, wt[i], wt[i]);
        } else if (aa_mode == 1) {
            #pragma unroll
            for (int i = 1; i < Q; i++) {
                int tx = x + cx[i], ty_ = y + cy[i], tz = z + cz[i];
                if (tx >= 1 && tx <= nx - 2 && ty_ >= 1 && ty_ <= ny - 2 && tz >= 1 && tz <= nz - 2) {
                    ST_F(dst, (long)op[i] * P + c, wt[i], wt[i]);
                }
            }
        } else {
            for (int i = 1; i < Q; i++) {
                int tx = x + cx[i], ty_ = y + cy[i], tz = z + cz[i];
                if (tx >= 1 && tx <= nx - 2 && ty_ >= 1 && ty_ <= ny - 2 && tz >= 1 && tz <= nz - 2) {
                    long tgt = id3(tx, ty_, tz, nx, ny);
                    if (!fl[tgt] && !(lm[tgt] & (1u << i))) ST_F(dst, (long)i * P + tgt, wt[i], wt[i]);
                }
            }
        }
        if (mac) { ux[c] = 0.0f; uy[c] = 0.0f; uz[c] = 0.0f; rh[c] = 1.0f; nt[c] = 0.0f; }
        return;
    }

    int ty = bc[face];
    float dnb[Q];
    float r = 0.0f, a = 0.0f, q = 0.0f, e = 0.0f;
    if (aa_mode == 2) {
        uint m_nb = lm[nb];
        dnb[0] = LD_F(dst, 0L * P + nb, W0);
        r = dnb[0];
        for (int i = 1; i < Q; i++) {
            long loc = (m_nb & (1u << op[i]))
                ? ((long)op[i] * P + nb)
                : ((long)i * P + id3(X1 + cx[i], Y1 + cy[i], Z1 + cz[i], nx, ny));
            float v = LD_F(dst, loc, wt[i]);
            dnb[i] = v;
            r += v; a += cx[i] * v; q += cy[i] * v; e += cz[i] * v;
        }
    } else {
        #pragma unroll
        for (int i = 0; i < Q; i++) {
            int si = (aa_mode == 1) ? op[i] : i;
            float v = LD_F(dst, (long)si * P + nb, wt[i]);
            dnb[i] = v;
            r += v; a += cx[i] * v; q += cy[i] * v; e += cz[i] * v;
        }
    }
    float ir = 1.0f / fmax(r, 1e-6f);
    a *= ir; q *= ir; e *= ir;

    float r1 = 1.0f, a1 = a, q1 = q, e1 = e;
    if (ty == 1) {
        float un = (face == 0) ? a : (face == 1) ? -a : (face == 2) ? q : (face == 3) ? -q : (face == 4) ? e : -e;
        if (un > 0.0f) {
            r1 = 1.0f - 1.5f * un * un;
            if (face < 2) { q1 = 0.0f; e1 = 0.0f; }
            else if (face < 4) { a1 = 0.0f; e1 = 0.0f; }
            else { a1 = 0.0f; q1 = 0.0f; }
        }
    } else if (ty == 3) {
        r1 = r; a1 = uin0; q1 = uin1; e1 = uin2;
    }

    float s0 = 1.5f * (a * a + q * q + e * e);
    float s1 = 1.5f * (a1 * a1 + q1 * q1 + e1 * e1);
    if (aa_mode == 0) {
        for (int i = 0; i < Q; i++) {
            float k = 3.0f * (cx[i] * a + cy[i] * q + cz[i] * e);
            float l = 3.0f * (cx[i] * a1 + cy[i] * q1 + cz[i] * e1);
            float val = wt[i] * (r1 * (1.0f + l + 0.5f * l * l - s1))
                      + (dnb[i] - wt[i] * r * (1.0f + k + 0.5f * k * k - s0));
            ST_F(dst, (long)i * P + c, val, wt[i]);
        }
    } else if (aa_mode == 1) {
        #pragma unroll
        for (int i = 1; i < Q; i++) {
            int tx = x + cx[i], ty_ = y + cy[i], tz = z + cz[i];
            if (tx >= 1 && tx <= nx - 2 && ty_ >= 1 && ty_ <= ny - 2 && tz >= 1 && tz <= nz - 2) {
                float k = 3.0f * (cx[i] * a + cy[i] * q + cz[i] * e);
                float l = 3.0f * (cx[i] * a1 + cy[i] * q1 + cz[i] * e1);
                float val = wt[i] * (r1 * (1.0f + l + 0.5f * l * l - s1))
                          + (dnb[i] - wt[i] * r * (1.0f + k + 0.5f * k * k - s0));
                ST_F(dst, (long)op[i] * P + c, val, wt[i]);
            }
        }
    } else {
        for (int i = 1; i < Q; i++) {
            int tx = x + cx[i], ty_ = y + cy[i], tz = z + cz[i];
            if (tx >= 1 && tx <= nx - 2 && ty_ >= 1 && ty_ <= ny - 2 && tz >= 1 && tz <= nz - 2) {
                long tgt = id3(tx, ty_, tz, nx, ny);
                if (!fl[tgt] && !(lm[tgt] & (1u << i))) {
                    float k = 3.0f * (cx[i] * a + cy[i] * q + cz[i] * e);
                    float l = 3.0f * (cx[i] * a1 + cy[i] * q1 + cz[i] * e1);
                    float val = wt[i] * (r1 * (1.0f + l + 0.5f * l * l - s1))
                              + (dnb[i] - wt[i] * r * (1.0f + k + 0.5f * k * k - s0));
                    ST_F(dst, (long)i * P + tgt, val, wt[i]);
                }
            }
        }
    }
    if (mac) { ux[c] = a1; uy[c] = q1; uz[c] = e1; nt[c] = nt[nb]; rh[c] = r1; }
}

// Compact 1D shell boundary condition entrypoints (two-grid, AA-even, AA-odd)
__kernel void lbm_bc_list(
    const int n_bc, const int nx, const int ny, const int nz, const long P,
    const int bc0, const int bc1, const int bc2, const int bc3, const int bc4, const int bc5,
    const float uin0, const float uin1, const float uin2,
    const int mac,
    __global const int* restrict bc_xyz,
    __global pop_t* restrict dst,
    __global const uchar* restrict fl,
    __global float* restrict ux,
    __global float* restrict uy,
    __global float* restrict uz,
    __global float* restrict rh,
    __global float* restrict nt
) {
    lbm_bc_impl(0, n_bc, nx, ny, nz, P, bc0, bc1, bc2, bc3, bc4, bc5, uin0, uin1, uin2,
                mac, bc_xyz, dst, fl, (__global const uint*)0, ux, uy, uz, rh, nt);
}

__kernel void lbm_bc_aa_even(
    const int n_bc, const int nx, const int ny, const int nz, const long P,
    const int bc0, const int bc1, const int bc2, const int bc3, const int bc4, const int bc5,
    const float uin0, const float uin1, const float uin2,
    const int mac,
    __global const int* restrict bc_xyz,
    __global pop_t* dst,
    __global const uchar* restrict fl,
    __global float* restrict ux,
    __global float* restrict uy,
    __global float* restrict uz,
    __global float* restrict rh,
    __global float* restrict nt
) {
    lbm_bc_impl(1, n_bc, nx, ny, nz, P, bc0, bc1, bc2, bc3, bc4, bc5, uin0, uin1, uin2,
                mac, bc_xyz, dst, fl, (__global const uint*)0, ux, uy, uz, rh, nt);
}

__kernel void lbm_bc_aa_odd(
    const int n_bc, const int nx, const int ny, const int nz, const long P,
    const int bc0, const int bc1, const int bc2, const int bc3, const int bc4, const int bc5,
    const float uin0, const float uin1, const float uin2,
    const int mac,
    __global const int* restrict bc_xyz,
    __global pop_t* dst,
    __global const uchar* restrict fl,
    __global const uint* restrict lm,
    __global float* restrict ux,
    __global float* restrict uy,
    __global float* restrict uz,
    __global float* restrict rh,
    __global float* restrict nt
) {
    lbm_bc_impl(2, n_bc, nx, ny, nz, P, bc0, bc1, bc2, bc3, bc4, bc5, uin0, uin1, uin2,
                mac, bc_xyz, dst, fl, lm, ux, uy, uz, rh, nt);
}

inline float eval_fan_pq(FanSpecCL fs, float qv) {
    if (!fs.use_pq) {
        return (qv < 0.0f) ? fs.Pmax * (1.0f - fs.a * qv)
                           : fs.Pmax * (1.0f - fs.a * qv - (1.0f - fs.a) * qv * qv);
    }
    // 9-knot normalized P-Q table (qv in [0, 1] -> 8 segments, u = qv * 8) with smooth cubic Hermite
    if (qv <= 0.0f) {
        float slope0 = (fs.pq[1] - fs.pq[0]) * 8.0f;
        return fs.Pmax * (fs.pq[0] + slope0 * qv);
    }
    if (qv >= 1.0f) {
        float slope1 = (fs.pq[8] - fs.pq[7]) * 8.0f;
        return fs.Pmax * (fs.pq[8] + slope1 * (qv - 1.0f));
    }
    float u = qv * 8.0f;
    int idx = min((int)floor(u), 7);
    float t = u - (float)idx;
    float y0 = fs.pq[idx], y1 = fs.pq[idx + 1];
    float ym = (idx > 0) ? fs.pq[idx - 1] : (2.0f * y0 - y1);
    float yp = (idx < 7) ? fs.pq[idx + 2] : (2.0f * y1 - y0);
    // Fritsch-Carlson monotone-safe Hermite tangents (preserves stall knees without overshoot)
    float d0 = y0 - ym, d1 = y1 - y0, d2 = yp - y1;
    float m0 = (d0 * d1 > 0.0f) ? (2.0f * d0 * d1 / (d0 + d1)) : 0.0f;
    float m1 = (d1 * d2 > 0.0f) ? (2.0f * d1 * d2 / (d1 + d2)) : 0.0f;
    if (idx == 0) m0 = d1;
    if (idx == 7) m1 = d1;
    float t2 = t * t, t3 = t2 * t;
    float h00 = 2.0f * t3 - 3.0f * t2 + 1.0f;
    float h10 = t3 - 2.0f * t2 + t;
    float h01 = -2.0f * t3 + 3.0f * t2;
    float h11 = t3 - t2;
    return fs.Pmax * (h00 * y0 + h10 * m0 + h01 * y1 + h11 * m1);
}

// One workgroup per fan: reduces fan velocity & updates P-Q curve entirely on GPU!
__kernel void update_fans_gpu(
    const int nf, const float us, const float dt, const float dx, const float rho0,
    const float alpha_q, const int do_avg,
    __global const int* fan_offsets,
    __global const long* fan_cells,
    __global const FanSpecCL* FS,
    __global const float* ux,
    __global const float* uy,
    __global const float* uz,
    __global float* fq,
    __global float* fp,
    __global float* qacc,
    __global FanDynCL* FD
) {
    int k = get_group_id(0);
    if (k >= nf) return;
    int lid = get_local_id(0);
    int lsz = get_local_size(0);

    int beg = fan_offsets[k];
    int end = fan_offsets[k + 1];
    FanSpecCL fs = FS[k];

    float psum = 0.0f;
    for (int i = beg + lid; i < end; i += lsz) {
        long c = fan_cells[i];
        psum += ux[c] * fs.n0 + uy[c] * fs.n1 + uz[c] * fs.n2;
    }

    __local float lbuf[256];
    lbuf[lid] = psum;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int stride = lsz >> 1; stride > 0; stride >>= 1) {
        if (lid < stride) lbuf[lid] += lbuf[lid + stride];
        barrier(CLK_LOCAL_MEM_FENCE);
    }

    if (lid == 0) {
        int cnt = end - beg;
        float um = (cnt > 0 ? lbuf[0] / (float)cnt : 0.0f) * us;
        float q_cur = fq[k];
        q_cur += alpha_q * (um * fs.A - q_cur);
        fq[k] = q_cur;
        if (do_avg) qacc[k] += q_cur;

        float qv = q_cur / fmax(fs.Qmax, 1e-9f);
        float p = eval_fan_pq(fs, qv);
        float v = q_cur / fmax(fs.A, 1e-9f);
        float p_aero = fmax(p, 0.0f) + 0.5f * rho0 * v * v;
        p += fs.kex * 0.5f * rho0 * v * fabs(v);
        fp[k] = p;
        float acc = p / (rho0 * fmax(fs.L, 1e-9f));
        FD[k].zf = acc * dt / us;
        FD[k].zs = (fs.eta > 0.0f) ? (p_aero / (rho0 * fmax(fs.L, 1e-9f)) * fmax(v, 0.0f) / (fs.eta * fs.om) * dt / us / dx) : 0.0f;
    }
}

inline float hx_weight(__global const float* hw, int hi, float u, float v, float w) {
    int b = 6 * hi;
    float ur = hw[b];
    if (ur <= 0.0f) return 1.0f;
    float spd;
    if (hw[b + 5] > 0.5f) {
        spd = sqrt(hw[b + 2] * u * u + hw[b + 3] * v * v + hw[b + 4] * w * w);
    } else {
        spd = sqrt(u * u + v * v + w * w);
    }
    float m_exp = hw[b + 1];
    float ratio = fmax(spd, 1e-9f) / ur;
    float pw = (m_exp == 0.5f) ? sqrt(ratio) : pow(ratio, m_exp);
    return clamp(pw, 0.15f, 4.0f);
}

inline void hx_finalize_common(
    int i, float psum, float wsum, float usum, int cnt_i,
    float dx, float dt, float ml, float rho0, int do_avg,
    __global const float* hxW, __global const float* hxV,
    __global float* hxT, __global float* hxa,
    __global float* hq, __global float* hf, __global float* hua
) {
    float vc = dx * dx * dx;
    float ws = fmax(wsum, 1e-6f);
    float ua_eff = hxV[i] * vc * ws;
#if OAF_HX_MODEL == 1
    // Exact midpoint Kays-London eps-NTU relation:
    // T_hx - T_avg = W / (2 * C_air * tanh(NTU / 2)) <=> W = C_air * (1 - exp(-NTU)) * (T_hx - T_in)
    // Eliminates T_avg vs T_in double-counting while enforcing eps -> 1 as NTU -> inf.
    float cnt = fmax((float)cnt_i, 1.0f);
    float u_m = (usum / cnt) * (dx / fmax(dt, 1e-9f));
    float V_hx = cnt * vc;
    float L_eff = fmax(0.35f * cbrt(V_hx), dx);
    float c_air = rho0 * 1006.0f * fmax(u_m, 0.05f) * (V_hx / L_eff);
    float ntu = fmin(ua_eff / fmax(c_air, 1e-3f), 40.0f);
    float ua_ntu = fmax(2.0f * c_air * tanh(0.5f * ntu), 1e-6f);
    float hq_sc = ua_ntu / fmax(ua_eff, 1e-6f);
    float t_hx = (psum / ws) + hxW[i] / ua_ntu;
    hxT[i] = t_hx; hq[i + 1] = hxV[i] * hq_sc / (rho0 * 1006.0f) * dt * ml; hf[i + 1] = t_hx;
    if (do_avg) { hxa[i] += t_hx; hua[i] += ua_ntu; }
#else
    float t_hx = (hxW[i] / hxV[i] / vc + psum) / ws;
    hxT[i] = t_hx; hq[i + 1] = hxV[i] / (rho0 * 1006.0f) * dt * ml; hf[i + 1] = t_hx;
    if (do_avg) { hxa[i] += t_hx; hua[i] += ua_eff; }
#endif
}

inline void hx_accum_range(
    int i, int beg, int end, int lid, int lsz,
    __global const long* hx_cells,
    __global const float* T,
    __global const float* hw,
    __global const float* ux,
    __global const float* uy,
    __global const float* uz,
    float* out_psum, float* out_wsum, float* out_usum
) {
    float psum = 0.0f, wsum = 0.0f, usum = 0.0f;
#if OAF_HX_MODEL == 1
    int b_hw = 6 * (i + 1);
#endif
    for (int j = beg + lid; j < end; j += lsz) {
        long c = hx_cells[j];
        float u_ = ux[c], v_ = uy[c], w_ = uz[c];
        float wt = hx_weight(hw, i + 1, u_, v_, w_);
        psum += wt * T[c]; wsum += wt;
#if OAF_HX_MODEL == 1
        usum += (hw[b_hw + 5] > 0.5f)
            ? sqrt(hw[b_hw + 2] * u_ * u_ + hw[b_hw + 3] * v_ * v_ + hw[b_hw + 4] * w_ * w_)
            : sqrt(u_ * u_ + v_ * v_ + w_ * w_);
#endif
    }
    *out_psum = psum; *out_wsum = wsum; *out_usum = usum;
}

// One workgroup per heat exchanger (up to HX_MAX=24): updates HX temp entirely on GPU!
__kernel void update_hx_gpu(
    const int nh, const float dx, const float dt, const float ml, const float rho0,
    const int do_avg,
    __global const int* hx_offsets,
    __global const long* hx_cells,
    __global const float* hxW,
    __global const float* hxV,
    __global const float* T,
    __global float* hxT,
    __global float* hxa,
    __global float* hq,
    __global float* hf,
    __global const float* hw,
    __global const float* ux,
    __global const float* uy,
    __global const float* uz,
    __global float* hua
) {
    int i = get_group_id(0);
    if (i >= nh) return;
    int lid = get_local_id(0);
    int lsz = get_local_size(0);
    int beg = hx_offsets[i], end = hx_offsets[i + 1];

    float psum, wsum, usum;
    hx_accum_range(i, beg, end, lid, lsz, hx_cells, T, hw, ux, uy, uz, &psum, &wsum, &usum);

    __local float lbuf[256], wbuf[256], ubuf[256];
    lbuf[lid] = psum; wbuf[lid] = wsum; ubuf[lid] = usum;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int stride = lsz >> 1; stride > 0; stride >>= 1) {
        if (lid < stride) { lbuf[lid] += lbuf[lid + stride]; wbuf[lid] += wbuf[lid + stride]; ubuf[lid] += ubuf[lid + stride]; }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    if (lid == 0) {
        hx_finalize_common(i, lbuf[0], wbuf[0], ubuf[0], end - beg, dx, dt, ml, rho0, do_avg,
                           hxW, hxV, hxT, hxa, hq, hf, hua);
    }
}

// Fast multi-workgroup deterministic HX reduction (32 chunks/HX -> 64+ active SMs on RTX 5090!)
#define HX_CHUNKS 32
__kernel void hx_reduce_fast(
    const int nh,
    __global const int* hx_offsets,
    __global const long* hx_cells,
    __global const float* T,
    __global const float* hw,
    __global const float* ux,
    __global const float* uy,
    __global const float* uz,
    __global float* part
) {
    int g = get_group_id(0);
    int i = g / HX_CHUNKS;
    int ch = g % HX_CHUNKS;
    if (i >= nh) return;
    int lid = get_local_id(0);
    int lsz = get_local_size(0);
    int beg = hx_offsets[i], end = hx_offsets[i + 1];
    int n = end - beg;
    int csz = (n + HX_CHUNKS - 1) / HX_CHUNKS;
    int cb = beg + ch * csz;
    int ce = min(end, cb + csz);
    if (cb >= ce) {
        if (lid == 0) {
            int base = (i * HX_CHUNKS + ch) * 3;
            part[base + 0] = 0.0f; part[base + 1] = 0.0f; part[base + 2] = 0.0f;
        }
        return;
    }
    float psum, wsum, usum;
    hx_accum_range(i, cb, ce, lid, lsz, hx_cells, T, hw, ux, uy, uz, &psum, &wsum, &usum);
    __local float lbuf[256], wbuf[256], ubuf[256];
    lbuf[lid] = psum; wbuf[lid] = wsum; ubuf[lid] = usum;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int stride = lsz >> 1; stride > 0; stride >>= 1) {
        if (lid < stride) { lbuf[lid] += lbuf[lid + stride]; wbuf[lid] += wbuf[lid + stride]; ubuf[lid] += ubuf[lid + stride]; }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    if (lid == 0) {
        int base = (i * HX_CHUNKS + ch) * 3;
        part[base + 0] = lbuf[0]; part[base + 1] = wbuf[0]; part[base + 2] = ubuf[0];
    }
}

__kernel void hx_finalize_fast(
    const int nh, const float dx, const float dt, const float ml, const float rho0, const int do_avg,
    __global const int* hx_offsets,
    __global const float* hxW,
    __global const float* hxV,
    __global const float* part,
    __global float* hxT,
    __global float* hxa,
    __global float* hq,
    __global float* hf,
    __global float* hua
) {
    int i = get_global_id(0);
    if (i >= nh) return;
    float p = 0.0f, w = 0.0f, u = 0.0f;
    for (int ch = 0; ch < HX_CHUNKS; ch++) {
        int base = (i * HX_CHUNKS + ch) * 3;
        p += part[base + 0]; w += part[base + 1]; u += part[base + 2];
    }
    hx_finalize_common(i, p, w, u, hx_offsets[i + 1] - hx_offsets[i], dx, dt, ml, rho0, do_avg,
                       hxW, hxV, hxT, hxa, hq, hf, hua);
}

inline float koren_tvd(float a, float b, float c) {
    float r1 = b - a;
    float r2 = c - b;
    if (r1 * r2 <= 0.0f) return b;
    // Exact 3rd-order finite-volume Koren TVD limiter:
    // smooth limit = b + (r1 + 2*r2)/6 = (-a + 5*b + 2*c)/6, Sweby TVD clamped by min(|r1|, |r2|).
    float ar1 = fabs(r1), ar2 = fabs(r2);
    float delta = fmin(ar1, fmin((ar1 + 2.0f * ar2) * (1.0f / 6.0f), ar2));
    return b + copysign(delta, r2);
}

__kernel void temp_step(
    const int nx, const int ny, const int nz,
    const float ml, const float dt, const float al0, const int do_avg,
    __global const uchar* restrict fl,
    __global const uchar* restrict hx,
    __global const float* restrict qs,
    __global const float* restrict ux,
    __global const float* restrict uy,
    __global const float* restrict uz,
    __global const float* restrict nt,
    __global const float* restrict T,
    __global float* restrict T2,
    __global const float* restrict hq,
    __global const float* restrict hf,
    __global float* restrict A4,
    __global const float* restrict hw,
    __global const float* restrict rh,
    __global const uint* restrict lm
) {
    int x = get_global_id(0) + 1;
    int y = get_global_id(1) + 1;
    int z = get_global_id(2) + 1;
    if (x >= nx - 1 || y >= ny - 1 || z >= nz - 1) return;

    long c = id3(x, y, z, nx, ny);
#if OAF_PACK_META
    const uint m = lm[c];
    if (m & LM_SOLID) return;
#else
    if (fl[c]) return;
#endif

    float tc = T[c];
    float ntc = nt[c];
    float rhc = fmax(rh[c], 0.5f);
    float inv_rhc = 1.0f / rhc;
    float uxc = ux[c], uyc = uy[c], uzc = uz[c];
    float adv_sum = 0.0f, dif_sum = 0.0f, in_wt = 0.0f, dif_wt = 0.0f;
    long sy = (long)nx;
    long sz = (long)nx * (long)ny;

#if OAF_PACK_META
    if (m & LM_INTERIOR2) {
        // Fast 2-hop interior fluid path (~85%+ of cells): zero fl[] loads & zero boundary branches
        #define DO_FACE_FAST(V, vc, o, sg) { \
            long n_ = c + (o); \
            float tn = T[n_]; \
            float rhn = fmax(rh[n_], 0.5f); \
            float uf = 0.5f * (rhc * (vc) + rhn * V[n_]) * inv_rhc * (sg); \
            float tf = (uf > 0.0f) ? koren_tvd(T[c - (o)], tc, tn) : koren_tvd(T[n_ + (o)], tn, tc); \
            float al = al0 + 0.5f * (ntc + nt[n_]) * (1.0f / 0.85f); \
            adv_sum += uf * (tf - tc); \
            dif_sum += al * (tn - tc); \
            in_wt += fmax(-uf, 0.0f) + 0.5f * fmax(uf, 0.0f); \
            dif_wt += al; \
        }
        DO_FACE_FAST(ux, uxc,  1L,  1.0f)
        DO_FACE_FAST(ux, uxc, -1L, -1.0f)
        DO_FACE_FAST(uy, uyc,  sy,  1.0f)
        DO_FACE_FAST(uy, uyc, -sy, -1.0f)
        DO_FACE_FAST(uz, uzc,  sz,  1.0f)
        DO_FACE_FAST(uz, uzc, -sz, -1.0f)
        #undef DO_FACE_FAST
    } else
#endif
    {
        #define DO_FACE(V, vc, o, sg, lim) { \
            long n_ = c + (o); \
            if (!fl[n_]) { \
                float tn = T[n_]; \
                float rhn = fmax(rh[n_], 0.5f); \
                float uf = 0.5f * (rhc * (vc) + rhn * V[n_]) * inv_rhc * (sg); \
                float tf; \
                if (lim) { \
                    tf = (uf > 0.0f) ? tc : tn; \
                } else if (uf > 0.0f) { \
                    long p_ = c - (o); \
                    float tm = fl[p_] ? tc : T[p_]; \
                    tf = koren_tvd(tm, tc, tn); \
                } else { \
                    long p_ = n_ + (o); \
                    float tm = fl[p_] ? tn : T[p_]; \
                    tf = koren_tvd(tm, tn, tc); \
                } \
                float al = al0 + 0.5f * (ntc + nt[n_]) * (1.0f / 0.85f); \
                adv_sum += uf * (tf - tc); \
                dif_sum += al * (tn - tc); \
                in_wt += fmax(-uf, 0.0f) + 0.5f * fmax(uf, 0.0f); \
                dif_wt += al; \
            } \
        }
        DO_FACE(ux, uxc,  1L,  1.0f, (x == nx - 2))
        DO_FACE(ux, uxc, -1L, -1.0f, (x == 1))
        DO_FACE(uy, uyc,  sy,  1.0f, (y == ny - 2))
        DO_FACE(uy, uyc, -sy, -1.0f, (y == 1))
        DO_FACE(uz, uzc,  sz,  1.0f, (z == nz - 2))
        DO_FACE(uz, uzc, -sz, -1.0f, (z == 1))
        #undef DO_FACE
    }

    // Positivity / TVD monotonicity guard: prevent 3D explicit Fourier + CFL sum from exceeding 0.94
    float max_dif = fmax(0.0f, (0.94f / ml) - in_wt);
    if (dif_wt > max_dif && dif_wt > 1e-8f) {
        dif_sum *= (max_dif / dif_wt);
    }

#if OAF_PACK_META
    float q_add = (m & LM_HAS_QS) ? (ml * dt * qs[c]) : 0.0f;
    float tn_val = tc - ml * (adv_sum - dif_sum) + q_add;
    if (m & LM_HAS_HX) {
        uchar hi = hx[c];
        float b = hq[hi] * hx_weight(hw, hi, uxc, uyc, uzc);
        tn_val = (tn_val + b * hf[hi]) / (1.0f + b);
    }
#else
    uchar hi = hx[c];
    float tn_val = tc - ml * (adv_sum - dif_sum) + ml * dt * qs[c];
    if (hi) {
        float b = hq[hi] * hx_weight(hw, hi, uxc, uyc, uzc);
        tn_val = (tn_val + b * hf[hi]) / (1.0f + b);
    }
#endif
    T2[c] = tn_val;
    if (do_avg) A4[c] += tn_val;
}

// Compact 1D shell temperature BC + mass-consistent local-reduced diagnostics
__kernel void temp_bc_list(
    const int n_bc, const int nx, const int ny, const int nz,
    const int bc0, const int bc1, const int bc2, const int bc3, const int bc4, const int bc5,
    const int do_diag,
    __global const int* bc_xyz,
    __global const uchar* fl,
    __global const float* ux,
    __global const float* uy,
    __global const float* uz,
    __global float* T,
    __global float* A4,
    __global float* diag_out,
    __global const float* rh
) {
    __local float b_ho[256], b_mo[256], b_mi[256];
    int idx = get_global_id(0);
    int lid = get_local_id(0);
    int lsz = get_local_size(0);

    float l_ho = 0.0f, l_mo = 0.0f, l_mi = 0.0f;
    if (idx < n_bc) {
        int x = bc_xyz[3 * idx + 0];
        int y = bc_xyz[3 * idx + 1];
        int z = bc_xyz[3 * idx + 2];
        long c = id3(x, y, z, nx, ny);
        if (fl[c] != 1) {
            int bc[6] = {bc0, bc1, bc2, bc3, bc4, bc5};
            int X1 = x, Y1 = y, Z1 = z;
            if (x == 0) X1 = (bc[0] == 2) ? nx - 2 : 1;
            if (x == nx - 1) X1 = (bc[1] == 2) ? 1 : nx - 2;
            if (y == 0) Y1 = (bc[2] == 2) ? ny - 2 : 1;
            if (y == ny - 1) Y1 = (bc[3] == 2) ? 1 : ny - 2;
            if (z == 0) Z1 = (bc[4] == 2) ? nz - 2 : 1;
            if (z == nz - 1) Z1 = (bc[5] == 2) ? 1 : nz - 2;
            long nb = id3(X1, Y1, Z1, nx, ny);
            int ne = (x == 0 || x == nx - 1) + (y == 0 || y == ny - 1) + (z == 0 || z == nz - 1);
            int per = (x == 0 && bc[0] == 2) || (x == nx - 1 && bc[1] == 2)
                   || (y == 0 && bc[2] == 2) || (y == ny - 1 && bc[3] == 2)
                   || (z == 0 && bc[4] == 2) || (z == nz - 1 && bc[5] == 2);
            float tval = 0.0f;
            if (per) {
                tval = T[nb];
            } else {
                float un = 0.0f;
                if (x == 0) un -= 0.5f * (rh[c] * ux[c] + rh[nb] * ux[nb]);
                if (x == nx - 1) un += 0.5f * (rh[c] * ux[c] + rh[nb] * ux[nb]);
                if (y == 0) un -= 0.5f * (rh[c] * uy[c] + rh[nb] * uy[nb]);
                if (y == ny - 1) un += 0.5f * (rh[c] * uy[c] + rh[nb] * uy[nb]);
                if (z == 0) un -= 0.5f * (rh[c] * uz[c] + rh[nb] * uz[nb]);
                if (z == nz - 1) un += 0.5f * (rh[c] * uz[c] + rh[nb] * uz[nb]);
                tval = (un > 0.0f) ? T[nb] : 0.0f;
                if (do_diag && ne == 1 && fl[nb] != 1) {
                    if (un > 0.0f) { l_ho = un * T[nb]; l_mo = un; }
                    else { l_mi = -un; }
                }
            }
            T[c] = tval;
            if (do_diag) A4[c] += tval;
        }
    }

    if (do_diag) {
        b_ho[lid] = l_ho; b_mo[lid] = l_mo; b_mi[lid] = l_mi;
        barrier(CLK_LOCAL_MEM_FENCE);
        for (int stride = lsz >> 1; stride > 0; stride >>= 1) {
            if (lid < stride) {
                b_ho[lid] += b_ho[lid + stride];
                b_mo[lid] += b_mo[lid + stride];
                b_mi[lid] += b_mi[lid + stride];
            }
            barrier(CLK_LOCAL_MEM_FENCE);
        }
        if (lid == 0 && (b_ho[0] != 0.0f || b_mo[0] != 0.0f || b_mi[0] != 0.0f)) {
#if OAF_DIAG_NOATOMIC
            int base = (int)get_group_id(0) * 4;
            diag_out[base + 0] += b_ho[0];
            diag_out[base + 1] += b_mo[0];
            diag_out[base + 2] += b_mi[0];
#else
            atomic_add_f(&diag_out[0], b_ho[0]);
            atomic_add_f(&diag_out[1], b_mo[0]);
            atomic_add_f(&diag_out[2], b_mi[0]);
#endif
        }
    }
}

// Lightweight window-averaged trace sampler (zero host sync inside main loop).
// Groups 0..np-1 reduce T over CSR probe cell lists; group np records fan Q [m3/h] and hxT [C].
__kernel void trace_sample(
    const int np, const int nf, const int nh,
    const int win_idx, const int flush_win, const int max_win,
    const int sample_cnt, const int n_cols,
    __global const int* p_off,
    __global const long* p_cel,
    __global const float* T,
    __global const float* fq,
    __global const float* hxT,
    __global float* trace_acc,
    __global float* trace_out
) {
    int gid = get_group_id(0);
    int lid = get_local_id(0);
    int lsz = get_local_size(0);
    __local float lbuf[256];

    if (gid < np) {
        int beg = p_off[gid];
        int end = p_off[gid + 1];
        float psum = 0.0f;
        for (int i = beg + lid; i < end; i += lsz) {
            psum += T[p_cel[i]];
        }
        lbuf[lid] = psum;
        barrier(CLK_LOCAL_MEM_FENCE);
        for (int stride = lsz >> 1; stride > 0; stride >>= 1) {
            if (lid < stride) lbuf[lid] += lbuf[lid + stride];
            barrier(CLK_LOCAL_MEM_FENCE);
        }
        if (lid == 0) {
            int cnt = end - beg;
            float mean_v = (cnt > 0) ? (lbuf[0] / (float)cnt) : 0.0f;
            float acc = trace_acc[gid] + mean_v;
            if (flush_win) {
                if (win_idx < max_win) {
                    trace_out[win_idx * n_cols + gid] = acc / fmax((float)sample_cnt, 1.0f);
                }
                trace_acc[gid] = 0.0f;
            } else {
                trace_acc[gid] = acc;
            }
        }
    } else if (gid == np) {
        float inv_s = 1.0f / fmax((float)sample_cnt, 1.0f);
        if (lid < nf) {
            int col = np + lid;
            float acc = trace_acc[col] + fq[lid] * 3600.0f;
            if (flush_win) {
                if (win_idx < max_win) trace_out[win_idx * n_cols + col] = acc * inv_s;
                trace_acc[col] = 0.0f;
            } else {
                trace_acc[col] = acc;
            }
        } else if (lid < nf + nh) {
            int i = lid - nf;
            int col = np + nf + i;
            float acc = trace_acc[col] + hxT[i];
            if (flush_win) {
                if (win_idx < max_win) trace_out[win_idx * n_cols + col] = acc * inv_s;
                trace_acc[col] = 0.0f;
            } else {
                trace_acc[col] = acc;
            }
        }
    }
}
