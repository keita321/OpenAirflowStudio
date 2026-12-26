// Ultra-fast Zero-Sync GPU Thermal-Fluid LBM Solver v1.4 (OpenCL C)
// D3Q19 Regularized-TRT (Lambda=3/16) LBM + Exact 3D-EDT Van Driest y+ Smagorinsky LES
// + Actuator-Disk Fans (P-Q + Rankine-Core Swirl) + Anisotropic Porous Media + Boussinesq Buoyancy
// + Mass-Consistent 3rd-Order Koren TVD Energy + Exact Backward-Euler Calorimetric HX & Wall Loss
// + Optional Shifted-FP16 (df = f - wt) population storage (-DOAF_FP16) for ~2x bandwidth & 50% VRAM

#define Q 19
#define W0 (1.0f / 3.0f)
#define W1 (1.0f / 18.0f)
#define W2 (1.0f / 36.0f)

#ifdef OAF_FP16
typedef half pop_t;
#define LD_F(buf, idx, w) (vload_half((size_t)(idx), (buf)) + (w))
#define ST_F(buf, idx, val, w) vstore_half((val) - (w), (size_t)(idx), (buf))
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
    float c0, c1, c2, pad0;
    float n0, n1, n2, pad1;
    float zf, zs;
    int sgn, pad2;
} FanDynCL;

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
    const int has_ini
) {
    int x = get_global_id(0);
    int y = get_global_id(1);
    int z = get_global_id(2);
    if (x >= nx || y >= ny || z >= nz) return;
    long c = id3(x, y, z, nx, ny);

    uint mask = 0u;
    if (!fl[c] && x > 0 && y > 0 && z > 0 && x < nx - 1 && y < ny - 1 && z < nz - 1) {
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
        // Exact 3D Euclidean wall distance (quantized 0.125-cell steps, 0..255 -> up to 31.875 cells)
        // packed into unused upper bits 20..27 of lm[c] for continuous Van Driest y+ LES damping.
        uint dw_q = (uint)dw_in[c];
        lm[c] = mask | (dw_q << 20);
    } else {
        lm[c] = mask;
    }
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
        ST_F(f1, (long)i * P + c, feq, wt[i]);
    }
}

// Pure memory-bandwidth-bound LBM step (ZERO atomics, register-lean pair moments, warp-coalesced!)
__kernel void lbm_step(
    const int nx, const int ny, const int nz, const long P,
    const float t0f, const float cs18, const float gbl,
    const int sponge,
    const int bc0, const int bc1, const int bc2, const int bc3, const int bc4, const int bc5,
    const int mac, const int do_avg,
    __global const pop_t* restrict src,
    __global pop_t* restrict dst,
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
    if (fl[c]) return;

    const long sy = (long)nx;
    const long sz = sy * (long)ny;
    const uint m = lm[c];

    float g0, g1, g2, g3, g4, g5, g6, g7, g8, g9, g10, g11, g12, g13, g14, g15, g16, g17, g18;
    if ((m & 0x7FFFFu) == 0u) {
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

    int zi = (int)zn[c];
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
            // Rankine solid-body core floor (r_core = 1.5 cells) prevents 1/r singularity if hub=0
            float tg = (float)fa.sgn * fa.zs / fmax(r2, 2.25f);
            float ex = fa.zf * fa.n0 + tg * (fa.n1 * pz - fa.n2 * py);
            float ey = fa.zf * fa.n1 + tg * (fa.n2 * px - fa.n0 * pz);
            float ez = fa.zf * fa.n2 + tg * (fa.n0 * py - fa.n1 * px);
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

    float qq = sqrt(pxx*pxx + pyy*pyy + pzz*pzz + 2.0f*(pxy*pxy + pxz*pxz + pyz*pyz));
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
    float tt = 0.5f * (sqrt(t0f * t0f + cs18_w * qq * ir) - t0f);
    float nut = fmin(tt * (1.0f / 3.0f), 0.03f);
    float tau = t0f + tt + sp;
    float om = 1.0f / tau;
    float k1 = 4.5f * (1.0f - om);
    float k2 = 0.5f;
    // Hybrid Regularized-TRT: exact Ginzburg Lambda = 3/16 for viscous/laminar wall accuracy
    // (dtau >= 0.03), smoothly blending to pure Regularized LBM (k_odd -> 0) in high-Re turbulent
    // air (dtau << 0.01) to eliminate odd-mode ringing behind fans and porous screens.
    float dtau = fmax(tau - 0.5f, 1e-4f);
    float om_odd = clamp(1.0f / (0.5f + 0.1875f / dtau), 0.65f, 1.92f);
    float trt_w = clamp((dtau - 0.005f) / 0.025f, 0.0f, 1.0f);
    float k_odd = (1.0f - om_odd) * trt_w * fmax(0.0f, 1.0f - sp * 6.0f);

    float tr = (pxx + pyy + pzz) * (1.0f / 3.0f);
    pxx -= tr; pyy -= tr; pzz -= tr;
    float us2 = 1.5f * (vx * vx + vy * vy + vz * vz);
    float uf = 3.0f * (vx * fx + vy * fy + vz * fz);

    ST_F(dst, 0L * P + c, W0 * (r * (1.0f - us2) - k2 * uf), W0);
    // Paired opposite-link write: even (hydrodynamic) part is exact, odd (ghost) mode gets
    // an independent TRT relaxation with Lambda = 3/16 -> wall-slip / bounce-back accuracy.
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

    if (mac) {
        ux[c] = vx; uy[c] = vy; uz[c] = vz;
        rh[c] = r; nt[c] = nut;
        if (do_avg) {
            A0[c] += vx; A1[c] += vy; A2[c] += vz;
            A3[c] += (r - 1.0f);
        }
    }
}

// Compact 1D shell boundary condition kernel (only runs on outer shell cells!)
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
    int idx = get_global_id(0);
    if (idx >= n_bc) return;
    int x = bc_xyz[3 * idx + 0];
    int y = bc_xyz[3 * idx + 1];
    int z = bc_xyz[3 * idx + 2];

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
    if (face < 0) {
        for (int i = 0; i < Q; i++) {
#ifdef OAF_FP16
            ((__global ushort*)dst)[(long)i * P + c] = ((__global const ushort*)dst)[(long)i * P + nb];
#else
            dst[(long)i * P + c] = dst[(long)i * P + nb];
#endif
        }
        if (mac) { ux[c] = ux[nb]; uy[c] = uy[nb]; uz[c] = uz[nb]; nt[c] = nt[nb]; rh[c] = rh[nb]; }
        return;
    }
    if (fl[nb] == 1) {
        for (int i = 0; i < Q; i++) ST_F(dst, (long)i * P + c, wt[i], wt[i]);
        if (mac) { ux[c] = 0.0f; uy[c] = 0.0f; uz[c] = 0.0f; rh[c] = 1.0f; nt[c] = 0.0f; }
        return;
    }

    int ty = bc[face];
    float r = 0.0f, a = 0.0f, q = 0.0f, e = 0.0f;
    float dnb[Q];
    for (int i = 0; i < Q; i++) {
        float v = LD_F(dst, (long)i * P + nb, wt[i]);
        dnb[i] = v;
        r += v;
        a += cx[i] * v;
        q += cy[i] * v;
        e += cz[i] * v;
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
    for (int i = 0; i < Q; i++) {
        float k = 3.0f * (cx[i] * a + cy[i] * q + cz[i] * e);
        float l = 3.0f * (cx[i] * a1 + cy[i] * q1 + cz[i] * e1);
        float val = wt[i] * (r1 * (1.0f + l + 0.5f * l * l - s1))
                  + (dnb[i] - wt[i] * r * (1.0f + k + 0.5f * k * k - s0));
        ST_F(dst, (long)i * P + c, val, wt[i]);
    }
    if (mac) { ux[c] = a1; uy[c] = q1; uz[c] = e1; nt[c] = nt[nb]; rh[c] = r1; }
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
    float ur = hw[2 * hi];
    if (ur <= 0.0f) return 1.0f;
    return clamp(pow(sqrt(u * u + v * v + w * w) / ur, hw[2 * hi + 1]), 0.15f, 4.0f);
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

    int beg = hx_offsets[i];
    int end = hx_offsets[i + 1];

    float psum = 0.0f, wsum = 0.0f;
    for (int j = beg + lid; j < end; j += lsz) {
        long c = hx_cells[j];
        float w = hx_weight(hw, i + 1, ux[c], uy[c], uz[c]);
        psum += w * T[c];
        wsum += w;
    }

    __local float lbuf[256], wbuf[256];
    lbuf[lid] = psum; wbuf[lid] = wsum;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int stride = lsz >> 1; stride > 0; stride >>= 1) {
        if (lid < stride) { lbuf[lid] += lbuf[lid + stride]; wbuf[lid] += wbuf[lid + stride]; }
        barrier(CLK_LOCAL_MEM_FENCE);
    }

    if (lid == 0) {
        float vc = dx * dx * dx;
        float ws = fmax(wbuf[0], 1e-6f);
        float t_hx = (hxW[i] / hxV[i] / vc + lbuf[0]) / ws;
        hxT[i] = t_hx;
        hq[i + 1] = hxV[i] / (rho0 * 1006.0f) * dt * ml;
        hf[i + 1] = t_hx;
        if (do_avg) { hxa[i] += t_hx; hua[i] += hxV[i] * vc * ws; }
    }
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
    __global const float* restrict rh
) {
    int x = get_global_id(0) + 1;
    int y = get_global_id(1) + 1;
    int z = get_global_id(2) + 1;
    if (x >= nx - 1 || y >= ny - 1 || z >= nz - 1) return;

    long c = id3(x, y, z, nx, ny);
    if (fl[c]) return;

    float tc = T[c];
    float ntc = nt[c];
    float rhc = fmax(rh[c], 0.5f);
    float inv_rhc = 1.0f / rhc;
    float uxc = ux[c], uyc = uy[c], uzc = uz[c];
    float adv_sum = 0.0f, dif_sum = 0.0f, in_wt = 0.0f, dif_wt = 0.0f;
    long sy = (long)nx;
    long sz = (long)nx * (long)ny;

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

    // Positivity / TVD monotonicity guard: prevent 3D explicit Fourier + CFL sum from exceeding 0.94
    float max_dif = fmax(0.0f, (0.94f / ml) - in_wt);
    if (dif_wt > max_dif && dif_wt > 1e-8f) {
        dif_sum *= (max_dif / dif_wt);
    }

    uchar hi = hx[c];
    float tn_val = tc - ml * (adv_sum - dif_sum) + ml * dt * qs[c];
    if (hi) {
        // Unconditionally stable backward-Euler implicit source step (exact fixed-point energy balance!)
        float b = hq[hi] * hx_weight(hw, hi, uxc, uyc, uzc);
        tn_val = (tn_val + b * hf[hi]) / (1.0f + b);
    }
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
                float rmf = 0.5f * (fmax(rh[c], 0.5f) + fmax(rh[nb], 0.5f));
                float un = 0.0f;
                if (x == 0) un -= 0.5f * (rh[c] * ux[c] + rh[nb] * ux[nb]);
                if (x == nx - 1) un += 0.5f * (rh[c] * ux[c] + rh[nb] * ux[nb]);
                if (y == 0) un -= 0.5f * (rh[c] * uy[c] + rh[nb] * uy[nb]);
                if (y == ny - 1) un += 0.5f * (rh[c] * uy[c] + rh[nb] * uy[nb]);
                if (z == 0) un -= 0.5f * (rh[c] * uz[c] + rh[nb] * uz[nb]);
                if (z == nz - 1) un += 0.5f * (rh[c] * uz[c] + rh[nb] * uz[nb]);
                tval = (un > 0.0f) ? T[nb] : 0.0f;
                (void)rmf;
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
            atomic_add_f(&diag_out[0], b_ho[0]);
            atomic_add_f(&diag_out[1], b_mo[0]);
            atomic_add_f(&diag_out[2], b_mi[0]);
        }
    }
}
