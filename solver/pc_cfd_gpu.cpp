// Zero-Sync Ultra-Fast OpenCL Thermal-Fluid LBM Solver v2.1 (Modular Host Architecture)
#include "cl_min.h"
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <cstdint>
#include <vector>
#include <string>
#include <fstream>
#include <chrono>
#include <algorithm>
#include <thread>

struct ZoneCPU { float C[3], D[3]; cl_int fan, pad; };
struct FanCPU  { double Qmax, Pmax, a, kex, A, L, om, eta, c[3], n[3]; int sgn, pad; };

struct FanSpecCL {
    float Qmax, Pmax, a, kex;
    float A, L, om, eta;
    float c0, c1, c2, pad0;
    float n0, n1, n2, pad1;
    cl_int sgn, fcnt, use_pq, pad3;
    float pq[12];
};

struct FanDynCL {
    float c0, c1, c2, r_core2;
    float n0, n1, n2, r_outer;
    float zf, zs;
    cl_int sgn, pad2;
};

struct TraceWinMeta { long step; double t_s; int n_samp; };

// hx[] codes: 0 = none, 1..24 = heat exchanger, WALL0..WALL0+2 = cell with 1..3 faces on a case wall
static constexpr int HX_MAX = 24, WALL0_V1 = 9, WALL0_V2 = 25, TRACE_MAX_WIN = 512;

static std::string str_lower(std::string t) {
    for (char& ch : t) if (ch >= 'A' && ch <= 'Z') ch += 32;
    return t;
}

static bool env_truthy(const char* s) {
    if (!s || !*s) return false;
    std::string l = str_lower(s);
    return !(l == "0" || l == "n" || l == "no" || l == "false" || l == "off");
}

static void cl_chk(cl_int err, const char* msg) {
    if (err != CL_SUCCESS) {
        fprintf(stderr, "OpenCL error %d at %s\n", (int)err, msg);
        exit(1);
    }
}
static void rd(void* p, size_t s, FILE* h) {
    if (fread(p, 1, s, h) != s) { fprintf(stderr, "short read\n"); exit(1); }
}
static size_t rnd_up(size_t n, size_t m) { return ((n + m - 1) / m) * m; }

static double eval_fan_pq_host(const FanSpecCL& fs, double qv) {
    if (!fs.use_pq) {
        return (qv < 0.0) ? fs.Pmax * (1.0 - fs.a * qv)
                          : fs.Pmax * (1.0 - fs.a * qv - (1.0 - fs.a) * qv * qv);
    }
    if (qv <= 0.0) return fs.Pmax * (fs.pq[0] + (fs.pq[1] - fs.pq[0]) * 8.0 * qv);
    if (qv >= 1.0) return fs.Pmax * (fs.pq[8] + (fs.pq[8] - fs.pq[7]) * 8.0 * (qv - 1.0));
    double u = qv * 8.0;
    int idx = std::min((int)floor(u), 7);
    double t = u - (double)idx;
    double y0 = fs.pq[idx], y1 = fs.pq[idx + 1];
    double ym = (idx > 0) ? fs.pq[idx - 1] : (2.0 * y0 - y1);
    double yp = (idx < 7) ? fs.pq[idx + 2] : (2.0 * y1 - y0);
    double d0 = y0 - ym, d1 = y1 - y0, d2 = yp - y1;
    double m0 = (d0 * d1 > 0.0) ? (2.0 * d0 * d1 / (d0 + d1)) : 0.0;
    double m1 = (d1 * d2 > 0.0) ? (2.0 * d1 * d2 / (d1 + d2)) : 0.0;
    if (idx == 0) m0 = d1;
    if (idx == 7) m1 = d1;
    double t2 = t * t, t3 = t2 * t;
    return fs.Pmax * ((2.0*t3 - 3.0*t2 + 1.0)*y0 + (t3 - 2.0*t2 + t)*m0 + (-2.0*t3 + 3.0*t2)*y1 + (t3 - t2)*m1);
}

// Centralized configuration parsed once from all OAF_* environment variables
struct SolverConfig {
    std::string device_filter;
    bool prof_on = false;
    bool use_fp16 = false;
    int fp16_native_req = -1; // -1 = auto-detect cl_khr_fp16, 0 = force vload_half, 1 = force native half
    int sgs_mode = 1;         // 0 = Smag+EDT, 1 = Vreman (default), 2 = WALE
    int trt_mode = 0;         // 0 = Hybrid Reg-TRT (default), 1 = Always TRT, 2 = Wall TRT
    int grad_mode = 0;        // 0 = central (default), 1 = wall2
    int fan_core_mode = 0;    // 0 = cell (default), 1 = phys
    int fan_load_mode = 0;    // 0 = uniform (default), 1 = radial
    double fan_kex_scale = 1.0;
    double fan_core_mm = 0.0;
    bool hx_normal_mode = true;
    int hx_model = 0;         // 0 = lumped (default), 1 = ntu
    bool hx_fast = true;
    int sgs_every = 1;
    int opt_kernel = 1;
    int aa_pattern = 1;
    int pack_meta = 0;        // Stage 1.2 metadata packing flag (opt-in)
    int diag_noatomic = 1;    // Lock-free per-workgroup temp_bc diagnostics (default 1: 4x faster temp_bc + exact sum)
    int throttle_ms = 0;
    long log_steps = 5000;
    bool trace_on = false;
    std::string trace_fn;
    std::string probes_fn;
    double trace_win_sec = 0.25;
    bool has_wg_override = false;
    size_t wg_x = 0, wg_y = 0, wg_z = 0;
    bool dump_config = false;

    static SolverConfig from_env(const char* out_fn) {
        SolverConfig c;
        if (const char* w = getenv("OAF_DEVICE"); w && *w) c.device_filter = w;
        c.prof_on = env_truthy(getenv("OAF_PROFILE"));
        c.use_fp16 = env_truthy(getenv("OAF_FP16"));
        if (const char* fn = getenv("OAF_FP16_NATIVE"); fn && *fn) {
            std::string fl = str_lower(fn);
            if (fl == "auto" || fl == "-1") c.fp16_native_req = -1;
            else c.fp16_native_req = env_truthy(fn) ? 1 : 0;
        }
        if (const char* se = getenv("OAF_SGS"); se && *se) {
            std::string sl = str_lower(se);
            if (sl == "smag" || sl == "smagorinsky" || sl == "0") c.sgs_mode = 0;
            else if (sl == "vreman" || sl == "1") c.sgs_mode = 1;
            else if (sl == "wale" || sl == "2") c.sgs_mode = 2;
        }
        if (const char* te = getenv("OAF_TRT_MODE"); te && *te) {
            int tm = atoi(te);
            if (tm >= 0 && tm <= 2) c.trt_mode = tm;
        }
        if (const char* ge = getenv("OAF_GRAD_MODE"); ge && *ge) {
            std::string gl = str_lower(ge);
            if (gl == "wall2" || gl == "1") c.grad_mode = 1;
        }
        if (const char* fc = getenv("OAF_FAN_CORE_MODE"); fc && *fc) {
            std::string fl = str_lower(fc);
            if (fl == "phys" || fl == "1") c.fan_core_mode = 1;
        }
        if (const char* fm = getenv("OAF_FAN_LOAD"); fm && *fm) {
            std::string fl = str_lower(fm);
            if (fl == "radial" || fl == "1") c.fan_load_mode = 1;
        }
        if (const char* ks = getenv("OAF_FAN_KEX_SCALE"); ks && *ks) {
            double v = atof(ks);
            if (v >= 0.0 && v <= 4.0) c.fan_kex_scale = v;
        }
        if (const char* cm = getenv("OAF_FAN_CORE_MM"); cm && *cm) {
            double v = atof(cm);
            if (v > 0.0) c.fan_core_mm = v;
        }
        if (const char* he = getenv("OAF_HX_MODE"); he && *he) {
            c.hx_normal_mode = !(he[0] == 'i' || he[0] == 'I' || he[0] == '0');
        }
        if (const char* hm = getenv("OAF_HX_MODEL"); hm && *hm) {
            std::string hl = str_lower(hm);
            if (hl == "ntu" || hl == "1") c.hx_model = 1;
        }
        if (const char* hf = getenv("OAF_HX_FAST"); hf && *hf) {
            c.hx_fast = env_truthy(hf);
        }
        if (const char* sv = getenv("OAF_SGS_EVERY"); sv && *sv) {
            int v = atoi(sv);
            if (v == 1 || v == 2 || v == 4) c.sgs_every = v;
        }
        if (const char* ok = getenv("OAF_OPT_KERNEL"); ok && *ok) {
            c.opt_kernel = env_truthy(ok) ? 1 : 0;
        }
        if (const char* aa = getenv("OAF_AA_PATTERN"); aa && *aa) {
            c.aa_pattern = env_truthy(aa) ? 1 : 0;
        }
        if (const char* pm = getenv("OAF_PACK_META"); pm && *pm) {
            c.pack_meta = env_truthy(pm) ? 1 : 0;
        }
        if (const char* dn = getenv("OAF_DIAG_NOATOMIC"); dn && *dn) {
            c.diag_noatomic = env_truthy(dn) ? 1 : 0;
        }
        if (const char* th = getenv("OAF_THROTTLE_MS"); th && *th) {
            int v = atoi(th);
            if (v > 0 && v <= 200) c.throttle_ms = v;
        }
        if (const char* ls = getenv("OAF_LOG_STEPS"); ls && *ls) {
            long v = atol(ls);
            if (v >= 0) c.log_steps = v;
        }
        if (const char* tr = getenv("OAF_TRACE"); tr && *tr) {
            if (env_truthy(tr)) {
                c.trace_on = true;
                std::string tl = str_lower(tr);
                c.trace_fn = (tl == "1" || tl == "true" || tl == "y" || tl == "yes")
                    ? (std::string(out_fn ? out_fn : "out.bin") + ".trace.csv")
                    : std::string(tr);
            }
        }
        if (const char* tw = getenv("OAF_TRACE_WIN"); tw && *tw) {
            double v = atof(tw);
            if (v > 0.0) c.trace_win_sec = v;
        }
        if (const char* pf = getenv("OAF_PROBES"); pf && *pf) c.probes_fn = pf;
        if (const char* wg = getenv("OAF_WG"); wg && *wg) {
            unsigned wx = 32, wy = 4, wz = 1;
            if (sscanf(wg, "%u,%u,%u", &wx, &wy, &wz) == 3 && wx > 0 && wy > 0 && wz > 0 && wx * wy * wz <= 1024) {
                c.has_wg_override = true;
                c.wg_x = wx; c.wg_y = wy; c.wg_z = wz;
            }
        }
        c.dump_config = env_truthy(getenv("OAF_DUMP_CONFIG"));
        return c;
    }

    std::string build_options(int resolved_fp16_native) const {
        std::string opts = "-cl-fast-relaxed-math -cl-mad-enable";
        if (use_fp16) opts += " -DOAF_FP16";
        opts += " -DOAF_SGS_MODE=" + std::to_string(sgs_mode)
              + " -DOAF_TRT_MODE=" + std::to_string(trt_mode)
              + " -DOAF_GRAD_MODE=" + std::to_string(grad_mode)
              + " -DOAF_FAN_CORE_MODE=" + std::to_string(fan_core_mode)
              + " -DOAF_FAN_LOAD=" + std::to_string(fan_load_mode)
              + " -DOAF_HX_MODEL=" + std::to_string(hx_model)
              + " -DOAF_FP16_NATIVE=" + std::to_string(resolved_fp16_native)
              + " -DOAF_SGS_EVERY=" + std::to_string(sgs_every)
              + " -DOAF_OPT_KERNEL=" + std::to_string(opt_kernel)
              + " -DOAF_AA_PATTERN=" + std::to_string(aa_pattern)
              + " -DOAF_PACK_META=" + std::to_string(pack_meta)
              + " -DOAF_DIAG_NOATOMIC=" + std::to_string(diag_noatomic);
        return opts;
    }

    void print_summary(FILE* fp, int resolved_fp16_native) const {
        fprintf(fp, "[OAF config] fp16=%d (native=%d, req=%d) aa_pattern=%d opt_kernel=%d pack_meta=%d diag_noatomic=%d "
                    "sgs=%d (every=%d) trt=%d grad=%d fan_core=%d (mm=%.1f, kex=%.2f) fan_load=%d "
                    "hx_normal=%d hx_model=%d hx_fast=%d trace=%d prof=%d throttle_ms=%d log_steps=%ld\n",
                (int)use_fp16, resolved_fp16_native, fp16_native_req, aa_pattern, opt_kernel, pack_meta, diag_noatomic,
                sgs_mode, sgs_every, trt_mode, grad_mode, fan_core_mode, fan_core_mm, fan_kex_scale, fan_load_mode,
                (int)hx_normal_mode, hx_model, (int)hx_fast, (int)trace_on, (int)prof_on, throttle_ms, log_steps);
    }

    static void print_help(FILE* fp) {
        fprintf(fp,
            "Usage: pc_cfd_gpu case.bin out.bin steps avgstart [ini.bin|-]\n"
            "       pc_cfd_gpu --help | --config\n\n"
            "Key OAF_* environment variables (defaults in brackets):\n"
            "  OAF_DEVICE          Substring filter for OpenCL GPU selection [auto NVIDIA/dGPU]\n"
            "  OAF_FP16            0|1 Shifted-FP16 population storage [0]\n"
            "  OAF_FP16_NATIVE     auto|0|1 cl_khr_fp16 native half load/store [auto]\n"
            "  OAF_AA_PATTERN      0|1 Single-grid AA-pattern streaming [1]\n"
            "  OAF_OPT_KERNEL      0|1 Skip dead Smag sqrt & interior fl[] loads [1]\n"
            "  OAF_DIAG_NOATOMIC   0|1 Lock-free deterministic per-workgroup temp_bc diag [1]\n"
            "  OAF_PACK_META       0|1 Pack fl/zn/qs/hx/interior2 into lm[c] upper bits [0]\n"
            "  OAF_SGS             smag|vreman|wale Subgrid LES model [vreman]\n"
            "  OAF_SGS_EVERY       1|2|4 Subgrid eddy-viscosity update cadence [1]\n"
            "  OAF_TRT_MODE        0|1|2 Hybrid Regularized-TRT blend [0]\n"
            "  OAF_GRAD_MODE       central|wall2 Near-wall velocity gradient [central]\n"
            "  OAF_FAN_CORE_MODE   cell|phys Rankine vortex core sizing [cell]\n"
            "  OAF_FAN_CORE_MM     >0 Override physical hub core radius in mm [0]\n"
            "  OAF_FAN_LOAD        uniform|radial Blade axial loading distribution [uniform]\n"
            "  OAF_FAN_KEX_SCALE   0..4 Fan exit-loss multiplier [1.0]\n"
            "  OAF_HX_MODE         normal|iso Heat-exchanger velocity projection [normal]\n"
            "  OAF_HX_MODEL        lumped|ntu Heat-exchanger effectiveness model [lumped]\n"
            "  OAF_HX_FAST         0|1 32-chunk parallel HX reduction [1]\n"
            "  OAF_TRACE           0|1|<path.csv> Window-averaged time-series trace [0]\n"
            "  OAF_TRACE_WIN       >0 Trace window duration in seconds [0.25]\n"
            "  OAF_PROBES          <probes.bin> CSR probe cell list for trace [unset]\n"
            "  OAF_PROFILE         0|1 Non-blocking OpenCL event kernel profiler [0]\n"
            "  OAF_WG              wx,wy,wz Override 3D workgroup size [auto 64,2,1 / 32,4,1]\n"
            "  OAF_THROTTLE_MS     0..200 Duty-cycle sleep per 200 steps for background runs [0]\n"
            "  OAF_LOG_STEPS       >=0 Step interval for .out.log & NaN check (0=end only) [5000]\n"
            "  OAF_DUMP_CONFIG     0|1 Print resolved OAF_* configuration on startup [0]\n");
    }
};

// Exact O(N) 3D Squared Euclidean Distance Transform (Felzenszwalb-Huttenlocher 2012)
static void edt1d(const float* f, float* d, int n, int* v, float* z) {
    int k = 0;
    v[0] = 0;
    z[0] = -1e20f;
    z[1] = 1e20f;
    for (int q = 1; q < n; q++) {
        float s;
        while (true) {
            int r = v[k];
            s = ((f[q] + (float)(q * q)) - (f[r] + (float)(r * r))) / (2.0f * (float)(q - r));
            if (s <= z[k]) {
                if (k == 0) break;
                k--;
            } else {
                break;
            }
        }
        k++;
        v[k] = q;
        z[k] = s;
        z[k + 1] = 1e20f;
    }
    k = 0;
    for (int q = 0; q < n; q++) {
        while (z[k + 1] < (float)q) k++;
        int r = v[k];
        float dq = (float)(q - r);
        d[q] = dq * dq + f[r];
    }
}

static std::vector<uint8_t> compute_wall_dist_q(const std::vector<uint8_t>& fl, int nx, int ny, int nz) {
    const cl_long N = (cl_long)nx * ny * nz;
    const float INF = 1e9f;
    std::vector<float> dist(N, INF);
    bool any_solid = false;
    for (cl_long c = 0; c < N; c++) {
        if (fl[c] == 1) { dist[c] = 0.0f; any_solid = true; }
    }
    std::vector<uint8_t> out(N, 255);
    if (!any_solid) return out;

    int maxn = std::max({nx, ny, nz});
    std::vector<float> fbuf(maxn), dbuf(maxn), zbuf(maxn + 1);
    std::vector<int> vbuf(maxn);
    const cl_long sy = (cl_long)nx, sz = sy * (cl_long)ny;

    for (int z = 0; z < nz; z++) {
        for (int y = 0; y < ny; y++) {
            cl_long base = y * sy + z * sz;
            edt1d(&dist[base], dbuf.data(), nx, vbuf.data(), zbuf.data());
            memcpy(&dist[base], dbuf.data(), sizeof(float) * nx);
        }
    }
    for (int z = 0; z < nz; z++) {
        for (int x = 0; x < nx; x++) {
            cl_long base = x + z * sz;
            for (int y = 0; y < ny; y++) fbuf[y] = dist[base + y * sy];
            edt1d(fbuf.data(), dbuf.data(), ny, vbuf.data(), zbuf.data());
            for (int y = 0; y < ny; y++) dist[base + y * sy] = dbuf[y];
        }
    }
    for (int y = 0; y < ny; y++) {
        for (int x = 0; x < nx; x++) {
            cl_long base = x + y * sy;
            for (int z = 0; z < nz; z++) fbuf[z] = dist[base + z * sz];
            edt1d(fbuf.data(), dbuf.data(), nz, vbuf.data(), zbuf.data());
            for (int z = 0; z < nz; z++) {
                float d_cells = sqrtf(dbuf[z]);
                int qv = (int)lroundf(d_cells * 8.0f);
                out[base + z * sz] = (uint8_t)std::clamp(qv, 0, 255);
            }
        }
    }
    return out;
}

// Host case data, CSR cell lists, initial conditions, and trace probe metadata
struct CaseData {
    cl_int nx = 0, ny = 0, nz = 0, nf = 0, nh = 0, msub = 1, sponge = 0;
    cl_int bc[6] = {0};
    int fmt = 0, file_hmax = 8, wall0 = WALL0_V1, heat_on = 0;
    double dx = 0.0, us = 0.0, nu = 0.0, Cs = 0.0, gb = 0.0, rho0 = 1.2, wall_U = 0.0;
    double uin[3] = {0.0, 0.0, 0.0};
    double dt = 0.0, nul = 0.0, tau0 = 0.5;
    cl_long N = 0, P = 0;

    std::vector<ZoneCPU> Z;
    std::vector<FanCPU> F;
    std::vector<uint8_t> fl, zn, hx;
    std::vector<float> qs;
    double hxW_d[HX_MAX] = {0}, hxV_d[HX_MAX] = {0}, hxU_d[HX_MAX] = {0}, hxM_d[HX_MAX] = {0};
    float fan_pq[32][9] = {{0}};
    cl_int fan_use_pq[32] = {0};
    float hx_ax[HX_MAX][3];
    cl_int hx_has_ax[HX_MAX] = {0};

    std::vector<cl_int> fan_offsets, hx_offsets, bc_xyz;
    std::vector<cl_long> fan_cells, hx_cells;
    std::vector<int> fan_counts;
    cl_int n_bc = 0;

    std::vector<float> h_ux, h_uy, h_uz, h_T;
    cl_int has_ini = 0;

    std::vector<FanSpecCL> h_FS;
    std::vector<FanDynCL> h_FD;
    float h_fq[32] = {0}, h_fp[32] = {0}, h_qacc[32] = {0};
    float hxW_f[HX_MAX] = {0}, hxV_f[HX_MAX] = {0}, h_hxT[HX_MAX] = {0}, h_hxa[HX_MAX] = {0};
    float h_hq[32] = {0}, h_hf[32] = {0}, h_hw[192] = {0}, h_hua[HX_MAX] = {0};

    cl_int t_np = 0, trace_nh = 0, t_ncols = 0;
    std::vector<cl_int> p_off;
    std::vector<cl_long> p_cel;
    std::vector<std::string> p_names;
    long t_win_steps = 1, t_sample_every = 1;

    bool load_binary(const char* case_fn) {
        FILE* h = fopen(case_fn, "rb");
        if (!h) { fprintf(stderr, "cannot open %s\n", case_fn); return false; }
        int hd[16]; double hr[16];
        rd(hd, sizeof(hd), h); rd(hr, sizeof(hr), h);
        nx = hd[0]; ny = hd[1]; nz = hd[2]; nf = hd[3];
        for (int i = 0; i < 6; i++) bc[i] = hd[4 + i];
        msub = hd[10]; sponge = hd[11]; nh = hd[12];
        dx = hr[0]; us = hr[1]; nu = hr[2]; Cs = hr[3]; gb = hr[4]; rho0 = hr[5];
        uin[0] = hr[6]; uin[1] = hr[7]; uin[2] = hr[8];
        heat_on = (hr[9] > 0.0) ? 1 : 0;
        fmt = hd[13];
        file_hmax = (fmt >= 2) ? 24 : 8;
        wall0 = (fmt >= 2) ? WALL0_V2 : WALL0_V1;
        wall_U = hr[10];
        if (nf > 32 || nh > file_hmax) {
            fprintf(stderr, "too many fans (%d/32) or heat exchangers (%d/%d)\n", nf, nh, file_hmax);
            fclose(h);
            return false;
        }
        dt = dx / us;
        N = (cl_long)nx * ny * nz;
        P = (N + 63LL) & ~63LL;
        nul = nu * dt / (dx * dx);
        tau0 = 3.0 * nul + 0.5;

        Z.resize(256);
        F.resize(32);
        fl.resize(N);
        zn.resize(N);
        hx.assign(heat_on ? N : 1, 0);
        qs.assign(heat_on ? N : 1, 0.0f);

        rd(Z.data(), sizeof(ZoneCPU) * 256, h);
        rd(F.data(), sizeof(FanCPU) * 32, h);
        rd(fl.data(), N, h);
        rd(zn.data(), N, h);
        if (heat_on) rd(qs.data(), N * sizeof(float), h);
        else fseek(h, (long)(N * sizeof(float)), SEEK_CUR);
        if (nh > 0 || fmt >= 1) {
            if (heat_on) rd(hx.data(), N, h);
            else fseek(h, (long)N, SEEK_CUR);
            rd(hxW_d, sizeof(double) * file_hmax, h);
            rd(hxV_d, sizeof(double) * file_hmax, h);
        }
        if (fmt >= 1) {
            rd(hxU_d, sizeof(double) * file_hmax, h);
            rd(hxM_d, sizeof(double) * file_hmax, h);
        }
        if (fmt >= 3) {
            rd(fan_pq, sizeof(fan_pq), h);
            rd(fan_use_pq, sizeof(fan_use_pq), h);
        }
        for (int i = 0; i < HX_MAX; i++) { hx_ax[i][0] = 1.f; hx_ax[i][1] = 1.f; hx_ax[i][2] = 1.f; }
        if (fmt >= 4) {
            rd(hx_ax, sizeof(hx_ax), h);
            rd(hx_has_ax, sizeof(hx_has_ax), h);
        }
        fclose(h);
        return true;
    }

    void build_csr_lists() {
        std::vector<std::vector<cl_long>> fan_lists(std::max(1, (int)nf));
        std::vector<std::vector<cl_long>> hx_lists(std::max(1, (int)nh));
        for (cl_long c = 0; c < N; c++) {
            if (!fl[c] && zn[c] && Z[zn[c]].fan >= 0) fan_lists[Z[zn[c]].fan].push_back(c);
            if (heat_on && hx[c] > 0 && hx[c] <= nh) hx_lists[hx[c] - 1].push_back(c);
        }
        fan_offsets.assign(33, 0);
        fan_counts.assign(32, 0);
        fan_cells.clear();
        for (int k = 0; k < nf; k++) {
            fan_offsets[k] = (cl_int)fan_cells.size();
            fan_counts[k] = (int)fan_lists[k].size();
            fan_cells.insert(fan_cells.end(), fan_lists[k].begin(), fan_lists[k].end());
        }
        fan_offsets[nf] = (cl_int)fan_cells.size();
        if (fan_cells.empty()) fan_cells.push_back(0);

        hx_offsets.assign(HX_MAX + 1, 0);
        hx_cells.clear();
        for (int i = 0; i < nh; i++) {
            hx_offsets[i] = (cl_int)hx_cells.size();
            hx_cells.insert(hx_cells.end(), hx_lists[i].begin(), hx_lists[i].end());
        }
        hx_offsets[nh] = (cl_int)hx_cells.size();
        if (hx_cells.empty()) hx_cells.push_back(0);

        bc_xyz.clear();
        for (int z = 0; z < nz; z++) {
            for (int y = 0; y < ny; y++) {
                bool edge = (z == 0 || z == nz - 1 || y == 0 || y == ny - 1);
                for (int x = 0; x < nx; x += (edge ? 1 : (nx - 1))) {
                    cl_long c = (cl_long)x + (cl_long)nx * ((cl_long)y + (cl_long)ny * (cl_long)z);
                    if (fl[c] != 1) {
                        bc_xyz.push_back(x); bc_xyz.push_back(y); bc_xyz.push_back(z);
                    }
                }
            }
        }
        n_bc = (cl_int)(bc_xyz.size() / 3);
        if (bc_xyz.empty()) { bc_xyz.push_back(0); bc_xyz.push_back(0); bc_xyz.push_back(0); }
    }

    void init_state_and_specs(const char* ini_fn, const SolverConfig& cfg) {
        h_ux.assign(N, 0.f); h_uy.assign(N, 0.f); h_uz.assign(N, 0.f);
        h_T.assign(heat_on ? N : 1, 0.f);
        double fq_d[32] = {0};
        for (int k = 0; k < nf; k++) fq_d[k] = fmin(F[k].Qmax * 0.6, 1.5 * F[k].A);
        has_ini = 0;
        if (ini_fn) {
            if (FILE* g = fopen(ini_fn, "rb")) {
                rd(h_ux.data(), N * 4, g); rd(h_uy.data(), N * 4, g); rd(h_uz.data(), N * 4, g);
                if (heat_on) rd(h_T.data(), N * 4, g); else fseek(g, (long)(N * 4), SEEK_CUR);
                rd(fq_d, sizeof(fq_d), g);
                fclose(g);
                has_ini = 1;
            }
        }

        h_FS.assign(32, FanSpecCL{});
        h_FD.assign(32, FanDynCL{});
        for (int k = 0; k < nf; k++) {
            float kex_eff = (float)(F[k].kex * cfg.fan_kex_scale);
            h_FS[k] = {(float)F[k].Qmax, (float)F[k].Pmax, (float)F[k].a, kex_eff,
                       (float)F[k].A, (float)F[k].L, (float)F[k].om, (float)F[k].eta,
                       (float)F[k].c[0], (float)F[k].c[1], (float)F[k].c[2], 0.f,
                       (float)F[k].n[0], (float)F[k].n[1], (float)F[k].n[2], 0.f,
                       F[k].sgn, (cl_int)fan_counts[k], fan_use_pq[k], 0, {0}};
            for (int j = 0; j < 9; j++) h_FS[k].pq[j] = fan_pq[k][j];
            h_fq[k] = (float)fq_d[k];
            double qv = fq_d[k] / F[k].Qmax;
            double p = eval_fan_pq_host(h_FS[k], qv);
            double v = fq_d[k] / F[k].A;
            double p_aero = fmax(p, 0.0) + 0.5 * rho0 * v * v;
            p += (double)kex_eff * 0.5 * rho0 * v * fabs(v);
            double acc = p / rho0 / F[k].L;
            h_fp[k] = (float)p;
            double r_out_m = sqrt(fmax(F[k].A, 1e-6) / 3.14159265358979323846);
            double r_core_m = (cfg.fan_core_mm > 0.0) ? (cfg.fan_core_mm * 1e-3) : fmax(0.012, 0.30 * r_out_m);
            double r_core_cells = fmax(0.75, r_core_m / dx);
            h_FD[k] = {(float)F[k].c[0], (float)F[k].c[1], (float)F[k].c[2], (float)(r_core_cells * r_core_cells),
                       (float)F[k].n[0], (float)F[k].n[1], (float)F[k].n[2], (float)(r_out_m / dx),
                       (float)(acc * dt / us),
                       (float)(F[k].eta > 0.0 ? p_aero / rho0 / F[k].L * fmax(v, 0.0) / (F[k].eta * F[k].om) * dt / us / dx : 0.0),
                       F[k].sgn, 0};
        }

        for (int i = 0; i < nh; i++) {
            int b = 6 * (i + 1);
            h_hw[b + 0] = (float)(hxU_d[i] / us);
            h_hw[b + 1] = (float)hxM_d[i];
            h_hw[b + 2] = hx_ax[i][0];
            h_hw[b + 3] = hx_ax[i][1];
            h_hw[b + 4] = hx_ax[i][2];
            h_hw[b + 5] = (cfg.hx_normal_mode && hx_has_ax[i]) ? 1.0f : 0.0f;
            hxW_f[i] = (float)hxW_d[i];
            hxV_f[i] = (float)hxV_d[i];
        }
        for (int k = 1; k <= 3; k++) {
            h_hq[wall0 + k - 1] = (float)(k * wall_U / dx / (rho0 * 1006.0) * dt * msub);
        }
    }

    void init_trace(SolverConfig& cfg) {
        p_off.assign(1, 0);
        p_cel.assign(1, 0);
        p_names.clear();
        t_np = 0;
        if (cfg.trace_on && heat_on && !cfg.probes_fn.empty()) {
            if (FILE* fp_p = fopen(cfg.probes_fn.c_str(), "rb")) {
                int np_in = 0;
                if (fread(&np_in, sizeof(int), 1, fp_p) == 1 && np_in > 0 && np_in <= 64) {
                    std::vector<cl_int> tmp_off(np_in + 1, 0);
                    if (fread(tmp_off.data(), sizeof(cl_int), np_in + 1, fp_p) == (size_t)(np_in + 1)
                        && tmp_off[np_in] >= 0 && tmp_off[np_in] < 2000000) {
                        int ntot = tmp_off[np_in];
                        std::vector<cl_long> tmp_cel(std::max(1, ntot), 0);
                        if (ntot == 0 || fread(tmp_cel.data(), sizeof(cl_long), ntot, fp_p) == (size_t)ntot) {
                            p_names.resize(np_in);
                            for (int i = 0; i < np_in; i++) {
                                char nb[32] = {0};
                                p_names[i] = (fread(nb, 1, 32, fp_p) == 32) ? std::string(nb) : ("p" + std::to_string(i));
                            }
                            t_np = np_in; p_off = std::move(tmp_off); p_cel = std::move(tmp_cel);
                        }
                    }
                }
                fclose(fp_p);
            }
        }
        trace_nh = heat_on ? nh : 0;
        t_ncols = t_np + nf + trace_nh;
        if (t_ncols <= 0) cfg.trace_on = false;
        t_win_steps = std::max((long)msub, (long)llround(cfg.trace_win_sec / dt));
        t_sample_every = std::max((long)msub, ((long)llround((cfg.trace_win_sec * 0.1) / dt) / (long)msub) * (long)msub);
        if (t_sample_every > t_win_steps) t_sample_every = t_win_steps;
    }
};

static bool device_has_extension(cl_device_id dev, const char* ext_name) {
    size_t sz = 0;
    if (clGetDeviceInfo(dev, CL_DEVICE_EXTENSIONS, 0, nullptr, &sz) != CL_SUCCESS || sz == 0) return false;
    std::string exts(sz, '\0');
    if (clGetDeviceInfo(dev, CL_DEVICE_EXTENSIONS, sz, &exts[0], nullptr) != CL_SUCCESS) return false;
    const size_t nlen = strlen(ext_name);
    size_t pos = 0;
    while ((pos = exts.find(ext_name, pos)) != std::string::npos) {
        bool ok_l = (pos == 0 || exts[pos - 1] == ' ' || exts[pos - 1] == '\t');
        size_t end = pos + nlen;
        bool ok_r = (end >= exts.size() || exts[end] == '\0' || exts[end] == ' ' || exts[end] == '\t');
        if (ok_l && ok_r) return true;
        pos = end;
    }
    return false;
}

// RAII OpenCL context, queue, program, kernels, and buffer registry (zero leaks on any exit path)
struct OpenCLRuntime {
    cl_device_id dev = nullptr;
    char dname[256] = {0};
    cl_context ctx = nullptr;
    cl_command_queue q = nullptr;
    cl_program prog = nullptr;
    int resolved_fp16_native = 0;
    std::vector<cl_kernel> kernels;
    std::vector<cl_mem> mems;

    ~OpenCLRuntime() {
        for (cl_mem m : mems) if (m) clReleaseMemObject(m);
        for (cl_kernel k : kernels) if (k) clReleaseKernel(k);
        if (prog) clReleaseProgram(prog);
        if (q) clReleaseCommandQueue(q);
        if (ctx) clReleaseContext(ctx);
    }

    bool init_device_and_program(const char* argv0, const SolverConfig& cfg) {
        cl_uint nplat = 0;
        cl_chk(clGetPlatformIDs(0, nullptr, &nplat), "clGetPlatformIDs");
        std::vector<cl_platform_id> plats(nplat);
        cl_chk(clGetPlatformIDs(nplat, plats.data(), nullptr), "clGetPlatformIDs2");

        int best = 0;
        std::string found;
        const bool has_want = !cfg.device_filter.empty();
        const std::string want_l = str_lower(cfg.device_filter);
        for (auto pl : plats) {
            char pname[256] = {0};
            clGetPlatformInfo(pl, CL_PLATFORM_NAME, 256, pname, nullptr);
            cl_uint nd = 0;
            if (clGetDeviceIDs(pl, CL_DEVICE_TYPE_ALL, 0, nullptr, &nd) != CL_SUCCESS || nd == 0) continue;
            std::vector<cl_device_id> ds(nd);
            clGetDeviceIDs(pl, CL_DEVICE_TYPE_ALL, nd, ds.data(), nullptr);
            for (auto d : ds) {
                char nm[256] = {0};
                cl_bitfield type = 0; cl_uint shared = 0;
                clGetDeviceInfo(d, CL_DEVICE_NAME, 256, nm, nullptr);
                clGetDeviceInfo(d, CL_DEVICE_TYPE, sizeof(type), &type, nullptr);
                clGetDeviceInfo(d, CL_DEVICE_HOST_UNIFIED_MEMORY, sizeof(shared), &shared, nullptr);
                found += std::string("  ") + nm + " (" + pname + ")\n";
                int score = (type & CL_DEVICE_TYPE_GPU) ? (strstr(pname, "NVIDIA") ? 3 : shared ? 1 : 2) : 0;
                if (has_want) {
                    score = (str_lower(std::string(nm) + " " + pname).find(want_l) != std::string::npos) ? (score + 1) : 0;
                }
                if (score > best) { best = score; dev = d; memcpy(dname, nm, sizeof(dname)); }
            }
        }
        if (!dev) {
            fprintf(stderr, "No %s found. OpenCL devices:\n%s", has_want ? "device matching OAF_DEVICE" : "GPU", found.c_str());
            return false;
        }

        cl_int err = 0;
        ctx = clCreateContext(nullptr, 1, &dev, nullptr, nullptr, &err); cl_chk(err, "ctx");
        q = clCreateCommandQueue(ctx, dev, cfg.prof_on ? CL_QUEUE_PROFILING_ENABLE : 0, &err); cl_chk(err, "queue");

        std::string exe_path = argv0 ? argv0 : "";
        size_t pos = exe_path.find_last_of("/\\");
        std::string base_dir = (pos == std::string::npos) ? "" : exe_path.substr(0, pos + 1);
        std::string kpath = base_dir + "../lbm_kernel.cl";
        std::ifstream kf(kpath);
        if (!kf.good()) {
            kpath = base_dir + "lbm_kernel.cl";
            kf.clear();
            kf.open(kpath);
        }
        std::string ksrc((std::istreambuf_iterator<char>(kf)), std::istreambuf_iterator<char>());
        if (ksrc.empty()) {
            fprintf(stderr, "cannot read lbm_kernel.cl (checked ../ and %s)\n", base_dir.c_str());
            return false;
        }

        if (cfg.use_fp16) {
            if (cfg.fp16_native_req >= 0) resolved_fp16_native = cfg.fp16_native_req;
            else resolved_fp16_native = 1; // Try native half load/store first; auto-fallback to vload_half if rejected
        } else {
            resolved_fp16_native = 0;
        }

        const char* kptr = ksrc.c_str();
        size_t klen = ksrc.size();
        prog = clCreateProgramWithSource(ctx, 1, &kptr, &klen, &err); cl_chk(err, "prog");
        std::string opts = cfg.build_options(resolved_fp16_native);
        err = clBuildProgram(prog, 1, &dev, opts.c_str(), nullptr, nullptr);
        if (err != CL_SUCCESS && cfg.use_fp16 && cfg.fp16_native_req == -1 && resolved_fp16_native == 1) {
            // Automatic safe fallback to portable vload_half/vstore_half if driver rejects cl_khr_fp16
            clReleaseProgram(prog);
            resolved_fp16_native = 0;
            prog = clCreateProgramWithSource(ctx, 1, &kptr, &klen, &err); cl_chk(err, "prog_fallback");
            opts = cfg.build_options(0);
            err = clBuildProgram(prog, 1, &dev, opts.c_str(), nullptr, nullptr);
        }
        if (err != CL_SUCCESS) {
            size_t lsz = 0; clGetProgramBuildInfo(prog, dev, CL_PROGRAM_BUILD_LOG, 0, nullptr, &lsz);
            std::string log(lsz, '\0'); clGetProgramBuildInfo(prog, dev, CL_PROGRAM_BUILD_LOG, lsz, &log[0], nullptr);
            fprintf(stderr, "Build failed:\n%s\n", log.c_str());
            return false;
        }
        if (cfg.dump_config) cfg.print_summary(stdout, resolved_fp16_native);
        return true;
    }

    cl_kernel mkkern(const char* name) {
        cl_int err = 0;
        cl_kernel k = clCreateKernel(prog, name, &err);
        cl_chk(err, name);
        kernels.push_back(k);
        return k;
    }

    cl_mem mkbuf(size_t sz, cl_mem_flags flags, void* ptr = nullptr) {
        cl_int err = 0;
        cl_mem m = clCreateBuffer(ctx, flags, sz, ptr, &err);
        cl_chk(err, "mkbuf");
        mems.push_back(m);
        return m;
    }

    void release_buf(cl_mem& m) {
        if (!m) return;
        clReleaseMemObject(m);
        auto it = std::find(mems.begin(), mems.end(), m);
        if (it != mems.end()) mems.erase(it);
        m = nullptr;
    }
};

// Non-blocking OpenCL profiling collector (deferred drain outside hot queue submission)
struct GpuProfiler {
    struct EvItem { int idx; cl_event ev; };
    bool enabled = false;
    double p_ns[8] = {0}; // 0:lbm, 1:bc, 2:fan, 3:hx, 4:hx_fin, 5:tmp, 6:tbc, 7:trace
    long p_cnt[8] = {0};
    std::vector<EvItem> evs;

    explicit GpuProfiler(bool on) : enabled(on) {
        if (enabled) evs.reserve(4096);
    }
    ~GpuProfiler() {
        for (auto& pe : evs) if (pe.ev) clReleaseEvent(pe.ev);
    }
    void push(int idx, cl_event ev) {
        if (enabled && ev) evs.push_back({idx, ev});
    }
    void drain() {
        if (evs.empty()) return;
        for (auto& pe : evs) {
            cl_ulong t0 = 0, t1 = 0;
            if (clGetEventProfilingInfo(pe.ev, CL_PROFILING_COMMAND_START, sizeof(t0), &t0, nullptr) == CL_SUCCESS &&
                clGetEventProfilingInfo(pe.ev, CL_PROFILING_COMMAND_END, sizeof(t1), &t1, nullptr) == CL_SUCCESS && t1 >= t0) {
                p_ns[pe.idx] += (double)(t1 - t0);
                p_cnt[pe.idx]++;
            }
            clReleaseEvent(pe.ev);
        }
        evs.clear();
    }
    void print_summary(long steps, cl_int msub, long trace_calls) const {
        if (!enabled) return;
        const char* pnames[8] = {"lbm_step", "lbm_bc", "fan", "hx", "hx_fin", "temp_step", "temp_bc", "trace"};
        auto est_calls = [&](int i) -> double {
            if (i <= 1) return (double)steps;
            if (i <= 6) return (double)(steps / msub);
            return (double)trace_calls;
        };
        double est_tot = 0.0;
        for (int i = 0; i < 8; i++) {
            if (p_cnt[i] > 0) est_tot += (p_ns[i] / (double)p_cnt[i]) * est_calls(i);
        }
        printf("gpu_profile (avg us/call, est share of kernel time):\n");
        for (int i = 0; i < 8; i++) {
            if (p_cnt[i] == 0) continue;
            double avg_us = (p_ns[i] / (double)p_cnt[i]) * 1e-3;
            double pct = (est_tot > 0.0) ? ((p_ns[i] / (double)p_cnt[i]) * est_calls(i) / est_tot * 100.0) : 0.0;
            printf("  %-10s %7.2f us  (%5.1f%%, n=%ld)\n", pnames[i], avg_us, pct, p_cnt[i]);
        }
    }
};

struct LesIqStats {
    bool valid = false;
    double iq_mean = 0.0, iq_p10 = 0.0, nutr_mean = 0.0, nutr_p90 = 0.0;
};

static LesIqStats compute_les_iq(cl_command_queue q, cl_mem d_nt, const CaseData& cd) {
    LesIqStats st;
    if (cd.Cs <= 0.0 || cd.nul <= 1e-12) return st;
    std::vector<float> h_nt(cd.N, 0.0f);
    clEnqueueReadBuffer(q, d_nt, CL_TRUE, 0, sizeof(float) * cd.N, h_nt.data(), 0, nullptr, nullptr);
    cl_long step_s = std::max((cl_long)1, cd.N / (cl_long)100000);
    std::vector<float> ratios;
    ratios.reserve((size_t)(cd.N / step_s) + 1);
    double sum_r = 0.0, sum_iq = 0.0;
    size_t cnt_fl = 0;
    for (cl_long c = 0; c < cd.N; c += step_s) {
        if (cd.fl[c] != 0) continue;
        float r = std::max(0.0f, h_nt[c]) / (float)cd.nul;
        ratios.push_back(r);
        sum_r += (double)r;
        sum_iq += 1.0 / (1.0 + 0.05 * pow(1.0 + (double)r, 0.53));
        cnt_fl++;
    }
    if (cnt_fl > 0) {
        st.nutr_mean = sum_r / (double)cnt_fl;
        st.iq_mean = sum_iq / (double)cnt_fl;
        size_t idx90 = std::min(ratios.size() - 1, (size_t)floor(0.90 * (double)ratios.size()));
        std::nth_element(ratios.begin(), ratios.begin() + idx90, ratios.end());
        st.nutr_p90 = (double)ratios[idx90];
        st.iq_p10 = 1.0 / (1.0 + 0.05 * pow(1.0 + st.nutr_p90, 0.53));
        st.valid = true;
    }
    return st;
}

static void write_trace_csv(
    cl_command_queue q, cl_mem d_tout, const SolverConfig& cfg, const CaseData& cd,
    const std::vector<TraceWinMeta>& trc_meta
) {
    if (!cfg.trace_on || trc_meta.empty()) return;
    std::vector<float> trc_host(trc_meta.size() * (size_t)cd.t_ncols, 0.0f);
    clEnqueueReadBuffer(q, d_tout, CL_TRUE, 0, sizeof(float) * trc_host.size(), trc_host.data(), 0, nullptr, nullptr);
    if (FILE* ft = fopen(cfg.trace_fn.c_str(), "w")) {
        fprintf(ft, "step,t_s,n_samp");
        for (int i = 0; i < cd.t_np; i++) fprintf(ft, ",P_%s", cd.p_names[i].c_str());
        for (int k = 0; k < cd.nf; k++) fprintf(ft, ",Q_f%d", k);
        for (int i = 0; i < cd.trace_nh; i++) fprintf(ft, ",hxT_%d", i);
        fprintf(ft, "\n");
        for (size_t w = 0; w < trc_meta.size(); w++) {
            fprintf(ft, "%ld,%.5f,%d", trc_meta[w].step, trc_meta[w].t_s, trc_meta[w].n_samp);
            for (int col = 0; col < cd.t_ncols; col++) fprintf(ft, ",%.5f", trc_host[w * (size_t)cd.t_ncols + col]);
            fprintf(ft, "\n");
        }
        fclose(ft);
    }
}

static bool write_output_binary(
    const char* out_fn, cl_command_queue q, const CaseData& cd,
    long nav, long qn, long hn, long hxn, int cur_T, const float diag_h[4],
    const cl_mem d_A[5], cl_mem d_ux, cl_mem d_uy, cl_mem d_uz, cl_mem d_rh, const cl_mem d_T[2]
) {
    FILE* lg = fopen(out_fn, "wb");
    if (!lg) { fprintf(stderr, "cannot write %s\n", out_fn); return false; }
    double S3 = cd.us * cd.dx * cd.dx * cd.rho0 * 1006.0;
    int dd[3] = {cd.nx, cd.ny, cd.nz};
    fwrite(dd, 12, 1, lg);
    double hh[4] = {(double)nav, cd.us, cd.dx, hn ? diag_h[0] / hn * S3 : 0.0};
    fwrite(hh, 32, 1, lg);
    double qa[32];
    for (int k = 0; k < 32; k++) qa[k] = qn ? (double)cd.h_qacc[k] / qn : (double)cd.h_fq[k];
    fwrite(qa, sizeof(qa), 1, lg);

    std::vector<float> buf(cd.N, 0.0f);
    for (int j = 0; j < 5; j++) {
        if (j == 4 && !cd.heat_on) {
            std::fill(buf.begin(), buf.end(), 0.0f);
        } else if (nav > 0) {
            clEnqueueReadBuffer(q, d_A[j], CL_TRUE, 0, cd.N * 4, buf.data(), 0, nullptr, nullptr);
            float inv_n = 1.0f / (float)nav;
            for (cl_long c = 0; c < cd.N; c++) buf[c] *= inv_n;
        } else {
            cl_mem src_m = (j == 0) ? d_ux : (j == 1) ? d_uy : (j == 2) ? d_uz : (j == 3) ? d_rh : d_T[cur_T];
            clEnqueueReadBuffer(q, src_m, CL_TRUE, 0, cd.N * 4, buf.data(), 0, nullptr, nullptr);
            if (j == 3) for (cl_long c = 0; c < cd.N; c++) buf[c] -= 1.0f;
        }
        fwrite(buf.data(), 4, cd.N, lg);
    }
    // Trailer "OAF3": inflow, outflow [m3/s], HX temperature[24], effective UA[24]
    double tr[50] = {0};
    if (hn > 0) { tr[0] = diag_h[2] / hn * cd.us * cd.dx * cd.dx; tr[1] = diag_h[1] / hn * cd.us * cd.dx * cd.dx; }
    for (int i = 0; i < cd.nh; i++) if (hxn) { tr[2 + i] = cd.h_hxa[i] / hxn; tr[26 + i] = cd.h_hua[i] / hxn; }
    fwrite("OAF3", 4, 1, lg);
    fwrite(tr, sizeof(tr), 1, lg);
    fclose(lg);
    return true;
}

struct LogFileGuard {
    FILE* fp = nullptr;
    explicit LogFileGuard(const char* out_fn) {
        char log_fn[600];
        snprintf(log_fn, sizeof(log_fn), "%s.log", out_fn);
        fp = fopen(log_fn, "w");
    }
    ~LogFileGuard() { if (fp) fclose(fp); }
};

int main(int ac, char** av) {
    if (ac == 2 && (strcmp(av[1], "--help") == 0 || strcmp(av[1], "-h") == 0)) {
        SolverConfig::print_help(stdout);
        return 0;
    }
    if (ac == 2 && strcmp(av[1], "--config") == 0) {
        SolverConfig cfg = SolverConfig::from_env("out.bin");
        cfg.print_summary(stdout, cfg.fp16_native_req == 1 ? 1 : 0);
        return 0;
    }
    if (ac < 5) {
        fprintf(stderr, "Usage: pc_cfd_gpu case.bin out.bin steps avgstart [ini.bin|-]\n");
        return 1;
    }

    cl_load();
    const char* case_fn = av[1];
    const char* out_fn  = av[2];
    const long steps    = atol(av[3]);
    const long as       = atol(av[4]);
    const char* ini_fn  = (ac > 5 && av[5][0] != '-') ? av[5] : nullptr;

    SolverConfig cfg = SolverConfig::from_env(out_fn);
    CaseData cd;
    if (!cd.load_binary(case_fn)) return 1;
    cd.build_csr_lists();
    cd.init_state_and_specs(ini_fn, cfg);
    cd.init_trace(cfg);

    OpenCLRuntime cl;
    if (!cl.init_device_and_program(av[0], cfg)) return 1;

    cl_kernel k_init  = cl.mkkern("init_fields");
    cl_kernel k_lbm   = cl.mkkern("lbm_step");
    cl_kernel k_lbm_e = cl.mkkern("lbm_step_aa_even");
    cl_kernel k_lbm_o = cl.mkkern("lbm_step_aa_odd");
    cl_kernel k_bc    = cl.mkkern("lbm_bc_list");
    cl_kernel k_bc_e  = cl.mkkern("lbm_bc_aa_even");
    cl_kernel k_bc_o  = cl.mkkern("lbm_bc_aa_odd");
    cl_kernel k_fan   = cl.mkkern("update_fans_gpu");
    cl_kernel k_hx    = cl.mkkern("update_hx_gpu");
    cl_kernel k_hxr   = cl.mkkern("hx_reduce_fast");
    cl_kernel k_hxf   = cl.mkkern("hx_finalize_fast");
    cl_kernel k_tmp   = cl.mkkern("temp_step");
    cl_kernel k_tbc   = cl.mkkern("temp_bc_list");
    cl_kernel k_trc   = cl.mkkern("trace_sample");

    const size_t th_N = cd.heat_on ? (size_t)cd.N : 1;
    const size_t pop_bytes = cfg.use_fp16 ? sizeof(uint16_t) : sizeof(float);
    std::vector<uint8_t> h_dw;
    cl_mem d_dw = nullptr;
    if (cfg.sgs_mode == 0) {
        h_dw = compute_wall_dist_q(cd.fl, cd.nx, cd.ny, cd.nz);
        d_dw = cl.mkbuf(cd.N, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, h_dw.data());
    } else {
        uint8_t z1 = 255;
        d_dw = cl.mkbuf(1, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, &z1);
    }

    cl_mem d_f[2] = {
        cl.mkbuf(pop_bytes * 19 * cd.P, CL_MEM_READ_WRITE),
        cfg.aa_pattern ? nullptr : cl.mkbuf(pop_bytes * 19 * cd.P, CL_MEM_READ_WRITE)
    };
    cl_mem d_fl = cl.mkbuf(cd.N, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, cd.fl.data());
    cl_mem d_zn = cl.mkbuf(cd.N, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, cd.zn.data());
    cl_mem d_hx = cl.mkbuf(th_N, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, cd.hx.data());
    cl_mem d_qs = cl.mkbuf(th_N * 4, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, cd.qs.data());
    cl_mem d_lm = cl.mkbuf(cd.N * 4, CL_MEM_READ_WRITE);
    cl_mem d_ux = cl.mkbuf(cd.N * 4, CL_MEM_READ_WRITE | CL_MEM_COPY_HOST_PTR, cd.h_ux.data());
    cl_mem d_uy = cl.mkbuf(cd.N * 4, CL_MEM_READ_WRITE | CL_MEM_COPY_HOST_PTR, cd.h_uy.data());
    cl_mem d_uz = cl.mkbuf(cd.N * 4, CL_MEM_READ_WRITE | CL_MEM_COPY_HOST_PTR, cd.h_uz.data());
    cl_mem d_rh = cl.mkbuf(cd.N * 4, CL_MEM_READ_WRITE);
    cl_mem d_nt = cl.mkbuf(cd.N * 4, CL_MEM_READ_WRITE);
    cl_mem d_T[2] = {
        cl.mkbuf(th_N * 4, CL_MEM_READ_WRITE | CL_MEM_COPY_HOST_PTR, cd.h_T.data()),
        cl.mkbuf(th_N * 4, CL_MEM_READ_WRITE | CL_MEM_COPY_HOST_PTR, cd.h_T.data())
    };

    std::vector<float> zeros(cd.N, 0.0f);
    cl_mem d_A[5];
    for (int i = 0; i < 4; i++) d_A[i] = cl.mkbuf(cd.N * 4, CL_MEM_READ_WRITE | CL_MEM_COPY_HOST_PTR, zeros.data());
    d_A[4] = cl.mkbuf(th_N * 4, CL_MEM_READ_WRITE | CL_MEM_COPY_HOST_PTR, zeros.data());

    cl_mem d_Z      = cl.mkbuf(sizeof(ZoneCPU) * 256, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, cd.Z.data());
    cl_mem d_FS     = cl.mkbuf(sizeof(FanSpecCL) * 32, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, cd.h_FS.data());
    cl_mem d_FD     = cl.mkbuf(sizeof(FanDynCL) * 32, CL_MEM_READ_WRITE | CL_MEM_COPY_HOST_PTR, cd.h_FD.data());
    cl_mem d_fq     = cl.mkbuf(sizeof(float) * 32, CL_MEM_READ_WRITE | CL_MEM_COPY_HOST_PTR, cd.h_fq);
    cl_mem d_fp     = cl.mkbuf(sizeof(float) * 32, CL_MEM_READ_WRITE | CL_MEM_COPY_HOST_PTR, cd.h_fp);
    cl_mem d_qacc   = cl.mkbuf(sizeof(float) * 32, CL_MEM_READ_WRITE | CL_MEM_COPY_HOST_PTR, cd.h_qacc);
    cl_mem d_foff   = cl.mkbuf(sizeof(cl_int) * 33, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, cd.fan_offsets.data());
    cl_mem d_fcel   = cl.mkbuf(sizeof(cl_long) * cd.fan_cells.size(), CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, cd.fan_cells.data());
    cl_mem d_hoff   = cl.mkbuf(sizeof(cl_int) * (HX_MAX + 1), CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, cd.hx_offsets.data());
    cl_mem d_hcel   = cl.mkbuf(sizeof(cl_long) * cd.hx_cells.size(), CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, cd.hx_cells.data());
    cl_mem d_hxW    = cl.mkbuf(sizeof(float) * HX_MAX, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, cd.hxW_f);
    cl_mem d_hxV    = cl.mkbuf(sizeof(float) * HX_MAX, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, cd.hxV_f);
    cl_mem d_hxT    = cl.mkbuf(sizeof(float) * HX_MAX, CL_MEM_READ_WRITE | CL_MEM_COPY_HOST_PTR, cd.h_hxT);
    cl_mem d_hxa    = cl.mkbuf(sizeof(float) * HX_MAX, CL_MEM_READ_WRITE | CL_MEM_COPY_HOST_PTR, cd.h_hxa);
    cl_mem d_hq     = cl.mkbuf(sizeof(float) * 32, CL_MEM_READ_WRITE | CL_MEM_COPY_HOST_PTR, cd.h_hq);
    cl_mem d_hf     = cl.mkbuf(sizeof(float) * 32, CL_MEM_READ_WRITE | CL_MEM_COPY_HOST_PTR, cd.h_hf);
    cl_mem d_hw     = cl.mkbuf(sizeof(float) * 192, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, cd.h_hw);
    cl_mem d_hua    = cl.mkbuf(sizeof(float) * HX_MAX, CL_MEM_READ_WRITE | CL_MEM_COPY_HOST_PTR, cd.h_hua);
    std::vector<float> z_hxp(HX_MAX * 32 * 3, 0.0f);
    cl_mem d_hxpart = cl.mkbuf(sizeof(float) * z_hxp.size(), CL_MEM_READ_WRITE | CL_MEM_COPY_HOST_PTR, z_hxp.data());
    cl_mem d_bcxyz  = cl.mkbuf(sizeof(cl_int) * cd.bc_xyz.size(), CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, cd.bc_xyz.data());
    const size_t n_bc_groups = rnd_up(std::max(1, (int)cd.n_bc), 256) / 256;
    std::vector<float> z_diag((cfg.diag_noatomic ? n_bc_groups : 1) * 4, 0.0f);
    cl_mem d_diag   = cl.mkbuf(sizeof(float) * z_diag.size(), CL_MEM_READ_WRITE | CL_MEM_COPY_HOST_PTR, z_diag.data());

    cl_mem d_poff = nullptr, d_pcel = nullptr, d_tacc = nullptr, d_tout = nullptr;
    if (cfg.trace_on) {
        std::vector<float> z_acc(std::max(1, (int)cd.t_ncols), 0.0f);
        std::vector<float> z_out((size_t)TRACE_MAX_WIN * std::max(1, (int)cd.t_ncols), 0.0f);
        d_poff = cl.mkbuf(sizeof(cl_int) * cd.p_off.size(), CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, cd.p_off.data());
        d_pcel = cl.mkbuf(sizeof(cl_long) * cd.p_cel.size(), CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, cd.p_cel.data());
        d_tacc = cl.mkbuf(sizeof(float) * z_acc.size(), CL_MEM_READ_WRITE | CL_MEM_COPY_HOST_PTR, z_acc.data());
        d_tout = cl.mkbuf(sizeof(float) * z_out.size(), CL_MEM_READ_WRITE | CL_MEM_COPY_HOST_PTR, z_out.data());
    }

    size_t wg_x = (cd.nx - 2 >= 48) ? 64 : 32;
    size_t wg_y = (wg_x == 64) ? 2 : 4;
    size_t wg_z = 1;
    if (cfg.has_wg_override) { wg_x = cfg.wg_x; wg_y = cfg.wg_y; wg_z = cfg.wg_z; }

    // Init fields & free temporary wall-distance buffer
    clSetKernelArg(k_init, 0, 4, &cd.nx); clSetKernelArg(k_init, 1, 4, &cd.ny); clSetKernelArg(k_init, 2, 4, &cd.nz);
    clSetKernelArg(k_init, 3, 8, &cd.P);  clSetKernelArg(k_init, 4, sizeof(cl_mem), &d_fl);
    clSetKernelArg(k_init, 5, sizeof(cl_mem), &d_dw); clSetKernelArg(k_init, 6, sizeof(cl_mem), &d_lm);
    clSetKernelArg(k_init, 7, sizeof(cl_mem), &d_f[0]);
    cl_mem d_f1_init = cfg.aa_pattern ? d_f[0] : d_f[1];
    clSetKernelArg(k_init, 8, sizeof(cl_mem), &d_f1_init);
    clSetKernelArg(k_init, 9, sizeof(cl_mem), &d_ux); clSetKernelArg(k_init, 10, sizeof(cl_mem), &d_uy);
    clSetKernelArg(k_init, 11, sizeof(cl_mem), &d_uz); clSetKernelArg(k_init, 12, sizeof(cl_mem), &d_rh);
    clSetKernelArg(k_init, 13, sizeof(cl_mem), &d_nt); clSetKernelArg(k_init, 14, 4, &cd.has_ini);
    clSetKernelArg(k_init, 15, 4, &cd.heat_on);
    clSetKernelArg(k_init, 16, sizeof(cl_mem), &d_zn);
    clSetKernelArg(k_init, 17, sizeof(cl_mem), &d_hx);
    clSetKernelArg(k_init, 18, sizeof(cl_mem), &d_qs);
    size_t g_all[3] = {rnd_up(cd.nx, wg_x), rnd_up(cd.ny, wg_y), rnd_up(cd.nz, wg_z)}, l_all[3] = {wg_x, wg_y, wg_z};
    cl_chk(clEnqueueNDRangeKernel(cl.q, k_init, 3, nullptr, g_all, l_all, 0, nullptr, nullptr), "init");
    clFinish(cl.q);
    cl.release_buf(d_dw);
    h_dw.clear(); h_dw.shrink_to_fit();

    // Bind static kernel arguments
    float t0f = (float)cd.tau0, cs18 = (float)(18.0 * sqrt(2.0) * cd.Cs * cd.Cs);
    float gbl = cd.heat_on ? (float)(cd.gb * cd.dt / cd.us) : 0.0f;
    float uin0 = (float)(cd.uin[0] / cd.us), uin1 = (float)(cd.uin[1] / cd.us), uin2 = (float)(cd.uin[2] / cd.us);
    float usf = (float)cd.us, dtf = (float)cd.dt, dxf = (float)cd.dx, rhof = (float)cd.rho0;
    float ml = (float)cd.msub, al0 = (float)(cd.nul / 0.71);
    float alpha_q = (float)(1.0 - pow(0.98, (double)cd.msub));

    clSetKernelArg(k_lbm, 0, 4, &cd.nx); clSetKernelArg(k_lbm, 1, 4, &cd.ny); clSetKernelArg(k_lbm, 2, 4, &cd.nz);
    clSetKernelArg(k_lbm, 3, 8, &cd.P);  clSetKernelArg(k_lbm, 4, 4, &t0f); clSetKernelArg(k_lbm, 5, 4, &cs18);
    clSetKernelArg(k_lbm, 6, 4, &gbl); clSetKernelArg(k_lbm, 7, 4, &cd.sponge);
    for (int i = 0; i < 6; i++) clSetKernelArg(k_lbm, 8 + i, 4, &cd.bc[i]);
    clSetKernelArg(k_lbm, 18, sizeof(cl_mem), &d_fl); clSetKernelArg(k_lbm, 19, sizeof(cl_mem), &d_zn);
    clSetKernelArg(k_lbm, 20, sizeof(cl_mem), &d_lm);
    clSetKernelArg(k_lbm, 22, sizeof(cl_mem), &d_Z);  clSetKernelArg(k_lbm, 23, sizeof(cl_mem), &d_FD);
    clSetKernelArg(k_lbm, 24, sizeof(cl_mem), &d_ux); clSetKernelArg(k_lbm, 25, sizeof(cl_mem), &d_uy);
    clSetKernelArg(k_lbm, 26, sizeof(cl_mem), &d_uz); clSetKernelArg(k_lbm, 27, sizeof(cl_mem), &d_rh);
    clSetKernelArg(k_lbm, 28, sizeof(cl_mem), &d_nt);
    for (int i = 0; i < 4; i++) clSetKernelArg(k_lbm, 29 + i, sizeof(cl_mem), &d_A[i]);

    for (cl_kernel kl : {k_lbm_e, k_lbm_o}) {
        clSetKernelArg(kl, 0, 4, &cd.nx); clSetKernelArg(kl, 1, 4, &cd.ny); clSetKernelArg(kl, 2, 4, &cd.nz);
        clSetKernelArg(kl, 3, 8, &cd.P);  clSetKernelArg(kl, 4, 4, &t0f); clSetKernelArg(kl, 5, 4, &cs18);
        clSetKernelArg(kl, 6, 4, &gbl); clSetKernelArg(kl, 7, 4, &cd.sponge);
        for (int i = 0; i < 6; i++) clSetKernelArg(kl, 8 + i, 4, &cd.bc[i]);
        clSetKernelArg(kl, 16, sizeof(cl_mem), &d_f[0]);
        clSetKernelArg(kl, 17, sizeof(cl_mem), &d_fl); clSetKernelArg(kl, 18, sizeof(cl_mem), &d_zn);
        clSetKernelArg(kl, 19, sizeof(cl_mem), &d_lm);
        clSetKernelArg(kl, 21, sizeof(cl_mem), &d_Z);  clSetKernelArg(kl, 22, sizeof(cl_mem), &d_FD);
        clSetKernelArg(kl, 23, sizeof(cl_mem), &d_ux); clSetKernelArg(kl, 24, sizeof(cl_mem), &d_uy);
        clSetKernelArg(kl, 25, sizeof(cl_mem), &d_uz); clSetKernelArg(kl, 26, sizeof(cl_mem), &d_rh);
        clSetKernelArg(kl, 27, sizeof(cl_mem), &d_nt);
        for (int i = 0; i < 4; i++) clSetKernelArg(kl, 28 + i, sizeof(cl_mem), &d_A[i]);
    }

    for (cl_kernel kb : {k_bc, k_bc_e}) {
        clSetKernelArg(kb, 0, 4, &cd.n_bc); clSetKernelArg(kb, 1, 4, &cd.nx); clSetKernelArg(kb, 2, 4, &cd.ny);
        clSetKernelArg(kb, 3, 4, &cd.nz);   clSetKernelArg(kb, 4, 8, &cd.P);
        for (int i = 0; i < 6; i++) clSetKernelArg(kb, 5 + i, 4, &cd.bc[i]);
        clSetKernelArg(kb, 11, 4, &uin0); clSetKernelArg(kb, 12, 4, &uin1); clSetKernelArg(kb, 13, 4, &uin2);
        clSetKernelArg(kb, 15, sizeof(cl_mem), &d_bcxyz);
        clSetKernelArg(kb, 16, sizeof(cl_mem), &d_f[0]);
        clSetKernelArg(kb, 17, sizeof(cl_mem), &d_fl);
        clSetKernelArg(kb, 18, sizeof(cl_mem), &d_ux); clSetKernelArg(kb, 19, sizeof(cl_mem), &d_uy);
        clSetKernelArg(kb, 20, sizeof(cl_mem), &d_uz); clSetKernelArg(kb, 21, sizeof(cl_mem), &d_rh);
        clSetKernelArg(kb, 22, sizeof(cl_mem), &d_nt);
    }
    clSetKernelArg(k_bc_o, 0, 4, &cd.n_bc); clSetKernelArg(k_bc_o, 1, 4, &cd.nx); clSetKernelArg(k_bc_o, 2, 4, &cd.ny);
    clSetKernelArg(k_bc_o, 3, 4, &cd.nz);   clSetKernelArg(k_bc_o, 4, 8, &cd.P);
    for (int i = 0; i < 6; i++) clSetKernelArg(k_bc_o, 5 + i, 4, &cd.bc[i]);
    clSetKernelArg(k_bc_o, 11, 4, &uin0); clSetKernelArg(k_bc_o, 12, 4, &uin1); clSetKernelArg(k_bc_o, 13, 4, &uin2);
    clSetKernelArg(k_bc_o, 15, sizeof(cl_mem), &d_bcxyz);
    clSetKernelArg(k_bc_o, 16, sizeof(cl_mem), &d_f[0]);
    clSetKernelArg(k_bc_o, 17, sizeof(cl_mem), &d_fl);
    clSetKernelArg(k_bc_o, 18, sizeof(cl_mem), &d_lm);
    clSetKernelArg(k_bc_o, 19, sizeof(cl_mem), &d_ux); clSetKernelArg(k_bc_o, 20, sizeof(cl_mem), &d_uy);
    clSetKernelArg(k_bc_o, 21, sizeof(cl_mem), &d_uz); clSetKernelArg(k_bc_o, 22, sizeof(cl_mem), &d_rh);
    clSetKernelArg(k_bc_o, 23, sizeof(cl_mem), &d_nt);

    clSetKernelArg(k_fan, 0, 4, &cd.nf); clSetKernelArg(k_fan, 1, 4, &usf); clSetKernelArg(k_fan, 2, 4, &dtf);
    clSetKernelArg(k_fan, 3, 4, &dxf);   clSetKernelArg(k_fan, 4, 4, &rhof); clSetKernelArg(k_fan, 5, 4, &alpha_q);
    clSetKernelArg(k_fan, 7, sizeof(cl_mem), &d_foff); clSetKernelArg(k_fan, 8, sizeof(cl_mem), &d_fcel);
    clSetKernelArg(k_fan, 9, sizeof(cl_mem), &d_FS);
    clSetKernelArg(k_fan, 10, sizeof(cl_mem), &d_ux); clSetKernelArg(k_fan, 11, sizeof(cl_mem), &d_uy);
    clSetKernelArg(k_fan, 12, sizeof(cl_mem), &d_uz);
    clSetKernelArg(k_fan, 13, sizeof(cl_mem), &d_fq); clSetKernelArg(k_fan, 14, sizeof(cl_mem), &d_fp);
    clSetKernelArg(k_fan, 15, sizeof(cl_mem), &d_qacc); clSetKernelArg(k_fan, 16, sizeof(cl_mem), &d_FD);

    clSetKernelArg(k_hx, 0, 4, &cd.nh); clSetKernelArg(k_hx, 1, 4, &dxf); clSetKernelArg(k_hx, 2, 4, &dtf);
    clSetKernelArg(k_hx, 3, 4, &ml);    clSetKernelArg(k_hx, 4, 4, &rhof);
    clSetKernelArg(k_hx, 6, sizeof(cl_mem), &d_hoff); clSetKernelArg(k_hx, 7, sizeof(cl_mem), &d_hcel);
    clSetKernelArg(k_hx, 8, sizeof(cl_mem), &d_hxW);  clSetKernelArg(k_hx, 9, sizeof(cl_mem), &d_hxV);
    clSetKernelArg(k_hx, 11, sizeof(cl_mem), &d_hxT); clSetKernelArg(k_hx, 12, sizeof(cl_mem), &d_hxa);
    clSetKernelArg(k_hx, 13, sizeof(cl_mem), &d_hq);  clSetKernelArg(k_hx, 14, sizeof(cl_mem), &d_hf);
    clSetKernelArg(k_hx, 15, sizeof(cl_mem), &d_hw);  clSetKernelArg(k_hx, 16, sizeof(cl_mem), &d_ux);
    clSetKernelArg(k_hx, 17, sizeof(cl_mem), &d_uy);  clSetKernelArg(k_hx, 18, sizeof(cl_mem), &d_uz);
    clSetKernelArg(k_hx, 19, sizeof(cl_mem), &d_hua);

    clSetKernelArg(k_hxr, 0, 4, &cd.nh);
    clSetKernelArg(k_hxr, 1, sizeof(cl_mem), &d_hoff); clSetKernelArg(k_hxr, 2, sizeof(cl_mem), &d_hcel);
    clSetKernelArg(k_hxr, 4, sizeof(cl_mem), &d_hw);
    clSetKernelArg(k_hxr, 5, sizeof(cl_mem), &d_ux); clSetKernelArg(k_hxr, 6, sizeof(cl_mem), &d_uy);
    clSetKernelArg(k_hxr, 7, sizeof(cl_mem), &d_uz); clSetKernelArg(k_hxr, 8, sizeof(cl_mem), &d_hxpart);

    clSetKernelArg(k_hxf, 0, 4, &cd.nh); clSetKernelArg(k_hxf, 1, 4, &dxf); clSetKernelArg(k_hxf, 2, 4, &dtf);
    clSetKernelArg(k_hxf, 3, 4, &ml);    clSetKernelArg(k_hxf, 4, 4, &rhof);
    clSetKernelArg(k_hxf, 6, sizeof(cl_mem), &d_hoff);
    clSetKernelArg(k_hxf, 7, sizeof(cl_mem), &d_hxW); clSetKernelArg(k_hxf, 8, sizeof(cl_mem), &d_hxV);
    clSetKernelArg(k_hxf, 9, sizeof(cl_mem), &d_hxpart);
    clSetKernelArg(k_hxf, 10, sizeof(cl_mem), &d_hxT); clSetKernelArg(k_hxf, 11, sizeof(cl_mem), &d_hxa);
    clSetKernelArg(k_hxf, 12, sizeof(cl_mem), &d_hq);  clSetKernelArg(k_hxf, 13, sizeof(cl_mem), &d_hf);
    clSetKernelArg(k_hxf, 14, sizeof(cl_mem), &d_hua);

    clSetKernelArg(k_tmp, 0, 4, &cd.nx); clSetKernelArg(k_tmp, 1, 4, &cd.ny); clSetKernelArg(k_tmp, 2, 4, &cd.nz);
    clSetKernelArg(k_tmp, 3, 4, &ml);    clSetKernelArg(k_tmp, 4, 4, &dtf);   clSetKernelArg(k_tmp, 5, 4, &al0);
    clSetKernelArg(k_tmp, 7, sizeof(cl_mem), &d_fl); clSetKernelArg(k_tmp, 8, sizeof(cl_mem), &d_hx);
    clSetKernelArg(k_tmp, 9, sizeof(cl_mem), &d_qs);
    clSetKernelArg(k_tmp, 10, sizeof(cl_mem), &d_ux); clSetKernelArg(k_tmp, 11, sizeof(cl_mem), &d_uy);
    clSetKernelArg(k_tmp, 12, sizeof(cl_mem), &d_uz); clSetKernelArg(k_tmp, 13, sizeof(cl_mem), &d_nt);
    clSetKernelArg(k_tmp, 16, sizeof(cl_mem), &d_hq); clSetKernelArg(k_tmp, 17, sizeof(cl_mem), &d_hf);
    clSetKernelArg(k_tmp, 18, sizeof(cl_mem), &d_A[4]); clSetKernelArg(k_tmp, 19, sizeof(cl_mem), &d_hw);
    clSetKernelArg(k_tmp, 20, sizeof(cl_mem), &d_rh); clSetKernelArg(k_tmp, 21, sizeof(cl_mem), &d_lm);

    clSetKernelArg(k_tbc, 0, 4, &cd.n_bc); clSetKernelArg(k_tbc, 1, 4, &cd.nx); clSetKernelArg(k_tbc, 2, 4, &cd.ny);
    clSetKernelArg(k_tbc, 3, 4, &cd.nz);
    for (int i = 0; i < 6; i++) clSetKernelArg(k_tbc, 4 + i, 4, &cd.bc[i]);
    clSetKernelArg(k_tbc, 11, sizeof(cl_mem), &d_bcxyz);
    clSetKernelArg(k_tbc, 12, sizeof(cl_mem), &d_fl);
    clSetKernelArg(k_tbc, 13, sizeof(cl_mem), &d_ux); clSetKernelArg(k_tbc, 14, sizeof(cl_mem), &d_uy);
    clSetKernelArg(k_tbc, 15, sizeof(cl_mem), &d_uz);
    clSetKernelArg(k_tbc, 17, sizeof(cl_mem), &d_A[4]);
    clSetKernelArg(k_tbc, 18, sizeof(cl_mem), &d_diag);
    clSetKernelArg(k_tbc, 19, sizeof(cl_mem), &d_rh);

    const cl_int t_max_win = TRACE_MAX_WIN;
    if (cfg.trace_on) {
        clSetKernelArg(k_trc, 0, 4, &cd.t_np); clSetKernelArg(k_trc, 1, 4, &cd.nf);
        clSetKernelArg(k_trc, 2, 4, &cd.trace_nh); clSetKernelArg(k_trc, 5, 4, &t_max_win);
        clSetKernelArg(k_trc, 7, 4, &cd.t_ncols);
        clSetKernelArg(k_trc, 8, sizeof(cl_mem), &d_poff); clSetKernelArg(k_trc, 9, sizeof(cl_mem), &d_pcel);
        clSetKernelArg(k_trc, 11, sizeof(cl_mem), &d_fq);  clSetKernelArg(k_trc, 12, sizeof(cl_mem), &d_hxT);
        clSetKernelArg(k_trc, 13, sizeof(cl_mem), &d_tacc); clSetKernelArg(k_trc, 14, sizeof(cl_mem), &d_tout);
    }

    size_t g_in[3] = {rnd_up(cd.nx - 2, wg_x), rnd_up(cd.ny - 2, wg_y), rnd_up(cd.nz - 2, wg_z)}, l_in[3] = {wg_x, wg_y, wg_z};
    size_t g_bc = rnd_up(std::max(1, (int)cd.n_bc), 256), l_bc = 256;
    size_t g_fan = (size_t)std::max(1, (int)cd.nf) * 256, l_fan = 256;
    size_t g_hx  = (size_t)std::max(1, (int)cd.nh) * 256, l_hx  = 256;
    size_t g_trc = (size_t)(cd.t_np + 1) * 256, l_trc = 256;

    std::vector<TraceWinMeta> trc_meta;
    long t_next_samp = 0, t_next_win_end = cd.t_win_steps;
    int t_win_idx = 0, t_samp_in_win = 0;
    long nav = 0, qn = 0, hn = 0, hxn = 0, trace_calls = 0;
    int cur_T = 0;

    GpuProfiler prof(cfg.prof_on);
    LogFileGuard log_guard(out_fn);
    auto t_start = std::chrono::steady_clock::now();

    long prof_stride = std::max(1L, steps / 2000L);
    if ((prof_stride & 1L) == 0L) prof_stride++; // odd stride samples even & odd AA-pattern steps 50/50

    for (long t = 0; t < steps; t++) {
        int s_idx = (int)(t & 1L), d_idx = 1 - s_idx;
        cl_int mac = ((t % cd.msub) == 0) ? 1 : 0;
        cl_int do_avg = (mac && t >= as) ? 1 : 0;
        bool sample_p = cfg.prof_on && ((t % prof_stride) == 0);
        cl_event ev = nullptr;

        if (cfg.aa_pattern) {
            cl_kernel kl = (s_idx == 0) ? k_lbm_e : k_lbm_o;
            clSetKernelArg(kl, 14, 4, &mac);
            clSetKernelArg(kl, 15, 4, &do_avg);
            clSetKernelArg(kl, 20, sizeof(cl_mem), &d_T[cur_T]);
            cl_chk(clEnqueueNDRangeKernel(cl.q, kl, 3, nullptr, g_in, l_in, 0, nullptr, sample_p ? &ev : nullptr), "lbm_aa");
            if (sample_p) prof.push(0, ev);
            if (cd.n_bc > 0) {
                cl_kernel kb = (s_idx == 0) ? k_bc_e : k_bc_o;
                clSetKernelArg(kb, 14, 4, &mac);
                cl_chk(clEnqueueNDRangeKernel(cl.q, kb, 1, nullptr, &g_bc, &l_bc, 0, nullptr, sample_p ? &ev : nullptr), "bc_aa");
                if (sample_p) prof.push(1, ev);
            }
        } else {
            clSetKernelArg(k_lbm, 14, 4, &mac);
            clSetKernelArg(k_lbm, 15, 4, &do_avg);
            clSetKernelArg(k_lbm, 16, sizeof(cl_mem), &d_f[s_idx]);
            clSetKernelArg(k_lbm, 17, sizeof(cl_mem), &d_f[d_idx]);
            clSetKernelArg(k_lbm, 21, sizeof(cl_mem), &d_T[cur_T]);
            cl_chk(clEnqueueNDRangeKernel(cl.q, k_lbm, 3, nullptr, g_in, l_in, 0, nullptr, sample_p ? &ev : nullptr), "lbm");
            if (sample_p) prof.push(0, ev);
            if (cd.n_bc > 0) {
                clSetKernelArg(k_bc, 14, 4, &mac);
                clSetKernelArg(k_bc, 16, sizeof(cl_mem), &d_f[d_idx]);
                cl_chk(clEnqueueNDRangeKernel(cl.q, k_bc, 1, nullptr, &g_bc, &l_bc, 0, nullptr, sample_p ? &ev : nullptr), "bc");
                if (sample_p) prof.push(1, ev);
            }
        }

        if (mac) {
            if (cd.nf > 0) {
                clSetKernelArg(k_fan, 6, 4, &do_avg);
                cl_chk(clEnqueueNDRangeKernel(cl.q, k_fan, 1, nullptr, &g_fan, &l_fan, 0, nullptr, sample_p ? &ev : nullptr), "fan");
                if (sample_p) prof.push(2, ev);
                if (do_avg) qn++;
            }
            if (cd.heat_on) {
                if (cd.nh > 0) {
                    if (cfg.hx_fast) {
                        size_t g_hxr = (size_t)cd.nh * 32 * 256, g_hxf = rnd_up(cd.nh, 32), l_hxf = 32;
                        clSetKernelArg(k_hxr, 3, sizeof(cl_mem), &d_T[cur_T]);
                        cl_chk(clEnqueueNDRangeKernel(cl.q, k_hxr, 1, nullptr, &g_hxr, &l_hx, 0, nullptr, sample_p ? &ev : nullptr), "hxr");
                        if (sample_p) prof.push(3, ev);
                        clSetKernelArg(k_hxf, 5, 4, &do_avg);
                        cl_chk(clEnqueueNDRangeKernel(cl.q, k_hxf, 1, nullptr, &g_hxf, &l_hxf, 0, nullptr, sample_p ? &ev : nullptr), "hxf");
                        if (sample_p) prof.push(4, ev);
                    } else {
                        clSetKernelArg(k_hx, 5, 4, &do_avg);
                        clSetKernelArg(k_hx, 10, sizeof(cl_mem), &d_T[cur_T]);
                        cl_chk(clEnqueueNDRangeKernel(cl.q, k_hx, 1, nullptr, &g_hx, &l_hx, 0, nullptr, sample_p ? &ev : nullptr), "hx");
                        if (sample_p) prof.push(3, ev);
                    }
                    if (do_avg) hxn++;
                }
                int next_T = 1 - cur_T;
                clSetKernelArg(k_tmp, 6, 4, &do_avg);
                clSetKernelArg(k_tmp, 14, sizeof(cl_mem), &d_T[cur_T]);
                clSetKernelArg(k_tmp, 15, sizeof(cl_mem), &d_T[next_T]);
                cl_chk(clEnqueueNDRangeKernel(cl.q, k_tmp, 3, nullptr, g_in, l_in, 0, nullptr, sample_p ? &ev : nullptr), "tmp");
                if (sample_p) prof.push(5, ev);
                cur_T = next_T;

                if (cd.n_bc > 0) {
                    clSetKernelArg(k_tbc, 10, 4, &do_avg);
                    clSetKernelArg(k_tbc, 16, sizeof(cl_mem), &d_T[cur_T]);
                    cl_chk(clEnqueueNDRangeKernel(cl.q, k_tbc, 1, nullptr, &g_bc, &l_bc, 0, nullptr, sample_p ? &ev : nullptr), "tbc");
                    if (sample_p) prof.push(6, ev);
                }
                if (do_avg) hn++;
            }
            if (do_avg) nav++;
            if (cfg.trace_on && t_win_idx < t_max_win && (t >= t_next_samp || t + cd.msub >= steps)) {
                t_samp_in_win++;
                cl_int flush_w = (t + cd.t_sample_every >= t_next_win_end || t + cd.msub >= steps) ? 1 : 0;
                clSetKernelArg(k_trc, 3, 4, &t_win_idx); clSetKernelArg(k_trc, 4, 4, &flush_w);
                clSetKernelArg(k_trc, 6, 4, &t_samp_in_win); clSetKernelArg(k_trc, 10, sizeof(cl_mem), &d_T[cur_T]);
                cl_chk(clEnqueueNDRangeKernel(cl.q, k_trc, 1, nullptr, &g_trc, &l_trc, 0, nullptr, sample_p ? &ev : nullptr), "trace");
                if (sample_p) prof.push(7, ev);
                trace_calls++;
                if (flush_w) {
                    trc_meta.push_back({t, t * cd.dt, t_samp_in_win});
                    t_win_idx++; t_samp_in_win = 0; t_next_win_end = (long)(t_win_idx + 1) * cd.t_win_steps;
                }
                t_next_samp = t + cd.t_sample_every;
            }
        }

        if (cfg.throttle_ms > 0 && (t % 200 == 0)) {
            clFinish(cl.q);
            std::this_thread::sleep_for(std::chrono::milliseconds(cfg.throttle_ms));
        }

        if (cfg.log_steps > 0 && t > 0 && (t % cfg.log_steps == 0)) {
            clFinish(cl.q);
            prof.drain();
            clEnqueueReadBuffer(cl.q, d_fq, CL_TRUE, 0, sizeof(float) * 32, cd.h_fq, 0, nullptr, nullptr);
            if (cd.heat_on && cd.nh > 0) clEnqueueReadBuffer(cl.q, d_hxT, CL_TRUE, 0, sizeof(float) * HX_MAX, cd.h_hxT, 0, nullptr, nullptr);
            if (log_guard.fp) {
                fprintf(log_guard.fp, "%ld %.4f", t, t * cd.dt);
                for (int k = 0; k < cd.nf; k++) fprintf(log_guard.fp, " %.6f", cd.h_fq[k]);
                for (int i = 0; i < cd.nh; i++) fprintf(log_guard.fp, " H%.2f", cd.h_hxT[i]);
                fprintf(log_guard.fp, "\n");
                fflush(log_guard.fp);
            }
            float chk = 0.0f;
            for (int k = 0; k < cd.nf; k++) chk += cd.h_fq[k];
            for (int i = 0; i < cd.nh; i++) chk += cd.h_hxT[i];
            if (!std::isfinite(chk)) { fprintf(stderr, "diverged at step %ld\n", t); return 2; }
        }
    }
    clFinish(cl.q);
    prof.drain();

    float diag_h[4] = {0};
    if (cd.heat_on) {
        clEnqueueReadBuffer(cl.q, d_diag, CL_TRUE, 0, sizeof(float) * z_diag.size(), z_diag.data(), 0, nullptr, nullptr);
        if (cfg.diag_noatomic) {
            double s0 = 0.0, s1 = 0.0, s2 = 0.0;
            for (size_t g = 0; g < n_bc_groups; g++) {
                s0 += (double)z_diag[g * 4 + 0];
                s1 += (double)z_diag[g * 4 + 1];
                s2 += (double)z_diag[g * 4 + 2];
            }
            diag_h[0] = (float)s0; diag_h[1] = (float)s1; diag_h[2] = (float)s2;
        } else {
            for (int k = 0; k < 4; k++) diag_h[k] = z_diag[k];
        }
    }
    clEnqueueReadBuffer(cl.q, d_fq, CL_TRUE, 0, sizeof(float) * 32, cd.h_fq, 0, nullptr, nullptr);
    clEnqueueReadBuffer(cl.q, d_fp, CL_TRUE, 0, sizeof(float) * 32, cd.h_fp, 0, nullptr, nullptr);
    clEnqueueReadBuffer(cl.q, d_qacc, CL_TRUE, 0, sizeof(float) * 32, cd.h_qacc, 0, nullptr, nullptr);
    if (cd.heat_on && cd.nh > 0) {
        clEnqueueReadBuffer(cl.q, d_hxT, CL_TRUE, 0, sizeof(float) * HX_MAX, cd.h_hxT, 0, nullptr, nullptr);
        clEnqueueReadBuffer(cl.q, d_hxa, CL_TRUE, 0, sizeof(float) * HX_MAX, cd.h_hxa, 0, nullptr, nullptr);
        clEnqueueReadBuffer(cl.q, d_hua, CL_TRUE, 0, sizeof(float) * HX_MAX, cd.h_hua, 0, nullptr, nullptr);
    }

    float end_chk = diag_h[0] + diag_h[1] + diag_h[2];
    for (int k = 0; k < cd.nf; k++) end_chk += cd.h_fq[k];
    for (int i = 0; i < cd.nh; i++) end_chk += cd.h_hxT[i];
    if (!std::isfinite(end_chk)) { fprintf(stderr, "diverged at step %ld\n", steps); return 2; }

    write_trace_csv(cl.q, d_tout, cfg, cd, trc_meta);
    LesIqStats les = compute_les_iq(cl.q, d_nt, cd);

    double el = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count();
    double S3 = cd.us * cd.dx * cd.dx * cd.rho0 * 1006.0;
    printf("[GPU: %s%s] %ld steps %.2fs %.1f MLUPS t=%.3fs nav=%ld\n",
           cl.dname, cfg.use_fp16 ? " FP16" : "", steps, el, (double)steps * (double)cd.N / el / 1e6, (double)steps * cd.dt, nav);
    if (hn > 0) {
        printf("heat out %.1f W  volume in %.5f out %.5f m3/s\n",
               diag_h[0] / hn * S3, diag_h[2] / hn * cd.us * cd.dx * cd.dx, diag_h[1] / hn * cd.us * cd.dx * cd.dx);
    }
    for (int k = 0; k < cd.nf; k++) {
        printf("fan %2d Q %6.2f m3/h (avg %6.2f) dP %6.2f Pa\n",
               k, cd.h_fq[k] * 3600.0, qn ? cd.h_qacc[k] / qn * 3600.0 : 0.0, cd.h_fp[k]);
    }
    for (int i = 0; i < cd.nh; i++) {
        printf("hx %d T %.3f avg %.3f UA %.2f W/K\n", i, cd.h_hxT[i], hxn ? cd.h_hxa[i] / hxn : 0.0, hxn ? cd.h_hua[i] / hxn : 0.0);
    }
    if (les.valid) {
        printf("les_iq nu_t_ratio_mean=%.3f nu_t_ratio_p90=%.3f iq_mean=%.4f iq_p10=%.4f\n",
               les.nutr_mean, les.nutr_p90, les.iq_mean, les.iq_p10);
    }
    prof.print_summary(steps, cd.msub, trace_calls);

    if (!write_output_binary(out_fn, cl.q, cd, nav, qn, hn, hxn, cur_T, diag_h, d_A, d_ux, d_uy, d_uz, d_rh, d_T)) {
        return 1;
    }
    return 0;
}
