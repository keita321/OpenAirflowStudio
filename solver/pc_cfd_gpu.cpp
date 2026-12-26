// Zero-Sync Ultra-Fast OpenCL Thermal-Fluid LBM Solver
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
struct FanDynCL {
    float c0, c1, c2, pad0;
    float n0, n1, n2, pad1;
    float zf, zs;
    cl_int sgn, pad2;
};

// hx[] codes: 0 = none, 1..24 = heat exchanger, WALL0..WALL0+2 = cell with 1..3 faces on a case wall
static const int HX_MAX = 24, WALL0_V1 = 9, WALL0_V2 = 25;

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

// Exact O(N) 3D Squared Euclidean Distance Transform (Felzenszwalb-Huttenlocher 2012)
// Computes exact wall distance (cells to nearest fl==1 solid) quantized to 0.125-cell steps (0..255).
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

    // Pass 1: X
    for (int z = 0; z < nz; z++) {
        for (int y = 0; y < ny; y++) {
            cl_long base = y * sy + z * sz;
            edt1d(&dist[base], dbuf.data(), nx, vbuf.data(), zbuf.data());
            memcpy(&dist[base], dbuf.data(), sizeof(float) * nx);
        }
    }
    // Pass 2: Y
    for (int z = 0; z < nz; z++) {
        for (int x = 0; x < nx; x++) {
            cl_long base = x + z * sz;
            for (int y = 0; y < ny; y++) fbuf[y] = dist[base + y * sy];
            edt1d(fbuf.data(), dbuf.data(), ny, vbuf.data(), zbuf.data());
            for (int y = 0; y < ny; y++) dist[base + y * sy] = dbuf[y];
        }
    }
    // Pass 3: Z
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

int main(int ac, char** av) {
    cl_load();
    if (ac < 5) {
        fprintf(stderr, "Usage: pc_cfd_gpu case.bin out.bin steps avgstart [ini.bin|-]\n");
        return 1;
    }
    const char* case_fn = av[1];
    const char* out_fn  = av[2];
    long steps = atol(av[3]);
    long as    = atol(av[4]);
    const char* ini_fn  = (ac > 5 && av[5][0] != '-') ? av[5] : nullptr;

    FILE* h = fopen(case_fn, "rb");
    if (!h) { fprintf(stderr, "cannot open %s\n", case_fn); return 1; }
    int hd[16]; double hr[16];
    rd(hd, sizeof(hd), h); rd(hr, sizeof(hr), h);
    cl_int nx = hd[0], ny = hd[1], nz = hd[2], nf = hd[3];
    cl_int bc[6]; for (int i = 0; i < 6; i++) bc[i] = hd[4 + i];
    cl_int msub = hd[10], sponge = hd[11], nh = hd[12];
    double dx = hr[0], us = hr[1], nu = hr[2], Cs = hr[3], gb = hr[4], rho0 = hr[5];
    double uin[3] = {hr[6], hr[7], hr[8]};
    int heat_on = (hr[9] > 0.0) ? 1 : 0;
    int fmt = hd[13];              // 0 = legacy, 1 = 8 HX slots, 2 = 24 HX slots
    int file_hmax = (fmt >= 2) ? 24 : 8;
    int wall0 = (fmt >= 2) ? WALL0_V2 : WALL0_V1;
    double wall_U = hr[10];        // W/(m2 K), case panel to room
    if (nf > 32 || nh > file_hmax) { fprintf(stderr, "too many fans (%d/32) or heat exchangers (%d/%d)\n", nf, nh, file_hmax); return 1; }

    double dt = dx / us;
    cl_long N = (cl_long)nx * ny * nz;
    cl_long P = (N + 63LL) & ~63LL;
    double nul = nu * dt / (dx * dx);
    double tau0 = 3.0 * nul + 0.5;

    std::vector<ZoneCPU> Z(256);
    std::vector<FanCPU> F(32);
    std::vector<uint8_t> fl(N), zn(N), hx(heat_on ? N : 1, 0);
    std::vector<float> qs(heat_on ? N : 1, 0.0f);
    double hxW_d[HX_MAX] = {0}, hxV_d[HX_MAX] = {0}, hxU_d[HX_MAX] = {0}, hxM_d[HX_MAX] = {0};

    rd(Z.data(), sizeof(ZoneCPU) * 256, h);
    rd(F.data(), sizeof(FanCPU) * 32, h);
    rd(fl.data(), N, h);
    rd(zn.data(), N, h);
    if (heat_on) {
        rd(qs.data(), N * sizeof(float), h);
    } else {
        fseek(h, (long)(N * sizeof(float)), SEEK_CUR);
    }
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
    float fan_pq[32][9] = {{0}};
    cl_int fan_use_pq[32] = {0};
    if (fmt >= 3) {
        rd(fan_pq, sizeof(fan_pq), h);
        rd(fan_use_pq, sizeof(fan_use_pq), h);
    }
    fclose(h);

    // Build compact cell lists for fans, heat exchangers, and outer shell BCs!
    std::vector<std::vector<cl_long>> fan_lists(std::max(1, (int)nf));
    std::vector<std::vector<cl_long>> hx_lists(std::max(1, (int)nh));
    for (cl_long c = 0; c < N; c++) {
        if (!fl[c] && zn[c] && Z[zn[c]].fan >= 0) fan_lists[Z[zn[c]].fan].push_back(c);
        if (heat_on && hx[c] > 0 && hx[c] <= nh) hx_lists[hx[c] - 1].push_back(c);
    }
    std::vector<cl_int> fan_offsets(33, 0);
    std::vector<cl_long> fan_cells;
    for (int k = 0; k < nf; k++) {
        fan_offsets[k] = (cl_int)fan_cells.size();
        fan_cells.insert(fan_cells.end(), fan_lists[k].begin(), fan_lists[k].end());
    }
    fan_offsets[nf] = (cl_int)fan_cells.size();
    if (fan_cells.empty()) fan_cells.push_back(0);

    std::vector<cl_int> hx_offsets(HX_MAX + 1, 0);
    std::vector<cl_long> hx_cells;
    for (int i = 0; i < nh; i++) {
        hx_offsets[i] = (cl_int)hx_cells.size();
        hx_cells.insert(hx_cells.end(), hx_lists[i].begin(), hx_lists[i].end());
    }
    hx_offsets[nh] = (cl_int)hx_cells.size();
    if (hx_cells.empty()) hx_cells.push_back(0);

    std::vector<cl_int> bc_xyz;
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
    cl_int n_bc = (cl_int)(bc_xyz.size() / 3);

    // Initial conditions
    std::vector<float> h_ux(N, 0.f), h_uy(N, 0.f), h_uz(N, 0.f), h_T(heat_on ? N : 1, 0.f);
    double fq_d[32] = {0};
    for (int k = 0; k < nf; k++) fq_d[k] = fmin(F[k].Qmax * 0.6, 1.5 * F[k].A);
    cl_int has_ini = 0;
    if (ini_fn) {
        FILE* g = fopen(ini_fn, "rb");
        if (g) {
            rd(h_ux.data(), N * 4, g); rd(h_uy.data(), N * 4, g); rd(h_uz.data(), N * 4, g);
            if (heat_on) rd(h_T.data(), N * 4, g); else fseek(g, (long)(N * 4), SEEK_CUR);
            rd(fq_d, sizeof(fq_d), g);
            fclose(g);
            has_ini = 1;
        }
    }

    std::vector<FanSpecCL> h_FS(32);
    std::vector<FanDynCL>  h_FD(32);
    float h_fq[32] = {0}, h_fp[32] = {0}, h_qacc[32] = {0};
    for (int k = 0; k < nf; k++) {
        h_FS[k] = {(float)F[k].Qmax, (float)F[k].Pmax, (float)F[k].a, (float)F[k].kex,
                   (float)F[k].A, (float)F[k].L, (float)F[k].om, (float)F[k].eta,
                   (float)F[k].c[0], (float)F[k].c[1], (float)F[k].c[2], 0.f,
                   (float)F[k].n[0], (float)F[k].n[1], (float)F[k].n[2], 0.f,
                   F[k].sgn, (cl_int)fan_lists[k].size(), fan_use_pq[k], 0, {0}};
        for (int j = 0; j < 9; j++) h_FS[k].pq[j] = fan_pq[k][j];
        h_fq[k] = (float)fq_d[k];
        double qv = fq_d[k] / F[k].Qmax;
        double p = eval_fan_pq_host(h_FS[k], qv);
        double v = fq_d[k] / F[k].A;
        double p_aero = fmax(p, 0.0) + 0.5 * rho0 * v * v;
        p += F[k].kex * 0.5 * rho0 * v * fabs(v);
        double acc = p / rho0 / F[k].L;
        h_fp[k] = (float)p;
        h_FD[k] = {(float)F[k].c[0], (float)F[k].c[1], (float)F[k].c[2], 0.f,
                   (float)F[k].n[0], (float)F[k].n[1], (float)F[k].n[2], 0.f,
                   (float)(acc * dt / us),
                   (float)(F[k].eta > 0.0 ? p_aero / rho0 / F[k].L * fmax(v, 0.0) / (F[k].eta * F[k].om) * dt / us / dx : 0.0),
                   F[k].sgn, 0};
    }
    float hxW_f[HX_MAX] = {0}, hxV_f[HX_MAX] = {0}, h_hxT[HX_MAX] = {0}, h_hxa[HX_MAX] = {0};
    float h_hq[32] = {0}, h_hf[32] = {0}, h_hw[64] = {0}, h_hua[HX_MAX] = {0};
    for (int i = 0; i < nh; i++) { h_hw[2 * (i + 1)] = (float)(hxU_d[i] / us); h_hw[2 * (i + 1) + 1] = (float)hxM_d[i]; }
    for (int k = 1; k <= 3; k++) h_hq[wall0 + k - 1] = (float)(k * wall_U / dx / (rho0 * 1006.0) * dt * msub);
    for (int i = 0; i < nh; i++) { hxW_f[i] = (float)hxW_d[i]; hxV_f[i] = (float)hxV_d[i]; }

    // OpenCL setup. Default: NVIDIA, then any discrete GPU, then an integrated one.
    const char* want = getenv("OAF_DEVICE");
    if (want && !*want) want = nullptr;
    auto lower = [](std::string t) { for (char& ch : t) if (ch >= 'A' && ch <= 'Z') ch += 32; return t; };
    cl_uint nplat = 0;
    cl_chk(clGetPlatformIDs(0, nullptr, &nplat), "clGetPlatformIDs");
    std::vector<cl_platform_id> plats(nplat);
    cl_chk(clGetPlatformIDs(nplat, plats.data(), nullptr), "clGetPlatformIDs2");
    cl_device_id dev = nullptr;
    char dname[256] = {0};
    int best = 0;
    std::string found;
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
            if (want) score = lower(std::string(nm) + " " + pname).find(lower(want)) != std::string::npos ? score + 1 : 0;
            if (score > best) { best = score; dev = d; memcpy(dname, nm, sizeof(dname)); }
        }
    }
    if (!dev) {
        fprintf(stderr, "No %s found. OpenCL devices:\n%s", want ? "device matching OAF_DEVICE" : "GPU", found.c_str());
        return 1;
    }

    cl_int err = 0;
    cl_context ctx = clCreateContext(nullptr, 1, &dev, nullptr, nullptr, &err); cl_chk(err, "ctx");
    cl_command_queue q = clCreateCommandQueue(ctx, dev, 0, &err); cl_chk(err, "queue");

    // Kernel lookup: prefer ../lbm_kernel.cl (single source of truth when running from solver/bin/)
    // and fall back to <exe_dir>/lbm_kernel.cl for standalone deployment.
    std::string exe_path = av[0];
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
    if (ksrc.empty()) { fprintf(stderr, "cannot read lbm_kernel.cl (checked ../ and %s)\n", base_dir.c_str()); return 1; }
    const char* kptr = ksrc.c_str(); size_t klen = ksrc.size();
    cl_program prog = clCreateProgramWithSource(ctx, 1, &kptr, &klen, &err); cl_chk(err, "prog");
    const char* fp16_env = getenv("OAF_FP16");
    bool use_fp16 = (fp16_env && (fp16_env[0] == '1' || fp16_env[0] == 'y' || fp16_env[0] == 'Y'));
    std::string build_opts = "-cl-fast-relaxed-math -cl-mad-enable";
    if (use_fp16) build_opts += " -DOAF_FP16";
    err = clBuildProgram(prog, 1, &dev, build_opts.c_str(), nullptr, nullptr);
    if (err != CL_SUCCESS) {
        size_t lsz = 0; clGetProgramBuildInfo(prog, dev, CL_PROGRAM_BUILD_LOG, 0, nullptr, &lsz);
        std::string log(lsz, '\0'); clGetProgramBuildInfo(prog, dev, CL_PROGRAM_BUILD_LOG, lsz, &log[0], nullptr);
        fprintf(stderr, "Build failed:\n%s\n", log.c_str());
        return 1;
    }

    cl_kernel k_init = clCreateKernel(prog, "init_fields", &err);     cl_chk(err, "k_init");
    cl_kernel k_lbm  = clCreateKernel(prog, "lbm_step", &err);        cl_chk(err, "k_lbm");
    cl_kernel k_bc   = clCreateKernel(prog, "lbm_bc_list", &err);     cl_chk(err, "k_bc");
    cl_kernel k_fan  = clCreateKernel(prog, "update_fans_gpu", &err); cl_chk(err, "k_fan");
    cl_kernel k_hx   = clCreateKernel(prog, "update_hx_gpu", &err);   cl_chk(err, "k_hx");
    cl_kernel k_tmp  = clCreateKernel(prog, "temp_step", &err);       cl_chk(err, "k_tmp");
    cl_kernel k_tbc  = clCreateKernel(prog, "temp_bc_list", &err);    cl_chk(err, "k_tbc");

    auto mkbuf = [&](size_t sz, cl_mem_flags flags, void* ptr = nullptr) {
        cl_mem m = clCreateBuffer(ctx, flags, sz, ptr, &err); cl_chk(err, "mkbuf"); return m;
    };
    size_t th_N = heat_on ? (size_t)N : 1;
    size_t pop_bytes = use_fp16 ? sizeof(uint16_t) : sizeof(float);
    std::vector<uint8_t> h_dw = compute_wall_dist_q(fl, nx, ny, nz);
    cl_mem d_f[2] = { mkbuf(pop_bytes * 19 * P, CL_MEM_READ_WRITE), mkbuf(pop_bytes * 19 * P, CL_MEM_READ_WRITE) };
    cl_mem d_fl = mkbuf(N, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, fl.data());
    cl_mem d_dw = mkbuf(N, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, h_dw.data());
    cl_mem d_zn = mkbuf(N, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, zn.data());
    cl_mem d_hx = mkbuf(th_N, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, hx.data());
    cl_mem d_qs = mkbuf(th_N * 4, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, qs.data());
    cl_mem d_lm = mkbuf(N * 4, CL_MEM_READ_WRITE);
    cl_mem d_ux = mkbuf(N * 4, CL_MEM_READ_WRITE | CL_MEM_COPY_HOST_PTR, h_ux.data());
    cl_mem d_uy = mkbuf(N * 4, CL_MEM_READ_WRITE | CL_MEM_COPY_HOST_PTR, h_uy.data());
    cl_mem d_uz = mkbuf(N * 4, CL_MEM_READ_WRITE | CL_MEM_COPY_HOST_PTR, h_uz.data());
    cl_mem d_rh = mkbuf(N * 4, CL_MEM_READ_WRITE);
    cl_mem d_nt = mkbuf(N * 4, CL_MEM_READ_WRITE);
    cl_mem d_T[2] = {
        mkbuf(th_N * 4, CL_MEM_READ_WRITE | CL_MEM_COPY_HOST_PTR, h_T.data()),
        mkbuf(th_N * 4, CL_MEM_READ_WRITE | CL_MEM_COPY_HOST_PTR, h_T.data())
    };

    std::vector<float> zeros(N, 0.0f);
    cl_mem d_A[5];
    for (int i = 0; i < 4; i++) d_A[i] = mkbuf(N * 4, CL_MEM_READ_WRITE | CL_MEM_COPY_HOST_PTR, zeros.data());
    d_A[4] = mkbuf(th_N * 4, CL_MEM_READ_WRITE | CL_MEM_COPY_HOST_PTR, zeros.data());

    cl_mem d_Z     = mkbuf(sizeof(ZoneCPU) * 256, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, Z.data());
    cl_mem d_FS    = mkbuf(sizeof(FanSpecCL) * 32, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, h_FS.data());
    cl_mem d_FD    = mkbuf(sizeof(FanDynCL) * 32, CL_MEM_READ_WRITE | CL_MEM_COPY_HOST_PTR, h_FD.data());
    cl_mem d_fq    = mkbuf(sizeof(float) * 32, CL_MEM_READ_WRITE | CL_MEM_COPY_HOST_PTR, h_fq);
    cl_mem d_fp    = mkbuf(sizeof(float) * 32, CL_MEM_READ_WRITE | CL_MEM_COPY_HOST_PTR, h_fp);
    cl_mem d_qacc  = mkbuf(sizeof(float) * 32, CL_MEM_READ_WRITE | CL_MEM_COPY_HOST_PTR, h_qacc);
    cl_mem d_foff  = mkbuf(sizeof(cl_int) * 33, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, fan_offsets.data());
    cl_mem d_fcel  = mkbuf(sizeof(cl_long) * fan_cells.size(), CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, fan_cells.data());
    cl_mem d_hoff  = mkbuf(sizeof(cl_int) * (HX_MAX + 1), CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, hx_offsets.data());
    cl_mem d_hcel  = mkbuf(sizeof(cl_long) * hx_cells.size(), CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, hx_cells.data());
    cl_mem d_hxW   = mkbuf(sizeof(float) * HX_MAX, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, hxW_f);
    cl_mem d_hxV   = mkbuf(sizeof(float) * HX_MAX, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, hxV_f);
    cl_mem d_hxT   = mkbuf(sizeof(float) * HX_MAX, CL_MEM_READ_WRITE | CL_MEM_COPY_HOST_PTR, h_hxT);
    cl_mem d_hxa   = mkbuf(sizeof(float) * HX_MAX, CL_MEM_READ_WRITE | CL_MEM_COPY_HOST_PTR, h_hxa);
    cl_mem d_hq    = mkbuf(sizeof(float) * 32, CL_MEM_READ_WRITE | CL_MEM_COPY_HOST_PTR, h_hq);
    cl_mem d_hf    = mkbuf(sizeof(float) * 32, CL_MEM_READ_WRITE | CL_MEM_COPY_HOST_PTR, h_hf);
    cl_mem d_hw    = mkbuf(sizeof(float) * 64, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, h_hw);
    cl_mem d_hua   = mkbuf(sizeof(float) * HX_MAX, CL_MEM_READ_WRITE | CL_MEM_COPY_HOST_PTR, h_hua);
    cl_mem d_bcxyz = mkbuf(sizeof(cl_int) * bc_xyz.size(), CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, bc_xyz.data());
    float z4[4] = {0};
    cl_mem d_diag  = mkbuf(sizeof(float) * 4, CL_MEM_READ_WRITE | CL_MEM_COPY_HOST_PTR, z4);

    // Warp-coalesced 3D workgroup (unit-stride along X for 128-byte coalesced L2/DRAM transactions;
    // 64x2x1 maximizes memory throughput on real PC grids, 32x4x1 avoids waste on tiny unit-test ducts).
    size_t wg_x = (nx - 2 >= 48) ? 64 : 32;
    size_t wg_y = (wg_x == 64) ? 2 : 4;
    size_t wg_z = 1;
    if (const char* wg_env = getenv("OAF_WG")) {
        unsigned wx = 32, wy = 4, wz = 1;
        if (sscanf(wg_env, "%u,%u,%u", &wx, &wy, &wz) == 3 && wx > 0 && wy > 0 && wz > 0 && wx * wy * wz <= 1024) {
            wg_x = wx; wg_y = wy; wg_z = wz;
        }
    }

    // Init fields (pack exact 3D EDT wall distance into lm[c] bits 20..27, then free temporary d_dw)
    clSetKernelArg(k_init, 0, 4, &nx); clSetKernelArg(k_init, 1, 4, &ny); clSetKernelArg(k_init, 2, 4, &nz);
    clSetKernelArg(k_init, 3, 8, &P);  clSetKernelArg(k_init, 4, sizeof(cl_mem), &d_fl);
    clSetKernelArg(k_init, 5, sizeof(cl_mem), &d_dw); clSetKernelArg(k_init, 6, sizeof(cl_mem), &d_lm);
    clSetKernelArg(k_init, 7, sizeof(cl_mem), &d_f[0]); clSetKernelArg(k_init, 8, sizeof(cl_mem), &d_f[1]);
    clSetKernelArg(k_init, 9, sizeof(cl_mem), &d_ux); clSetKernelArg(k_init, 10, sizeof(cl_mem), &d_uy);
    clSetKernelArg(k_init, 11, sizeof(cl_mem), &d_uz); clSetKernelArg(k_init, 12, sizeof(cl_mem), &d_rh);
    clSetKernelArg(k_init, 13, sizeof(cl_mem), &d_nt); clSetKernelArg(k_init, 14, 4, &has_ini);
    size_t g_all[3] = {rnd_up(nx, wg_x), rnd_up(ny, wg_y), rnd_up(nz, wg_z)}, l_all[3] = {wg_x, wg_y, wg_z};
    cl_chk(clEnqueueNDRangeKernel(q, k_init, 3, nullptr, g_all, l_all, 0, nullptr, nullptr), "init");
    clFinish(q);
    clReleaseMemObject(d_dw);
    h_dw.clear(); h_dw.shrink_to_fit();

    // Static args
    float t0f = (float)tau0, cs18 = (float)(18.0 * sqrt(2.0) * Cs * Cs), gbl = heat_on ? (float)(gb * dt / us) : 0.0f;
    float uin0 = (float)(uin[0] / us), uin1 = (float)(uin[1] / us), uin2 = (float)(uin[2] / us);
    float usf = (float)us, dtf = (float)dt, dxf = (float)dx, rhof = (float)rho0;
    float ml = (float)msub, al0 = (float)(nul / 0.71);
    float alpha_q = (float)(1.0 - pow(0.98, (double)msub));

    clSetKernelArg(k_lbm, 0, 4, &nx); clSetKernelArg(k_lbm, 1, 4, &ny); clSetKernelArg(k_lbm, 2, 4, &nz);
    clSetKernelArg(k_lbm, 3, 8, &P);  clSetKernelArg(k_lbm, 4, 4, &t0f); clSetKernelArg(k_lbm, 5, 4, &cs18);
    clSetKernelArg(k_lbm, 6, 4, &gbl); clSetKernelArg(k_lbm, 7, 4, &sponge);
    for (int i = 0; i < 6; i++) clSetKernelArg(k_lbm, 8 + i, 4, &bc[i]);
    clSetKernelArg(k_lbm, 18, sizeof(cl_mem), &d_fl); clSetKernelArg(k_lbm, 19, sizeof(cl_mem), &d_zn);
    clSetKernelArg(k_lbm, 20, sizeof(cl_mem), &d_lm);
    clSetKernelArg(k_lbm, 22, sizeof(cl_mem), &d_Z);  clSetKernelArg(k_lbm, 23, sizeof(cl_mem), &d_FD);
    clSetKernelArg(k_lbm, 24, sizeof(cl_mem), &d_ux); clSetKernelArg(k_lbm, 25, sizeof(cl_mem), &d_uy);
    clSetKernelArg(k_lbm, 26, sizeof(cl_mem), &d_uz); clSetKernelArg(k_lbm, 27, sizeof(cl_mem), &d_rh);
    clSetKernelArg(k_lbm, 28, sizeof(cl_mem), &d_nt);
    clSetKernelArg(k_lbm, 29, sizeof(cl_mem), &d_A[0]); clSetKernelArg(k_lbm, 30, sizeof(cl_mem), &d_A[1]);
    clSetKernelArg(k_lbm, 31, sizeof(cl_mem), &d_A[2]); clSetKernelArg(k_lbm, 32, sizeof(cl_mem), &d_A[3]);

    clSetKernelArg(k_bc, 0, 4, &n_bc); clSetKernelArg(k_bc, 1, 4, &nx); clSetKernelArg(k_bc, 2, 4, &ny);
    clSetKernelArg(k_bc, 3, 4, &nz); clSetKernelArg(k_bc, 4, 8, &P);
    for (int i = 0; i < 6; i++) clSetKernelArg(k_bc, 5 + i, 4, &bc[i]);
    clSetKernelArg(k_bc, 11, 4, &uin0); clSetKernelArg(k_bc, 12, 4, &uin1); clSetKernelArg(k_bc, 13, 4, &uin2);
    clSetKernelArg(k_bc, 15, sizeof(cl_mem), &d_bcxyz);
    clSetKernelArg(k_bc, 17, sizeof(cl_mem), &d_fl);
    clSetKernelArg(k_bc, 18, sizeof(cl_mem), &d_ux); clSetKernelArg(k_bc, 19, sizeof(cl_mem), &d_uy);
    clSetKernelArg(k_bc, 20, sizeof(cl_mem), &d_uz); clSetKernelArg(k_bc, 21, sizeof(cl_mem), &d_rh);
    clSetKernelArg(k_bc, 22, sizeof(cl_mem), &d_nt);

    clSetKernelArg(k_fan, 0, 4, &nf); clSetKernelArg(k_fan, 1, 4, &usf); clSetKernelArg(k_fan, 2, 4, &dtf);
    clSetKernelArg(k_fan, 3, 4, &dxf); clSetKernelArg(k_fan, 4, 4, &rhof); clSetKernelArg(k_fan, 5, 4, &alpha_q);
    clSetKernelArg(k_fan, 7, sizeof(cl_mem), &d_foff); clSetKernelArg(k_fan, 8, sizeof(cl_mem), &d_fcel);
    clSetKernelArg(k_fan, 9, sizeof(cl_mem), &d_FS);
    clSetKernelArg(k_fan, 10, sizeof(cl_mem), &d_ux); clSetKernelArg(k_fan, 11, sizeof(cl_mem), &d_uy);
    clSetKernelArg(k_fan, 12, sizeof(cl_mem), &d_uz);
    clSetKernelArg(k_fan, 13, sizeof(cl_mem), &d_fq); clSetKernelArg(k_fan, 14, sizeof(cl_mem), &d_fp);
    clSetKernelArg(k_fan, 15, sizeof(cl_mem), &d_qacc); clSetKernelArg(k_fan, 16, sizeof(cl_mem), &d_FD);

    clSetKernelArg(k_hx, 0, 4, &nh); clSetKernelArg(k_hx, 1, 4, &dxf); clSetKernelArg(k_hx, 2, 4, &dtf);
    clSetKernelArg(k_hx, 3, 4, &ml); clSetKernelArg(k_hx, 4, 4, &rhof);
    clSetKernelArg(k_hx, 6, sizeof(cl_mem), &d_hoff); clSetKernelArg(k_hx, 7, sizeof(cl_mem), &d_hcel);
    clSetKernelArg(k_hx, 8, sizeof(cl_mem), &d_hxW); clSetKernelArg(k_hx, 9, sizeof(cl_mem), &d_hxV);
    clSetKernelArg(k_hx, 11, sizeof(cl_mem), &d_hxT); clSetKernelArg(k_hx, 12, sizeof(cl_mem), &d_hxa);
    clSetKernelArg(k_hx, 13, sizeof(cl_mem), &d_hq); clSetKernelArg(k_hx, 14, sizeof(cl_mem), &d_hf);
    clSetKernelArg(k_hx, 15, sizeof(cl_mem), &d_hw); clSetKernelArg(k_hx, 16, sizeof(cl_mem), &d_ux);
    clSetKernelArg(k_hx, 17, sizeof(cl_mem), &d_uy); clSetKernelArg(k_hx, 18, sizeof(cl_mem), &d_uz);
    clSetKernelArg(k_hx, 19, sizeof(cl_mem), &d_hua);

    clSetKernelArg(k_tmp, 0, 4, &nx); clSetKernelArg(k_tmp, 1, 4, &ny); clSetKernelArg(k_tmp, 2, 4, &nz);
    clSetKernelArg(k_tmp, 3, 4, &ml); clSetKernelArg(k_tmp, 4, 4, &dtf); clSetKernelArg(k_tmp, 5, 4, &al0);
    clSetKernelArg(k_tmp, 7, sizeof(cl_mem), &d_fl); clSetKernelArg(k_tmp, 8, sizeof(cl_mem), &d_hx);
    clSetKernelArg(k_tmp, 9, sizeof(cl_mem), &d_qs);
    clSetKernelArg(k_tmp, 10, sizeof(cl_mem), &d_ux); clSetKernelArg(k_tmp, 11, sizeof(cl_mem), &d_uy);
    clSetKernelArg(k_tmp, 12, sizeof(cl_mem), &d_uz); clSetKernelArg(k_tmp, 13, sizeof(cl_mem), &d_nt);
    clSetKernelArg(k_tmp, 16, sizeof(cl_mem), &d_hq); clSetKernelArg(k_tmp, 17, sizeof(cl_mem), &d_hf);
    clSetKernelArg(k_tmp, 18, sizeof(cl_mem), &d_A[4]); clSetKernelArg(k_tmp, 19, sizeof(cl_mem), &d_hw);
    clSetKernelArg(k_tmp, 20, sizeof(cl_mem), &d_rh);

    clSetKernelArg(k_tbc, 0, 4, &n_bc); clSetKernelArg(k_tbc, 1, 4, &nx); clSetKernelArg(k_tbc, 2, 4, &ny);
    clSetKernelArg(k_tbc, 3, 4, &nz);
    for (int i = 0; i < 6; i++) clSetKernelArg(k_tbc, 4 + i, 4, &bc[i]);
    clSetKernelArg(k_tbc, 11, sizeof(cl_mem), &d_bcxyz);
    clSetKernelArg(k_tbc, 12, sizeof(cl_mem), &d_fl);
    clSetKernelArg(k_tbc, 13, sizeof(cl_mem), &d_ux); clSetKernelArg(k_tbc, 14, sizeof(cl_mem), &d_uy);
    clSetKernelArg(k_tbc, 15, sizeof(cl_mem), &d_uz);
    clSetKernelArg(k_tbc, 17, sizeof(cl_mem), &d_A[4]);
    clSetKernelArg(k_tbc, 18, sizeof(cl_mem), &d_diag);
    clSetKernelArg(k_tbc, 19, sizeof(cl_mem), &d_rh);

    size_t g_in[3] = {rnd_up(nx - 2, wg_x), rnd_up(ny - 2, wg_y), rnd_up(nz - 2, wg_z)}, l_in[3] = {wg_x, wg_y, wg_z};
    size_t g_bc = rnd_up(n_bc, 256), l_bc = 256;
    size_t g_fan = (size_t)std::max(1, (int)nf) * 256, l_fan = 256;
    size_t g_hx  = (size_t)std::max(1, (int)nh) * 256, l_hx  = 256;

    long nav = 0, qn = 0, hn = 0, hxn = 0;
    int cur_T = 0;
    auto t_start = std::chrono::steady_clock::now();
    char log_fn[600]; snprintf(log_fn, sizeof(log_fn), "%s.log", out_fn);
    FILE* lt = fopen(log_fn, "w");

    // ZERO-SYNC MAIN LOOP! Only flush/log every 5000 steps!
    for (long t = 0; t < steps; t++) {
        int s_idx = (int)(t & 1L), d_idx = 1 - s_idx;
        cl_int mac = ((t % msub) == 0) ? 1 : 0;
        cl_int do_avg = (mac && t >= as) ? 1 : 0;

        clSetKernelArg(k_lbm, 14, 4, &mac);
        clSetKernelArg(k_lbm, 15, 4, &do_avg);
        clSetKernelArg(k_lbm, 16, sizeof(cl_mem), &d_f[s_idx]);
        clSetKernelArg(k_lbm, 17, sizeof(cl_mem), &d_f[d_idx]);
        clSetKernelArg(k_lbm, 21, sizeof(cl_mem), &d_T[cur_T]);
        cl_chk(clEnqueueNDRangeKernel(q, k_lbm, 3, nullptr, g_in, l_in, 0, nullptr, nullptr), "lbm");

        clSetKernelArg(k_bc, 14, 4, &mac);
        clSetKernelArg(k_bc, 16, sizeof(cl_mem), &d_f[d_idx]);
        cl_chk(clEnqueueNDRangeKernel(q, k_bc, 1, nullptr, &g_bc, &l_bc, 0, nullptr, nullptr), "bc");

        if (mac) {
            if (nf > 0) {
                clSetKernelArg(k_fan, 6, 4, &do_avg);
                cl_chk(clEnqueueNDRangeKernel(q, k_fan, 1, nullptr, &g_fan, &l_fan, 0, nullptr, nullptr), "fan");
                if (do_avg) qn++;
            }
            if (heat_on) {
                if (nh > 0) {
                    clSetKernelArg(k_hx, 5, 4, &do_avg);
                    clSetKernelArg(k_hx, 10, sizeof(cl_mem), &d_T[cur_T]);
                    cl_chk(clEnqueueNDRangeKernel(q, k_hx, 1, nullptr, &g_hx, &l_hx, 0, nullptr, nullptr), "hx");
                    if (do_avg) hxn++;
                }
                int next_T = 1 - cur_T;
                clSetKernelArg(k_tmp, 6, 4, &do_avg);
                clSetKernelArg(k_tmp, 14, sizeof(cl_mem), &d_T[cur_T]);
                clSetKernelArg(k_tmp, 15, sizeof(cl_mem), &d_T[next_T]);
                cl_chk(clEnqueueNDRangeKernel(q, k_tmp, 3, nullptr, g_in, l_in, 0, nullptr, nullptr), "tmp");
                cur_T = next_T;

                clSetKernelArg(k_tbc, 10, 4, &do_avg);
                clSetKernelArg(k_tbc, 16, sizeof(cl_mem), &d_T[cur_T]);
                cl_chk(clEnqueueNDRangeKernel(q, k_tbc, 1, nullptr, &g_bc, &l_bc, 0, nullptr, nullptr), "tbc");
                if (do_avg) hn++;
            }
            if (do_avg) nav++;
        }

        if (t > 0 && (t % 5000 == 0)) {
            clFinish(q);
            clEnqueueReadBuffer(q, d_fq, CL_TRUE, 0, sizeof(float) * 32, h_fq, 0, nullptr, nullptr);
            if (heat_on && nh > 0) clEnqueueReadBuffer(q, d_hxT, CL_TRUE, 0, sizeof(float) * HX_MAX, h_hxT, 0, nullptr, nullptr);
            fprintf(lt, "%ld %.4f", t, t * dt);
            for (int k = 0; k < nf; k++) fprintf(lt, " %.6f", h_fq[k]);
            for (int i = 0; i < nh; i++) fprintf(lt, " H%.2f", h_hxT[i]);
            fprintf(lt, "\n");
            fflush(lt);
            float chk = 0.0f;
            for (int k = 0; k < nf; k++) chk += h_fq[k];
            for (int i = 0; i < nh; i++) chk += h_hxT[i];
            if (!std::isfinite(chk)) { fprintf(stderr, "diverged at step %ld\n", t); return 2; }
        }
    }
    clFinish(q);

    float diag_h[4] = {0};
    if (heat_on) clEnqueueReadBuffer(q, d_diag, CL_TRUE, 0, sizeof(float) * 4, diag_h, 0, nullptr, nullptr);
    clEnqueueReadBuffer(q, d_fq, CL_TRUE, 0, sizeof(float) * 32, h_fq, 0, nullptr, nullptr);
    clEnqueueReadBuffer(q, d_fp, CL_TRUE, 0, sizeof(float) * 32, h_fp, 0, nullptr, nullptr);
    clEnqueueReadBuffer(q, d_qacc, CL_TRUE, 0, sizeof(float) * 32, h_qacc, 0, nullptr, nullptr);
    if (heat_on && nh > 0) {
        clEnqueueReadBuffer(q, d_hxT, CL_TRUE, 0, sizeof(float) * HX_MAX, h_hxT, 0, nullptr, nullptr);
        clEnqueueReadBuffer(q, d_hxa, CL_TRUE, 0, sizeof(float) * HX_MAX, h_hxa, 0, nullptr, nullptr);
        clEnqueueReadBuffer(q, d_hua, CL_TRUE, 0, sizeof(float) * HX_MAX, h_hua, 0, nullptr, nullptr);
    }

    double el = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count();
    double S3 = us * dx * dx * rho0 * 1006.0;
    printf("[GPU: %s%s] %ld steps %.2fs %.1f MLUPS t=%.3fs nav=%ld\n",
           dname, use_fp16 ? " FP16" : "", steps, el, (double)steps * (double)N / el / 1e6, (double)steps * dt, nav);
    if (hn > 0) {
        printf("heat out %.1f W  volume in %.5f out %.5f m3/s\n",
               diag_h[0] / hn * S3, diag_h[2] / hn * us * dx * dx, diag_h[1] / hn * us * dx * dx);
    }
    for (int k = 0; k < nf; k++) {
        printf("fan %2d Q %6.2f m3/h (avg %6.2f) dP %6.2f Pa\n",
               k, h_fq[k] * 3600.0, qn ? h_qacc[k] / qn * 3600.0 : 0.0, h_fp[k]);
    }
    for (int i = 0; i < nh; i++) {
        printf("hx %d T %.3f avg %.3f UA %.2f W/K\n", i, h_hxT[i], hxn ? h_hxa[i] / hxn : 0.0, hxn ? h_hua[i] / hxn : 0.0);
    }

    FILE* lg = fopen(out_fn, "wb");
    int dd[3] = {nx, ny, nz}; fwrite(dd, 12, 1, lg);
    double hh[4] = {(double)nav, us, dx, hn ? diag_h[0] / hn * S3 : 0.0}; fwrite(hh, 32, 1, lg);
    double qa[32]; for (int k = 0; k < 32; k++) qa[k] = qn ? (double)h_qacc[k] / qn : (double)h_fq[k];
    fwrite(qa, sizeof(qa), 1, lg);

    std::vector<float> buf(N, 0.0f);
    for (int j = 0; j < 5; j++) {
        if (j == 4 && !heat_on) {
            std::fill(buf.begin(), buf.end(), 0.0f);
        } else if (nav > 0) {
            clEnqueueReadBuffer(q, d_A[j], CL_TRUE, 0, N * 4, buf.data(), 0, nullptr, nullptr);
            float inv_n = 1.0f / (float)nav;
            for (cl_long c = 0; c < N; c++) buf[c] *= inv_n;
        } else {
            cl_mem src_m = (j == 0) ? d_ux : (j == 1) ? d_uy : (j == 2) ? d_uz : (j == 3) ? d_rh : d_T[cur_T];
            clEnqueueReadBuffer(q, src_m, CL_TRUE, 0, N * 4, buf.data(), 0, nullptr, nullptr);
            if (j == 3) for (cl_long c = 0; c < N; c++) buf[c] -= 1.0f;
        }
        fwrite(buf.data(), 4, N, lg);
    }
    // Trailer "OAF3": inflow, outflow [m3/s], HX temperature[24], effective UA[24]
    double tr[50] = {0};
    if (hn > 0) { tr[0] = diag_h[2] / hn * us * dx * dx; tr[1] = diag_h[1] / hn * us * dx * dx; }
    for (int i = 0; i < nh; i++) if (hxn) { tr[2 + i] = h_hxa[i] / hxn; tr[26 + i] = h_hua[i] / hxn; }
    fwrite("OAF3", 4, 1, lg); fwrite(tr, sizeof(tr), 1, lg);
    fclose(lg);
    fclose(lt);
    return 0;
}
