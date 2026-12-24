"""
OpenAirflow Studio — Universal Profile-Driven CFD & Procedural 3D Mesh Engine (MIT License)

Converts ANY PC case JSON profile (`profiles/*.json`) into:
  1. High-accuracy 3D LBM CFD grid (solids, anisotropic porous media, Idelchik grilles,
     actuator-disk P-Q + swirl fans, heat exchangers, 3D-printable curved/flat baffles).
  2. 100% original procedural 3D shaded mesh + crisp wireframe edges for WebGL2 visualization
     (zero external CAD / proprietary assets required!).
  3. Comprehensive all-component thermal metrics, .air 3D export, and watertight STL export.
"""
import base64, copy, gzip, json, math, os, struct, subprocess, time
from pathlib import Path
import numpy as np
from scipy.interpolate import CubicSpline
from scipy.ndimage import distance_transform_edt

ROOT_DIR = Path(__file__).resolve().parents[1]
SOLVER_DIR = ROOT_DIR / "solver"
GPU_EXE = SOLVER_DIR / "bin" / ("pc_cfd_gpu.exe" if os.name == "nt" else "pc_cfd_gpu")
KEX_FILE = SOLVER_DIR / "kex_defaults.json"

RHO_DEFAULT = 1.19
CP_AIR = 1006.0
MAXZ = 256


def load_kex():
    if KEX_FILE.exists():
        return json.loads(KEX_FILE.read_text(encoding="utf-8"))
    return {}


def Kperf(sig):
    """Idelchik perforated plate pressure-loss coefficient."""
    sig = float(np.clip(sig, 0.02, 1.0))
    return float((0.707 * (1.0 - sig) ** 0.375 + 1.0 - sig) ** 2 / sig ** 2)


def Klin(a, b, rho=RHO_DEFAULT):
    return b * 2.0 / rho, a / rho


def centers(n, dx, o):
    return (np.arange(n) - 0.5) * dx + o


class Case:
    def __init__(self, nx, ny, nz, dx, us=40.0, nu=1.55e-5, Cs=0.17, gb=0.0334, rho=RHO_DEFAULT,
                 bc=(1, 1, 1, 1, 1, 1), msub=4, sponge=5, uin=(0, 0, 0), heat=1):
        self.sh = (nz, ny, nx)
        self.dx = dx
        self.us = us
        self.fl = np.zeros(self.sh, np.uint8)
        self.zn = np.zeros(self.sh, np.uint8)
        self.q = np.zeros(self.sh, np.float32)
        self.hd = [nx, ny, nz, 0] + list(bc) + [msub, sponge] + [0] * 4
        self.hr = [dx, us, nu, Cs, gb, rho, *uin, heat] + [0.0] * 6
        self.zones = [None]
        self.fans = []
        self.hx = np.zeros(self.sh, np.uint8)
        self.hW = []
        self.hV = []

    def zone(self, K=(0, 0, 0), L=None, D=(0, 0, 0), fan=-1):
        L = L or self.dx
        dt = self.dx / self.us
        C = [k / 2.0 / L * self.dx for k in K]
        d = [x * dt for x in D]
        self.zones.append((C, d, fan))
        assert len(self.zones) <= MAXZ
        return len(self.zones) - 1

    def fan(self, mask, c, n, Qmax, Pmax, a=0.55, kex=4.0, rpm=0, eta=0.55, sgn=-1):
        ax = int(np.argmax(np.abs(n)))
        prof = mask.sum(axis=tuple(i for i in range(3) if i != 2 - ax))
        area = float(prof[prof > 0].mean()) * self.dx ** 2
        L_act = float((prof > 0).sum()) * self.dx
        self.fans.append((Qmax / 3600.0, Pmax, a, kex, area, L_act,
                          rpm * 2.0 * np.pi / 60.0, eta if rpm else 0.0, *c, *n, sgn))
        k = len(self.fans) - 1
        self.zn[mask] = self.zone(fan=k)
        return k

    def exch(self, mask, W, hv):
        self.hW.append(float(W))
        self.hV.append(float(hv))
        self.hx[mask & (self.fl == 0)] = len(self.hW)

    def write(self, fn):
        self.hd[3] = len(self.fans)
        self.hd[12] = len(self.hW)
        with open(fn, "wb") as f:
            f.write(struct.pack("16i", *self.hd))
            f.write(struct.pack("16d", *self.hr))
            for i in range(MAXZ):
                z = self.zones[i] if i < len(self.zones) and self.zones[i] else ([0.0] * 3, [0.0] * 3, -1)
                f.write(struct.pack("6f2i", *z[0], *z[1], z[2], 0))
            for i in range(32):
                a = self.fans[i] if i < len(self.fans) else [0.0] * 14 + [0]
                f.write(struct.pack("14d2i", *a[:14], int(a[14]), 0))
            f.write(self.fl.tobytes())
            f.write(self.zn.tobytes())
            f.write(self.q.tobytes())
            if self.hW:
                f.write(self.hx.tobytes())
                f.write(struct.pack("8d", *(self.hW + [0.0] * (8 - len(self.hW)))))
                f.write(struct.pack("8d", *(self.hV + [0.0] * (8 - len(self.hV)))))


def read_out(fn, rho=RHO_DEFAULT):
    with open(fn, "rb") as b:
        nx, ny, nz = struct.unpack("3i", b.read(12))
        nav, us, dx, ho = struct.unpack("4d", b.read(32))
        qa = np.frombuffer(b.read(256), dtype=np.float64).copy()
        a = [np.frombuffer(b.read(4 * nx * ny * nz), np.float32).reshape(nz, ny, nx).copy() for _ in range(6)]
    return dict(u=[a[0] * us, a[1] * us, a[2] * us], p=a[3] * us * us / 3.0 * rho,
                T=a[4], s2=a[5] * us * us, Q=qa * 3600.0, ho=ho, dx=dx, nav=nav)


def load_profile(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def calc_profile_noise(profile, rpm_overrides=None):
    """5th-power acoustic fan-law index for any profile's case fans."""
    rpm_ov = rpm_overrides or {}
    e = 0.0
    sum_rpm = 0.0
    for f in profile["fans"]:
        if f.get("exclude_from_case_noise"):
            continue
        r = float(rpm_ov.get(f["group"], rpm_ov.get(f["id"], f["rpm"])))
        sum_rpm += r
        if r > 10.0 and f.get("noise_db", 0) > 0:
            e += 10.0 ** ((f["noise_db"] + 50.0 * math.log10(r / f["rpm0"])) / 10.0)
    return (10.0 * math.log10(e) if e > 0 else 0.0), int(round(sum_rpm))


def apply_baffles(c, x, y, z, dx, baffles, interior):
    baffle_mask = np.zeros_like(c.fl, dtype=bool)
    min_th = max(2.4, dx * 1.15)
    ix, iy, iz = interior["x"], interior["y"], interior["z"]
    inside = (x > ix[0] - 1) & (x < ix[1] + 1) & (y > iy[0] - 1) & (y < iy[1] + 1) & (z > iz[0] - 1) & (z < iz[1] + 1)
    for b in (baffles or []):
        tp = b["type"]
        th = max(float(b.get("thick", 2.8)), min_th)
        m = np.zeros_like(c.fl, dtype=bool)
        if tp == "box":
            x0, x1, y0, y1, z0, z1 = b["box"]
            if x1 - x0 < min_th: mid = 0.5*(x0+x1); x0, x1 = mid-0.5*min_th, mid+0.5*min_th
            if y1 - y0 < min_th: mid = 0.5*(y0+y1); y0, y1 = mid-0.5*min_th, mid+0.5*min_th
            if z1 - z0 < min_th: mid = 0.5*(z0+z1); z0, z1 = mid-0.5*min_th, mid+0.5*min_th
            m = (x >= x0) & (x <= x1) & (y >= y0) & (y <= y1) & (z >= z0) & (z <= z1)
        elif tp == "plate":
            cx_, cy_, cz_ = b["center"]
            w, l = float(b["width"]), float(b["length"])
            dx_, dy_, dz_ = x - cx_, y - cy_, z - cz_
            for ang_k, pair in [("yaw_xy", 0), ("tilt_yz", 1), ("tilt_xz", 2)]:
                ang = math.radians(float(b.get(ang_k, 0.0)))
                if ang != 0.0:
                    ca, sa = math.cos(ang), math.sin(ang)
                    if pair == 0: dx_, dy_ = dx_*ca + dy_*sa, -dx_*sa + dy_*ca
                    elif pair == 1: dy_, dz_ = dy_*ca + dz_*sa, -dy_*sa + dz_*ca
                    else: dx_, dz_ = dx_*ca + dz_*sa, -dx_*sa + dz_*ca
            m = (np.abs(dx_) <= w / 2.0) & (np.abs(dy_) <= l / 2.0) & (np.abs(dz_) <= th / 2.0)
        elif tp.startswith("poly_extrude_"):
            axis = tp[-1]
            if axis == "y": pts = b["pts_xz"]; u, v, wc = x, z, y; w0, w1 = b["y_range"]
            elif axis == "z": pts = b["pts_xy"]; u, v, wc = x, y, z; w0, w1 = b["z_range"]
            else: pts = b["pts_yz"]; u, v, wc = y, z, x; w0, w1 = b["x_range"]
            in_w = (wc >= w0) & (wc <= w1)
            for (u0, v0), (u1, v1) in zip(pts[:-1], pts[1:]):
                du, dv = u1 - u0, v1 - v0
                L2 = du * du + dv * dv + 1e-12
                t = np.clip(((u - u0) * du + (v - v0) * dv) / L2, 0.0, 1.0)
                m |= in_w & (np.hypot(u - (u0 + t * du), v - (v0 + t * dv)) <= th / 2.0)
        m &= inside & (c.hx == 0)
        c.fl[m] = 1
        c.zn[m] = 0
        baffle_mask |= m
    return baffle_mask


def build_from_profile(profile, dx=4.0, rpm_overrides=None, dir_overrides=None,
                       watts_overrides=None, baffles=None, us=40.0):
    """Build complete CFD Case directly from any JSON profile!"""
    KEX = load_kex()
    rho = float(profile.get("rho", RHO_DEFAULT))
    I_box = profile["interior"]
    ix0, ix1 = I_box["x"]; iy0, iy1 = I_box["y"]; iz0, iz1 = I_box["z"]
    pad = max(60.0, 10 * dx)
    desk_gap = float(profile.get("desk_gap", 23.0))
    box = ((ix0 - pad, ix1 + pad), (iy0 - pad, iy1 + pad), (0.0, iz1 + pad + 35.0))
    o = [b[0] for b in box]
    n = [int(round((b[1] - b[0]) / dx)) + 2 for b in box]
    X, Y, Z = [centers(n[i], dx, o[i]) for i in range(3)]
    c = Case(*n, dx * 1e-3, us=us, Cs=0.17, gb=0.0334, rho=rho, heat=1, sponge=5)
    x, y, z = np.meshgrid(Z, Y, X, indexing="ij")[::-1]
    d = dx * 1e-3

    def B(b):
        return (x > b[0]) & (x < b[1]) & (y > b[2]) & (y < b[3]) & (z > b[4]) & (z < b[5])

    def sheet(ax, at, m):
        A = (X, Y, Z)[ax]
        k = int(np.argmin(np.abs(A - at)))
        r = np.zeros_like(m)
        s = [slice(None)] * 3
        s[2 - ax] = k
        r[tuple(s)] = m[tuple(s)]
        return r

    def por(m, ax, K, Dl=0.0, L=None, cross=300.0):
        L = L or d
        kv = [0.0, 0.0, 0.0]; dv = [cross] * 3
        kv[ax] = K; dv[ax] = Dl / L
        c.fl[m] = 0
        c.zn[m] = c.zone(K=kv, L=L, D=dv)

    # 1. Outer Case Shell (with optional curved glass front-left corner)
    wall_m = (x >= ix0 - 2) & (x <= ix1 + 2) & (y >= iy0 - 2) & (y <= iy1 + 2) & (z >= iz0 - 2) & (z <= iz1 + 2)
    c.fl[sheet(0, ix0, wall_m)] = 1
    c.fl[sheet(0, ix1, wall_m)] = 1
    c.fl[sheet(1, iy0, wall_m)] = 1
    c.fl[sheet(1, iy1, wall_m)] = 1
    c.fl[sheet(2, iz0, wall_m)] = 1
    c.fl[sheet(2, iz1, wall_m)] = 1

    cr_r = float(profile.get("front_corner_radius", 0.0))
    if cr_r > 0:
        cx_c, cy_c = ix0 + cr_r, iy0 + cr_r
        corner = (x < cx_c) & (y < cy_c) & (z >= iz0 - 2) & (z <= iz1 + 2)
        rr = np.hypot(x - cx_c, y - cy_c)
        c.fl[corner & (rr >= cr_r + 1.4 * dx)] = 0
        c.fl[corner & (rr > cr_r - 0.3 * dx) & (rr < cr_r + 1.4 * dx)] = 1

    # Desk feet & desk surface
    c.fl[0] = 1
    if desk_gap > 0:
        for fx in (ix0 + 18, ix1 - 18):
            for fy in (iy0 + 25, iy1 - 25):
                c.fl[B([fx - 12, fx + 12, fy - 15, fy + 15, 0, iz0])] = 1

    # 2. Shell Openings & Dust Filters (Idelchik porous model)
    kf, df = Klin(1.5, 1.2, rho)
    I = {"openings": []}
    for op in profile.get("openings", []):
        ax = int(op["axis"])
        at = float(op["at"])
        o2 = [a for a in range(3) if a != ax]
        b2 = op["box"]
        coords = (x, y, z)
        m = sheet(ax, at, (coords[o2[0]] > b2[0]) & (coords[o2[0]] < b2[1]) &
                          (coords[o2[1]] > b2[2]) & (coords[o2[1]] < b2[3]))
        if not m.any():
            continue
        sig = float(op.get("open", 0.55))
        has_df = bool(op.get("dust_filter", False))
        K_val = Kperf(sig) + (kf if has_df else 0.0)
        Dl_val = df if has_df else 0.0
        por(m, ax, K_val, Dl_val)
        I[op["name"]] = m
        I["openings"].append((op["name"], ax, 1 if at < 0.5 * (I_box["xyz"[ax]][0] + I_box["xyz"[ax]][1]) else -1, m))

    # 3. Internal Solids, Voids, Late Solids, Hoses
    for s in profile.get("solids", []):
        c.fl[B(s["box"])] = 1
    for v in profile.get("voids", []):
        c.fl[B(v["box"])] = 0
    for s in profile.get("late_solids", []):
        c.fl[B(s["box"])] = 1
    for hose in profile.get("hoses", []):
        w = np.asarray(hose["pts"], float)
        rad = float(hose.get("radius", 6.3))
        ts = np.r_[0, np.cumsum(np.linalg.norm(np.diff(w, axis=0), axis=1))]
        qs = CubicSpline(ts, w)(np.linspace(0, ts[-1], 200))
        for pt in qs:
            a_i = [np.where(np.abs(A - pt[i]) < rad + dx)[0] for i, A in enumerate((X, Y, Z))]
            if min(map(len, a_i)):
                sl = np.ix_(a_i[2], a_i[1], a_i[0])
                r2 = (x[sl] - pt[0]) ** 2 + (y[sl] - pt[1]) ** 2 + (z[sl] - pt[2]) ** 2
                c.fl[sl] = np.where(r2 < rad ** 2, 1, c.fl[sl])

    # 4. Porous Media & Heat Exchangers (GPU fins, AIO radiator, air-cooler fins, cables)
    w_ov = watts_overrides or {}
    hx_meta = {}
    total_W = 0.0
    for pz in profile.get("porous_zones", []):
        m = B(pz["box"])
        if pz.get("clear_solid", True):
            c.fl[m] = 0
        m = m & (c.fl == 0)
        if not m.any():
            continue
        c.zn[m] = c.zone(K=tuple(pz["K"]), L=float(pz["L"]), D=tuple(pz["D"]))
        if "hx" in pz:
            hx_id = pz["hx"]["id"]
            W_val = float(w_ov.get(hx_id, pz["hx"]["watts"]))
            ua = float(pz["hx"]["ua"])
            c.exch(m, W_val, ua / (m.sum() * d ** 3))
            hx_meta[hx_id] = {"mask": m, "watts": W_val, "ua": ua}
            total_W += W_val
        I[pz["name"]] = m

    # 5. Volumetric Heat Sources (Motherboard / VRM / PSU)
    for hs in profile.get("heat_sources", []):
        m = B(hs["box"]) & (c.fl == 0)
        if m.any():
            W_val = float(w_ov.get(hs["id"], hs["watts"]))
            c.q[m] = W_val / (m.sum() * d ** 3) / (rho * CP_AIR)
            total_W += W_val

    # 6. Custom 3D-Printable Baffles
    if baffles:
        I["baffle"] = apply_baffles(c, x, y, z, dx, baffles, I_box)

    # 7. Fans (all reversible centered in-housing!)
    rpm_ov = rpm_overrides or {}
    dir_ov = dir_overrides or {}
    F = []
    used_rpm = {}
    used_dir = {}
    P_grid = (x, y, z)
    for f in profile["fans"]:
        fid, grp = f["id"], f["group"]
        r_val = float(rpm_ov.get(grp, rpm_ov.get(fid, f["rpm"])))
        d_val = int(dir_ov.get(grp, dir_ov.get(fid, f["dir"])))
        used_rpm[fid] = r_val
        used_dir[fid] = d_val
        ax = int(f["axis"])
        ctr = f["center"]
        size, bore, hub, th = float(f["size"]), float(f["bore"]), float(f["hub"]), float(f.get("thick", 25.0))
        o2 = [i for i in range(3) if i != ax]
        dist = [P_grid[i] - ctr[i] for i in range(3)]
        rad = np.hypot(dist[o2[0]], dist[o2[1]])
        lay = np.abs(dist[ax]) <= th / 2.0
        if f.get("frame", True):
            c.fl[lay & (np.maximum(np.abs(dist[o2[0]]), np.abs(dist[o2[1]])) <= size / 2.0) & (rad > bore / 2.0)] = 1
        c.fl[lay & (rad <= hub / 2.0)] = 1
        # Clear flow path immediately in front/back of fan bore through shell/bracket if needed
        clear_pad = float(f.get("clear_through", 0.0))
        if clear_pad > 0:
            lay_c = np.abs(dist[ax]) <= th / 2.0 + clear_pad
            c.fl[lay_c & (rad <= bore / 2.0) & (rad > hub / 2.0)] = 0
        m = lay & (rad <= bore / 2.0) & (rad > hub / 2.0)
        c.fl[m] = 0
        I[f"fan_{fid}"] = m
        if r_val <= 1.0:
            K_s = [0.0, 0.0, 0.0]; K_s[ax] = 2.5
            c.zn[m] = c.zone(K=K_s, L=th * 1e-3)
            continue
        s = r_val / float(f["rpm0"])
        nvec = [0.0, 0.0, 0.0]; nvec[ax] = float(d_val)
        kex_kind = "side" if size >= 135 else ("gpu" if size <= 110 else "top")
        kex_v = float(KEX.get(f"{kex_kind}@{dx:.1f}", KEX.get(f"{kex_kind}@4.0", 3.95)))
        cc = [float(np.interp(ctr[i], A, np.arange(len(A)))) for i, A in enumerate((X, Y, Z))]
        sgn = int(f.get("sgn", -1)) * (1 if d_val == int(f["dir"]) else -1)
        c.fan(m, cc, nvec, float(f["qmax"]) * s, float(f["pmax"]) * s * s, kex=kex_v, rpm=r_val, sgn=sgn)
        F.append(fid)

    return c, X, Y, Z, I, F, hx_meta, total_W, used_rpm, used_dir


def analyze_profile(profile, r, c, X, Y, Z, I, F, hx_meta, total_W, used_rpm, used_dir):
    x, y, z = np.meshgrid(Z, Y, X, indexing="ij")[::-1]
    fl = (c.fl == 0)
    o = {}
    for fid, q in zip(F, r["Q"]):
        o["Q_" + fid] = float(q)
    for hid, hm in hx_meta.items():
        o["Thx_" + hid] = hm["watts"] / hm["ua"] + float(r["T"][hm["mask"]].mean())

    # Evaluate all named temperature probe boxes from profile
    for pname, pbox in profile.get("probes", {}).items():
        m = (x > pbox[0]) & (x < pbox[1]) & (y > pbox[2]) & (y < pbox[3]) & (z > pbox[4]) & (z < pbox[5]) & fl
        o["T_" + pname] = float(r["T"][m].mean()) if m.any() else 0.0

    # Standard summary keys compatible with Airflow Studio UI
    o["Thx_rad"] = o.get("Thx_cpu", o.get("T_rad_in", 0.0))
    o["Tin_rad"] = o.get("T_rad_in", o.get("T_cpu_in", 0.0))
    o["Tin_gpu"] = o.get("T_gpu_in", 0.0)
    o["Thx_gpu"] = o.get("Thx_gpu", o["Tin_gpu"])
    o["Tvrm"] = o.get("T_vrm", 0.0)
    o["Tmem"] = o.get("T_mem", 0.0)
    o["Tpch"] = o.get("T_pch", 0.0)
    I_box = profile["interior"]
    m_int = (x > I_box["x"][0] + 2) & (x < I_box["x"][1] - 2) & (y > I_box["y"][0] + 2) & (y < I_box["y"][1] - 2) & (z > I_box["z"][0] + 5) & (z < I_box["z"][1] - 5) & fl
    o["Tcase_avg"] = float(r["T"][m_int].mean()) if m_int.any() else 0.0
    o["heat_out"] = float(r["ho"])
    o["heat_err"] = abs(o["heat_out"] / max(total_W, 1.0) - 1.0)
    db, sr = calc_profile_noise(profile, used_rpm)
    o["noise_db"] = round(db, 2)
    o["sum_rpm"] = sr
    return o


# ==============================================================================
# 100% Original Procedural 3D Display Mesh Generator (MIT Clean — zero CAD deps!)
# ==============================================================================
def _box_mesh(b, col):
    x0, x1, y0, y1, z0, z1 = b
    V = np.array([
        [x0,y0,z0],[x1,y0,z0],[x1,y1,z0],[x0,y1,z0],
        [x0,y0,z1],[x1,y0,z1],[x1,y1,z1],[x0,y1,z1],
    ], dtype=np.float32)
    F = np.array([
        [0,2,1],[0,3,2],[4,5,6],[4,6,7],
        [0,1,5],[0,5,4],[2,3,7],[2,7,6],
        [0,4,7],[0,7,3],[1,2,6],[1,6,5],
    ], dtype=np.uint16)
    edges = [
        (0,1),(1,2),(2,3),(3,0),(4,5),(5,6),(6,7),(7,4),(0,4),(1,5),(2,6),(3,7)
    ]
    E = np.array([[V[a], V[b]] for a, b in edges], dtype=np.float32).reshape(-1, 3)
    return V, F, col, E


def _cyl_mesh(center, axis, radius, length, col, segs=24):
    ang = np.linspace(0, 2 * math.pi, segs, endpoint=False)
    ca, sa = np.cos(ang), np.sin(ang)
    verts = []
    for s in (-0.5, 0.5):
        for i in range(segs):
            p = [0.0, 0.0, 0.0]
            o2 = [k for k in range(3) if k != axis]
            p[axis] = center[axis] + s * length
            p[o2[0]] = center[o2[0]] + radius * ca[i]
            p[o2[1]] = center[o2[1]] + radius * sa[i]
            verts.append(p)
    # Cap centers
    c0, c1 = list(center), list(center)
    c0[axis] -= 0.5 * length; c1[axis] += 0.5 * length
    verts.append(c0); verts.append(c1)
    V = np.array(verts, dtype=np.float32)
    faces = []
    for i in range(segs):
        j = (i + 1) % segs
        faces += [[i, j, segs + j], [i, segs + j, segs + i]]
        faces += [[2 * segs, j, i], [2 * segs + 1, segs + i, segs + j]]
    F = np.array(faces, dtype=np.uint16)
    edges = []
    for i in range(segs):
        j = (i + 1) % segs
        edges += [V[i], V[j], V[segs + i], V[segs + j]]
    return V, F, col, np.array(edges, dtype=np.float32)


def _fan_ring_mesh(f, col=(90, 102, 118)):
    """Procedural 3D fan housing frame + circular bore + hub."""
    ax = int(f["axis"])
    c = f["center"]
    sz, r_in, r_hub, th = float(f["size"])/2, float(f["bore"])/2, float(f["hub"])/2, float(f.get("thick", 25))/2
    o2 = [k for k in range(3) if k != ax]
    # Hub cylinder + outer ring edges
    V, F, _, E = _cyl_mesh(c, ax, r_hub, th * 1.8, col, segs=16)
    # Add outer circular ring & square frame wireframe edges
    ang = np.linspace(0, 2 * math.pi, 24, endpoint=False)
    e_extra = []
    for s in (-th, th):
        ring = []
        for a in ang:
            p = [0.0, 0.0, 0.0]; p[ax] = c[ax] + s
            p[o2[0]] = c[o2[0]] + r_in * math.cos(a); p[o2[1]] = c[o2[1]] + r_in * math.sin(a)
            ring.append(p)
        for i in range(len(ring)):
            e_extra += [ring[i], ring[(i + 1) % len(ring)]]
        sq = []
        for u, v in ((-sz,-sz),(sz,-sz),(sz,sz),(-sz,sz)):
            p = [0.0, 0.0, 0.0]; p[ax] = c[ax] + s; p[o2[0]] = c[o2[0]] + u; p[o2[1]] = c[o2[1]] + v
            sq.append(p)
        for i in range(4):
            e_extra += [sq[i], sq[(i + 1) % 4]]
    E_all = np.vstack([E, np.array(e_extra, dtype=np.float32)])
    return V, F, list(col), E_all


def generate_display_mesh(profile):
    """
    Generate base.json-compatible WebGL2 mesh+edge payload purely from JSON profile!
    Vertices are quantized to Int16 * 50 (0.02mm resolution, matches studio.html shader).
    """
    meshes = []
    edges_all = []

    def add_mesh(V, F, col, E):
        v_i16 = np.clip(np.round(V * 50.0), -32767, 32767).astype("<i2")
        f_u16 = F.astype("<u2")
        meshes.append({
            "v": base64.b64encode(v_i16.tobytes()).decode("ascii"),
            "i": base64.b64encode(f_u16.tobytes()).decode("ascii"),
            "c": [int(col[0]), int(col[1]), int(col[2])]
        })
        if E is not None and len(E):
            edges_all.append(E)

    # Outer case wireframe (with curved front corner if specified)
    I_box = profile["interior"]
    x0, x1 = I_box["x"]; y0, y1 = I_box["y"]; z0, z1 = I_box["z"]
    _, _, _, E_shell = _box_mesh([x0, x1, y0, y1, z0, z1], [120, 130, 140])
    edges_all.append(E_shell)

    # Case floor & desk feet
    for s in profile.get("solids", []) + profile.get("late_solids", []):
        if s.get("hide_mesh"):
            continue
        col = s.get("color", [96, 108, 122])
        add_mesh(*_box_mesh(s["box"], col))

    # Porous heat exchangers (GPU fins / AIO rad / air cooler) in subtle metallic tone
    for pz in profile.get("porous_zones", []):
        if pz.get("color"):
            add_mesh(*_box_mesh(pz["box"], pz["color"]))

    # Hoses as sleek segmented tubes
    for hose in profile.get("hoses", []):
        w = np.asarray(hose["pts"], float)
        ts = np.r_[0, np.cumsum(np.linalg.norm(np.diff(w, axis=0), axis=1))]
        qs = CubicSpline(ts, w)(np.linspace(0, ts[-1], 24))
        for i in range(len(qs) - 1):
            edges_all.append(np.array([qs[i], qs[i + 1]], dtype=np.float32))

    # All Fans (hub + frame + bore circle)
    for f in profile.get("fans", []):
        add_mesh(*_fan_ring_mesh(f, f.get("color", [82, 94, 110])))

    E_cat = np.vstack(edges_all) if edges_all else np.zeros((0, 3), np.float32)
    e_i16 = np.clip(np.round(E_cat * 50.0), -32767, 32767).astype("<i2")
    return {
        "mesh": meshes,
        "edge": base64.b64encode(e_i16.tobytes()).decode("ascii")
    }


def export_air_profile(out_path, name, profile, r, c, X, Y, Z, o, used_rpm, used_dir,
                       watts_map, room=None, studio_meta=None):
    I_box = profile["interior"]
    k_sl = lambda A, a, b: slice(int(np.argmax(A > a)), int(np.argmax(A > b)))
    s = (
        k_sl(Z, 0.0, I_box["z"][1] + 40.0),
        k_sl(Y, I_box["y"][0] - 18.0, I_box["y"][1] + 22.0),
        k_sl(X, I_box["x"][0] - 16.0, I_box["x"][1] + 18.0),
    )
    v = np.stack([a[s] for a in r["u"]]).astype(np.float32)
    T = np.maximum(r["T"][s], 0.0).astype(np.float32)
    sol = (c.fl == 1)[s]
    h = float(X[1] - X[0])

    idx = distance_transform_edt(sol, return_distances=False, return_indices=True)
    T_p = T[tuple(idx)]
    vm = max(1.0, float(np.percentile(np.abs(v[:, ~sol]), 99.99)))
    q = np.zeros(sol.shape + (4,), np.uint8)
    for k in range(3):
        a = v[k] * ~sol
        q[..., k] = np.round(np.sign(a) * np.sqrt(np.minimum(np.abs(a) / vm, 1.0)) * 127.0) + 128
    q[..., 3] = np.round(np.clip(T_p, 0.0, 51.0) * 5.0)

    head = {
        "name": name,
        "profile_id": profile["id"],
        "date": time.strftime("%Y/%m/%d %H:%M"),
        "grid": f"{h:g}mm GPU",
        "h": h,
        "lo": [float(X[s[2]][0] - h / 2.0), float(Y[s[1]][0] - h / 2.0), float(Z[s[0]][0] - h / 2.0)],
        "rad": o["Tin_rad"],
        "water": o["Thx_rad"],
        "gpu": o["Tin_gpu"],
        "room": room if room is not None else profile.get("ambient_c", 22.0),
        "watts": watts_map,
        "fans": {k: used_rpm[k] * used_dir[k] for k in used_rpm},
        "heat": o["heat_err"],
        "mass": 0.005,
        "n": list(sol.shape[::-1]),
        "vmax": vm,
        "studio_meta": studio_meta or {},
    }
    hb = json.dumps(head, ensure_ascii=False, default=float).encode("utf-8")
    blob = gzip.compress(b"AIR1" + struct.pack("<I", len(hb)) + hb + q.tobytes() + np.packbits(sol.ravel()).tobytes(), 5)
    Path(out_path).write_bytes(blob)
    return head
