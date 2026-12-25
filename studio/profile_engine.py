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
from scipy.ndimage import binary_opening, distance_transform_edt, label

ROOT_DIR = Path(__file__).resolve().parents[1]
SOLVER_DIR = ROOT_DIR / "solver"
GPU_EXE = SOLVER_DIR / "bin" / ("pc_cfd_gpu.exe" if os.name == "nt" else "pc_cfd_gpu")
KEX_FILE = SOLVER_DIR / "kex_defaults.json"

RHO_DEFAULT = 1.19
CP_AIR = 1006.0
MAXZ = 256
WALL_CODE0 = 9      # hx[] codes 9..11: air cell touching 1..3 case panels
WALL_U = 4.0        # W/(m2 K): inside film + 4 mm glass / 1 mm steel + outside film and radiation
HX_EXP = 0.5        # air-side UA ~ (core speed)^m; developing laminar flow in plate/louvred fins


def load_kex():
    if KEX_FILE.exists():
        return json.loads(KEX_FILE.read_text(encoding="utf-8"))
    return {}


def kex_for(table, kind, dx):
    """Bench-calibrated rotor loss factor, interpolated between the calibrated grid sizes."""
    pts = sorted((float(k.split("@")[1]), float(v)) for k, v in table.items() if k.startswith(kind + "@"))
    if not pts:
        return 3.95
    return float(np.interp(dx, [a for a, _ in pts], [b for _, b in pts]))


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
        self.hU = []
        self.hM = []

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

    def exch(self, mask, W, hv, u_ref=0.0, m=HX_EXP):
        """u_ref > 0: local conductance scales with (|u|/u_ref)^m; u_ref = 0: constant."""
        assert len(self.hW) < 8, "at most 8 heat exchangers"
        self.hW.append(float(W))
        self.hV.append(float(hv))
        self.hU.append(float(u_ref))
        self.hM.append(float(m))
        self.hx[mask & (self.fl == 0)] = len(self.hW)

    def write(self, fn):
        self.hd[3] = len(self.fans)
        self.hd[12] = len(self.hW)
        self.hd[13] = 1
        assert len(self.fans) <= 32, "at most 32 fans"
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
            f.write(self.hx.tobytes())
            for a in (self.hW, self.hV, self.hU, self.hM):
                f.write(struct.pack("8d", *(a + [0.0] * (8 - len(a)))))


def read_out(fn, rho=RHO_DEFAULT):
    with open(fn, "rb") as b:
        nx, ny, nz = struct.unpack("3i", b.read(12))
        nav, us, dx, ho = struct.unpack("4d", b.read(32))
        qa = np.frombuffer(b.read(256), dtype=np.float64).copy()
        a = [np.frombuffer(b.read(4 * nx * ny * nz), np.float32).reshape(nz, ny, nx).copy() for _ in range(6)]
        tr = np.frombuffer(b.read(144), np.float64) if b.read(4) == b"OAF2" else np.zeros(18)
    return dict(u=[a[0] * us, a[1] * us, a[2] * us], p=a[3] * us * us / 3.0 * rho,
                T=a[4], s2=a[5] * us * us, Q=qa * 3600.0, ho=ho, dx=dx, nav=nav,
                vin=float(tr[0]), vout=float(tr[1]), hxT=tr[2:10].copy(), hxUA=tr[10:18].copy())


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
        m &= inside & (c.hx == 0) & ~c.shell
        c.fl[m] = 1
        c.zn[m] = 0
        baffle_mask |= m
    return baffle_mask


def auto_us(profile, rpm_overrides=None):
    """Lattice speed: local peaks reach about twice a fan's free-delivery velocity and must stay well below
    the lattice sound speed, so strong fans get a proportionally shorter time step."""
    ov, v = rpm_overrides or {}, 0.0
    for f in profile["fans"]:
        r = float(ov.get(f["group"], ov.get(f["id"], f["rpm"])))
        v = max(v, float(f["qmax"]) / 3600.0 * r / float(f["rpm0"]) / (math.pi / 4e6 * (f["bore"] ** 2 - f["hub"] ** 2)))
    return max(40.0, 13.0 * v)


def build_from_profile(profile, dx=4.0, rpm_overrides=None, dir_overrides=None,
                       watts_overrides=None, baffles=None, us=None):
    """Build complete CFD Case directly from any JSON profile!"""
    KEX = load_kex()
    rho = float(profile.get("rho", RHO_DEFAULT))
    I_box = profile["interior"]
    ix0, ix1 = I_box["x"]; iy0, iy1 = I_box["y"]; iz0, iz1 = I_box["z"]
    pad = max(float(profile.get("room_margin", 60.0)), 10 * dx)     # air around the case [mm]
    desk_gap = float(profile.get("desk_gap", 23.0))
    box = ((ix0 - pad, ix1 + pad), (iy0 - pad, iy1 + pad), (0.0, iz1 + pad + 35.0))
    o = [b[0] for b in box]
    n = [int(round((b[1] - b[0]) / dx)) + 2 for b in box]
    X, Y, Z = [centers(n[i], dx, o[i]) for i in range(3)]
    c = Case(*n, dx * 1e-3, us=us or auto_us(profile, rpm_overrides), Cs=0.17, gb=0.0334, rho=rho, bc=(1, 1, 1, 1, 0, 1), heat=1, sponge=5)
    x, y, z = np.meshgrid(Z, Y, X, indexing="ij")[::-1]
    d = dx * 1e-3

    def B(b):
        # half-open, so boxes that touch in the profile also touch on the grid (no one-cell slits)
        return (x >= b[0]) & (x < b[1]) & (y >= b[2]) & (y < b[3]) & (z >= b[4]) & (z < b[5])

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

    def solid(b):
        """Cells of a solid box. A plate thinner than one cell still gets one full layer
        (otherwise walls, brackets and shroud panels silently vanish on coarse grids)."""
        idx = []
        for A, lo, hi in ((X, b[0], b[1]), (Y, b[2], b[3]), (Z, b[4], b[5])):
            k = np.where((A >= lo) & (A < hi))[0]
            idx.append(k if len(k) else np.array([int(np.argmin(np.abs(A - 0.5 * (lo + hi))))]))
        return np.ix_(idx[2], idx[1], idx[0])

    def walls_around(b, solids):
        """Outermost cell layer of every solid that reaches past box b: hollowing a part out must leave its thin walls."""
        keep = np.zeros(c.sh, bool)
        for s in solids:
            sb, ix = s["box"], solid(s["box"])
            for a in range(3):
                k = ix[2 - a].ravel()
                for beyond, layer in ((sb[2 * a] < b[2 * a], k[0]), (sb[2 * a + 1] > b[2 * a + 1], k[-1])):
                    if beyond:
                        t = [v.ravel() for v in ix]
                        t[2 - a] = np.array([layer])
                        keep[np.ix_(*t)] = True
        return keep

    # 1. Outer Case Shell (with optional curved glass front-left corner).
    # Panels are placed by cell index, so all six exist and meet at every grid size.
    near = lambda A, v: int(np.argmin(np.abs(A - v)))
    kx, ky, kz = [(near(A, lo), near(A, hi)) for A, (lo, hi) in ((X, (ix0, ix1)), (Y, (iy0, iy1)), (Z, (iz0, iz1)))]
    hull = (slice(kz[0], kz[1] + 1), slice(ky[0], ky[1] + 1), slice(kx[0], kx[1] + 1))
    c.shell = np.zeros(c.sh, bool)
    c.shell[hull] = True
    c.shell[kz[0] + 1:kz[1], ky[0] + 1:ky[1], kx[0] + 1:kx[1]] = False
    inner = np.zeros(c.sh, bool)
    inner[kz[0] + 1:kz[1], ky[0] + 1:ky[1], kx[0] + 1:kx[1]] = True

    cr_r = float(profile.get("front_corner_radius", 0.0))
    if cr_r > 0:
        cx_c, cy_c = ix0 + cr_r, iy0 + cr_r
        corner = np.zeros(c.sh, bool)
        corner[hull] = True
        corner &= (x < cx_c) & (y < cy_c)
        rr = np.hypot(x - cx_c, y - cy_c)
        out_c = corner & (rr >= cr_r + 1.4 * dx)
        c.shell[out_c] = False
        inner[out_c] = False
        ring = corner & (rr > cr_r - 0.3 * dx) & (rr < cr_r + 1.4 * dx)
        c.shell[ring] = True
        inner[ring] = False
    c.fl[c.shell] = 1
    I = {"openings": [], "warnings": []}

    # Desk feet & desk surface
    c.fl[0] = 1
    if desk_gap > 0:
        for fx in (ix0 + 18, ix1 - 18):
            for fy in (iy0 + 25, iy1 - 25):
                c.fl[B([fx - 12, fx + 12, fy - 15, fy + 15, 0, iz0])] = 1

    # 2. Shell Openings & Dust Filters (Idelchik porous model)
    kf, df = Klin(1.5, 1.2, rho)
    for op in profile.get("openings", []):
        ax = int(op["axis"])
        at = float(op["at"])
        o2 = [a for a in range(3) if a != ax]
        b2 = op["box"]
        coords = (x, y, z)
        m = sheet(ax, at, (coords[o2[0]] > b2[0]) & (coords[o2[0]] < b2[1]) &
                          (coords[o2[1]] > b2[2]) & (coords[o2[1]] < b2[3]))
        m &= c.shell
        if not m.any():
            I["warnings"].append(f"opening '{op['name']}' is not on a case panel (check axis/at)")
            continue
        sig = float(op.get("open", 0.55))
        has_df = bool(op.get("dust_filter", False))
        K_val = Kperf(sig) + (kf if has_df else 0.0)
        Dl_val = df if has_df else 0.0
        por(m, ax, K_val, Dl_val)
        I[op["name"]] = m
        I["openings"].append((op["name"], ax, 1 if at < 0.5 * (I_box["xyz"[ax]][0] + I_box["xyz"[ax]][1]) else -1, m))

    # 3. Internal Solids, Voids, Late Solids, Hoses
    shell0 = c.fl[c.shell].copy()
    for s in profile.get("solids", []):
        c.fl[solid(s["box"])] = 1
    for v in profile.get("voids", []):
        c.fl[B(v["box"]) & ~walls_around(v["box"], profile.get("solids", []))] = 0
    for s in profile.get("late_solids", []):
        c.fl[solid(s["box"])] = 1
    c.fl[c.shell] = shell0      # parts next to a panel must neither plug its vents nor cut new holes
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
        m = B(pz["box"]) & ~c.shell
        if pz.get("clear_solid", True):
            c.fl[m & ~walls_around(pz["box"], profile.get("solids", []))] = 0
        m = m & (c.fl == 0)
        if not m.any():
            continue
        c.zn[m] = c.zone(K=tuple(pz["K"]), L=float(pz["L"]), D=tuple(pz["D"]))
        if "hx" in pz:
            hx_id = pz["hx"]["id"]
            W_val = float(w_ov.get(hx_id, pz["hx"]["watts"]))
            ua = float(pz["hx"]["ua"])
            c.exch(m, W_val, ua / (m.sum() * d ** 3), float(pz["hx"].get("u_ref", 0.0)), float(pz["hx"].get("m", HX_EXP)))
            hx_meta[hx_id] = {"mask": m, "watts": W_val, "ua": ua, "index": len(c.hW) - 1,
                              "r_junction": pz["hx"].get("r_junction")}
            total_W += W_val
        I[pz["name"]] = m

    # 5. Custom 3D-Printable Baffles
    if baffles:
        I["baffle"] = apply_baffles(c, x, y, z, dx, baffles, I_box)

    # 6. Fans (all reversible centered in-housing!)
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
            c.fl[lay_c & (rad <= bore / 2.0) & (rad > hub / 2.0) & ~c.shell] = 0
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
        kex_v = kex_for(KEX, kex_kind, dx)
        cc = [float(np.interp(ctr[i], A, np.arange(len(A)))) for i, A in enumerate((X, Y, Z))]
        # sgn is the blade handedness relative to the flow axis. Turning a fan over is a rigid rotation,
        # so the axis and the spin flip together and the handedness stays the same.
        sgn = int(f.get("sgn", -1))
        c.fan(m, cc, nvec, float(f["qmax"]) * s, float(f["pmax"]) * s * s, kex=kex_v, rpm=r_val, sgn=sgn)
        F.append(fid)

    # 7. Fill air pockets that no opening can reach: nothing can carry their heat away.
    lab, _ = label(c.fl == 0)
    outer = set(np.unique(np.concatenate([lab[-1].ravel(), lab[:, 0].ravel(), lab[:, -1].ravel(), lab[:, :, 0].ravel(), lab[:, :, -1].ravel()]))) - {0}
    pocket = (lab > 0) & ~np.isin(lab, list(outer))
    c.fl[pocket] = 1; c.zn[pocket] = 0; c.hx[pocket] = 0
    I["pocket_cells"] = int(pocket.sum())
    for i, (hid, hm) in enumerate(hx_meta.items()):     # keep total UA exact after late geometry changes
        hm["mask"] = hm["mask"] & (c.fl == 0) & (c.hx == i + 1)
        c.hV[i] = hm["ua"] / (max(1, hm["mask"].sum()) * d ** 3)

    # 8. Declared vents must actually connect to the inside
    for name, ax, sg, m in I["openings"]:
        reach = np.zeros_like(m)
        n_in = max(1, int(round(8.0 / dx)))
        path = m.copy()
        for k in range(1, n_in + 1):
            path = np.roll(path, sg, axis=2 - ax) & (c.fl == 0)
        reach = path.sum() / max(1, m.sum())
        if reach < 0.05:
            I["warnings"].append(f"opening '{name}' is blocked from inside by a solid part")

    # 9. Heat sources. A part is close to isothermal, so its loss leaves where air moves past it: it is
    # coupled like a small heat exchanger (laminar plate film, h ~ |u|^0.5) instead of a fixed W/m3,
    # which would overheat stagnant crevices without limit. The rest of the board loss is spread out.
    cpu_w0 = next((float(p["hx"]["watts"]) for p in profile.get("porous_zones", []) if p.get("hx", {}).get("id") == "cpu"), 0.0)
    comp_W = 0.0
    roomy = binary_opening(c.fl == 0, np.ones((2, 2, 2), bool))     # a one-cell slit has no usable through-flow
    for cp in profile.get("components", []):
        bx = cp["box"]
        m = B([bx[0] - 6, bx[1] + 6, bx[2] - 6, bx[3] + 6, bx[4] - 6, bx[5] + 6]) & roomy & inner & (c.hx == 0)
        W_val = float(cp["watts"])
        comp_W += W_val
        if cp.get("scale_with") == "cpu" and cpu_w0 > 0:
            W_val *= float(w_ov.get("cpu", cpu_w0)) / cpu_w0
        if not m.any():
            I["warnings"].append(f"component '{cp['id']}' touches no air")
            continue
        c.exch(m, W_val, plate_h(1.0, float(cp["length_mm"]) * 1e-3) * float(cp["area_cm2"]) * 1e-4 / (m.sum() * d ** 3), 1.0)
        total_W += W_val
    for hs in profile.get("heat_sources", []):
        m = B(hs["box"]) & roomy
        if m.any():
            W_val = float(w_ov.get(hs["id"], hs["watts"]))
            if hs["id"] == "board":
                W_val = max(0.0, W_val - comp_W)        # the components are part of the board's loss
            c.q[m] += W_val / (m.sum() * d ** 3) / (rho * CP_AIR)
            total_W += W_val

    # 10. Heat lost through the case panels to the room
    U = float(profile.get("wall_U", WALL_U))
    panel = c.shell & (c.fl == 1)
    faces = np.zeros(c.sh, np.uint8)
    for a_ in range(3):
        for st in (1, -1):
            faces += np.roll(panel, st, axis=a_)
    w = inner & (c.fl == 0) & (c.hx == 0) & (faces > 0)
    c.hx[w] = WALL_CODE0 - 1 + np.minimum(faces[w], 3)
    c.hr[10] = U
    I["wall_U"] = U

    for msg in I["warnings"]:
        print(f"[profile warning] {msg}")
    return c, X, Y, Z, I, F, hx_meta, total_W, used_rpm, used_dir


def plate_h(v, L):
    """Mean laminar film coefficient of a plate of length L [m] in air of speed v [m/s]."""
    return 0.664 * math.sqrt(max(v, 1e-3) * L / 1.55e-5) * 0.71 ** (1 / 3) * 0.026 / L


def analyze_profile(profile, r, c, X, Y, Z, I, F, hx_meta, total_W, used_rpm, used_dir):
    x, y, z = np.meshgrid(Z, Y, X, indexing="ij")[::-1]
    fl = (c.fl == 0)
    o = {}
    for fid, q in zip(F, r["Q"]):
        o["Q_" + fid] = float(q)
    for hid, hm in hx_meta.items():
        i = hm["index"]
        o["Thx_" + hid] = float(r["hxT"][i])
        o["UA_" + hid] = float(r["hxUA"][i])
        if hm.get("r_junction") is not None:
            o["Tj_" + hid] = o["Thx_" + hid] + hm["watts"] * float(hm["r_junction"])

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
    n_f = np.where(c.hx >= WALL_CODE0, c.hx - WALL_CODE0 + 1.0, 0.0)
    o["wall_loss"] = float((n_f * r["T"]).sum() * I.get("wall_U", 0.0) * c.dx ** 2)
    o["total_W"] = total_W
    # Internal bookkeeping checks (energy and volume balance). They are NOT an error against measurements.
    o["heat_err"] = abs((o["heat_out"] + o["wall_loss"]) / max(total_W, 1.0) - 1.0)
    o["mass_err"] = abs(r["vout"] / r["vin"] - 1.0) if r.get("vin", 0.0) > 0 else None
    db, sr = calc_profile_noise(profile, used_rpm)
    o["noise_db"] = round(db, 2)
    o["sum_rpm"] = sr
    return o


def simulate(profile, dx=4.0, seconds=10.0, tag="run", avg_from=0.65, us=None, keep=False, **build_kw):
    """Build, solve and analyse one case. Returns (metrics, context) - context holds fields and grid."""
    wd = ROOT_DIR / "runs"
    wd.mkdir(parents=True, exist_ok=True)
    c, X, Y, Z, I, F, hx_meta, total_W, used_rpm, used_dir = build_from_profile(profile, dx=dx, us=us, **build_kw)
    bin_fn, out_fn = wd / f"{tag}.bin", wd / f"{tag}.out"
    c.write(bin_fn)
    steps = int(round(seconds / (c.dx / c.us)))
    pr = subprocess.run([str(GPU_EXE), str(bin_fn), str(out_fn), str(steps), str(int(round(steps * avg_from))), "-"],
                        capture_output=True, text=True)
    if pr.returncode != 0:
        raise RuntimeError(f"GPU solver failed: {pr.stdout} {pr.stderr}")
    r = read_out(out_fn, rho=float(profile.get("rho", RHO_DEFAULT)))
    o = analyze_profile(profile, r, c, X, Y, Z, I, F, hx_meta, total_W, used_rpm, used_dir)
    if not keep:
        for f in (bin_fn, out_fn, Path(str(out_fn) + ".log")):
            f.unlink(missing_ok=True)
    return o, dict(c=c, X=X, Y=Y, Z=Z, I=I, F=F, r=r, hx_meta=hx_meta, rpm=used_rpm, dirs=used_dir,
                   steps=steps, stdout=pr.stdout.strip())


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
        "mass": o.get("mass_err"),
        "wall_loss_w": round(o.get("wall_loss", 0.0), 1),
        "chips": {k[3:]: round(v, 1) for k, v in o.items() if k.startswith("Tj_")},
        "n": list(sol.shape[::-1]),
        "vmax": vm,
        "studio_meta": studio_meta or {},
    }
    hb = json.dumps(head, ensure_ascii=False, default=float).encode("utf-8")
    blob = gzip.compress(b"AIR1" + struct.pack("<I", len(hb)) + hb + q.tobytes() + np.packbits(sol.ravel()).tobytes(), 5)
    Path(out_path).write_bytes(blob)
    return head
