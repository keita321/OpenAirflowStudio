"""
OpenAirflow Studio — Universal Profile-Driven CFD & Procedural 3D Mesh Engine (MIT License)

Converts ANY PC case JSON profile (`profiles/*.json`) into:
  1. High-accuracy 3D LBM CFD grid (solids, 3-axis anisotropic porous media, Idelchik grilles,
     shell-safe actuator-disk P-Q + swirl fans, up to 24 heat exchangers, 3D-printable curved/flat baffles).
  2. 100% original procedural 3D shaded mesh + crisp wireframe edges for WebGL2 visualization
     (zero external CAD / proprietary assets required!).
  3. Comprehensive all-component thermal metrics, .air 3D export, and 2-manifold printable STL export.
"""
import base64, gzip, json, math, os, struct, subprocess, time
from pathlib import Path
import numpy as np
from scipy.interpolate import CubicSpline
from scipy.ndimage import binary_opening, distance_transform_edt, label

from stl_builder import (
    export_printable_stl_kit, load_stl_tris, normalize_custom_shape,
    primitives_to_tris, rasterize_baffles, transform_tris,
    tris_to_mesh_payload, voxelize_tris_to_grid,
)

ROOT_DIR = Path(__file__).resolve().parents[1]
SOLVER_DIR = ROOT_DIR / "solver"
GPU_EXE = SOLVER_DIR / "bin" / ("pc_cfd_gpu.exe" if os.name == "nt" else "pc_cfd_gpu")
KEX_FILE = SOLVER_DIR / "kex_defaults.json"

RHO_DEFAULT = 1.19
CP_AIR = 1006.0
MAXZ = 256
HX_MAX = 24
WALL_CODE0 = 25     # hx[] codes 25..27: air cell touching 1..3 case panels
WALL_U = 4.0        # W/(m2 K): inside film + 4 mm glass / 1 mm steel + outside film and radiation
HX_EXP = 0.5        # air-side UA ~ (core speed)^m; developing laminar flow in plate/louvred fins


def load_kex():
    if KEX_FILE.exists():
        return json.loads(KEX_FILE.read_text(encoding="utf-8"))
    return {}


def kex_for(table, kind, dx, thick_mm=None):
    """Bench-calibrated rotor loss factor, interpolated across grid sizes and adapted for non-standard thickness."""
    pts = sorted((float(k.split("@")[1]), float(v)) for k, v in table.items() if k.startswith(kind + "@"))
    base = float(np.interp(dx, [a for a, _ in pts], [b for _, b in pts])) if pts else 2.0
    if thick_mm is None:
        return base
    th_ref = 17.5 if kind == "gpu" else 25.0
    if abs(float(thick_mm) - th_ref) < 0.6:
        return base
    # Separate theoretical exit dynamic head (1.0) from discretised rotor shroud loss (base - 1.0)
    scale = float(np.clip((th_ref / max(float(thick_mm), 8.0)) ** 0.25, 0.75, 1.35))
    return 1.0 + max(0.2, base - 1.0) * scale


def Kperf(sig):
    """Idelchik perforated plate pressure-loss coefficient."""
    sig = float(np.clip(sig, 0.02, 1.0))
    return float((0.707 * (1.0 - sig) ** 0.375 + 1.0 - sig) ** 2 / sig ** 2)


def Klin(a, b, rho=RHO_DEFAULT):
    return b * 2.0 / rho, a / rho


def centers(n, dx, o):
    return (np.arange(n) - 0.5) * dx + o


def _fan_override(ov, fid, grp, default):
    """Individual fan ID ALWAYS takes precedence over fan group name."""
    if not ov:
        return default
    if fid in ov:
        return ov[fid]
    if grp in ov:
        return ov[grp]
    return default


def build_pq_table(pq_curve=None, pq_norm=None, qmax=1.0, pmax=1.0):
    """Resample a multi-point manufacturer P-Q curve onto 9 uniform normalized knots qv=0..1 using PCHIP.
    Accepts either `pq_curve` = [[Q_m3h, P_Pa], ...] at rpm0 or `pq_norm` = [[q/Qmax, P/Pmax], ...].
    Returns a 9-element list of normalized P/Pmax values, or None if not supplied."""
    if not pq_curve and not pq_norm:
        return None
    pts = []
    if pq_norm:
        for q, p in pq_norm:
            pts.append((float(q), float(p)))
    else:
        qm = max(float(qmax), 1e-6)
        pm = max(float(pmax), 1e-6)
        for q, p in pq_curve:
            pts.append((float(q) / qm, float(p) / pm))
    pts.sort(key=lambda t: t[0])
    # Deduplicate identical x-coordinates for PchipInterpolator
    xs, ys = [], []
    for q, p in pts:
        if xs and abs(q - xs[-1]) < 1e-6:
            ys[-1] = p
        else:
            xs.append(q)
            ys.append(p)
    if len(xs) < 2:
        return None
    if xs[0] > 1e-4:
        xs.insert(0, 0.0); ys.insert(0, 1.0)
    if xs[-1] < 1.0 - 1e-4:
        xs.append(1.0); ys.append(0.0)
    from scipy.interpolate import PchipInterpolator
    interp = PchipInterpolator(np.asarray(xs, dtype=np.float64), np.asarray(ys, dtype=np.float64), extrapolate=True)
    knots = np.linspace(0.0, 1.0, 9)
    vals = [float(v) for v in interp(knots)]
    return vals


class Case:
    def __init__(self, nx, ny, nz, dx, us=40.0, nu=1.55e-5, Cs=0.17, gb=0.0334, rho=RHO_DEFAULT,
                 bc=(1, 1, 1, 1, 1, 1), msub=2, sponge=5, uin=(0, 0, 0), heat=1):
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
        self.fan_pq = []
        self.hx = np.zeros(self.sh, np.uint8)
        self.hW = []
        self.hV = []
        self.hU = []
        self.hM = []

    def zone(self, K=(0, 0, 0), L=None, D=(0, 0, 0), fan=-1):
        if L is None:
            Lv = [self.dx, self.dx, self.dx]
        elif isinstance(L, (list, tuple, np.ndarray)):
            Lv = [max(float(v), 1e-6) for v in L]
        else:
            Lv = [max(float(L), 1e-6)] * 3
        dt = self.dx / self.us
        C = [float(k) / 2.0 / l_i * self.dx for k, l_i in zip(K, Lv)]
        d = [float(x) * dt for x in D]
        self.zones.append((C, d, fan))
        assert len(self.zones) <= MAXZ, f"at most {MAXZ} porous/fan zones"
        return len(self.zones) - 1

    def fan(self, mask, c, n, Qmax, Pmax, a=0.55, kex=2.0, rpm=0, eta=0.55, sgn=-1, pq_table=None):
        ax = int(np.argmax(np.abs(n)))
        prof = mask.sum(axis=tuple(i for i in range(3) if i != 2 - ax))
        area = float(prof[prof > 0].mean()) * self.dx ** 2
        L_act = float((prof > 0).sum()) * self.dx
        self.fans.append((Qmax / 3600.0, Pmax, a, kex, area, L_act,
                          rpm * 2.0 * np.pi / 60.0, eta if rpm else 0.0, *c, *n, sgn))
        self.fan_pq.append(list(pq_table)[:9] if pq_table is not None and len(pq_table) >= 9 else None)
        k = len(self.fans) - 1
        self.zn[mask] = self.zone(fan=k)
        return k

    def exch(self, mask, W, hv, u_ref=0.0, m=HX_EXP):
        """u_ref > 0: local conductance scales with (|u|/u_ref)^m; u_ref = 0: constant."""
        assert len(self.hW) < HX_MAX, f"at most {HX_MAX} heat exchangers"
        self.hW.append(float(W))
        self.hV.append(float(hv))
        self.hU.append(float(u_ref))
        self.hM.append(float(m))
        self.hx[mask & (self.fl == 0)] = len(self.hW)

    def write(self, fn):
        self.hd[3] = len(self.fans)
        self.hd[12] = len(self.hW)
        has_pq = any(t is not None for t in self.fan_pq)
        self.hd[13] = 3 if has_pq else 2  # format v2: 24 HX slots; v3: + 9-knot P-Q fan curve table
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
                f.write(struct.pack(f"{HX_MAX}d", *(a + [0.0] * (HX_MAX - len(a)))))
            if has_pq:
                pq_arr = np.zeros((32, 9), dtype=np.float32)
                use_arr = np.zeros(32, dtype=np.int32)
                for i in range(min(32, len(self.fan_pq))):
                    if self.fan_pq[i] is not None:
                        pq_arr[i] = self.fan_pq[i][:9]
                        use_arr[i] = 1
                f.write(pq_arr.tobytes())
                f.write(use_arr.tobytes())


def read_out(fn, rho=RHO_DEFAULT):
    raw = Path(fn).read_bytes()
    nx, ny, nz = struct.unpack_from("3i", raw, 0)
    nav, us, dx, ho = struct.unpack_from("4d", raw, 12)
    qa = np.frombuffer(raw, dtype=np.float64, count=32, offset=44).copy()
    N = nx * ny * nz
    off5 = 300 + 5 * 4 * N
    if len(raw) >= off5 + 404 and raw[off5:off5 + 4] == b"OAF3":
        a = [np.frombuffer(raw, np.float32, count=N, offset=300 + i * 4 * N).reshape(nz, ny, nx).copy() for i in range(5)]
        tr = np.frombuffer(raw, np.float64, count=50, offset=off5 + 4).copy()
        hxT, hxUA = tr[2:26].copy(), tr[26:50].copy()
    else:
        a = [np.frombuffer(raw, np.float32, count=N, offset=300 + i * 4 * N).reshape(nz, ny, nx).copy() for i in range(6)]
        off6 = 300 + 6 * 4 * N
        tr = np.frombuffer(raw, np.float64, count=18, offset=off6 + 4).copy() if raw[off6:off6 + 4] == b"OAF2" else np.zeros(18)
        hxT, hxUA = np.pad(tr[2:10], (0, 16)), np.pad(tr[10:18], (0, 16))
    return dict(u=[a[0] * us, a[1] * us, a[2] * us], p=a[3] * us * us / 3.0 * rho,
                T=a[4], Q=qa * 3600.0, ho=ho, dx=dx, nav=nav,
                vin=float(tr[0]), vout=float(tr[1]), hxT=hxT, hxUA=hxUA)


def load_profile(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def detect_cooling_mode(profile):
    """Detect 'wind_tunnel', 'liquid' (AIO/radiator) vs 'air' (tower air cooler) from profile metadata."""
    if str(profile.get("mode", "pc_case")).lower() == "wind_tunnel":
        return "wind_tunnel"
    if profile.get("cooling"):
        return str(profile["cooling"]).lower()
    names = " ".join(p.get("name", "").lower() for p in profile.get("porous_zones", []))
    if "rad" in names or profile.get("hoses"):
        return "liquid"
    return "air"


FAN_SIZE_PRESETS = {
    80:  {"size": 80,  "bore": 75,  "hub": 28, "thick": 25.0, "qmax": 48.0,  "pmax": 18.0, "rpm0": 2200, "noise_db": 22.0},
    92:  {"size": 92,  "bore": 86,  "hub": 32, "thick": 25.0, "qmax": 64.0,  "pmax": 20.0, "rpm0": 2000, "noise_db": 22.8},
    120: {"size": 120, "bore": 114, "hub": 43, "thick": 25.0, "qmax": 102.0, "pmax": 24.0, "rpm0": 1800, "noise_db": 24.5},
    140: {"size": 140, "bore": 134, "hub": 48, "thick": 25.0, "qmax": 135.0, "pmax": 21.0, "rpm0": 1500, "noise_db": 24.8},
    160: {"size": 160, "bore": 152, "hub": 54, "thick": 28.0, "qmax": 175.0, "pmax": 20.0, "rpm0": 1350, "noise_db": 25.5},
    200: {"size": 200, "bore": 190, "hub": 64, "thick": 30.0, "qmax": 230.0, "pmax": 16.0, "rpm0": 1000, "noise_db": 24.0},
}


def apply_custom_fans(profile, custom_fans):
    """Return a shallow-copied profile with user-edited/added/resized fans applied (non-destructive)."""
    if custom_fans is None:
        return profile
    p2 = dict(profile)
    cleaned = []
    for idx, cf in enumerate(custom_fans[:32]):
        if cf.get("disabled") or cf.get("deleted"):
            continue
        sz = max(40.0, min(300.0, float(cf.get("size", 120.0))))
        preset = FAN_SIZE_PRESETS.get(int(round(sz)), FAN_SIZE_PRESETS[120])
        scale_area = (sz / float(preset["size"])) ** 2
        fid = str(cf.get("id") or f"custom_fan_{idx + 1}")
        grp = str(cf.get("group") or fid)
        ctr = cf.get("center") or [cf.get("x", 0.0), cf.get("y", 0.0), cf.get("z", 200.0)]
        cleaned.append({
            "id": fid,
            "name": str(cf.get("name") or fid),
            "group": grp,
            "axis": int(cf.get("axis", 1)) % 3,
            "dir": -1 if int(cf.get("dir", 1)) < 0 else 1,
            "reversible": bool(cf.get("reversible", True)),
            "center": [float(ctr[0]), float(ctr[1]), float(ctr[2])],
            "size": sz,
            "bore": float(cf.get("bore", round(sz * 0.94, 1))),
            "hub": float(cf.get("hub", round(sz * 0.35, 1))),
            "thick": max(8.0, min(60.0, float(cf.get("thick", preset["thick"])))),
            "qmax": max(5.0, float(cf.get("qmax", round(preset["qmax"] * scale_area, 1)))),
            "pmax": max(1.0, float(cf.get("pmax", preset["pmax"]))),
            "rpm0": max(200.0, float(cf.get("rpm0", preset["rpm0"]))),
            "rpm": max(0.0, float(cf.get("rpm", preset["rpm0"] * 0.75))),
            "noise_db": float(cf.get("noise_db", preset["noise_db"])),
            "frame": bool(cf.get("frame", True)),
            "clear_through": float(cf.get("clear_through", 0.0)),
            "exclude_from_case_noise": bool(cf.get("exclude_from_case_noise", False)),
            "sgn": int(cf.get("sgn", -1)),
            **({"pq_curve": cf["pq_curve"]} if cf.get("pq_curve") else {}),
            **({"pq_norm": cf["pq_norm"]} if cf.get("pq_norm") else {}),
            **({"color": cf["color"]} if cf.get("color") else {}),
        })
    p2["fans"] = cleaned
    return p2


def calc_profile_noise(profile, rpm_overrides=None):
    """5th-power acoustic fan-law index for any profile's case fans."""
    rpm_ov = rpm_overrides or {}
    e = 0.0
    sum_rpm = 0.0
    for f in profile["fans"]:
        if f.get("exclude_from_case_noise"):
            continue
        r = float(_fan_override(rpm_ov, f["id"], f["group"], f["rpm"]))
        sum_rpm += r
        if r > 10.0 and f.get("noise_db", 0) > 0:
            e += 10.0 ** ((f["noise_db"] + 50.0 * math.log10(r / f["rpm0"])) / 10.0)
    return (10.0 * math.log10(e) if e > 0 else 0.0), int(round(sum_rpm))


def apply_baffles(c, x, y, z, dx, baffles, interior):
    return rasterize_baffles(c, x, y, z, dx, baffles, interior)


def auto_us(profile, rpm_overrides=None, wind_speed_ms=None):
    """Lattice speed: local peaks reach about twice a fan's free-delivery velocity and must stay well below
    the lattice sound speed, so strong fans or high wind-tunnel speeds get a proportionally shorter time step."""
    ov, v = rpm_overrides or {}, 0.0
    for f in profile.get("fans", []):
        r = float(_fan_override(ov, f["id"], f["group"], f["rpm"]))
        area_m2 = max(1e-5, math.pi / 4e6 * (float(f["bore"]) ** 2 - float(f["hub"]) ** 2))
        v = max(v, float(f["qmax"]) / 3600.0 * r / max(1.0, float(f["rpm0"])) / area_m2)
    u_fan = 13.0 * v
    u_wind = 0.0
    if str(profile.get("mode", "pc_case")).lower() == "wind_tunnel":
        ws = float(wind_speed_ms if wind_speed_ms is not None else profile.get("wind_speed_ms", 15.0))
        u_wind = 12.0 * abs(ws)
    return max(40.0, u_fan, u_wind)


def _resolve_stl_object_tris(obj):
    raw_path = obj.get("path") or ""
    if not raw_path:
        return None
    p = Path(raw_path)
    if not p.is_absolute():
        p = (ROOT_DIR / p).resolve()
    if not p.is_file():
        return None
    tris = load_stl_tris(p)
    return transform_tris(
        tris,
        center=obj.get("center", (0.0, 0.0, 0.0)),
        target_length_mm=obj.get("length_mm"),
        scale=float(obj.get("scale", 1.0)),
        rot_deg=obj.get("rot_deg", (0.0, 0.0, 0.0)),
        ground_z=obj.get("ground_z"),
    )


def build_from_profile(profile, dx=4.0, rpm_overrides=None, dir_overrides=None,
                       watts_overrides=None, baffles=None, us=None,
                       custom_fans=None, wind_speed_ms=None, stl_objects=None):
    """Build complete CFD Case directly from any JSON profile (PC case OR universal wind tunnel)!"""
    profile = apply_custom_fans(profile, custom_fans)
    mode = str(profile.get("mode", "pc_case")).lower()
    if mode == "wind_tunnel":
        return _build_wind_tunnel(profile, dx=dx, rpm_overrides=rpm_overrides, dir_overrides=dir_overrides,
                                  watts_overrides=watts_overrides, baffles=baffles, us=us,
                                  wind_speed_ms=wind_speed_ms, stl_objects=stl_objects)
    KEX = load_kex()
    rho = float(profile.get("rho", RHO_DEFAULT))
    I_box = profile["interior"]
    ix0, ix1 = [float(v) for v in I_box["x"]]
    iy0, iy1 = [float(v) for v in I_box["y"]]
    iz0, iz1 = [float(v) for v in I_box["z"]]
    pad = max(float(profile.get("room_margin", 60.0)), 10 * dx)
    desk_gap = max(0.0, float(profile.get("desk_gap", 23.0)))
    z_desk = iz0 - desk_gap
    box = ((ix0 - pad, ix1 + pad), (iy0 - pad, iy1 + pad), (z_desk, iz1 + pad + 35.0))
    o = [b[0] for b in box]
    n = [int(round((b[1] - b[0]) / dx)) + 2 for b in box]
    X, Y, Z = [centers(n[i], dx, o[i]) for i in range(3)]
    c = Case(*n, dx * 1e-3, us=us or auto_us(profile, rpm_overrides), Cs=0.17, gb=0.0334, rho=rho,
             bc=(1, 1, 1, 1, 0, 1), msub=2, heat=1, sponge=5)
    x, y, z = np.meshgrid(Z, Y, X, indexing="ij")[::-1]
    d = dx * 1e-3

    def B(b):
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
        idx = []
        for A, lo, hi in ((X, b[0], b[1]), (Y, b[2], b[3]), (Z, b[4], b[5])):
            k = np.where((A >= lo) & (A < hi))[0]
            idx.append(k if len(k) else np.array([int(np.argmin(np.abs(A - 0.5 * (lo + hi))))]))
        return np.ix_(idx[2], idx[1], idx[0])

    def walls_around(b, solids):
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

    # 1. Outer Case Shell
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
    I = {"openings": [], "warnings": [], "z_desk": z_desk, "inner": inner}

    # Validate override keys up front so typos never fail silently
    valid_fan_keys = {f["id"] for f in profile.get("fans", [])} | {f["group"] for f in profile.get("fans", [])}
    for kind_lbl, ov_map in (("fan rpm", rpm_overrides), ("fan dir", dir_overrides)):
        for k in (ov_map or {}):
            if k not in valid_fan_keys:
                I["warnings"].append(f"unknown {kind_lbl} override key '{k}' (valid: {sorted(valid_fan_keys)})")
    valid_watt_keys = (
        {pz["hx"]["id"] for pz in profile.get("porous_zones", []) if "hx" in pz}
        | {hs["id"] for hs in profile.get("heat_sources", [])}
        | {cp["id"] for cp in profile.get("components", [])}
    )
    for k in (watts_overrides or {}):
        if k not in valid_watt_keys:
            I["warnings"].append(f"unknown watts override key '{k}' (valid: {sorted(valid_watt_keys)})")

    # Desk feet & desk surface (works identically regardless of Z origin!)
    c.fl[0] = 1
    if desk_gap > 0:
        fx_in = min(18.0, 0.2 * (ix1 - ix0))
        fy_in = min(25.0, 0.2 * (iy1 - iy0))
        fw_x = min(12.0, 0.65 * fx_in)
        fw_y = min(15.0, 0.60 * fy_in)
        for fx in (ix0 + fx_in, ix1 - fx_in):
            for fy in (iy0 + fy_in, iy1 - fy_in):
                c.fl[B([fx - fw_x, fx + fw_x, fy - fw_y, fy + fw_y, z_desk, iz0]) & ~c.shell] = 1

    # 2. Shell Openings & Dust Filters (Idelchik porous model)
    kf, df = Klin(1.5, 1.2, rho)
    shell_bounds = ((ix0, ix1, kx[0], kx[1]), (iy0, iy1, ky[0], ky[1]), (iz0, iz1, kz[0], kz[1]))
    snap_tol = max(2.5, 0.75 * dx)
    for op in profile.get("openings", []):
        ax = int(op["axis"])
        at = float(op["at"])
        lo_w, hi_w, k_lo, k_hi = shell_bounds[ax]
        if abs(at - lo_w) <= snap_tol and abs(at - lo_w) <= abs(at - hi_w):
            k_op = k_lo
        elif abs(at - hi_w) <= snap_tol:
            k_op = k_hi
        else:
            k_op = near((X, Y, Z)[ax], at)
        o2 = [a for a in range(3) if a != ax]
        b2 = op["box"]
        coords = (x, y, z)
        m2d = ((coords[o2[0]] >= b2[0]) & (coords[o2[0]] < b2[1]) &
               (coords[o2[1]] >= b2[2]) & (coords[o2[1]] < b2[3]))
        if not m2d.any():
            m2d = np.ones(c.sh, bool)
            for j_o, a_o in enumerate(o2):
                lo_b, hi_b = float(b2[2 * j_o]), float(b2[2 * j_o + 1])
                sl_a = (coords[a_o] >= lo_b) & (coords[a_o] < hi_b)
                if not sl_a.any():
                    k_n = near((X, Y, Z)[a_o], 0.5 * (lo_b + hi_b))
                    sl_a = np.zeros(c.sh, bool)
                    s_n = [slice(None)] * 3
                    s_n[2 - a_o] = k_n
                    sl_a[tuple(s_n)] = True
                m2d &= sl_a
        m = np.zeros(c.sh, bool)
        s_op = [slice(None)] * 3
        s_op[2 - ax] = k_op
        m[tuple(s_op)] = m2d[tuple(s_op)]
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
    c.fl[c.shell] = shell0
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
                c.fl[sl] = np.where((r2 < rad ** 2) & ~c.shell[sl], 1, c.fl[sl])

    # 4. Porous Media & Heat Exchangers (supports 3-axis L=[Lx,Ly,Lz] or automatic box thickness!)
    w_ov = watts_overrides or {}
    hx_meta = {}
    total_W = 0.0
    for pz in profile.get("porous_zones", []):
        bx = pz["box"]
        m = B(bx) & ~c.shell
        if not m.any():
            m_thin = np.zeros(c.sh, bool)
            m_thin[solid(bx)] = True
            m = m_thin & ~c.shell
        if pz.get("clear_solid", True):
            c.fl[m & ~walls_around(bx, profile.get("solids", []))] = 0
        m = m & (c.fl == 0)
        if not m.any():
            I["warnings"].append(f"porous_zone '{pz.get('name', '?')}' has zero fluid cells (check box/solids)")
            continue
        raw_L = pz.get("L", "auto")
        if raw_L is None or raw_L == "auto":
            L_val = [(bx[1] - bx[0]) * 1e-3, (bx[3] - bx[2]) * 1e-3, (bx[5] - bx[4]) * 1e-3]
        elif isinstance(raw_L, (list, tuple)):
            L_val = [float(v) for v in raw_L]
        else:
            L_val = float(raw_L)
        c.zn[m] = c.zone(K=tuple(pz["K"]), L=L_val, D=tuple(pz["D"]))
        if "hx" in pz:
            hx_id = pz["hx"]["id"]
            W_val = float(w_ov.get(hx_id, pz["hx"]["watts"]))
            ua = float(pz["hx"]["ua"])
            c.exch(m, W_val, ua / (m.sum() * d ** 3), float(pz["hx"].get("u_ref", 0.0)), float(pz["hx"].get("m", HX_EXP)))
            hx_meta[hx_id] = {"mask": m, "watts": W_val, "ua": ua, "index": len(c.hW) - 1,
                              "r_junction": pz["hx"].get("r_junction")}
            total_W += W_val
        I[pz["name"]] = m

    # 5. Custom 3D-Printable Baffles (unified spline & 3-axis rotation math!)
    if baffles:
        I["baffle"] = apply_baffles(c, x, y, z, dx, baffles, I_box)

    # 6. Fans (shell-protected: flush-mounted case fans NEVER erase c.shell dust filters or punch panel holes!)
    rpm_ov = rpm_overrides or {}
    dir_ov = dir_overrides or {}
    F = []
    used_rpm = {}
    used_dir = {}
    P_grid = (x, y, z)
    for f in profile["fans"]:
        fid, grp = f["id"], f["group"]
        r_val = float(_fan_override(rpm_ov, fid, grp, f["rpm"]))
        d_val = int(_fan_override(dir_ov, fid, grp, f["dir"]))
        used_rpm[fid] = r_val
        used_dir[fid] = d_val
        ax = int(f["axis"])
        ctr = f["center"]
        size, bore, hub, th = float(f["size"]), float(f["bore"]), float(f["hub"]), float(f.get("thick", 25.0))
        o2 = [i for i in range(3) if i != ax]
        dist = [P_grid[i] - ctr[i] for i in range(3)]
        rad = np.hypot(dist[o2[0]], dist[o2[1]])
        lay = (np.abs(dist[ax]) <= th / 2.0) & ~c.shell
        if f.get("frame", True):
            c.fl[lay & (np.maximum(np.abs(dist[o2[0]]), np.abs(dist[o2[1]])) <= size / 2.0) & (rad > bore / 2.0)] = 1
        if hub > 0.0:
            c.fl[lay & (rad <= hub / 2.0)] = 1
        clear_pad = float(f.get("clear_through", 0.0))
        if clear_pad > 0:
            lay_c = (np.abs(dist[ax]) <= th / 2.0 + clear_pad) & ~c.shell
            c.fl[lay_c & (rad <= bore / 2.0) & (rad > hub / 2.0)] = 0
        m = lay & (rad <= bore / 2.0) & ((rad > hub / 2.0) if hub > 0.0 else True)
        if not m.any():
            I["warnings"].append(f"fan '{fid}' has zero fluid cells inside case shell (check center/thick)")
            continue
        c.fl[m] = 0
        I[f"fan_{fid}"] = m
        if r_val <= 1.0:
            K_s = [0.0, 0.0, 0.0]; K_s[ax] = 2.5
            c.zn[m] = c.zone(K=K_s, L=th * 1e-3)
            continue
        s = r_val / float(f["rpm0"])
        nvec = [0.0, 0.0, 0.0]; nvec[ax] = float(d_val)
        kex_kind = "side" if size >= 135 else ("gpu" if size <= 110 else "top")
        kex_v = kex_for(KEX, kex_kind, dx, thick_mm=th)
        cc = [float(np.interp(ctr[i], A, np.arange(len(A)))) for i, A in enumerate((X, Y, Z))]
        sgn = int(f.get("sgn", -1))
        pq_tbl = build_pq_table(f.get("pq_curve"), f.get("pq_norm"), float(f["qmax"]), float(f["pmax"]))
        c.fan(m, cc, nvec, float(f["qmax"]) * s, float(f["pmax"]) * s * s,
              a=float(f.get("curve_a", 0.55)), kex=kex_v, rpm=r_val, sgn=sgn, pq_table=pq_tbl)
        F.append(fid)

    # 7. Fill air pockets that no opening can reach
    lab, _ = label(c.fl == 0)
    outer = set(np.unique(np.concatenate([lab[-1].ravel(), lab[:, 0].ravel(), lab[:, -1].ravel(), lab[:, :, 0].ravel(), lab[:, :, -1].ravel()]))) - {0}
    pocket = (lab > 0) & ~np.isin(lab, list(outer))
    c.fl[pocket] = 1; c.zn[pocket] = 0; c.hx[pocket] = 0
    I["pocket_cells"] = int(pocket.sum())
    for i, (hid, hm) in enumerate(hx_meta.items()):
        hm["mask"] = hm["mask"] & (c.fl == 0) & (c.hx == i + 1)
        c.hV[i] = hm["ua"] / (max(1, hm["mask"].sum()) * d ** 3)

    # 8. Declared vents must actually connect to the inside
    for name, ax, sg, m in I["openings"]:
        n_in = max(1, int(round(8.0 / dx)))
        path = m.copy()
        for _ in range(1, n_in + 1):
            path = np.roll(path, sg, axis=2 - ax) & (c.fl == 0)
        reach = path.sum() / max(1, m.sum())
        if reach < 0.05:
            I["warnings"].append(f"opening '{name}' is blocked from inside by a solid part (add a void or fan clear_through)")

    # 9. Heat sources & board components (up to HX_MAX=24 total exchangers!)
    cpu_w0 = next((float(p["hx"]["watts"]) for p in profile.get("porous_zones", []) if p.get("hx", {}).get("id") == "cpu"), 0.0)
    comp_W_base_placed = 0.0
    roomy = binary_opening(c.fl == 0, np.ones((2, 2, 2), bool))
    cpad = max(6.0, 1.5 * dx)
    for cp in profile.get("components", []):
        bx = cp["box"]
        cbox = [bx[0] - cpad, bx[1] + cpad, bx[2] - cpad, bx[3] + cpad, bx[4] - cpad, bx[5] + cpad]
        m = B(cbox) & roomy & inner & (c.hx == 0)
        if not m.any():
            m = B(cbox) & (c.fl == 0) & inner & (c.hx == 0)
        w_base = float(cp["watts"])
        W_val = float(w_ov.get(cp["id"], w_base))
        if cp["id"] not in w_ov and cp.get("scale_with") == "cpu" and cpu_w0 > 0:
            W_val *= float(w_ov.get("cpu", cpu_w0)) / cpu_w0
        if not m.any():
            I["warnings"].append(f"component '{cp['id']}' touches no air")
            continue
        comp_W_base_placed += w_base
        c.exch(m, W_val, plate_h(1.0, float(cp["length_mm"]) * 1e-3) * float(cp["area_cm2"]) * 1e-4 / (m.sum() * d ** 3), 1.0)
        total_W += W_val
    for hs in profile.get("heat_sources", []):
        m = B(hs["box"]) & roomy
        if not m.any():
            m = B(hs["box"]) & (c.fl == 0) & inner
        if not m.any():
            m_thin = np.zeros(c.sh, bool)
            m_thin[solid(hs["box"])] = True
            m = m_thin & (c.fl == 0) & inner
        if m.any():
            W_val = float(w_ov.get(hs["id"], hs["watts"]))
            if hs["id"] == "board":
                W_val = max(0.0, W_val - comp_W_base_placed)
            c.q[m] += W_val / (m.sum() * d ** 3) / (rho * CP_AIR)
            total_W += W_val
        else:
            I["warnings"].append(f"heat_source '{hs.get('id', '?')}' touches no air")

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


def _build_wind_tunnel(profile, dx=4.0, rpm_overrides=None, dir_overrides=None,
                       watts_overrides=None, baffles=None, us=None,
                       wind_speed_ms=None, stl_objects=None):
    """Build an open wind-tunnel CFD Case for cars, motorcycles, wings, drones, or any uploaded .stl."""
    KEX = load_kex()
    rho = float(profile.get("rho", RHO_DEFAULT))
    I_box = profile["interior"]
    ix0, ix1 = [float(v) for v in I_box["x"]]
    iy0, iy1 = [float(v) for v in I_box["y"]]
    iz0, iz1 = [float(v) for v in I_box["z"]]
    v_wind = float(wind_speed_ms if wind_speed_ms is not None else profile.get("wind_speed_ms", 15.0))
    v_wind = max(0.5, min(90.0, v_wind))
    ground_plane = bool(profile.get("ground_plane", True))
    has_heat = bool(profile.get("heat_sources") or profile.get("components") or
                    any("hx" in p for p in profile.get("porous_zones", [])))

    o = [ix0, iy0, iz0]
    n = [int(round((ix1 - ix0) / dx)) + 2, int(round((iy1 - iy0) / dx)) + 2, int(round((iz1 - iz0) / dx)) + 2]
    X, Y, Z = [centers(n[i], dx, o[i]) for i in range(3)]
    bc = (1, 1, 3, 1, 0 if ground_plane else 1, 1)  # -Y velocity inlet, +Y open outlet, -Z ground/open
    c = Case(*n, dx * 1e-3, us=us or auto_us(profile, rpm_overrides, wind_speed_ms=v_wind),
             Cs=0.17, gb=0.0334 if has_heat else 0.0, rho=rho,
             bc=bc, msub=2, sponge=6, uin=(0.0, v_wind, 0.0), heat=1 if has_heat else 0)
    x, y, z = np.meshgrid(Z, Y, X, indexing="ij")[::-1]
    d = dx * 1e-3
    c.shell = np.zeros(c.sh, dtype=bool)
    I = {"openings": [], "warnings": [], "z_desk": iz0, "inner": np.ones(c.sh, bool),
         "mode": "wind_tunnel", "wind_speed_ms": v_wind}

    def B(b):
        return (x >= b[0]) & (x < b[1]) & (y >= b[2]) & (y < b[3]) & (z >= b[4]) & (z < b[5])

    def solid(b):
        idx = []
        for A, lo, hi in ((X, b[0], b[1]), (Y, b[2], b[3]), (Z, b[4], b[5])):
            k = np.where((A >= lo) & (A < hi))[0]
            idx.append(k if len(k) else np.array([int(np.argmin(np.abs(A - 0.5 * (lo + hi))))]))
        return np.ix_(idx[2], idx[1], idx[0])

    # 1. Ground road surface (z=0)
    if ground_plane:
        c.fl[0] = 1

    # 2. Procedural test-object solids & streamlined aero primitives
    for s in profile.get("solids", []):
        c.fl[solid(s["box"])] = 1
    aero_prims = list(profile.get("aero_primitives", []))
    if aero_prims:
        apply_baffles(c, x, y, z, dx, aero_prims, I_box)

    # 3. External STL 3D models (cars, motorcycles, aero parts, etc.)
    all_stls = list(profile.get("stl_objects", [])) + list(stl_objects or [])
    for obj in all_stls:
        tris = _resolve_stl_object_tris(obj)
        if tris is None or len(tris) == 0:
            I["warnings"].append(f"STL object '{obj.get('path', '?')}' could not be loaded")
            continue
        m_stl = voxelize_tris_to_grid(tris, X, Y, Z)
        if not m_stl.any():
            I["warnings"].append(f"STL object '{obj.get('path', '?')}' fell outside wind-tunnel bounds")
        else:
            c.fl[m_stl] = 1

    # 4. Voids (wheel wells, intakes, radiator ducts)
    for v in profile.get("voids", []):
        c.fl[B(v["box"])] = 0

    # 5. Optional porous zones (car radiator / intercooler / grille) & HX
    hx_meta, total_W = {}, 0.0
    w_ov = watts_overrides or {}
    for pz in profile.get("porous_zones", []):
        bx = pz["box"]
        m = B(bx)
        if pz.get("clear_solid", True):
            c.fl[m] = 0
        m &= (c.fl == 0)
        if not m.any():
            continue
        raw_L = pz.get("L", "auto")
        L = [(bx[1] - bx[0]) * 1e-3, (bx[3] - bx[2]) * 1e-3, (bx[5] - bx[4]) * 1e-3] if raw_L in (None, "auto") else raw_L
        c.zn[m] = c.zone(K=pz["K"], D=pz.get("D", [0.0, 0.0, 0.0]), L=L)
        if "hx" in pz:
            hid = pz["hx"]["id"]
            W_val = float(w_ov.get(hid, pz["hx"]["watts"]))
            ua = float(pz["hx"]["ua"])
            c.exch(m, W_val, ua / (m.sum() * d ** 3), float(pz["hx"].get("u_ref", 0.0)), float(pz["hx"].get("m", HX_EXP)))
            hx_meta[hid] = {"mask": m, "watts": W_val, "ua": ua, "index": len(c.hW) - 1, "r_junction": None}
            total_W += W_val

    # 6. User-added aero spoilers / diffusers / winglets / custom shapes
    if baffles:
        I["baffle"] = apply_baffles(c, x, y, z, dx, baffles, I_box)

    # 7. Optional cooling fans (e.g. radiator puller fan)
    rpm_ov, dir_ov = rpm_overrides or {}, dir_overrides or {}
    F, used_rpm, used_dir = [], {}, {}
    P_grid = (x, y, z)
    for f in profile.get("fans", []):
        fid, grp = f["id"], f["group"]
        r_val = float(_fan_override(rpm_ov, fid, grp, f["rpm"]))
        d_val = int(_fan_override(dir_ov, fid, grp, f["dir"]))
        used_rpm[fid] = r_val; used_dir[fid] = d_val
        ax = int(f["axis"]); ctr = f["center"]
        size, bore, hub, th = float(f["size"]), float(f["bore"]), float(f["hub"]), float(f.get("thick", 25.0))
        o2 = [i for i in range(3) if i != ax]
        dist = [P_grid[i] - ctr[i] for i in range(3)]
        rad = np.hypot(dist[o2[0]], dist[o2[1]])
        lay = np.abs(dist[ax]) <= th / 2.0
        m = lay & (rad <= bore / 2.0) & ((rad > hub / 2.0) if hub > 0.0 else True)
        if not m.any() or r_val <= 1.0:
            continue
        c.fl[m] = 0
        s = r_val / float(f["rpm0"])
        nvec = [0.0, 0.0, 0.0]; nvec[ax] = float(d_val)
        kex_v = kex_for(KEX, "side" if size >= 135 else ("gpu" if size <= 110 else "top"), dx, thick_mm=th)
        cc = [float(np.interp(ctr[i], A, np.arange(len(A)))) for i, A in enumerate((X, Y, Z))]
        pq_tbl = build_pq_table(f.get("pq_curve"), f.get("pq_norm"), float(f["qmax"]), float(f["pmax"]))
        c.fan(m, cc, nvec, float(f["qmax"]) * s, float(f["pmax"]) * s * s,
              a=float(f.get("curve_a", 0.55)), kex=kex_v, rpm=r_val, sgn=int(f.get("sgn", -1)), pq_table=pq_tbl)
        F.append(fid)

    # Keep inlet & outlet boundary slabs open so the freestream never gets blocked at the wall
    c.fl[:, :2, :] = 0
    c.fl[:, -2:, :] = 0
    if ground_plane:
        c.fl[0] = 1
    obj_mask = (c.fl == 1).copy()
    if ground_plane:
        obj_mask[0] = False
    I["aero_obj"] = obj_mask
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
    for f in profile.get("fans", []):
        o.setdefault("Q_" + f["id"], 0.0)
    for hid, hm in hx_meta.items():
        i = hm["index"]
        o["Thx_" + hid] = float(r["hxT"][i])
        o["UA_" + hid] = float(r["hxUA"][i])
        if hm.get("r_junction") is not None:
            o["Tj_" + hid] = o["Thx_" + hid] + hm["watts"] * float(hm["r_junction"])

    dx_mm = float(X[1] - X[0]) if len(X) > 1 else 4.0
    for pname, pbox in profile.get("probes", {}).items():
        m = ((x >= pbox[0]) & (x <= pbox[1]) &
             (y >= pbox[2]) & (y <= pbox[3]) &
             (z >= pbox[4]) & (z <= pbox[5]) & fl)
        if not m.any():
            h_p = 0.5 * dx_mm + 1e-6
            m = ((x >= pbox[0] - h_p) & (x <= pbox[1] + h_p) &
                 (y >= pbox[2] - h_p) & (y <= pbox[3] + h_p) &
                 (z >= pbox[4] - h_p) & (z <= pbox[5] + h_p) & fl)
        o["T_" + pname] = float(r["T"][m].mean()) if m.any() else 0.0

    o["Thx_rad"] = o.get("Thx_cpu", o.get("T_rad_in", 0.0))
    o["Tin_rad"] = o.get("T_rad_in", o.get("T_cpu_in", 0.0))
    o["Tin_gpu"] = o.get("T_gpu_in", 0.0)
    o["Thx_gpu"] = o.get("Thx_gpu", o["Tin_gpu"])
    o["Tvrm"] = o.get("T_vrm", 0.0)
    o["Tmem"] = o.get("T_mem", 0.0)
    o["Tpch"] = o.get("T_pch", 0.0)
    if "inner" in I:
        m_int = I["inner"] & fl
    else:
        I_box = profile["interior"]
        m_int = (x > I_box["x"][0] + 2) & (x < I_box["x"][1] - 2) & (y > I_box["y"][0] + 2) & (y < I_box["y"][1] - 2) & (z > I_box["z"][0] + 5) & (z < I_box["z"][1] - 5) & fl
    o["Tcase_avg"] = float(r["T"][m_int].mean()) if m_int.any() else 0.0
    o["heat_out"] = float(r["ho"])
    n_f = np.where(c.hx >= WALL_CODE0, c.hx - WALL_CODE0 + 1.0, 0.0)
    o["wall_loss"] = float((n_f * r["T"]).sum() * I.get("wall_U", 0.0) * c.dx ** 2)
    o["total_W"] = total_W
    o["heat_err"] = abs((o["heat_out"] + o["wall_loss"]) / max(total_W, 1.0) - 1.0)
    o["mass_err"] = abs(r["vout"] / r["vin"] - 1.0) if r.get("vin", 0.0) > 0 else None
    db, sr = calc_profile_noise(profile, used_rpm)
    o["noise_db"] = round(db, 2)
    o["sum_rpm"] = sr

    if str(profile.get("mode", "pc_case")).lower() == "wind_tunnel" and "aero_obj" in I:
        obj = I["aero_obj"]
        d = float(c.dx)
        rho = float(profile.get("rho", RHO_DEFAULT))
        v_wind = float(I.get("wind_speed_ms", profile.get("wind_speed_ms", 15.0)))
        p = np.asarray(r["p"], dtype=np.float64)
        ux, uy, uz = [np.asarray(u_, dtype=np.float64) for u_ in r["u"]]
        speed = np.sqrt(ux * ux + uy * uy + uz * uz)
        m_f_y = obj[:, 1:, :] & fl[:, :-1, :]
        m_r_y = obj[:, :-1, :] & fl[:, 1:, :]
        f_drag_p = float((p[:, :-1, :][m_f_y].sum() - p[:, 1:, :][m_r_y].sum()) * d * d)
        m_b_z = obj[1:, :, :] & fl[:-1, :, :]
        m_t_z = obj[:-1, :, :] & fl[1:, :, :]
        f_lift_p = float((p[:-1, :, :][m_b_z].sum() - p[1:, :, :][m_t_z].sum()) * d * d)
        a_front = float(obj.any(axis=1).sum() * d * d)
        q_inf = max(1e-6, 0.5 * rho * v_wind * v_wind)
        cd_p = f_drag_p / max(1e-9, q_inf * a_front)
        cl_p = f_lift_p / max(1e-9, q_inf * a_front)
        ys_obj = np.where(obj.any(axis=(0, 2)))[0]
        wake_spd = v_wind
        if len(ys_obj) and ys_obj[-1] + 2 < len(Y) - 2:
            y_w0 = int(ys_obj[-1]) + 1
            y_w1 = min(len(Y) - 2, y_w0 + max(4, int(round(80.0 / max(dx_mm, 1.0)))))
            proj_zx = obj.any(axis=1)
            wake_m = proj_zx[:, None, :] & fl[:, y_w0:y_w1, :]
            if wake_m.any():
                wake_spd = float(speed[:, y_w0:y_w1, :][wake_m].mean())
        o["aero"] = {
            "wind_speed_ms": round(v_wind, 2),
            "wind_speed_kmh": round(v_wind * 3.6, 1),
            "frontal_area_cm2": round(a_front * 1e4, 2),
            "drag_N": round(f_drag_p, 4),
            "lift_N": round(f_lift_p, 4),
            "downforce_N": round(-f_lift_p, 4),
            "Cd_p": round(cd_p, 3),
            "Cl_p": round(cl_p, 3),
            "u_max_ms": round(float(speed[fl].max()) if fl.any() else v_wind, 2),
            "wake_speed_ms": round(wake_spd, 2),
            "wake_deficit_pct": round(max(0.0, (1.0 - wake_spd / max(v_wind, 1e-6)) * 100.0), 1),
        }
    return o


def simulate(profile, dx=4.0, seconds=10.0, tag="run", avg_from=0.65, us=None, keep=False, fp16=None, **build_kw):
    """Build, solve and analyse one case. Returns (metrics, context) - context holds fields and grid."""
    wd = ROOT_DIR / "runs"
    wd.mkdir(parents=True, exist_ok=True)
    c, X, Y, Z, I, F, hx_meta, total_W, used_rpm, used_dir = build_from_profile(profile, dx=dx, us=us, **build_kw)
    bin_fn, out_fn = wd / f"{tag}.bin", wd / f"{tag}.out"
    c.write(bin_fn)
    steps = int(round(seconds / (c.dx / c.us)))
    env = None
    if fp16 is not None:
        env = dict(os.environ)
        env["OAF_FP16"] = "1" if fp16 else "0"
    pr = subprocess.run([str(GPU_EXE), str(bin_fn), str(out_fn), str(steps), str(int(round(steps * avg_from))), "-"],
                        capture_output=True, text=True, env=env)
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
    edges = [(0,1),(1,2),(2,3),(3,0),(4,5),(5,6),(6,7),(7,4),(0,4),(1,5),(2,6),(3,7)]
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
    ax = int(f["axis"])
    c = f["center"]
    sz, r_in, r_hub, th = float(f["size"])/2, float(f["bore"])/2, max(1.0, float(f["hub"])/2), float(f.get("thick", 25))/2
    o2 = [k for k in range(3) if k != ax]
    V, F, _, E = _cyl_mesh(c, ax, r_hub, th * 1.8, col, segs=16)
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


def generate_display_mesh(profile, custom_fans=None, stl_objects=None):
    """Generate base.json-compatible WebGL2 mesh+edge payload purely from JSON profile
    (or load custom high-detail display mesh if `display_mesh` or OAF_MESH_<id> exists)."""
    profile = apply_custom_fans(profile, custom_fans)
    has_dynamic = (custom_fans is not None) or bool(stl_objects)
    custom_rel = None if has_dynamic else (os.environ.get("OAF_MESH_" + profile["id"]) or profile.get("display_mesh"))
    if custom_rel:
        p_raw = Path(custom_rel)
        cp = (p_raw if p_raw.is_absolute() else (ROOT_DIR / p_raw)).resolve()
        if cp.is_file():
            return json.loads(cp.read_text(encoding="utf-8"))

    meshes = []
    edges_all = []

    def add_mesh(V, F, col, E):
        if len(V) == 0 or len(F) == 0:
            return
        v_i16 = np.clip(np.round(V * 50.0), -32767, 32767).astype("<i2")
        f_u16 = F.astype("<u2")
        meshes.append({
            "v": base64.b64encode(v_i16.tobytes()).decode("ascii"),
            "i": base64.b64encode(f_u16.tobytes()).decode("ascii"),
            "c": [int(col[0]), int(col[1]), int(col[2])]
        })
        if E is not None and len(E):
            edges_all.append(E)

    I_box = profile["interior"]
    x0, x1 = I_box["x"]; y0, y1 = I_box["y"]; z0, z1 = I_box["z"]
    _, _, _, E_shell = _box_mesh([x0, x1, y0, y1, z0, z1], [120, 130, 140])
    edges_all.append(E_shell)

    if str(profile.get("mode", "pc_case")).lower() == "wind_tunnel" and profile.get("ground_plane", True):
        add_mesh(*_box_mesh([x0, x1, y0, y1, z0 - 2.0, z0], [52, 58, 68]))

    for s in profile.get("solids", []) + profile.get("late_solids", []):
        if s.get("hide_mesh"):
            continue
        col = s.get("color", [96, 108, 122])
        add_mesh(*_box_mesh(s["box"], col))

    for ap in profile.get("aero_primitives", []):
        tris = primitives_to_tris([ap])
        if tris:
            add_mesh(*tris_to_mesh_payload(tris, col=ap.get("color", [145, 165, 190])))

    for obj in list(profile.get("stl_objects", [])) + list(stl_objects or []):
        tris = _resolve_stl_object_tris(obj)
        if tris is not None and len(tris):
            add_mesh(*tris_to_mesh_payload(tris, col=obj.get("color", [160, 178, 200])))

    for pz in profile.get("porous_zones", []):
        if pz.get("color"):
            add_mesh(*_box_mesh(pz["box"], pz["color"]))

    for hose in profile.get("hoses", []):
        w = np.asarray(hose["pts"], float)
        ts = np.r_[0, np.cumsum(np.linalg.norm(np.diff(w, axis=0), axis=1))]
        qs = CubicSpline(ts, w)(np.linspace(0, ts[-1], 24))
        for i in range(len(qs) - 1):
            edges_all.append(np.array([qs[i], qs[i + 1]], dtype=np.float32))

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
    is_wt = str(profile.get("mode", "pc_case")).lower() == "wind_tunnel"
    desk_gap = 0.0 if is_wt else max(0.0, float(profile.get("desk_gap", 23.0)))
    z_lo = float(I_box["z"][0]) - desk_gap
    k_sl = lambda A, a, b: slice(int(np.argmax(A > a)), max(int(np.argmax(A > a)) + 1, int(np.argmax(A > b)) or len(A)))
    if is_wt:
        s = (slice(0, len(Z)), slice(0, len(Y)), slice(0, len(X)))
    else:
        s = (
            k_sl(Z, z_lo, I_box["z"][1] + 40.0),
            k_sl(Y, I_box["y"][0] - 18.0, I_box["y"][1] + 22.0),
            k_sl(X, I_box["x"][0] - 16.0, I_box["x"][1] + 18.0),
        )
    v = np.stack([a[s] for a in r["u"]]).astype(np.float32)
    T = np.maximum(r["T"][s], 0.0).astype(np.float32)
    sol = (c.fl == 1)[s]
    h = float(X[1] - X[0])

    idx = distance_transform_edt(sol, return_distances=False, return_indices=True)
    vm = max(1.0, float(np.percentile(np.abs(v[:, ~sol]), 99.99)))
    q = np.zeros(sol.shape + (4,), np.uint8)
    for k in range(3):
        a = v[k] * ~sol
        q[..., k] = np.round(np.sign(a) * np.sqrt(np.minimum(np.abs(a) / vm, 1.0)) * 127.0) + 128
    if is_wt and c.hr[9] <= 0.0:
        spd = np.sqrt(v[0] ** 2 + v[1] ** 2 + v[2] ** 2)
        v_ref = max(1.0, float(o.get("aero", {}).get("wind_speed_ms", profile.get("wind_speed_ms", 15.0))))
        q[..., 3] = np.round(np.clip(spd[tuple(idx)] / (1.6 * v_ref), 0.0, 1.0) * 255.0)
    else:
        T_p = T[tuple(idx)]
        q[..., 3] = np.round(np.clip(T_p, 0.0, 51.0) * 5.0)

    head = {
        "name": name,
        "profile_id": profile["id"],
        "cooling": detect_cooling_mode(profile),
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
