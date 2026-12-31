"""
OpenAirflow Studio — Binary Case / Output / .air I/O & Header Cache (MIT License)
"""
from __future__ import annotations

import gzip
import json
import os
import struct
import threading
import time
from pathlib import Path
import numpy as np
from scipy.ndimage import distance_transform_edt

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

_AIR_HEAD_CACHE: dict[str, tuple[int, int, dict]] = {}
_AIR_CACHE_LOCK = threading.Lock()


def centers(n, dx, o):
    return (np.arange(n) - 0.5) * dx + o


def _box_idx_1d(X, Y, Z, box, pad=0.0):
    """Return 1D index arrays (iz, iy, ix) for cells inside [x0-pad, x1+pad] x ... without 3D meshgrid."""
    ix = np.flatnonzero((X >= box[0] - pad) & (X <= box[1] + pad))
    iy = np.flatnonzero((Y >= box[2] - pad) & (Y <= box[3] + pad))
    iz = np.flatnonzero((Z >= box[4] - pad) & (Z <= box[5] + pad))
    return iz, iy, ix


def load_profile(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def detect_cooling_mode(profile):
    """Detect 'liquid' (AIO/radiator) vs 'air' (tower air cooler) from profile metadata."""
    if profile.get("cooling"):
        return str(profile["cooling"]).lower()
    names = " ".join(p.get("name", "").lower() for p in profile.get("porous_zones", []))
    if "rad" in names or profile.get("hoses"):
        return "liquid"
    return "air"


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
        self.hAx = []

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

    def exch(self, mask, W, hv, u_ref=0.0, m=HX_EXP, flow_axes=None):
        """u_ref > 0: local conductance scales with (|u_n|/u_ref)^m; u_ref = 0: constant.
        flow_axes: optional (wx, wy, wz) weights selecting through-flow axes (used when OAF_HX_MODE=normal)."""
        assert len(self.hW) < HX_MAX, f"at most {HX_MAX} heat exchangers"
        self.hW.append(float(W))
        self.hV.append(float(hv))
        self.hU.append(float(u_ref))
        self.hM.append(float(m))
        if flow_axes is None:
            self.hAx.append(None)
        else:
            self.hAx.append([float(v) for v in flow_axes[:3]])
        self.hx[mask & (self.fl == 0)] = len(self.hW)

    def write(self, fn):
        self.hd[3] = len(self.fans)
        self.hd[12] = len(self.hW)
        has_pq = any(t is not None for t in self.fan_pq)
        has_ax = any(a is not None for a in self.hAx)
        self.hd[13] = 4 if has_ax else (3 if has_pq else 2)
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
            if has_pq or has_ax:
                pq_arr = np.zeros((32, 9), dtype=np.float32)
                use_arr = np.zeros(32, dtype=np.int32)
                for i in range(min(32, len(self.fan_pq))):
                    if self.fan_pq[i] is not None:
                        pq_arr[i] = self.fan_pq[i][:9]
                        use_arr[i] = 1
                f.write(pq_arr.tobytes())
                f.write(use_arr.tobytes())
            if has_ax:
                ax_arr = np.ones((HX_MAX, 3), dtype=np.float32)
                has_arr = np.zeros(HX_MAX, dtype=np.int32)
                for i in range(min(HX_MAX, len(self.hAx))):
                    if self.hAx[i] is not None:
                        ax_arr[i] = self.hAx[i]
                        has_arr[i] = 1
                f.write(ax_arr.tobytes())
                f.write(has_arr.tobytes())


def read_out(fn, rho=RHO_DEFAULT):
    fn_p = Path(fn)
    fsize = fn_p.stat().st_size
    with open(fn_p, "rb") as f:
        hdr = f.read(300)
        nx, ny, nz = struct.unpack_from("3i", hdr, 0)
        nav, us, dx, ho = struct.unpack_from("4d", hdr, 12)
        qa = np.frombuffer(hdr, dtype=np.float64, count=32, offset=44).copy()
        N = nx * ny * nz
        off5 = 300 + 5 * 4 * N
        is_v3 = False
        if fsize >= off5 + 404:
            f.seek(off5)
            is_v3 = (f.read(4) == b"OAF3")
        if is_v3:
            tr = np.fromfile(f, dtype=np.float64, count=50)
            f.seek(300)
            a = [np.fromfile(f, dtype=np.float32, count=N).reshape(nz, ny, nx) for _ in range(5)]
            hxT, hxUA = tr[2:26].copy(), tr[26:50].copy()
        else:
            f.seek(300)
            a = [np.fromfile(f, dtype=np.float32, count=N).reshape(nz, ny, nx) for _ in range(6)]
            off6 = 300 + 6 * 4 * N
            f.seek(off6)
            tr = np.fromfile(f, dtype=np.float64, count=18) if f.read(4) == b"OAF2" else np.zeros(18)
            hxT, hxUA = np.pad(tr[2:10], (0, 16)), np.pad(tr[10:18], (0, 16))
    us32 = np.float32(us)
    a[0] *= us32; a[1] *= us32; a[2] *= us32
    a[3] *= np.float32(us * us / 3.0 * rho)
    return dict(u=[a[0], a[1], a[2]], p=a[3],
                T=a[4], Q=qa * 3600.0, ho=ho, dx=dx, nav=nav,
                vin=float(tr[0]), vout=float(tr[1]), hxT=hxT, hxUA=hxUA)


def read_air_head_cached(path: Path | str) -> dict:
    """Read ONLY the JSON header prefix of a gzip-compressed .air file, cached by (mtime_ns, st_size)."""
    p = Path(path)
    st = p.stat()
    key = str(p.resolve())
    sig = (st.st_mtime_ns, st.st_size)
    with _AIR_CACHE_LOCK:
        hit = _AIR_HEAD_CACHE.get(key)
        if hit is not None and (hit[0], hit[1]) == sig:
            return dict(hit[2])
    with gzip.open(p, "rb") as gf:
        prefix = gf.read(8)
        if len(prefix) < 8 or prefix[:4] != b"AIR1":
            raise ValueError(f"Not a valid AIR1 file: {p}")
        hlen = struct.unpack_from("<I", prefix, 4)[0]
        if hlen <= 0 or hlen > 16_000_000:
            raise ValueError(f"Invalid AIR1 header size {hlen} in {p}")
        head = json.loads(gf.read(hlen).decode("utf-8"))
    with _AIR_CACHE_LOCK:
        _AIR_HEAD_CACHE[key] = (sig[0], sig[1], head)
    return dict(head)


def invalidate_air_head_cache(path: Path | str | None = None) -> None:
    with _AIR_CACHE_LOCK:
        if path is None:
            _AIR_HEAD_CACHE.clear()
        else:
            _AIR_HEAD_CACHE.pop(str(Path(path).resolve()), None)


def export_air_profile(out_path, name, profile, r, c, X, Y, Z, o, used_rpm, used_dir,
                       watts_map, room=None, studio_meta=None):
    I_box = profile["interior"]
    desk_gap = max(0.0, float(profile.get("desk_gap", 23.0)))
    z_lo = float(I_box["z"][0]) - desk_gap
    k_sl = lambda A, a, b: slice(int(np.argmax(A > a)), max(int(np.argmax(A > a)) + 1, int(np.argmax(A > b)) or len(A)))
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
    out_p = Path(out_path)
    out_p.write_bytes(blob)
    invalidate_air_head_cache(out_p)
    return head
