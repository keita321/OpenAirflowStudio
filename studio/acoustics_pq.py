"""
OpenAirflow Studio — Fan Aerodynamics (9-Knot PCHIP P-Q), Porous Loss & Acoustics (MIT License)
"""
from __future__ import annotations

import json
import math
import numpy as np
from scipy.interpolate import PchipInterpolator

from case_io import KEX_FILE, RHO_DEFAULT, detect_cooling_mode

FAN_SIZE_PRESETS = {
    80:  {"size": 80,  "bore": 75,  "hub": 28, "thick": 25.0, "qmax": 48.0,  "pmax": 18.0, "rpm0": 2200, "noise_db": 22.0},
    92:  {"size": 92,  "bore": 86,  "hub": 32, "thick": 25.0, "qmax": 64.0,  "pmax": 20.0, "rpm0": 2000, "noise_db": 22.8},
    120: {"size": 120, "bore": 114, "hub": 43, "thick": 25.0, "qmax": 102.0, "pmax": 24.0, "rpm0": 1800, "noise_db": 24.5},
    140: {"size": 140, "bore": 134, "hub": 48, "thick": 25.0, "qmax": 135.0, "pmax": 21.0, "rpm0": 1500, "noise_db": 24.8},
    160: {"size": 160, "bore": 152, "hub": 54, "thick": 28.0, "qmax": 175.0, "pmax": 20.0, "rpm0": 1350, "noise_db": 25.5},
    200: {"size": 200, "bore": 190, "hub": 64, "thick": 30.0, "qmax": 230.0, "pmax": 16.0, "rpm0": 1000, "noise_db": 24.0},
}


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
    scale = float(np.clip((th_ref / max(float(thick_mm), 8.0)) ** 0.25, 0.75, 1.35))
    return 1.0 + max(0.2, base - 1.0) * scale


def Kperf(sig):
    """Idelchik perforated plate pressure-loss coefficient."""
    sig = float(np.clip(sig, 0.02, 1.0))
    return float((0.707 * (1.0 - sig) ** 0.375 + 1.0 - sig) ** 2 / sig ** 2)


def Klin(a, b, rho=RHO_DEFAULT):
    return b * 2.0 / rho, a / rho


def plate_h(v, L):
    """Mean laminar film coefficient of a plate of length L [m] in air of speed v [m/s]."""
    return 0.664 * math.sqrt(max(v, 1e-3) * L / 1.55e-5) * 0.71 ** (1 / 3) * 0.026 / L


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
    """Resample a multi-point manufacturer P-Q curve onto 9 uniform normalized knots qv=0..1 using PCHIP."""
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
    interp = PchipInterpolator(np.asarray(xs, dtype=np.float64), np.asarray(ys, dtype=np.float64), extrapolate=True)
    knots = np.linspace(0.0, 1.0, 9)
    return [float(v) for v in interp(knots)]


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


def _fan_proximity_penalty_db(f, profile):
    """Estimate mesh/radiator proximity acoustic penalty [dB] (literature-based guideline, assumed)."""
    if f.get("proximity_db") is not None:
        return float(f["proximity_db"])
    ax = int(f.get("axis", 1))
    ctr = f.get("center", [0.0, 0.0, 0.0])
    th = float(f.get("thick", 25.0))
    for pz in profile.get("porous_zones", []):
        if "rad" in pz.get("name", "").lower() or pz.get("hx", {}).get("id") == "cpu":
            bx = pz["box"]
            lo, hi = float(bx[2 * ax]), float(bx[2 * ax + 1])
            gap = min(abs((ctr[ax] + th / 2.0) - lo), abs((ctr[ax] - th / 2.0) - hi))
            if gap <= 12.0:
                return 2.0
    for op in profile.get("openings", []):
        if int(op["axis"]) == ax and op.get("dust_filter"):
            if abs(float(op["at"]) - ctr[ax]) <= th / 2.0 + 18.0:
                return 1.5
    return 0.0


def calc_profile_noise(profile, rpm_overrides=None, include_gpu=False, include_proximity=False):
    """5th-power acoustic fan-law index for any profile's fans."""
    rpm_ov = rpm_overrides or {}
    e = 0.0
    sum_rpm = 0.0
    for f in profile["fans"]:
        is_excl = bool(f.get("exclude_from_case_noise"))
        is_gpu = is_excl and str(f.get("group", "")).lower().startswith("gpu")
        if is_excl and not (include_gpu and is_gpu):
            continue
        r = float(_fan_override(rpm_ov, f["id"], f["group"], f["rpm"]))
        sum_rpm += r
        if r > 10.0 and f.get("noise_db", 0) > 0:
            pen = _fan_proximity_penalty_db(f, profile) if include_proximity else 0.0
            e += 10.0 ** ((f["noise_db"] + pen + 50.0 * math.log10(r / f["rpm0"])) / 10.0)
    return (10.0 * math.log10(e) if e > 0 else 0.0), int(round(sum_rpm))


def _infer_hx_flow_axes(pz):
    """Resolve through-flow axis weights (wx, wy, wz) for an HX zone."""
    hx = pz.get("hx") or {}
    fa = hx.get("flow_axis")
    if isinstance(fa, (list, tuple)) and len(fa) == 3:
        return [float(v) for v in fa]
    if isinstance(fa, str):
        s = fa.strip().lower()
        if s in ("iso", "isotropic", "all"):
            return None
        w = [1.0 if ch in s else 0.0 for ch in ("x", "y", "z")]
        if sum(w) > 0:
            return w
    D = [float(v) for v in pz.get("D", [0.0, 0.0, 0.0])]
    dmax = max(D) if D else 0.0
    if dmax >= 1000.0:
        w = [1.0 if (d < 0.25 * dmax or d < 500.0) else 0.0 for d in D]
        if 0 < sum(w) < 3:
            return w
    return None


def auto_us(profile, rpm_overrides=None):
    """Lattice speed scaled so strong fans remain strictly subsonic in lattice units."""
    ov, v = rpm_overrides or {}, 0.0
    for f in profile.get("fans", []):
        r = float(_fan_override(ov, f["id"], f["group"], f["rpm"]))
        area_m2 = max(1e-5, math.pi / 4e6 * (float(f["bore"]) ** 2 - float(f["hub"]) ** 2))
        v = max(v, float(f["qmax"]) / 3600.0 * r / max(1.0, float(f["rpm0"])) / area_m2)
    return max(40.0, 13.0 * v)
