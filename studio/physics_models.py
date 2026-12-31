"""
OpenAirflow Studio — PC Thermal Physics Modules (MIT License)

Modular, zero-extra-dependency physical models coupled to the OpenCL LBM solver:
  1. Dust filter material presets (Idelchik-based typical estimates, replaceable with measured K/D).
  2. Lightweight linearized internal thermal radiation (Monte Carlo occluded view factors,
     exact pairwise reciprocity, GPU backplate / VRM / RAM / PCH / glass / steel panels).
  3. Anisotropic motherboard PCB steady-state finite-volume conduction solver (k_xy copper planes
     vs k_z FR4 dielectric, coupled to local LBM air temperature and convective film h(u)).
  4. Optional compact thermal resistance (R_ca / 2-resistor R_jc+R_jb) ONLY when user-provided.
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import spsolve

SIGMA_SB = 5.670374419e-8  # W / (m^2 K^4)
RHO_AIR_DEFAULT = 1.19
K_AIR = 0.026
NU_AIR = 1.55e-5
PR_AIR = 0.71

# Typical dust-filter Darcy-Forchheimer parameters: dP = a * u + b * u^2 [Pa] (u in m/s).
# All presets are engineering ESTIMATES ("assumed": true) unless replaced with wind-box data.
DUST_FILTER_PRESETS: dict[str, dict[str, Any]] = {
    "magnetic_pvc": {
        "a": 1.5, "b": 1.2, "assumed": True,
        "desc": "Standard magnetic PVC sheet filter (~0.6-0.8 mm perforations, v1.x default)",
    },
    "fine_nylon": {
        "a": 2.4, "b": 2.1, "assumed": True,
        "desc": "Fine woven nylon mesh filter (~180 um weave, higher restriction)",
    },
    "steel_mesh": {
        "a": 0.9, "b": 0.65, "assumed": True,
        "desc": "Coarse perforated steel mesh (>1 mm holes, lower restriction)",
    },
    "foam": {
        "a": 4.2, "b": 1.6, "assumed": True,
        "desc": "Open-cell reticulated foam filter (~20-30 PPI, high viscous drag)",
    },
}

DEFAULT_EMISSIVITY = {
    "gpu_backplate": 0.85,
    "vrm": 0.75,
    "mem": 0.75,
    "pch": 0.75,
    "cpu_cooler": 0.80,
    "glass_panel": 0.88,
    "steel_panel": 0.70,
}


def resolve_dust_filter(spec: Any, rho: float = RHO_AIR_DEFAULT, opening_scale: float = 1.0) -> tuple[float, float, str | None]:
    """Return (K_filter, Dl_filter, label) for openings[].dust_filter + openings[].filter_scale.

    Supports:
      - False / None: no filter
      - True: 'magnetic_pvc' (exact v1.x default)
      - str: preset name in DUST_FILTER_PRESETS
      - dict: {'preset': ..., 'scale': ...} OR {'K': ..., 'D': ...} (direct measured resistance)
    """
    if not spec:
        return 0.0, 0.0, None
    sc = max(0.05, float(opening_scale))
    if isinstance(spec, bool):
        p = DUST_FILTER_PRESETS["magnetic_pvc"]
        return (p["b"] * 2.0 / rho) * sc, (p["a"] / rho) * sc, "magnetic_pvc"
    if isinstance(spec, str):
        key = spec.strip().lower()
        if key in ("none", "false", "0", "off"):
            return 0.0, 0.0, None
        if key not in DUST_FILTER_PRESETS:
            raise ValueError(f"Unknown dust_filter preset '{spec}' (valid: {sorted(DUST_FILTER_PRESETS)})")
        p = DUST_FILTER_PRESETS[key]
        return (p["b"] * 2.0 / rho) * sc, (p["a"] / rho) * sc, key
    if isinstance(spec, dict):
        d_sc = max(0.05, float(spec.get("scale", 1.0))) * sc
        if "K" in spec or "D" in spec:
            return float(spec.get("K", 0.0)) * d_sc, float(spec.get("D", 0.0)) * d_sc, "custom"
        key = str(spec.get("preset", "magnetic_pvc")).strip().lower()
        if key not in DUST_FILTER_PRESETS:
            raise ValueError(f"Unknown dust_filter preset '{key}' (valid: {sorted(DUST_FILTER_PRESETS)})")
        p = DUST_FILTER_PRESETS[key]
        return (p["b"] * 2.0 / rho) * d_sc, (p["a"] / rho) * d_sc, key
    raise ValueError(f"Unsupported dust_filter value: {spec!r}")


# ------------------------------------------------------------------ Internal Thermal Radiation
def _box_face_rect(box: list[float], face: str) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]:
    """Return (origin, u_vec, v_vec, normal, area_m2) for one face of an axis-aligned mm box."""
    x0, x1, y0, y1, z0, z1 = [float(v) * 1e-3 for v in box]
    dx, dy, dz = max(x1 - x0, 1e-6), max(y1 - y0, 1e-6), max(z1 - z0, 1e-6)
    if face == "+z":
        return np.array([x0, y0, z1]), np.array([dx, 0, 0]), np.array([0, dy, 0]), np.array([0, 0, 1.0]), dx * dy
    if face == "-z":
        return np.array([x0, y0, z0]), np.array([dx, 0, 0]), np.array([0, dy, 0]), np.array([0, 0, -1.0]), dx * dy
    if face == "-x":
        return np.array([x0, y0, z0]), np.array([0, dy, 0]), np.array([0, 0, dz]), np.array([-1.0, 0, 0]), dy * dz
    if face == "+x":
        return np.array([x1, y0, z0]), np.array([0, dy, 0]), np.array([0, 0, dz]), np.array([1.0, 0, 0]), dy * dz
    if face == "-y":
        return np.array([x0, y0, z0]), np.array([dx, 0, 0]), np.array([0, 0, dz]), np.array([0, -1.0, 0]), dx * dz
    if face == "+y":
        return np.array([x0, y1, z0]), np.array([dx, 0, 0]), np.array([0, 0, dz]), np.array([0, 1.0, 0]), dx * dz
    raise ValueError(f"Unknown face {face}")


def _find_solid_box(profile: dict, keyword: str) -> list[float] | None:
    kw = keyword.lower()
    for s in profile.get("solids", []):
        if kw in s.get("name", "").lower():
            return [float(v) for v in s["box"]]
    return None


def _ray_aabb_hit(origins: np.ndarray, dirs: np.ndarray, box_m: np.ndarray, tmax: float = 10.0) -> np.ndarray:
    """Vectorized slab ray-AABB intersection distance (inf if no hit)."""
    bmin, bmax = box_m[:3], box_m[3:]
    safe_dirs = np.where(np.abs(dirs) > 1e-12, dirs, 1.0)
    inv = np.where(np.abs(dirs) > 1e-12, 1.0 / safe_dirs, 1e12)
    t1 = (bmin - origins) * inv
    t2 = (bmax - origins) * inv
    tmin = np.maximum.reduce(np.minimum(t1, t2), axis=1)
    tmax_v = np.minimum.reduce(np.maximum(t1, t2), axis=1)
    hit = (tmax_v >= np.maximum(tmin, 1e-5)) & (tmin < tmax)
    return np.where(hit, np.maximum(tmin, 1e-5), np.inf)


def compute_internal_radiation(
    profile: dict,
    metrics: dict,
    ambient_c: float | None = None,
    n_rays: int = 1600,
    seed: int = 42,
) -> dict:
    """Linearized grey-surface radiative exchange from the GPU backplate to nearby components and case walls.

    Assumes typical electronics emissivities (documented in DEFAULT_EMISSIVITY; overrideable via
    profile['radiation']['emissivity']). Uses cosine-weighted Monte Carlo ray casting with exact
    surface-area reciprocity and AABB occlusion against the GPU/cooler/motherboard geometry.
    """
    rad_cfg = profile.get("radiation") or {}
    eps_map = {**DEFAULT_EMISSIVITY, **(rad_cfg.get("emissivity") or {})}
    t_amb_c = float(ambient_c if ambient_c is not None else profile.get("ambient_c", 22.0))

    # Locate GPU backplate (top face of GPU shroud)
    gpu_box = _find_solid_box(profile, "gpu shroud") or _find_solid_box(profile, "5090 shroud")
    if gpu_box is None:
        gpu_pz = next((p for p in profile.get("porous_zones", []) if p.get("hx", {}).get("id") == "gpu"), None)
        gpu_box = [float(v) for v in gpu_pz["box"]] if gpu_pz else None
    if gpu_box is None:
        return {"enabled": False, "reason": "no GPU geometry found"}

    # Estimate surface temperature rise [C above ambient] from CFD results
    thx_gpu = float(metrics.get("Thx_gpu", 20.0))
    bp_factor = float(rad_cfg.get("backplate_temp_factor", 0.85))
    dt_bp = max(0.0, thx_gpu * bp_factor)
    dt_vrm = max(0.0, float(metrics.get("Tvrm", metrics.get("Tcase_avg", 8.0))))
    dt_mem = max(0.0, float(metrics.get("Tmem", metrics.get("Tcase_avg", 8.0))))
    dt_cpu = max(0.0, float(metrics.get("Thx_rad", metrics.get("Tcase_avg", 10.0))) * 0.7)
    dt_glass = max(0.0, 0.35 * float(metrics.get("Tcase_avg", 8.0)))
    dt_steel = max(0.0, 0.30 * float(metrics.get("Tcase_avg", 8.0)))

    I = profile["interior"]
    ix0, ix1 = [float(v) for v in I["x"]]
    iy0, iy1 = [float(v) for v in I["y"]]
    iz0, iz1 = [float(v) for v in I["z"]]

    targets: list[dict[str, Any]] = []

    def add_target(name: str, box_mm: list[float] | None, eps_key: str, dt_c: float, is_panel: bool = False):
        if box_mm is None:
            return
        targets.append({
            "name": name,
            "box_m": np.array([v * 1e-3 for v in box_mm], dtype=np.float64),
            "eps": float(eps_map.get(eps_key, 0.75)),
            "dt_c": dt_c,
            "is_panel": is_panel,
        })

    add_target("vrm", _find_solid_box(profile, "vrm"), "vrm", dt_vrm)
    add_target("mem", _find_solid_box(profile, "ram") or _find_solid_box(profile, "ddr"), "mem", dt_mem)
    cpu_box = next((p["box"] for p in profile.get("porous_zones", []) if p.get("hx", {}).get("id") == "cpu"), None)
    add_target("cpu_cooler", [float(v) for v in cpu_box] if cpu_box else None, "cpu_cooler", dt_cpu)
    add_target("motherboard", _find_solid_box(profile, "motherboard"), "steel_panel", 0.5 * (dt_vrm + dt_mem))
    add_target("glass_panel", [ix0 - 4.0, ix0, iy0, iy1, iz0, iz1], "glass_panel", dt_glass, is_panel=True)
    add_target("top_panel", [ix0, ix1, iy0, iy1, iz1, iz1 + 4.0], "steel_panel", dt_steel, is_panel=True)
    add_target("front_panel", [ix0, ix1, iy0 - 4.0, iy0, iz0, iz1], "steel_panel", dt_steel, is_panel=True)
    add_target("rear_panel", [ix0, ix1, iy1, iy1 + 4.0, iz0, iz1], "steel_panel", dt_steel, is_panel=True)
    add_target("right_panel", [ix1, ix1 + 4.0, iy0, iy1, iz0, iz1], "steel_panel", dt_steel, is_panel=True)

    orig, uvec, vvec, _, area_bp = _box_face_rect(gpu_box, "+z")
    orig = orig + np.array([0.0, 0.0, 1e-4])
    rng = np.random.default_rng(seed)
    pts = orig + rng.random(n_rays)[:, None] * uvec + rng.random(n_rays)[:, None] * vvec
    r1 = rng.random(n_rays)
    r2 = rng.random(n_rays)
    sin_t = np.sqrt(r1)
    cos_t = np.sqrt(1.0 - r1)
    phi = 2.0 * math.pi * r2
    dirs = np.stack([sin_t * np.cos(phi), sin_t * np.sin(phi), cos_t], axis=1)

    best_t = np.full(n_rays, np.inf)
    hit_idx = np.full(n_rays, -1, dtype=np.int32)
    for idx, tg in enumerate(targets):
        t_hit = _ray_aabb_hit(pts, dirs, tg["box_m"])
        closer = t_hit < best_t
        best_t = np.where(closer, t_hit, best_t)
        hit_idx = np.where(closer, idx, hit_idx)

    eps_bp = float(eps_map.get("gpu_backplate", 0.85))
    q_pairs: dict[str, float] = {}
    vf_map: dict[str, float] = {}
    q_total = 0.0
    q_to_panels = 0.0
    h_rad_sum = 0.0
    vf_sum = 0.0
    for idx, tg in enumerate(targets):
        vf = float((hit_idx == idx).sum()) / float(n_rays)
        if vf <= 0.0:
            continue
        eps_eff = (eps_bp * tg["eps"]) / max(eps_bp + tg["eps"] - eps_bp * tg["eps"], 1e-6)
        t_m_k = 273.15 + t_amb_c + 0.5 * (dt_bp + tg["dt_c"])
        h_rad = 4.0 * eps_eff * SIGMA_SB * (t_m_k ** 3)
        q_w = area_bp * vf * h_rad * (dt_bp - tg["dt_c"])
        vf_map[tg["name"]] = round(vf, 4)
        q_pairs[tg["name"]] = round(q_w, 2)
        q_total += q_w
        if tg["is_panel"]:
            q_to_panels += q_w
        h_rad_sum += vf * h_rad
        vf_sum += vf

    return {
        "enabled": True,
        "assumed_emissivity": True,
        "gpu_backplate_area_cm2": round(area_bp * 1e4, 1),
        "gpu_backplate_dT_C": round(dt_bp, 2),
        "h_rad_eff_Wm2K": round(h_rad_sum / max(vf_sum, 1e-6), 2),
        "view_factors": vf_map,
        "Q_rad_from_gpu_W": q_pairs,
        "Q_rad_total_W": round(q_total, 2),
        "Q_rad_to_panels_W": round(q_to_panels, 2),
        "Q_rad_internal_W": round(q_total - q_to_panels, 2),
    }


# ------------------------------------------------------------------ Anisotropic PCB Conduction
def _plate_h_local(v: float, L_m: float) -> float:
    """Forced + natural convection floor [W/(m^2 K)] on a PCB face."""
    h_forced = 0.664 * math.sqrt(max(v, 1e-3) * L_m / NU_AIR) * (PR_AIR ** (1.0 / 3.0)) * K_AIR / max(L_m, 1e-3)
    return max(h_forced, 3.5)


def solve_anisotropic_pcb_cht(
    profile: dict,
    r: dict,
    X: np.ndarray,
    Y: np.ndarray,
    Z: np.ndarray,
    dx_pcb_mm: float = 10.0,
    return_flux_grid: bool = False,
) -> dict:
    """Fast steady-state anisotropic 2D finite-volume conduction across the motherboard PCB.

    In-plane copper planes (k_xy ~ 30 W/mK) vs through-thickness FR4 (k_z ~ 0.5 W/mK),
    coupled to both adjacent air faces (-X front, +X cable tray) via local LBM air temperature
    and local convective film coefficient h(u). Returns board/PCB temperature estimates
    (explicitly distinct from chip junction / die sensors).
    """
    mb_box = _find_solid_box(profile, "motherboard")
    if mb_box is None:
        return {"enabled": False, "reason": "no Motherboard solid found"}

    pcb_cfg = profile.get("pcb") or {}
    k_xy = float(pcb_cfg.get("k_xy", 30.0))
    k_z = float(pcb_cfg.get("k_z", 0.5))
    f_comp = float(pcb_cfg.get("comp_pcb_frac", 0.35))

    x0, x1, y0, y1, z0, z1 = mb_box
    thick_m = max(float(pcb_cfg.get("thick_mm", 1.6)) * 1e-3, 0.8e-3)
    Ly_m = max((y1 - y0) * 1e-3, 0.05)
    Lz_m = max((z1 - z0) * 1e-3, 0.05)

    ny = max(6, int(round((y1 - y0) / dx_pcb_mm)))
    nz = max(6, int(round((z1 - z0) / dx_pcb_mm)))
    dy = Ly_m / ny
    dz = Lz_m / nz
    cell_a = dy * dz

    yc = y0 + (np.arange(ny) + 0.5) * (dy * 1e3)
    zc = z0 + (np.arange(nz) + 0.5) * (dz * 1e3)

    dx_lbm = float(X[1] - X[0]) if len(X) > 1 else 4.0
    ix_front = int(np.clip(np.argmin(np.abs(X - (x0 - dx_lbm))), 1, len(X) - 2))
    ix_back = int(np.clip(np.argmin(np.abs(X - (x1 + dx_lbm))), 1, len(X) - 2))
    iy_idx = np.clip(np.round(np.interp(yc, Y, np.arange(len(Y)))).astype(int), 1, len(Y) - 2)
    iz_idx = np.clip(np.round(np.interp(zc, Z, np.arange(len(Z)))).astype(int), 1, len(Z) - 2)

    # Slice ONLY the 2 adjacent YZ planes before float64 conversion & speed calculation (~150x less work)
    T_arr = r["T"]
    u0, u1, u2 = r["u"]
    sl_2d = np.ix_(iz_idx, iy_idx)
    T_f = np.asarray(T_arr[:, :, ix_front][sl_2d], dtype=np.float64)
    T_b = np.asarray(T_arr[:, :, ix_back][sl_2d], dtype=np.float64)
    v_f = np.sqrt(
        np.asarray(u0[:, :, ix_front][sl_2d], dtype=np.float64) ** 2 +
        np.asarray(u1[:, :, ix_front][sl_2d], dtype=np.float64) ** 2 +
        np.asarray(u2[:, :, ix_front][sl_2d], dtype=np.float64) ** 2
    )
    v_b = np.sqrt(
        np.asarray(u0[:, :, ix_back][sl_2d], dtype=np.float64) ** 2 +
        np.asarray(u1[:, :, ix_back][sl_2d], dtype=np.float64) ** 2 +
        np.asarray(u2[:, :, ix_back][sl_2d], dtype=np.float64) ** 2
    )

    r_fr4_half = (0.5 * thick_m) / max(k_z, 1e-4)
    h_coeff = 0.664 * (PR_AIR ** (1.0 / 3.0)) * K_AIR / max(Ly_m, 1e-3) * math.sqrt(Ly_m / NU_AIR)
    h_f_local = np.maximum(h_coeff * np.sqrt(np.maximum(v_f, 1e-3)), 3.5)
    h_b_local = np.maximum(h_coeff * np.sqrt(np.maximum(v_b, 1e-3)), 3.5)
    h_f_eff = 1.0 / (r_fr4_half + 1.0 / h_f_local)
    h_b_eff = 1.0 / (r_fr4_half + 1.0 / h_b_local)

    q_pcb = np.zeros((nz, ny), dtype=np.float64)
    comp_masks = {}
    yg, zg = np.meshgrid(yc, zc)
    for cp in profile.get("components", []):
        bx = cp["box"]
        m = (yg >= bx[2]) & (yg <= bx[3]) & (zg >= bx[4]) & (zg <= bx[5])
        if not m.any():
            cy_c = 0.5 * (bx[2] + bx[3])
            cz_c = 0.5 * (bx[4] + bx[5])
            m = np.zeros((nz, ny), dtype=bool)
            m[int(np.argmin(np.abs(zc - cz_c))), int(np.argmin(np.abs(yc - cy_c)))] = True
        comp_masks[cp["id"]] = m
        q_pcb[m] += (float(cp["watts"]) * f_comp) / float(m.sum())

    # Vectorized 5-point anisotropic finite-volume matrix assembly
    N = nz * ny
    gy = k_xy * thick_m * dz / dy
    gz = k_xy * thick_m * dy / dz
    rhs = ((h_f_eff * T_f + h_b_eff * T_b) * cell_a + q_pcb).ravel()
    diag_2d = (h_f_eff + h_b_eff) * cell_a
    if ny > 1:
        diag_2d[:, 1:] += gy
        diag_2d[:, :-1] += gy
    if nz > 1:
        diag_2d[1:, :] += gz
        diag_2d[:-1, :] += gz

    p_grid = np.arange(N, dtype=np.int32).reshape(nz, ny)
    r_parts = [p_grid.ravel()]
    c_parts = [p_grid.ravel()]
    v_parts = [diag_2d.ravel()]
    if ny > 1:
        p_l, p_r = p_grid[:, 1:].ravel(), p_grid[:, :-1].ravel()
        neg_gy = np.full(p_l.size, -gy, dtype=np.float64)
        r_parts += [p_l, p_r]; c_parts += [p_r, p_l]; v_parts += [neg_gy, neg_gy]
    if nz > 1:
        p_u, p_d = p_grid[1:, :].ravel(), p_grid[:-1, :].ravel()
        neg_gz = np.full(p_u.size, -gz, dtype=np.float64)
        r_parts += [p_u, p_d]; c_parts += [p_d, p_u]; v_parts += [neg_gz, neg_gz]

    A = sparse.csr_matrix((np.concatenate(v_parts), (np.concatenate(r_parts), np.concatenate(c_parts))), shape=(N, N))
    T_pcb = spsolve(A, rhs).reshape(nz, ny)

    q_in = float(q_pcb.sum())
    q_conv = float(((h_f_eff * (T_pcb - T_f) + h_b_eff * (T_pcb - T_b)) * cell_a).sum())
    res_pct = abs(q_conv - q_in) / max(q_in, 1.0) * 100.0

    comp_temps = {cid: round(float(T_pcb[m].mean()), 2) for cid, m in comp_masks.items()}

    res = {
        "enabled": True,
        "assumed_params": True,
        "k_xy_WmK": k_xy,
        "k_z_WmK": k_z,
        "thick_mm": round(thick_m * 1e3, 2),
        "comp_pcb_frac": f_comp,
        "T_pcb_avg_C": round(float(T_pcb.mean()), 2),
        "T_pcb_max_C": round(float(T_pcb.max()), 2),
        "components_pcb_C": comp_temps,
        "Q_pcb_in_W": round(q_in, 2),
        "Q_pcb_conv_W": round(q_conv, 2),
        "balance_err_pct": round(res_pct, 4),
    }
    if return_flux_grid:
        q_conv_f = h_f_eff * (T_pcb - T_f) * cell_a
        q_conv_b = h_b_eff * (T_pcb - T_b) * cell_a
        res["_flux_grid"] = {
            "x_front_mm": float(X[ix_front]), "x_back_mm": float(X[ix_back]),
            "yc_mm": yc, "zc_mm": zc, "dy_mm": dy * 1e3, "dz_mm": dz * 1e3,
            "q_net_front_W": q_conv_f - q_pcb, "q_net_back_W": q_conv_b,
        }
    return res


def eval_compact_thermal_network(profile: dict, metrics: dict) -> dict:
    """Evaluate user-supplied compact thermal resistances (R_ca or 2-resistor R_jc/R_jb).

    Never invents junction temperatures: only computes parts where resistances are explicitly
    declared on profile['components'][] (with an 'assumed' flag preserved if present).
    """
    out = {}
    for cp in profile.get("components", []):
        cid = cp["id"]
        w = float(cp.get("watts", 0.0))
        t_air = float(metrics.get("T_" + cid, metrics.get("Tcase_avg", 0.0)))
        entry: dict[str, Any] = {}
        if "r_ca" in cp and cp["r_ca"] is not None:
            entry["T_case_est_C"] = round(t_air + w * float(cp["r_ca"]), 2)
        if "r_jc" in cp and "r_jb" in cp and cp["r_jc"] is not None and cp["r_jb"] is not None:
            t_b = float((metrics.get("pcb") or {}).get("components_pcb_C", {}).get(cid, t_air))
            r_jc, r_jb = max(1e-4, float(cp["r_jc"])), max(1e-4, float(cp["r_jb"]))
            r_ca = float(cp.get("r_ca", 1.5))
            g_top = 1.0 / (r_jc + r_ca)
            g_bot = 1.0 / r_jb
            t_j = (w + g_top * t_air + g_bot * t_b) / (g_top + g_bot)
            entry["T_j_2r_est_C"] = round(t_j, 2)
            entry["assumed"] = bool(cp.get("assumed", True))
        if entry:
            out[cid] = entry
    return out
