"""
OpenAirflow Studio — Universal Profile-Driven CFD & Simulation Engine (MIT License)

Modular facade re-exporting all public symbols from:
  - case_io: Case binary writer, streaming read_out, .air exporter & mtime-cached header reader
  - acoustics_pq: 9-knot PCHIP P-Q curves, Idelchik grilles, rotor kex, 5th-power acoustic law
  - mesh_gen: zero-dependency procedural 3D WebGL2 mesh & wireframe generator
  - stats_trace: autocorrelation-aware Batch Means 95% CI, LES-IQ & CSR trace probe builder
  - stl_builder & physics_models: 2-manifold STL kit builder, dust filters, radiation & PCB CHT
"""
from __future__ import annotations

import os
import subprocess
import threading
import time
from pathlib import Path
import numpy as np
from scipy.interpolate import CubicSpline
from scipy.ndimage import binary_opening, label
from scipy.spatial import cKDTree

from stl_builder import (
    export_printable_stl_kit, normalize_custom_shape,
    primitives_to_tris, rasterize_baffles,
)
from physics_models import (
    DUST_FILTER_PRESETS, compute_internal_radiation, eval_compact_thermal_network,
    resolve_dust_filter, solve_anisotropic_pcb_cht,
)
from case_io import (
    ROOT_DIR, SOLVER_DIR, GPU_EXE, KEX_FILE,
    RHO_DEFAULT, CP_AIR, MAXZ, HX_MAX, WALL_CODE0, WALL_U, HX_EXP,
    Case, centers, _box_idx_1d, load_profile, detect_cooling_mode,
    read_out, export_air_profile, read_air_head_cached, invalidate_air_head_cache,
)
from acoustics_pq import (
    FAN_SIZE_PRESETS, load_kex, kex_for, Kperf, Klin, plate_h,
    _fan_override, build_pq_table, apply_custom_fans, _fan_proximity_penalty_db,
    calc_profile_noise, _infer_hx_flow_axes, auto_us,
)
from mesh_gen import (
    _box_mesh, _cyl_mesh, _fan_ring_mesh, generate_display_mesh,
)
from stats_trace import (
    _T975, _t_crit_95, batch_means_ci, _parse_les_iq, parse_gpu_mlups,
    _build_probe_file, _parse_trace_stats,
)


def apply_baffles(c, x, y, z, dx, baffles, interior):
    return rasterize_baffles(c, x, y, z, dx, baffles, interior)


def build_from_profile(profile, dx=4.0, rpm_overrides=None, dir_overrides=None,
                       watts_overrides=None, baffles=None, us=None,
                       custom_fans=None, hx_zones=None):
    """Build complete PC-case CFD Case directly from a JSON profile (1D/sub-box accelerated, bit-exact)."""
    profile = apply_custom_fans(profile, custom_fans)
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
    d = dx * 1e-3
    coords_1d = (X, Y, Z)
    near = lambda A, v: int(np.argmin(np.abs(A - v)))

    def box_sl(b):
        """Contiguous 3D slice (sz, sy, sx) for [x0, x1) x [y0, y1) x [z0, z1), or None if empty."""
        ix = np.flatnonzero((X >= b[0]) & (X < b[1]))
        if not ix.size:
            return None
        iy = np.flatnonzero((Y >= b[2]) & (Y < b[3]))
        if not iy.size:
            return None
        iz = np.flatnonzero((Z >= b[4]) & (Z < b[5]))
        if not iz.size:
            return None
        return (slice(int(iz[0]), int(iz[-1]) + 1),
                slice(int(iy[0]), int(iy[-1]) + 1),
                slice(int(ix[0]), int(ix[-1]) + 1))

    def B(b):
        m = np.zeros(c.sh, bool)
        sl = box_sl(b)
        if sl is not None:
            m[sl] = True
        return m

    def solid_idx1d(b):
        idx = []
        for A, lo, hi in ((X, b[0], b[1]), (Y, b[2], b[3]), (Z, b[4], b[5])):
            k = np.flatnonzero((A >= lo) & (A < hi))
            idx.append(k if k.size else np.array([near(A, 0.5 * (lo + hi))]))
        return (idx[2], idx[1], idx[0])  # (kz, ky, kx)

    def solid(b):
        kz_, ky_, kx_ = solid_idx1d(b)
        return (slice(int(kz_[0]), int(kz_[-1]) + 1),
                slice(int(ky_[0]), int(ky_[-1]) + 1),
                slice(int(kx_[0]), int(kx_[-1]) + 1))

    solids_list = profile.get("solids", [])
    pre_solids = [(s["box"], solid_idx1d(s["box"])) for s in solids_list]

    def walls_around(b):
        keep = np.zeros(c.sh, bool)
        for sb, ix_t in pre_solids:
            for a in range(3):
                k = ix_t[2 - a]
                if sb[2 * a] < b[2 * a]:
                    sl_t = [slice(int(ix_t[0][0]), int(ix_t[0][-1]) + 1),
                            slice(int(ix_t[1][0]), int(ix_t[1][-1]) + 1),
                            slice(int(ix_t[2][0]), int(ix_t[2][-1]) + 1)]
                    sl_t[2 - a] = int(k[0])
                    keep[tuple(sl_t)] = True
                if sb[2 * a + 1] > b[2 * a + 1]:
                    sl_t = [slice(int(ix_t[0][0]), int(ix_t[0][-1]) + 1),
                            slice(int(ix_t[1][0]), int(ix_t[1][-1]) + 1),
                            slice(int(ix_t[2][0]), int(ix_t[2][-1]) + 1)]
                    sl_t[2 - a] = int(k[-1])
                    keep[tuple(sl_t)] = True
        return keep

    def por(m, ax, K, Dl=0.0, L=None, cross=300.0):
        L = L or d
        kv = [0.0, 0.0, 0.0]; dv = [cross] * 3
        kv[ax] = K; dv[ax] = Dl / L
        c.fl[m] = 0
        c.zn[m] = c.zone(K=kv, L=L, D=dv)

    # 1. Outer Case Shell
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
        X_h = X[kx[0]:kx[1] + 1]
        Y_h = Y[ky[0]:ky[1] + 1]
        in_xy = (Y_h[:, None] < cy_c) & (X_h[None, :] < cx_c)
        rr_2d = np.hypot(X_h[None, :] - cx_c, Y_h[:, None] - cy_c)
        out_2d = in_xy & (rr_2d >= cr_r + 1.4 * dx)
        ring_2d = in_xy & (rr_2d > cr_r - 0.3 * dx) & (rr_2d < cr_r + 1.4 * dx)
        sh_h = c.shell[hull]
        in_h = inner[hull]
        sh_h[:, out_2d] = False
        in_h[:, out_2d] = False
        sh_h[:, ring_2d] = True
        in_h[:, ring_2d] = False
    c.fl[c.shell] = 1
    I = {"openings": [], "warnings": [], "z_desk": z_desk, "inner": inner}

    # Validate override keys up front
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

    # Desk feet & desk surface
    c.fl[0] = 1
    if desk_gap > 0:
        fx_in = min(18.0, 0.2 * (ix1 - ix0))
        fy_in = min(25.0, 0.2 * (iy1 - iy0))
        fw_x = min(12.0, 0.65 * fx_in)
        fw_y = min(15.0, 0.60 * fy_in)
        for fx in (ix0 + fx_in, ix1 - fx_in):
            for fy in (iy0 + fy_in, iy1 - fy_in):
                sl_f = box_sl([fx - fw_x, fx + fw_x, fy - fw_y, fy + fw_y, z_desk, iz0])
                if sl_f is not None:
                    c.fl[sl_f][~c.shell[sl_f]] = 1

    # 2. Shell Openings & Dust Filters (pure 2D plane construction)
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
            k_op = near(coords_1d[ax], at)
        o2 = [a for a in range(3) if a != ax]
        b2 = op["box"]
        m0 = (coords_1d[o2[0]] >= b2[0]) & (coords_1d[o2[0]] < b2[1])
        m1 = (coords_1d[o2[1]] >= b2[2]) & (coords_1d[o2[1]] < b2[3])
        if not (m0.any() and m1.any()):
            if not m0.any():
                m0[near(coords_1d[o2[0]], 0.5 * (float(b2[0]) + float(b2[1])))] = True
            if not m1.any():
                m1[near(coords_1d[o2[1]], 0.5 * (float(b2[2]) + float(b2[3])))] = True
        m = np.zeros(c.sh, bool)
        s_op = [slice(None)] * 3
        s_op[2 - ax] = k_op
        # In (Z, Y, X) order, o2[1] > o2[0] -> 2 - o2[1] < 2 - o2[0] (outer 2D axis is o2[1], inner is o2[0])
        m[tuple(s_op)] = m1[:, None] & m0[None, :]
        m &= c.shell
        if not m.any():
            I["warnings"].append(f"opening '{op['name']}' is not on a case panel (check axis/at)")
            continue
        sig = float(op.get("open", 0.55))
        f_scale = float(op.get("filter_scale", 1.0))
        kf_i, df_i, _ = resolve_dust_filter(op.get("dust_filter", False), rho=rho, opening_scale=f_scale)
        por(m, ax, Kperf(sig) + kf_i, df_i)
        I[op["name"]] = m
        I["openings"].append((op["name"], ax, 1 if at < 0.5 * (I_box["xyz"[ax]][0] + I_box["xyz"[ax]][1]) else -1, m))

    # 3. Internal Solids, Voids, Late Solids, Hoses (cKDTree sub-box exact squared distance)
    shell0 = c.fl[c.shell].copy()
    for _, ix_t in pre_solids:
        c.fl[slice(int(ix_t[0][0]), int(ix_t[0][-1]) + 1),
             slice(int(ix_t[1][0]), int(ix_t[1][-1]) + 1),
             slice(int(ix_t[2][0]), int(ix_t[2][-1]) + 1)] = 1
    for v in profile.get("voids", []):
        sl_v = box_sl(v["box"])
        if sl_v is not None:
            wa = walls_around(v["box"])
            c.fl[sl_v][~wa[sl_v]] = 0
    for s in profile.get("late_solids", []):
        c.fl[solid(s["box"])] = 1
    c.fl[c.shell] = shell0
    for hose in profile.get("hoses", []):
        w = np.asarray(hose["pts"], float)
        rad = float(hose.get("radius", 6.3))
        ts = np.r_[0, np.cumsum(np.linalg.norm(np.diff(w, axis=0), axis=1))]
        qs = CubicSpline(ts, w)(np.linspace(0, ts[-1], 200))
        qmin, qmax = qs.min(axis=0) - (rad + dx), qs.max(axis=0) + (rad + dx)
        ix_h = np.flatnonzero((X > qmin[0]) & (X < qmax[0]))
        iy_h = np.flatnonzero((Y > qmin[1]) & (Y < qmax[1]))
        iz_h = np.flatnonzero((Z > qmin[2]) & (Z < qmax[2]))
        if ix_h.size and iy_h.size and iz_h.size:
            sl_h = (slice(int(iz_h[0]), int(iz_h[-1]) + 1),
                    slice(int(iy_h[0]), int(iy_h[-1]) + 1),
                    slice(int(ix_h[0]), int(ix_h[-1]) + 1))
            zh, yh, xh = np.meshgrid(Z[sl_h[0]], Y[sl_h[1]], X[sl_h[2]], indexing="ij")
            pts_h = np.column_stack([xh.ravel(), yh.ravel(), zh.ravel()])
            _, nn_idx = cKDTree(qs).query(pts_h, k=1)
            r2_min = ((pts_h - qs[nn_idx]) ** 2).sum(axis=1).reshape(zh.shape)
            c.fl[sl_h] = np.where((r2_min < rad ** 2) & ~c.shell[sl_h], 1, c.fl[sl_h])

    # 4. Porous Media & Heat Exchangers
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
            c.fl[m & ~walls_around(bx)] = 0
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
            fl_ax = _infer_hx_flow_axes(pz)
            raw_z = hx_zones if hx_zones is not None else os.environ.get("OAF_HX_ZONES", pz["hx"].get("zones", 1))
            n_zones = max(1, min(3, int(raw_z or 1)))
            if n_zones > 1 and len(c.hW) + n_zones <= HX_MAX:
                spans = [(bx[1] - bx[0], 0), (bx[3] - bx[2], 1), (bx[5] - bx[4], 2)]
                sp_ax = max(spans, key=lambda t: t[0])[1]
                A_sp = coords_1d[sp_ax]
                edges = np.linspace(bx[2 * sp_ax], bx[2 * sp_ax + 1], n_zones + 1)
                sub_ids = []
                for zi in range(n_zones):
                    c1d = (A_sp >= edges[zi] - 1e-6) & (A_sp < edges[zi + 1] + (1e-6 if zi == n_zones - 1 else 0.0))
                    bshape = [1, 1, 1]; bshape[2 - sp_ax] = len(A_sp)
                    sm = m & c1d.reshape(bshape)
                    if not sm.any():
                        continue
                    sub_ids.append(len(c.hW))
                    c.exch(sm, W_val / n_zones, (ua / n_zones) / (sm.sum() * d ** 3), float(pz["hx"].get("u_ref", 0.0)),
                           float(pz["hx"].get("m", HX_EXP)), flow_axes=fl_ax)
                if sub_ids:
                    hx_meta[hx_id] = {"mask": m, "watts": W_val, "ua": ua, "index": sub_ids[0], "sub_indices": sub_ids,
                                      "r_junction": pz["hx"].get("r_junction"), "flow_axes": fl_ax}
                else:
                    c.exch(m, W_val, ua / (m.sum() * d ** 3), float(pz["hx"].get("u_ref", 0.0)),
                           float(pz["hx"].get("m", HX_EXP)), flow_axes=fl_ax)
                    hx_meta[hx_id] = {"mask": m, "watts": W_val, "ua": ua, "index": len(c.hW) - 1,
                                      "r_junction": pz["hx"].get("r_junction"), "flow_axes": fl_ax}
            else:
                c.exch(m, W_val, ua / (m.sum() * d ** 3), float(pz["hx"].get("u_ref", 0.0)),
                       float(pz["hx"].get("m", HX_EXP)), flow_axes=fl_ax)
                hx_meta[hx_id] = {"mask": m, "watts": W_val, "ua": ua, "index": len(c.hW) - 1,
                                  "r_junction": pz["hx"].get("r_junction"), "flow_axes": fl_ax}
            total_W += W_val
        I[pz["name"]] = m

    # 5. Custom 3D-Printable Baffles (allocates 3D coordinate grids lazily ONLY when baffles exist)
    if baffles:
        x_g, y_g, z_g = np.meshgrid(Z, Y, X, indexing="ij")[::-1]
        I["baffle"] = apply_baffles(c, x_g, y_g, z_g, dx, baffles, I_box)
        del x_g, y_g, z_g

    # 6. Fans (localized sub-box + 2D hypot -> ~1000x fewer operations, 100% IEEE-754 bit-identical)
    rpm_ov = rpm_overrides or {}
    dir_ov = dir_overrides or {}
    F = []
    used_rpm = {}
    used_dir = {}
    for f in profile["fans"]:
        fid, grp = f["id"], f["group"]
        r_val = float(_fan_override(rpm_ov, fid, grp, f["rpm"]))
        d_val = int(_fan_override(dir_ov, fid, grp, f["dir"]))
        used_rpm[fid] = r_val
        used_dir[fid] = d_val
        ax = int(f["axis"])
        ctr = f["center"]
        size, bore, hub, th = float(f["size"]), float(f["bore"]), float(f["hub"]), float(f.get("thick", 25.0))
        clear_pad = float(f.get("clear_through", 0.0))
        o2 = [i for i in range(3) if i != ax]
        ext = [0.0, 0.0, 0.0]
        ext[ax] = th / 2.0 + max(0.0, clear_pad)
        perp_r = max(size, bore, hub) / 2.0
        ext[o2[0]] = perp_r
        ext[o2[1]] = perp_r
        ix_f = np.flatnonzero(np.abs(X - ctr[0]) <= ext[0] + 1e-9)
        iy_f = np.flatnonzero(np.abs(Y - ctr[1]) <= ext[1] + 1e-9)
        iz_f = np.flatnonzero(np.abs(Z - ctr[2]) <= ext[2] + 1e-9)
        if not (ix_f.size and iy_f.size and iz_f.size):
            I["warnings"].append(f"fan '{fid}' has zero fluid cells inside case shell (check center/thick)")
            continue
        sl_f = (slice(int(iz_f[0]), int(iz_f[-1]) + 1),
                slice(int(iy_f[0]), int(iy_f[-1]) + 1),
                slice(int(ix_f[0]), int(ix_f[-1]) + 1))
        d_sub = (X[sl_f[2]] - ctr[0], Y[sl_f[1]] - ctr[1], Z[sl_f[0]] - ctr[2])
        sh_sub = c.shell[sl_f]
        sub_shape = sh_sub.shape
        b_ax = [1, 1, 1]; b_ax[2 - ax] = len(d_sub[ax])
        b_o0 = [1, 1, 1]; b_o0[2 - o2[0]] = len(d_sub[o2[0]])
        b_o1 = [1, 1, 1]; b_o1[2 - o2[1]] = len(d_sub[o2[1]])
        ad_ax = np.abs(d_sub[ax]).reshape(b_ax)
        d0_v = d_sub[o2[0]].reshape(b_o0)
        d1_v = d_sub[o2[1]].reshape(b_o1)
        rad_sub = np.hypot(d0_v, d1_v)
        lay_sub = (ad_ax <= th / 2.0) & ~sh_sub
        fl_sub = c.fl[sl_f]
        if f.get("frame", True):
            sq_sub = np.maximum(np.abs(d0_v), np.abs(d1_v)) <= size / 2.0
            fl_sub[lay_sub & sq_sub & (rad_sub > bore / 2.0)] = 1
        if hub > 0.0:
            fl_sub[lay_sub & (rad_sub <= hub / 2.0)] = 1
        if clear_pad > 0:
            lay_c = (ad_ax <= th / 2.0 + clear_pad) & ~sh_sub
            fl_sub[lay_c & (rad_sub <= bore / 2.0) & (rad_sub > hub / 2.0)] = 0
        m_sub = lay_sub & (rad_sub <= bore / 2.0) & ((rad_sub > hub / 2.0) if hub > 0.0 else True)
        if not m_sub.any():
            I["warnings"].append(f"fan '{fid}' has zero fluid cells inside case shell (check center/thick)")
            continue
        fl_sub[m_sub] = 0
        m = np.zeros(c.sh, bool)
        m[sl_f] = m_sub
        I[f"fan_{fid}"] = m
        if r_val <= 1.0:
            K_s = [0.0, 0.0, 0.0]; K_s[ax] = 2.5
            c.zn[m] = c.zone(K=K_s, L=th * 1e-3)
            continue
        s = r_val / float(f["rpm0"])
        nvec = [0.0, 0.0, 0.0]; nvec[ax] = float(d_val)
        kex_kind = "side" if size >= 135 else ("gpu" if size <= 110 else "top")
        kex_v = kex_for(KEX, kex_kind, dx, thick_mm=th)
        cc = [float(np.interp(ctr[i], A, np.arange(len(A)))) for i, A in enumerate(coords_1d)]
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
    for hid, hm in hx_meta.items():
        s_ids = hm.get("sub_indices")
        if s_ids:
            codes = [s + 1 for s in s_ids]
            hm["mask"] = hm["mask"] & (c.fl == 0) & np.isin(c.hx, codes)
            for s in s_ids:
                ms = hm["mask"] & (c.hx == s + 1)
                c.hV[s] = (hm["ua"] / len(s_ids)) / (max(1, ms.sum()) * d ** 3)
        else:
            hm["mask"] = hm["mask"] & (c.fl == 0) & (c.hx == hm["index"] + 1)
            c.hV[hm["index"]] = hm["ua"] / (max(1, hm["mask"].sum()) * d ** 3)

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


def analyze_profile(profile, r, c, X, Y, Z, I, F, hx_meta, total_W, used_rpm, used_dir,
                    rad_on=None, pcb_on=None, pcb_return_grid=False):
    fl = (c.fl == 0)
    o = {}
    for fid, q in zip(F, r["Q"]):
        o["Q_" + fid] = float(q)
    for f in profile.get("fans", []):
        o.setdefault("Q_" + f["id"], 0.0)
    for hid, hm in hx_meta.items():
        s_ids = hm.get("sub_indices")
        if s_ids:
            ts = [float(r["hxT"][s]) for s in s_ids]
            o["Thx_" + hid] = float(np.mean(ts))
            o["Thx_" + hid + "_min"] = round(float(np.min(ts)), 2)
            o["Thx_" + hid + "_max"] = round(float(np.max(ts)), 2)
            o["Thx_" + hid + "_zone_spread"] = round(float(np.max(ts) - np.min(ts)), 2)
            o["UA_" + hid] = float(sum(r["hxUA"][s] for s in s_ids))
        else:
            i = hm["index"]
            o["Thx_" + hid] = float(r["hxT"][i])
            o["UA_" + hid] = float(r["hxUA"][i])
        if hm.get("r_junction") is not None:
            o["Tj_" + hid] = o["Thx_" + hid] + hm["watts"] * float(hm["r_junction"])
        m_hx = hm["mask"] & fl
        if m_hx.any() and "u" in r:
            fl_ax = hm.get("flow_axes")
            if fl_ax is not None:
                u_n = np.sqrt(fl_ax[0] * r["u"][0][m_hx] ** 2 + fl_ax[1] * r["u"][1][m_hx] ** 2 + fl_ax[2] * r["u"][2][m_hx] ** 2)
            else:
                u_n = np.sqrt(r["u"][0][m_hx] ** 2 + r["u"][1][m_hx] ** 2 + r["u"][2][m_hx] ** 2)
            u_mean = float(u_n.mean())
            o["hx_uniformity_" + hid] = round(float(u_n.std() / max(u_mean, 1e-4)), 3)
            t_hx_cells = r["T"][m_hx]
            o["hx_T_spread_" + hid] = round(float(np.percentile(t_hx_cells, 95) - np.percentile(t_hx_cells, 5)), 2)

    dx_mm = float(X[1] - X[0]) if len(X) > 1 else 4.0
    T_arr = r["T"]
    for pname, pbox in profile.get("probes", {}).items():
        iz, iy, ix = _box_idx_1d(X, Y, Z, pbox, pad=0.0)
        vals = T_arr[np.ix_(iz, iy, ix)][fl[np.ix_(iz, iy, ix)]] if (iz.size and iy.size and ix.size) else np.empty(0)
        if not vals.size:
            h_p = 0.5 * dx_mm + 1e-6
            iz, iy, ix = _box_idx_1d(X, Y, Z, pbox, pad=h_p)
            vals = T_arr[np.ix_(iz, iy, ix)][fl[np.ix_(iz, iy, ix)]] if (iz.size and iy.size and ix.size) else np.empty(0)
        o["T_" + pname] = float(vals.mean()) if vals.size else 0.0

    o["Thx_rad"] = o.get("Thx_cpu", o.get("T_rad_in", 0.0))
    o["Tin_rad"] = o.get("T_rad_in", o.get("T_cpu_in", 0.0))
    o["Tin_gpu"] = o.get("T_gpu_in", 0.0)
    o["Thx_gpu"] = o.get("Thx_gpu", o["Tin_gpu"])
    o["Tvrm"] = o.get("T_vrm", 0.0)
    o["Tmem"] = o.get("T_mem", 0.0)
    o["Tpch"] = o.get("T_pch", 0.0)
    if "inner" in I:
        m_int = I["inner"] & fl
        o["Tcase_avg"] = float(T_arr[m_int].mean()) if m_int.any() else 0.0
    else:
        I_box = profile["interior"]
        ix_i = np.flatnonzero((X > I_box["x"][0] + 2) & (X < I_box["x"][1] - 2))
        iy_i = np.flatnonzero((Y > I_box["y"][0] + 2) & (Y < I_box["y"][1] - 2))
        iz_i = np.flatnonzero((Z > I_box["z"][0] + 5) & (Z < I_box["z"][1] - 5))
        vals_i = T_arr[np.ix_(iz_i, iy_i, ix_i)][fl[np.ix_(iz_i, iy_i, ix_i)]] if (iz_i.size and iy_i.size and ix_i.size) else np.empty(0)
        o["Tcase_avg"] = float(vals_i.mean()) if vals_i.size else 0.0
    o["heat_out"] = float(r["ho"])
    n_f = np.where(c.hx >= WALL_CODE0, c.hx - WALL_CODE0 + 1.0, 0.0)
    o["wall_loss"] = float((n_f * r["T"]).sum() * I.get("wall_U", 0.0) * c.dx ** 2)
    o["total_W"] = total_W
    o["heat_err"] = abs((o["heat_out"] + o["wall_loss"]) / max(total_W, 1.0) - 1.0)
    o["mass_err"] = abs(r["vout"] / r["vin"] - 1.0) if r.get("vin", 0.0) > 0 else None
    db, sr = calc_profile_noise(profile, used_rpm)
    o["noise_db"] = round(db, 2)
    o["sum_rpm"] = sr
    db_sys, _ = calc_profile_noise(profile, used_rpm, include_gpu=True, include_proximity=False)
    db_sys_prox, _ = calc_profile_noise(profile, used_rpm, include_gpu=True, include_proximity=True)
    o["system_noise_db"] = round(db_sys, 2)
    o["system_noise_prox_db"] = round(db_sys_prox, 2)

    use_rad = bool(rad_on) if rad_on is not None else (
        os.environ.get("OAF_RAD", "") in ("1", "y", "Y", "true") or bool((profile.get("radiation") or {}).get("enabled"))
    )
    if use_rad:
        o["radiation"] = compute_internal_radiation(profile, o)
    use_pcb = bool(pcb_on) if pcb_on is not None else (
        os.environ.get("OAF_PCB", "") in ("1", "y", "Y", "true") or bool((profile.get("pcb") or {}).get("enabled"))
    )
    if use_pcb:
        o["pcb"] = solve_anisotropic_pcb_cht(profile, r, X, Y, Z, return_flux_grid=pcb_return_grid)
    compact = eval_compact_thermal_network(profile, o)
    if compact:
        o["compact_thermal"] = compact
    return o


def _apply_twoway_feedback(c, q_base, hW_base, X, Y, Z, profile, o0, I, rho):
    """Conservative radiation + optional lateral PCB heat redistribution (reset from base each outer iter)."""
    c.q[:] = q_base
    c.hW[:] = hW_base
    rad = o0.get("radiation") or {}
    pcb = o0.get("pcb") or {}
    q_pairs = rad.get("Q_rad_from_gpu_W") or {}
    q_tot = float(rad.get("Q_rad_total_W", 0.0))
    fb = {
        "Q_rad_shifted_W": 0.0,
        "Q_pcb_reported_W": round(float(pcb.get("Q_pcb_in_W", 0.0)), 2),
        "Q_pcb_shifted_W": 0.0,
    }
    d3 = c.dx ** 3
    fl_in = (c.fl == 0) & I.get("inner", c.fl == 0)
    if rad.get("enabled") and q_tot > 0.05:
        ib = profile["interior"]
        pbox = {
            "glass_panel": [ib["x"][0], ib["x"][0] + 12, ib["y"][0], ib["y"][1], ib["z"][0], ib["z"][1]],
            "top_panel":   [ib["x"][0], ib["x"][1], ib["y"][0], ib["y"][1], ib["z"][1] - 12, ib["z"][1]],
            "front_panel": [ib["x"][0], ib["x"][1], ib["y"][0], ib["y"][0] + 12, ib["z"][0], ib["z"][1]],
            "rear_panel":  [ib["x"][0], ib["x"][1], ib["y"][1] - 12, ib["y"][1], ib["z"][0], ib["z"][1]],
            "right_panel": [ib["x"][1] - 12, ib["x"][1], ib["y"][0], ib["y"][1], ib["z"][0], ib["z"][1]],
        }
        def _bx(nm):
            if nm in pbox: return pbox[nm]
            for cp in profile.get("components", []):
                if cp["id"] == nm: return cp["box"]
            for s in profile.get("solids", []):
                sn = s.get("name", "").lower()
                if (nm == "mem" and ("ram" in sn or "ddr" in sn)) or (nm in sn): return s["box"]
            return None
        gpu_hm = (I.get("_hx_meta") or {}).get("gpu")
        gpu_idx = gpu_hm["index"] if gpu_hm else None
        deposited = 0.0
        for tgt, qw in q_pairs.items():
            if qw <= 0.01: continue
            bx = _bx(tgt)
            if bx is None: continue
            iz, iy, ix = _box_idx_1d(X, Y, Z, bx, pad=8.0)
            if not (iz.size and iy.size and ix.size): continue
            sl = np.ix_(iz, iy, ix)
            sub_m = fl_in[sl]
            cnt = int(sub_m.sum())
            if cnt > 0:
                q_sub = c.q[sl]
                q_sub[sub_m] += float(qw) / (cnt * d3) / (rho * CP_AIR)
                c.q[sl] = q_sub
                deposited += float(qw)
        if gpu_idx is not None and deposited > 0.0:
            c.hW[gpu_idx] = max(1.0, float(c.hW[gpu_idx]) - deposited)
        fb["Q_rad_shifted_W"] = round(deposited, 2)

    fg = pcb.get("_flux_grid")
    if pcb.get("enabled") and fg is not None:
        dx_mm = float(X[1] - X[0]) if len(X) > 1 else 4.0
        yc, zc, dy_h, dz_h = fg["yc_mm"], fg["zc_mm"], 0.5 * fg["dy_mm"], 0.5 * fg["dz_mm"]
        dq_cells = np.zeros_like(c.q)
        pos_w = 0.0
        for x_mm, q_mat in ((fg["x_front_mm"], fg["q_net_front_W"]), (fg["x_back_mm"], fg["q_net_back_W"])):
            ix = np.flatnonzero(np.abs(X - x_mm) <= 0.6 * dx_mm)
            if not ix.size: continue
            for j, zv in enumerate(zc):
                iz = np.flatnonzero((Z >= zv - dz_h) & (Z <= zv + dz_h))
                if not iz.size: continue
                for i, yv in enumerate(yc):
                    qw = float(q_mat[j, i])
                    if abs(qw) < 1e-4: continue
                    iy = np.flatnonzero((Y >= yv - dy_h) & (Y <= yv + dy_h))
                    if not iy.size: continue
                    sl = np.ix_(iz, iy, ix)
                    sub_m = fl_in[sl]
                    cnt = int(sub_m.sum())
                    if cnt > 0:
                        dq = qw / (cnt * d3) / (rho * CP_AIR)
                        tmp = dq_cells[sl]
                        tmp[sub_m] += dq
                        dq_cells[sl] = tmp
                        if qw > 0.0: pos_w += qw
        net_sum = float(dq_cells[fl_in].sum())
        if fl_in.any() and abs(net_sum) > 1e-12:
            nz_m = dq_cells != 0.0
            if nz_m.any():
                dq_cells[nz_m] -= net_sum / float(nz_m.sum())
        c.q += dq_cells
        fb["Q_pcb_shifted_W"] = round(pos_w, 2)
    return fb


def _run_solver_streamed(cmd, env, out_fn: Path, steps: int, outer_idx: int, max_outer: int,
                         progress_cb=None, cancel_check=None, proc_cb=None, log_cb=None) -> str:
    """Run pc_cfd_gpu via Popen while polling .out.log for real-time progress & cancellation."""
    log_path = Path(str(out_fn) + ".log")
    log_path.unlink(missing_ok=True)
    out_lines: list[str] = []
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, env=env)
    if proc_cb:
        proc_cb(proc)

    def _reader():
        if proc.stdout is None:
            return
        for line in proc.stdout:
            s = line.rstrip("\r\n")
            out_lines.append(s)
            if log_cb and s:
                log_cb(s)

    t_rd = threading.Thread(target=_reader, daemon=True)
    t_rd.start()
    last_logged_step = -1
    p_lo = 12.0 + 78.0 * (outer_idx / max(1, max_outer))
    p_span = 78.0 / max(1, max_outer)
    try:
        while proc.poll() is None:
            if cancel_check and cancel_check():
                proc.kill()
                raise InterruptedError("シミュレーションを中断しました。")
            if log_path.is_file():
                try:
                    lines = log_path.read_text(encoding="utf-8", errors="ignore").strip().splitlines()
                    if lines:
                        parts = lines[-1].split()
                        cur_st = int(parts[0])
                        t_sec = float(parts[1]) if len(parts) > 1 else 0.0
                        hx_toks = [p[1:] + "°C" for p in parts[2:] if p.startswith("H")]
                        frac = min(0.99, max(0.0, cur_st / max(1, steps)))
                        pct = int(round(p_lo + p_span * frac))
                        hx_str = f" | ΔT_hx: {', '.join(hx_toks[:2])}" if hx_toks else ""
                        iter_str = f" [連成 {outer_idx + 1}/{max_outer}]" if max_outer > 1 else ""
                        if progress_cb:
                            progress_cb(pct, f"GPU LBM 計算中{iter_str}: {cur_st:,} / {steps:,} steps ({t_sec:.2f}s){hx_str}")
                        if log_cb and cur_st != last_logged_step:
                            last_logged_step = cur_st
                            log_cb(f"[step {cur_st}/{steps}] t={t_sec:.2f}s{hx_str}")
                except Exception:
                    pass
            time.sleep(0.2)
        t_rd.join(timeout=2.0)
    finally:
        if proc_cb:
            proc_cb(None)
    stdout_all = "\n".join(out_lines)
    if proc.returncode != 0:
        if cancel_check and cancel_check():
            raise InterruptedError("シミュレーションを中断しました。")
        raise RuntimeError(f"GPU solver failed (code {proc.returncode}): {stdout_all[-800:]}")
    return stdout_all


def simulate(profile, dx=4.0, seconds=10.0, tag="run", avg_from=0.65, us=None, keep=False,
             fp16=None, trace=None, env_extra=None,
             progress_cb=None, cancel_check=None, proc_cb=None, log_cb=None, **build_kw):
    """Build, solve and analyse one case (thread-safe; shared by CLI scripts and GUI server)."""
    wd = ROOT_DIR / "runs"
    wd.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ)
    if env_extra:
        env.update({k: str(v) for k, v in env_extra.items()})
    hx_zones_val = env.get("OAF_HX_ZONES")
    if hx_zones_val is not None and "hx_zones" not in build_kw:
        build_kw = {**build_kw, "hx_zones": hx_zones_val}
    rad_on = env.get("OAF_RAD", "") in ("1", "y", "Y", "true") or bool((profile.get("radiation") or {}).get("enabled"))
    pcb_on = env.get("OAF_PCB", "") in ("1", "y", "Y", "true") or bool((profile.get("pcb") or {}).get("enabled"))
    twoway = str(env.get("OAF_COUPLING", "oneway")).lower() == "twoway" and (rad_on or pcb_on)

    if progress_cb:
        progress_cb(4, f"3D ボクセル格子を構築中 (dx={dx:g} mm)...")
    c, X, Y, Z, I, F, hx_meta, total_W, used_rpm, used_dir = build_from_profile(profile, dx=dx, us=us, **build_kw)
    I["_hx_meta"] = hx_meta
    nz, ny, nx = c.sh
    if log_cb:
        for w_msg in I.get("warnings", []):
            log_cb(f"[profile warning] {w_msg}")
        log_cb(f"[grid] {nx}x{ny}x{nz} ({nx*ny*nz:,} cells), dx={dx:g} mm, total_W={total_W:.1f} W")
    if cancel_check and cancel_check():
        raise InterruptedError("シミュレーションを中断しました。")

    bin_fn, out_fn = wd / f"{tag}.bin", wd / f"{tag}.out"
    trc_fn, prb_fn = wd / f"{tag}.trace.csv", wd / f"{tag}.probes.bin"
    steps = int(round(seconds / (c.dx / c.us)))
    if fp16 is not None:
        env["OAF_FP16"] = "1" if fp16 else "0"
    streamed = any(cb is not None for cb in (progress_cb, cancel_check, proc_cb, log_cb))
    if streamed and "OAF_LOG_STEPS" not in env:
        env["OAF_LOG_STEPS"] = str(max(500, min(2000, steps // 12)))

    use_trace = (env.get("OAF_TRACE", "1") not in ("0", "false", "no", "")) if trace is None else bool(trace)
    if use_trace:
        win_sec = float(env.get("OAF_TRACE_WIN", 0.0) or 0.0) or max(0.05, min(0.25, seconds / 16.0))
        _build_probe_file(prb_fn, profile, c, X, Y, Z, I)
        env.update({"OAF_TRACE": str(trc_fn), "OAF_TRACE_WIN": f"{win_sec:.4f}", "OAF_PROBES": str(prb_fn)})
    else:
        env["OAF_TRACE"] = "0"

    max_outer = 3 if twoway else 1
    q_base, hW_base = (c.q.copy(), list(c.hW)) if twoway else (None, None)
    tw_fb, prev_o = None, None
    rho = float(profile.get("rho", RHO_DEFAULT))
    stdout_last = ""
    try:
        for outer in range(max_outer):
            if progress_cb:
                progress_cb(int(10 + 78 * outer / max_outer),
                            f"GPU ソルバーを起動中 ({steps:,} steps, {'FP16' if env.get('OAF_FP16') == '1' else 'FP32'})...")
            c.write(bin_fn)
            cmd = [str(GPU_EXE), str(bin_fn), str(out_fn), str(steps), str(int(round(steps * avg_from))), "-"]
            if streamed:
                stdout_last = _run_solver_streamed(
                    cmd, env, out_fn, steps, outer, max_outer,
                    progress_cb=progress_cb, cancel_check=cancel_check, proc_cb=proc_cb, log_cb=log_cb,
                )
            else:
                pr = subprocess.run(cmd, capture_output=True, text=True, env=env)
                if pr.returncode != 0:
                    raise RuntimeError(f"GPU solver failed: {pr.stdout} {pr.stderr}")
                stdout_last = pr.stdout
            r = read_out(out_fn, rho=rho)
            o = analyze_profile(profile, r, c, X, Y, Z, I, F, hx_meta, total_W, used_rpm, used_dir,
                                rad_on=rad_on, pcb_on=pcb_on, pcb_return_grid=(twoway and outer < max_outer - 1))
            if twoway and prev_o is not None:
                dmax = max(abs(float(o.get(k, 0.0)) - float(prev_o.get(k, 0.0))) for k in ("Thx_gpu", "Tin_gpu", "Tvrm", "Tmem"))
                tw_fb["outer_iters"] = outer + 1
                tw_fb["max_delta_C"] = round(dmax, 3)
                tw_fb["converged"] = bool(dmax < 0.15)
                if dmax < 0.15:
                    break
            if twoway and outer < max_outer - 1:
                tw_fb = _apply_twoway_feedback(c, q_base, hW_base, X, Y, Z, profile, o, I, rho)
                tw_fb["outer_iters"] = outer + 1
                if "pcb" in o and "_flux_grid" in o["pcb"]:
                    del o["pcb"]["_flux_grid"]
                prev_o = o
        if "pcb" in o and "_flux_grid" in o["pcb"]:
            del o["pcb"]["_flux_grid"]
        if tw_fb is not None:
            o["twoway_feedback"] = tw_fb
        if (iq := _parse_les_iq(stdout_last)) is not None:
            o["les_iq"] = iq
        gpu_nm, mlups = parse_gpu_mlups(stdout_last)
        if mlups is not None:
            o["mlups"] = mlups
            o["gpu_name"] = gpu_nm
        trace_rows = None
        if use_trace:
            stats_ci, trace_rows = _parse_trace_stats(trc_fn, F, hx_meta, t_start=seconds * avg_from)
            if stats_ci:
                o["stats_ci"] = stats_ci
        return o, dict(c=c, X=X, Y=Y, Z=Z, I=I, F=F, r=r, hx_meta=hx_meta, rpm=used_rpm, dirs=used_dir,
                       steps=steps, stdout=stdout_last.strip(), trace=trace_rows)
    finally:
        if not keep:
            for f_tmp in (bin_fn, out_fn, Path(str(out_fn) + ".log"), trc_fn, prb_fn):
                f_tmp.unlink(missing_ok=True)
