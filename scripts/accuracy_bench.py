#!/usr/bin/env python3
"""Standalone analytical CFD accuracy & GPU throughput benchmarks for OpenAirflow Studio.

Quantitatively compares:
  1. Wide laminar Poiseuille channel (H=34 cells, Cs=0): baseline L2 / Linf accuracy.
  2. Narrow channel TRT wall-location test (H=8 cells at us=15 vs us=45, Cs=0):
     measures viscosity-dependent bounce-back slip error (TRT Lambda=3/16 eliminates drift!).
  3. Wall-bounded laminar-with-LES channel (H=12 cells, Cs=0.17):
     measures unphysical near-wall Smagorinsky over-damping (Van Driest damping fixes this!).
  4. Thermal step-plume TVD monotonicity & cross-stream sharpness (half-heated plug duct):
     measures TVD undershoot, downstream front gradient max|dT/dy|, and calorimetric closure.
  5. GPU throughput & effective memory bandwidth (GB/s and % of theoretical peak bandwidth)
     in BOTH FP32 and Shifted-FP16 on a realistic PC case grid (default: atx_mesh_aircooled dx=4mm).

Usage:
    python scripts/accuracy_bench.py [--json out.json] [--profile profiles/atx_mesh_aircooled.json] [--dx 4.0]
"""
from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "studio"))

import profile_engine as pe  # noqa: E402

RUNS = ROOT / "runs"

# Theoretical peak DRAM bandwidth (GB/s) for common GPUs (override with --peak-bw-gbs)
_KNOWN_PEAK_BW_GBS = {
    "RTX 5090": 1792.0,
    "RTX 5080": 960.0,
    "RTX 4090": 1008.0,
    "RTX 4080 SUPER": 736.0,
    "RTX 4080": 716.8,
    "RTX 4070 Ti": 504.2,
    "RTX 3090 Ti": 1008.0,
    "RTX 3090": 936.2,
    "RTX 3080": 760.3,
    "RX 7900 XTX": 960.0,
    "RX 7900 XT": 800.0,
    "RX 9070 XT": 644.6,
}


def _parse_gpu_header(stdout: str) -> tuple[str, float | None]:
    m = re.search(r"\[GPU:\s*([^\]]+)\].*?([\d.]+)\s*MLUPS", stdout)
    if not m:
        return "unknown", None
    return m.group(1).strip(), float(m.group(2))


def _lookup_peak_bw(gpu_name: str, override: float = 0.0) -> float | None:
    if override > 0.0:
        return override
    up = gpu_name.upper()
    for key, bw in _KNOWN_PEAK_BW_GBS.items():
        if key.upper() in up:
            return bw
    return None


def _bw_metrics(gpu_name: str, mlups: float | None, fp16: bool, peak_override: float = 0.0) -> dict:
    # Minimum two-grid D3Q19 population traffic: 19 read + 19 write
    b_per_cell = 2 * 19 * (2 if fp16 else 4)  # 76 B/LU (FP16), 152 B/LU (FP32)
    eff_bw = (mlups * b_per_cell / 1000.0) if mlups is not None else None
    peak_bw = _lookup_peak_bw(gpu_name, peak_override)
    pct = (eff_bw / peak_bw * 100.0) if (eff_bw is not None and peak_bw) else None
    return {
        "gpu": gpu_name,
        "fp16": fp16,
        "mlups": round(mlups, 1) if mlups is not None else None,
        "bytes_per_lu_min": b_per_cell,
        "eff_bw_gbs": round(eff_bw, 1) if eff_bw is not None else None,
        "peak_bw_gbs": round(peak_bw, 1) if peak_bw is not None else None,
        "peak_bw_pct": round(pct, 1) if pct is not None else None,
    }


def _solve(c, sec, tag="bench", avg=0.5, fp16=False, env_extra=None):
    RUNS.mkdir(exist_ok=True)
    b, o = RUNS / f"{tag}.bin", RUNS / f"{tag}.out"
    c.write(b)
    st = int(sec / (c.dx / c.us))
    env = dict(os.environ)
    env["OAF_FP16"] = "1" if fp16 else "0"
    if env_extra:
        env.update(env_extra)
    t0 = time.time()
    pr = subprocess.run(
        [str(pe.GPU_EXE), str(b), str(o), str(st), str(int(st * avg)), "-"],
        capture_output=True,
        text=True,
        env=env,
    )
    wall = time.time() - t0
    if pr.returncode != 0:
        raise RuntimeError(f"solver failed for {tag}: {pr.stderr.strip()[-800:]}")
    r = pe.read_out(o)
    for f in (b, o, Path(str(o) + ".log")):
        f.unlink(missing_ok=True)
    gpu_name, gpu_mlups = _parse_gpu_header(pr.stdout)
    return r, gpu_name, gpu_mlups, wall


def bench_poiseuille_wide(sec=2.0, fp16=False, env_extra=None):
    n, dx, nu, us = 34, 1e-3, 2.0e-3, 40.0
    c = pe.Case(8, 8, n + 2, dx, us=us, nu=nu, Cs=0.0, gb=0.0, heat=0, bc=(2, 2, 2, 2, 1, 1), sponge=0)
    c.fl[0] = c.fl[-1] = 1
    H, g, L = n * dx, 40.0, 8 * dx
    c.fans.append((1e9, g * pe.RHO_DEFAULT * L, 0.0, 0.0, 1.0, L, 0.0, 0.0, 4.0, 4.0, 4.0, 1.0, 0.0, 0.0, -1))
    c.zn[c.fl == 0] = c.zone(fan=0)
    r, gpu_name, mlups, _ = _solve(c, sec, tag="bench_pois_wide", fp16=fp16, env_extra=env_extra)
    u = np.asarray(r["u"][0])[1:-1, 4, 4]
    y = (np.arange(n) + 0.5) * dx
    exact = g / (2.0 * nu) * y * (H - y)
    err = u - exact
    return {
        "l2_err_pct": round(float(np.sqrt(np.mean(err ** 2)) / np.sqrt(np.mean(exact ** 2)) * 100.0), 4),
        "linf_err_pct": round(float(np.abs(err).max() / exact.max() * 100.0), 4),
        "mlups": round(mlups, 1) if mlups is not None else None,
        "gpu": gpu_name,
    }


def bench_poiseuille_narrow_trt(sec=1.5, fp16=False, env_extra=None):
    """8-cell narrow gap at TWO lattice speeds (us=15 vs us=45 -> wide tau range!).
    Exact TRT Lambda=3/16 eliminates tau-dependent bounce-back wall slip."""
    n, dx, nu = 8, 1e-3, 6.0e-3
    H, g, L = n * dx, 120.0, 8 * dx
    y = (np.arange(n) + 0.5) * dx
    exact = g / (2.0 * nu) * y * (H - y)
    out = {}
    umean = {}
    for us in (15.0, 45.0):
        c = pe.Case(8, 8, n + 2, dx, us=us, nu=nu, Cs=0.0, gb=0.0, heat=0, bc=(2, 2, 2, 2, 1, 1), sponge=0)
        c.fl[0] = c.fl[-1] = 1
        c.fans.append((1e9, g * pe.RHO_DEFAULT * L, 0.0, 0.0, 1.0, L, 0.0, 0.0, 4.0, 4.0, 4.0, 1.0, 0.0, 0.0, -1))
        c.zn[c.fl == 0] = c.zone(fan=0)
        r, _, _, _ = _solve(c, sec, tag=f"bench_narrow_{int(us)}", fp16=fp16, env_extra=env_extra)
        u = np.asarray(r["u"][0])[1:-1, 4, 4]
        err = u - exact
        k = f"us{int(us)}"
        out[f"{k}_l2_pct"] = round(float(np.sqrt(np.mean(err ** 2)) / np.sqrt(np.mean(exact ** 2)) * 100.0), 4)
        out[f"{k}_linf_pct"] = round(float(np.abs(err).max() / exact.max() * 100.0), 4)
        umean[int(us)] = float(u.mean())
    out["viscosity_drift_pct"] = round(abs(umean[45] - umean[15]) / max(umean[45], 1e-9) * 100.0, 4)
    return out


def bench_wall_les_damping(sec=2.0, fp16=False, env_extra=None):
    """H=12 cell laminar duct WITH production LES enabled."""
    n, dx, nu, us = 12, 1e-3, 1.5e-3, 40.0
    H, g, L = n * dx, 120.0, 8 * dx
    c = pe.Case(8, 8, n + 2, dx, us=us, nu=nu, Cs=0.17, gb=0.0, heat=0, bc=(2, 2, 2, 2, 1, 1), sponge=0)
    c.fl[0] = c.fl[-1] = 1
    c.fans.append((1e9, g * pe.RHO_DEFAULT * L, 0.0, 0.0, 1.0, L, 0.0, 0.0, 4.0, 4.0, 4.0, 1.0, 0.0, 0.0, -1))
    c.zn[c.fl == 0] = c.zone(fan=0)
    r, _, _, _ = _solve(c, sec, tag="bench_wall_les", fp16=fp16, env_extra=env_extra)
    u = np.asarray(r["u"][0])[1:-1, 4, 4]
    y = (np.arange(n) + 0.5) * dx
    exact = g / (2.0 * nu) * y * (H - y)
    err = u - exact
    return {
        "l2_err_pct": round(float(np.sqrt(np.mean(err ** 2)) / np.sqrt(np.mean(exact ** 2)) * 100.0), 4),
        "linf_err_pct": round(float(np.abs(err).max() / exact.max() * 100.0), 4),
        "u_max_ratio": round(float(u.max() / exact.max()), 4),
    }


def bench_thermal_plume_tvd(sec=2.5, fp16=False, env_extra=None):
    """Sharp step-heated plug-flow duct (lower half heated with W=20 W)."""
    nx, ny, nz, dx = 8, 12, 72, 5e-3
    c = pe.Case(nx, ny, nz, dx, us=40.0, Cs=0.17, gb=0.0, heat=1, bc=(2, 2, 2, 2, 1, 1), sponge=5)
    c.zn[34] = c.zone(K=(0, 0, 4.0))
    c.fans.append((1e9, 10.0, 0.0, 0.0, 1.0, 6 * dx, 0.0, 0.0, 4, 6, 15, 0, 0, 1.0, -1))
    c.zn[12:18] = c.zone(fan=0)
    hx_mask = np.zeros(c.sh, dtype=bool)
    hx_mask[24:32, 1:ny // 2, 1:-1] = True
    W, UA = 20.0, 3.0
    c.exch(hx_mask, W, UA / (hx_mask.sum() * dx ** 3), u_ref=0.0)
    r, _, _, _ = _solve(c, sec, tag="bench_plume_tvd", avg=0.5, fp16=fp16, env_extra=env_extra)
    T = np.asarray(r["T"], dtype=np.float64)
    t_in = float(T[2:6, 1:-1, 1:-1].mean())
    min_T = float(T.min())
    plane = T[56, 1:-1, 1:-1]
    max_grad_y = float(np.abs(np.diff(plane, axis=0)).max() / dx)
    area = (nx - 2) * (ny - 2) * dx * dx
    uz_out = float(np.asarray(r["u"][2])[50:60, 1:-1, 1:-1].mean())
    dt_exact = W / (pe.RHO_DEFAULT * area * uz_out * pe.CP_AIR)
    dt_out = float(T[50:60, 1:-1, 1:-1].mean()) - t_in
    return {
        "min_T": round(min_T, 6),
        "max_grad_y_K_per_m": round(max_grad_y, 2),
        "energy_err_pct": round(abs(dt_out / dt_exact - 1.0) * 100.0, 4),
    }


def bench_gpu_throughput(profile_path: str, dx: float = 4.0, sec: float = 2.0, peak_bw_override: float = 0.0, env_extra=None):
    """Measure real GPU MLUPS and effective DRAM bandwidth on a full PC-case grid (FP32 & Shifted-FP16)."""
    prof = pe.load_profile(profile_path)
    out = {}
    for mode, fp16 in (("fp32", False), ("fp16", True)):
        o, ctx = pe.simulate(prof, dx=dx, seconds=sec, tag=f"bench_bw_{mode}", fp16=fp16, env_extra=env_extra)
        gpu_name, mlups = _parse_gpu_header(ctx["stdout"])
        bw = _bw_metrics(gpu_name, mlups, fp16=fp16, peak_override=peak_bw_override)
        bw.update({
            "cells": int(ctx["c"].fl.size),
            "dx_mm": dx,
            "steps": int(ctx["steps"]),
            "Thx_gpu": round(float(o["Thx_gpu"]), 2),
            "Thx_rad": round(float(o["Thx_rad"]), 2),
            "Tin_gpu": round(float(o["Tin_gpu"]), 2),
        })
        out[mode] = bw
    if out["fp32"]["mlups"] and out["fp16"]["mlups"]:
        out["fp16_speedup"] = round(out["fp16"]["mlups"] / out["fp32"]["mlups"], 2)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", default="")
    ap.add_argument("--profile", default=str(ROOT / "profiles" / "atx_mesh_aircooled.json"))
    ap.add_argument("--dx", type=float, default=4.0)
    ap.add_argument("--bw-sec", type=float, default=1.5)
    ap.add_argument("--peak-bw-gbs", type=float, default=0.0, help="override theoretical peak GPU bandwidth [GB/s]")
    ap.add_argument("--skip-bw", action="store_true", help="skip full-PC throughput benchmark")
    ap.add_argument("--skip-fp16-analytical", action="store_true", help="skip FP16 analytical duct check")
    args = ap.parse_args()

    report = {
        "poiseuille_wide": bench_poiseuille_wide(),
        "poiseuille_narrow_trt": bench_poiseuille_narrow_trt(),
        "wall_les_damping": bench_wall_les_damping(),
        "thermal_plume_tvd": bench_thermal_plume_tvd(),
    }
    if not args.skip_fp16_analytical:
        # Note: very-low-Re poiseuille_wide is expected to degrade in FP16 (below ULP);
        # record both so precision limits stay transparent.
        report["fp16_analytical"] = {
            "poiseuille_wide": bench_poiseuille_wide(fp16=True),
            "wall_les_damping": bench_wall_les_damping(fp16=True),
            "thermal_plume_tvd": bench_thermal_plume_tvd(fp16=True),
        }
    if not args.skip_bw and Path(args.profile).is_file():
        report["throughput"] = bench_gpu_throughput(
            args.profile, dx=args.dx, sec=args.bw_sec, peak_bw_override=args.peak_bw_gbs
        )
    print(json.dumps(report, indent=2))
    if args.json:
        Path(args.json).write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
