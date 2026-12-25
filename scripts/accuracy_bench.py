#!/usr/bin/env python3
"""Standalone analytical CFD accuracy benchmarks for OpenAirflow Studio.

Quantitatively compares:
  1. Wide laminar Poiseuille channel (H=34 cells, Cs=0): baseline L2 / Linf accuracy.
  2. Narrow channel TRT wall-location test (H=8 cells at us=20 vs us=40, Cs=0):
     measures viscosity-dependent bounce-back slip error (TRT Lambda=3/16 eliminates drift!).
  3. Wall-bounded laminar-with-LES channel (H=12 cells, Cs=0.17):
     measures unphysical near-wall Smagorinsky over-damping (Van Driest damping fixes this!).
  4. Thermal step-plume TVD monotonicity & cross-stream sharpness (half-heated plug duct):
     measures TVD undershoot, downstream front gradient max|dT/dy|, and calorimetric closure.

Usage:
    python scripts/accuracy_bench.py [--json out.json]
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "studio"))

import profile_engine as pe  # noqa: E402

RUNS = ROOT / "runs"


def _solve(c, sec, tag="bench", avg=0.5):
    RUNS.mkdir(exist_ok=True)
    b, o = RUNS / f"{tag}.bin", RUNS / f"{tag}.out"
    c.write(b)
    st = int(sec / (c.dx / c.us))
    pr = subprocess.run(
        [str(pe.GPU_EXE), str(b), str(o), str(st), str(int(st * avg)), "-"],
        capture_output=True,
        text=True,
    )
    if pr.returncode != 0:
        raise RuntimeError(f"solver failed for {tag}: {pr.stderr.strip()[-800:]}")
    r = pe.read_out(o)
    for f in (b, o, Path(str(o) + ".log")):
        f.unlink(missing_ok=True)
    return r


def _mlups(c, sec, wall):
    st = int(sec / (c.dx / c.us))
    return float(int(np.prod(c.sh)) * st / max(wall, 1e-9) / 1e6)


def bench_poiseuille_wide(sec=2.0):
    n, dx, nu, us = 34, 1e-3, 2.0e-3, 40.0
    c = pe.Case(8, 8, n + 2, dx, us=us, nu=nu, Cs=0.0, gb=0.0, heat=0, bc=(2, 2, 2, 2, 1, 1), sponge=0)
    c.fl[0] = c.fl[-1] = 1
    H, g, L = n * dx, 40.0, 8 * dx
    c.fans.append((1e9, g * pe.RHO_DEFAULT * L, 0.0, 0.0, 1.0, L, 0.0, 0.0, 4.0, 4.0, 4.0, 1.0, 0.0, 0.0, -1))
    c.zn[c.fl == 0] = c.zone(fan=0)
    t0 = time.time()
    r = _solve(c, sec, tag="bench_pois_wide")
    wall = time.time() - t0
    u = np.asarray(r["u"][0])[1:-1, 4, 4]
    y = (np.arange(n) + 0.5) * dx
    exact = g / (2.0 * nu) * y * (H - y)
    err = u - exact
    return {
        "l2_err_pct": round(float(np.sqrt(np.mean(err ** 2)) / np.sqrt(np.mean(exact ** 2)) * 100.0), 4),
        "linf_err_pct": round(float(np.abs(err).max() / exact.max() * 100.0), 4),
        "mlups": round(_mlups(c, sec, wall), 1),
    }


def bench_poiseuille_narrow_trt(sec=1.5):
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
        r = _solve(c, sec, tag=f"bench_narrow_{int(us)}")
        u = np.asarray(r["u"][0])[1:-1, 4, 4]
        err = u - exact
        k = f"us{int(us)}"
        out[f"{k}_l2_pct"] = round(float(np.sqrt(np.mean(err ** 2)) / np.sqrt(np.mean(exact ** 2)) * 100.0), 4)
        out[f"{k}_linf_pct"] = round(float(np.abs(err).max() / exact.max() * 100.0), 4)
        umean[int(us)] = float(u.mean())
    out["viscosity_drift_pct"] = round(abs(umean[45] - umean[15]) / max(umean[45], 1e-9) * 100.0, 4)
    return out


def bench_wall_les_damping(sec=2.0):
    """H=12 cell laminar duct WITH production Smagorinsky Cs=0.17 enabled.
    Standard undamped Smagorinsky injects spurious eddy viscosity in wall-adjacent cells;
    Van Driest wall damping sharply cuts this artificial drag."""
    n, dx, nu, us = 12, 1e-3, 1.5e-3, 40.0
    H, g, L = n * dx, 120.0, 8 * dx
    c = pe.Case(8, 8, n + 2, dx, us=us, nu=nu, Cs=0.17, gb=0.0, heat=0, bc=(2, 2, 2, 2, 1, 1), sponge=0)
    c.fl[0] = c.fl[-1] = 1
    c.fans.append((1e9, g * pe.RHO_DEFAULT * L, 0.0, 0.0, 1.0, L, 0.0, 0.0, 4.0, 4.0, 4.0, 1.0, 0.0, 0.0, -1))
    c.zn[c.fl == 0] = c.zone(fan=0)
    r = _solve(c, sec, tag="bench_wall_les")
    u = np.asarray(r["u"][0])[1:-1, 4, 4]
    y = (np.arange(n) + 0.5) * dx
    exact = g / (2.0 * nu) * y * (H - y)
    err = u - exact
    return {
        "l2_err_pct": round(float(np.sqrt(np.mean(err ** 2)) / np.sqrt(np.mean(exact ** 2)) * 100.0), 4),
        "linf_err_pct": round(float(np.abs(err).max() / exact.max() * 100.0), 4),
        "u_max_ratio": round(float(u.max() / exact.max()), 4),
    }


def bench_thermal_plume_tvd(sec=2.5):
    """Sharp step-heated plug-flow duct (lower half heated with W=20 W).
    Tests TVD monotonicity, downstream thermal front sharpness (higher max_grad_y = less numerical diffusion!),
    and exact calorimetric energy balance."""
    nx, ny, nz, dx = 8, 12, 72, 5e-3
    c = pe.Case(nx, ny, nz, dx, us=40.0, Cs=0.17, gb=0.0, heat=1, bc=(2, 2, 2, 2, 1, 1), sponge=5)
    c.zn[34] = c.zone(K=(0, 0, 4.0))
    c.fans.append((1e9, 10.0, 0.0, 0.0, 1.0, 6 * dx, 0.0, 0.0, 4, 6, 15, 0, 0, 1.0, -1))
    c.zn[12:18] = c.zone(fan=0)
    hx_mask = np.zeros(c.sh, dtype=bool)
    hx_mask[24:32, 1:ny // 2, 1:-1] = True
    W, UA = 20.0, 3.0
    c.exch(hx_mask, W, UA / (hx_mask.sum() * dx ** 3), u_ref=0.0)
    r = _solve(c, sec, tag="bench_plume_tvd", avg=0.5)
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", default="")
    args = ap.parse_args()
    report = {
        "poiseuille_wide": bench_poiseuille_wide(),
        "poiseuille_narrow_trt": bench_poiseuille_narrow_trt(),
        "wall_les_damping": bench_wall_les_damping(),
        "thermal_plume_tvd": bench_thermal_plume_tvd(),
    }
    print(json.dumps(report, indent=2))
    if args.json:
        Path(args.json).write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
