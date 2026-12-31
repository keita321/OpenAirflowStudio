#!/usr/bin/env python3
"""Morris Elementary Effects & OAT sensitivity screening for OpenAirflow Studio.

Perturbs assumed input uncertainties (ua, dust filter K, wall_U, total heat load,
hx.m exponent, fan RPM) and ranks calculated sensitivities [C] for GPU/CPU/air probes.
All outputs are calculated sensitivities, never measured errors.
"""
from __future__ import annotations

import argparse
import copy
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "studio"))
import profile_engine as pe  # noqa: E402

OUTPUT_KEYS = ("Thx_gpu", "Tin_gpu", "Thx_rad", "Tin_rad", "Tvrm", "Tmem", "Tcase_avg")
DEFAULT_FACTORS = [
    {"name": "ua_scale",     "lo": 0.70, "hi": 1.30, "desc": "HX UA multiplier (assumed +-30%)"},
    {"name": "filter_scale", "lo": 0.60, "hi": 1.60, "desc": "Filter resistance multiplier (assumed -40%/+60%)"},
    {"name": "wall_U_scale", "lo": 0.50, "hi": 1.50, "desc": "Panel wall_U multiplier (assumed +-50%)"},
    {"name": "heat_scale",   "lo": 0.90, "hi": 1.10, "desc": "Heat load multiplier (assumed +-10%)"},
    {"name": "hx_m_shift",   "lo": -0.15, "hi": 0.15, "desc": "HX velocity exponent m shift (0.5+-0.15)"},
    {"name": "rpm_scale",    "lo": 0.92, "hi": 1.08, "desc": "Fan RPM multiplier (assumed +-8%)"},
]


def apply_factors(base_prof: dict, x_phys: dict[str, float]):
    p = copy.deepcopy(base_prof)
    ua_sc = float(x_phys.get("ua_scale", 1.0))
    fl_sc = float(x_phys.get("filter_scale", 1.0))
    wu_sc = float(x_phys.get("wall_U_scale", 1.0))
    ht_sc = float(x_phys.get("heat_scale", 1.0))
    m_sh = float(x_phys.get("hx_m_shift", 0.0))
    rpm_sc = float(x_phys.get("rpm_scale", 1.0))
    for pz in p.get("porous_zones", []):
        if "hx" in pz:
            pz["hx"]["ua"] = float(pz["hx"]["ua"]) * ua_sc
            pz["hx"]["m"] = float(max(0.1, min(1.0, float(pz["hx"].get("m", 0.5)) + m_sh)))
    for op in p.get("openings", []):
        if op.get("dust_filter"):
            if "K_filter" in op:
                op["K_filter"] = float(op["K_filter"]) * fl_sc
            else:
                op["filter_scale"] = float(op.get("filter_scale", 1.0)) * fl_sc
    p["wall_U"] = float(p.get("wall_U", 4.0)) * wu_sc
    watts_ov = None
    if abs(ht_sc - 1.0) > 1e-9:
        watts_ov = {pz["hx"]["id"]: float(pz["hx"]["watts"]) * ht_sc for pz in p.get("porous_zones", []) if "hx" in pz}
        for cp in p.get("components", []):
            cp["watts"] = float(cp["watts"]) * ht_sc
    rpm_ov = {f["id"]: max(100.0, float(f["rpm"]) * rpm_sc) for f in p.get("fans", [])} if abs(rpm_sc - 1.0) > 1e-9 else None
    return p, rpm_ov, watts_ov


def generate_morris_trajectories(factors: list[dict], r: int = 3, levels: int = 4, seed: int = 42):
    rng = np.random.default_rng(seed)
    k = len(factors)
    delta = levels / (2.0 * (levels - 1)) if levels > 1 else 0.5
    grid = np.linspace(0.0, 1.0 - delta, max(1, levels // 2))
    points, edges = [], []
    for _ in range(r):
        x = rng.choice(grid, size=k).astype(np.float64)
        cur = len(points); points.append(x.copy())
        for j in rng.permutation(k):
            sgn = 1.0 if (x[j] + delta <= 1.0 + 1e-9) else -1.0
            xn = x.copy(); xn[j] = float(np.clip(x[j] + sgn * delta, 0.0, 1.0))
            nxt = len(points); points.append(xn)
            edges.append((int(j), float(xn[j] - x[j]), cur, nxt))
            x, cur = xn, nxt
    return points, edges


def compute_morris_stats(factors, edges, outputs, keys=OUTPUT_KEYS):
    stats = {}
    for ok in keys:
        rows = []
        for j, f in enumerate(factors):
            ees = [(float(outputs[ib].get(ok, 0.0)) - float(outputs[ia].get(ok, 0.0))) / d_u
                   for fj, d_u, ia, ib in edges if fj == j and abs(d_u) >= 1e-9]
            if not ees:
                continue
            a = np.asarray(ees, dtype=np.float64)
            rows.append({
                "factor": f["name"], "range": [f["lo"], f["hi"]],
                "mu_star_C": round(float(np.abs(a).mean()), 3),
                "mu_C": round(float(a.mean()), 3),
                "sigma_C": round(float(a.std(ddof=1)) if a.size >= 2 else 0.0, 3),
                "n_ee": int(a.size), "desc": f.get("desc", ""),
            })
        rows.sort(key=lambda r: r["mu_star_C"], reverse=True)
        stats[ok] = rows
    return stats


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--profile", required=True)
    ap.add_argument("--dx", type=float, default=5.0)
    ap.add_argument("--seconds", type=float, default=6.0)
    ap.add_argument("--r", type=int, default=3)
    ap.add_argument("--levels", type=int, default=4)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--fp16", action="store_true")
    ap.add_argument("--mode", choices=("morris", "oat"), default="morris")
    ap.add_argument("--json", default="")
    args = ap.parse_args()

    prof = pe.load_profile(args.profile)
    k = len(DEFAULT_FACTORS)
    if args.mode == "oat":
        b = np.full(k, 0.5, dtype=np.float64)
        points, edges = [b], []
        for j in range(k):
            lo, hi = b.copy(), b.copy(); lo[j], hi[j] = 0.0, 1.0
            i0, i1 = len(points), len(points) + 1
            points.extend([lo, hi]); edges.append((j, 1.0, i0, i1))
    else:
        points, edges = generate_morris_trajectories(DEFAULT_FACTORS, r=args.r, levels=args.levels, seed=args.seed)

    print(f"Running {args.mode} sensitivity ({len(points)} runs, dx={args.dx} mm, {args.seconds}s, fp16={args.fp16}) on {args.profile}", flush=True)
    outputs = []
    for idx, uv in enumerate(points):
        xp = {f["name"]: f["lo"] + float(uv[j]) * (f["hi"] - f["lo"]) for j, f in enumerate(DEFAULT_FACTORS)}
        pm, rov, wov = apply_factors(prof, xp)
        o, _ = pe.simulate(pm, dx=args.dx, seconds=args.seconds, tag="sens",
                           rpm_overrides=rov, watts_overrides=wov, fp16=args.fp16, trace=False)
        outputs.append(o)
        print(f"  [{idx+1:2d}/{len(points):2d}] Thx_gpu={o['Thx_gpu']:5.2f} Tin_gpu={o['Tin_gpu']:5.2f} "
              f"Thx_rad={o['Thx_rad']:5.2f} Tvrm={o['Tvrm']:5.2f} Tmem={o['Tmem']:5.2f}", flush=True)

    stats = compute_morris_stats(DEFAULT_FACTORS, edges, outputs)
    print("\nRanked Sensitivity (calculated |EE| over assumed range, [C]):")
    for ok in ("Thx_gpu", "Tin_gpu", "Thx_rad", "Tvrm", "Tmem", "Tcase_avg"):
        print(f"  {ok}:")
        for rk, row in enumerate(stats[ok], 1):
            print(f"    {rk}. {row['factor']:14s} [{row['range'][0]:+.2f}, {row['range'][1]:+.2f}] "
                  f"mu*={row['mu_star_C']:5.2f} C  mu={row['mu_C']:+5.2f} C  sigma={row['sigma_C']:4.2f} C")
    if args.json:
        Path(args.json).write_text(json.dumps({
            "profile": args.profile, "mode": args.mode, "dx": args.dx, "seconds": args.seconds,
            "fp16": bool(args.fp16), "n_runs": len(points), "assumed_factors": DEFAULT_FACTORS, "ranking": stats,
        }, indent=2) + "\n", encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
