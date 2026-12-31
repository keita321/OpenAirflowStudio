#!/usr/bin/env python3
"""Automated Airflow & Noise Pareto Optimizer for OpenAirflow Studio.

Stage 1: Fast GPU sweep (Shifted-FP16 by default, ~2x faster) across:
  - Baseline
  - Single-group and combined reversible fan flips
  - Case-fan RPM scaling levels (e.g. 100%, 85%, 70%, 55%) on the best direction layout
  - Optional baffle module combinations (--include-baffles)

Stage 2: Extracts the non-dominated Pareto frontier (noise_db vs thermal_score) and optionally
re-verifies the top Pareto candidates in exact FP32 (--verify-fp32) while exporting .air files.

Usage:
    python scripts/auto_optimize.py --profile profiles/atx_mesh_aircooled.json --dx 4.0 --seconds 6
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "studio"))
from profile_engine import load_profile, simulate, export_air_profile, GPU_EXE  # noqa: E402


def thermal_score(o: dict) -> float:
    """Primary thermal objective [degC above room]: max of GPU/CPU HX plus mild intake & VRM weighting."""
    core = max(float(o.get("Thx_gpu", 0.0)), float(o.get("Thx_rad", 0.0)))
    intake = 0.25 * float(o.get("Tin_gpu", 0.0)) + 0.15 * float(o.get("Tvrm", 0.0))
    return round(core + intake, 3)


def pareto_frontier(rows: list[dict]) -> list[dict]:
    """Return non-dominated rows minimizing (noise_db, thermal_score)."""
    front = []
    for i, a in enumerate(rows):
        dominated = False
        for j, b in enumerate(rows):
            if i == j:
                continue
            if (b["noise_db"] <= a["noise_db"] + 0.05 and b["score"] <= a["score"] + 0.05
                    and (b["noise_db"] < a["noise_db"] - 0.05 or b["score"] < a["score"] - 0.05)):
                dominated = True
                break
        if not dominated:
            front.append(a)
    front.sort(key=lambda r: (r["noise_db"], r["score"]))
    return front


def main():
    ap = argparse.ArgumentParser(description="Automated fan-flip & RPM Pareto frontier optimizer.")
    ap.add_argument("--profile", required=True, help="Path to profile JSON")
    ap.add_argument("--dx", type=float, default=4.0, help="Screening grid pitch in mm (default: 4.0)")
    ap.add_argument("--seconds", type=float, default=6.0, help="Screening simulation seconds (default: 6.0)")
    ap.add_argument("--rpm-scales", default="1.0,0.85,0.70,0.55", help="Comma-separated case-fan RPM scale factors")
    ap.add_argument("--include-baffles", action="store_true", help="Also evaluate profile baffle_modules on best direction")
    ap.add_argument("--fp32-screen", action="store_true", help="Use FP32 even during Stage 1 screening (slower)")
    ap.add_argument("--verify-fp32", type=int, default=2, help="Re-verify top N Pareto configs in exact FP32 (0=skip)")
    ap.add_argument("--verify-seconds", type=float, default=10.0, help="Simulation seconds for Stage 2 FP32 verification")
    ap.add_argument("--export-air", action="store_true", help="Export .air files for verified Pareto winners into results/")
    ap.add_argument("--include-gpu-noise", action="store_true", help="optimize against system noise including GPU fans")
    ap.add_argument("--proximity-noise", action="store_true", help="include literature-based fan proximity acoustic penalty")
    ap.add_argument("--json", default="", help="Optional output JSON report path")
    args = ap.parse_args()

    if not GPU_EXE.exists():
        sys.exit(f"GPU solver binary not found at {GPU_EXE}. Run `python solver/build.py` first.")

    prof = load_profile(args.profile)
    scales = [float(s) for s in args.rpm_scales.split(",") if s.strip()]
    rev_groups = []
    seen = set()
    for f in prof["fans"]:
        if f.get("reversible") and f["group"] not in seen:
            rev_groups.append(f["group"])
            seen.add(f["group"])

    def build_dir_ov(flip_groups):
        ov = {}
        for f in prof["fans"]:
            if f["group"] in flip_groups:
                ov[f["id"]] = -int(f["dir"])
        return ov

    def build_rpm_ov(scale):
        if abs(scale - 1.0) < 1e-4:
            return {}
        ov = {}
        for f in prof["fans"]:
            if not f.get("exclude_from_case_noise"):
                ov[f["id"]] = round(float(f["rpm"]) * scale, 1)
        return ov

    def run_candidate(label, flip_groups, rpm_scale, mod_keys, fp16, sec):
        baffles = []
        for k in mod_keys:
            if k in prof.get("baffle_modules", {}):
                baffles.extend(prof["baffle_modules"][k]["primitives"])
        t0 = time.time()
        o, ctx = simulate(
            prof, dx=args.dx, seconds=sec, tag=f"opt_{label}",
            rpm_overrides=build_rpm_ov(rpm_scale),
            dir_overrides=build_dir_ov(flip_groups),
            baffles=baffles or None,
            fp16=fp16,
        )
        noise_key = "noise_db"
        if args.include_gpu_noise and args.proximity_noise:
            noise_key = "system_noise_prox_db"
        elif args.include_gpu_noise:
            noise_key = "system_noise_db"
        row = {
            "label": label,
            "flips": list(flip_groups),
            "rpm_scale": rpm_scale,
            "baffles": list(mod_keys),
            "fp16": fp16,
            "wall_s": round(time.time() - t0, 1),
            "noise_db": round(float(o.get(noise_key, o["noise_db"])), 2),
            "case_noise_db": round(float(o["noise_db"]), 2),
            "system_noise_db": round(float(o.get("system_noise_db", o["noise_db"])), 2),
            "sum_rpm": int(o["sum_rpm"]),
            "Thx_gpu": round(float(o["Thx_gpu"]), 2),
            "Thx_rad": round(float(o["Thx_rad"]), 2),
            "Tin_gpu": round(float(o["Tin_gpu"]), 2),
            "Tvrm": round(float(o["Tvrm"]), 2),
            "Tmem": round(float(o["Tmem"]), 2),
            "score": thermal_score(o),
        }
        print(
            f"  [{label:22s}] {'FP16' if fp16 else 'FP32'} {row['wall_s']:4.1f}s | "
            f"noise={row['noise_db']:4.1f}dB | GPU={row['Thx_gpu']:+5.1f}C Rad={row['Thx_rad']:+5.1f}C "
            f"GPUin={row['Tin_gpu']:+5.1f}C VRM={row['Tvrm']:+5.1f}C | score={row['score']:.2f}",
            flush=True,
        )
        return row, o, ctx

    use_fp16 = not args.fp32_screen
    print(f"=== Stage 1: Screening [{prof['name']}] dx={args.dx}mm {args.seconds:g}s ({'FP16' if use_fp16 else 'FP32'}) ===", flush=True)
    rows = []

    # 1A. Baseline + single reversible group flips
    base_row, _, _ = run_candidate("baseline", [], 1.0, [], use_fp16, args.seconds)
    rows.append(base_row)
    best_flips = []
    best_dir_score = base_row["score"]
    for grp in rev_groups:
        r, _, _ = run_candidate(f"flip_{grp}", [grp], 1.0, [], use_fp16, args.seconds)
        rows.append(r)
        if r["score"] < best_dir_score - 0.5:
            best_dir_score = r["score"]
            best_flips = [grp]

    # 1B. RPM Pareto sweep on best direction
    for sc in scales:
        if abs(sc - 1.0) < 1e-4:
            continue
        tag_s = f"{'flip_' + '_'.join(best_flips) if best_flips else 'base'}_rpm{int(round(sc * 100))}"
        r, _, _ = run_candidate(tag_s, best_flips, sc, [], use_fp16, args.seconds)
        rows.append(r)

    # 1C. Optional baffle modules on best direction
    all_mods = list(prof.get("baffle_modules", {}).keys())
    if args.include_baffles and all_mods:
        r_all, _, _ = run_candidate("best_all_baffles", best_flips, 1.0, all_mods, use_fp16, args.seconds)
        rows.append(r_all)
        if 0.70 in scales or any(abs(s - 0.7) < 0.08 for s in scales):
            r_q, _, _ = run_candidate("quiet_all_baffles", best_flips, 0.70, all_mods, use_fp16, args.seconds)
            rows.append(r_q)

    front = pareto_frontier(rows)
    print("\n=== Pareto Frontier (Stage 1 Screening) ===", flush=True)
    for r in front:
        print(f"  * {r['label']:22s} | {r['noise_db']:4.1f}dB | GPU={r['Thx_gpu']:+5.1f}C Rad={r['Thx_rad']:+5.1f}C GPUin={r['Tin_gpu']:+5.1f}C | score={r['score']:.2f}")

    verified = []
    if args.verify_fp32 > 0:
        # Pick up to N representative Pareto winners (lowest thermal score + quietest + knee)
        picks = []
        if front:
            picks.append(min(front, key=lambda r: r["score"]))
            q_best = min(front, key=lambda r: r["noise_db"])
            if q_best["label"] != picks[0]["label"]:
                picks.append(q_best)
            for cand in front:
                if len(picks) >= args.verify_fp32:
                    break
                if cand["label"] not in {p["label"] for p in picks}:
                    picks.append(cand)
            picks = picks[:args.verify_fp32]

        print(f"\n=== Stage 2: Exact FP32 Verification (top {len(picks)}, {args.verify_seconds:g}s) ===", flush=True)
        res_dir = ROOT / "results"
        res_dir.mkdir(parents=True, exist_ok=True)
        for p in picks:
            vr, o, ctx = run_candidate(p["label"] + "_fp32", p["flips"], p["rpm_scale"], p["baffles"], False, args.verify_seconds)
            verified.append(vr)
            if args.export_air:
                air_fn = res_dir / f"opt_{p['label']}_{time.strftime('%Y%m%d_%H%M%S')}.air"
                watts_map = {k: v["watts"] for k, v in ctx["hx_meta"].items()}
                meta = {
                    "category": f"自動最適化: {prof['id']}", "profile_id": prof["id"],
                    "Thx_gpu": round(o["Thx_gpu"], 2), "Tvrm": round(o["Tvrm"], 2),
                    "Tmem": round(o["Tmem"], 2), "Tpch": round(o["Tpch"], 2),
                    "Tcase_avg": round(o["Tcase_avg"], 2), "noise_db": o["noise_db"], "sum_rpm": o["sum_rpm"],
                    "fan_flows": {f: round(o["Q_" + f], 1) for f in ctx["F"]},
                    "c1_modules": p["baffles"], "custom_plates": [], "fp16": False,
                }
                export_air_profile(air_fn, f"{prof['name']} ({p['label']})", prof, ctx["r"], ctx["c"], ctx["X"], ctx["Y"], ctx["Z"],
                                   o, ctx["rpm"], ctx["dirs"], watts_map, studio_meta=meta)
                print(f"    -> Exported {air_fn}", flush=True)

    report = {"profile": prof["id"], "dx_mm": args.dx, "screened": rows, "pareto": front, "verified_fp32": verified}
    if args.json:
        Path(args.json).write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        print(f"Saved optimization report -> {args.json}")


if __name__ == "__main__":
    main()
