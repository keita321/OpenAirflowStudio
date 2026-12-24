"""
Headless CLI runner for OpenAirflow Studio.
Run any JSON PC profile on GPU, print all-component thermal/flow diagnostics,
and export a 3D viewer-ready .air file into results/.
"""
import argparse, json, subprocess, sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "studio"))
from profile_engine import (
    load_profile, build_from_profile, read_out, analyze_profile,
    export_air_profile, GPU_EXE
)


def parse_kv(s):
    out = {}
    if not s:
        return out
    for part in s.split(","):
        if "=" in part:
            k, v = part.split("=", 1)
            out[k.strip()] = float(v.strip())
    return out


def main():
    ap = argparse.ArgumentParser(description="Run OpenAirflow GPU Thermal-Fluid simulation for any PC profile.")
    ap.add_argument("--profile", required=True, help="Path to profile JSON (e.g. profiles/atx_mesh_aircooled.json)")
    ap.add_argument("--dx", type=float, default=5.0, help="Grid resolution in mm (5.0=fast, 4.0=fine, 2.5=ultra)")
    ap.add_argument("--seconds", type=float, default=9.0, help="Physical simulation time in seconds")
    ap.add_argument("--tag", default="run", help="Output tag name")
    ap.add_argument("--name", default="", help="Human-readable title in .air metadata")
    ap.add_argument("--rpm", default="", help="Override RPMs: e.g. top=1150,rear=1450,cover_f=0,cover_r=0")
    ap.add_argument("--flip", default="", help="Comma-separated fan groups/ids to flip direction: e.g. rear")
    ap.add_argument("--baffles", default="", help="Comma-separated baffle_module keys from profile JSON")
    ap.add_argument("--watts", default="", help="Override heat loads: e.g. gpu=400,cpu=150")
    args = ap.parse_args()

    if not GPU_EXE.exists():
        sys.exit(f"GPU solver binary not found at {GPU_EXE}. Run `python solver/build.py` first.")

    prof = load_profile(args.profile)
    rpm_ov = parse_kv(args.rpm)
    w_ov = parse_kv(args.watts)
    dir_ov = {}
    flips = [x.strip() for x in args.flip.split(",") if x.strip()]
    for f in prof["fans"]:
        if f["group"] in flips or f["id"] in flips:
            dir_ov[f["id"]] = -int(f["dir"])

    baffle_keys = [x.strip() for x in args.baffles.split(",") if x.strip()]
    baffles = []
    for k in baffle_keys:
        if k in prof.get("baffle_modules", {}):
            baffles.extend(prof["baffle_modules"][k]["primitives"])

    wd = ROOT / "runs"
    wd.mkdir(parents=True, exist_ok=True)
    c, X, Y, Z, I, F, hx_meta, total_W, used_rpm, used_dir = build_from_profile(
        prof, dx=args.dx, rpm_overrides=rpm_ov, dir_overrides=dir_ov, watts_overrides=w_ov, baffles=baffles or None
    )
    bin_fn = wd / f"{args.tag}.bin"
    out_fn = wd / f"{args.tag}.out"
    c.write(bin_fn)

    steps = int(round(args.seconds / (c.dx / c.us)))
    avg_start = int(round(steps * 0.65))
    print(f"Running [{prof['name']}] dx={args.dx}mm ({c.sh[2]}x{c.sh[1]}x{c.sh[0]} = {c.fl.size/1e6:.2f}M cells, {steps:,} steps)...", flush=True)
    t0 = time.time()
    pr = subprocess.run([str(GPU_EXE), str(bin_fn), str(out_fn), str(steps), str(avg_start), "-"], capture_output=True, text=True)
    if pr.returncode != 0:
        sys.exit(f"GPU solver failed:\n{pr.stdout}\n{pr.stderr}")
    print(pr.stdout.strip())
    r = read_out(out_fn, rho=float(prof.get("rho", 1.19)))
    o = analyze_profile(prof, r, c, X, Y, Z, I, F, hx_meta, total_W, used_rpm, used_dir)
    print(f"Done in {time.time() - t0:.1f}s | heat_err={o['heat_err']*100:.1f}% | noise={o['noise_db']:.1f}dB ({o['sum_rpm']} rpm)")
    print(f"  CPU/Rad HX: +{o['Thx_rad']:.2f}C (inlet +{o['Tin_rad']:.2f}C) | GPU HX: +{o['Thx_gpu']:.2f}C (inlet +{o['Tin_gpu']:.2f}C)")
    print(f"  VRM: +{o['Tvrm']:.1f}C | RAM: +{o['Tmem']:.1f}C | PCH: +{o['Tpch']:.1f}C | CaseAvg: +{o['Tcase_avg']:.1f}C")

    res_dir = ROOT / "results"
    res_dir.mkdir(parents=True, exist_ok=True)
    air_fn = res_dir / f"{args.tag}_{time.strftime('%Y%m%d_%H%M%S')}.air"
    title = args.name or f"{prof['name']} ({args.tag})"
    watts_map = {k: v["watts"] for k, v in hx_meta.items()}
    studio_meta = {
        "category": f"プロファイル: {prof['id']}",
        "profile_id": prof["id"],
        "Thx_gpu": round(o["Thx_gpu"], 2), "Tvrm": round(o["Tvrm"], 2),
        "Tmem": round(o["Tmem"], 2), "Tpch": round(o["Tpch"], 2),
        "Tcase_avg": round(o["Tcase_avg"], 2),
        "noise_db": o["noise_db"], "sum_rpm": o["sum_rpm"],
        "fan_flows": {f: round(o["Q_" + f], 1) for f in F},
        "c1_modules": baffle_keys, "custom_plates": [],
    }
    export_air_profile(air_fn, title, prof, r, c, X, Y, Z, o, used_rpm, used_dir, watts_map, studio_meta=studio_meta)
    print(f"Exported 3D viewer file -> {air_fn}")


if __name__ == "__main__":
    main()
