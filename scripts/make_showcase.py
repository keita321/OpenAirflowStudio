"""Recompute the bundled FRAME 4500X comparison (results/showcase) with the current solver.

  python scripts/make_showcase.py                  2.5 mm, writes the .air files and landmarks_meta.json
  python scripts/make_showcase.py --dx 4 --check   print only, write nothing

Every number quoted in README.md comes from the summary this script writes.
"""
import argparse, json, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "studio"))
from profile_engine import export_air_profile, load_profile, simulate

OUT = ROOT / "results" / "showcase"
BAF = ["glass_skirt", "mb_lip", "rear_duct"]
QUIET = dict(top=1150, side_hi=1200, side_lo=1100, rear=1450, cover_f=0, cover_r=0, gpu=1500)
COOL = dict(top=1400, side_hi=1400, side_lo=1300, rear=1750, cover_f=0, cover_r=0, gpu=1689)
CASES = [  # key, title, .air file (None: numbers only), rpm, rear direction, baffles
    ("base",          "現状（背面吸気）",             "20261224_100001.air", {},    -1, []),
    ("rear_exhaust",  "背面を排気に反転",             "20261224_100002.air", {},     1, []),
    ("quiet_baffles", "静音回転数＋整流板",           "20261224_100003.air", QUIET,  1, BAF),
    ("cool_baffles",  "冷却優先回転数＋整流板",       "20261224_100004.air", COOL,   1, BAF),
    ("quiet_only",    "静音回転数のみ（整流板なし）", None,                  QUIET,  1, []),
]
KEYS = ("Tin_gpu", "Thx_gpu", "Tin_rad", "Thx_rad", "Tvrm", "Tmem", "Tpch", "Tcase_avg", "noise_db", "sum_rpm", "wall_loss", "heat_err", "mass_err")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dx", type=float, default=2.5)
    ap.add_argument("--seconds", type=float, default=12.0)
    ap.add_argument("--only", default="", help="comma-separated case keys")
    ap.add_argument("--check", action="store_true", help="do not write any file")
    a = ap.parse_args()
    prof = load_profile(ROOT / "profiles" / "frame4500x_rtx5090_aio360.json")
    only = [k for k in a.only.split(",") if k]
    rows = []
    for key, title, air, rpm, rear, mods in CASES:
        if only and key not in only: continue
        prims = [p for m in mods for p in prof["baffle_modules"][m]["primitives"]]
        o, x = simulate(prof, dx=a.dx, seconds=a.seconds, tag="showcase", rpm_overrides=rpm,
                        dir_overrides={"rear": rear}, baffles=prims or None)
        flows = {f: round(o["Q_" + f], 1) for f in x["F"]}
        rows.append(dict(key=key, name=title, air_file=air, rpm=x["rpm"], rear_dir=rear, baffles=mods,
                         metrics={k: round(o[k], 3) for k in KEYS}, fan_flows=flows))
        print(f"{key:14s} " + " ".join(f"{k}={o[k]:.2f}" for k in KEYS), flush=True)
        print("               ", flows, x["stdout"], flush=True)
        if air and not a.check:
            meta = {"category": f"計算例 {a.dx:g}mm (FRAME 4500X)", "profile_id": prof["id"],
                    **{k: round(o[k], 2) for k in ("Thx_gpu", "Tvrm", "Tmem", "Tpch", "Tcase_avg")},
                    "noise_db": o["noise_db"], "sum_rpm": o["sum_rpm"], "fan_flows": flows, "c1_modules": mods, "custom_plates": []}
            export_air_profile(OUT / air, title, prof, x["r"], x["c"], x["X"], x["Y"], x["Z"], o, x["rpm"], x["dirs"],
                               {k: v["watts"] for k, v in x["hx_meta"].items()}, studio_meta=meta)
    if not a.check and not only:
        (OUT / "landmarks_meta.json").write_text(json.dumps(
            {"note": "Calculated values, C above room air. Not measurements.", "dx_mm": a.dx, "seconds": a.seconds, "cases": rows},
            ensure_ascii=False, indent=1) + "\n", encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
