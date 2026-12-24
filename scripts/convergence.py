"""Grid / time-step / averaging-time dependence of one profile.

  python scripts/convergence.py --profile profiles/atx_mesh_aircooled.json
  python scripts/convergence.py --profile profiles/my_pc.json --dx 5,4,3,2.5 --us 40 --seconds 10

Prints every quantity on every grid and its difference from the last (finest) run,
so the uncertainty of a result can be quoted instead of guessed.
"""
import argparse, itertools, json, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "studio"))
from profile_engine import load_profile, simulate

KEYS = ("Tin_gpu", "Thx_gpu", "Tin_rad", "Thx_rad", "Tvrm", "Tmem", "Tpch", "Tcase_avg")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--profile", required=True)
    ap.add_argument("--dx", default="5,4,3,2.5", help="grid sizes in mm, coarse to fine")
    ap.add_argument("--us", default="0", help="lattice speeds in m/s, time step = dx / us (0 = automatic)")
    ap.add_argument("--seconds", default="10", help="simulated time")
    ap.add_argument("--json", default="", help="also write the table to this file")
    a = ap.parse_args()
    prof = load_profile(a.profile)
    nums = lambda s: [float(v) for v in s.split(",")]
    rows = []
    print("  dx    us  sec " + "".join(f"{k:>10s}" for k in KEYS) + "   heat%  vol%  MLUPS", flush=True)
    for dx, us, sec in itertools.product(nums(a.dx), nums(a.us), nums(a.seconds)):
        o, x = simulate(prof, dx=dx, seconds=sec, tag="conv", us=us)
        mlups = next((w for w, u in zip(x["stdout"].split(), x["stdout"].split()[1:]) if u.startswith("MLUPS")), "?")
        rows.append(dict(dx=dx, us=round(x["c"].us, 1), seconds=sec, **{k: round(o[k], 3) for k in KEYS},
                         flows={k[2:]: round(v, 2) for k, v in o.items() if k.startswith("Q_")},
                         heat_err=round(o["heat_err"], 4), mass_err=round(o["mass_err"] or 0, 4)))
        print(f"{dx:4.1f} {x['c'].us:5.0f} {sec:4.0f} " + "".join(f"{o[k]:10.2f}" for k in KEYS)
              + f"  {100*o['heat_err']:5.1f} {100*(o['mass_err'] or 0):5.1f}  {mlups}", flush=True)
    print("difference from the last run [C]")
    for r in rows[:-1]:
        print(f"{r['dx']:4.1f} {r['us']:5.0f} {r['seconds']:4.0f} " + "".join(f"{r[k] - rows[-1][k]:+10.2f}" for k in KEYS))
    if a.json:
        Path(a.json).write_text(json.dumps(rows, indent=1) + "\n", encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
