"""Grid / time-step / averaging-time dependence of one profile, with Celik et al. (2008) GCI.

  python scripts/convergence.py --profile profiles/atx_mesh_aircooled.json
  python scripts/convergence.py --profile profiles/my_pc.json --dx 4,3,2.5 --us 0 --seconds 10
  python scripts/convergence.py --profile profiles/atx_mesh_aircooled.json --dx 4,3,2.5 --fp16 --json out.json

Prints every quantity on every grid, its difference from the finest run, and the
Grid Convergence Index (Celik et al., ASME J. Fluids Eng. 130(7):078001, 2008)
using the three finest grids (dx1 < dx2 < dx3) for GPU, coolant/CPU tower, VRM,
RAM, and case average air temperatures.
"""
from __future__ import annotations

import argparse
import itertools
import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "studio"))
from profile_engine import load_profile, simulate  # noqa: E402

KEYS = ("Tin_gpu", "Thx_gpu", "Tin_rad", "Thx_rad", "Tvrm", "Tmem", "Tpch", "Tcase_avg")
GCI_KEYS = ("Thx_gpu", "Tin_gpu", "Thx_rad", "Tin_rad", "Tvrm", "Tmem", "Tcase_avg")


def celik_gci(h1: float, h2: float, h3: float, phi1: float, phi2: float, phi3: float, fs: float = 1.25) -> dict:
    """Compute Celik et al. (2008) 3-grid Grid Convergence Index (h1 < h2 < h3).

    Returns apparent order p (raw and safeguarded p_used in [0.5, 2.5]),
    extrapolated value phi_ext, approximate difference |phi1-phi2|,
    absolute GCI_fine [C], relative GCI_fine [%], and convergence regime.
    """
    r21 = h2 / h1
    r32 = h3 / h2
    e32 = phi3 - phi2
    e21 = phi2 - phi1
    ea_abs = abs(e21)
    ea_pct = abs(e21 / phi1) * 100.0 if abs(phi1) > 1e-6 else 0.0

    if abs(e21) < 1e-6 and abs(e32) < 1e-6:
        return {
            "regime": "converged",
            "r21": round(r21, 4),
            "r32": round(r32, 4),
            "R": 0.0,
            "p_obs": None,
            "p_used": 2.0,
            "phi_ext": round(phi1, 3),
            "ea_C": 0.0,
            "ea_pct": 0.0,
            "gci_fine_C": 0.0,
            "gci_fine_pct": 0.0,
            "gci_med_C": 0.0,
        }

    if abs(e32) < 1e-9:
        regime = "monotone_uncertain"
        p_obs = None
        p_used = 1.0
    elif abs(e21) < 1e-9:
        regime = "converged"
        p_obs = None
        p_used = 2.0
    else:
        R = e21 / e32
        if 0.0 < R < 1.0:
            regime = "monotone_conv"
        elif -1.0 < R < 0.0:
            regime = "oscillatory_conv"
        elif R <= -1.0:
            regime = "oscillatory_div"
        else:
            regime = "monotone_div"

        s = 1.0 if (e32 / e21) >= 0.0 else -1.0
        ratio = abs(e32 / e21)
        p = max(0.2, min(8.0, abs(math.log(max(ratio, 1e-12))) / math.log(r21)))
        for _ in range(80):
            # Fixed-point iteration from Celik et al. (2008) Eq. (5)
            num = r21 ** p - s
            den = r32 ** p - s
            if num <= 1e-12 or den <= 1e-12:
                break
            q = math.log(num / den)
            p_new = abs(math.log(max(ratio, 1e-12)) + q) / math.log(r21)
            if not math.isfinite(p_new):
                break
            p_new = max(0.05, min(12.0, p_new))
            if abs(p_new - p) < 1e-6:
                p = p_new
                break
            p = 0.5 * p + 0.5 * p_new
        p_obs = p
        # Safeguard apparent order for small LES/turbulent grid ratios (avoid non-physical blowup)
        p_used = max(0.5, min(2.5, p_obs))

    denom21 = r21 ** p_used - 1.0
    denom32 = r32 ** p_used - 1.0
    phi_ext = (r21 ** p_used * phi1 - phi2) / denom21
    gci_fine_abs = fs * ea_abs / denom21
    gci_fine_pct = (gci_fine_abs / max(abs(phi1), 1e-6)) * 100.0 if abs(phi1) > 1e-6 else 0.0
    gci_med_abs = fs * abs(e32) / max(denom32, 1e-9)

    return {
        "regime": regime,
        "r21": round(r21, 4),
        "r32": round(r32, 4),
        "R": round(e21 / e32, 4) if abs(e32) >= 1e-9 else None,
        "p_obs": round(p_obs, 3) if p_obs is not None else None,
        "p_used": round(p_used, 3),
        "phi_ext": round(phi_ext, 3),
        "ea_C": round(ea_abs, 3),
        "ea_pct": round(ea_pct, 2),
        "gci_fine_C": round(gci_fine_abs, 3),
        "gci_fine_pct": round(gci_fine_pct, 2),
        "gci_med_C": round(gci_med_abs, 3),
    }


def _parse_mlups(stdout: str) -> float | None:
    toks = stdout.split()
    for w, u in zip(toks, toks[1:]):
        if u.startswith("MLUPS"):
            try:
                return float(w)
            except ValueError:
                return None
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--profile", required=True)
    ap.add_argument("--dx", default="4.5,3.2,2.2", help="grid sizes in mm, coarse to fine (recommended r>=1.3, e.g. 4.5,3.2,2.2 or 4,3,2)")
    ap.add_argument("--us", default="0", help="lattice speeds in m/s, time step = dx / us (0 = automatic)")
    ap.add_argument("--seconds", default="10", help="simulated time")
    ap.add_argument("--fp16", action="store_true", help="use Shifted-FP16 mode")
    ap.add_argument("--fs", type=float, default=1.25, help="GCI safety factor (Celik 2008: 1.25 for 3 grids)")
    ap.add_argument("--json", default="", help="also write results + GCI table to this JSON file")
    a = ap.parse_args()

    prof = load_profile(a.profile)
    nums = lambda s: [float(v) for v in s.split(",")]
    dxs = nums(a.dx)
    uss = nums(a.us)
    secs = nums(a.seconds)

    rows = []
    print("  dx    us  sec " + "".join(f"{k:>10s}" for k in KEYS) + "   heat%  vol%  IQm  MLUPS", flush=True)
    for dx, us, sec in itertools.product(dxs, uss, secs):
        o, x = simulate(prof, dx=dx, seconds=sec, tag="conv", us=us, fp16=a.fp16, trace=True)
        mlups = _parse_mlups(x["stdout"])
        mlups_s = f"{mlups:.1f}" if mlups is not None else "?"
        stats_ci = o.get("stats_ci", {})
        ci_map = {k: stats_ci[k] for k in KEYS if k in stats_ci}
        les_iq = o.get("les_iq")
        iq_s = f"{les_iq['iq_mean']:.2f}" if les_iq else "  - "
        rows.append(dict(
            dx=dx,
            us=round(x["c"].us, 1),
            seconds=sec,
            fp16=bool(a.fp16),
            cells=int(x["c"].fl.size),
            mlups=mlups,
            **{k: round(o[k], 3) for k in KEYS},
            ci95={k: v.get("ci95") for k, v in ci_map.items()},
            n_eff={k: v.get("n_eff") for k, v in ci_map.items()},
            stationary={k: v.get("stationary") for k, v in ci_map.items()},
            les_iq=les_iq,
            flows={k[2:]: round(v, 2) for k, v in o.items() if k.startswith("Q_")},
            heat_err=round(o["heat_err"], 4),
            mass_err=round(o["mass_err"] or 0.0, 4),
        ))
        print(
            f"{dx:4.1f} {x['c'].us:5.0f} {sec:4.0f} "
            + "".join(f"{o[k]:10.2f}" for k in KEYS)
            + f"  {100*o['heat_err']:5.1f} {100*(o['mass_err'] or 0):5.1f} {iq_s}  {mlups_s}",
            flush=True,
        )

    print("difference from the last run [C]")
    for r in rows[:-1]:
        print(
            f"{r['dx']:4.1f} {r['us']:5.0f} {r['seconds']:4.0f} "
            + "".join(f"{r[k] - rows[-1][k]:+10.2f}" for k in KEYS)
        )

    gci_table = {}
    celik_ratio_ok = None
    if len(uss) == 1 and len(secs) == 1 and len(rows) >= 3:
        # Sort by dx ascending -> fine (h1), medium (h2), coarse (h3)
        by_dx = sorted(rows, key=lambda r: r["dx"])
        r1, r2, r3 = by_dx[0], by_dx[1], by_dx[2]
        if r1["dx"] < r2["dx"] < r3["dx"]:
            r21, r32 = r2["dx"] / r1["dx"], r3["dx"] / r2["dx"]
            celik_ratio_ok = (r21 >= 1.3 and r32 >= 1.3)
            ratio_note = "OK (r>=1.3)" if celik_ratio_ok else "WARN: r<1.3 (Celik 2008 recommends r>=1.3)"
            print(f"\nCelik et al. (2008) GCI on dx = {r3['dx']:g}, {r2['dx']:g}, {r1['dx']:g} mm (Fs={a.fs:.2f}, r21={r21:.2f}, r32={r32:.2f} -> {ratio_note}):")
            if r1.get("les_iq"):
                iq = r1["les_iq"]
                print(f"  Finest-grid LES-IQ (Celik 2005): iq_mean={iq['iq_mean']:.3f}, iq_p10={iq['iq_p10']:.3f}, nu_t/nu_mean={iq['nu_t_ratio_mean']:.2f}, p90={iq['nu_t_ratio_p90']:.2f}")
            print(f"  {'metric':10s} {'phi1':>7s} {'phi_ext':>8s} {'p_obs':>6s} {'p_used':>6s} {'GCI_C':>7s} {'CI95_C':>7s} {'N_eff':>6s}  {'dominant':10s} regime")
            for k in GCI_KEYS:
                g = celik_gci(r1["dx"], r2["dx"], r3["dx"], r1[k], r2[k], r3[k], fs=a.fs)
                ci_fine = (r1.get("ci95") or {}).get(k)
                neff_fine = (r1.get("n_eff") or {}).get(k)
                stat_fine = (r1.get("stationary") or {}).get(k)
                if ci_fine is not None:
                    if g["gci_fine_C"] > 1.5 * ci_fine:
                        dom = "grid"
                    elif ci_fine > 1.5 * g["gci_fine_C"]:
                        dom = "sampling"
                    else:
                        dom = "comparable"
                else:
                    dom = "n/a"
                g["ci95_fine_C"] = ci_fine
                g["n_eff_fine"] = neff_fine
                g["stationary_fine"] = stat_fine
                g["dominant_unc"] = dom
                gci_table[k] = g
                p_obs_s = f"{g['p_obs']:6.2f}" if g["p_obs"] is not None else "   n/a"
                ci_s = f"{ci_fine:7.2f}" if ci_fine is not None else "    n/a"
                ne_s = f"{neff_fine:6.1f}" if neff_fine is not None else "   n/a"
                print(
                    f"  {k:10s} {r1[k]:7.2f} {g['phi_ext']:8.2f} {p_obs_s} {g['p_used']:6.2f}"
                    f" {g['gci_fine_C']:7.2f} {ci_s} {ne_s}  {dom:10s} {g['regime']}"
                )

    if a.json:
        payload = {"profile": str(a.profile), "fp16": bool(a.fp16), "celik_r_ge_1_3": celik_ratio_ok, "rows": rows}
        if gci_table:
            payload["gci_2008"] = gci_table
        Path(a.json).write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
