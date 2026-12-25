"""Validate a PC profile JSON and optionally auto-calibrate heat-exchanger `u_ref` in one command.

  python scripts/validate_profile.py --profile profiles/my_custom_pc.json
  python scripts/validate_profile.py --profile profiles/my_custom_pc.json --calibrate-uref --write
"""
import argparse, json, sys, tempfile
from pathlib import Path
import numpy as np
from scipy.ndimage import label

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "studio"))
import profile_engine as pe
import stl_builder as sb


def validate_static(prof_path, dxs=(5.0, 4.0, 3.0)):
    prof = pe.load_profile(prof_path)
    issues = []

    for req_k in ("id", "name", "interior", "openings", "fans", "porous_zones"):
        if req_k not in prof:
            issues.append(f"missing top-level key '{req_k}'")
    if issues:
        return prof, issues

    for dx in dxs:
        c, X, Y, Z, I, F, hx, W, *_ = pe.build_from_profile(prof, dx=dx)
        for w in I["warnings"]:
            issues.append(f"dx={dx}mm: {w}")
        # Verify case sealing when openings are closed (both non-opening shell integrity & 6-connected leak)
        op_union = np.zeros(c.sh, bool)
        for _, _, _, m in I["openings"]:
            op_union |= m
        fl = c.fl.copy()
        fl[op_union] = 1
        shell_holes = int((c.shell & ~op_union & (fl == 0)).sum())
        if shell_holes > 0:
            issues.append(f"dx={dx}mm: {shell_holes} non-opening case shell cells are air")
        lab, _ = label(fl == 0)
        b = prof["interior"]
        k = [int(np.argmin(np.abs(A - v))) for A, v in ((Z, b["z"][1] - 20), (Y, 0.5 * (b["y"][0] + b["y"][1])), (X, b["x"][0] + 25))]
        if lab[k[0], k[1], k[2]] == lab[-1, 2, 2] and lab[k[0], k[1], k[2]] != 0:
            issues.append(f"dx={dx}mm: case outer shell leaks around openings")
        # Verify all declared probes hit at least one fluid cell (with 0.5*dx fallback)
        xg, yg, zg = np.meshgrid(Z, Y, X, indexing="ij")[::-1]
        h_p = 0.5 * dx + 1e-6
        for pname, pb in prof.get("probes", {}).items():
            pm = ((xg >= pb[0] - h_p) & (xg <= pb[1] + h_p) &
                  (yg >= pb[2] - h_p) & (yg <= pb[3] + h_p) &
                  (zg >= pb[4] - h_p) & (zg <= pb[5] + h_p) & (c.fl == 0))
            if not pm.any():
                issues.append(f"dx={dx}mm: probe '{pname}' hits zero fluid cells")

    # Verify all baffle modules produce 100% 2-manifold print-ready STLs
    bm = prof.get("baffle_modules", {})
    if bm:
        with tempfile.TemporaryDirectory() as td:
            res = sb.export_printable_stl_kit(td, prof, mod_ids=list(bm.keys()))
            for part in res["parts"]:
                if part["non_manifold"] != 0 or part["bad_winding"] != 0 or part["volume_cm3"] <= 0:
                    issues.append(f"STL '{part['file']}' is non-manifold: {part}")
                if part["span_mm"][0] > 210.5 or part["span_mm"][1] > 210.5:
                    issues.append(f"STL '{part['file']}' exceeds 210x210mm print bed: {part['span_mm']}")

    return prof, issues


def calibrate_uref(prof_path, dx=4.0, seconds=8.0, write=False):
    prof = pe.load_profile(prof_path)
    if not pe.GPU_EXE.exists():
        sys.exit(f"GPU solver not built ({pe.GPU_EXE}). Run `python solver/build.py` first.")

    # Seed any missing/zero u_ref with 1.0 m/s so effective UA ratio determines the exact reference speed
    seeded = json.loads(json.dumps(prof))
    for pz in seeded.get("porous_zones", []):
        if "hx" in pz and float(pz["hx"].get("u_ref", 0.0)) <= 0.0:
            pz["hx"]["u_ref"] = 1.0

    o, _ = pe.simulate(seeded, dx=dx, seconds=seconds, tag="cal_uref")
    updates = {}
    for orig_pz, seed_pz in zip(prof.get("porous_zones", []), seeded.get("porous_zones", [])):
        if "hx" not in orig_pz:
            continue
        hid = orig_pz["hx"]["id"]
        ua_target = float(orig_pz["hx"]["ua"])
        ua_rep = float(o.get("UA_" + hid, ua_target))
        m_exp = float(orig_pz["hx"].get("m", pe.HX_EXP))
        u_seed = float(seed_pz["hx"]["u_ref"])
        u_new = round(u_seed * ((ua_rep / max(ua_target, 1e-6)) ** (1.0 / max(m_exp, 0.1))), 3)
        updates[hid] = (float(orig_pz["hx"].get("u_ref", 0.0)), u_new, ua_rep, ua_target)
        orig_pz["hx"]["u_ref"] = u_new

    for hid, (u_old, u_new, ua_rep, ua_tgt) in updates.items():
        print(f"  hx '{hid}': reported UA={ua_rep:.1f} vs target {ua_tgt:.1f} W/K -> u_ref {u_old:.3f} -> {u_new:.3f} m/s")
    print(f"  baseline balance: heat_err={100*o['heat_err']:.2f}% | mass_err={100*(o['mass_err'] or 0):.2f}%")

    if write:
        Path(prof_path).write_text(json.dumps(prof, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")
        print(f"Updated u_ref in {prof_path}")
    return updates


def main():
    ap = argparse.ArgumentParser(description="Validate OpenAirflow Studio PC profile JSON & auto-calibrate hx.u_ref.")
    ap.add_argument("--profile", required=True, help="Path to profile JSON")
    ap.add_argument("--calibrate-uref", action="store_true", help="Run 4mm GPU baseline to compute exact hx.u_ref")
    ap.add_argument("--write", action="store_true", help="Write calibrated hx.u_ref back into the profile JSON")
    ap.add_argument("--dx", type=float, default=4.0)
    ap.add_argument("--seconds", type=float, default=8.0)
    args = ap.parse_args()

    print(f"Validating {args.profile} ...", flush=True)
    _, issues = validate_static(args.profile)
    if issues:
        for msg in issues:
            print(f"  [FAIL] {msg}")
        sys.exit(1)
    print("  [OK] Static geometry, shell sealing, opening connectivity, and 2-manifold STLs verified.")

    if args.calibrate_uref:
        print(f"Calibrating hx.u_ref on GPU (dx={args.dx}mm, {args.seconds}s) ...", flush=True)
        calibrate_uref(args.profile, dx=args.dx, seconds=args.seconds, write=args.write)
    return 0


if __name__ == "__main__":
    sys.exit(main())
