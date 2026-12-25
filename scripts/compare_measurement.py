"""Compare the simulation with temperatures measured on the real PC.

  python scripts/compare_measurement.py --profile profiles/my_pc.json --measured my_measurement.json

my_measurement.json (absolute temperatures in C; keep each load running 15-20 min before reading them):
{
  "fit_on": "full load",
  "points": [
    {"name": "full load", "room": 22.0, "minutes": 20, "drift_c_per_min": 0.1,
     "watts": {"gpu": 450, "cpu": 130}, "rpm": {"top": 1500, "rear": 1200}, "flip": [],
     "measured": {"gpu": 71.0, "cpu": 76.0}},
    {"name": "rear fan reversed", ...}
  ]
}
"gpu" / "cpu" are chip temperatures. The chip-to-cooler resistance is unknown, so it is taken from the
one point named in fit_on; that point therefore proves nothing. Only the OTHER points test the model.
VRM, memory and chipset sensors cannot be compared: the model gives the air around those parts, not the parts.
"""
import argparse, json, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "studio"))
from profile_engine import load_profile, simulate


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--profile", required=True)
    ap.add_argument("--measured", required=True)
    ap.add_argument("--dx", type=float, default=4.0)
    ap.add_argument("--seconds", type=float, default=12.0)
    ap.add_argument("--fit-ua", action="store_true", help="estimate recommended cooler ua when 2+ steady points differ in fan speed")
    a = ap.parse_args()
    prof = load_profile(a.profile)
    m = json.loads(Path(a.measured).read_text(encoding="utf-8"))
    pts = sorted(m["points"], key=lambda p: p["name"] != m["fit_on"])
    if pts[0]["name"] != m["fit_on"]:
        sys.exit(f"fit_on '{m['fit_on']}' is not one of the points")
    r_j, errs = {}, []
    records = {}
    print("point                 part    measured   simulated   error   [C above room]")
    for i, p in enumerate(pts):
        flips = p.get("flip", [])
        dirs = {f["id"]: -int(f["dir"]) for f in prof["fans"] if f["group"] in flips or f["id"] in flips}
        o, _ = simulate(prof, dx=a.dx, seconds=a.seconds, tag="measured", rpm_overrides=p.get("rpm"),
                        dir_overrides=dirs, watts_overrides=p.get("watts"))
        steady = p.get("minutes", 0) >= 10 and abs(p.get("drift_c_per_min", 0.0)) <= 0.3
        for part, t in p["measured"].items():
            dt = t - p["room"]
            if "Thx_" + part not in o: continue
            w = p["watts"][part]
            if i == 0:
                r_j[part] = (dt - o["Thx_" + part]) / w
            sim, note = o["Thx_" + part] + r_j[part] * w, "fitted here" if i == 0 else ""
            if not steady: note += " NOT STEADY - no evidence"
            elif i: errs.append(abs(sim - dt))
            if steady:
                inlet_k = "Tin_gpu" if part == "gpu" else ("Tin_rad" if "Tin_rad" in o else "Tcase_avg")
                records.setdefault(part, []).append((dt, o.get(inlet_k, 0.0), w, o.get("UA_" + part, 0.0), o["Thx_" + part]))
            print(f"{p['name'][:20]:20s}  {part:6s} {dt:8.1f}   {sim:8.1f}   {sim - dt:+6.1f}   {note}", flush=True)
    for k, v in r_j.items():
        print(f"chip-to-cooler resistance {k}: {v:.4f} K/W" + ("  <- negative: impossible, check the inputs" if v < 0 else ""))
    if a.fit_ua:
        for part, recs in records.items():
            if len(recs) < 2: continue
            # Solve (dt_j - Tin_j) / W_j = r_j + (1 / scale) * (Thx_j - Tin_j) / W_j via linear least squares
            xs = [max(1e-6, (thx - tin) / w) for dt, tin, w, ua, thx in recs]
            ys = [(dt - tin) / w for dt, tin, w, ua, thx in recs]
            if max(xs) - min(xs) > 0.005:
                mx, my = sum(xs) / len(xs), sum(ys) / len(ys)
                slope = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / sum((x - mx) ** 2 for x in xs)
                if slope > 0.2:
                    cur_ua = next((pz["hx"]["ua"] for pz in prof["porous_zones"] if pz.get("hx", {}).get("id") == part), None)
                    if cur_ua:
                        print(f"suggested ua calibration for {part}: {cur_ua:.1f} -> {cur_ua / slope:.1f} W/K (ratio {1/slope:.2f}x)")
    print(f"mean absolute error of the independent steady points: {sum(errs)/len(errs):.1f} C ({len(errs)} values)" if errs
          else "No independent steady measurement: this data cannot validate the model.")


if __name__ == "__main__":
    main()
