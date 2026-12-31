"""Compare the simulation with steady-state temperatures measured on a real PC.

Modes:
  1. JSON manifest (classic or with per-point "hwinfo_csv"):
       python scripts/compare_measurement.py --profile profiles/my_pc.json --measured my_measurement.json
       python scripts/compare_measurement.py --profile profiles/my_pc.json --measured my_measurement.json --fit-ua --fit-filter

  2. Direct HWiNFO64 CSV inspection / extraction:
       python scripts/compare_measurement.py --hwinfo-csv run1.csv run2.csv --window-min 3.0 --export-json extracted.json

Each point is tested for stationarity (last 3 minutes |dT/dt| <= 0.3 C/min).
With 2+ steady points, Leave-One-Out Cross-Validation (LOO-CV) MAE is reported
in addition to the classic fit_on diagnostic. r_junction, ua_scale, and optional
filter_scale are ONLY reported as fitted calibration parameters — never fabricated.
"""
from __future__ import annotations

import argparse
import copy
import csv
import datetime as dt_mod
import json
import math
import re
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "studio"))
from profile_engine import load_profile, simulate  # noqa: E402


# ------------------------------------------------------------------ HWiNFO64 CSV parsing
_TEMP_PATTERNS = {
    "gpu": [r"gpu temperature\s*\[", r"gpu core\s*\[", r"gpu temp\b"],
    "cpu": [r"cpu \(tctl/tdie\)", r"cpu package\s*\[", r"cpu die\b", r"cpu temp"],
    "coolant": [r"coolant", r"liquid\s*temp", r"water\s*temp", r"aio\s*temp"],
    "room": [r"ambient", r"room\s*temp", r"intake\s*air", r"env\s*temp"],
    "Tin_gpu": [r"gpu\s*intake", r"tin_gpu", r"t_gpu_in"],
    "Tin_rad": [r"rad(?:iator)?\s*intake", r"cpu\s*intake", r"tin_rad", r"t_rad_in"],
    "T_exhaust": [r"exhaust\s*(?:air|temp)", r"t_exhaust"],
    "Tvrm_air": [r"vrm\s*air", r"tvrm_air", r"t_vrm_air"],
    "Tmem_air": [r"(?:mem(?:ory)?|ram)\s*air", r"tmem_air", r"t_mem_air"],
}
AIR_CHANNELS = {
    "Tin_gpu": ("Tin_gpu", "T_gpu_in"),
    "Tin_rad": ("Tin_rad", "T_rad_in", "T_cpu_in"),
    "T_exhaust": ("T_exhaust", "Tcase_avg"),
    "Tvrm_air": ("Tvrm", "T_vrm"),
    "Tmem_air": ("Tmem", "T_mem"),
}
_WATT_PATTERNS = {
    "gpu": [r"gpu power\s*\[w\]", r"total board power", r"gpu board power", r"gpu power\b"],
    "cpu": [r"cpu package power\s*\[w\]", r"cpu package power", r"package power\s*\[w\]"],
}
_RPM_PATTERNS = [
    r"\[rpm\]",
]


def _read_csv_rows(path: Path) -> tuple[list[str], list[list[str]]]:
    raw = None
    for enc in ("utf-8-sig", "cp932", "cp1252", "latin-1"):
        try:
            raw = path.read_text(encoding=enc)
            break
        except UnicodeDecodeError:
            continue
    if raw is None:
        raise ValueError(f"Could not decode CSV file: {path}")
    reader = csv.reader(raw.splitlines())
    rows = [r for r in reader if r and any(cell.strip() for cell in r)]
    if len(rows) < 3:
        raise ValueError(f"CSV has too few rows: {path}")
    header = [h.strip() for h in rows[0]]
    data = []
    for r in rows[1:]:
        # HWiNFO64 repeats the header row at the footer of a log file
        if len(r) == len(header) and r[0].strip().lower() == header[0].strip().lower():
            continue
        if len(r) < len(header):
            continue
        data.append(r[:len(header)])
    return header, data


def _parse_timestamps_minutes(header: list[str], data: list[list[str]]) -> np.ndarray:
    h_low = [h.lower() for h in header]
    i_date = next((i for i, h in enumerate(h_low) if h == "date"), None)
    i_time = next((i for i, h in enumerate(h_low) if h == "time"), None)
    if i_time is None:
        # Fallback: assume uniform 2-second sampling (HWiNFO64 default)
        return np.arange(len(data), dtype=np.float64) * (2.0 / 60.0)

    secs = []
    date_fmts = ("%d.%m.%Y", "%Y-%m-%d", "%Y/%m/%d", "%m/%d/%Y", "%d/%m/%Y")
    time_fmts = ("%H:%M:%S.%f", "%H:%M:%S")
    t0 = None
    for row in data:
        ts_str = row[i_time].strip()
        ds_str = row[i_date].strip() if i_date is not None else ""
        parsed = None
        if ds_str:
            for df in date_fmts:
                for tf in time_fmts:
                    try:
                        parsed = dt_mod.datetime.strptime(f"{ds_str} {ts_str}", f"{df} {tf}")
                        break
                    except ValueError:
                        continue
                if parsed is not None:
                    break
        if parsed is None:
            for tf in time_fmts:
                try:
                    parsed = dt_mod.datetime.strptime(ts_str, tf)
                    break
                except ValueError:
                    continue
        if parsed is None:
            secs.append(secs[-1] + 2.0 if secs else 0.0)
        else:
            if t0 is None:
                t0 = parsed
            dt_s = (parsed - t0).total_seconds()
            if secs and dt_s < secs[-1] - 3600.0:
                dt_s += 86400.0  # midnight rollover without date column
            secs.append(dt_s)
    return np.asarray(secs, dtype=np.float64) / 60.0


def _find_col(header: list[str], patterns: list[str], unit_hint: str | None = None) -> int | None:
    for pat in patterns:
        rx = re.compile(pat, re.IGNORECASE)
        for i, h in enumerate(header):
            if unit_hint and unit_hint.lower() not in h.lower():
                continue
            if rx.search(h):
                return i
    return None


def _col_float(data: list[list[str]], idx: int) -> np.ndarray:
    vals = []
    for row in data:
        s = row[idx].strip()
        if s.lower() in ("yes", "no", ""):
            vals.append(math.nan)
            continue
        try:
            vals.append(float(s))
        except ValueError:
            vals.append(math.nan)
    return np.asarray(vals, dtype=np.float64)


def _linear_slope(t_min: np.ndarray, y: np.ndarray) -> float:
    m = np.isfinite(t_min) & np.isfinite(y)
    if m.sum() < 2:
        return math.nan
    tm = t_min[m] - t_min[m].mean()
    ym = y[m] - y[m].mean()
    den = float(np.dot(tm, tm))
    return float(np.dot(tm, ym) / den) if den > 1e-12 else 0.0


def parse_hwinfo_csv(
    path: str | Path,
    window_min: float = 3.0,
    max_drift_c_per_min: float = 0.3,
    col_map: dict | None = None,
) -> dict:
    """Parse an HWiNFO64 CSV log and auto-detect the steady window (default: last 3 min)."""
    p = Path(path)
    header, data = _read_csv_rows(p)
    t_min = _parse_timestamps_minutes(header, data)
    total_min = float(t_min[-1] - t_min[0]) if len(t_min) >= 2 else 0.0
    t_end = float(t_min[-1]) if len(t_min) else 0.0
    win_mask = t_min >= (t_end - window_min)
    if win_mask.sum() < 2 and len(t_min) >= 2:
        win_mask = np.ones(len(t_min), dtype=bool)

    cmap = col_map or {}

    def resolve_col(kind: str, key: str, patterns: list[str], unit_hint: str | None = None) -> int | None:
        override = (cmap.get(kind) or {}).get(key)
        if override:
            for i, h in enumerate(header):
                if override.lower() in h.lower():
                    return i
            return None
        return _find_col(header, patterns, unit_hint=unit_hint)

    measured, measured_std, drifts = {}, {}, {}
    for k, pats in _TEMP_PATTERNS.items():
        idx = resolve_col("temp", k, pats, unit_hint="°C" if k != "room" else None)
        if idx is None:
            idx = resolve_col("temp", k, pats, unit_hint=None)
        if idx is None:
            continue
        arr = _col_float(data, idx)
        w = arr[win_mask]
        fin = w[np.isfinite(w)]
        if fin.size == 0:
            continue
        mean_v = float(fin.mean())
        std_v = float(fin.std(ddof=1)) if fin.size >= 2 else 0.0
        sl = _linear_slope(t_min[win_mask], w)
        measured[k] = round(mean_v, 2)
        measured_std[k] = round(std_v, 2)
        if k != "room" and math.isfinite(sl):
            drifts[k] = round(sl, 3)

    watts, watts_std = {}, {}
    for k, pats in _WATT_PATTERNS.items():
        idx = resolve_col("watts", k, pats, unit_hint="W")
        if idx is None:
            continue
        arr = _col_float(data, idx)
        fin = arr[win_mask]
        fin = fin[np.isfinite(fin)]
        if fin.size:
            watts[k] = round(float(fin.mean()), 1)
            watts_std[k] = round(float(fin.std(ddof=1)) if fin.size >= 2 else 0.0, 1)

    rpm_cols = {}
    for i, h in enumerate(header):
        if any(re.search(pat, h, re.IGNORECASE) for pat in _RPM_PATTERNS):
            arr = _col_float(data, i)
            fin = arr[win_mask]
            fin = fin[np.isfinite(fin)]
            if fin.size and float(fin.mean()) > 50.0:
                short = h.split("[")[0].strip()
                rpm_cols[short] = round(float(fin.mean()), 0)

    max_drift = max((abs(v) for v in drifts.values()), default=0.0)
    steady = (total_min >= max(window_min, 10.0)) and (max_drift <= max_drift_c_per_min)
    room_val = measured.pop("room", None)
    measured_std.pop("room", None)

    return {
        "name": p.stem,
        "csv": str(p),
        "minutes": round(total_min, 2),
        "window_min": window_min,
        "n_samples": int(win_mask.sum()),
        "drift_c_per_min": round(max_drift, 3),
        "drifts_by_channel": drifts,
        "steady": steady,
        "room": room_val,
        "watts": watts,
        "watts_std": watts_std,
        "measured": {k: v for k, v in measured.items() if k in ("gpu", "cpu", "coolant") or k in AIR_CHANNELS},
        "measured_std": {k: v for k, v in measured_std.items() if k in ("gpu", "cpu", "coolant") or k in AIR_CHANNELS},
        "detected_rpm": rpm_cols,
    }


# ------------------------------------------------------------------ Calibration & LOO-CV
def _fit_rj(recs: list[dict]) -> float:
    """Least-squares r_junction [K/W] minimizing sum((Thx + r_j*W - dT)^2)."""
    num = sum(r["w"] * (r["dt"] - r["thx"]) for r in recs)
    den = sum(r["w"] ** 2 for r in recs)
    return num / max(den, 1e-9)


def _fit_rj_and_ua_scale(recs: list[dict], return_corr: bool = False):
    """Fit (dT - Tin) / W = r_j + alpha * (Thx - Tin) / W where alpha = 1 / ua_scale."""
    if len(recs) < 2:
        return (_fit_rj(recs), None, None) if return_corr else (_fit_rj(recs), None)
    xs = [max(1e-6, (r["thx"] - r["tin"]) / max(r["w"], 1e-6)) for r in recs]
    ys = [(r["dt"] - r["tin"]) / max(r["w"], 1e-6) for r in recs]
    if max(xs) - min(xs) < 0.004:
        return (_fit_rj(recs), None, None) if return_corr else (_fit_rj(recs), None)
    mx, my = sum(xs) / len(xs), sum(ys) / len(ys)
    var_x = sum((x - mx) ** 2 for x in xs)
    if var_x < 1e-12:
        return (_fit_rj(recs), None, None) if return_corr else (_fit_rj(recs), None)
    slope = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / var_x
    if slope <= 0.2 or slope > 5.0:
        return (_fit_rj(recs), None, None) if return_corr else (_fit_rj(recs), None)
    r_j = my - slope * mx
    if not return_corr:
        return r_j, 1.0 / slope
    # Parameter correlation between intercept (r_j) and slope (alpha = 1/ua_scale)
    sx2 = sum(x * x for x in xs)
    corr = -mx / math.sqrt(max(sx2 / len(xs), 1e-18))
    return r_j, 1.0 / slope, round(float(max(-1.0, min(1.0, corr))), 3)


def _scale_profile_filters(prof: dict, scale: float) -> dict:
    p2 = copy.deepcopy(prof)
    for op in p2.get("openings", []):
        if op.get("dust_filter"):
            if "K_filter" in op:
                op["K_filter"] = float(op["K_filter"]) * scale
            elif "filter_scale" in op:
                op["filter_scale"] = float(op["filter_scale"]) * scale
            else:
                op["filter_scale"] = scale
    return p2


def _eval_points(prof: dict, pts: list[dict], dx: float, seconds: float, fp16: bool = False) -> list[dict]:
    results = []
    for p in pts:
        flips = p.get("flip", [])
        dirs = {f["id"]: -int(f["dir"]) for f in prof["fans"] if f["group"] in flips or f["id"] in flips}
        o, _ = simulate(
            prof, dx=dx, seconds=seconds, tag="measured",
            rpm_overrides=p.get("rpm"), dir_overrides=dirs,
            watts_overrides=p.get("watts"), fp16=fp16,
        )
        results.append(o)
    return results


def _build_records(pts: list[dict], outs: list[dict], part: str) -> list[dict]:
    recs = []
    for p, o in zip(pts, outs):
        if part not in p.get("measured", {}) or ("Thx_" + part) not in o:
            continue
        w = float(p["watts"][part])
        if w <= 0.0:
            continue
        dt = float(p["measured"][part]) - float(p["room"])
        inlet_k = "Tin_gpu" if part == "gpu" else ("Tin_rad" if "Tin_rad" in o else "Tcase_avg")
        recs.append({
            "name": p["name"],
            "steady": bool(p.get("steady", False)),
            "dt": dt,
            "std": float((p.get("measured_std") or {}).get(part, 0.0)),
            "tin": float(o.get(inlet_k, 0.0)),
            "thx": float(o["Thx_" + part]),
            "w": w,
            "ua_eff": float(o.get("UA_" + part, 0.0)),
        })
    return recs


def _loo_cv(recs: list[dict], fit_ua: bool = False) -> tuple[float | None, list[dict]]:
    """Leave-One-Out Cross-Validation over steady points."""
    steady = [r for r in recs if r["steady"]]
    if len(steady) < 2:
        return None, []
    details = []
    abs_errs = []
    for i, hold in enumerate(steady):
        train = [r for j, r in enumerate(steady) if j != i]
        if fit_ua and len(train) >= 2:
            rj, ua_sc = _fit_rj_and_ua_scale(train)
            alpha = (1.0 / ua_sc) if ua_sc else 1.0
            pred = hold["tin"] + alpha * (hold["thx"] - hold["tin"]) + rj * hold["w"]
        else:
            rj = _fit_rj(train)
            ua_sc = None
            pred = hold["thx"] + rj * hold["w"]
        err = pred - hold["dt"]
        abs_errs.append(abs(err))
        details.append({
            "name": hold["name"],
            "measured_dT": round(hold["dt"], 2),
            "pred_dT": round(pred, 2),
            "err_C": round(err, 2),
            "rj_train": round(rj, 4),
            "ua_scale_train": round(ua_sc, 3) if ua_sc else None,
        })
    return sum(abs_errs) / len(abs_errs), details


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--profile", default="", help="PC profile JSON (required for simulation comparison)")
    ap.add_argument("--measured", default="", help="measurement JSON manifest")
    ap.add_argument("--hwinfo-csv", nargs="*", default=[], help="HWiNFO64 CSV log file(s) to parse & extract steady stats")
    ap.add_argument("--window-min", type=float, default=3.0, help="steady-state averaging window [min] (default: 3)")
    ap.add_argument("--max-drift", type=float, default=0.3, help="max |dT/dt| [C/min] to accept as steady (default: 0.3)")
    ap.add_argument("--export-json", default="", help="save extracted HWiNFO steady points to JSON")
    ap.add_argument("--dx", type=float, default=4.0)
    ap.add_argument("--seconds", type=float, default=12.0)
    ap.add_argument("--fp16", action="store_true")
    ap.add_argument("--fit-ua", action="store_true", help="simultaneously estimate r_junction and cooler ua scale")
    ap.add_argument("--fit-filter", action="store_true", help="grid-search a global dust-filter resistance scale (0.5..2.5x)")
    args = ap.parse_args()

    # Mode 1: standalone HWiNFO64 CSV extraction
    if args.hwinfo_csv and not args.measured:
        extracted = [parse_hwinfo_csv(fn, window_min=args.window_min, max_drift_c_per_min=args.max_drift)
                     for fn in args.hwinfo_csv]
        print("HWiNFO64 CSV steady-state summary:")
        for pt in extracted:
            st = "STEADY" if pt["steady"] else "NOT STEADY"
            print(f"  [{st}] {pt['name']}: {pt['minutes']:.1f} min, drift={pt['drift_c_per_min']:.3f} C/min, "
                  f"n={pt['n_samples']}, watts={pt['watts']}, T={pt['measured']} (±{pt['measured_std']})")
        if args.export_json:
            payload = {
                "fit_on": extracted[0]["name"] if extracted else "",
                "points": extracted,
            }
            Path(args.export_json).write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
            print(f"Wrote {args.export_json}")
        return

    if not args.profile or not args.measured:
        ap.error("Provide --profile and --measured (or --hwinfo-csv to extract steady points).")

    prof = load_profile(args.profile)
    m = json.loads(Path(args.measured).read_text(encoding="utf-8"))
    pts_raw = m["points"]
    pts = []
    for p in pts_raw:
        p = dict(p)
        if p.get("hwinfo_csv"):
            ext = parse_hwinfo_csv(
                p["hwinfo_csv"],
                window_min=float(p.get("window_min", args.window_min)),
                max_drift_c_per_min=float(p.get("max_drift_c_per_min", args.max_drift)),
                col_map=p.get("col_map"),
            )
            p.setdefault("minutes", ext["minutes"])
            p.setdefault("drift_c_per_min", ext["drift_c_per_min"])
            if p.get("room") is None and ext["room"] is not None:
                p["room"] = ext["room"]
            p["watts"] = {**ext["watts"], **(p.get("watts") or {})}
            p["measured"] = {**ext["measured"], **(p.get("measured") or {})}
            p["measured_std"] = {**ext["measured_std"], **(p.get("measured_std") or {})}
        p["steady"] = (float(p.get("minutes", 0)) >= 10.0) and (abs(float(p.get("drift_c_per_min", 0.0))) <= args.max_drift)
        pts.append(p)

    fit_on = m.get("fit_on") or pts[0]["name"]
    pts = sorted(pts, key=lambda p: p["name"] != fit_on)
    if pts[0]["name"] != fit_on:
        sys.exit(f"fit_on '{fit_on}' is not one of the points")

    best_filter_scale = 1.0
    outs = _eval_points(prof, pts, dx=args.dx, seconds=args.seconds, fp16=args.fp16)

    if args.fit_filter and sum(1 for p in pts if p["steady"]) >= 2:
        print("Searching dust-filter resistance scale...")
        best_score = math.inf
        best_outs = outs
        for sc in (0.5, 0.75, 1.0, 1.35, 1.8, 2.5):
            cand_outs = outs if sc == 1.0 else _eval_points(
                _scale_profile_filters(prof, sc), pts, dx=args.dx, seconds=args.seconds, fp16=args.fp16
            )
            scores = []
            for part in ("gpu", "cpu"):
                recs = _build_records(pts, cand_outs, part)
                mae, _ = _loo_cv(recs, fit_ua=args.fit_ua)
                if mae is not None:
                    scores.append(mae)
            avg_mae = sum(scores) / len(scores) if scores else math.inf
            print(f"  filter_scale={sc:.2f} -> LOO-CV MAE = {avg_mae:.2f} C", flush=True)
            if avg_mae < best_score:
                best_score = avg_mae
                best_filter_scale = sc
                best_outs = cand_outs
        outs = best_outs
        print(f"Selected filter_scale={best_filter_scale:.2f} (fitted)")

    r_j, errs = {}, []
    print("point                 part    measured   simulated   error   [C above room]")
    for i, (p, o) in enumerate(zip(pts, outs)):
        for part, t in p["measured"].items():
            dt = float(t) - float(p["room"])
            if "Thx_" + part not in o:
                continue
            w = float(p["watts"][part])
            if i == 0:
                r_j[part] = (dt - o["Thx_" + part]) / w
            sim = o["Thx_" + part] + r_j[part] * w
            note = "fitted here" if i == 0 else ""
            if not p["steady"]:
                note += " NOT STEADY - no evidence"
            elif i:
                errs.append(abs(sim - dt))
            std_s = f"±{p['measured_std'][part]:.1f}" if part in (p.get("measured_std") or {}) else ""
            print(f"{p['name'][:20]:20s}  {part:6s} {dt:6.1f}{std_s:>4s}   {sim:8.1f}   {sim - dt:+6.1f}   {note}", flush=True)

    for k, v in r_j.items():
        flag = "  <- negative: impossible, check the inputs" if v < 0 else ""
        print(f"chip-to-cooler resistance {k} (fit_on={fit_on}): {v:.4f} K/W{flag}")

    print("\nMulti-point calibration & Leave-One-Out CV:")
    any_loo = False
    for part in ("gpu", "cpu"):
        recs = _build_records(pts, outs, part)
        steady_recs = [r for r in recs if r["steady"]]
        if len(steady_recs) < 2:
            continue
        any_loo = True
        rj_all, ua_sc, corr = _fit_rj_and_ua_scale(steady_recs, return_corr=True) if args.fit_ua else (_fit_rj(steady_recs), None, None)
        cur_ua = next((pz["hx"]["ua"] for pz in prof.get("porous_zones", []) if pz.get("hx", {}).get("id") == part), None)
        ua_msg = ""
        if ua_sc is not None and cur_ua is not None:
            col_warn = " [COLLINEAR: widen RPM/W range]" if (corr is not None and abs(corr) > 0.95) else ""
            ua_msg = f", suggested ua: {cur_ua:.1f} -> {cur_ua * ua_sc:.1f} W/K (scale {ua_sc:.2f}x, corr={corr:+.3f}){col_warn}"
        loo_mae, loo_pts = _loo_cv(recs, fit_ua=args.fit_ua)
        print(f"  {part:4s}: r_j={rj_all:.4f} K/W{ua_msg}")
        print(f"        LOO-CV MAE = {loo_mae:.2f} C ({len(loo_pts)} steady points)")
        for lp in loo_pts:
            print(f"          - {lp['name']}: meas +{lp['measured_dT']:.1f} C, pred +{lp['pred_dT']:.1f} C (err {lp['err_C']:+.1f} C)")
    if not any_loo:
        print("  (need >= 2 steady points per part for LOO-CV)")

    # Direct air thermocouple channel evaluation (no r_junction fitting)
    air_lines = []
    for ch, sim_keys in AIR_CHANNELS.items():
        pairs = []
        for p, o in zip(pts, outs):
            if ch not in p.get("measured", {}) or p.get("room") is None:
                continue
            sk = next((k for k in sim_keys if k in o), None)
            if sk is None:
                continue
            dt_m = float(p["measured"][ch]) - float(p["room"])
            dt_s = float(o[sk])
            pairs.append((p["name"], dt_m, dt_s, dt_s - dt_m, bool(p["steady"])))
        if pairs:
            st_errs = [abs(e) for _, _, _, e, st in pairs if st]
            mae_s = f"MAE={sum(st_errs)/len(st_errs):.2f} C" if st_errs else "no steady pts"
            bias = sum(e for _, _, _, e, st in pairs if st) / len(st_errs) if st_errs else 0.0
            air_lines.append((ch, mae_s, bias, pairs))
    if air_lines:
        print("\nAir thermocouple channel evaluation (direct air dT, no r_junction):")
        for ch, mae_s, bias, pairs in air_lines:
            print(f"  {ch:10s}: {mae_s}, bias={bias:+.2f} C ({len(pairs)} pts)")
            for nm, dm, ds, e, st in pairs:
                tag = "" if st else " [NOT STEADY]"
                print(f"    - {nm[:20]:20s}: meas +{dm:.1f} C, sim +{ds:.1f} C (err {e:+.1f} C){tag}")

    if errs:
        print(f"\nmean absolute error vs fit_on='{fit_on}' (independent steady points): {sum(errs)/len(errs):.2f} C ({len(errs)} values)")
    else:
        print("\nNo independent steady measurement: this data cannot validate the model.")


if __name__ == "__main__":
    main()
