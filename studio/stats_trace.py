"""
OpenAirflow Studio — Autocorrelation-Aware Batch Means CI, LES-IQ & CSR Trace Helpers (MIT License)
"""
from __future__ import annotations

import csv
import math
import re
import struct
from pathlib import Path
import numpy as np

from case_io import _box_idx_1d

_T975 = {
    1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365, 8: 2.306,
    9: 2.262, 10: 2.228, 12: 2.179, 15: 2.131, 20: 2.086, 25: 2.060, 30: 2.042,
}


def _t_crit_95(df: int) -> float:
    df = max(1, int(df))
    if df in _T975:
        return _T975[df]
    if df < 30:
        ks = sorted(_T975)
        for lo, hi in zip(ks, ks[1:]):
            if lo < df < hi:
                return _T975[lo] + (_T975[hi] - _T975[lo]) * (df - lo) / (hi - lo)
    return 1.96 + 2.4 / float(df)


def batch_means_ci(values, min_batches: int = 4, abs_tol: float = 0.5) -> dict:
    """Autocorrelation-aware Batch Means 95% CI and stationarity diagnostic."""
    arr = np.asarray(values, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    n = int(arr.size)
    if n < 2:
        return {"mean": round(float(arr.mean()), 4) if n else 0.0, "std": 0.0, "n": n,
                "n_eff": float(n), "rho1": 0.0, "ci95": None, "drift": 0.0, "stationary": False, "batches": 0}
    mean, std = float(arr.mean()), float(arr.std(ddof=1))
    if std < 1e-12:
        return {"mean": round(mean, 4), "std": 0.0, "n": n, "n_eff": float(n), "rho1": 0.0,
                "ci95": 0.0, "drift": 0.0, "stationary": True, "batches": min(n, max(2, min_batches))}
    dm = arr - mean
    denom = float(np.dot(dm, dm))
    rho1 = float(np.dot(dm[:-1], dm[1:]) / denom) if denom > 1e-18 else 0.0
    rho1_c = max(0.0, min(0.95, rho1))
    n_eff = max(1.0, min(float(n), float(n) * (1.0 - rho1_c) / (1.0 + rho1_c)))
    se_ar1 = std / math.sqrt(n_eff)
    if n >= max(8, min_batches * 2):
        b = min(max(min_batches, int(round(math.sqrt(n) * 2.0))), n // 2)
        m = n // b
        tail = arr[n - b * m:].reshape(b, m).mean(axis=1)
        se_bm = (float(tail.std(ddof=1)) if b > 1 else std) / math.sqrt(b)
        df = max(1, b - 1)
    else:
        b, se_bm, df = n, std / math.sqrt(n), max(1, int(round(n_eff)) - 1)
    ci95 = float(_t_crit_95(min(df, max(1, int(round(n_eff)) - 1))) * max(se_bm, se_ar1))
    half = max(1, n // 2)
    drift = float(arr[n - half:].mean() - arr[:half].mean())
    return {"mean": round(mean, 4), "std": round(std, 4), "n": n, "n_eff": round(n_eff, 2),
            "rho1": round(rho1, 3), "ci95": round(ci95, 4), "drift": round(drift, 4),
            "stationary": bool(abs(drift) <= max(abs_tol, 0.8 * std)), "batches": int(b)}


def _parse_les_iq(stdout: str):
    m = re.search(r"les_iq\s+nu_t_ratio_mean=([\d.eE+-]+)\s+nu_t_ratio_p90=([\d.eE+-]+)\s+iq_mean=([\d.eE+-]+)\s+iq_p10=([\d.eE+-]+)", stdout)
    if not m:
        return None
    return {"nu_t_ratio_mean": round(float(m.group(1)), 3), "nu_t_ratio_p90": round(float(m.group(2)), 3),
            "iq_mean": round(float(m.group(3)), 4), "iq_p10": round(float(m.group(4)), 4)}


def parse_gpu_mlups(stdout: str) -> tuple[str | None, float | None]:
    m = re.search(r"\[GPU:\s*([^\]]+)\].*?([\d.]+)\s*MLUPS", stdout)
    if not m:
        return None, None
    return m.group(1).strip(), round(float(m.group(2)), 1)


def _build_probe_file(path, profile, c, X, Y, Z, I, max_case_cells=4096):
    fl = (c.fl == 0)
    nz, ny, nx = c.sh
    dx_mm = float(X[1] - X[0]) if len(X) > 1 else 4.0
    names, offsets, cells = [], [0], []
    for pname, pbox in profile.get("probes", {}).items():
        iz, iy, ix = _box_idx_1d(X, Y, Z, pbox, pad=0.0)
        sub = fl[np.ix_(iz, iy, ix)] if (iz.size and iy.size and ix.size) else np.empty((0, 0, 0), bool)
        if not sub.any():
            hp = 0.5 * dx_mm + 1e-6
            iz, iy, ix = _box_idx_1d(X, Y, Z, pbox, pad=hp)
            sub = fl[np.ix_(iz, iy, ix)] if (iz.size and iy.size and ix.size) else np.empty((0, 0, 0), bool)
        if sub.any():
            lz, ly, lx = np.nonzero(sub)
            idx = ((iz[lz].astype(np.int64) * ny + iy[ly].astype(np.int64)) * nx + ix[lx].astype(np.int64))
        else:
            idx = np.empty(0, dtype=np.int64)
        if idx.size > max_case_cells:
            idx = idx[np.linspace(0, idx.size - 1, max_case_cells, dtype=np.int64)]
        names.append(pname[:31]); cells.append(idx); offsets.append(offsets[-1] + int(idx.size))
    if "inner" in I:
        idx = np.flatnonzero((I["inner"] & fl).ravel()).astype(np.int64)
    else:
        ib = profile["interior"]
        ix_i = np.flatnonzero((X > ib["x"][0] + 2) & (X < ib["x"][1] - 2))
        iy_i = np.flatnonzero((Y > ib["y"][0] + 2) & (Y < ib["y"][1] - 2))
        iz_i = np.flatnonzero((Z > ib["z"][0] + 5) & (Z < ib["z"][1] - 5))
        sub = fl[np.ix_(iz_i, iy_i, ix_i)] if (iz_i.size and iy_i.size and ix_i.size) else np.empty((0, 0, 0), bool)
        lz, ly, lx = np.nonzero(sub)
        idx = ((iz_i[lz].astype(np.int64) * ny + iy_i[ly].astype(np.int64)) * nx + ix_i[lx].astype(np.int64))
    if idx.size > max_case_cells:
        idx = idx[np.linspace(0, idx.size - 1, max_case_cells, dtype=np.int64)]
    names.append("case_avg"); cells.append(idx); offsets.append(offsets[-1] + int(idx.size))
    with open(path, "wb") as f:
        f.write(struct.pack("<i", len(names)))
        f.write(np.asarray(offsets, dtype=np.int32).tobytes())
        all_c = np.concatenate(cells).astype(np.int64) if cells else np.empty(0, dtype=np.int64)
        if all_c.size:
            f.write(all_c.tobytes())
        for nm in names:
            raw = nm.encode("ascii", errors="ignore")[:31]
            f.write(raw + b"\x00" * (32 - len(raw)))
    return names


def _parse_trace_stats(trace_csv: Path, F, hx_meta, t_start: float):
    if not trace_csv.is_file():
        return None, None
    with open(trace_csv, "r", encoding="utf-8", newline="") as f:
        rows = [{k: float(v) for k, v in rw.items()} for rw in csv.DictReader(f)]
    if not rows:
        return None, None
    post = [rw for rw in rows if rw["t_s"] >= t_start - 1e-9]
    if len(post) < 3:
        post = rows[max(0, len(rows) // 2):]
    hx_by_idx = {hm["index"]: hid for hid, hm in hx_meta.items()}
    series = {}
    for k in rows[0]:
        if k in ("step", "t_s", "n_samp"):
            continue
        vals = [rw[k] for rw in post]
        if k.startswith("P_"):
            pnm = k[2:]
            series["Tcase_avg" if pnm == "case_avg" else ("T_" + pnm)] = vals
        elif k.startswith("Q_f") and int(k[3:]) < len(F):
            series["Q_" + F[int(k[3:])]] = vals
        elif k.startswith("hxT_") and int(k[4:]) in hx_by_idx:
            series["Thx_" + hx_by_idx[int(k[4:])]] = vals
    for dst, srcs in (("Tin_gpu", ("T_gpu_in",)), ("Tin_rad", ("T_rad_in", "T_cpu_in")),
                      ("Thx_rad", ("Thx_cpu", "Tin_rad")), ("Tvrm", ("T_vrm",)),
                      ("Tmem", ("T_mem",)), ("Tpch", ("T_pch",))):
        for s in srcs:
            if s in series:
                series[dst] = series[s]
                break
    return {k: batch_means_ci(v, abs_tol=(1.0 if k.startswith("Q_") else 0.5)) for k, v in series.items()}, rows
