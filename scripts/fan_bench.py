"""Virtual fan test bench.

  python scripts/fan_bench.py              check the shipped rotor factors
  python scripts/fan_bench.py --calibrate  re-derive solver/kex_defaults.json

Free delivery : fan in a wall between two open half-spaces -> must return Qmax.
Duty points   : fan blowing into a chamber with a resistive outlet -> chamber static
                pressure must lie on the fan's P-Q curve (never used for calibration).
"""
import argparse, json, subprocess, sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "studio"))
import profile_engine as pe

# kind: size, bore, hub, thickness [mm], Qmax [m3/h], Pmax [Pa], rpm
FANS = {
    "top":  (120, 114, 43, 25.0, 92.2, 22.7, 1547),
    "side": (140, 134, 50, 25.0, 74.8, 10.1, 1190),
    "gpu":  (106, 101, 38, 17.5, 60.1, 22.0, 1689),
}
CURVE_A = 0.55


def curve(q, Qm, Pm):
    x = q / Qm
    return Pm * (1 - CURVE_A * x - (1 - CURVE_A) * x * x)


def bench(kind, dx, kex, K_out=None, sec=2.0):
    """K_out=None: free delivery. Otherwise loss factor of the chamber outlet. Returns Q, chamber static pressure."""
    size, bore, hub, th, Qm, Pm, rpm = FANS[kind]
    Lx, Lz = 3.0 * size, 3.6 * size
    n = [int(Lx / dx) + 2, int(Lx / dx) + 2, int(Lz / dx) + 2]
    c = pe.Case(*n, dx * 1e-3, gb=0.0, heat=0)
    X, Y, Z = pe.centers(n[0], dx, -Lx / 2), pe.centers(n[1], dx, -Lx / 2), pe.centers(n[2], dx, -1.4 * size)
    x, y, z = np.meshgrid(Z, Y, X, indexing="ij")[::-1]
    rad = np.hypot(x, y)
    lay = np.abs(z) <= th / 2
    c.fl[lay & (rad > bore / 2)] = 1
    c.fl[lay & (rad <= hub / 2)] = 1
    m = lay & (rad <= bore / 2) & (rad > hub / 2)
    probe = None
    if K_out is not None:
        w, zt = 1.25 * size, 1.6 * size
        side = (z > 0) & (z < zt + dx) & (np.maximum(np.abs(x), np.abs(y)) >= w) & (np.maximum(np.abs(x), np.abs(y)) < w + 1.5 * dx)
        c.fl[side] = 1
        k = int(np.argmin(np.abs(Z - zt)))
        lid = np.zeros_like(m)
        lid[k] = np.maximum(np.abs(x[k]), np.abs(y[k])) < w
        c.zn[lid] = c.zone(K=(0, 0, K_out), D=(300.0, 300.0, 0.0))
        r0 = np.maximum(np.abs(x), np.abs(y))
        probe = (z > 1.2 * size) & (z < 1.5 * size) & (r0 < 0.95 * w) & (r0 > 0.8 * w)
    ctr = [float(np.interp(0, A, np.arange(len(A)))) for A in (X, Y, Z)]
    c.fan(m, ctr, [0, 0, 1.0], Qm, Pm, a=CURVE_A, kex=kex, rpm=rpm)
    wd = ROOT / "runs"; wd.mkdir(exist_ok=True)
    b, o = wd / "bench.bin", wd / "bench.out"
    c.write(b)
    st = int(sec / (c.dx / c.us))
    pr = subprocess.run([str(pe.GPU_EXE), str(b), str(o), str(st), str(st // 2), "-"], capture_output=True, text=True)
    if pr.returncode:
        raise RuntimeError(pr.stderr)
    r = pe.read_out(o)
    for f in (b, o, Path(str(o) + ".log")): f.unlink()
    return float(r["Q"][0]), (float(r["p"][probe].mean()) if probe is not None else 0.0)


def calibrate(dxs):
    out = {}
    for kind in FANS:
        Qm = FANS[kind][4]
        for dx in dxs:
            k0, k1 = 0.8, 1.6
            q0, q1 = bench(kind, dx, k0)[0], bench(kind, dx, k1)[0]
            for _ in range(5):
                k2 = float(np.clip(k1 + (Qm - q1) * (k1 - k0) / (q1 - q0), 0.0, 6.0))
                k0, q0, k1 = k1, q1, k2
                q1 = bench(kind, dx, k1)[0]
                if abs(q1 / Qm - 1) < 0.004 or abs(q1 - q0) < 1e-3: break
            out[f"{kind}@{dx:.1f}"] = round(k1, 3)
            print(f"  {kind}@{dx}: factor {k1:.3f} -> {q1:.1f} / {Qm} m3/h", flush=True)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--calibrate", action="store_true")
    ap.add_argument("--dx", default="5.0,4.0,3.0,2.5")
    a = ap.parse_args()
    dxs = [float(v) for v in a.dx.split(",")]
    if a.calibrate:
        pe.KEX_FILE.write_text(json.dumps(calibrate(dxs), indent=2) + "\n", encoding="utf-8", newline="\n")
    table, worst = pe.load_kex(), 0.0
    print("fan   dx   point        Q [m3/h]  measured dP  curve dP  error (% of Pmax)")
    for kind, f in FANS.items():
        for dx in dxs:
            k = pe.kex_for(table, kind, dx)
            q, _ = bench(kind, dx, k)
            e = 100 * (q / f[4] - 1); worst = max(worst, abs(e))
            print(f"{kind:5s} {dx:3.1f}  free         {q:6.1f}   (Qmax {f[4]}, {e:+.1f}%)", flush=True)
            for K in (150.0, 1000.0, 6000.0):
                q, p = bench(kind, dx, k, K)
                e = 100 * (p - curve(q, f[4], f[5])) / f[5]; worst = max(worst, abs(e))
                print(f"{kind:5s} {dx:3.1f}  outlet K={K:<4.0f} {q:6.1f}   {p:7.2f}     {curve(q, f[4], f[5]):7.2f}   {e:+.1f}", flush=True)
    print(f"worst deviation {worst:.1f}%")
    return worst


if __name__ == "__main__":
    main()
