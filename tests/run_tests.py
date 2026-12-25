"""Self-checks for the geometry builder and the GPU solver (no test framework needed).

  python tests/run_tests.py          geometry + physics (needs the built solver)
  python tests/run_tests.py --cpu    geometry only
"""
import copy, math, sys, traceback
from pathlib import Path
import numpy as np
from scipy.ndimage import label

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "studio"), str(ROOT / "scripts")]
import profile_engine as pe

PROFILES = {p.stem: pe.load_profile(p) for p in sorted((ROOT / "profiles").glob("*.json"))}
GRIDS = (6.0, 5.0, 4.0, 3.0, 2.5)


# ---------------------------------------------------------------- geometry
def test_case_is_sealed_except_for_declared_openings():
    for name, prof in PROFILES.items():
        for dx in GRIDS:
            for shift in (0.0, 0.31 * dx):          # panels must survive any grid alignment
                q = copy.deepcopy(prof)
                for o in q["openings"]:
                    if o["axis"] < 2 and o["at"] == q["interior"]["xyz"[o["axis"]]][0]: o["at"] -= shift
                q["interior"]["x"][0] -= shift; q["interior"]["y"][0] -= shift
                c, X, Y, Z, I, *_ = pe.build_from_profile(q, dx=dx)
                fl = c.fl.copy()
                for _, _, _, m in I["openings"]:
                    fl[m] = 1
                lab, _ = label(fl == 0)
                b = q["interior"]
                k = [int(np.argmin(np.abs(A - v))) for A, v in ((Z, b["z"][1] - 20), (Y, 0.0), (X, b["x"][0] + 25))]
                inside = lab[k[0], k[1], k[2]]
                outside = lab[-1, 2, 2]
                assert inside != outside or inside == 0, f"{name} dx={dx} shift={shift:.2f}: case leaks"


def test_openings_are_connected_and_no_trapped_air():
    for name, prof in PROFILES.items():
        for dx in GRIDS:
            c, X, Y, Z, I, *_ = pe.build_from_profile(prof, dx=dx)
            assert not I["warnings"], f"{name} dx={dx}: {I['warnings']}"
            lab, _ = label(c.fl == 0)
            hot = lab[(c.q > 0) | ((c.hx > 0) & (c.hx < pe.WALL_CODE0))]
            assert (hot == lab[-1, 2, 2]).all(), f"{name} dx={dx}: heat released into sealed air"


def test_heat_and_ua_do_not_depend_on_the_grid():
    for name, prof in PROFILES.items():
        want = sum(p["hx"]["watts"] for p in prof["porous_zones"] if "hx" in p) + sum(h["watts"] for h in prof["heat_sources"])
        for dx in GRIDS:
            c, X, Y, Z, I, F, hx, W, *_ = pe.build_from_profile(prof, dx=dx)
            src = float(c.q.sum()) * c.dx ** 3 * float(prof["rho"]) * pe.CP_AIR + sum(c.hW)
            assert abs(W - want) < 0.5 and abs(src - want) < 0.5, f"{name} dx={dx}: {src:.1f} W instead of {want}"
            for i, h in enumerate(hx.values()):
                assert abs(c.hV[i] * (c.hx == i + 1).sum() * c.dx ** 3 / h["ua"] - 1) < 1e-6


def test_thin_plates_exist_on_every_grid():
    prof = PROFILES["frame4500x_rtx5090_aio360"]
    for dx in GRIDS:
        c, X, Y, Z, *_ = pe.build_from_profile(prof, dx=dx)
        x = [int(np.argmin(np.abs(A - v))) for A, v in ((Z, 90.0), (Y, -19.0), (X, 0.0))]
        s = c.fl[int(np.argmin(np.abs(Z - 50.0))), :, x[2]]
        k = np.where((Y > -19 - dx) & (Y < -19 + dx))[0]
        assert s[k].any(), f"dx={dx}: 4 mm shroud front plate vanished"
        a, b = int(np.argmin(np.abs(X - 3.0))), int(np.argmin(np.abs(Y - 150.0)))
        assert c.fl[(Z > 98) & (Z < 115), b, a].any(), f"dx={dx}: the 3 mm lid of the hollow PSU vanished"


def test_flipping_a_fan_keeps_its_handedness():
    prof = PROFILES["frame4500x_rtx5090_aio360"]
    a = pe.build_from_profile(prof, dx=5.0)
    b = pe.build_from_profile(prof, dx=5.0, dir_overrides={"rear": 1})
    i = a[5].index("rear")
    fa, fb = a[0].fans[i], b[0].fans[i]
    assert np.allclose(fa[11:14], -np.array(fb[11:14])) and fa[14] == fb[14]


# ---------------------------------------------------------------- solver
def _solve(c, sec, tag="unit", avg=0.5):
    import subprocess
    wd = ROOT / "runs"; wd.mkdir(exist_ok=True)
    b, o = wd / f"{tag}.bin", wd / f"{tag}.out"
    c.write(b); st = int(sec / (c.dx / c.us))
    pr = subprocess.run([str(pe.GPU_EXE), str(b), str(o), str(st), str(int(st * avg)), "-"], capture_output=True, text=True)
    assert pr.returncode == 0, pr.stderr
    r = pe.read_out(o)
    for f in (b, o, Path(str(o) + ".log")): f.unlink()
    return r


def test_laminar_channel_matches_the_exact_solution():
    """Buoyancy-free channel driven by a uniform body force: u_max = g H^2 / (8 nu)."""
    n, dx, nu, us = 34, 1e-3, 2.0e-3, 40.0
    c = pe.Case(8, 8, n + 2, dx, us=us, nu=nu, Cs=0.0, gb=0.0, heat=0, bc=(2, 2, 2, 2, 1, 1), sponge=0)
    c.fl[0] = c.fl[-1] = 1
    H, g = n * dx, 40.0
    m = c.fl == 0
    # a fan with a flat curve and no swirl is a uniform body force of Pmax / (rho L)
    L = 8 * dx
    c.fans.append((1e9, g * pe.RHO_DEFAULT * L, 0.0, 0.0, 1.0, L, 0.0, 0.0, 4.0, 4.0, 4.0, 1.0, 0.0, 0.0, -1))
    c.zn[m] = c.zone(fan=0)
    r = _solve(c, 3.0)
    u = r["u"][0][1:-1, 4, 4]
    y = (np.arange(n) + 0.5) * dx
    exact = g / (2 * nu) * y * (H - y)
    err = np.abs(u - exact).max() / exact.max()
    assert err < 0.01, f"channel profile off by {100*err:.2f}%"


def test_porous_sheet_gives_its_nominal_pressure_loss():
    """Duct with a screen of loss factor K: dp must be K rho u^2 / 2, for a filter as well as a dense grille."""
    for K, drive in ((3.0, 8.0), (100.0, 20.0)):
        c = pe.Case(8, 8, 80, 5e-3, gb=0.0, heat=0, bc=(2, 2, 2, 2, 1, 1))
        c.zn[40] = c.zone(K=(0, 0, K))
        c.fans.append((1e9, drive, 0.0, 0.0, 1.0, 6 * c.dx, 0.0, 0.0, 4, 4, 20, 0, 0, 1.0, -1))
        c.zn[17:23] = c.zone(fan=0)
        r = _solve(c, 3.0)
        mean = lambda f, a, b: float(f[a:b, 1:-1, 1:-1].mean())
        u, dp = mean(r["u"][2], 10, 70), mean(r["p"], 32, 36) - mean(r["p"], 48, 52)
        want = 0.5 * pe.RHO_DEFAULT * K * u * u
        assert abs(dp / want - 1) < 0.03, f"K={K}: {dp:.2f} Pa instead of {want:.2f}"


def test_diagonal_wall_does_not_leak():
    """A one-cell staircase plate across a duct must stop the flow completely."""
    dx = 4e-3; n = 40
    c = pe.Case(n, n, n, dx, gb=0.0, heat=0)
    k, j, i = np.meshgrid(*[np.arange(n)] * 3, indexing="ij")
    c.fl[(i == 5) | (i == 34) | (j == 5) | (j == 34)] = 1
    c.fl[(k < 4) | (k > 35)] = 0
    duct = (i > 5) & (i < 34) & (j > 5) & (j < 34)
    c.fl[duct & (k == i)] = 1
    m = duct & (k >= 7) & (k <= 9) & (c.fl == 0) & (i > 14)
    c.fans.append((1.0, 10.0, 0.0, 0.0, 1.0, 3 * dx, 0.0, 0.0, 20.0, 20.0, 8.0, 0.0, 0.0, 1.0, -1))
    c.zn[m] = c.zone(fan=0)
    r = _solve(c, 1.0)
    q = float(np.abs((r["u"][2][30] * duct[30]).sum()) * dx * dx * 3600)
    assert q < 0.15, f"{q:.2f} m3/h passes through a closed staircase wall"


def test_fans_return_their_catalogue_curve():
    import fan_bench as fb
    t = pe.load_kex()
    for kind, f in fb.FANS.items():
        q, _ = fb.bench(kind, 4.0, pe.kex_for(t, kind, 4.0), sec=2.0)
        assert abs(q / f[4] - 1) < 0.03, f"{kind}: free delivery {q:.1f} instead of {f[4]}"
        q, p = fb.bench(kind, 4.0, pe.kex_for(t, kind, 4.0), 1000.0, sec=2.0)
        want = fb.curve(q, f[4], f[5])
        assert abs(p - want) < 0.12 * f[5], f"{kind}: {p:.1f} Pa at {q:.1f} m3/h, curve says {want:.1f}"


def test_energy_and_volume_balance():
    for name, prof in PROFILES.items():
        o, _ = pe.simulate(prof, dx=5.0, seconds=9.0, tag="unit_" + name)
        assert o["heat_err"] < 0.04, f"{name}: heat balance {100*o['heat_err']:.1f}%"
        assert o["mass_err"] < 0.03, f"{name}: volume balance {100*o['mass_err']:.1f}%"


def test_slower_gpu_fans_reduce_ua():
    prof = PROFILES["frame4500x_rtx5090_aio360"]
    a, _ = pe.simulate(prof, dx=5.0, seconds=5.0, tag="unit_a")
    b, _ = pe.simulate(prof, dx=5.0, seconds=5.0, tag="unit_b", rpm_overrides={"gpu": 900})
    assert b["UA_gpu"] < 0.85 * a["UA_gpu"], f"UA {a['UA_gpu']:.0f} -> {b['UA_gpu']:.0f}"


def test_timestep_refinement_preserves_psu_flow_and_temps():
    """Halving dt (us 40 -> 80) on the 4 mm working grid must keep PSU flow and key temperatures stable."""
    prof = PROFILES["frame4500x_rtx5090_aio360"]
    c, *_ = pe.build_from_profile(prof, dx=4.0)
    assert c.hd[8] == 0, "bottom desk plane (z=0) is solid and must have bc4=0 (no bottom sponge)"
    a, _ = pe.simulate(prof, dx=4.0, seconds=6.0, tag="unit_dt40", us=40.0)
    b, _ = pe.simulate(prof, dx=4.0, seconds=6.0, tag="unit_dt80", us=80.0)
    assert abs(b["Q_psu"] / a["Q_psu"] - 1.0) < 0.05, f"Q_psu shifted {a['Q_psu']:.2f} -> {b['Q_psu']:.2f}"
    for k in ("Tin_gpu", "Thx_gpu", "Thx_rad"):
        assert abs(b[k] - a[k]) < 0.9, f"{k} shifted {a[k]:.2f} -> {b[k]:.2f} C on dt/2"


if __name__ == "__main__":
    tests = [(k, v) for k, v in list(globals().items()) if k.startswith("test_")]
    if "--cpu" in sys.argv:
        tests = [t for t in tests if t[0] in ("test_case_is_sealed_except_for_declared_openings", "test_openings_are_connected_and_no_trapped_air",
                 "test_heat_and_ua_do_not_depend_on_the_grid", "test_thin_plates_exist_on_every_grid", "test_flipping_a_fan_keeps_its_handedness")]
    bad = 0
    for k, f in tests:
        try:
            f(); print(f"PASS  {k[5:].replace('_', ' ')}", flush=True)
        except Exception as e:
            bad += 1; print(f"FAIL  {k[5:].replace('_', ' ')}: {e}", flush=True)
            if not isinstance(e, AssertionError): traceback.print_exc()
    print(f"{len(tests) - bad}/{len(tests)} passed")
    sys.exit(bad > 0)
