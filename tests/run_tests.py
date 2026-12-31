"""Self-checks for the geometry builder, 2-manifold STL engine, and GPU thermal-fluid solver.

  python tests/run_tests.py          geometry + STL + physics + API (33 tests, needs the built solver)
  python tests/run_tests.py --cpu    geometry + STL only (no GPU required)
"""
import copy, os, struct, subprocess, sys, tempfile, traceback
from pathlib import Path
import numpy as np
from scipy.ndimage import label

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "studio"), str(ROOT / "scripts")]
import profile_engine as pe
import stl_builder as sb

PROFILES = {p.stem: pe.load_profile(p) for p in sorted((ROOT / "profiles").glob("*.json"))}
GRIDS = (6.0, 5.0, 4.0, 3.0, 2.5)
CPU_TESTS = {
    "test_case_is_sealed_except_for_declared_openings",
    "test_openings_are_connected_and_no_trapped_air",
    "test_heat_and_ua_do_not_depend_on_the_grid",
    "test_thin_plates_exist_on_every_grid",
    "test_flipping_a_fan_keeps_its_handedness",
    "test_flush_wall_mounted_fans_preserve_panel_filters",
    "test_coordinate_origin_invariance_and_desk_gap",
    "test_baffle_stls_are_2manifold_split_and_support_all_axes",
    "test_grid_pitch_resilience_custom_profiles",
    "test_custom_fans_and_freeform_shapes_stl_2manifold",
    "test_physics_models_filter_radiation_pcb_compact",
    "test_celik_gci_analytic_and_edge_cases",
    "test_parse_hwinfo_csv_steady_and_drift",
    "test_batch_means_ci_properties",
    "test_read_out_and_env_isolation",
    "test_modular_reexports_and_air_header_cache",
    "test_server_api_endpoints_and_security",
}


# ---------------------------------------------------------------- geometry & STL
def test_case_is_sealed_except_for_declared_openings():
    for name, prof in PROFILES.items():
        for dx in GRIDS:
            for shift in (0.0, 0.31 * dx):
                q = copy.deepcopy(prof)
                for o in q["openings"]:
                    if o["axis"] < 2 and o["at"] == q["interior"]["xyz"[o["axis"]]][0]:
                        o["at"] -= shift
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


def test_flush_wall_mounted_fans_preserve_panel_filters():
    """Fans mounted flush against the inside of case panels (at +/- thick/2) must never erase panel dust filters."""
    prof = PROFILES["atx_mesh_aircooled"]
    for dx in (5.0, 4.0, 2.5):
        q1 = copy.deepcopy(prof)
        for f in q1["fans"]:
            if f["group"] == "front": f["center"][1] = -225.0 + 12.5
            elif f["group"] == "rear": f["center"][1] = 225.0 - 12.5
            elif f["group"].startswith("top"): f["center"][2] = 460.0 - 12.5
        q0 = copy.deepcopy(q1)
        q0["fans"] = [f for f in q0["fans"] if f["id"] == "psu"]
        c0, *_ = pe.build_from_profile(q0, dx=dx, us=40.0)
        c1, *_ = pe.build_from_profile(q1, dx=dx, us=40.0)
        shell_por = c0.shell & (c0.fl == 0) & (c0.zn > 0)
        assert not (shell_por & (c1.zn != c0.zn)).any(), f"dx={dx}: flush fan erased case panel filter/grille resistance"
        assert not (c0.shell & (c0.fl == 1) & (c1.fl == 0)).any(), f"dx={dx}: flush fan punched hole in solid shell"


def test_coordinate_origin_invariance_and_desk_gap():
    """Shifting a profile's Z origin (e.g. case bottom at Z=0 or Z=-100) must preserve desk_gap and identical grid."""
    base = PROFILES["atx_mesh_aircooled"]
    c_ref, _, _, Z_ref, I_ref, *_ = pe.build_from_profile(base, dx=4.0)
    for dz in (-20.0, -120.0):
        q = copy.deepcopy(base)
        q["interior"]["z"] = [v + dz for v in q["interior"]["z"]]
        for op in q["openings"]:
            if op["axis"] == 2: op["at"] += dz
            else: op["box"][2] += dz; op["box"][3] += dz
        for k in ("solids", "voids", "porous_zones", "heat_sources", "components"):
            for it in q.get(k, []):
                it["box"][4] += dz; it["box"][5] += dz
        for f in q["fans"]:
            f["center"][2] += dz
        c_sh, _, _, Z_sh, I_sh, *_ = pe.build_from_profile(q, dx=4.0)
        assert not I_sh["warnings"], f"dz={dz}: unexpected warnings {I_sh['warnings']}"
        assert c_sh.sh == c_ref.sh, f"dz={dz}: shape changed {c_ref.sh} -> {c_sh.sh}"
        assert np.allclose(Z_sh - dz, Z_ref), f"dz={dz}: Z coordinates shifted relative to desk"
        assert np.array_equal(c_sh.fl, c_ref.fl), f"dz={dz}: solid voxel mask differs under Z translation"


def test_baffle_stls_are_2manifold_split_and_support_all_axes():
    """All extrusion axes (x/y/z), tilted plates, M4 hole flanges, and 220mm splits must be strictly 2-manifold."""
    for ax_t, k_pts, k_rng in (("poly_extrude_x", "pts_yz", "x_range"),
                               ("poly_extrude_y", "pts_xz", "y_range"),
                               ("poly_extrude_z", "pts_xy", "z_range")):
        tris = sb.primitives_to_tris([{"type": ax_t, k_pts: [[0, 10], [40, 25], [85, 60]], k_rng: [-30, 30], "thick": 2.8}])
        m = sb.check_manifold(tris)
        assert m["tris"] > 20 and m["non_manifold"] == 0 and m["bad_winding"] == 0 and m["volume_cm3"] > 0, f"{ax_t}: {m}"

    for name, prof in PROFILES.items():
        bm = prof.get("baffle_modules", {})
        if not bm:
            continue
        with tempfile.TemporaryDirectory() as td:
            res = sb.export_printable_stl_kit(td, prof, mod_ids=list(bm.keys()),
                                              custom_plates=[{"x": 0, "y": 0, "z": 200, "width": 80, "length": 260,
                                                              "thick": 2.8, "tilt_yz": 15, "tilt_xz": -10, "yaw_xy": 20}])
            for part in res["parts"]:
                assert part["non_manifold"] == 0 and part["bad_winding"] == 0 and part["volume_cm3"] > 0, f"{name} {part}"
                assert abs(part["min_mm"][2]) < 1e-4, f"{part['file']} not resting on Z=0: {part['min_mm']}"
                assert part["span_mm"][0] <= 210.5 and part["span_mm"][1] <= 210.5, f"{part['file']} exceeds 210mm bed: {part['span_mm']}"

    # Also verify shipped showcase STLs on disk
    for sf in sorted((ROOT / "results" / "showcase" / "C1_baffle_stls").glob("*.stl")):
        if sf.name.startswith("assembly"):
            continue
        raw = sf.read_bytes()
        nt = int.from_bytes(raw[80:84], "little")
        tris = np.zeros((nt, 3, 3), dtype=np.float64)
        for i in range(nt):
            off = 84 + i * 50
            tris[i] = np.frombuffer(raw, dtype="<f4", count=9, offset=off + 12).reshape(3, 3)
        m = sb.check_manifold(tris)
        assert m["non_manifold"] == 0 and m["bad_winding"] == 0 and m["volume_cm3"] > 0, f"shipped {sf.name}: {m}"


def test_grid_pitch_resilience_custom_profiles():
    """Issue #1 & grid-pitch resilience: zero missing shell walls at dx=5..6mm, panel-offset openings,
    thin porous zones, thin probes, tight ITX components, curved-corner inner mask, and flush baffles."""
    # 1. Zero non-opening air cells on every shell panel across dx=3..6mm
    for name, prof in PROFILES.items():
        for dx in (6.0, 5.0, 4.0, 3.0):
            c, X, Y, Z, I, *_ = pe.build_from_profile(prof, dx=dx)
            op_union = np.zeros(c.sh, bool)
            for _, _, _, m in I["openings"]:
                op_union |= m
            holes = int((c.shell & ~op_union & (c.fl == 0)).sum())
            assert holes == 0, f"{name} dx={dx}: {holes} missing non-opening shell wall cells"

    # 2. Custom profile edge cases on dx=5.0 and dx=6.0:
    #    - opening `at` offset by 1.5mm (e.g. outer panel thickness)
    #    - thin 3mm porous mesh (< dx)
    #    - thin 4mm probe box (< dx)
    #    - flush baffle touching interior wall x = ix0
    for dx in (5.0, 6.0):
        q = copy.deepcopy(PROFILES["atx_mesh_aircooled"])
        q["openings"][0]["at"] -= 1.5
        q["porous_zones"].append({
            "name": "thin_screen", "box": [-60, 60, -100, -97, 120, 260],
            "K": [0, 3.0, 0], "D": [0, 0, 0], "L": "auto", "clear_solid": True,
        })
        q["probes"]["thin_probe"] = [-40, -36, 0, 4, 200, 204]
        baffles = [{"type": "box", "box": [q["interior"]["x"][0], q["interior"]["x"][0] + 2.8, -50, 50, 150, 250]}]
        c, X, Y, Z, I, F, hx_meta, total_W, urpm, udir = pe.build_from_profile(q, dx=dx, baffles=baffles)
        assert not I["warnings"], f"custom dx={dx}: unexpected warnings {I['warnings']}"
        assert I["thin_screen"].any(), f"custom dx={dx}: thin 3mm porous zone vanished"
        assert I["baffle"].any(), f"custom dx={dx}: flush baffle vanished"
        # Verify thin probe evaluates non-zero on uniform T=12.5 field
        fake_r = {
            "T": np.full(c.sh, 12.5, dtype=np.float32),
            "Q": np.zeros(32), "ho": 0.0, "vin": 1.0, "vout": 1.0,
            "hxT": np.zeros(24), "hxUA": np.zeros(24),
        }
        o = pe.analyze_profile(q, fake_r, c, X, Y, Z, I, F, hx_meta, total_W, urpm, udir)
        assert abs(o["T_thin_probe"] - 12.5) < 1e-4, f"custom dx={dx}: thin probe returned {o['T_thin_probe']}"
        assert abs(o["Tcase_avg"] - 12.5) < 1e-4, f"custom dx={dx}: Tcase_avg returned {o['Tcase_avg']}"

    # 3. Curved-corner inner mask excludes exterior corner cells
    p_curv = PROFILES["frame4500x_rtx5090_aio360"]
    c, X, Y, Z, I, *_ = pe.build_from_profile(p_curv, dx=5.0)
    x, y, _ = np.meshgrid(Z, Y, X, indexing="ij")[::-1]
    cx_c = p_curv["interior"]["x"][0] + p_curv["front_corner_radius"]
    cy_c = p_curv["interior"]["y"][0] + p_curv["front_corner_radius"]
    out_corner = (x < cx_c) & (y < cy_c) & (np.hypot(x - cx_c, y - cy_c) >= p_curv["front_corner_radius"] + 1.4 * 5.0)
    assert not (I["inner"] & out_corner).any(), "curved-corner exterior air leaked into I['inner']"


# ---------------------------------------------------------------- solver
def _solve(c, sec, tag="unit", avg=0.5):
    import subprocess
    wd = ROOT / "runs"; wd.mkdir(exist_ok=True)
    b, o = wd / f"{tag}.bin", wd / f"{tag}.out"
    c.write(b); st = int(sec / (c.dx / c.us))
    pr = subprocess.run([str(pe.GPU_EXE), str(b), str(o), str(st), str(int(st * avg)), "-"], capture_output=True, text=True)
    assert pr.returncode == 0, pr.stderr
    r = pe.read_out(o)
    for f in (b, o, Path(str(o) + ".log")):
        f.unlink(missing_ok=True)
    return r


def test_laminar_channel_matches_the_exact_solution():
    """Buoyancy-free channel driven by a uniform body force: u_max = g H^2 / (8 nu)."""
    n, dx, nu, us = 34, 1e-3, 2.0e-3, 40.0
    c = pe.Case(8, 8, n + 2, dx, us=us, nu=nu, Cs=0.0, gb=0.0, heat=0, bc=(2, 2, 2, 2, 1, 1), sponge=0)
    c.fl[0] = c.fl[-1] = 1
    H, g = n * dx, 40.0
    m = c.fl == 0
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


def test_thermal_calorimetry_and_heat_exchanger_match_exact_thermodynamics():
    """Plug-flow duct with known mass flow and HX (W=12W, UA=3W/K): outlet dT = W/(m_dot*cp) and Thx - T_core = W/UA."""
    nx, ny, nz, dx = 8, 8, 72, 5e-3
    c = pe.Case(nx, ny, nz, dx, us=40.0, Cs=0.17, gb=0.0, heat=1, bc=(2, 2, 2, 2, 1, 1), sponge=5)
    c.zn[34] = c.zone(K=(0, 0, 4.0))
    c.fans.append((1e9, 10.0, 0.0, 0.0, 1.0, 6 * dx, 0.0, 0.0, 4, 4, 15, 0, 0, 1.0, -1))
    c.zn[12:18] = c.zone(fan=0)
    hx_mask = np.zeros(c.sh, dtype=bool)
    hx_mask[24:32, 1:-1, 1:-1] = True
    W, UA = 12.0, 3.0
    c.exch(hx_mask, W, UA / (hx_mask.sum() * dx ** 3), u_ref=0.0)
    r = _solve(c, 2.5, tag="unit_calorim", avg=0.5)
    area = (nx - 2) * (ny - 2) * dx * dx
    uz_out = float(r["u"][2][48:58, 1:-1, 1:-1].mean())
    dt_exact = W / (pe.RHO_DEFAULT * area * uz_out * pe.CP_AIR)
    dt_out = float(r["T"][48:58, 1:-1, 1:-1].mean())
    t_core = float(r["T"][hx_mask].mean())
    thx = float(r["hxT"][0])
    assert abs(dt_out / dt_exact - 1.0) < 0.025, f"outlet dT {dt_out:.3f} C vs exact {dt_exact:.3f} C"
    assert abs((thx - t_core) - (W / UA)) < 0.05, f"Thx - Tcore = {thx - t_core:.3f} K vs W/UA = {W/UA:.3f} K"


def test_fans_return_their_catalogue_curve():
    import fan_bench as fb
    t = pe.load_kex()
    for kind, f in fb.FANS.items():
        q, _ = fb.bench(kind, 4.0, pe.kex_for(t, kind, 4.0), sec=2.0)
        assert abs(q / f[4] - 1) < 0.03, f"{kind}: free delivery {q:.1f} instead of {f[4]}"
        q, p = fb.bench(kind, 4.0, pe.kex_for(t, kind, 4.0), 1000.0, sec=2.0)
        want = fb.curve(q, f[4], f[5])
        assert abs(p - want) < 0.12 * f[5], f"{kind}: {p:.1f} Pa at {q:.1f} m3/h, curve says {want:.1f}"


def test_zero_hub_fan_swirl_is_stable():
    """A fan with hub=0 must remain numerically stable without 1/r swirl singularity."""
    prof = copy.deepcopy(PROFILES["matx_compact_aio240"])
    prof["fans"][0]["hub"] = 0
    o, _ = pe.simulate(prof, dx=6.0, seconds=1.5, tag="unit_nohub")
    assert np.isfinite(o["Tin_gpu"]) and o["Q_" + prof["fans"][0]["id"]] > 10.0


def test_override_precedence_unknown_warnings_and_many_exchangers():
    """Individual fan ID overrides group; unknown keys warn; >8 heat exchangers solve cleanly."""
    prof = copy.deepcopy(PROFILES["frame4500x_rtx5090_aio360"])
    _, _, _, _, I_bad, _, _, _, used_rpm, _ = pe.build_from_profile(
        prof, dx=6.0, rpm_overrides={"top": 1000, "top2": 1600, "typo_fan": 900}
    )
    assert used_rpm["top0"] == 1000.0 and used_rpm["top1"] == 1000.0 and used_rpm["top2"] == 1600.0
    assert any("typo_fan" in w for w in I_bad["warnings"]), "unknown fan key did not emit warning"

    # Add 8 extra board components in open front upper chamber so total HX count = 2 + 3 + 8 = 13 (> legacy 8 limit!)
    for idx in range(8):
        z0 = 248 + idx * 18
        prof["components"].append({
            "id": f"extra_ic_{idx}", "label": f"IC{idx}",
            "box": [-95, -65, -160, -110, z0, z0 + 12], "watts": 1.0, "area_cm2": 30, "length_mm": 30
        })
    o, x = pe.simulate(prof, dx=5.0, seconds=2.0, tag="unit_13hx")
    assert len(x["c"].hW) == 13 and np.isfinite(o["Thx_gpu"])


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


def test_narrow_channel_trt_wall_accuracy_and_les_damping():
    """v1.3 Hybrid Regularized-TRT (Lambda=3/16) must remove tau-dependent wall-slip drift (<0.2%)
    on an 8-cell channel across us=15..45, and Van Driest wall damping must hold Cs=0.17 drag error <0.8%."""
    n, dx, nu = 8, 1e-3, 6.0e-3
    H, g, L = n * dx, 120.0, 8 * dx
    y = (np.arange(n) + 0.5) * dx
    exact = g / (2.0 * nu) * y * (H - y)
    umean = {}
    for us in (15.0, 45.0):
        c = pe.Case(8, 8, n + 2, dx, us=us, nu=nu, Cs=0.0, gb=0.0, heat=0, bc=(2, 2, 2, 2, 1, 1), sponge=0)
        c.fl[0] = c.fl[-1] = 1
        c.fans.append((1e9, g * pe.RHO_DEFAULT * L, 0.0, 0.0, 1.0, L, 0.0, 0.0, 4.0, 4.0, 4.0, 1.0, 0.0, 0.0, -1))
        c.zn[c.fl == 0] = c.zone(fan=0)
        r = _solve(c, 1.5, tag=f"unit_trt_{int(us)}")
        u = r["u"][0][1:-1, 4, 4]
        l2 = float(np.sqrt(np.mean((u - exact) ** 2)) / np.sqrt(np.mean(exact ** 2)))
        assert l2 < 0.005, f"narrow TRT us={us}: L2 error {100*l2:.3f}% >= 0.5%"
        umean[int(us)] = float(u.mean())
    drift = abs(umean[45] - umean[15]) / umean[45]
    assert drift < 0.002, f"viscosity wall-slip drift {100*drift:.3f}% >= 0.2%"

    # Wall-bounded Cs=0.17 laminar duct (Van Driest damping protects viscous sublayer)
    n2, nu2, g2 = 12, 1.5e-3, 120.0
    H2 = n2 * dx
    y2 = (np.arange(n2) + 0.5) * dx
    exact2 = g2 / (2.0 * nu2) * y2 * (H2 - y2)
    c2 = pe.Case(8, 8, n2 + 2, dx, us=40.0, nu=nu2, Cs=0.17, gb=0.0, heat=0, bc=(2, 2, 2, 2, 1, 1), sponge=0)
    c2.fl[0] = c2.fl[-1] = 1
    c2.fans.append((1e9, g2 * pe.RHO_DEFAULT * L, 0.0, 0.0, 1.0, L, 0.0, 0.0, 4.0, 4.0, 4.0, 1.0, 0.0, 0.0, -1))
    c2.zn[c2.fl == 0] = c2.zone(fan=0)
    r2 = _solve(c2, 2.0, tag="unit_vd_les")
    u2 = r2["u"][0][1:-1, 4, 4]
    l2_les = float(np.sqrt(np.mean((u2 - exact2) ** 2)) / np.sqrt(np.mean(exact2 ** 2)))
    assert l2_les < 0.008, f"wall-damped LES L2 error {100*l2_les:.3f}% >= 0.8%"


def test_thermal_plume_koren_tvd_monotonicity_and_sharpness():
    """v1.3 3rd-order Koren TVD thermal advection must keep sharp plumes strictly monotone
    (min_T >= -1e-4), sharper than 850 K/m downstream, and within 2.5% calorimetric closure."""
    nx, ny, nz, dx = 8, 12, 72, 5e-3
    c = pe.Case(nx, ny, nz, dx, us=40.0, Cs=0.17, gb=0.0, heat=1, bc=(2, 2, 2, 2, 1, 1), sponge=5)
    c.zn[34] = c.zone(K=(0, 0, 4.0))
    c.fans.append((1e9, 10.0, 0.0, 0.0, 1.0, 6 * dx, 0.0, 0.0, 4, 6, 15, 0, 0, 1.0, -1))
    c.zn[12:18] = c.zone(fan=0)
    hx_mask = np.zeros(c.sh, dtype=bool)
    hx_mask[24:32, 1:ny // 2, 1:-1] = True
    W, UA = 20.0, 3.0
    c.exch(hx_mask, W, UA / (hx_mask.sum() * dx ** 3), u_ref=0.0)
    r = _solve(c, 2.5, tag="unit_koren_tvd", avg=0.5)
    T = np.asarray(r["T"], dtype=np.float64)
    assert float(T.min()) >= -1e-4, f"TVD undershoot detected: min(T)={T.min():.6f}"
    max_grad = float(np.abs(np.diff(T[56, 1:-1, 1:-1], axis=0)).max() / dx)
    assert max_grad > 850.0, f"thermal front too smeared: {max_grad:.1f} K/m <= 850 K/m"
    area = (nx - 2) * (ny - 2) * dx * dx
    uz_out = float(r["u"][2][50:60, 1:-1, 1:-1].mean())
    dt_exact = W / (pe.RHO_DEFAULT * area * uz_out * pe.CP_AIR)
    dt_out = float(T[50:60, 1:-1, 1:-1].mean()) - float(T[2:6, 1:-1, 1:-1].mean())
    assert abs(dt_out / dt_exact - 1.0) < 0.025, f"plume calorimetry {dt_out:.3f} vs {dt_exact:.3f}"


def test_custom_fans_and_freeform_shapes_stl_2manifold():
    """v2.0 interactive fan designer (add/resize/move) + all 4 freeform shapes (plate, box, curved, fan_flange)
    must build valid CFD grids and export 100% 2-manifold printable binary STLs."""
    base = PROFILES["atx_mesh_aircooled"]
    # Add a resized 140mm custom fan and remove one stock fan
    cf = copy.deepcopy(base["fans"])
    cf.append({
        "id": "extra_140", "name": "追加140mm", "group": "extra_140",
        "axis": 1, "dir": 1, "center": [0, -140, 260], "size": 140, "rpm": 1100,
    })
    shapes = [
        {"type": "plate", "x": -20, "y": 10, "z": 220, "width": 85, "length": 110, "thick": 2.8, "tilt_yz": 15, "tilt_xz": -5, "yaw_xy": 10},
        {"type": "box", "x": 30, "y": -40, "z": 180, "sx": 50, "sy": 70, "sz": 14},
        {"type": "curved", "axis": "x", "x": 0, "y": 40, "z": 260, "span": 95, "length": 100, "arch": 24, "thick": 3.0},
        {"type": "fan_flange", "axis": 1, "x": 0, "y": 180, "z": 280, "size": 120, "thick": 3.2},
    ]
    prims = [sb.normalize_custom_shape(s, i) for i, s in enumerate(shapes)]
    c, X, Y, Z, I, F, *_ = pe.build_from_profile(base, dx=5.0, baffles=prims, custom_fans=cf)
    assert "extra_140" in F, f"added custom 140mm fan missing from active list: {F}"
    assert I["baffle"].sum() > 20, "freeform shapes produced too few solid baffle cells"
    mesh = pe.generate_display_mesh(base, custom_fans=cf)
    assert len(mesh["mesh"]) > 0 and len(mesh["edge"]) > 0
    with tempfile.TemporaryDirectory() as td:
        kit = sb.export_printable_stl_kit(td, base, mod_ids=[], custom_plates=shapes, max_bed_mm=210.0)
        assert len(kit["parts"]) == 4
        for p in kit["parts"]:
            assert p["non_manifold"] == 0 and p["bad_winding"] == 0 and p["volume_cm3"] > 0, f"bad custom STL: {p}"


def test_multipoint_pq_fan_curve():
    """v2.0 9-knot PCHIP multi-point P-Q curve (with realistic axial stall knee) matches free delivery and load."""
    from scipy.interpolate import PchipInterpolator
    pq_norm = [[0.0, 1.0], [0.2, 0.72], [0.35, 0.56], [0.5, 0.50], [0.7, 0.36], [0.85, 0.20], [1.0, 0.0]]
    Qm, Pm, dx = 92.2, 22.7, 4.0
    tbl = pe.build_pq_table(pq_norm=pq_norm, qmax=Qm, pmax=Pm)
    assert len(tbl) == 9 and abs(tbl[0] - 1.0) < 1e-4 and abs(tbl[-1]) < 1e-4
    interp = PchipInterpolator([p[0] for p in pq_norm], [p[1] for p in pq_norm])
    kex = pe.kex_for(pe.load_kex(), "top", dx)

    size, bore, hub, th, rpm = 120, 114, 43, 25.0, 1547
    Lx, Lz = 3.0 * size, 3.6 * size
    n = [int(Lx / dx) + 2, int(Lx / dx) + 2, int(Lz / dx) + 2]
    c = pe.Case(*n, dx * 1e-3, gb=0.0, heat=0)
    X, Y, Z = pe.centers(n[0], dx, -Lx / 2), pe.centers(n[1], dx, -Lx / 2), pe.centers(n[2], dx, -1.4 * size)
    x, y, z = np.meshgrid(Z, Y, X, indexing="ij")[::-1]
    rad = np.hypot(x, y)
    lay = np.abs(z) <= th / 2
    c.fl[lay & (rad > bore / 2)] = 1; c.fl[lay & (rad <= hub / 2)] = 1
    m = lay & (rad <= bore / 2) & (rad > hub / 2)
    w, zt = 1.25 * size, 1.6 * size
    side = (z > 0) & (z < zt + dx) & (np.maximum(np.abs(x), np.abs(y)) >= w) & (np.maximum(np.abs(x), np.abs(y)) < w + 1.5 * dx)
    c.fl[side] = 1
    k = int(np.argmin(np.abs(Z - zt)))
    lid = np.zeros_like(m); lid[k] = np.maximum(np.abs(x[k]), np.abs(y[k])) < w
    c.zn[lid] = c.zone(K=(0, 0, 1000.0), D=(300.0, 300.0, 0.0))
    r0 = np.maximum(np.abs(x), np.abs(y))
    probe = (z > 1.2 * size) & (z < 1.5 * size) & (r0 < 0.95 * w) & (r0 > 0.8 * w)
    ctr = [float(np.interp(0, A, np.arange(len(A)))) for A in (X, Y, Z)]
    c.fan(m, ctr, [0, 0, 1.0], Qm, Pm, kex=kex, rpm=rpm, pq_table=tbl)
    r = _solve(c, 2.0, tag="unit_mp_pq")
    q = float(r["Q"][0])
    p = float(r["p"][probe].mean())
    p_ref = float(Pm * interp(q / Qm))
    assert abs(p - p_ref) / Pm < 0.08, f"multi-point P-Q err {100*(p-p_ref)/Pm:+.2f}% of Pmax"


def test_physics_models_filter_radiation_pcb_compact():
    """Deterministic unit test for dust filter presets, occluded radiation, PCB CHT balance, and compact 2R."""
    import physics_models as pm
    k0, d0, lbl0 = pm.resolve_dust_filter(False)
    assert k0 == 0.0 and d0 == 0.0 and lbl0 is None
    k1, d1, lbl1 = pm.resolve_dust_filter("fine_nylon", opening_scale=1.5)
    assert lbl1 == "fine_nylon" and k1 > 0.0 and d1 > 0.0
    k2, d2, lbl2 = pm.resolve_dust_filter({"K": 4.0, "D": 2.0, "scale": 0.5})
    assert lbl2 == "custom" and abs(k2 - 2.0) < 1e-9 and abs(d2 - 1.0) < 1e-9

    prof = copy.deepcopy(PROFILES["atx_mesh_aircooled"])
    if not prof.get("components"):
        prof["components"] = [{"id": "vrm", "watts": 25.0, "box": [180, 200, 300, 360, 260, 330]}]
    metrics = {"Thx_gpu": 25.0, "Thx_rad": 22.0, "Tvrm": 18.0, "Tmem": 12.0, "Tcase_avg": 7.0}
    rad = pm.compute_internal_radiation(prof, metrics, n_rays=800, seed=7)
    assert rad["enabled"] and rad["assumed_emissivity"]
    vf_sum = sum(rad["view_factors"].values())
    assert 0.85 <= vf_sum <= 1.01, f"bad view-factor sum: {vf_sum}"
    assert rad["Q_rad_total_W"] > 0.0

    # Synthetic uniform field for PCB CHT conservation test
    X = np.linspace(prof["interior"]["x"][0], prof["interior"]["x"][1], 20)
    Y = np.linspace(prof["interior"]["y"][0], prof["interior"]["y"][1], 24)
    Z = np.linspace(prof["interior"]["z"][0], prof["interior"]["z"][1], 24)
    sh = (len(Z), len(Y), len(X))
    r_syn = {"T": np.full(sh, 8.0, dtype=np.float32),
             "u": [np.full(sh, 0.0, dtype=np.float32), np.full(sh, 1.0, dtype=np.float32), np.full(sh, 0.0, dtype=np.float32)]}
    pcb = pm.solve_anisotropic_pcb_cht(prof, r_syn, X, Y, Z, dx_pcb_mm=15.0)
    assert pcb["enabled"] and pcb["balance_err_pct"] < 1e-3, f"PCB energy mismatch: {pcb}"
    assert pcb["T_pcb_max_C"] > pcb["T_pcb_avg_C"] >= 8.0

    prof["components"][0].update({"r_ca": 1.2, "r_jc": 0.4, "r_jb": 0.8, "assumed": True})
    net = pm.eval_compact_thermal_network(prof, {"T_vrm": 15.0, "pcb": pcb})
    cid0 = prof["components"][0]["id"]
    assert cid0 in net and net[cid0]["T_j_2r_est_C"] > 15.0 and net[cid0]["assumed"] is True


def test_celik_gci_analytic_and_edge_cases():
    """Deterministic unit test for convergence.celik_gci on exact 2nd-order sequence and edge cases."""
    import convergence as cv
    # Exact phi(h) = 20.0 + 1.5 * h^2 on h = 1.0, 1.5, 2.25 (r = 1.5 >= 1.3)
    g = cv.celik_gci(1.0, 1.5, 2.25, 20.0 + 1.5 * 1.0**2, 20.0 + 1.5 * 1.5**2, 20.0 + 1.5 * 2.25**2)
    assert g["regime"] == "monotone_conv", g
    assert abs(g["p_obs"] - 2.0) < 0.05, g
    assert abs(g["phi_ext"] - 20.0) < 0.05, g
    assert g["gci_fine_C"] > 0.0
    # Identical values -> converged, zero GCI
    g0 = cv.celik_gci(2.5, 3.3, 4.5, 18.0, 18.0, 18.0)
    assert g0["regime"] == "converged" and g0["gci_fine_C"] == 0.0
    # Oscillatory convergence
    go = cv.celik_gci(1.0, 1.5, 2.25, 10.0, 10.5, 9.0)
    assert go["regime"] == "oscillatory_conv"


def test_parse_hwinfo_csv_steady_and_drift():
    """Deterministic unit test for HWiNFO64 CSV parser including repeated footer header and drift flag."""
    import compare_measurement as cm
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "steady.csv"
        lines = ["Date,Time,GPU Temperature [°C],CPU (Tctl/Tdie) [°C],GPU Power [W],CPU Package Power [W],Case Fan [RPM]"]
        for i in range(16):
            lines.append(f"28.12.2026,12:{i:02d}:00,{65.0 + 0.01*i:.2f},{70.0 + 0.01*i:.2f},400.0,120.0,1100")
        lines.append(lines[0])  # HWiNFO repeated footer header
        p.write_text("\n".join(lines), encoding="utf-8")
        res = cm.parse_hwinfo_csv(p, window_min=3.0, max_drift_c_per_min=0.3)
        assert res["steady"] is True and res["minutes"] >= 14.0
        assert abs(res["measured"]["gpu"] - 65.14) < 0.1 and abs(res["watts"]["gpu"] - 400.0) < 0.1
        # Air thermocouple column detection
        p2 = Path(td) / "drifting.csv"
        lines2 = ["Date,Time,GPU Temperature [°C],GPU Intake Air [°C],GPU Power [W]"]
        for i in range(16):
            lines2.append(f"28.12.2026,12:{i:02d}:00,{50.0 + 1.0*i:.2f},{30.0 + 0.02*i:.2f},300.0")
        p2.write_text("\n".join(lines2), encoding="utf-8")
        r2 = cm.parse_hwinfo_csv(p2, window_min=3.0, max_drift_c_per_min=0.3)
        assert r2["steady"] is False and r2["drift_c_per_min"] > 0.5


def test_batch_means_ci_properties():
    """Deterministic unit test for autocorrelation-aware Batch Means 95% CI & stationarity check."""
    c_const = pe.batch_means_ci([10.0] * 20)
    assert c_const["ci95"] == 0.0 and c_const["stationary"] is True
    rng = np.random.default_rng(123)
    iid = 20.0 + rng.normal(0.0, 0.4, size=64)
    c_iid = pe.batch_means_ci(iid)
    assert c_iid["stationary"] is True and c_iid["ci95"] is not None and 0.05 < c_iid["ci95"] < 0.35
    # Strongly correlated AR(1) series must have lower N_eff and wider CI than i.i.d. of same std
    ar = np.zeros(64)
    for i in range(1, 64):
        ar[i] = 0.8 * ar[i - 1] + rng.normal(0.0, 0.4)
    ar = 20.0 + (ar - ar.mean()) / ar.std(ddof=1) * iid.std(ddof=1)
    c_ar = pe.batch_means_ci(ar)
    assert c_ar["n_eff"] < c_iid["n_eff"] and c_ar["ci95"] > c_iid["ci95"], (c_iid, c_ar)
    # Linear ramp must fail stationarity check
    c_ramp = pe.batch_means_ci(np.linspace(10.0, 20.0, 20))
    assert c_ramp["stationary"] is False and c_ramp["drift"] > 4.0


def test_read_out_and_env_isolation():
    """Streaming read_out() exactness, zero os.environ mutation, and 1D-sliced probe/twoway parity."""
    nx, ny, nz = 6, 5, 4
    N = nx * ny * nz
    us, dx, ho = 40.0, 0.004, 123.4
    qa = np.linspace(0.01, 0.32, 32, dtype=np.float64)
    fields = [np.linspace(0.1 * (i + 1), 1.0 + 0.1 * i, N, dtype=np.float32) for i in range(5)]
    tr = np.zeros(50, dtype=np.float64)
    tr[0], tr[1], tr[2], tr[26] = 0.05, 0.05, 22.5, 95.0
    with tempfile.TemporaryDirectory() as td:
        fn = Path(td) / "syn.out"
        with open(fn, "wb") as f:
            f.write(struct.pack("3i", nx, ny, nz))
            f.write(struct.pack("4d", 100.0, us, dx, ho))
            f.write(qa.tobytes())
            for a in fields:
                f.write(a.tobytes())
            f.write(b"OAF3")
            f.write(tr.tobytes())
        r = pe.read_out(fn, rho=1.2)
        assert r["u"][0].shape == (nz, ny, nx)
        assert np.allclose(r["u"][0].ravel(), fields[0] * us, rtol=1e-6)
        assert np.allclose(r["p"].ravel(), fields[3] * (us * us / 3.0 * 1.2), rtol=1e-6)
        assert np.allclose(r["T"].ravel(), fields[4], rtol=1e-6)
        assert abs(r["hxT"][0] - 22.5) < 1e-9 and abs(r["hxUA"][0] - 95.0) < 1e-9

    # Ensure build_from_profile / analyze_profile accept explicit flags without mutating os.environ
    env_before = {k: os.environ.get(k) for k in ("OAF_HX_ZONES", "OAF_RAD", "OAF_PCB")}
    prof = copy.deepcopy(PROFILES["atx_mesh_aircooled"])
    c, X, Y, Z, I, F, hm, totW, ur, ud = pe.build_from_profile(prof, dx=6.0, hx_zones=3)
    assert len(hm["gpu"].get("sub_indices", [])) == 3
    sh = c.sh
    r_syn = {
        "u": [np.zeros(sh, np.float32), np.ones(sh, np.float32), np.zeros(sh, np.float32)],
        "p": np.zeros(sh, np.float32), "T": np.full(sh, 10.0, np.float32),
        "Q": np.zeros(32), "ho": totW, "dx": c.dx, "nav": 10.0,
        "vin": 0.05, "vout": 0.05, "hxT": np.full(24, 25.0), "hxUA": np.full(24, 80.0),
    }
    o = pe.analyze_profile(prof, r_syn, c, X, Y, Z, I, F, hm, totW, ur, ud, rad_on=True, pcb_on=True)
    assert o.get("radiation", {}).get("enabled") and o.get("pcb", {}).get("enabled")
    assert {k: os.environ.get(k) for k in env_before} == env_before


def test_aa_pattern_matches_two_grid_exact():
    """Single-grid AA-pattern (OAF_AA_PATTERN=1) must match two-grid (OAF_AA_PATTERN=0) on analytical ducts."""
    import accuracy_bench as ab
    p0 = ab.bench_poiseuille_wide(sec=1.5, env_extra={"OAF_AA_PATTERN": "0"})
    p1 = ab.bench_poiseuille_wide(sec=1.5, env_extra={"OAF_AA_PATTERN": "1"})
    assert abs(p1["l2_err_pct"] - p0["l2_err_pct"]) < 0.02, (p0, p1)
    t0 = ab.bench_thermal_plume_tvd(sec=2.0, env_extra={"OAF_AA_PATTERN": "0"})
    t1 = ab.bench_thermal_plume_tvd(sec=2.0, env_extra={"OAF_AA_PATTERN": "1"})
    assert t1["min_T"] >= -1e-6 and abs(t1["energy_err_pct"] - t0["energy_err_pct"]) < 0.05, (t0, t1)


def test_sealed_zero_bc_and_ntu_midpoint():
    """A fully solid-walled cavity (n_bc==0) must solve cleanly, and OAF_HX_MODEL=ntu must avoid double-counting."""
    c = pe.Case(12, 12, 12, 5e-3, us=40.0, gb=0.0, heat=1, bc=(1, 1, 1, 1, 1, 1), sponge=0)
    c.fl[0, :, :] = c.fl[-1, :, :] = c.fl[:, 0, :] = c.fl[:, -1, :] = c.fl[:, :, 0] = c.fl[:, :, -1] = 1
    with tempfile.TemporaryDirectory() as td:
        b, o_fn = Path(td) / "zero_bc.bin", Path(td) / "zero_bc.out"
        c.write(b)
        pr = subprocess.run([str(pe.GPU_EXE), str(b), str(o_fn), "50", "25", "-"], capture_output=True, text=True)
        assert pr.returncode == 0, pr.stderr

    import accuracy_bench as ab
    t_lump = ab.bench_thermal_plume_tvd(sec=2.0, env_extra={"OAF_HX_MODEL": "lumped"})
    t_ntu = ab.bench_thermal_plume_tvd(sec=2.0, env_extra={"OAF_HX_MODEL": "ntu"})
    assert t_ntu["min_T"] >= -1e-6 and abs(t_ntu["energy_err_pct"] - t_lump["energy_err_pct"]) < 0.2, (t_lump, t_ntu)



def test_modular_reexports_and_air_header_cache():
    """Verify modular studio/* split re-exports, explicit profile cooling metadata, and mtime-cached .air headers."""
    import case_io, acoustics_pq, mesh_gen, stats_trace
    required_syms = [
        "Case", "read_out", "export_air_profile", "read_air_head_cached", "invalidate_air_head_cache",
        "FAN_SIZE_PRESETS", "load_kex", "kex_for", "Kperf", "Klin", "plate_h", "build_pq_table",
        "apply_custom_fans", "calc_profile_noise", "auto_us", "detect_cooling_mode",
        "generate_display_mesh", "batch_means_ci", "_parse_les_iq", "parse_gpu_mlups",
        "build_from_profile", "analyze_profile", "simulate",
    ]
    for sym in required_syms:
        assert hasattr(pe, sym), f"Missing re-exported symbol on profile_engine: {sym}"

    for pid, prof in PROFILES.items():
        assert prof.get("cooling") in ("air", "liquid"), f"{pid} missing explicit cooling metadata"

    prof = copy.deepcopy(PROFILES["matx_compact_aio240"])
    c, X, Y, Z, I, F, hm, totW, ur, ud = pe.build_from_profile(prof, dx=6.0)
    sh = c.sh
    r_syn = {
        "u": [np.zeros(sh, np.float32), np.full(sh, 0.5, np.float32), np.zeros(sh, np.float32)],
        "p": np.zeros(sh, np.float32), "T": np.full(sh, 6.0, np.float32),
        "Q": np.zeros(32), "ho": totW, "dx": c.dx, "nav": 10.0,
        "vin": 0.04, "vout": 0.04, "hxT": np.full(24, 15.0), "hxUA": np.full(24, 70.0),
    }
    o = pe.analyze_profile(prof, r_syn, c, X, Y, Z, I, F, hm, totW, ur, ud)
    with tempfile.TemporaryDirectory() as td:
        air_p = Path(td) / "cache_test.air"
        pe.export_air_profile(air_p, "CacheTest1", prof, r_syn, c, X, Y, Z, o, ur, ud,
                              {k: v["watts"] for k, v in hm.items()}, studio_meta={"tag": "v1"})
        h1 = case_io.read_air_head_cached(air_p)
        h2 = case_io.read_air_head_cached(air_p)
        assert h1["name"] == "CacheTest1" and h2["studio_meta"]["tag"] == "v1"
        # Overwriting must invalidate / refresh header cache
        pe.export_air_profile(air_p, "CacheTest2", prof, r_syn, c, X, Y, Z, o, ur, ud,
                              {k: v["watts"] for k, v in hm.items()}, studio_meta={"tag": "v2"})
        h3 = case_io.read_air_head_cached(air_p)
        assert h3["name"] == "CacheTest2" and h3["studio_meta"]["tag"] == "v2"


def test_server_api_endpoints_and_security():
    """Verify Studio v2.1 HTTP APIs (/api/hello, /api/profiles, /api/validate, /api/delete_result, CSRF 403)."""
    import json as _json
    import threading as _th
    import urllib.error
    import urllib.request
    from http.server import ThreadingHTTPServer
    import server as sv

    srv = ThreadingHTTPServer(("127.0.0.1", 0), sv.make_handler(0))
    port = srv.server_address[1]
    srv.RequestHandlerClass = sv.make_handler(port)
    t = _th.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    base = f"http://127.0.0.1:{port}"

    def _req(path, payload=None, headers=None):
        hdrs = {"Host": f"127.0.0.1:{port}"}
        if headers:
            hdrs.update(headers)
        data = None
        if payload is not None:
            data = _json.dumps(payload).encode("utf-8")
            hdrs["Content-Type"] = "application/json"
        rq = urllib.request.Request(base + path, data=data, headers=hdrs, method="POST" if payload is not None else "GET")
        with urllib.request.urlopen(rq, timeout=10) as resp:
            return resp.status, _json.loads(resp.read().decode("utf-8"))

    tmp_air = sv.RESULTS_DIR / "_unit_test_temp_delete.air"
    try:
        code, hello = _req("/api/hello")
        assert code == 200 and hello["version"] == "2.1.0" and "grid_2mm" in hello["features"]

        code, profs = _req("/api/profiles")
        assert code == 200 and "atx_mesh_aircooled" in profs and profs["atx_mesh_aircooled"]["cooling"] == "air"

        code, job = _req("/api/job")
        assert code == 200 and isinstance(job.get("log"), list)

        code, val = _req("/api/validate", {
            "profile_id": "atx_mesh_aircooled",
            "grid": "fast",
            "custom_plates": [{"type": "plate", "x": 0, "y": 0, "z": 180, "width": 80, "length": 100, "thick": 2.8}],
        })
        assert code == 200 and val["ok"] is True and val["stl_watertight"] is True and val["fluid_cells"] > 10000

        # CSRF / cross-origin protection must reject foreign Origin with 403
        try:
            _req("/api/hello", headers={"Origin": "http://evil.example.com"})
            raise AssertionError("Expected 403 for foreign Origin")
        except urllib.error.HTTPError as he:
            assert he.code == 403

        # Delete endpoint must reject path traversal and protected showcase/ files
        for bad_id in ("../README.md", "showcase/protected.air", "not_air.txt"):
            try:
                _req("/api/delete_result", {"id": bad_id})
                raise AssertionError(f"Expected 400 for {bad_id}")
            except urllib.error.HTTPError as he:
                assert he.code == 400

        # Delete endpoint must allow deleting a direct user .air file in RESULTS_DIR
        sv.RESULTS_DIR.mkdir(parents=True, exist_ok=True)
        tmp_air.write_bytes(b"dummy")
        code, dres = _req("/api/delete_result", {"id": tmp_air.name})
        assert code == 200 and dres["ok"] is True and not tmp_air.exists()
    finally:
        tmp_air.unlink(missing_ok=True)
        srv.shutdown()
        srv.server_close()


def test_solver_cli_flags_and_streamed_simulate():
    """Verify solver --help/--config, OAF_DIAG_NOATOMIC/OAF_PACK_META equivalence, and streamed simulate()."""
    pr_h = subprocess.run([str(pe.GPU_EXE), "--help"], capture_output=True, text=True)
    assert pr_h.returncode == 0 and "OAF_DIAG_NOATOMIC" in pr_h.stdout
    pr_c = subprocess.run([str(pe.GPU_EXE), "--config"], capture_output=True, text=True)
    assert pr_c.returncode == 0 and "[OAF config]" in pr_c.stdout

    import accuracy_bench as ab
    t_dn0 = ab.bench_thermal_plume_tvd(sec=1.5, env_extra={"OAF_DIAG_NOATOMIC": "0"})
    t_dn1 = ab.bench_thermal_plume_tvd(sec=1.5, env_extra={"OAF_DIAG_NOATOMIC": "1"})
    t_pm1 = ab.bench_thermal_plume_tvd(sec=1.5, env_extra={"OAF_PACK_META": "1"})
    assert abs(t_dn1["energy_err_pct"] - t_dn0["energy_err_pct"]) < 0.05
    assert abs(t_pm1["max_grad_y_K_per_m"] - t_dn1["max_grad_y_K_per_m"]) < 1e-2

    prog_events, log_lines = [], []
    prof = PROFILES["matx_compact_aio240"]
    o, meta = pe.simulate(
        prof, dx=6.0, seconds=1.2, tag="_unit_stream", fp16=True, trace=True,
        progress_cb=lambda p, m: prog_events.append((p, m)),
        log_cb=lambda ln: log_lines.append(ln),
    )
    assert len(prog_events) >= 2 and len(log_lines) >= 2
    assert o.get("mlups", 0) > 0 and o.get("les_iq") is not None and o.get("stats_ci") is not None


if __name__ == "__main__":
    tests = [(k, v) for k, v in list(globals().items()) if k.startswith("test_")]
    if "--cpu" in sys.argv:
        tests = [t for t in tests if t[0] in CPU_TESTS]
    bad = 0
    for k, f in tests:
        try:
            f(); print(f"PASS  {k[5:].replace('_', ' ')}", flush=True)
        except Exception as e:
            bad += 1; print(f"FAIL  {k[5:].replace('_', ' ')}: {e}", flush=True)
            if not isinstance(e, AssertionError): traceback.print_exc()
    print(f"{len(tests) - bad}/{len(tests)} passed")
    sys.exit(bad > 0)
