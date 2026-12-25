# Physics model, checks and limits

All temperatures are °C above room air. Everything on this page can be reproduced with the scripts named next to it.

## Model

| Part | Treatment | File |
|---|---|---|
| Air flow | D3Q19 Hybrid Regularized-TRT (`Λ = 3/16` in viscous/laminar regime, smooth blend to Regularized LBM in high-Re air) + dimensionless $y^+$ Van Driest wall-damped Smagorinsky LES ($C_s = 0.17$, $A^+ = 26$), half-way bounce-back walls | `solver/lbm_kernel.cl` |
| Fans | Actuator disk: quadratic P-Q curve scaled with rpm (Q ~ n, P ~ n²), bench-calibrated rotor loss factor `kex` (thickness-adapted), Rankine-core swirl (blade efficiency 0.55), shell-safe masking | `update_fans_gpu`, `studio/profile_engine.py` |
| Filters, meshes, fins, cables | 3-axis anisotropic Darcy-Forchheimer resistance (`L` scalar, 3-axis vector, or auto box span); perforated plates after Idelchik | `studio/profile_engine.py` |
| Heat transport | Mass-flux-consistent 3rd-order Koren TVD finite volumes (`msub=2`, positivity guard), turbulent Prandtl number 0.85, Boussinesq buoyancy | `temp_step` |
| GPU heatsink, radiator, CPU tower | Semi-implicit backward-Euler lumped exchanger (up to 24 HX slots). `ua` is the conductance at core speed `u_ref`; locally scales as `(u/u_ref)^0.5` | `update_hx_gpu`, `temp_step` |
| VRM, memory, chipset | Declared loss, released where air moves past the part | `components` in the profile |
| Case panels | Heat loss to the room, U = 4 W/m²K | `wall_U` |
| 3D-printable baffles | Unified Catmull-Rom spline & 3-axis Euler geometry for CFD voxelizer, WebGL2 preview, and 2-manifold (`non_manifold=0`) split STL kits | `studio/stl_builder.py` |

The time step is `dx / us`. `us` is at least 40 m/s and rises automatically for fast fans, so the local lattice speed stays in the stable range.

## Checks

### Solver & geometry against known answers (`python tests/run_tests.py`)

| Case | Reference | Accepted deviation |
|---|---|---|
| Laminar channel | exact Poiseuille parabola | 1 % |
| Screen in a duct, K = 3 and K = 100 | `K·ρu²/2` | 3 % |
| Closed diagonal wall | zero leakage | 0.15 m³/h |
| Plug-flow duct thermal calorimetry & HX | exact `W/(ṁ·cp)` & `W/UA` | 2.5 % / 0.05 K |
| Fan, free delivery / loaded | catalogue curve | 3 % / 12 % of Pmax |
| Zero-hub fan swirl stability | Rankine core (no `1/r` blowup) | finite & positive Q |
| Flush wall-mounted fans & Z-origin invariance | 0 erased filter cells & exact grid invariance | exact |
| 2-manifold printable STLs (`x/y/z` extrude, splits, M4 flange) | `non_manifold = 0`, `bad_winding = 0`, `<=210mm` | exact |
| Three complete PCs | heat / volume balance | 4 % / 3 % (observed ~1 %) |
| Time step halved (`us` 40 → 80, 4 mm) | PSU flow / GPU & coolant | 5 % / 0.9 °C |
| Narrow 8-cell channel TRT (`us` 15 vs 45) & wall-damped LES (`Cs=0.17`) | exact Poiseuille & viscosity-independent wall placement | L2 < 0.5 % / drift < 0.2 % / LES < 0.8 % (observed `0.0056%` / `0.008%` / `0.386%`) |
| Sharp step-heated thermal plume (Koren 3rd-order TVD) | monotone `min(T) >= 0`, front sharpness > 850 K/m, calorimetry | `min_T = 0.0`, `911.8 K/m` (+11.5 % vs Van Leer), `1.27 %` |

All **20/20 tests** pass on NVIDIA RTX 5090 (Windows); core analytical fluid + thermal calorimetry tests also pass on AMD Radeon OpenCL iGPU (`OAF_DEVICE=AMD`). Reproduce the v1.2 → v1.3 accuracy comparison with `python scripts/accuracy_bench.py`.

The balances only show that nothing is lost inside the calculation. They are not an error against a real PC.

### Fans (`python scripts/fan_bench.py`)

`kex` is calibrated on free delivery only. The loaded points were not used for calibration. Over three fan sizes, four grids and three loads (36 points), the chamber pressure deviates from the catalogue curve by at most **6.8 % of Pmax**.

### Grid, time step, room size (`python scripts/convergence.py`)

Difference from the 2.5 mm result, 10 s simulated:

| Case | dx | GPU intake | GPU fins | Coolant / CPU tower | Air at VRM | Air at memory |
|---|---:|---:|---:|---:|---:|---:|
| FRAME 4500X, 360 mm AIO | 5 mm | +4.0 | +4.4 | +0.8 | -4.1 | +3.5 |
| | 4 mm | -0.3 | +0.5 | +0.1 | +2.4 | -1.3 |
| | 3 mm | -1.2 | -0.9 | -0.1 | -1.4 | -3.2 |
| ATX mesh, air cooled | 5 mm | +1.6 | +1.9 | +3.1 | +3.3 | +4.3 |
| | 4 mm | +0.9 | +1.1 | +0.7 | +1.3 | +2.7 |
| | 3 mm | -0.1 | -0.1 | +1.3 | +0.7 | +2.2 |
| mATX, 240 mm AIO | 5 mm | +0.9 | +2.4 | +1.0 | -1.7 | +1.2 |
| | 4 mm | +1.1 | +1.5 | +0.5 | -0.7 | +0.5 |
| | 3 mm | +0.8 | +1.2 | +0.1 | -1.7 | -0.9 |

Other settings, FRAME 4500X at 4 mm:

| Change | GPU intake | GPU fins | Coolant |
|---|---:|---:|---:|
| time step halved (`us` 40 → 80, `bc4=0`) | +0.5 | +0.6 | +0.2 |
| time step refined further (`us` 80 → 120) | -0.0 | -0.2 | +0.2 |
| room margin 60 → 200 mm | +0.7 | +0.8 | +0.7 |
| simulated time 10 → 40 s | -0.2 | -0.2 | -0.0 |

Working rule for 4 mm and finer: **about ±1.5 °C for GPU intake, GPU fins and coolant, about ±3 °C for the air around VRM and memory.** Do not rank two designs whose difference is smaller than that. 5 mm is too coarse for final numbers.

## What is not validated

- **There is no validation against a steady measurement of a real PC yet.** The numerical uncertainty above does not include errors in the inputs: fan curves, filter resistance, `ua`, heat loads, gaps and cable routing.
- `ua` of the coolers is an estimate. An error in `ua` shifts the fin and coolant temperature by W/ua, but hardly changes the air flow.
- VRM, memory and chipset values are **air temperatures around the part**, not the temperature a sensor reports.
- Not modelled: radiation between parts, the inside of the PSU and of drives, heat conduction through the motherboard, pump and coolant dynamics.
- The noise figure is a fan-law index (50·log10 of rpm), not an acoustic calculation.

To test the model on your PC, run each load for 15–20 minutes, change one thing (for example, turn the rear fan around), measure again, and compare with `scripts/compare_measurement.py` (see [docs/real_pc_calibration.md](./real_pc_calibration.md) for the step-by-step protocol and `--fit-ua` calibration).

## Release Corrections

- **v1.3**:
  1. Upgraded `lbm_step` to **Hybrid Regularized-TRT (`Λ = 3/16`)**: eliminates viscosity-dependent bounce-back wall-slip error in narrow channels/heatsink gaps (8-cell channel L2 error `4.71% → 0.0056%`, viscosity drift `4.96% → 0.008%`) while smoothly blending to oscillation-free Regularized LBM in high-Re turbulent fan/baffle regions.
  2. Added **dimensionless $y^+$ Van Driest wall damping ($A^+ = 26$)** packed into unused bits `20..22` of `lm[c]` (zero extra VRAM), cutting spurious near-wall Smagorinsky drag by 3.4× (`1.30% → 0.386%`) while preserving full LES stability at turbulent wall impingement corners.
  3. Upgraded `temp_step` from 2nd-order Van Leer to **3rd-order Koren TVD** (`(-a + 5b + 2c)/6` limited strictly within the Sweby TVD region), sharpening thermal plume fronts by `+11.5%` (`817 → 912 K/m`) with zero undershoot (`min_T = 0.0`).
  4. Added `scripts/accuracy_bench.py` and expanded `tests/run_tests.py` to **20/20 tests**.
- **v1.2**:
  1. Protected case shell openings (`~c.shell`) during fan voxelization so flush-mounted case fans never erase dust-filter / grille resistance.
  2. Made `desk_gap` honor arbitrary profile Z-origins (`z_desk = iz0 - desk_gap`).
  3. Upgraded `temp_step` to mass-flux-consistent Van Leer TVD (`msub=2`), explicit positivity guard, and unconditionally-stable semi-implicit backward-Euler HX/wall exchange (reducing full-PC heat balance error to ~1 %) plus Rankine-core swirl protection (`hub=0` safe) and `HX_MAX=24` slots.
  4. Unified baffle voxelization, WebGL2 preview, and 2-manifold (`non_manifold=0`) printable STL kit export (`poly_extrude_x/y/z`, L-flanges, 105mm M4 fan-mount holes, `Z=0` flat orientation, `<=210mm` lap-joint splitting) in `studio/stl_builder.py`.
  5. Completed the interactive 3-axis custom plate UI, air/liquid adaptive labels, per-fan flow telemetry, `scripts/validate_profile.py --calibrate-uref --write`, CSRF/input hardening, and eliminated unused `A5` VRAM/disk I/O.
- **v1.1**: Fixed half-strength body forces, coarse-grid wall/vent gaps, bottom `bc4=0` desk sponge, velocity-dependent `UA`, panel heat loss, and multi-GPU `OAF_DEVICE` selection.
