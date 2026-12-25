# Physics model, checks and limits

All temperatures are °C above room air. Everything on this page can be reproduced with the scripts named next to it.

## Model

| Part | Treatment | File |
|---|---|---|
| Air flow | D3Q19 regularized LBM with body force, Smagorinsky LES (Cs = 0.17), half-way bounce-back walls | `solver/lbm_kernel.cl` |
| Fans | Actuator disk: quadratic P-Q curve scaled with rpm (Q ~ n, P ~ n²), rotor loss factor `kex` from the virtual test bench, swirl with a blade efficiency of 0.55 | `update_fans_gpu` |
| Filters, meshes, fins, cables | Darcy-Forchheimer resistance per axis; perforated plates after Idelchik | `studio/profile_engine.py` |
| Heat transport | Van Leer TVD finite volumes, turbulent Prandtl number 0.85, Boussinesq buoyancy | `temp_step` |
| GPU heatsink, radiator, CPU tower | One temperature per exchanger. `ua` is the conductance at the core speed `u_ref`; locally it follows (u/u_ref)^0.5, so slower fans also cool worse | `update_hx_gpu` |
| VRM, memory, chipset | Declared loss, released where air moves past the part | `components` in the profile |
| Case panels | Heat loss to the room, U = 4 W/m²K | `wall_U` |

The time step is `dx / us`. `us` is at least 40 m/s and rises automatically for fast fans, so the local lattice speed stays in the stable range.

## Checks

### Solver against known answers (`python tests/run_tests.py`)

| Case | Reference | Accepted deviation |
|---|---|---|
| Laminar channel | exact parabola | 1 % |
| Screen in a duct, K = 3 and K = 100 | K·ρu²/2 | 3 % |
| Closed diagonal wall | no flow | 0.15 m³/h |
| Fan, free delivery / loaded | catalogue curve | 3 % / 12 % of Pmax |
| Three complete PCs | heat / volume balance | 4 % / 3 % |
| Time step halved (`us` 40 → 80, 4 mm) | PSU flow / GPU & coolant | 5 % / 0.9 °C |

All 12 tests pass on NVIDIA RTX 5090 (Windows); core analytical solver tests and full-PC cross-checks also pass on AMD Radeon OpenCL iGPU (`OAF_DEVICE=AMD`, matching NVIDIA main temperatures within 0.04 °C).

The balances only show that nothing is lost inside the calculation. They are not an error against a real PC.

### Fans (`python scripts/fan_bench.py`)

`kex` is calibrated on free delivery only. The loaded points were not used for calibration. Over three fan sizes, four grids and three loads, the chamber pressure deviates from the catalogue curve by at most 6.8 % of Pmax.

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

To test the model on your PC, run each load for 15–20 minutes, change one thing (for example, turn the rear fan around), measure again, and compare with `scripts/compare_measurement.py` (see [docs/real_pc_calibration.md](./real_pc_calibration.md) for the step-by-step protocol and `--fit-ua` calibration). One operating point is used to fit the chip-to-cooler resistance; only the other points count as evidence.

## Corrections

Results published before v1.1 are superseded. The main causes were:

1. Body forces (fan thrust, porous resistance, buoyancy) were applied at about half strength.
2. On coarse grids glass, front panel and thin inner walls could be missing, and the PSU exhaust was blocked.
3. The solid desk floor (`z = 0`) previously carried an open-boundary flag (`bc4 = 1`), creating an artificial sponge layer inside the under-case desk gap that made PSU intake flow shrink on finer time steps.
4. The cooler conductance did not depend on fan speed, and heat loss through the panels was missing.
5. The former "0.3 % error" was a heat balance of one run, not a comparison with measurements.
