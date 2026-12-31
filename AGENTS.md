# AGENTS.md — AI Agent Guide for OpenAirflow Studio

This repository is designed so **any AI coding agent (Claude Code, Gemini, Codex, Cursor, etc.)** can model, simulate, optimize, and generate 3D-printable airflow baffles for **any user's PC case** end-to-end.

## Architecture Overview
- `solver/`: Zero-dependency OpenCL 1.2+ GPU Thermal-Fluid LBM solver (`lbm_kernel.cl` + modular `pc_cfd_gpu.cpp` + runtime loader `cl_min.h`): D3Q19 Hybrid Regularized-TRT (`Λ = 3/16`) + **Vreman (2004) SGS LES** default (`OAF_SGS=vreman|smag|wale`) + **Single-Grid AA-Pattern** (`OAF_AA_PATTERN=1`, `-50%` pop VRAM, `6,063.5 MLUPS` FP32 / `9,540.1 MLUPS` Shifted-FP16 on RTX 5090 per `runs/final_v21_accuracy_bench.json`, with auto `cl_khr_fp16`) + 9-knot Fritsch-Carlson P-Q / Rankine-core swirl fans + 3-axis anisotropic porous media + Boussinesq buoyancy + mass-consistent 3rd-order Koren TVD energy + 32-chunk parallel semi-implicit heat exchangers (`OAF_HX_FAST=1`, up to 24 HX slots) + lock-free diagnostics (`OAF_DIAG_NOATOMIC=1`). Inspect all runtime flags via `pc_cfd_gpu --help`. Build with `python solver/build.py` (`pip install ziglang` provides a C++17 compiler automatically if none is installed).
- `profiles/*.json`: Complete declarative definition of a PC case (`cooling`, shell, openings, dust filters, solids, voids, porous heat exchangers, fans, probes, labels, baffle modules). **No external CAD files are required** — `studio/profile_engine.py` generates both the CFD voxel domain and the 3D WebGL2 display mesh automatically from the JSON.
- `studio/`: Modular Python simulation & geometry engine:
  - `profile_engine.py`: Unified facade (100% symbol re-export compatible) for 1D/sub-box-accelerated CFD voxelization (`build_from_profile`, `3.4–5.2×` faster), thermal/acoustic analysis (`analyze_profile`), and thread-safe CLI/GUI solver execution (`simulate`).
  - `case_io.py` (binary `Case`, streaming `read_out`, `.air` export & mtime-cached `read_air_head_cached`), `acoustics_pq.py` (9-knot PCHIP P-Q, rotor `kex`, 5th-power acoustic law), `mesh_gen.py` (procedural 3D WebGL2 meshes), `stats_trace.py` (autocorrelation-aware Batch Means `±95%CI`, stationarity, `LES-IQ`, CSR trace probes).
  - `physics_models.py`: Dust-filter presets (`steel_mesh`, `magnetic_pvc`, `fine_nylon`, `foam`, custom `K,D`), opt-in occluded internal radiation (`OAF_RAD=1`), vectorized anisotropic 2D motherboard PCB conduction (`OAF_PCB=1`, `26×` faster), optional 2-way coupling (`OAF_COUPLING=twoway`), and user-supplied compact `R_ca`/`2R` networks.
  - `stl_builder.py`: Single-source-of-truth geometry builder for CFD baffle voxelization, WebGL2 preview meshes, `audit_stl_watertight`, and guaranteed **2-manifold watertight binary `.stl` kits** (`box` with L-flanges, 3-axis Euler `plate`, `poly_extrude_x/y/z` Catmull-Rom curves, `fan_flange` with M4 holes, `Z=0` flat orientation, `<=210×210mm` stepped lap-joint splitting).
  - `server.py` & `ui/studio.html` (v2.1): Zero-dependency 3D WebGL2 desktop GUI (`4 / 3 / 2.5 / 2.0 mm` grid presets, up to 500k GPU particles, X/Y/Z thermal slices, uncertainty-aware A/B comparison HUD with `計算値` badge, Batch Means `±95%CI` & `LES-IQ`, live solver log tail, `/api/validate` sealing & 2-manifold STL check, interactive fan & freeform baffle designers, and one-click STL kit export).
- `scripts/` & `tests/`:
  - `validate_profile.py` (sealing, vent reachability, 2-manifold STL audit, `--calibrate-uref --write`), `run_benchmark.py` (headless CLI runner), `auto_optimize.py` (FP16 screening -> FP32 Pareto optimizer), `accuracy_bench.py` (analytical Poiseuille/TRT/LES/Koren-TVD + MLUPS/GB/s), `convergence.py` (Celik 2008 `r >= 1.3` GCI + Batch Means 95%CI + LES-IQ), `sensitivity.py` (OAT & Morris `r >= 3` screening), `fan_bench.py` (36-point virtual fan test bench), `compare_measurement.py` (HWiNFO64 CSV parser, air thermocouple channels, `--fit-ua` & LOO-CV).
  - `tests/run_tests.py`: **33 automated self-checks** (`--cpu` runs 17 geometry/STL/physics/API checks without a GPU).
- `docs/physics_and_validation.md` & `docs/real_pc_calibration.md`: model equations, verified GCI/AB tables, known uncertainty, and real-PC measurement protocol. Read before quoting numbers.

## Profile fields that decide the result
- `fans[].qmax / pmax / rpm0` (plus optional `pq_curve` / `pq_norm`): catalogue values at `rpm0`. `rpm` is operating speed. Flush panel fans (`center = panel ± thick/2`) automatically preserve `c.shell` grille/filter resistance. Use `"clear_through": 8..18` on shrouded internal fans (GPU shroud / PSU housing) so the bore opens cleanly into the internal chamber without cutting `c.shell`.
- `porous_zones[]`: `L` accepts `[Lx, Ly, Lz]` in meters, a scalar, or `"auto"`. For `hx`, `ua` [W/K] is conductance at core speed `u_ref` [m/s] along through-flow normal axes (`OAF_HX_MODE=normal`). Run `python scripts/validate_profile.py --profile profiles/<user_pc>.json --calibrate-uref --write` once after creating a profile to set `u_ref` automatically.
- `hx.r_junction` [K/W] (optional): chip-to-cooler resistance, **only** from a measurement on that PC. Never invent it.
- `components[]`: loss of VRM / memory / chipset / M.2 (part of `board` watts; up to 24 total heat exchangers supported). `"assumed": true` marks estimates.
- `voids` must open every grille through internal solid parts behind it. Fix any `[profile warning]` reported by `validate_profile.py`.

## Coordinate Convention (All Profiles)
- Units: **millimeters (mm)** for geometry, **Watts (W)** for heat, **m³/h** for flow, **Pa** for static pressure, **ΔT (°C above ambient)** for temperatures.
- Axes: `-X` Tempered glass / left panel (`+X` motherboard tray / right panel), `-Y` Front (`+Y` Rear), `+Z` Up (desk plane placed automatically at `interior.z[0] - desk_gap`).

## Agent Workflow: Optimize Any User's PC
1. **Create & Validate Profile (`profiles/<user_pc>.json`)**:
   - Start from the closest template (`profiles/frame4500x_rtx5090_aio360.json`, `profiles/atx_mesh_aircooled.json`, or `profiles/matx_compact_aio240.json`).
   - Run `python scripts/validate_profile.py --profile profiles/<user_pc>.json --calibrate-uref --write`.
2. **Baseline & Grid Uncertainty (`dx=4.0` mm; 5 mm is only a rough look)**:
   - Run `python scripts/run_benchmark.py --profile profiles/<user_pc>.json --dx 4.0 --seconds 10 --tag baseline`.
   - Run `python scripts/convergence.py --profile profiles/<user_pc>.json --dx 4.5,3.3,2.5` once and quote GCI + Batch Means `±95%CI` as uncertainty.
3. **Systematic Optimization (one change at a time, or automated Pareto search)**:
   - Phase A: Test reversible fan directions (`--flip rear`, `--rpm cover_f=0,cover_r=0`; individual fan IDs override group names) or run `python scripts/auto_optimize.py`.
   - Phase B: Diagnose hot recirculation pockets and add 3D-printable `baffle_modules` (`box`, `plate`, `poly_extrude_x/y/z`, `fan_flange`).
   - Phase C: Optimize RPM balance to minimize `noise_db` while keeping component temperatures below baseline.
4. **Fine Verification (`dx=2.5` or `2.0` mm) & Printable STL Kit Export**:
   - Re-run baseline and top candidate at `--dx 2.5` (or `2.0`) and save `.air` files into `results/` for A/B inspection in `python studio/server.py`.
   - Export 2-manifold, `Z=0` bed-oriented, `<=210×210mm` split STLs via `/api/export_stl` or `stl_builder.export_printable_stl_kit` (recommend PETG/ABS/ASA filament).

## Reporting rules
- Call results "calculated" (**計算値**), never "measured" (**実測**). Do not call heat/volume balance an accuracy error.
- Differences below about **±1.5 °C** (GPU, coolant) or **±3.0 °C** (air at VRM / memory) are not a ranking.
- Change one thing at a time, so the effect of fan direction, rpm and baffles can be told apart.
