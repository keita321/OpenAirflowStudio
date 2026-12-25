# AGENTS.md — AI Agent Guide for OpenAirflow Studio

This repository is designed so **any AI coding agent (Claude Code, Gemini, Codex, Cursor, etc.)** can model, simulate, optimize, and generate 3D-printable airflow baffles for **any user's PC case** end-to-end.

## Architecture Overview
- `solver/`: Zero-dependency OpenCL 1.2+ GPU Thermal-Fluid LBM solver (`lbm_kernel.cl` + `pc_cfd_gpu.cpp`, D3Q19 Regularized LBM + Smagorinsky LES + actuator-disk P-Q/Rankine-core swirl fans + 3-axis anisotropic porous media + Boussinesq buoyancy + mass-consistent 2nd-order Van Leer TVD energy + semi-implicit velocity-dependent heat exchangers, up to 24 HX slots). Build with `python solver/build.py` (if no system C++ compiler is installed, `pip install ziglang` provides one automatically).
- `profiles/*.json`: Complete declarative definition of a PC case (shell, openings, dust filters, solids, voids, porous heat exchangers, fans, probes, labels, baffle modules). **No external CAD files are required** — `studio/profile_engine.py` generates both the CFD voxel domain and the 3D WebGL2 display mesh automatically from the JSON.
- `studio/profile_engine.py`: Builds CFD cases (protecting `c.shell` filters even for flush-mounted fans, supporting any Z-origin with `desk_gap`), runs the GPU solver, reports GPU heatsink, coolant / CPU cooler, GPU intake and the **air** around VRM, RAM and PCH (not sensor temperatures), plus a fan-law noise index, and exports `.air` 3D fields.
- `studio/stl_builder.py`: Unified single-source-of-truth geometry builder for CFD baffle voxelization, WebGL2 preview meshes, and guaranteed **2-manifold watertight binary `.stl` kits** (`box` with integral L-flanges, `plate` with full 3-axis Euler rotation, `poly_extrude_x/y/z` smooth Catmull-Rom curves, `fan_flange` with M4 screw holes, `Z=0` flat orientation, and automatic `<=210×210mm` stepped lap-joint splitting).
- `studio/server.py` & `studio/ui/studio.html`: 3D WebGL2 desktop GUI (up to 500k GPU particles, X/Y/Z thermal cross-section slices, instant A/B comparison, interactive 3-axis custom plate designer, per-fan flow telemetry, and one-click printable STL kit export).
- `scripts/validate_profile.py`: One-command profile validator (sealing, vent reachability, 2-manifold STL audit) and automatic `hx.u_ref` GPU calibrator (`--calibrate-uref --write`).
- `scripts/run_benchmark.py`: Headless CLI runner for automated sweeps & AI-driven optimization.
- `scripts/convergence.py`: grid / time-step dependence. `scripts/fan_bench.py`: virtual fan test bench. `scripts/compare_measurement.py`: comparison & `--fit-ua` calibration against a real PC. `tests/run_tests.py`: 18 automated self-checks.
- `docs/physics_and_validation.md`: model, known uncertainty and limits. Read it before quoting a number.

## Profile fields that decide the result
- `fans[].qmax / pmax / rpm0`: catalogue values at `rpm0`. `rpm` is the operating speed. Fans mounted flush against case panels (`center = panel ± thick/2`) automatically preserve `c.shell` grille/filter resistance. Use `"clear_through": 8..18` on shrouded internal fans (GPU shroud / PSU housing) so the bore opens cleanly into the internal chamber without cutting `c.shell`.
- `porous_zones[]`: `L` accepts `[Lx, Ly, Lz]` in meters, a scalar, or `"auto"` (uses exact box dimensions). For `hx`, `ua` [W/K] is the conductance at core speed `u_ref` [m/s]. After creating a profile, run `python scripts/validate_profile.py --profile profiles/<user_pc>.json --calibrate-uref --write` once to set `u_ref` automatically.
- `hx.r_junction` [K/W] (optional): chip-to-cooler resistance, only from a measurement on that PC. Never invent it.
- `components[]`: loss of VRM / memory / chipset / M.2 (part of `board` watts; up to 24 total heat exchangers supported). `"assumed": true` marks estimates.
- `voids` must open every grille through internal solid parts behind it. Fix any `[profile warning]` reported by `validate_profile.py`.

## Coordinate Convention (All Profiles)
- Units: **millimeters (mm)** for geometry, **Watts (W)** for heat, **m³/h** for flow, **Pa** for static pressure, **ΔT (°C above ambient)** for temperatures.
- Axes:
  - `-X`: Tempered glass / left side panel (`+X`: motherboard tray / right side panel)
  - `-Y`: Front of case (`+Y`: Rear of case)
  - `+Z`: Up (the desk plane is placed automatically at `interior.z[0] - desk_gap`, so `interior.z[0]` can start at `desk_gap` or `0`)

## Agent Workflow: Optimize Any User's PC
1. **Create & Validate Profile (`profiles/<user_pc>.json`)**:
   - Start from the closest template (`profiles/frame4500x_rtx5090_aio360.json`, `profiles/atx_mesh_aircooled.json`, or `profiles/matx_compact_aio240.json`).
   - Run `python scripts/validate_profile.py --profile profiles/<user_pc>.json --calibrate-uref --write` to verify sealing, openings, 2-manifold baffles, and auto-calibrate `hx.u_ref`.
2. **Baseline Verification (`dx=4.0` mm; 5 mm is only a rough look)**:
   - Run: `python scripts/run_benchmark.py --profile profiles/<user_pc>.json --dx 4.0 --seconds 10 --tag baseline`
   - Run `python scripts/convergence.py --profile profiles/<user_pc>.json --dx 4,3,2.5` once and quote the differences as uncertainty.
3. **Systematic Optimization**:
   - Phase A: Test reversible fan directions (`--flip rear`, `--rpm cover_f=0,cover_r=0`, etc.; individual fan IDs override group names).
   - Phase B: Diagnose hot recirculation pockets and add 3D-printable `baffle_modules` (`box` with `flange`, `plate`, `poly_extrude_x/y/z`, `fan_flange` with M4 holes).
   - Phase C: Optimize RPM balance to minimize `noise_db` while keeping component temperatures below baseline.
4. **Fine Verification (`dx=2.5` mm) & Printable STL Kit Export**:
   - Re-run baseline and top candidate at `--dx 2.5` and save `.air` files into `results/` for A/B inspection in `python studio/server.py`.
   - Export 2-manifold, `Z=0` bed-oriented, `<=210×210mm` split STLs via the GUI STL button (`/api/export_stl`) or `stl_builder.export_printable_stl_kit` (recommend PETG/ABS/ASA filament).

## Reporting rules
- Call results "calculated", never "measured". Do not call the heat balance an error or an accuracy.
- Differences below about 1.5 °C (GPU, coolant) or 3 °C (air at VRM / memory) are not a ranking.
- Change one thing at a time, so the effect of fan direction, rpm and baffles can be told apart.
