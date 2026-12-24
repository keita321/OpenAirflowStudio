# AGENTS.md — AI Agent Guide for OpenAirflow Studio

This repository is designed so **any AI coding agent (Claude Code, Gemini, Codex, Cursor, etc.)** can model, simulate, optimize, and generate 3D-printable airflow baffles for **any user's PC case** end-to-end.

## Architecture Overview
- `solver/`: Zero-dependency OpenCL 1.2+ GPU Thermal-Fluid LBM solver (`lbm_kernel.cl` + `pc_cfd_gpu.cpp`, D3Q19 Regularized LBM + Smagorinsky LES + actuator-disk P-Q/swirl fans + anisotropic porous media + Boussinesq buoyancy + 2nd-order Van Leer TVD energy + heat exchangers). Build with `python solver/build.py`.
- `profiles/*.json`: Complete declarative definition of a PC case (shell, openings, dust filters, solids, porous heat exchangers, fans, probes, labels, baffle modules). **No external CAD files are required** — `studio/profile_engine.py` generates both the CFD voxel domain and the 3D WebGL2 display mesh automatically from the JSON.
- `studio/profile_engine.py`: Builds CFD cases, runs the GPU solver, reports GPU heatsink, coolant / CPU cooler, GPU intake and the **air** around VRM, RAM and PCH (not sensor temperatures), plus a fan-law noise index, exports `.air` 3D fields, and generates watertight binary `.stl` baffle files.
- `studio/server.py` & `studio/ui/studio.html`: macOS-inspired 3D WebGL2 desktop GUI (up to 500k GPU particles, live X/Y/Z 3D thermal cross-section slices, instant A/B comparison, interactive baffle designer, live GPU simulation).
- `scripts/run_benchmark.py`: Headless CLI runner for automated sweeps & AI-driven optimization.
- `scripts/convergence.py`: grid / time-step dependence. `scripts/fan_bench.py`: virtual fan test bench. `scripts/compare_measurement.py`: comparison with a real PC. `tests/run_tests.py`: self-checks.
- `docs/physics_and_validation.md`: model, known uncertainty and limits. Read it before quoting a number.

## Profile fields that decide the result
- `fans[].qmax / pmax / rpm0`: catalogue values at `rpm0`. `rpm` is the operating speed. Wrong values here matter more than the grid.
- `porous_zones[].hx`: `ua` [W/K] at the core speed `u_ref` [m/s]. After creating a profile set `u_ref` once: run the baseline and scale it by `(UA_reported / ua)^2` until the solver line `hx .. UA` shows `ua`. Without `u_ref` the conductance is constant and slower fans look better than they are.
- `hx.r_junction` [K/W] (optional): chip-to-cooler resistance, only from a measurement on that PC. Never invent it.
- `components[]`: loss of VRM / memory / chipset (part of the `board` watts). `"assumed": true` marks estimates.
- `voids` must open every grille through the parts behind it. The builder prints `[profile warning]` if a vent is blocked or misplaced: fix the profile, do not ignore it.

## Coordinate Convention (All Profiles)
- Units: **millimeters (mm)** for geometry, **Watts (W)** for heat, **m³/h** for flow, **Pa** for static pressure, **ΔT (°C above ambient)** for temperatures.
- Axes:
  - `-X`: Tempered glass / left side panel (`+X`: motherboard tray / right side panel)
  - `-Y`: Front of case (`+Y`: Rear of case)
  - `+Z`: Up (`Z = 0` is desk surface; `Z = desk_gap` is case bottom)

## Agent Workflow: Optimize Any User's PC
1. **Create Profile (`profiles/<user_pc>.json`)**:
   - Start from the closest template (`profiles/frame4500x_rtx5090_aio360.json`, `profiles/atx_mesh_aircooled.json`, or `profiles/matx_compact_aio240.json`).
   - Adjust `interior`, `openings`, `solids`, `porous_zones` (GPU/AIO/air cooler), `fans`, and `probes` to match the user's case specs, photos, or measurements.
2. **Baseline Verification (`dx=4.0` mm; 5 mm is only a rough look)**:
   - Run: `python scripts/run_benchmark.py --profile profiles/<user_pc>.json --dx 4.0 --seconds 10 --tag baseline`
   - There must be no `[profile warning]`. Heat and volume balance within about 3 % and plausible fan flows (`Q_*`) are necessary, but they do not prove accuracy.
   - Run `python scripts/convergence.py --profile profiles/<user_pc>.json --dx 4,3,2.5` once and quote the differences as uncertainty.
3. **Systematic Optimization**:
   - Phase A: Test reversible fan directions (`--flip rear`, `--rpm cover_f=0,cover_r=0`, etc.).
   - Phase B: Diagnose hot recirculation pockets (especially GPU glass-side & MB-side gaps) and add 3D-printable `baffle_modules` (horizontal skirts, seal lips, curved exhaust ducts).
   - Phase C: Optimize RPM balance to minimize total noise (`noise_db`) while keeping all component temperatures below baseline.
4. **Fine Verification (`dx=2.5` mm) & STL Export**:
   - Re-run baseline and top candidate at `--dx 2.5` and save `.air` files into `results/` so the user can inspect A/B differences visually in Airflow Studio (`python studio/server.py`).
   - Export watertight 3D-printable STLs with the STL button in the app (`/api/export_stl`), split for standard 220×220mm build plates (recommend PETG/ABS/ASA filament).

## Reporting rules
- Call results "calculated", never "measured". Do not call the heat balance an error or an accuracy.
- Differences below about 1.5 °C (GPU, coolant) or 3 °C (air at VRM / memory) are not a ranking.
- Change one thing at a time, so the effect of fan direction, rpm and baffles can be told apart.
