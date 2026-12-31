# Physics model, checks and limits

All temperatures are °C above room air. Everything on this page can be reproduced with the scripts named next to it.

## Model

| Part | Treatment | File |
|---|---|---|
| Air flow | D3Q19 Hybrid Regularized-TRT (`Λ = 3/16` in viscous/laminar regime, smooth blend to Regularized LBM in high-Re air) + **Vreman (2004) SGS LES** default (`OAF_SGS=vreman\|smag\|wale`, `OAF_TRT_MODE=0\|1\|2`; Smagorinsky + 3D-EDT Van Driest remains selectable), half-way bounce-back walls, optional Shifted-FP16 (`df = f - wt`) storage (`OAF_FP16=1` / `--fp16`) | `solver/lbm_kernel.cl` |
| Fans | Actuator disk: quadratic or 9-knot Fritsch-Carlson P-Q curve scaled with rpm (Q ~ n, P ~ n²), bench-calibrated rotor loss factor `kex` (thickness-adapted), Rankine-core swirl (blade efficiency 0.55), shell-safe masking | `update_fans_gpu`, `studio/profile_engine.py` |
| Filters, meshes, fins, cables | 3-axis anisotropic Darcy-Forchheimer resistance (`L` scalar, 3-axis vector, or auto box span); perforated plates after Idelchik; `dust_filter` presets (`steel_mesh`, `magnetic_pvc`, `fine_nylon`, `foam`, or custom `K,D` + `filter_scale`) | `studio/profile_engine.py`, `studio/physics_models.py` |
| Heat transport | Mass-flux-consistent 3rd-order Koren TVD finite volumes (`msub=2`, positivity guard), turbulent Prandtl number 0.85, Boussinesq buoyancy | `temp_step` |
| GPU heatsink, radiator, CPU tower | Semi-implicit backward-Euler lumped exchanger (up to 24 HX slots). `ua` is the conductance at core speed `u_ref`; locally scales as `(|u_n|/u_ref)^m` using **through-flow normal axes** (`OAF_HX_MODE=normal` default; `iso` selectable), per-HX `m` (`0.5` default) + uniformity/spread diagnostics | `update_hx_gpu`, `temp_step` |
| Radiation & PCB (opt-in) | `OAF_RAD=1`: linearized GPU backplate radiation with occluded Monte Carlo view factors (assumed emissivities). `OAF_PCB=1`: steady-state anisotropic 2D PCB conduction (`k_xy=30`, `k_z=0.5 W/mK`, `t=1.6 mm` default, assumed) coupled to local LBM air temperature and `h(u)`. Compact `R_ca` / 2-resistor only when user-provided | `studio/physics_models.py` |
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
| Narrow 8-cell channel TRT (`us` 15 vs 45) & wall-damped LES (`Cs=0.17`) | exact Poiseuille & viscosity-independent wall placement | L2 < 0.5 % / drift < 0.2 % / LES < 0.8 % (observed `0.0056%` / `0.0105%` / `0.3663%`) |
| Sharp step-heated thermal plume (Koren 3rd-order TVD) | monotone `min(T) >= 0`, front sharpness > 850 K/m, calorimetry | `min_T = 0.0`, `2,143.5 K/m` (+135 % sharper via symmetric pair-moment cancellation fix), `1.2796 %` |

All **33/33 tests** pass on NVIDIA RTX 5090 (Windows), including single-grid AA-pattern equivalence, `n_bc == 0` sealed-cavity safety, streaming `read_out()`, `os.environ` isolation, and deterministic physics/GCI/HWiNFO/Batch-Means unit checks; core analytical fluid + thermal calorimetry tests also pass on AMD Radeon OpenCL iGPU (`OAF_DEVICE=AMD`). Reproduce the analytical accuracy suite with `python scripts/accuracy_bench.py`.

### Precision modes: FP32 (default) vs Shifted-FP16 (`--fp16` / `OAF_FP16=1`)

In Shifted-FP16 mode, only the non-equilibrium deviation `df_i = f_i - w_i` is stored in IEEE-754 `half` (`vload_half`/`vstore_half`), while all collision, moment, LES, porous, fan, and thermal calculations run in full FP32. On real turbulent PC cases (`atx_mesh_aircooled.json`, `dx=4mm`), Shifted-FP16 cuts population VRAM in half and runs **~2.0× faster** with heat-exchanger temperature differences of only `0.15–0.31 °C` (well inside the ±1.5 °C grid uncertainty). Because very-low-Re laminar acceleration (`bench_poiseuille_wide`) can stall below FP16 ULP, **FP32 remains the default** and `--fp16` is opt-in for turbulent design sweeps and ultra-fine grids.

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

### Phase 4 Celik et al. (2008) `r >= 1.3` GCI, Batch Means 95%CI, and LES-IQ (`dx = 4.5, 3.3, 2.5 mm`, 10 s, FP32)

All three profiles satisfy `r21 = 1.32 >= 1.3` and `r32 = 1.36 >= 1.3`. Batch Means 95%CI separates turbulent sampling noise from grid discretization error (`GCI_C`).

| Case | LES-IQ `iq_mean / iq_p10` | `nu_t/nu` mean / p90 | `Thx_gpu` GCI / ±95%CI | `Tin_gpu` GCI / ±95%CI | `Thx_rad` GCI / ±95%CI | `Tcase_avg` GCI / ±95%CI | Dominant |
|---|---:|---:|---:|---:|---:|---:|---|
| mATX, 240 mm AIO | `0.943 / 0.924` | `0.51 / 1.54` | `1.72 / ±0.21 °C` | `2.97 / ±0.13 °C` | `1.45 / ±0.12 °C` | `0.16 / ±0.08 °C` | grid |
| ATX mesh, air cooled | `0.939 / 0.916` | `0.74 / 2.12` | `0.81 / ±0.12 °C` | `0.57 / ±0.17 °C` | `0.13 / ±0.18 °C` | `0.07 / ±0.02 °C` | grid (`Thx_rad`: comparable, `Tmem`: sampling `±0.82`) |
| FRAME 4500X, 360 mm AIO | `0.942 / 0.920` | `0.60 / 1.86` | `1.67 / ±0.17 °C` | `2.87 / ±0.24 °C` | `0.07 / ±0.17 °C` | `0.66 / ±0.18 °C` | grid (`Thx_rad`: sampling) |

> Note: Small air probes in dead/recirculation corners (`Tvrm` / `Tmem` on FRAME 4500X and mATX) show large oscillatory grid sensitivity (`GCI` > 10 °C) even though sampling noise is only `±0.3–1.1 °C`. Treat localized air probe deltas cautiously until compared directly against thermocouple data.

### Phase 5 Independent AB Comparisons (opt-in flags; all Phase 3/4 defaults preserved)

| Flag (opt-in vs default) | Analytical / `fan_bench` (dx=4) | 3-PC delta (`dx=4.0 mm`, 10 s, calculated) | Decision |
|---|---|---|---|
| `OAF_GRAD_MODE=wall2` vs `central` | `poiseuille_wide` `0.0137%`, `wall_les_damping` `0.3634%` (identical) | `±0.05–0.23 °C` (`Thx_gpu`/`Tin_gpu`/`Thx_rad`), MLUPS `+0.4–0.7%` | keep `central` default |
| `OAF_FAN_CORE_MODE=phys` vs `cell` | `fan_bench` worst `6.11%` (vs `6.08%`) | `±0.01–0.16 °C`, MLUPS `+0.5–0.9%` | keep `cell` default |
| `OAF_FAN_LOAD=radial` vs `uniform` | `fan_bench` worst `7.28%` (vs `6.08%`, +1.2% worse) | `frame4500x`: `Thx_gpu -1.11`, `Tvrm -3.36 °C`; `matx`: `Tvrm -1.41 °C` | keep `uniform` default |
| `OAF_HX_MODEL=ntu` vs `lumped` | `plume` energy err `1.2782%` (vs `1.2796%`) | Fixed midpoint Kays-London relation `2·C_air·tanh(NTU/2)` removes `T_avg`/`T_in` double-counting (`runs/ab_aa_3pc.json`: `atx` `Thx_gpu 23.55 °C` [+1.8 °C], `UA_gpu 60.3 W/K`, `Thx_rad 24.32 °C` [+0.2 °C], `heat_err 1.5%`) | keep `lumped` default (opt-in corrected) |
| `OAF_HX_ZONES=3` vs `1` | Verified on `atx` (`runs/ab_aa_3pc.json`, after fixing `hx_zones` propagation; earlier `runs/ab_phase5.json` ran with `zones=1`) | `atx`: `Thx_gpu 25.17 °C` (`min 13.37 / max 36.65`, `zone_spread 23.29 °C`, `hx_T_spread_gpu 29.13 °C`), `Thx_rad 24.00 °C` (`zone_spread 15.22 °C`) — exaggerates spread without heatpipe/coolant coupling | keep `1` default |

### Phase 6 Two-Way Coupling & Sensitivity Screening (`runs/p6_p7_results.json`, `runs/sens_atx_oat.json`)

- **Two-way radiation/PCB coupling (`OAF_COUPLING=twoway` vs `oneway`, 55% RPM, `OAF_RAD=1 OAF_PCB=1`, 10 s, calculated)**:
  - `frame4500x_rtx5090_aio360`: `Q_rad=8.56 W` (`5.77 W` shifted), `Thx_gpu 63.42 → 62.15 °C (-1.27 °C)`, `Tin_gpu 30.55 → 29.54 °C (-1.01 °C)`, `Tvrm -0.08 °C`, `Tmem +0.65 °C`.
  - `atx_mesh_aircooled`: `Q_rad=3.25 W` (`3.66 W` shifted), `Thx_gpu +0.07 °C`, `Tin_gpu +0.28 °C`, `Tvrm +0.28 °C`, `Tmem -1.08 °C`.
  - Decision: keep `oneway` default (deltas inside ±1.5 °C / ±3 °C uncertainty).
- **Morris (`r=3`, 21 runs, `--fp16`, `runs/sens_atx_morris_r3.json`) & OAT (`runs/sens_atx_oat.json`) Sensitivity Screening (`scripts/sensitivity.py`, `atx_mesh_aircooled`, `dx=5.0 mm`, 6 s, calculated `mu*` / `sigma` over assumed ranges)**:
  - `Thx_gpu` (Morris `r=3`): `heat_scale (±10%) 4.36 (σ=0.16) °C` > `rpm_scale (±8%) 4.28 (σ=0.64) °C` > `filter_scale (-40%/+60%) 1.43 (σ=0.50) °C` > `ua_scale (±30%) 1.42 (σ=0.46) °C` > `wall_U_scale 0.28 °C` > `hx_m_shift 0.19 °C`.
  - `Tin_gpu` (Morris `r=3`): `heat_scale 2.08 (σ=0.07) °C` > `filter_scale 1.87 (σ=0.45) °C` > `rpm_scale 1.81 (σ=0.20) °C` > `wall_U_scale 0.44 °C` > `hx_m_shift 0.26 °C` > `ua_scale 0.22 °C`.
  - `Thx_rad` (Morris `r=3`): `rpm_scale 6.32 (σ=0.78) °C` > `heat_scale 4.83 (σ=0.20) °C` > `filter_scale 1.07 (σ=0.37) °C`.
  - `Tmem` (Morris `r=3`): high interaction `sigma` (`rpm_scale 4.04, σ=1.92`, `filter_scale 3.14, σ=1.62`, `ua_scale 1.58, σ=2.18 °C`), reflecting localized recirculation sensitivity.
  - Practical implication: measure exact **watts** and **fan RPM** first when calibrating on a real PC, then **filter resistance**, then **cooler `ua`**.

### Phase 7 GPU Profiling & Bandwidth Optimization (`RTX 5090`, `atx_mesh_aircooled`, `dx=4.0 mm`)

- **`OAF_PROFILE=1` bottleneck discovery**: Before optimization, `update_hx_gpu` ran only 2 workgroups (2/170 SMs idle on RTX 5090) taking **157 µs/call** (**14.6%** of FP32 / **21.5%** of FP16 runtime).
- **`OAF_HX_FAST=1` (now default; override with `OAF_HX_FAST=0`)**: Deterministic 32-chunk multi-workgroup reduction (`hx_reduce_fast` + `hx_finalize_fast`, zero atomics) + `sqrt()` specialization for default `m=0.5`:
  - `update_hx_gpu`: `157.5 → 13.1 µs/call` (**12.0× faster**; `14.6% → 1.4%` FP32, `21.5% → 2.2%` FP16).
  - **FP32**: `3374.3 → 3870.4 MLUPS` (**`+14.7%`**, `512.9 → 588.3 GB/s`, `28.6% → 32.8%` peak), `dt/2` check `30.78 → 30.59 °C (Δ -0.19 °C)` vs legacy `30.72 → 30.60 °C (Δ -0.12 °C)`.
  - **FP16**: `4982.6 → 6207.1 MLUPS` (**`+24.6%`**, `378.7 → 471.7 GB/s`, `21.1% → 26.3%` peak, `fp16_speedup 1.48× → 1.60×`).
  - Optional `OAF_FP16_NATIVE=1` (`cl_khr_fp16`): `6283.0 MLUPS` (`477.5 GB/s`, `26.6%` peak; kept opt-in for OpenCL 1.2 cross-vendor safety).
  - `OAF_SGS_EVERY=2` / `OAF_WG`: `±0.5%` (neutral; kept opt-in).
- **`OAF_AA_PATTERN=1` (Single-Grid AA-Pattern LBM, now default; override with `OAF_AA_PATTERN=0`)**:
  - Eliminates the second population buffer (`-50%` population VRAM: `268 → 134 MB` FP32, `134 → 67 MB` FP16 at `dx=4.0 mm` — fitting 100% inside RTX 5090's 96 MB L2 cache!). Even steps run 100% local in-place coalesced collide+swap; odd steps run race-free pull-collide-push to identical cache lines, with inward-only shell BC writes (`lbm_bc` `-38%` FP32 / `-25%` FP16).
  - **FP32 (`runs/ab_aa_pattern.json`, `runs/ab_aa_3pc.json`)**: `lbm_step` `370.6 → 217.6 µs` (**`1.70×`**); `atx` `3803.8 → 5993.7 MLUPS` (**`+57.6%`**, `911 GB/s`, **`50.8%` peak**), `frame4500x` `3801.7 → 6027.0 MLUPS` (**`+58.5%`**), `matx` `3847.0 → 6348.3 MLUPS` (**`+65.0%`**). 3-PC temperature deltas within `±0.02–0.46 °C` (below ±1.5 °C uncertainty); `fan_bench` worst deviation `7.0%`.
  - **FP16 (`runs/ab_aa_pattern.json`)**: `lbm_step` `215.3 → 129.6 µs` (**`1.66×`**), `6004.8 → 8745.3 MLUPS` (**`+45.6%`**, `664.6 GB/s`, `37.1%` peak); with `OAF_FP16_NATIVE=1`: **`9301.5 MLUPS`** (`706.9 GB/s`, `39.4%` peak).
  - **Host & Engine efficiency**: Skip CPU 3D EDT (`compute_wall_dist_q`) when `OAF_SGS != smag`, deferred non-blocking `OAF_PROFILE=1` with `hx_fin` & exact `trace` call counts, full OpenCL resource cleanup, `n_bc == 0` guard, streaming `read_out()` (~65% lower peak RAM), 1D-sliced probe/twoway indexing (eliminating 3D `np.meshgrid` allocations), and thread-safe `simulate()` (zero `os.environ` mutation).
- **Analytical accuracy (`runs/ab_aa_pattern.json`)**: Preserved (`poiseuille_wide 0.0135%`, `narrow_trt 0.0056% / drift 0.0105%`, `wall_les_damping 0.3663%`, `thermal_plume_tvd min_T=0.0 / 2143.5 K/m / 1.2796%`).

## What is not validated

- **There is no validation against a steady measurement of a real PC yet.** The numerical uncertainty above does not include errors in the inputs: fan curves, filter resistance, `ua`, heat loads, gaps and cable routing.
- `ua` of the coolers is an estimate. An error in `ua` shifts the fin and coolant temperature by W/ua, but hardly changes the air flow.
- VRM, memory and chipset values are **air temperatures around the part**, not the temperature a sensor reports.
- Not modelled in default CFD loop: the inside of the PSU and drives, heatpipe/vapor-chamber internal phase transport, and pump/coolant transients (linearized GPU backplate radiation `OAF_RAD=1` and 2D anisotropic motherboard conduction `OAF_PCB=1` are available as opt-in modules with `assumed: true` properties, not yet calibrated against real-PC measurements).
- The noise figure is a fan-law index (50·log10 of rpm), not an acoustic calculation.

To test the model on your PC, run each load for 15–20 minutes, change one thing (for example, turn the rear fan around), measure again, and compare with `scripts/compare_measurement.py` (see [docs/real_pc_calibration.md](./real_pc_calibration.md) for the step-by-step protocol and `--fit-ua` calibration).

## Release Corrections

- **v2.1**:
  1. **Modular Solver & Auto-`cl_khr_fp16`**: Decomposed `solver/pc_cfd_gpu.cpp` into centralized `SolverConfig` (`--help` / `--config`), `CaseData`, RAII `OpenCLRuntime` (zero handle leaks on any exit path), and `GpuProfiler`; deduplicated `lbm_bc_*` and `hx_accum_range` in `solver/lbm_kernel.cl`; enabled automatic `cl_khr_fp16` native half load/store detection with automatic fallback to portable `vload_half`/`vstore_half`.
  2. **Post-AA-Pattern GPU Kernel AB Optimizations (`RTX 5090`, `atx_mesh_aircooled`, `dx=4.0 mm`)**:
     - `OAF_DIAG_NOATOMIC=1` (promoted to default; `runs/ab_stage1_diag_noatomic.json`): Replaced 1,035-way global `atomic_cmpxchg` contention in `temp_bc_list` with lock-free deterministic per-workgroup accumulators summed in `double` precision on host — cutting `temp_bc` from `26.07 → 6.45 µs` in FP32 (**`4.04×`**, `4.3% → 1.1%`) and `26.23 → 6.46 µs` in FP16 (**`4.06×`**, `6.5% → 1.7%`), eliminating FP32 mantissa swamping in calorimetric `heat_out`, and lifting end-to-end throughput in that AB run to **`6,008.9 MLUPS` (`913.4 GB/s`, `51.0%` peak) in FP32 (`+3.3%`)** and **`9,246.2 MLUPS` (`702.7 GB/s`, `39.2%` peak) in Shifted-FP16 (`+4.9%`)**.
     - Final v2.1 benchmark (`runs/final_v21_accuracy_bench.json`, `atx_mesh_aircooled`, `dx=4.0 mm`, `1,766,448` cells, 15k steps): **FP32 `6,063.5 MLUPS` (`921.7 GB/s`, `51.4%` peak)** and **Shifted-FP16 `9,540.1 MLUPS` (`725.0 GB/s`, `40.5%` peak, `1.57×`)**; calculated deltas FP32 vs FP16: `Thx_gpu +20.81 vs +21.06 °C (Δ+0.25 °C)`, `Thx_rad +22.85 vs +22.92 °C (Δ+0.07 °C)`, `Tin_gpu +9.11 vs +9.71 °C (Δ+0.60 °C)`.
     - `OAF_PACK_META=1` (kept opt-in `0`; `runs/ab_stage1_pack_meta.json`): Packing `fl/zn/qs/hx/interior2` into `lm[c]` upper bits `19..30` matched analytical benchmarks bit-identically and trimmed `lbm_step` by `-0.65 µs` in FP16 (`126.10 → 125.45 µs`), but added `+13.4 µs` (`61.57 → 75.01 µs` FP16, `62.16 → 75.15 µs` FP32) in bandwidth-bound `temp_step` due to the extra 4-byte `lm[c]` stream and near-wall warp divergence (`-2.9%` FP32 / `-4.0%` FP16 overall); kept disabled by default based on AB telemetry.
  3. **Modular Python Engine & Bit-Exact CPU Vectorization (`runs/ab_stage2_cpu_modular.json`)**: Split `studio/profile_engine.py` into `case_io.py` (with mtime-cached `.air` prefix reader `read_air_head_cached`), `acoustics_pq.py`, `mesh_gen.py`, `stats_trace.py`, and re-exporting `profile_engine.py` facade. Replaced full-domain 3D `meshgrid` box/opening/fan/hose operations with 1D/sub-box slicing + `cKDTree` exact squared distance (`build_from_profile` **`3.4–5.2×` faster**: `atx` `454 → 89 ms` at `dx=4mm`, `1,946 → 377 ms` at `dx=2.5mm`, 100% IEEE-754 bit-exact) and vectorized `solve_anisotropic_pcb_cht` (**`26.2×` faster**: `26.4 → 1.01 ms`).
  4. **Studio Server & WebGL2 Desktop UI v2.1 Integration**: Unified `server.py` job execution onto `profile_engine.simulate()` (`OAF_TRACE`, Batch Means `±95%CI`, `LES-IQ`, `MLUPS`, live solver log tail, `2.0 mm` grid preset, `OAF_RAD`/`OAF_PCB`/`twoway` toggles, `POST /api/validate`, safe user-result `POST /api/delete_result`, and `AGENTS.md`-compliant `計算値` / `±1.5 °C` & `±3.0 °C` uncertainty-aware A/B HUD). Expanded automated test suite to **33/33 tests**.
- **v1.4**:
  1. Upgraded Van Driest $y^+$ wall distance from 3-cell Manhattan approximation to **exact $O(N)$ 3D Euclidean Distance Transform (Felzenszwalb-Huttenlocher)** packed into bits `20..27` of `lm[c]` (0.125-cell resolution up to 31.875 cells, zero extra VRAM or kernel bandwidth), improving `wall_les_damping` Linf error by `-15%` (`0.331% → 0.281%`).
  2. Refactored `lbm_step` to **unrolled symmetric pair-moment reduction** (`s_ij = g_i + g_j`, `d_ij = g_i - g_j`) + interior zero-branch fast path + `restrict` qualifiers: cuts 10 live registers per thread and eliminates asymmetric FP32 round-off cancellation (`poiseuille_wide` L2 error `0.0239% → 0.0137%`, `-43%`; `thermal_plume_tvd` front sharpness `912 → 2,140 K/m`, `2.35×` sharper).
  3. Switched default 3D workgroup from `{8, 8, 4}` to warp-coalesced **`{64, 2, 1}`** (`{32, 4, 1}` on tiny ducts, overrideable via `OAF_WG`), boosting pure FP32 throughput by up to `+32%`.
  4. Added opt-in **Shifted-FP16 storage (`--fp16` / `OAF_FP16=1` / Web UI toggle)** for **~2.0× GPU speedup and 50% population VRAM** on turbulent sweeps and ultra-fine grids, plus Windows MSVC auto-detection in `solver/build.py`.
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
