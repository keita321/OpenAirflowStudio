# Physics Model & Experimental Validation

## Governing Equations (`solver/lbm_kernel.cl`)
1. **Fluid Flow**: D3Q19 Regularized Lattice Boltzmann Method (LBM) with non-equilibrium stress tensor regularization ($\Pi^{(1)}$) for high-Reynolds-number numerical stability without artificial viscosity blow-up.
2. **Turbulence**: Smagorinsky-Lilly Large Eddy Simulation (LES, $C_s = 0.17$), computing local eddy viscosity $\nu_t$ directly from the regularized strain-rate tensor and coupling it to turbulent thermal diffusivity $\alpha_t = \nu_t / \mathrm{Pr}_t$ ($\mathrm{Pr}_t = 0.85$).
3. **Fan Actuator Disks**: Every fan (case, radiator, GPU, PSU) is modeled with a quadratic P-Q curve $\Delta P(Q) = P_{\max}(1 - aq - (1-a)q^2) + k_{\text{ex}}\frac{1}{2}\rho v^2$ plus blade swirl tangential forcing ($\eta = 0.55$). Operating points converge self-consistently against case backpressure.
4. **Anisotropic Porous Media**: Darcy-Forchheimer resistance ($C_j |u_j| u_j + D_j u_j$) integrated semi-implicitly per axis for GPU fin arrays (1.6 mm pitch), AIO radiators, air-cooler stacks, cable bundles, and Idelchik perforated dust filters.
5. **Coupled Thermal Transport**: 2nd-order Van Leer TVD finite-volume advection-diffusion with Boussinesq buoyancy ($F_z = g\beta\Delta T$) and coupled lumped heat-exchanger nodes (GPU heatsink + AIO radiator / CPU tower).

## Validation Highlights (FRAME 4500X / RTX 5090 500W / Ryzen 9 9950X3D2 131W)
- **Performance**: 3,550–4,150 MLUPS on NVIDIA GeForce RTX 5090 via zero-sync OpenCL C kernels.
- **Grid Independence (4.0 mm vs 2.5 mm / 9.27M cells)**: All primary metrics agree within **0.2–0.5 °C** (`Tin_rad: +10.51 vs +10.19 °C`, `Tin_gpu: +13.28 vs +13.50 °C`, `Thx_gpu: +31.79 vs +31.56 °C`).
- **Conservation**: Heat balance error 0.3–1.7%, mass conservation error 0.0–0.8%.
