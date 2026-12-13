# Notation and SI Unit Conventions

All equations and functions in `engrheo` use **coherent SI units** (`Pa`, `Pa·s`, `s⁻¹`, `rad/s`, `N·m`, `m`, `m³/s`, `K`, `kg/m³`, `J/mol`) at module boundaries. Oilfield (`rpm`, dial degrees, `lbf/100 ft²`, `mPa·s`) and ISO 1133 melt-indexer (`g / 10 min`) field conventions are converted explicitly in `geometry.fann35`, `geometry.api_bingham`, `geometry.api_power_law`, and `polymers.mfi_conditions`.

## Core Kinematical and Stress Quantities

| Symbol | Quantity | SI Unit | Definition / Notes |
|:--|:--|:--|:--|
| $\gamma$ | Engineering shear strain | $-$ | Displacement divided by gap, $\Delta x / h$ |
| $\dot\gamma$ | Shear rate | $\mathrm{s^{-1}}$ | $\mathrm{d}\gamma / \mathrm{d}t$; apparent wall/rim rate denoted $\dot\gamma_a$ or $\dot\gamma_R$ |
| $\dot\varepsilon$ | Hencky uniaxial extensional strain rate | $\mathrm{s^{-1}}$ | $-\frac{2}{D}\frac{\mathrm{d}D}{\mathrm{d}t}$ in cylindrical filament thinning |
| $\tau$ or $\sigma$ | Shear stress | $\mathrm{Pa}$ | Tensile Cauchy extra-stress convention where $\tau > 0$ for $\dot\gamma > 0$ |
| $\tau_w, \tau_R, \tau_b$ | Wall, plate-rim, or Couette-bob shear stress | $\mathrm{Pa}$ | Boundary tractions in capillary, parallel-plate, and Couette fixtures |
| $\eta(\dot\gamma)$ | Steady apparent shear viscosity | $\mathrm{Pa\cdot s}$ | $\tau(\dot\gamma) / \dot\gamma$, even in $\dot\gamma$ |
| $\eta_0, \eta_\infty$ | Zero-shear and infinite-shear plateau viscosities | $\mathrm{Pa\cdot s}$ | $\lim_{\dot\gamma \to 0}\eta(\dot\gamma)$ and $\lim_{\dot\gamma \to \infty}\eta(\dot\gamma)$ |
| $\tau_y$ | Static or dynamic yield stress | $\mathrm{Pa}$ | Minimum shear stress required for steady viscoplastic flow |
| $K, n$ | Power-law / Herschel–Bulkley consistency and flow index | $\mathrm{Pa\cdot s^n}, -$ | $n < 1$ shear-thinning; $n = 1$ Newtonian/Bingham; $n > 1$ shear-thickening |
| $N_1, N_2$ | First and second normal-stress differences | $\mathrm{Pa}$ | $N_1 = \tau_{xx} - \tau_{yy} \ge 0$, $N_2 = \tau_{yy} - \tau_{zz} \le 0$ in simple shear $v_x = \dot\gamma y$ |
| $\eta_E, Tr$ | Uniaxial extensional viscosity and Trouton ratio | $\mathrm{Pa\cdot s}, -$ | $\eta_E = (\tau_{zz} - \tau_{rr}) / \dot\varepsilon$; $Tr = \eta_E / \eta$ with $Tr = 3$ for Newtonian uniaxial extension |

## Viscoelastic, Thixotropic, and Dimensionless Quantities

| Symbol | Quantity | SI Unit | Definition / Notes |
|:--|:--|:--|:--|
| $G(t), J(t)$ | Relaxation modulus and creep compliance | $\mathrm{Pa}, \mathrm{Pa^{-1}}$ | Linked by Volterra convolution $J(0^+)G(t) + \int_0^t G(t - s)J'(s)\ \mathrm{d}s = 1$ |
| $g_i, \tau_i, G_e$ | Discrete Prony mode modulus, relaxation time, and equilibrium modulus | $\mathrm{Pa}, \mathrm{s}, \mathrm{Pa}$ | $G(t) = G_e + \sum_i g_i e^{-t/\tau_i}$ with $g_i \ge 0, \tau_i > 0$ |
| $J_e^0$ | Steady-state recoverable compliance | $\mathrm{Pa^{-1}}$ | $\sum_i g_i\tau_i^2 / (\sum_i g_i\tau_i)^2$ for viscoelastic liquids where $G_e = 0$ |
| $G'(\omega), G''(\omega)$ | Storage and loss moduli | $\mathrm{Pa}$ | Real and imaginary parts of $G^{\ast}(\omega) = G' + \mathrm{i} G''$ |
| $\lvert G^{\ast}\rvert, \delta, \lvert\eta^{\ast}\rvert$ | Complex modulus magnitude, phase angle, complex viscosity | $\mathrm{Pa}, \mathrm{rad}$ or $\mathrm{deg}, \mathrm{Pa\cdot s}$ | $\lvert G^{\ast}\rvert = \sqrt{(G')^2 + (G'')^2}$, $\tan\delta = G''/G'$ (`delta_deg` in degrees), $\lvert\eta^{\ast}\rvert = \lvert G^{\ast}\rvert/\omega$ |
| $G_M', G_L', S, T$ | LAOS minimum-strain & large-strain moduli, stiffening & thickening ratios | $\mathrm{Pa}, \mathrm{Pa}, -, -$ | Ewoldt–Hosoi–McKinley Chebyshev measures; $S = (G_L' - G_M')/G_L'$ |
| $a_T, b_T$ | Horizontal time–temperature and vertical modulus shift factors | $-, -$ | $\omega_{\mathrm{red}} = a_T \omega$; $b_T = (\rho T)/(\rho_{\mathrm{ref}} T_{\mathrm{ref}})$ |
| $\lambda(t)$ | Dimensionless structural state parameter in thixotropy | $-$ | $\lambda \in [0, 1]$ from broken-down $0$ to intact $1$ |
| $\phi, \phi_{\max}$ | Dispersed-phase volume fraction and maximum packing fraction | $-, -$ | $\eta_r(\phi) = (1 - \phi/\phi_{\max})^{-[\eta]\phi_{\max}}$ in Krieger–Dougherty |
| $De, Wi$ | Deborah and Weissenberg numbers | $-, -$ | $De = \lambda / t_{\mathrm{proc}}$ or $\omega\lambda$; $Wi = \lambda\dot\gamma$ or $\lambda\dot\varepsilon$ |
| $Re_{\mathrm{MR}}, He, Bn$ | Metzner–Reed Reynolds, Hedstrom, and Bingham numbers | $-, -, -$ | Laminar pipe friction $f = 16 / Re_{\mathrm{MR}}$; $He = \rho\tau_y D^2/\mu_p^2$; $Bn = He / Re$ |
