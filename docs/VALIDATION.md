# Validation Report

Generated deterministically by `python docs/validate.py`; rerun in CI on every push with `--check`.

**130 / 130 checks pass.**


## Steady-shear models

| Check | Reference | engrheo | Expected | Result |
|---|---|---|---|:-:|
| Herschel-Bulkley with tau_y = 0 equals power law (max rel. diff) | exact | 0 | 0 | pass |
| Herschel-Bulkley with n = 1 equals Bingham | exact | 0 | 0 | pass |
| Carreau-Yasuda with a = 2 equals Carreau | exact | 1.110223025e-15 | 0 | pass |
| Carreau viscosity at exact zero shear rate = eta0 | exact limit | 5 | 5 | pass |
| Carreau viscosity at very low rate -> eta0 | limit | 5 | 5 | pass |
| Carreau high-rate slope d ln(eta)/d ln(rate) -> n - 1 | limit | -0.6 | -0.6 | pass |
| Casson: sqrt(stress) linear in sqrt(rate) (spread of the slope) | definition | 9.248157795e-14 | 0 | pass |
| Odd shear-stress symmetry tau(-rate) + tau(+rate) = 0 across Herschel-Bulkley | frame parity | 0 | 0 | pass |

## Flow-curve fitting

| Check | Reference | engrheo | Expected | Result |
|---|---|---|---|:-:|
| newtonian: parameters recovered from exact data (max rel. error, automatic start) | exact | 0 | 0 | pass |
| power_law: parameters recovered from exact data (max rel. error, automatic start) | exact | 0 | 0 | pass |
| cross: parameters recovered from exact data (max rel. error, automatic start) | exact | 3.330669074e-16 | 0 | pass |
| carreau: parameters recovered from exact data (max rel. error, automatic start) | exact | 8.10462808e-15 | 0 | pass |
| carreau_yasuda: parameters recovered from exact data (max rel. error, automatic start) | exact | 7.105427358e-15 | 0 | pass |
| sisko: parameters recovered from exact data (max rel. error, automatic start) | exact | 0 | 0 | pass |
| bingham: parameters recovered from exact data (max rel. error, automatic start) | exact | 2.220446049e-16 | 0 | pass |
| herschel_bulkley: parameters recovered from exact data (max rel. error, automatic start) | exact | 3.330669074e-16 | 0 | pass |
| casson: parameters recovered from exact data (max rel. error, automatic start) | exact | 1.110223025e-15 | 0 | pass |
| power law fitted in log space = straight line in log-log coordinates: n | numpy.polyfit | 0.4012771543 | 0.4012771543 | pass |
| ... K | numpy.polyfit | 2.995132233 | 2.995132233 | pass |
| Carreau (noisy data): parameters vs scipy curve_fit (max rel. diff) | scipy curve_fit | 0 | 0 | pass |
| Carreau (noisy data): standard error of n vs curve_fit | scipy curve_fit | 0.007902876955 | 0.007902877708 | pass |
| 95 % confidence interval for n: simulated coverage (2000 data sets) | nominal 0.95 | 0.957 | 0.95 | pass |

## Rheometer geometries and corrections

| Check | Reference | engrheo | Expected | Result |
|---|---|---|---|:-:|
| parallel plates, power-law fluid: corrected rim stress (max rel. error) | exact solution | 8.881784197e-16 | 0 | pass |
| ... uncorrected (Newtonian) formula overestimates the stress by 4/(3+n) - 1 | exact | 0.1594202899 | 0.1594202899 | pass |
| parallel plates, Carreau fluid (torque by integration): corrected stress (max rel. error) | numerical integration | 0.002793186825 | 0 | pass |
| Couette, power-law fluid: leading-term shear rate at the bob (max rel. error) | exact solution | 1.665334537e-15 | 0 | pass |
| Couette, wide-gap Carreau (Ri/Ro = 0.75): 2nd-order Krieger-Elrod error (< 0.5 %, > 5x below 1st-order) | numerical gap integral | 0.00370298892 | 0 | pass |
| capillary, power-law fluid: Weissenberg-Rabinowitsch wall rate (max rel. error) | exact solution | 2.775557562e-15 | 0 | pass |
| capillary, Carreau fluid, 8 points/decade: corrected wall rate (max rel. error < 1 %) | numerical integration | 0.007689947016 | 0 | pass |
| ... error ratio when doubling the density from 16 to 32 points/decade (second order: ~4) | convergence theory | 3.942477255 | 4 | pass |
| Bagley plot: true wall stress | exact (synthetic) | 18000 | 18000 | pass |
| Bagley plot: end correction e = dP_ends / (2 tau_w) | exact (synthetic) | 8.611111111 | 8.611111111 | pass |
| Mooney plot: slip velocity | exact (synthetic) | 0.002 | 0.002 | pass |
| Mooney plot: slip-free shear rate | exact (synthetic) | 120 | 120 | pass |
| Mooney plot for parallel plates (apparent = true + 2 u_s / h): slip velocity | exact (synthetic) | 0.0001 | 0.0001 | pass |
| Fann 35: shear-rate factor from bob and rotor radii (1/s per rpm) | API RP 13B value 1.7023 | 1.7023 | 1.702295141 | pass |
| Couette simulation, Newtonian fluid (max rel. error) | exact | 8.881784197e-16 | 0 | pass |
| Couette simulation, power-law fluid (max rel. error) | exact | 2.220446049e-16 | 0 | pass |
| Couette simulation, Bingham fluid incl. partially sheared gap (max rel. error) | Reiner-Riwlin equation | 4.666267372e-13 | 0 | pass |
| API power-law index n = 3.32 log10(theta600/theta300) for n = 0.6 | exact value | 0.5996517514 | 0.6 | pass |
| cone-plate: uniform stress integrates back to the torque | numerical integration | 0.001 | 0.001 | pass |
| Dzuy-Boger cylindrical vane (end_effects=True): side + end-cap surface torque integral | surface quadrature | 85 | 85 | pass |
| Dzuy-Boger cylindrical vane (end_effects=False): side-surface torque balance | exact 2 M / (pi D^2 H) | 85 | 85 | pass |

## Pipe flow

| Check | Reference | engrheo | Expected | Result |
|---|---|---|---|:-:|
| power law with n = 1: Hagen-Poiseuille flow rate | exact | 0.0001396263402 | 0.0001396263402 | pass |
| power law: flow rate = integral of the velocity profile | numerical integration | 0.002519608497 | 0.002519608497 | pass |
| power law: centre-line velocity = profile at r = 0 | exact | 3.508821286 | 3.508821286 | pass |
| Herschel-Bulkley: closed-form flow rate = integral of the velocity profile | numerical integration | 0.0003065982427 | 0.0003065982427 | pass |
| Herschel-Bulkley with tau_y = 0 equals power law | exact | 0.002519608497 | 0.002519608497 | pass |
| Bingham (n = 1): Buckingham-Reiner equation | exact | 0.0005971539316 | 0.0005971539316 | pass |
| Herschel-Bulkley: pressure gradient for a given flow rate (round trip) | inverse | 2000 | 2000 | pass |
| Herschel-Bulkley pipe inversion: exact scale invariance under 1e-15 stress rescaling | scale invariance | 2000 | 2000 | pass |
| Metzner-Reed: laminar f = 16/Re reproduces the exact power-law pressure gradient | exact | 2000 | 2000 | pass |
| Metzner-Reed Reynolds number with n = 1 = rho V D / mu | exact | 26000 | 26000 | pass |
| Ryan-Johnson critical Reynolds number at n = 1 | classical value ~2100 | 2099.245579 | 2100 | pass |
| Dodge-Metzner with n = 1 vs Colebrook smooth pipe, Re = 1e+04 (Fanning) | Colebrook (Darcy/4) | 0.007727127412 | 0.007720737588 | pass |
| Dodge-Metzner with n = 1 vs Colebrook smooth pipe, Re = 1e+05 (Fanning) | Colebrook (Darcy/4) | 0.004500375731 | 0.004497443271 | pass |
| Dodge-Metzner with n = 1 vs Colebrook smooth pipe, Re = 1e+06 (Fanning) | Colebrook (Darcy/4) | 0.002912819148 | 0.002911260249 | pass |
| Bingham: Buckingham-Reiner friction factor vs exact laminar solution | exact | 0.230615562 | 0.230615562 | pass |
| Bingham at high Bingham number (He / Re = 100 > 12.7): friction factor vs exact pipe_hb | exact | 77.33748768 | 77.33748768 | pass |

## Linear viscoelasticity

| Check | Reference | engrheo | Expected | Result |
|---|---|---|---|:-:|
| G', G'' = Fourier integrals of G(t) at omega = 0.3 (max rel. error) | numerical integration | 2.220446049e-16 | 0 | pass |
| G', G'' = Fourier integrals of G(t) at omega = 3.0 (max rel. error) | numerical integration | 2.220446049e-16 | 0 | pass |
| G', G'' = Fourier integrals of G(t) at omega = 30.0 (max rel. error) | numerical integration | 4.440892099e-16 | 0 | pass |
| zero-shear viscosity = integral of G(t) | numerical integration | 1850 | 1850 | pass |
| steady-state compliance = integral of t G(t) / eta0^2 | numerical integration | 0.0003103140979 | 0.0003103140979 | pass |
| Maxwell element at omega tau = 1: G' = G'' = G/2 | exact | 5000 | 5000 | pass |
| creep from relaxation (interconversion), Maxwell: max rel. error | exact J(t) = 1/G + t/eta | 1.261893728e-07 | 0 | pass |
| creep from relaxation, standard linear solid: max rel. error | exact (retardation time) | 3.625082608e-06 | 0 | pass |
| creep of a wide 7-mode spectrum (9 decades of relaxation times) at long times | exact Je0 + t/eta0 | 0.0006278532196 | 0.0006278535143 | pass |
| ... same with a generic G(t) function (numerical cumulative integral) | exact Je0 + t/eta0 | 0.0006278531188 | 0.0006278535143 | pass |
| Boltzmann superposition, start-up at constant rate (Maxwell): max rel. error | exact eta rate (1 - exp(-t/tau)) | 2.604166347e-07 | 0 | pass |
| spectrum fit on the true relaxation times: recovered moduli g_i (max rel. error) | exact | 5.551115123e-16 | 0 | pass |
| spectrum fit to 2 % noisy data (free grid): rms relative misfit reaches the noise level | noise level 0.02 | 0.02084787645 | 0.02 | pass |
| ... zero-shear viscosity from the fitted spectrum | true eta0 | 1850.916776 | 1850 | pass |
| ... with Tikhonov regularisation: zero-shear viscosity unchanged | true eta0 | 1849.88322 | 1850 | pass |

## Oscillatory rheology

| Check | Reference | engrheo | Expected | Result |
|---|---|---|---|:-:|
| Maxwell crossover frequency 1/tau | exact | 100 | 100 | pass |
| Maxwell crossover modulus G/2 | exact | 5000 | 5000 | pass |
| G' from sampled strain and stress waveforms | exact (320 Pa) | 320 | 320 | pass |
| G'' from sampled strain and stress waveforms | exact (150 Pa) | 150 | 150 | pass |
| LVE limit: 5 % drop of G' for G' = G0 / (1 + (strain/0.02)^2) | exact 0.02 sqrt(1/0.95 - 1) | 0.00458909267 | 0.004588314677 | pass |
| Winter-Chambon gel point from crossing tan(delta) curves | exact (43.7 min, between samples) | 43.69999987 | 43.7 | pass |
| Winter-Chambon critical relaxation exponent n at gel point | exact 0.62 | 0.6200000016 | 0.62 | pass |
| Winter-Chambon critical gel strength S (Pa s^n) at gel point | exact 14.5 | 14.49999986 | 14.5 | pass |

## Time-temperature superposition

| Check | Reference | engrheo | Expected | Result |
|---|---|---|---|:-:|
| master curve, 5 points/decade: recovered shift factors log10 aT (max abs. error) | exact WLF shifts | 0.002648699918 | 0 | pass |
| ... 10 points/decade: error falls with data density | exact WLF shifts | 0.0002880935024 | 0 | pass |
| WLF fit to the recovered shift factors (5 points/decade): C1 | 8.86 | 8.846352748 | 8.86 | pass |
| ... C2 | 101.6 K | 101.4793524 | 101.6 | pass |
| Arrhenius activation energy from exact shift factors | 45 kJ/mol | 45000 | 45000 | pass |
| Vogel-Fulcher-Tammann (VFT) fit to synthetic viscosity sweep: B | exact 1100 K | 1100 | 1100 | pass |
| ... recovered Vogel singularity temperature T0 | exact 160 K | 160 | 160 | pass |

## Nonlinear viscoelastic models

| Check | Reference | engrheo | Expected | Result |
|---|---|---|---|:-:|
| UCM start-up shear stress (max rel. error) | exact eta rate (1 - exp(-t/lam)) | 1.125499693e-11 | 0 | pass |
| UCM start-up first normal-stress difference (max rel. error) | exact | 5.381139978e-11 | 0 | pass |
| UCM start-up shear on positive-only log time grid (t[0] > 0): integrates from rest at t = 0 | exact eta rate (1 - exp(-t/lam)) | 2.957878387e-11 | 0 | pass |
| UCM steady extensional viscosity at Wi = 0.1 (diverges at 0.5) | exact 3 eta/((1 - 2Wi)(1 + Wi)) | 340.9090909 | 340.9090909 | pass |
| UCM steady extensional viscosity at Wi = 0.3 (diverges at 0.5) | exact 3 eta/((1 - 2Wi)(1 + Wi)) | 576.9230769 | 576.9230769 | pass |
| UCM steady extensional viscosity at Wi = 0.45 (diverges at 0.5) | exact 3 eta/((1 - 2Wi)(1 + Wi)) | 2068.965517 | 2068.965517 | pass |
| Giesekus steady shear viscosity, alpha = 0.3, Wi = 0.5 | Bird, Armstrong & Hassager (analytic) | 86.82607959 | 86.82607959 | pass |
| Giesekus steady shear viscosity, alpha = 0.3, Wi = 5.0 | Bird, Armstrong & Hassager (analytic) | 23.27915327 | 23.27915327 | pass |
| Giesekus with alpha = 0 equals UCM (start-up N1) | exact | 0 | 0 | pass |
| PTT (linear, xi = 0) steady shear viscosity: f^3 - f^2 = 2 eps Wi^2, eta = eta_p/f | exact cubic | 60.37885186 | 60.37885186 | pass |
| PTT (exponential, xi = 0) steady shear viscosity: f^2 ln(f) = 2 eps Wi^2, eta = eta_p/f | exact transcendental | 56.40337134 | 56.40337134 | pass |
| Giesekus at small strain amplitude: G' = Maxwell G' (linear limit) | linear viscoelasticity | 159.999969 | 160 | pass |
| ... G'' | linear viscoelasticity | 80.00000194 | 80 | pass |
| High-De LAOS (De = 100, auto n_cycles): G'' matches exact Maxwell limit | linear viscoelasticity | 0.1999799722 | 0.199980002 | pass |

## Large-amplitude oscillatory shear

| Check | Reference | engrheo | Expected | Result |
|---|---|---|---|:-:|
| stiffening spring: large-strain modulus G_L' = secant stress(g0)/g0 | exact | 392 | 392 | pass |
| stiffening spring: minimum-strain modulus G_M' = tangent at zero strain | exact | 200 | 200 | pass |
| stiffening spring: third Chebyshev coefficient e3 | exact G c g0^2/4 | 48 | 48 | pass |
| phase-shifted strain (phi_0 = 0.63 rad): invariant stiffening ratio S | exact | 0.4897959184 | 0.4897959184 | pass |
| harmonic moduli from a synthetic stress: G_3' | exact (-4 Pa) | -4 | -4 | pass |
| ... G_3'' | exact (1.5 Pa) | 1.5 | 1.5 | pass |
| Giesekus: I3/I1 grows as strain amplitude^2 at moderate amplitude (ratio for doubled amplitude) | theory: 4 | 3.995199824 | 4 | pass |
| periodic duplicate-endpoint deduplication: laos_shear with vs without [:-1] (abs. diff in S) | exact discrete Fourier orthogonality | 0 | 0 | pass |

## Thixotropy, suspensions, extensional flow, polymers, processing

| Check | Reference | engrheo | Expected | Result |
|---|---|---|---|:-:|
| thixotropy: exact interval solution vs independent ODE integration (max abs. diff) | scipy solve_ivp | 2.732444826e-11 | 0 | pass |
| thixotropy at rest (rate = 0): active shear stress vanishes identically | thermodynamic passivity | 0 | 0 | pass |
| thixotropy at rest (rate = 0): static yield strength recovers exponentially | exact | 8.917317734 | 8.917317734 | pass |
| hysteresis loop area -> 0 for instantaneous structural kinetics (relative to loop scale) | limit | 8.28365249e-05 | 0 | pass |
| Krieger-Dougherty initial slope -> Einstein 2.5 | exact limit | 2.501524104 | 2.5 | pass |
| Krieger-Dougherty with [eta] phi_max = 2 equals Quemada | exact | 7.111111111 | 7.111111111 | pass |
| Krieger-Dougherty fit recovers phi_max | exact (0.63) | 0.63 | 0.63 | pass |
| Farris bimodal viscosity at phi = 0.55 (25 % fines) < monomodal Krieger-Dougherty | Farris (1968) | 1 | 1 | pass |
| capillary thinning of a Newtonian liquid: Trouton ratio of apparent extensional viscosity | exact 3 | 3 | 3 | pass |
| elasto-capillary thinning: extensional relaxation time | exact 0.04 s | 0.04 | 0.04 | pass |
| elasto-capillary cylindrical thread (X = 1.0): eta_E,app = 3 sigma lambda_E / D(t) | Anna & McKinley (2001) | 0.0002892932554 | 0 | pass |
| UCM transient extension at small rate: Trouton ratio -> 3 | linear limit | 3.00030009 | 3 | pass |
| zero-shear viscosity continuous at M_c | definition | 1000 | 1000 | pass |
| Doi-Edwards vs Ferry entanglement molar mass ratio = 4/5 | exact 0.8 | 0.8 | 0.8 | pass |
| melt flow index test: apparent viscosity of a Newtonian melt | Hagen-Poiseuille in the ISO 1133 die | 900 | 900 | pass |
| slit flow, n = 1: Q = W H^3 (dP/L) / (12 mu) | exact | 2e-05 | 2e-05 | pass |
| slit flow, power law: flow rate round trip (Q -> pressure gradient) | inverse | 50000 | 50000 | pass |
| Tanner swell of an inelastic Newtonian jet (N1 = 0) | Nickell-Tanner-Caswell (1.13) | 1.13 | 1.13 | pass |
| Solomon-Elson-Nienow-Pace spherical cavern: polar surface torque integral (pi^3 N tau_y D_c^3 / 4 = P) | polar surface quadrature | 250 | 250 | pass |
