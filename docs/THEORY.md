# Methods and Equations (`docs/THEORY.md`)

Summary of the governing equations implemented across the 15 modules of `engrheo`, using coherent SI units throughout. Full bibliographic metadata appears in [`docs/references.md`](references.md).

## 1. Steady-Shear Constitutive Models (`engrheo.models`)

All nine steady-shear models satisfy exact odd stress symmetry $\tau(-\dot\gamma) = -\tau(\dot\gamma)$ with $\tau(0) = 0$ and even viscosity $\eta(-\dot\gamma) = \eta(\dot\gamma)$:

| Model | Positive-Rate Constitutive Law for $\dot\gamma > 0$ | Zero-Rate Limit $\eta(0)$ | Primary Source |
|:--|:--|:--|:--|
| Newtonian | $\tau = \mu \dot\gamma$ | $\mu$ | Newton (1687) |
| Power law | $\tau = K \dot\gamma^n$ | $\infty$ for $n < 1$, $K$ for $n = 1$, $0$ for $n > 1$ | de Waele (1923); Ostwald (1925) |
| Cross | $\eta(\dot\gamma) = \eta_\infty + \dfrac{\eta_0 - \eta_\infty}{1 + (\lambda\dot\gamma)^m}$ with $m \le 1$ when $\eta_\infty = 0$ | $\eta_0$ | Cross (1965) |
| Carreau | $\eta(\dot\gamma) = \eta_\infty + (\eta_0 - \eta_\infty)\left[1 + (\lambda\dot\gamma)^2\right]^{(n-1)/2}$ | $\eta_0$ | Carreau (1972) |
| Carreau–Yasuda | $\eta(\dot\gamma) = \eta_\infty + (\eta_0 - \eta_\infty)\left[1 + (\lambda\dot\gamma)^a\right]^{(n-1)/a}$ | $\eta_0$ | Yasuda, Armstrong & Cohen (1981) |
| Sisko | $\tau = \eta_\infty\dot\gamma + K\dot\gamma^n$ | $\infty$ for $n < 1$, $\eta_\infty + K$ for $n = 1$, $\eta_\infty$ for $n > 1$ | Sisko (1958) |
| Bingham | $\tau = \tau_y + \mu_p\dot\gamma$ | $\infty$ for $\tau_y > 0$ | Bingham (1922) |
| Herschel–Bulkley | $\tau = \tau_y + K\dot\gamma^n$ | $\infty$ for $\tau_y > 0$ | Herschel & Bulkley (1926a, 1926b) |
| Casson | $\sqrt{\tau} = \sqrt{\tau_y} + \sqrt{\eta_c\dot\gamma}$ | $\infty$ for $\tau_y > 0$ | Casson (1959) |

## 2. Log-Space Flow-Curve Inference (`engrheo.fitting`)

Because rheometric flow curves span multiple decades with approximately constant relative scatter, `fit_flow_curve` minimizes logarithmic residuals $r_i(\boldsymbol\theta) = \ln[\tau_{\mathrm{model}}(\dot\gamma_i; \boldsymbol\theta) / \tau_i]$ via bound-constrained trust-region reflective least squares. Parameter covariance is estimated from the Gauss–Newton Jacobian $\mathbf{C} = s^2 (\mathbf{J}^\top\mathbf{J})^{-1}$ with $s^2 = \sum_i r_i^2 / (N - p)$, yielding $t_{N-p}$ Wald confidence intervals, bound-hit diagnostics, $AIC = N\ln(SSR/N) + 2p$, and small-sample $AIC_c$.

## 3. Rheometer Conversions, Corrections & Operating Windows (`engrheo.geometry`)

- **Cone-and-plate** with small cone angle $\theta$ in $\mathrm{rad}$: $\tau = \dfrac{3M}{2\pi R^3}$ and $\dot\gamma = \dfrac{\Omega}{\theta}$.
- **Parallel plates** of radius $R$ and gap $h$: rim rate $\dot\gamma_R = \dfrac{\Omega R}{h}$; Soskey–Winter (1984) true rim stress:

$$
\tau_R = \frac{M}{2\pi R^3}\left(3 + \frac{\mathrm{d}\ln M}{\mathrm{d}\ln\dot\gamma_R}\right).
$$

- **Concentric cylinders (Couette)** with bob radius $R_i$, cup radius $R_o$, length $L$, and ratio $s = R_i/R_o$: bob stress $\tau_b = \dfrac{M}{2\pi R_i^2 L}$; Newtonian bob rate $\dot\gamma_{b,\mathrm{N}} = \dfrac{2\Omega R_o^2}{R_o^2 - R_i^2}$; leading power-law term (`order=1`) $\dot\gamma_{b,1} = \dfrac{2\Omega}{n'(1 - s^{2/n'})}$ with $n' = \dfrac{\mathrm{d}\ln M}{\mathrm{d}\ln\Omega}$, and Krieger (1968, Eq. 12) second-order curvature correction (`order=2`):

$$
\dot\gamma_{b,2} = \dot\gamma_{b,1}\left[1 + \left(-\frac{\mathrm{d}n'}{\mathrm{d}\ln\tau_b}\right)\frac{x\ s^{2/n'}}{1 - s^{2/n'}}\left(\frac{x}{2\tanh(x/2)} - 1\right)\right], \qquad x = \frac{2\ln(R_o/R_i)}{n'}.
$$

  Forward gap integration $\Omega(M) = \int_{R_i}^{R_o} \dot\gamma(\tau(r))\ \mathrm{d}r/r$ handles partially sheared viscoplastic gaps exactly (Reiner & Riwlin 1927).
- **Capillary rheometry:** $\tau_w = \dfrac{\Delta P_{\mathrm{true}} R}{2L}$ after Bagley (1957) entrance correction $\Delta P_{\mathrm{tot}} = 2\tau_w(L/R + e)$; apparent wall shear rate $\dot\gamma_a = \dfrac{4Q}{\pi R^3}$; Weissenberg–Rabinowitsch (Rabinowitsch 1929) true wall rate $\dot\gamma_w = \dot\gamma_a \dfrac{3n' + 1}{4n'}$ with $n' = \dfrac{\mathrm{d}\ln\tau_w}{\mathrm{d}\ln\dot\gamma_a}$.
- **Mooney (1931) wall-slip analysis:** $\dot\gamma_a(\tau_w) = \dot\gamma_{\mathrm{true}}(\tau_w) + \dfrac{4 u_s(\tau_w)}{R}$ for capillaries or $\dot\gamma_R(\tau_R) = \dot\gamma_{\mathrm{true}}(\tau_R) + \dfrac{2 u_s(\tau_R)}{h}$ for parallel plates.
- **Cylindrical vane yield stress (`vane`, Dzuy & Boger 1983, 1985):** peak torque $M_{\max}$ on a 4- or 6-bladed vane of diameter $D$ and height $H$ converts to $\tau_y = \dfrac{M_{\max}}{\frac{\pi D^3}{2}\left(\frac{H}{D} + \frac{1}{3}\right)}$ including both flat end caps, or $\dfrac{2 M_{\max}}{\pi D^2 H}$ without end effects.
- **Fann 35 oilfield viscometer (API RP 13B-1 / 13D):** $\dot\gamma_{\mathrm{N}} = 1.7023\ \mathrm{rpm}$, $\tau_b = 0.5113\ \theta_{\mathrm{dial}}$ in $\mathrm{Pa}$; $PV = \theta_{600} - \theta_{300}$ in $\mathrm{mPa\cdot s}$, $YP = \theta_{300} - PV$ in $\mathrm{lbf / 100\ ft^2}$; $n = 3.32\log_{10}(\theta_{600}/\theta_{300})$, $K = 0.5113\ \theta_{300} / 511^n$ in $\mathrm{Pa\cdot s^n}$.
- **Measurable operating window (`measurable_window`):** bounds $\eta_{\min,\mathrm{torque}} = F_\tau M_{\min}/\dot\gamma$, $\eta_{\max,\mathrm{torque}} = F_\tau M_{\max}/\dot\gamma$, and sample-inertia floor $\eta_{\min,\mathrm{inertia}} = \rho\Omega h_{\mathrm{rim}}^2 / Re_{\mathrm{crit}}$ (Ewoldt, Johnston & Caretta 2015).

## 4. Non-Newtonian Channel, Pipe & Mixing Flows (`engrheo.flows`)

- **Herschel–Bulkley & Buckingham–Reiner laminar pipe flow** with $m = 1/n$, $\xi = \tau_y/\tau_w < 1$, and plug radius $r_p = \xi R$:

$$
Q = \pi R^3 \left(\frac{\tau_w}{K}\right)^m (1 - \xi)^{1+m}\left[\frac{(1-\xi)^2}{3+m} + \frac{2\xi(1-\xi)}{2+m} + \frac{\xi^2}{1+m}\right].
$$

- **Metzner–Reed (1955), Ryan–Johnson (1959) & Dodge–Metzner (1959) pipe hydraulics:**

$$
Re_{\mathrm{MR}} = \frac{\rho V^{2-n} D^n}{8^{n-1} K \left(\frac{3n+1}{4n}\right)^n}, \qquad Re_c = \frac{6464\ n\ (2+n)^{(2+n)/(1+n)}}{(1+3n)^2}, \qquad \frac{1}{\sqrt{f}} = \frac{4}{n^{0.75}}\log_{10}\!\left(Re_{\mathrm{MR}}\ f^{1-n/2}\right) - \frac{0.4}{n^{1.2}}.
$$

- **Bingham laminar Fanning friction (`fanning_bingham_laminar`):** solves $f = \frac{16}{Re}\left(1 + \frac{He}{6 Re} - \frac{He^4}{3 f^3 Re^7}\right)$ strictly above the physical yield bracket $f \ge \max(16/Re,\ 2 He / Re^2)$ across all Bingham numbers $Bn = He / Re$.
- **Slit extrusion, extrudate swell & mixing:** wide-slit throughput $Q = \frac{2W n}{2n+1}\left(\frac{\Delta P}{K L}\right)^{1/n}\left(\frac{H}{2}\right)^{2+1/n}$; Tanner (2000, Eq. 8.39; Nickell, Tanner & Caswell 1974) capillary extrudate swell $D_{\mathrm{ext}}/D_{\mathrm{die}} = 0.13 + \left[1 + \frac{1}{2}\left(\frac{N_1}{2\tau_w}\right)^2\right]^{1/6}$; Metzner–Otto (1957) laminar impeller power $P = K_p K(k_s N)^{n-1} N^2 D^3$; Solomon, Elson, Nienow & Pace (1981) spherical yield-stress cavern diameter $D_c = \left(\frac{4P}{\pi^3 N \tau_y}\right)^{1/3}$ from surface torque $M = \frac{\pi^2}{8}\tau_y D_c^3$.

## 5. Time–Temperature Superposition (`engrheo.tts`)

WLF $\log_{10} a_T = \dfrac{-C_1(T - T_{\mathrm{ref}})}{C_2 + T - T_{\mathrm{ref}}}$ for $C_2 + T - T_{\mathrm{ref}} > 0$ (Williams, Landel & Ferry 1955), Arrhenius $\log_{10} a_T = \dfrac{E_a}{R\ln 10}\left(\dfrac{1}{T} - \dfrac{1}{T_{\mathrm{ref}}}\right)$, Vogel–Fulcher–Tammann (`vft`, `fit_vft`) $\eta(T) = A\exp\!\left(\dfrac{B}{T - T_0}\right)$ for $T > T_0$ (Vogel 1921; Fulcher 1925; Tammann & Hesse 1926), and optional entropic vertical shift $b_T = \dfrac{\rho(T)\ T}{\rho(T_{\mathrm{ref}})\ T_{\mathrm{ref}}}$ (Ferry 1980).

## 6. Linear Viscoelasticity & Oscillatory Rheology (`engrheo.viscoelastic`, `engrheo.oscillatory`)

- **Prony spectrum & moments:** $G(t) = G_e + \sum_i g_i e^{-t/\tau_i}$; $G'(\omega) = G_e + \sum_i g_i \dfrac{\omega^2\tau_i^2}{1 + \omega^2\tau_i^2}$; $G''(\omega) = \sum_i g_i \dfrac{\omega\tau_i}{1 + \omega^2\tau_i^2}$; for viscoelastic liquids with $G_e = 0$, $\eta_0 = \sum_i g_i\tau_i$ and $J_e^0 = \sum_i g_i\tau_i^2 / \eta_0^2$, while for solids with $G_e > 0$, $\eta_0 = \infty$ and $J_e = 1/G_e$.
- **Creep–relaxation interconversion:** Volterra product integration of $J(0^+)G(t) + \int_0^t G(t - s)J'(s)\ \mathrm{d}s = 1$ using exact analytical or finely tabulated interval integrals of $G$ (Hopkins & Hamming 1957).
- **Regularized NNLS spectrum inversion:** relative-residual non-negative least squares (`scipy.optimize.nnls`) with optional $\mathrm{d}^2 g / \mathrm{d}(\ln\tau)^2$ Tikhonov curvature penalty (Baumgaertel & Winter 1989; Honerkamp & Weese 1989, 1993).
- **Winter–Chambon critical gelation (`winter_chambon`):** frequency-independent $\tan\delta(t_{\mathrm{gel}}) = \tan(n\pi/2)$ yielding $n = \frac{2}{\pi}\delta(t_{\mathrm{gel}})$ and critical gel strength $S$ from $G'(\omega, t_{\mathrm{gel}}) = \Gamma(1 - n)\cos(n\pi/2)\ S\ \omega^n$ (Winter & Chambon 1986).
- **Cox–Merz (1958) empirical rule:** compares $\eta(\dot\gamma)$ against $\lvert\eta^{\ast}\rvert(\omega = \dot\gamma) = \lvert G^{\ast}\rvert/\omega$.

## 7. Nonlinear Constitutive Models & LAOS (`engrheo.constitutive`, `engrheo.laos`)

- **Multi-mode differential models:** per mode $\boldsymbol\tau_k$,

$$
f(\operatorname{tr}\boldsymbol\tau_k)\ \boldsymbol\tau_k + \lambda_k \overset{\nabla}{\boldsymbol\tau}_k + \frac{\alpha_k \lambda_k}{\eta_{p,k}}\boldsymbol\tau_k\cdot\boldsymbol\tau_k = 2\eta_{p,k}\mathbf{D},
$$

  with $f = 1$ for UCM where $\alpha_k = 0$ and Giesekus (1982) where $0 \le \alpha_k \le 0.5$, $f = 1 + \frac{\varepsilon_k\lambda_k}{\eta_{p,k}}\operatorname{tr}\boldsymbol\tau_k$ for linear PTT (Phan-Thien & Tanner 1977), and $f = \exp\!\left(\frac{\varepsilon_k\lambda_k}{\eta_{p,k}}\operatorname{tr}\boldsymbol\tau_k\right)$ for exponential PTT (Phan-Thien 1978).
- **Phase-aligned LAOS Chebyshev decomposition (`laos.harmonics`, `laos.chebyshev`):** shifts time to the fundamental strain phase $\theta(t) = \omega t + \phi_0$ so $\gamma(t) - c_0 = \gamma_0\sin\theta(t)$ (Ewoldt, Hosoi & McKinley 2008, Eqs. 3–4), then computes odd harmonics $G_n', G_n''$, Chebyshev coefficients $e_n = G_n'(-1)^{(n-1)/2}$ and $v_n = G_n''/\omega$, tangent and secant moduli $G_M' = \sum n G_n'$ and $G_L' = \sum e_n$, dynamic viscosities $\eta_M'$ and $\eta_L'$, stiffening ratio $S = (G_L' - G_M')/G_L'$, and thickening ratio $T = (\eta_L' - \eta_M')/\eta_L'$.

## 8. Thixotropy, Suspensions, CaBER & Polymer Melts (`thixotropy`, `suspensions`, `extensional`, `polymers`)

- **Structural-kinetics thixotropy (Moore 1959; Houska 1981; Mewis & Wagner 2009):** $\dfrac{\mathrm{d}\lambda}{\mathrm{d}t} = k_{\mathrm{build}}(1 - \lambda) - k_{\mathrm{break}}\lvert\dot\gamma\rvert\lambda$, static structural yield threshold $\tau_{y,\mathrm{eff}}(t) = \lambda(t)\tau_y$, and active shear stress $\tau(\lambda, \dot\gamma) = \operatorname{sgn}(\dot\gamma)\lambda\tau_y + (\eta_\infty + \Delta\eta\lambda)\dot\gamma$ for $\dot\gamma \ne 0$ and $\tau(\lambda, 0) = 0$ at rest.
- **Particulate suspensions:** Einstein $1 + 2.5\phi$; Batchelor (1977) $1 + 2.5\phi + 6.2\phi^2$; Krieger–Dougherty (1959) $(1 - \phi/\phi_{\max})^{-[\eta]\phi_{\max}}$; Maron–Pierce (1956) / Quemada (1977) $(1 - \phi/\phi_{\max})^{-2}$; Farris (1968) bimodal product $\eta_r(\phi_f/(1-\phi_c))\ \eta_r(\phi_c)$.
- **Capillary-breakup extensional rheometry (CaBER):** Papageorgiou (1995) Newtonian viscocapillary thinning $D(t) = D_0 - 0.1418(\sigma/\eta)t$ with $X_{\mathrm{N}} = 0.7127$ (McKinley & Tripathi 2000) vs. Entov & Hinch (1997) / Anna & McKinley (2001) cylindrical viscoelastic elasto-capillary decay $D(t) \propto \exp[-t/(3\lambda_E)]$ with $X_{\mathrm{EC}} = 1.0$ where $\eta_{E,\mathrm{app}} = \sigma / (-\mathrm{d}D/\mathrm{d}t)$.
- **Polymer melts:** Rouse $\eta_0 \propto M_w$ to reptation $\eta_0 \propto M_w^{3.4}$ (Berry & Fox 1968; Doi & Edwards 1986) crossover at $M_c$; entanglement molar mass $M_e = \rho R T / G_N^0$ (Ferry 1980) or $\frac{4}{5}\rho R T / G_N^0$ (Doi & Edwards 1986; Fetters et al. 1994); ISO 1133 / ASTM D1238 MFI conditions with $D_{\mathrm{die}} = 2.095\ \mathrm{mm}$, $L_{\mathrm{die}} = 8.000\ \mathrm{mm}$, and $D_{\mathrm{barrel}} = 9.550\ \mathrm{mm}$.
