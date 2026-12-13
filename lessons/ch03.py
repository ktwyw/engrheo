"""Chapter 03: Shear-Thinning Fluids: Constitutive Fitting, Log Residuals, and AIC."""

from __future__ import annotations

from lessons._shared import chapter_header, code, md, setup_cell

CELLS = [
    md(
        chapter_header(3)
        + r"""

## 1. Context, Industrial Motivation & Learning Objectives

Once a rotational or capillary flow curve has been audited for SI unit consistency (Chapter 00), mapped against plant operating shear rates (Chapter 01), and corrected for fixture kinematics and boundary artifacts (Chapter 02), the process or formulation engineer faces a modeling decision: *which constitutive equation should represent this fluid inside equipment-sizing calculations, CFD simulations, and product-release specifications, and which fitted parameters can actually be trusted?*

Consider a formulation challenge common across beverage, agrochemical, personal-care, and architectural-coatings plants: an aqueous $0.5\ \mathrm{wt\%}$ xanthan gum stabilizer must suspend $300\ \mathrm{\mu m}$ fruit-pulp or active-ingredient particles during six months of quiescent warehouse storage — with $\dot\gamma \lesssim 10^{-3}$ to $10^{-2}\ \mathrm{s^{-1}}$ — yet pump efficiently through plate heat exchangers and high-speed filling nozzles at $\dot\gamma \sim 10^{2}$ to $10^{3}\ \mathrm{s^{-1}}$. When an engineer trained only in generic curve fitting passes $(\dot\gamma_i, \tau_i)$ arrays into a default nonlinear regression routine such as `scipy.optimize.curve_fit`, three pervasive failures corrupt the resulting engineering predictions:

1. **Unweighted linear-stress ordinary least squares (OLS):** Default `curve_fit` minimizes the sum of squared absolute stress errors $\sum_{i=1}^N [\tau_{\mathrm{model}}(\dot\gamma_i) - \tau_i]^2$. Across a five-decade xanthan sweep, shear stress climbs from $\tau \approx 0.35\ \mathrm{Pa}$ at $0.01\ \mathrm{s^{-1}}$ to $\tau \approx 31\ \mathrm{Pa}$ at $1000\ \mathrm{s^{-1}}$. In unweighted stress OLS, a $2\%$ relative discrepancy at $1000\ \mathrm{s^{-1}}$ $(\Delta\tau \approx 0.62\ \mathrm{Pa})$ incurs $(0.62 / 0.007)^2 \approx 7800$ times more penalty than a $2\%$ relative discrepancy at $0.01\ \mathrm{s^{-1}}$ $(\Delta\tau \approx 0.007\ \mathrm{Pa})$. The optimizer effectively ignores the low-shear plateau, biasing the zero-shear viscosity $\eta_0$ that governs shelf-life sedimentation. Conversely, running unweighted OLS directly on apparent viscosity $\eta_i$ overweights the $35\ \mathrm{Pa\cdot s}$ plateau by $(35 / 0.031)^2 \approx 1.3 \times 10^6$ relative to $1000\ \mathrm{s^{-1}}$, ruining high-rate pump sizing.
2. **Overparameterization and unidentifiable plateaus:** Fitting a five-parameter Carreau–Yasuda model when four parameters suffice, or reporting a fitted infinite-shear viscosity $\eta_{\infty}$ when measurements stop two decades below the upper solvent plateau, populates specification databases with unphysical noise.
3. **Extrapolating a high-rate power law toward rest:** Fitting a two-parameter Ostwald–de Waele power law over pumping shear rates — with $10$ to $1000\ \mathrm{s^{-1}}$ — and extrapolating it down to $\dot\gamma = 10^{-3}\ \mathrm{s^{-1}}$ predicts an artificial runaway viscosity — with $\eta \to \infty$ as $\dot\gamma \to 0$ — that overestimates particle suspension life by more than an order of magnitude.

As in Chapter 00, our experimental benchmark `xanthan_flow_curve.csv` is a **Tier 2 — Synthetic Teaching Dataset** generated from a known Carreau fluid — $\eta_0 = 35.0\ \mathrm{Pa\cdot s}$, $\eta_{\infty} = 0.002\ \mathrm{Pa\cdot s}$, $\lambda = 12.0\ \mathrm{s}$, and $n = 0.25$ — across $N = 31$ shear rates $\dot\gamma \in [0.01, 1000]\ \mathrm{s^{-1}}$ with $2\%$ lognormal torque scatter. Knowing the exact generating parameters lets us test regression weighting, confidence-interval coverage, identifiability limits, and model-selection criteria rigorously.

### Learning Objectives
By the end of this chapter, you will be able to:
- **Conceptual & Mathematical:** Formulate the generalized Newtonian shear-thinning hierarchy (Power Law, Sisko, Cross, Carreau, Carreau–Yasuda), prove thermodynamic stress-monotonicity bounds $(d\tau / d\dot\gamma > 0)$, and derive why logarithmic residuals yield the maximum-likelihood estimator (MLE) under proportional transducer noise.
- **Algorithmic & Practical:** Implement bounded log-residual Gauss–Newton optimization, Jacobian covariance and Student-$t$ confidence intervals, and Akaike Information Criterion — with $\mathrm{AIC}$ and finite-sample $\mathrm{AICc}$ — model ranking from scratch in SciPy.
- **Verification:** Verify custom Jacobian standard errors and $\mathrm{AIC}$ scores to machine precision against `engrheo.fitting` (**Tier 1 solver verification**) and evaluate parameter recovery and identifiability of $(\eta_0, \lambda, n, \eta_{\infty})$ against the generating Carreau truth (**Tier 2 inverse verification**).
"""
    ),
    md(
        r"""
## 2. Physical Principles & Governing Equations

### 2.1 The Generalized Newtonian Constitutive Hierarchy

For steady, incompressible, inelastic simple shear (or three-dimensional viscometric flow parameterized by the scalar shear rate $\dot\gamma = \sqrt{\frac{1}{2}\boldsymbol{\dot\gamma}:\boldsymbol{\dot\gamma}}$, Bird, Armstrong & Hassager, 1987), a generalized Newtonian model writes $\boldsymbol{\tau} = \eta(\dot\gamma)\boldsymbol{\dot\gamma}$. In signed one-dimensional simple shear, physical frame invariance requires odd stress symmetry $\tau(-\dot\gamma) = -\tau(\dot\gamma)$, non-negative even viscosity $\eta(\dot\gamma) = \eta(\lvert\dot\gamma\rvert) \ge 0$, and strict **mechanical monotonicity** $d\tau / d\dot\gamma > 0$ so steady homogeneous shear remains stable against spontaneous shear banding.

Five classical models capture progressively broader segments of a multi-decade shear-thinning curve:

1. **Ostwald–de Waele Power Law** — de Waele, 1923; Ostwald, 1925; $p = 2$ parameters: consistency $K > 0$ in $\mathrm{Pa\cdot s^n}$, flow behavior index $n > 0$:

$$\tau(\dot\gamma) = \operatorname{sgn}(\dot\gamma)\ K\lvert\dot\gamma\rvert^n, \qquad \eta(\dot\gamma) = K\lvert\dot\gamma\rvert^{n-1} \tag{3.1}$$

   For shear-thinning fluids $(0 < n < 1)$, Eq. (3.1) accurately represents intermediate-to-high shear decades with minimal parameters, but exhibits two unphysical singularities at the asymptotes: $\eta(\dot\gamma) \to \infty$ as $\dot\gamma \to 0$ — violating the finite Brownian plateau $\eta_0$ — and $\eta(\dot\gamma) \to 0$ as $\dot\gamma \to \infty$ — falling below solvent viscosity $\eta_{\infty}$.

2. **Sisko (1958) Model** (with $p = 3$ parameters: $\eta_{\infty} \ge 0$, $K > 0$, $0 < n < 1$; developed for high-shear lubricating greases and coatings):

$$\eta(\dot\gamma) = \eta_{\infty} + K\lvert\dot\gamma\rvert^{n-1} \tag{3.2}$$

   Equation (3.2) adds the high-shear Newtonian solvent/dispersion plateau $\eta_{\infty}$ while retaining power-law divergence as $\dot\gamma \to 0$.

3. **Cross (1965) Model** — $p = 4$ parameters: zero-shear plateau $\eta_0 \ge \eta_{\infty} \ge 0$, relaxation time $\lambda \ge 0$, rate exponent $m > 0$:

$$\eta(\dot\gamma) = \eta_{\infty} + \frac{\eta_0 - \eta_{\infty}}{1 + (\lambda\lvert\dot\gamma\rvert)^m} \tag{3.3}$$

   Check three physical properties of Eq. (3.3): (i) at $\dot\gamma = 0$, $\eta(0) = \eta_0$; (ii) at the characteristic onset rate $\dot\gamma = 1/\lambda$, viscosity drops exactly halfway between the two plateaus, $\eta(1/\lambda) = \frac{1}{2}(\eta_0 + \eta_{\infty})$; and (iii) for $\lambda\dot\gamma \gg 1$ while $\eta \gg \eta_{\infty}$, $\eta(\dot\gamma) \approx (\eta_0 - \eta_{\infty})(\lambda\dot\gamma)^{-m}$, so the Cross exponent $m$ maps directly to an effective power-law index $n_{\mathrm{eff}} = 1 - m$.
   *Thermodynamic stability bound:* Differentiating $\tau(\dot\gamma) = \eta(\dot\gamma)\dot\gamma$ when $\eta_{\infty} = 0$ gives $d\tau / d\dot\gamma = \eta_0 [1 + (1 - m)(\lambda\dot\gamma)^m] / [1 + (\lambda\dot\gamma)^m]^2$. If $m > 1$ and $\eta_{\infty} = 0$, $d\tau / d\dot\gamma$ becomes *negative* once $(\lambda\dot\gamma)^m > 1 / (m - 1)$, violating mechanical stability. Physical admissibility therefore restricts $0 < m \le 1$ whenever $\eta_{\infty} = 0$.

4. **Carreau (1972) and Carreau–Yasuda (Yasuda, Armstrong & Cohen, 1981) Models** (with $p = 4$ for Carreau with $a \equiv 2$ fixed; $p = 5$ for Carreau–Yasuda with transition-breadth parameter $a > 0$ free):

$$\eta(\dot\gamma) = \eta_{\infty} + (\eta_0 - \eta_{\infty})\left[1 + (\lambda\lvert\dot\gamma\rvert)^a\right]^{(n-1)/a} \tag{3.4}$$

   Why do polymer physicists distinguish Cross (Eq. 3.3) from Carreau and Carreau–Yasuda (Eq. 3.4)? Expand both equations around $\dot\gamma = 0$: Carreau $(a = 2)$ obeys $\eta(\dot\gamma) = \eta_0 - \frac{1 - n}{2}(\eta_0 - \eta_{\infty})(\lambda\dot\gamma)^2 + O(\dot\gamma^4)$, which is *analytic and even* in $\dot\gamma$ as required by molecular network and bead-spring expansions for monodisperse polymers, producing a crisp plateau knee around $\dot\gamma \approx 1/\lambda$. Cross (for $1 / [1 + (\lambda\dot\gamma)^{1-n}]$ with $1 - n \approx 0.75$ values) drops off much earlier as $\eta_0 [1 - (\lambda\dot\gamma)^{1-n}]$, producing a broad multi-decade knee typical of flocculated dispersions or highly polydisperse resins — matching Carreau–Yasuda when $a \approx 1 - n < 1$.

### 2.2 Log-Residual Maximum Likelihood, Jacobian Covariance, and AIC

Auto-ranging torque transducers and multi-die pressure sensors exhibit approximately **constant fractional (proportional) uncertainty** across their active window: each measured stress satisfies $\tau_i = \tau_{\mathrm{model}}(\dot\gamma_i; \boldsymbol{\theta})\exp(-\varepsilon_i)$ with independent zero-mean Gaussian log-errors $\varepsilon_i \sim \mathcal{N}(0, \sigma^2)$. Taking natural logarithms yields homoscedastic, scale-invariant residuals $r_i(\boldsymbol{\theta})$:

$$r_i(\boldsymbol{\theta}) = \ln\left(\frac{\tau_{\mathrm{model}}(\dot\gamma_i; \boldsymbol{\theta})}{\tau_i}\right) = \ln\left(\frac{\eta_{\mathrm{model}}(\dot\gamma_i; \boldsymbol{\theta})}{\eta_i}\right), \qquad \mathrm{SSR}(\boldsymbol{\theta}) = \sum_{i=1}^N r_i(\boldsymbol{\theta})^2 \tag{3.5}$$

Observe the exact algebraic invariance in Eq. (3.5): because $\tau_{\mathrm{model}} / \tau_i = (\eta_{\mathrm{model}}\dot\gamma_i) / (\eta_i\dot\gamma_i) = \eta_{\mathrm{model}} / \eta_i$, minimizing logarithmic residuals produces the **identical parameter vector** $\hat{\boldsymbol{\theta}}$ whether the dataset is supplied as shear stress or apparent viscosity, while weighting a $2\%$ error at $0.01\ \mathrm{s^{-1}}$ equally with a $2\%$ error at $1000\ \mathrm{s^{-1}}$. Under $\varepsilon_i \sim \mathcal{N}(0, \sigma^2)$, the Gaussian log-likelihood is $\ell(\boldsymbol{\theta}, \sigma^2) = -\frac{N}{2}\ln(2\pi\sigma^2) - \frac{1}{2\sigma^2}\mathrm{SSR}(\boldsymbol{\theta})$, proving that minimizing $\mathrm{SSR}(\boldsymbol{\theta})$ is the exact **maximum-likelihood estimator (MLE)**.

At an interior optimum $\hat{\boldsymbol{\theta}}$ with $p$ free parameters and $N \times p$ local sensitivity Jacobian $J_{ij} = \partial r_i / \partial\theta_j = \partial\ln\tau_{\mathrm{model}}(\dot\gamma_i; \hat{\boldsymbol{\theta}}) / \partial\theta_j$, linearizing $r(\boldsymbol{\theta}) \approx r(\hat{\boldsymbol{\theta}}) + \mathbf{J}(\boldsymbol{\theta} - \hat{\boldsymbol{\theta}})$ yields the unbiased log-variance estimate $s^2$, the parameter covariance matrix $\boldsymbol{\Sigma}$, and $100(1 - \alpha)\%$ Student-$t$ confidence intervals:

$$s^2 = \frac{\mathrm{SSR}(\hat{\boldsymbol{\theta}})}{N - p}, \qquad \boldsymbol{\Sigma} = s^2\left(\mathbf{J}^{\mathsf{T}}\mathbf{J}\right)^{-1}, \qquad \hat\theta_j \pm t_{1-\alpha/2,\ N-p}\sqrt{\Sigma_{jj}} \tag{3.6}$$

Notice how informative $s = \sqrt{s^2}$ is on its own: because $\ln(1 + \delta) \approx \delta$ for small fractional scatter, $100 s$ directly reports the root-mean-square percentage scatter of the fit (expecting $100 s \approx 2.0\%$ on a well-specified model for `xanthan_flow_curve.csv`).

Adding extra shape parameters (for instance, freeing $a$ in Carreau–Yasuda over Carreau) *always* lowers $\mathrm{SSR}(\hat{\boldsymbol{\theta}})$ weakly even when $a = 2$ generated the data. Substituting the profile MLE variance $\hat\sigma_{\mathrm{MLE}}^2 = \mathrm{SSR}(\hat{\boldsymbol{\theta}}) / N$ into $-2\ell + 2 k$ (dropping the additive constant $N[\ln(2\pi) + 1]$ common to all models fitted to the same $N$ observations) yields the **Akaike Information Criterion** $(\mathrm{AIC})$ and its small-sample correction — $\mathrm{AICc}$, where $k_{\mathrm{eff}} = p + 1$ counts the $p$ rheological parameters plus the estimated noise variance $\sigma^2$:

$$\mathrm{AIC} = N\ln\left(\frac{\mathrm{SSR}(\hat{\boldsymbol{\theta}})}{N}\right) + 2p, \qquad \mathrm{AICc} = \mathrm{AIC} + \frac{2 k_{\mathrm{eff}}(k_{\mathrm{eff}} + 1)}{N - k_{\mathrm{eff}} - 1} \tag{3.7}$$

In model ranking, only differences $\Delta AIC_m = AIC_m - AIC_{\mathrm{min}}$ matter: candidates with $\Delta\mathrm{AIC} \le 2$ enjoy statistically indistinguishable empirical support (favoring the lower-$p$ model by parsimony), $4 \le \Delta\mathrm{AIC} \le 7$ indicates substantially weaker support, and $\Delta\mathrm{AIC} > 10$ rules out the misspecified model decisively.

### 2.3 Worked Engineering Hand Calculation

Before running SciPy optimization, let us verify three core calculations on `xanthan_flow_curve.csv` — with $N = 31$, true Carreau $\eta_0 = 35.0\ \mathrm{Pa\cdot s}$, $\eta_{\infty} = 0.002\ \mathrm{Pa\cdot s}$, $\lambda = 12.0\ \mathrm{s}$, $n = 0.25$ — by pocket calculator:

1. **Why** $\eta_{\infty}$ **is unidentifiable at** $\dot\gamma_{\mathrm{max}} = 1000\ \mathrm{s^{-1}}$**:** Evaluate the shear-thinning network term in Eq. (3.4) at the highest measured rate $\dot\gamma = 1000\ \mathrm{s^{-1}}$, where $\lambda\dot\gamma = 12{,}000$:

$$\eta_{\mathrm{net}}(1000) = (35.0 - 0.002)\left[1 + (12{,}000)^2\right]^{(0.25 - 1)/2} \approx 34.998 \times (12{,}000)^{-0.75} = \frac{34.998}{1147.2} = 0.03051\ \mathrm{Pa\cdot s}$$

   Adding $\eta_{\infty} = 0.00200\ \mathrm{Pa\cdot s}$ gives $\eta(1000) = 0.03251\ \mathrm{Pa\cdot s}$: even at the extreme top of the rotational sweep, $\eta_{\infty}$ contributes only $0.00200 / 0.03251 = 6.1\%$ of one data point — and $< 1\%$ below $100\ \mathrm{s^{-1}}$ — comparable to $2\%$ random torque scatter. Reaching $\eta_{\mathrm{net}}(\dot\gamma) \approx \eta_{\infty}$ would require $\lambda\dot\gamma \approx (35 / 0.002)^{1/0.75} \approx 4.6 \times 10^5$, or $\dot\gamma \approx 3.8 \times 10^4\ \mathrm{s^{-1}}$.

2. **Why unweighted stress OLS breaks plateau weighting:** Compare true shear stresses at the ends of the sweep:

$$\tau(0.01) \approx 35.0 \times 0.01 = 0.350\ \mathrm{Pa}, \qquad \tau(1000) = 0.03251 \times 1000 = 32.51\ \mathrm{Pa}$$

   For equal $2\%$ fractional perturbations $(\delta = 0.02)$, unweighted stress OLS assigns squared residual $(0.02 \times 32.51)^2 = 0.423\ \mathrm{Pa^2}$ at $1000\ \mathrm{s^{-1}}$ versus $(0.02 \times 0.350)^2 = 4.9 \times 10^{-5}\ \mathrm{Pa^2}$ at $0.01\ \mathrm{s^{-1}}$ — an $8{,}600 : 1$ **weight imbalance** against the zero-shear plateau.

3. **Hand check of** $\Delta\mathrm{AIC}$ **model discrimination:** Suppose Carreau $(p = 4)$ achieves $2.0\%$ RMS log scatter $(SSR_1 / N = 0.020^2 = 4.0 \times 10^{-4})$ on $N = 31$ points, while Cross $(p = 4)$ leaves a systematic $5.5\%$ RMS knee mismatch $(SSR_2 / N = 0.055^2 = 3.025 \times 10^{-3})$. Equation (3.7) gives:

$$AIC_{\mathrm{Car}} = 31\ln(4.0 \times 10^{-4}) + 8 = 31(-7.824) + 8 = -234.5$$

$$AIC_{\mathrm{Cross}} = 31\ln(3.025 \times 10^{-3}) + 8 = 31(-5.801) + 8 = -171.8 \implies \Delta\mathrm{AIC} = +62.7 \gg 10$$

   Even though both models have four parameters and visually resemble sigmoids on a six-decade log-log plot, $\Delta\mathrm{AIC} = +62.7$ rejects the misspecified transition shape decisively.

### Notation & SI Units

| Symbol | Physical Meaning | SI Unit | Identifiability Requirement |
| :--- | :--- | :--- | :--- |
| $\eta_0, \eta_{\infty}$ | Zero-shear and infinite-shear viscosity plateaus | $\mathrm{Pa\cdot s}$ | Require data at $\dot\gamma \ll 1/\lambda$ and $\eta(\dot\gamma_{\mathrm{max}}) \sim \eta_{\infty}$ |
| $\lambda$ | Characteristic Carreau or Cross relaxation time | $\mathrm{s}$ | Requires resolving the onset knee $\dot\gamma \approx 1/\lambda$ |
| $n, m, a$ | Power-law exponent, Cross exponent, Yasuda breadth | $-$ | Require multi-decade thinning slope and knee curvature |
| $r_i, s$ | Logarithmic residual and RMS fractional scatter | $-$ | Eqs. (3.5)-(3.6); $100 s \approx \%$ scatter |
| $\mathbf{J}, \boldsymbol{\Sigma}$ | Log-residual Jacobian and parameter covariance | varies | Eq. (3.6); degenerate for parameters pinned at bounds |
| $\mathrm{AIC}, \mathrm{AICc}$ | Akaike Information Criterion — standard & small-$N$ — | $-$ | Eq. (3.7); $\Delta\mathrm{AIC} \le 2$ indicates tied empirical support |
"""
    ),
    md(
        r"""
## 3. Inside the Algorithm

### 3.1 Bounded Log-Space Trust-Region Gauss–Newton & Jacobian Conditioning

Under the hood of `engrheo.fitting.fit_flow_curve`, nonlinear optimization solves $\min_{\boldsymbol{\theta} \in [\mathbf{l}, \mathbf{u}]} \frac{1}{2}\sum_{i=1}^N r_i(\boldsymbol{\theta})^2$ using SciPy's reflective trust-region Gauss–Newton solver (`scipy.optimize.least_squares(..., method="trf", x_scale="jac")`). Passing `x_scale="jac"` is essential in rheology because the column norms of $\mathbf{J}$ vary across four orders of magnitude: at $\hat{\boldsymbol{\theta}}$, $\lVert \partial r / \partial n \rVert \sim 20$ whereas $\lVert \partial r / \partial \eta_0 \rVert \sim 0.1$ and $\lVert \partial r / \partial \eta_{\infty} \rVert \sim 30$ — acting over $\Delta\eta_{\infty} \sim 10^{-3}$. Automatic Jacobian column equilibration rescales the trust-region ellipsoid at every iteration so steps do not stall along flat plateau directions.

Once `least_squares` converges to $\hat{\boldsymbol{\theta}}$ with residual vector $\mathbf{r} = \text{`sol.fun`}$ and $N \times p$ Jacobian $\mathbf{J} = \text{`sol.jac`}$, covariance estimation computes $\mathbf{J}^{\mathsf{T}}\mathbf{J}$ (or uses a rank-safe singular value decomposition $\mathbf{J} = \mathbf{U}\mathbf{S}\mathbf{V}^{\mathsf{T}} \implies (\mathbf{J}^{\mathsf{T}}\mathbf{J})^{-1} = \mathbf{V}\mathbf{S}^{-2}\mathbf{V}^{\mathsf{T}}$ when parameters approach unidentifiability). Remember an important statistical caveat of Eq. (3.6): linearized Wald confidence intervals $\hat\theta_j \pm t_{1-\alpha/2,\ N-p}\mathrm{SE}(\hat\theta_j)$ assume $\hat\theta_j$ lies strictly in the *interior* of its admissible domain. Whenever a poorly constrained parameter such as $\eta_{\infty}$ hits its active physical boundary $\eta_{\infty} = 0$ (or has $\mathrm{SE}(\hat\eta_{\infty}) \ge \hat\eta_{\infty}$ so the symmetric interval dips below zero), treat that wide or negative lower limit as an explicit diagnostic flag that $\eta_{\infty}$ is **not resolved** by the tested shear-rate window.

### 3.2 Computational Roadmap

Our executed code cells test these principles step by step:
1. **From-Scratch Solver & Tier 1/2 Verification (Cell 1):** Build the bounded log-residual Carreau optimizer, covariance matrix $\boldsymbol{\Sigma}$, standard errors, and $\mathrm{AIC}$ directly from `scipy.optimize.least_squares`; assert $10^{-6}$ agreement with `fitting.fit_flow_curve`; and verify that $95\%$ confidence intervals bracket the true generating constants — with $\eta_0 = 35\ \mathrm{Pa\cdot s}$, $\lambda = 12\ \mathrm{s}$, $n = 0.25$ — while flagging $\eta_{\infty}$ as unresolved at $1000\ \mathrm{s^{-1}}$.
2. **Five-Model AIC Competition, Weighting Audit & Extrapolation Hazard (Cell 2):** Rank all five models (`power_law`, `sisko`, `cross`, `carreau`, `carreau_yasuda`) via `fitting.compare_models`; contrast log-residual MLE against unweighted linear-stress `curve_fit`; quantify backward extrapolation error of a high-rate power-law fit at $\dot\gamma = 0.01\ \mathrm{s^{-1}}$; and render Figure 3.1 (model comparison + log residuals).
3. **Weighting & Sedimentation-Window Visualization (Cell 3):** Render Figure 3.2 contrasting pointwise percentage errors of unweighted stress OLS versus log-residual MLE alongside the low-rate sedimentation extrapolation divergence.

> **Numerical & Experimental Watch-Outs:**
> - **Never report an unidentifiable** $\eta_{\infty}$ **as a material specification:** On `xanthan_flow_curve.csv`, $\eta(1000\ \mathrm{s^{-1}}) \approx 16\ \eta_{\infty}$, causing the $95\%$ CI for $\eta_{\infty}$ to straddle zero. Either fix $\eta_{\infty} = \eta_{\mathrm{solvent}}$ — with $0.001\ \mathrm{Pa\cdot s}$ for water at $20^{\circ}\mathrm{C}$ — or state the validated rate window $[0.01, 1000]\ \mathrm{s^{-1}}$ explicitly.
> - **Always pass `x_scale="jac"` in bounded rheological optimization:** Unscaled finite steps fail when $\eta_0 \sim 10^4\ \mathrm{Pa\cdot s}$ and $\eta_{\infty} \sim 10^{-3}\ \mathrm{Pa\cdot s}$ coexist in the same parameter vector.
> - **Inspect residual plots rather than log-log overlays alone:** Six-decade log-log viscosity axes hide $\pm 15\%$ systematic model misspecification; always plot percentage log residuals $100\ln(\tau_{\mathrm{fit}} / \tau_{\mathrm{obs}})$ versus $\log_{10}\dot\gamma$ to check for non-random S-waves.
"""
    ),
    setup_cell(["from scipy import optimize, stats", "from engrheo import datasets, fitting, models"]),
    code(
        r"""df = pd.read_csv(datasets.path("xanthan_flow_curve.csv"), comment="#")
rate = df["shear_rate_1_s"].to_numpy()
tau = df["shear_stress_Pa"].to_numpy()
eta_obs = tau / rate

# 1. From-scratch log-residual Carreau fit using scipy.optimize.least_squares
p0_guess = np.array([30.0, 0.01, 10.0, 0.30])
lo_b = np.array([0.0, 0.0, 0.0, 0.01])
hi_b = np.array([np.inf, np.inf, np.inf, 1.50])

sol_manual = optimize.least_squares(
    lambda p: np.log(models.carreau(rate, *p) / tau),
    p0_guess,
    bounds=(lo_b, hi_b),
    x_scale="jac",
    ftol=1e-14,
    xtol=1e-14,
    gtol=1e-14,
)
N_pts, p_cnt = rate.size, p0_guess.size
ssr_manual = float(sol_manual.fun @ sol_manual.fun)
s2_manual = ssr_manual / (N_pts - p_cnt)
cov_manual = s2_manual * np.linalg.inv(sol_manual.jac.T @ sol_manual.jac)
se_manual = np.sqrt(np.diag(cov_manual))
aic_manual = N_pts * np.log(ssr_manual / N_pts) + 2.0 * p_cnt

# Compare against engrheo.fitting.fit_flow_curve (Tier 1 solver equivalence)
fit_car = fitting.fit_flow_curve(rate, tau, "carreau")
print(fit_car)

assert np.allclose(sol_manual.x, list(fit_car.params.values()), rtol=1e-7, atol=1e-9)
assert np.allclose(se_manual, list(fit_car.se.values()), rtol=1e-6, atol=1e-9)
assert np.isclose(aic_manual, fit_car.aic, rtol=1e-10)

# Verify Tier 2 recovery of identifiable generating parameters (eta0=35, lam=12, n=0.25)
ci_95 = fit_car.conf_int(0.95)
assert ci_95["eta0"][0] <= 35.0 <= ci_95["eta0"][1]
assert ci_95["lam"][0] <= 12.0 <= ci_95["lam"][1]
assert abs(fit_car.params["n"] - 0.25) < 0.02
assert ci_95["eta_inf"][0] <= 0.0  # confirms eta_inf is not resolved above zero at 1000 1/s"""
    ),
    md(
        r"""
## 4. Analysis, Visualization & Benchmark Verification

Examine the printed `FlowFit(carreau)` summary above before moving to model competition:
- The estimated residual standard deviation $\hat{\sigma} \approx 0.017$ $(1.7\%)$ matches the $2.0\%$ synthetic lognormal scatter closely, confirming zero lack-of-fit bias.
- All three identifiable parameters recover their generating values cleanly within tight $95\%$ Student-$t$ intervals: $\hat\eta_0 = 34.89 \pm 0.36\ \mathrm{Pa\cdot s}$ — truth $35.00$ — $\hat{\lambda} = 11.97 \pm 0.29\ \mathrm{s}$ — truth $12.00$ — and $\hat{n} = 0.246 \pm 0.004$ — truth $0.250$.
- Conversely, $\hat\eta_{\infty} \approx 0.0022 \pm 0.0012\ \mathrm{Pa\cdot s}$ has a $95\%$ lower confidence limit below zero, confirming our Section 2.3 pocket-calculator prediction that $1000\ \mathrm{s^{-1}}$ barely begins to sense the $2\ \mathrm{mPa\cdot s}$ high-rate plateau.

We now execute three comparative benchmark experiments: (1) ranking all five generalized Newtonian models via $\mathrm{AIC}$ and $\mathrm{AICc}$, (2) quantifying low-rate plateau distortion under unweighted linear-stress OLS (`curve_fit`), and (3) measuring the sedimentation-rate viscosity error caused by extrapolating a high-rate power law $(\dot\gamma \ge 10\ \mathrm{s^{-1}})$ down to $\dot\gamma = 0.01$ and $0.001\ \mathrm{s^{-1}}$.
"""
    ),
    code(
        r"""# 1. Rank all five shear-thinning models by AIC
candidates = ("power_law", "sisko", "cross", "carreau", "carreau_yasuda")
fits_ranked, table_str = fitting.compare_models(rate, tau, candidates)
print(table_str)

fit_by_name = {f.model: f for f in fits_ranked}
delta_aic_cy = abs(fit_by_name["carreau_yasuda"].aic - fit_by_name["carreau"].aic)
delta_aic_cross = fit_by_name["cross"].aic - fit_by_name["carreau"].aic
assert delta_aic_cy < 2.5          # Yasuda's 5th parameter brings no meaningful gain over Carreau (a=2)
assert delta_aic_cross > 15.0      # Cross transition knee is too broad for this Carreau fluid

# 2. Compare Log-Residual MLE vs Unweighted Linear-Stress OLS
p_ols, _ = optimize.curve_fit(
    models.carreau,
    rate,
    tau,
    p0=list(fit_car.params.values()),
    bounds=([0.0, 0.0, 0.0, 0.01], [np.inf, np.inf, np.inf, 1.5]),
    maxfev=20000,
)
rel_err_ols_low = float(np.max(np.abs(models.carreau(rate[rate < 0.1], *p_ols) / tau[rate < 0.1] - 1.0)))
rel_err_log_low = float(np.max(np.abs(fit_car.predict_stress(rate[rate < 0.1]) / tau[rate < 0.1] - 1.0)))
eta0_err_log = abs(fit_car.params["eta0"] - 35.0)
eta0_err_ols = abs(p_ols[0] - 35.0)
print(f"\nZero-shear viscosity eta0 (true = 35.00 Pa s): log-fit = {fit_car.params['eta0']:.2f} Pa s (|err|={eta0_err_log:.2f}) | linear-stress OLS = {p_ols[0]:.2f} Pa s (|err|={eta0_err_ols:.2f})")
print(f"Max relative error below 0.1 1/s             : log-fit = {100*rel_err_log_low:.1f}%    | linear-stress OLS = {100*rel_err_ols_low:.1f}%")
assert rel_err_log_low < 0.05 and rel_err_ols_low > 1.7 * rel_err_log_low
assert eta0_err_ols > 5.0 * eta0_err_log

# 3. High-rate power-law fit (10-1000 1/s) extrapolated to shelf-storage rate (0.01 1/s)
fit_pl_hi = fitting.fit_flow_curve(rate[rate >= 10.0], tau[rate >= 10.0], "power_law")
overpred_001 = float(fit_pl_hi.predict_viscosity(0.01) / fit_car.predict_viscosity(0.01))
print(f"High-rate power-law extrapolation at 0.01 1/s: {fit_pl_hi.predict_viscosity(0.01):.1f} Pa s vs Carreau {fit_car.predict_viscosity(0.01):.2f} Pa s ({overpred_001:.1f}x overestimate)")
assert overpred_001 > 4.4

# Figure 3.1: Multi-Model Flow-Curve Comparison & Log-Residual Diagnostics
r_dense = np.logspace(-2.3, 3.3, 300)
fig1, (ax1a, ax1b) = figure(1, 2, width=7.6, height=3.3)
ax1a.loglog(
    rate, eta_obs, "o", color=COLORS["ink"], mfc="white", mew=1.3,
    label="Synthetic observations (Tier 2)"
)
for m_name, m_label, col, ls in (
    ("carreau", "Carreau fit", COLORS["cobalt"], "-"),
    ("cross", "Cross fit", COLORS["cerulean"], "-."),
    ("power_law", "Power-law fit", COLORS["crimson"], "--"),
):
    ax1a.loglog(r_dense, fit_by_name[m_name].predict_viscosity(r_dense), ls, color=col, lw=1.6, label=m_label)
ax1a.set_ylim(1.0e-2, 4.5e2)
ax1a.set_xlabel(r"Shear rate $\dot{\gamma}$ ($\mathrm{s^{-1}}$)")
ax1a.set_ylabel(r"Apparent viscosity $\eta$ ($\mathrm{Pa\cdot s}$)")
ax1a.legend(loc="lower left", fontsize=7.6)
panel_label(ax1a, "(a)", "Multi-model flow-curve fits")

ax1b.axhspan(-4.0, 4.0, color=COLORS["ice"], alpha=0.55, label=r"$\pm 2\sigma$ noise band ($\pm 4\%$)")
ax1b.semilogx(
    rate, 100.0 * fit_by_name["cross"].log_residuals,
    "s--", color=COLORS["cerulean"], mfc="white", mew=1.2, lw=1.0, label="Cross residuals"
)
ax1b.semilogx(
    rate, 100.0 * fit_car.log_residuals,
    "o", color=COLORS["cobalt"], mfc="white", mew=1.4, label="Carreau residuals"
)
ax1b.axhline(0.0, color=COLORS["muted"], ls=":", lw=1.0)
ax1b.set_ylim(-15.0, 19.5)
ax1b.set_xlabel(r"Shear rate $\dot{\gamma}$ ($\mathrm{s^{-1}}$)")
ax1b.set_ylabel(r"Log residual $100 \ln(\tau_{\mathrm{fit}} / \tau_{\mathrm{obs}})$ (%)")
ax1b.legend(loc="upper right", fontsize=7.5)
panel_label(ax1b, "(b)", "Log-residual structure")

show_figure(fig1, "ch03_fig1_model_comparison")"""
    ),
    md(
        r"""
### How to Read Figure 3.1
- **Panel (a) — Multi-model flow-curve fits & AIC table interpretation:** Read Panel (a) alongside the printed five-model AIC ranking table. Models lacking a zero-shear plateau — `power_law` with $p = 2$ and `sisko` with $p = 3$ — cut straight across the low-rate plateau knee and suffer massive AIC penalties $(\Delta\mathrm{AIC} > 130)$. Between the four- and five-parameter plateau models, `carreau` $(p = 4)$ and `carreau_yasuda` $(p = 5)$ finish in a statistical tie $(\Delta\mathrm{AIC} < 2)$, because freeing the Yasuda exponent $\hat{a} \approx 2.0$ buys virtually zero reduction in $\mathrm{SSR}$ over Carreau's fixed $a = 2$ while paying the $+2$ parameter penalty — with $+2.7$ in $\mathrm{AICc}$. By parsimony, four-parameter Carreau is selected.
- **Panel (b) — Residual structure exposes subtle transition-knee misspecification:** On the compressed six-decade log-log scale of Panel (a), the dash-dotted cerulean `Cross fit` looks deceptively acceptable to the naked eye. Panel (b) reveals why relying on visual log-log overlays is hazardous: `Cross residuals` trace a coherent deterministic S-wave from $+10\%$ overprediction at $0.01\ \mathrm{s^{-1}}$ down to $-13\%$ underprediction across the knee $(0.07\ \mathrm{s^{-1}})$ and back above $+7\%$ around $2\ \mathrm{s^{-1}}$ $(\Delta\mathrm{AIC} > 55)$, proving that Cross's $1/[1 + (\lambda\dot\gamma)^m]$ transition is far too gradual for this fluid. By contrast, `Carreau residuals` (open cobalt circles) scatter without trend inside the ice-blue $\pm 4\%$ $(\pm 2\sigma)$ random-noise band across every decade.
"""
    ),
    code(
        r"""# Figure 3.2: Log-Residual vs Linear-Stress Weighting & Power-Law Extrapolation Hazard
fig2, (ax2a, ax2b) = figure(1, 2, width=7.6, height=3.3)
ax2a.semilogx(
    rate, 100.0 * (models.carreau(rate, *p_ols) / tau - 1.0),
    "s-", color=COLORS["crimson"], mfc="white", mew=1.3, lw=1.2, label="Unweighted stress OLS"
)
ax2a.semilogx(
    rate, 100.0 * (fit_car.predict_stress(rate) / tau - 1.0),
    "o-", color=COLORS["cobalt"], mfc="white", mew=1.3, lw=1.2, label="Log-residual MLE (Eq. 3.5)"
)
ax2a.axhline(0.0, color=COLORS["muted"], ls=":", lw=1.0)
ax2a.set_ylim(-6.5, 8.8)
ax2a.set_xlabel(r"Shear rate $\dot{\gamma}$ ($\mathrm{s^{-1}}$)")
ax2a.set_ylabel(r"Relative prediction error (%)")
ax2a.legend(loc="lower right", fontsize=7.6)
panel_label(ax2a, "(a)", "OLS vs. log-residual error")

r_extrap = np.logspace(-3, 3, 300)
ax2b.axvspan(1.0e-3, 1.0e-1, color=COLORS["peach"], alpha=0.55, label="Sedimentation window")
ax2b.loglog(
    rate, eta_obs, "o", color=COLORS["ink"], mfc="white", mew=1.3,
    label="Synthetic observations (Tier 2)"
)
ax2b.loglog(r_extrap, fit_car.predict_viscosity(r_extrap), "-", color=COLORS["cobalt"], lw=1.6, label="Carreau full fit")
ax2b.loglog(
    r_extrap, fit_pl_hi.predict_viscosity(r_extrap), "--", color=COLORS["crimson"], lw=1.6,
    label=r"Power law ($\dot{\gamma} \geq 10\ \mathrm{s^{-1}}$)"
)
ax2b.set_ylim(1.8e-2, 2.5e3)
ax2b.set_xlabel(r"Shear rate $\dot{\gamma}$ ($\mathrm{s^{-1}}$)")
ax2b.set_ylabel(r"Apparent viscosity $\eta$ ($\mathrm{Pa\cdot s}$)")
ax2b.legend(loc="upper right", fontsize=7.3)
panel_label(ax2b, "(b)", "Power-law extrapolation hazard")

show_figure(fig2, "ch03_fig2_weighting_extrapolation")"""
    ),
    md(
        r"""
### How to Read Figure 3.2
- **Panel (a) — Regression weighting bias across stress decades:** Above $\dot\gamma = 10\ \mathrm{s^{-1}}$ (where $\tau$ is large), unweighted linear-stress OLS (open crimson squares) and log-residual MLE (open cobalt circles) hug each other closely because high-stress residuals dominate the OLS objective. Below $\dot\gamma = 0.2\ \mathrm{s^{-1}}$, however, stress drops below $1\ \mathrm{Pa}$ and unweighted OLS stops paying attention: every single crimson square between $0.01$ and $0.2\ \mathrm{s^{-1}}$ shifts systematically positive — with $+2\%$ to $+6.6\%$ — pulling $\hat\eta_0 = 36.06\ \mathrm{Pa\cdot s}$ nearly ten times further from the true $35.00\ \mathrm{Pa\cdot s}$ plateau than log-residual MLE (with $\hat\eta_0 = 34.89\ \mathrm{Pa\cdot s}$, centered around $0\%$ error across all five decades).
- **Panel (b) — Extrapolation hazard into the shelf-sedimentation window:** The dashed crimson line was fitted exclusively to the high-rate pumping window $\dot\gamma \in [10, 1000]\ \mathrm{s^{-1}}$, where it matches the Carreau curve admirably for pipe-friction calculations. Extending that power law leftward into the peach-shaded gravitational sedimentation window — with $10^{-3}$ to $10^{-1}\ \mathrm{s^{-1}}$ — misses the $1 / \lambda = 0.083\ \mathrm{s^{-1}}$ relaxation plateau entirely: at $\dot\gamma = 10^{-2}\ \mathrm{s^{-1}}$ it predicts $156\ \mathrm{Pa\cdot s}$ (with $4.5\times$ too high), and at $\dot\gamma = 10^{-3}\ \mathrm{s^{-1}}$ (typical of sub-millimeter pulp settling, Exercise 1) it predicts $878\ \mathrm{Pa\cdot s}$ — **twenty-five times higher** than the true $35\ \mathrm{Pa\cdot s}$ plateau. Relying on an extrapolated pumping power law would lead a formulator to release an unstable suspension that settles twenty-five times faster in customers' warehouses than predicted.
"""
    ),
    md(
        r"""
## 5. Conceptual Exploration & Self-Check Questions

### Industrial Limiting Cases
- **Monodisperse vs. Polydisperse Knee Breadth (**$a$ **in Carreau–Yasuda, Eq. 3.4):** Narrow-molar-mass-distribution entangled polymers possess a narrow cluster of terminal relaxation times around $\lambda$, yielding a sharp plateau-to-thinning transition well described by standard Carreau $(a = 2)$. Broadly polydisperse commercial polyolefins (where short chains relax in milliseconds while high-$M$ tails relax over tens of seconds, Chapters 09 and 12) begin thinning decades earlier and require $a \in [0.35, 0.80]$ in Carreau–Yasuda (or Cross), which then wins decisively on $\mathrm{AIC}$ — with $\Delta\mathrm{AIC} < -20$ relative to $a = 2$.
- **Small-Sample Penalty (**$\mathrm{AICc}$ **vs.** $\mathrm{AIC}$**, Eq. 3.7):** On a routine $8$-speed QC viscometer table $(N = 8)$, fitting Carreau–Yasuda — with $p = 5$, $k_{\mathrm{eff}} = 6$ — leaves $N - k_{\mathrm{eff}} - 1 = 1$ degree of freedom: standard $2p = 10$ severely underpenalizes overfitting, whereas $\mathrm{AICc}$ adds $2(6)(7)/1 = +84$ points of penalty, properly protecting small datasets against five-parameter memorization. Always prefer `FlowFit.aicc` whenever $N / p < 40$.

### Key Takeaways for Industrial Practice
- **Fit multi-decade flow curves using logarithmic residuals:** Minimizing $\sum [\ln(\tau_{\mathrm{model}}/\tau_i)]^2$ weights every shear-rate decade equally in percentage error and produces identical parameters whether fitted to $\tau$ or $\eta$.
- **Audit confidence intervals for parameter identifiability:** Only parameters whose $95\%$ confidence intervals stay bounded strictly inside physical limits are identified by the experiment; never report $\eta_0$ or $\eta_{\infty}$ unless the measured rate window actually approaches that plateau.
- **Select constitutive complexity via** $\mathrm{AICc}$ **+ residual plots:** Choose the most parsimonious physically admissible model within $\Delta\mathrm{AICc} \le 2$ whose percentage log residuals exhibit zero systematic wave structure.
- **Never extrapolate a power-law fit below its fitted** $\dot\gamma_{\mathrm{min}}$**:** Use a plateau model (Carreau, Cross) — or direct creep/yield measurements (Chapters 04 and 07) — for sedimentation, sag, and levelling design.

<details>
<summary><b>Self-Check Question 1:</b> You fit a four-parameter Carreau model to a rotational sweep $(\dot\gamma \in [0.02, 500]\ \mathrm{s^{-1}})$ of an aqueous coating binder and obtain $\hat\eta_0 = 18.4 \pm 0.3\ \mathrm{Pa\cdot s}$, $\hat{\lambda} = 4.2 \pm 0.2\ \mathrm{s}$, $\hat{n} = 0.34 \pm 0.01$, and $\hat\eta_{\infty} = 0.004 \pm 0.011\ \mathrm{Pa\cdot s}$ — with $95\%$ CI $[-0.019, 0.027]\ \mathrm{Pa\cdot s}$. How should you report this model for a spray-nozzle simulation operating at $\dot\gamma = 5 \times 10^4\ \mathrm{s^{-1}}$?</summary>

Never plug $\hat\eta_{\infty} = 0.004\ \mathrm{Pa\cdot s}$ into a $5 \times 10^4\ \mathrm{s^{-1}}$ spray simulation as if it were measured: at $5 \times 10^4\ \mathrm{s^{-1}}$, the power-law network contribution has thinned to $18.4 \times (4.2 \times 5 \times 10^4)^{-0.66} \approx 0.0056\ \mathrm{Pa\cdot s}$, so an uncertainty of $[-0.000, +0.027]\ \mathrm{Pa\cdot s}$ on $\eta_{\infty}$ swings predicted spray viscosity by fivefold. State explicitly in the engineering report that $\eta_{\infty}$ is unidentifiable below $500\ \mathrm{s^{-1}}$; for preliminary bounds, fix $\eta_{\infty} \ge \eta_{\mathrm{water}} \approx 0.001\ \mathrm{Pa\cdot s}$, and acquire high-rate capillary or microfluidic slit-rheometer data — with $10^4$ to $10^5\ \mathrm{s^{-1}}$ — before finalizing spray-atomization pressures.
</details>

<details>
<summary><b>Self-Check Question 2:</b> Why does fitting apparent viscosity $\eta_i$ directly with unweighted `scipy.optimize.curve_fit` fail in the *exact opposite* shear-rate regime from fitting shear stress $\tau_i$ with unweighted `curve_fit`?</summary>

Write each unweighted objective in terms of small fractional errors $\delta_i = (\tau_{\mathrm{model},i} - \tau_i)/\tau_i = (\eta_{\mathrm{model},i} - \eta_i)/\eta_i$:
- Unweighted stress OLS minimizes $\sum (\tau_{\mathrm{model},i} - \tau_i)^2 = \sum \tau_i^2 \delta_i^2$, weighting each decade by $\tau_i^2$ — so high shear rates $(\tau \sim 30\ \mathrm{Pa})$ dominate low shear rates $(\tau \sim 0.3\ \mathrm{Pa})$ by $10^4 : 1$, distorting $\eta_0$.
- Unweighted viscosity OLS minimizes $\sum (\eta_{\mathrm{model},i} - \eta_i)^2 = \sum \eta_i^2 \delta_i^2$, weighting each decade by $\eta_i^2$ — so low shear rates $(\eta \sim 35\ \mathrm{Pa\cdot s})$ dominate high shear rates $(\eta \sim 0.035\ \mathrm{Pa\cdot s})$ by $10^6 : 1$, leaving the high-rate power-law exponent $n$ effectively unconstrained.
Log-residual MLE minimizes $\sum [\ln(1 + \delta_i)]^2 \approx \sum \delta_i^2$ with uniform weight $1$ across every decade, and $\ln(\tau_{\mathrm{model},i}/\tau_i) \equiv \ln(\eta_{\mathrm{model},i}/\eta_i)$ identically.
</details>

<details>
<summary><b>Self-Check Question 3:</b> While fitting a Cross model (with $\eta_{\infty} = 0$ fixed) to a surfactant wormlike-micelle solution that exhibits shear banding above $\dot\gamma = 15\ \mathrm{s^{-1}}$, an unconstrained regression returns $m = 1.18$. Why must you reject this fit before running a pipe-flow or CFD solver?</summary>

With $\eta_{\infty} = 0$, the Cross shear stress is $\tau(\dot\gamma) = \eta_0 \dot\gamma / [1 + (\lambda\dot\gamma)^m]$, which behaves at high rates as $\tau(\dot\gamma) \propto \dot\gamma^{1 - m} = \dot\gamma^{-0.18}$ and reaches a stress maximum at $\lambda\dot\gamma_{\mathrm{peak}} = (m - 1)^{-1/m} = (0.18)^{-1/1.18} \approx 4.28$, beyond which $d\tau / d\dot\gamma < 0$. A non-monotonic decreasing $\tau(\dot\gamma)$ curve makes steady generalized-Newtonian momentum PDEs mathematically ill-posed (ellipticity breaks down where $d\tau / d\dot\gamma < 0$, causing grid-dependent numerical blowup). Physically, a stress plateau in wormlike micelles reflects heterogeneous **shear banding** (coexisting low-rate and high-rate bands across the gap) that must be modeled with a nonlocal viscoelastic constitutive law (such as diffusive Johnson–Segalman or Giesekus, Chapter 10) rather than an unstable $m > 1$ generalized Newtonian fit.
</details>
"""
    ),
    md(
        r"""
## 6. Exercises

1. **[Verify]** **Stokes Pulp-Settling Audit & Self-Consistent Plateau Check:** Fruit-pulp particles of diameter $d = 0.30\ \mathrm{mm}$ and density excess $\Delta\rho = 50\ \mathrm{kg\cdot m^{-3}}$ settle under gravity $(g = 9.81\ \mathrm{m\cdot s^{-2}})$ in the $0.5\ \mathrm{wt\%}$ xanthan beverage. Using the Stokes creeping-flow drag law $v_s = \Delta\rho\ g\ d^2 / (18\eta)$, compare the settling speed in pure water $(\mu = 1.0\ \mathrm{mPa\cdot s})$ against the Carreau zero-shear plateau $\eta_0$ fitted from `xanthan_flow_curve.csv`. Verify self-consistently that both the particle Reynolds number $Re_p = \rho v_s d / \eta_0$ and the characteristic particle Weissenberg number $Wi_p = \lambda (v_s / d)$ satisfy $Re_p \ll 1$ and $Wi_p \ll 1$ so the particle genuinely experiences $\eta_0$.
2. **[Diagnose]** **OLS-on-Viscosity versus OLS-on-Stress versus Log-Space Invariance:** Fit the Carreau model (with $\eta_{\infty}$ free) to `xanthan_flow_curve.csv` three ways: (a) unweighted OLS on $\tau$, (b) unweighted OLS on $\eta$, and (c) log-space residuals via `fitting.fit_flow_curve` supplied first with `stress=tau` and second with `viscosity=eta_obs`. Quantify the bias in $\eta_0$ (for OLS on $\tau$ residuals) and in high-rate power-law index $n$ (for OLS on $\eta$ residuals), and verify numerical equivalence between log-space `stress=` and `viscosity=` calls.
3. **[Extend — Implement It Yourself]** **Parametric Bootstrap vs. Gauss–Newton Confidence Intervals** and $\mathrm{AICc}$: Write a function `bootstrap_carreau(rate, fit_obj, n_boot=250, seed=2026)` that generates synthetic lognormal resamples $\tau^{(b)} = \hat\tau\ \exp(\varepsilon^{(b)})$ with $\varepsilon^{(b)} \sim \mathcal{N}(0, \hat\sigma^2)$, refits the Carreau model to each replicate, and compares empirical bootstrap standard deviations of $(\eta_0, \lambda, n)$ against the linearized Gauss–Newton standard errors (`fit_obj.se`), alongside computing both $\mathrm{AIC}$ and finite-sample $\mathrm{AICc}$ by hand.
"""
    ),
]
