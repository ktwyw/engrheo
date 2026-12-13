"""Chapter 05: Temperature Dependence and Time-Temperature Superposition."""

from __future__ import annotations

from lessons._shared import chapter_header, code, md, setup_cell

CELLS = [
    md(
        chapter_header(5)
        + r"""

## 1. Context, Industrial Motivation & Learning Objectives

Temperature is almost always the most potent process variable acting on polymeric, colloidal, and lubricating fluids. Consider four everyday plant scenarios where moderate thermal shifts govern equipment performance and product quality:

1. **Cold-start automotive and wind-turbine lubrication:** A multigrade gear or crankcase oil that circulates cleanly at $0.01\ \mathrm{Pa\cdot s}$ during steady operation at $100\ ^{\circ}\mathrm{C}$ thickens past $1.0\ \mathrm{Pa\cdot s}$ during a $0\ ^{\circ}\mathrm{C}$ winter startup—more than a hundredfold jump in hydrodynamic drag and oil-pump shaft torque. If the engineer sizes the cold-start feed line by extrapolating a high-temperature viscosity correlation, cavitation at the pump suction port can starve critical bearings during the first thirty seconds of rotation.
2. **Cross-width gauge uniformity in sheet and film extrusion:** In a $1.5\ \mathrm{m}$ wide coat-hanger slit die processing amorphous polystyrene or polycarbonate at $180\ ^{\circ}\mathrm{C}$, an uncompensated $4\ \mathrm{K}$ cold zone near one heater cartridge raises local melt viscosity by $35\%$ to $60\%$. Because volumetric flow rate per unit width scales inversely with viscosity in pressure-driven slit flow, small lateral thermal gradients translate directly into persistent thickness bands across the extruded web.
3. **Hot-melt pressure-sensitive adhesive coating and bonding:** A hot-melt adhesive must flow smoothly at $160\ ^{\circ}\mathrm{C}$ on a slot-die coater, wet a rough cardboard substrate within milliseconds at $40\ ^{\circ}\mathrm{C}$, and resist peel creep over months at $20\ ^{\circ}\mathrm{C}$. No single isothermal mechanical test spans both millisecond wetting dynamics and multi-month creep times.
4. **Acoustic and vibration-damping elastomer qualification:** Automotive engine mounts and constrained-layer damping tapes experience structural vibrations from $500\ \mathrm{Hz}$ to $10\ \mathrm{kHz}$, far above the $100\ \mathrm{rad/s}$ [roughly $16\ \mathrm{Hz}$] upper ceiling where standard rotational rheometers encounter spindle inertia and sample shear-wave resonance.

This dual character makes temperature both a **hazards variable** in process design and an indispensable **experimental lever** in rotational rheometry. A single isothermal oscillatory frequency sweep typically spans three decades of angular frequency, $0.1 \le \omega \le 100\ \mathrm{rad/s}$: frequencies below $0.01\ \mathrm{rad/s}$ require hours per data point where thermal oxidation, crosslinking drift, or solvent evaporation corrupts the sample, whereas frequencies above $100\ \mathrm{rad/s}$ trigger motor-inertia artifacts. When a material is **thermorheologically simple**, cooling slows every molecular relaxation mode by the same horizontal shift factor $a_T$, while warming speeds every mode up by the same factor, accompanied only by a gentle entropic vertical modulus factor $b_T$. Measuring short isothermal sweeps at five to eight temperatures and shifting them onto a single reference temperature $T_{\mathrm{ref}}$ constructs a **master curve** spanning seven to twelve decades of reduced frequency $a_T \omega$—unlocking both microsecond glassy acoustics and multi-hour terminal flow from routine fifteen-minute sweeps.

### Learning Objectives
By the end of this chapter, you will be able to:
- **Conceptual & Mathematical:** Contrast constant-barrier Arrhenius thermal activation against cooperative Vogel-Fulcher-Tammann (VFT) and Williams-Landel-Ferry (WLF) free-volume divergence, derive the entropic rubber-elasticity vertical shift $b_T = (\rho T)/(\rho_{\mathrm{ref}} T_{\mathrm{ref}})$, and diagnose thermorheological complexity prior to shifting using a shift-free van Gurp-Palmen diagram of $\delta$ versus $\lvert G^{\ast}\rvert / b_T$.
- **Algorithmic & Practical:** Implement pairwise log-log horizontal curve shifting from scratch in NumPy and SciPy using coarse grid bracketing followed by bounded Brent refinement, chain multi-temperature sweeps into a master curve, and fit WLF and VFT models while enforcing singularity bounds against pole crossing.
- **Verification:** Execute an explicit SI hand calculation for WLF shifting and apparent activation energy, recover known VFT and WLF generating parameters on noisy synthetic benchmarks, quantify the systematic cold-start underprediction of hot-range Arrhenius extrapolations, and verify from-scratch shifting against `engrheo.tts`.
"""
    ),
    md(
        r"""
## 2. Physical Principles & Governing Equations

### 2.1 Thermally Activated Hopping vs. Cooperative Free-Volume Divergence

Why do some fluids obey a straight line on a semi-log plot against reciprocal absolute temperature $1/T$, whereas others curve sharply upward upon cooling? The distinction reflects two fundamentally different microscopic mechanisms of momentum transport:

1. **Uncorrelated local barrier hopping (Arrhenius regime):** Far above vitrification—such as low-molar-mass solvents at room temperature, or flexible polyolefin melts like polyethylene more than $150\ \mathrm{K}$ above their glass-transition temperature $T_g$—ample intermolecular space surrounds every segment. A segmental jump requires only that an individual unit acquire thermal energy exceeding an approximately constant local potential barrier $E_a$ in $\mathrm{J/mol}$. Boltzmann statistics assign jump frequency $\nu \propto \exp[-E_a / (R T)]$, where $T$ is absolute temperature in $\mathrm{K}$ and $R = 8.31446\ \mathrm{J/(mol\cdot K)}$ is the universal gas constant. Because characteristic relaxation time scales inversely with jump frequency, $\tau(T) \propto 1/\nu$, both viscosity $\eta(T)$ and horizontal shift factor $a_T = \tau(T)/\tau(T_{\mathrm{ref}})$ follow the **Arrhenius law**:

$$\eta(T) = A \exp\left(\frac{E_a}{R T}\right), \qquad \log_{10} a_T = \frac{E_a}{R \ln 10}\left(\frac{1}{T} - \frac{1}{T_{\mathrm{ref}}}\right) \tag{5.1}$$

Taking the natural logarithm of Eq. (5.1) gives $\ln\eta(T) = \ln A + (E_a / R)(1/T)$, a straight line versus $1/T$ with constant slope $E_a / R$. Notice the sign of $\log_{10} a_T$: cooling below the reference temperature so $T < T_{\mathrm{ref}}$ makes $(1/T - 1/T_{\mathrm{ref}}) > 0$, giving $a_T > 1$ (slower molecular relaxation), whereas heating above $T_{\mathrm{ref}}$ gives $a_T < 1$ (faster relaxation).

2. **Cooperative free-volume contraction near vitrification (VFT regime):** As an amorphous polymer melt, glass-forming resin, or formulated base oil cools within roughly $100\ \mathrm{K}$ of its glass transition $T_g$, unoccupied **fractional free volume** $f(T)$ shrinks linearly with temperature, $f(T) \approx \alpha_f (T - T_0)$, vanishing asymptotically at an ideal thermodynamic singularity temperature $T_0$ [the **Vogel temperature**, typically $30$ to $60\ \mathrm{K}$ below calorimetric $T_g$]. Once free volume becomes scarce, a single segment can no longer hop independently; neighboring segments must rearrange *cooperatively* across a growing correlation volume to open a transient void. Substituting linear free-volume contraction into the Doolittle mobility relation $\eta \propto \exp(b / f)$ yields the three-parameter **Vogel-Fulcher-Tammann (VFT)** equation and its temperature-dependent **apparent activation energy** $E_{a,\mathrm{app}}(T)$:

$$\eta(T) = A \exp\left(\frac{B}{T - T_0}\right), \qquad E_{a,\mathrm{app}}(T) \equiv R \frac{d \ln \eta}{d(1/T)} = -R T^2 \frac{d \ln \eta}{dT} = \frac{R B T^2}{(T - T_0)^2} \tag{5.2}$$

Examine every factor in Eq. (5.2) carefully:
- $A > 0$ in $\mathrm{Pa\cdot s}$ represents the hypothetical high-temperature asymptotic viscosity limit as $T \to \infty$;
- $B > 0$ in $\mathrm{K}$ is the Vogel pseudo-activation temperature controlling how rapidly cooperative resistance builds; and
- $T_0$ in $\mathrm{K}$ [strictly below every liquid measurement temperature, $T > T_0$] marks the divergence pole where fractional free volume vanishes.

Notice how we differentiated $\ln\eta = \ln A + B/(T - T_0)$ with respect to $u = 1/T$ using the chain rule $d/d(1/T) = -T^2 d/dT$: because $d\ln\eta/dT = -B/(T - T_0)^2$, multiplying by $-R T^2$ yields $E_{a,\mathrm{app}}(T) = R B [T / (T - T_0)]^2$. Far above $T_0$ where $T \gg T_0$, the ratio $T/(T - T_0) \to 1$ approaches unity and VFT smoothly reduces to Arrhenius behavior with $E_a \approx R B$. Upon cooling toward $T_0$, however, the amplification factor $[T/(T - T_0)]^2$ climbs steeply. That quadratic blow-up explains why an Arrhenius line calibrated at hot operating temperatures systematically underpredicts cold-start viscosity.

### 2.2 Time-Temperature Superposition, Entropic Vertical Shifting, and WLF Equivalence

Now consider the full linear viscoelastic relaxation modulus $G(t, T) = \sum_{i=1}^{M} g_i(T) \exp[-t / \tau_i(T)]$ of an entangled polymer melt or amorphous network. Two distinct physical mechanisms govern how temperature modifies the mode times $\tau_i(T)$ and the mode strengths $g_i(T)$:

- **Horizontal time/frequency scaling (**$a_T$**):** Every relaxation time $\tau_i$ reflects friction-limited chain diffusion (Rouse sub-chain motion or reptation out of an entanglement tube) proportional to the monomeric friction coefficient $\zeta_0(T)$. If all modes are controlled by that *same* friction coefficient, every relaxation time scales by a single mode-independent ratio, $\tau_i(T) = a_T \tau_i(T_{\mathrm{ref}})$ with $a_T = 1$ at $T = T_{\mathrm{ref}}$.
- **Vertical modulus scaling (**$b_T$**):** Unlike a crystalline metal spring whose stiffness arises from enthalpic bond stretching and softens slightly upon heating, an amorphous polymer coil above $T_g$ behaves as an **entropic spring** whose restoring stiffness is proportional to thermal energy $k_B T$ times the number density of active chain strands per unit volume, $\nu_e(T) \propto \rho(T)$. Here $\rho(T)$ in $\mathrm{kg/m^3}$ is the mass density at temperature $T$. Consequently, every modulus amplitude $g_i(T)$ scales with $\rho(T) T$:

$$g_i(T) = b_T g_i(T_{\mathrm{ref}}), \qquad b_T = \frac{\rho(T) T}{\rho(T_{\mathrm{ref}}) T_{\mathrm{ref}}} \tag{5.3a}$$

Substituting $\tau_i(T) = a_T \tau_i(T_{\mathrm{ref}})$ and $g_i(T) = b_T g_i(T_{\mathrm{ref}})$ into the Fourier dynamic moduli $G'(\omega, T) = \sum_i g_i(T) [\omega\tau_i(T)]^2 / \{1 + [\omega\tau_i(T)]^2\}$ and $G''(\omega, T) = \sum_i g_i(T) [\omega\tau_i(T)] / \{1 + [\omega\tau_i(T)]^2\}$ yields exact **time-temperature superposition (TTS)** (Ferry 1980, Ch. 11):

$$\frac{G'(\omega, T)}{b_T} = G'(a_T \omega, T_{\mathrm{ref}}), \qquad \frac{G''(\omega, T)}{b_T} = G''(a_T \omega, T_{\mathrm{ref}}) \tag{5.3b}$$

Three practical engineering corollaries follow immediately from Eqs. (5.3a)-(5.3b):
1. **Zero-shear viscosity transformation:** Because $\eta_0(T) = \sum_i g_i(T)\tau_i(T) = \sum_i [b_T g_i(T_{\mathrm{ref}})][a_T \tau_i(T_{\mathrm{ref}})]$, steady zero-shear viscosity obeys $\eta_0(T) = a_T b_T \eta_0(T_{\mathrm{ref}})$, or $a_T = \eta_0(T) / [b_T \eta_0(T_{\mathrm{ref}})]$.
2. **Invariance of phase angle:** In the loss tangent $\tan\delta(\omega, T) = G''(\omega, T) / G'(\omega, T)$, the vertical prefactor $b_T$ cancels identically between numerator and denominator, giving $\delta(\omega, T) = \delta(a_T \omega, T_{\mathrm{ref}})$.
3. **Partial thermal-expansion cancellation in** $b_T$: Upon heating, absolute temperature $T$ rises while melt density $\rho(T)$ decreases [$d\rho/dT < 0$]. Those two opposing trends partially offset one another, keeping $b_T$ within roughly $2\%$ to $8\%$ of unity over typical $50$ to $80\ \mathrm{K}$ test windows—small compared with multi-decade changes in $a_T$, yet meaningful for precision rubbery-plateau and WLF regression.

To connect VFT directly to the **Williams-Landel-Ferry (WLF)** shift equation (Williams, Landel & Ferry 1955), take the base-10 logarithm of the ratio of VFT friction factors $\tau(T)/\tau(T_{\mathrm{ref}}) = \exp[B/(T - T_0) - B/(T_{\mathrm{ref}} - T_0)]$ and place the two fractions over a common denominator:

$$\log_{10} a_T = \frac{B}{\ln 10}\left(\frac{1}{T - T_0} - \frac{1}{T_{\mathrm{ref}} - T_0}\right) = \frac{B}{\ln 10}\left[\frac{(T_{\mathrm{ref}} - T_0) - (T - T_0)}{(T - T_0)(T_{\mathrm{ref}} - T_0)}\right] = -\frac{\left[\frac{B}{(T_{\mathrm{ref}} - T_0)\ln 10}\right](T - T_{\mathrm{ref}})}{(T_{\mathrm{ref}} - T_0) + (T - T_{\mathrm{ref}})}$$

Defining the two WLF parameters at reference temperature $T_{\mathrm{ref}}$ as $C_2 \equiv T_{\mathrm{ref}} - T_0$ and $C_1 \equiv B / [(T_{\mathrm{ref}} - T_0)\ln 10]$ gives the standard WLF equation, widely accurate for amorphous polymers across $T_g \le T \le T_g + 100\ \mathrm{K}$:

$$\log_{10} a_T = -\frac{C_1 (T - T_{\mathrm{ref}})}{C_2 + T - T_{\mathrm{ref}}}, \qquad C_2 = T_{\mathrm{ref}} - T_0, \qquad C_1 C_2 = \frac{B}{\ln 10} \tag{5.4}$$

Equation (5.4) proves that WLF and VFT are *algebraically identical* reparameterizations of the same free-volume physics. Although numerical values of $C_1$ and $C_2$ depend on the analyst's choice of $T_{\mathrm{ref}}$, both the product $C_1 C_2 = B / \ln 10$ and the difference $T_{\mathrm{ref}} - C_2 = T_0$ are true material invariants independent of $T_{\mathrm{ref}}$. Physical admissibility strictly requires $C_2 > 0$ and $T > T_{\mathrm{ref}} - C_2 = T_0$.

### 2.3 Diagnosing Thermorheological Complexity: The van Gurp-Palmen Plot

Superposition is a falsifiable physical hypothesis—namely, that a single temperature-dependent clock governs every relaxation process in the fluid—rather than a mathematical entitlement. Whenever a formulation contains **two or more mechanisms with different thermal sensitivities**, no single scalar $a_T(T)$ can align all modes simultaneously. Before running any horizontal curve-shifting algorithm, plot the viscoelastic phase angle $\delta(\omega, T) = \arctan[G''(\omega, T)/G'(\omega, T)]$ on a linear vertical axis against the vertically reduced complex modulus magnitude $\lvert G^{\ast}(\omega, T)\rvert / b_T = \sqrt{G'^2 + G''^2} / b_T$ on a logarithmic horizontal axis—the **van Gurp-Palmen plot**.

Why does this plot verify TTS without computing a single horizontal shift factor? From Eq. (5.3b), both $\delta(\omega, T) = \delta(a_T \omega, T_{\mathrm{ref}})$ and $\lvert G^{\ast}(\omega, T)\rvert / b_T = \lvert G^{\ast}(a_T \omega, T_{\mathrm{ref}})\rvert$ depend on frequency and temperature *solely* through the single combined variable $u = a_T \omega$. Eliminating $u$ parametrically between the two observables implies that every isothermal sweep must trace the exact same single-valued master curve $\mathcal{F}$:

$$\delta(\omega, T) = \delta(a_T \omega, T_{\mathrm{ref}}) = \mathcal{F}\left(\frac{\lvert G^{\ast}(\omega, T)\rvert}{b_T}\right) \tag{5.5}$$

Changing temperature merely slides data points *tangentially along* the trajectory $\mathcal{F}$ without shifting them *transversely off* the curve. Conversely, if sweeps from different temperatures splay apart, fan out, or cross on a van Gurp-Palmen plot, the material is **thermorheologically complex**. Common industrial culprits include immiscible polymer blends (each phase having its own $T_g$ plus interfacial tension relaxation), styrene-diene block copolymers undergoing order-disorder transitions, long-chain-branched polyethylenes (where short-chain backbone relaxation and star-like arm retraction carry distinct activation energies), and semicrystalline resins cooling into incipient crystallization. When Eq. (5.5) fails, automated master-curve shifting produces fictitious relaxation spectra and untrustworthy long-time extrapolations.

| Symbol | Physical Meaning | SI Unit |
| :--- | :--- | :--- |
| $T, T_{\mathrm{ref}}, T_0$ | Measurement, reference, and Vogel free-volume singularity temperatures | $\mathrm{K}$ |
| $\rho(T), \rho_{\mathrm{ref}}$ | Melt or liquid mass density at $T$ and $T_{\mathrm{ref}}$ | $\mathrm{kg/m^3}$ |
| $\eta, \eta_0$ | Steady dynamic viscosity or zero-shear viscosity | $\mathrm{Pa\cdot s}$ |
| $E_a, E_{a,\mathrm{app}}$ | Constant Arrhenius or local temperature-dependent apparent activation energy | $\mathrm{J/mol}$ |
| $B$ | Vogel-Fulcher-Tammann pseudo-activation temperature parameter | $\mathrm{K}$ |
| $a_T$ | Horizontal time/frequency shift factor, normalized to $1$ at $T_{\mathrm{ref}}$ | $-$ |
| $b_T$ | Entropic vertical modulus shift factor $(\rho T)/(\rho_{\mathrm{ref}} T_{\mathrm{ref}})$ | $-$ |
| $C_1, C_2$ | WLF dimensionless constant and temperature constant at $T_{\mathrm{ref}}$ | $-,\ \mathrm{K}$ |
| $G', G'', \lvert G^{\ast}\rvert$ | Storage modulus, loss modulus, and complex shear modulus magnitude | $\mathrm{Pa}$ |
| $\delta$ | Viscoelastic phase angle $\arctan(G''/G')$ | $\mathrm{deg}$ or $\mathrm{rad}$ |

### Worked Engineering Hand Calculation

Before writing any Python code, let us perform a complete pocket-calculator check on amorphous polystyrene referenced to $T_{\mathrm{ref}} = 170\ ^{\circ}\mathrm{C} = 443.15\ \mathrm{K}$, with WLF parameters $C_1 = 8.86$ and $C_2 = 101.6\ \mathrm{K}$, reference zero-shear viscosity $\eta_0(T_{\mathrm{ref}}) = 3.55\times 10^6\ \mathrm{Pa\cdot s}$, and melt density correlation $\rho(T) = 1050.0 - 0.61(T - 298.15)\ \mathrm{kg/m^3}$. Suppose melt near a chilled runner wall cools by $20\ \mathrm{K}$ to $T = 150\ ^{\circ}\mathrm{C} = 423.15\ \mathrm{K}$:

1. **Vogel singularity & VFT parameter check:** From Eq. (5.4), $T_0 = T_{\mathrm{ref}} - C_2 = 443.15 - 101.6 = 341.55\ \mathrm{K}$ (or $68.4\ ^{\circ}\mathrm{C}$, roughly $32\ \mathrm{K}$ below polystyrene's $100\ ^{\circ}\mathrm{C}$ glass transition), and $B = C_1 C_2 \ln 10 = 8.86 \times 101.6 \times 2.302585 = 2072.7\ \mathrm{K}$. Both $T_{\mathrm{ref}}$ and $T = 423.15\ \mathrm{K}$ lie safely above $T_0$.
2. **Horizontal shift factor** $a_T$ **at** $150\ ^{\circ}\mathrm{C}$: With $T - T_{\mathrm{ref}} = -20.0\ \mathrm{K}$, Eq. (5.4) gives
   $$\log_{10} a_T = -\frac{8.86 \times (-20.0)}{101.6 + (-20.0)} = \frac{177.2}{81.6} = +2.1716 \implies a_T = 10^{2.1716} = 148.4$$
   A $20\ \mathrm{K}$ temperature drop slows every polymer relaxation mode—and shifts a $1\ \mathrm{rad/s}$ laboratory frequency up to reduced frequency $a_T \omega = 148.4\ \mathrm{rad/s}$ on the $170\ ^{\circ}\mathrm{C}$ master curve—by nearly *two and a half orders of magnitude*.
3. **Entropic vertical shift factor** $b_T$ **and zero-shear viscosity at** $150\ ^{\circ}\mathrm{C}$: Evaluating density in kelvin gives $\rho(443.15\ \mathrm{K}) = 1050.0 - 0.61(145.0) = 961.55\ \mathrm{kg/m^3}$ and $\rho(423.15\ \mathrm{K}) = 1050.0 - 0.61(125.0) = 973.75\ \mathrm{kg/m^3}$. By Eq. (5.3a),
   $$b_T(150\ ^{\circ}\mathrm{C}) = \frac{973.75 \times 423.15}{961.55 \times 443.15} = \frac{412042}{426111} = 0.9670$$
   Notice how density contraction [$+1.27\%$] partially offsets the kelvin drop [$-4.51\%$], leaving only a $-3.30\%$ change in $b_T$. Zero-shear viscosity jumps to $\eta_0(150\ ^{\circ}\mathrm{C}) = a_T b_T \eta_0(170\ ^{\circ}\mathrm{C}) = 148.4 \times 0.9670 \times 3.55\times 10^6 = 5.10\times 10^8\ \mathrm{Pa\cdot s}$. Repeating for $+10\ \mathrm{K}$ warming to $180\ ^{\circ}\mathrm{C} = 453.15\ \mathrm{K}$ where $\rho = 955.45\ \mathrm{kg/m^3}$ yields $\log_{10} a_T = -88.6 / 111.6 = -0.7939$ [$a_T = 0.1607$] and $b_T = (955.45 \times 453.15)/(426111) = 1.0161$, matching our upcoming Python check to six significant figures.
4. **Local apparent activation energy:** Applying Eq. (5.2) with $B = 2072.7\ \mathrm{K}$ and $T_0 = 341.55\ \mathrm{K}$, at $170\ ^{\circ}\mathrm{C}$ we obtain $E_{a,\mathrm{app}}(443.15\ \mathrm{K}) = 8.31446 \times 2072.7 \times (443.15 / 101.6)^2 = 327.9\ \mathrm{kJ/mol}$, whereas cooling $20\ \mathrm{K}$ to $150\ ^{\circ}\mathrm{C}$ inflates the local barrier to $E_{a,\mathrm{app}}(423.15\ \mathrm{K}) = 8.31446 \times 2072.7 \times (423.15 / 81.6)^2 = 463.7\ \mathrm{kJ/mol}$—a $41\%$ barrier increase across just $20\ \mathrm{K}$.
"""
    ),
    md(
        r"""
## 3. Inside the Algorithm

How does a software package align two discrete isothermal frequency sweeps automatically without human "eyeball shifting"? Suppose we have already divided the moduli at temperature $T$ and adjacent temperature $T_{\mathrm{prev}}$ by their vertical factors $b_T$, giving arrays $(\omega, Y)$ and $(\omega_{\mathrm{prev}}, Y_{\mathrm{prev}})$ where the two columns of $Y$ store $[G'/b_T,\ G''/b_T]$. We seek the pairwise logarithmic shift $\ell = \log_{10}(a_T / a_{T_{\mathrm{prev}}})$ minimizing the mean-squared log-modulus interpolation discrepancy across all points falling inside the overlapping reduced-frequency interval:

$$\mathcal{J}(\ell) = \frac{1}{2 N_{\mathrm{ov}}(\ell)} \sum_{j \in \{G', G''\}} \sum_{i \in \Omega(\ell)} \left[\ln Y_{i,j} - I_{\log}\left(\log_{10}\omega_i + \ell;\ \log_{10}\omega_{\mathrm{prev}}, \ln Y_{\mathrm{prev},j}\right)\right]^2 \tag{5.6}$$

Look closely at three algorithmic design choices embedded in Eq. (5.6):
1. **Joint logarithmic residuals on** $G'$ **and** $G''$ **simultaneously:** Working in $\ln G$ rather than raw pascals weights a $2\%$ discrepancy at $10^1\ \mathrm{Pa}$ in the terminal zone identically to a $2\%$ discrepancy at $10^5\ \mathrm{Pa}$ on the rubbery plateau, while summing over *both* $G'$ and $G''$ prevents false shifts that align a flat plateau in $G'$ while leaving $G''$ offset.
2. **Two-stage global bracket + local Brent refinement:** Notice that the index set $\Omega(\ell) = \{i : \min \log_{10}\omega_{\mathrm{prev}} \le \log_{10}\omega_i + \ell \le \max \log_{10}\omega_{\mathrm{prev}}\}$ and overlap count $N_{\mathrm{ov}}(\ell) = \lvert\Omega(\ell)\rvert$ change integer values abruptly whenever a discrete frequency point crosses the boundary of the neighbor sweep. Those discrete jumps create tiny step discontinuities in $\mathcal{J}(\ell)$ and return a large penalty whenever $N_{\mathrm{ov}}(\ell) < 2$. Launching a gradient-based local optimizer from $\ell = 0$ can therefore trap on a suboptimal ledge. `engrheo.tts.shift_factor` first evaluates $\mathcal{J}(\ell)$ across a dense $321$-point uniform grid over $[-6, +6]$ decades, locates the grid minimum index $k$, and runs derivative-free bounded Brent minimization (`scipy.optimize.minimize_scalar(..., method="bounded")`) on `[grid[k-1], grid[k+1]]` to tolerance $10^{-10}$.
3. **Neighbor chaining to** $T_{\mathrm{ref}}$: Because sweeps at $150\ ^{\circ}\mathrm{C}$ and $220\ ^{\circ}\mathrm{C}$ share *zero* direct overlap in reduced frequency, `engrheo.tts.master_curve` sorts all temperatures $T_1 < T_2 < \dots < T_K$, computes adjacent pairwise increments $\Delta\ell_m = \log_{10}(a_{T_m} / a_{T_{m-1}})$ where adjacent sweeps overlap generously, accumulates cumulative shifts, and subtracts the interpolated value at $T_{\mathrm{ref}}$ so $\log_{10} a_T(T_{\mathrm{ref}}) = 0$ identically.

> **Numerical & Experimental Watch-Outs:**
> - **Absolute kelvin vs. Celsius discipline:** Arrhenius formulas containing $1/T$ and vertical shifts $b_T = (\rho T)/(\rho_{\mathrm{ref}} T_{\mathrm{ref}})$ require **absolute kelvin** [$T_{\mathrm{K}} = T_{^{\circ}\mathrm{C}} + 273.15$]. Passing $0\ ^{\circ}\mathrm{C}$ into $1/T$ triggers division by zero, and passing Celsius into $T / T_{\mathrm{ref}}$ corrupts $b_T$ by tens of percent. Even though WLF depends on differences $T - T_{\mathrm{ref}}$ that are numerically identical in $\mathrm{K}$ and $^{\circ}\mathrm{C}$, converting every temperature column to kelvin immediately upon loading a CSV eliminates unit-mixing bugs.
> - **Crossing the WLF/VFT pole during nonlinear regression:** Unconstrained Levenberg-Marquardt steps can easily probe trial parameters with $T_0 \ge T_{\min}$ [equivalently $C_2 \le T_{\mathrm{ref}} - T_{\min}$], jumping across the vertical asymptote in Eq. (5.2) or Eq. (5.4) where viscosity flips behavior unphysically. Always pass explicit box bounds enforcing $T_0 < T_{\min}$ in VFT fits and $C_2 > T_{\mathrm{ref}} - T_{\min}$ as built into `tts.fit_wlf`.
> - **Insufficient frequency overlap vs. random-walk chaining drift:** Pairwise shifting requires at least $0.5$ to $1.0$ decade of genuine reduced-frequency overlap between adjacent sweeps (`tts.shift_factor` raises `ValueError` if fewer than two points overlap). Near $T_g$ where $a_T$ changes by a decade every $3$ to $5\ \mathrm{K}$, use $5\ \mathrm{K}$ steps; far above $T_g$, use $15$ to $25\ \mathrm{K}$ steps rather than chaining twenty $2\ \mathrm{K}$ steps whose small random errors accumulate like a random walk.
> - **Thermal equilibration soak time:** Before starting each isothermal sweep after stepping environmental chamber temperature, wait for both gap thermal expansion stabilization (zeroing normal force or using thermally compensated transducers) and sample core equilibration—typically $3$ to $5\ \mathrm{min}$ per step for a $1\ \mathrm{mm}$ polymer melt gap.

### Computational Roadmap

The Python workflow below proceeds in three self-verifying stages:
1. **Cell 1 (`Inside the Algorithm`):** Implements `pairwise_shift_scratch` directly from Eq. (5.6) on the $170\ ^{\circ}\mathrm{C}$ and $180\ ^{\circ}\mathrm{C}$ sweeps of `polystyrene_frequency_sweeps.csv`, verifying agreement with `engrheo.tts.shift_factor` to $10^{-9}$ decades and confirming our hand-calculated vertical shift $b_T = 1.016079$.
2. **Cell 2 (`Case Study 1 — Engine Oil Viscosity`):** Regresses both global Arrhenius Eq. (5.1) and pole-constrained VFT Eq. (5.2) in $\ln\eta$ space on `engine_oil_viscosity_temperature.csv` across $0$ to $120\ ^{\circ}\mathrm{C}$, comparing relative residuals and local $E_{a,\mathrm{app}}(T)$ in Figure 5.1.
3. **Cell 3 (`Case Study 2 — Polystyrene TTS Master Curve`):** Verifies thermorheological simplicity on a van Gurp-Palmen diagram, chains all six temperatures [$150$ to $220\ ^{\circ}\mathrm{C}$] into a nearly eight-decade master curve with and without $b_T$, and benchmarks recovered WLF parameters against ground truth in Figures 5.2 and 5.3.
"""
    ),
    setup_cell(["from scipy import optimize", "from engrheo import datasets, oscillatory, tts"]),
    code(
        r"""# Inside the Algorithm: transparent pairwise horizontal log-log shift finder
melt_df = pd.read_csv(datasets.path("polystyrene_frequency_sweeps.csv"), comment="#")
curves_K = {
    float(T_C) + 273.15: (
        grp["omega_rad_s"].to_numpy(),
        grp[["G_storage_Pa", "G_loss_Pa"]].to_numpy(),
    )
    for T_C, grp in melt_df.groupby("temperature_C")
}


def pairwise_shift_scratch(w_ref: np.ndarray, y_ref: np.ndarray, w: np.ndarray, y: np.ndarray, bounds=(-6.0, 6.0)) -> float:
    # Minimize log-modulus interpolation mismatch across overlapping log10 frequencies
    lwr = np.log10(w_ref)
    lw = np.log10(w)
    order = np.argsort(lwr)
    lwr_s, lyr_s = lwr[order], np.log(y_ref[order])
    ly = np.log(y)

    def mismatch(la: float) -> float:
        shifted = lw + la
        inside = (shifted >= lwr_s[0]) & (shifted <= lwr_s[-1])
        if int(inside.sum()) < 2:
            return 1.0e12 * (1.0 + abs(la))
        errs = [ly[inside, col] - np.interp(shifted[inside], lwr_s, lyr_s[:, col]) for col in range(y.shape[1])]
        return float(np.mean(np.concatenate(errs) ** 2))

    grid = np.linspace(bounds[0], bounds[1], 321)
    vals = np.array([mismatch(float(v)) for v in grid])
    k = int(np.argmin(vals))
    lo, hi = float(grid[max(k - 1, 0)]), float(grid[min(k + 1, grid.size - 1)])
    res = optimize.minimize_scalar(mismatch, bounds=(lo, hi), method="bounded", options={"xatol": 1e-10})
    return float(res.x)


T_ref_K = 170.0 + 273.15
T_probe_K = 180.0 + 273.15
w_170, y_170 = curves_K[T_ref_K]
w_180, y_180 = curves_K[T_probe_K]

la_scratch = pairwise_shift_scratch(w_170, y_170, w_180, y_180)
la_library = tts.shift_factor(w_170, y_170, w_180, y_180)

# Verify entropic vertical shift factor b_T with melt density thermal expansion
rho_fn = lambda T_K: 1050.0 - 0.61 * (T_K - 298.15)  # kg/m^3 for amorphous polystyrene melt
bT_scratch = (rho_fn(T_probe_K) * T_probe_K) / (rho_fn(T_ref_K) * T_ref_K)
bT_library = tts.vertical_shift(T_probe_K, T_ref_K, rho=rho_fn(T_probe_K), rho_ref=rho_fn(T_ref_K))

print(f"Pairwise log10 aT (180 C -> 170 C): scratch = {la_scratch:+.6f}, engrheo = {la_library:+.6f}")
print(f"Vertical factor bT (180 C / 170 C): scratch = {bT_scratch:.6f}, engrheo = {bT_library:.6f}")
assert np.isclose(la_scratch, la_library, atol=1e-9)
assert np.isclose(bT_scratch, bT_library, rtol=1e-12)
"""
    ),
    md(
        r"""
## 4. Analysis, Visualization & Benchmark Verification

### 4.1 Case Study 1: Arrhenius vs. VFT on Multigrade Engine Oil (Tier 2 — Synthetic Teaching Dataset)

We first examine `engine_oil_viscosity_temperature.csv`, a **Tier 2 synthetic recovery benchmark** generated from a ground-truth VFT law with $B = 1100\ \mathrm{K}$ and $T_0 = 160\ \mathrm{K}$ plus $1\%$ multiplicative measurement noise across thirteen temperatures from $0\ ^{\circ}\mathrm{C}$ [$273.15\ \mathrm{K}$] to $120\ ^{\circ}\mathrm{C}$ [$393.15\ \mathrm{K}$]. Because dynamic viscosity spans more than two orders of magnitude across this interval [from $1.01\ \mathrm{Pa\cdot s}$ at $0\ ^{\circ}\mathrm{C}$ down to $6.86\times 10^{-3}\ \mathrm{Pa\cdot s}$ at $120\ ^{\circ}\mathrm{C}$], fitting raw pascal-seconds by unweighted least squares would effectively ignore every data point above $40\ ^{\circ}\mathrm{C}$. Both Arrhenius and VFT models are therefore fitted in $\ln \eta$ coordinates so equal percentage errors receive equal weight across the entire thermal range.
"""
    ),
    code(
        r"""oil_df = pd.read_csv(datasets.path("engine_oil_viscosity_temperature.csv"), comment="#")
T_oil_C = oil_df["temperature_C"].to_numpy()
T_oil_K = T_oil_C + 273.15
eta_oil = oil_df["viscosity_Pa_s"].to_numpy()

# Global Arrhenius fit in log-viscosity space: ln(eta) = lnA + (Ea / R) / T
slope_arr, lnA_arr = np.polyfit(1.0 / T_oil_K, np.log(eta_oil), 1)
Ea_global_kJ = slope_arr * tts.R_GAS / 1000.0
eta_arr_fit = np.exp(lnA_arr + slope_arr / T_oil_K)

# Constrained VFT fit in log-viscosity space: ln(eta) = lnA + B / (T - T0) with T0 < T_min
vft_popt, _ = optimize.curve_fit(
    lambda T_, lnA, B, T0: lnA + B / (T_ - T0),
    T_oil_K,
    np.log(eta_oil),
    p0=[-10.0, 1000.0, 150.0],
    bounds=([-30.0, 10.0, 1.0], [10.0, 2.0e4, float(T_oil_K.min() - 1.0)]),
)
lnA_vft, B_vft, T0_vft = (float(v) for v in vft_popt)
eta_vft_fit = np.exp(lnA_vft + B_vft / (T_oil_K - T0_vft))

rel_err_arr = 100.0 * (eta_arr_fit / eta_oil - 1.0)
rel_err_vft = 100.0 * (eta_vft_fit / eta_oil - 1.0)
rms_arr_pct = float(np.sqrt(np.mean(rel_err_arr**2)))
rms_vft_pct = float(np.sqrt(np.mean(rel_err_vft**2)))

# Local apparent activation energy from analytical VFT derivative Eq. (5.2)
Ea_app_kJ = (tts.R_GAS * B_vft * T_oil_K**2 / (T_oil_K - T0_vft) ** 2) / 1000.0

T_fine_K = np.linspace(T_oil_K.min(), T_oil_K.max(), 200)
fig, (ax1, ax2) = figure(1, 2, width=7.6, height=3.3)

ax1.semilogy(
    1000.0 / T_oil_K,
    eta_oil,
    "o",
    mfc="none",
    mec=COLORS["ink"],
    mew=1.2,
    label="Synthetic observations",
)
ax1.semilogy(
    1000.0 / T_fine_K,
    np.exp(lnA_arr + slope_arr / T_fine_K),
    "--",
    color=COLORS["crimson"],
    label=f"Arrhenius fit ($E_a = {Ea_global_kJ:.1f}$ kJ/mol)",
)
ax1.semilogy(
    1000.0 / T_fine_K,
    np.exp(lnA_vft + B_vft / (T_fine_K - T0_vft)),
    "-",
    color=COLORS["cobalt"],
    label=f"VFT fit ($B = {B_vft:.0f}$ K, $T_0 = {T0_vft:.0f}$ K)",
)
ax1.set(
    xlabel=r"Inverse temperature $1000 / T$ ($\mathrm{K^{-1}}$)",
    ylabel=r"Dynamic viscosity $\eta$ ($\mathrm{Pa\cdot s}$)",
    ylim=(4.0e-3, 3.2),
)
ax1.legend(loc="upper left", fontsize=7.8)
panel_label(ax1, "(a)", "Arrhenius vs. VFT oil viscosity")

ax2.axhline(0.0, color=COLORS["muted"], lw=0.8, ls=":")
ax2.plot(T_oil_C, rel_err_arr, "s--", mfc="none", color=COLORS["crimson"], label=f"Arrhenius (RMS {rms_arr_pct:.1f} %)")
ax2.plot(T_oil_C, rel_err_vft, "o-", mfc="none", color=COLORS["cobalt"], label=f"VFT (RMS {rms_vft_pct:.2f} %)")
ax2.set(
    xlabel=r"Temperature $T$ ($^{\circ}$C)",
    ylabel=r"Relative residual $100(\eta_{\mathrm{fit}}/\eta - 1)$ (%)",
    ylim=(-30.0, 26.0),
)
ax2.legend(loc="lower right", fontsize=7.8)
panel_label(ax2, "(b)", "Relative viscosity residuals")

show_figure(fig, "ch05_oil_vft_arrhenius")

print(f"Recovered VFT parameters: B = {B_vft:.1f} K (true 1100 K), T0 = {T0_vft:.1f} K (true 160 K)")
print(f"RMS relative error: Arrhenius = {rms_arr_pct:.2f} %, VFT = {rms_vft_pct:.2f} %")
print(f"Apparent activation energy Ea,app: {Ea_app_kJ[0]:.1f} kJ/mol at 0 C vs. {Ea_app_kJ[-1]:.1f} kJ/mol at 120 C")

assert abs(B_vft - 1100.0) / 1100.0 < 0.08
assert abs(T0_vft - 160.0) < 6.0
assert rms_vft_pct < 1.5 and rms_arr_pct > 10.0 * rms_vft_pct
assert Ea_app_kJ[0] > 2.0 * Ea_app_kJ[-1]
"""
    ),
    md(
        r"""
### How to Read Figure 5.1

- **Panel (a) — Arrhenius vs. VFT oil viscosity:** Viscosity is plotted on a logarithmic vertical scale against reciprocal temperature $1000/T$ in $\mathrm{K^{-1}}$ [hot $120\ ^{\circ}\mathrm{C}$ at left near $2.54\ \mathrm{K^{-1}}$, cold $0\ ^{\circ}\mathrm{C}$ at right near $3.66\ \mathrm{K^{-1}}$]. Open black circles show the **Tier 2 synthetic recovery observations**; the dashed crimson line is the global Arrhenius regression [$E_a \approx 36.6\ \mathrm{kJ/mol}$], and the solid cobalt curve is the pole-constrained VFT regression. On a compressed two-decade semi-log scale, a casual glance might judge the dashed crimson line "close enough"—a classic visual trap of multi-decade logarithmic axes.
- **Panel (b) — Relative viscosity residuals:** Plotting percentage discrepancy $100(\eta_{\mathrm{fit}}/\eta - 1)$ exposes the constitutive failure of Eq. (5.1). Arrhenius residuals trace an inverted-U arch exceeding $19\%$ to $27\%$ at the endpoints: a constant barrier overpredicts viscosity in the $30$ to $80\ ^{\circ}\mathrm{C}$ midrange while underpredicting true viscosity at both $0\ ^{\circ}\mathrm{C}$ and $120\ ^{\circ}\mathrm{C}$. By contrast, VFT residuals scatter randomly around $0\%$ with an RMS error of $1.11\%$, matching the $1\%$ synthetic noise floor.
- **Engineering interpretation of printed metrics:** The VFT solver recovers $B = 1079.6\ \mathrm{K}$ and $T_0 = 161.7\ \mathrm{K}$ (within $1.9\%$ and $1.7\ \mathrm{K}$ of ground truth) and explains why no single Arrhenius $E_a$ works: local apparent activation energy $E_{a,\mathrm{app}}(T)$ more than doubles upon cooling, rising from $25.9\ \mathrm{kJ/mol}$ at $120\ ^{\circ}\mathrm{C}$ to $53.9\ \mathrm{kJ/mol}$ at $0\ ^{\circ}\mathrm{C}$. Whenever a residual plot exhibits smooth arch curvature rather than random scatter, replace Arrhenius with VFT before sizing heat exchangers or cold-start pumps.

### 4.2 Case Study 2: Van Gurp-Palmen Diagnosis, Vertical Shifting, and WLF Master Curve (Tier 2 — Synthetic Teaching Dataset)

We next analyze `polystyrene_frequency_sweeps.csv`, a **Tier 2 synthetic recovery dataset** containing small-amplitude oscillatory shear (SAOS) sweeps at six temperatures [$150, 160, 170, 185, 200, 220\ ^{\circ}\mathrm{C}$] generated from a 7-mode Prony relaxation spectrum shifted with WLF constants $C_1 = 8.86$ and $C_2 = 101.6\ \mathrm{K}$ at $T_{\mathrm{ref}} = 170\ ^{\circ}\mathrm{C}$ [$443.15\ \mathrm{K}$] plus $2\%$ multiplicative measurement noise. Notice that each individual isothermal sweep spans only three decades of angular frequency [$0.1 \le \omega \le 100\ \mathrm{rad/s}$]. Following industrial best practice, we first verify thermorheological simplicity on a van Gurp-Palmen diagram, then build the master curve both without vertical shifting [$b_T = 1$] and with full entropic density-temperature vertical shifting (`vertical=True`).
"""
    ),
    code(
        r"""temps_K = np.array(sorted(curves_K))
densities_ps = {T_K: float(rho_fn(T_K)) for T_K in temps_K}

mc_horiz = tts.master_curve(curves_K, T_ref_K, vertical=False)
mc_full = tts.master_curve(curves_K, T_ref_K, vertical=True, densities=densities_ps)

laT_horiz = np.array([mc_horiz["log10_aT"][T_K] for T_K in temps_K])
laT_full = np.array([mc_full["log10_aT"][T_K] for T_K in temps_K])
bT_vals = np.array([mc_full["bT"][T_K] for T_K in temps_K])

wlf_horiz = tts.fit_wlf(temps_K, laT_horiz, T_ref_K)
wlf_full = tts.fit_wlf(temps_K, laT_full, T_ref_K)

cols6 = palette(len(temps_K))
markers6 = ("o", "s", "^", "D", "v", "P")

fig, (ax1, ax2) = figure(1, 2, width=7.6, height=3.4)

for idx, T_K in enumerate(temps_K):
    w_i, y_i = curves_K[T_K]
    cq = oscillatory.complex_quantities(w_i, y_i[:, 0], y_i[:, 1])
    T_C_label = f"{T_K - 273.15:.0f}" + r"$^{\circ}$C"
    ax1.semilogx(
        cq["G_star"] / mc_full["bT"][T_K],
        cq["delta_deg"],
        marker=markers6[idx],
        ls="none",
        mfc="none",
        mec=cols6[idx],
        mew=1.1,
        ms=4.5,
        label=T_C_label,
    )
    ax2.loglog(
        mc_full["omega_reduced"][T_K],
        mc_full["y"][T_K][:, 0],
        marker=markers6[idx],
        ls="none",
        mfc="none",
        mec=COLORS["cobalt"],
        mew=1.0,
        ms=4.1,
        label=r"Open symbols = $G'/b_T$" if idx == 0 else None,
    )
    ax2.loglog(
        mc_full["omega_reduced"][T_K],
        mc_full["y"][T_K][:, 1],
        marker="+",
        ls="none",
        color=COLORS["crimson"],
        mew=1.05,
        ms=4.8,
        label=r"Crosses ($+$) = $G''/b_T$" if idx == 0 else None,
    )

ax1.set(
    xlabel=r"Reduced complex modulus $|G^{\ast}| / b_T$ (Pa)",
    ylabel=r"Phase angle $\delta$ (deg)",
    ylim=(0.0, 95.0),
)
ax1.legend(loc="lower left", ncol=2, fontsize=7.5)
panel_label(ax1, "(a)", "Van Gurp–Palmen simplicity test")

slope_triangle(ax2, 2.0e-4, 8.0e3, slope=1.0, width_decades=0.55, label="Slope 1", above=True, color=COLORS["crimson"])
slope_triangle(ax2, 1.2e-3, 4.0, slope=2.0, width_decades=0.55, label="Slope 2", above=False, color=COLORS["cobalt"])
ax2.set(
    xlabel=r"Reduced frequency $a_T \omega$ (rad/s) at $170\ ^{\circ}\mathrm{C}$",
    ylabel=r"Reduced moduli $G'/b_T,\ G''/b_T$ (Pa)",
    ylim=(4.0e-1, 2.0e7),
)
ax2.legend(loc="lower right", fontsize=7.6)
panel_label(ax2, "(b)", "Polystyrene TTS master curve")

show_figure(fig, "ch05_ps_vgp_master")

# Second diagnostic figure: WLF shift factor curve and entropic vertical shift factor b_T
dT_grid = np.linspace(temps_K.min() - T_ref_K - 3.0, temps_K.max() - T_ref_K + 3.0, 200)
T_grid_K = T_ref_K + dT_grid
Ea_tangent = tts.R_GAS * np.log(10.0) * wlf_horiz["C1"] * (T_ref_K**2) / wlf_horiz["C2"]

fig2, (bx1, bx2) = figure(1, 2, width=7.6, height=3.3)
bx1.plot(
    temps_K - T_ref_K,
    laT_horiz,
    "o",
    mfc="none",
    mec=COLORS["ink"],
    mew=1.2,
    label=r"Empirical $\log_{10} a_T$ ($b_T = 1$)",
)
bx1.plot(
    temps_K - T_ref_K,
    laT_full,
    "s",
    mfc="none",
    mec=COLORS["cerulean"],
    mew=1.1,
    label=r"Empirical $\log_{10} a_T$ (with $b_T$)",
)
bx1.plot(
    dT_grid,
    tts.wlf(T_grid_K, wlf_horiz["C1"], wlf_horiz["C2"], T_ref_K),
    "-",
    color=COLORS["cobalt"],
    label=f"WLF fit ($C_1={wlf_horiz['C1']:.2f},\\ C_2={wlf_horiz['C2']:.1f}$ K)",
)
bx1.plot(
    dT_grid,
    tts.arrhenius(T_grid_K, Ea_tangent, T_ref_K),
    "--",
    color=COLORS["crimson"],
    label=r"Local Arrhenius tangent at $T_{\mathrm{ref}}$",
)
bx1.set(
    xlabel=r"Temperature offset $T - T_{\mathrm{ref}}$ (K)",
    ylabel=r"Shift factor $\log_{10} a_T$ ($-$)",
    ylim=(-3.5, 3.2),
)
bx1.legend(loc="upper right", fontsize=7.4)
panel_label(bx1, "(a)", "WLF vs. Arrhenius shift factor")

bx2.axhline(1.0, color=COLORS["muted"], lw=0.8, ls=":")
bx2.plot(temps_K - 273.15, temps_K / T_ref_K, "--", color=COLORS["crimson"], label=r"Pure thermal ratio $T / T_{\mathrm{ref}}$")
bx2.plot(temps_K - 273.15, bT_vals, "o-", mfc="none", color=COLORS["cobalt"], label=r"Full entropic $b_T = (\rho T)/(\rho_{\mathrm{ref}} T_{\mathrm{ref}})$")
bx2.set(
    xlabel=r"Temperature $T$ ($^{\circ}$C)",
    ylabel=r"Vertical modulus factor $b_T$ ($-$)",
    ylim=(0.94, 1.16),
)
bx2.legend(loc="upper left", fontsize=7.6)
panel_label(bx2, "(b)", "Entropic vertical factor")

show_figure(fig2, "ch05_wlf_shifts")

w_all = np.concatenate([mc_full["omega_reduced"][T_K] for T_K in temps_K])
decades_spanned = float(np.log10(w_all.max() / w_all.min()))
print(f"Master curve frequency span: {decades_spanned:.2f} decades (from 3.00 decades per isothermal sweep)")
print(f"WLF fit (bT = 1):      C1 = {wlf_horiz['C1']:.2f}, C2 = {wlf_horiz['C2']:.1f} K, RMS = {wlf_horiz['rms']:.4f}")
print(f"WLF fit (with bT):     C1 = {wlf_full['C1']:.2f}, C2 = {wlf_full['C2']:.1f} K, RMS = {wlf_full['rms']:.4f}")
print(f"Max |bT - 1| across 150..220 C: {np.max(np.abs(bT_vals - 1.0)):.4f}")

assert decades_spanned > 7.5
assert abs(wlf_horiz["C1"] - 8.86) < 0.8 and abs(wlf_horiz["C2"] - 101.6) < 12.0
assert wlf_horiz["rms"] < 0.03 and wlf_full["rms"] < 0.03
assert np.isclose(mc_full["bT"][T_ref_K], 1.0, atol=1e-12)
assert np.all((bT_vals > 0.94) & (bT_vals < 1.09))
"""
    ),
    md(
        r"""
### How to Read Figures 5.2 and 5.3

- **Figure 5.2(a) — Van Gurp-Palmen simplicity test:** Phase angle $\delta$ is plotted directly against vertically reduced complex modulus $\lvert G^{\ast}\rvert / b_T$ across all six temperatures [$150$ to $220\ ^{\circ}\mathrm{C}$, distinct open symbols colored cool-to-warm] *before* any horizontal shift factor is applied. Every temperature falls onto one single-valued trajectory: at high stiffness [$\lvert G^{\ast}\rvert / b_T \approx 10^5$ to $10^6\ \mathrm{Pa}$, probed by cold $150$ to $160\ ^{\circ}\mathrm{C}$ sweeps], $\delta$ dips into an entanglement rubbery minimum near $14^{\circ}$ where elastic storage dominates [$G' \gg G''$]; as $\lvert G^{\ast}\rvert / b_T$ drops below $10^4\ \mathrm{Pa}$ (probed by hot $200$ to $220\ ^{\circ}\mathrm{C}$ sweeps), reptation disentangles the chains and $\delta$ rises monotonically toward the Newtonian viscous ceiling of $90^{\circ}$. This clean overlap certifies thermorheological simplicity.
- **Figure 5.2(b) — Polystyrene TTS master curve:** Applying the chained pairwise horizontal shifts aligns all six three-decade sweeps into a seamless master curve spanning **8.17 decades** of reduced frequency $a_T \omega$ at $170\ ^{\circ}\mathrm{C}$. Open cobalt symbols [$G'/b_T$] and crimson `$+$` crosses [$G''/b_T$] resolve three distinct physical regimes on one plot:
  1. The low-frequency **terminal liquid zone** [$a_T \omega < 3\times 10^{-2}\ \mathrm{rad/s}$], where $G''/b_T$ dominates with slope $1$ while $G'/b_T$ follows slope $2$ (giving zero-shear viscosity $\eta_0 = \lim_{\omega\to 0} G''/\omega$ without hours-long low-frequency waiting);
  2. The **terminal crossover** near $a_T \omega_c \approx 0.19\ \mathrm{rad/s}$ [$\tau_d \approx 1/\omega_c \approx 5.2\ \mathrm{s}$ characteristic disentanglement time at $170\ ^{\circ}\mathrm{C}$]; and
  3. The broad **rubbery entanglement plateau** [$1 \le a_T \omega \le 10^3\ \mathrm{rad/s}$, $G_N^0 \sim 10^6\ \mathrm{Pa}$] transitioning toward glassy Rouse modes above $10^3\ \mathrm{rad/s}$.
- **Figure 5.3(a) — WLF vs. Arrhenius shift factor:** Empirical shifts $\log_{10} a_T$ span more than five orders of magnitude across just $70\ \mathrm{K}$ [from $+2.17$ at $150\ ^{\circ}\mathrm{C}$ to $-2.92$ at $220\ ^{\circ}\mathrm{C}$]. Comparing the solid cobalt WLF curve against the dashed crimson local Arrhenius tangent at $T_{\mathrm{ref}} = 170\ ^{\circ}\mathrm{C}$ demonstrates why constant-$E_a$ extrapolation fails near $T_g$: at $150\ ^{\circ}\mathrm{C}$ [$T - T_{\mathrm{ref}} = -20\ \mathrm{K}$], the Arrhenius tangent already underpredicts $\log_{10} a_T$ by roughly $0.45$ decades (nearly a threefold viscosity error). Including $b_T$ refines the WLF RMS residual to $0.0036$ decades.
- **Figure 5.3(b) — Entropic vertical factor:** The dashed crimson line shows the pure thermal ratio $T / T_{\mathrm{ref}}$ [climbing $+11.3\%$ from $170$ to $220\ ^{\circ}\mathrm{C}$], whereas the solid cobalt line incorporates melt thermal expansion $\rho(T)/\rho_{\mathrm{ref}}$, reducing the net change in $b_T$ to $+7.8\%$ at $220\ ^{\circ}\mathrm{C}$ and $-3.3\%$ at $150\ ^{\circ}\mathrm{C}$.
"""
    ),
    md(
        r"""
## 5. Conceptual Exploration & Self-Check Questions

Examine two asymptotic limits of Eqs. (5.1)-(5.5) to consolidate physical intuition:
1. **Far-above-glass Arrhenius reduction:** When $T_{\mathrm{ref}} \gg T_0$ so $C_2 = T_{\mathrm{ref}} - T_0$ is much larger than temperature excursions $\lvert T - T_{\mathrm{ref}}\rvert$, expanding the WLF denominator $C_2 + (T - T_{\mathrm{ref}}) \approx C_2 (T / T_{\mathrm{ref}})$ transforms Eq. (5.4) directly into Eq. (5.1) with local activation energy $E_a(T_{\mathrm{ref}}) = R (\ln 10) C_1 T_{\mathrm{ref}}^2 / C_2$. Thus Arrhenius behavior is not a competing theory to WLF/VFT—it is simply the small-$\Delta T$, far-above-$T_0$ tangent limit of free-volume dynamics.
2. **Approach to vitrification (**$T \to T_0^+$**):** As temperature drops toward $T_{\mathrm{ref}} - C_2 = T_0$, both $\eta(T)$ in Eq. (5.2) and $a_T(T)$ in Eq. (5.4) diverge super-exponentially while density $\rho(T)$ and vertical factor $b_T$ change by only a few percent. Consequently, a chilled skin layer adjacent to a steel injection-mold wall freezes polymer chain orientation almost instantaneously without any comparable jump in glassy modulus magnitude.

### Key Takeaways for Industrial Practice

- **Always screen with van Gurp-Palmen before shifting:** Plot $\delta$ versus $\lvert G^{\ast}\rvert / b_T$ across all measured temperatures first. Only when all sweeps collapse onto a single curve is horizontal TTS physically valid.
- **Use VFT or WLF—never single-slope Arrhenius—within** $100\ \mathrm{K}$ **of** $T_g$: Inspect relative percentage viscosity residuals rather than judging visual closeness on compressed multi-decade semi-log plots.
- **Convert temperatures to kelvin at ingestion and bound regression poles:** Enforce $T_0 < T_{\min}$ in VFT fits and $C_2 > T_{\mathrm{ref}} - T_{\min}$ in WLF fits so nonlinear optimizers can never cross the free-volume singularity.
- **Account for both** $a_T$ **and** $b_T$ **when mapping zero-shear viscosity:** Remember that $\eta_0(T) = a_T b_T \eta_0(T_{\mathrm{ref}})$, whereas phase-angle criteria [$\tan\delta$, crossover $\omega_c = \omega_{c,\mathrm{ref}} / a_T$] depend on $a_T$ alone for $\tan\delta$ and horizontal shifting for frequency.
- **Choose temperature step sizes to preserve** $0.5$ **to** $1.0$ **decade of overlap:** Tighten steps to $5\ \mathrm{K}$ near $T_g$ where $a_T$ varies steeply, and widen steps to $15$ to $20\ \mathrm{K}$ at high melt temperatures to prevent random-walk chaining drift.

<details>
<summary><b>Self-Check Question 1:</b> Suppose you test an immiscible polymer blend (e.g., polycarbonate/ABS) across five temperatures and run <code>tts.master_curve</code> on storage modulus data alone. The shifted storage curves look visually smooth, yet loss modulus curves fail to superpose and the van Gurp-Palmen trajectories split into five separate branches. What microscopic mechanism is occurring, and can the shifted curve be trusted to predict zero-shear viscosity?</summary>

**Answer:** Each phase in an immiscible blend possesses its own distinct glass-transition temperature $T_{g,\alpha}$ and monomeric friction factor, and droplet-matrix interfacial tension adds an additional shape-relaxation mode scaling with matrix viscosity and interfacial tension. Because at least two distinct thermal shift factors $a_{T,1}(T) \ne a_{T,2}(T)$ act simultaneously, the blend is **thermorheologically complex**. Optimizing horizontal shifts on $G'$ alone artificially slides gently sloping plateau segments end-to-end, masking failure on $G'$ while leaving $G''$ misaligned and splitting $\delta$ versus $\lvert G^{\ast}\rvert / b_T$ transversely on the van Gurp-Palmen diagram. The resulting pseudo-master curve violates Kramers-Kronig linear viscoelastic causality and will severely mispredict terminal viscosity and long-time stress relaxation.

</details>

<details>
<summary><b>Self-Check Question 2:</b> A lubrication engineer measures hydraulic oil viscosity only across a warm operating window from $70\ ^{\circ}\mathrm{C}$ to $120\ ^{\circ}\mathrm{C}$, fits an Arrhenius straight line, and extrapolates it down to $-10\ ^{\circ}\mathrm{C}$ to specify electric motor torque for an outdoor winter starter pump. Will the motor be oversized or undersized, and by what physical mechanism?</summary>

**Answer:** The starter motor will be **severely undersized**. By Eq. (5.2), cooperative free-volume contraction causes the local apparent activation energy $E_{a,\mathrm{app}}(T) = R B T^2 / (T - T_0)^2$ to grow quadratically with $T / (T - T_0)$ upon cooling toward $T_0$. An Arrhenius line calibrated between $70\ ^{\circ}\mathrm{C}$ and $120\ ^{\circ}\mathrm{C}$ locks in the shallow high-temperature slope and misses the upward VFT curvature completely, underpredicting true $-10\ ^{\circ}\mathrm{C}$ viscosity—and therefore required shaft torque and suction pressure drop—often by factors of three to ten.

</details>

<details>
<summary><b>Self-Check Question 3:</b> You need to qualify an elastomeric engine-mount compound at service temperature $T_{\mathrm{ref}} = 25\ ^{\circ}\mathrm{C}$ [$298.15\ \mathrm{K}$] against an acoustic vibration specification at $f = 5000\ \mathrm{Hz}$ [$\omega_{\mathrm{target}} = 2\pi f = 3.14\times 10^4\ \mathrm{rad/s}$], using a rotational torsional rheometer limited to $\omega_{\max} = 100\ \mathrm{rad/s}$. Should you heat or cool the elastomer during SAOS sweeps, and if its WLF constants at $25\ ^{\circ}\mathrm{C}$ are $C_1 = 6.5$ and $C_2 = 85.0\ \mathrm{K}$, what test temperature reaches $\omega_{\mathrm{target}}$ at $\omega = 100\ \mathrm{rad/s}$?</summary>

**Answer:** You must **cool** the elastomer below $25\ ^{\circ}\mathrm{C}$. Reaching reduced frequency $a_T \omega = 3.14\times 10^4\ \mathrm{rad/s}$ using an instrument frequency $\omega = 100\ \mathrm{rad/s}$ requires $a_T = 314.2$, or $\log_{10} a_T = +2.497 > 0$. Cooling slows molecular segmental motion so a $100\ \mathrm{rad/s}$ mechanical oscillation probes the same short dimensionless Deborah-number regime [$\omega \tau_i$] that $3.14\times 10^4\ \mathrm{rad/s}$ probes at $25\ ^{\circ}\mathrm{C}$. Solving Eq. (5.4), $2.497 = -6.5 \Delta T / (85.0 + \Delta T)$, gives $212.2 + 2.497 \Delta T = -6.5 \Delta T \implies 8.997 \Delta T = -212.2 \implies \Delta T = -23.6\ \mathrm{K}$, so cooling to $T \approx +1.4\ ^{\circ}\mathrm{C}$ [$274.6\ \mathrm{K}$] reaches the $5\ \mathrm{kHz}$ acoustic response cleanly within the rotational rheometer's safe frequency window.

</details>
"""
    ),
    md(
        r"""
## 6. Exercises

1. **[Verify] Reference-Temperature Invariance of WLF Constants:** Derive and implement a function `wlf_re_reference(C1, C2, T_ref, T_new)` that transforms WLF constants from $T_{\mathrm{ref}}$ to a new reference temperature $T_{\mathrm{new}}$ via $C_{2,\mathrm{new}} = C_2 + T_{\mathrm{new}} - T_{\mathrm{ref}}$ and $C_{1,\mathrm{new}} = C_1 C_2 / C_{2,\mathrm{new}}$. For $C_1 = 8.86$ and $C_2 = 101.6\ \mathrm{K}$ at $T_{\mathrm{ref}} = 443.15\ \mathrm{K}$ (corresponding to $170\ ^{\circ}\mathrm{C}$ reference) shifted to $T_{\mathrm{new}} = 473.15\ \mathrm{K}$ (corresponding to $200\ ^{\circ}\mathrm{C}$ reference), verify numerically that $C_1 C_2$ and $T_0 = T_{\mathrm{ref}} - C_2$ are invariant and that $\log_{10} a_T(T; T_{\mathrm{new}})$ equals $\log_{10} a_T(T; T_{\mathrm{ref}}) - \log_{10} a_T(T_{\mathrm{new}}; T_{\mathrm{ref}})$ to machine precision across $150$ to $220\ ^{\circ}\mathrm{C}$.
2. **[Diagnose] Hot-Range Arrhenius Extrapolation Bias & Mold-Cooling Sensitivity:** Fit an Arrhenius model exclusively to the hot operating window from $60$ to $120\ ^{\circ}\mathrm{C}$ of `engine_oil_viscosity_temperature.csv` and quantify the ratio of predicted-to-actual viscosity at $0\ ^{\circ}\mathrm{C}$ compared with VFT. Then, using the fitted WLF model of `polystyrene_frequency_sweeps.csv` with longest relaxation mode $\tau_{\max} = 20\ \mathrm{s}$ at $170\ ^{\circ}\mathrm{C}$, compute by what factor $\tau_{\max}$ changes between a $220\ ^{\circ}\mathrm{C}$ melt core and a $150\ ^{\circ}\mathrm{C}$ chilled mold skin.
3. **[Extend — Implement It Yourself] Detecting Thermorheological Complexity on a van Gurp-Palmen Plot:** Synthesize a two-mode viscoelastic liquid with $g_1 = 2.0\times 10^5\ \mathrm{Pa}, \tau_{1,\mathrm{ref}} = 0.02\ \mathrm{s}$ and $g_2 = 4.0\times 10^4\ \mathrm{Pa}, \tau_{2,\mathrm{ref}} = 2.0\ \mathrm{s}$ at $T_{\mathrm{ref}} = 443.15\ \mathrm{K}$ across five temperatures from $150$ to $210\ ^{\circ}\mathrm{C}$ for two cases: (a) thermorheologically simple with $E_{a,1} = E_{a,2} = 85\ \mathrm{kJ/mol}$ and (b) thermorheologically complex with $E_{a,1} = 45\ \mathrm{kJ/mol}$ and $E_{a,2} = 135\ \mathrm{kJ/mol}$. Quantify the transverse phase-angle spread $\Delta \delta$ in degrees at fixed $\lvert G^{\ast}\rvert = 3.0\times 10^4\ \mathrm{Pa}$ to build an automated TTS acceptance gate.
"""
    ),
]
