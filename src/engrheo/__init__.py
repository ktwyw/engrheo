"""engrheo — Rheology for engineers: readable, validated Python for flow curves, rheometer corrections,
viscoelasticity, thixotropy, suspensions, extensional rheology, and non-Newtonian process design.

Modules
-------
models        steady-shear models (Newtonian, power law, Cross, Carreau(-Yasuda), Sisko, Bingham, HB, Casson)
fitting       flow-curve fitting in log space with uncertainties; model comparison by AIC / AICc
geometry      rheometer conversions, operating windows, and corrections (cone-plate, parallel plates, Couette,
              capillary, vane; Weissenberg-Rabinowitsch, Krieger-Elrod, Bagley, Mooney, Fann 35 / API)
flows         non-Newtonian pipe, slit, and mixing flows: profiles, Metzner-Reed, Dodge-Metzner, caverns, swell
viscoelastic  linear viscoelastic models, discrete spectra, Boltzmann superposition, interconversion, NNLS/Tikhonov
oscillatory   complex modulus, crossover, LVE limit, Winter-Chambon gel point, moduli from waveforms, Cox-Merz
tts           time-temperature superposition: horizontal & vertical shift factors, master curves, WLF, Arrhenius, VFT
constitutive  UCM/Oldroyd-B, Giesekus, linear & exponential PTT: start-up, steady shear, extension, LAOS
laos          phase-aligned Fourier harmonics and Ewoldt-Hosoi-McKinley Chebyshev decomposition
thixotropy    structural-kinetics model: build-up, breakdown, rest recovery, hysteresis loops
suspensions   Einstein, Batchelor, Krieger-Dougherty, Quemada, Farris bimodal packing
extensional   Trouton ratio, Newtonian and elasto-capillary thinning (CaBER) analysis
polymers      molar-mass scaling, entanglement molar mass (Ferry & Doi-Edwards), ISO 1133 / ASTM D1238 MFI
datasets      21 bundled synthetic teaching datasets modeled after industrial materials
plotting      lazy-loaded publication figure style (Josey et al., Nature 636, 635-639, 2024)
"""

from __future__ import annotations

__version__ = "1.2.0"

from . import (
    constitutive,
    datasets,
    extensional,
    fitting,
    flows,
    geometry,
    laos,
    models,
    oscillatory,
    polymers,
    suspensions,
    thixotropy,
    tts,
    viscoelastic,
)

_PLOTTING_EXPORTS = {
    "COLORS",
    "JOSEY_CMAP",
    "JOSEY_COLORS",
    "JOSEY_RGB",
    "LINE_CYCLE",
    "figure",
    "palette",
    "panel_label",
    "set_plot_style",
    "slope_triangle",
    "use_style",
}

__all__ = [
    "constitutive",
    "datasets",
    "extensional",
    "fitting",
    "flows",
    "geometry",
    "laos",
    "models",
    "oscillatory",
    "plotting",
    "polymers",
    "suspensions",
    "thixotropy",
    "tts",
    "viscoelastic",
    "__version__",
]


def __getattr__(name: str):
    if name == "plotting":
        import importlib

        _plotting = importlib.import_module(".plotting", __name__)
        globals()["plotting"] = _plotting
        return _plotting
    if name in _PLOTTING_EXPORTS:
        import importlib

        _plotting = importlib.import_module(".plotting", __name__)
        globals()["plotting"] = _plotting
        return getattr(_plotting, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
