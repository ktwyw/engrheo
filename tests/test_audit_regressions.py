"""Regression tests for all scientific, numerical, parity, and scale-invariance audit items (A1-A10)."""

from __future__ import annotations

import subprocess
import sys

import numpy as np
import pytest

from engrheo import (
    constitutive,
    datasets,
    extensional,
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


def test_a1_laos_phase_shift_and_cosine_invariance():
    t = np.linspace(0.0, 2.0 * np.pi, 1024, endpoint=False)
    g0, Gs, cs = 0.6, 150.0, 1.2
    for phi0 in (0.0, 0.42, -1.15, 0.5 * np.pi):
        strain = g0 * np.sin(t + phi0) + 0.02
        stress = Gs * ((g0 * np.sin(t + phi0)) + cs * (g0 * np.sin(t + phi0)) ** 3) + 1.5
        res = laos.chebyshev(t, strain, stress, omega=1.0)
        assert res["G_L"] == pytest.approx(Gs * (1.0 + cs * g0**2), rel=1e-11)
        assert res["G_M"] == pytest.approx(Gs, rel=1e-11)
        assert res["S"] == pytest.approx((cs * g0**2) / (1.0 + cs * g0**2), rel=1e-11)
        assert res["T"] == 0.0

    # Purely viscous dashpot produces S == 0.0 without IEEE roundoff blow-up
    visc_res = laos.chebyshev(t, g0 * np.sin(t), 12.0 * g0 * np.cos(t), omega=1.0)
    assert visc_res["S"] == 0.0 and visc_res["T"] == pytest.approx(0.0, abs=1e-12)


def test_a2_fanning_bingham_laminar_high_bingham_number():
    rho, D, R = 1200.0, 0.10, 0.05
    for tau_y, mu_p, V in ((50.0, 0.05, 0.5), (500.0, 0.2, 0.1), (2000.0, 0.5, 0.05)):
        Re = rho * V * D / mu_p
        He = flows.hedstrom(rho, D, tau_y, mu_p)
        assert He / Re > 15.0  # above the 12.699 spurious-root threshold
        f = flows.fanning_bingham_laminar(Re, He)
        exact = flows.pipe_hb(tau_y, mu_p, 1.0, R, Q=V * np.pi * R**2)
        assert f == pytest.approx(exact["tau_w"] / (0.5 * rho * V**2), rel=1e-10)


def test_a3_thixotropy_zero_rest_stress_and_signed_rate_parity():
    p = thixotropy.Params(tau_y=25.0, eta_inf=0.1, d_eta=1.5, k_build=0.01, k_break=0.02)
    assert thixotropy.stress(p, 0.8, 0.0) == 0.0
    assert thixotropy.stress(p, 0.8, -5.0) == pytest.approx(-thixotropy.stress(p, 0.8, 5.0), rel=1e-15)
    assert thixotropy.equilibrium_structure(p, -5.0) == pytest.approx(thixotropy.equilibrium_structure(p, 5.0))

    # Verify cement_paste_step_test.csv has identically zero active shear stress during rest (600 <= t < 900)
    data = np.loadtxt(datasets.path("cement_paste_step_test.csv"), delimiter=",", comments="#", skiprows=3)
    rest_mask = data[:, 1] == 0.0
    assert np.count_nonzero(rest_mask) == 300
    assert np.all(data[rest_mask, 2] == 0.0)


def test_a4_nonmonotonic_cross_rejected():
    with pytest.raises(ValueError, match="non-monotonic"):
        models.stress("cross", 1.0, 10.0, 0.0, 1.0, 1.5)
    with pytest.raises(ValueError, match="non-monotonic"):
        models.rate_from_stress("cross", 6.0, 10.0, 0.0, 1.0, 1.5)


def test_a5_lve_limit_first_point_scatter_no_wraparound():
    strains = np.array([1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2, 1e-1])
    gp = np.array([900.0, 1050.0, 1050.0, 1000.0, 800.0, 400.0, 100.0])  # plateau mean 1000, target 950
    lim = oscillatory.lve_limit(strains, gp, tolerance=0.05, n_plateau=3)
    assert 3e-3 < lim < 1e-2


def test_a6_signed_and_zero_rate_parity_and_symmetric_pipe_profiles():
    for name, p in (
        ("newtonian", (1.5,)),
        ("power_law", (2.5, 0.6)),
        ("carreau", (12.0, 0.1, 2.0, 0.4)),
        ("carreau_yasuda", (12.0, 0.1, 2.0, 1.5, 0.4)),
        ("cross", (12.0, 0.1, 2.0, 0.8)),
        ("sisko", (0.1, 2.5, 0.6)),
        ("bingham", (4.0, 0.5)),
        ("herschel_bulkley", (4.0, 1.5, 0.6)),
        ("casson", (4.0, 0.3)),
    ):
        t_pos = models.stress(name, 2.0, *p)
        t_neg = models.stress(name, -2.0, *p)
        assert t_neg == pytest.approx(-t_pos, rel=1e-15), name
        assert models.stress(name, 0.0, *p) == 0.0, name
        assert models.viscosity(name, -2.0, *p) == pytest.approx(models.viscosity(name, 2.0, *p), rel=1e-15), name

    for m_nl in (
        [constitutive.Mode(50.0, 0.4, "ucm")],
        [constitutive.Mode(50.0, 0.4, "giesekus", alpha=0.25)],
        [constitutive.Mode(50.0, 0.4, "ptt", eps=0.15, ptt_form="exponential")],
    ):
        t = np.linspace(0.0, 1.0, 21)
        s0 = constitutive.startup_shear(m_nl, 0.0, t, eta_s=1.0)
        assert np.all(np.isfinite(s0["eta_plus"])) and s0["eta_plus"][0] == pytest.approx(1.0)
        sp = constitutive.startup_shear(m_nl, 2.0, t)
        sn = constitutive.startup_shear(m_nl, -2.0, t)
        assert np.allclose(sn["stress"], -sp["stress"], rtol=1e-12)
        assert np.allclose(sn["N1"], sp["N1"], rtol=1e-12)
        assert np.allclose(sn["eta_plus"], sp["eta_plus"], rtol=1e-12)
        assert constitutive.steady_shear(m_nl, [0.0], eta_s=2.0)["eta"][0] == pytest.approx(52.0)
        e0 = constitutive.startup_extension(m_nl, 0.0, t, eta_s=2.0)
        assert np.all(np.isfinite(e0["eta_E_plus"])) and e0["eta_E_plus"][0] == pytest.approx(6.0)

    r_sym = np.linspace(-0.02, 0.02, 41)
    u_hb = flows.velocity_hb(r_sym, 10.0, 1.2, 0.6, 0.02, 2500.0)
    u_pl = flows.velocity_power_law(r_sym, 1.2, 0.6, 0.02, 2500.0)
    assert u_hb[0] == pytest.approx(0.0, abs=1e-15) and u_hb[-1] == pytest.approx(0.0, abs=1e-15)
    assert np.allclose(u_hb, u_hb[::-1], rtol=1e-14)
    assert np.allclose(u_pl, u_pl[::-1], rtol=1e-14)


def test_a7_caber_elastocapillary_regime_and_breakup_guard():
    t = np.linspace(0.0, 0.15, 61)
    lam_e, sig = 0.015, 0.062
    D = 3e-4 * np.exp(-t / (3.0 * lam_e))
    eta_ec = extensional.apparent_extensional_viscosity(t, D, sig, regime="elastocapillary")
    eta_nw = extensional.apparent_extensional_viscosity(t, D, sig, regime="newtonian")
    assert np.nanmedian(eta_ec / eta_nw) == pytest.approx(1.0 / (2 * 0.7127 - 1.0), rel=1e-12)
    with pytest.raises(ValueError, match="strictly positive"):
        extensional.fit_elastocapillary(np.array([0.0, 0.1, 0.2]), np.array([1e-4, 5e-5, 0.0]))


def test_a9_scale_invariance_and_modern_tanner_swell():
    q_ref = flows.pipe_hb(12.0, 0.8, 0.65, 0.025, dp_per_L=1800.0)["Q"]
    for scale in (1.0e-15, 1.0e-6, 1.0, 1.0e6, 1.0e12):
        rec = flows.pipe_hb(12.0 * scale, 0.8 * scale, 0.65, 0.025, Q=q_ref)
        assert rec["dp_per_L"] / scale == pytest.approx(1800.0, rel=1e-10)
    assert flows.tanner_swell(0.0, 1e4) == pytest.approx(1.13, rel=1e-15)


def test_a10_descending_frequency_and_domain_guards():
    w = np.logspace(-1, 2, 25)
    gp, gpp = viscoelastic.moduli([1e4], [0.1], w)
    assert oscillatory.crossover(w[::-1], gp[::-1], gpp[::-1]) == pytest.approx(oscillatory.crossover(w, gp, gpp))
    es = oscillatory.complex_quantities(w, gp, gpp)["eta_star"]
    r_cm = oscillatory.cox_merz_ratio([1.0, 10.0], [900.0, 500.0], w[::-1], es[::-1])
    r_cm_asc = oscillatory.cox_merz_ratio([1.0, 10.0], [900.0, 500.0], w, es)
    assert np.allclose(r_cm, r_cm_asc, rtol=1e-14)

    # Non-crossing tan(delta) returns None instead of times[-1]
    t_nc = np.linspace(0, 30, 15)
    td_nc = np.column_stack([2.0 * np.ones_like(t_nc), 1.0 * np.ones_like(t_nc)])
    assert oscillatory.gel_point(t_nc, td_nc) is None

    # Solid SpectrumFit has infinite zero-shear viscosity
    gp_s, gpp_s = viscoelastic.moduli([2e3], [0.2], w, Ge=400.0)
    sfit = viscoelastic.fit_spectrum(w, gp_s, gpp_s, tau=[0.2], solid=True)
    assert np.isinf(sfit.eta0) and sfit.Je0 == pytest.approx(1.0 / 400.0, rel=1e-6)

    # Non-overlapping TTS curves raise ValueError instead of silently returning 0.0
    with pytest.raises(ValueError, match="overlap"):
        tts.shift_factor([1.0, 2.0, 3.0], [10.0, 9.0, 8.0], [1e5, 2e5, 3e5], [10.0, 9.0, 8.0], bounds=(-1.0, 1.0))


def test_lazy_plotting_does_not_import_matplotlib_on_engrheo_import():
    code = (
        "import sys, engrheo; "
        "assert 'matplotlib' not in sys.modules; "
        "assert engrheo.__version__ == '1.2.0'; "
        "assert callable(engrheo.use_style); "
        "assert hasattr(engrheo.plotting, 'panel_label')"
    )
    subprocess.check_call([sys.executable, "-c", code])


def test_v120_second_pass_audit_regressions():
    from scipy import integrate as sp_integrate

    from engrheo import fitting
    from engrheo._common import log_slope

    # 1. Exact pi^3 Solomon-Elson-Nienow-Pace spherical cavern torque integral + (Po, rho) mode
    dc = flows.cavern_diameter(power=250.0, N=3.0, D=0.20, tau_y=20.0)
    rc = 0.5 * dc
    torque_sphere = sp_integrate.quad(
        lambda th: 2.0 * np.pi * (rc * np.sin(th)) * 20.0 * (rc**2 * np.sin(th)), 0.0, np.pi, epsrel=1e-13
    )[0]
    assert 2.0 * np.pi * 3.0 * torque_sphere == pytest.approx(250.0, rel=1e-12)
    dc_po = flows.cavern_diameter(None, N=3.0, D=0.20, tau_y=20.0, Po=2.0, rho=1200.0)
    p_po = 2.0 * 1200.0 * (3.0**3) * (0.20**5)
    assert dc_po == pytest.approx(flows.cavern_diameter(p_po, N=3.0, D=0.20, tau_y=20.0), rel=1e-14)
    with pytest.raises(ValueError):
        flows.cavern_diameter(100.0, N=3.0, D=0.20, tau_y=20.0, Po=2.0, rho=1200.0)

    # 2. constitutive.startup_shear & startup_extension with t[0] > 0 integrate from rest at t = 0
    m_ucm = [constitutive.Mode(80.0, 0.5, "ucm")]
    t_log = np.logspace(-2, 1, 20)
    s_pos = constitutive.startup_shear(m_ucm, 1.0e-7, t_log, eta_s=2.0)
    s_zero = constitutive.startup_shear(m_ucm, 0.0, t_log, eta_s=2.0)
    assert np.allclose(s_pos["eta_plus"], s_zero["eta_plus"], rtol=1e-6)
    e_pos = constitutive.startup_extension(m_ucm, 1.0e-7, t_log, eta_s=2.0)
    e_zero = constitutive.startup_extension(m_ucm, 0.0, t_log, eta_s=2.0)
    assert np.allclose(e_pos["eta_E_plus"], e_zero["eta_E_plus"], rtol=1e-6)
    st_1d = constitutive.steady_shear(m_ucm, 1.5)
    assert st_1d["rate"].shape == (1,) and st_1d["eta"].shape == (1,)

    # 3. Periodic duplicate-endpoint deduplication & rank guard in LAOS / waveform moduli
    m_gies = [constitutive.Mode(100.0, 0.4, "giesekus", alpha=0.3)]
    cyc = constitutive.laos_shear(m_gies, 1.2, 3.0, n_cycles=16, points_per_cycle=128)
    c_with_ep = laos.chebyshev(cyc["t"], cyc["strain"], cyc["stress"], omega=3.0)
    c_no_ep = laos.chebyshev(cyc["t"][:-1], cyc["strain"][:-1], cyc["stress"][:-1], omega=3.0)
    assert c_with_ep["S"] == pytest.approx(c_no_ep["S"], abs=1e-13)
    assert c_with_ep["G_L"] == pytest.approx(c_no_ep["G_L"], rel=1e-13)
    m_with_ep = oscillatory.moduli_from_waveforms(cyc["t"], cyc["strain"], cyc["stress"], omega=3.0)
    m_no_ep = oscillatory.moduli_from_waveforms(cyc["t"][:-1], cyc["strain"][:-1], cyc["stress"][:-1], omega=3.0)
    assert m_with_ep["Gp"] == pytest.approx(m_no_ep["Gp"], rel=1e-13)
    with pytest.raises(ValueError, match="samples"):
        t_short = np.linspace(0.0, 2.0 * np.pi, 10, endpoint=False)
        laos.harmonics(t_short, np.sin(t_short), np.sin(t_short), omega=1.0, n_max=9)

    # 4. log_slope negative/zero/mismatched rejection (no silent NaN)
    with pytest.raises(ValueError):
        log_slope([1.0, 2.0, 3.0], [1.0, -2.0, 3.0])
    with pytest.raises(ValueError):
        log_slope([1.0, 2.0, 3.0], [1.0, 2.0, 3.0, 4.0])

    # 5. Descending flow-curve fit seeding & AICc model comparison
    r_desc = np.logspace(2, -2, 25)
    tau_desc = models.stress("carreau", r_desc, 25.0, 0.01, 3.0, 0.35)
    fit_desc = fitting.fit_flow_curve(r_desc, tau_desc, "carreau")
    assert fit_desc.params["eta0"] == pytest.approx(25.0, rel=1e-6)
    assert "AICc" in str(fit_desc)
    fits_aicc, tbl_aicc = fitting.compare_models(r_desc, tau_desc, ("power_law", "carreau"), criterion="aicc")
    assert fits_aicc[0].model == "carreau" and "delta AICc" in tbl_aicc

    # 6. Dzuy-Boger cylindrical vane & VFT viscosity fitting + strict TTS density keys
    assert geometry.vane(0.5 * np.pi * (0.02**3) * (2.0 + 1.0 / 3.0) * 50.0, 0.02, 0.04) == pytest.approx(50.0)
    T_k = np.linspace(273.15, 393.15, 10)
    vft_fit = tts.fit_vft(T_k, tts.vft(T_k, 6e-5, 1100.0, 160.0))
    assert vft_fit["B"] == pytest.approx(1100.0, rel=1e-8) and vft_fit["T0"] == pytest.approx(160.0, rel=1e-8)
    with pytest.raises(ValueError, match="missing"):
        tts.master_curve(
            {300.0: ([1.0, 10.0], [100.0, 200.0]), 320.0: ([1.0, 10.0], [80.0, 160.0])},
            300.0,
            vertical=True,
            densities={300.0: 950.0},
        )

    # 7. NaN / Inf rejection and Cross stress-asymptote guard
    with pytest.raises(ValueError, match="finite"):
        models.carreau(np.nan, 10.0, 0.0, 1.0, 0.5)
    with pytest.raises(ValueError, match="tau_max"):
        models.rate_from_stress("cross", 15.0, 10.0, 0.0, 1.0, 1.0)


def test_extra_modules_domain_checks():
    with pytest.raises(ValueError):
        suspensions.einstein(-0.05)
    with pytest.raises(ValueError):
        polymers.entanglement_molar_mass(1e5, 900.0, 450.0, convention="unknown")
    win = geometry.measurable_window([0.1, 10.0, 1000.0], R=0.025, theta=np.radians(1.0))
    assert np.all(win["eta_max_torque"] > win["eta_min_torque"])


def test_author_affiliation_and_metadata_compliance():
    from pathlib import Path

    root = Path(__file__).resolve().parents[1]
    for rel in ("README.md", "CITATION.cff", "myst.yml", "docs/intro.md"):
        txt = (root / rel).read_text(encoding="utf-8")
        assert "School of Engineering, Nazarbayev University, Astana, Kazakhstan" in txt, rel
        assert "School of Engineering and Digital Sciences" not in txt, rel
        assert "wangyanwei@gmail.com" in txt, rel
        assert "https://research.nu.edu.kz/en/persons/yanwei-wang/" in txt, rel
        assert "0000-0002-8488-9833" in txt, rel

    readme = (root / "README.md").read_text(encoding="utf-8")
    for dead in ("ktwyw/engmath", "ktwyw/engstat", "ktwyw/fluidmech"):
        assert dead not in readme
    assert (root / "DATA_LICENSE.md").is_file()
    assert (root / "docs" / "references.md").is_file()


def test_all_36_notebooks_and_docs_hygiene():
    from pathlib import Path

    root = Path(__file__).resolve().parents[1]
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    from tools.check_notebooks import audit_markdown_math, audit_notebook

    nbs = sorted((root / "notebooks").glob("*.ipynb")) + sorted((root / "solutions").glob("*.ipynb"))
    assert len(nbs) == 36
    for nb in nbs:
        errs = audit_notebook(nb)
        assert not errs, f"{nb.name} failed hygiene audit: {errs}"

    for doc_rel in ("docs/intro.md", "docs/ecosystem.md", "docs/notation.md", "docs/THEORY.md", "docs/VALIDATION.md"):
        doc_txt = (root / doc_rel).read_text(encoding="utf-8")
        md_errs = [e for e in audit_markdown_math(doc_txt, doc_rel) if "![" not in e]
        assert not md_errs, f"{doc_rel} failed markdown math check: {md_errs}"
