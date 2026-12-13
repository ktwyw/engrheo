"""Shared notebook cell builders, navigation headers, and bootstrap preamble for engrheo."""

from __future__ import annotations

from dataclasses import dataclass

from nbformat.v4 import new_code_cell, new_markdown_cell


@dataclass(frozen=True)
class ChapterMeta:
    num: int
    stem: str
    title: str
    part: str
    prereqs: str
    study_time: str
    refs: str


CHAPTERS: tuple[ChapterMeta, ...] = (
    ChapterMeta(
        0,
        "00_python_for_rheology_data",
        "Python for Rheology Data and Unit Discipline",
        "Part I — Rheometry, Experimental Windows & Steady Flow Curves",
        "Basic Python syntax and scientific notation",
        "45–60 min",
        "Macosko (1994) Ch. 1; Mezger (2020) Chs. 1–2; Morrison (2001) Ch. 1",
    ),
    ChapterMeta(
        1,
        "01_what_rheology_measures",
        "What Rheology Measures: Process Rates, De, and Wi",
        "Part I — Rheometry, Experimental Windows & Steady Flow Curves",
        "Chapter 00; elementary mechanics",
        "45–60 min",
        "Barnes, Hutton & Walters (1989) Ch. 1; Macosko (1994) §§2.1–2.4; Dealy (2010)",
    ),
    ChapterMeta(
        2,
        "02_rheometers_and_pitfalls",
        "Rheometers, Measurable Windows, and Experimental Artifacts",
        "Part I — Rheometry, Experimental Windows & Steady Flow Curves",
        "Chapters 00–01",
        "75 min",
        "Macosko (1994) Ch. 5; Soskey & Winter (1984); Ewoldt, Johnston & Caretta (2015)",
    ),
    ChapterMeta(
        3,
        "03_shear_thinning_fluids",
        "Shear-Thinning Fluids: Constitutive Fitting, Log Residuals, and AIC",
        "Part I — Rheometry, Experimental Windows & Steady Flow Curves",
        "Chapters 00–02",
        "60 min",
        "Bird, Armstrong & Hassager (1987) §4.1; Cross (1965); Carreau (1972); Yasuda et al. (1981)",
    ),
    ChapterMeta(
        4,
        "04_yield_stress_fluids",
        "Yield-Stress Fluids: Field Formulas vs. Viscoplastic Protocols",
        "Part I — Rheometry, Experimental Windows & Steady Flow Curves",
        "Chapters 02–03",
        "60–75 min",
        "Herschel & Bulkley (1926a, 1926b); Casson (1959); Dzuy & Boger (1983); API RP 13B-1 / 13D; Bonn et al. (2017)",
    ),
    ChapterMeta(
        5,
        "05_temperature_and_tts",
        "Temperature Dependence and Time–Temperature Superposition",
        "Part II — Temperature, Thixotropy & Linear Viscoelasticity",
        "Chapters 00, 03",
        "60 min",
        "Williams, Landel & Ferry (1955); van Gurp & Palmen (1998); Ferry (1980) Ch. 11",
    ),
    ChapterMeta(
        6,
        "06_thixotropy",
        "Thixotropy: Hysteresis Artifacts, Rest-Probe Step Tests, and Gel Strength",
        "Part II — Temperature, Thixotropy & Linear Viscoelasticity",
        "Chapters 03–04",
        "60–75 min",
        "Mewis & Wagner (2009); Barnes (1997); Houska (1981)",
    ),
    ChapterMeta(
        7,
        "07_linear_viscoelasticity",
        "Linear Viscoelasticity: Creep–Recovery Design and Interconversion",
        "Part II — Temperature, Thixotropy & Linear Viscoelasticity",
        "Chapters 01, 03",
        "60–75 min",
        "Ferry (1980) Chs. 1–3; Tschoegl (1989) Chs. 3, 8; Hopkins & Hamming (1957)",
    ),
    ChapterMeta(
        8,
        "08_oscillatory_rheology",
        "Oscillatory Rheology (SAOS): LVE Limits, Gelation, and Cox–Merz",
        "Part II — Temperature, Thixotropy & Linear Viscoelasticity",
        "Chapters 05, 07",
        "75 min",
        "Ferry (1980) Ch. 2; Winter & Chambon (1986); Cox & Merz (1958); Mezger (2020) Ch. 8",
    ),
    ChapterMeta(
        9,
        "09_relaxation_spectra",
        "Discrete Relaxation Spectra: Ill-Posed Inversion and Robust Moments",
        "Part II — Temperature, Thixotropy & Linear Viscoelasticity",
        "Chapters 05, 07–08",
        "60–75 min",
        "Baumgaertel & Winter (1989); Honerkamp & Weese (1989); Ferry (1980) Ch. 4",
    ),
    ChapterMeta(
        10,
        "10_nonlinear_viscoelasticity",
        "Nonlinear Viscoelasticity: Start-Up Overshoot, Normal Stresses, and Giesekus/PTT",
        "Part III — Nonlinear, Extensional & Formulated Material Systems",
        "Chapters 07–09; basic ODEs",
        "75 min",
        "Bird, Armstrong & Hassager (1987) Ch. 7; Giesekus (1982); Phan-Thien & Tanner (1977)",
    ),
    ChapterMeta(
        11,
        "11_laos",
        "Large-Amplitude Oscillatory Shear (LAOS): Lissajous Loops and Chebyshev Measures",
        "Part III — Nonlinear, Extensional & Formulated Material Systems",
        "Chapters 08, 10",
        "60–75 min",
        "Ewoldt, Hosoi & McKinley (2008); Hyun et al. (2011)",
    ),
    ChapterMeta(
        12,
        "12_polymer_melts",
        "Polymer Melts and Solutions: Molar-Mass Scaling and Melt Flow Index Limits",
        "Part III — Nonlinear, Extensional & Formulated Material Systems",
        "Chapters 03, 05, 08",
        "60 min",
        "Ferry (1980) Ch. 10; Doi & Edwards (1986) Ch. 7; Dealy & Wang (2013); ISO 1133 / ASTM D1238",
    ),
    ChapterMeta(
        13,
        "13_suspensions_and_emulsions",
        "Suspensions and Emulsions: Maximum Packing, Farris Design, and Shear Thickening",
        "Part III — Nonlinear, Extensional & Formulated Material Systems",
        "Chapters 03–04",
        "60 min",
        "Mewis & Wagner (2012) Chs. 2–3, 8; Krieger & Dougherty (1959); Batchelor (1977); Farris (1968)",
    ),
    ChapterMeta(
        14,
        "14_extensional_rheology",
        "Extensional Rheology: Trouton Ratio, Strain Hardening, and CaBER Thinning",
        "Part III — Nonlinear, Extensional & Formulated Material Systems",
        "Chapters 07, 10",
        "60–75 min",
        "Trouton (1906); Papageorgiou (1995); Entov & Hinch (1997); Anna & McKinley (2001)",
    ),
    ChapterMeta(
        15,
        "15_pipe_flow_of_non_newtonian_fluids",
        "Pipe Flow of Non-Newtonian Fluids: Plug Profiles, Turbulence, and Restart",
        "Part IV — Process Equipment Design & Industrial Reporting",
        "Chapters 03–04",
        "60–75 min",
        "Chhabra & Richardson (2008) Ch. 3; Metzner & Reed (1955); Ryan & Johnson (1959); Dodge & Metzner (1959)",
    ),
    ChapterMeta(
        16,
        "16_mixing_and_processing",
        "Mixing and Polymer Processing: Metzner–Otto Power, Yield Caverns, Slit Dies, and Swell",
        "Part IV — Process Equipment Design & Industrial Reporting",
        "Chapters 03–04, 10, 15",
        "60–75 min",
        "Metzner & Otto (1957); Solomon, Elson, Nienow & Pace (1981); Tadmor & Gogos (2006); Tanner (2000)",
    ),
    ChapterMeta(
        17,
        "17_rheometer_file_to_report",
        "Capstone — From a Raw Multi-Test Rheometer Export to an Auditable Engineering Report",
        "Part IV — Process Equipment Design & Industrial Reporting",
        "Chapters 00, 02–04, 06, 08",
        "75–90 min",
        "Mezger (2020) Chs. 3, 8, 10; Ewoldt, Johnston & Caretta (2015)",
    ),
)

CHAPTER_BY_NUM: dict[int, ChapterMeta] = {c.num: c for c in CHAPTERS}
CHAPTER_BY_STEM: dict[str, ChapterMeta] = {c.stem: c for c in CHAPTERS}

BOOTSTRAP_PREAMBLE = """import importlib.util
from pathlib import Path
import subprocess
import sys

if importlib.util.find_spec("engrheo") is None:
    _installed_local = False
    for _cand in (Path.cwd(), Path.cwd().parent, Path.cwd().parent.parent):
        if (_cand / "src" / "engrheo").is_dir():
            sys.path.insert(0, str(_cand / "src"))
            _installed_local = True
            break
    if not _installed_local:
        subprocess.check_call(
            [sys.executable, "-m", "pip", "install", "-q", "git+https://github.com/ktwyw/engrheo.git"]
        )

from IPython.display import Image, display
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from engrheo.plotting import (
    COLORS,
    JOSEY_CMAP,
    LINE_CYCLE,
    figure,
    palette,
    panel_label,
    slope_triangle,
    use_style,
)

use_style()

ROOT = Path.cwd()
for _cand in (ROOT, ROOT.parent, ROOT.parent.parent):
    if (_cand / "pyproject.toml").is_file():
        ROOT = _cand
        break
FIGURES = ROOT / "_build" / "figures"
FIGURES.mkdir(parents=True, exist_ok=True)


def show_figure(fig, stem: str) -> None:
    \"\"\"Save publication 200-dpi PNG figure and embed it cleanly in notebook output.\"\"\"
    png_path = FIGURES / f"{stem}.png"
    fig.savefig(png_path, dpi=200)
    display(Image(filename=str(png_path)))
    plt.close(fig)"""


def md(text: str):
    return new_markdown_cell(text.strip("\n"))


def code(text: str):
    return new_code_cell(text.strip("\n"))


def setup_cell(extra_imports: tuple[str, ...] | list[str] = ()):
    extras = "\n".join(extra_imports).strip()
    body = BOOTSTRAP_PREAMBLE if not extras else f"{BOOTSTRAP_PREAMBLE}\n{extras}"
    return code(body)


def chapter_header(num: int) -> str:
    meta = CHAPTER_BY_NUM[num]
    colab = f"https://colab.research.google.com/github/ktwyw/engrheo/blob/main/notebooks/{meta.stem}.ipynb"
    sol_link = f"../solutions/{num:02d}_solutions.ipynb"
    nav_parts = [
        "[Online Book](https://ktwyw.github.io/engrheo/)",
        f"[Open in Google Colab]({colab})",
        f"[Worked Solutions]({sol_link})",
    ]
    if num > 0:
        prev_m = CHAPTER_BY_NUM[num - 1]
        nav_parts.insert(0, f"[← Ch. {num - 1:02d}]({prev_m.stem}.ipynb)")
    if num < 17:
        next_m = CHAPTER_BY_NUM[num + 1]
        nav_parts.append(f"[Ch. {num + 1:02d} →]({next_m.stem}.ipynb)")
    nav = " · ".join(nav_parts)
    return (
        f"{nav}\n\n"
        f"# Chapter {num:02d} · {meta.title}\n\n"
        f"**Book:** *Rheology for Engineers — Learning by Computing* ({meta.part})  \n"
        f"**Primary References:** {meta.refs}  \n"
        f"**Prerequisites:** {meta.prereqs}  \n"
        f"**Estimated Study Time:** {meta.study_time}\n\n"
        f"---"
    )


def solution_header(num: int) -> str:
    meta = CHAPTER_BY_NUM[num]
    colab = f"https://colab.research.google.com/github/ktwyw/engrheo/blob/main/solutions/{num:02d}_solutions.ipynb"
    ch_link = f"../notebooks/{meta.stem}.ipynb"
    nav_parts = [
        "[Online Book](https://ktwyw.github.io/engrheo/)",
        f"[Open in Google Colab]({colab})",
        f"[Course Chapter {num:02d}]({ch_link})",
    ]
    if num > 0:
        nav_parts.insert(0, f"[← Ch. {num - 1:02d} Solutions]({num - 1:02d}_solutions.ipynb)")
    if num < 17:
        nav_parts.append(f"[Ch. {num + 1:02d} Solutions →]({num + 1:02d}_solutions.ipynb)")
    nav = " · ".join(nav_parts)
    return (
        f"{nav}\n\n"
        f"# Worked Solutions — Chapter {num:02d}: {meta.title}\n\n"
        f"**Companion Chapter:** [Chapter {num:02d} · {meta.title}]({ch_link}) ({meta.part})  \n"
        f"**Pedagogical Note:** Attempt all three graded exercises (`Verify`, `Diagnose`, `Extend`) in Chapter {num:02d} "
        f"before consulting these self-verifying solutions.\n\n"
        f"---"
    )
