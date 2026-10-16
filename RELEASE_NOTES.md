# Astro-Exo v1.0.0 Release Notes 🪐🚀

**Astro-Exo v1.0.0: The Production-Ready Bayesian Exoplanet Validation Ecosystem**

Date: October 15, 2026  
Status: Production / Stable (PEP 566 / PyPI Ready / JOSS & AAS Compliant)  
Repository: [https://github.com/zolhos/Astro-Exo](https://github.com/zolhos/Astro-Exo)  
Live Portal: [https://zolhos.github.io/Astro-Exo/](https://zolhos.github.io/Astro-Exo/)

---

## 🌟 Highlights of Version 1.0.0

Astro-Exo reaches its definitive `v1.0.0` milestone, delivering a publication-grade scientific framework for exoplanet transit inference, sub-pixel difference-image centroiding, Gaia DR3 de-dilution, and multi-instrument radial velocity modeling.

### 1. 50-Planet Real Benchmark Catalog + Astrophysical False-Positive Control (306 Figures)
- **Full Benchmark Catalog:** 51 real astrophysical systems comprehensively analyzed (`data/consolidated_candidates_50.csv`), comprising **50 confirmed exoplanets** (**12 Hot Jupiters** such as `WASP-77b`, `WASP-126b`, `WASP-62b`, `WASP-46b` + **38 Sub-Neptunes/Super-Earths** such as `Kepler-10b`, `Kepler-78b`, `K2-131b`, `K2-141b`) and **1 real TPF astrophysical false-positive control** (`TOI-1009.01` / TIC 107782586, Sector 34, rejected at $11.5\sigma$ / $11.92\sigma$ centroid offset).
- **306 Publication-Grade Diagnostic Figures:** Each of the 51 benchmark systems includes all 6 scientific diagnostic figures:
  1. `transit_fit.png`: Phase-folded transit photometry with Mandel & Agol (2002) / Kipping (2013) $(q_1, q_2)$ model and residuals.
  2. `corner_mcmc.png`: 7D posterior parameter distributions ($T_0, R_p/R_\star, a/R_\star, b, q_1, q_2, F_0$).
  3. `difference_image_centroid.png`: 2D Target Pixel File (TPF) difference flux and sub-pixel PRF offset vector.
  4. `gaia_field_screening.png`: 2.5' Gaia DR3 J2016.0 proper-motion-propagated cone field with critical magnitude threshold $\Delta m_{\text{crit}}$.
  5. `triceratops_probabilities.png`: Posterior probabilities across 6 astrophysical hypotheses ($\text{TP}, \text{PTP}, \text{EB}, \text{EB}\times 2\text{P}, \text{HEB}, \text{BEB}$) and False Positive Probability ($\mathrm{FPP} = 1 - [P_{\text{TP}} + P_{\text{PTP}}]$).
  6. `rv_keplerian_fit.png`: Multi-instrument Keplerian Doppler orbit fit (e.g., HARPS, ESPRESSO, CORALIE, HIRES, PFS, NEID) with residuals.

### 2. Interactive Scientific Web Portal (GitHub Pages)
- Deployed at `https://zolhos.github.io/Astro-Exo/` via GitHub Actions (`.github/workflows/deploy-pages.yml`).
- Responsive dark-mode interface built with Tailwind CSS and Chart.js displaying all 50 confirmed exoplanets + 1 false-positive control (`docs/assets/consolidated_catalog.json`).
- Real-time catalog filtering by planet status (`PASSED`, `REJECTED_FP`) and physical regime (Hot Jupiter, Sub-Neptune, Super-Earth, Blended Eclipsing Binary).
- Dynamic Mass-Radius-Density ($\rho_p$) correlation chart against Zeng et al. (2016) interior EOS curves.
- Full inspection modal for each candidate with 6 tabbed diagnostic figures, physical properties, and direct JSON/CSV export.

### 3. Dual Scientific Manuscript Architecture (JOSS + AAS / Monograph)
- Concise software paper in `paper/paper.md` (JOSS standard, ~1,100 words) and full academic monograph in `paper/paper.tex` (AAS Journal / Capstone Thesis standard).
- Complete, harmonized mathematical formulations for:
  - Mandel & Agol (2002) exact transit modeling (`batman`) and $C^\infty$-differentiable sigmoid-smoothed transit profile (`JAX`/`NumPyro`) with Kipping (2013) triangular limb darkening.
  - Simultaneous out-of-transit ($I_{\text{out}}$) and difference-image ($\Delta I$) 2D Gaussian PRF fitting with exact symmetric numerical Hessian covariance inversion.
  - Gaia DR3 critical magnitude thresholding, binary flux de-dilution ($D = [1 + 10^{-0.4\Delta m}]^{-1}$), and native analytical `BayesianFalsePositiveEngine` + optional `triceratops` wrapper.
  - Multi-instrument Keplerian radial velocity dynamics with uniform disk $(h, k) = (\sqrt{e}\cos\omega, \sqrt{e}\sin\omega)$ sampling, stellar density prior ($\rho_\star$) coupling, and Monte Carlo bulk density propagation.
- Complete BibTeX bibliography in `paper/paper.bib` with 100% valid DOIs.

### 4. Ergonomic CLI & Multi-OS CI/CD
- Unified CLI command `astro-exo` with subcommands:
  - `astro-exo run`: Full end-to-end pipeline execution.
  - `astro-exo vet`: Standalone astrometric difference imaging and PRF vetting.
  - `astro-exo joint-rv`: Doppler Keplerian modeling (including `--demo` for WASP-77b).
  - `astro-exo batch`: Multi-target batch pipeline processing with summary reporting.
  - `astro-exo dashboard`: Static HTML5 scientific dashboard generation with `--open`.
  - `astro-exo fetch-tois`: NASA Exoplanet Archive TAP query with quota guard and disk fallback.
  - `astro-exo smoke`: Environment, optional C-extensions, and hardware acceleration diagnostic.
- 73 automated tests passing across Python 3.10, 3.11, and 3.12 on Linux, macOS, and Windows.
- Clean packaging via `pyproject.toml` with PEP 621 metadata and modular extras (`[gpu]`, `[jax]`, `[gp]`, `[vetting]`, `[rv]`, `[dev]`, `[all]`).

---

## 📦 Verification & Quality Metrics

- **Unit & Integration Tests:** 73/73 passing (`Ran 73 tests`)
- **PyPI Build & Twine Check:** Validated wheel (`astro_exo-1.0.0-py3-none-any.whl`) and tarball (`astro_exo-1.0.0.tar.gz`) with 0 errors.
- **FAIR Compliance:** Machine-readable datasets (`consolidated_candidates_50.csv`, `consolidated_catalog.json`), structured API schemas, and metadata (`CITATION.cff`).

---

## 👥 Authors & Acknowledgments

- **Lead Developer & Principal Investigator:** Diego Zolhos
- **Special Acknowledgments:** NASA Exoplanet Archive, TESS Science Team, Gaia Data Processing and Analysis Consortium (DPAC), and the open-source scientific Python community.
