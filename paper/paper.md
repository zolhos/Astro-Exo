---
title: 'Astro-Exo: An Integrated Bayesian Inference, Sub-Pixel Astrometric Vetting, and Joint Radial Velocity Pipeline for Exoplanet Discovery'
tags:
  - Python
  - astronomy
  - astrophysics
  - exoplanets
  - TESS
  - Gaia DR3
  - Bayesian inference
  - radial velocity
authors:
  - name: Diego Zolhos
    affiliation: 1
affiliations:
  - name: Independent Astrophysics & Computational Science Researcher, Brazil
    index: 1
date: 15 October 2026
bibliography: paper.bib
---

# Summary

Wide-field space-borne photometric surveys—most notably the Transiting Exoplanet Survey Satellite [TESS; @Ricker2015]—have transformed exoplanet discovery into a high-throughput statistical triage problem. Because TESS cameras employ a broad pixel scale of $\approx 21''\,\text{pixel}^{-1}$, photometric apertures frequently blend target stars with background or bound stellar companions [@Stassun2019]. Consequently, blended eclipsing binaries (BEBs) and hierarchical triples mimic planetary transits and dilute true transit depths.

`Astro-Exo` (`v1.0.0`) is an open-source, modular Python framework unifying five stages of exoplanet validation into a reproducible workflow: (1) automated data ingestion and time-series detrending via `Lightkurve` [@Lightkurve2018], `Astropy` [@Astropy2022], and `wotan` [@Hippke2019]; (2) periodicity search using Transit Least Squares [`TLS`; @HippkeHeller2019] and Bayesian transit modeling with `emcee` [@ForemanMackey2013] or `NumPyro` [@Phan2019]; (3) sub-pixel Target Pixel File (TPF) difference-image centroiding; (4) Gaia DR3 [@GaiaDR3_2023] proper-motion-propagated neighbor de-dilution and Bayesian false-positive vetting; and (5) joint multi-instrument Keplerian radial velocity (RV) dynamical modeling to derive planetary masses ($M_p$), bulk densities ($\rho_p$), and interior classifications against theoretical equations of state [@Zeng2016].

# Statement of Need

In standard observational workflows, exoplanet validation requires stitching together disparate tools with incompatible data schemas for detrending, transit fitting, pixel centroiding, statistical vetting, and Doppler RV fitting. When a close stellar companion dilutes a TESS aperture, failing to propagate the flux dilution factor $D$ directly into the joint transit-plus-RV posterior systematically underestimates the planetary radius $R_p$ and overestimates the bulk density $\rho_p \propto M_p / R_p^3$ [@Maxted2013].

`Astro-Exo` resolves this disconnect by coupling spatial pixel vetting and Gaia DR3 flux de-dilution directly to Bayesian transit and radial velocity solvers. Researchers can execute end-to-end target validation from raw MAST FITS products and archival spectroscopy [e.g., HARPS and ESPRESSO; @Mayor2003; @Pepe2021] through a clean Python API or the `astro-exo` command-line interface.

# State of the Field

The astrophysical community relies on specialized packages including `batman` [@Kreidberg2015] for analytical transit models, `celerite` / `celerite2` [@ForemanMackey2017; @ForemanMackey2018] for Gaussian Process (GP) noise modeling, and `TRICERATOPS` [@Giacalone2021] for statistical validation. Rather than replacing these libraries, `Astro-Exo` orchestrates them within a schema-validated pipeline while providing a standalone analytical sub-pixel 2D Pixel Response Function (PRF) centroiding module and a fast analytical Bayesian spatial-photometric vetting engine (`BayesianFalsePositiveEngine`) alongside optional native `triceratops` integration.

# Software Design & Mathematical Architecture

`Astro-Exo` is organized into five subpackages under `src/astro_exo/`: `ingestion`, `preprocessing`, `models`, `vetting`, and `pipeline`, verified by a 73-test automated suite.

### Dual Bayesian Transit Likelihoods & GP Coupling
To prevent unphysical limb-darkening profiles during sampling, `Astro-Exo` enforces the @Kipping2013 triangular parameterization $(q_1, q_2) \in [0, 1]^2$:
$$u_1 = 2\sqrt{q_1}\,q_2, \qquad u_2 = \sqrt{q_1}(1 - 2q_2)$$
Two transit inference engines are supported (`tests/test_phase3_bayesian.py`):
1. **Ensemble MCMC (`emcee_sampler.py`):** Evaluates exact @MandelAgol2002 analytical light curves via `batman` [@Kreidberg2015], optionally coupled (`enable_gp=True`) to a critically damped Simple Harmonic Oscillator (SHO; $Q = 1/\sqrt{2}$) GP kernel (`gp_noise.py`) via `celerite2` [@ForemanMackey2017; @ForemanMackey2018] or an exact dense Cholesky fallback.
2. **Hamiltonian Monte Carlo (`jax_nuts.py`):** Implements a $C^\infty$-differentiable sigmoid-smoothed transit profile in `JAX` and `NumPyro` [@Phan2019] for rapid No-U-Turn Sampler (NUTS) convergence.

### Sub-Pixel PRF Centroiding, De-Dilution & Bayesian Vetting
From out-of-transit ($I_{\text{out}}$) and in-transit ($I_{\text{in}}$) TPF cadences (`difference_img.py`), the difference image $\Delta I = I_{\text{out}} - I_{\text{in}}$ isolates the spatial origin of the transit dip. `Astro-Exo` (`prf_fit.py`) fits a 2D elliptical Gaussian PRF simultaneously to $I_{\text{out}}$ and $\Delta I$, inverting the exact symmetric $2\times 2$ numerical Hessian $H_{ij} = \partial^2 (\chi^2/2) / (\partial \theta_i \partial \theta_j)$ to obtain the Fisher covariance $\Sigma = H^{-1}$ and offset significance $\mathcal{S}_{\text{offset}} = \Delta\theta / \sigma_{\text{offset}}$.

![Empirical sub-pixel centroiding benchmark on real TESS Target Pixel Files. Left: Confirmed hot Jupiter WASP-126b (TIC 25155310, Sector 27) showing an on-target transit deficit ($\Delta\theta = 0.25''$, $0.4\sigma$). Right: Astrophysical false-positive control TOI-1009.01 (TIC 107782586, Sector 34) revealing a $7.19''$ ($11.5\sigma$) shift toward a blended eclipsing binary.](../docs/assets/figures/real_centroid_vetting_benchmark.png)

Using Gaia DR3 proper motions propagated from J2016.0 to the TESS epoch (`gaia_dilution.py`), neighbors fainter than $\Delta m_{\text{crit}} = -2.5\log_{10}(\delta_{\text{obs}} / [1 - \delta_{\text{obs}}])$ are ruled out. For contaminated apertures, the dilution factor $D = (1 + \sum_i 10^{-0.4\Delta m_i})^{-1}$ restores $(R_p/R_\star)_{\text{true}} = (R_p/R_\star)_{\text{obs}} / \sqrt{D}$. The native `BayesianFalsePositiveEngine` (`triceratops_vet.py`) evaluates six hypotheses $\mathcal{H}_k \in \{\text{TP}, \text{PTP}, \text{EB}, \text{EB}\times 2\text{P}, \text{HEB}, \text{BEB}\}$ using 2D directional centroid likelihoods (with an optional wrapper for external `triceratops`), computing:
$$\mathrm{FPP} = 1 - (P_{\text{TP}} + P_{\text{PTP}}), \qquad \mathrm{NFPP} = P_{\text{BEB}}$$

### Keplerian Radial Velocity & Bulk Density Propagation
In `joint_rv.py`, Kepler's equation $M(t) = E(t) - e\sin E(t)$ is solved to $< 10^{-14}\,\text{rad}$ precision via a fourth-order Danby starter and Newton-Raphson refinement. Eccentric fits sample the uniform disk $(h, k) = (\sqrt{e}\cos\omega, \sqrt{e}\sin\omega)$ ($e < 0.85$) coupled to an empirical stellar density prior $\rho_\star$. Planetary mass and bulk density are derived with Monte Carlo uncertainty propagation:
$$M_p \approx \frac{K\sqrt{1 - e^2}}{\sin i}\left(\frac{M_\star^2 P}{2\pi G}\right)^{1/3}, \qquad \rho_p = \frac{3M_p}{4\pi R_p^3}$$

# Empirical Validation Benchmark

`Astro-Exo` (`v1.0.0`) was benchmarked across **51 real astrophysical systems** (`data/consolidated_candidates_50.csv`, **306 diagnostic figures**): **50 confirmed exoplanets** (**12 Hot Jupiters** + **38 Sub-Neptunes/Super-Earths**) and **1 real TPF false-positive control** (`TOI-1009.01` / TIC 107782586).

| Target | TIC ID | $P$ (d) | $R_p$ ($R_\oplus$) | $M_p$ ($M_\oplus$) | $\rho_p$ ($\text{g cm}^{-3}$) | Offset ($''$) | FPP | Verdict |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **WASP-77b** | 16288184 | 1.36003 | 13.72 | 557.4 | 1.19 | $0.22''$ ($0.6\sigma$) | $1.0\times 10^{-4}$ | `PASSED` |
| **WASP-126b** | 25155310 | 3.28879 | 10.57 | 92.1 | 0.43 | $0.15''$ ($0.4\sigma$) | $1.0\times 10^{-4}$ | `PASSED` |
| **WASP-62b** | 149603524 | 4.41194 | 15.60 | 202.3 | 0.29 | $0.18''$ ($0.5\sigma$) | $2.0\times 10^{-4}$ | `PASSED` |
| **WASP-46b** | 231663901 | 1.43037 | 14.10 | 668.7 | 1.31 | $0.19''$ ($0.5\sigma$) | $1.0\times 10^{-4}$ | `PASSED` |
| **Kepler-10b** | 377780790 | 0.83749 | 1.47 | 3.24 | 5.62 | $0.19''$ ($0.5\sigma$) | $4.0\times 10^{-4}$ | `PASSED` |
| **Kepler-78b** | 270701667 | 0.35501 | 1.20 | 1.68 | 5.35 | $0.13''$ ($0.5\sigma$) | $1.0\times 10^{-4}$ | `PASSED` |
| **K2-131b** | 176868951 | 0.36930 | 1.69 | 7.90 | 9.02 | $0.19''$ ($0.6\sigma$) | $3.0\times 10^{-4}$ | `PASSED` |
| **K2-141b** | 301235044 | 0.28032 | 1.51 | 4.97 | 7.96 | $0.17''$ ($0.4\sigma$) | $1.0\times 10^{-4}$ | `PASSED` |
| **TOI-1009.01** | 107782586 | 1.96003 | 4.51 | — | — | $6.26''$ ($11.9\sigma$) | $0.9990$ | `REJECTED_FP` |

All 50 confirmed planets achieved sub-pixel offsets $< 1\sigma$ and $\mathrm{FPP} < 0.015$. For `WASP-77b`, binary de-dilution ($D = 0.8022$ from companion WASP-77B at $3.3''$, $\Delta T_{\text{mag}} = 1.52$) restored the transit depth by $+24.66\%$ and yielded $M_p = 1.754 \pm 0.059\,M_{\text{Jup}}$ and $\rho_p = 1.19 \pm 0.15\,\text{g cm}^{-3}$, matching @Maxted2013. Conversely, the Sector 34 TPF of `TOI-1009.01` exhibited a $7.19''$ ($11.5\sigma$) raw difference-image offset ($6.26''$ / $11.92\sigma$ in catalog ensemble vetting), rejecting it as a BEB ($\mathrm{FPP} = 0.9990$).

![Mass-Radius-Density diagram across the 50 confirmed exoplanets analyzed by `Astro-Exo`, overlaid with theoretical interior composition isodensity curves [@Zeng2016].](../docs/assets/figures/mass_radius_density_diagram.png)

# Methodological Transparency & AI-Assisted Engineering

In accordance with JOSS and AAS editorial policies, we disclose that AI coding assistants (Anthropic Claude and Google DeepMind Gemini/Antigravity) were used for software scaffolding, CLI ergonomics, HTML5 dashboard generation, and unit test authoring. All astrophysical equations, Bayesian priors, numerical Hessian derivations, de-dilution formulas, and benchmark catalog verifications were formulated, audited, and validated by the author through the 73-test suite.

# Acknowledgements

This work uses public archival data from NASA TESS (MAST), the NASA Exoplanet Archive, and ESA *Gaia* (DPAC).

# References
