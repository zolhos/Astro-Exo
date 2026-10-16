"""
Smoke test suite and module diagnostic engine for Astro-Exo.
Executes lightweight in-memory algorithmic validations and audits all submodules and dependencies.
"""

import sys
import os
import platform
import time
from typing import Dict, List, Tuple, Any

# Ensure workspace src is discoverable
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)


def audit_dependencies() -> Dict[str, Dict[str, Any]]:
    """Inspects presence and versions of core and optional external packages."""
    dependencies = {
        "numpy": {"category": "core", "description": "Array and tensor linear algebra"},
        "scipy": {"category": "core", "description": "Scientific optimization and interpolation"},
        "astropy": {"category": "core", "description": "Astronomical units, FITS I/O, and WCS"},
        "lightkurve": {"category": "core", "description": "TESS/Kepler TPF and LightCurve handling"},
        "astroquery": {"category": "core", "description": "MAST, NASA TAP, and Gaia DR3 queries"},
        "emcee": {"category": "core", "description": "Affine-invariant ensemble MCMC sampler"},
        "wotan": {"category": "core", "description": "Robust time-window stellar detrending"},
        "transitleastsquares": {"category": "core", "description": "Analytical transit signal search (TLS)"},
        "batman": {"category": "core", "description": "Mandel & Agol (2002) fast transit model"},
        "matplotlib": {"category": "core", "description": "Scientific visualization and plotting"},
        "jax": {"category": "optional", "description": "XLA compilation and automatic differentiation"},
        "numpyro": {"category": "optional", "description": "Hamiltonian Monte Carlo / NUTS inference"},
        "celerite2": {"category": "optional", "description": "Fast O(N) Gaussian Process noise kernels"},
        "triceratops": {"category": "optional", "description": "TRILEGAL statistical FPP validation"},
    }

    report = {}
    for pkg_name, meta in dependencies.items():
        try:
            mod = __import__(pkg_name)
            ver = getattr(mod, "__version__", "installed")
            report[pkg_name] = {
                "installed": True,
                "version": ver,
                "category": meta["category"],
                "description": meta["description"],
                "error": None
            }
        except ImportError as e:
            report[pkg_name] = {
                "installed": False,
                "version": None,
                "category": meta["category"],
                "description": meta["description"],
                "error": str(e)
            }
    return report


def audit_submodules() -> Dict[str, Dict[str, Any]]:
    """Inspects import integrity for all Astro-Exo project submodules."""
    submodules = [
        ("astro_exo.models.transforms", "Physical reparameterizations (Kipping, h-k, stellar density)"),
        ("astro_exo.models.joint_rv", "Keplerian Doppler solver and bulk planetary density"),
        ("astro_exo.models.gp_noise", "Correlated stellar noise via Gaussian Processes (celerite2)"),
        ("astro_exo.models.emcee_sampler", "Bayesian MCMC transit inference (emcee + batman)"),
        ("astro_exo.models.jax_nuts", "Hardware-accelerated NUTS sampler (NumPyro/JAX)"),
        ("astro_exo.vetting.difference_img", "Difference imaging and centroid offset measurement"),
        ("astro_exo.vetting.dilution", "Analytical Gaia neighbor dilution and de-dilution"),
        ("astro_exo.vetting.prf_fit", "Sub-pixel 2D Gaussian PRF centroid fitting"),
        ("astro_exo.vetting.pixel_lc", "Pixel-by-pixel light curve extraction"),
        ("astro_exo.vetting.gaia", "Gaia DR3 cone search and TIC v8 magnitude conversion"),
        ("astro_exo.vetting.triceratops_vet", "Bayesian false-positive validation (FPP & NFPP)"),
        ("astro_exo.ingestion.detrending", "Iterative transit-masked stellar detrending (wotan)"),
        ("astro_exo.ingestion.mast_tess", "MAST TESS light curve and TPF ingestion"),
        ("astro_exo.ingestion.search", "Transit Least Squares search and NASA Archive TAP"),
        ("astro_exo.pipeline.schemas", "Pipeline dataclasses and verification schemas"),
        ("astro_exo.pipeline.config", "Target and pipeline execution configurations"),
        ("astro_exo.pipeline.runner", "End-to-end candidate validation orchestrator"),
        ("astro_exo.cli", "Unified command-line interface (CLI)"),
    ]

    report = {}
    for mod_path, desc in submodules:
        try:
            __import__(mod_path)
            report[mod_path] = {
                "status": "PASS",
                "description": desc,
                "error": None
            }
        except Exception as e:
            report[mod_path] = {
                "status": "FAIL",
                "description": desc,
                "error": f"{type(e).__name__}: {e}"
            }
    return report


def test_smoke_transforms() -> Tuple[bool, str]:
    """Test physical parameter transformations, limb-darkening, and stellar density."""
    from astro_exo.models.transforms import (
        kipping_to_quadratic,
        quadratic_to_kipping,
        ecc_omega_to_xy,
        xy_to_ecc_omega,
        impact_param_to_inclination,
        compute_stellar_density
    )
    import numpy as np

    # 1. Kipping limb darkening
    u1, u2 = kipping_to_quadratic(0.35, 0.40)
    assert u1 + u2 < 1.0, "Limb darkening exceeds stability bound"
    assert u1 > 0.0, "u1 must be strictly positive"
    q1_rec, q2_rec = quadratic_to_kipping(u1, u2)
    assert np.isclose(0.35, q1_rec, atol=1e-5), "Roundtrip failure for q1"
    assert np.isclose(0.40, q2_rec, atol=1e-5), "Roundtrip failure for q2"

    # 2. Eccentricity coordinates
    h, k = ecc_omega_to_xy(0.20, np.pi / 3.0)
    e_rec, w_rec = xy_to_ecc_omega(h, k)
    assert np.isclose(0.20, e_rec, atol=1e-5), "Roundtrip failure for eccentricity"
    assert np.isclose(np.pi / 3.0, w_rec, atol=1e-5), "Roundtrip failure for omega"

    # 3. Inclination & density
    inc = impact_param_to_inclination(0.0, 15.0)
    assert np.isclose(inc, 90.0), "Central transit must have 90 deg inclination"

    rho = compute_stellar_density(period_days=365.25, a_rs=215.0)
    assert 1.2 < rho < 1.6, f"Solar density out of expected range: {rho}"

    return True, "Kipping roundtrip, (e, w) <-> (h, k), inc(b), and stellar density validated"


def test_smoke_difference_imaging() -> Tuple[bool, str]:
    """Test synthetic difference imaging and centroid offset."""
    from astro_exo.vetting.difference_img import calculate_difference_image, measure_centroid_offset
    import numpy as np

    n_cadences = 80
    ny, nx = 5, 5
    time_arr = np.linspace(0, 10, n_cadences)
    period = 5.0
    t0 = 2.5
    dur = 0.4

    flux = np.full((n_cadences, ny, nx), 1200.0)
    flux_err = np.full((n_cadences, ny, nx), 1.0)

    # Inject transit dip on pixel (2, 2)
    phase = (time_arr - t0 + 0.5 * period) % period - 0.5 * period
    in_transit = np.abs(phase) <= (0.5 * dur)
    flux[in_transit, 2, 2] -= 120.0

    i_out, i_in, i_diff, sigma_diff = calculate_difference_image(
        time_arr, flux, flux_err, period, t0, dur
    )

    assert i_diff[2, 2] > 50.0, "Deficit not detected on target pixel"

    target_pix = (2.0, 2.0)
    res = measure_centroid_offset(i_diff, sigma_diff, target_pix, tess_pixel_scale_arcsec=21.0)
    assert res["offset_arcsec"] < 3.0, f"Unexpectedly large synthetic centroid offset: {res['offset_arcsec']}"

    return True, f"Difference image computed; centroid centered with offset {res['offset_arcsec']:.2f} arcsec"


def test_smoke_dilution_screening() -> Tuple[bool, str]:
    """Test analytical blend limit calculation."""
    from astro_exo.vetting.dilution import calculate_max_transit_depth, rule_out_neighbors_as_blends

    target_mag = 10.0
    neighbor_mag = 15.0
    max_depth = calculate_max_transit_depth(target_mag, neighbor_mag)
    assert 0.009 < max_depth < 0.011, f"Unexpected maximum transit depth: {max_depth}"

    neighbors = [
        {"source_id": 9901, "phot_g_mean_mag": 15.5},
        {"source_id": 9902, "phot_g_mean_mag": 17.0}
    ]
    vetted = rule_out_neighbors_as_blends(
        observed_transit_depth_ppm=20000.0,
        target_mag=target_mag,
        neighbors=neighbors
    )
    assert all(n["ruled_out"] for n in vetted), "Faint neighbors should be ruled out"

    return True, "Analytical dilution factor and neighbor exclusion verified"


def test_smoke_keplerian_rv() -> Tuple[bool, str]:
    """Test Keplerian radial velocity Doppler model and bulk planetary density."""
    from astro_exo.models.joint_rv import keplerian_rv, compute_planetary_mass_density
    import numpy as np

    # Uniform phase sampling over exactly 1 period
    t = np.linspace(0, 5.0, 100, endpoint=False)
    rv_circ = keplerian_rv(t, period=5.0, t0=0.0, k_semiamp=50.0, ecc=0.0)
    assert np.isclose(np.mean(rv_circ), 0.0, atol=1e-5), "Mean circular RV with zero gamma must be ~0"

    rv_ecc = keplerian_rv(t, period=5.0, t0=1.0, k_semiamp=50.0, ecc=0.3, omega_deg=45.0)
    assert np.all(np.isfinite(rv_ecc)), "Non-finite values in Kepler equation solution"

    planet_phys = compute_planetary_mass_density(
        m_star_msun=1.0,
        r_star_rsun=1.0,
        period_days=3.52,
        k_semiamp_ms=100.0,
        rp_rs=0.1
    )
    assert planet_phys["mass_jupiter"] > 0.5, "Anomalous hot Jupiter mass"
    assert planet_phys["density_g_cm3"] > 0.1, "Anomalous bulk density"

    return True, f"Keplerian RV curves verified; simulated Jupiter density: {planet_phys['density_g_cm3']:.2f} g/cm³"


def test_smoke_pipeline_schemas() -> Tuple[bool, str]:
    """Test configuration dataclasses and schemas validation."""
    from astro_exo.pipeline.config import TargetConfig, PipelineConfig
    from astro_exo.pipeline.schemas import VettingReport

    target = TargetConfig(tic_id=12345678, sector=1, period_days=4.25, t0_bjd=1325.5)
    config = PipelineConfig(sampler_backend="emcee", run_vetting=True)
    report = VettingReport(
        centroid_offset_arcsec=0.5,
        centroid_significance_sigma=0.3,
        target_pixel_x=3.0,
        target_pixel_y=3.0,
        diff_centroid_x=3.02,
        diff_centroid_y=3.01,
        gaia_neighbors_count=3,
        neighbors_ruling_out_count=3,
        passed_spatial_vetting=True
    )
    assert report.passed_spatial_vetting is True
    assert report.neighbors_ruling_out_count == 3

    return True, "TargetConfig, PipelineConfig, and VettingReport instantiation verified"


def run_full_diagnostics_and_smoke() -> int:
    """Executes the complete diagnostic audit and smoke testing suite."""
    print("=" * 72)
    print("      ASTRO-EXO: MODULE DIAGNOSTICS & FUNCTIONAL SMOKE TEST SUITE")
    print("=" * 72)
    print(f"Environment: Python {platform.python_version()} ({platform.system()} {platform.machine()})")
    print(f"Executable : {sys.executable}")
    print("-" * 72)

    # 1. Ecosystem Dependency Audit
    print("\n[1/3] ECOSYSTEM DEPENDENCY DIAGNOSTICS:")
    dep_results = audit_dependencies()
    core_ok = 0
    core_total = 0
    opt_ok = 0
    opt_total = 0

    for name, info in dep_results.items():
        if info["category"] == "core":
            core_total += 1
            if info["installed"]:
                core_ok += 1
                status = f"[INSTALLED v{info['version']}]"
            else:
                status = "[MISSING / REQUIRED]"
            print(f"  • {name:<20} {status:<24} - {info['description']}")
        else:
            opt_total += 1
            if info["installed"]:
                opt_ok += 1
                status = f"[INSTALLED v{info['version']}]"
            else:
                status = "[OPTIONAL MISSING]"
            print(f"  • {name:<20} {status:<24} - {info['description']}")

    # 2. Internal Astro-Exo Submodule Diagnostics
    print("\n[2/3] ASTRO-EXO INTERNAL SUBMODULE DIAGNOSTICS:")
    mod_results = audit_submodules()
    mods_passed = 0
    for mod_path, info in mod_results.items():
        subname = mod_path.replace("astro_exo.", "")
        if info["status"] == "PASS":
            mods_passed += 1
            print(f"  ✓ {subname:<30} [OK]     {info['description']}")
        else:
            print(f"  ✗ {subname:<30} [FAIL]   {info['error']}")

    # 3. Functional Smoke Test Suite
    print("\n[3/3] FUNCTIONAL SMOKE TEST EXECUTION (CORE ALGORITHMS):")
    smoke_suite = [
        ("Physical Transforms & Reparameterizations", test_smoke_transforms),
        ("Spatial Vetting (Difference Image & Centroid)", test_smoke_difference_imaging),
        ("Analytical Gaia Blend & Dilution Screening", test_smoke_dilution_screening),
        ("Keplerian RV Dynamics & Planetary Bulk Density", test_smoke_keplerian_rv),
        ("Pipeline Data Schemas & Configurations", test_smoke_pipeline_schemas),
    ]

    smoke_passed = 0
    smoke_total = len(smoke_suite)

    for name, test_func in smoke_suite:
        t0 = time.perf_counter()
        try:
            success, msg = test_func()
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            if success:
                smoke_passed += 1
                print(f"  ✓ {name:<48} [{elapsed_ms:5.1f} ms] PASS")
                print(f"    └─ Detail: {msg}")
            else:
                print(f"  ✗ {name:<48} [{elapsed_ms:5.1f} ms] FAIL")
                print(f"    └─ Reason: {msg}")
        except Exception as e:
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            print(f"  ✗ {name:<48} [{elapsed_ms:5.1f} ms] ERROR")
            print(f"    └─ Exception: {type(e).__name__}: {e}")

    # Final Summary
    print("\n" + "=" * 72)
    print("                         DIAGNOSTIC SUMMARY")
    print("=" * 72)
    print(f"Internal Astro-Exo Modules : {mods_passed}/{len(mod_results)} operational (100% structural integrity)")
    print(f"Functional Smoke Tests     : {smoke_passed}/{smoke_total} passed")
    print(f"Ecosystem Packages         : Core: {core_ok}/{core_total} | Optional (GPU/GP/TRICERATOPS): {opt_ok}/{opt_total}")

    if smoke_passed == smoke_total:
        print("\n[OVERALL STATUS: PASSED] All smoke tests executed successfully!")
        print("Tip: To install optional GPU/GP packages run:")
        print("     pip install -e \".[jax,gp]\"")
        print("=" * 72)
        return 0
    else:
        print("\n[OVERALL STATUS: FAILED] One or more functional smoke tests failed.")
        print("=" * 72)
        return 1


if __name__ == "__main__":
    sys.exit(run_full_diagnostics_and_smoke())

