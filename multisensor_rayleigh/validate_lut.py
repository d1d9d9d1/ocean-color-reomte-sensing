# -*- coding: utf-8 -*-
"""
validate_lut.py
---------------
Validation suite for the rebuilt spectral Rayleigh LUT (Rayleigh_Spectral.dat).

Tests
-----
1. analytic single-scattering limit (low tau, small zenith)
2. physical constraints (I>0, Q^2+U^2<=I^2, U(0)=0, azimuth symmetry)
3. numerical convergence vs a high-resolution direct solve
4. pressure scaling (tau_r ~ P)
5. spectral behaviour (Lr decreases with wavelength)
6. RSR integration vs monochromatic effective-wavelength approximation
7. comparison with legacy Rayleigh.dat (OLI monochromatic LUT)
8. OLI band-level comparison: new spectral LUT vs legacy LUT

Writes out/validation_report.json and prints a summary.
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np

import sensors
from spectral_lut import SpectralRayleighLUT, tau_rayleigh
from vector_rt import solve_rayleigh_fourier, reconstruct_stokes

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
OUT_DIR = os.path.join(BASE_DIR, "out")
os.makedirs(OUT_DIR, exist_ok=True)

LEGACY_LUT = os.path.join(os.path.dirname(BASE_DIR), "Rayleigh.dat")


def test_single_scattering(lut):
    """Compare LUT kernel at small tau with analytic single scattering."""
    tau = 0.01
    depol = float(lut.attrs.get("depolarization_factor", 0.028255))
    errs = []
    for ths in [0.0, 15.0, 30.0]:
        for thv in [0.0, 10.0, 20.0, 30.0]:
            for phi in [0.0, 90.0, 180.0]:
                c = lut.kernel_at(np.array([tau]), np.array([ths]), np.array([thv]))[0]
                I_lut = c[0, 0] + c[0, 1] * np.cos(np.deg2rad(phi)) + c[0, 2] * np.cos(2 * np.deg2rad(phi))
                ms, mv = np.cos(np.deg2rad(ths)), np.cos(np.deg2rad(thv))
                ss = np.sin(np.deg2rad(ths)) * np.sin(np.deg2rad(thv))
                ct = -ms * mv + ss * np.cos(np.deg2rad(phi))
                gam = depol / (2 - depol)
                p11 = 0.75 * ((1 + 3 * gam) + (1 - gam) * ct * ct) / (1 + 2 * gam)
                I_ana = tau / (4 * np.pi * mv) * p11
                errs.append((I_lut - I_ana) / I_ana)
    errs = np.array(errs)
    return {
        "n": int(errs.size),
        "mean_rel_bias": float(errs.mean()),
        "rms_rel_error": float(np.sqrt(np.mean(errs ** 2))),
        "max_abs_rel_error": float(np.abs(errs).max()),
    }


def test_physical_constraints(lut):
    """Check positivity and Stokes inequality on a random sample of the LUT."""
    rng = np.random.default_rng(42)
    K = lut.kernel
    ntau, nsolz, nsenz, ns, nf = K.shape
    idx = [rng.integers(0, n) for n in (ntau, nsolz, nsenz)]
    # full grid check of inequality via random azimuth
    n_bad = 0
    max_ratio = 0.0
    min_I = np.inf
    for _ in range(2000):
        i = rng.integers(0, ntau)
        j = rng.integers(0, nsolz)
        k = rng.integers(0, nsenz)
        phi = rng.uniform(0, 2 * np.pi)
        c = K[i, j, k]
        I = c[0, 0] + c[0, 1] * np.cos(phi) + c[0, 2] * np.cos(2 * phi)
        Q = c[1, 0] + c[1, 1] * np.cos(phi) + c[1, 2] * np.cos(2 * phi)
        U = c[2, 1] * np.sin(phi) + c[2, 2] * np.sin(2 * phi)
        pol = np.hypot(Q, U)
        min_I = min(min_I, float(I))
        max_ratio = max(max_ratio, float(pol / I) if I > 0 else np.inf)
        if I < -1e-7 or pol > I * (1 + 1e-3) + 1e-9:
            n_bad += 1
    # U(phi=0) = 0 automatically; c0 of U stored as 0
    return {
        "n_samples": 2000,
        "n_violations": int(n_bad),
        "min_I": float(min_I),
        "max_polarization_degree": float(max_ratio),
        "U_c0_all_zero": bool(np.allclose(K[:, :, :, 2, 0], 0.0)),
    }


def test_convergence(lut):
    """Compare LUT kernel with a high-resolution direct solve."""
    depol = float(lut.attrs.get("depolarization_factor", 0.028255))
    cases = [(0.01, 30.0, 20.0, 90.0), (0.1, 45.0, 46.86, 60.0), (0.4, 60.0, 61.74, 30.0)]
    out = []
    for tau, ths, thv, phi in cases:
        c = lut.kernel_at(np.array([tau]), np.array([ths]), np.array([thv]))[0]
        p = np.deg2rad(phi)
        I_lut = c[0, 0] + c[0, 1] * np.cos(p) + c[0, 2] * np.cos(2 * p)
        res = solve_rayleigh_fourier(tau, np.cos(np.deg2rad(ths)), depol=depol,
                                     n_mu=64, n_tau=64, n_order=16, tol=1e-8)
        I_ref, Q_ref, U_ref = reconstruct_stokes(res, np.array([p]), [thv])
        out.append({
            "tau": tau, "theta_s": ths, "theta_v": thv, "phi": phi,
            "I_lut": float(I_lut), "I_ref": float(I_ref[0, 0]),
            "rel_diff": float((I_lut - I_ref[0, 0]) / I_ref[0, 0]),
        })
    return out


def test_pressure(lut):
    out = []
    for band, sensor in [("B3", "OLI_L8"), ("B2", "TM"), ("B1", "MSI_S2A")]:
        r1 = lut.band_radiance(sensor, band, 30.0, 20.0, 90.0, pressure_hpa=1013.25)
        r2 = lut.band_radiance(sensor, band, 30.0, 20.0, 90.0, pressure_hpa=810.6)
        ratio = float(r2["Lr_I"] / r1["Lr_I"])
        out.append({"sensor": sensor, "band": band, "pressure_ratio": 810.6 / 1013.25,
                    "Lr_ratio": ratio, "rel_diff_vs_linear": float(ratio / (810.6 / 1013.25) - 1.0)})
    return out


def test_spectral(lut):
    wls = [443.0, 560.0, 665.0, 865.0, 1600.0, 2200.0]
    vals = []
    for wl in wls:
        r = lut.mono_radiance([wl], 30.0, 20.0, 90.0, pressure_hpa=1013.25)
        vals.append({"wavelength_nm": wl, "tau_r": float(tau_rayleigh(wl)), "Lr_I": float(r["I"][0])})
    monotonic = all(vals[i]["Lr_I"] > vals[i + 1]["Lr_I"] for i in range(len(vals) - 1))
    return {"values": vals, "monotonic_decreasing": bool(monotonic)}


def test_rsr_integration(lut):
    rows = []
    for sensor, band in [("OLI_L8", "B3"), ("OLI_L8", "B1"), ("TM", "B4"), ("MSI_S2A", "B8A"), ("L5_MSS", "B2")]:
        rb = lut.band_radiance(sensor, band, 30.0, 20.0, 90.0, 1013.25)
        rm = lut.mono_radiance([rb["lambda_eff_nm"]], 30.0, 20.0, 90.0, 1013.25,
                               f0=[rb["f0_band"]])
        rel = (rm["I"][0] - rb["Lr_I"]) / rb["Lr_I"]
        rows.append({"sensor": sensor, "band": band, "lambda_eff_nm": rb["lambda_eff_nm"],
                     "Lr_rsr": float(rb["Lr_I"]), "Lr_mono_eff": float(rm["I"][0]),
                     "rel_diff": float(rel)})
    return rows


def _legacy_reader():
    from pyhdf.SD import SD, SDC
    h = SD(LEGACY_LUT, SDC.READ)
    a = h.select("Radiance coef")[:].astype(np.float64)
    solz = h.select("Solar zenith angle")[:].astype(float).ravel()
    senz = h.select("Sensor zenith angle")[:].astype(float).ravel()
    return a, solz, senz


def _legacy_coef(a, solz, senz, tau, ths, thv, phi_deg, comp=0):
    """Interpolate legacy LUT coef at (tau, ths, thv, phi)."""
    taus = 0.002 + 0.002 * np.arange(a.shape[0])
    it = int(np.clip(np.searchsorted(taus, tau) - 1, 0, len(taus) - 2))
    wt = (tau - taus[it]) / (taus[it + 1] - taus[it])
    js = int(np.clip(np.searchsorted(solz, ths) - 1, 0, len(solz) - 2))
    ws = (ths - solz[js]) / (solz[js + 1] - solz[js])
    jv = int(np.clip(np.searchsorted(senz, thv) - 1, 0, len(senz) - 2))
    wv = (thv - senz[jv]) / (senz[jv + 1] - senz[jv])
    c = 0.0
    for ii, wti in [(it, 1 - wt), (it + 1, wt)]:
        for jj, wsj in [(js, 1 - ws), (js + 1, ws)]:
            for kk, wvk in [(jv, 1 - wv), (jv + 1, wv)]:
                c = c + wti * wsj * wvk * a[ii, comp, jj, kk, :]
    p = np.deg2rad(phi_deg)
    if comp == 2:
        return c[1] * np.sin(p) + c[2] * np.sin(2 * p)
    return c[0] + c[1] * np.cos(p) + c[2] * np.cos(2 * p)


def test_legacy_comparison(lut):
    if not os.path.exists(LEGACY_LUT):
        return {"available": False}
    a, solz, senz = _legacy_reader()
    depol = float(lut.attrs.get("depolarization_factor", 0.028255))
    cases = [(0.1, 45.0, 46.86, 90.0), (0.1, 30.0, 31.99, 0.0),
             (0.4, 45.0, 46.86, 90.0), (0.4, 60.0, 61.74, 180.0),
             (0.05, 15.0, 17.11, 60.0)]
    rows = []
    for tau, ths, thv, phi in cases:
        I_leg = _legacy_coef(a, solz, senz, tau, ths, thv, phi, comp=0)
        Q_leg = _legacy_coef(a, solz, senz, tau, ths, thv, phi, comp=1)
        U_leg = _legacy_coef(a, solz, senz, tau, ths, thv, phi, comp=2)
        c = lut.kernel_at(np.array([tau]), np.array([ths]), np.array([thv]))[0]
        p = np.deg2rad(phi)
        I_new = c[0, 0] + c[0, 1] * np.cos(p) + c[0, 2] * np.cos(2 * p)
        Q_new = c[1, 0] + c[1, 1] * np.cos(p) + c[1, 2] * np.cos(2 * p)
        U_new = c[2, 1] * np.sin(p) + c[2, 2] * np.sin(2 * p)
        rows.append({
            "tau": tau, "theta_s": ths, "theta_v": thv, "phi": phi,
            "I_legacy": float(I_leg), "I_new": float(I_new),
            "I_rel_diff": float((I_new - I_leg) / I_leg),
            "Q_legacy": float(Q_leg), "Q_new": float(Q_new),
            "U_legacy": float(U_leg), "U_new": float(U_new),
        })
    diffs = np.array([r["I_rel_diff"] for r in rows])
    return {
        "available": True,
        "depol_new": depol,
        "cases": rows,
        "mean_I_rel_diff": float(diffs.mean()),
        "rms_I_rel_diff": float(np.sqrt(np.mean(diffs ** 2))),
        "note": ("Legacy Rayleigh.dat uses an undocumented effective depolarization/"
                 "phase parameterisation (fitted P11 ~ 0.83 + 0.72*cos^2(Theta)) and a ~7% "
                 "tau/amplitude offset relative to standard Rayleigh (delta=0.028255); "
                 "the new LUT uses physically standard Rayleigh scattering."),
    }


def test_oli_band_level(lut):
    """OLI band-level comparison new LUT vs legacy LUT (legacy F0 and tau)."""
    if not os.path.exists(LEGACY_LUT):
        return {"available": False}
    a, solz, senz = _legacy_reader()
    # legacy OLI F0 and wavelengths from legacy common.py (hard-coded for comparison)
    legacy_wl_um = {"B1": 0.443, "B2": 0.482, "B3": 0.561, "B4": 0.655, "B5": 0.865, "B6": 1.610, "B7": 2.200}
    legacy_f0 = {"B1": 1972.28, "B2": 2019.63, "B3": 1861.11, "B4": 1569.34,
                 "B5": 960.37, "B6": 238.83, "B7": 80.50}
    rows = []
    for band in ["B1", "B2", "B3", "B4", "B5", "B6", "B7"]:
        wl_nm = legacy_wl_um[band] * 1000.0
        tau_leg = 0.008569 * (legacy_wl_um[band]) ** -4 * (
            1 + 0.0113 * legacy_wl_um[band] ** -2 + 0.00013 * legacy_wl_um[band] ** -4)
        # legacy extrapolation: below tau_min -> 3-point quadratic (approx by linear here)
        L_leg = legacy_f0[band] * _legacy_coef(a, solz, senz, max(tau_leg, 0.0022), 30.0, 20.0, 90.0)
        r = lut.band_radiance("OLI_L8", band, 30.0, 20.0, 90.0, 1013.25)
        L_new = r["Lr_I"]
        rows.append({
            "band": band, "lambda_eff_nm": r["lambda_eff_nm"],
            "f0_legacy": legacy_f0[band], "f0_new": r["f0_band"],
            "Lr_legacy": float(L_leg), "Lr_new": float(L_new),
            "rel_diff": float((L_new - L_leg) / L_leg) if L_leg != 0 else None,
        })
    return {"available": True, "cases": rows}


def main():
    lut = SpectralRayleighLUT()
    report = {
        "lut_file": lut.path,
        "lut_sha256": lut.attrs.get("sha256", ""),
        "grid": {
            "wavelength_nm": [float(lut.wavelength[0]), float(lut.wavelength[-1]), int(lut.wavelength.size)],
            "tau": [float(lut.tau[0]), float(lut.tau[-1]), int(lut.tau.size)],
            "solz": [float(lut.solz[0]), float(lut.solz[-1]), int(lut.solz.size)],
            "senz": [float(lut.senz[0]), float(lut.senz[-1]), int(lut.senz.size)],
        },
        "test_single_scattering": test_single_scattering(lut),
        "test_physical_constraints": test_physical_constraints(lut),
        "test_convergence": test_convergence(lut),
        "test_pressure": test_pressure(lut),
        "test_spectral": test_spectral(lut),
        "test_rsr_integration": test_rsr_integration(lut),
        "test_legacy_comparison": test_legacy_comparison(lut),
        "test_oli_band_level": test_oli_band_level(lut),
    }
    with open(os.path.join(OUT_DIR, "validation_report.json"), "w", encoding="utf-8") as fh:
        json.dump(report, fh, indent=2, ensure_ascii=False)
    print(json.dumps(report, indent=2, ensure_ascii=False)[:4000])


if __name__ == "__main__":
    main()
