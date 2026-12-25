# -*- coding: utf-8 -*-
"""
generate_rayleigh_spectral_lut.py
---------------------------------
Route B generator: rebuild a generic, spectrally-resolved Rayleigh LUT from
first-principles vector radiative transfer (vector SOS solver in vector_rt.py),
after confirming that the original He(2006) RT model source is unavailable.

Outputs (in the project directory by default):
  Rayleigh_Spectral.dat        NetCDF4 with explicit wavelength dimension
  Rayleigh_Spectral_info.json  human/machine readable metadata

LUT layout
----------
dimensions:
  wavelength (nm) : 400..2500 step 10 (211)
  tau             : dimensionless Rayleigh optical depth, 2e-4..0.6
  stokes          : I, Q, U
  fourier         : c0, c1, c2  (I,Q: cos series; U: sin series)
  solz (deg)      : 0..87 step 3 (30)
  senz (deg)      : 0..88 step 2 (45)
variables:
  kernel(tau, stokes, fourier, solz, senz) float32
      normalized coefficient coef = I/F0 per unit optical depth (RT solution)
  wavelength(wavelength) float32 [nm]
  tau_r(wavelength) float32  -- Bodhaine(1999) Rayleigh tau at 1013.25 hPa
  mono_coef(wavelength, stokes, fourier, solz, senz) float32
      kernel evaluated at tau_r(wavelength); explicit spectral axis

Usage:
  python generate_rayleigh_spectral_lut.py [--quick] [--out DIR]
"""
from __future__ import annotations

import argparse
import datetime as _dt
import hashlib
import json
import os
import sys
import time

import numpy as np
from scipy.interpolate import PchipInterpolator

from vector_rt import solve_rayleigh_fourier
from spectral_lut import tau_rayleigh

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

DEPOL_DEFAULT = 0.028255

SOLZ = np.arange(0.0, 88.0, 3.0)          # 30 points 0..87
SENZ = np.arange(0.0, 89.0, 2.0)          # 45 points 0..88
WAVELENGTH = np.arange(400.0, 2501.0, 10.0)  # 211 points 400..2500 nm
TAU = np.unique(np.concatenate([
    np.geomspace(2e-4, 0.01, 9),
    np.linspace(0.015, 0.6, 27),
]))


def _solve_one(tau, theta_s, depol, n_mu, n_order, senz_grid):
    n_tau = int(np.clip(round(tau / 0.012) + 4, 8, 48))
    res = solve_rayleigh_fourier(
        tau, np.cos(np.deg2rad(theta_s)), depol=depol,
        n_mu=n_mu, n_tau=n_tau, n_order=n_order, tol=1e-7,
    )
    mu_nodes = res["mu"]
    mu_t = np.cos(np.deg2rad(senz_grid))
    order = np.argsort(mu_nodes)
    mu_s = mu_nodes[order]
    out = np.empty((len(senz_grid), 3, 3), dtype=np.float64)  # (senz, stokes, fourier)
    for s in range(3):
        arr = res[["I", "Q", "U"][s]][:, order]  # (3, nmu)
        for f in range(3):
            if s == 2 and f == 0:
                out[:, s, f] = 0.0
                continue
            interp = PchipInterpolator(mu_s, arr[f], extrapolate=True)
            out[:, s, f] = interp(mu_t)
    return out


def build_kernel(depol=DEPOL_DEFAULT, n_mu=32, n_order=10, quick=False):
    solz = SOLZ[::3] if quick else SOLZ
    senz = SENZ[::3] if quick else SENZ
    tau = TAU[::4] if quick else TAU
    kernel = np.zeros((len(tau), len(solz), len(senz), 3, 3), dtype=np.float64)
    t0 = time.time()
    for i, t in enumerate(tau):
        for j, ts in enumerate(solz):
            kernel[i, j] = _solve_one(float(t), float(ts), depol, n_mu, n_order, senz)
        print(f"[kernel] tau[{i+1}/{len(tau)}]={t:.5f} elapsed={time.time()-t0:.1f}s", flush=True)
    return tau, solz, senz, kernel


def write_lut(path_dat, path_json, tau, solz, senz, kernel, depol,
              n_mu, n_order, quick=False):
    import netCDF4
    wavelength = WAVELENGTH[::10] if quick else WAVELENGTH
    tau_r = tau_rayleigh(wavelength, 1013.25)

    # mono_coef: evaluate kernel at tau_r(wavelength)
    wl_grid, solz_grid, senz_grid = np.meshgrid(wavelength, solz, senz, indexing="ij")
    from spectral_lut import SpectralRayleighLUT
    # build a lightweight interpolator from in-memory arrays
    K = kernel  # (tau, solz, senz, 3, 3)
    tau_ax, solz_ax, senz_ax = tau, solz, senz

    def bracket(axis, x):
        idx = np.searchsorted(axis, x, side="right") - 1
        idx = np.clip(idx, 0, axis.size - 2)
        w = (x - axis[idx]) / (axis[idx + 1] - axis[idx])
        return idx, w

    tv = tau_r[:, None, None] * np.ones_like(solz_grid)
    sv = solz_grid
    vv = senz_grid
    tv, sv, vv = tv.ravel(), sv.ravel(), vv.ravel()
    i, wt = bracket(tau_ax, tv)
    j, ws = bracket(solz_ax, sv)
    k, wv = bracket(senz_ax, vv)
    mono = np.zeros((tv.size, 3, 3), dtype=np.float64)
    corners = [
        ((1 - wt) * (1 - ws) * (1 - wv), i, j, k),
        ((1 - wt) * (1 - ws) * wv, i, j, k + 1),
        ((1 - wt) * ws * (1 - wv), i, j + 1, k),
        ((1 - wt) * ws * wv, i, j + 1, k + 1),
        (wt * (1 - ws) * (1 - wv), i + 1, j, k),
        (wt * (1 - ws) * wv, i + 1, j, k + 1),
        (wt * ws * (1 - wv), i + 1, j + 1, k),
        (wt * ws * wv, i + 1, j + 1, k + 1),
    ]
    for wgt, ii, jj, kk in corners:
        mono += wgt[:, None, None] * K[ii, jj, kk]
    mono = mono.reshape(wavelength.size, solz.size, senz.size, 3, 3)

    ds = netCDF4.Dataset(path_dat, "w", format="NETCDF4")
    ds.createDimension("wavelength", wavelength.size)
    ds.createDimension("tau", tau.size)
    ds.createDimension("stokes", 3)
    ds.createDimension("fourier", 3)
    ds.createDimension("solz", solz.size)
    ds.createDimension("senz", senz.size)

    vw = ds.createVariable("wavelength", "f4", ("wavelength",))
    vw[:] = wavelength.astype(np.float32)
    vw.units = "nm"
    vw.long_name = "wavelength (vacuum/air not distinguished, standard RT convention)"
    vtr = ds.createVariable("tau_r", "f4", ("wavelength",))
    vtr[:] = tau_r.astype(np.float32)
    vtr.units = "1"
    vtr.long_name = "Rayleigh optical depth at 1013.25 hPa (Bodhaine et al. 1999)"
    vt = ds.createVariable("tau", "f4", ("tau",))
    vt[:] = tau.astype(np.float32)
    vt.units = "1"
    vt.long_name = "Rayleigh optical depth (vertical, black surface)"
    vs = ds.createVariable("solz", "f4", ("solz",))
    vs[:] = solz.astype(np.float32)
    vs.units = "degree"
    vs.long_name = "solar zenith angle"
    vv_ = ds.createVariable("senz", "f4", ("senz",))
    vv_[:] = senz.astype(np.float32)
    vv_.units = "degree"
    vv_.long_name = "sensor (view) zenith angle"

    vk = ds.createVariable("kernel", "f4", ("tau", "stokes", "fourier", "solz", "senz"),
                           zlib=True, complevel=4)
    vk[:] = np.transpose(kernel, (0, 3, 4, 1, 2)).astype(np.float32)
    vk.units = "1"
    vk.long_name = "normalized Stokes radiance coefficient I/F0 (and Q/F0, U/F0) Fourier components"
    vm = ds.createVariable("mono_coef", "f4", ("wavelength", "stokes", "fourier", "solz", "senz"),
                           zlib=True, complevel=4)
    vm[:] = np.transpose(mono, (0, 3, 4, 1, 2)).astype(np.float32)
    vm.units = "1"
    vm.long_name = "monochromatic normalized coefficient at tau_r(wavelength), 1013.25 hPa"

    g = ds
    g.title = "Rayleigh_Spectral LUT (Route B vector RT rebuild)"
    g.sensor = "generic (spectral; band integration uses external real RSR)"
    g.conventions = "Stokes I,Q,U; I/Q Fourier cos series c0+c1 cos(phi)+c2 cos(2phi); U sin series c1 sin(phi)+c2 sin(2phi)"
    g.scattering_angle = "cos(Theta) = -cos(theta_s) cos(theta_v) + sin(theta_s) sin(theta_v) cos(phi)"
    g.normalization = "coef = I/F0 (F0 = solar irradiance normal to beam); Lr = F0 * coef"
    g.surface = "black (zero upward diffuse radiance)"
    g.depolarization_factor = float(depol)
    g.single_scattering_albedo = 1.0
    g.tau_definition = "vertical Rayleigh optical depth; tau_r(lambda,P)=Bodhaine(1999)*P/1013.25"
    g.generator = "generate_rayleigh_spectral_lut.py + vector_rt.py (vector SOS, Fourier m=0,1,2)"
    g.created_utc = _dt.datetime.utcnow().strftime("%Y-%m-%dT%H:%M:%SZ")
    g.n_mu_quadrature = int(n_mu)
    g.n_scattering_orders = int(n_order)
    ds.close()

    # sha256
    h = hashlib.sha256()
    with open(path_dat, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    sha = h.hexdigest()

    info = {
        "file": os.path.basename(path_dat),
        "path": path_dat,
        "sha256": sha,
        "created_utc": _dt.datetime.utcnow().strftime("%Y-%m-%dT%H:%M:%SZ"),
        "provenance": {
            "route": "B (rebuild from vector radiative transfer)",
            "original_he2006_source_available": False,
            "solver": "vector SOS plane-parallel Rayleigh RT with depolarization (vector_rt.py)",
            "depolarization_factor": depol,
            "n_mu_quadrature": n_mu,
            "n_scattering_orders": n_order,
            "tau_rayleigh_formula": "Bodhaine et al. (1999): tau=0.008569*lam^-4*(1+0.0113*lam^-2+0.00013*lam^-4), lam in um, *P/1013.25",
        },
        "dimensions": {
            "wavelength": {"size": int(wavelength.size), "min": float(wavelength[0]), "max": float(wavelength[-1]),
                           "step": 10.0, "unit": "nm"},
            "tau": {"size": int(tau.size), "min": float(tau[0]), "max": float(tau[-1]),
                    "nodes": [float(x) for x in tau]},
            "stokes": ["I", "Q", "U"],
            "fourier": ["c0", "c1", "c2"],
            "solz": {"size": int(solz.size), "min": float(solz[0]), "max": float(solz[-1]), "step": 3.0,
                     "unit": "degree"},
            "senz": {"size": int(senz.size), "min": float(senz[0]), "max": float(senz[-1]), "step": 2.0,
                     "unit": "degree"},
        },
        "variables": {
            "kernel": {"dims": ["tau", "stokes", "fourier", "solz", "senz"], "dtype": "float32",
                       "description": "normalized Stokes coefficient Fourier components vs tau"},
            "mono_coef": {"dims": ["wavelength", "stokes", "fourier", "solz", "senz"], "dtype": "float32",
                          "description": "explicit wavelength table: kernel evaluated at tau_r(wavelength)"},
            "tau_r": {"dims": ["wavelength"], "description": "Rayleigh tau at 1013.25 hPa"},
        },
        "conventions": {
            "stokes": "I, Q, U in local meridian plane (Q=I_par-I_perp, par along e_theta); V=0",
            "fourier": "I(phi)=c0+c1*cos(phi)+c2*cos(2phi); Q same; U(phi)=c1*sin(phi)+c2*sin(2phi)",
            "phi": "relative azimuth between sun and view; sun at phi=0",
            "scattering_angle": "cos(Theta)=-cos(ts)*cos(tv)+sin(ts)*sin(tv)*cos(phi)",
            "normalization": "coef = I/F0; Lr = F0*coef",
            "pressure": "tau_r(lam,P)=tau_r(lam,1013.25)*P/1013.25; interpolate kernel in tau",
            "interpolation": "trilinear in (tau, solz, senz); linear extrapolation in tau and solz; clamp senz to [0,88]",
            "surface": "black surface (Rayleigh only)",
        },
        "notes": [
            "No sensor band integration is baked in: the LUT is spectrally continuous and sensor-agnostic.",
            "Band integration must use the real sensor RSR and solar F0 (see sensors.py / spectral_lut.py).",
            "Legacy Rayleigh.dat is monochromatic (OLI B3-like, tau axis only); this LUT adds explicit wavelength and covers tau down to 2e-4 for SWIR bands.",
        ],
    }
    with open(path_json, "w", encoding="utf-8") as fh:
        json.dump(info, fh, indent=2, ensure_ascii=False)
    return info


def main(argv=None):
    ap = argparse.ArgumentParser(description="Generate Rayleigh_Spectral.dat (Route B)")
    ap.add_argument("--quick", action="store_true", help="reduced grids for smoke test")
    ap.add_argument("--n-mu", type=int, default=32)
    ap.add_argument("--n-order", type=int, default=10)
    ap.add_argument("--depol", type=float, default=DEPOL_DEFAULT)
    ap.add_argument("--out", default=BASE_DIR)
    args = ap.parse_args(argv)

    os.makedirs(args.out, exist_ok=True)
    path_dat = os.path.join(args.out, "Rayleigh_Spectral.dat")
    path_json = os.path.join(args.out, "Rayleigh_Spectral_info.json")

    tau, solz, senz, kernel = build_kernel(args.depol, args.n_mu, args.n_order, quick=args.quick)
    info = write_lut(path_dat, path_json, tau, solz, senz, kernel, args.depol,
                     args.n_mu, args.n_order, quick=args.quick)
    print("written:", path_dat, os.path.getsize(path_dat), "bytes")
    print("sha256:", info["sha256"])
    print("info:", path_json)


if __name__ == "__main__":
    main()
