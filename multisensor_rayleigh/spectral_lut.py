# -*- coding: utf-8 -*-
"""
spectral_lut.py
---------------
Loader and physical evaluation engine for the spectrally-resolved Rayleigh
LUT ``Rayleigh_Spectral.dat`` produced by ``generate_rayleigh_spectral_lut.py``.

Key physics
-----------
For a pure molecular (Rayleigh) atmosphere with single-scattering albedo 1
and black surface, the normalized Stokes radiance coefficient
    coef(lam; tau, theta_s, theta_v, phi) = I / F0
depends on wavelength only through the Rayleigh optical depth
    tau_r(lam, P) = tau_r(lam, 1013.25 hPa) * P / 1013.25
and through the (weakly wavelength-independent) depolarization factor.
The LUT therefore stores:
  * kernel(tau, solz, senz, stokes, fourier)  -- the RT solution on an
    explicit optical-depth grid, and
  * wavelength(nm), tau_r(wavelength), and mono_coef(wavelength, solz,
    senz, stokes, fourier) -- the explicit spectral axis obtained by
    evaluating the kernel at tau_r(lam) (1013.25 hPa).
Pressure scaling is applied by re-evaluating the kernel at
tau_r(lam) * P / 1013.25.

Band integration uses the real sensor RSR:
    Lr_band = int F0(lam) * coef(lam) * RSR(lam) dlam / int RSR(lam) dlam
"""
from __future__ import annotations

import os
import numpy as np

import sensors

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DEFAULT_LUT_PATH = os.path.join(BASE_DIR, "Rayleigh_Spectral.dat")
DEFAULT_INFO_PATH = os.path.join(BASE_DIR, "Rayleigh_Spectral_info.json")

N_COL_PER_ATMCM = 2.687e19

# O3 absorption cross-section (1e-21 cm^2/molecule at 273 K), Chappuis + Huggins
# tail, after Bogumil et al. (2003) / Serdyuchenko et al. (2014); same table
# as used by the legacy OLI pipeline.
_O3_WL_NM = np.array([
    400, 410, 420, 430, 440, 450, 460, 470, 480, 490, 500, 510, 520,
    530, 540, 550, 560, 570, 580, 590, 600, 610, 620, 630, 640, 650,
    660, 670, 680, 690, 700, 710, 720, 730, 740, 750, 760, 770, 780,
    790, 800], dtype=np.float64)
_O3_SIG21 = np.array([
    0.006, 0.007, 0.009, 0.011, 0.014, 0.020, 0.045, 0.130, 0.330,
    0.560, 0.900, 1.350, 1.850, 2.400, 2.900, 3.400, 3.850, 4.250,
    4.650, 4.950, 5.150, 5.200, 5.100, 4.900, 4.550, 4.100, 3.550,
    2.950, 2.350, 1.800, 1.350, 0.980, 0.700, 0.480, 0.330, 0.220,
    0.150, 0.100, 0.070, 0.040, 0.020], dtype=np.float64) * 1e-21

OZONE_DU_MONTH = np.array([300.0, 315.0, 330.0, 335.0, 325.0, 312.0,
                           302.0, 296.0, 286.0, 276.0, 282.0, 292.0])


def ozone_du(month):
    idx = np.clip(np.rint(np.asarray(month, dtype=float)).astype(int), 1, 12) - 1
    return float(OZONE_DU_MONTH[idx]) if np.ndim(month) == 0 else OZONE_DU_MONTH[idx]


def ozone_sigma(wl_nm):
    """O3 cross-section (cm^2/molecule) at wavelength in nm."""
    wl = np.asarray(wl_nm, dtype=np.float64)
    return np.interp(wl, _O3_WL_NM, _O3_SIG21, left=_O3_SIG21[0], right=0.0)


def ozone_tau_band(wl_nm, rsr, u_oz=0.30):
    """RSR-weighted band-averaged ozone optical depth."""
    wl = np.asarray(wl_nm, dtype=np.float64)
    r = np.asarray(rsr, dtype=np.float64)
    sig = ozone_sigma(wl)
    num = np.trapezoid(sig * r, wl)
    den = np.trapezoid(r, wl)
    return float(num / den * float(u_oz) * N_COL_PER_ATMCM)


def ozone_transmittance_band(wl_nm, rsr, theta_s, theta_v, u_oz=0.30):
    us = max(np.cos(np.deg2rad(theta_s)), 1e-4)
    uv = max(np.cos(np.deg2rad(theta_v)), 1e-4)
    return float(np.exp(-ozone_tau_band(wl_nm, rsr, u_oz) * (1.0 / us + 1.0 / uv)))


def tau_rayleigh(wavelength_nm, pressure_hpa=1013.25):
    """Bodhaine et al. (1999) Rayleigh optical depth at sea level, scaled
    linearly with surface pressure.  wavelength in nm."""
    lam_um = np.asarray(wavelength_nm, dtype=np.float64) / 1000.0
    lam_um = np.maximum(lam_um, 1e-6)
    tau = 0.008569 * lam_um ** (-4) * (1.0 + 0.0113 * lam_um ** (-2)
                                       + 0.00013 * lam_um ** (-4))
    return tau * (float(pressure_hpa) / 1013.25)


class SpectralRayleighLUT:
    """Spectrally-resolved Rayleigh LUT (NetCDF4) reader and evaluator."""

    def __init__(self, path: str = DEFAULT_LUT_PATH):
        import netCDF4
        self.path = path
        ds = netCDF4.Dataset(path, "r")
        self.wavelength = np.asarray(ds.variables["wavelength"][:], dtype=np.float64)
        self.tau_r = np.asarray(ds.variables["tau_r"][:], dtype=np.float64)
        self.tau = np.asarray(ds.variables["tau"][:], dtype=np.float64)
        self.solz = np.asarray(ds.variables["solz"][:], dtype=np.float64)
        self.senz = np.asarray(ds.variables["senz"][:], dtype=np.float64)
        k = np.asarray(ds.variables["kernel"][:], dtype=np.float64)
        # stored dims: (tau, stokes, fourier, solz, senz)
        self.kernel = np.transpose(k, (0, 3, 4, 1, 2))  # (tau, solz, senz, stokes, fourier)
        self.mono_coef = np.asarray(ds.variables["mono_coef"][:], dtype=np.float64)
        # stored dims: (wavelength, stokes, fourier, solz, senz)
        self.attrs = {a: ds.getncattr(a) for a in ds.ncattrs()}
        ds.close()
        # merge provenance info from the sibling JSON (sha256, solver params)
        self.info = {}
        info_path = os.path.splitext(path)[0] + "_info.json"
        if os.path.exists(info_path):
            import json
            with open(info_path, "r", encoding="utf-8") as fh:
                self.info = json.load(fh)
            if self.info.get("sha256"):
                self.attrs.setdefault("sha256", self.info["sha256"])
            prov = self.info.get("provenance", {})
            if prov.get("depolarization_factor") is not None:
                self.attrs.setdefault("depolarization_factor", prov["depolarization_factor"])
        # precompute axis spacing
        self._tau = self.tau
        self._solz = self.solz
        self._senz = self.senz

    # ------------------------------------------------------------------
    # low-level trilinear interpolation with linear extrapolation
    # ------------------------------------------------------------------
    @staticmethod
    def _bracket(axis, x):
        n = axis.size
        idx = np.searchsorted(axis, x, side="right") - 1
        idx = np.clip(idx, 0, n - 2)
        w = (x - axis[idx]) / (axis[idx + 1] - axis[idx])
        return idx, w

    def kernel_at(self, tau, solz, senz):
        """Interpolate kernel at (tau, solz, senz) -> (N, 3, 3)."""
        tau = np.atleast_1d(np.asarray(tau, dtype=np.float64))
        solz = np.atleast_1d(np.asarray(solz, dtype=np.float64))
        senz = np.atleast_1d(np.asarray(senz, dtype=np.float64))
        tau, solz, senz = np.broadcast_arrays(tau, solz, senz)
        shp = tau.shape
        tau, solz, senz = tau.ravel(), solz.ravel(), senz.ravel()
        i, wt = self._bracket(self._tau, tau)
        j, ws = self._bracket(self._solz, solz)
        k, wv = self._bracket(self._senz, senz)
        K = self.kernel
        w000 = (1 - wt) * (1 - ws) * (1 - wv)
        w001 = (1 - wt) * (1 - ws) * wv
        w010 = (1 - wt) * ws * (1 - wv)
        w011 = (1 - wt) * ws * wv
        w100 = wt * (1 - ws) * (1 - wv)
        w101 = wt * (1 - ws) * wv
        w110 = wt * ws * (1 - wv)
        w111 = wt * ws * wv
        out = (w000[:, None, None] * K[i, j, k]
               + w001[:, None, None] * K[i, j, k + 1]
               + w010[:, None, None] * K[i, j + 1, k]
               + w011[:, None, None] * K[i, j + 1, k + 1]
               + w100[:, None, None] * K[i + 1, j, k]
               + w101[:, None, None] * K[i + 1, j, k + 1]
               + w110[:, None, None] * K[i + 1, j + 1, k]
               + w111[:, None, None] * K[i + 1, j + 1, k + 1])
        return out.reshape(shp + (3, 3))

    def coef_fourier(self, wavelength_nm, theta_s, theta_v, pressure_hpa=1013.25):
        """Monochromatic normalized Stokes coefficient Fourier components.

        Returns array (..., 3, 3) = (stokes[I,Q,U], fourier[c0,c1,c2]).
        """
        wl = np.atleast_1d(np.asarray(wavelength_nm, dtype=np.float64))
        ts = np.atleast_1d(np.asarray(theta_s, dtype=np.float64))
        tv = np.atleast_1d(np.asarray(theta_v, dtype=np.float64))
        wl, ts, tv = np.broadcast_arrays(wl, ts, tv)
        shp = wl.shape
        tau = tau_rayleigh(wl.ravel(), pressure_hpa)
        out = self.kernel_at(tau, ts.ravel(), tv.ravel())
        return out.reshape(shp + (3, 3))

    @staticmethod
    def reconstruct(c, phi_deg):
        """Reconstruct (I, Q, U) from Fourier coefficients c (..., 3, 3)."""
        phi_arr = np.asarray(phi_deg, dtype=np.float64)
        scalar = phi_arr.ndim == 0
        phi = np.deg2rad(np.atleast_1d(phi_arr))
        cp, c2p, sp, s2p = np.cos(phi), np.cos(2 * phi), np.sin(phi), np.sin(2 * phi)
        # broadcast c (...,3,3) with phi (P,) -> (..., P)
        cI, cQ, cU = c[..., 0, :], c[..., 1, :], c[..., 2, :]
        I = cI[..., 0, None] + cI[..., 1, None] * cp + cI[..., 2, None] * c2p
        Q = cQ[..., 0, None] + cQ[..., 1, None] * cp + cQ[..., 2, None] * c2p
        U = cU[..., 0, None] + cU[..., 1, None] * sp + cU[..., 2, None] * s2p
        if scalar:
            I, Q, U = I[..., 0], Q[..., 0], U[..., 0]
        return I, Q, U

    # ------------------------------------------------------------------
    # monochromatic and band radiances
    # ------------------------------------------------------------------
    def mono_radiance(self, wavelength_nm, theta_s, theta_v, phi_deg,
                      pressure_hpa=1013.25, f0=None):
        """Monochromatic Rayleigh radiance Lr (W m-2 sr-1 um-1) for I, Q, U.

        f0: optional spectral solar irradiance (W m-2 um-1) at wavelength_nm;
        if None Thuillier (2003) is used.
        """
        wl = np.atleast_1d(np.asarray(wavelength_nm, dtype=np.float64))
        if f0 is None:
            f0 = sensors.solar_f0(wl)
        f0 = np.atleast_1d(np.asarray(f0, dtype=np.float64))
        c = self.coef_fourier(wl, theta_s, theta_v, pressure_hpa)  # (nwl,3,3)
        I, Q, U = self.reconstruct(c, phi_deg)
        if I.ndim == 1:
            I, Q, U = I * f0, Q * f0, U * f0
        else:
            I, Q, U = I * f0[:, None], Q * f0[:, None], U * f0[:, None]
        return {"I": I, "Q": Q, "U": U,
                "coef_I": I / f0 if I.ndim == 1 else I / f0[:, None],
                "wavelength_nm": wl, "f0": f0}

    def band_radiance(self, sensor, band, theta_s, theta_v, phi_deg,
                      pressure_hpa=1013.25, f0_override=None):
        """RSR-integrated Rayleigh radiance for a sensor band.

        Returns dict with keys Lr (I,Q,U) in W m-2 sr-1 um-1, lambda_eff_nm,
        f0_band, tau_r_eff, and metadata.
        """
        key = sensors.resolve_sensor(sensor)
        wl, rsr = sensors.band_response(key, band)
        f0 = sensors.solar_f0(wl) if f0_override is None else np.asarray(f0_override, dtype=np.float64)
        c = self.coef_fourier(wl, theta_s, theta_v, pressure_hpa)  # (nwl,3,3)
        I, Q, U = self.reconstruct(c, phi_deg)  # (nwl, nphi)
        w = rsr / np.trapezoid(rsr, wl)
        # trapezoid weights: int g dlam / int RSR dlam
        def integ(arr):
            if arr.ndim == 1:
                return float(np.trapezoid(arr * (f0 * rsr), wl) / np.trapezoid(rsr, wl))
            return np.trapezoid(arr * (f0 * rsr)[:, None], wl, axis=0) / np.trapezoid(rsr, wl)
        Lr_I, Lr_Q, Lr_U = integ(I), integ(Q), integ(U)
        lam_eff = float(np.trapezoid(wl * rsr, wl) / np.trapezoid(rsr, wl))
        f0_band = float(np.trapezoid(f0 * rsr, wl) / np.trapezoid(rsr, wl))
        return {
            "Lr": Lr_I, "Lr_I": Lr_I, "Lr_Q": Lr_Q, "Lr_U": Lr_U,
            "lambda_eff_nm": lam_eff, "f0_band": f0_band,
            "tau_r_eff": float(tau_rayleigh(lam_eff, pressure_hpa)),
            "sensor": key, "band": band,
        }

    def band_radiance_table(self, sensor, theta_s, theta_v, phi_deg,
                            pressure_hpa=1013.25):
        """All bands of a sensor -> dict band -> result."""
        key = sensors.resolve_sensor(sensor)
        out = {}
        for b in sensors.SENSOR_SPECS[key]["bands"]:
            out[b] = self.band_radiance(key, b, theta_s, theta_v, phi_deg, pressure_hpa)
        return out


def _self_test():
    lut = SpectralRayleighLUT()
    print("LUT:", lut.path)
    print("wavelength:", lut.wavelength[0], lut.wavelength[-1], lut.wavelength.size)
    print("tau nodes:", lut.tau.size, lut.tau[0], lut.tau[-1])
    print("solz:", lut.solz.size, lut.solz[0], lut.solz[-1])
    print("senz:", lut.senz.size, lut.senz[0], lut.senz[-1])
    r = lut.band_radiance("OLI_L8", "B3", 30.0, 20.0, 90.0, 1013.25)
    print("OLI B3 Lr:", r["Lr"], "lam_eff:", r["lambda_eff_nm"], "F0:", r["f0_band"])


if __name__ == "__main__":
    _self_test()
