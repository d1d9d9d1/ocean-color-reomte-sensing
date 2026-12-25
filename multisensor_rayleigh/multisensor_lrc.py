# -*- coding: utf-8 -*-
"""
multisensor_lrc.py
------------------
Unified multi-sensor Rayleigh scattering correction engine (Route B).

Workflow per scene / band:
  1. read DN / TOA reflectance and calibrate to TOA radiance Lt [W m-2 sr-1 um-1]
  2. compute RSR-integrated Rayleigh radiance Lr from the spectral LUT
     (real sensor RSR + Thuillier 2003 solar F0, pressure-scaled tau_r)
  3. ozone transmittance correction:
       remove    : Lrc = Lt / tg - Lr
       attenuate : Lrc = Lt - Lr * tg
  4. Rayleigh-corrected TOA reflectance (rho_rc) as a derived diagnostic
     (not water-leaving Rrs) in the NetCDF output
  5. NetCDF4 writer with strict provenance metadata

Supported sensors: Landsat 1-5 MSS, Landsat 4/5 TM, Landsat 8/9 OLI,
Sentinel-2 A/B/C MSI.  HY-1 CZI is out of scope by decision.
"""
from __future__ import annotations

import datetime as _dt
import glob
import json
import os
import re

import numpy as np

import sensors
from spectral_lut import (
    SpectralRayleighLUT,
    ozone_du,
    ozone_tau_band,
    ozone_transmittance_band,
    tau_rayleigh,
)

try:
    import rasterio
except Exception:  # pragma: no cover
    rasterio = None


# ---------------------------------------------------------------------------
# MTL / metadata helpers
# ---------------------------------------------------------------------------
def parse_mtl(path):
    """Parse a Landsat MTL text file into a flat dict (case-sensitive keys)."""
    meta = {}
    with open(path, "r", encoding="utf-8", errors="ignore") as fh:
        for line in fh:
            s = line.strip()
            if not s or s.startswith("GROUP") or s.startswith("END_GROUP"):
                continue
            m = re.match(r'^([A-Z0-9_]+)\s*=\s*(.*)$', s)
            if m:
                key, val = m.group(1), m.group(2).strip().strip('"')
                meta[key] = val
    return meta


def _f(meta, key, default=None):
    try:
        return float(meta[key])
    except Exception:
        return default


def scene_geometry(meta, default_view_zenith=0.0, default_view_azimuth=90.0):
    """Return scene-level (theta_s, theta_v, phi_rel) in degrees."""
    sun_elev = _f(meta, "SUN_ELEVATION", None)
    if sun_elev is None:
        sun_elev = 90.0 - _f(meta, "SUN_ZENITH", 30.0)
    sun_az = _f(meta, "SUN_AZIMUTH", 0.0)
    theta_s = 90.0 - sun_elev
    theta_v = _f(meta, "VIEW_ZENITH", default_view_zenith)
    view_az = _f(meta, "VIEW_AZIMUTH", default_view_azimuth)
    phi = abs(sun_az - view_az) % 360.0
    if phi > 180.0:
        phi = 360.0 - phi
    return float(theta_s), float(theta_v), float(phi)


# ---------------------------------------------------------------------------
# Radiometric calibration
# ---------------------------------------------------------------------------
def calibrate_to_radiance(dn, sensor, band, meta=None):
    """Convert DN (or L1C reflectance) to TOA radiance W m-2 sr-1 um-1."""
    key = sensors.resolve_sensor(sensor)
    bnum = band.replace("B", "")
    dn = np.asarray(dn, dtype=np.float64)
    meta = meta or {}

    if key.startswith("MSI_"):
        # Sentinel-2 L1C quantized reflectance (DN/10000, baseline offset 1000 for PB>=04.00)
        offset = _f(meta, "QUANTIFICATION_VALUE_OFFSET", 0.0)
        q = _f(meta, "QUANTIFICATION_VALUE", 10000.0)
        rho = (dn - offset) / q
        info = sensors.band_info(key, band)
        d2 = _f(meta, "D2", 1.0)
        mu_s = _f(meta, "MU_S", np.cos(np.deg2rad(_f(meta, "SUN_ZENITH", 30.0))))
        return rho * info["f0_band"] * mu_s / (np.pi * d2)

    # Landsat family: RADIANCE_MULT_BAND_x / RADIANCE_ADD_BAND_x
    mult = _f(meta, f"RADIANCE_MULT_BAND_{bnum}", None)
    add = _f(meta, f"RADIANCE_ADD_BAND_{bnum}", None)
    if mult is not None and add is not None:
        return dn * mult + add
    # fallback LMIN/LMAX & QCAL
    lmin = _f(meta, f"RADIANCE_MINIMUM_BAND_{bnum}", _f(meta, f"LMIN_BAND_{bnum}", None))
    lmax = _f(meta, f"RADIANCE_MAXIMUM_BAND_{bnum}", _f(meta, f"LMAX_BAND_{bnum}", None))
    qmin = _f(meta, f"QUANTIZE_CAL_MIN_BAND_{bnum}", _f(meta, "QCALMIN", 1.0))
    qmax = _f(meta, f"QUANTIZE_CAL_MAX_BAND_{bnum}", _f(meta, "QCALMAX", 255.0))
    if lmin is not None and lmax is not None:
        return (lmax - lmin) / (qmax - qmin) * (dn - qmin) + lmin
    raise ValueError(
        f"No radiometric calibration found for {key} {band}; provide MTL keys "
        f"RADIANCE_MULT_BAND_{bnum}/RADIANCE_ADD_BAND_{bnum} or LMIN/LMAX."
    )


# ---------------------------------------------------------------------------
# Raster IO
# ---------------------------------------------------------------------------
def read_raster(path):
    """Read a single-band raster (GeoTIFF / JP2) -> (array float64, profile)."""
    if rasterio is None:
        raise RuntimeError("rasterio is required to read scene rasters")
    with rasterio.open(path) as src:
        arr = src.read(1).astype(np.float64)
        profile = {
            "transform": tuple(src.transform),
            "crs": str(src.crs) if src.crs else None,
            "width": src.width,
            "height": src.height,
            "nodata": src.nodata,
            "bounds": tuple(src.bounds),
        }
    return arr, profile


# ---------------------------------------------------------------------------
# Correction engine
# ---------------------------------------------------------------------------
class MultiSensorRayleighCorrector:
    """RSR-integrated, pressure/ozone-aware Rayleigh correction."""

    def __init__(self, lut: SpectralRayleighLUT | None = None):
        self.lut = lut or SpectralRayleighLUT()

    def band_terms(self, sensor, band, theta_s, theta_v, phi,
                   pressure_hpa=1013.25, ozone_du_value=300.0):
        """Compute Lr (RSR-integrated) and ozone transmittance for one band."""
        key = sensors.resolve_sensor(sensor)
        wl, rsr = sensors.band_response(key, band)
        Lr = self.lut.band_radiance(key, band, theta_s, theta_v, phi, pressure_hpa)
        u_oz = float(ozone_du_value) / 1000.0
        tg = ozone_transmittance_band(wl, rsr, theta_s, theta_v, u_oz=u_oz)
        return {
            "Lr": float(Lr["Lr_I"]),
            "Lr_Q": float(Lr["Lr_Q"]),
            "Lr_U": float(Lr["Lr_U"]),
            "tg": tg,
            "lambda_eff_nm": Lr["lambda_eff_nm"],
            "f0_band": Lr["f0_band"],
            "tau_r_eff": Lr["tau_r_eff"],
            "tau_oz_band": ozone_tau_band(wl, rsr, u_oz),
        }

    def correct_band(self, Lt, sensor, band, theta_s, theta_v, phi,
                     pressure_hpa=1013.25, ozone_du_value=300.0, mode="remove"):
        """Return dict with Lr, tg, Lrc and terms.

        mode: 'remove'    -> Lrc = Lt / tg - Lr
              'attenuate' -> Lrc = Lt - Lr * tg
              'none'      -> Lrc = Lt - Lr
        """
        terms = self.band_terms(sensor, band, theta_s, theta_v, phi,
                                pressure_hpa, ozone_du_value)
        Lt = np.asarray(Lt, dtype=np.float64)
        if mode == "remove":
            Lrc = Lt / terms["tg"] - terms["Lr"]
        elif mode == "attenuate":
            Lrc = Lt - terms["Lr"] * terms["tg"]
        elif mode == "none":
            Lrc = Lt - terms["Lr"]
        else:
            raise ValueError(f"unknown mode '{mode}'")
        out = dict(terms)
        out["Lt"] = Lt
        out["Lrc"] = Lrc
        out["mode"] = mode
        return out

    def correct_scene(self, sensor, band_arrays, theta_s, theta_v, phi,
                      pressure_hpa=1013.25, ozone_du_value=300.0, mode="remove",
                      meta=None):
        """Correct a dict of {band: DN/reflectance array} or {band: radiance}."""
        key = sensors.resolve_sensor(sensor)
        meta = meta or {}
        results = {}
        for band, arr in band_arrays.items():
            if meta.get("_is_radiance", False):
                Lt = np.asarray(arr, dtype=np.float64)
            else:
                Lt = calibrate_to_radiance(arr, key, band, meta)
            res = self.correct_band(Lt, key, band, theta_s, theta_v, phi,
                                    pressure_hpa, ozone_du_value, mode)
            results[band] = res
        return results


# ---------------------------------------------------------------------------
# Derived products
# ---------------------------------------------------------------------------
def toa_reflectance(L, f0_band, theta_s, d2=1.0):
    mu_s = np.cos(np.deg2rad(theta_s))
    return np.pi * d2 * L / (f0_band * mu_s)


def rho_rc_from_lrc(Lrc, f0_band, theta_s, d2=1.0):
    """Rayleigh-corrected TOA reflectance (dimensionless).

    rho_rc = pi * d2 * Lrc / (F0_band * cos(theta_s))

    Note: this is NOT water-leaving remote sensing reflectance (Rrs); Lrc still
    contains aerosol and surface contributions.
    """
    mu_s = np.cos(np.deg2rad(theta_s))
    return np.pi * d2 * Lrc / (f0_band * mu_s)


# ---------------------------------------------------------------------------
# NetCDF output
# ---------------------------------------------------------------------------
def write_netcdf(out_path, results, sensor, theta_s, theta_v, phi,
                 pressure_hpa, ozone_du_value, mode, meta=None,
                 lut=None, extra_attrs=None):
    """Write correction results to a NetCDF4 file with full provenance."""
    import netCDF4
    meta = meta or {}
    lut = lut or SpectralRayleighLUT()
    bands = list(results.keys())
    # validate all bands share one raster grid before creating the file
    shapes = {b: np.asarray(results[b]["Lrc"]).shape for b in bands}
    if len(set(shapes.values())) > 1:
        detail = ", ".join(f"{b}={s}" for b, s in shapes.items())
        raise ValueError(
            f"Band arrays in one NetCDF must share the same shape; got: {detail}. "
            f"Split multi-resolution bands into separate jobs/files."
        )
    first = results[bands[0]]
    Lrc0 = first["Lrc"]
    if Lrc0.ndim == 2:
        ny, nx = Lrc0.shape
        has_geo = True
    else:
        ny, nx = 1, int(Lrc0.size)
        has_geo = False

    # Sun-Earth distance squared factor used by the reflectance derivation
    try:
        d2 = float(meta.get("D2", 1.0))
    except (TypeError, ValueError):
        d2 = 1.0
    if not np.isfinite(d2) or d2 <= 0:
        d2 = 1.0

    ds = netCDF4.Dataset(out_path, "w", format="NETCDF4")
    ds.createDimension("y", ny)
    ds.createDimension("x", nx)
    ds.createDimension("band", len(bands))
    vb = ds.createVariable("band", str, ("band",))
    for i, b in enumerate(bands):
        vb[i] = b
    for name, data in [("Lt", "toa_radiance"), ("Lr", "rayleigh_radiance"),
                       ("Lrc", "rayleigh_corrected_radiance")]:
        pass
    v_lt = ds.createVariable("Lt", "f4", ("band", "y", "x"), zlib=True, complevel=4)
    v_lr = ds.createVariable("Lr", "f4", ("band", "y", "x"), zlib=True, complevel=4)
    v_lrc = ds.createVariable("Lrc", "f4", ("band", "y", "x"), zlib=True, complevel=4)
    v_rho = ds.createVariable("rho_rc", "f4", ("band", "y", "x"), zlib=True, complevel=4)
    v_lam = ds.createVariable("lambda_eff_nm", "f4", ("band",))
    v_f0 = ds.createVariable("f0_band", "f4", ("band",))
    v_tg = ds.createVariable("ozone_transmittance", "f4", ("band",))
    v_taur = ds.createVariable("tau_r_band", "f4", ("band",))
    for i, b in enumerate(bands):
        r = results[b]
        v_lt[i] = np.asarray(r["Lt"], dtype=np.float32).reshape(ny, nx)
        v_lr[i] = np.float32(r["Lr"])
        v_lrc[i] = np.asarray(r["Lrc"], dtype=np.float32).reshape(ny, nx)
        v_rho[i] = np.asarray(rho_rc_from_lrc(np.asarray(r["Lrc"], dtype=np.float64),
                                              r["f0_band"], theta_s, d2=d2),
                              dtype=np.float32).reshape(ny, nx)
        v_lam[i] = r["lambda_eff_nm"]
        v_f0[i] = r["f0_band"]
        v_tg[i] = r["tg"]
        v_taur[i] = r["tau_r_eff"]
    for v, units, long_name in [
        (v_lt, "W m-2 sr-1 um-1", "TOA radiance"),
        (v_lr, "W m-2 sr-1 um-1", "RSR-integrated Rayleigh radiance (Lr)"),
        (v_lrc, "W m-2 sr-1 um-1", "Rayleigh-corrected radiance"),
        (v_rho, "1", "Rayleigh-corrected TOA reflectance (not water-leaving Rrs)"),
        (v_lam, "nm", "RSR-weighted effective wavelength"),
        (v_f0, "W m-2 um-1", "band-averaged solar irradiance (Thuillier 2003)"),
        (v_tg, "1", "band ozone transmittance"),
        (v_taur, "1", "band effective Rayleigh optical depth"),
    ]:
        v.units = units
        v.long_name = long_name

    ds.sensor = sensors.resolve_sensor(sensor)
    ds.sensor_name = sensors.SENSOR_SPECS[sensors.resolve_sensor(sensor)]["name"]
    ds.correction_mode = mode
    ds.solar_zenith_deg = float(theta_s)
    ds.view_zenith_deg = float(theta_v)
    ds.relative_azimuth_deg = float(phi)
    ds.pressure_hpa = float(pressure_hpa)
    ds.ozone_du = float(ozone_du_value)
    ds.lut_method = "SPECTRAL_SENSOR_LUT"
    ds.band_integration = "SRF_INTEGRATED"
    ds.rho_rc_formula = "pi * D2 * Lrc / (f0_band * cos(solar_zenith_deg))"
    ds.rho_rc_D2 = float(d2)
    ds.rho_rc_note = ("Rayleigh- and ozone-corrected TOA reflectance; still contains "
                      "aerosol and surface contributions, not water-leaving Rrs")
    ds.lut_file = os.path.basename(lut.path)
    ds.lut_sha256 = lut.attrs.get("sha256", "")
    ds.lut_conventions = lut.attrs.get("conventions", "")
    ds.f0_source = "Thuillier et al. (2003), bundled data/solar/Thuillier2003.txt"
    ds.rsr_source = "Acolite RSR database (official NASA/ESA response functions)"
    ds.tau_rayleigh_formula = "Bodhaine et al. (1999) * P/1013.25"
    ds.ozone_source = "Bogumil/Serdyuchenko cross-section + monthly climatology"
    ds.created_utc = _dt.datetime.utcnow().strftime("%Y-%m-%dT%H:%M:%SZ")
    if extra_attrs:
        for k, v in extra_attrs.items():
            setattr(ds, k, v)
    ds.close()
    return out_path


if __name__ == "__main__":
    # smoke test with synthetic radiance
    corr = MultiSensorRayleighCorrector()
    for sensor in ["L5_MSS", "TM", "OLI_L8", "MSI_S2A"]:
        bands = sensors.SENSOR_SPECS[sensor]["bands"][:3]
        dn = {b: np.full((4, 5), 1000.0) for b in bands}
        meta = {"RADIANCE_MULT_BAND_1": 0.01, "RADIANCE_ADD_BAND_1": 0.0,
                "RADIANCE_MULT_BAND_2": 0.01, "RADIANCE_ADD_BAND_2": 0.0,
                "RADIANCE_MULT_BAND_3": 0.01, "RADIANCE_ADD_BAND_3": 0.0,
                "RADIANCE_MULT_BAND_4": 0.01, "RADIANCE_ADD_BAND_4": 0.0,
                "RADIANCE_MULT_BAND_5": 0.01, "RADIANCE_ADD_BAND_5": 0.0,
                "RADIANCE_MULT_BAND_7": 0.01, "RADIANCE_ADD_BAND_7": 0.0}
        res = corr.correct_scene(sensor, dn, 30.0, 10.0, 90.0, meta=meta)
        print(sensor, {b: round(r["Lr"], 5) for b, r in res.items()})
