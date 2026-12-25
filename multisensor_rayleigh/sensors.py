# -*- coding: utf-8 -*-
"""
sensors.py
----------
Sensor spectral response function (RSR) database and solar irradiance (F0)
handling for the multi-sensor Rayleigh correction system.

Data sources (all bundled under data/, copied unmodified from the public
Acolite RSR repository which redistributes official NASA/ESA/USGS response
functions):
  * Landsat 1-5 MSS  : data/rsr/L1_MSS.txt ... L5_MSS.txt  (NASA/USGS)
  * Landsat 4-5 TM   : data/rsr/L5_TM.txt                  (NASA/USGS)
  * Landsat 8/9 OLI  : data/rsr/L8_OLI.txt, L9_OLI.txt     (NASA/USGS)
  * Sentinel-2 A/B/C : data/rsr/S2A_MSI.txt, S2B_MSI.txt, S2C_MSI_V4.txt (ESA)
  * Solar irradiance : data/solar/Thuillier2003.txt        (Thuillier et al. 2003)

HY-1 CZI support is intentionally NOT included: as instructed, CZI RSR /
F0 / product calibration data were judged incomplete and uncertain, so the
system prioritises complete support for MSS / TM / OLI / MSI.
"""
from __future__ import annotations

import os
import re
import numpy as np

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
RSR_DIR = os.path.join(BASE_DIR, "data", "rsr")
SOLAR_FILE = os.path.join(BASE_DIR, "data", "solar", "Thuillier2003.txt")

# ---------------------------------------------------------------------------
# Sensor definitions
# ---------------------------------------------------------------------------
SENSOR_SPECS = {
    "L1_MSS": {"name": "Landsat 1 MSS", "rsr": "L1_MSS.txt", "bands": ["B4", "B5", "B6", "B7"]},
    "L2_MSS": {"name": "Landsat 2 MSS", "rsr": "L2_MSS.txt", "bands": ["B4", "B5", "B6", "B7"]},
    "L3_MSS": {"name": "Landsat 3 MSS", "rsr": "L3_MSS.txt", "bands": ["B4", "B5", "B6", "B7"]},
    "L4_MSS": {"name": "Landsat 4 MSS", "rsr": "L4_MSS.txt", "bands": ["B1", "B2", "B3", "B4"]},
    "L5_MSS": {"name": "Landsat 5 MSS", "rsr": "L5_MSS.txt", "bands": ["B1", "B2", "B3", "B4"]},
    "TM": {"name": "Landsat 4/5 TM", "rsr": "L5_TM.txt", "bands": ["B1", "B2", "B3", "B4", "B5", "B7"]},
    "OLI_L8": {"name": "Landsat 8 OLI", "rsr": "L8_OLI.txt",
               "bands": ["B1", "B2", "B3", "B4", "B5", "B6", "B7"]},
    "OLI_L9": {"name": "Landsat 9 OLI", "rsr": "L9_OLI.txt",
               "bands": ["B1", "B2", "B3", "B4", "B5", "B6", "B7"]},
    "MSI_S2A": {"name": "Sentinel-2A MSI", "rsr": "S2A_MSI.txt",
                "bands": ["B1", "B2", "B3", "B4", "B5", "B6", "B7", "B8", "B8A", "B9", "B11", "B12"]},
    "MSI_S2B": {"name": "Sentinel-2B MSI", "rsr": "S2B_MSI.txt",
                "bands": ["B1", "B2", "B3", "B4", "B5", "B6", "B7", "B8", "B8A", "B9", "B11", "B12"]},
    "MSI_S2C": {"name": "Sentinel-2C MSI", "rsr": "S2C_MSI_V4.txt",
                "bands": ["B1", "B2", "B3", "B4", "B5", "B6", "B7", "B8", "B8A", "B9", "B11", "B12"]},
}

# convenience aliases
SENSOR_ALIASES = {
    "MSS": "L5_MSS", "LANDSAT_MSS": "L5_MSS", "LANDSAT_TM": "TM", "TM45": "TM",
    "OLI": "OLI_L8", "LANDSAT_OLI": "OLI_L8", "S2A": "MSI_S2A", "S2B": "MSI_S2B",
    "S2C": "MSI_S2C", "MSI": "MSI_S2A", "SENTINEL2": "MSI_S2A",
}


def resolve_sensor(sensor: str) -> str:
    """Normalise a sensor name/alias to a key of SENSOR_SPECS."""
    if sensor in SENSOR_SPECS:
        return sensor
    key = sensor.strip().upper().replace("-", "_").replace(" ", "_")
    if key in SENSOR_ALIASES:
        return SENSOR_ALIASES[key]
    if key in SENSOR_SPECS:
        return key
    raise KeyError(f"Unknown sensor '{sensor}'. Available: {sorted(SENSOR_SPECS)}")


# ---------------------------------------------------------------------------
# RSR parsing
# ---------------------------------------------------------------------------
_BAND_RE = re.compile(r"band\s+(\d+[a-z]?)", re.IGNORECASE)


def parse_rsr_file(path: str):
    """Parse an Acolite-style RSR text file into {band_key: (wl_nm, rsr)}.

    The parser handles comment prefixes '#', ';;', ';', blank lines and
    'Band N' / 'BAND N' / 'Band 8A' headers.  Wavelengths in micrometres
    (max wavelength < 10) are converted to nanometres.
    """
    bands = {}
    current = None
    rows = []
    with open(path, "r", encoding="utf-8", errors="ignore") as fh:
        for line in fh:
            s = line.strip()
            if not s:
                continue
            # strip comment markers but inspect for band header
            body = s.lstrip("#;").strip()
            if not body:
                continue
            m = _BAND_RE.search(body)
            if m and (body.lower().startswith("band") or "band" in body.lower()) and not re.match(r"^[\d\.]", body):
                # band header line: flush previous
                if current is not None and rows:
                    bands[current] = np.array(rows, dtype=np.float64)
                current = "B" + m.group(1).upper()
                rows = []
                continue
            if body.startswith("#") or body.startswith(";"):
                continue
            parts = body.split()
            if len(parts) < 2:
                continue
            try:
                wl = float(parts[0])
                val = float(parts[1])
            except ValueError:
                continue
            if current is None:
                continue
            rows.append((wl, val))
    if current is not None and rows:
        bands[current] = np.array(rows, dtype=np.float64)
    if not bands:
        raise ValueError(f"No RSR bands parsed from {path}")
    # normalise wavelength units
    out = {}
    for k, arr in bands.items():
        wl = arr[:, 0].astype(np.float64)
        rsr = arr[:, 1].astype(np.float64)
        if np.nanmax(wl) < 10.0:
            wl = wl * 1000.0
        # sort & unique
        order = np.argsort(wl)
        wl, rsr = wl[order], rsr[order]
        uw, idx = np.unique(wl, return_index=True)
        out[k] = (uw, rsr[idx])
    return out


_RSR_CACHE = {}


def load_rsr(sensor: str):
    """Return {band: (wl_nm, rsr)} for a sensor (cached)."""
    key = resolve_sensor(sensor)
    if key not in _RSR_CACHE:
        spec = SENSOR_SPECS[key]
        _RSR_CACHE[key] = parse_rsr_file(os.path.join(RSR_DIR, spec["rsr"]))
    return _RSR_CACHE[key]


# ---------------------------------------------------------------------------
# Solar irradiance F0 (Thuillier 2003)
# ---------------------------------------------------------------------------
_F0_CACHE = {}


def load_solar_irradiance():
    """Return (wavelength_nm, F0 [W m-2 um-1]) from Thuillier 2003."""
    if "data" not in _F0_CACHE:
        wl, f0 = [], []
        with open(SOLAR_FILE, "r", encoding="utf-8", errors="ignore") as fh:
            for line in fh:
                s = line.strip()
                if not s or s.startswith("#"):
                    continue
                parts = s.split()
                if len(parts) < 2:
                    continue
                wl.append(float(parts[0]))
                f0.append(float(parts[1]))
        wl = np.asarray(wl)
        f0 = np.asarray(f0)
        # file is in nm; values are in W m-2 um-1 (check: ~1900 at 560 nm)
        _F0_CACHE["data"] = (wl, f0)
    return _F0_CACHE["data"]


def solar_f0(wavelength_nm):
    """Interpolate solar spectral irradiance at given wavelengths (nm)."""
    wl, f0 = load_solar_irradiance()
    wl_t = np.atleast_1d(np.asarray(wavelength_nm, dtype=np.float64))
    out = np.interp(wl_t, wl, f0)
    return out if np.ndim(wavelength_nm) else float(out[0])


# ---------------------------------------------------------------------------
# Band-averaged quantities
# ---------------------------------------------------------------------------
def band_response(sensor: str, band: str, wl_min=350.0, wl_max=2500.0):
    """Return RSR arrays (wl_nm, rsr) restricted to [wl_min, wl_max]."""
    rsr_all = load_rsr(sensor)
    if band not in rsr_all:
        raise KeyError(f"Band {band} not in {sensor}; available {sorted(rsr_all)}")
    wl, rsr = rsr_all[band]
    m = (wl >= wl_min) & (wl <= wl_max)
    return wl[m], rsr[m]


def band_info(sensor: str, band: str, f0_grid=None):
    """Compute band-averaged parameters for a sensor band.

    Returns dict with:
      lambda_eff_nm : RSR-weighted mean wavelength (nm)
      lambda_cen_nm : 50% response centroid wavelength (nm)
      f0_band       : band-averaged solar irradiance (W m-2 um-1)
      wl_nm, rsr    : RSR arrays on the native grid
      f0_lambda     : solar irradiance sampled on the RSR grid
    """
    wl, rsr = band_response(sensor, band)
    if rsr.sum() <= 0:
        raise ValueError(f"Empty RSR for {sensor} {band}")
    w = rsr / np.trapezoid(rsr, wl)
    lam_eff = float(np.trapezoid(wl * w, wl))
    # 50% centroid
    cw = np.cumsum(0.5 * (rsr[1:] + rsr[:-1]) * np.diff(wl))
    cw = np.concatenate([[0.0], cw])
    half = 0.5 * cw[-1]
    lam_cen = float(np.interp(half, cw, wl))
    f0_l = solar_f0(wl)
    f0_band = float(np.trapezoid(f0_l * rsr, wl) / np.trapezoid(rsr, wl))
    return {
        "lambda_eff_nm": lam_eff,
        "lambda_cen_nm": lam_cen,
        "f0_band": f0_band,
        "wl_nm": wl,
        "rsr": rsr,
        "f0_lambda": f0_l,
    }


def sensor_bands_summary(sensor: str):
    """Return list of dicts for all bands of a sensor."""
    key = resolve_sensor(sensor)
    bands = SENSOR_SPECS[key]["bands"]
    out = []
    for b in bands:
        info = band_info(key, b)
        out.append({
            "band": b,
            "lambda_eff_nm": info["lambda_eff_nm"],
            "lambda_cen_nm": info["lambda_cen_nm"],
            "f0_band": info["f0_band"],
            "n_rsr": int(info["wl_nm"].size),
        })
    return out


if __name__ == "__main__":
    for s in ["L5_MSS", "TM", "OLI_L8", "MSI_S2A", "MSI_S2B", "MSI_S2C"]:
        print("==", s, SENSOR_SPECS[s]["name"])
        for row in sensor_bands_summary(s):
            print(f"  {row['band']:>4s}  lam_eff={row['lambda_eff_nm']:7.1f} nm  "
                  f"lam_cen={row['lambda_cen_nm']:7.1f} nm  F0={row['f0_band']:8.2f}  n={row['n_rsr']}")
