# -*- coding: utf-8 -*-
"""
run_multisensor_lrc.py
----------------------
Command-line batch driver for the multi-sensor Rayleigh correction system.

Examples
--------
# Landsat 8 OLI (MTL + GeoTIFF bands in the scene folder)
python run_multisensor_lrc.py --sensor OLI_L8 --meta LC08_L1TP_..._MTL.txt \
    --scene-dir . --out out/LC08_Lrc.nc

# Landsat 5 TM / MSS
python run_multisensor_lrc.py --sensor TM --meta LT05_L1TP_..._MTL.txt --scene-dir . --out out/LT05_Lrc.nc

# Sentinel-2 MSI (L1C JP2/GeoTIFF bands + scene metadata JSON)
python run_multisensor_lrc.py --sensor MSI_S2A --meta meta.json --scene-dir . --out out/S2A_Lrc.nc

# Explicit band files
python run_multisensor_lrc.py --sensor MSI_S2A --meta meta.json \
    --band-files B2=path1.tif,B3=path2.tif,B4=path3.tif --out out/S2A_Lrc.nc

# Synthetic self-test (no scene needed)
python run_multisensor_lrc.py --sensor OLI_L8 --synthetic --out out/demo_OLI.nc
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import re
import sys

import numpy as np

import sensors
from multisensor_lrc import (
    MultiSensorRayleighCorrector,
    calibrate_to_radiance,
    parse_mtl,
    read_raster,
    scene_geometry,
    write_netcdf,
)
from spectral_lut import SpectralRayleighLUT, ozone_du


def _discover_bands(sensor_key, scene_dir):
    """Find band raster files in a scene directory."""
    files = {}
    spec = sensors.SENSOR_SPECS[sensor_key]
    for band in spec["bands"]:
        bnum = band.replace("B", "")
        patterns = []
        if sensor_key.startswith("MSI_"):
            bn = band.replace("B", "").upper()
            num = int(bn.rstrip("A"))
            tag = f"{num:02d}" + ("A" if bn.endswith("A") else "")
            patterns += [f"*_B{tag}.jp2", f"*_B{tag}.tif", f"*_B{tag}.TIF",
                         f"*_B{tag}.JP2", f"*B{tag}*.jp2"]
        elif sensor_key in ("OLI_L8", "OLI_L9"):
            patterns += [f"*_B{bnum}.TIF", f"*_B{bnum}.tif", f"*B{bnum}.TIF", f"*B{bnum}.tif"]
        elif sensor_key == "TM":
            patterns += [f"*_B{bnum}.TIF", f"*_B{bnum}.tif", f"*B{bnum}.TIF", f"*B{bnum}.tif"]
        else:  # MSS
            patterns += [f"*_B{bnum}.TIF", f"*_B{bnum}.tif", f"*B{bnum}.TIF", f"*B{bnum}.tif"]
        for pat in patterns:
            hits = sorted(glob.glob(os.path.join(scene_dir, pat)))
            hits = [h for h in hits if "MTL" not in os.path.basename(h).upper()]
            if hits:
                files[band] = hits[0]
                break
    return files


def _load_meta(meta_path):
    if not meta_path:
        return {}
    if meta_path.lower().endswith(".json"):
        with open(meta_path, "r", encoding="utf-8") as fh:
            return json.load(fh)
    return parse_mtl(meta_path)


def _synthetic_scene(nx=64, ny=48, dn=1000.0):
    yy, xx = np.mgrid[0:ny, 0:nx]
    base = dn * (0.6 + 0.4 * np.sin(xx / 12.0) * np.cos(yy / 10.0))
    return base


def main(argv=None):
    ap = argparse.ArgumentParser(description="Multi-sensor Rayleigh correction (batch CLI)")
    ap.add_argument("--sensor", required=True, help="L1_MSS..L5_MSS, TM, OLI_L8, OLI_L9, MSI_S2A/B/C")
    ap.add_argument("--meta", default=None, help="MTL txt or scene metadata json")
    ap.add_argument("--scene-dir", default=".", help="directory containing band rasters")
    ap.add_argument("--band-files", default=None, help="explicit B3=path,B4=path,...")
    ap.add_argument("--bands", default=None, help="comma separated band subset, e.g. B2,B3,B4,B8")
    ap.add_argument("--out", required=True, help="output NetCDF path")
    ap.add_argument("--lut", default=None, help="path to Rayleigh_Spectral.dat")
    ap.add_argument("--pressure", type=float, default=None, help="surface pressure hPa (default 1013.25)")
    ap.add_argument("--ozone-du", type=float, default=None, help="ozone column DU (default monthly climatology)")
    ap.add_argument("--month", type=int, default=None, help="month for ozone climatology")
    ap.add_argument("--mode", default="remove", choices=["remove", "attenuate", "none"])
    ap.add_argument("--theta-s", type=float, default=None)
    ap.add_argument("--theta-v", type=float, default=None)
    ap.add_argument("--phi", type=float, default=None)
    ap.add_argument("--synthetic", action="store_true", help="run on a synthetic DN scene (self-test)")
    args = ap.parse_args(argv)

    key = sensors.resolve_sensor(args.sensor)
    meta = _load_meta(args.meta)
    lut = SpectralRayleighLUT(args.lut) if args.lut else SpectralRayleighLUT()
    corr = MultiSensorRayleighCorrector(lut)

    pressure = args.pressure if args.pressure is not None else float(meta.get("PRESSURE_HPA", 1013.25))
    if args.ozone_du is not None:
        u_oz_du = args.ozone_du
    elif args.month is not None:
        u_oz_du = float(ozone_du(args.month))
    else:
        u_oz_du = float(ozone_du(int(meta.get("MONTH", 6))))

    ts, tv, phi = scene_geometry(meta)
    if args.theta_s is not None:
        ts = args.theta_s
    if args.theta_v is not None:
        tv = args.theta_v
    if args.phi is not None:
        phi = args.phi

    if args.band_files:
        files = {}
        for item in args.band_files.split(","):
            b, p = item.split("=", 1)
            files[b.strip()] = p.strip()
    elif args.synthetic:
        files = {}
        bands = sensors.SENSOR_SPECS[key]["bands"][:4]
        if args.bands:
            bands = [b.strip() for b in args.bands.split(",") if b.strip()]
        base = _synthetic_scene()
        band_arrays = {b: base for b in bands}
        meta.setdefault("QUANTIFICATION_VALUE", 10000.0)
        # Landsat synthetic calibration
        for b in bands:
            bn = b.replace("B", "")
            meta.setdefault(f"RADIANCE_MULT_BAND_{bn}", 0.01)
            meta.setdefault(f"RADIANCE_ADD_BAND_{bn}", 0.0)
    else:
        files = _discover_bands(key, args.scene_dir)
        if args.bands:
            wanted = [b.strip() for b in args.bands.split(",") if b.strip()]
            files = {b: files[b] for b in wanted if b in files}
        if not files:
            print("No band files discovered. Use --band-files or --synthetic.", file=sys.stderr)
            return 2

    if not args.synthetic:
        band_arrays = {}
        mask = None
        for b, p in files.items():
            arr, prof = read_raster(p)
            nod = prof.get("nodata")
            if nod is not None:
                arr = np.where(arr == nod, np.nan, arr)
            if arr.size and np.nanmax(arr) <= 1.0 and not key.startswith("MSI_"):
                # already reflectance? keep as DN path only for integer DN
                pass
            band_arrays[b] = arr
            mask = np.isnan(arr) if mask is None else (mask | np.isnan(arr))
    else:
        mask = None

    results = corr.correct_scene(key, band_arrays, ts, tv, phi,
                                 pressure_hpa=pressure, ozone_du_value=u_oz_du,
                                 mode=args.mode, meta=meta)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    write_netcdf(args.out, results, key, ts, tv, phi, pressure, u_oz_du, args.mode,
                 meta=meta, lut=lut)
    print(f"written: {args.out}")
    print(f"sensor={key} geometry=(ts={ts:.2f}, tv={tv:.2f}, phi={phi:.2f}) "
          f"P={pressure:.1f} hPa O3={u_oz_du:.1f} DU mode={args.mode}")
    for b, r in results.items():
        print(f"  {b:>4s}: lam_eff={r['lambda_eff_nm']:7.1f} nm  Lr={r['Lr']:.5f}  "
              f"tg={r['tg']:.4f}  Lrc_mean={float(np.nanmean(r['Lrc'])):.4f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
