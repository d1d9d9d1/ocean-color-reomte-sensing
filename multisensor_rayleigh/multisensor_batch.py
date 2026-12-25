# -*- coding: utf-8 -*-
"""
multisensor_batch.py
--------------------
Folder-based automatic batch processing for the multi-sensor Rayleigh
correction system (mirrors the workflow of the legacy
``landsat_rayleigh_to_nc_batch_gui.py``: choose a root folder -> recursively
discover scenes -> correct every scene -> write NetCDF into an output folder).

Auto-recognised scenes
----------------------
* Landsat 4/5/8/9 with ``*_MTL.txt``: sensor detected from
  ``SPACECRAFT_ID`` / ``SENSOR_ID`` -> OLI_L8, OLI_L9, TM, L1_MSS..L5_MSS.
* Sentinel-2 L1C SAFE folders containing ``MTD_MSIL1C.xml``: metadata
  (quantification, offset, sun/view geometry, month) parsed from XML;
  band JP2/GeoTIFF files discovered per resolution folder (R10m/R20m/R60m)
  and each resolution group is written to its own NetCDF file.

Output: ``<out_dir>/<scene_id>[_Rxxm]_Lrc.nc`` and ``error_log.txt``.
"""
from __future__ import annotations

import gc
import os
import re
import traceback
import xml.etree.ElementTree as ET
from datetime import datetime
from pathlib import Path

import numpy as np

import sensors
import spectral_lut
from multisensor_lrc import (
    MultiSensorRayleighCorrector,
    calibrate_to_radiance,
    parse_mtl,
    read_raster,
    scene_geometry,
    write_netcdf,
)

DEFAULT_OUT_NAME = "Output_NC_MultiSensor"


# ---------------------------------------------------------------------------
# Folder dialog
# ---------------------------------------------------------------------------
def choose_root_folder(title="请选择包含遥感影像场景的根目录"):
    """Open a system folder-selection dialog; return path or None."""
    try:
        import tkinter as tk
        from tkinter import filedialog
    except Exception as exc:  # pragma: no cover
        raise RuntimeError(
            "当前 Python 环境无法导入 tkinter，请在命令行直接传入根目录参数。"
        ) from exc
    root = tk.Tk()
    root.withdraw()
    try:
        root.attributes("-topmost", True)
    except Exception:
        pass
    folder = filedialog.askdirectory(title=title, mustexist=True)
    root.destroy()
    return folder or None


# ---------------------------------------------------------------------------
# Metadata helpers
# ---------------------------------------------------------------------------
def _mtl_candidates(folder: Path):
    std, fb = [], []
    for e in folder.iterdir():
        if not e.is_file():
            continue
        n = e.name.upper()
        if n.endswith("_MTL.TXT"):
            std.append(e)
        elif "MTL" in n and n.endswith(".TXT"):
            fb.append(e)
    return sorted(std or fb, key=lambda p: p.name.lower())


def detect_landsat_sensor(meta):
    space = str(meta.get("SPACECRAFT_ID", "")).upper()
    sid = str(meta.get("SENSOR_ID", "")).upper()
    m = re.search(r"LANDSAT[_ ]?(\d)", space)
    num = int(m.group(1)) if m else None
    if num == 9:
        return "OLI_L9"
    if num == 8:
        return "OLI_L8"
    if "TM" in sid:
        return "TM"
    if "MSS" in sid:
        if num in (1, 2, 3, 4, 5):
            return f"L{num}_MSS"
        return "L5_MSS"
    if "OLI" in sid:
        return "OLI_L8"
    return None


def _local(tag):
    return tag.split("}")[-1]


def _find_tl_xml(safe_dir):
    """Locate the GRANULE/*/MTD_TL.xml tile metadata inside a SAFE folder."""
    try:
        hits = sorted((Path(safe_dir) / "GRANULE").glob("*/MTD_TL.xml"))
        return hits[0] if hits else None
    except Exception:
        return None


def _parse_tl_angles(tl_path, meta):
    """Read Mean_Sun_Angle / Mean_Viewing_Incidence_Angle from MTD_TL.xml."""
    try:
        tree = ET.parse(tl_path)
    except Exception:
        return
    root = tree.getroot()
    view_zen, view_az = [], []

    def _fl(txt):
        try:
            return float(str(txt).strip())
        except Exception:
            return None

    for el in root.iter():
        name = _local(el.tag)
        if name == "Mean_Sun_Angle":
            for ch in el:
                cn = _local(ch.tag)
                if cn == "ZENITH_ANGLE":
                    v = _fl(ch.text)
                    if v is not None:
                        meta["SUN_ZENITH"] = v
                elif cn == "AZIMUTH_ANGLE":
                    v = _fl(ch.text)
                    if v is not None:
                        meta["SUN_AZIMUTH"] = v
        elif name == "Mean_Viewing_Incidence_Angle":
            for ch in el:
                cn = _local(ch.tag)
                if cn == "ZENITH_ANGLE":
                    v = _fl(ch.text)
                    if v is not None:
                        view_zen.append(v)
                elif cn == "AZIMUTH_ANGLE":
                    v = _fl(ch.text)
                    if v is not None:
                        view_az.append(v)
    if view_zen:
        meta["VIEW_ZENITH"] = float(np.mean(view_zen))
    if view_az:
        meta["VIEW_AZIMUTH"] = float(np.mean(view_az))


def parse_s2_metadata(xml_path):
    """Parse a Sentinel-2 MTD_MSIL1C.xml into the meta dict used by the engine."""
    meta = {"D2": 1.0}
    try:
        tree = ET.parse(xml_path)
    except Exception:
        return meta
    root = tree.getroot()

    def _float(txt, default=None):
        try:
            return float(str(txt).strip())
        except Exception:
            return default

    view_zen, view_az = [], []
    for el in root.iter():
        name = _local(el.tag)
        txt = (el.text or "").strip()
        # container elements must be handled before the empty-text skip
        if name == "Mean_Sun_Angle":
            for ch in el:
                cn = _local(ch.tag)
                if cn == "ZENITH_ANGLE":
                    meta["SUN_ZENITH"] = _float(ch.text, 30.0)
                elif cn == "AZIMUTH_ANGLE":
                    meta["SUN_AZIMUTH"] = _float(ch.text, 0.0)
            continue
        if name == "Mean_Viewing_Incidence_Angle":
            for ch in el:
                cn = _local(ch.tag)
                if cn == "ZENITH_ANGLE":
                    v = _float(ch.text)
                    if v is not None:
                        view_zen.append(v)
                elif cn == "AZIMUTH_ANGLE":
                    v = _float(ch.text)
                    if v is not None:
                        view_az.append(v)
            continue
        if name == "Reflectance_Conversion":
            for ch in el:
                if _local(ch.tag) == "U":
                    u = _float(ch.text)
                    if u and u > 0:
                        # U = 1/d^2 (inverse squared Sun-Earth distance)
                        meta["D2"] = 1.0 / u
            continue
        if not txt:
            continue
        if name == "QUANTIFICATION_VALUE":
            v = _float(txt)
            if v:
                meta["QUANTIFICATION_VALUE"] = v
        elif name == "QUANTIFICATION_VALUE_OFFSET":
            v = _float(txt)
            if v is not None:
                meta["QUANTIFICATION_VALUE_OFFSET"] = v
        elif name == "RADIO_ADD_OFFSET":
            v = _float(txt)
            if v is not None and "QUANTIFICATION_VALUE_OFFSET" not in meta:
                meta["QUANTIFICATION_VALUE_OFFSET"] = -v
        elif name == "PRODUCT_START_TIME":
            meta["PRODUCT_START_TIME"] = txt
            try:
                meta["MONTH"] = int(txt[5:7])
            except Exception:
                pass
        elif name in ("PRODUCT_ID", "PRODUCT_URI"):
            pid = txt[:-5] if txt.upper().endswith(".SAFE") else txt
            if name == "PRODUCT_ID" or "PRODUCT_ID" not in meta:
                meta["PRODUCT_ID"] = pid
        elif name == "SPACECRAFT_NAME":
            meta["SPACECRAFT_NAME"] = txt
    if view_zen:
        meta["VIEW_ZENITH"] = float(np.mean(view_zen))
    if view_az:
        meta["VIEW_AZIMUTH"] = float(np.mean(view_az))
    # Older products (e.g. baseline N0209) carry sun/view angles only in
    # GRANULE/*/MTD_TL.xml, not in MTD_MSIL1C.xml -> fall back to tile metadata.
    if "SUN_ZENITH" not in meta or "VIEW_ZENITH" not in meta:
        tl = _find_tl_xml(Path(xml_path).parent)
        if tl is not None:
            _parse_tl_angles(tl, meta)
    # sensor from product id / spacecraft name
    pid = str(meta.get("PRODUCT_ID", "")).upper()
    sc = str(meta.get("SPACECRAFT_NAME", "")).upper()
    if "_S2C_" in pid or "SENTINEL-2C" in sc or "SENTINEL-2 C" in sc:
        meta["_sensor_hint"] = "MSI_S2C"
    elif "_S2B_" in pid or "SENTINEL-2B" in sc:
        meta["_sensor_hint"] = "MSI_S2B"
    else:
        meta["_sensor_hint"] = "MSI_S2A"
    return meta


def _safe_name(text):
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", str(text)).strip("_") or "scene"


# ---------------------------------------------------------------------------
# Band discovery
# ---------------------------------------------------------------------------
def _find_landsat_bands(scene_dir: Path, meta, mtl_path, sensor_key):
    spec = sensors.SENSOR_SPECS[sensor_key]
    mtl_stem = Path(mtl_path).stem
    prefix = mtl_stem[:-4].lower() if mtl_stem.upper().endswith("_MTL") else None
    files = {}
    for band in spec["bands"]:
        bnum = band.replace("B", "")
        declared = meta.get(f"FILE_NAME_BAND_{bnum}")
        if declared and (scene_dir / declared).is_file():
            files[band] = str(scene_dir / declared)
            continue
        rx = re.compile(r"_B%s\.tiff?$" % re.escape(bnum), re.IGNORECASE)
        matches = sorted((p for p in scene_dir.iterdir() if p.is_file() and rx.search(p.name)),
                         key=lambda p: p.name.lower())
        if prefix and matches:
            pm = [p for p in matches if p.name.lower().startswith(prefix + "_")]
            if pm:
                matches = pm
        if matches:
            files[band] = str(matches[0])
    return files


_S2_BAND_RE = re.compile(r"_B(\d{2}[A-Z]?)\.(jp2|tif|tiff)$", re.IGNORECASE)

# Native Sentinel-2 L1C spatial resolution per band.  Used when a SAFE's
# IMG_DATA folder is flat (no R10m/R20m/R60m sub-folders), which is common
# for products downloaded/repackaged from some mirrors.
_MSI_BAND_RES = {
    "B1": "R60m", "B9": "R60m", "B10": "R60m",
    "B2": "R10m", "B3": "R10m", "B4": "R10m", "B8": "R10m",
    "B5": "R20m", "B6": "R20m", "B7": "R20m", "B8A": "R20m",
    "B11": "R20m", "B12": "R20m",
}
_RES_ORDER = {"R60m": 0, "R20m": 1, "R10m": 2}


def _s2_band_name(tag):
    t = tag.upper()
    if t.endswith("A"):
        return "B%dA" % int(t[:-1])
    return "B%d" % int(t)


def _raster_shape(path):
    """Return (width, height) of a raster without reading pixel data."""
    try:
        import rasterio
        with rasterio.open(path) as src:
            return int(src.width), int(src.height)
    except Exception:
        return None


def _find_msi_groups(scene_dir: Path, sensor_key, bands_filter=None):
    """Return list of (group_label, {band: path}) for a Sentinel-2 scene.

    Bands are grouped by resolution so every job has a single raster grid:
      * if the scene uses standard R10m/R20m/R60m sub-folders, group by folder;
      * if IMG_DATA is flat (all bands in one folder), group by the band's
        native resolution (B2/B3/B4/B8 -> R10m, B5/B6/B7/B8A/B11/B12 -> R20m,
        B1/B9/B10 -> R60m), with an extra split on actual raster shape as a
        safety net.
    """
    spec = sensors.SENSOR_SPECS[sensor_key]
    allowed = set(spec["bands"])
    if bands_filter:
        allowed &= set(bands_filter)
    groups = {}
    for p in scene_dir.rglob("*"):
        if not p.is_file():
            continue
        # ignore quality/mask layers (QI_DATA/MSK_*.jp2) which reuse band names
        if any(part.upper() == "QI_DATA" for part in p.parts):
            continue
        if p.name.upper().startswith("MSK_"):
            continue
        m = _S2_BAND_RE.search(p.name)
        if not m:
            continue
        band = _s2_band_name(m.group(1))
        if band not in allowed:
            continue
        groups.setdefault(str(p.parent), {}).setdefault(band, str(p))

    out = []
    for parent, bfiles in sorted(groups.items()):
        pname = Path(parent).name
        if re.match(r"^R\d+m$", pname, re.IGNORECASE):
            out.append((pname, bfiles))
            continue
        # flat / non-standard folder: split by native band resolution
        res_groups = {}
        for band, path in bfiles.items():
            lab = _MSI_BAND_RES.get(band, "")
            res_groups.setdefault(lab, {})[band] = path
        for lab, sub in sorted(res_groups.items()):
            shape_groups = {}
            for band, path in sub.items():
                shape_groups.setdefault(_raster_shape(path), {})[band] = path
            if len(shape_groups) <= 1:
                out.append((lab, sub))
            else:
                # unexpected mixed grid inside one resolution group: keep
                # each grid separate so band arrays can never be mixed
                for shp, sub2 in sorted(shape_groups.items(),
                                        key=lambda kv: (kv[0] is None, kv[0] or (0, 0))):
                    suffix = f"{shp[0]}x{shp[1]}" if shp else "unk"
                    out.append((f"{lab}_{suffix}" if lab else f"grid_{suffix}", sub2))
    out.sort(key=lambda item: (_RES_ORDER.get(item[0].split("_")[0], 9), item[0]))
    return out


# ---------------------------------------------------------------------------
# Scene discovery
# ---------------------------------------------------------------------------
def discover_jobs(root_dir, output_dir, sensor_filter=None, bands_filter=None):
    """Recursively discover processable scenes under root_dir.

    Returns a list of job dicts with keys:
      sensor, scene_id, scene_dir, meta_path, meta, band_files, out_name, label
    """
    root = Path(root_dir).resolve()
    out = Path(output_dir).resolve()
    jobs = []
    seen = set()

    for current, dirs, files in os.walk(str(root)):
        cur = Path(current).resolve()
        # prune output directory
        dirs[:] = [d for d in dirs if (cur / d).resolve() != out
                   and out not in (cur / d).resolve().parents]

        # ---- Landsat (MTL) ----
        try:
            mtls = _mtl_candidates(cur)
        except Exception:
            mtls = []
        for mtl in mtls:
            key = str(mtl.resolve()).lower()
            if key in seen:
                continue
            try:
                meta = parse_mtl(str(mtl))
                sensor_key = detect_landsat_sensor(meta)
                if not sensor_key:
                    continue
                if sensor_filter and sensor_key != sensor_filter:
                    continue
                bfiles = _find_landsat_bands(cur, meta, str(mtl), sensor_key)
                if bands_filter:
                    bfiles = {b: p for b, p in bfiles.items() if b in bands_filter}
                need = [b for b in sensors.SENSOR_SPECS[sensor_key]["bands"]
                        if not bands_filter or b in bands_filter]
                missing = [b for b in need if b not in bfiles]
                if missing:
                    continue
                scene_id = meta.get("LANDSAT_PRODUCT_ID")
                if not scene_id:
                    stem = mtl.stem
                    scene_id = stem[:-4] if stem.upper().endswith("_MTL") else cur.name
                scene_id = _safe_name(scene_id)
                jobs.append({
                    "sensor": sensor_key, "scene_id": scene_id, "label": "",
                    "scene_dir": str(cur), "meta_path": str(mtl), "meta": meta,
                    "band_files": bfiles, "out_name": f"{scene_id}_Lrc.nc",
                })
                seen.add(key)
            except Exception:
                continue

        # ---- Sentinel-2 (MTD_MSIL1C.xml) ----
        s2xmls = [f for f in files if f.lower().startswith("mtd_msil1c")
                  and f.lower().endswith(".xml")]
        if s2xmls:
            xml_path = cur / sorted(s2xmls)[0]
            key = str(xml_path.resolve()).lower()
            if key not in seen:
                try:
                    meta = parse_s2_metadata(str(xml_path))
                    sensor_key = meta.get("_sensor_hint", "MSI_S2A")
                    if sensor_filter and sensor_key != sensor_filter:
                        pass
                    else:
                        groups = _find_msi_groups(cur, sensor_key, bands_filter)
                        base_id = meta.get("PRODUCT_ID") or cur.name
                        if base_id.upper().endswith(".SAFE"):
                            base_id = base_id[:-5]
                        base_id = _safe_name(base_id)
                        for label, bfiles in groups:
                            if not bfiles:
                                continue
                            suffix = f"_{label}" if label else ""
                            jobs.append({
                                "sensor": sensor_key, "scene_id": base_id,
                                "label": label, "scene_dir": str(cur),
                                "meta_path": str(xml_path), "meta": meta,
                                "band_files": bfiles,
                                "out_name": f"{base_id}{suffix}_Lrc.nc",
                            })
                        seen.add(key)
                except Exception:
                    pass

    jobs.sort(key=lambda j: (j["sensor"], j["scene_id"], j["label"]))
    return jobs


# ---------------------------------------------------------------------------
# Batch processor
# ---------------------------------------------------------------------------
class MultiSensorBatchProcessor:
    """Recursively correct all discoverable scenes under root_dir."""

    def __init__(self, root_dir, out_dir=None, sensor=None, pressure_hpa=None,
                 ozone_du_value=None, month=None, mode="remove", bands=None,
                 overwrite=False, lut=None, log_fn=print):
        self.root_dir = Path(root_dir).resolve()
        self.out_dir = Path(out_dir).resolve() if out_dir else \
            (self.root_dir / DEFAULT_OUT_NAME)
        self.sensor = sensors.resolve_sensor(sensor) if sensor else None
        self.pressure_hpa = pressure_hpa
        self.ozone_du_value = ozone_du_value
        self.month = month
        self.mode = mode
        self.bands = [b.strip() for b in bands.split(",")] if isinstance(bands, str) and bands else bands
        self.overwrite = bool(overwrite)
        self.lut = lut or spectral_lut.SpectralRayleighLUT()
        self.corr = MultiSensorRayleighCorrector(self.lut)
        self.log_fn = log_fn
        self.error_log = self.out_dir / "error_log.txt"

    def log(self, msg, level="INFO"):
        self.log_fn(f"[{level}] {msg}")

    def run(self):
        self.out_dir.mkdir(parents=True, exist_ok=True)
        jobs = discover_jobs(self.root_dir, self.out_dir, self.sensor, self.bands)
        if not jobs:
            self.log(f"在目录 {self.root_dir} 下未发现可处理的 MSS/TM/OLI/MSI 场景。", "WARN")
            return {"total": 0, "success": 0, "skipped": 0, "failed": 0, "jobs": []}
        self.log(f"共发现 {len(jobs)} 个待处理任务，输出目录：{self.out_dir}")
        success = skipped = failed = 0
        errors = []
        records = []
        for idx, job in enumerate(jobs, 1):
            out_path = self.out_dir / job["out_name"]
            tag = f"[{idx}/{len(jobs)}] {job['sensor']} {job['scene_id']} {job['label']}".strip()
            if out_path.exists() and not self.overwrite:
                self.log(f"{tag} -> 结果已存在，跳过：{out_path.name}", "WARN")
                skipped += 1
                records.append({"job": job, "status": "skipped", "out": str(out_path)})
                continue
            try:
                self.log(f"{tag} 正在处理...")
                info = self._process_job(job, out_path)
                self.log(f"{tag} 完成：{out_path}  ({info})")
                success += 1
                records.append({"job": job, "status": "success", "out": str(out_path), "info": info})
            except Exception as exc:
                failed += 1
                detail = (f"{tag}\nmeta: {job['meta_path']}\n"
                          f"异常类型：{type(exc).__name__}\n错误信息：{exc}\n堆栈：\n{traceback.format_exc()}\n")
                errors.append(detail)
                self.log(f"{tag} 失败：{type(exc).__name__}: {exc}", "ERROR")
                records.append({"job": job, "status": "failed", "out": str(out_path), "error": str(exc)})
            finally:
                gc.collect()
        if errors:
            with open(self.error_log, "a", encoding="utf-8") as fh:
                fh.write("\n" + "=" * 78 + "\n")
                fh.write("批处理时间：%s\n" % datetime.now().isoformat())
                fh.writelines(errors)
            self.log(f"详细错误日志：{self.error_log}", "WARN")
        self.log(f"批处理结束：总数 {len(jobs)} | 成功 {success} | 跳过 {skipped} | 失败 {failed}")
        self.log(f"NetCDF 输出目录：{self.out_dir}")
        return {"total": len(jobs), "success": success, "skipped": skipped,
                "failed": failed, "jobs": records}

    def _process_job(self, job, out_path):
        meta = job["meta"]
        pressure = self.pressure_hpa if self.pressure_hpa is not None else \
            float(meta.get("PRESSURE_HPA", 1013.25))
        if self.ozone_du_value is not None:
            ozone_du = float(self.ozone_du_value)
        elif self.month is not None:
            ozone_du = float(spectral_lut.ozone_du(self.month))
        else:
            ozone_du = float(spectral_lut.ozone_du(int(meta.get("MONTH", 6))))
        ts, tv, phi = scene_geometry(meta)

        band_arrays = {}
        for b, p in job["band_files"].items():
            arr, prof = read_raster(p)
            nod = prof.get("nodata")
            if nod is not None:
                arr = np.where(arr == nod, np.nan, arr)
            band_arrays[b] = arr

        # safety net: all bands in one job must share one raster grid
        shapes = {b: a.shape for b, a in band_arrays.items()}
        if len(set(shapes.values())) > 1:
            detail = ", ".join(f"{b}={s}" for b, s in shapes.items())
            raise ValueError(
                f"Multi-resolution bands mixed in one job: {detail}. "
                f"Each resolution group must be a separate job."
            )

        # correct band-by-band so the raw DN arrays can be released early
        results = {}
        is_rad = bool(meta.get("_is_radiance", False))
        for b in list(band_arrays.keys()):
            arr = band_arrays.pop(b)
            if is_rad:
                Lt = np.asarray(arr, dtype=np.float64)
            else:
                Lt = calibrate_to_radiance(arr, job["sensor"], b, meta)
            results[b] = self.corr.correct_band(
                Lt, job["sensor"], b, ts, tv, phi,
                pressure, ozone_du, self.mode,
            )
            del arr, Lt
        del band_arrays
        write_netcdf(str(out_path), results, job["sensor"], ts, tv, phi,
                     pressure, ozone_du, self.mode, meta=meta, lut=self.lut)
        bands_str = ",".join(results.keys())
        del results
        return (f"bands={bands_str} ts={ts:.2f} tv={tv:.2f} phi={phi:.2f} "
                f"P={pressure:.1f} O3={ozone_du:.1f} mode={self.mode}")
