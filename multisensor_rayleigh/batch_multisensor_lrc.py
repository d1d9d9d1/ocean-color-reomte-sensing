# -*- coding: utf-8 -*-
"""
batch_multisensor_lrc.py
------------------------
Folder-select auto batch driver (same usage pattern as the legacy
``landsat_rayleigh_to_nc_batch_gui.py``).

Usage
-----
# No argument: pops up a folder-selection dialog, then processes every scene
python batch_multisensor_lrc.py

# Or pass the root folder directly
python batch_multisensor_lrc.py D:/data/landsat_and_s2

Optional:
  --out-dir DIR        output folder (default: <root>/Output_NC_MultiSensor)
  --sensor NAME        restrict to one sensor (OLI_L8/OLI_L9/TM/L5_MSS/MSI_S2A/...)
  --pressure HPA       surface pressure (default: meta PRESSURE_HPA or 1013.25)
  --ozone-du DU        ozone column in DU (default: monthly climatology)
  --month M            month for ozone climatology (1-12)
  --mode MODE          remove | attenuate | none   (default: remove)
  --bands B2,B3,B4,B8  subset of bands
  --overwrite          recompute even if output NetCDF already exists
"""
from __future__ import annotations

import argparse
import os
import sys

from multisensor_batch import MultiSensorBatchProcessor, choose_root_folder


def main(argv=None):
    ap = argparse.ArgumentParser(description="Folder-based multi-sensor Rayleigh batch correction")
    ap.add_argument("root_dir", nargs="?", default=None,
                    help="root folder containing Landsat / Sentinel-2 scenes (omit to choose via dialog)")
    ap.add_argument("--out-dir", default=None)
    ap.add_argument("--sensor", default=None)
    ap.add_argument("--pressure", type=float, default=None)
    ap.add_argument("--ozone-du", type=float, default=None)
    ap.add_argument("--month", type=int, default=None)
    ap.add_argument("--mode", default="remove", choices=["remove", "attenuate", "none"])
    ap.add_argument("--bands", default=None)
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args(argv)

    root_dir = args.root_dir
    if not root_dir:
        root_dir = choose_root_folder()
        if not root_dir:
            print("用户取消目录选择，程序退出。")
            return 0
    if not os.path.isdir(root_dir):
        print(f"目录不存在：{root_dir}", file=sys.stderr)
        return 2

    print("=" * 72)
    print("多传感器瑞利散射校正 + NetCDF 自动批处理 (MSS / TM / OLI / MSI)")
    print("=" * 72)
    print("数据根目录：", root_dir)

    processor = MultiSensorBatchProcessor(
        root_dir=root_dir,
        out_dir=args.out_dir,
        sensor=args.sensor,
        pressure_hpa=args.pressure,
        ozone_du_value=args.ozone_du,
        month=args.month,
        mode=args.mode,
        bands=args.bands,
        overwrite=args.overwrite,
        log_fn=lambda msg: print(msg, flush=True),
    )
    processor.run()
    return 0


if __name__ == "__main__":
    sys.exit(main())
