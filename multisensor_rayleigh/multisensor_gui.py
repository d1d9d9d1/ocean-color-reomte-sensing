# -*- coding: utf-8 -*-
"""
multisensor_gui.py
------------------
Tkinter GUI for the multi-sensor Rayleigh correction system.

Workflow mirrors the legacy ``landsat_rayleigh_to_nc_batch_gui.py``:
choose a root folder -> the program recursively discovers every Landsat
(MSS/TM/OLI) and Sentinel-2 MSI scene -> corrects them automatically ->
writes NetCDF files into <root>/Output_NC_MultiSensor (or a chosen folder)
and shows progress in the log window.
"""
from __future__ import annotations

import os
import threading
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

import sensors
from multisensor_batch import MultiSensorBatchProcessor, DEFAULT_OUT_NAME


class App(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("多传感器矢量瑞利散射校正 — 文件夹自动批处理 (MSS/TM/OLI/MSI)")
        self.geometry("820x620")
        self._running = False
        self._build()

    # ------------------------------------------------------------------
    def _build(self):
        frm = ttk.Frame(self, padding=10)
        frm.pack(fill="both", expand=True)
        r = 0

        ttk.Label(frm, text="数据根目录").grid(row=r, column=0, sticky="w")
        self.root_dir = tk.StringVar()
        ttk.Entry(frm, textvariable=self.root_dir, width=60).grid(row=r, column=1, sticky="we")
        ttk.Button(frm, text="选择文件夹", command=self._pick_root).grid(row=r, column=2, padx=(6, 0))
        r += 1

        ttk.Label(frm, text="输出目录（可选）").grid(row=r, column=0, sticky="w")
        self.out_dir = tk.StringVar()
        ttk.Entry(frm, textvariable=self.out_dir, width=60).grid(row=r, column=1, sticky="we")
        ttk.Button(frm, text="浏览", command=self._pick_out).grid(row=r, column=2, padx=(6, 0))
        r += 1

        ttk.Label(frm, text="留空则输出到 <根目录>/" + DEFAULT_OUT_NAME).grid(
            row=r, column=1, columnspan=2, sticky="w", pady=(0, 6))
        r += 1

        opts = ttk.LabelFrame(frm, text="批处理参数", padding=8)
        opts.grid(row=r, column=0, columnspan=3, sticky="we", pady=4)
        r += 1

        ttk.Label(opts, text="传感器").grid(row=0, column=0, sticky="w")
        self.sensor = tk.StringVar(value="自动识别")
        ttk.Combobox(opts, textvariable=self.sensor, state="readonly", width=14,
                     values=["自动识别"] + list(sensors.SENSOR_SPECS)).grid(row=0, column=1, sticky="w")
        ttk.Label(opts, text="气压 hPa").grid(row=0, column=2, sticky="w", padx=(10, 0))
        self.pressure = tk.StringVar(value="")
        ttk.Entry(opts, textvariable=self.pressure, width=9).grid(row=0, column=3, sticky="w")
        ttk.Label(opts, text="臭氧 DU").grid(row=0, column=4, sticky="w", padx=(10, 0))
        self.ozone = tk.StringVar(value="")
        ttk.Entry(opts, textvariable=self.ozone, width=8).grid(row=0, column=5, sticky="w")
        ttk.Label(opts, text="月份").grid(row=0, column=6, sticky="w", padx=(10, 0))
        self.month = tk.StringVar(value="")
        ttk.Entry(opts, textvariable=self.month, width=5).grid(row=0, column=7, sticky="w")
        ttk.Label(opts, text="模式").grid(row=1, column=0, sticky="w", pady=(6, 0))
        self.mode = tk.StringVar(value="remove")
        ttk.Combobox(opts, textvariable=self.mode, state="readonly", width=12,
                     values=["remove", "attenuate", "none"]).grid(row=1, column=1, sticky="w", pady=(6, 0))
        ttk.Label(opts, text="波段(可选,如 B2,B3,B4,B8)").grid(row=1, column=2, columnspan=2, sticky="e", pady=(6, 0))
        self.bands = tk.StringVar(value="")
        ttk.Entry(opts, textvariable=self.bands, width=18).grid(row=1, column=4, columnspan=2, sticky="w", pady=(6, 0))
        self.overwrite = tk.BooleanVar(value=False)
        ttk.Checkbutton(opts, text="覆盖已有结果", variable=self.overwrite)\
            .grid(row=1, column=6, columnspan=2, sticky="w", pady=(6, 0))

        btns = ttk.Frame(frm)
        btns.grid(row=r, column=0, columnspan=3, sticky="we", pady=6)
        self.run_btn = ttk.Button(btns, text="开始自动批处理", command=self._run)
        self.run_btn.pack(side="left")
        ttk.Button(btns, text="清空日志", command=lambda: self.log.delete("1.0", "end")).pack(side="left", padx=8)
        r += 1

        self.log = tk.Text(frm, height=18)
        self.log.grid(row=r, column=0, columnspan=3, sticky="nsew")
        frm.rowconfigure(r, weight=1)
        frm.columnconfigure(1, weight=1)

    # ------------------------------------------------------------------
    def _pick_root(self):
        p = filedialog.askdirectory(title="请选择包含 Landsat / Sentinel-2 场景的根目录", mustexist=True)
        if p:
            self.root_dir.set(p)

    def _pick_out(self):
        p = filedialog.askdirectory(title="选择 NetCDF 输出目录")
        if p:
            self.out_dir.set(p)

    def _log(self, msg):
        self.log.insert("end", msg + "\n")
        self.log.see("end")

    def _run(self):
        root = self.root_dir.get().strip()
        if not root or not os.path.isdir(root):
            messagebox.showwarning("提示", "请先选择有效的数据根目录")
            return
        if self._running:
            return
        sensor = None if self.sensor.get() == "自动识别" else self.sensor.get()
        pressure = float(self.pressure.get()) if self.pressure.get().strip() else None
        ozone = float(self.ozone.get()) if self.ozone.get().strip() else None
        month = int(self.month.get()) if self.month.get().strip() else None
        bands = self.bands.get().strip() or None
        out_dir = self.out_dir.get().strip() or None
        self._running = True
        self.run_btn.configure(state="disabled")

        def work():
            try:
                proc = MultiSensorBatchProcessor(
                    root_dir=root, out_dir=out_dir, sensor=sensor,
                    pressure_hpa=pressure, ozone_du_value=ozone, month=month,
                    mode=self.mode.get(), bands=bands,
                    overwrite=self.overwrite.get(),
                    log_fn=lambda m: self.after(0, self._log, m),
                )
                proc.run()
            except Exception as exc:  # noqa
                self.after(0, self._log, f"[ERROR] {type(exc).__name__}: {exc}")
            finally:
                self.after(0, self._finish)

        threading.Thread(target=work, daemon=True).start()

    def _finish(self):
        self._running = False
        self.run_btn.configure(state="normal")


if __name__ == "__main__":
    App().mainloop()
