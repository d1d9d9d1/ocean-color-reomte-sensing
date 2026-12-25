# 多传感器矢量瑞利散射校正系统（WANG QINGLIN） 

基于自建矢量辐射传输求解器生成的显式波长维度 Rayleigh LUT，配合真实传感器 RSR 与太阳光谱，
支持 **Landsat 1–5 MSS、Landsat 4/5 TM、Landsat 8/9 OLI、Sentinel-2 A/B/C MSI** 的瑞利散射校正。

## 目录结构

```
multisensor_rayleigh/
├── Rayleigh_Spectral.dat          # LUT（NetCDF4，显式波长维度）
├── Rayleigh_Spectral_info.json    # LUT 元数据/网格
├── vector_rt.py                   # 平面平行矢量 SOS 瑞利 RT 求解器
├── generate_rayleigh_spectral_lut.py  # LUT 生成器
├── spectral_lut.py                # 新 LUT 读取/插值/单色与波段辐亮度/臭氧
├── sensors.py                     # 传感器定义、真实 RSR 解析、Thuillier F0
├── multisensor_lrc.py             # 统一校正引擎、定标、NetCDF 输出
├── run_multisensor_lrc.py         # 批处理 CLI
├── multisensor_gui.py             # Tkinter GUI
├── validate_lut.py                # 验证脚本
├── data/rsr/                      # 真实 RSR（NASA/ESA，经 Acolite 整理）
├── data/solar/Thuillier2003.txt   # 太阳光谱 F0
├── docs/                          # 审计报告、可行性、验证报告
└── out/                           # 生成日志与验证结果
```

## 快速开始

环境：`\anaconda_env\envs\******\python`（含 numpy/scipy/netCDF4/rasterio/pyhdf）。

```bash
cd /multisensor_rayleigh

# 1) 生成/重建光谱 LUT（约数分钟；已随工程提供生成好的 LUT）
python generate_rayleigh_spectral_lut.py

# 2) 验证
python validate_lut.py

# 3) 合成影像自检
python run_multisensor_lrc.py --sensor OLI_L8 --synthetic --out out/demo_OLI.nc

# 4) 真实影像批处理（Landsat 示例）
python run_multisensor_lrc.py --sensor OLI_L8 --meta LC08_..._MTL.txt --scene-dir . \
    --pressure 1013.25 --ozone-du 300 --mode remove --out out/LC08_Lrc.nc

# 5) GUI（文件夹自动批处理）
python multisensor_gui.py

# 6) 文件夹自动批处理（无参数时弹出文件夹选择框）
python batch_multisensor_lrc.py
python batch_multisensor_lrc.py D:/data/scenes --out-dir D:/out --mode remove
```

### 文件夹自动批处理说明

- 与旧 `landsat_rayleigh_to_nc_batch_gui.py` 一致的体验：选根目录 → 递归发现场景 → 自动逐景校正 → 输出 NetCDF 到 `<根目录>/Output_NC_MultiSensor/`（可用 `--out-dir` 修改）。
- 自动识别：
  - Landsat：目录含 `*_MTL.txt`，按 `SPACECRAFT_ID`/`SENSOR_ID` 识别 `OLI_L8/OLI_L9/TM/L1_MSS…L5_MSS`，要求该传感器全部波段齐全；
  - Sentinel-2：目录含 `MTD_MSIL1C.xml`，解析量化值/偏移/太阳与观测几何/月份/日地距离因子，按分辨率分组，每组输出一个 `<PRODUCT_ID>_Rxxm_Lrc.nc`：
    - 标准 SAFE 有 `R10m/R20m/R60m` 子目录时按子目录分组；
    - 部分产品 `IMG_DATA` 为平铺目录（无分辨率子目录）时，按波段原生分辨率自动分组（B2/B3/B4/B8→R10m，B5/B6/B7/B8A/B11/B12→R20m，B1/B9/B10→R60m），并跳过 `QI_DATA/MSK_*` 掩膜文件；
    - 几何角度优先取 `MTD_MSIL1C.xml`；老基线产品（如 N0209）该文件无角度时自动回退读取 `GRANULE/*/MTD_TL.xml` 的 `Mean_Sun_Angle` 与 `Mean_Viewing_Incidence_Angle`；
    - 日地距离平方 `D2` 优先由 `Reflectance_Conversion/U`（U=1/d²）得到，缺失时取 1.0。
- 已存在的 NetCDF 默认跳过（`--overwrite` 强制重算）；失败记录写入输出目录 `error_log.txt`。
- 可选参数：`--sensor`（只处理某传感器）、`--bands B2,B3,B4,B8`、`--pressure`、`--ozone-du`、`--month`、`--mode`。

## Python API 示例

```python
from spectral_lut import SpectralRayleighLUT
from multisensor_lrc import MultiSensorRayleighCorrector

lut = SpectralRayleighLUT("Rayleigh_Spectral.dat")
corr = MultiSensorRayleighCorrector(lut)

# 单波段 RSR 积分 Lr
r = lut.band_radiance("MSI_S2A", "B4", theta_s=30.0, theta_v=8.0, phi_deg=90.0, pressure_hpa=1013.25)
print(r["Lr_I"], r["lambda_eff_nm"], r["f0_band"])

# 整景校正
res = corr.correct_scene("OLI_L8", {"B3": dn_b3, "B4": dn_b4}, 30.0, 0.0, 90.0, meta=mtl)
```

## 物理约定

- 归一化：`coef = I/F0`，`Lr = F0 * coef`；F0 为垂直于太阳光束的太阳辐照度（Thuillier 2003）。
- Stokes：I, Q, U（Q=I_par−I_perp，par 沿 e_θ）；Fourier：I/Q 用 cos 级数，U 用 sin 级数。
- 散射角：`cosΘ = -cosθs cosθv + sinθs sinθv cosφ`（太阳在 φ=0）。
- 气压：`τr(λ,P) = τr(λ,1013.25)·P/1013.25`（Bodhaine 1999）。
- 臭氧：`remove` 模式 `Lrc = Lt/tg − Lr`；`attenuate` 模式 `Lrc = Lt − Lr·tg`；
  `tg = exp(−τoz_band(1/μs+1/μv))`，月气候态见 `spectral_lut.OZONE_DU_MONTH`。
- 输出 NetCDF 变量：`Lt`、`Lr`、`Lrc`（辐亮度，W m-2 sr-1 um-1）；`rho_rc`（瑞利/臭氧校正后的 TOA 反射率，无量纲，`rho_rc = π·D2·Lrc/(F0_band·cosθs)`，`D2` 对 MSI 取自 `Reflectance_Conversion/U`、Landsat 缺省 1.0；它仍含气溶胶与地表贡献，**不是**离水遥感反射率 Rrs）；以及 `lambda_eff_nm`、`f0_band`、`ozone_transmittance`、`tau_r_band`。
- 输出 NetCDF 全局属性标记 `lut_method = SPECTRAL_SENSOR_LUT`、`band_integration = SRF_INTEGRATED`，
  并记录 LUT sha256、F0/RSR 来源、几何、气压、臭氧等溯源信息。

## 数据来源

- RSR：Acolite `data/RSR/`（原始来源 NASA/USGS/ESA 官方响应函数），已复制到 `data/rsr/`；
- F0：Thuillier et al. (2003) 太阳光谱（经 Acolite `data/Solar/Thuillier2003.txt.bz2` 解压）；
- 臭氧截面：Bogumil et al. (2003) / Serdyuchenko et al. (2014) 量级，沿用遗留 OLI 管线表格。
- Rayleigh_Spectral.dat He et al. (2006) General exact Rayleigh scattering look-up-table for ocean color remote sensing

## 已知限制

- 平面平行、纯分子大气、黑地表；不含气溶胶与地表反射贡献。
- 遗留 `Rayleigh.dat` 与标准 Rayleigh 存在未记录的系统偏差（详见 `docs/LUT_AUDIT_REPORT.md` 与
  `docs/VALIDATION_REPORT.md`），新旧 OLI 结果会有数个百分点差异。
- MSI 视场大，理想情况下应提供逐像元/逐波段观测几何；当前支持场景级几何与数组几何。
