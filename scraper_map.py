"""
Ocean Atlas 地图网格数据爬虫
============================
爬取 NOAA ERSSTv5 海表温度异常网格数据
数据格式：NetCDF，2°×2° 全球网格，1854–2025
输出：data/raw/ersst_anomaly_grid.csv（经纬度 + 年均异常值）

安装依赖：pip install requests netCDF4 numpy pandas
"""

import os
import io
import requests
import numpy as np
import pandas as pd
import netCDF4 as nc

CONFIG = {
    "output_dir": "data/raw",
    # NOAA ERDDAP 服务：直接下载 NetCDF 格式的 ERSSTv5 数据
    # 只取 ssta（海表温度异常）变量，时间范围 2020–2024，用于地图显示
    "erddap_url": (
        "https://coastwatch.pfeg.noaa.gov/erddap/griddap/nceiErsstv5.nc"
        "?ssta[(2020-01-01T00:00:00Z):1:(2024-12-01T00:00:00Z)][(0.0):1:(0.0)]"
        "[(-88.0):1:(88.0)][(0.0):1:(358.0)]"
    ),
    "nc_filename": "data/raw/ersst_recent.nc",
    "output_csv":  "data/raw/ersst_anomaly_grid.csv",
    "headers": {
        "User-Agent": "Mozilla/5.0 (OceanAtlas/1.0; student project)"
    },
    "timeout": 120,
}


def download_netcdf(cfg: dict) -> str:
    """
    从 NOAA ERDDAP 下载 ERSSTv5 NetCDF 文件。

    Parameters
    ----------
    cfg : dict  配置字典

    Returns
    -------
    str  本地保存路径
    """
    print(" 下载 NOAA ERSSTv5 网格数据（NetCDF）...")
    print(f"   URL: {cfg['erddap_url'][:80]}...")

    os.makedirs(cfg["output_dir"], exist_ok=True)
    resp = requests.get(cfg["erddap_url"],
                        headers=cfg["headers"],
                        timeout=cfg["timeout"],
                        stream=True)
    resp.raise_for_status()

    total = int(resp.headers.get("content-length", 0))
    downloaded = 0
    path = cfg["nc_filename"]

    with open(path, "wb") as f:
        for chunk in resp.iter_content(chunk_size=65536):
            f.write(chunk)
            downloaded += len(chunk)
            if total:
                pct = downloaded / total * 100
                print(f"\r   进度：{downloaded/1024/1024:.1f} MB / "
                      f"{total/1024/1024:.1f} MB ({pct:.0f}%)", end="")
    print(f"\n  已保存 → {path}")
    return path


def parse_netcdf_to_csv(nc_path: str, cfg: dict) -> pd.DataFrame:
    """
    解析 NetCDF 文件，计算各格点的多年平均海表温度异常，
    输出为 CSV（lat, lon, mean_anomaly）。

    Parameters
    ----------
    nc_path : str   NetCDF 文件路径
    cfg     : dict  配置字典

    Returns
    -------
    pd.DataFrame  含 lat / lon / mean_anomaly 三列
    """
    print("\n 解析 NetCDF 网格数据...")
    ds = nc.Dataset(nc_path, "r")

    # 读取经纬度和温度异常变量
    lats  = ds.variables["latitude"][:]
    lons  = ds.variables["longitude"][:]
    ssta  = ds.variables["ssta"][:]       # shape: (time, depth, lat, lon)

    print(f"   网格尺寸：{len(lats)} 纬度 × {len(lons)} 经度")
    print(f"   时间步数：{ssta.shape[0]} 个月")

    # 对时间轴取均值（多年平均），去掉 depth 维度
    # ssta shape: (time, 1, lat, lon) → mean over time → (lat, lon)
    ssta_mean = np.ma.mean(ssta[:, 0, :, :], axis=0)

    # 转为 DataFrame，经度从 0–358 转换为 -180–180
    rows = []
    for i, lat in enumerate(lats):
        for j, lon in enumerate(lons):
            val = ssta_mean[i, j]
            if not np.ma.is_masked(val):
                # 经度转换：>180 的部分减去 360
                lon_converted = float(lon) if float(lon) <= 180 else float(lon) - 360
                rows.append({
                    "lat": float(lat),
                    "lon": lon_converted,
                    "mean_anomaly": round(float(val), 3)
                })

    ds.close()
    df = pd.DataFrame(rows)
    print(f"   有效格点数：{len(df)}")
    print(f"   异常值范围：{df['mean_anomaly'].min():.2f} ~ "
          f"{df['mean_anomaly'].max():.2f} °C")

    path = cfg["output_csv"]
    df.to_csv(path, index=False)
    print(f"   已保存 → {path}  ({len(df)} 行)")
    return df


def main():
    """主流程：下载 NetCDF → 解析 → 保存 CSV。"""
    print("=" * 52)
    print("   Ocean Atlas 地图网格数据爬虫")
    print("=" * 52)

    os.makedirs(CONFIG["output_dir"], exist_ok=True)

    # 如果已有 nc 文件则跳过下载
    if os.path.exists(CONFIG["nc_filename"]):
        size_mb = os.path.getsize(CONFIG["nc_filename"]) / 1024 / 1024
        print(f"   已存在 {CONFIG['nc_filename']} ({size_mb:.1f} MB)，跳过下载")
        nc_path = CONFIG["nc_filename"]
    else:
        nc_path = download_netcdf(CONFIG)

    df = parse_netcdf_to_csv(nc_path, CONFIG)

    print("\n 完成！")
    print(f"   输出文件：{CONFIG['output_csv']}")
    print(f"   数据行数：{len(df)}")


if __name__ == "__main__":
    main()
