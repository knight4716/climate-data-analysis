"""
Ocean Atlas 数据爬虫
====================
爬取全球海洋与气候温度异常数据，来源：
  - NASA GISTEMP v4（全球陆地+海洋月度温度异常）
  - NOAA Climate at a Glance（全球综合 / 仅海洋，月度温度异常）

作者：杨靖婷
用途：Ocean Atlas 可视化项目数据采集模块
"""

import os
import io
import time
import requests
import numpy as np
import pandas as pd


CONFIG = {
    "start_year": 1850,
    "end_year": 2025,
    "output_dir": "data/raw",
    "request_interval": 1.0,
    "request_timeout": 30,
    "headers": {
        "User-Agent": "Mozilla/5.0 (OceanAtlas/1.0; student project)"
    },
    "noaa_url_template": (
        "https://www.ncei.noaa.gov/access/monitoring/climate-at-a-glance/"
        "global/time-series/globe/tavg/{surface}/1/0/{start}-{end}.csv"
    ),
    "nasa_url": (
        "https://data.giss.nasa.gov/gistemp/tabledata_v4/GLB.Ts+dSST.csv"
    ),
    "noaa_surfaces": {
        "land_ocean": "global_anomaly",
        "ocean":      "sst_anomaly",
    },
}

MONTH_NAMES = ["Jan","Feb","Mar","Apr","May","Jun",
               "Jul","Aug","Sep","Oct","Nov","Dec"]


def fetch_url(url: str, cfg: dict) -> requests.Response:
    """发送 GET 请求并返回 Response。"""
    resp = requests.get(url, headers=cfg["headers"],
                        timeout=cfg["request_timeout"])
    resp.raise_for_status()
    return resp


def parse_noaa_csv(text: str, col_name: str) -> pd.DataFrame:
    """
    解析 NOAA Climate at a Glance 返回的 CSV 文本。

    CSV 格式：前几行以 # 开头的注释，之后是
        Date,Departure from Average
        185001,-0.44

    Parameters
    ----------
    text     : str   原始 CSV 文本
    col_name : str   目标列名

    Returns
    -------
    pd.DataFrame  含 year / month / {col_name} 三列
    """
    lines = text.splitlines()
    start_idx = next(i for i, line in enumerate(lines)
                     if not line.startswith("#"))
    df = pd.read_csv(
        io.StringIO("\n".join(lines[start_idx:])),
        dtype={"Date": str}
    )
    df["year"]  = df["Date"].str[:4].astype(int)
    df["month"] = df["Date"].str[4:].astype(int)
    df = df.rename(columns={"Departure from Average": col_name})
    df = df[["year", "month", col_name]]
    df = df[df[col_name] > -99].reset_index(drop=True)
    return df


def parse_nasa_csv(text: str) -> pd.DataFrame:
    """
    解析 NASA GISTEMP v4 宽表 CSV，转换为长表格式。

    Returns
    -------
    pd.DataFrame  含 year / month / nasa_anomaly 三列
    """
    lines = text.splitlines()
    start_idx = next(i for i, line in enumerate(lines)
                     if line.startswith("Year"))
    raw = pd.read_csv(
        io.StringIO("\n".join(lines[start_idx:])),
        na_values=["***", "****"]
    )
    raw = raw[["Year"] + MONTH_NAMES].copy()
    raw = raw[raw["Year"].apply(lambda x: str(x).isdigit())]
    raw["Year"] = raw["Year"].astype(int)

    df = raw.melt(id_vars="Year", value_vars=MONTH_NAMES,
                  var_name="month_name", value_name="nasa_anomaly")
    df["month"] = df["month_name"].map(
        {m: i + 1 for i, m in enumerate(MONTH_NAMES)}
    )
    df = df.rename(columns={"Year": "year"})
    df = df[["year", "month", "nasa_anomaly"]].dropna()
    df = df.sort_values(["year", "month"]).reset_index(drop=True)
    return df


def fetch_nasa(cfg: dict) -> pd.DataFrame:
    """爬取 NASA GISTEMP v4 全球月度温度异常数据。"""
    print("[1/3] NASA GISTEMP v4")
    resp = fetch_url(cfg["nasa_url"], cfg)
    df = parse_nasa_csv(resp.text)
    path = os.path.join(cfg["output_dir"], "nasa_gistemp.csv")
    df.to_csv(path, index=False)
    print(f"      {len(df)} 条记录 -> {path}")
    return df


def fetch_noaa_surface(surface: str, col_name: str, cfg: dict) -> pd.DataFrame:
    """
    爬取 NOAA CAG 指定地表类型的月度温度异常数据。

    Parameters
    ----------
    surface  : str   "land_ocean" 或 "ocean"
    col_name : str   输出列名
    cfg      : dict  全局配置
    """
    url = cfg["noaa_url_template"].format(
        surface=surface,
        start=cfg["start_year"],
        end=cfg["end_year"]
    )
    resp = fetch_url(url, cfg)
    df = parse_noaa_csv(resp.text, col_name)
    filename = f"noaa_{surface}_anomaly.csv"
    path = os.path.join(cfg["output_dir"], filename)
    df.to_csv(path, index=False)
    print(f"      {len(df)} 条记录 -> {path}")
    return df


def merge_and_analyze(dataframes: dict, cfg: dict) -> pd.DataFrame:
    """
    合并所有数据源，计算派生字段与各年代统计。

    Parameters
    ----------
    dataframes : dict  键为列名，值为 DataFrame
    cfg        : dict  全局配置

    Returns
    -------
    pd.DataFrame  合并后的主数据集
    """
    df = dataframes["sst_anomaly"][["year", "month", "sst_anomaly"]].copy()
    for col, src_df in dataframes.items():
        if col == "sst_anomaly":
            continue
        df = pd.merge(df, src_df, on=["year", "month"], how="outer")

    df = df[df["year"] >= cfg["start_year"]]
    df = df.sort_values(["year", "month"]).reset_index(drop=True)

    df["decade"]     = (df["year"] // 10) * 10
    df["time_index"] = df["year"] + (df["month"] - 1) / 12
    df["sst_smooth"] = df["sst_anomaly"].rolling(12, center=True, min_periods=6).mean()
    df["glob_smooth"]= df["global_anomaly"].rolling(12, center=True, min_periods=6).mean()

    print("\n各年代海表温度异常均值：")
    for decade, group in df.groupby("decade"):
        vals = group["sst_anomaly"].dropna().values
        if len(vals) == 0:
            continue
        mean = np.mean(vals)
        std  = np.std(vals)
        sign = "+" if mean >= 0 else ""
        print(f"  {decade}s  {sign}{mean:.3f} +/-{std:.3f} C")

    path = os.path.join(cfg["output_dir"], "ocean_atlas_merged.csv")
    df.to_csv(path, index=False)
    print(f"\n合并完成: {len(df)} 行, {df['year'].min()}-{df['year'].max()} -> {path}")
    return df


def main():
    """主流程：依次爬取各数据源，合并保存。"""
    print("Ocean Atlas 数据爬虫")
    print("-" * 40)
    os.makedirs(CONFIG["output_dir"], exist_ok=True)
    dataframes = {}

    dataframes["nasa_anomaly"] = fetch_nasa(CONFIG)
    time.sleep(CONFIG["request_interval"])

    for surface, col_name in CONFIG["noaa_surfaces"].items():
        label = "陆地+海洋" if surface == "land_ocean" else "仅海洋"
        idx   = list(CONFIG["noaa_surfaces"]).index(surface) + 2
        total = len(CONFIG["noaa_surfaces"]) + 1
        print(f"[{idx}/{total}] NOAA CAG ({label})")
        dataframes[col_name] = fetch_noaa_surface(surface, col_name, CONFIG)
        time.sleep(CONFIG["request_interval"])

    merge_and_analyze(dataframes, CONFIG)

    print("\n生成文件：")
    for f in sorted(os.listdir(CONFIG["output_dir"])):
        kb = os.path.getsize(os.path.join(CONFIG["output_dir"], f)) / 1024
        print(f"  {f:<38} {kb:.1f} KB")


if __name__ == "__main__":
    main()
