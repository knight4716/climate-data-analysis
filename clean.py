"""
Ocean Atlas 数据清洗模块
========================
输入：data/raw/ 目录下爬取的原始 CSV 文件
输出：data/cleaned/ 目录下清洗后的 CSV 文件

清洗步骤：
  1. 加载原始数据
  2. 过滤无效值（NOAA 用 -999 表示缺失）
  3. 检测并处理异常值（3-sigma 原则）
  4. 补全缺失月份（线性插值）
  5. 合并三个数据源，输出主数据集
"""

import os
import numpy as np
import pandas as pd


CONFIG = {
    "raw_dir":       "data/raw",
    "cleaned_dir":   "data/cleaned",
    "start_year":    1850,
    "end_year":      2025,
    "outlier_sigma": 4.0,
    "files": {
        "noaa_ocean":  "noaa_ocean_anomaly.csv",
        "noaa_global": "noaa_land_ocean_anomaly.csv",
        "nasa":        "nasa_gistemp.csv",
    }
}


def load_raw(filename: str, cfg: dict) -> pd.DataFrame:
    """从 raw 目录加载原始 CSV。"""
    path = os.path.join(cfg["raw_dir"], filename)
    df = pd.read_csv(path)
    print(f"  载入 {filename}: {len(df)} 行")
    return df


def remove_invalid(df: pd.DataFrame, col: str,
                   threshold: float = -99.0) -> pd.DataFrame:
    """移除低于阈值的无效占位值（如 NOAA 的 -999）。"""
    before = len(df)
    df = df[df[col] > threshold].copy()
    removed = before - len(df)
    if removed:
        print(f"  [{col}] 移除无效值: {removed} 行")
    return df


def detect_outliers(df: pd.DataFrame, col: str,
                    sigma: float) -> pd.DataFrame:
    """
    3-sigma 原则检测异常值，将其置为 NaN 而非删除，
    保留时间序列连续性，后续由插值补全。
    """
    vals = df[col].dropna()
    mean = np.mean(vals)
    std  = np.std(vals)
    lower, upper = mean - sigma * std, mean + sigma * std
    mask = (df[col] < lower) | (df[col] > upper)
    count = mask.sum()
    if count:
        print(f"  [{col}] 异常值(>{sigma}sigma): {count} 个, 已置 NaN")
        df = df.copy()
        df.loc[mask, col] = np.nan
    return df


def fill_missing(df: pd.DataFrame, col: str) -> pd.DataFrame:
    """线性插值补全缺失值，边界用前后向填充处理。"""
    missing = df[col].isna().sum()
    if missing == 0:
        return df
    df = df.copy()
    df[col] = df[col].interpolate(method="linear")
    df[col] = df[col].ffill().bfill()
    print(f"  [{col}] 插值补全: {missing} 个缺失")
    return df


def build_full_index(start_year: int, end_year: int) -> pd.DataFrame:
    """构建完整月度时间索引，用于检测缺失月份。"""
    rows = [{"year": y, "month": m}
            for y in range(start_year, end_year + 1)
            for m in range(1, 13)]
    return pd.DataFrame(rows)


def clean_noaa_ocean(cfg: dict) -> pd.DataFrame:
    """清洗 NOAA 仅海洋温度异常数据。"""
    print("\n[1/3] 清洗 NOAA 海表温度（仅海洋）")
    df = load_raw(cfg["files"]["noaa_ocean"], cfg)
    df = remove_invalid(df, "sst_anomaly")
    df = detect_outliers(df, "sst_anomaly", cfg["outlier_sigma"])
    df = fill_missing(df, "sst_anomaly")
    return df


def clean_noaa_global(cfg: dict) -> pd.DataFrame:
    """清洗 NOAA 全球综合（陆地+海洋）温度异常数据。"""
    print("\n[2/3] 清洗 NOAA 全球综合温度（陆地+海洋）")
    df = load_raw(cfg["files"]["noaa_global"], cfg)
    df = remove_invalid(df, "global_anomaly")
    df = detect_outliers(df, "global_anomaly", cfg["outlier_sigma"])
    df = fill_missing(df, "global_anomaly")
    return df


def clean_nasa(cfg: dict) -> pd.DataFrame:
    """清洗 NASA GISTEMP v4 数据。"""
    print("\n[3/3] 清洗 NASA GISTEMP v4")
    df = load_raw(cfg["files"]["nasa"], cfg)
    df = remove_invalid(df, "nasa_anomaly", threshold=-5.0)
    df = detect_outliers(df, "nasa_anomaly", cfg["outlier_sigma"])
    df = fill_missing(df, "nasa_anomaly")
    return df


def merge_datasets(df_ocean: pd.DataFrame,
                   df_global: pd.DataFrame,
                   df_nasa: pd.DataFrame,
                   cfg: dict) -> pd.DataFrame:
    """
    合并三个清洗后的数据集，添加分析用派生字段。

    派生字段：
      - decade     : 所属年代
      - time_index : 连续时间轴
      - sst_smooth : 12个月滚动均值
      - glob_smooth: 12个月滚动均值
    """
    full_idx = build_full_index(cfg["start_year"], cfg["end_year"])
    df = full_idx.merge(df_ocean,  on=["year","month"], how="left")
    df = df.merge(df_global, on=["year","month"], how="left")
    df = df.merge(df_nasa,   on=["year","month"], how="left")
    df = df.sort_values(["year","month"]).reset_index(drop=True)

    df["decade"]     = (df["year"] // 10) * 10
    df["time_index"] = df["year"] + (df["month"] - 1) / 12
    df["sst_smooth"] = df["sst_anomaly"].rolling(12, center=True, min_periods=6).mean()
    df["glob_smooth"]= df["global_anomaly"].rolling(12, center=True, min_periods=6).mean()
    return df


def print_report(df: pd.DataFrame) -> None:
    """打印清洗后数据的基本统计。"""
    print(f"\n时间范围: {df['year'].min()} - {df['year'].max()}")
    print(f"总行数  : {len(df)}")
    print(f"缺失值  :\n{df.isnull().sum().to_string()}")
    vals = df["sst_anomaly"].dropna().values
    print(f"\nsst_anomaly 统计:")
    print(f"  最小值: {np.min(vals):.3f} C")
    print(f"  最大值: {np.max(vals):.3f} C")
    print(f"  均  值: {np.mean(vals):.3f} C")
    print(f"  标准差: {np.std(vals):.3f} C")


def main():
    """主流程：依次清洗各数据源，合并保存。"""
    print("Ocean Atlas 数据清洗")
    print("-" * 40)
    os.makedirs(CONFIG["cleaned_dir"], exist_ok=True)

    df_ocean  = clean_noaa_ocean(CONFIG)
    df_global = clean_noaa_global(CONFIG)
    df_nasa   = clean_nasa(CONFIG)

    print("\n合并数据集...")
    df_main = merge_datasets(df_ocean, df_global, df_nasa, CONFIG)
    print_report(df_main)

    out_path = os.path.join(CONFIG["cleaned_dir"], "ocean_atlas_cleaned.csv")
    df_main.to_csv(out_path, index=False)
    print(f"\n已保存 -> {out_path}")


if __name__ == "__main__":
    main()
