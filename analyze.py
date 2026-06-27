"""
Ocean Atlas 数据分析模块
========================
输入：data/cleaned/ocean_atlas_cleaned.csv
输出：data/cleaned/ocean_atlas_analyzed.csv

分析内容：
  1. 各年代均值与标准差
  2. 线性趋势拟合（升温速率）
  3. 历史极值
  4. 工业化前 vs 当代对比
  5. 写入趋势拟合列
"""

import os
import numpy as np
import pandas as pd


CONFIG = {
    "input_path":     "data/cleaned/ocean_atlas_cleaned.csv",
    "output_path":    "data/cleaned/ocean_atlas_analyzed.csv",
    "baseline_start": 1850,
    "baseline_end":   1900,
    "modern_start":   2000,
    "modern_end":     2025,
}


def load_cleaned(cfg: dict) -> pd.DataFrame:
    """加载清洗后的主数据集。"""
    df = pd.read_csv(cfg["input_path"])
    print(f"载入: {len(df)} 行, {df['year'].min()}-{df['year'].max()}")
    return df


def linear_trend(x: np.ndarray, y: np.ndarray) -> tuple:
    """
    最小二乘法线性趋势拟合。

    Parameters
    ----------
    x : 自变量（时间轴）
    y : 因变量（温度异常）

    Returns
    -------
    slope, intercept, y_pred
    """
    A = np.column_stack([x, np.ones_like(x)])
    result = np.linalg.lstsq(A, y, rcond=None)
    slope, intercept = result[0]
    y_pred = slope * x + intercept
    return slope, intercept, y_pred


def r_squared(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """计算 R² 决定系数，衡量线性拟合优度。"""
    ss_res = np.sum((y_true - y_pred) ** 2)
    ss_tot = np.sum((y_true - np.mean(y_true)) ** 2)
    return 1 - ss_res / ss_tot if ss_tot != 0 else 0.0


def analyze_decade_stats(df: pd.DataFrame) -> None:
    """各年代海表温度异常均值与标准差。"""
    print("\n各年代统计:")
    for decade, group in df.groupby("decade"):
        vals = group["sst_anomaly"].dropna().values
        if len(vals) == 0:
            continue
        mean = np.mean(vals)
        std  = np.std(vals)
        sign = "+" if mean >= 0 else ""
        print(f"  {int(decade)}s  {sign}{mean:.3f} +/-{std:.3f} C")


def analyze_trend(df: pd.DataFrame) -> None:
    """三段时期线性趋势拟合。"""
    print("\n线性趋势分析:")
    segments = {
        "全时段 (1850-2025)":    (1850, 2025),
        "工业化期 (1900-1950)":  (1900, 1950),
        "加速期 (1980-2025)":    (1980, 2025),
    }
    for label, (y_start, y_end) in segments.items():
        mask = (df["year"] >= y_start) & (df["year"] <= y_end)
        seg  = df[mask].dropna(subset=["sst_anomaly"])
        if len(seg) < 10:
            continue
        x = seg["time_index"].values
        y = seg["sst_anomaly"].values
        slope, _, y_pred = linear_trend(x, y)
        r2 = r_squared(y, y_pred)
        print(f"  {label}: {slope*10:+.3f} C/10yr  R2={r2:.3f}")


def analyze_extremes(df: pd.DataFrame) -> None:
    """历史极值。"""
    months = ["","Jan","Feb","Mar","Apr","May","Jun",
              "Jul","Aug","Sep","Oct","Nov","Dec"]
    hottest = df.loc[df["sst_anomaly"].idxmax()]
    coldest = df.loc[df["sst_anomaly"].idxmin()]
    print(f"\n极值:")
    print(f"  最热: {int(hottest['year'])}-{months[int(hottest['month'])]}  "
          f"{hottest['sst_anomaly']:+.3f} C")
    print(f"  最冷: {int(coldest['year'])}-{months[int(coldest['month'])]}  "
          f"{coldest['sst_anomaly']:+.3f} C")


def analyze_baseline_vs_modern(df: pd.DataFrame, cfg: dict) -> None:
    """工业化前基准期 vs 当代均值对比。"""
    baseline = df[(df["year"] >= cfg["baseline_start"]) &
                  (df["year"] <= cfg["baseline_end"])]["sst_anomaly"].dropna()
    modern   = df[(df["year"] >= cfg["modern_start"]) &
                  (df["year"] <= cfg["modern_end"])]["sst_anomaly"].dropna()
    base_mean   = np.mean(baseline.values)
    modern_mean = np.mean(modern.values)
    warming     = modern_mean - base_mean
    print(f"\n工业化前 vs 当代:")
    print(f"  基准期均值 ({cfg['baseline_start']}-{cfg['baseline_end']}): "
          f"{base_mean:+.3f} C")
    print(f"  当代均值   ({cfg['modern_start']}-{cfg['modern_end']}):    "
          f"{modern_mean:+.3f} C")
    print(f"  升温幅度: {warming:+.3f} C")


def add_trend_column(df: pd.DataFrame) -> pd.DataFrame:
    """添加全时段线性趋势拟合值列（trend_fit）。"""
    valid = df.dropna(subset=["sst_anomaly"])
    x = valid["time_index"].values
    y = valid["sst_anomaly"].values
    slope, intercept, y_pred = linear_trend(x, y)
    df = df.copy()
    df["trend_fit"] = np.nan
    df.loc[valid.index, "trend_fit"] = y_pred
    print(f"\n趋势拟合列已写入: {slope*10:+.4f} C/10yr")
    return df


def main():
    """主流程：加载清洗数据，依次执行各分析，保存结果。"""
    print("Ocean Atlas 数据分析")
    print("-" * 40)

    df = load_cleaned(CONFIG)
    analyze_decade_stats(df)
    analyze_trend(df)
    analyze_extremes(df)
    analyze_baseline_vs_modern(df, CONFIG)
    df = add_trend_column(df)

    df.to_csv(CONFIG["output_path"], index=False)
    print(f"\n已保存 -> {CONFIG['output_path']}")


if __name__ == "__main__":
    main()
