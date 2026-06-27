"""
Ocean Atlas 数据可视化模块
==========================
输入：data/cleaned/ocean_atlas_analyzed.csv
输出：data/figures/ 目录下四张图表

图表列表：
  1. 全时段海表温度异常折线图（含趋势线）
  2. 各年代平均升温柱状图
  3. 工业化前 vs 当代温度分布对比图
  4. 1980年后加速升温散点图（近代特写）
"""

import os
import numpy as np
import pandas as pd
import matplotlib
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.ticker import MultipleLocator

# 支持中文显示
matplotlib.rcParams["font.family"]      = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
matplotlib.rcParams["axes.unicode_minus"] = False


# ─────────────────────────────────────────────
# 配置
# ─────────────────────────────────────────────
CONFIG = {
    "input_path":  "data/cleaned/ocean_atlas_analyzed.csv",
    "figures_dir": "data/figures",
    # 参考图配色（米白底 + 深蓝标题 + 赤陶暖色）
    "bg_color":      "#F5F0E8",
    "panel_color":   "#EDE8DE",
    "warm_color":    "#C1440E",   # 暖色（正异常）
    "cool_color":    "#2166AC",   # 冷色（负异常）
    "trend_color":   "#8B1A1A",   # 趋势线
    "text_dark":     "#1A1A2E",   # 深色文字
    "text_mid":      "#4A4A6A",
    "accent":        "#E07B39",   # 强调色
    "dpi": 150,
}


# ─────────────────────────────────────────────
# 工具
# ─────────────────────────────────────────────
def load_data(cfg: dict) -> pd.DataFrame:
    """加载分析后的主数据集。"""
    df = pd.read_csv(cfg["input_path"])
    print(f"   载入数据：{len(df)} 行")
    return df


def apply_style(fig, ax_list: list, cfg: dict) -> None:
    """
    统一应用 Ocean Atlas 印刷风格到图表。

    Parameters
    ----------
    fig     : matplotlib Figure
    ax_list : list  所有需要样式化的 Axes
    cfg     : dict  配色配置
    """
    fig.patch.set_facecolor(cfg["bg_color"])
    for ax in ax_list:
        ax.set_facecolor(cfg["panel_color"])
        ax.tick_params(colors=cfg["text_mid"], labelsize=8)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        for spine in ["left", "bottom"]:
            ax.spines[spine].set_color(cfg["text_mid"])
            ax.spines[spine].set_linewidth(0.6)


def save_figure(fig, filename: str, cfg: dict) -> None:
    """保存图表到 figures 目录。"""
    path = os.path.join(cfg["figures_dir"], filename)
    fig.savefig(path, dpi=cfg["dpi"], bbox_inches="tight",
                facecolor=fig.get_facecolor())
    print(f"   已保存 → {path}")
    plt.close(fig)


# ─────────────────────────────────────────────
# 图1：全时段海表温度异常折线图
# ─────────────────────────────────────────────
def plot_timeseries(df: pd.DataFrame, cfg: dict) -> None:
    """
    绘制 1850–2025 年全时段海表温度异常折线图。

    正异常用暖色填充，负异常用冷色填充，
    叠加 12 个月平滑曲线与线性趋势线。
    """
    print("\n [1/4] 全时段温度异常折线图...")

    fig, ax = plt.subplots(figsize=(14, 5))
    apply_style(fig, [ax], cfg)

    t = df["time_index"].values
    y = df["sst_anomaly"].values
    y_smooth = df["sst_smooth"].values
    y_trend  = df["trend_fit"].values

    # 正/负异常分色填充
    ax.fill_between(t, y, 0,
                    where=(y >= 0), alpha=0.5,
                    color=cfg["warm_color"], label="高于基准（暖）")
    ax.fill_between(t, y, 0,
                    where=(y < 0),  alpha=0.5,
                    color=cfg["cool_color"], label="低于基准（冷）")

    # 12个月平滑曲线
    ax.plot(t, y_smooth, color=cfg["text_dark"],
            linewidth=1.2, label="12个月平滑")

    # 线性趋势线
    ax.plot(t, y_trend, color=cfg["trend_color"],
            linewidth=1.5, linestyle="--", label="线性趋势")

    # 零基准线
    ax.axhline(0, color=cfg["text_mid"], linewidth=0.6, linestyle=":")

    # 标注关键节点
    ax.axvline(1980, color=cfg["accent"], linewidth=0.8,
               linestyle="--", alpha=0.7)
    ax.text(1980.5, 0.85, "1980 加速期", fontsize=7,
            color=cfg["accent"])

    ax.set_xlim(1850, 2026)
    ax.set_xlabel("年份", fontsize=9, color=cfg["text_mid"])
    ax.set_ylabel("温度异常 (°C)\nvs. 1901–2000 均值",
                  fontsize=8, color=cfg["text_mid"])
    ax.xaxis.set_minor_locator(MultipleLocator(10))

    # 标题区
    fig.text(0.01, 1.02,
             "GLOBAL SEA SURFACE TEMPERATURE ANOMALY  1850–2025",
             fontsize=13, fontweight="bold", color=cfg["text_dark"],
             transform=ax.transAxes)
    fig.text(0.01, 0.97,
             "相对 1901–2000 基准期均值的偏差（°C）  数据来源：NOAA CAG",
             fontsize=8, color=cfg["text_mid"],
             transform=ax.transAxes)

    ax.legend(fontsize=7, loc="upper left",
              facecolor=cfg["bg_color"], edgecolor="none")

    fig.tight_layout()
    save_figure(fig, "01_timeseries.png", cfg)


# ─────────────────────────────────────────────
# 图2：各年代平均升温柱状图
# ─────────────────────────────────────────────
def plot_decade_bars(df: pd.DataFrame, cfg: dict) -> None:
    """
    绘制各年代海表温度异常均值柱状图。

    正值用暖色，负值用冷色，柱顶标注数值。
    """
    print("\n [2/4] 各年代升温柱状图...")

    decade_means = (df.groupby("decade")["sst_anomaly"]
                    .mean().reset_index())
    decade_means.columns = ["decade", "mean"]

    fig, ax = plt.subplots(figsize=(12, 5))
    apply_style(fig, [ax], cfg)

    colors = [cfg["warm_color"] if v >= 0 else cfg["cool_color"]
              for v in decade_means["mean"]]

    bars = ax.bar(decade_means["decade"], decade_means["mean"],
                  width=7, color=colors, alpha=0.85, zorder=3)

    # 柱顶数值标注
    for bar, val in zip(bars, decade_means["mean"]):
        y_pos = val + 0.008 if val >= 0 else val - 0.022
        ax.text(bar.get_x() + bar.get_width() / 2, y_pos,
                f"{val:+.2f}", ha="center", va="bottom",
                fontsize=7, color=cfg["text_dark"])

    ax.axhline(0, color=cfg["text_mid"], linewidth=0.8)
    ax.set_xlabel("年代", fontsize=9, color=cfg["text_mid"])
    ax.set_ylabel("平均温度异常 (°C)", fontsize=9, color=cfg["text_mid"])
    ax.set_xticks(decade_means["decade"])
    ax.set_xticklabels(
        [f"{int(d)}s" for d in decade_means["decade"]],
        rotation=45, ha="right", fontsize=8
    )
    ax.yaxis.grid(True, linestyle=":", alpha=0.4, zorder=0)

    # 图例
    warm_patch = mpatches.Patch(color=cfg["warm_color"], alpha=0.85,
                                 label="高于基准（暖）")
    cool_patch = mpatches.Patch(color=cfg["cool_color"], alpha=0.85,
                                 label="低于基准（冷）")
    ax.legend(handles=[warm_patch, cool_patch], fontsize=8,
              facecolor=cfg["bg_color"], edgecolor="none")

    fig.text(0.01, 1.04, "DECADE AVERAGE ANOMALY  1850s–2020s",
             fontsize=12, fontweight="bold", color=cfg["text_dark"],
             transform=ax.transAxes)
    fig.text(0.01, 0.99, "各年代海表温度异常均值（°C）  vs. 1901–2000",
             fontsize=8, color=cfg["text_mid"],
             transform=ax.transAxes)

    fig.tight_layout()
    save_figure(fig, "02_decade_bars.png", cfg)


# ─────────────────────────────────────────────
# 图3：工业化前 vs 当代温度分布对比
# ─────────────────────────────────────────────
def plot_distribution_compare(df: pd.DataFrame, cfg: dict) -> None:
    """
    用核密度直方图对比工业化前（1850–1900）
    与当代（2000–2025）的温度异常分布。

    直观呈现整体分布右移（变暖）的现象。
    """
    print("\n [3/4] 温度分布对比图...")

    baseline = df[df["year"] <= 1900]["sst_anomaly"].dropna()
    modern   = df[df["year"] >= 2000]["sst_anomaly"].dropna()

    fig, ax = plt.subplots(figsize=(9, 5))
    apply_style(fig, [ax], cfg)

    bins = np.linspace(-0.7, 1.2, 40)

    ax.hist(baseline, bins=bins, alpha=0.65, color=cfg["cool_color"],
            label=f"工业化前 1850–1900\n均值 {baseline.mean():+.3f}°C",
            density=True, zorder=3)
    ax.hist(modern,   bins=bins, alpha=0.65, color=cfg["warm_color"],
            label=f"当代 2000–2025\n均值 {modern.mean():+.3f}°C",
            density=True, zorder=3)

    # 均值垂直线
    ax.axvline(baseline.mean(), color=cfg["cool_color"],
               linewidth=1.5, linestyle="--")
    ax.axvline(modern.mean(),   color=cfg["warm_color"],
               linewidth=1.5, linestyle="--")

    # 标注升温幅度
    warming = modern.mean() - baseline.mean()
    ax.annotate(
        f"升温 {warming:+.2f}°C",
        xy=(modern.mean(), ax.get_ylim()[1] * 0.5 if ax.get_ylim()[1] > 0 else 1),
        fontsize=9, color=cfg["trend_color"], fontweight="bold"
    )

    ax.set_xlabel("海表温度异常 (°C)", fontsize=9, color=cfg["text_mid"])
    ax.set_ylabel("概率密度", fontsize=9, color=cfg["text_mid"])
    ax.legend(fontsize=8, facecolor=cfg["bg_color"], edgecolor="none")
    ax.yaxis.grid(True, linestyle=":", alpha=0.4, zorder=0)

    fig.text(0.01, 1.04, "TEMPERATURE DISTRIBUTION  PRE-INDUSTRIAL vs. MODERN",
             fontsize=12, fontweight="bold", color=cfg["text_dark"],
             transform=ax.transAxes)
    fig.text(0.01, 0.99,
             "工业化前（1850–1900）与当代（2000–2025）海表温度异常分布对比",
             fontsize=8, color=cfg["text_mid"], transform=ax.transAxes)

    fig.tight_layout()
    save_figure(fig, "03_distribution.png", cfg)


# ─────────────────────────────────────────────
# 图4：1980年后加速升温散点图
# ─────────────────────────────────────────────
def plot_acceleration(df: pd.DataFrame, cfg: dict) -> None:
    """
    绘制 1980–2025 年月度散点图，颜色按温度深浅编码，
    突出近代升温加速趋势。
    """
    print("\n [4/4] 近代加速升温图...")

    recent = df[df["year"] >= 1980].dropna(subset=["sst_anomaly"])

    fig, ax = plt.subplots(figsize=(12, 5))
    apply_style(fig, [ax], cfg)

    sc = ax.scatter(
        recent["time_index"], recent["sst_anomaly"],
        c=recent["sst_anomaly"],
        cmap="RdBu_r", vmin=-0.3, vmax=1.1,
        s=12, alpha=0.8, zorder=3
    )

    # 平滑趋势线
    ax.plot(recent["time_index"], recent["sst_smooth"],
            color=cfg["text_dark"], linewidth=1.5, label="12个月平滑")

    # 趋势拟合
    ax.plot(recent["time_index"], recent["trend_fit"],
            color=cfg["trend_color"], linewidth=1.5,
            linestyle="--", label="线性趋势")

    ax.axhline(0, color=cfg["text_mid"], linewidth=0.6, linestyle=":")

    cbar = fig.colorbar(sc, ax=ax, pad=0.01)
    cbar.set_label("温度异常 (°C)", fontsize=8, color=cfg["text_mid"])
    cbar.ax.tick_params(labelsize=7, colors=cfg["text_mid"])

    # 标注最热月
    hottest = recent.loc[recent["sst_anomaly"].idxmax()]
    ax.annotate(
        f"最热月\n{int(hottest['year'])}.{int(hottest['month'])}",
        xy=(hottest["time_index"], hottest["sst_anomaly"]),
        xytext=(hottest["time_index"] - 5, hottest["sst_anomaly"] + 0.07),
        fontsize=7, color=cfg["trend_color"],
        arrowprops=dict(arrowstyle="->", color=cfg["trend_color"], lw=0.8)
    )

    ax.set_xlim(1979, 2026)
    ax.set_xlabel("年份", fontsize=9, color=cfg["text_mid"])
    ax.set_ylabel("温度异常 (°C)", fontsize=9, color=cfg["text_mid"])
    ax.legend(fontsize=8, facecolor=cfg["bg_color"], edgecolor="none")
    ax.yaxis.grid(True, linestyle=":", alpha=0.3, zorder=0)

    fig.text(0.01, 1.04, "ACCELERATION SINCE 1980  Monthly Anomaly Detail",
             fontsize=12, fontweight="bold", color=cfg["text_dark"],
             transform=ax.transAxes)
    fig.text(0.01, 0.99,
             f"加速期升温速率 +0.135°C/10年，是全时段均值的 3.4 倍  R²=0.764",
             fontsize=8, color=cfg["text_mid"], transform=ax.transAxes)

    fig.tight_layout()
    save_figure(fig, "04_acceleration.png", cfg)


# ─────────────────────────────────────────────
# 入口
# ─────────────────────────────────────────────
def main():
    """主流程：依次生成四张图表。"""
    print("=" * 52)
    print("   Ocean Atlas 数据可视化模块")
    print("=" * 52)

    os.makedirs(CONFIG["figures_dir"], exist_ok=True)
    df = load_data(CONFIG)

    plot_timeseries(df, CONFIG)
    plot_decade_bars(df, CONFIG)
    plot_distribution_compare(df, CONFIG)
    plot_acceleration(df, CONFIG)

    print(f"\n 全部图表已保存至 {CONFIG['figures_dir']}/")


if __name__ == "__main__":
    main()
