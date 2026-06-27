"""
Ocean Atlas 主入口
==================
按顺序执行完整流程：
  1. scraper.py   数据采集
  2. clean.py     数据清洗
  3. analyze.py   数据分析
  4. visualize.py 数据可视化

用法：
  python main.py               完整流程
  python main.py --skip-scrape 跳过爬虫（已有原始数据时）
"""

import sys
import time
import argparse

import scraper
import clean
import analyze
import visualize


def parse_args() -> argparse.Namespace:
    """解析命令行参数。"""
    parser = argparse.ArgumentParser(description="Ocean Atlas 全流程")
    parser.add_argument(
        "--skip-scrape",
        action="store_true",
        help="跳过数据爬取（已有原始数据时使用）"
    )
    return parser.parse_args()


def run_scraper() -> None:
    """执行数据采集模块。"""
    print("\n[阶段 1/4] 数据采集")
    print("=" * 40)
    scraper.main()


def run_clean() -> None:
    """执行数据清洗模块。"""
    print("\n[阶段 2/4] 数据清洗")
    print("=" * 40)
    clean.main()


def run_analyze() -> None:
    """执行数据分析模块。"""
    print("\n[阶段 3/4] 数据分析")
    print("=" * 40)
    analyze.main()


def run_visualize() -> None:
    """执行数据可视化模块。"""
    print("\n[阶段 4/4] 数据可视化")
    print("=" * 40)
    visualize.main()


def main() -> None:
    """主流程：按顺序执行四个阶段。"""
    args = parse_args()
    start_time = time.time()

    print("Ocean Atlas — 全球海洋升温可视化")
    print("数据来源: NOAA CAG / NASA GISTEMP v4 / NOAA ERSSTv5")
    print("=" * 40)

    if args.skip_scrape:
        print("跳过数据采集（使用现有原始数据）")
    else:
        run_scraper()

    run_clean()
    run_analyze()
    run_visualize()

    elapsed = time.time() - start_time
    print(f"\n全流程完成，耗时 {elapsed:.1f} 秒")
    print("输出目录:")
    print("  data/raw/      原始数据")
    print("  data/cleaned/  清洗与分析数据")
    print("  data/figures/  可视化图表")


if __name__ == "__main__":
    main()
