"""
SFT数据清洗脚本
功能: 对原始数据集执行标准化清洗, 输出清洗后纯净数据集+清洗统计报告
"""
import json
import os
import sys
import argparse
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from src.data.dataset import DataPreprocessor


def clean_sft_dataset(input_path: str, output_path: str = None,
                      report_path: str = None) -> dict:
    """执行标准化清洗并输出报告"""
    print(f"加载数据: {input_path}")
    with open(input_path, "r", encoding="utf-8") as f:
        raw_data = json.load(f)

    if isinstance(raw_data, dict):
        raw_data = [raw_data]

    print(f"原始数据量: {len(raw_data)}")

    # 执行清洗
    cleaned_data, stats = DataPreprocessor.clean_sft_dataset(raw_data)

    # 打印清洗报告
    print("\n" + "=" * 50)
    print("清洗统计报告")
    print("=" * 50)
    print(f"原始数据总量:       {stats['original_count']}")
    print(f"去重删除:           {stats['duplicate_removed']}")
    print(f"短回复删除(<20字):  {stats['short_output_removed']}")
    print(f"政策错误删除:       {stats['invalid_removed']}")
    print(f"噪声删除:           {stats['noise_removed']}")
    print(f"清洗后剩余:         {stats['final_count']}")
    print(f"保留率:             {stats['final_count']/stats['original_count']*100:.1f}%")
    print("=" * 50)

    # 保存清洗后数据
    if output_path:
        DataPreprocessor.save_json(cleaned_data, output_path)
        print(f"\n清洗后数据已保存至: {output_path}")

    # 保存清洗报告
    if report_path:
        os.makedirs(os.path.dirname(report_path), exist_ok=True)
        report = {
            "input_file": input_path,
            "output_file": output_path,
            "statistics": stats,
            "quality_score": stats["final_count"] / stats["original_count"] if stats["original_count"] > 0 else 0,
        }
        with open(report_path, "w", encoding="utf-8") as f:
            json.dump(report, f, ensure_ascii=False, indent=2)
        print(f"清洗报告已保存至: {report_path}")

    return cleaned_data


def main():
    parser = argparse.ArgumentParser(description="SFT数据清洗脚本")
    parser.add_argument("--input", type=str, required=True, help="原始数据文件路径")
    parser.add_argument("--output", type=str, default="./data/processed/sft/cleaned_sft.json",
                        help="清洗后输出路径")
    parser.add_argument("--report", type=str, default="./data/processed/sft/clean_report.json",
                        help="清洗报告路径")
    args = parser.parse_args()

    clean_sft_dataset(args.input, args.output, args.report)


if __name__ == "__main__":
    main()