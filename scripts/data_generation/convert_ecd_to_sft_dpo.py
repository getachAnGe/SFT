"""
ECD_sample数据集转换脚本
将ECD_sample的TSV格式转换为SFT/DPO训练JSON格式

原始格式 (TSV, 制表符分隔):
  col1: flag (1=优质/chosen, 0=替代/rejected)
  col2~colN: 交替的顾客/客服对话, 最后一列为最终客服回复

转换输出:
  1. SFT数据: {"instruction": "对话上下文", "input": "", "output": "客服最终回复"}
  2. DPO数据: {"prompt": "对话上下文", "chosen": "优质回复", "rejected": "替代回复"}
"""
import json
import os
import sys
import argparse
from pathlib import Path
from typing import List, Dict, Tuple, Optional
from collections import defaultdict

sys.path.insert(0, str(Path(__file__).parent.parent.parent))
from src.data.dataset import DataPreprocessor


def parse_ecd_line(line: str, clean: bool = True) -> Optional[Tuple[int, List[str]]]:
    """
    解析单行ECD数据, 带清洗
    返回: (flag, utterances列表) 或 None(不合格)
    utterances = [customer1, agent1, customer2, agent2, ..., final_agent]
    """
    if clean:
        cleaned = DataPreprocessor.clean_ecd_dialogue(line)
        if cleaned is None:
            return None
        line = cleaned

    parts = line.strip().split("\t")
    flag = int(parts[0])
    utterances = parts[1:]
    return flag, utterances


def utterances_to_context(utterances: List[str], last_is_output: bool = True) -> Tuple[str, str]:
    """
    将对话轮次转换为 (对话上下文, 最终回复)
    如果 utterances 有奇数个, 说明以顾客开头; 偶数个, 说明以客服开头
    但对ECD数据, 每行第一列去掉后, 交替结构是: customer, agent, customer, agent, ...
    """
    if len(utterances) < 2:
        return "", utterances[-1] if utterances else ""

    # 去掉最后一轮(最终回复), 前面的作为上下文
    context_parts = utterances[:-1]
    final_response = utterances[-1]

    # 构建对话历史文本
    dialogue_lines = []
    for i, utt in enumerate(context_parts):
        speaker = "顾客" if i % 2 == 0 else "客服"
        dialogue_lines.append(f"{speaker}: {utt}")

    context = "\n".join(dialogue_lines)
    return context, final_response


def convert_to_sft(data_path: str, flag_filter: int = 1,
                   output_path: str = None) -> List[Dict]:
    """
    将ECD数据转换为SFT格式 (带清洗)
    flag_filter: None=全部保留, 1=仅保留优质, 0=仅保留替代
    """
    samples = []
    raw_count = 0
    cleaned_count = 0

    with open(data_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue

            raw_count += 1

            # 清洗+解析
            result = parse_ecd_line(line, clean=True)
            if result is None:
                continue
            flag, utterances = result

            if flag_filter is not None and flag != flag_filter:
                continue

            context, response = utterances_to_context(utterances)

            if not response or len(response.strip()) < 5:
                continue

            sample = {
                "instruction": context,
                "input": "",
                "output": response.strip()
            }

            # 二次清洗 (样本级)
            sample = DataPreprocessor.clean_ecd_sft_sample(sample)
            if sample is None:
                continue

            samples.append(sample)
            cleaned_count += 1

    print(f"  SFT: {data_path}  {raw_count}行 → {cleaned_count}条 (flag_filter={flag_filter}), "
          f"丢弃 {raw_count - cleaned_count}")

    if output_path:
        DataPreprocessor.save_json(samples, output_path)

    return samples


def convert_to_dpo(data_path: str, output_path: str = None) -> List[Dict]:
    """
    将ECD数据转换为DPO格式 (带清洗)
    按对话上下文分组, 将flag=1的作为chosen, flag=0的作为rejected
    """
    groups = defaultdict(list)
    raw_count = 0
    cleaned_groups = 0

    with open(data_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            raw_count += 1

            # 清洗+解析
            result = parse_ecd_line(line, clean=True)
            if result is None:
                continue
            flag, utterances = result

            if len(utterances) < 2:
                continue

            context_key = "\t".join(utterances[:-1])
            final_response = utterances[-1]

            groups[context_key].append({
                "flag": flag,
                "context": utterances[:-1],
                "response": final_response,
            })

    # 生成偏好对
    pairs = []
    for context_key, group in groups.items():
        chosen_list = [g for g in group if g["flag"] == 1]
        rejected_list = [g for g in group if g["flag"] == 0]

        if not chosen_list or not rejected_list:
            continue

        context_parts = chosen_list[0]["context"]
        dialogue_lines = []
        for i, utt in enumerate(context_parts):
            speaker = "顾客" if i % 2 == 0 else "客服"
            dialogue_lines.append(f"{speaker}: {utt}")
        prompt = "\n".join(dialogue_lines)

        # 每个chosen匹配第一个rejected
        group_pairs = 0
        for c in chosen_list:
            for r in rejected_list[:1]:
                if c["response"] != r["response"]:
                    pair = {
                        "prompt": prompt,
                        "chosen": c["response"],
                        "rejected": r["response"],
                    }
                    # DPO质量过滤
                    pair = DataPreprocessor.filter_dpo_pair(pair, min_diversity=0.3)
                    if pair:
                        pairs.append(pair)
                        group_pairs += 1

        if group_pairs > 0:
            cleaned_groups += 1

    print(f"  DPO: {data_path}  {raw_count}行 → {len(pairs)}对 "
          f"(来自{cleaned_groups}组上下文, 丢弃{raw_count - 2*cleaned_groups}行)")

    if output_path:
        DataPreprocessor.save_json(pairs, output_path)

    return pairs


def convert_all(data_dir: str, output_dir: str, split_names: List[str] = None):
    """转换所有数据集分割"""
    if split_names is None:
        split_names = ["train", "test", "valid"]

    os.makedirs(output_dir, exist_ok=True)

    stats = {}
    all_sft = []
    all_dpo = []

    for split in split_names:
        input_path = os.path.join(data_dir, split)
        if not os.path.exists(input_path):
            print(f"  跳过: {input_path} (不存在)")
            continue

        print(f"\n{'='*50}")
        print(f"处理 {split}")
        print(f"{'='*50}")

        # SFT (仅用flag=1的优质回复)
        sft_path = os.path.join(output_dir, f"{split}_sft.json")
        sft_data = convert_to_sft(input_path, flag_filter=1, output_path=sft_path)
        all_sft.extend(sft_data)

        # DPO
        dpo_path = os.path.join(output_dir, f"{split}_dpo.json")
        dpo_data = convert_to_dpo(input_path, output_path=dpo_path)
        all_dpo.extend(dpo_data)

        stats[split] = {
            "sft_samples": len(sft_data),
            "dpo_pairs": len(dpo_data),
        }

    # 合并训练集
    if len(split_names) > 1:
        # 合并train + valid作为训练集
        combined_sft = []
        combined_dpo = []
        for split in split_names:
            sft_file = os.path.join(output_dir, f"{split}_sft.json")
            dpo_file = os.path.join(output_dir, f"{split}_dpo.json")
            if os.path.exists(sft_file):
                with open(sft_file, "r", encoding="utf-8") as f:
                    combined_sft.extend(json.load(f))
            if os.path.exists(dpo_file):
                with open(dpo_file, "r", encoding="utf-8") as f:
                    combined_dpo.extend(json.load(f))

        DataPreprocessor.save_json(combined_sft, os.path.join(output_dir, "train_all_sft.json"))
        DataPreprocessor.save_json(combined_dpo, os.path.join(output_dir, "train_all_dpo.json"))
        stats["combined"] = {
            "sft_samples": len(combined_sft),
            "dpo_pairs": len(combined_dpo),
        }

    print(f"\n{'='*50}")
    print("转换统计")
    print(f"{'='*50}")
    print(json.dumps(stats, ensure_ascii=False, indent=2))

    return stats


def main():
    parser = argparse.ArgumentParser(description="ECD_sample数据集转换")
    parser.add_argument("--data_dir", type=str, default="./ECD_sample",
                        help="ECD_sample数据目录")
    parser.add_argument("--output_dir", type=str, default="./data/processed/ecd",
                        help="转换后输出目录")
    parser.add_argument("--splits", type=str, nargs="+", default=["train", "test", "valid"],
                        help="数据集分割名")
    args = parser.parse_args()

    convert_all(args.data_dir, args.output_dir, args.splits)


if __name__ == "__main__":
    main()