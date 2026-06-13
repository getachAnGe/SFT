"""
SFT/DPO数据集构建模块: 加载、预处理、格式化训练数据
"""
import json
import os
import re
from typing import Any, Dict, List, Optional, Tuple
from dataclasses import dataclass
from collections import Counter

import torch
from torch.utils.data import Dataset


# ==================== 提示词模板 ====================
SYSTEM_PROMPT = (
    "你是一个专业、耐心、有温度的电啇客服助手，你需要准确回答用户关于退换货、"
    "物流查询、商品咨询、售后投诉等问题。回答要求：政策准确、语气亲切、给出可执行方案。"
)

SFT_TEMPLATE = (
    "<|im_start|>system\n{system}<|im_end|>\n"
    "<|im_start|>user\n{instruction}\n补充信息：{input_text}<|im_end|>\n"
    "<|im_start|>assistant\n{output}<|im_end|>"
)

DPO_PROMPT_TEMPLATE = (
    "<|im_start|>system\n{system}<|im_end|>\n"
    "<|im_start|>user\n{prompt}<|im_end|>\n"
    "<|im_start|>assistant\n"
)


# ==================== SFT数据集 ====================
class SFTDataset(Dataset):
    """SFT监督微调数据集"""

    def __init__(self, data_path: str, max_length: int = 1024):
        self.max_length = max_length
        self.samples = self._load(data_path)

    def _load(self, data_path: str) -> List[Dict]:
        with open(data_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        if isinstance(data, dict):
            data = [data]
        return data

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Dict[str, str]:
        sample = self.samples[idx]
        return {
            "instruction": sample["instruction"],
            "input": sample.get("input", ""),
            "output": sample["output"]
        }

    def format_prompt(self, sample: Dict[str, str]) -> str:
        """将单条样本格式化为训练prompt"""
        return SFT_TEMPLATE.format(
            system=SYSTEM_PROMPT,
            instruction=sample["instruction"],
            input_text=sample.get("input", ""),
            output=sample["output"]
        )

    def get_formatted_samples(self) -> List[Dict[str, str]]:
        """获取所有格式化后的样本"""
        formatted = []
        for sample in self.samples:
            formatted.append({
                "text": self.format_prompt(sample)
            })
        return formatted


# ==================== DPO数据集 ====================
class DPODataset(Dataset):
    """DPO偏好对齐数据集"""

    def __init__(self, data_path: str, max_length: int = 1024, max_prompt_length: int = 512):
        self.max_length = max_length
        self.max_prompt_length = max_prompt_length
        self.samples = self._load(data_path)

    def _load(self, data_path: str) -> List[Dict]:
        with open(data_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        if isinstance(data, dict):
            data = [data]
        return data

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Dict[str, str]:
        sample = self.samples[idx]
        return {
            "prompt": sample["prompt"],
            "chosen": sample["chosen"],
            "rejected": sample["rejected"]
        }

    def format_prompt(self, prompt_text: str) -> str:
        """格式化prompt (不含回答)"""
        return DPO_PROMPT_TEMPLATE.format(
            system=SYSTEM_PROMPT,
            prompt=prompt_text
        )


# ==================== 数据预处理 ====================
class DataPreprocessor:
    """数据清洗与预处理 — 支持合成数据 & 真实电商对话数据"""

    @staticmethod
    def clean_sft_dataset(data: List[Dict]) -> Tuple[List[Dict], Dict[str, int]]:
        """
        SFT数据集清洗: 去重、去无效、去噪声
        返回: (清洗后数据, 清洗统计)
        """
        stats = {
            "original_count": len(data),
            "duplicate_removed": 0,
            "short_output_removed": 0,
            "invalid_removed": 0,
            "noise_removed": 0,
            "sensitive_removed": 0,
            "final_count": 0
        }

        cleaned = []
        seen_instructions = set()

        for item in data:
            instruction = item.get("instruction", "")
            output = item.get("output", "")

            # 1. 去重
            if instruction in seen_instructions:
                stats["duplicate_removed"] += 1
                continue
            seen_instructions.add(instruction)

            # 2. 去无效 (output<10字 或 instruction<5字)
            if len(output.strip()) < 10 or len(instruction.strip()) < 5:
                stats["short_output_removed"] += 1
                continue

            # 3. 敏感信息检测 (身份证、手机号、详细地址)
            if DataPreprocessor._has_sensitive_info(output) or DataPreprocessor._has_sensitive_info(instruction):
                stats["sensitive_removed"] += 1
                continue

            # 4. 去乱码和噪声
            if DataPreprocessor._is_noise(output) or DataPreprocessor._is_noise(instruction):
                stats["noise_removed"] += 1
                continue

            # 5. 基础政策校验
            if DataPreprocessor._has_policy_error(output):
                stats["invalid_removed"] += 1
                continue

            cleaned.append(item)

        stats["final_count"] = len(cleaned)
        return cleaned, stats

    @staticmethod
    def clean_ecd_dialogue(line: str) -> Optional[str]:
        """
        清洗单条ECD原始对话行(TSV格式)
        返回清洗后的行, 如果不合格则返回None
        """
        parts = line.strip().split("\t")
        if len(parts) < 3:
            return None  # 太短(<2轮对话)

        flag = parts[0]
        utterances = parts[1:]

        # 检查每轮对话不为空
        utterances = [u.strip() for u in utterances if u.strip()]
        if len(utterances) < 2:
            return None

        # 敏感信息检测 (手机号、地址)
        for utt in utterances:
            if DataPreprocessor._has_sensitive_info(utt):
                return None  # 整行丢弃 (或可替换为脱敏)

        # 预处理: 规范化中文间的空格 (去掉多余空格但保留标点间空格)
        utterances = [DataPreprocessor._normalize_spaces(u) for u in utterances]

        return "\t".join([flag] + utterances)

    @staticmethod
    def clean_ecd_sft_sample(sample: Dict) -> Optional[Dict]:
        """清洗单条ECD转换后的SFT样本"""
        instruction = sample.get("instruction", "")
        output = sample.get("output", "")

        # 短对话过滤 (比合成数据更宽松, ECD有较多短回复)
        if len(output.strip()) < 5 or len(instruction.strip()) < 5:
            return None

        # 敏感信息
        if DataPreprocessor._has_sensitive_info(output) or DataPreprocessor._has_sensitive_info(instruction):
            return None

        # 噪声
        if DataPreprocessor._is_noise(output):
            return None

        # 对话质量：instruction中包含的对话轮次<1轮(仅一轮)且回复过短
        turn_count = instruction.count("顾客:") + instruction.count("客服:")
        if turn_count <= 1 and len(output) < 10:
            return None

        return sample

    @staticmethod
    def filter_dpo_pair(pair: Dict, min_diversity: float = 0.3) -> Optional[Dict]:
        """
        DPO偏好对质量过滤
        min_diversity: chosen和rejected的最小差异度 (1 - 字符重叠率)
        重叠率>0.7(差异度<0.3)认为区分度不够, 丢弃
        """
        chosen = pair.get("chosen", "")
        rejected = pair.get("rejected", "")

        if len(chosen) < 10 or len(rejected) < 5:
            return None

        # 差异度检测
        chosen_chars = set(chosen)
        rejected_chars = set(rejected)
        union = chosen_chars | rejected_chars
        if union:
            overlap = len(chosen_chars & rejected_chars) / len(union)
            if overlap > (1 - min_diversity):  # 重叠过高
                return None

        # chosen 不能比 rejected 更差（长度检查——优质回复通常更完整）
        if len(chosen) < len(rejected) * 0.5:
            return None

        return pair

    @staticmethod
    def _has_sensitive_info(text: str) -> bool:
        """检测敏感信息: 手机号、身份证、邮箱、详细门牌地址"""
        # 手机号 (11位数字)
        if re.search(r'1[3-9]\d{9}', text):
            return True
        # 身份证号 (18位)
        if re.search(r'\d{17}[\dXx]', text):
            return True
        # 邮箱
        if re.search(r'[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}', text):
            return True
        # 详细地址 (路/号/小区+门牌)
        if re.search(r'(路\d+号|号楼|栋|单元|室$)', text):
            return True

        # ECD数据中的典型地址模式 (space-separated tokenized形式)
        addr_patterns = [
            r'路\s+\d+\s+号',
            r'\d+\s+号楼',
            r'\d+\s+栋',
            r'\d+\s+单元',
            r'\d+\s+室\s*$',
        ]
        if any(re.search(p, text) for p in addr_patterns):
            return True

        return False

    @staticmethod
    def _normalize_spaces(text: str) -> str:
        """规范化中文文本中的空格: 去掉中文字符之间多余空格"""
        # ECD数据是空格分词过的, 保留分词空格但合并多余空格
        text = re.sub(r'\s+', ' ', text)
        return text.strip()

    @staticmethod
    def _is_noise(text: str) -> bool:
        """检测是否为噪声文本"""
        chinese_chars = sum(1 for c in text if '\u4e00' <= c <= '\u9fff')
        if len(text) > 0 and chinese_chars / len(text) < 0.3:
            return True
        if len(set(text)) < len(text) * 0.2:
            return True
        return False

    @staticmethod
    def _has_policy_error(text: str) -> bool:
        """检测是否包含错误电商政策"""
        error_patterns = [
            "已拆封不能退货",
            "所有商品都不支持无理由退货",
            "物流超过7天不赔",
            "必须本人才可以签收",
        ]
        return any(pattern in text for pattern in error_patterns)

    @staticmethod
    def inject_noise_to_dpo(data: List[Dict], noise_ratio: float = 0.1) -> List[Dict]:
        """向DPO数据中注入噪声 (用于噪声消融实验)"""
        import random
        random.seed(42)

        noisy_data = []
        num_noise = int(len(data) * noise_ratio)

        for i, item in enumerate(data):
            if i < num_noise:
                noisy_data.append({
                    "prompt": item["prompt"],
                    "chosen": item["rejected"],
                    "rejected": item["chosen"]
                })
            else:
                noisy_data.append(dict(item))

        random.shuffle(noisy_data)
        return noisy_data

    @staticmethod
    def split_dataset(data: List[Dict], eval_ratio: float = 0.1) -> Tuple[List[Dict], List[Dict]]:
        """划分训练集/验证集"""
        import random
        random.seed(42)
        random.shuffle(data)
        split_idx = int(len(data) * (1 - eval_ratio))
        return data[:split_idx], data[split_idx:]

    @staticmethod
    def count_by_category(samples: List[Dict], category_keywords: Dict[str, List[str]] = None) -> Dict[str, int]:
        """按场景类别统计样本分布"""
        if category_keywords is None:
            category_keywords = {
                "退货退款": ["退", "退货", "退款", "换货", "不想要", "不合适"],
                "物流查询": ["快递", "物流", "包邮", "发货", "到货"],
                "商品咨询": ["尺寸", "颜色", "价格", "材质", "功能", "规格"],
                "售后投诉": ["投诉", "质量", "坏了", "破损", "差评", "态度"],
                "优惠活动": ["优惠", "优惠券", "折扣", "满减", "活动"],
                "其他": [],
            }

        counts = {k: 0 for k in category_keywords}
        for s in samples:
            text = s.get("instruction", "") + " " + s.get("output", "")
            matched = False
            for category, keywords in category_keywords.items():
                if category == "其他":
                    continue
                if any(kw in text for kw in keywords):
                    counts[category] += 1
                    matched = True
                    break
            if not matched:
                counts["其他"] += 1
        return counts

    @staticmethod
    def save_json(data: List[Dict], save_path: str) -> None:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        with open(save_path, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)