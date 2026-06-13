"""
评估指标模块: 客服问答准确率、流畅度、偏好胜率等核心指标计算
"""
import json
import re
from typing import Any, Dict, List, Optional, Tuple
from collections import Counter

import jieba

try:
    from rouge_score import rouge_scorer
    _ROUGE_AVAILABLE = True
except ImportError:
    _ROUGE_AVAILABLE = False


class EvalMetrics:
    """客服问答评估指标计算器"""

    def __init__(self):
        self.rouge_scorer = None
        if _ROUGE_AVAILABLE:
            self.rouge_scorer = rouge_scorer.RougeScorer(
                ["rouge1", "rouge2", "rougeL"], use_stemmer=False
            )

    def compute_rouge(self, prediction: str, reference: str) -> Dict[str, float]:
        """计算ROUGE分数"""
        if self.rouge_scorer is None:
            return {"rouge1_f": 0.0, "rouge2_f": 0.0, "rougeL_f": 0.0}
        scores = self.rouge_scorer.score(reference, prediction)
        return {
            "rouge1_f": scores["rouge1"].fmeasure,
            "rouge2_f": scores["rouge2"].fmeasure,
            "rougeL_f": scores["rougeL"].fmeasure,
        }

    def compute_fluency(self, text: str) -> float:
        """
        计算文本流畅度 (1-5分)
        基于: 句子长度合理性、标点正确性、重复度
        """
        if not text or len(text) < 5:
            return 1.0

        score = 3.0  # 基础分

        # 长度合理性 (30-120字为最佳)
        length = len(text)
        if 30 <= length <= 120:
            score += 1.0
        elif 20 <= length < 30 or 120 < length <= 150:
            score += 0.5

        # 标点规范
        punctuation_count = len(re.findall(r'[，。！？、；：""''（）]', text))
        if punctuation_count >= 2:
            score += 0.5

        # 重复度检测
        words = list(jieba.cut(text))
        if len(words) > 0:
            word_counter = Counter(words)
            repetition_ratio = max(word_counter.values()) / len(words) if words else 0
            if repetition_ratio < 0.3:
                score += 0.5
            elif repetition_ratio > 0.5:
                score -= 0.5

        return max(1.0, min(5.0, score))

    def detect_repetition(self, text: str) -> float:
        """检测复读机现象 (重复话术概率)"""
        if not text or len(text) < 10:
            return 0.0

        # 检测重复短语
        words = list(jieba.cut(text))
        if len(words) < 5:
            return 0.0

        # 滑动窗口检测重复2-gram
        bigrams = ["".join(words[i:i+2]) for i in range(len(words)-1)]
        if len(bigrams) == 0:
            return 0.0

        counter = Counter(bigrams)
        max_repeat = max(counter.values())
        repetition_rate = max_repeat / len(bigrams) if bigrams else 0

        return min(1.0, repetition_rate * 3)

    def detect_irrelevant(self, question: str, answer: str) -> float:
        """检测答非所问概率 (基于关键词重叠)"""
        if not question or not answer:
            return 1.0

        q_words = set(jieba.cut(question))
        a_words = set(jieba.cut(answer))

        if len(q_words) == 0:
            return 0.5

        # 关键词重叠率
        overlap = q_words & a_words
        overlap_ratio = len(overlap) / len(q_words)

        # 低重叠 = 高答非所问概率
        irrelevant_score = 1.0 - overlap_ratio
        return min(1.0, max(0.0, irrelevant_score))

    def compute_politeness(self, text: str) -> float:
        """计算话术礼貌度 (1-5分)"""
        polite_words = [
            "您", "请", "谢谢", "抱歉", "理解", "耐心",
            "感谢", "麻烦", "不便", "谅解", "协助", "尽快",
            "我们会", "为您", "帮您", "建议您"
        ]
        score = 2.0
        for word in polite_words:
            if word in text:
                score += 0.2
        return min(5.0, score)

    def compute_completeness(self, text: str) -> float:
        """评估问题解决完整性 (0-1)"""
        if not text or len(text) < 20:
            return 0.0

        completeness_indicators = [
            r"步骤", r"操作", r"方案", r"建议", r"联系",
            r"处理", r"解决", r"核实", r"确认", r"提交",
            r"申请", r"退款", r"退货", r"补偿", r"优惠券",
        ]
        score = 0.0
        for pattern in completeness_indicators:
            if re.search(pattern, text):
                score += 0.1
        return min(1.0, score)


def evaluate_single(
    question: str,
    answer: str,
    reference: Optional[str] = None,
    metrics: Optional[EvalMetrics] = None,
) -> Dict[str, float]:
    """单条评估"""
    if metrics is None:
        metrics = EvalMetrics()

    result = {
        "fluency": metrics.compute_fluency(answer),
        "repetition_rate": metrics.detect_repetition(answer),
        "irrelevant_rate": metrics.detect_irrelevant(question, answer),
        "politeness": metrics.compute_politeness(answer),
        "completeness": metrics.compute_completeness(answer),
    }

    if reference:
        rouge_scores = metrics.compute_rouge(answer, reference)
        result.update(rouge_scores)

    return result


def evaluate_batch(
    samples: List[Dict[str, str]],
    metrics: Optional[EvalMetrics] = None,
) -> Dict[str, Any]:
    """批量评估"""
    if metrics is None:
        metrics = EvalMetrics()

    all_results = []
    for sample in samples:
        question = sample.get("question") or sample.get("instruction", "")
        answer = sample.get("answer") or sample.get("output", "")
        reference = sample.get("reference", None)

        result = evaluate_single(question, answer, reference, metrics)
        all_results.append(result)

    # 聚合统计
    if not all_results:
        return {}

    agg = {}
    for key in all_results[0].keys():
        values = [r[key] for r in all_results]
        agg[key] = {
            "mean": sum(values) / len(values),
            "min": min(values),
            "max": max(values),
        }

    agg["total_samples"] = len(all_results)
    return agg


def compute_win_rate(
    model_a_answers: List[str],
    model_b_answers: List[str],
    questions: List[str],
) -> Dict[str, float]:
    """
    计算用户偏好胜率 (基于自动评估指标的近似)
    model_a vs model_b: 返回A胜率、B胜率、平局率
    """
    if len(model_a_answers) != len(model_b_answers):
        raise ValueError("两个模型的回答数量不一致")

    metrics = EvalMetrics()
    a_wins = 0
    b_wins = 0
    ties = 0

    for q, a, b in zip(questions, model_a_answers, model_b_answers):
        score_a = (
            metrics.compute_fluency(a) +
            metrics.compute_politeness(a) +
            metrics.compute_completeness(a) * 5 -
            metrics.detect_repetition(a) * 3 -
            metrics.detect_irrelevant(q, a) * 3
        )
        score_b = (
            metrics.compute_fluency(b) +
            metrics.compute_politeness(b) +
            metrics.compute_completeness(b) * 5 -
            metrics.detect_repetition(b) * 3 -
            metrics.detect_irrelevant(q, b) * 3
        )

        if abs(score_a - score_b) < 0.5:
            ties += 1
        elif score_a > score_b:
            a_wins += 1
        else:
            b_wins += 1

    total = len(questions)
    return {
        "model_a_win_rate": a_wins / total if total > 0 else 0,
        "model_b_win_rate": b_wins / total if total > 0 else 0,
        "tie_rate": ties / total if total > 0 else 0,
        "total_comparisons": total,
    }