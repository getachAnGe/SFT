"""
模型评估脚本: 批量评估模型在测试集上的表现
用法:
  python scripts/evaluation/evaluate_model.py --model_path ./checkpoints/sft/best --test_data ./data/test/test_set.json
"""
import os
import sys
import json
import argparse
from pathlib import Path
from typing import Any, Dict, List

sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from src.utils.logger import setup_logger
from src.model.model_loader import load_peft_for_inference, clear_gpu_memory
from src.evaluation.metrics import EvalMetrics, evaluate_batch, evaluate_single
from src.evaluation.reporter import ExperimentReporter


def generate_response(model, tokenizer, instruction: str, input_text: str = "",
                      max_new_tokens: int = 256, temperature: float = 0.7) -> str:
    """使用模型生成回复"""
    from src.data.dataset import SFT_TEMPLATE, SYSTEM_PROMPT

    prompt = SFT_TEMPLATE.format(
        system=SYSTEM_PROMPT,
        instruction=instruction,
        input_text=input_text,
        output=""
    ).rstrip()  # 去掉output占位, 让模型生成

    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)

    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            do_sample=True,
            top_p=0.9,
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=tokenizer.eos_token_id,
        )

    response = tokenizer.decode(outputs[0][len(inputs["input_ids"][0]):], skip_special_tokens=True)
    return response.strip()


def evaluate_model(
    model_path: str,
    base_model_path: str,
    test_data_path: str,
    output_path: str = None,
    compare_model_path: str = None,
) -> Dict[str, Any]:
    """评估模型并生成报告"""
    log_dir = "./experiments/logs"
    logger = setup_logger("evaluation", log_dir)

    logger.info("=" * 60)
    logger.info(f"模型评估: {model_path}")
    logger.info(f"测试集: {test_data_path}")

    # 加载测试数据
    with open(test_data_path, "r", encoding="utf-8") as f:
        test_data = json.load(f)
    if isinstance(test_data, dict):
        test_data = [test_data]

    logger.info(f"测试样本数: {len(test_data)}")

    # 加载模型
    model, tokenizer = load_peft_for_inference(base_model_path, model_path)

    # 生成回答并评估
    metrics = EvalMetrics()
    all_results = []

    for i, sample in enumerate(test_data):
        question = sample.get("instruction") or sample.get("question", "")
        input_text = sample.get("input", "")
        reference = sample.get("output") or sample.get("reference", "")

        answer = generate_response(model, tokenizer, question, input_text)
        result = evaluate_single(question, answer, reference, metrics)
        result["question"] = question
        result["answer"] = answer
        result["reference"] = reference
        all_results.append(result)

        if (i + 1) % 50 == 0:
            logger.info(f"  已评估 {i+1}/{len(test_data)}")

    # 聚合统计
    agg = evaluate_batch([
        {"question": r["question"], "answer": r["answer"], "reference": r["reference"]}
        for r in all_results
    ])

    logger.info("\n评估结果:")
    for key, value in agg.items():
        if isinstance(value, dict) and "mean" in value:
            logger.info(f"  {key}: {value['mean']:.4f}")

    # 对比评估 (如果有对比模型)
    compare_results = None
    if compare_model_path and os.path.exists(compare_model_path):
        logger.info(f"\n对比模型: {compare_model_path}")
        compare_model, _ = load_peft_for_inference(base_model_path, compare_model_path)
        compare_answers = []
        for sample in test_data:
            question = sample.get("instruction") or sample.get("question", "")
            input_text = sample.get("input", "")
            answer = generate_response(compare_model, tokenizer, question, input_text)
            compare_answers.append(answer)

        from src.evaluation.metrics import compute_win_rate
        model_answers = [r["answer"] for r in all_results]
        questions = [r["question"] for r in all_results]
        win_rate = compute_win_rate(model_answers, compare_answers, questions)
        compare_results = win_rate
        logger.info(f"  Win Rate: {win_rate}")

    clear_gpu_memory()

    # 保存结果
    report = {
        "model_path": model_path,
        "test_data_path": test_data_path,
        "num_samples": len(test_data),
        "aggregated_metrics": agg,
        "detailed_results": all_results[:20],  # 保存前20条详细结果
        "win_rate": compare_results,
    }

    if output_path:
        ExperimentReporter.save_report(report, output_path)
        logger.info(f"\n评估报告已保存至: {output_path}")

    return report


def main():
    import torch

    parser = argparse.ArgumentParser(description="模型评估脚本")
    parser.add_argument("--model_path", type=str, required=True, help="模型路径")
    parser.add_argument("--base_model", type=str, default="Qwen/Qwen2.5-7B-Instruct",
                        help="基座模型路径")
    parser.add_argument("--test_data", type=str, default="./data/test/test_set_500.json",
                        help="测试数据路径")
    parser.add_argument("--output", type=str, default="./experiments/results/eval_report.json",
                        help="输出报告路径")
    parser.add_argument("--compare_model", type=str, default=None,
                        help="对比模型路径 (用于计算胜率)")
    args = parser.parse_args()

    evaluate_model(
        model_path=args.model_path,
        base_model_path=args.base_model,
        test_data_path=args.test_data,
        output_path=args.output,
        compare_model_path=args.compare_model,
    )


if __name__ == "__main__":
    import torch
    main()