"""
DPO偏好对齐训练脚本
用法:
  python scripts/training/train_dpo.py
  python scripts/training/train_dpo.py --sft_model ./checkpoints/sft/best --beta 0.1
  python scripts/training/train_dpo.py --beta 0.05 --output_dir ./output/dpo_beta_005
"""
import os
import sys
import argparse
import json
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from src.utils.logger import setup_logger
from src.utils.config_loader import load_config
from src.model.model_loader import (
    create_lora_config,
    load_peft_for_inference,
    clear_gpu_memory,
)
from src.trainer.sft_trainer import create_training_args
from src.trainer.dpo_trainer import DPOTrainerWrapper


def parse_args():
    parser = argparse.ArgumentParser(description="DPO偏好对齐训练")
    parser.add_argument("--config", type=str, default="./configs/dpo_config.yaml",
                        help="DPO配置文件路径")
    parser.add_argument("--sft_model", type=str, default=None,
                        help="SFT模型路径 (覆盖配置文件)")
    parser.add_argument("--beta", type=float, default=None,
                        help="DPO beta超参 (覆盖配置文件)")
    parser.add_argument("--output_dir", type=str, default=None,
                        help="输出目录")
    parser.add_argument("--train_data", type=str, default=None,
                        help="DPO训练数据路径")
    parser.add_argument("--eval_data", type=str, default=None,
                        help="DPO验证数据路径")
    parser.add_argument("--epochs", type=int, default=None,
                        help="训练轮数")
    parser.add_argument("--lr", type=float, default=None,
                        help="学习率")
    parser.add_argument("--seed", type=int, default=42,
                        help="随机种子")
    return parser.parse_args()


def main():
    args = parse_args()
    cfg = load_config(args.config)

    sft_model_path = args.sft_model or cfg.get("dpo.sft_model_path")
    beta = args.beta or cfg.get("dpo.beta", 0.1)
    output_dir = args.output_dir or cfg.get("dpo.output_dir", "./experiments/checkpoints/dpo")
    train_data = args.train_data or cfg.get("dpo_data.train_path")
    eval_data = args.eval_data or cfg.get("dpo_data.eval_path")
    epochs = args.epochs or cfg.get("dpo.num_train_epochs", 1)
    lr = args.lr or cfg.get("dpo.learning_rate", 5.0e-5)
    seed = args.seed

    logger = setup_logger("dpo_training")

    logger.info("=" * 60)
    logger.info("DPO偏好对齐训练配置")
    logger.info(f"  SFT模型路径: {sft_model_path}")
    logger.info(f"  Beta: {beta}")
    logger.info(f"  训练轮数: {epochs}")
    logger.info(f"  学习率: {lr}")
    logger.info(f"  输出目录: {output_dir}")
    logger.info(f"  训练数据: {train_data}")
    logger.info("=" * 60)

    # 加载SFT模型
    logger.info("加载SFT模型...")
    model, tokenizer = load_peft_for_inference(
        base_model_path=cfg.get("model.name_or_path", "Qwen/Qwen2.5-7B-Instruct"),
        adapter_path=sft_model_path,
    )

    # 训练参数
    training_args = create_training_args(
        output_dir=output_dir,
        num_train_epochs=epochs,
        per_device_train_batch_size=cfg.get("dpo.per_device_train_batch_size", 2),
        per_device_eval_batch_size=cfg.get("dpo.per_device_eval_batch_size", 2),
        gradient_accumulation_steps=cfg.get("dpo.gradient_accumulation_steps", 8),
        learning_rate=lr,
        warmup_ratio=cfg.get("dpo.warmup_ratio", 0.1),
        lr_scheduler_type=cfg.get("dpo.lr_scheduler_type", "cosine"),
        logging_steps=cfg.get("dpo.logging_steps", 10),
        save_steps=cfg.get("dpo.save_steps", 200),
        eval_steps=cfg.get("dpo.eval_steps", 100),
        save_total_limit=cfg.get("dpo.save_total_limit", 2),
        fp16=cfg.get("dpo.fp16", True),
        gradient_checkpointing=cfg.get("dpo.gradient_checkpointing", True),
        optim=cfg.get("dpo.optim", "adamw_torch"),
        weight_decay=cfg.get("dpo.weight_decay", 0.01),
        max_grad_norm=cfg.get("dpo.max_grad_norm", 1.0),
        remove_unused_columns=cfg.get("dpo.remove_unused_columns", False),
        seed=seed,
    )

    # DPO训练
    trainer = DPOTrainerWrapper(
        model=model,
        tokenizer=tokenizer,
        training_args=training_args,
        beta=beta,
        max_length=cfg.get("dpo.max_length", 1024),
        max_prompt_length=cfg.get("dpo.max_prompt_length", 512),
        loss_type=cfg.get("dpo.loss_type", "sigmoid"),
    )

    results = trainer.train(train_data, eval_data)

    # 保存实验配置
    experiment_config = {
        "sft_model_path": sft_model_path,
        "beta": beta,
        "epochs": epochs,
        "learning_rate": lr,
        "training_results": results,
    }

    config_path = os.path.join(output_dir, "experiment_config.json")
    with open(config_path, "w", encoding="utf-8") as f:
        json.dump(experiment_config, f, ensure_ascii=False, indent=2, default=str)

    logger.info(f"实验配置已保存至: {config_path}")
    clear_gpu_memory()


if __name__ == "__main__":
    main()