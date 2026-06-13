"""
SFT监督微调训练脚本 (LoRA/QLoRA)
用法:
  python scripts/training/train_sft.py                              # 默认配置
  python scripts/training/train_sft.py --config configs/default_config.yaml
  python scripts/training/train_sft.py --qlora                      # 4bit QLoRA
  python scripts/training/train_sft.py --rank 64 --output_dir ./output/rank_64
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
    create_bnb_config,
    create_lora_config,
    load_model_with_lora,
    print_trainable_parameters,
    clear_gpu_memory,
)
from src.trainer.sft_trainer import SFTTrainerWrapper, create_training_args


def parse_args():
    parser = argparse.ArgumentParser(description="SFT监督微调训练")
    parser.add_argument("--config", type=str, default="./configs/default_config.yaml",
                        help="配置文件路径")
    parser.add_argument("--qlora", action="store_true", help="启用4bit QLoRA量化")
    parser.add_argument("--rank", type=int, default=None, help="LoRA rank (覆盖配置文件)")
    parser.add_argument("--target_modules", type=str, nargs="+", default=None,
                        help="LoRA目标层 (覆盖配置文件)")
    parser.add_argument("--output_dir", type=str, default=None, help="输出目录")
    parser.add_argument("--train_data", type=str, default=None, help="训练数据路径")
    parser.add_argument("--eval_data", type=str, default=None, help="验证数据路径")
    parser.add_argument("--epochs", type=int, default=None, help="训练轮数")
    parser.add_argument("--lr", type=float, default=None, help="学习率")
    parser.add_argument("--seed", type=int, default=42, help="随机种子")
    return parser.parse_args()


def main():
    args = parse_args()
    cfg = load_config(args.config)

    # 参数覆盖
    use_qlora = args.qlora or cfg.get("qlora.enabled", False)
    lora_r = args.rank or cfg.get("lora.r", 16)
    target_modules = args.target_modules or cfg.get("lora.target_modules", ["q_proj", "v_proj"])
    output_dir = args.output_dir or cfg.get("training.output_dir", "./experiments/checkpoints/sft")
    train_data = args.train_data or cfg.get("data.sft_train_path", "./data/processed/sft/train_sft_5800.json")
    eval_data = args.eval_data or cfg.get("data.sft_eval_path", "./data/processed/sft/eval_sft_500.json")
    epochs = args.epochs or cfg.get("training.num_train_epochs", 3)
    lr = args.lr or cfg.get("training.learning_rate", 2.0e-4)
    seed = args.seed

    logger = setup_logger("sft_training")

    # 打印配置
    logger.info("=" * 60)
    logger.info("SFT监督微调训练配置")
    logger.info(f"  基座模型: {cfg.get('model.name_or_path')}")
    logger.info(f"  LoRA rank: {lora_r}")
    logger.info(f"  Target modules: {target_modules}")
    logger.info(f"  QLoRA: {use_qlora}")
    logger.info(f"  训练轮数: {epochs}")
    logger.info(f"  学习率: {lr}")
    logger.info(f"  输出目录: {output_dir}")
    logger.info(f"  训练数据: {train_data}")
    logger.info("=" * 60)

    # 量化配置
    bnb_config = None
    if use_qlora:
        bnb_config = create_bnb_config(
            compute_dtype=cfg.get("qlora.bnb_4bit_compute_dtype", "float16"),
            quant_type=cfg.get("qlora.bnb_4bit_quant_type", "nf4"),
            use_double_quant=cfg.get("qlora.bnb_4bit_use_double_quant", True),
        )
        logger.info("  使用4bit QLoRA量化")

    # LoRA配置
    lora_config = create_lora_config(
        r=lora_r,
        lora_alpha=lora_r * 2,
        lora_dropout=cfg.get("lora.lora_dropout", 0.05),
        target_modules=target_modules,
    )

    # 加载模型
    logger.info("加载模型...")
    model, tokenizer = load_model_with_lora(
        model_path=cfg.get("model.name_or_path"),
        lora_config=lora_config,
        use_qlora=use_qlora,
        bnb_config=bnb_config,
    )

    print_trainable_parameters(model)

    # 训练参数
    training_args = create_training_args(
        output_dir=output_dir,
        num_train_epochs=epochs,
        per_device_train_batch_size=cfg.get("training.per_device_train_batch_size", 4),
        per_device_eval_batch_size=cfg.get("training.per_device_eval_batch_size", 4),
        gradient_accumulation_steps=cfg.get("training.gradient_accumulation_steps", 4),
        learning_rate=lr,
        warmup_ratio=cfg.get("training.warmup_ratio", 0.03),
        lr_scheduler_type=cfg.get("training.lr_scheduler_type", "cosine"),
        logging_steps=cfg.get("training.logging_steps", 10),
        save_steps=cfg.get("training.save_steps", 200),
        eval_steps=cfg.get("training.eval_steps", 200),
        save_total_limit=cfg.get("training.save_total_limit", 3),
        fp16=cfg.get("training.fp16", True),
        bf16=cfg.get("training.bf16", False),
        gradient_checkpointing=cfg.get("training.gradient_checkpointing", True),
        optim=cfg.get("training.optim", "adamw_torch"),
        weight_decay=cfg.get("training.weight_decay", 0.01),
        max_grad_norm=cfg.get("training.max_grad_norm", 1.0),
        dataloader_num_workers=cfg.get("training.dataloader_num_workers", 4),
        remove_unused_columns=cfg.get("training.remove_unused_columns", False),
        report_to=cfg.get("training.report_to", "tensorboard"),
        seed=seed,
    )

    # 训练
    trainer = SFTTrainerWrapper(
        model=model,
        tokenizer=tokenizer,
        training_args=training_args,
        max_seq_length=cfg.get("data.max_seq_length", 1024),
    )

    gpu_mem_before = trainer.get_gpu_memory_usage()
    results = trainer.train(train_data, eval_data)
    gpu_mem_after = trainer.get_gpu_memory_usage()

    # 保存完整实验配置
    experiment_config = {
        "model": cfg.get("model.name_or_path"),
        "lora_r": lora_r,
        "target_modules": target_modules,
        "qlora": use_qlora,
        "epochs": epochs,
        "learning_rate": lr,
        "gpu_memory": {
            "before_training": gpu_mem_before,
            "after_training": gpu_mem_after,
        },
        "training_results": results,
    }

    config_path = os.path.join(output_dir, "experiment_config.json")
    with open(config_path, "w", encoding="utf-8") as f:
        json.dump(experiment_config, f, ensure_ascii=False, indent=2, default=str)

    logger.info(f"实验配置已保存至: {config_path}")
    clear_gpu_memory()


if __name__ == "__main__":
    main()