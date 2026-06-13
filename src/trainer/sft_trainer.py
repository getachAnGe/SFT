"""
SFT训练器: 基于TRL SFTTrainer, 封装LoRA/QLoRA微调流程
"""
import os
import json
import time
from typing import Any, Dict, Optional

import torch
from transformers import (
    TrainingArguments,
    PreTrainedTokenizer,
    DataCollatorForSeq2Seq,
)
from trl import SFTTrainer, DataCollatorForCompletionOnlyLM
from datasets import Dataset as HFDataset
from peft import PeftModel

from ..utils.logger import setup_logger
from ..data.dataset import SFTDataset, SFT_TEMPLATE, SYSTEM_PROMPT


class SFTTrainerWrapper:
    """SFT微调训练器封装, 支持FP16 LoRA和4bit QLoRA"""

    def __init__(
        self,
        model: PeftModel,
        tokenizer: PreTrainedTokenizer,
        training_args: TrainingArguments,
        max_seq_length: int = 1024,
        log_dir: str = "./experiments/logs",
    ):
        self.model = model
        self.tokenizer = tokenizer
        self.training_args = training_args
        self.max_seq_length = max_seq_length
        self.logger = setup_logger("sft_trainer", log_dir)
        self.trainer: Optional[SFTTrainer] = None

    def _format_sample(self, sample: Dict) -> str:
        """将样本格式化为训练文本"""
        return SFT_TEMPLATE.format(
            system=SYSTEM_PROMPT,
            instruction=sample["instruction"],
            input_text=sample.get("input", ""),
            output=sample["output"]
        )

    def train(
        self,
        train_data_path: str,
        eval_data_path: Optional[str] = None,
    ) -> Dict[str, Any]:
        """执行SFT训练"""
        self.logger.info("=" * 60)
        self.logger.info("开始SFT监督微调训练")
        self.logger.info(f"训练数据: {train_data_path}")

        # 加载数据
        train_dataset = SFTDataset(train_data_path, self.max_seq_length)
        train_samples = train_dataset.get_formatted_samples()
        hf_train = HFDataset.from_list(train_samples)

        self.logger.info(f"训练样本数: {len(hf_train)}")

        eval_dataset = None
        if eval_data_path:
            eval_ds = SFTDataset(eval_data_path, self.max_seq_length)
            eval_samples = eval_ds.get_formatted_samples()
            eval_dataset = HFDataset.from_list(eval_samples)
            self.logger.info(f"验证样本数: {len(eval_dataset)}")

        # SFT训练器
        self.trainer = SFTTrainer(
            model=self.model,
            args=self.training_args,
            train_dataset=hf_train,
            eval_dataset=eval_dataset,
            tokenizer=self.tokenizer,
            max_seq_length=self.max_seq_length,
            dataset_text_field="text",
            packing=False,  # 关闭packing, 避免跨样本注意力
        )

        # 训练
        self.logger.info("开始训练...")
        start_time = time.time()
        train_result = self.trainer.train()
        end_time = time.time()

        train_time_minutes = (end_time - start_time) / 60.0

        # 保存模型
        self.logger.info("保存模型...")
        self.trainer.save_model()
        self.tokenizer.save_pretrained(self.training_args.output_dir)

        # 记录指标
        metrics = {
            "train_runtime_minutes": train_time_minutes,
            "train_samples_per_second": train_result.metrics.get("train_samples_per_second", 0),
            "train_loss": train_result.metrics.get("train_loss", 0),
            "epoch": train_result.metrics.get("epoch", 0),
        }

        if hasattr(train_result, "metrics"):
            metrics.update(train_result.metrics)

        # 保存训练结果
        result_path = os.path.join(self.training_args.output_dir, "train_results.json")
        with open(result_path, "w", encoding="utf-8") as f:
            json.dump(metrics, f, ensure_ascii=False, indent=2, default=str)

        self.logger.info(f"训练完成! 耗时: {train_time_minutes:.2f}分钟")
        self.logger.info(f"模型保存至: {self.training_args.output_dir}")
        self.logger.info("=" * 60)

        return metrics

    def get_gpu_memory_usage(self) -> Dict[str, float]:
        """获取GPU显存使用情况"""
        if not torch.cuda.is_available():
            return {"gpu_memory_allocated_gb": 0, "gpu_memory_reserved_gb": 0}
        return {
            "gpu_memory_allocated_gb": torch.cuda.memory_allocated() / 1024**3,
            "gpu_memory_reserved_gb": torch.cuda.memory_reserved() / 1024**3,
        }


def create_training_args(
    output_dir: str,
    num_train_epochs: int = 3,
    per_device_train_batch_size: int = 4,
    per_device_eval_batch_size: int = 4,
    gradient_accumulation_steps: int = 4,
    learning_rate: float = 2.0e-4,
    warmup_ratio: float = 0.03,
    lr_scheduler_type: str = "cosine",
    logging_steps: int = 10,
    save_steps: int = 200,
    eval_steps: int = 200,
    save_total_limit: int = 3,
    fp16: bool = True,
    bf16: bool = False,
    gradient_checkpointing: bool = True,
    optim: str = "adamw_torch",
    weight_decay: float = 0.01,
    max_grad_norm: float = 1.0,
    dataloader_num_workers: int = 4,
    remove_unused_columns: bool = False,
    report_to: str = "tensorboard",
    seed: int = 42,
    **kwargs,
) -> TrainingArguments:
    """创建标准TrainingArguments"""
    return TrainingArguments(
        output_dir=output_dir,
        num_train_epochs=num_train_epochs,
        per_device_train_batch_size=per_device_train_batch_size,
        per_device_eval_batch_size=per_device_eval_batch_size,
        gradient_accumulation_steps=gradient_accumulation_steps,
        learning_rate=learning_rate,
        warmup_ratio=warmup_ratio,
        lr_scheduler_type=lr_scheduler_type,
        logging_steps=logging_steps,
        save_steps=save_steps,
        eval_steps=eval_steps,
        save_total_limit=save_total_limit,
        evaluation_strategy="steps" if eval_steps else "no",
        fp16=fp16,
        bf16=bf16,
        gradient_checkpointing=gradient_checkpointing,
        optim=optim,
        weight_decay=weight_decay,
        max_grad_norm=max_grad_norm,
        dataloader_num_workers=dataloader_num_workers,
        remove_unused_columns=remove_unused_columns,
        report_to=report_to.split(",") if "," in report_to else [report_to],
        seed=seed,
        **kwargs,
    )