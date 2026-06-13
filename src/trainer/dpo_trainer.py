"""
DPO训练器: 基于TRL DPOTrainer, 偏好对齐训练
"""
import os
import json
import time
from typing import Any, Dict, List, Optional

import torch
from transformers import TrainingArguments, PreTrainedTokenizer
from trl import DPOTrainer, DPOConfig
from datasets import Dataset as HFDataset
from peft import PeftModel

from ..utils.logger import setup_logger
from ..data.dataset import DPODataset


class DPOTrainerWrapper:
    """DPO偏好对齐训练器封装"""

    def __init__(
        self,
        model: PeftModel,
        tokenizer: PreTrainedTokenizer,
        training_args: TrainingArguments,
        beta: float = 0.1,
        max_length: int = 1024,
        max_prompt_length: int = 512,
        loss_type: str = "sigmoid",
        log_dir: str = "./experiments/logs",
    ):
        self.model = model
        self.tokenizer = tokenizer
        self.training_args = training_args
        self.beta = beta
        self.max_length = max_length
        self.max_prompt_length = max_prompt_length
        self.loss_type = loss_type
        self.logger = setup_logger("dpo_trainer", log_dir)
        self.trainer: Optional[DPOTrainer] = None

    def train(
        self,
        train_data_path: str,
        eval_data_path: Optional[str] = None,
    ) -> Dict[str, Any]:
        """执行DPO对齐训练"""
        self.logger.info("=" * 60)
        self.logger.info("开始DPO偏好对齐训练")
        self.logger.info(f"训练数据: {train_data_path}")
        self.logger.info(f"Beta: {self.beta}, Loss: {self.loss_type}")

        # 加载数据
        train_ds = DPODataset(train_data_path, self.max_length, self.max_prompt_length)
        train_samples = [dict(s) for s in train_ds]  # prompt, chosen, rejected
        hf_train = HFDataset.from_list(train_samples)

        self.logger.info(f"训练样本数: {len(hf_train)}")

        eval_dataset = None
        if eval_data_path:
            eval_ds = DPODataset(eval_data_path, self.max_length, self.max_prompt_length)
            eval_samples = [dict(s) for s in eval_ds]
            eval_dataset = HFDataset.from_list(eval_samples)
            self.logger.info(f"验证样本数: {len(eval_dataset)}")

        # DPO训练器
        self.trainer = DPOTrainer(
            model=self.model,
            args=self.training_args,
            beta=self.beta,
            train_dataset=hf_train,
            eval_dataset=eval_dataset,
            tokenizer=self.tokenizer,
            max_length=self.max_length,
            max_prompt_length=self.max_prompt_length,
            loss_type=self.loss_type,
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
            "beta": self.beta,
            "loss_type": self.loss_type,
        }

        if hasattr(train_result, "metrics"):
            metrics.update(train_result.metrics)

        result_path = os.path.join(self.training_args.output_dir, "train_results.json")
        with open(result_path, "w", encoding="utf-8") as f:
            json.dump(metrics, f, ensure_ascii=False, indent=2, default=str)

        self.logger.info(f"训练完成! 耗时: {train_time_minutes:.2f}分钟")
        self.logger.info(f"模型保存至: {self.training_args.output_dir}")
        self.logger.info("=" * 60)

        return metrics

    def get_gpu_memory_usage(self) -> Dict[str, float]:
        if not torch.cuda.is_available():
            return {"gpu_memory_allocated_gb": 0, "gpu_memory_reserved_gb": 0}
        return {
            "gpu_memory_allocated_gb": torch.cuda.memory_allocated() / 1024**3,
            "gpu_memory_reserved_gb": torch.cuda.memory_reserved() / 1024**3,
        }