"""
模型加载模块: Qwen3-8B基座模型加载、LoRA配置、QLoRA 4bit量化配置
"""
import os
import gc
from typing import Any, Dict, Optional, Tuple

import torch
import torch.nn as nn
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    PreTrainedModel,
    PreTrainedTokenizer,
    PreTrainedTokenizerFast,
)
from peft import (
    LoraConfig,
    PeftModel,
    TaskType,
    get_peft_model,
    prepare_model_for_kbit_training,
)


def create_bnb_config(compute_dtype: str = "float16",
                      quant_type: str = "nf4",
                      use_double_quant: bool = True) -> BitsAndBytesConfig:
    """创建4bit量化配置 (QLoRA)"""
    return BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_compute_dtype=getattr(torch, compute_dtype),
        bnb_4bit_quant_type=quant_type,
        bnb_4bit_use_double_quant=use_double_quant,
    )


def load_tokenizer(model_path: str,
                   trust_remote_code: bool = True,
                   use_fast: bool = True) -> PreTrainedTokenizer:
    """加载tokenizer, 自动配置pad_token和chat_template"""
    tokenizer = AutoTokenizer.from_pretrained(
        model_path,
        trust_remote_code=trust_remote_code,
        use_fast=use_fast,
    )

    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
        tokenizer.pad_token_id = tokenizer.eos_token_id

    return tokenizer


def load_base_model(
    model_path: str,
    use_qlora: bool = False,
    bnb_config: Optional[BitsAndBytesConfig] = None,
    trust_remote_code: bool = True,
    use_flash_attention_2: bool = True,
    device_map: Optional[str] = "auto",
) -> PreTrainedModel:
    """加载Qwen3-8B基座模型, 支持FP16和4bit量化"""

    model_kwargs: Dict[str, Any] = {
        "trust_remote_code": trust_remote_code,
        "device_map": device_map,
    }

    if use_flash_attention_2:
        try:
            model_kwargs["use_flash_attention_2"] = True
        except Exception:
            pass  # 降级不使用flash attention

    if use_qlora and bnb_config is not None:
        model_kwargs["quantization_config"] = bnb_config
    else:
        model_kwargs["torch_dtype"] = torch.float16

    model = AutoModelForCausalLM.from_pretrained(model_path, **model_kwargs)
    model.config.use_cache = False

    if use_qlora:
        model = prepare_model_for_kbit_training(model)

    return model


def create_lora_config(
    r: int = 16,
    lora_alpha: int = 32,
    lora_dropout: float = 0.05,
    target_modules: Optional[list] = None,
) -> LoraConfig:
    """创建LoRA配置"""
    if target_modules is None:
        target_modules = ["q_proj", "v_proj"]

    return LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=r,
        lora_alpha=lora_alpha,
        lora_dropout=lora_dropout,
        target_modules=target_modules,
    )


def apply_lora(model: PreTrainedModel, lora_config: LoraConfig) -> PeftModel:
    """将LoRA适配器注入基座模型"""
    return get_peft_model(model, lora_config)


def load_model_with_lora(
    model_path: str,
    lora_config: LoraConfig,
    use_qlora: bool = False,
    bnb_config: Optional[BitsAndBytesConfig] = None,
    tokenizer_path: Optional[str] = None,
) -> Tuple[PeftModel, PreTrainedTokenizer]:
    """一键加载: 基座模型 + LoRA + Tokenizer"""

    model = load_base_model(
        model_path=model_path,
        use_qlora=use_qlora,
        bnb_config=bnb_config,
    )

    model = apply_lora(model, lora_config)
    model.enable_input_require_grads()

    tokenizer_path = tokenizer_path or model_path
    tokenizer = load_tokenizer(tokenizer_path)

    return model, tokenizer


def load_peft_for_inference(
    base_model_path: str,
    adapter_path: str,
    trust_remote_code: bool = True,
) -> Tuple[PeftModel, PreTrainedTokenizer]:
    """加载已训练的LoRA模型用于推理"""
    tokenizer = load_tokenizer(base_model_path, trust_remote_code)

    base_model = AutoModelForCausalLM.from_pretrained(
        base_model_path,
        torch_dtype=torch.float16,
        device_map="auto",
        trust_remote_code=trust_remote_code,
    )

    model = PeftModel.from_pretrained(base_model, adapter_path)
    model.eval()

    return model, tokenizer


def print_trainable_parameters(model: nn.Module) -> Dict[str, float]:
    """打印可训练参数量统计"""
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    all_params = sum(p.numel() for p in model.parameters())
    ratio = 100 * trainable_params / all_params if all_params > 0 else 0
    stats = {
        "trainable_params": trainable_params,
        "all_params": all_params,
        "trainable_ratio": ratio,
    }
    print(f"可训练参数: {trainable_params:,} / {all_params:,} ({ratio:.2f}%)")
    return stats


def clear_gpu_memory():
    """清理GPU显存"""
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.synchronize()