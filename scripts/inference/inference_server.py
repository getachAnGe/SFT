"""
电商客服模型推理部署服务 (FastAPI)
用法:
  python scripts/inference/inference_server.py --model_path ./checkpoints/sft/best --port 8000
"""
import os
import sys
import argparse
from pathlib import Path
from typing import Optional

sys.path.insert(0, str(Path(__file__).parent.parent.parent))

import torch
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
import uvicorn

from src.model.model_loader import load_peft_for_inference
from src.data.dataset import SFT_TEMPLATE, SYSTEM_PROMPT


# ==================== 请求/响应模型 ====================
class ChatRequest(BaseModel):
    question: str = Field(..., description="用户提问", min_length=1)
    context: str = Field(default="", description="补充上下文 (商品类型/订单状态)")
    max_new_tokens: int = Field(default=256, ge=32, le=1024)
    temperature: float = Field(default=0.7, ge=0.1, le=2.0)
    top_p: float = Field(default=0.9, ge=0.1, le=1.0)


class ChatResponse(BaseModel):
    answer: str
    model_path: str
    generation_time_ms: float


class HealthResponse(BaseModel):
    status: str
    model_loaded: bool
    gpu_available: bool


# ==================== 全局模型缓存 ====================
_model = None
_tokenizer = None
_model_path = None


def load_model(model_path: str, base_model_path: str):
    """加载模型到全局缓存"""
    global _model, _tokenizer, _model_path
    print(f"正在加载模型: {model_path}")
    _model, _tokenizer = load_peft_for_inference(base_model_path, model_path)
    _model_path = model_path
    print(f"模型加载完成!")


def generate_answer(question: str, context: str = "",
                    max_new_tokens: int = 256, temperature: float = 0.7,
                    top_p: float = 0.9) -> tuple:
    """生成回复, 返回 (answer, generation_time_ms)"""
    import time

    prompt = SFT_TEMPLATE.format(
        system=SYSTEM_PROMPT,
        instruction=question,
        input_text=context,
        output=""
    ).rstrip()

    inputs = _tokenizer(prompt, return_tensors="pt").to(_model.device)
    input_len = len(inputs["input_ids"][0])

    start = time.time()
    with torch.no_grad():
        outputs = _model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            do_sample=True if temperature > 0 else False,
            top_p=top_p,
            pad_token_id=_tokenizer.pad_token_id,
            eos_token_id=_tokenizer.eos_token_id,
            repetition_penalty=1.1,
        )
    elapsed = (time.time() - start) * 1000

    answer = _tokenizer.decode(
        outputs[0][input_len:],
        skip_special_tokens=True
    ).strip()

    return answer, elapsed


# ==================== FastAPI应用 ====================
app = FastAPI(
    title="电商客服大模型推理服务",
    description="基于Qwen3-8B + LoRA + DPO微调的电商智能客服问答系统",
    version="1.0.0",
)


@app.get("/health", response_model=HealthResponse)
async def health_check():
    return HealthResponse(
        status="ok",
        model_loaded=_model is not None,
        gpu_available=torch.cuda.is_available(),
    )


@app.post("/chat", response_model=ChatResponse)
async def chat(request: ChatRequest):
    if _model is None:
        raise HTTPException(status_code=503, detail="模型未加载")

    try:
        answer, elapsed = generate_answer(
            question=request.question,
            context=request.context,
            max_new_tokens=request.max_new_tokens,
            temperature=request.temperature,
            top_p=request.top_p,
        )
        return ChatResponse(
            answer=answer,
            model_path=_model_path or "",
            generation_time_ms=round(elapsed, 2),
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"生成失败: {str(e)}")


@app.post("/batch_chat")
async def batch_chat(requests: list[ChatRequest]):
    """批量推理"""
    if _model is None:
        raise HTTPException(status_code=503, detail="模型未加载")

    results = []
    for req in requests:
        try:
            answer, elapsed = generate_answer(
                question=req.question,
                context=req.context,
                max_new_tokens=req.max_new_tokens,
                temperature=req.temperature,
                top_p=req.top_p,
            )
            results.append({
                "question": req.question,
                "answer": answer,
                "generation_time_ms": round(elapsed, 2),
            })
        except Exception as e:
            results.append({
                "question": req.question,
                "error": str(e),
            })

    return {"results": results}


def main():
    parser = argparse.ArgumentParser(description="电商客服推理服务")
    parser.add_argument("--model_path", type=str, required=True, help="LoRA适配器路径")
    parser.add_argument("--base_model", type=str, default="Qwen/Qwen2.5-7B-Instruct",
                        help="基座模型路径")
    parser.add_argument("--host", type=str, default="0.0.0.0", help="服务地址")
    parser.add_argument("--port", type=int, default=8000, help="服务端口")
    args = parser.parse_args()

    load_model(args.model_path, args.base_model)
    print(f"启动推理服务: http://{args.host}:{args.port}")
    print(f"API文档: http://{args.host}:{args.port}/docs")
    uvicorn.run(app, host=args.host, port=args.port)


if __name__ == "__main__":
    main()