"""
generator.py
============
生成模块：给定 Query 和检索上下文，用 Qwen3-4B 生成答案。
"""

from __future__ import annotations

import logging

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

logger = logging.getLogger(__name__)

_SYSTEM_PROMPT = (
    "You are a helpful assistant. "
    "Answer the question based on the provided context. "
    "Be concise and factual."
)

_USER_TEMPLATE = (
    "Context:\n{context}\n\n"
    "Question: {question}\n\n"
    "Answer:"
)


class Generator:
    """
    答案生成器，基于 Qwen3-4B（或其他因果语言模型）。

    Args:
        config: generator 配置块，包含 model / max_new_tokens / temperature
    """

    def __init__(self, config: dict):
        self.max_new_tokens = config.get("max_new_tokens", 50)
        self.temperature    = config.get("temperature", 0.0)

        model_name = config.get("model", "Qwen/Qwen3-4B")
        self.device = "cuda" if torch.cuda.is_available() else "cpu"

        logger.info(f"[Generator] Loading model: {model_name}")
        self.tokenizer = AutoTokenizer.from_pretrained(
            model_name, trust_remote_code=True
        )
        self.model = AutoModelForCausalLM.from_pretrained(
            model_name,
            trust_remote_code=True,
            torch_dtype=torch.float16 if self.device == "cuda" else torch.float32,
        ).to(self.device).eval()
        logger.info("[Generator] Model loaded.")

    def generate(self, question: str, context: str) -> str:
        """
        给定问题和上下文，生成答案。

        Args:
            question: 原始查询字符串
            context:  选定的上下文块（用 "\\n\\n" 拼接）

        Returns:
            生成的答案字符串（已 strip）
        """
        prompt = self._build_prompt(question, context)
        inputs = self.tokenizer(
            prompt,
            return_tensors="pt",
            truncation=True,
            max_length=2048,
        ).to(self.device)

        do_sample = self.temperature > 0.0
        gen_kwargs = dict(
            max_new_tokens=self.max_new_tokens,
            do_sample=do_sample,
            pad_token_id=self.tokenizer.eos_token_id,
        )
        if do_sample:
            gen_kwargs["temperature"] = self.temperature

        with torch.no_grad():
            outputs = self.model.generate(**inputs, **gen_kwargs)

        # 只解码新生成的 token
        new_tokens = outputs[0][inputs["input_ids"].shape[1]:]
        answer = self.tokenizer.decode(new_tokens, skip_special_tokens=True)
        return answer.strip()

    def _build_prompt(self, question: str, context: str) -> str:
        """构建推理 prompt（支持 chat-style 和 completion-style）。"""
        user_text = _USER_TEMPLATE.format(context=context, question=question)

        # 如果 tokenizer 支持 chat template，优先使用
        if hasattr(self.tokenizer, "apply_chat_template"):
            try:
                messages = [
                    {"role": "system", "content": _SYSTEM_PROMPT},
                    {"role": "user",   "content": user_text},
                ]
                return self.tokenizer.apply_chat_template(
                    messages,
                    tokenize=False,
                    add_generation_prompt=True,
                )
            except Exception:
                pass

        # 退化为简单 completion prompt
        return f"{_SYSTEM_PROMPT}\n\n{user_text}"
