"""
kv_cache_scorer.py
==================
KV Cache 注意力权重基线打分器。

通过单次前向传播提取生成 token 对各 chunk 的平均注意力权重，
以此衡量 chunk 对 LLM 生成的贡献程度。

注意事项：
  - 这是事后评分（post-hoc）：需要所有 chunk 拼接后才能计算
  - 需要访问 LLM 的内部注意力权重，要求模型支持 output_attentions=True
  - 当前实现针对 HuggingFace transformers 格式模型
"""

from __future__ import annotations

import logging
from typing import List, Optional, Tuple

import numpy as np

logger = logging.getLogger(__name__)


class KVCacheScorer:
    """
    KV Cache 注意力权重打分器。

    Parameters
    ----------
    llm_model
        HuggingFace 模型对象（支持 output_attentions=True），
        例如 AutoModelForCausalLM 实例。
    tokenizer
        对应的 tokenizer。
    device : str
        计算设备，默认 "cpu"。
    aggregation : str
        注意力聚合方式：
        "mean"  — 所有层所有头的平均注意力
        "last"  — 最后一层的平均注意力
        "max"   — 所有层所有头的最大注意力
    """

    def __init__(
        self,
        llm_model=None,
        tokenizer=None,
        device: str = "cpu",
        aggregation: str = "mean",
    ):
        self.model = llm_model
        self.tokenizer = tokenizer
        self.device = device
        self.aggregation = aggregation

    # ─────────────────────────────────────────────────────────────────────────
    # 内部工具
    # ─────────────────────────────────────────────────────────────────────────

    def _build_prompt(
        self,
        query: str,
        chunks: List[str],
        prompt_template: str = "Context:\n{context}\n\nQuestion: {query}\n\nAnswer:",
    ) -> Tuple[str, List[Tuple[int, int]]]:
        """
        拼接所有 chunk 构造 prompt，并记录每个 chunk 的 token 区间。

        Returns
        -------
        (prompt_text, chunk_token_spans)
          chunk_token_spans: List[(start_token_idx, end_token_idx)]  每个 chunk 的 token 区间
        """
        context_parts = []
        chunk_texts = []
        for i, chunk in enumerate(chunks):
            chunk_texts.append(f"[{i+1}] {chunk}")
        context = "\n\n".join(chunk_texts)
        prompt = prompt_template.format(context=context, query=query)

        if self.tokenizer is None:
            return prompt, []

        # 定位每个 chunk 在 tokenized 序列中的位置
        full_ids = self.tokenizer.encode(prompt, add_special_tokens=True)
        spans = []
        for chunk_text in chunk_texts:
            chunk_ids = self.tokenizer.encode(
                f" {chunk_text}", add_special_tokens=False
            )
            # 滑动窗口查找子序列
            span = self._find_subseq(full_ids, chunk_ids)
            spans.append(span)

        return prompt, spans

    @staticmethod
    def _find_subseq(
        seq: List[int], subseq: List[int]
    ) -> Tuple[int, int]:
        """在 seq 中查找 subseq 的位置，返回 (start, end)；找不到返回 (-1, -1)"""
        n, m = len(seq), len(subseq)
        for i in range(n - m + 1):
            if seq[i:i+m] == subseq:
                return (i, i + m)
        return (-1, -1)

    # ─────────────────────────────────────────────────────────────────────────
    # 公开接口
    # ─────────────────────────────────────────────────────────────────────────

    def score_chunks(
        self,
        query: str,
        candidate_chunks: List[str],
        n_generate_tokens: int = 20,
    ) -> List[float]:
        """
        单次前向传播，提取生成 token 对各 chunk 的平均注意力权重。

        Parameters
        ----------
        query             : str
        candidate_chunks  : List[str]
        n_generate_tokens : int   生成的 token 数量（用于计算注意力）

        Returns
        -------
        List[float]  与 candidate_chunks 等长的注意力权重分数
        """
        if self.model is None or self.tokenizer is None:
            logger.warning("Model/tokenizer not provided. Returning uniform scores.")
            return [1.0 / len(candidate_chunks)] * len(candidate_chunks)

        try:
            return self._compute_attention_scores(
                query, candidate_chunks, n_generate_tokens
            )
        except Exception as e:
            logger.warning(f"KV Cache scoring failed: {e}. Returning uniform scores.")
            return [1.0 / len(candidate_chunks)] * len(candidate_chunks)

    def _compute_attention_scores(
        self,
        query: str,
        chunks: List[str],
        n_generate_tokens: int,
    ) -> List[float]:
        """实际注意力计算逻辑"""
        import torch

        prompt, spans = self._build_prompt(query, chunks)

        inputs = self.tokenizer(
            prompt, return_tensors="pt", truncation=True, max_length=2048
        ).to(self.device)

        input_len = inputs["input_ids"].shape[1]

        with torch.no_grad():
            outputs = self.model.generate(
                **inputs,
                max_new_tokens=n_generate_tokens,
                output_attentions=True,
                return_dict_in_generate=True,
                do_sample=False,
            )

        # attentions: tuple of (n_layers,) of (batch, n_heads, seq_len, seq_len)
        # 这里取生成步骤中每步的注意力
        all_attentions = outputs.attentions  # tuple of tuples

        if not all_attentions:
            return [1.0 / len(chunks)] * len(chunks)

        # 聚合所有生成步的注意力
        # 取每个生成 token 对 input tokens 的注意力
        attn_to_input = []
        for step_attns in all_attentions:
            # step_attns: tuple of n_layers tensors, each (1, n_heads, 1, seq_len_so_far)
            step_layer_attn = []
            for layer_attn in step_attns:
                # layer_attn: (1, n_heads, 1, seq_len)
                attn = layer_attn[0, :, 0, :input_len]  # (n_heads, input_len)
                step_layer_attn.append(attn.mean(dim=0).cpu().numpy())  # (input_len,)

            if self.aggregation == "last":
                step_attn = step_layer_attn[-1]
            elif self.aggregation == "max":
                step_attn = np.max(step_layer_attn, axis=0)
            else:  # mean
                step_attn = np.mean(step_layer_attn, axis=0)

            attn_to_input.append(step_attn)

        # 对所有生成步取平均 (input_len,)
        avg_attn = np.mean(attn_to_input, axis=0)

        # 按 span 聚合每个 chunk 的注意力
        scores = []
        for span in spans:
            if span == (-1, -1):
                scores.append(0.0)
            else:
                start, end = span
                end = min(end, len(avg_attn))
                if start >= len(avg_attn) or start >= end:
                    scores.append(0.0)
                else:
                    scores.append(float(avg_attn[start:end].mean()))

        # 若所有 span 都未找到，返回均匀分数
        if all(s == 0.0 for s in scores):
            return [1.0 / len(chunks)] * len(chunks)

        return scores
