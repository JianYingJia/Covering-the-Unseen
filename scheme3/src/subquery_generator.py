"""
subquery_generator.py
=====================
两阶段子查询生成模块：
  Stage 1 — LLM 生成 n_generate 个候选子查询
  Stage 2 — 贪心最大最小余弦距离筛出 n_keep 个
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from typing import List

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

logger = logging.getLogger(__name__)


@dataclass
class SubqueryResult:
    subqueries: List[str]         # 保留的 n_keep 个子查询文本
    embeddings: np.ndarray        # shape (n_keep, d)，L2 归一化
    dedup_triggered: bool         # 是否触发退化警告
    cos_matrix: np.ndarray        # shape (n_keep, n_keep)，子查询间余弦矩阵


class SubqueryGenerator:
    """
    两阶段多样性子查询生成器。

    Args:
        config: subquery 配置块
        retriever: 用于对子查询做嵌入编码（复用已加载的 embedding 模型）
    """

    def __init__(self, config: dict, retriever):
        self.n_generate     = config.get("n_generate", 20)
        self.n_keep         = config.get("n_keep", 10)
        self.temperature    = config.get("temperature", 0.7)
        self.max_new_tokens = config.get("max_new_tokens", 64)
        self.dedup_threshold = config.get("dedup_threshold", 0.95)

        self.retriever = retriever
        self.device    = "cuda" if torch.cuda.is_available() else "cpu"

        model_name = config.get("model", "Qwen/Qwen3-4B")
        logger.info(f"[SubqueryGen] Loading LLM: {model_name}")
        self.tokenizer = AutoTokenizer.from_pretrained(
            model_name, trust_remote_code=True
        )
        self.model = AutoModelForCausalLM.from_pretrained(
            model_name,
            trust_remote_code=True,
            torch_dtype=torch.float16 if self.device == "cuda" else torch.float32,
        ).to(self.device).eval()
        logger.info("[SubqueryGen] LLM loaded.")

    # ─────────────────────────────────────────────────────────────────────────
    # 对外接口
    # ─────────────────────────────────────────────────────────────────────────

    def generate(self, query: str) -> SubqueryResult:
        """
        两阶段生成子查询。

        Args:
            query: 原始查询字符串

        Returns:
            SubqueryResult
        """
        # Stage 1：LLM 生成候选子查询
        candidates = self._llm_generate(query, self.n_generate)
        if not candidates:
            # 退化：LLM 生成失败，用原始 query 填充
            logger.warning("[SubqueryGen] LLM generation failed, using original query.")
            candidates = [query] * self.n_keep

        # 对候选子查询做嵌入编码（复用 retriever 的 encode）
        cand_embs = self.retriever.encode(candidates)   # (n_gen, d)，L2 归一化
        query_emb = self.retriever.encode([query])[0]  # (d,)

        # Stage 2：贪心最大最小余弦距离筛选
        n_keep = min(self.n_keep, len(candidates))
        selected_idx = self._greedy_diverse_select(cand_embs, query_emb, n_keep)

        selected_texts = [candidates[i] for i in selected_idx]
        selected_embs  = cand_embs[selected_idx]  # (n_keep, d)

        # 子查询间余弦矩阵
        cos_matrix = selected_embs @ selected_embs.T  # (n_keep, n_keep)
        cos_matrix = np.clip(cos_matrix, -1.0, 1.0)

        dedup_triggered = self._check_dedup(selected_embs, self.dedup_threshold)
        if dedup_triggered:
            logger.warning(
                f"[SubqueryGen] Dedup triggered for query: {query[:60]}..."
            )

        return SubqueryResult(
            subqueries=selected_texts,
            embeddings=selected_embs,
            dedup_triggered=dedup_triggered,
            cos_matrix=cos_matrix,
        )

    # ─────────────────────────────────────────────────────────────────────────
    # 内部方法
    # ─────────────────────────────────────────────────────────────────────────

    def _llm_generate(self, query: str, n: int) -> List[str]:
        """调用 LLM 生成 n 个候选子查询，返回解析后的字符串列表。"""
        prompt = self._build_prompt(query, n)
        inputs = self.tokenizer(prompt, return_tensors="pt").to(self.device)

        with torch.no_grad():
            outputs = self.model.generate(
                **inputs,
                max_new_tokens=self.max_new_tokens * n,
                temperature=self.temperature,
                do_sample=self.temperature > 0,
                pad_token_id=self.tokenizer.eos_token_id,
            )

        # 只取新生成的 token
        generated = outputs[0][inputs["input_ids"].shape[1]:]
        text = self.tokenizer.decode(generated, skip_special_tokens=True)

        return self._parse_subqueries(text)

    def _build_prompt(self, query: str, n: int) -> str:
        """
        构建多样性生成 prompt。
        """
        return (
            f"给定查询：{query}\n"
            f"请生成 {n} 个子问题，要求：\n"
            "1. 每个子问题覆盖不同的信息需求方面\n"
            "2. 子问题应涵盖：背景知识、具体事实、关联推断等不同类型\n"
            "3. 相邻子问题之间不得有语义重复\n"
            "每行输出一个子问题，不要编号。\n"
        )

    def _parse_subqueries(self, text: str) -> List[str]:
        """
        解析 LLM 输出：按换行分割，去除空行和编号前缀。
        """
        lines = text.strip().splitlines()
        subqueries = []
        for line in lines:
            line = line.strip()
            if not line:
                continue
            # 去除常见编号格式：1. / 1) / (1) / - / * 等
            line = re.sub(r"^[\d]+[.)]\s*", "", line)
            line = re.sub(r"^[-*•]\s*", "", line)
            line = line.strip()
            if len(line) > 5:  # 过滤极短字符串
                subqueries.append(line)
        return subqueries

    def _greedy_diverse_select(
        self,
        embeddings: np.ndarray,   # shape (n_gen, d)，L2 归一化
        query_emb: np.ndarray,    # shape (d,)
        n_keep: int,
    ) -> List[int]:
        """
        贪心最大最小余弦距离筛选。

        算法：
          1. 初始化：选入与 Query 余弦最大的子查询
          2. 循环：每次选入与已选集合最小余弦距离最大的候选
          3. 直到选够 n_keep 个

        Returns:
            selected_indices: 被选中的索引列表，长度 = n_keep
        """
        cos_matrix   = embeddings @ embeddings.T  # (n_gen, n_gen)
        cos_to_query = embeddings @ query_emb     # (n_gen,)

        # 第一个：与 Query 最相似的子查询
        selected = [int(np.argmax(cos_to_query))]

        while len(selected) < n_keep:
            # 每个候选与已选集合的最小余弦相似度
            cos_to_selected = cos_matrix[:, selected]          # (n_gen, |S|)
            min_cos = cos_to_selected.min(axis=1)              # (n_gen,)

            # 已选过的设为最大值，防止再次选中
            for s in selected:
                min_cos[s] = 2.0

            # 选择最小余弦最小的候选（即与已选集合最不相似的）
            selected.append(int(np.argmin(min_cos)))

        return selected

    def _check_dedup(self, embeddings: np.ndarray, threshold: float) -> bool:
        """
        检查选出的子查询中是否有任意两点余弦相似度 > threshold。

        Returns:
            True 表示触发退化警告
        """
        n = len(embeddings)
        if n < 2:
            return False
        cos_mat = embeddings @ embeddings.T
        # 排除对角线（自相似度 = 1.0）
        np.fill_diagonal(cos_mat, 0.0)
        return bool(np.any(cos_mat > threshold))
