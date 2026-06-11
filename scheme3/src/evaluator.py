"""
evaluator.py
============
评估模块：计算 EM / F1，并通过 bootstrap 给出置信区间。
"""

from __future__ import annotations

import re
import string
from collections import Counter
from typing import Dict, List

import numpy as np


class Evaluator:
    """
    RAG 答案评估器，支持 EM 和 Token-F1。

    Args:
        config: evaluation 配置块
    """

    def __init__(self, config: dict):
        self.metrics     = config.get("metrics", ["em", "f1"])
        self.n_bootstrap = config.get("n_bootstrap", 1000)

    # ─────────────────────────────────────────────────────────────────────────
    # 主接口
    # ─────────────────────────────────────────────────────────────────────────

    def evaluate(self, results: List[Dict]) -> Dict[str, float]:
        """
        对整个结果列表计算评估指标及置信区间。

        Args:
            results: 每个元素包含 "predicted_answer" 和 "gold_answers"

        Returns:
            dict，包含 em / f1 / em_ci / f1_ci
        """
        em_scores = []
        f1_scores = []

        for item in results:
            pred    = item.get("predicted_answer", "")
            golds   = item.get("gold_answers", [])

            em = self._best_em(pred, golds)
            f1 = self._best_f1(pred, golds)
            em_scores.append(em)
            f1_scores.append(f1)

        em_arr = np.array(em_scores)
        f1_arr = np.array(f1_scores)

        out = {
            "em":    float(em_arr.mean()),
            "f1":    float(f1_arr.mean()),
            "em_ci": self._bootstrap_ci(em_arr, self.n_bootstrap),
            "f1_ci": self._bootstrap_ci(f1_arr, self.n_bootstrap),
            "n":     len(results),
        }
        return out

    def evaluate_single(self, predicted: str, gold_answers: List[str]) -> Dict[str, float]:
        """对单条样本计算评估指标。"""
        return {
            "em": self._best_em(predicted, gold_answers),
            "f1": self._best_f1(predicted, gold_answers),
        }

    # ─────────────────────────────────────────────────────────────────────────
    # EM / F1 计算
    # ─────────────────────────────────────────────────────────────────────────

    def _best_em(self, pred: str, golds: List[str]) -> float:
        """取 pred 与所有 gold 答案中 EM 最高值。"""
        if not golds:
            return 0.0
        return max(self._exact_match(pred, g) for g in golds)

    def _best_f1(self, pred: str, golds: List[str]) -> float:
        """取 pred 与所有 gold 答案中 Token-F1 最高值。"""
        if not golds:
            return 0.0
        return max(self._token_f1(pred, g) for g in golds)

    @staticmethod
    def _normalize(text: str) -> str:
        """标准化答案文本：小写、去标点、去冠词、压缩空白。"""
        text = text.lower()
        # 去标点
        exclude = set(string.punctuation)
        text = "".join(ch for ch in text if ch not in exclude)
        # 去冠词
        text = re.sub(r"\b(a|an|the)\b", " ", text)
        # 压缩空白
        text = " ".join(text.split())
        return text

    def _exact_match(self, pred: str, gold: str) -> float:
        return float(self._normalize(pred) == self._normalize(gold))

    def _token_f1(self, pred: str, gold: str) -> float:
        pred_tokens = self._normalize(pred).split()
        gold_tokens = self._normalize(gold).split()
        if not pred_tokens or not gold_tokens:
            return float(pred_tokens == gold_tokens)

        pred_counter = Counter(pred_tokens)
        gold_counter = Counter(gold_tokens)
        common = sum((pred_counter & gold_counter).values())

        if common == 0:
            return 0.0

        precision = common / len(pred_tokens)
        recall    = common / len(gold_tokens)
        f1 = 2 * precision * recall / (precision + recall)
        return f1

    # ─────────────────────────────────────────────────────────────────────────
    # Bootstrap 置信区间
    # ─────────────────────────────────────────────────────────────────────────

    @staticmethod
    def _bootstrap_ci(scores: np.ndarray, n_bootstrap: int = 1000, ci: float = 0.95) -> float:
        """
        非参数 bootstrap 置信区间的半宽（±）。

        Returns:
            half-width（单侧误差）
        """
        if len(scores) == 0:
            return 0.0
        rng = np.random.default_rng(42)
        boot_means = np.array([
            rng.choice(scores, size=len(scores), replace=True).mean()
            for _ in range(n_bootstrap)
        ])
        alpha = 1 - ci
        lo = np.percentile(boot_means, 100 * alpha / 2)
        hi = np.percentile(boot_means, 100 * (1 - alpha / 2))
        return float((hi - lo) / 2)
