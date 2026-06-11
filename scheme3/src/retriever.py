"""
retriever.py
============
检索模块：加载 Qwen3-Embedding-8B + FAISS 索引，对 Query 检索 Top-K 候选块。
"""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass
from typing import List

import faiss
import numpy as np
import torch
from transformers import AutoModel, AutoTokenizer

logger = logging.getLogger(__name__)


@dataclass
class RetrievalResult:
    candidates: List[str]       # 候选块文本，长度 = topk
    embeddings: np.ndarray      # shape (topk, d)，L2 归一化
    scores: np.ndarray          # shape (topk,)，余弦相似度得分（降序）
    query_embedding: np.ndarray # shape (d,)，Query 嵌入
    faiss_indices: np.ndarray   # shape (topk,)，FAISS 全局索引（用于反向验证）


class Retriever:
    """
    基于 Qwen3-Embedding-8B 和 FAISS 的稠密检索器。

    FAISS 索引中存储的向量须预先 L2 归一化，使得内积 = 余弦相似度。
    索引旁须有同名 .texts 文件（每行一条文本，与索引向量一一对应）。
    """

    def __init__(self, config: dict):
        self.model_name = config.get("model", "Qwen/Qwen3-Embedding-8B")
        self.topk       = config.get("topk", 200)
        self.index_path = config.get("index_path", "data/faiss_index")
        self.batch_size = config.get("batch_size", 32)

        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        logger.info(f"[Retriever] device={self.device}, model={self.model_name}")

        self._load_model()
        self._load_index()

    # ─────────────────────────────────────────────────────────────────────────
    # 初始化
    # ─────────────────────────────────────────────────────────────────────────

    def _load_model(self):
        logger.info(f"[Retriever] Loading embedding model: {self.model_name}")
        self.tokenizer = AutoTokenizer.from_pretrained(
            self.model_name, trust_remote_code=True
        )
        self.model = AutoModel.from_pretrained(
            self.model_name,
            trust_remote_code=True,
            torch_dtype=torch.float16 if self.device == "cuda" else torch.float32,
        ).to(self.device).eval()
        logger.info("[Retriever] Embedding model loaded.")

    def _load_index(self):
        index_file = self.index_path + ".index"
        texts_file = self.index_path + ".texts"

        if not os.path.exists(index_file):
            raise FileNotFoundError(
                f"FAISS index not found: {index_file}\n"
                "Please build the index first with scripts/build_index.py"
            )
        if not os.path.exists(texts_file):
            raise FileNotFoundError(
                f"Corpus texts file not found: {texts_file}"
            )

        logger.info(f"[Retriever] Loading FAISS index from {index_file}")
        self.index = faiss.read_index(index_file)

        # GPU 加速（如果可用且索引支持）
        if self.device == "cuda" and hasattr(faiss, "StandardGpuResources"):
            try:
                res = faiss.StandardGpuResources()
                self.index = faiss.index_cpu_to_gpu(res, 0, self.index)
                logger.info("[Retriever] FAISS index moved to GPU.")
            except Exception as e:
                logger.warning(f"[Retriever] GPU FAISS failed ({e}), using CPU.")

        with open(texts_file, "r", encoding="utf-8") as f:
            self.corpus_texts = [line.rstrip("\n") for line in f]

        logger.info(f"[Retriever] Corpus size: {len(self.corpus_texts)}")

    # ─────────────────────────────────────────────────────────────────────────
    # 对外接口
    # ─────────────────────────────────────────────────────────────────────────

    def retrieve(self, query: str) -> RetrievalResult:
        """
        检索 Top-K 候选块。

        Args:
            query: 原始查询字符串

        Returns:
            RetrievalResult，按相似度降序排列。
        """
        query_emb = self.encode([query])[0]  # (d,)

        scores_2d, indices_2d = self.index.search(
            query_emb[np.newaxis, :].astype(np.float32), self.topk
        )
        scores  = scores_2d[0]   # (topk,)
        indices = indices_2d[0]  # (topk,)

        # 过滤无效索引（-1 表示不足 topk 条）
        valid_mask = indices >= 0
        scores  = scores[valid_mask]
        indices = indices[valid_mask]

        candidates = [self.corpus_texts[i] for i in indices]

        # 批量编码候选块（从索引重建嵌入向量效率更高，但为了通用性此处重新编码）
        embeddings = self._encode_from_index(indices)  # (K, d)

        return RetrievalResult(
            candidates=candidates,
            embeddings=embeddings,
            scores=scores,
            query_embedding=query_emb,
            faiss_indices=indices,
        )

    def search_by_embedding(
        self, query_embeddings: np.ndarray, topk: int
    ) -> tuple:
        """
        批量检索：对多个 query 嵌入同时执行 FAISS 搜索。

        Args:
            query_embeddings: shape (n_queries, d)，L2 归一化
            topk:             每个 query 返回的候选数

        Returns:
            (scores_2d, indices_2d) 均为 np.ndarray, shape (n_queries, topk)
        """
        scores_2d, indices_2d = self.index.search(
            query_embeddings.astype(np.float32), topk
        )
        return scores_2d, indices_2d

    def encode(self, texts: List[str]) -> np.ndarray:
        """
        批量编码文本，返回 L2 归一化后的嵌入。

        Args:
            texts: 字符串列表

        Returns:
            np.ndarray, shape (len(texts), d)，float32，L2 归一化
        """
        all_embs = []
        for i in range(0, len(texts), self.batch_size):
            batch = texts[i : i + self.batch_size]
            emb = self._encode_batch(batch)
            all_embs.append(emb)
        embs = np.concatenate(all_embs, axis=0)
        return self._l2_normalize(embs)

    # ─────────────────────────────────────────────────────────────────────────
    # 内部辅助
    # ─────────────────────────────────────────────────────────────────────────

    def _encode_batch(self, texts: List[str]) -> np.ndarray:
        """对单个 batch 做编码，返回未归一化的 float32 numpy 数组。"""
        encoded = self.tokenizer(
            texts,
            padding=True,
            truncation=True,
            max_length=512,
            return_tensors="pt",
        ).to(self.device)

        with torch.no_grad():
            output = self.model(**encoded)
            # Qwen3-Embedding 使用 last_hidden_state 的 [CLS] token 或 mean pooling
            if hasattr(output, "pooler_output") and output.pooler_output is not None:
                emb = output.pooler_output
            else:
                # Mean pooling（attention_mask 加权平均）
                attention_mask = encoded["attention_mask"]
                token_embs = output.last_hidden_state  # (B, L, d)
                mask_expanded = attention_mask.unsqueeze(-1).float()
                emb = (token_embs * mask_expanded).sum(1) / mask_expanded.sum(1).clamp(min=1e-9)

        return emb.cpu().float().numpy()

    def _encode_from_index(self, indices: np.ndarray) -> np.ndarray:
        """
        从 FAISS 索引中重建向量（适用于 IndexFlatIP / IndexIVFFlat）。
        若索引不支持 reconstruct，则重新编码对应文本。
        """
        try:
            vecs = np.stack([self.index.reconstruct(int(i)) for i in indices])
            return vecs.astype(np.float32)
        except Exception:
            texts = [self.corpus_texts[i] for i in indices]
            return self.encode(texts)

    @staticmethod
    def _l2_normalize(x: np.ndarray) -> np.ndarray:
        """L2 归一化，shape (..., d)。"""
        norms = np.linalg.norm(x, axis=-1, keepdims=True)
        return x / np.clip(norms, 1e-10, None)
