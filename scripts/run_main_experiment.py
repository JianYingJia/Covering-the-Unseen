"""
run_main_experiment.py
======================
新主实验入口 — 检索方法 × {direct top-5 / top-200 + GeoUtility top-5}

实验矩阵
--------
检索方法：
  dense        — 标准 Dense 检索（e5 / Qwen3-Embedding）
  bm25         — BM25 稀疏检索（在 Dense 候选集上重排）
  hybrid_rrf   — BM25 + Dense RRF 混合检索
  hyde         — HyDE（假设文档生成后检索）
  multiquery   — MultiQuery（子查询并集扩展检索）
  graphrag     — GraphRAG-Light（图增强检索）

选择策略：
  direct       — 检索方法直接返回 top-5（基线）
  +geo         — 检索方法先返回 top-200，再由 GeoUtility 选 top-5（本文方法）

运行示例
--------
# 单方法单数据集
python scripts/run_main_experiment.py \\
    --dataset nq --retriever dense --mode direct

python scripts/run_main_experiment.py \\
    --dataset nq --retriever dense --mode geo

python scripts/run_main_experiment.py \\
    --dataset hotpotqa --retriever graphrag --mode geo

# 全量扫描（所有检索方法 × 所有数据集 × 两种模式）
python scripts/run_main_experiment.py --run_all

# 指定数据集的全量扫描
python scripts/run_main_experiment.py --run_all --datasets nq,hotpotqa,asqa
"""

import argparse
import json
import logging
import os
import sys
import warnings

import numpy as np

warnings.filterwarnings("ignore")
logging.basicConfig(
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    datefmt="%H:%M:%S",
    level=logging.INFO,
)
logger = logging.getLogger(__name__)

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)

# ─────────────────────────────────────────────────────────────────────────────
# 实验矩阵定义
# ─────────────────────────────────────────────────────────────────────────────

RETRIEVERS = ["dense", "bm25", "hybrid_rrf", "hyde", "multiquery", "graphrag"]
MODES      = ["direct", "geo"]
DATASETS   = ["nq", "triviaqa", "hotpotqa", "2wikimultihopqa", "asqa", "fever"]

# direct 模式下各检索方法的候选集大小（直接截 top-5）
DIRECT_TOPK = 5

# geo 模式：初筛大小
GEO_CANDIDATE_TOPK = 200

# ─────────────────────────────────────────────────────────────────────────────
# 工具函数
# ─────────────────────────────────────────────────────────────────────────────

def _load_local_paths():
    cfg_path = os.path.join(PROJECT_ROOT, "configs", "local_paths.yaml")
    if not os.path.exists(cfg_path):
        return {}
    try:
        import yaml
        with open(cfg_path, "r", encoding="utf-8") as f:
            data = yaml.safe_load(f) or {}
        return {k: v for k, v in data.items() if v is not None}
    except Exception:
        return {}


def _resolve_root_dir(explicit):
    if explicit:
        return os.path.abspath(explicit)
    local = _load_local_paths()
    if local.get("root_dir"):
        return str(local["root_dir"])
    return PROJECT_ROOT


def _auto_detect_llm(root_dir):
    ckpt_dir = os.path.join(root_dir, "ckpt")
    candidates = [
        ("llama3-8B-instruct",  "Llama-3.1-8B-Instruct"),
        ("qwen2.5-7B-instruct", "Qwen2.5-7B-Instruct"),
        ("llama2-7B-chat",      "Llama-2-7b-chat-hf"),
    ]
    for key, folder in candidates:
        if os.path.exists(os.path.join(ckpt_dir, folder, "config.json")):
            logger.info(f"Auto-detected LLM: {folder}")
            return key
    return "llama3-8B-instruct"


def _result_exists(out_dir: str, retriever: str, mode: str,
                   dataset: str, split: str) -> bool:
    """检查结果文件是否已存在（支持断点续跑）"""
    tag = f"{retriever}_{mode}"
    path = os.path.join(out_dir, f"{tag}_{dataset}_{split}.json")
    return os.path.exists(path)


# ─────────────────────────────────────────────────────────────────────────────
# 配置构建
# ─────────────────────────────────────────────────────────────────────────────

def build_config_dict(args, root_dir: str, generator: str) -> dict:
    local = _load_local_paths()
    model2path = dict(local.get("model2path") or {})
    llm_folders = {
        "llama3-8B-instruct":  "Llama-3.1-8B-Instruct",
        "qwen2.5-7B-instruct": "Qwen2.5-7B-Instruct",
        "llama2-7B-chat":      "Llama-2-7b-chat-hf",
    }
    defaults = {
        "e5":  os.path.join(root_dir, "ckpt", "e5-base-v2"),
        "bge": os.path.join(root_dir, "ckpt", "bge-base-en-v1.5"),
    }
    defaults.update({k: os.path.join(root_dir, "ckpt", v)
                     for k, v in llm_folders.items()})
    for k, v in defaults.items():
        model2path.setdefault(k, v)

    data_dir    = local.get("data_dir") or os.path.join(root_dir, "data", "csm", "base")
    corpus_path = (local.get("corpus_path")
                   or os.path.join(root_dir, "index", "wiki_index", "wiki18_100w.jsonl"))
    index_path  = (local.get("index_path")
                   or os.path.join(root_dir, "index", "wiki_index", "e5_flat_inner.index"))
    cache_dir   = os.path.join(root_dir, "data", "csm", "retrieval_cache")
    save_dir    = (args.output_dir
                   or local.get("save_dir")
                   or os.path.join(root_dir, "outputs"))
    subq_cache  = os.path.join(root_dir, "cache", "subqueries")

    # 候选集大小：geo 模式 200，direct 模式 5
    retrieval_topk = GEO_CANDIDATE_TOPK if args.mode == "geo" else DIRECT_TOPK

    from flashrag.prompt.utils import get_generation_config
    _, _, max_new_tokens, metrics, gen_batch_size = get_generation_config(args.dataset)

    cache_path = os.path.join(cache_dir, f"{args.dataset}_{args.split}.json")
    use_cache  = os.path.exists(cache_path)

    return {
        # ── 基础 ──
        "dataset_name": args.dataset,
        "split": [args.split],
        "gpu_id": args.gpu_id,
        "data_dir": data_dir,
        "save_dir": save_dir,
        "model2path": model2path,
        "corpus_path": corpus_path,
        "index_path": index_path,
        # ── 检索 ──
        "retrieval_method": "e5",           # 始终用 dense 初检（各方法在此之上重排）
        "retrieval_topk": retrieval_topk,
        "save_retrieval_cache": not use_cache,
        "use_retrieval_cache": use_cache,
        "retrieval_cache_path": cache_path,
        # ── Refiner（不使用 CSM）──
        "refiner_name": None,
        "refiner_train": False,
        "refiner_labeling": False,
        "refiner_selector": None,
        "use_selector": False,
        "refiner_topk": DIRECT_TOPK,        # 最终 budget k=5
        "trunc_idx": None,
        # ── GeoUtility v3 参数（geo 模式使用）──
        "geo_utility_plan":               "A",
        "geo_utility_ot_mode":            "twostage_llm",
        "geo_utility_n_generate":         20,
        "geo_utility_n_keep":             10,
        "geo_utility_dedup_threshold":    0.95,
        "geo_utility_ot_reg":             0.01,
        "geo_utility_ot_iter":            100,
        "geo_utility_selection_threshold": 0.0,
        "geo_utility_subquery_cache_dir": subq_cache,
        "geo_utility_subquery_text_cache_dir":
            os.path.join(root_dir, "cache", "subquery_texts"),
        # ── GraphRAG 参数 ──
        "graphrag_mode":    "geo" if args.mode == "geo" else "direct",
        "graphrag_alpha":   0.6,
        "graphrag_damping": 0.85,
        "graphrag_pr_iter": 30,
        # ── HyDE 参数 ──
        "hyde_n_hypothetical": 1,
        # ── MultiQuery 参数 ──
        "multiquery_n_queries": 3,
        # ── RRF 参数 ──
        "hybrid_rrf_k":   60,
        "hybrid_bm25_k1": 1.5,
        "hybrid_bm25_b":  0.75,
        # ── 生成 ──
        "generator_model": generator,
        "generator_batch_size": gen_batch_size,
        "generator_max_input_len": 2048,
        "metrics": metrics,
        "max_new_tokens": max_new_tokens,
        "save_intermediate_data": True,
        "test_sample_num": getattr(args, "test_sample_num", None),
    }


# ─────────────────────────────────────────────────────────────────────────────
# 各检索方法 × 两种模式 的 runner
# ─────────────────────────────────────────────────────────────────────────────

def _get_encoder_adapter(retriever):
    """复用 retriever encoder，包装成 embedding_model 接口"""
    import torch
    encoder = getattr(retriever, "encoder", None)
    if encoder is None:
        return None

    class _Adpt:
        def encode(self_, texts):
            embs = encoder.encode(texts, is_query=False)
            if isinstance(embs, torch.Tensor):
                embs = embs.cpu().numpy()
            return np.array(embs, dtype=np.float32)
    return _Adpt()


# ── dense ────────────────────────────────────────────────────────────────────

def run_dense_direct(config, data, prompt_template):
    """Dense 检索 → 直接截取 Top-5（Cosine Top-k 基线）"""
    from flashrag.pipeline import SequentialPipeline
    return SequentialPipeline(config, prompt_template).run(data)


def run_dense_geo(config, data, prompt_template):
    """Dense 检索 → Top-200 → GeoUtility → Top-5"""
    from flashrag.pipeline.geo_utility_pipeline import GeoUtilityPipeline
    return GeoUtilityPipeline(config, prompt_template).run(data)


# ── bm25 ─────────────────────────────────────────────────────────────────────

def _bm25_rerank_pipeline(config, data, prompt_template, geo_mode: bool):
    """
    BM25 在 Dense Top-N 候选集上重排，然后：
      geo_mode=False → 截 Top-5
      geo_mode=True  → GeoUtility 从 BM25 重排后的 Top-200 选 Top-5
    """
    from flashrag.utils import get_retriever, get_generator
    from flashrag.evaluator import Evaluator
    from geo_utility.baselines.hybrid_rrf_scorer import HybridRRFScorer

    retriever = get_retriever(config)
    generator = get_generator(config)
    emb_model = _get_encoder_adapter(retriever)

    # BM25-only 模式：alpha=0（不使用 Dense 侧）
    # 通过 HybridRRFScorer 的 BM25 侧实现，Dense 侧权重置为 0
    bm25_scorer = HybridRRFScorer(
        embedding_model=emb_model,
        rrf_k=config.get("hybrid_rrf_k", 60),
        bm25_k1=config.get("hybrid_bm25_k1", 1.5),
        bm25_b=config.get("hybrid_bm25_b", 0.75),
        dense_weight=0.0,   # BM25-only
        bm25_weight=1.0,
    )

    questions = data.question
    retrieval_results = retriever.batch_search(questions)
    data.update_output("retrieval_result", retrieval_results)

    topk = config.get("refiner_topk", 5)

    if not geo_mode:
        # BM25 直接选 Top-5
        contexts = []
        for q, docs in zip(questions, retrieval_results):
            chunks = [d.get("contents", d.get("text", str(d))) for d in docs]
            selected = bm25_scorer.greedy_select(q, chunks, k=topk)
            contexts.append("\n\n".join(selected))
    else:
        # BM25 重排后送 GeoUtility
        from geo_utility.geo_scorer import GeoUtilityScorer
        from flashrag.pipeline.geo_utility_pipeline import _GeneratorAdapter

        llm_adapter = _GeneratorAdapter(generator) \
            if config.get("geo_utility_ot_mode") == "twostage_llm" else None
        geo_scorer = GeoUtilityScorer(
            embedding_model=emb_model,
            plan=config.get("geo_utility_plan", "A"),
            ot_mode=config.get("geo_utility_ot_mode", "twostage_llm"),
            llm=llm_adapter,
            n_generate=config.get("geo_utility_n_generate", 20),
            n_keep=config.get("geo_utility_n_keep", 10),
            dedup_threshold=config.get("geo_utility_dedup_threshold", 0.95),
            ot_reg=config.get("geo_utility_ot_reg", 0.01),
            ot_iter=config.get("geo_utility_ot_iter", 100),
            selection_threshold=config.get("geo_utility_selection_threshold", 0.0),
            subquery_cache_dir=config.get(
                "geo_utility_subquery_cache_dir", "cache/subqueries/"),
        )
        contexts = []
        for q, docs in zip(questions, retrieval_results):
            chunks = [d.get("contents", d.get("text", str(d))) for d in docs]
            # BM25 重排（全部候选）
            bm25_scores = bm25_scorer.score_chunks(q, chunks)
            sorted_idx = np.argsort(bm25_scores)[::-1]
            reranked = [chunks[i] for i in sorted_idx]
            # GeoUtility 精选
            selected = geo_scorer.greedy_select(q, reranked, k=topk)
            contexts.append("\n\n".join(selected))

    data.update_output("refine_result", contexts)
    prompts = [prompt_template.get_string(question=q, formatted_reference=c)
               for q, c in zip(questions, contexts)]
    data.update_output("prompt", prompts)
    data.update_output("pred", generator.generate(prompts))
    data = _evaluate(data, config)
    return data


def run_bm25_direct(config, data, prompt_template):
    return _bm25_rerank_pipeline(config, data, prompt_template, geo_mode=False)


def run_bm25_geo(config, data, prompt_template):
    return _bm25_rerank_pipeline(config, data, prompt_template, geo_mode=True)


# ── hybrid_rrf ───────────────────────────────────────────────────────────────

def _hybrid_rrf_pipeline(config, data, prompt_template, geo_mode: bool):
    """
    BM25 + Dense RRF 混合检索，然后：
      geo_mode=False → 截 Top-5
      geo_mode=True  → GeoUtility 进一步精选
    """
    from flashrag.utils import get_retriever, get_generator
    from geo_utility.baselines.hybrid_rrf_scorer import HybridRRFScorer

    retriever = get_retriever(config)
    generator = get_generator(config)
    emb_model = _get_encoder_adapter(retriever)

    rrf_scorer = HybridRRFScorer(
        embedding_model=emb_model,
        rrf_k=config.get("hybrid_rrf_k", 60),
        bm25_k1=config.get("hybrid_bm25_k1", 1.5),
        bm25_b=config.get("hybrid_bm25_b", 0.75),
    )

    questions = data.question
    retrieval_results = retriever.batch_search(questions)
    data.update_output("retrieval_result", retrieval_results)
    topk = config.get("refiner_topk", 5)

    if not geo_mode:
        contexts = []
        for q, docs in zip(questions, retrieval_results):
            chunks = [d.get("contents", d.get("text", str(d))) for d in docs]
            selected = rrf_scorer.greedy_select(q, chunks, k=topk)
            contexts.append("\n\n".join(selected))
    else:
        from geo_utility.geo_scorer import GeoUtilityScorer
        from flashrag.pipeline.geo_utility_pipeline import _GeneratorAdapter

        llm_adapter = _GeneratorAdapter(generator) \
            if config.get("geo_utility_ot_mode") == "twostage_llm" else None
        geo_scorer = GeoUtilityScorer(
            embedding_model=emb_model,
            plan=config.get("geo_utility_plan", "A"),
            ot_mode=config.get("geo_utility_ot_mode", "twostage_llm"),
            llm=llm_adapter,
            n_generate=config.get("geo_utility_n_generate", 20),
            n_keep=config.get("geo_utility_n_keep", 10),
            dedup_threshold=config.get("geo_utility_dedup_threshold", 0.95),
            ot_reg=config.get("geo_utility_ot_reg", 0.01),
            ot_iter=config.get("geo_utility_ot_iter", 100),
            selection_threshold=config.get("geo_utility_selection_threshold", 0.0),
            subquery_cache_dir=config.get(
                "geo_utility_subquery_cache_dir", "cache/subqueries/"),
        )
        contexts = []
        for q, docs in zip(questions, retrieval_results):
            chunks = [d.get("contents", d.get("text", str(d))) for d in docs]
            rrf_scores = rrf_scorer.score_chunks(q, chunks)
            sorted_idx = np.argsort(rrf_scores)[::-1]
            reranked = [chunks[i] for i in sorted_idx]
            selected = geo_scorer.greedy_select(q, reranked, k=topk)
            contexts.append("\n\n".join(selected))

    data.update_output("refine_result", contexts)
    prompts = [prompt_template.get_string(question=q, formatted_reference=c)
               for q, c in zip(questions, contexts)]
    data.update_output("prompt", prompts)
    data.update_output("pred", generator.generate(prompts))
    data = _evaluate(data, config)
    return data


def run_hybrid_rrf_direct(config, data, prompt_template):
    return _hybrid_rrf_pipeline(config, data, prompt_template, geo_mode=False)


def run_hybrid_rrf_geo(config, data, prompt_template):
    return _hybrid_rrf_pipeline(config, data, prompt_template, geo_mode=True)


# ── hyde ─────────────────────────────────────────────────────────────────────

def _hyde_pipeline(config, data, prompt_template, geo_mode: bool):
    """
    HyDE：用 LLM 生成假设文档后检索，然后：
      geo_mode=False → 截 Top-5
      geo_mode=True  → GeoUtility 精选
    """
    from flashrag.utils import get_retriever, get_generator
    import torch

    retriever = get_retriever(config)
    generator = get_generator(config)
    emb_model = _get_encoder_adapter(retriever)
    topk = config.get("refiner_topk", 5)

    questions = data.question

    # 生成假设文档
    logger.info("HyDE: generating hypothetical documents...")
    hyde_prompts = [
        f"Generate a short passage that could answer the following question:\n{q}"
        for q in questions
    ]
    hypothetical_docs = generator.generate(hyde_prompts)

    # 用假设文档的 embedding 检索
    logger.info("HyDE: retrieving with hypothetical embeddings...")
    # 临时替换 query 为假设文档进行检索
    original_questions = data.question
    data._dataset_dict[data._split]["question"] = hypothetical_docs
    retrieval_results = retriever.batch_search(hypothetical_docs)
    data._dataset_dict[data._split]["question"] = original_questions  # 还原
    data.update_output("retrieval_result", retrieval_results)

    if not geo_mode:
        contexts = []
        for docs in retrieval_results:
            chunks = [d.get("contents", d.get("text", str(d))) for d in docs]
            contexts.append("\n\n".join(chunks[:topk]))
    else:
        from geo_utility.geo_scorer import GeoUtilityScorer
        from flashrag.pipeline.geo_utility_pipeline import _GeneratorAdapter

        llm_adapter = _GeneratorAdapter(generator) \
            if config.get("geo_utility_ot_mode") == "twostage_llm" else None
        geo_scorer = GeoUtilityScorer(
            embedding_model=emb_model,
            plan=config.get("geo_utility_plan", "A"),
            ot_mode=config.get("geo_utility_ot_mode", "twostage_llm"),
            llm=llm_adapter,
            n_generate=config.get("geo_utility_n_generate", 20),
            n_keep=config.get("geo_utility_n_keep", 10),
            dedup_threshold=config.get("geo_utility_dedup_threshold", 0.95),
            ot_reg=config.get("geo_utility_ot_reg", 0.01),
            ot_iter=config.get("geo_utility_ot_iter", 100),
            selection_threshold=config.get("geo_utility_selection_threshold", 0.0),
            subquery_cache_dir=config.get(
                "geo_utility_subquery_cache_dir", "cache/subqueries/"),
        )
        contexts = []
        # geo 模式使用原始 query 进行 GeoUtility 选择（而非假设文档）
        for q, docs in zip(questions, retrieval_results):
            chunks = [d.get("contents", d.get("text", str(d))) for d in docs]
            selected = geo_scorer.greedy_select(q, chunks, k=topk)
            contexts.append("\n\n".join(selected))

    data.update_output("refine_result", contexts)
    prompts = [prompt_template.get_string(question=q, formatted_reference=c)
               for q, c in zip(questions, contexts)]
    data.update_output("prompt", prompts)
    data.update_output("pred", generator.generate(prompts))
    data = _evaluate(data, config)
    return data


def run_hyde_direct(config, data, prompt_template):
    return _hyde_pipeline(config, data, prompt_template, geo_mode=False)


def run_hyde_geo(config, data, prompt_template):
    return _hyde_pipeline(config, data, prompt_template, geo_mode=True)


# ── multiquery ───────────────────────────────────────────────────────────────

def _multiquery_pipeline(config, data, prompt_template, geo_mode: bool):
    """
    MultiQuery：生成多个子查询并取并集检索，然后：
      geo_mode=False → 余弦排序取 Top-5
      geo_mode=True  → GeoUtility 精选
    """
    from flashrag.utils import get_retriever, get_generator
    import torch

    retriever = get_retriever(config)
    generator = get_generator(config)
    emb_model = _get_encoder_adapter(retriever)
    n_queries = config.get("multiquery_n_queries", 3)
    topk = config.get("refiner_topk", 5)

    questions = data.question

    # 生成子查询
    logger.info("MultiQuery: generating sub-queries...")
    mq_prompts = [
        f"Generate {n_queries} different search queries for: {q}\n"
        f"Output one query per line, no numbering."
        for q in questions
    ]
    raw_subqs = generator.generate(mq_prompts)

    # 解析子查询
    all_subqueries = []
    for q, raw in zip(questions, raw_subqs):
        lines = [l.strip() for l in raw.strip().split("\n")
                 if l.strip() and len(l.strip()) > 5]
        subqs = lines[:n_queries] if lines else [q]
        all_subqueries.append(subqs)

    # 对每个子查询检索，取并集（按原始 query 余弦去重）
    logger.info("MultiQuery: retrieving with sub-queries...")
    all_retrieval_results = []
    for q, subqs in zip(questions, all_subqueries):
        seen_ids = set()
        merged = []
        for sq in subqs:
            results = retriever.batch_search([sq])[0]
            for r in results:
                rid = r.get("id", r.get("contents", str(r))[:50])
                if rid not in seen_ids:
                    seen_ids.add(rid)
                    merged.append(r)
        all_retrieval_results.append(merged)

    data.update_output("retrieval_result", all_retrieval_results)

    if not geo_mode:
        # 对并集按余弦相似度排序截 Top-5
        contexts = []
        for q, docs in zip(questions, all_retrieval_results):
            chunks = [d.get("contents", d.get("text", str(d))) for d in docs]
            if emb_model and chunks:
                q_emb = emb_model.encode([q])[0]
                c_embs = emb_model.encode(chunks)
                q_n = q_emb / (np.linalg.norm(q_emb) + 1e-10)
                c_n = c_embs / (np.linalg.norm(c_embs, axis=1, keepdims=True) + 1e-10)
                scores = c_n @ q_n
                idx = np.argsort(scores)[::-1][:topk]
                selected = [chunks[i] for i in idx]
            else:
                selected = chunks[:topk]
            contexts.append("\n\n".join(selected))
    else:
        from geo_utility.geo_scorer import GeoUtilityScorer
        from flashrag.pipeline.geo_utility_pipeline import _GeneratorAdapter

        llm_adapter = _GeneratorAdapter(generator) \
            if config.get("geo_utility_ot_mode") == "twostage_llm" else None
        geo_scorer = GeoUtilityScorer(
            embedding_model=emb_model,
            plan=config.get("geo_utility_plan", "A"),
            ot_mode=config.get("geo_utility_ot_mode", "twostage_llm"),
            llm=llm_adapter,
            n_generate=config.get("geo_utility_n_generate", 20),
            n_keep=config.get("geo_utility_n_keep", 10),
            dedup_threshold=config.get("geo_utility_dedup_threshold", 0.95),
            ot_reg=config.get("geo_utility_ot_reg", 0.01),
            ot_iter=config.get("geo_utility_ot_iter", 100),
            selection_threshold=config.get("geo_utility_selection_threshold", 0.0),
            subquery_cache_dir=config.get(
                "geo_utility_subquery_cache_dir", "cache/subqueries/"),
        )
        contexts = []
        for q, docs in zip(questions, all_retrieval_results):
            chunks = [d.get("contents", d.get("text", str(d))) for d in docs]
            selected = geo_scorer.greedy_select(q, chunks, k=topk)
            contexts.append("\n\n".join(selected))

    data.update_output("refine_result", contexts)
    prompts = [prompt_template.get_string(question=q, formatted_reference=c)
               for q, c in zip(questions, contexts)]
    data.update_output("prompt", prompts)
    data.update_output("pred", generator.generate(prompts))
    data = _evaluate(data, config)
    return data


def run_multiquery_direct(config, data, prompt_template):
    return _multiquery_pipeline(config, data, prompt_template, geo_mode=False)


def run_multiquery_geo(config, data, prompt_template):
    return _multiquery_pipeline(config, data, prompt_template, geo_mode=True)


# ── graphrag ─────────────────────────────────────────────────────────────────

def run_graphrag_direct(config, data, prompt_template):
    """GraphRAG-Light → 直接截取 Top-5"""
    from flashrag.pipeline.graphrag_pipeline import GraphRAGPipeline
    config._config_dict["graphrag_mode"] = "direct"
    return GraphRAGPipeline(config, prompt_template).run(data)


def run_graphrag_geo(config, data, prompt_template):
    """GraphRAG-Light → Top-200 → GeoUtility → Top-5"""
    from flashrag.pipeline.graphrag_pipeline import GraphRAGPipeline
    config._config_dict["graphrag_mode"] = "geo"
    return GraphRAGPipeline(config, prompt_template).run(data)


# ─────────────────────────────────────────────────────────────────────────────
# 统一评估工具
# ─────────────────────────────────────────────────────────────────────────────

def _evaluate(data, config):
    from flashrag.evaluator import Evaluator
    metrics = Evaluator(config).evaluate(data)
    logger.info(f"Results: {metrics}")
    return data


# ─────────────────────────────────────────────────────────────────────────────
# Runner 注册表
# ─────────────────────────────────────────────────────────────────────────────

RUNNERS = {
    ("dense",      "direct"): run_dense_direct,
    ("dense",      "geo"):    run_dense_geo,
    ("bm25",       "direct"): run_bm25_direct,
    ("bm25",       "geo"):    run_bm25_geo,
    ("hybrid_rrf", "direct"): run_hybrid_rrf_direct,
    ("hybrid_rrf", "geo"):    run_hybrid_rrf_geo,
    ("hyde",       "direct"): run_hyde_direct,
    ("hyde",       "geo"):    run_hyde_geo,
    ("multiquery", "direct"): run_multiquery_direct,
    ("multiquery", "geo"):    run_multiquery_geo,
    ("graphrag",   "direct"): run_graphrag_direct,
    ("graphrag",   "geo"):    run_graphrag_geo,
}


# ─────────────────────────────────────────────────────────────────────────────
# 单次运行
# ─────────────────────────────────────────────────────────────────────────────

def run_single(args, root_dir: str, generator: str) -> dict:
    """
    运行单个 (retriever, mode, dataset) 组合，返回指标字典。
    """
    tag = f"{args.retriever}_{args.mode}"
    out_dir = args.output_dir or os.path.join(
        PROJECT_ROOT, "experiments", "main_results")
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, f"{tag}_{args.dataset}_{args.split}.json")

    # 断点续跑
    if args.skip_existing and os.path.exists(out_path):
        logger.info(f"[SKIP] Already exists: {out_path}")
        with open(out_path, encoding="utf-8") as f:
            saved = json.load(f)
        return saved.get("metrics", {})

    print("=" * 65)
    print(f"  Dataset  : {args.dataset}")
    print(f"  Retriever: {args.retriever}")
    print(f"  Mode     : {args.mode}  "
          f"({'top-' + str(DIRECT_TOPK) + ' direct' if args.mode == 'direct' else 'top-200 + GeoUtility → top-' + str(DIRECT_TOPK)})")
    print(f"  Generator: {generator}")
    print("=" * 65)

    config_dict = build_config_dict(args, root_dir, generator)

    # 加载配置文件
    cfg_candidates = [
        args.config_file,
        os.path.join(PROJECT_ROOT, "configs", "geo_utility.yaml"),
        os.path.join(PROJECT_ROOT, "flashrag", "config", "my_config.yaml"),
    ]
    config_file = next(
        (c for c in cfg_candidates if c and os.path.exists(c)), None)
    if config_file is None:
        print("[ERROR] No config file found.")
        sys.exit(1)

    from flashrag.config import Config
    config = Config(config_file_path=config_file, config_dict=config_dict)

    # 加载数据集
    from flashrag.utils import get_dataset
    _all_splits = get_dataset(config)
    _split_order = [args.split, "dev" if args.split == "test" else "test"]
    data, used_split = None, args.split
    for s in _split_order:
        if _all_splits.get(s) is not None:
            data, used_split = _all_splits[s], s
            break
    if data is None:
        logger.error(f"No data for {args.dataset} ({args.split})")
        return {}
    logger.info(f"Loaded {len(data)} samples (split={used_split}).")

    # 构建 prompt template
    from flashrag.prompt import PromptTemplate
    from flashrag.prompt.utils import get_generation_config
    system_prompt, user_prompt, *_ = get_generation_config(args.dataset)
    prompt_template = PromptTemplate(
        config, system_prompt=system_prompt, user_prompt=user_prompt)

    # 运行
    runner = RUNNERS.get((args.retriever, args.mode))
    if runner is None:
        logger.error(f"No runner for ({args.retriever}, {args.mode})")
        return {}

    result = runner(config, data, prompt_template)

    # 保存结果
    if result is not None and hasattr(result, "to_dict"):
        with open(out_path, "w", encoding="utf-8") as fout:
            json.dump(result.to_dict(), fout, indent=2, ensure_ascii=False)
    logger.info(f"Saved: {out_path}")

    # 提取 metrics
    metrics = {}
    if hasattr(result, "_dataset_dict"):
        for split_data in result._dataset_dict.values():
            if "metric_score" in split_data:
                metrics = split_data["metric_score"]
                break
    return metrics


# ─────────────────────────────────────────────────────────────────────────────
# 全量扫描
# ─────────────────────────────────────────────────────────────────────────────

def run_all(args, root_dir: str, generator: str):
    """
    遍历所有检索方法 × 两种模式 × 指定数据集，打印汇总表格。
    """
    datasets = (args.datasets.split(",") if args.datasets
                else DATASETS)
    retrievers = (args.retrievers.split(",") if args.retrievers
                  else RETRIEVERS)

    # 结果矩阵：results[retriever][mode][dataset] = {em, f1, ...}
    results: dict = {r: {m: {} for m in MODES} for r in retrievers}

    total = len(retrievers) * len(MODES) * len(datasets)
    done = 0

    for dataset in datasets:
        for retriever in retrievers:
            for mode in MODES:
                done += 1
                logger.info(
                    f"[{done}/{total}] {retriever} / {mode} / {dataset}")
                # 临时修改 args
                args.retriever = retriever
                args.mode = mode
                args.dataset = dataset
                try:
                    metrics = run_single(args, root_dir, generator)
                    results[retriever][mode][dataset] = metrics
                except Exception as e:
                    logger.warning(
                        f"  FAILED {retriever}/{mode}/{dataset}: {e}")
                    results[retriever][mode][dataset] = {"error": str(e)}

    # ── 打印汇总表 ──
    _print_summary_table(results, datasets, retrievers)

    # 保存汇总 JSON
    summary_path = os.path.join(
        args.output_dir or os.path.join(PROJECT_ROOT, "experiments"),
        "main_experiment_summary.json")
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    logger.info(f"Summary saved: {summary_path}")


def _print_summary_table(results: dict, datasets: list, retrievers: list):
    """打印 LaTeX 风格的汇总表格（EM 指标）"""
    print("\n" + "=" * 90)
    print("MAIN EXPERIMENT SUMMARY  (EM, %)")
    print("=" * 90)

    # 表头
    header = f"{'Method':<28}"
    for ds in datasets:
        header += f"  {ds[:10]:>10}"
    header += f"  {'Avg':>6}"
    print(header)
    print("-" * 90)

    for retriever in retrievers:
        for mode in MODES:
            label = f"{retriever} ({mode})"
            row = f"{label:<28}"
            em_vals = []
            for ds in datasets:
                m = results[retriever][mode].get(ds, {})
                em = m.get("em", m.get("EM", None))
                if em is not None:
                    row += f"  {em * 100:>9.1f}"
                    em_vals.append(em * 100)
                else:
                    row += f"  {'—':>10}"
            if em_vals:
                row += f"  {sum(em_vals) / len(em_vals):>6.1f}"
            print(row)
        print("-" * 45)

    print("=" * 90)


# ─────────────────────────────────────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────────────────────────────────────

def parse_args():
    p = argparse.ArgumentParser(
        description="Main Experiment: Retrieval Methods × {direct-5 / top200+Geo}")
    p.add_argument("--root_dir", default=None)
    p.add_argument("--dataset", default="nq",
                   choices=DATASETS)
    p.add_argument("--retriever", default="dense",
                   choices=RETRIEVERS)
    p.add_argument("--mode", default="direct",
                   choices=["direct", "geo"],
                   help="direct=Top-5直接截取; geo=Top-200+GeoUtility→Top-5")
    p.add_argument("--split", default="test",
                   choices=["test", "dev"])
    p.add_argument("--generator", default=None)
    p.add_argument("--gpu_id", default="0")
    p.add_argument("--output_dir", default=None)
    p.add_argument("--config_file", default=None)
    p.add_argument("--test_sample_num", type=int, default=None,
                   help="调试用：只跑前 N 条样本")
    p.add_argument("--skip_existing", action="store_true",
                   help="跳过已有结果文件（断点续跑）")
    # ── 全量扫描 ──
    p.add_argument("--run_all", action="store_true",
                   help="全量扫描所有检索方法 × 所有数据集 × 两种模式")
    p.add_argument("--datasets", default=None,
                   help="全量扫描时指定数据集，逗号分隔（默认全部）")
    p.add_argument("--retrievers", default=None,
                   help="全量扫描时指定检索方法，逗号分隔（默认全部）")
    return p.parse_args()


def main():
    args = parse_args()
    root_dir  = _resolve_root_dir(args.root_dir)
    generator = args.generator or _auto_detect_llm(root_dir)

    if args.run_all:
        run_all(args, root_dir, generator)
    else:
        run_single(args, root_dir, generator)


if __name__ == "__main__":
    main()
