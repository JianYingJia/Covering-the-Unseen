## What's New: GeoUtility

We extend RAG-CSM with **GeoUtility**, a training-free, annotation-free, cross-dataset generalizable context selection method based on geometric utility scoring.

**Core formula:**

$$\text{MU}(\text{chunk}_i \mid S, Q) = \underbrace{\text{ID\_gain}(\text{chunk}_i \mid S, Q)}_{\text{semantic freedom}} \times \underbrace{(1 - \text{CKA}(\text{chunk}_i, S))}_{\text{non-redundancy}} \times \underbrace{\Delta W(\text{chunk}_i, S, Q)}_{\text{query coverage}}$$

| Component | What it measures |
|---|---|
| **ID\_gain** | Intrinsic dimension gain in the query-relevant subspace (TwoNN estimator) |
| **1 − CKA** | Geometric non-overlap between chunk and the already-selected set |
| **ΔW** | Wasserstein distance reduction toward query demand distribution |

Comparison with existing methods:

| Method | Training | Annotation | Cross-dataset |
|---|---|---|---|
| Cosine Top-K | ✗ | ✗ | ✓ |
| KV Cache attention | ✗ | ✗ | ✓ |
| PMI | ✗ | ✗ | ✓ |
| CSM (original) | **✓** | **✓** | **✗** |
| **GeoUtility (ours)** | ✗ | ✗ | ✓ |

---

## Quick Start

### 1. Install Requirements

```bash
pip install -r requirements.txt
```

### 2. Set PYTHONPATH

```bash
# Linux / macOS
export PYTHONPATH=/path/to/RAG-CSM:$PYTHONPATH

# Windows PowerShell
$env:PYTHONPATH = "D:\path\to\RAG-CSM"
```

### 3. Download Resources (one-time setup)

All datasets, models, and the pre-chunked Wiki corpus are downloaded automatically into the project folder. The Wiki corpus (`wiki18_100w.jsonl`) contains 1 million pre-chunked Wikipedia passages — each line is a JSON object with `id`, `title`, and `contents` fields, ready to use directly.

```bash
# Minimum setup — datasets + retrieval model only (fastest, ~1GB)
python scripts/download_resources.py --skip_llm --skip_wiki

# Full setup with Qwen2.5-7B (no token required, ~15GB total)
python scripts/download_resources.py

# Full setup with Llama-3.1-8B (requires HuggingFace token + access approval)
python scripts/download_resources.py --hf_token hf_your_token_here

# Download specific datasets only
python scripts/download_resources.py --datasets nq,triviaqa --skip_llm --skip_wiki
```

This generates `configs/local_paths.yaml` with all resolved paths — subsequent scripts read it automatically, so **no `--root_dir` argument is needed**.

After downloading, the project folder looks like:

```
RAG-CSM/
├── ckpt/
│   ├── e5-base-v2/              ← retrieval model
│   ├── Llama-3.1-8B-Instruct/   ← LLM (or Qwen2.5-7B-Instruct/)
│   └── csm/                     ← CSM checkpoint (manual download)
├── data/
│   └── csm/
│       ├── base/                ← datasets (NQ, TriviaQA, ...)
│       └── retrieval_cache/     ← cached retrieval results
├── index/
│   └── wiki_index/
│       ├── wiki18_100w.jsonl    ← pre-chunked Wiki corpus (100万 chunks)
│       └── e5_flat_inner.index  ← FAISS index
├── cache/
│   └── subqueries/              ← GeoUtility subquery cache
├── configs/
│   └── local_paths.yaml         ← auto-generated path config
└── outputs/
```

> **CSM checkpoint** (only needed for original CSM experiments): download manually from [Google Drive](https://drive.google.com/drive/folders/1AlO8olMDF7dTkGdtd8Uv3Hocd-WGSNnZ?usp=sharing) and place in `ckpt/csm/`.

### 4. Cache Retrieval Results

Run once per dataset to cache retrieval results and avoid repeated retriever calls:

```bash
# Linux / macOS
python scripts/retrieval_cache.py \
    --root_dir /path/to/RAG-CSM \
    --data_name nq --mode test --gpu_id 0

# Windows PowerShell
python scripts/retrieval_cache.py --root_dir D:\path\to\RAG-CSM --data_name nq --mode test --gpu_id 0
```

---

## Running Experiments

### GeoUtility (no `--root_dir` needed)

```bash
# Our method
python scripts/run_geo_utility.py --dataset nq --method geo_utility

# Baselines
python scripts/run_geo_utility.py --dataset nq --method cosine
python scripts/run_geo_utility.py --dataset nq --method pmi
python scripts/run_geo_utility.py --dataset nq --method kv_cache

# Quick test with 100 samples
python scripts/run_geo_utility.py --dataset nq --method geo_utility --test_sample_num 100
```

Available `--method` values: `geo_utility`, `cosine`, `pmi`, `kv_cache`.

Results are saved to `experiments/main_results/`.

### Full Comparison Across All Datasets

```bash
# Linux / macOS
bash scripts/run_geo_utility.sh --gpu_id 0

# Run specific datasets and methods only
bash scripts/run_geo_utility.sh \
    --dataset "nq triviaqa hotpotqa" \
    --method "cosine geo_utility" \
    --gpu_id 0
```

### Original CSM Methods

```bash
root_dir=/path/to/RAG-CSM   # or the directory where ckpt/ data/ index/ live

python scripts/naive_llm.py \
    --root_dir $root_dir --data_name nq --mode test --gpu_id 0

python scripts/standard_rag.py \
    --root_dir $root_dir --data_name nq --mode test --gpu_id 0

python scripts/context_selection_rag.py \
    --root_dir $root_dir --data_name nq --mode test --gpu_id 0 --refiner ci

python scripts/context_selection_rag.py \
    --root_dir $root_dir --data_name nq --mode test --gpu_id 0 --refiner csm
```

### Ablation Study

Verifies the individual contribution of ID\_gain, 1−CKA, and ΔW:

```bash
bash scripts/run_ablation.sh --gpu_id 0

# Summarize after all runs complete
python experiments/ablation/run_ablation.py \
    --result_dir experiments/ablation/ \
    --output experiments/ablation/ablation_summary.json
```

Ablation variants: `only_id`, `only_cka`, `only_ot`, `id+cka`, `id+ot`, `cka+ot`, `full`.

### Validation — GeoUtility vs PMI Correlation

Verifies that geometric scores predict PMI-based utility (Spearman ρ):

```bash
python experiments/validation/compute_correlation.py \
    --dataset nq --n_samples 1000 \
    --output experiments/validation/correlation_nq.json
```

---

## Key Parameters

| Parameter | Default | Description |
|---|---|---|
| `--dataset` | `nq` | Dataset: nq / triviaqa / hotpotqa / asqa / fever / ... |
| `--method` | `geo_utility` | Scoring method: geo\_utility / cosine / pmi / kv\_cache |
| `--retrieval_topk` | `10` | Number of retrieved chunks |
| `--refiner_topk` | `5` | Number of chunks to select |
| `--ot_mode` | `retrieval` | Query decomposition: `retrieval` / `llm` / `single_point` |
| `--use_id/cka/ot` | `true` | Toggle each geometric component (for ablation) |
| `--test_sample_num` | `None` (all) | Limit samples for quick debugging |
| `--gpu_id` | `0` | GPU device ID |

`ot_mode=retrieval` approximates the query demand distribution using top-K retrieved chunk embeddings — no extra LLM call required. Use `ot_mode=llm` for better quality with offline precomputation.

---

## Repository Structure

```
RAG-CSM/
├── flashrag/                        # Modified FlashRAG core
│   ├── pipeline/
│   │   ├── pipeline.py              # Original pipelines
│   │   └── geo_utility_pipeline.py  # [NEW] GeoUtility pipeline
│   ├── retriever/
│   ├── generator/
│   └── ...
├── geo_utility/                     # [NEW] Geometric utility module
│   ├── intrinsic_dimension.py       # TwoNN ID estimator
│   ├── cka.py                       # Linear CKA
│   ├── optimal_transport.py         # Wasserstein distance (ΔW)
│   ├── query_decomposer.py          # Query demand decomposition
│   ├── geo_scorer.py                # Unified scoring interface
│   └── baselines/
│       ├── cosine_scorer.py
│       ├── pmi_scorer.py
│       └── kv_cache_scorer.py
├── scripts/
│   ├── download_resources.py        # [NEW] One-time resource downloader
│   ├── run_geo_utility.py           # [NEW] Main experiment entry
│   ├── run_geo_utility.sh           # [NEW] Batch experiment script
│   ├── run_ablation.sh              # [NEW] Ablation script
│   └── ...                          # Original CSM scripts
├── configs/
│   ├── local_paths.yaml             # [NEW] Auto-generated path config
│   ├── geo_utility.yaml             # [NEW]
│   ├── cosine.yaml                  # [NEW]
│   ├── pmi.yaml                     # [NEW]
│   └── kv_cache.yaml                # [NEW]
└── experiments/
    ├── main_results/
    ├── ablation/
    └── validation/
```

---

## Citation

If you find our code helpful, please consider citing our paper:

```bibtex
@inproceedings{denginfluence,
  title={Influence Guided Context Selection for Effective Retrieval-Augmented Generation},
  author={Deng, Jiale and Shen, Yanyan and Pei, Ziyuan and Chen, Youmin and Huang, Linpeng},
  booktitle={The Thirty-ninth Annual Conference on Neural Information Processing Systems}
}
```
