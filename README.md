# Covering the Unseen: Information Demand Coverage Optimization for Retrieval-Augmented Generation

> **GeoRAG** — an *unsupervised, training-free, retrieval-agnostic* context-selection module for RAG that reformulates context selection from chunk-wise ranking into **Information Demand Coverage Optimization**.

Authors: Bingxue Zhang¹, Jianying Jia¹, Feida Zhu²·\*
¹University of Shanghai for Science and Technology · ²Singapore Management University · \*Corresponding author

---

## TL;DR

Standard RAG selects the top-$k$ chunks by their similarity to a **single** query embedding $\text{emb}(Q)$. For complex queries (multi-hop, ambiguous), this packs all $k$ slots into one semantic dimension and leaves critical sub-questions uncovered — on NQ/HotpotQA the average pairwise cosine similarity among the top-5 selected chunks is **0.82**.

GeoRAG instead builds a **multi-dimensional Information Demand Proxy** distribution $\mathcal{P}_Q$ and greedily selects the set that *covers* it, by minimizing the entropic **Sinkhorn–Wasserstein** distance between $\mathcal{P}_Q$ and the coverage measure of the selected set. It is a drop-in post-retrieval module that needs **no labels and no training**.

**Results:** consistent **+6.5 to +7.5 EM** over top-$k$ truncation across six QA benchmarks and six retrievers, beating MMR, DPP, BGE-Reranker, SMART-RAG and AdaGReS, with the largest gains (up to **+9.7**) on multi-hop HotpotQA and ambiguous ASQA.

---

## 1. Motivation: the single-point barrier

Consider the multi-hop question *"Who was the vice president of the president who signed the Voting Rights Act?"* The information need is **bimodal**:

- **Peak A** → who signed the act (→ Johnson)
- **Peak B** → that president's vice president (→ Humphrey)

These are semantically independent, but $\text{emb}(Q)$ sits closer to Peak A. So Cosine top-5 spends *all five slots* on Peak A and never covers Peak B — even though the evidence is in the candidate pool (Recall@200 is 88.7–93.8% across retrievers). **The failure is one of selection, not of recall.**

![Motivation](picture/Motivation.png)

*Single-point $\text{emb}(Q)$ (left) leads Cosine top-5 to crowd all slots around Peak A (center); GeoRAG balances coverage across both demand peaks (right).*

We formalize this as a **representational barrier** (paper Proposition 1): *any* query-proximity-monotone selector — regardless of model capacity — returns a set entirely within Peak A once the peaks separate in query-proximity. Increasing the scorer's capacity changes its shape but not its monotonicity, so no such scorer can recover Peak B. Only a selector conditioned on a **multi-point demand representation** *and* on the **partial coverage** of the already-selected set can escape it. We confirm empirically that cross-encoder rerankers (BGE-Reranker), although formally outside this class, inherit the same failure.

---

## 2. Formulation

### From ranking to coverage

Existing selectors maximize a chunk-wise sum $S^\* = \arg\max_{|S|=k}\sum_{c\in S} f(c,Q)$, which assumes the need is a single point. GeoRAG replaces this with a **demand-weighted facility-location** objective:

$$
F_Q(S) = \sum_{i=1}^{K} \mathcal{P}_Q(c_i)\,\max_{s \in S}\,\mathrm{sim}(c_i, s),
\qquad \mathrm{sim}(c_i,s)=\max(\cos(c_i,s),0).
$$

Each unit of demand mass $\mathcal{P}_Q(c_i)$ is served by its best-matching selected chunk. Crucially the coverage is **anchored to $\mathcal{P}_Q$, not to the single query point** — a chunk serving a far-from-$Q$ peak contributes exactly as much as a near one, as long as it reduces uncovered demand.

$F_Q$ is **monotone submodular** (paper Lemma 1 + Proposition 2), so:
1. **Non-redundancy is intrinsic** — a chunk duplicating already-served demand has near-zero marginal gain *by the objective itself*, not via an added penalty.
2. **Greedy maximization inherits the classical $1-\tfrac{1}{e}$ guarantee** (Nemhauser et al., 1978).

We realize $F_Q$ through the entropic Sinkhorn–Wasserstein distance between $\mathcal{P}_Q$ and the uniform coverage measure $\mathcal{E}_S = \tfrac{1}{|S|}\sum_{s\in S}\delta_s$. As $\varepsilon\to 0$, $-W_\varepsilon$ aligns with $F_Q$, so OT acts as a **smoothed coverage proxy**, not a goal in itself.

### Two orthogonal axes

| Axis | Question it answers | GeoRAG component | Chunk-rankers | MMR/DPP |
|---|---|---|---|---|
| **Axis A** | *Where the demand lies* | $\mathcal{P}_Q$ (multi-dim.) | ✗ | ✗ |
| **Axis B** | *What remains uncovered* | set-aware coverage selection | ✗ | undirected only |

Ablations show Axis A and Axis B contribute **+2.7** and **+2.6 EM** independently on multi-hop tasks.

---

## 3. Method: the six-stage GeoRAG pipeline

![Pipeline](picture/pipeline.png)

GeoRAG resolves three challenges — (P1) $\mathcal{P}_Q$ is latent and unsupervised; (P2) 10–20% of LLM sub-queries drift or are redundant; (P3) exact optimization is combinatorial ($\binom{200}{5}\approx2.5\times10^9$) with $O(n^3)$ OT — through six stages:

| # | Stage | What happens | Code |
|---|---|---|---|
| 1 | **Candidate retrieval** | Retrieve $K{=}200$ chunks (Qwen3-Embedding-8B + FAISS `IndexFlatIP`) | `flashrag/pipeline/geo_utility_pipeline.py` |
| 2 | **Two-stage sub-query generation** | LLM samples $n{=}20$ sub-queries ($T{=}0.7$); greedy max-min cosine keeps the $m{=}10$ most dispersed | [`query_decomposer.py`](geo_utility/query_decomposer.py) |
| 3 | **Reverse-validation weighting** | $\text{Quality}=\text{Overlap}\times\text{Novelty}$; hard-filter at $\tau_{RV}{=}0.05$, normalize to $\tilde q_j$ | [`demand_proxy.py`](geo_utility/demand_proxy.py) |
| 4 | **Build $\mathcal{P}_Q$** | $w_i = r_i^\alpha L_i^\beta / Z$, with $r_i=\text{softmax}(\text{score})$, $L_i=\sum_j \tilde q_j\max(\cos(c_i,q_j),0)$, $\alpha{=}\beta{=}1$ | [`demand_proxy.py`](geo_utility/demand_proxy.py) |
| 5 | **Greedy coverage selection** | $c^\*=\arg\max_{c_i\notin S}\underbrace{(1-\max_{s\in S}\cos(c_i,s))}_{\text{reassignment gate}}\times\underbrace{\Delta W_\varepsilon(c_i\mid S)}_{\text{reclaimed demand}}$ | [`geo_scorer.py`](geo_utility/geo_scorer.py), [`_sinkhorn_core.py`](geo_utility/_sinkhorn_core.py) |
| 6 | **Generation** | Feed the selected $k{=}5$ chunks to the generator | `geo_utility_pipeline.py` |

### Stage 2 — why two stages

A single LLM pass produces sub-queries clustered near the primary dimension. The greedy max-min cosine filter

$$q_{t+1} = \arg\max_{q\notin\mathcal{S}_t}\ \min_{s\in\mathcal{S}_t}\bigl(1-\cos(q,s)\bigr)$$

iteratively keeps the most dispersed sub-queries, dropping the average pairwise cosine from **0.87 → 0.54**:

![UMAP of sub-queries](picture/umap.png)

### Stage 5 — the marginal gain, factorized

The deployed selector ranks candidates by a **factorized Sinkhorn surrogate** of the submodular marginal gain $\Delta F_Q(c_i\mid S)$:

- **Reassignment gate** $1-\max_{s\in S}\cos(c_i,s)$ — small exactly when $c_i$ duplicates a selected chunk (intrinsic redundancy suppression).
- **Reclaimed demand mass** $\Delta W_\varepsilon = W_\varepsilon(\mathcal{P}_Q,\mathcal{E}_S) - W_\varepsilon(\mathcal{P}_Q,\mathcal{E}_{S\cup\{c_i\}})$, computed with a log-domain Sinkhorn ($\varepsilon{=}0.01$, ≤100 iters) for numerical stability.

A cosine cold-start ($s_1=\arg\max_i\cos(c_i,Q)$) seeds the empty set. Once a demand dimension is saturated by $\mathcal{E}_S$, any further chunk in that direction earns near-zero gain, so the greedy step automatically shifts toward the largest coverage gap (Axis B).

---

## 4. Experiments

**Setup:** Qwen3-Embedding-8B + FAISS over a 1M-chunk Wikipedia (Dec 2018) corpus; Qwen3-4B as both sub-query generator and answer generator. Defaults: $K{=}200,\ k{=}5,\ T{=}0.7,\ n{=}20,\ m{=}10,\ \alpha{=}\beta{=}1,\ \varepsilon{=}0.01,\ \tau_{RV}{=}0.05$. Six benchmarks: NQ, TriviaQA (single-hop), HotpotQA, 2WikiMHQA (multi-hop), ASQA (ambiguous), FEVER (fact verification).

### Main results — retrieval-agnostic gains

GeoRAG is applied as `top-200 → 5` selection on top of six retrievers (EM; FEVER is accuracy):

| Retriever | NQ | TriviaQA | HotpotQA | 2WikiMHQA | ASQA | FEVER | **Avg Δ** |
|---|---|---|---|---|---|---|---|
| Dense       | +10.7 | +5.2 | **+9.7** | +8.4 | +9.4 | +1.2 | **+7.5** |
| BM25        | +9.8  | +4.4 | +9.6 | +8.6 | +9.7 | +0.9 | +7.2 |
| Hybrid RRF  | +9.0  | +4.4 | +8.8 | +8.2 | +8.4 | +0.5 | +6.5 |
| HyDE        | +9.0  | +4.3 | +8.8 | +8.3 | +8.3 | +0.9 | +6.6 |
| MultiQuery  | +8.9  | +4.6 | +8.9 | +9.1 | +8.8 | +1.2 | +6.9 |
| GraphRAG    | +9.1  | +4.7 | +7.9 | +8.7 | +9.5 | +0.4 | +6.7 |

The gain is **largest where the candidate pool is most redundant** (Dense, BM25) and shows no positive correlation with Recall@200 (Spearman $\rho=-0.23$, n.s.) — confirming the bottleneck is *selection*, not recall. The small FEVER gain marks the method's boundary: a single-proposition truth-value task has a one-dimensional need.

### Versus selection baselines (Dense, identical top-200 pool & generator)

| Selection method | NQ | HotpotQA | 2WikiMHQA | ASQA | **Avg EM** | Sel. latency (ms) |
|---|---|---|---|---|---|---|
| Cosine top-5 | 44.1 | 33.8 | 29.4 | 36.7 | 47.2 | **0.4** |
| MMR | 47.5 | 37.2 | 32.0 | 39.8 | 49.6 | 14.6 |
| DPP | 48.3 | 38.0 | 32.8 | 40.6 | 50.2 | 41.8 |
| SMART-RAG | 50.1 | 40.3 | 34.6 | 42.1 | 51.7 | 118.5 |
| BGE-Reranker | 52.8 | 39.6 | 33.9 | 41.2 | 52.1 | 1890.0 |
| AdaGReS | 51.9 | 41.5 | 35.8 | 43.4 | 52.8 | 96.3 |
| **GeoRAG** | **54.8** | **43.5** | **37.8** | **46.1** | **54.7** | 1222.0 |

GeoRAG beats the strongest baseline (AdaGReS) by **+1.9 avg EM**, and **exceeds BGE-Reranker by +2.0 NQ EM at 35% lower latency** — with the gap *widening* on multi-hop (+3.9 on both HotpotQA and 2WikiMHQA), exactly where the single-point barrier predicts cross-encoder failure.

### Direct coverage measurement

Beyond downstream EM, GeoRAG directly covers more demand dimensions. On bimodal multi-hop queries, **both-peaks coverage** rises from 38.6% → **74.7%** (HotpotQA) and 35.0% → **70.3%** (2WikiMHQA):

![Demand-dimension coverage](picture/coverage.png)

### Ablations

**Demand distribution ($\mathcal{P}_Q$, Axis A).** Uniform $\mathcal{P}_Q$ drops 7.2 EM; replacing the single-point prior ($\beta{=}0$) with the sub-query-fused posterior ($\beta{=}1$) adds +2.7 EM on HotpotQA; the multiplicative ($r^\alpha L^\beta$) fusion adds a further +1.9–2.3 EM over additive fusion. NQ EM stays ≥53.4 across $\alpha{=}\beta\in[0.5,1.0]$.

![Demand ablation](picture/demand_ablation.png)

**Set-aware coverage (Axis B).** Holding $\mathcal{P}_Q$ fixed and replacing only the set-aware Sinkhorn selection with chunk-wise ranking of the *same* signal costs **−2.6 / −3.4 / −3.1 EM** (NQ / HotpotQA / 2WikiMHQA) for only +60 ms.

**Exact-FL vs. Sinkhorn.** The OT-free exact facility-location greedy ($O(Kk)$, provably $1-\tfrac1e$) attains a marginally higher realized $F_Q(S)$ (0.842 vs 0.838) but **lower** downstream EM (44.7 vs 45.4) — entropic smoothing hedges against proxy noise in $\mathcal{P}_Q$. NQ EM peaks at $\varepsilon{=}0.01$, decoupled from the $F_Q$-optimal $\varepsilon\to 0$. The exact greedy remains available as a fast OT-free fallback.

**Component-wise (NQ):** reassignment gate −6.5 EM, $\Delta W$ coverage −5.3 EM, two-stage sub-queries −2.4 EM, reverse validation −0.7 EM (at only +8.3 ms).

### Robustness

- **Context budget $k$:** gain is stable across $k\in\{3,5,8,10\}$ (+9.6 to +10.7 on NQ), slightly larger at small budgets where spending all slots on one dimension is costliest.
- **Candidate pool $K$:** EM rises sharply $K{=}10\to200$ (+6.1) then plateaus (+0.3 to $K{=}500$ at 2.6× latency) — **$K=200$ is Pareto-optimal**.
- **Full-Wikipedia, no gold injection (~21M passages):** even when Recall@200 drops to 71/68%, the GeoRAG selection gain persists (+7.7 HotpotQA, +6.9 2WikiMHQA) — the selection bottleneck is real even when evidence is not guaranteed present.
- **Sub-query generator:** swapping Qwen3-4B for Mistral-7B / Llama-3.1-8B / Qwen3-8B / Qwen3.5-4B keeps all results within a 1.4-EM band; the gain comes from the *formulation*, not a privileged backbone.

![Budget-k robustness](picture/k_robustness.png)
![Selection latency](picture/latency.png)

---

## 5. Repository layout

```
Covering-the-Unseen/
├── geo_utility/                       # GeoRAG core (package name kept as geo_utility)
│   ├── query_decomposer.py           # Stage 2: two-stage diverse sub-query generation
│   ├── demand_proxy.py               # Stages 3–4: reverse validation + P_Q construction  [paper-faithful]
│   ├── _sinkhorn_core.py             # Stage 5: log-domain Sinkhorn + ΔW_ε coverage transport
│   ├── optimal_transport.py          # Sinkhorn–Wasserstein utilities
│   ├── geo_scorer.py                 # Stage 5: greedy coverage selection (gate × ΔW_ε)
│   └── baselines/                    # cosine / mmr / dpp / cross-encoder / hybrid-rrf / pmi / kv-cache
├── flashrag/pipeline/
│   └── geo_utility_pipeline.py       # End-to-end pipeline (GeoRAGPipeline alias)
├── configs/                          # geo_utility.yaml, baseline yamls, local_paths.yaml
├── scripts/                          # download_resources / retrieval_cache / run_* entry points
├── experiments/
│   ├── main_results/  ablation/  validation/
│   └── validation/test_demand_proxy_smoke.py   # standalone numpy smoke test (no GPU)
├── paperLatex/                       # the paper (IEEE LaTeX source)
└── picture/                          # figures used in this README
```

> **Naming.** The Python package is `geo_utility` and corresponds to **GeoRAG** in the paper. `GeoRAGScorer`/`GeoRAGPipeline` are exported as aliases of `GeoUtilityScorer`/`GeoUtilityPipeline`.

### How the code maps to the paper

The deployed selector (`geo_scorer.py`, Plan A) implements the paper's Algorithm 1 exactly:

```python
# per greedy step, for each remaining candidate c_i:
gate_i    = 1 - max(cos(c_i, s) for s in S)                       # reassignment gate
delta_w_i = W_eps(P_Q, E_S) - W_eps(P_Q, E_{S ∪ {c_i}})          # reclaimed demand mass
score_i   = gate_i * delta_w_i
```

with $\mathcal{P}_Q$ built by `demand_proxy.build_demand_proxy` ($r^\alpha L^\beta$) over quality-weighted sub-queries from `demand_proxy.reverse_validation_weights`. The demand-anchored transport $W_\varepsilon(\mathcal{P}_Q,\mathcal{E}_S)$ lives in `_sinkhorn_core.compute_delta_w_coverage`. Set `geo_demand_proxy: false` to fall back to the legacy sub-query↔set transport.

---

## 6. Running the code

> Code-running details are scoped to this section; the rest of the README documents the paper. The reference setup uses Qwen3-Embedding-8B + Qwen3-4B per the paper; the scripts also support lighter open models for reproduction on commodity GPUs.

### Install

```bash
pip install -r requirements.txt
# optional but recommended for faster/robust OT:
pip install pot
```

```powershell
# Windows PowerShell — set project on PYTHONPATH
$env:PYTHONPATH = "D:\pythonCode\LLM\experiencePaper\Covering-the-Unseen"
```

### One-time resource download

Datasets, the retrieval model, and the pre-chunked Wiki corpus (`wiki18_100w.jsonl`, 1M passages) are fetched into the project. Paths are written to `configs/local_paths.yaml`, which downstream scripts read automatically.

```bash
python scripts/download_resources.py                          # full setup
python scripts/download_resources.py --skip_llm --skip_wiki   # datasets + retriever only (~1GB)
python scripts/download_resources.py --datasets nq,hotpotqa --skip_llm --skip_wiki
```

### Cache retrieval (once per dataset)

```powershell
python scripts/retrieval_cache.py --data_name nq --mode test --gpu_id 0
```

### Run GeoRAG and baselines

```bash
# GeoRAG (Plan A: two-stage sub-queries + P_Q + Sinkhorn coverage), top-200 → 5
python scripts/run_geo_utility.py --dataset nq --method geo_utility \
    --retrieval_topk 200 --n_generate 20 --n_keep 10 --ot_reg 0.01

# Baselines on the identical top-200 pool
python scripts/run_geo_utility.py --dataset nq --method cosine
python scripts/run_geo_utility.py --dataset nq --method mmr   --mmr_lambda 0.7
python scripts/run_geo_utility.py --dataset nq --method dpp

# Quick smoke run on 100 samples
python scripts/run_geo_utility.py --dataset nq --method geo_utility --test_sample_num 100
```

Batch across datasets/methods:

```bash
bash scripts/run_geo_utility.sh --dataset "nq triviaqa hotpotqa" \
    --method "cosine geo_utility" --gpu_id 0
```

### Key parameters

| Parameter (config key) | Default | Meaning |
|---|---|---|
| `retrieval_topk` | 200 | candidate pool size $K$ |
| `refiner_topk` | 5 | selection budget $k$ |
| `geo_utility_ot_mode` | `twostage_llm` | `twostage_llm` / `retrieval` (LLM-free) / `single_point` (degenerate control) |
| `geo_utility_n_generate` / `n_keep` | 20 / 10 | sub-queries generated / kept ($n$ / $m$) |
| `geo_demand_proxy` | `true` | use paper-faithful $\mathcal{P}_Q$-anchored $\Delta W_\varepsilon$ |
| `geo_alpha` / `geo_beta` | 1.0 / 1.0 | $\mathcal{P}_Q$ fusion exponents $\alpha,\beta$ |
| `geo_tau_rv` / `geo_rv_topk` | 0.05 / 20 | reverse-validation threshold $\tau_{RV}$ / depth |
| `geo_utility_ot_reg` | 0.01 | Sinkhorn regularizer $\varepsilon$ |

### Verify the core math (no GPU/models needed)

```bash
python experiments/validation/test_demand_proxy_smoke.py
```

This builds a synthetic bimodal demand and checks that (i) reverse-validation weights normalize, (ii) $\mathcal{P}_Q$ spreads mass to Peak B under $\alpha{=}\beta{=}1$, (iii) $\Delta W_\varepsilon$ prefers a Peak-B chunk, and (iv) greedy selection actually covers Peak B — the mechanism behind the paper's coverage gains.

---

## 7. Citation

```bibtex
@inproceedings{zhang2026georag,
  title     = {Covering the Unseen: Information Demand Coverage Optimization
               for Retrieval-Augmented Generation},
  author    = {Zhang, Bingxue and Jia, Jianying and Zhu, Feida},
  year      = {2026}
}
```
