"""
geo_utility.baselines -- baseline scorers.

Five baseline methods:
  - CosineSimilarityScorer  : cosine similarity Top-K
  - PMIScorer               : PMI information-theoretic baseline
  - KVCacheScorer           : KV Cache attention weight baseline
  - CrossEncoderScorer      : cross-encoder reranking (scheme C)
  - HybridRRFScorer         : BM25 + Dense RRF hybrid retrieval (scheme D)
"""

from geo_utility.baselines.cosine_scorer import CosineSimilarityScorer
from geo_utility.baselines.pmi_scorer import PMIScorer
from geo_utility.baselines.kv_cache_scorer import KVCacheScorer
from geo_utility.baselines.cross_encoder_scorer import CrossEncoderScorer
from geo_utility.baselines.hybrid_rrf_scorer import HybridRRFScorer

__all__ = [
    "CosineSimilarityScorer",
    "PMIScorer",
    "KVCacheScorer",
    "CrossEncoderScorer",
    "HybridRRFScorer",
]
