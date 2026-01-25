import numpy as np
from typing import List, Set, Dict, Any

class RippleEvaluator:
    def __init__(self):
        pass

    def compute_ranking_metrics(self, pos_ids: List[str], ranked_ids: List[str], k: int = 10) -> Dict[str, float]:
        pos_set = set(pos_ids)
        mrr = 0.0
        dcg = 0.0
        idcg = 0.0
        hits = 0

        for i, nid in enumerate(ranked_ids[:k], start=1):
            rel = 1.0 if nid in pos_set else 0.0
            if rel > 0 and mrr == 0.0: mrr = 1.0 / i
            if rel > 0: hits += 1
            dcg += (2**rel - 1) / np.log2(i + 1)

        ideal_rels = [1.0] * min(len(pos_set), k)
        for i, rel in enumerate(ideal_rels, start=1):
            idcg += (2**rel - 1) / np.log2(i + 1)
        
        ndcg = dcg / idcg if idcg > 0 else 0.0
        recall = hits / max(len(pos_set), 1)

        return {"MRR@k": mrr, "NDCG@k": ndcg, "Recall@k": recall}

    def evaluate_model(self, inference_engine, eval_queries: List[Dict[str, Any]], top_k: int = 10) -> Dict[str, float]:
        mrrs, ndcgs, recalls = [], [], []
        for ex in eval_queries:
            q_text = ex["query"]
            pos_ids = ex["pos_ids"]
            
            # Need query embedding here or let inference handle it
            # For simplicity, assuming query_embedding is in ex
            ranked = inference_engine.predict(q_text, ex["query_embedding"], top_k=top_k)
            ranked_ids = [nid for nid, s in ranked]

            m = self.compute_ranking_metrics(pos_ids, ranked_ids, k=top_k)
            mrrs.append(m["MRR@k"])
            ndcgs.append(m["NDCG@k"])
            recalls.append(m["Recall@k"])

        return {
            "MRR@k": float(np.mean(mrrs)),
            "NDCG@k": float(np.mean(ndcgs)),
            "Recall@k": float(np.mean(recalls)),
        }
