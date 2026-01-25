import random
import torch
from typing import List, Set, Dict, Any

class NegativeSampler:
    def __init__(self, adj_out: Dict[str, List[str]], node_metadata: Dict[str, Any], node_ids: List[str], node_index: Dict[str, int]):
        self.adj_out = adj_out
        self.node_metadata = node_metadata
        self.node_ids = node_ids
        self.node_index = node_index

    def get_graph_aware_hard_negatives(self, target_id: str, pos_set: Set[str], node_embeddings: torch.Tensor, k: int = 15) -> List[str]:
        candidates = []

        # Tier 1: Graph-proximate negatives (2-3 hops away)
        two_hop_neighbors = set()
        if target_id in self.adj_out:
            for one_hop in self.adj_out[target_id]:
                if one_hop in self.adj_out:
                    two_hop_neighbors.update(self.adj_out[one_hop])

        three_hop = set()
        for two_hop in two_hop_neighbors:
            if two_hop in self.adj_out:
                three_hop.update(self.adj_out[two_hop])

        graph_proximate = (two_hop_neighbors | three_hop) - pos_set
        graph_proximate = [nid for nid in graph_proximate if nid.startswith("fn:")]

        # Tier 2: Same service, different domain
        target_meta = self.node_metadata.get(target_id, {})
        target_service = target_meta.get("service_id", "")
        target_domain = target_meta.get("domain", "")

        same_service_diff_domain = []
        for nid in self.node_ids:
            if nid in pos_set or not nid.startswith("fn:"): continue
            meta = self.node_metadata.get(nid, {})
            if (meta.get("service_id") == target_service and meta.get("domain") != target_domain):
                same_service_diff_domain.append(nid)

        # Tier 3: Semantically similar (using pre-computed node embeddings)
        semantic_similar = []
        if target_id in self.node_index:
            target_emb = node_embeddings[self.node_index[target_id]]
            func_indices = [self.node_index[nid] for nid in self.node_ids 
                           if nid.startswith("fn:") and nid not in pos_set]
            
            if func_indices:
                func_embs = node_embeddings[torch.tensor(func_indices)]
                similarities = torch.cosine_similarity(target_emb.unsqueeze(0), func_embs, dim=1)
                top_k_sim = min(30, len(similarities))
                top_similar_idx = similarities.topk(top_k_sim).indices.tolist()
                semantic_similar = [self.node_ids[func_indices[i]] for i in top_similar_idx]

        sampled = []
        k_tier = k // 3
        if graph_proximate: sampled.extend(random.sample(graph_proximate, min(k_tier, len(graph_proximate))))
        if same_service_diff_domain: sampled.extend(random.sample(same_service_diff_domain, min(k_tier, len(same_service_diff_domain))))
        if semantic_similar: sampled.extend(random.sample(semantic_similar, min(k - len(sampled), len(semantic_similar))))

        return sampled

    def sample(self, ex: Dict[str, Any], pos_set: Set[str], node_embeddings: torch.Tensor, k: int = 20) -> List[str]:
        target_id = ex.get("target_id")
        if not target_id: return []

        k_graph = int(k * 0.70)
        k_easy = k - k_graph

        # Graph-aware hard negatives
        sampled = self.get_graph_aware_hard_negatives(target_id, pos_set, node_embeddings, k=k_graph)
        
        # Easy global negatives
        all_funcs = [nid for nid in self.node_ids if nid.startswith("fn:") and nid not in pos_set and nid not in sampled]
        if all_funcs:
            sampled.extend(random.sample(all_funcs, min(k_easy, len(all_funcs))))

        return sampled[:k]
