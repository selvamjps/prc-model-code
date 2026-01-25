import torch
from typing import List, Dict, Tuple, Any, Set
from ml.architecture import RipplePredictor

class RippleInference:
    def __init__(self, model: RipplePredictor, node_embeddings: torch.Tensor, node_index: Dict[str, int], node_metadata: Dict[str, Any], device: torch.device = None):
        self.model = model
        self.node_index = node_index
        self.node_metadata = node_metadata
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model.to(self.device)
        self.model.eval()
        self.Z = node_embeddings.to(self.device)
        self.Z = self.Z / self.Z.norm(dim=1, keepdim=True).clamp(min=1e-8)

    def predict(self, query_text: str, query_embedding: torch.Tensor, top_k: int = 10, min_score: float = 0.5) -> List[Tuple[str, float]]:
        func_ids = [nid for nid in self.node_index.keys() if nid.startswith("fn:")]
        if not func_ids: return []

        func_indices = torch.tensor([self.node_index[nid] for nid in func_ids], device=self.device)
        v_mat = self.Z[func_indices]
        q_vec = query_embedding.to(self.device).unsqueeze(0)
        q_mat = q_vec.repeat(v_mat.shape[0], 1)

        with torch.no_grad():
            scores = self.model(q_mat, v_mat).cpu().tolist()

        ranked_items = sorted(zip(func_ids, scores), key=lambda x: x[1], reverse=True)

        allowed_domains, allowed_kinds = self._get_dynamic_filter_criteria(query_text)
        
        filtered = []
        for nid, s in ranked_items:
            if s < min_score: continue
            meta = self.node_metadata.get(nid, {})
            if meta.get("domain", "other") not in allowed_domains: continue
            if meta.get("kind", "function") not in allowed_kinds: continue
            filtered.append((nid, s))
            if len(filtered) >= top_k: break
        return filtered

    def _get_dynamic_filter_criteria(self, query: str) -> Tuple[Set[str], Set[str]]:
        query_lower = query.lower()
        allowed_domains = set()
        if "movie" in query_lower: allowed_domains.add("movie")
        if "actor" in query_lower: allowed_domains.add("actor")
        if "comment" in query_lower: allowed_domains.add("comment")
        if "city" in query_lower: allowed_domains.add("city")
        if "user" in query_lower: allowed_domains.add("user")
        if not allowed_domains: allowed_domains = {"movie", "actor", "comment", "city", "user", "other"}
        
        allowed_kinds = set()
        if "controller" in query_lower: allowed_kinds.add("controller")
        if "service" in query_lower: allowed_kinds.add("service")
        if "repository" in query_lower: allowed_kinds.add("repository")
        if not allowed_kinds: allowed_kinds = {"controller", "service", "repository", "function"}
        return allowed_domains, allowed_kinds
