import torch
from transformers import RobertaTokenizer, RobertaModel
from typing import List
from core.graph import KnowledgeGraph
from core.topology import StructuralTopology

class EmbeddingEngine:
    def __init__(self, device: torch.device = None):
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.tokenizer = RobertaTokenizer.from_pretrained("microsoft/codebert-base")
        self.semantic_model = RobertaModel.from_pretrained("microsoft/codebert-base", add_pooling_layer=False).to(self.device)
        self.semantic_model.eval()

    def build_node_text(self, nid: str, kg: KnowledgeGraph, topo: StructuralTopology) -> str:
        n = kg.nodes[nid]
        kind = n.kind
        fn = topo.functions.get(nid) if kind == "FUNCTION" else None
        service_name = (n.properties.get("service_id") or "").replace("svc:", "")
        file_path = (n.properties.get("path") or n.properties.get("filepath") or "").replace("\\", "/")

        if kind == "FUNCTION" and fn is not None:
            type_decl = topo.types.get(fn.type_id) if fn.type_id else None
            t_name = type_decl.name if type_decl else ""
            sig = fn.signature or fn.name or ""
            return f"service={service_name} role=backend class={t_name} method={sig} file={file_path}"
        if kind == "FUNCTION": return f"service={service_name} role=frontend component={nid} file={file_path}"
        if kind == "TYPE": return f"service={service_name} type={nid} file={file_path}"
        if kind == "FILE": return f"service={service_name} file={file_path}"
        if kind == "SERVICE":
            name = n.properties.get("name") or n.id
            return f"service={name} description=microservice"
        return f"node={nid} kind={kind}"

    def get_semantic_embeddings(self, node_ids: List[str], kg: KnowledgeGraph, topo: StructuralTopology) -> torch.Tensor:
        node_texts = [self.build_node_text(nid, kg, topo) for nid in node_ids]
        embeddings = []
        batch_size = 16
        for i in range(0, len(node_texts), batch_size):
            batch_texts = node_texts[i:i+batch_size]
            encoded = self.tokenizer(batch_texts, return_tensors='pt', padding=True, truncation=True, max_length=128).to(self.device)
            with torch.no_grad():
                out = self.semantic_model(**encoded)
                embeddings.append(out.last_hidden_state[:, 0, :].cpu())
        return torch.cat(embeddings, dim=0)
