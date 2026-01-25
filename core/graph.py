from dataclasses import dataclass, field, asdict
from typing import Dict, List, Any, Optional, Set

@dataclass
class KGNode:
    id: str
    kind: str
    ref: str
    labels: List[str] = field(default_factory=list)
    properties: Dict[str, Any] = field(default_factory=dict)

@dataclass
class KGEdge:
    id: str
    type: str
    from_id: str
    to_id: str
    properties: Dict[str, Any] = field(default_factory=dict)

@dataclass
class KnowledgeGraph:
    nodes: Dict[str, KGNode] = field(default_factory=dict)
    edges: List[KGEdge] = field(default_factory=list)

    def to_dict(self):
        return {
            "kg_nodes": {k: asdict(v) for k, v in self.nodes.items()},
            "kg_edges": [asdict(e) for e in self.edges],
        }

class GraphManager:
    def __init__(self):
        pass

    def build_kg(self, topo) -> KnowledgeGraph:
        kg = KnowledgeGraph()
        eid_counter = 1

        for sid, svc in topo.backend_services.items():
            nid = f"svc:{sid}"
            kg.nodes[nid] = KGNode(id=nid, kind="SERVICE", ref=f"backend_services.{sid}", properties={"name": svc.name})

        # ... (rest of building logic from core/graph_builder.py)
        # Porting previous logic forbrevity
        for fid, f in topo.files.items():
            nid = fid
            kg.nodes[nid] = KGNode(id=nid, kind="FILE", ref=f"files.{fid}", properties={"path": f.path, "service_id": f.service_id})

        for tid, t in topo.types.items():
            nid = f"type:{tid}"
            kg.nodes[nid] = KGNode(id=nid, kind="TYPE", ref=f"types.{tid}", properties={"service_id": t.service_id, "file_id": t.file_id})

        for fn_id, fn in topo.functions.items():
            nid = fn_id
            kg.nodes[nid] = KGNode(id=nid, kind="FUNCTION", ref=f"functions.{fn_id}", properties={
                "service_id": fn.service_id,
                "type_id": fn.type_id,
                "return_type": fn.return_type,
                "http_method": fn.metadata.get("http_method"),
                "endpoint_path": fn.metadata.get("endpoint_path"),
            })

        for epid, ep in topo.endpoints.items():
            kg.nodes[epid] = KGNode(id=epid, kind="ENDPOINT", ref=f"endpoints.{epid}", properties={"path": ep.path, "service_id": ep.service_id})

        for sid, svc in topo.backend_services.items():
            for file_id, f in topo.files.items():
                if f.service_id == sid:
                    kg.edges.append(KGEdge(id=f"e{eid_counter}", type="CONTAINS", from_id=f"svc:{sid}", to_id=file_id))
                    eid_counter += 1

        for file_id, f in topo.files.items():
            for tid in f.types:
                kg.edges.append(KGEdge(id=f"e{eid_counter}", type="CONTAINS", from_id=file_id, to_id=f"type:{tid}"))
                eid_counter += 1

        for tid, t in topo.types.items():
            for fn_id in t.methods:
                kg.edges.append(KGEdge(id=f"e{eid_counter}", type="CONTAINS", from_id=f"type:{tid}", to_id=fn_id))
                eid_counter += 1

        for fn_id, fn in topo.functions.items():
            ep_path = fn.metadata.get("endpoint_path")
            http_method = fn.metadata.get("http_method")
            if ep_path and http_method:
                epid = f"ep:{http_method}:{ep_path}"
                if epid in topo.endpoints:
                     kg.edges.append(KGEdge(id=f"e{eid_counter}", type="EXPOSES", from_id=fn_id, to_id=epid))
                     eid_counter += 1

        for fn_id, fn in topo.functions.items():
            for callee in fn.calls:
                if callee in topo.functions:
                    kg.edges.append(KGEdge(id=f"e{eid_counter}", type="CALLS", from_id=fn_id, to_id=callee))
                    eid_counter += 1
        
        return kg

    def build_adjacency_lists(self, kg: KnowledgeGraph):
        adj_out = {}
        adj_in = {}
        for edge in kg.edges:
            adj_out.setdefault(edge.from_id, []).append(edge.to_id)
            adj_in.setdefault(edge.to_id, []).append(edge.from_id)
        return adj_out, adj_in

    def get_call_chain_nodes(self, start_node: str, adj_out: dict, adj_in: dict, node_index: dict, max_depth: int = 5) -> Set[str]:
        chain = {start_node}
        visited = set()
        to_visit = [(start_node, 0)]
        while to_visit:
            curr, depth = to_visit.pop(0)
            if depth >= max_depth or curr in visited: continue
            visited.add(curr)
            for next_node in adj_out.get(curr, []):
                if next_node.startswith("fn:"):
                    chain.add(next_node)
                    to_visit.append((next_node, depth + 1))
        return chain

    def build_metadata(self, kg: KnowledgeGraph, topo) -> Dict[str, Any]:
        node_metadata = {}
        for nid, knode in kg.nodes.items():
            meta = {"kind": knode.kind}
            
            service_id = knode.properties.get("service_id") or ""
            file_path = knode.properties.get("path") or ""
            
            text = f"{nid} {service_id} {file_path}".lower()
            if "comment" in text: domain = "comment"
            elif "movie" in text: domain = "movie"
            elif "city" in text: domain = "city"
            elif "actor" in text: domain = "actor"
            elif "user" in text or "auth" in text: domain = "user"
            else: domain = "other"
            meta["domain"] = domain

            if knode.kind == "FUNCTION":
                fn = topo.functions.get(nid)
                if fn and fn.type_id:
                    t_decl = topo.types.get(fn.type_id)
                    t_name = t_decl.name if t_decl else ""
                    if t_name.endswith("Controller"): meta["kind"] = "controller"
                    elif t_name.endswith("ServiceImpl") or t_name.endswith("Service"): meta["kind"] = "service"
                    elif t_name.endswith("Dao") or t_name.endswith("Repository"): meta["kind"] = "repository"
                    else: meta["kind"] = "function"
                else:
                    meta["kind"] = "function"
            
            node_metadata[nid] = meta
        return node_metadata
