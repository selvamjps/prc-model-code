from dataclasses import dataclass, field, asdict
from typing import Dict, List, Optional, Any

@dataclass
class Service:
    id: str
    name: str
    language: str
    root_paths: List[str] = field(default_factory=list)
    types: List[str] = field(default_factory=list)
    endpoints: List[str] = field(default_factory=list)
    dependencies: List[str] = field(default_factory=list)
    metadata: Dict[str, Any] = field(default_factory=dict)

@dataclass
class File:
    id: str
    path: str
    service_id: Optional[str]
    language: str
    types: List[str] = field(default_factory=list)
    imports: List[str] = field(default_factory=list)
    metadata: Dict[str, Any] = field(default_factory=dict)

@dataclass
class TypeDecl:
    id: str
    service_id: Optional[str]
    file_id: str
    kind: str
    name: str
    super_types: List[str] = field(default_factory=list)
    interfaces: List[str] = field(default_factory=list)
    methods: List[str] = field(default_factory=list)
    fields: List[str] = field(default_factory=list)
    annotations: List[str] = field(default_factory=list)
    metadata: Dict[str, Any] = field(default_factory=dict)

@dataclass
class Function:
    id: str
    service_id: Optional[str]
    type_id: Optional[str]
    file_id: str
    name: str
    signature: str
    visibility: str
    parameters: List[Dict[str, Any]] = field(default_factory=list)
    return_type: str = "void"
    annotations: List[str] = field(default_factory=list)
    calls: List[str] = field(default_factory=list)
    reads_fields: List[str] = field(default_factory=list)
    writes_fields: List[str] = field(default_factory=list)
    metadata: Dict[str, Any] = field(default_factory=dict)

@dataclass
class Endpoint:
    id: str
    service_id: str
    function_id: str
    method: str
    path: str
    request_payload_type: Optional[str] = None
    response_payload_type: Optional[str] = None
    status_codes: List[int] = field(default_factory=list)
    metadata: Dict[str, Any] = field(default_factory=dict)

@dataclass
class StructuralTopology:
    repository: str
    revision: str
    backend_services: Dict[str, Service] = field(default_factory=dict)
    files: Dict[str, File] = field(default_factory=dict)
    types: Dict[str, TypeDecl] = field(default_factory=dict)
    functions: Dict[str, Function] = field(default_factory=dict)
    endpoints: Dict[str, Endpoint] = field(default_factory=dict)

    def to_dict(self):
        return {
            "repository": self.repository,
            "revision": self.revision,
            "backend_services": {k: asdict(v) for k, v in self.backend_services.items()},
            "files": {k: asdict(v) for k, v in self.files.items()},
            "types": {k: asdict(v) for k, v in self.types.items()},
            "functions": {k: asdict(v) for k, v in self.functions.items()},
            "endpoints": {k: asdict(v) for k, v in self.endpoints.items()},
        }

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

def map_http_to_backend(url: str, topo: StructuralTopology) -> (Optional[str], Optional[str]):
    """
    Map frontend HTTP URL to backend (FunctionID, EndpointID).
    Matches URL path against registered endpoints using basic path matching.
    """
    # strip query and protocol/host
    url = url.split("?", 1)[0]
    if "://" in url:
        url = url.split("://", 1)[-1]
        if "/" in url:
            url = "/" + url.split("/", 1)[1]
        else:
            url = "/"

    path = url.lower()

    for epid, ep in topo.endpoints.items():
        ep_path_norm = ep.path.lower()
        if path.endswith(ep_path_norm) or ep_path_norm.endswith(path):
             return (ep.function_id, epid)

    # Heuristic fallback
    best_match_fn = None
    best_score = 0

    for fnid, fn in topo.functions.items():
        if not fnid.startswith("fn:") or "Controller" not in fnid:
            continue

        short = fnid[len("fn:"):]
        type_part, _, method_part = short.partition(".")
        controller_slug = type_part.replace("Controller", "").lower()
        method_slug = fn.name.lower()

        score = 0
        if controller_slug and controller_slug in path:
            score += 1
        if method_slug and method_slug in path:
            score += 2

        if score > best_score:
            best_score = score
            best_match_fn = fnid

    if best_score >= 2:
        return (best_match_fn, None)

    return (None, None)

class SemanticKGBuild:
    def build(self, topo: StructuralTopology) -> KnowledgeGraph:
        kg = KnowledgeGraph()
        eid_counter = 1

        for sid, svc in topo.backend_services.items():
            nid = f"svc:{sid}"
            kg.nodes[nid] = KGNode(
                id=nid,
                kind="SERVICE",
                ref=f"backend_services.{sid}",
                labels=[svc.language.lower()],
                properties={"name": svc.name},
            )

        for fid, f in topo.files.items():
            nid = fid
            kg.nodes[nid] = KGNode(
                id=nid,
                kind="FILE",
                ref=f"files.{fid}",
                labels=[f.language.lower()],
                properties={"path": f.path, "service_id": f.service_id},
            )

        for tid, t in topo.types.items():
            nid = f"type:{tid}"
            kg.nodes[nid] = KGNode(
                id=nid,
                kind="TYPE",
                ref=f"types.{tid}",
                labels=[t.kind.lower()],
                properties={"service_id": t.service_id, "file_id": t.file_id},
            )

        for fn_id, fn in topo.functions.items():
            nid = fn_id
            kg.nodes[nid] = KGNode(
                id=nid,
                kind="FUNCTION",
                ref=f"functions.{fn_id}",
                labels=["method"],
                properties={
                    "service_id": fn.service_id,
                    "type_id": fn.type_id,
                    "return_type": fn.return_type,
                    "http_method": fn.metadata.get("http_method"),
                    "endpoint_path": fn.metadata.get("endpoint_path"),
                },
            )

        for epid, ep in topo.endpoints.items():
            kg.nodes[epid] = KGNode(
                id=epid,
                kind="ENDPOINT",
                ref=f"endpoints.{epid}",
                labels=[ep.method] if ep.method else [],
                properties={"path": ep.path, "service_id": ep.service_id}
            )

        # Edges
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
            for iface in t.interfaces:
                kg.edges.append(KGEdge(id=f"e{eid_counter}", type="IMPLEMENTS", from_id=f"type:{tid}", to_id=f"type:{iface}"))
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
                elif isinstance(callee, str) and callee.startswith("HTTP:"):
                    url = callee[len("HTTP:"):].strip()
                    backend_fn, backend_ep = map_http_to_backend(url, topo)
                    if backend_ep:
                         kg.edges.append(KGEdge(id=f"e{eid_counter}", type="HTTP_CALLS", from_id=fn_id, to_id=backend_ep, properties={"url": url}))
                         eid_counter += 1
                    if backend_fn:
                        kg.edges.append(KGEdge(id=f"e{eid_counter}", type="CALLS", from_id=fn_id, to_id=backend_fn, properties={"via": "http"}))
                        eid_counter += 1
                    else:
                        kg.edges.append(KGEdge(id=f"e{eid_counter}", type="HTTP_CALLS", from_id=fn_id, to_id=callee))
                        eid_counter += 1
        return kg
