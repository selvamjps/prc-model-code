import random
from typing import List, Dict, Any, Set
from core.topology import StructuralTopology
from core.graph import GraphManager

class QueryGenerator:
    def __init__(self, topo: StructuralTopology, node_metadata: Dict[str, Any], adj_out: Dict[str, List[str]], adj_in: Dict[str, List[str]], node_index: Dict[str, int]):
        self.topo = topo
        self.node_metadata = node_metadata
        self.adj_out = adj_out
        self.adj_in = adj_in
        self.node_index = node_index
        self.graph_manager = GraphManager()
        self.query_templates = [
            "Update {function_name} to accept a new request attribute of type {data_type} in the API payload.",
            "Change {function_name} to handle additional {data_type} input in the request payload.",
            "Update {function_name} to process new {data_type} field from incoming API request.",
            "Add {data_type} parameter handling to {function_name} for API request processing.",
            "Modify {function_name} to include new {data_type} attribute in the API response payload.",
            "Update {function_name} to return additional {data_type} information in the response.",
            "Change {function_name} response structure to include {data_type} data.",
            "Modify {function_name} to expose new {data_type} field in response payload.",
            "Update {function_name} to transform {data_type} data before sending to frontend.",
            "Modify {function_name} filtering logic to support {data_type} criteria.",
            "Update {function_name} to map {data_type} entities for frontend consumption.",
            "Update {function_name} to handle new {data_type} attribute from API response.",
            "Modify {function_name} to parse and store {data_type} from backend API.",
            # ... and so on
        ]

    def generate(self) -> List[Dict[str, Any]]:
        generated_train_queries = []
        func_id_to_type_decl = {}
        for tid, t_decl in self.topo.types.items():
            for fn_id in t_decl.methods: func_id_to_type_decl[fn_id] = t_decl

        target_function_ids = []
        for fn_id, fn in self.topo.functions.items():
            if fn.type_id and self.node_metadata.get(fn_id, {}).get("kind") in ["controller", "service"]:
                target_function_ids.append(fn_id)

        for target_id in target_function_ids:
            ripple_ids = self.graph_manager.get_call_chain_nodes(target_id, self.adj_out, self.adj_in, self.node_index, max_depth=2)
            if target_id in self.adj_in:
                for caller_id in self.adj_in[target_id]:
                    if caller_id.startswith("fn:"): ripple_ids.add(caller_id)
            if target_id in ripple_ids: ripple_ids.remove(target_id)
            
            fn = self.topo.functions.get(target_id)
            type_decl = func_id_to_type_decl.get(target_id)
            class_name = type_decl.name if type_decl else ""
            data_type_hint = self._infer_data_type(fn.name, class_name)
            
            for query_template in self.query_templates:
                function_full_name = f"{class_name}.{fn.name}" if fn else target_id
                query_text = query_template.format(function_name=function_full_name, data_type=data_type_hint)
                if len(ripple_ids) > 1:
                    generated_train_queries.append({
                        "query": query_text,
                        "target_id": target_id,
                        "ripple_ids": list(ripple_ids),
                        "pos_ids": list(self.graph_manager.get_call_chain_nodes(target_id, self.adj_out, self.adj_in, self.node_index, max_depth=2))
                    })
        return generated_train_queries

    def _infer_data_type(self, fn_name: str, class_name: str) -> str:
        text = f"{fn_name} {class_name}".lower()
        if "movie" in text: return "movie"
        if "actor" in text: return "actor"
        if "comment" in text: return "comment"
        if "city" in text: return "city"
        if "user" in text: return "user"
        return "data"
