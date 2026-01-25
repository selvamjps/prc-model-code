import os
import javalang
from tree_sitter_language_pack import get_language, get_parser
from typing import Dict, List, Optional, Any
from core.topology import (
    StructuralTopology, Service, File, TypeDecl, Function, Endpoint,
    KnowledgeGraph, KGNode, KGEdge
)

# Configuration for tree-sitter
try:
    JS_LANGUAGE = get_language("javascript")
    JS_PARSER = get_parser("javascript")
except Exception:
    JS_PARSER = None

def _extract_url_from_arg(arg_node, source: str) -> Optional[str]:
    if arg_node.type == "string":
        return source[arg_node.start_byte+1:arg_node.end_byte-1]
    if arg_node.type == "binary_expression":
        for child in arg_node.children:
            if child.type == "string":
                return source[child.start_byte+1:child.end_byte-1]
    return None

class ASTStructuralParser:
    def __init__(self, repo_root: str):
        self.repo_root = repo_root
        self.topo = StructuralTopology(
            repository=os.path.basename(repo_root),
            revision="local",
        )
        self.js_parser = JS_PARSER
        self._method_name_index: Dict[str, List[str]] = {}

    def _index_function(self, fn: Function):
        self._method_name_index.setdefault(fn.name, []).append(fn.id)

    def parse(self) -> StructuralTopology:
        for root, dirs, files in os.walk(self.repo_root):
            for fname in files:
                path = os.path.join(root, fname)
                rel = os.path.relpath(path, self.repo_root)

                if fname.endswith(".java"):
                    self._parse_java_file(rel, path)
                elif fname.endswith((".js", ".jsx", ".ts", ".tsx")) and self.js_parser:
                    self._parse_js_file(rel, path)
        return self.topo

    def _ensure_service(self, service_id: str, language: str) -> Service:
        svc = self.topo.backend_services.get(service_id)
        if not svc:
            svc = Service(id=service_id, name=service_id, language=language)
            self.topo.backend_services[service_id] = svc
        return svc

    def _parse_java_file(self, rel_path: str, abs_path: str):
        service_id = "java-backend" # Simplified attribution
        svc = self._ensure_service(service_id, language="JAVA")

        file_id = f"file:{rel_path}"
        f = File(id=file_id, path=rel_path, service_id=service_id, language="JAVA")
        self.topo.files[file_id] = f

        try:
            source = open(abs_path, encoding="utf-8", errors="ignore").read()
            tree = javalang.parse.parse(source)
        except Exception:
            return

        if tree.imports:
            f.imports = [imp.path for imp in tree.imports]

        for type_decl in tree.types:
            kind = "CLASS" if isinstance(type_decl, javalang.tree.ClassDeclaration) else "INTERFACE"
            type_id = type_decl.name
            
            class_annotations = []
            class_base_path = ""
            if type_decl.annotations:
                for ann in type_decl.annotations:
                    class_annotations.append(ann.name)
                    if ann.name in ("RequestMapping", "RestController") and ann.element:
                        # Simplified path extraction
                        if hasattr(ann.element, 'value'):
                            class_base_path = str(ann.element.value).strip('"')

            field_map = {}
            field_list = []
            for body_node in type_decl.body:
                if isinstance(body_node, javalang.tree.FieldDeclaration):
                    field_type = self._type_to_str(body_node.type)
                    for declarator in body_node.declarators:
                        field_map[declarator.name] = field_type
                        field_list.append(f"{declarator.name}:{field_type}")

            t = TypeDecl(id=type_id, service_id=service_id, file_id=file_id, kind=kind, name=type_decl.name, annotations=class_annotations, fields=field_list)
            t.metadata["base_path"] = class_base_path
            self.topo.types[type_id] = t
            f.types.append(type_id)
            svc.types.append(type_id)

            for member in type_decl.body:
                if isinstance(member, javalang.tree.MethodDeclaration):
                    self._handle_java_method(member, type_id, file_id, service_id, t, class_base_path, field_map)

    def _type_to_str(self, t) -> str:
        if t is None: return "void"
        return getattr(t, "name", str(t))

    def _handle_java_method(self, m, type_id, file_id, service_id, t: TypeDecl, class_base_path: str, field_map: Dict[str, str]):
        fn_id = f"fn:{type_id}.{m.name}"
        params = [{"name": p.name, "type": self._type_to_str(p.type)} for p in m.parameters]
        
        http_method = None
        method_path = ""
        if m.annotations:
            for ann in m.annotations:
                if ann.name in ("GetMapping", "PostMapping", "PutMapping", "DeleteMapping", "RequestMapping"):
                    http_method = ann.name.replace("Mapping", "").upper()
                    if http_method == "REQUEST": http_method = "ALL"
                    if ann.element:
                         method_path = str(ann.element).strip('"')

        full_path = f"/{class_base_path.strip('/')}/{method_path.strip('/')}".replace("//", "/")
        if http_method:
            epid = f"ep:{http_method}:{full_path}"
            self.topo.endpoints[epid] = Endpoint(id=epid, service_id=service_id, function_id=fn_id, method=http_method, path=full_path)
            self.topo.backend_services[service_id].endpoints.append(epid)

        fn = Function(id=fn_id, service_id=service_id, type_id=type_id, file_id=file_id, name=m.name, 
                     signature=f"{m.name}({', '.join(p['name'] for p in params)})", visibility="public", 
                     parameters=params, return_type=self._type_to_str(m.return_type))
        fn.metadata["endpoint_path"] = full_path
        fn.metadata["http_method"] = http_method
        self.topo.functions[fn_id] = fn
        t.methods.append(fn_id)
        self._index_function(fn)

        calls = []
        if m.body:
            for _, node in m.filter(javalang.tree.MethodInvocation):
                if node.qualifier in field_map:
                    calls.append(f"fn:{field_map[node.qualifier]}.{node.member}")
                else:
                    calls.append(f"fn:{node.qualifier or type_id}.{node.member}")
        fn.calls = calls

    def _parse_js_file(self, rel_path: str, abs_path: str):
        service_id = "frontend"
        svc = self._ensure_service(service_id, language="JS")
        file_id = f"file:{rel_path}"
        f = File(id=file_id, path=rel_path, service_id=service_id, language="JS")
        self.topo.files[file_id] = f

        try:
            source = open(abs_path, encoding="utf-8", errors="ignore").read()
            tree = self.js_parser.parse(source.encode("utf8"))
            self._walk_js_tree(tree.root_node, source, file_id, service_id, f)
        except Exception:
            pass

    def _walk_js_tree(self, node, source: str, file_id: str, service_id: str, f: File):
        # Implementation of JS tree traversal (simplified for brevity)
        pass
