"""Bounded, zero-execution multi-module static analyzer for local Python projects."""

import ast
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Set, Tuple

from app.analyzers.ast_parser import SafeASTParser
from app.analyzers.call_graph import CallGraph, CallSite
from app.analyzers.complexity_analyzer import ComplexityAnalyzer
from app.analyzers.complexity_classes import ComplexityClass
from app.analyzers.function_index import FunctionIndex
from app.analyzers.provenance import collect_analysis_provenance
from app.schemas.analysis import AnalyzeResponse, SyntaxErrorInfo
from app.schemas.multi_module import (
    MAX_PROJECT_AST_NODES,
    MAX_PROJECT_GRAPH_EDGES,
    CrossModuleCallEdge,
    ModuleAnalysisSummary,
    ProjectAnalyzeRequest,
    ProjectAnalyzeResponse,
    path_to_module_name,
)


@dataclass(frozen=True)
class _SymbolBinding:
    kind: str  # "function" | "module" | "external"
    module_name: Optional[str] = None
    func_id: Optional[str] = None
    qualified_name: Optional[str] = None


@dataclass
class _ModuleRecord:
    path: str
    module_name: str
    is_package: bool
    tree: ast.AST
    ast_nodes: int
    index: FunctionIndex
    call_graph: CallGraph
    analysis: AnalyzeResponse
    imported_local_modules: Set[str] = field(default_factory=set)
    imported_external_modules: Set[str] = field(default_factory=set)
    unresolved_imports: List[Dict[str, Any]] = field(default_factory=list)
    resolved_import_lines: Set[int] = field(default_factory=set)
    symbol_bindings: Dict[str, _SymbolBinding] = field(default_factory=dict)
    raw_from_exports: Dict[str, Tuple[str, str, int]] = field(default_factory=dict)


def _count_ast_nodes(tree: ast.AST) -> int:
    count = 0
    stack: List[ast.AST] = [tree]
    while stack:
        node = stack.pop()
        count += 1
        stack.extend(ast.iter_child_nodes(node))
    return count


def _resolve_relative_module(
    current_module: str,
    is_package: bool,
    target_module: Optional[str],
    level: int,
) -> Optional[str]:
    """Resolve an ImportFrom module name and relative level to a dotted module name."""
    if level == 0:
        return target_module
    parts = current_module.split(".")
    pkg_parts = parts if is_package else parts[:-1]
    if level - 1 > len(pkg_parts):
        return None
    base = pkg_parts[: len(pkg_parts) - (level - 1)]
    if target_module:
        return ".".join([*base, target_module]) if base else target_module
    return ".".join(base) if base else None


def _dotted_call_parts(expr: ast.AST) -> Optional[List[str]]:
    parts: List[str] = []
    curr = expr
    while isinstance(curr, ast.Attribute):
        parts.append(curr.attr)
        curr = curr.value
    if isinstance(curr, ast.Name):
        parts.append(curr.id)
        parts.reverse()
        return parts
    return None


def _index_loops(loops: List[Dict[str, Any]]) -> Dict[str, Dict[str, Any]]:
    """Index nested LoopInfo dicts by loop_id and 'loop@lineno' for parent-chain lookup."""
    by_id: Dict[str, Dict[str, Any]] = {}
    stack: List[Dict[str, Any]] = list(loops)
    while stack:
        item = stack.pop()
        lid = item.get("loop_id")
        if isinstance(lid, str):
            by_id[lid] = item
        lineno = item.get("lineno")
        if isinstance(lineno, int):
            by_id.setdefault(f"loop@{lineno}", item)
        children = item.get("children")
        if isinstance(children, list):
            stack.extend(children)
    return by_id


def _proven_enclosing_loop_factor(
    loop_index: Dict[str, Dict[str, Any]],
    enclosing_loop_id: Optional[str],
) -> Tuple[ComplexityClass, bool]:
    """Compute the proven iteration multiplier along the enclosing loop's parent chain.

    Returns ``(factor, is_proven)``. Never infers polynomial complexity from nesting
    depth alone; unknown/unsupported loop bounds return ``is_proven=False``.
    """
    if not enclosing_loop_id or enclosing_loop_id not in loop_index:
        return ComplexityClass.constant(), False

    factor = ComplexityClass.constant()
    visited: Set[str] = set()
    curr_id: Optional[str] = enclosing_loop_id

    while curr_id is not None:
        if curr_id in visited or curr_id not in loop_index:
            return ComplexityClass.constant(), False
        visited.add(curr_id)
        loop_dict = loop_index[curr_id]
        raw_comp = str(loop_dict.get("complexity_class") or "")
        if not raw_comp or raw_comp.startswith(("Unknown", "Unsupported")):
            return ComplexityClass.constant(), False
        loop_cls = ComplexityClass.from_big_o(raw_comp)
        if loop_cls.category in ("unknown", "unsupported"):
            return ComplexityClass.constant(), False
        factor = ComplexityClass.multiply(factor, loop_cls)
        parent_id = loop_dict.get("parent_id")
        curr_id = parent_id if isinstance(parent_id, str) else None

    return factor, True


def _tarjan_cycles(nodes: List[str], adj: Dict[str, Set[str]]) -> List[List[str]]:
    """Return all cyclic SCCs (size > 1 or self-loop) in deterministic sorted order."""
    index_counter = 0
    indices: Dict[str, int] = {}
    lowlink: Dict[str, int] = {}
    on_stack: Set[str] = set()
    stack: List[str] = []
    cycles: List[List[str]] = []

    def strongconnect(v: str) -> None:
        nonlocal index_counter
        indices[v] = index_counter
        lowlink[v] = index_counter
        index_counter += 1
        stack.append(v)
        on_stack.add(v)

        for w in sorted(adj.get(v, ())):
            if w not in indices:
                strongconnect(w)
                lowlink[v] = min(lowlink[v], lowlink[w])
            elif w in on_stack:
                lowlink[v] = min(lowlink[v], indices[w])

        if lowlink[v] == indices[v]:
            scc: List[str] = []
            while True:
                w = stack.pop()
                on_stack.remove(w)
                scc.append(w)
                if w == v:
                    break
            scc.sort()
            if len(scc) > 1 or (len(scc) == 1 and scc[0] in adj.get(scc[0], ())):
                cycles.append(scc)

    for node in sorted(nodes):
        if node not in indices:
            strongconnect(node)

    cycles.sort()
    return cycles


class ProjectAnalyzer:
    """Coordinates bounded, zero-execution static analysis across multiple local Python modules."""

    def __init__(self) -> None:
        self.parser = SafeASTParser()
        self.complexity_analyzer = ComplexityAnalyzer()

    def _top_level_function(self, mod: _ModuleRecord, symbol_name: str) -> Optional[Tuple[str, str]]:
        """Return (func_id, qualified_name) for an unambiguous top-level function in mod."""
        matches = [
            (fid, finfo.qualified_name)
            for fid, finfo in mod.index.functions.items()
            if finfo.qualified_name == symbol_name and fid != "<module>"
        ]
        if len(matches) == 1:
            return matches[0]
        return None

    def _collect_module_imports(
        self,
        mod: _ModuleRecord,
        local_modules: Dict[str, _ModuleRecord],
    ) -> None:
        """Populate local/external imports and symbol bindings in lexical module order."""
        if not isinstance(mod.tree, ast.Module):
            return

        for stmt in mod.tree.body:
            lineno = getattr(stmt, "lineno", 1)
            if isinstance(stmt, ast.Import):
                for alias in stmt.names:
                    imported_name = alias.name
                    bound_name = alias.asname or imported_name.split(".")[0]
                    is_local = (
                        imported_name in local_modules
                        or any(m == imported_name or m.startswith(f"{imported_name}.") for m in local_modules)
                    )
                    if is_local:
                        if imported_name in local_modules:
                            mod.imported_local_modules.add(imported_name)
                        root_pkg = imported_name.split(".")[0]
                        if root_pkg in local_modules and alias.asname is None:
                            mod.imported_local_modules.add(root_pkg)
                        target_mod = imported_name if alias.asname else root_pkg
                        mod.symbol_bindings[bound_name] = _SymbolBinding(
                            kind="module",
                            module_name=target_mod,
                        )
                        mod.resolved_import_lines.add(lineno)
                    else:
                        mod.imported_external_modules.add(imported_name)
                        mod.symbol_bindings[bound_name] = _SymbolBinding(
                            kind="external",
                            module_name=imported_name,
                        )

            elif isinstance(stmt, ast.ImportFrom):
                resolved_mod = _resolve_relative_module(
                    mod.module_name,
                    mod.is_package,
                    stmt.module,
                    stmt.level,
                )
                if resolved_mod is None:
                    mod.unresolved_imports.append(
                        {
                            "module": stmt.module or "",
                            "level": stmt.level,
                            "line": lineno,
                            "reason": "relative_import_beyond_top_level",
                        }
                    )
                    continue

                if resolved_mod in local_modules:
                    mod.imported_local_modules.add(resolved_mod)
                    target_mod = local_modules[resolved_mod]
                    all_aliases_ok = True
                    for alias in stmt.names:
                        if alias.name == "*":
                            all_aliases_ok = False
                            mod.unresolved_imports.append(
                                {
                                    "module": resolved_mod,
                                    "symbol": "*",
                                    "line": lineno,
                                    "reason": "wildcard_import_ambiguous",
                                }
                            )
                            continue
                        bound_name = alias.asname or alias.name
                        fn_match = self._top_level_function(target_mod, alias.name)
                        if fn_match is not None:
                            func_id, qname = fn_match
                            mod.symbol_bindings[bound_name] = _SymbolBinding(
                                kind="function",
                                module_name=resolved_mod,
                                func_id=func_id,
                                qualified_name=qname,
                            )
                            continue
                        submod_name = f"{resolved_mod}.{alias.name}"
                        if submod_name in local_modules:
                            mod.imported_local_modules.add(submod_name)
                            mod.symbol_bindings[bound_name] = _SymbolBinding(
                                kind="module",
                                module_name=submod_name,
                            )
                            continue
                        mod.raw_from_exports[bound_name] = (resolved_mod, alias.name, lineno)
                    if all_aliases_ok:
                        mod.resolved_import_lines.add(lineno)
                else:
                    mod.imported_external_modules.add(resolved_mod)
                    for alias in stmt.names:
                        if alias.name != "*":
                            bound_name = alias.asname or alias.name
                            mod.symbol_bindings[bound_name] = _SymbolBinding(
                                kind="external",
                                module_name=f"{resolved_mod}.{alias.name}",
                            )

            elif isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                mod.symbol_bindings.pop(stmt.name, None)
                mod.raw_from_exports.pop(stmt.name, None)
            elif isinstance(stmt, ast.Assign):
                for t in stmt.targets:
                    for n in ast.walk(t):
                        if isinstance(n, ast.Name):
                            mod.symbol_bindings.pop(n.id, None)
                            mod.raw_from_exports.pop(n.id, None)
            elif isinstance(stmt, ast.AnnAssign) and isinstance(stmt.target, ast.Name):
                mod.symbol_bindings.pop(stmt.target.id, None)
                mod.raw_from_exports.pop(stmt.target.id, None)
            elif isinstance(stmt, (ast.If, ast.For, ast.AsyncFor, ast.While, ast.With, ast.AsyncWith, ast.Try, ast.Match)):
                for sub in ast.walk(stmt):
                    if isinstance(sub, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                        mod.symbol_bindings.pop(sub.name, None)
                        mod.raw_from_exports.pop(sub.name, None)
                    elif isinstance(sub, ast.Import):
                        for alias in sub.names:
                            bound = alias.asname or alias.name.split(".")[0]
                            mod.symbol_bindings.pop(bound, None)
                            mod.raw_from_exports.pop(bound, None)
                    elif isinstance(sub, ast.ImportFrom):
                        for alias in sub.names:
                            if alias.name != "*":
                                bound = alias.asname or alias.name
                                mod.symbol_bindings.pop(bound, None)
                                mod.raw_from_exports.pop(bound, None)

    def _resolve_reexports(
        self,
        local_modules: Dict[str, _ModuleRecord],
    ) -> None:
        """Resolve unambiguous re-exported symbols (e.g. package __init__.py)."""
        for mod in local_modules.values():
            for bound_name, (target_mod_name, orig_symbol, lineno) in list(mod.raw_from_exports.items()):
                visited: Set[Tuple[str, str]] = set()
                curr_mod_name = target_mod_name
                curr_sym = orig_symbol
                resolved: Optional[_SymbolBinding] = None

                while True:
                    if (curr_mod_name, curr_sym) in visited or curr_mod_name not in local_modules:
                        break
                    visited.add((curr_mod_name, curr_sym))
                    curr_mod = local_modules[curr_mod_name]
                    fn_match = self._top_level_function(curr_mod, curr_sym)
                    if fn_match is not None:
                        resolved = _SymbolBinding(
                            kind="function",
                            module_name=curr_mod_name,
                            func_id=fn_match[0],
                            qualified_name=fn_match[1],
                        )
                        break
                    if curr_sym in curr_mod.symbol_bindings:
                        b = curr_mod.symbol_bindings[curr_sym]
                        if b.kind == "function":
                            resolved = b
                        break
                    if curr_sym in curr_mod.raw_from_exports:
                        next_mod, next_sym, _ = curr_mod.raw_from_exports[curr_sym]
                        curr_mod_name, curr_sym = next_mod, next_sym
                        continue
                    break

                if resolved is not None:
                    mod.symbol_bindings[bound_name] = resolved
                else:
                    mod.unresolved_imports.append(
                        {
                            "module": target_mod_name,
                            "symbol": orig_symbol,
                            "line": lineno,
                            "reason": "symbol_not_found_in_local_module",
                        }
                    )

    def _resolve_call_site(
        self,
        mod: _ModuleRecord,
        site: CallSite,
        local_modules: Dict[str, _ModuleRecord],
    ) -> Optional[CrossModuleCallEdge]:
        if site.is_resolved or site.is_builtin or site.call_node is None:
            return None

        caller_info = mod.index.functions.get(site.caller_id)
        caller_qname = caller_info.qualified_name if caller_info else site.caller_id
        shadowed_locals: Set[str] = set()
        if caller_info is not None and site.caller_id != "<module>":
            shadowed_locals = set(getattr(caller_info, "parameters", [])) | set(
                getattr(caller_info, "local_variables", set())
            )

        func_node = site.call_node.func
        if isinstance(func_node, ast.Name):
            name = func_node.id
            if name in shadowed_locals or name not in mod.symbol_bindings:
                return CrossModuleCallEdge(
                    caller_module=mod.module_name,
                    caller_id=site.caller_id,
                    caller_qualified_name=caller_qname,
                    callee_name=site.callee_name,
                    lineno=site.lineno,
                    col_offset=site.col_offset,
                    is_resolved=False,
                    resolution_kind="unresolved",
                    unresolved_reason=site.unresolved_reason or "unresolved_symbol",
                )
            binding = mod.symbol_bindings[name]
            if binding.kind == "function" and binding.module_name and binding.func_id:
                return CrossModuleCallEdge(
                    caller_module=mod.module_name,
                    caller_id=site.caller_id,
                    caller_qualified_name=caller_qname,
                    callee_module=binding.module_name,
                    callee_id=binding.func_id,
                    callee_name=binding.qualified_name or name,
                    lineno=site.lineno,
                    col_offset=site.col_offset,
                    is_resolved=True,
                    resolution_kind="cross_module",
                )
            return CrossModuleCallEdge(
                caller_module=mod.module_name,
                caller_id=site.caller_id,
                caller_qualified_name=caller_qname,
                callee_module=binding.module_name,
                callee_name=site.callee_name,
                lineno=site.lineno,
                col_offset=site.col_offset,
                is_resolved=False,
                resolution_kind="external" if binding.kind == "external" else "unresolved",
                unresolved_reason="external_import" if binding.kind == "external" else site.unresolved_reason,
            )

        parts = _dotted_call_parts(func_node)
        if parts and len(parts) >= 2:
            root = parts[0]
            if root not in shadowed_locals and root in mod.symbol_bindings:
                binding = mod.symbol_bindings[root]
                if binding.kind == "module" and binding.module_name:
                    target_mod_name = (
                        binding.module_name
                        if len(parts) == 2
                        else f"{binding.module_name}.{'.'.join(parts[1:-1])}"
                    )
                    fn_name = parts[-1]
                    if target_mod_name in local_modules:
                        fn_match = self._top_level_function(local_modules[target_mod_name], fn_name)
                        if fn_match is not None:
                            return CrossModuleCallEdge(
                                caller_module=mod.module_name,
                                caller_id=site.caller_id,
                                caller_qualified_name=caller_qname,
                                callee_module=target_mod_name,
                                callee_id=fn_match[0],
                                callee_name=fn_match[1],
                                lineno=site.lineno,
                                col_offset=site.col_offset,
                                is_resolved=True,
                                resolution_kind="cross_module",
                            )
                elif binding.kind == "external":
                    return CrossModuleCallEdge(
                        caller_module=mod.module_name,
                        caller_id=site.caller_id,
                        caller_qualified_name=caller_qname,
                        callee_module=binding.module_name,
                        callee_name=site.callee_name,
                        lineno=site.lineno,
                        col_offset=site.col_offset,
                        is_resolved=False,
                        resolution_kind="external",
                        unresolved_reason="external_import",
                    )

        return CrossModuleCallEdge(
            caller_module=mod.module_name,
            caller_id=site.caller_id,
            caller_qualified_name=caller_qname,
            callee_name=site.callee_name,
            lineno=site.lineno,
            col_offset=site.col_offset,
            is_resolved=False,
            resolution_kind="unresolved",
            unresolved_reason=site.unresolved_reason or "dynamic_or_unresolved_call",
        )

    def analyze_project(self, request: ProjectAnalyzeRequest) -> ProjectAnalyzeResponse:
        total_bytes = sum(len(f.code.encode("utf-8")) for f in request.files)
        total_ast_nodes = 0
        local_modules: Dict[str, _ModuleRecord] = {}

        # 1. Parse every file safely with bounded AST node count
        for f in request.files:
            tree, syntax_error = self.parser.parse_code(f.code)
            if syntax_error is not None or tree is None:
                return ProjectAnalyzeResponse(
                    success=False,
                    title=request.title or "Untitled Project",
                    file_count=len(request.files),
                    total_bytes=total_bytes,
                    total_ast_nodes=total_ast_nodes,
                    time_complexity="N/A",
                    space_complexity="N/A",
                    confidence="LOW",
                    analysis_status="UNSUPPORTED",
                    limitations=[f"Failed to parse '{f.path}': {syntax_error.message if syntax_error else 'Unknown error'}"],
                    provenance=collect_analysis_provenance(),
                    error=syntax_error,
                )

            node_count = _count_ast_nodes(tree)
            total_ast_nodes += node_count
            if total_ast_nodes > MAX_PROJECT_AST_NODES:
                return ProjectAnalyzeResponse(
                    success=False,
                    title=request.title or "Untitled Project",
                    file_count=len(request.files),
                    total_bytes=total_bytes,
                    total_ast_nodes=total_ast_nodes,
                    time_complexity="N/A",
                    space_complexity="N/A",
                    confidence="LOW",
                    analysis_status="UNSUPPORTED",
                    limitations=[
                        f"Total project AST node count ({total_ast_nodes}) exceeded limit ({MAX_PROJECT_AST_NODES})."
                    ],
                    provenance=collect_analysis_provenance(),
                    error=SyntaxErrorInfo(
                        line=1,
                        column=1,
                        message=f"Total project AST node count exceeded limit ({MAX_PROJECT_AST_NODES} nodes).",
                    ),
                )

            mod_name, is_package = path_to_module_name(f.path)
            index = FunctionIndex.from_ast(tree)
            call_graph = CallGraph(index)
            analysis = self.complexity_analyzer.analyze(tree)
            analysis.provenance = collect_analysis_provenance()

            local_modules[mod_name] = _ModuleRecord(
                path=f.path,
                module_name=mod_name,
                is_package=is_package,
                tree=tree,
                ast_nodes=node_count,
                index=index,
                call_graph=call_graph,
                analysis=analysis,
            )

        # 2. Build static import tables and detect circular imports
        for mod in local_modules.values():
            self._collect_module_imports(mod, local_modules)
        self._resolve_reexports(local_modules)

        import_adj: Dict[str, Set[str]] = {
            name: set(mod.imported_local_modules) for name, mod in local_modules.items()
        }
        circular_imports = _tarjan_cycles(list(local_modules.keys()), import_adj)

        # 3. Resolve cross-module call sites (bounded by MAX_PROJECT_GRAPH_EDGES)
        cross_module_edges: List[CrossModuleCallEdge] = []
        unresolved_calls: List[Dict[str, Any]] = []
        resolved_edges_with_sites: List[Tuple[CrossModuleCallEdge, CallSite]] = []

        for mod in local_modules.values():
            for site in mod.call_graph.call_sites:
                if len(cross_module_edges) >= MAX_PROJECT_GRAPH_EDGES:
                    return ProjectAnalyzeResponse(
                        success=False,
                        title=request.title or "Untitled Project",
                        file_count=len(request.files),
                        total_bytes=total_bytes,
                        total_ast_nodes=total_ast_nodes,
                        time_complexity="N/A",
                        space_complexity="N/A",
                        confidence="LOW",
                        analysis_status="UNSUPPORTED",
                        limitations=[
                            f"Cross-module graph edge count exceeded limit ({MAX_PROJECT_GRAPH_EDGES})."
                        ],
                        provenance=collect_analysis_provenance(),
                    )
                edge = self._resolve_call_site(mod, site, local_modules)
                if edge is None:
                    continue
                cross_module_edges.append(edge)
                if edge.is_resolved:
                    resolved_edges_with_sites.append((edge, site))
                else:
                    unresolved_calls.append(
                        {
                            "module": mod.module_name,
                            "caller_id": edge.caller_id,
                            "callee_name": edge.callee_name,
                            "line": edge.lineno,
                            "resolution_kind": edge.resolution_kind,
                            "reason": edge.unresolved_reason,
                        }
                    )

        # 4. Compose cross-module complexity costs
        fn_time_costs: Dict[Tuple[str, str], ComplexityClass] = {}
        fn_space_costs: Dict[Tuple[str, str], ComplexityClass] = {}
        for mod_name, mod in local_modules.items():
            for fa in mod.analysis.function_analyses:
                fid = fa.get("func_id")
                if not fid:
                    continue
                t_str = fa.get("known_time_complexity") or fa.get("time_complexity") or "O(1)"
                s_str = fa.get("known_space_complexity") or fa.get("space_complexity") or "O(1)"
                fn_time_costs[(mod_name, fid)] = ComplexityClass.from_big_o(t_str)
                fn_space_costs[(mod_name, fid)] = ComplexityClass.from_big_o(s_str)

        call_adj: Dict[str, Set[str]] = {}
        for edge, _ in resolved_edges_with_sites:
            src = f"{edge.caller_module}::{edge.caller_id}"
            dst = f"{edge.callee_module}::{edge.callee_id}"
            call_adj.setdefault(src, set()).add(dst)
        cross_module_call_cycles = _tarjan_cycles(list(call_adj.keys()), call_adj)

        loop_indexes: Dict[str, Dict[str, Dict[str, Any]]] = {
            mod_name: _index_loops(mod.analysis.loops)
            for mod_name, mod in local_modules.items()
        }
        has_unresolved_loop_bound = False

        # Propagate callee costs to callers (bounded passes for acyclic chains)
        for pass_idx in range(len(resolved_edges_with_sites) + 1):
            changed = False
            for edge, site in resolved_edges_with_sites:
                caller_key = (edge.caller_module, edge.caller_id)
                callee_key = (edge.callee_module or "", edge.callee_id or "")
                callee_t = fn_time_costs.get(callee_key, ComplexityClass.constant())
                callee_s = fn_space_costs.get(callee_key, ComplexityClass.constant())
                if site.is_in_loop:
                    loop_factor, loop_proven = _proven_enclosing_loop_factor(
                        loop_indexes.get(edge.caller_module, {}),
                        site.enclosing_loop_id,
                    )
                    if loop_proven:
                        call_t = ComplexityClass.multiply(loop_factor, callee_t)
                    else:
                        call_t = callee_t
                        if pass_idx == 0:
                            has_unresolved_loop_bound = True
                            unresolved_calls.append(
                                {
                                    "module": edge.caller_module,
                                    "caller_id": edge.caller_id,
                                    "callee_name": edge.callee_name,
                                    "line": edge.lineno,
                                    "resolution_kind": "unresolved",
                                    "reason": "unresolved_enclosing_loop_bound",
                                }
                            )
                else:
                    call_t = callee_t

                prev_t = fn_time_costs.get(caller_key, ComplexityClass.constant())
                new_t = ComplexityClass.dominant_of(prev_t, call_t)
                if new_t.big_o != prev_t.big_o:
                    fn_time_costs[caller_key] = new_t
                    changed = True

                prev_s = fn_space_costs.get(caller_key, ComplexityClass.constant())
                new_s = ComplexityClass.dominant_of(prev_s, callee_s)
                if new_s.big_o != prev_s.big_o:
                    fn_space_costs[caller_key] = new_s
                    changed = True
            if not changed:
                break

        # Reflect resolved cross-module edges back into each module's summary
        resolved_keys_by_mod: Dict[str, Set[Tuple[str, int, int]]] = {}
        resolved_cost_keys_by_mod: Dict[str, Set[Tuple[int, str]]] = {}
        for edge, site in resolved_edges_with_sites:
            resolved_keys_by_mod.setdefault(edge.caller_module, set()).add(
                (site.caller_id, site.lineno, site.col_offset)
            )
            resolved_cost_keys_by_mod.setdefault(edge.caller_module, set()).add(
                (site.lineno, site.callee_name)
            )

        module_summaries: List[ModuleAnalysisSummary] = []
        all_time_classes: List[ComplexityClass] = []
        all_space_classes: List[ComplexityClass] = []
        limitations: List[str] = []

        if circular_imports:
            limitations.append(
                f"Circular local imports detected: {', '.join(' -> '.join(c) for c in circular_imports)}."
            )
        if cross_module_call_cycles:
            limitations.append("Cross-module recursive call cycle detected; complexity bound is conservative.")
        if has_unresolved_loop_bound:
            limitations.append("Cross-module call inside loop with unproven iteration bound; lower bound only.")

        for mod_name in sorted(local_modules.keys()):
            mod = local_modules[mod_name]
            resolved_sites = resolved_keys_by_mod.get(mod_name, set())
            resolved_cost_keys = resolved_cost_keys_by_mod.get(mod_name, set())

            if mod.resolved_import_lines:
                mod.analysis.unsupported_patterns = [
                    pat
                    for pat in mod.analysis.unsupported_patterns
                    if not any(
                        pat in (
                            f"Unsupported construct: Import at line {ln}",
                            f"Unsupported construct: ImportFrom at line {ln}",
                        )
                        for ln in mod.resolved_import_lines
                    )
                ]

            if resolved_sites:
                mod.analysis.unresolved_calls = [
                    u
                    for u in mod.analysis.unresolved_calls
                    if (u.get("caller_id"), u.get("lineno"), u.get("col_offset")) not in resolved_sites
                ]
                mod.analysis.unresolved_costs = [
                    u
                    for u in mod.analysis.unresolved_costs
                    if (u.line, u.operation) not in resolved_cost_keys
                ]
                resolved_lines = {ln for _, ln, _ in resolved_sites}
                remaining_lines = (
                    {u.get("lineno") for u in mod.analysis.unresolved_calls}
                    | {u.line for u in mod.analysis.unresolved_costs}
                )
                mod.analysis.limitations = [
                    lim
                    for lim in mod.analysis.limitations
                    if not any(
                        f"line {ln}" in lim and ln not in remaining_lines
                        for ln in resolved_lines
                    )
                ]
                for fa in mod.analysis.function_analyses:
                    fid = fa.get("func_id")
                    if (mod_name, fid) in fn_time_costs:
                        t_cls = fn_time_costs[(mod_name, fid)]
                        s_cls = fn_space_costs[(mod_name, fid)]
                        fa["known_time_complexity"] = t_cls.big_o
                        fa["known_space_complexity"] = s_cls.big_o
                        if not any(
                            u.get("caller_id") == fid for u in mod.analysis.unresolved_calls
                        ) and fa.get("analysis_status") == "PARTIAL":
                            fa["time_complexity"] = t_cls.big_o
                            fa["space_complexity"] = s_cls.big_o
                if (
                    mod.analysis.analysis_status == "PARTIAL"
                    and not mod.analysis.unresolved_calls
                    and not mod.analysis.unresolved_costs
                    and not mod.analysis.unsupported_patterns
                    and not mod.unresolved_imports
                ):
                    mod.analysis.analysis_status = "COMPLETE"
                    mod.analysis.analysis_complete = True

            if mod.unresolved_imports:
                limitations.append(
                    f"Module '{mod_name}' has {len(mod.unresolved_imports)} unresolved/ambiguous import(s)."
                )
            for mod_lim in mod.analysis.limitations:
                tagged = f"[{mod_name}] {mod_lim}"
                if tagged not in limitations:
                    limitations.append(tagged)

            module_summaries.append(
                ModuleAnalysisSummary(
                    path=mod.path,
                    module_name=mod.module_name,
                    is_package=mod.is_package,
                    imported_local_modules=sorted(mod.imported_local_modules),
                    imported_external_modules=sorted(mod.imported_external_modules),
                    unresolved_imports=mod.unresolved_imports,
                    analysis=mod.analysis,
                )
            )

        # Aggregate project-level time/space complexity
        if request.entrypoint is not None:
            entry_mod_name, _ = path_to_module_name(request.entrypoint)
            target_mods = [entry_mod_name]
        else:
            target_mods = list(local_modules.keys())

        for m_name in target_mods:
            mod = local_modules[m_name]
            for fa in mod.analysis.function_analyses:
                fid = fa.get("func_id")
                if (m_name, fid) in fn_time_costs:
                    all_time_classes.append(fn_time_costs[(m_name, fid)])
                    all_space_classes.append(fn_space_costs[(m_name, fid)])
            if not mod.analysis.function_analyses:
                all_time_classes.append(ComplexityClass.from_big_o(mod.analysis.known_time_complexity or "O(1)"))
                all_space_classes.append(ComplexityClass.from_big_o(mod.analysis.known_space_complexity or "O(1)"))

        dom_time = ComplexityClass.dominant_of(*all_time_classes) if all_time_classes else ComplexityClass.constant()
        dom_space = ComplexityClass.dominant_of(*all_space_classes) if all_space_classes else ComplexityClass.constant()

        any_module_unsupported = any(
            m.analysis.analysis_status == "UNSUPPORTED" for m in local_modules.values()
        )
        any_module_incomplete = any(
            m.analysis.analysis_status in ("PARTIAL", "UNSUPPORTED")
            or bool(m.analysis.unresolved_calls)
            or bool(m.analysis.unresolved_costs)
            or bool(m.analysis.unsupported_patterns)
            for m in local_modules.values()
        )
        has_unresolved = (
            bool(unresolved_calls)
            or any(bool(m.unresolved_imports) for m in local_modules.values())
            or bool(circular_imports)
            or bool(cross_module_call_cycles)
            or has_unresolved_loop_bound
            or any_module_incomplete
        )
        if any_module_unsupported:
            analysis_status: str = "UNSUPPORTED"
            confidence = "LOW"
            time_str = f"Unknown (contains unsupported operations; known lower bound: {dom_time.big_o})"
        elif has_unresolved:
            analysis_status = "PARTIAL"
            confidence = "MEDIUM" if dom_time.category != "unknown" else "LOW"
            time_str = f"Unknown (contains unresolved operations; known lower bound: {dom_time.big_o})"
        else:
            analysis_status = "COMPLETE"
            confidence = "HIGH"
            time_str = dom_time.big_o

        return ProjectAnalyzeResponse(
            success=True,
            title=request.title or "Untitled Project",
            file_count=len(request.files),
            total_bytes=total_bytes,
            total_ast_nodes=total_ast_nodes,
            time_complexity=time_str,
            space_complexity=dom_space.big_o,
            confidence=confidence,
            analysis_status=analysis_status,
            circular_imports=circular_imports,
            cross_module_edges=cross_module_edges,
            unresolved_calls=unresolved_calls,
            modules=module_summaries,
            limitations=limitations,
            provenance=collect_analysis_provenance(),
        )
