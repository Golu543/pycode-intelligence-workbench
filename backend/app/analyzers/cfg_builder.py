import ast
import copy
from collections import deque
from typing import Dict, Any, List, Optional, Set, Tuple, Literal

from app.analyzers.exception_types import ExceptionComposition, ExceptionTypes
from app.analyzers.generator_delegation import DelegationResolver, UNKNOWN

_ASSERTION_ANCESTORS = tuple(
    base for base in AssertionError.__mro__ if issubclass(base, BaseException)
)

CFGBlockType = Literal[
    "entry",
    "basic_block",
    "branch_header",
    "loop_header",
    "short_circuit_header",
    "return_block",
    "raise_block",
    "except_handler",
    "except_group_residual",
    "except_group_continuation",
    "finally_block",
    "yield_suspension",
    "exit",
]

CFGEdgeType = Literal[
    "entry",
    "fallthrough",
    "branch_true",
    "branch_false",
    "loop_body",
    "loop_back",
    "loop_exit",
    "break",
    "continue",
    "return",
    "raise",
    "except_dispatch",
    "except_group_match",
    "except_group_residual",
    "finally_cleanup",
    "with_cleanup",
    "yield_suspend",
    "yield_resume",
]


def _is_atomic(node: ast.AST) -> bool:
    """Returns True if the AST node is an atomic literal or variable reference without side-effects."""
    return isinstance(node, (ast.Name, ast.Constant))


class InternalTempRef(ast.Name):
    """Internal AST reference representing an already-evaluated temporary operand."""

    def __init__(self, *args, temp_id: Optional[str] = None, **kwargs):
        if temp_id is not None and "id" not in kwargs and not args:
            kwargs["id"] = temp_id
        if "ctx" not in kwargs and len(args) < 2:
            kwargs["ctx"] = ast.Load()
        super().__init__(*args, **kwargs)
        self.is_synthetic = True


class BasicBlock:
    """Represents a maximal sequence of straight-line AST statements without intervening control-flow transfers."""

    def __init__(
        self,
        block_id: str,
        scope_id: str,
        block_type: CFGBlockType = "basic_block",
        label: str = "",
        lineno: Optional[int] = None,
        end_lineno: Optional[int] = None,
        is_unreachable: bool = False,
    ):
        self.block_id = block_id
        self.scope_id = scope_id
        self.block_type: CFGBlockType = block_type
        self.label = label
        self.statements: List[ast.AST] = []
        self.lineno = lineno
        self.end_lineno = end_lineno
        self.is_unreachable = is_unreachable
        self.terminator_type: str = "fallthrough"

    def add_statement(self, stmt: ast.AST):
        self.statements.append(stmt)
        s_lineno = getattr(stmt, "lineno", None)
        s_end_lineno = getattr(stmt, "end_lineno", s_lineno)
        if s_lineno is not None:
            if self.lineno is None or s_lineno < self.lineno:
                self.lineno = s_lineno
        if s_end_lineno is not None:
            if self.end_lineno is None or s_end_lineno > self.end_lineno:
                self.end_lineno = s_end_lineno

    @property
    def statement_count(self) -> int:
        """Returns the count of user-authored statements in this basic block (excluding synthetic analysis temps)."""
        return sum(1 for s in self.statements if isinstance(s, ast.stmt) and not getattr(s, "is_synthetic", False))

    def statement_snippets(self, include_synthetic: bool = False) -> List[str]:
        snippets: List[str] = []
        for s in self.statements:
            if not include_synthetic and getattr(s, "is_synthetic", False):
                continue
            target = getattr(s, "_original_expr", getattr(s, "_original_stmt", s))
            try:
                code = ast.unparse(target)
                if len(code) > 60:
                    code = code[:57] + "..."
                snippets.append(code)
            except Exception:
                snippets.append(type(target).__name__)
        return snippets

    def to_dict(self) -> Dict[str, Any]:
        snippets = self.statement_snippets()
        return {
            "id": self.block_id,
            "scope_id": self.scope_id,
            "block_type": self.block_type,
            "label": self.label or (snippets[0] if snippets else self.block_type),
            "statements": snippets,
            "statement_count": self.statement_count,
            "lineno": self.lineno,
            "end_lineno": self.end_lineno,
            "is_unreachable": self.is_unreachable,
            "terminator_type": self.terminator_type,
        }


class CFGEdge:
    """Represents a directed transfer of control between basic blocks."""

    def __init__(
        self,
        edge_id: str,
        source: str,
        target: str,
        edge_type: CFGEdgeType,
        label: Optional[str] = None,
    ):
        self.edge_id = edge_id
        self.source = source
        self.target = target
        self.edge_type: CFGEdgeType = edge_type
        self.label = label

    def to_dict(self) -> Dict[str, Any]:
        return {
            "id": self.edge_id,
            "source": self.source,
            "target": self.target,
            "edge_type": self.edge_type,
            "label": self.label,
        }


class ControlFlowGraph:
    """Represents a complete, validated control flow graph for a procedural or module scope."""

    def __init__(
        self,
        scope_id: str,
        name: str,
        scope_type: str,
        entry_id: str,
        exit_id: str,
        lineno: Optional[int] = None,
        end_lineno: Optional[int] = None,
    ):
        self.scope_id = scope_id
        self.name = name
        self.scope_type = scope_type
        self.entry_id = entry_id
        self.exit_id = exit_id
        self.lineno = lineno
        self.end_lineno = end_lineno
        self.nodes: Dict[str, BasicBlock] = {}
        self.edges: List[CFGEdge] = []
        self.cyclomatic_status: Literal["COMPLETE", "PARTIAL", "UNSUPPORTED"] = "COMPLETE"
        self.cyclomatic_complexity: Optional[int] = None
        self.graph_cyclomatic: Optional[int] = None
        self.decision_cyclomatic: Optional[int] = None
        self.cyclomatic_discrepancy: Optional[int] = None
        self.risk_rank: Optional[Literal["A", "B", "C", "D", "E", "F"]] = None
        self.is_provisional: bool = False
        self.total_nodes: int = 0
        self.total_edges: int = 0
        self.reachable_nodes: int = 0
        self.reachable_edges: int = 0
        self.unreachable_basic_blocks: int = 0
        self.decision_points: Dict[str, int] = {}
        self.limitations: List[str] = []

    def to_dict(self) -> Dict[str, Any]:
        return {
            "func_id": self.scope_id,
            "name": self.name,
            "qualified_name": self.name,
            "scope_type": self.scope_type,
            "cyclomatic_status": self.cyclomatic_status,
            "cyclomatic_complexity": self.cyclomatic_complexity,
            "graph_cyclomatic": self.graph_cyclomatic,
            "decision_cyclomatic": self.decision_cyclomatic,
            "cyclomatic_discrepancy": self.cyclomatic_discrepancy,
            "risk_rank": self.risk_rank,
            "is_provisional": self.is_provisional,
            "total_nodes": self.total_nodes,
            "total_edges": self.total_edges,
            "reachable_nodes": self.reachable_nodes,
            "reachable_edges": self.reachable_edges,
            "unreachable_basic_blocks": self.unreachable_basic_blocks,
            "decision_points": self.decision_points,
            "nodes": [node.to_dict() for node in self.nodes.values()],
            "edges": [edge.to_dict() for edge in self.edges],
            "limitations": self.limitations,
        }


class _LoopContext:
    def __init__(self, header_id: str, exit_id: str, else_id: Optional[str] = None):
        self.header_id = header_id
        self.exit_id = exit_id
        self.else_id = else_id


class _TryContext:
    def __init__(self, handlers, is_star: bool):
        self.handlers = handlers
        self.is_star = is_star
        # except* handlers and unmatched subgroups share a deferred final
        # exception outcome that is dispatched after all clauses complete.
        self.outcome_blocks: List[str] = []
        self.outcome_roots: List[ExceptionComposition] = []
        self.outcome_uncertain: bool = False


class _StarHandlerCapture:
    def __init__(
        self,
        context: _TryContext,
        boundary_try_depth: int,
        lineno: Optional[int],
        cleanup_depth: int = 0,
    ):
        self.context = context
        self.boundary_try_depth = boundary_try_depth
        self.lineno = lineno
        self.cleanup_depth = cleanup_depth


class _CleanupContext:
    def __init__(
        self,
        loop_depth: int,
        try_depth: int = 0,
        edge_type: str = "finally_cleanup",
        owner_try: Optional[_TryContext] = None,
        is_known_suppress: bool = False,
        suppressed_types: Tuple[Any, ...] = (),
        suppression_uncertain: bool = False,
    ):
        self.loop_depth = loop_depth
        self.try_depth = try_depth
        self.edge_type = edge_type
        self.owner_try = owner_try
        self.is_known_suppress = is_known_suppress
        self.suppressed_types = suppressed_types
        self.suppression_uncertain = suppression_uncertain
        self.saw_arbitrary_exception = False
        self.saw_uncertain_suppression = False
        # Maps (edge_type, target_id, label, target_try_depth, may_suppress_ids) -> list of source block_ids
        self.pending_transfers: Dict[
            Tuple[str, str, str, Optional[int], Tuple[int, ...]], List[str]
        ] = {}

    def add_pending(
        self,
        source_block_id: str,
        edge_type: str,
        target_id: str,
        label: str,
        target_try_depth: Optional[int],
        may_suppress_ids: Tuple[int, ...] = (),
    ) -> None:
        key = (edge_type, target_id, label, target_try_depth, may_suppress_ids)
        sources = self.pending_transfers.setdefault(key, [])
        if source_block_id not in sources:
            sources.append(source_block_id)


class CFGBuilder:
    """Constructs control flow graphs with maximal straight-line basic block decomposition."""

    def __init__(self, scope_id: str, name: str, scope_type: str, lineno: Optional[int] = None, end_lineno: Optional[int] = None):
        self.scope_id = scope_id
        self.name = name
        self.scope_type = scope_type
        self.lineno = lineno
        self.end_lineno = end_lineno

        self.block_counter = 0
        self.edge_counter = 0

        self.entry_id = f"{scope_id}_entry"
        self.exit_id = f"{scope_id}_exit"

        self.cfg = ControlFlowGraph(
            scope_id=scope_id,
            name=name,
            scope_type=scope_type,
            entry_id=self.entry_id,
            exit_id=self.exit_id,
            lineno=lineno,
            end_lineno=end_lineno,
        )

        # Create entry and exit sentinels
        self.entry_block = self._create_block(block_type="entry", label="ENTRY", lineno=lineno, custom_id=self.entry_id)
        self.exit_block = self._create_block(block_type="exit", label="EXIT", lineno=end_lineno, custom_id=self.exit_id)

        self.loop_stack: List[_LoopContext] = []
        self.try_stack: List[_TryContext] = []
        self.cleanup_stack: List[_CleanupContext] = []
        self.star_capture_stack: List[_StarHandlerCapture] = []
        self.decision_points: Dict[str, int] = {}
        self.limitations: List[str] = []
        self.expr_temp_counter = 0
        self.scope_names: Set[str] = set()
        self.exception_types = None
        self.exception_scope = None
        self.function_index = None
        self.scope_node = None
        self.delegation_resolver: Optional[DelegationResolver] = None

    def _collect_scope_names(self, body: List[ast.stmt]) -> Set[str]:
        names: Set[str] = set()
        for stmt in body:
            for node in ast.walk(stmt):
                if isinstance(node, ast.Name):
                    names.add(node.id)
                elif isinstance(node, ast.arg):
                    names.add(node.arg)
                elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                    names.add(node.name)
                elif isinstance(node, ast.ExceptHandler) and node.name:
                    names.add(node.name)
                elif isinstance(node, ast.alias):
                    names.add(node.asname or node.name)
                elif hasattr(ast, "MatchAs") and isinstance(node, ast.MatchAs) and node.name:
                    names.add(node.name)
                elif hasattr(ast, "MatchStar") and isinstance(node, ast.MatchStar) and node.name:
                    names.add(node.name)
                elif hasattr(ast, "MatchMapping") and isinstance(node, ast.MatchMapping) and node.rest:
                    names.add(node.rest)
        return names

    def _create_block(
        self,
        block_type: CFGBlockType = "basic_block",
        label: str = "",
        lineno: Optional[int] = None,
        custom_id: Optional[str] = None,
        is_unreachable: bool = False,
    ) -> BasicBlock:
        if custom_id:
            bid = custom_id
        else:
            bid = f"{self.scope_id}_b{self.block_counter}"
            self.block_counter += 1

        block = BasicBlock(
            block_id=bid,
            scope_id=self.scope_id,
            block_type=block_type,
            label=label,
            lineno=lineno,
            is_unreachable=is_unreachable,
        )
        self.cfg.nodes[bid] = block
        return block

    def _add_edge(
        self,
        source: str,
        target: str,
        edge_type: CFGEdgeType,
        label: Optional[str] = None,
    ) -> CFGEdge:
        eid = f"edge_{source}_to_{target}_{self.edge_counter}_{edge_type}"
        self.edge_counter += 1
        edge = CFGEdge(edge_id=eid, source=source, target=target, edge_type=edge_type, label=label)
        self.cfg.edges.append(edge)
        return edge

    def _record_decision(self, kind: str, count: int = 1):
        self.decision_points[kind] = self.decision_points.get(kind, 0) + count

    def _add_limitation(self, limitation: str):
        if limitation not in self.limitations:
            self.limitations.append(limitation)
        if self.cfg.cyclomatic_status != "UNSUPPORTED":
            self.cfg.cyclomatic_status = "PARTIAL"

    def mark_unsupported(self, reason: str):
        """Marks the scope cyclomatic status as UNSUPPORTED and records the diagnostic limitation."""
        self.cfg.cyclomatic_status = "UNSUPPORTED"
        if reason not in self.limitations:
            self.limitations.append(reason)

    def _next_expr_temp(self) -> str:
        while True:
            tid = f"__cfg_tmp_{self.expr_temp_counter}__"
            self.expr_temp_counter += 1
            if tid not in self.scope_names:
                self.scope_names.add(tid)
                return tid

    def _get_eval_children(self, node: ast.AST):
        """Yields (child_node, setter_fn) for an AST expression node in Python's evaluation order."""
        if isinstance(node, (ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp, ast.Lambda)):
            return

        if isinstance(node, ast.Call):
            yield (node.func, lambda v: setattr(node, 'func', v))
            for i, arg in enumerate(node.args):
                yield (arg, lambda v, idx=i: node.args.__setitem__(idx, v))
            for kw in node.keywords:
                yield (kw.value, lambda v, k=kw: setattr(k, 'value', v))

        elif isinstance(node, ast.Subscript):
            yield (node.value, lambda v: setattr(node, 'value', v))
            yield (node.slice, lambda v: setattr(node, 'slice', v))

        elif isinstance(node, ast.Attribute):
            yield (node.value, lambda v: setattr(node, 'value', v))

        elif isinstance(node, ast.BinOp):
            yield (node.left, lambda v: setattr(node, 'left', v))
            yield (node.right, lambda v: setattr(node, 'right', v))

        elif isinstance(node, ast.UnaryOp):
            yield (node.operand, lambda v: setattr(node, 'operand', v))

        elif isinstance(node, ast.Compare):
            yield (node.left, lambda v: setattr(node, 'left', v))
            for i, comp in enumerate(node.comparators):
                yield (comp, lambda v, idx=i: node.comparators.__setitem__(idx, v))

        elif isinstance(node, (ast.Tuple, ast.List, ast.Set)):
            for i, elt in enumerate(node.elts):
                yield (elt, lambda v, idx=i: node.elts.__setitem__(idx, v))

        elif isinstance(node, ast.Dict):
            for i in range(len(node.keys)):
                k = node.keys[i]
                if k is not None:
                    yield (k, lambda v, idx=i: node.keys.__setitem__(idx, v))
                yield (node.values[i], lambda v, idx=i: node.values.__setitem__(idx, v))

        elif isinstance(node, ast.IfExp):
            yield (node.test, lambda v: setattr(node, 'test', v))

        elif isinstance(node, ast.BoolOp):
            yield (node.values[0], lambda v: node.values.__setitem__(0, v))

        elif isinstance(node, ast.NamedExpr):
            yield (node.value, lambda v: setattr(node, 'value', v))

        elif isinstance(node, ast.Starred):
            yield (node.value, lambda v: setattr(node, 'value', v))

        elif isinstance(node, ast.Return):
            if node.value is not None:
                yield (node.value, lambda v: setattr(node, 'value', v))

        elif isinstance(node, ast.Assign):
            yield (node.value, lambda v: setattr(node, 'value', v))

        elif isinstance(node, ast.AnnAssign):
            if node.value is not None:
                yield (node.value, lambda v: setattr(node, 'value', v))

        elif isinstance(node, ast.AugAssign):
            yield (node.target, lambda v: setattr(node, 'target', v))
            yield (node.value, lambda v: setattr(node, 'value', v))

        elif isinstance(node, ast.Expr):
            yield (node.value, lambda v: setattr(node, 'value', v))

        elif isinstance(node, ast.Assert):
            yield (node.test, lambda v: setattr(node, 'test', v))
            if node.msg is not None:
                yield (node.msg, lambda v: setattr(node, 'msg', v))

        elif isinstance(node, ast.If):
            yield (node.test, lambda v: setattr(node, 'test', v))

    def _contains_branch(self, node: ast.AST) -> bool:
        """Checks if an AST node contains an embedded BoolOp or IfExp branch."""
        for child in ast.walk(node):
            if child is not node and isinstance(child, (ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp, ast.Lambda)):
                continue
            if isinstance(child, (ast.BoolOp, ast.IfExp)):
                return True
        return False

    def _extract_first_branch(self, stmt: ast.stmt):
        """Walks stmt in Python evaluation order and extracts the first branching expression.

        Hoists any non-atomic prefix expressions evaluated before the branch into pre-statements.
        Replaces the branching expression with a temporary variable reference.
        Returns (pre_stmts, branch_node, branch_temp, post_stmt) or None if no branch is present.
        """
        if not self._contains_branch(stmt):
            return None

        # Do not decompose top-level BoolOp in Assert (handled directly by _handle_assert)
        if isinstance(stmt, ast.Assert) and isinstance(stmt.test, ast.BoolOp):
            return None
        # Also do not decompose top-level not(BoolOp) in Assert (handled directly by _handle_assert)
        if (isinstance(stmt, ast.Assert) and isinstance(stmt.test, ast.UnaryOp)
                and isinstance(stmt.test.op, ast.Not) and isinstance(stmt.test.operand, ast.BoolOp)):
            return None
        # Do not decompose top-level BoolOp, IfExp, or chained Compare in If (handled directly by _handle_if)
        if isinstance(stmt, ast.If) and (
            isinstance(stmt.test, (ast.BoolOp, ast.IfExp))
            or (isinstance(stmt.test, ast.Compare) and len(stmt.test.ops) > 1)
        ):
            return None

        # Short-circuit expressions containing yields need conditional
        # suspension paths, which embedded-branch lowering cannot model.
        def contains_yield(node):
            if isinstance(node, (ast.Lambda, ast.ListComp, ast.SetComp,
                                 ast.DictComp, ast.GeneratorExp)):
                return False
            if isinstance(node, (ast.Yield, ast.YieldFrom)):
                return True
            return any(
                contains_yield(child)
                for child in ast.iter_child_nodes(node)
            )

        def has_yielding_boolop(node):
            if isinstance(node, (ast.Lambda, ast.ListComp, ast.SetComp,
                                 ast.DictComp, ast.GeneratorExp)):
                return False
            if isinstance(node, ast.BoolOp) and contains_yield(node):
                return True
            return any(
                has_yielding_boolop(child)
                for child in ast.iter_child_nodes(node)
            )

        if has_yielding_boolop(stmt):
            return None

        pre_stmts: List[ast.stmt] = []
        stmt_copy = copy.deepcopy(stmt)
        # Preserve original statement reference for snippet unparsing
        stmt_copy._original_stmt = getattr(stmt, "_original_stmt", stmt)

        def visit(node, setter):
            if isinstance(node, (ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp, ast.Lambda)):
                return None

            if isinstance(node, ast.IfExp):
                sub = visit(node.test, lambda v: setattr(node, 'test', v))
                if sub is not None:
                    return sub
                b_temp = self._next_expr_temp()
                temp_node = InternalTempRef(temp_id=b_temp)
                ast.copy_location(temp_node, node)
                setter(temp_node)
                return (node, b_temp)

            if isinstance(node, ast.BoolOp):
                sub = visit(node.values[0], lambda v: node.values.__setitem__(0, v))
                if sub is not None:
                    return sub
                b_temp = self._next_expr_temp()
                temp_node = InternalTempRef(temp_id=b_temp)
                ast.copy_location(temp_node, node)
                setter(temp_node)
                return (node, b_temp)

            for child, child_setter in self._get_eval_children(node):
                if self._contains_branch(child):
                    return visit(child, child_setter)
                else:
                    if not _is_atomic(child) and not isinstance(child, (ast.Name, ast.Constant)):
                        t_name = self._next_expr_temp()
                        assign = ast.Assign(
                            targets=[ast.Name(id=t_name, ctx=ast.Store())],
                            value=copy.deepcopy(child),
                        )
                        assign.is_synthetic = True
                        ast.copy_location(assign, child)
                        ast.fix_missing_locations(assign)
                        pre_stmts.append(assign)
                        t_ref = InternalTempRef(temp_id=t_name)
                        ast.copy_location(t_ref, child)
                        child_setter(t_ref)

            return None

        branch_info = visit(stmt_copy, lambda v: None)
        if branch_info is None:
            return None

        branch_node, branch_temp = branch_info
        return pre_stmts, branch_node, branch_temp, stmt_copy

    def build_from_body(self, body: List[ast.stmt]) -> ControlFlowGraph:
        """Builds the CFG for the provided sequence of statements."""
        self.scope_names = self._collect_scope_names(body)
        if self.exception_types is None:
            synthetic_mod = ast.Module(body=body, type_ignores=[])
            self.exception_types = ExceptionTypes(synthetic_mod)
            self.exception_scope = self.exception_types.scopes[synthetic_mod]
        if not body:
            # Empty scope: Entry -> Exit
            self._add_edge(self.entry_id, self.exit_id, edge_type="fallthrough")
            self._validate_and_finalize()
            return self.cfg

        first_block = self._create_block(block_type="basic_block", label="Start")
        self._add_edge(self.entry_id, first_block.block_id, edge_type="entry")

        final_block = self._build_statements(body, current_block=first_block)

        if final_block and not final_block.is_unreachable:
            if final_block.terminator_type == "fallthrough":
                self._add_edge(final_block.block_id, self.exit_id, edge_type="fallthrough")

        self._validate_and_finalize()
        return self.cfg

    def _build_statements(
        self,
        stmts: List[ast.stmt],
        current_block: BasicBlock,
    ) -> Optional[BasicBlock]:
        curr: Optional[BasicBlock] = current_block

        for i, stmt in enumerate(stmts):
            if curr is None or curr.terminator_type in ("return", "raise", "break", "continue"):
                if curr is None or not curr.is_unreachable:
                    # Switch to dead code block for remaining statements
                    dead_block = self._create_block(block_type="basic_block", label="Unreachable Dead Code", is_unreachable=True)
                    curr = dead_block
                curr.add_statement(stmt)
                continue

            if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                # Declarations count as atomic statements in enclosing scope; bodies are not traversed here
                curr.add_statement(stmt)
                continue

            # Model generator suspension points before lowering the statement.
            # Only expressions evaluated by this statement are inspected; nested
            # statement bodies and nested generator scopes are handled separately.
            for yield_node in self._get_statement_yields(stmt):
                if isinstance(yield_node, ast.YieldFrom):
                    curr = self._handle_delegation(yield_node, curr)
                    continue
                suspension = self._create_block(
                    block_type="yield_suspension", label="yield suspension",
                    lineno=getattr(yield_node, "lineno", getattr(stmt, "lineno", None)),
                )
                continuation = self._create_block(
                    block_type="basic_block", label="resume after yield",
                    lineno=getattr(yield_node, "lineno", getattr(stmt, "lineno", None)),
                )
                self._add_edge(curr.block_id, suspension.block_id, "yield_suspend", "generator suspended")
                self._add_edge(suspension.block_id, continuation.block_id, "yield_resume", "next generator advancement")
                curr = continuation

            # Check if this statement has an embedded branching expression requiring lowering
            branch_info = self._extract_first_branch(stmt)
            if branch_info is not None:
                pre_stmts, branch_node, branch_temp, post_stmt = branch_info

                # 1. Execute pre-statements in curr
                for pre in pre_stmts:
                    self._inspect_statement_expressions(pre)
                    curr.add_statement(pre)

                # 2. Lower branch_node
                if isinstance(branch_node, ast.IfExp):
                    assign_true = ast.Assign(targets=[ast.Name(id=branch_temp, ctx=ast.Store())], value=copy.deepcopy(branch_node.body))
                    assign_false = ast.Assign(targets=[ast.Name(id=branch_temp, ctx=ast.Store())], value=copy.deepcopy(branch_node.orelse))
                    assign_true.is_synthetic = True
                    assign_false.is_synthetic = True
                    ast.copy_location(assign_true, branch_node.body)
                    ast.copy_location(assign_false, branch_node.orelse)
                    ast.fix_missing_locations(assign_true)
                    ast.fix_missing_locations(assign_false)

                    if_node = ast.If(test=copy.deepcopy(branch_node.test), body=[assign_true], orelse=[assign_false])
                    ast.copy_location(if_node, branch_node)
                    if_node._decision_kind = "if_exp"

                elif isinstance(branch_node, ast.BoolOp):
                    first = branch_node.values[0]
                    rest = branch_node.values[1] if len(branch_node.values) == 2 else ast.BoolOp(op=branch_node.op, values=branch_node.values[1:])
                    assign_init = ast.Assign(targets=[ast.Name(id=branch_temp, ctx=ast.Store())], value=copy.deepcopy(first))
                    assign_init.is_synthetic = True
                    ast.copy_location(assign_init, first)
                    ast.fix_missing_locations(assign_init)
                    self._inspect_statement_expressions(assign_init)
                    curr.add_statement(assign_init)

                    if isinstance(branch_node.op, ast.And):
                        assign_then = ast.Assign(targets=[ast.Name(id=branch_temp, ctx=ast.Store())], value=copy.deepcopy(rest))
                        assign_then.is_synthetic = True
                        ast.copy_location(assign_then, rest)
                        ast.fix_missing_locations(assign_then)
                        if_node = ast.If(test=ast.Name(id=branch_temp, ctx=ast.Load()), body=[assign_then], orelse=[])
                        ast.copy_location(if_node, branch_node)
                        if_node._decision_kind = "and"
                    else:
                        assign_else = ast.Assign(targets=[ast.Name(id=branch_temp, ctx=ast.Store())], value=copy.deepcopy(rest))
                        assign_else.is_synthetic = True
                        ast.copy_location(assign_else, rest)
                        ast.fix_missing_locations(assign_else)
                        if_node = ast.If(test=ast.Name(id=branch_temp, ctx=ast.Load()), body=[ast.Pass()], orelse=[assign_else])
                        ast.copy_location(if_node, branch_node)
                        if_node._decision_kind = "or"

                    if_node._condition_label = ast.unparse(first)
                    if_node._condition_expr = first

                join_block = self._handle_if(if_node, curr)
                # Continue building remaining statements from join_block
                return self._build_statements([post_stmt] + stmts[i+1:], current_block=join_block)

            # Standard statement dispatch
            if isinstance(stmt, ast.Return):
                curr = self._handle_return(stmt, curr)

            elif isinstance(stmt, ast.Raise):
                curr = self._handle_raise(stmt, curr)

            elif isinstance(stmt, ast.Break):
                curr = self._handle_break(stmt, curr)

            elif isinstance(stmt, ast.Continue):
                curr = self._handle_continue(stmt, curr)

            elif isinstance(stmt, ast.If):
                curr = self._handle_if(stmt, curr)

            elif isinstance(stmt, (ast.For, ast.AsyncFor, ast.While)):
                curr = self._handle_loop(stmt, curr)

            elif isinstance(stmt, ast.Assert):
                curr = self._handle_assert(stmt, curr)

            elif isinstance(stmt, (ast.With, ast.AsyncWith)):
                curr = self._handle_with(stmt, curr)

            elif isinstance(stmt, (ast.Try, getattr(ast, "TryStar", ast.Try))):
                curr = self._handle_try(stmt, curr)

            elif hasattr(ast, "Match") and isinstance(stmt, ast.Match):
                curr = self._handle_match(stmt, curr)

            else:
                self._inspect_statement_expressions(stmt)
                curr.add_statement(stmt)

        return curr


    @staticmethod
    def _is_irrefutable_match_pattern(pattern: ast.pattern) -> bool:
        """Return whether a match pattern is statically irrefutable.

        Capture/wildcard patterns, aliases of irrefutable patterns, and OR
        patterns containing an irrefutable alternative cannot fail to match.
        Other pattern forms remain conservative because their shape/value
        depends on the subject at runtime.
        """
        if isinstance(pattern, ast.MatchAs):
            return (
                pattern.pattern is None
                or CFGBuilder._is_irrefutable_match_pattern(pattern.pattern)
            )
        if isinstance(pattern, ast.MatchOr):
            return any(CFGBuilder._is_irrefutable_match_pattern(p) for p in pattern.patterns)
        return False

    @staticmethod
    def _extract_static_literal(node: ast.AST) -> Tuple[bool, Any]:
        """Extracts a safe primitive literal value without executing any code."""
        if isinstance(node, ast.Constant) and type(node.value) in (int, float, str, bytes, bool, type(None)):
            return True, node.value
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)):
            if isinstance(node.operand, ast.Constant) and type(node.operand.value) in (int, float):
                val = node.operand.value
                return True, (-val if isinstance(node.op, ast.USub) else +val)
        return False, None

    @classmethod
    def _eval_static_match_pattern(cls, subject_known: bool, subject_val: Any, pattern: ast.AST) -> Optional[bool]:
        """Conservatively evaluates whitelisted literal/singleton/OR/irrefutable match patterns."""
        match_as = getattr(ast, "MatchAs", None)
        match_singleton = getattr(ast, "MatchSingleton", None)
        match_value = getattr(ast, "MatchValue", None)
        match_or = getattr(ast, "MatchOr", None)

        if match_as is not None and isinstance(pattern, match_as):
            if pattern.pattern is None:
                return True
            return cls._eval_static_match_pattern(subject_known, subject_val, pattern.pattern)

        if match_singleton is not None and isinstance(pattern, match_singleton):
            if not subject_known:
                return None
            return subject_val is pattern.value

        if match_value is not None and isinstance(pattern, match_value):
            if not subject_known:
                return None
            pat_ok, pat_val = cls._extract_static_literal(pattern.value)
            if not pat_ok:
                return None
            return subject_val == pat_val

        if match_or is not None and isinstance(pattern, match_or):
            outcomes = [cls._eval_static_match_pattern(subject_known, subject_val, sub) for sub in pattern.patterns]
            if any(o is True for o in outcomes):
                return True
            if all(o is False for o in outcomes):
                return False
            return None

        return None

    @classmethod
    def _eval_static_guard(cls, guard: Optional[ast.AST]) -> Optional[bool]:
        """Conservatively evaluates side-effect-free literal guard expressions."""
        if guard is None:
            return True
        ok, val = cls._extract_static_literal(guard)
        if ok:
            return bool(val)
        if isinstance(guard, ast.UnaryOp) and isinstance(guard.op, ast.Not):
            inner = cls._eval_static_guard(guard.operand)
            return (not inner) if inner is not None else None
        if isinstance(guard, ast.BoolOp):
            if isinstance(guard.op, ast.And):
                saw_none = False
                for v in guard.values:
                    r = cls._eval_static_guard(v)
                    if r is False:
                        return False
                    if r is None:
                        saw_none = True
                return None if saw_none else True
            if isinstance(guard.op, ast.Or):
                saw_none = False
                for v in guard.values:
                    r = cls._eval_static_guard(v)
                    if r is True:
                        return True
                    if r is None:
                        saw_none = True
                return None if saw_none else False
        if isinstance(guard, ast.Compare):
            left_ok, left_val = cls._extract_static_literal(guard.left)
            if not left_ok:
                return None
            curr = left_val
            for op, comp in zip(guard.ops, guard.comparators):
                right_ok, right_val = cls._extract_static_literal(comp)
                if not right_ok:
                    return None
                try:
                    if isinstance(op, ast.Eq):
                        res = curr == right_val
                    elif isinstance(op, ast.NotEq):
                        res = curr != right_val
                    elif isinstance(op, ast.Lt):
                        res = curr < right_val
                    elif isinstance(op, ast.LtE):
                        res = curr <= right_val
                    elif isinstance(op, ast.Gt):
                        res = curr > right_val
                    elif isinstance(op, ast.GtE):
                        res = curr >= right_val
                    elif isinstance(op, ast.Is):
                        res = curr is right_val
                    elif isinstance(op, ast.IsNot):
                        res = curr is not right_val
                    else:
                        return None
                except TypeError:
                    return None
                if not res:
                    return False
                curr = right_val
            return True
        return None

    def _handle_match(self, stmt: ast.Match, curr: BasicBlock) -> Optional[BasicBlock]:
        """Build a conservative, source-ordered CFG for a PEP 634 match statement.

        Decision convention: each refutable case contributes one binary
        match_case decision; each guard contributes one match_guard decision.
        An OR pattern is one case predicate (not one decision per alternative),
        while an irrefutable capture/wildcard contributes no pattern-failure
        decision. Guard-false flow continues with the next case. Pattern
        matching and capture side effects are never executed.
        """
        self._add_limitation(
            "Match pattern predicates are represented as opaque static tests; "
            "runtime matching and capture side effects are not evaluated"
        )

        subject_text = ast.unparse(stmt.subject)
        subject_block = self._create_block(
            block_type="basic_block",
            label=f"match subject: {subject_text}",
            lineno=stmt.lineno,
        )
        subject_block.statements.append(copy.deepcopy(stmt.subject))
        self._add_edge(curr.block_id, subject_block.block_id, edge_type="fallthrough")

        join_block = self._create_block(
            block_type="basic_block",
            label="Match Join",
            lineno=getattr(stmt, "end_lineno", stmt.lineno),
        )

        if not stmt.cases:
            self._add_edge(subject_block.block_id, join_block.block_id, edge_type="fallthrough")
            return join_block

        supported_pattern_types = tuple(
            pattern_type
            for name in (
                "MatchValue",
                "MatchSingleton",
                "MatchSequence",
                "MatchMapping",
                "MatchClass",
                "MatchStar",
                "MatchAs",
                "MatchOr",
            )
            if (pattern_type := getattr(ast, name, None)) is not None
        )
        pattern_base = getattr(ast, "pattern", None)

        # Pre-create pattern headers so every failure edge can point to the
        # next case without depending on body-construction order.
        pattern_blocks: List[BasicBlock] = []
        irrefutable_patterns: List[bool] = []
        for index, case in enumerate(stmt.cases, start=1):
            pattern_text = ast.unparse(case.pattern)
            pattern_block = self._create_block(
                block_type="branch_header",
                label=f"match case {index}: {pattern_text}",
                lineno=getattr(case.pattern, "lineno", stmt.lineno),
            )
            pattern_block.statements.append(copy.deepcopy(case.pattern))
            pattern_blocks.append(pattern_block)

            is_irrefutable = self._is_irrefutable_match_pattern(case.pattern)
            irrefutable_patterns.append(is_irrefutable)

            if pattern_base is not None:
                for node in ast.walk(case.pattern):
                    if (
                        isinstance(node, pattern_base)
                        and not isinstance(node, supported_pattern_types)
                    ):
                        self._add_limitation(
                            f"Unsupported match pattern form {type(node).__name__} "
                            "is represented as an opaque case test"
                        )

        self._add_edge(subject_block.block_id, pattern_blocks[0].block_id, edge_type="fallthrough")
        subject_known, subject_val = self._extract_static_literal(stmt.subject)

        for index, (case, pattern_block, is_irrefutable) in enumerate(
            zip(stmt.cases, pattern_blocks, irrefutable_patterns), start=1
        ):
            next_case_id = (
                pattern_blocks[index].block_id
                if index < len(pattern_blocks)
                else join_block.block_id
            )
            case_body = self._create_block(
                block_type="basic_block",
                label=f"Match case {index} body",
                lineno=getattr(case.pattern, "lineno", stmt.lineno),
            )

            pat_outcome = self._eval_static_match_pattern(subject_known, subject_val, case.pattern)
            guard_outcome = self._eval_static_guard(case.guard)

            if pat_outcome is False:
                self._add_edge(
                    pattern_block.block_id,
                    next_case_id,
                    edge_type="branch_false",
                    label="Pattern statically false; try next case",
                )
                self._build_statements(case.body, current_block=case_body)
                continue

            if guard_outcome is False:
                if not is_irrefutable and pat_outcome is None:
                    self._record_decision("match_case", 1)
                self._add_edge(
                    pattern_block.block_id,
                    next_case_id,
                    edge_type="branch_false",
                    label="Guard statically false; try next case",
                )
                self._build_statements(case.body, current_block=case_body)
                continue

            if case.guard is not None and guard_outcome is None:
                self._record_decision("match_guard", 1)
                guard_text = ast.unparse(case.guard)
                if isinstance(case.guard, ast.BoolOp):
                    guard_entry = self._build_boolean_expr(
                        expr=copy.deepcopy(case.guard),
                        true_target_id=case_body.block_id,
                        false_target_id=next_case_id,
                    )
                    guard_entry.label = f"match guard {index}: {guard_text}"
                    self._add_edge(
                        pattern_block.block_id,
                        guard_entry.block_id,
                        edge_type="branch_true",
                        label="Pattern matches",
                    )
                else:
                    guard_block = self._create_block(
                        block_type="branch_header",
                        label=f"match guard {index}: {guard_text}",
                        lineno=getattr(case.guard, "lineno", stmt.lineno),
                    )
                    guard_block.statements.append(copy.deepcopy(case.guard))
                    self._add_edge(
                        pattern_block.block_id,
                        guard_block.block_id,
                        edge_type="branch_true",
                        label="Pattern matches",
                    )
                    self._add_edge(
                        guard_block.block_id,
                        case_body.block_id,
                        edge_type="branch_true",
                        label="Guard true",
                    )
                    self._add_edge(
                        guard_block.block_id,
                        next_case_id,
                        edge_type="branch_false",
                        label="Guard false; try next case",
                    )

                self._inspect_statement_expressions(ast.Expr(value=copy.deepcopy(case.guard)))
            else:
                self._add_edge(
                    pattern_block.block_id,
                    case_body.block_id,
                    edge_type="branch_true",
                    label="Pattern matches",
                )

            if not is_irrefutable and pat_outcome is None:
                self._record_decision("match_case", 1)
                self._add_edge(
                    pattern_block.block_id,
                    next_case_id,
                    edge_type="branch_false",
                    label="Pattern does not match",
                )

            body_final = self._build_statements(case.body, current_block=case_body)
            if (
                body_final
                and not body_final.is_unreachable
                and body_final.terminator_type == "fallthrough"
            ):
                self._add_edge(
                    body_final.block_id,
                    join_block.block_id,
                    edge_type="fallthrough",
                    label=f"case {index} completes",
                )

        # If every case is irrefutable and every body terminates abruptly, the
        # join has no predecessor. Returning None preserves dead-code handling
        # for statements after the exhaustive match.
        if not any(edge.target == join_block.block_id for edge in self.cfg.edges):
            return None
        return join_block

    def _get_statement_yields(self, stmt: ast.stmt) -> List[ast.AST]:
        """Return yield expressions evaluated by this statement, in evaluation order.

        Nested statement bodies are deliberately excluded because their CFGs are
        built independently by the normal statement handlers. Comprehensions,
        generator expressions, and lambdas own separate execution scopes.
        """
        roots = []

        if isinstance(stmt, (ast.Return, ast.Expr)):
            if stmt.value is not None:
                roots.append(stmt.value)
        elif isinstance(stmt, ast.Raise):
            if stmt.exc is not None:
                roots.append(stmt.exc)
            if stmt.cause is not None:
                roots.append(stmt.cause)
        elif isinstance(stmt, ast.Assign):
            roots.append(stmt.value)
        elif isinstance(stmt, ast.AnnAssign):
            if stmt.value is not None:
                roots.append(stmt.value)
        elif isinstance(stmt, ast.AugAssign):
            roots.extend((stmt.target, stmt.value))
        elif isinstance(stmt, ast.If):
            roots.append(stmt.test)
        elif isinstance(stmt, (ast.For, ast.AsyncFor)):
            roots.append(stmt.iter)
        elif isinstance(stmt, ast.While):
            roots.append(stmt.test)
        elif isinstance(stmt, ast.Assert):
            roots.append(stmt.test)
            if stmt.msg is not None:
                roots.append(stmt.msg)
        elif isinstance(stmt, (ast.With, ast.AsyncWith)):
            roots.extend(item.context_expr for item in stmt.items)
        elif hasattr(ast, "Match") and isinstance(stmt, ast.Match):
            roots.append(stmt.subject)

        found = []

        def contains_yield(node: ast.AST) -> bool:
            if isinstance(node, (ast.Lambda, ast.ListComp, ast.SetComp,
                                 ast.DictComp, ast.GeneratorExp)):
                return False

            if isinstance(node, (ast.Yield, ast.YieldFrom)):
                return True

            return any(
                contains_yield(child)
                for child in ast.iter_child_nodes(node)
            )

        def visit(node: ast.AST):
            if isinstance(node, (ast.Lambda, ast.ListComp, ast.SetComp,
                                 ast.DictComp, ast.GeneratorExp)):
                return

            if isinstance(node, (ast.Yield, ast.YieldFrom)):
                if node.value is not None:
                    visit(node.value)
                found.append(node)
                return

            if isinstance(node, ast.BoolOp) and contains_yield(node):
                self._add_limitation(
                    "Yield expressions inside short-circuit Boolean expressions "
                    "are not modeled with conditional suspension paths; "
                    "the affected generator CFG is partial"
                )
                return

            if isinstance(node, ast.IfExp):
                visit(node.test)

                if contains_yield(node.body) or contains_yield(node.orelse):
                    self._add_limitation(
                        "conditional-expression branches containing yield expressions "
                        "are conservatively lowered; suspension behavior is not fully "
                        "modeled, so the affected generator CFG is partial"
                    )
                    return

                visit(node.body)
                visit(node.orelse)
                return

            for child in ast.iter_child_nodes(node):
                visit(child)

        for root in roots:
            # A while condition is evaluated again on every loop iteration.
            # The pre-statement suspension model cannot represent that path.
            if isinstance(stmt, ast.While) and root is stmt.test and contains_yield(root):
                self._add_limitation(
                    "Yield expressions in while conditions are not modeled on "
                    "the repeated loop-test path; the affected generator CFG is partial"
                )
                continue

            visit(root)

        return found

    @staticmethod
    def _iter_expr_nodes(node: ast.AST):
        """Yield AST nodes within the current scope, skipping nested def/class/lambda bodies."""
        stack = [node]
        while stack:
            curr = stack.pop()
            if isinstance(curr, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Lambda)):
                continue
            yield curr
            stack.extend(ast.iter_child_nodes(curr))

    def _inspect_statement_expressions(self, stmt: ast.stmt, skip_nested_scopes: bool = False):
        """Scans for embedded comprehensions, chained comparisons, or yields within non-branching statements."""
        nodes = self._iter_expr_nodes(stmt) if skip_nested_scopes else ast.walk(stmt)
        for node in nodes:

            if isinstance(node, (ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)):
                self._add_limitation("Comprehension loops and filters are summarized at basic-block level")
                self._record_decision("comprehension_for", len(node.generators))
                for gen in node.generators:
                    if gen.ifs:
                        self._record_decision("comprehension_if", len(gen.ifs))
            elif isinstance(node, ast.Compare) and len(node.ops) > 1:
                self._add_limitation("Chained comparison short-circuiting is summarized at basic-block level")
                self._record_decision("chained_comparison", len(node.ops) - 1)

    def _active_cleanup_for_transfer(
        self,
        is_loop_transfer: bool,
        target_try_depth: Optional[int] = None,
    ) -> Optional[_CleanupContext]:
        if not self.cleanup_stack:
            return None
        ctx = self.cleanup_stack[-1]
        if is_loop_transfer and len(self.loop_stack) > ctx.loop_depth:
            return None
        if target_try_depth is not None and ctx.try_depth < target_try_depth:
            return None
        return ctx

    def _route_abrupt_transfer(
        self,
        curr: BasicBlock,
        edge_type: str,
        target_id: str,
        label: str,
        is_loop_transfer: bool = False,
        target_try_depth: Optional[int] = None,
        may_suppress_ids: Tuple[int, ...] = (),
    ) -> None:
        capture = self.star_capture_stack[-1] if self.star_capture_stack else None
        if capture is not None and target_id in capture.context.outcome_blocks:
            # Handler exceptions go to their deferred outcome before the try's
            # surrounding finally blocks. Cleanups inside the handler still run.
            top = self.cleanup_stack[-1] if self.cleanup_stack else None
            if top is not None and top.edge_type == "with_cleanup":
                top.add_pending(
                    curr.block_id,
                    edge_type,
                    target_id,
                    label,
                    target_try_depth,
                    may_suppress_ids=may_suppress_ids,
                )
                return
            if top is not None and top.owner_try is not None:
                owner_depth = next(
                    (
                        depth
                        for depth, candidate in enumerate(self.try_stack, start=1)
                        if candidate is top.owner_try
                    ),
                    None,
                )
                if owner_depth is not None and owner_depth > capture.boundary_try_depth:
                    top.add_pending(
                        curr.block_id,
                        edge_type,
                        target_id,
                        label,
                        target_try_depth,
                        may_suppress_ids=may_suppress_ids,
                    )
                    return
            self._add_edge(curr.block_id, target_id, edge_type=edge_type, label=label)
            return
        ctx = self._active_cleanup_for_transfer(is_loop_transfer, target_try_depth=target_try_depth)
        if ctx is not None:
            ctx.add_pending(
                curr.block_id,
                edge_type,
                target_id,
                label,
                target_try_depth,
                may_suppress_ids=may_suppress_ids,
            )
        else:
            self._add_edge(curr.block_id, target_id, edge_type=edge_type, label=label)

    def _emit_specialized_cleanups(
        self,
        cleanup_ctx: _CleanupContext,
        block_type: str,
        label_prefix: str,
        body_stmts: Optional[List[ast.stmt]] = None,
        normal_cleanup_id: Optional[str] = None,
    ) -> None:
        suppress_target_id = f"__with_suppress_{id(cleanup_ctx)}__"
        for (edge_type, target_id, label, target_try_depth, may_suppress_ids), source_ids in cleanup_ctx.pending_transfers.items():
            if edge_type == "with_suppress" and target_id == suppress_target_id and normal_cleanup_id is not None:
                abrupt_cleanup = self._create_block(
                    block_type=block_type,
                    label=f"{label_prefix} (suppressed)",
                )
                for src_id in source_ids:
                    self._add_edge(
                        src_id,
                        abrupt_cleanup.block_id,
                        edge_type=cleanup_ctx.edge_type,
                        label="suppressed -> cleanup",
                    )
                self._add_edge(
                    abrupt_cleanup.block_id,
                    normal_cleanup_id,
                    edge_type="fallthrough",
                    label="suppressed",
                )
                continue

            abrupt_cleanup = self._create_block(
                block_type=block_type,
                label=f"{label_prefix} ({label})",
            )
            for src_id in source_ids:
                self._add_edge(
                    src_id,
                    abrupt_cleanup.block_id,
                    edge_type=cleanup_ctx.edge_type,
                    label=f"{label} -> cleanup",
                )
            fin_final = (
                self._build_statements(body_stmts, current_block=abrupt_cleanup)
                if body_stmts
                else abrupt_cleanup
            )
            if fin_final and not fin_final.is_unreachable and fin_final.terminator_type == "fallthrough":
                remaining_may_suppress = tuple(
                    cid for cid in may_suppress_ids if cid != id(cleanup_ctx)
                )
                self._route_abrupt_transfer(
                    fin_final,
                    edge_type=edge_type,
                    target_id=target_id,
                    label=label,
                    is_loop_transfer=(edge_type in ("break", "continue")),
                    target_try_depth=target_try_depth,
                    may_suppress_ids=remaining_may_suppress,
                )
                if id(cleanup_ctx) in may_suppress_ids and normal_cleanup_id is not None:
                    self._add_edge(
                        fin_final.block_id,
                        normal_cleanup_id,
                        edge_type="fallthrough",
                        label="suppressed (candidate)",
                    )

    def _handle_delegation(self, node: ast.YieldFrom, curr: BasicBlock) -> BasicBlock:
        """Summarize repeated delegate advancements, not a single yield."""
        profile = (
            self.delegation_resolver.resolve(self.scope_id, node.value)
            if self.delegation_resolver is not None else UNKNOWN
        )
        header = self._create_block(
            block_type="loop_header", label=f"yield from: {profile.description}", lineno=node.lineno,
        )
        continuation = self._create_block(
            block_type="basic_block", label="delegate exhausted", lineno=node.lineno,
        )
        self._add_edge(curr.block_id, header.block_id, "fallthrough", "evaluate delegate once")
        self._add_edge(header.block_id, continuation.block_id, "loop_exit", "delegate exhausted (StopIteration)")
        if profile.empty:
            return continuation
        suspension = self._create_block(
            block_type="yield_suspension", label="yield from suspension", lineno=node.lineno,
        )
        self._add_edge(header.block_id, suspension.block_id, "yield_suspend", "delegate yields item")
        self._add_edge(suspension.block_id, header.block_id, "yield_resume", "advance same delegate")
        # Exhaustion is distinct from a non-StopIteration failure. Candidate
        # propagation uses the existing try/cleanup machinery; no delegate
        # body or send/throw/close protocol is executed or simulated exactly.
        self._add_limitation(
            "yield from delegation summarizes normal iteration and candidate exception propagation; "
            "injected send/throw/close and exact delegate termination are not modeled"
        )
        if profile.kind == "unknown":
            self._add_limitation(f"yield from delegation unresolved: {profile.description}")
        for depth in range(len(self.try_stack), 0, -1):
            context = self.try_stack[depth - 1]
            for handler, target in context.handlers:
                self._route_abrupt_transfer(
                    header, "except_dispatch", target,
                    "delegate exception (candidate)", target_try_depth=depth,
                )
                if handler.type is None and not context.is_star:
                    return continuation
        self._route_abrupt_transfer(header, "raise", self.exit_id, "delegate exception (unhandled candidate)")
        return continuation

    def _handle_return(self, stmt: ast.Return, curr: BasicBlock) -> BasicBlock:
        self._inspect_statement_expressions(stmt)
        curr.add_statement(stmt)
        curr.terminator_type = "return"
        self._route_abrupt_transfer(curr, edge_type="return", target_id=self.exit_id, label="return")
        return curr

    def _raised_type(self, stmt: ast.Raise):
        expression = stmt.exc
        if self.exception_types is None or stmt.cause is not None:
            return None
        if isinstance(expression, ast.Call):
            if expression.keywords or not all(isinstance(arg, ast.Constant) for arg in expression.args):
                return None
            expression = expression.func
        resolved = self.exception_types.resolve(expression, self.exception_scope, stmt.lineno)
        return resolved[0] if resolved and resolved[1] else None

    def _handler_matches(self, handler, ancestors):
        if handler.type is None:
            return True
        if ancestors is None or self.exception_types is None:
            return None
        expressions = handler.type.elts if isinstance(handler.type, ast.Tuple) else [handler.type]
        candidates = [
            self.exception_types.resolve(expression, self.exception_scope, handler.lineno)
            for expression in expressions
        ]
        if any(candidate is None for candidate in candidates):
            return None
        return any(candidate[0][0] in ancestors for candidate in candidates)

    @classmethod
    def _composition_unknown(cls, node: ExceptionComposition) -> bool:
        if node.unknown_children:
            return True
        if node.children is None:
            return False
        return any(cls._composition_unknown(child) for child in node.children)

    @staticmethod
    def _composition_matches(handler_ids, node: ExceptionComposition) -> bool:
        if any(identity in node.ancestors for identity in handler_ids):
            return True
        if node.children:
            return any(CFGBuilder._composition_matches(handler_ids, child) for child in node.children)
        return False

    @classmethod
    def _consume_composition(cls, handler_ids, node: ExceptionComposition):
        """Return (matched, residual) for one except* clause on one member."""
        if any(identity in node.ancestors for identity in handler_ids):
            return True, None
        if not node.children:
            return False, node
        matched_any = False
        residual_children = []
        for child in node.children:
            matched, residual = cls._consume_composition(handler_ids, child)
            matched_any = matched_any or matched
            if residual is not None:
                residual_children.append(residual)
        if not matched_any:
            return False, node
        if not residual_children:
            return True, None
        return True, ExceptionComposition(
            node.ancestors,
            tuple(residual_children),
            unknown_children=node.unknown_children,
        )

    def _ensure_star_outcome_blocks(self, context: _TryContext, lineno: Optional[int]) -> List[str]:
        if not context.outcome_blocks:
            outcome = self._create_block(
                block_type="except_group_residual",
                label="except* handler outcome",
                lineno=lineno,
            )
            context.outcome_blocks.append(outcome.block_id)
        return list(context.outcome_blocks)

    def _route_to_capture_outcome(
        self,
        capture: _StarHandlerCapture,
        block: BasicBlock,
        roots: Optional[List[ExceptionComposition]],
        uncertain: bool,
        lineno: Optional[int],
        may_suppress_ids: Tuple[int, ...] = (),
    ) -> None:
        context = capture.context
        if uncertain:
            context.outcome_uncertain = True
        for root in roots or []:
            if root not in context.outcome_roots:
                if context.outcome_roots:
                    context.outcome_uncertain = True
                    self._add_limitation(
                        "Multiple handler-raised or residual exceptions may combine in an ExceptionGroup"
                    )
                context.outcome_roots.append(root)
        for target_id in self._ensure_star_outcome_blocks(context, lineno):
            self._route_abrupt_transfer(
                block,
                "except_group_residual",
                target_id,
                "except_group_residual (handler outcome)",
                may_suppress_ids=may_suppress_ids,
            )
        self._add_limitation(
            "Exceptions raised in except* handlers are combined with the final exception-group outcome"
        )

    def _resolve_with_item_suppression(
        self, item: ast.withitem, is_async: bool
    ) -> Tuple[bool, Tuple[Any, ...], bool, bool]:
        """Resolve whether a ``with`` item is a verified ``contextlib.suppress(...)`` call.

        Returns ``(is_known_suppress, suppressed_types, suppression_uncertain, clean_args)``.
        """
        from app.analyzers.function_index import TRUSTED_CONTEXT_MANAGERS

        if is_async or self.function_index is None:
            return False, (), False, False
        expr = item.context_expr
        if not isinstance(expr, ast.Call):
            return False, (), False, False
        origin = self.function_index.resolve_origin(expr.func, self.scope_node)
        if origin not in TRUSTED_CONTEXT_MANAGERS:
            return False, (), False, False

        if expr.keywords or any(isinstance(arg, ast.Starred) for arg in expr.args):
            return True, (), True, False

        if self.exception_types is None:
            return True, (), True, False

        suppressed: List[Any] = []

        def _collect_exception_arg(arg_expr: ast.expr) -> bool:
            if isinstance(arg_expr, ast.Tuple):
                return all(_collect_exception_arg(elt) for elt in arg_expr.elts)
            resolved = self.exception_types.resolve(
                arg_expr, self.exception_scope, getattr(arg_expr, "lineno", expr.lineno)
            )
            if resolved is None:
                return False
            suppressed.append(resolved[0][0])
            return True

        all_resolved = all(_collect_exception_arg(arg) for arg in expr.args)
        if not all_resolved:
            return True, tuple(suppressed), True, False
        return True, tuple(suppressed), False, True

    @staticmethod
    def _match_suppressed_types(
        ancestors: Optional[Tuple[Any, ...]],
        cleanup_ctx: _CleanupContext,
    ) -> Optional[bool]:
        if cleanup_ctx.suppression_uncertain:
            return None
        if not cleanup_ctx.suppressed_types:
            return False
        if ancestors is None:
            return None
        return any(exc_type in ancestors for exc_type in cleanup_ctx.suppressed_types)

    def _match_suppression_roots(
        self,
        residual_roots: Optional[List[ExceptionComposition]],
        cleanup_ctx: _CleanupContext,
    ) -> Optional[bool]:
        if cleanup_ctx.suppression_uncertain:
            return None
        if not cleanup_ctx.suppressed_types:
            return False
        if residual_roots is None:
            return None
        if any(root.is_group for root in residual_roots):
            # suppress() tests the wrapper exception type. Keep candidate
            # suppression paths conservative for exception-group compositions.
            return None
        if len(residual_roots) == 1:
            return self._match_suppressed_types(residual_roots[0].ancestors, cleanup_ctx)
        matches = [
            any(
                exc_type in root.ancestors
                for exc_type in cleanup_ctx.suppressed_types
            )
            for root in residual_roots
        ]
        if all(matches):
            return True
        if not any(matches):
            return False
        return None

    def _dispatch_exception(
        self,
        transfer_source: BasicBlock,
        residual_roots: Optional[List[ExceptionComposition]],
        uncertain: bool,
        max_depth: int,
        boundary_depth: int,
        cleanup_floor: int = 0,
    ) -> Tuple[str, BasicBlock, Tuple[int, ...]]:
        """Route an exception through try and context-manager cleanup contexts.

        Returns ``(status, source, may_suppress_ids)`` where status is
        ``handled``, ``deferred`` (stored on an ``except*`` final-outcome
        block), or ``unhandled``.
        """
        if uncertain:
            self._add_limitation("Explicit exception type or handler order could not be resolved statically")

        cleanup_idx = len(self.cleanup_stack) - 1
        may_suppress_ids: List[int] = []
        saw_arbitrary_cm = False
        has_group_roots = bool(
            residual_roots and any(root.is_group for root in residual_roots)
        )

        def _unwind_cleanups_until(min_try_depth: int) -> Optional[_CleanupContext]:
            nonlocal cleanup_idx, uncertain, saw_arbitrary_cm
            while (
                cleanup_idx >= cleanup_floor
                and self.cleanup_stack[cleanup_idx].try_depth >= min_try_depth
            ):
                c_ctx = self.cleanup_stack[cleanup_idx]
                cleanup_idx -= 1
                if c_ctx.edge_type != "with_cleanup":
                    continue
                if not c_ctx.is_known_suppress:
                    c_ctx.saw_arbitrary_exception = True
                    saw_arbitrary_cm = True
                    continue
                if saw_arbitrary_cm and (c_ctx.suppression_uncertain or c_ctx.suppressed_types):
                    # An inner unknown context manager's __exit__/__aexit__ may
                    # replace the raised exception before this outer suppress runs.
                    sup_match = None
                elif (
                    has_group_roots
                    and not c_ctx.suppression_uncertain
                    and not c_ctx.suppressed_types
                ):
                    # Exception-group compositions and context-manager
                    # suppression remain conservative even for suppress().
                    c_ctx.saw_uncertain_suppression = True
                    sup_match = False
                else:
                    sup_match = self._match_suppression_roots(residual_roots, c_ctx)
                if sup_match is True:
                    return c_ctx
                if sup_match is None:
                    c_ctx.saw_uncertain_suppression = True
                    may_suppress_ids.append(id(c_ctx))
                    uncertain = True
            return None

        for depth in range(max_depth, boundary_depth, -1):
            suppress_ctx = _unwind_cleanups_until(depth)
            if suppress_ctx is not None:
                self._route_abrupt_transfer(
                    transfer_source,
                    "with_suppress",
                    f"__with_suppress_{id(suppress_ctx)}__",
                    "raise",
                    target_try_depth=suppress_ctx.try_depth,
                    may_suppress_ids=tuple(may_suppress_ids),
                )
                return "handled", transfer_source, tuple(may_suppress_ids)

            context = self.try_stack[depth - 1]
            if context.is_star:
                statuses = []
                for handler, target in context.handlers:
                    if self.exception_types is not None:
                        resolved, ids, invalid = self.exception_types.resolve_except_star_handler_types(
                            handler, self.exception_scope
                        )
                    else:
                        resolved, ids, invalid = False, None, False
                    statuses.append((handler, target, resolved, ids, invalid))
                first_invalid = next(
                    (
                        index
                        for index, (_h, _t, resolved, _ids, invalid) in enumerate(statuses)
                        if resolved and invalid
                    ),
                    None,
                )
                active_statuses = statuses[:first_invalid] if first_invalid is not None else statuses
                if first_invalid is not None:
                    self._add_limitation(
                        "except* handlers cannot catch exception-group classes; invalid handler types raise TypeError"
                    )
                    uncertain = True
                unresolved = any(
                    not resolved for _h, _t, resolved, _ids, _inv in active_statuses
                )
                if uncertain or residual_roots is None or unresolved:
                    uncertain = True
                    self._add_limitation(
                        "Exception-group subgroup composition or handler matching could not be resolved statically"
                    )
                    for _handler, target, _resolved, _ids, _invalid in active_statuses:
                        self._route_abrupt_transfer(
                            transfer_source,
                            "except_group_match",
                            target,
                            "except_group_match (candidate)",
                            target_try_depth=depth,
                            may_suppress_ids=tuple(may_suppress_ids),
                        )
                    residual_block = self._create_block(
                        block_type="except_group_residual",
                        label="except* residual (candidate)",
                        lineno=transfer_source.lineno,
                    )
                    self._route_abrupt_transfer(
                        transfer_source,
                        "except_group_residual",
                        residual_block.block_id,
                        "except_group_residual (candidate)",
                        target_try_depth=depth,
                        may_suppress_ids=tuple(may_suppress_ids),
                    )
                    context.outcome_blocks.append(residual_block.block_id)
                    context.outcome_uncertain = True
                    return "deferred", residual_block, tuple(may_suppress_ids)

                residual = list(residual_roots)
                matched_any = False
                for _handler, target, _resolved, ids, _invalid in active_statuses:
                    if ids is None:
                        if residual:
                            matched_any = True
                            residual = []
                            self._route_abrupt_transfer(
                                transfer_source,
                                "except_group_match",
                                target,
                                "except_group_match (matched)",
                                target_try_depth=depth,
                                may_suppress_ids=tuple(may_suppress_ids),
                            )
                        continue
                    handler_matched = False
                    next_residual = []
                    for root in residual:
                        matched, remainder = self._consume_composition(ids, root)
                        handler_matched = handler_matched or matched
                        if remainder is not None:
                            next_residual.append(remainder)
                    if handler_matched:
                        matched_any = True
                        residual = next_residual
                        self._route_abrupt_transfer(
                            transfer_source,
                            "except_group_match",
                            target,
                            "except_group_match (matched)",
                            target_try_depth=depth,
                            may_suppress_ids=tuple(may_suppress_ids),
                        )
                if residual:
                    residual_block = self._create_block(
                        block_type="except_group_residual",
                        label="except* residual",
                        lineno=transfer_source.lineno,
                    )
                    self._route_abrupt_transfer(
                        transfer_source,
                        "except_group_residual",
                        residual_block.block_id,
                        "except_group_residual (residual)",
                        target_try_depth=depth,
                        may_suppress_ids=tuple(may_suppress_ids),
                    )
                    context.outcome_blocks.append(residual_block.block_id)
                    for root in residual:
                        if root not in context.outcome_roots:
                            context.outcome_roots.append(root)
                    return "deferred", residual_block, tuple(may_suppress_ids)
                if matched_any or not residual_roots:
                    return "handled", transfer_source, tuple(may_suppress_ids)
                continue

            if residual_roots is None:
                handler_ancestors = None
            else:
                handler_ancestors = residual_roots

            for handler, target in context.handlers:
                if handler_ancestors is None:
                    match = None
                else:
                    match = self._residual_handler_matches(handler, handler_ancestors)
                if match is False:
                    continue
                if match is None:
                    uncertain = True
                    self._add_limitation("Explicit exception type or handler order could not be resolved statically")
                self._route_abrupt_transfer(
                    transfer_source, "except_dispatch", target,
                    "except_dispatch (candidate)" if uncertain else "except_dispatch (matched)",
                    target_try_depth=depth,
                    may_suppress_ids=tuple(may_suppress_ids),
                )
                if match is True:
                    return "handled", transfer_source, tuple(may_suppress_ids)

        suppress_ctx = _unwind_cleanups_until(0)
        if suppress_ctx is not None:
            self._route_abrupt_transfer(
                transfer_source,
                "with_suppress",
                f"__with_suppress_{id(suppress_ctx)}__",
                "raise",
                target_try_depth=suppress_ctx.try_depth,
                may_suppress_ids=tuple(may_suppress_ids),
            )
            return "handled", transfer_source, tuple(may_suppress_ids)

        return "unhandled", transfer_source, tuple(may_suppress_ids)

    def _locate_raise_expression(self, stmt: ast.Raise, curr: BasicBlock) -> BasicBlock:
        """Place the raise in its own block when a try context is active."""
        self._inspect_statement_expressions(stmt)
        if self.try_stack and curr.statements:
            raise_block = self._create_block(block_type="raise_block", label="Raise", lineno=stmt.lineno)
            self._add_edge(curr.block_id, raise_block.block_id, edge_type="fallthrough")
            curr = raise_block
        curr.add_statement(stmt)
        curr.terminator_type = "raise"
        return curr

    def _resolve_raise_composition(self, stmt: ast.Raise) -> Optional[ExceptionComposition]:
        if self.exception_types is None or stmt.cause is not None or stmt.exc is None:
            return None
        return self.exception_types.resolve_composition(stmt.exc, self.exception_scope, stmt.lineno)

    def _finish_exception_dispatch(
        self,
        source: BasicBlock,
        residual_roots: Optional[List[ExceptionComposition]],
        uncertain: bool,
        lineno: Optional[int],
        unhandled_label: str,
    ) -> None:
        capture = self.star_capture_stack[-1] if self.star_capture_stack else None
        boundary_depth = capture.boundary_try_depth if capture is not None else 0
        cleanup_floor = capture.cleanup_depth if capture is not None else 0
        status, transfer_source, may_suppress_ids = self._dispatch_exception(
            source,
            residual_roots,
            uncertain,
            len(self.try_stack),
            boundary_depth,
            cleanup_floor=cleanup_floor,
        )
        if status in ("handled", "deferred"):
            return
        if capture is not None:
            self._route_to_capture_outcome(
                capture,
                transfer_source,
                residual_roots,
                uncertain,
                lineno,
                may_suppress_ids=may_suppress_ids,
            )
            return
        self._route_abrupt_transfer(
            transfer_source,
            "raise",
            self.exit_id,
            unhandled_label,
            may_suppress_ids=may_suppress_ids,
        )

    def _handle_raise(self, stmt: ast.Raise, curr: BasicBlock) -> BasicBlock:
        curr = self._locate_raise_expression(stmt, curr)
        composition = self._resolve_raise_composition(stmt)
        uncertain = composition is None or self._composition_unknown(composition)
        if uncertain:
            if composition is not None and self._composition_unknown(composition):
                self._add_limitation(
                    "Exception-group subgroup composition could not be resolved statically"
                )
            else:
                self._add_limitation("Explicit exception type or handler order could not be resolved statically")
        residual_roots: Optional[List[ExceptionComposition]] = (
            [composition] if composition is not None and not self._composition_unknown(composition) else None
        )
        label = "raise (unhandled)" if self.try_stack else "raise"
        self._finish_exception_dispatch(
            curr,
            residual_roots,
            uncertain,
            stmt.lineno,
            label,
        )
        return curr

    def _residual_handler_matches(self, handler, residual_roots: List[ExceptionComposition]):
        if handler.type is None:
            return True
        if self.exception_types is None:
            return None
        resolved, ids = self.exception_types.resolve_handler_types(handler, self.exception_scope)
        if not resolved or ids is None:
            return None
        # Ordinary except clauses match the propagated exception wrapper, not
        # individual members inside an ExceptionGroup.
        return any(any(identity in root.ancestors for identity in ids) for root in residual_roots)

    def _may_raise_implicitly(self, statements) -> bool:
        # Explicit raises have their own dispatch. A nested try can still
        # propagate an implicit exception from any of its suites.
        for stmt in statements:
            if isinstance(stmt, (ast.Break, ast.Continue, ast.Raise)):
                return False
            if isinstance(stmt, ast.Pass):
                continue
            if isinstance(stmt, (ast.Return, ast.Expr)):
                value = stmt.value
                if value is None or isinstance(value, ast.Constant):
                    if isinstance(stmt, ast.Return):
                        return False
                    continue
            if isinstance(stmt, ast.With):
                item_infos = [
                    self._resolve_with_item_suppression(item, is_async=False)
                    for item in stmt.items
                ]
                if item_infos and all(
                    is_sup and clean_args for is_sup, _, _, clean_args in item_infos
                ):
                    if not self._may_raise_implicitly(stmt.body):
                        continue
            try_types = (ast.Try,) + ((ast.TryStar,) if hasattr(ast, "TryStar") else ())
            if isinstance(stmt, try_types):
                suites = [stmt.body, stmt.orelse, stmt.finalbody, *(h.body for h in stmt.handlers)]
                if not self._may_raise_implicitly([item for suite in suites for item in suite]):
                    continue
            return True
        return False

    def _handle_break(self, stmt: ast.Break, curr: BasicBlock) -> BasicBlock:
        curr.add_statement(stmt)
        curr.terminator_type = "break"
        target_id = self.loop_stack[-1].exit_id if self.loop_stack else self.exit_id
        self._route_abrupt_transfer(
            curr,
            edge_type="break",
            target_id=target_id,
            label="break",
            is_loop_transfer=True,
        )
        return curr

    def _handle_continue(self, stmt: ast.Continue, curr: BasicBlock) -> BasicBlock:
        curr.add_statement(stmt)
        curr.terminator_type = "continue"
        target_id = self.loop_stack[-1].header_id if self.loop_stack else self.entry_id
        self._route_abrupt_transfer(
            curr,
            edge_type="continue",
            target_id=target_id,
            label="continue",
            is_loop_transfer=True,
        )
        return curr

    def _handle_if(self, stmt: ast.If, curr: BasicBlock) -> BasicBlock:
        decision_kind = getattr(stmt, "_decision_kind", "if")
        self._record_decision(decision_kind, 1)

        then_start = self._create_block(block_type="basic_block", label="Then")
        has_else = bool(stmt.orelse)
        is_chained_compare = isinstance(stmt.test, ast.Compare) and len(stmt.test.ops) > 1
        is_short_circuit_test = isinstance(stmt.test, ast.BoolOp) or is_chained_compare

        if isinstance(stmt.test, ast.BoolOp):
            else_start = self._create_block(block_type="basic_block", label="Else") if has_else else self._create_block(block_type="basic_block", label="Join")
            entry_test = self._build_boolean_expr(
                expr=stmt.test,
                true_target_id=then_start.block_id,
                false_target_id=else_start.block_id,
                decompose_chained_compares=self._boolop_contains_chained_compare(stmt.test),
            )
            self._add_edge(curr.block_id, entry_test.block_id, edge_type="fallthrough")
        elif is_chained_compare:
            else_start = self._create_block(block_type="basic_block", label="Else") if has_else else self._create_block(block_type="basic_block", label="Join")
            entry_test = self._build_chained_compare(
                expr=stmt.test,
                true_target_id=then_start.block_id,
                false_target_id=else_start.block_id,
            )
            self._add_edge(curr.block_id, entry_test.block_id, edge_type="fallthrough")
        elif isinstance(stmt.test, ast.IfExp):
            if_exp = stmt.test
            s_true = ast.If(test=if_exp.body, body=stmt.body, orelse=stmt.orelse)
            s_false = ast.If(test=if_exp.orelse, body=stmt.body, orelse=stmt.orelse)
            lowered = ast.If(test=if_exp.test, body=[s_true], orelse=[s_false])
            ast.copy_location(lowered, stmt)
            lowered._decision_kind = "if_exp"
            return self._handle_if(lowered, curr)
        else:
            self._inspect_statement_expressions(stmt)
            label_prefix = "if_exp" if decision_kind == "if_exp" else ("test" if decision_kind in ("and", "or") else "if")
            cond_expr = getattr(stmt, "_condition_expr", stmt.test)
            cond_label = getattr(stmt, "_condition_label", None) or ast.unparse(cond_expr)
            if not curr.statements and curr.block_type == "basic_block":
                header_block = curr
                header_block.block_type = "branch_header"
                header_block.label = f"{label_prefix} {cond_label}"
                header_block.lineno = stmt.lineno
            else:
                header_block = self._create_block(block_type="branch_header", label=f"{label_prefix} {cond_label}", lineno=stmt.lineno)
                self._add_edge(curr.block_id, header_block.block_id, edge_type="fallthrough")
            test_stmt = copy.deepcopy(stmt.test)
            test_stmt._original_expr = cond_expr
            header_block.statements.append(test_stmt)

            else_start = self._create_block(block_type="basic_block", label="Else") if has_else else None

            self._add_edge(header_block.block_id, then_start.block_id, edge_type="branch_true", label="True")
            if has_else and else_start:
                self._add_edge(header_block.block_id, else_start.block_id, edge_type="branch_false", label="False")

        then_final = self._build_statements(stmt.body, current_block=then_start)

        if has_else and else_start:
            else_final = self._build_statements(stmt.orelse, current_block=else_start)
        else:
            else_final = else_start  # In short-circuit case without else, else_start was join block

        then_falls_through = then_final and not then_final.is_unreachable and then_final.terminator_type == "fallthrough"
        else_falls_through = (not has_else and not is_short_circuit_test) or (else_final and not else_final.is_unreachable and else_final.terminator_type == "fallthrough")

        if then_falls_through or else_falls_through:
            if not has_else and is_short_circuit_test and else_start:
                join_block = else_start
            else:
                join_block = self._create_block(block_type="basic_block", label="Join")

            if then_falls_through and then_final:
                self._add_edge(then_final.block_id, join_block.block_id, edge_type="fallthrough")
            if has_else and else_falls_through and else_final:
                self._add_edge(else_final.block_id, join_block.block_id, edge_type="fallthrough")
            elif not has_else and not is_short_circuit_test:
                self._add_edge(header_block.block_id, join_block.block_id, edge_type="branch_false", label="False")

            return join_block
        else:
            return None

    def _inspect_compare_operand(self, operand: ast.AST):
        """Checks a decomposed comparison operand for unsupported or summarized constructs."""
        operand_copy = copy.deepcopy(operand)
        self._inspect_statement_expressions(ast.Expr(value=operand_copy))
        if self._contains_branch(operand_copy):
            self._add_limitation(
                "Embedded branching expressions inside chained comparison operands are summarized at basic-block level"
            )

    def _build_chained_compare(
        self,
        expr: ast.Compare,
        true_target_id: str,
        false_target_id: str,
    ) -> BasicBlock:
        """Decomposes a chained comparison into source-ordered short-circuit decision blocks."""
        op_count = len(expr.ops)
        self._record_decision("chained_comparison", op_count - 1)

        blocks: List[BasicBlock] = []
        left_eval: ast.AST = copy.deepcopy(expr.left)
        left_display: ast.AST = expr.left

        for i, (op, right_orig) in enumerate(zip(expr.ops, expr.comparators)):
            if i == 0:
                self._inspect_compare_operand(left_display)
            self._inspect_compare_operand(right_orig)

            left_assign = None
            if i < op_count - 1 and not _is_atomic(right_orig):
                if not _is_atomic(left_eval):
                    left_tmp = self._next_expr_temp()
                    left_assign = ast.Assign(
                        targets=[ast.Name(id=left_tmp, ctx=ast.Store())],
                        value=left_eval,
                    )
                    left_assign.is_synthetic = True
                    ast.copy_location(left_assign, left_display)
                    ast.fix_missing_locations(left_assign)

                    left_eval = InternalTempRef(temp_id=left_tmp)
                    ast.copy_location(left_eval, left_display)

                tmp_name = self._next_expr_temp()
                assign = ast.Assign(
                    targets=[ast.Name(id=tmp_name, ctx=ast.Store())],
                    value=copy.deepcopy(right_orig),
                )
                assign.is_synthetic = True
                ast.copy_location(assign, right_orig)
                ast.fix_missing_locations(assign)

                right_eval: ast.AST = InternalTempRef(temp_id=tmp_name)
                ast.copy_location(right_eval, right_orig)
                next_left_eval: ast.AST = InternalTempRef(temp_id=tmp_name)
                ast.copy_location(next_left_eval, right_orig)
            else:
                assign = None
                right_eval = copy.deepcopy(right_orig)
                next_left_eval = copy.deepcopy(right_orig)

            display_cmp = ast.Compare(
                left=copy.deepcopy(left_display),
                ops=[copy.deepcopy(op)],
                comparators=[copy.deepcopy(right_orig)],
            )
            cmp_node = ast.Compare(
                left=left_eval,
                ops=[copy.deepcopy(op)],
                comparators=[right_eval],
            )
            ast.copy_location(cmp_node, expr)
            s_lineno = getattr(left_display, "lineno", getattr(expr, "lineno", None))
            s_end_lineno = getattr(right_orig, "end_lineno", getattr(expr, "end_lineno", s_lineno))
            if s_lineno is not None:
                cmp_node.lineno = s_lineno
            if s_end_lineno is not None:
                cmp_node.end_lineno = s_end_lineno
            cmp_node._original_expr = display_cmp

            sb = self._create_block(
                block_type="short_circuit_header",
                label=f"test {ast.unparse(display_cmp)}",
                lineno=s_lineno,
            )
            sb.end_lineno = s_end_lineno
            if left_assign is not None:
                sb.statements.append(left_assign)
            if assign is not None:
                sb.statements.append(assign)
            sb.statements.append(cmp_node)
            blocks.append(sb)

            left_eval = next_left_eval
            left_display = right_orig

        for i, block in enumerate(blocks):
            true_dest = blocks[i + 1].block_id if i < len(blocks) - 1 else true_target_id
            self._add_edge(block.block_id, true_dest, edge_type="branch_true", label="True")
            self._add_edge(block.block_id, false_target_id, edge_type="branch_false", label="False")

        return blocks[0]

    @staticmethod
    def _boolop_contains_chained_compare(node: ast.AST) -> bool:
        """Return whether an expression contains any chained Compare node within the current scope."""
        return any(
            isinstance(curr, ast.Compare) and len(curr.ops) > 1
            for curr in CFGBuilder._iter_expr_nodes(node)
        )

    def _build_boolean_expr(
        self,
        expr: ast.AST,
        true_target_id: str,
        false_target_id: str,
        decompose_chained_compares: bool = False,
    ) -> BasicBlock:
        """Recursively decomposes boolean expressions (and / or) into explicit short-circuit decision sub-blocks."""
        if isinstance(expr, ast.BoolOp):
            op_count = len(expr.values) - 1
            op_name = "and" if isinstance(expr.op, ast.And) else "or"
            self._record_decision(op_name, op_count)

            # Last sub-expression branches directly to true_target_id and false_target_id
            current_entry = self._build_boolean_expr(
                expr=expr.values[-1],
                true_target_id=true_target_id,
                false_target_id=false_target_id,
                decompose_chained_compares=decompose_chained_compares,
            )

            for val in reversed(expr.values[:-1]):
                if isinstance(expr.op, ast.And):
                    # For AND: if true, go to next sub-expression entry; if false, short-circuit to false_target_id
                    current_entry = self._build_boolean_expr(
                        expr=val,
                        true_target_id=current_entry.block_id,
                        false_target_id=false_target_id,
                        decompose_chained_compares=decompose_chained_compares,
                    )
                else:
                    # For OR: if true, short-circuit to true_target_id; if false, go to next sub-expression entry
                    current_entry = self._build_boolean_expr(
                        expr=val,
                        true_target_id=true_target_id,
                        false_target_id=current_entry.block_id,
                        decompose_chained_compares=decompose_chained_compares,
                    )

            return current_entry
        else:
            if decompose_chained_compares and isinstance(expr, ast.Compare) and len(expr.ops) > 1:
                return self._build_chained_compare(
                    expr=expr,
                    true_target_id=true_target_id,
                    false_target_id=false_target_id,
                )
            if decompose_chained_compares:
                leaf_copy = copy.deepcopy(expr)
                self._inspect_statement_expressions(ast.Expr(value=leaf_copy), skip_nested_scopes=True)
                if any(isinstance(child, (ast.BoolOp, ast.IfExp)) for child in self._iter_expr_nodes(leaf_copy)):
                    self._add_limitation(
                        "Embedded branching expressions inside boolean operands are summarized at basic-block level"
                    )
            code_label = ast.unparse(expr)
            sb = self._create_block(
                block_type="short_circuit_header",
                label=f"test {code_label}",
                lineno=getattr(expr, "lineno", None),
            )
            sb.statements.append(expr)
            self._add_edge(sb.block_id, true_target_id, edge_type="branch_true", label="True")
            self._add_edge(sb.block_id, false_target_id, edge_type="branch_false", label="False")
            return sb

    def _handle_loop(self, stmt: ast.stmt, curr: BasicBlock) -> BasicBlock:
        is_while = isinstance(stmt, ast.While)
        is_chained_while = (
            is_while and isinstance(stmt.test, ast.Compare) and len(stmt.test.ops) > 1
        )
        is_boolop_chained_while = (
            is_while
            and isinstance(stmt.test, ast.BoolOp)
            and self._boolop_contains_chained_compare(stmt.test)
        )
        is_decomposed_while = is_chained_while or is_boolop_chained_while
        self._record_decision("while" if is_while else "for", 1)

        header_block: Optional[BasicBlock] = None
        if not is_decomposed_while:
            test_code = ast.unparse(stmt.test) if is_while else f"{ast.unparse(stmt.target)} in {ast.unparse(stmt.iter)}"

            if not curr.statements and curr.block_type == "basic_block":
                header_block = curr
                header_block.block_type = "loop_header"
                header_block.label = f"{'while' if is_while else 'for'} {test_code}"
                header_block.lineno = stmt.lineno
            else:
                header_block = self._create_block(
                    block_type="loop_header",
                    label=f"{'while' if is_while else 'for'} {test_code}",
                    lineno=stmt.lineno,
                )
                self._add_edge(curr.block_id, header_block.block_id, edge_type="fallthrough")

            header_block.statements.append(stmt.test if is_while else stmt.iter)

        join_block = self._create_block(block_type="basic_block", label="Loop Exit Join")
        body_start = self._create_block(block_type="basic_block", label="Loop Body")
        else_start = (
            self._create_block(block_type="basic_block", label="Loop Else")
            if stmt.orelse
            else None
        )
        exit_target_id = else_start.block_id if else_start else join_block.block_id

        if is_decomposed_while:
            if is_chained_while:
                entry_test = self._build_chained_compare(
                    expr=stmt.test,
                    true_target_id=body_start.block_id,
                    false_target_id=exit_target_id,
                )
            else:
                entry_test = self._build_boolean_expr(
                    expr=stmt.test,
                    true_target_id=body_start.block_id,
                    false_target_id=exit_target_id,
                    decompose_chained_compares=True,
                )
            self._add_edge(curr.block_id, entry_test.block_id, edge_type="fallthrough")
            loop_header_id = entry_test.block_id
        else:
            assert header_block is not None
            if is_while and self._boolop_contains_chained_compare(stmt.test):
                self._inspect_statement_expressions(
                    ast.Expr(value=copy.deepcopy(stmt.test)),
                    skip_nested_scopes=True,
                )
            self._add_edge(header_block.block_id, body_start.block_id, edge_type="loop_body", label="Loop")
            self._add_edge(header_block.block_id, exit_target_id, edge_type="loop_exit", label="Exit")
            loop_header_id = header_block.block_id

        self.loop_stack.append(
            _LoopContext(
                loop_header_id,
                join_block.block_id,
                else_start.block_id if else_start else None,
            )
        )
        body_final = self._build_statements(stmt.body, current_block=body_start)
        if body_final and not body_final.is_unreachable and body_final.terminator_type == "fallthrough":
            self._add_edge(body_final.block_id, loop_header_id, edge_type="loop_back", label="Back")
        self.loop_stack.pop()

        if else_start:
            else_final = self._build_statements(stmt.orelse, current_block=else_start)
            if else_final and not else_final.is_unreachable and else_final.terminator_type == "fallthrough":
                self._add_edge(else_final.block_id, join_block.block_id, edge_type="fallthrough")

        return join_block

    def _handle_assert(self, stmt: ast.Assert, curr: BasicBlock) -> BasicBlock:
        """Handles assert statements in normal non-optimized Python execution.

        Contract: In normal Python execution (__debug__ is True), assert test constitutes
        a conditional branch where failure raises AssertionError. Python's optimized
        execution mode (-O), where assert statements are removed at compile time by the
        bytecode compiler, is outside the scope of this static analysis model.
        """
        if isinstance(stmt.test, ast.IfExp):
            if_exp = stmt.test
            s_true = ast.Assert(test=if_exp.body, msg=stmt.msg)
            s_false = ast.Assert(test=if_exp.orelse, msg=stmt.msg)
            lowered = ast.If(test=if_exp.test, body=[s_true], orelse=[s_false])
            ast.copy_location(lowered, stmt)
            lowered._decision_kind = "if_exp"
            return self._handle_if(lowered, curr)

        self._record_decision("assert", 1)
        next_block = self._create_block(block_type="basic_block", label="Assert Pass")
        raise_block = self._create_block(block_type="raise_block", label="AssertionError", lineno=stmt.lineno)
        raise_block.statements.append(stmt)
        raise_block.terminator_type = "raise"
        unhandled_label = "raise AssertionError (unhandled)" if self.try_stack else "raise AssertionError"
        self._finish_exception_dispatch(
            raise_block,
            [ExceptionComposition(_ASSERTION_ANCESTORS)],
            False,
            stmt.lineno,
            unhandled_label,
        )

        if isinstance(stmt.test, ast.BoolOp):
            entry_test = self._build_boolean_expr(
                expr=stmt.test,
                true_target_id=next_block.block_id,
                false_target_id=raise_block.block_id,
            )
            self._add_edge(curr.block_id, entry_test.block_id, edge_type="fallthrough")
        elif (isinstance(stmt.test, ast.UnaryOp) and isinstance(stmt.test.op, ast.Not) and isinstance(stmt.test.operand, ast.BoolOp)):
            entry_test = self._build_boolean_expr(
                expr=stmt.test.operand,
                true_target_id=raise_block.block_id,
                false_target_id=next_block.block_id,
            )
            self._add_edge(curr.block_id, entry_test.block_id, edge_type="fallthrough")
        else:
            self._inspect_statement_expressions(stmt)
            test_block = self._create_block(
                block_type="branch_header",
                label=f"assert {ast.unparse(stmt.test)}",
                lineno=stmt.lineno,
            )
            test_block.statements.append(stmt)
            self._add_edge(curr.block_id, test_block.block_id, edge_type="fallthrough")
            self._add_edge(test_block.block_id, next_block.block_id, edge_type="branch_true", label="Pass")
            self._add_edge(test_block.block_id, raise_block.block_id, edge_type="branch_false", label="Fail")

        return next_block

    def _finalize_with_cleanup(
        self,
        cleanup_ctx: _CleanupContext,
        body_final: Optional[BasicBlock],
        cleanup_label: str,
    ) -> BasicBlock:
        cleanup_block = self._create_block(block_type="basic_block", label=cleanup_label)
        if body_final and not body_final.is_unreachable and body_final.terminator_type == "fallthrough":
            self._add_edge(body_final.block_id, cleanup_block.block_id, edge_type="fallthrough")
        if cleanup_ctx.saw_arbitrary_exception or cleanup_ctx.saw_uncertain_suppression:
            self._add_limitation(
                "Context-manager __exit__/__aexit__ exception suppression cannot be statically proven without execution"
            )
        self._emit_specialized_cleanups(
            cleanup_ctx,
            block_type="basic_block",
            label_prefix=cleanup_label,
            normal_cleanup_id=cleanup_block.block_id,
        )
        return cleanup_block

    def _handle_with(self, stmt: ast.stmt, curr: BasicBlock) -> BasicBlock:
        is_async = isinstance(stmt, ast.AsyncWith)
        prefix = "async with" if is_async else "with"
        cleanup_label = "AsyncWith Cleanup" if is_async else "With Cleanup"
        items = list(getattr(stmt, "items", []) or [])

        if not items:
            with_header = self._create_block(block_type="basic_block", label=prefix, lineno=stmt.lineno)
            with_header.statements.append(stmt)
            self._add_edge(curr.block_id, with_header.block_id, edge_type="fallthrough")
            cleanup_ctx = _CleanupContext(len(self.loop_stack), len(self.try_stack), edge_type="with_cleanup")
            self.cleanup_stack.append(cleanup_ctx)
            body_final = self._build_statements(stmt.body, current_block=with_header)
            self.cleanup_stack.pop()
            return self._finalize_with_cleanup(cleanup_ctx, body_final, cleanup_label)

        item_contexts: List[_CleanupContext] = []
        entry_block = curr
        for idx, item in enumerate(items):
            header_lineno = stmt.lineno if idx == 0 else getattr(item.context_expr, "lineno", stmt.lineno)
            header = self._create_block(
                block_type="basic_block",
                label=f"{prefix} {ast.unparse(item)}",
                lineno=header_lineno,
            )
            if idx == 0:
                header.statements.append(stmt)
            self._add_edge(entry_block.block_id, header.block_id, edge_type="fallthrough")
            entry_block = header

            is_sup, sup_types, sup_uncertain, _ = self._resolve_with_item_suppression(item, is_async)
            cleanup_ctx = _CleanupContext(
                len(self.loop_stack),
                len(self.try_stack),
                edge_type="with_cleanup",
                is_known_suppress=is_sup,
                suppressed_types=sup_types,
                suppression_uncertain=sup_uncertain,
            )
            self.cleanup_stack.append(cleanup_ctx)
            item_contexts.append(cleanup_ctx)

        body_final = self._build_statements(stmt.body, current_block=entry_block)

        for cleanup_ctx in reversed(item_contexts):
            self.cleanup_stack.pop()
            body_final = self._finalize_with_cleanup(cleanup_ctx, body_final, cleanup_label)

        return body_final

    def _handle_try(self, stmt: ast.stmt, curr: BasicBlock) -> BasicBlock:
        self._add_limitation("Exception flow does not represent all statement-level implicit exceptions")
        is_star = not isinstance(stmt, ast.Try)

        try_start = self._create_block(block_type="basic_block", label="Try Body", lineno=stmt.lineno)
        self._add_edge(curr.block_id, try_start.block_id, edge_type="fallthrough")

        join_block = self._create_block(block_type="basic_block", label="Try Join")
        finally_block = self._create_block(block_type="finally_block", label="Finally") if stmt.finalbody else join_block
        continuation_block = (
            self._create_block(
                block_type="except_group_continuation",
                label="except* continuation",
                lineno=getattr(stmt, "end_lineno", None),
            )
            if is_star
            else None
        )

        handler_blocks: List[BasicBlock] = []
        implicit_candidate = self._may_raise_implicitly(stmt.body)
        for h in stmt.handlers:
            prefix = "except" if isinstance(stmt, ast.Try) else "except*"
            label = f"{prefix} {ast.unparse(h.type)}" if h.type is not None else prefix
            h_block = self._create_block(block_type="except_handler", label=label, lineno=h.lineno)
            handler_blocks.append(h_block)
            if implicit_candidate and not is_star:
                self._add_edge(try_start.block_id, h_block.block_id, edge_type="except_dispatch", label="except (implicit candidate)")

        try_context = _TryContext(
            [(handler, block.block_id) for handler, block in zip(stmt.handlers, handler_blocks)],
            is_star=is_star,
        )
        self.try_stack.append(try_context)
        cleanup_ctx = (
            _CleanupContext(
                len(self.loop_stack),
                len(self.try_stack) - 1,
                edge_type="finally_cleanup",
                owner_try=try_context,
            )
            if stmt.finalbody
            else None
        )
        if cleanup_ctx is not None:
            self.cleanup_stack.append(cleanup_ctx)

        if is_star and implicit_candidate:
            self._add_limitation(
                "Implicit exceptions in exception-group try bodies use candidate subgroup matching"
            )
            active_handlers = list(zip(stmt.handlers, handler_blocks))
            if self.exception_types is not None:
                first_invalid = next(
                    (
                        index
                        for index, (handler, _block) in enumerate(active_handlers)
                        if (
                            self.exception_types.resolve_except_star_handler_types(
                                handler, self.exception_scope
                            )[0]
                            and self.exception_types.resolve_except_star_handler_types(
                                handler, self.exception_scope
                            )[2]
                        )
                    ),
                    None,
                )
                if first_invalid is not None:
                    active_handlers = active_handlers[:first_invalid]
                    try_context.outcome_uncertain = True
                    self._add_limitation(
                        "except* handlers cannot catch exception-group classes; invalid handler types raise TypeError"
                    )
            for _h, h_block in active_handlers:
                self._add_edge(
                    try_start.block_id,
                    h_block.block_id,
                    edge_type="except_group_match",
                    label="except_group_match (implicit candidate)",
                )
            residual_block = self._create_block(
                block_type="except_group_residual",
                label="except* residual (implicit candidate)",
                lineno=stmt.lineno,
            )
            self._add_edge(
                try_start.block_id,
                residual_block.block_id,
                edge_type="except_group_residual",
                label="except_group_residual (implicit candidate)",
            )
            try_context.outcome_blocks.append(residual_block.block_id)
            try_context.outcome_uncertain = True

        try_final = self._build_statements(stmt.body, current_block=try_start)
        # Handler/else suites are protected only by enclosing try blocks and this try's finally.
        self.try_stack.pop()
        if stmt.orelse:
            else_start = self._create_block(block_type="basic_block", label="Try Else")
            if try_final and not try_final.is_unreachable and try_final.terminator_type == "fallthrough":
                self._add_edge(try_final.block_id, else_start.block_id, edge_type="fallthrough", label="normal exit")
            else_final = self._build_statements(stmt.orelse, current_block=else_start)
            if else_final and not else_final.is_unreachable and else_final.terminator_type == "fallthrough":
                self._add_edge(else_final.block_id, finally_block.block_id, edge_type="fallthrough")
        else:
            if try_final and not try_final.is_unreachable and try_final.terminator_type == "fallthrough":
                self._add_edge(try_final.block_id, finally_block.block_id, edge_type="fallthrough")

        handler_target = continuation_block if is_star else finally_block
        for h, h_block in zip(stmt.handlers, handler_blocks):
            capture = (
                _StarHandlerCapture(
                    try_context,
                    len(self.try_stack),
                    h.lineno,
                    len(self.cleanup_stack),
                )
                if is_star
                else None
            )
            if capture is not None:
                self.star_capture_stack.append(capture)
            h_final = self._build_statements(h.body, current_block=h_block)
            if capture is not None:
                self.star_capture_stack.pop()
            if h_final and not h_final.is_unreachable and h_final.terminator_type == "fallthrough":
                self._add_edge(h_final.block_id, handler_target.block_id, edge_type="fallthrough")

        if is_star and (try_context.outcome_blocks or try_context.outcome_uncertain):
            outer_capture = self.star_capture_stack[-1] if self.star_capture_stack else None
            outer_boundary = outer_capture.boundary_try_depth if outer_capture is not None else 0
            outer_cleanup_floor = outer_capture.cleanup_depth if outer_capture is not None else 0
            outcome_roots = list(try_context.outcome_roots) if try_context.outcome_roots else None
            outcome_uncertain = try_context.outcome_uncertain
            for outcome_id in list(try_context.outcome_blocks):
                outcome_block = self.cfg.nodes[outcome_id]
                status, transfer_source, may_suppress_ids = self._dispatch_exception(
                    outcome_block,
                    outcome_roots,
                    outcome_uncertain,
                    len(self.try_stack),
                    outer_boundary,
                    cleanup_floor=outer_cleanup_floor,
                )
                if status != "unhandled":
                    continue
                if outer_capture is not None:
                    self._route_to_capture_outcome(
                        outer_capture,
                        transfer_source,
                        outcome_roots,
                        outcome_uncertain,
                        stmt.lineno,
                        may_suppress_ids=may_suppress_ids,
                    )
                else:
                    label = (
                        "raise (residual candidate)"
                        if outcome_uncertain
                        else "raise (residual unhandled)"
                    )
                    self._route_abrupt_transfer(
                        transfer_source,
                        "raise",
                        self.exit_id,
                        label,
                        may_suppress_ids=may_suppress_ids,
                    )

        if is_star:
            self._add_edge(continuation_block.block_id, finally_block.block_id, edge_type="fallthrough")

        if cleanup_ctx is not None:
            self.cleanup_stack.pop()

        if stmt.finalbody:
            fin_final = self._build_statements(stmt.finalbody, current_block=finally_block)
            if fin_final and not fin_final.is_unreachable and fin_final.terminator_type == "fallthrough":
                self._add_edge(fin_final.block_id, join_block.block_id, edge_type="fallthrough")
            if cleanup_ctx is not None:
                self._emit_specialized_cleanups(
                    cleanup_ctx,
                    block_type="finally_block",
                    label_prefix="Finally",
                    body_stmts=stmt.finalbody,
                )

        return join_block

    def _validate_and_finalize(self):
        """Performs BFS reachability, validates invariants, and computes cyclomatic metrics."""
        reachable_ids: Set[str] = set()
        queue = deque([self.entry_id])
        reachable_ids.add(self.entry_id)

        adj: Dict[str, List[str]] = {nid: [] for nid in self.cfg.nodes}
        for e in self.cfg.edges:
            if e.source in adj:
                adj[e.source].append(e.target)

        while queue:
            curr = queue.popleft()
            for neighbor in adj.get(curr, []):
                if neighbor not in reachable_ids and neighbor in self.cfg.nodes:
                    reachable_ids.add(neighbor)
                    queue.append(neighbor)

        unreachable_blocks_count = 0
        for nid, block in self.cfg.nodes.items():
            if nid not in reachable_ids:
                block.is_unreachable = True
                if block.block_type not in ("entry", "exit"):
                    unreachable_blocks_count += 1
            else:
                block.is_unreachable = False

        reachable_edges_count = sum(
            1 for e in self.cfg.edges if e.source in reachable_ids and e.target in reachable_ids
        )

        self.cfg.total_nodes = len(self.cfg.nodes)
        self.cfg.total_edges = len(self.cfg.edges)
        self.cfg.reachable_nodes = len(reachable_ids)
        self.cfg.reachable_edges = reachable_edges_count
        self.cfg.unreachable_basic_blocks = unreachable_blocks_count
        reachable_handlers = {
            block.lineno for block in self.cfg.nodes.values()
            if block.block_type == "except_handler" and block.block_id in reachable_ids
        }
        if reachable_handlers:
            self.decision_points["except_handler"] = len(reachable_handlers)
        self.cfg.decision_points = dict(self.decision_points)
        self.cfg.limitations = list(self.limitations)

        # M_graph = E_reach - N_reach + 2
        m_graph = reachable_edges_count - len(reachable_ids) + 2
        total_pi = sum(self.decision_points.values())
        m_decision = 1 + total_pi

        self.cfg.graph_cyclomatic = max(1, m_graph)
        self.cfg.decision_cyclomatic = max(1, m_decision)

        if self.cfg.cyclomatic_status == "COMPLETE":
            self.cfg.cyclomatic_complexity = self.cfg.graph_cyclomatic
            self.cfg.cyclomatic_discrepancy = 0
            self.cfg.risk_rank = self._compute_risk_rank(self.cfg.cyclomatic_complexity)
            self.cfg.is_provisional = False
        elif self.cfg.cyclomatic_status == "PARTIAL":
            self.cfg.cyclomatic_complexity = self.cfg.decision_cyclomatic
            self.cfg.cyclomatic_discrepancy = self.cfg.decision_cyclomatic - self.cfg.graph_cyclomatic
            self.cfg.risk_rank = None  # Do not expose an unqualified risk rank in partial analysis
            self.cfg.is_provisional = True
        else:
            self.cfg.cyclomatic_complexity = None
            self.cfg.graph_cyclomatic = None
            self.cfg.decision_cyclomatic = None
            self.cfg.cyclomatic_discrepancy = None
            self.cfg.risk_rank = None
            self.cfg.is_provisional = False

    @staticmethod
    def _compute_risk_rank(score: int) -> Literal["A", "B", "C", "D", "E", "F"]:
        if score <= 5:
            return "A"
        if score <= 10:
            return "B"
        if score <= 20:
            return "C"
        if score <= 30:
            return "D"
        if score <= 40:
            return "E"
        return "F"

    @staticmethod
    def compute_project_summary(cfgs: Dict[str, ControlFlowGraph]) -> Dict[str, Any]:
        """Aggregates metrics across standalone functions and methods, excluding modules and class bodies.

        Empty populations return None for average_cyclomatic_complexity and 0 for function_count.
        Complete and provisional scores are segregated into distinct fields.
        """
        procedural_cfgs = [
            cfg for cfg in cfgs.values()
            if cfg.scope_type in ("function", "method")
        ]
        if not procedural_cfgs:
            return {
                "average_cyclomatic_complexity": None,
                "provisional_average_cyclomatic_complexity": None,
                "function_count": 0,
                "complete_function_count": 0,
                "partial_function_count": 0,
                "unsupported_function_count": 0,
                "total_scopes": len(cfgs),
            }

        complete_scores = [
            cfg.cyclomatic_complexity for cfg in procedural_cfgs
            if cfg.cyclomatic_status == "COMPLETE" and cfg.cyclomatic_complexity is not None
        ]
        partial_scores = [
            cfg.cyclomatic_complexity for cfg in procedural_cfgs
            if cfg.cyclomatic_status == "PARTIAL" and cfg.cyclomatic_complexity is not None
        ]
        unsupported_count = sum(1 for cfg in procedural_cfgs if cfg.cyclomatic_status == "UNSUPPORTED")

        avg_cc = round(sum(complete_scores) / len(complete_scores), 2) if complete_scores else None
        prov_avg_cc = round(sum(partial_scores) / len(partial_scores), 2) if partial_scores else None

        return {
            "average_cyclomatic_complexity": avg_cc,
            "provisional_average_cyclomatic_complexity": prov_avg_cc,
            "function_count": len(procedural_cfgs),
            "complete_function_count": len(complete_scores),
            "partial_function_count": len(partial_scores),
            "unsupported_function_count": unsupported_count,
            "total_scopes": len(cfgs),
        }

    @classmethod
    def build_all(cls, tree: ast.AST) -> Dict[str, ControlFlowGraph]:
        """Indexes all scopes and builds independent CFGs for module, functions, methods, and class bodies."""
        from app.analyzers.function_index import FunctionIndex

        cfgs: Dict[str, ControlFlowGraph] = {}
        index = FunctionIndex.from_ast(tree)
        exception_types = ExceptionTypes(tree)
        delegation_resolver = DelegationResolver(index)

        # 1. Module-level CFG
        module_lineno = 1
        module_end_lineno = getattr(tree, "end_lineno", 1)
        mod_builder = cls(
            scope_id="<module>",
            name="<module>",
            scope_type="module",
            lineno=module_lineno,
            end_lineno=module_end_lineno,
        )
        mod_builder.exception_types = exception_types
        mod_builder.exception_scope = exception_types.scopes[tree]
        mod_builder.function_index = index
        mod_builder.scope_node = tree
        cfgs["<module>"] = mod_builder.build_from_body(getattr(tree, "body", []))

        # 2. Procedural Scopes (functions, methods, generators, async functions)
        for func_id, func_info in index.functions.items():
            if func_id == "<module>":
                continue
            f_node = func_info.node
            f_body = getattr(f_node, "body", [])
            is_method = bool(
                (func_info.parent_scope_id and func_info.parent_scope_id.startswith("class:"))
                or func_info.func_type in ("method", "static_method", "class_method", "property")
            )
            cfg_scope_type = "method" if is_method else "function"
            f_builder = cls(
                scope_id=func_id,
                name=func_info.name,
                scope_type=cfg_scope_type,
                lineno=func_info.lineno,
                end_lineno=func_info.end_lineno,
            )
            f_builder.exception_types = exception_types
            f_builder.exception_scope = exception_types.scopes.get(f_node)
            f_builder.function_index = index
            f_builder.scope_node = f_node
            f_builder.delegation_resolver = delegation_resolver
            cfgs[func_id] = f_builder.build_from_body(f_body)

        # 3. Class Bodies (statements directly inside class definition, excluding methods)
        for node in ast.walk(tree):
            if isinstance(node, ast.ClassDef):
                class_name = node.name
                class_scope_id = f"class_body:{class_name}@{node.lineno}"
                class_body_stmts = [
                    s for s in node.body if not isinstance(s, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))
                ]
                cb_builder = cls(
                    scope_id=class_scope_id,
                    name=class_name,
                    scope_type="class_body",
                    lineno=node.lineno,
                    end_lineno=getattr(node, "end_lineno", node.lineno),
                )
                cb_builder.exception_types = exception_types
                cb_builder.exception_scope = exception_types.scopes.get(node)
                cb_builder.function_index = index
                cb_builder.scope_node = node
                cfgs[class_scope_id] = cb_builder.build_from_body(class_body_stmts)

        return cfgs
