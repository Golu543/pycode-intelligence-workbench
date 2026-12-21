# Static Analysis API Specification (`POST /api/analyze`)

**Canonical repository baseline:** `main`, commit `b60f2328a74702fdfa0ed73e0682b3e81cb8c95a`.

---

## 1. Endpoint Overview

The Static Analysis API provides deterministic, zero-execution structural and algorithmic complexity analysis of submitted Python source code. It parses Python syntax trees, extracts call graphs, solves recurrence relations, inspects loop bounds, models built-in operation costs, and computes unified software metrics without executing the program.

| Property | Value | Source Verification |
|---|---|---|
| **HTTP Method** | `POST` | `backend/app/api/routes/analyze.py` (`@router.post("")`) |
| **Endpoint Path** | `/api/analyze` | Router `prefix="/analyze"` registered under `API_V1_PREFIX = "/api"` (`backend/app/core/config.py`, `backend/app/main.py`) |
| **Framework** | FastAPI (`backend/app/main.py`) | Async ASGI application |
| **Request Model** | `AnalyzeRequest` | `backend/app/schemas/analysis.py` |
| **Response Model** | `AnalyzeResponse` | `backend/app/schemas/analysis.py` |
| **Authentication** | None (Public analytical endpoint) | Open access |
| **Zero-Execution Boundary** | Guaranteed | Source code is parsed via standard library `ast.parse` and statically evaluated; no `eval`, `exec`, or dynamic subprocess execution is performed |

> [!NOTE]
> The published endpoint is `POST /api/analyze`. Do not call `/api/v1/analyze`, as the router is registered directly under the configured `API_V1_PREFIX` (`/api`).

### 1.1 Asymptotic Estimates vs. Runtime Benchmarks

Complexity classifications produced by this endpoint represent theoretical mathematical growth rates ($O$, $\Theta$) with respect to symbolic input sizes. They do not represent wall-clock runtimes or hardware benchmarks. Wall-clock execution time depends on CPU architectures, operating system scheduling, interpreter optimizations, caching, and runtime memory overhead.

---

## 2. Request Schema

The request payload is governed by `AnalyzeRequest` in `backend/app/schemas/analysis.py`.

### 2.1 Request Fields

| Field | Type | Required | Default | Validation & Constraints | Verified Description |
|---|---|---|---|---|---|
| `code` | `str` | **Yes** | *None* | `min_length=1` | Raw Python source code string to be analyzed statically. |
| `title` | `Optional[str]` | No | `"Untitled Snippet"` | `max_length=255`, nullable | User-defined snippet title or label. Used when saving to history. |
| `project_id` | `Optional[str]` | No | `None` | Nullable string | Optional foreign key / identifier associating the submission with a project record. |
| `target_python_version` | `Optional[str]` | No | `None` | `'major.minor'` (`3.4` on Python <= 3.12, `3.7` on Python 3.13+, up to active backend Python version) | Optional target Python syntax version passed to `ast.parse(..., feature_version=...)`. When omitted, uses `settings.DEFAULT_TARGET_PYTHON_VERSION` or the running interpreter version. Controls **syntax acceptance only**; semantic complexity rules remain unified. |

### 2.2 Example Request Body

```json
{
  "code": "def total(items):\n    return sum(items)\n",
  "title": "Example Analysis",
  "project_id": null
}
```

---

## 3. Input Validation and Resource Guardrails

Input validation occurs in three sequential stages: FastAPI/Pydantic schema validation, route-level sanitization, and `SafeASTParser` boundary enforcement.

```
Incoming HTTP POST Request
            |
            v
1. FastAPI / Pydantic Validation (AnalyzeRequest)
   ├── Missing 'code' or empty string ""  --> HTTP 422 Unprocessable Entity
   └── Field type violations              --> HTTP 422 Unprocessable Entity
            |
            v
2. Route-Level Sanitization (analyze.py)
   └── Whitespace-only code ("   ")        --> HTTP 400 Bad Request
            |
            v
3. SafeASTParser Pre-Parse Checks (ast_parser.py)
   ├── Source bytes > 100,000 bytes       --> HTTP 200 (success: false, error info)
   └── Source lines > 3,000 lines         --> HTTP 200 (success: false, error info)
            |
            v
4. Python AST Parsing (ast.parse)
   └── SyntaxError                        --> HTTP 200 (success: false, error info)
            |
            v
5. SafeASTParser Post-Parse Checks (Iterative AST Traversal)
   ├── AST nodes > 10,000 nodes           --> HTTP 200 (success: false, error info)
   └── AST depth > 200 levels             --> HTTP 200 (success: false, error info)
            |
            v
6. ComplexityAnalyzer & Metrics Pipeline  --> HTTP 200 (success: true, full payload)
```

### 3.1 Validation Stage Summary

| Input Condition | Validation Layer | HTTP Status | Response Format |
|---|---|---|---|
| Request body > `MAX_REQUEST_BODY_BYTES` (1 MiB), by `Content-Length` or streamed byte count | `RequestBodySizeLimitMiddleware` (before JSON decoding) | **413** | `{"detail": "Request body exceeds the maximum allowed size (1048576 bytes)."}` |
| Malformed `Content-Length` header | `RequestBodySizeLimitMiddleware` | **400** | `{"detail": "Invalid Content-Length header."}` |
| Missing `code` field | FastAPI / Pydantic | **422** | Standard FastAPI validation error object (`{"detail": [...]}`) |
| Empty string `""` | Pydantic (`min_length=1`) | **422** | FastAPI validation error object (`String should have at least 1 character`) |
| Whitespace-only string (`"   "`) | Route handler (`payload.code.strip()`) | **400** | `{"detail": "Source code cannot be empty."}` |
| Invalid JSON body | FastAPI / Starlette | **422** | Standard JSON decode error details |
| Python syntax error | `SafeASTParser` | **200** | `AnalyzeResponse` with `success: false` and populated `error: SyntaxErrorInfo` |
| UTF-8 size > 100,000 bytes | `SafeASTParser` pre-check | **200** | `AnalyzeResponse` with `success: false` and resource limit error |
| Source lines > 3,000 lines | `SafeASTParser` pre-check | **200** | `AnalyzeResponse` with `success: false` and resource limit error |
| AST nodes > 10,000 nodes | `SafeASTParser` post-check | **200** | `AnalyzeResponse` with `success: false` and AST node limit error |
| AST depth > 200 levels | `SafeASTParser` post-check | **200** | `AnalyzeResponse` with `success: false` and AST depth limit error |
| Unexpected internal exception | Route `except Exception` handler | **500** | Generic error `{"detail": "An unexpected internal error occurred during static analysis."}` |

### 3.2 Resource Boundaries

- **HTTP Request-Body Limit**: `MAX_REQUEST_BODY_BYTES` (`1,048,576` bytes) in `backend/app/core/config.py` (overridable via environment variable) is enforced by an ASGI middleware (`backend/app/core/body_size_limit.py`) before FastAPI decodes the JSON body. A declared `Content-Length` over the limit is rejected without reading the body; otherwise streamed (including chunked) bytes are counted and the request is rejected as soon as the total passes the limit. It is kept well above `MAX_CODE_LENGTH_BYTES` because JSON escaping expands source text; the parser limits below remain as defence in depth.
- **Configurable Pre-Parse Boundaries**: `MAX_CODE_LENGTH_BYTES` (`100,000` bytes) and `MAX_CODE_LINES` (`3,000` lines) are defined in `backend/app/core/config.py` as application settings and can be modified via environment variables.
- **Parser Constant Post-Parse Boundaries**: `MAX_AST_NODES` (`10,000` nodes) and `MAX_AST_DEPTH` (`200` levels) are defined as constants directly inside `SafeASTParser` (`backend/app/analyzers/ast_parser.py`).
- **Iterative AST Traversal**: Post-parse node counting and depth inspection use an explicit stack-based iterative traversal to prevent Python call-stack exhaustion during inspection of deeply nested trees.

---

## 4. Parser Errors vs. HTTP Transport Errors

An essential design aspect of the workbench is the distinction between transport/request validation errors and static parsing errors:

- **HTTP 422**: Raised by FastAPI when the JSON structure does not conform to `AnalyzeRequest` (e.g. missing `code` or integer passed instead of string).
- **HTTP 400**: Raised by the `/api/analyze` route handler when `payload.code.strip()` is empty.
- **HTTP 500**: Raised by the route handler if an unexpected exception escapes analysis processing. Exception details and database credentials are sanitized and never leaked to the client.
- **HTTP 200 with `success: false`**: Returned when the request is valid JSON and syntactically reaches the analysis service, but the submitted Python code fails parsing or violates parser resource boundaries. The response returns an `AnalyzeResponse` with:
  - `success`: `false`
  - `time_complexity`: `"N/A"`
  - `space_complexity`: `"N/A"`
  - `confidence`: `"LOW"`
  - `error`: Populated `SyntaxErrorInfo` with `line`, `column`, `message`, and source `snippet`.
  - Empty default structures for `statistics`, `structure`, `graph`, `functions`, and `loops`.

---

## 5. Successful Response Schema (`AnalyzeResponse`)

The root response contract is `AnalyzeResponse` in `backend/app/schemas/analysis.py`.

### 5.1 Primary Analysis Fields

| Field Name | Type | Optional / Default | Description |
|---|---|---|---|
| `success` | `bool` | Mandatory | `true` if analysis derived a valid bound; `false` on parser or unsupported failures. |
| `time_complexity` | `str` | Mandatory | Primary asymptotic time complexity bound (e.g. `"O(n)"`, `"O(n²)"`, `"O(1)"`, `"N/A"`). |
| `tight_bound` | `Optional[str]` | Optional (`None`) | Asymptotic tight bound ($\Theta$ notation), e.g. `"Θ(n)"`. |
| `space_complexity` | `str` | Mandatory | Overall retained and auxiliary space complexity bound (e.g. `"O(1)"`, `"O(n)"`, `"N/A"`). |
| `confidence` | `str` | Mandatory | Analytical confidence level: `"HIGH"`, `"MEDIUM"`, `"LOW"`, or `"UNSUPPORTED"`. |
| `confidence_reasons` | `List[str]` | Default: `[]` | List of human-readable justifications explaining the assigned confidence level. |
| `complexity_reasoning` | `str` | Mandatory | Detailed narrative explaining the mathematical derivation of time and space complexity. |

### 5.2 Space Breakdown and Recurrence

| Field Name | Type | Optional / Default | Description |
|---|---|---|---|
| `space_breakdown` | `SpaceBreakdown` | Default factory | Detailed space allocation breakdown across auxiliary, stack, output, and cache retention. |
| `recurrence` | `RecurrenceInfo` | Default factory | Recurrence relation properties, closed-form expression, branching factor, and derivation steps. |

### 5.3 Structural and Theoretical Graph Data

| Field Name | Type | Optional / Default | Description |
|---|---|---|---|
| `statistics` | `CodeStatistics` | Mandatory | Aggregate counts of functions, loops, conditionals, operations, and AST nesting depth. |
| `structure` | `CodeStructureData` | Mandatory | Graph nodes and edges representing code hierarchical structure for visual rendering. |
| `graph` | `TheoreticalGraphData` | Mandatory | Sampling points ($n=1 \dots 100$) plotting standard Big-O growth curves vs active complexity. |
| `detected_patterns` | `List[str]` | Default: `[]` | Architectural and algorithmic patterns identified (e.g. `"Nested Loops"`, `"Memoization"`). |
| `optimization_suggestions` | `List[str]` | Default: `[]` | Static performance recommendations (e.g. advising `collections.deque` over `insert(0, ...)`). |

### 5.4 Call Graph and Interprocedural Hierarchy

| Field Name | Type | Optional / Default | Description |
|---|---|---|---|
| `functions` | `List[Dict[str, Any]]` | Default: `[]` | Legacy function recurrence dictionary list for backward compatibility. |
| `loops` | `List[Dict[str, Any]]` | Default: `[]` | List of individual loops, bounds, variables, and depth classifications. |
| `recursion` | `Dict[str, Any]` | Default: `{}` | Primary recursive function details dictionary. |
| `analysis_scope` | `Optional[str]` | Optional (`None`) | Selected target scope: `"module"`, `"function"`, `"function_collection"`, or `"legacy_unknown"`. |
| `analysis_target` | `Optional[str]` | Optional (`None`) | Identifier or name of the primary callable chosen as the headline analysis target. |
| `function_analyses` | `List[Dict[str, Any]]` | Default: `[]` | Detailed per-function cost records generated by `CostComposer`. |
| `call_graph` | `Dict[str, Any]` | Default: `{}` | Complete serialized interprocedural call graph containing nodes, edges, SCCs, and Mermaid diagram. |

### 5.5 Completeness, Limitations, and Schema Metadata

| Field Name | Type | Optional / Default | Description |
|---|---|---|---|
| `call_graph_complete` | `Optional[bool]` | Optional (`None`) | `true` if all call targets were resolved; `false` if unresolved external calls exist. |
| `cost_model_complete` | `Optional[bool]` | Optional (`None`) | `true` if all operations had complete static cost models; `false` if unresolved operations exist. |
| `analysis_complete` | `Optional[bool]` | Optional (`None`) | Unified completeness flag. Set to `true` when status is `COMPLETE`, `false` when `PARTIAL`/`UNSUPPORTED`. |
| `analysis_status` | `Optional[str]` | Optional (`None`) | High-level status: `"COMPLETE"`, `"PARTIAL"`, `"UNSUPPORTED"`, or `"LEGACY_RECORD"`. |
| `analysis_schema_version` | `Optional[str]` | Optional (`None`) | Version string emitted by modern analyzer (`"1.1"`). |
| `known_time_complexity` | `Optional[str]` | Optional (`None`) | Highest verified lower-bound time complexity when overall analysis is partial. |
| `known_space_complexity` | `Optional[str]` | Optional (`None`) | Highest verified lower-bound space complexity when overall analysis is partial. |
| `unresolved_costs` | `List[UnresolvedCostItem]` | Default: `[]` | List of operations or functions lacking complete cost models. |
| `unresolved_calls` | `List[Dict[str, Any]]` | Default: `[]` | List of call sites whose targets could not be statically resolved. |
| `unsupported_patterns` | `List[str]` | Default: `[]` | Specific syntax patterns that prevented complete closed-form evaluation. |
| `limitations` | `List[str]` | Default: `[]` | Human-readable warnings regarding unresolved dependencies or unproven bounds. |

### 5.6 Error and Persistence Tracking

| Field Name | Type | Optional / Default | Description |
|---|---|---|---|
| `error` | `Optional[SyntaxErrorInfo]` | Optional (`None`) | Populated when `success` is `false` with syntax or resource limit failure details. |
| `submission_id` | `Optional[str]` | Optional (`None`) | UUID string of the persisted database submission, or `null` if persistence failed/skipped. |
| `persistence_status` | `Optional[str]` | Optional (`None`) | Database persistence outcome: `"saved"`, `"failed"`, or `"skipped"`. |
| `persistence_warning` | `Optional[str]` | Optional (`None`) | Non-blocking user warning displayed if database saving fails while analysis succeeds. |

### 5.7 Phase 1B.2 Unified Metrics

| Field Name | Type | Optional / Default | Description |
|---|---|---|---|
| `scope_metrics` | `List[UnifiedScopeMetrics]` | Default: `[]` | Canonical inventory of per-scope metrics (cyclomatic, structural, Halstead) in lexical preorder. |
| `project_metrics` | `Optional[ProjectMetricsSummary]` | Optional (`None`) | Project-wide summary aggregating procedural averages, diagnostic counts, and 5D statistical correlations. |

### 5.8 Structured Cost Evidence (Issue #209)

| Field Name | Type | Optional / Default | Description |
|---|---|---|---|
| `cost_evidence` | `List[CostEvidence]` | Default: `[]` | Bounded per-operation evidence inventory linking operations to source locations, per-operation bounds, loop multipliers, composition and limitations. |
| `cost_evidence_schema_version` | `str` | Default: `"1.0"` | Version of the `CostEvidence` schema. |
| `cost_evidence_truncated` | `bool` | Default: `false` | `true` when the inventory reached the 200-record cap and additional operations were omitted. |

The headline scope's records are listed first. Each record has `source_kind` equal to `proven_builtin`, `resolved_user_function`, `inferred`, or `unresolved`. Strings are clipped to 280 characters and lists to 8 entries, so the inventory cannot grow with unbounded AST text. `complexity_reasoning` keeps the existing explanation and appends a cross-reference to the headline scope's evidence count and schema version when records exist. Older consumers can ignore the new fields; historical responses and syntax-error responses default to an empty list.

---

## 6. Nested Response Models

### 6.1 `SyntaxErrorInfo`
```python
class SyntaxErrorInfo(BaseModel):
    line: int              # 1-indexed error line
    column: int            # 1-indexed error column offset
    message: str           # Error message or resource boundary explanation
    snippet: Optional[str] # Source line snippet (if available)
```

### 6.2 `SpaceBreakdown`
```python
class SpaceBreakdown(BaseModel):
    auxiliary: str = "O(1)"       # Heap memory allocated directly by the routine
    recursion_stack: str = "O(1)" # Maximum call-frame depth on the execution stack
    output: str = "O(1)"          # Space occupied by returned/accumulated data structures
    total_retained: str = "O(1)"  # Combined auxiliary, stack, and output space retained
    peak_live_heap: str = "O(1)"  # Maximum live heap memory simultaneously reachable
    active_frames: str = "O(1)"   # Number of simultaneously active stack frames
    cache_retained: str = "O(1)"  # Space occupied by memoization caches or state stores
```

### 6.3 `RecurrenceInfo`
```python
class RecurrenceInfo(BaseModel):
    present: bool = False               # Whether recursion was detected in the routine
    expression: Optional[str] = None    # Mathematical recurrence string, e.g. T(n) = 2T(n/2) + O(n)
    has_memoization: bool = False       # True only for proven memoization (trusted decorator or coherent same-mapping store)
    memoization_status: Optional[Literal["none", "proven", "ambiguous"]] = None
    memoization_evidence: List[str] = []  # Proof or ambiguity diagnostics for memoization detection
    is_solved: bool = False             # Whether recurrence was mapped to a closed-form bound
    branching_factor: int = 0           # Maximum recursive calls along any single path
    total_call_sites: int = 0           # Total number of recursive call nodes in AST
    derivation_steps: List[str] = []    # Step-by-step mathematical derivation log
```

### 6.4 `CodeStatistics`
```python
class CodeStatistics(BaseModel):
    function_count: int = 0
    loop_count: int = 0
    for_loop_count: int = 0
    while_loop_count: int = 0
    conditional_count: int = 0
    max_nesting_depth: int = 0
    recursion_detected: bool = False
    recursion_count: int = 0
    operation_count: int = 0
    comprehension_count: int = 0
    imported_modules: List[str] = []
```

### 6.5 `UnifiedScopeMetrics` and Nested Scope Models (`backend/app/schemas/metrics.py`)

`UnifiedScopeMetrics` binds cyclomatic, structural, and Halstead complexity metrics for a single analysis scope in strict lexical preorder:

```python
PublicScopeType = Literal["module", "function", "method", "class_body"]

class UnifiedScopeMetrics(BaseModel):
    scope_id: str                      # Canonical identifier, e.g. "func@10", "class_body:Foo@12", or "<module>"
    name: str                          # Human-readable callable or suite name
    scope_type: Literal["module", "function", "method", "class_body"]
    lineno: Optional[int] = None       # 1-indexed start line
    end_lineno: Optional[int] = None   # 1-indexed end line
    cyclomatic: ScopeCyclomaticMetrics # CFG topology and cyclomatic complexity
    structural: ScopeStructuralMetrics # AST statement and node distribution
    halstead: ScopeHalsteadMetrics     # Halstead complexity, token inventories, and coverage
```

> [!IMPORTANT]
> The canonical public scope type for class bodies is strictly `"class_body"` (not `"class"`), distinguishing class definition suites from functions, methods, and modules.

#### `ScopeCyclomaticMetrics`
```python
class ScopeCyclomaticMetrics(BaseModel):
    cyclomatic_status: Literal["COMPLETE", "PARTIAL", "UNSUPPORTED"]
    cyclomatic_complexity: Optional[int] = None   # M = E - N + 2P
    graph_cyclomatic: Optional[int] = None        # Pure graph-theoretic formula
    decision_cyclomatic: Optional[int] = None     # Decision points + 1
    cyclomatic_discrepancy: Optional[int] = None  # graph_cyclomatic - decision_cyclomatic
    risk_rank: Optional[Literal["A", "B", "C", "D", "E", "F"]] = None  # Standard CC risk tier
    is_provisional: bool = False
    total_nodes: int                              # Total basic blocks in CFG
    total_edges: int                              # Total control-flow branch edges
    reachable_nodes: int                          # Basic blocks reachable from entry
    reachable_edges: int                          # Edges between reachable basic blocks
    unreachable_basic_blocks: int                 # Dead-code basic blocks
    decision_points: Dict[str, int] = Field(default_factory=dict)
    limitations: List[str] = Field(default_factory=list)
```

> [!NOTE]
> `risk_rank` is defined as a Pydantic `Literal["A", "B", "C", "D", "E", "F"]` corresponding to NIST/McCabe complexity tiers (A: 1–5, B: 6–10, C: 11–20, D: 21–30, E: 31–40, F: 41+). It is not an arbitrary string such as `"LOW"`.

#### `ScopeStructuralMetrics`
```python
class ScopeStructuralMetrics(BaseModel):
    statement_count: int
    top_level_statement_count: int
    ast_node_count: int
    ast_depth: int
    control_nesting_depth: int
    if_statement_count: int
    if_expression_count: int
    conditional_count: int
    boolean_operator_count: int
    assertion_count: int
    loop_count: int
    comprehension_count: int
    parameter_count: Optional[int] = None   # Populated for procedural scopes
    return_count: Optional[int] = None      # Populated for procedural scopes
    diagnostics: List[str] = Field(default_factory=list)
```

#### `ScopeHalsteadMetrics`
```python
class ScopeHalsteadMetrics(BaseModel):
    # Mathematical counts
    distinct_operators: int
    distinct_operands: int
    total_operators: int
    total_operands: int
    vocabulary: int
    length: int

    # Optional mathematical values (null when status is not AVAILABLE)
    volume: Optional[float] = None
    difficulty: Optional[float] = None
    effort: Optional[float] = None
    theoretical_time_seconds: Optional[float] = None
    theoretical_delivered_bugs: Optional[float] = None

    # Mathematical Status (Required fields)
    volume_status: Literal["AVAILABLE", "UNDEFINED_EMPTY_VOCABULARY"]
    difficulty_status: Literal["AVAILABLE", "UNDEFINED_ZERO_OPERANDS"]
    effort_status: Literal["AVAILABLE", "UNDEFINED_DEPENDENCY"]
    undefined_reasons: List[str] = Field(default_factory=list)

    # Tripartite Syntax Coverage Status (Required field)
    syntax_coverage_status: Literal["FULL", "PARTIAL", "UNCLASSIFIED_SYNTAX"]
    unclassified_syntax_nodes: List[UnclassifiedSyntaxRecord] = Field(default_factory=list)

    # Detailed Token Inventories
    operator_inventory: Dict[str, int] = Field(default_factory=dict)
    operand_inventory: Dict[str, int] = Field(default_factory=dict)
```

> [!IMPORTANT]
> **Halstead Schema Invariants**:
> 1. `volume_status`, `difficulty_status`, `effort_status`, and `syntax_coverage_status` are **required** model fields without default values.
> 2. The mathematical values (`volume`, `difficulty`, `effort`, `theoretical_time_seconds`, `theoretical_delivered_bugs`) are nullable floats (`Optional[float] = None`). When undefined, the corresponding status field records the mathematical reason, and `undefined_reasons` provides human-readable explanations.
> 3. Canonical field names:
>    - `theoretical_time_seconds` (not `time`)
>    - `theoretical_delivered_bugs` (not `bugs`)
>    - `syntax_coverage_status` (not `syntax_coverage`)
>    - `unclassified_syntax_nodes` (not `unclassified_nodes`)

#### `UnclassifiedSyntaxRecord`
```python
class UnclassifiedSyntaxRecord(BaseModel):
    node_class: str               # AST class name of unclassified syntax node
    lineno: Optional[int] = None
    col_offset: Optional[int] = None
    reason: str                   # Reason node could not be categorized as operator/operand
```

### 6.6 `ProjectMetricsSummary` (`backend/app/schemas/metrics.py`)

`ProjectMetricsSummary` aggregates scope counts, procedural averages, and diagnostic populations across the entire analyzed module:

```python
class ProjectMetricsSummary(BaseModel):
    # Scope Breakdown
    total_scopes: int
    procedural_scopes: int
    module_scopes: int
    class_scopes: int

    # Structural Procedural Averages (Denominator = procedural_scopes)
    average_statement_count: Optional[float] = None
    average_ast_depth: Optional[float] = None
    average_control_nesting_depth: Optional[float] = None

    # Cyclomatic Procedural Average (Denominator = cyclomatic_evaluated_scopes)
    average_cyclomatic_complexity: Optional[float] = None
    cyclomatic_evaluated_scopes: int = 0

    # Fully Classified Halstead Procedural Averages (Coverage == FULL)
    average_halstead_volume: Optional[float] = None
    average_halstead_effort: Optional[float] = None
    halstead_volume_evaluated_scopes: int = 0
    halstead_effort_evaluated_scopes: int = 0

    # Partial-Coverage Diagnostic Populations (Coverage == PARTIAL)
    partial_coverage_volume_scopes: int = 0
    average_partial_halstead_volume: Optional[float] = None
    partial_coverage_effort_scopes: int = 0
    average_partial_halstead_effort: Optional[float] = None

    # Unclassified Syntax Diagnostic Population (Coverage == UNCLASSIFIED_SYNTAX)
    unclassified_syntax_scopes: int = 0

    # Correlation Analysis
    correlation: ProjectCorrelationReport
```

#### Population Segregation and Field Semantics

- **Procedural Scope Denominators**: `procedural_scopes` counts scopes of type `function` and `method`. Structural averages (`average_statement_count`, `average_ast_depth`, `average_control_nesting_depth`) use this denominator and evaluate to `null` if `procedural_scopes == 0`.
- **Cyclomatic Scope Denominator**: `cyclomatic_evaluated_scopes` counts procedural scopes whose CFG analysis achieved `COMPLETE` status. `average_cyclomatic_complexity` evaluates strictly over this population.
- **Halstead Fully Classified Averages**: `average_halstead_volume` and `average_halstead_effort` include only procedural scopes with `syntax_coverage_status == "FULL"`, with sample sizes recorded by `halstead_volume_evaluated_scopes` and `halstead_effort_evaluated_scopes`.
- **No Average Halstead Difficulty**: Halstead difficulty ($D = \frac{\eta_1}{2} \times \frac{N_2}{\eta_2}$) is a per-scope ratio metric and is not averaged at the project level.
- **Diagnostic Segregation**: Scopes with partial coverage are tracked separately in `partial_coverage_volume_scopes` and `partial_coverage_effort_scopes`. Complete and partial populations are strictly segregated to avoid contaminating quantitative averages.

### 6.7 `ProjectCorrelationReport` and Statistical Dimensions

```python
class ProjectCorrelationReport(BaseModel):
    eligible_scope_count: int
    dimensions: Dict[str, CorrelationDimension] = Field(default_factory=dict)
    disclaimer: str = Field(default=CORRELATION_DISCLAIMER)

class CorrelationDimension(BaseModel):
    dimension_name: str
    pearson_r: Optional[float] = None
    spearman_rho: Optional[float] = None
    sample_size: int
    status: Literal["DESCRIPTIVE_ONLY", "INSUFFICIENT_SAMPLE", "ZERO_VARIANCE"]
    diagnostic_message: Optional[str] = None
    pairs: List[CorrelationDataPoint] = Field(default_factory=list)

class CorrelationDataPoint(BaseModel):
    scope_id: str
    cyclomatic_complexity: int
    metric_value: float
```

#### The Five Authoritative Correlation Dimensions

The correlation engine (`backend/app/analyzers/correlation_engine.py`) computes correlation across exactly five approved dimensions:

1. `cyclomatic_vs_statement_count`
2. `cyclomatic_vs_ast_depth`
3. `cyclomatic_vs_control_nesting_depth`
4. `cyclomatic_vs_halstead_volume`
5. `cyclomatic_vs_halstead_effort`

#### Correlation Semantics and Invariants

- **Structural Dimensions**: Dimensions (1–3) evaluate eligible procedural scopes (`function`, `method`) whose CFG status is `COMPLETE`.
- **Halstead Dimensions**: Dimensions (4–5) additionally require `syntax_coverage_status == "FULL"` and non-null metric values.
- **Insufficient Sample Size (`INSUFFICIENT_SAMPLE`)**: If the eligible sample size is less than 3 ($n < 3$), Pearson $r$ and Spearman $\rho$ are set to `null`, and `status` is set to `"INSUFFICIENT_SAMPLE"`.
- **Zero Variance (`ZERO_VARIANCE`)**: If variance in either cyclomatic complexity or the target metric is zero across observations, correlation cannot be computed mathematically; coefficients are `null` and `status` is `"ZERO_VARIANCE"`.
- **Descriptive Nature (`DESCRIPTIVE_ONLY`)**: When $n \ge 3$ and variance is non-zero, coefficients are computed with status `"DESCRIPTIVE_ONLY"`. The report carries an explicit disclaimer that statistical correlation reflects descriptive co-variation only and does not establish causality or predict runtime performance.

### 6.8 `CostEvidence` (`backend/app/schemas/analysis.py`)
```python
class CostEvidence(BaseModel):
    evidence_id: str
    scope_id: str
    scope_name: str
    operation: str
    operation_kind: Literal[
        "call", "builtin_operation", "loop", "callback",
        "recurrence", "allocation", "class_definition",
    ]
    source_kind: Literal[
        "proven_builtin", "resolved_user_function", "inferred", "unresolved",
    ]
    line: Optional[int] = None
    column: Optional[int] = None             # 1-based source column
    target: Optional[str] = None             # Resolved target or built-in model
    receiver_evidence: List[str] = []        # Receiver/resolution evidence
    arguments: List[str] = []                # Bounded argument descriptions
    operation_bound: str = "Unknown"         # Per-operation modeled bound
    loop_depth: int = 0
    loop_multiplier: Optional[str] = None    # e.g. "n" or "n^2"
    enclosing_loop_id: Optional[str] = None
    composition: str = ""                    # Contribution to the aggregate bound
    assumptions: List[str] = []
    limitations: List[str] = []
    confidence: Literal["HIGH", "MEDIUM", "LOW", "UNSUPPORTED"] = "HIGH"
```

---

## 7. Analysis Status and Confidence Semantics

### 7.1 Status Semantics (`analysis_status`)

- `COMPLETE`: Derivation succeeded with complete call graph resolution and full operation cost models.
- `PARTIAL`: Analysis encountered unresolved external calls or missing cost models, but valid partial lower/upper bounds were established.
- `UNSUPPORTED`: Analysis detected non-standard recurrences or control flows that cannot be mathematically proven statically.
- `LEGACY_RECORD`: Assigned by the `AnalyzeResponse` model validator when `analysis_schema_version is None` and `analysis_status is None`. This occurs for older historical records or when `AnalysisService` returns an error response on syntax/parser failure (as error responses omit those fields).

### 7.2 Confidence Semantics (`confidence`)

- `"HIGH"`: Derived with exact closed-form solutions and complete call graph edges.
- `"MEDIUM"`: Inferred using symbolic heuristics (e.g. dependent loop bounds or estimated state spaces).
- `"LOW"`: Derived with unresolved external references, unmodeled dynamic operations, or syntax failures.
- `"UNSUPPORTED"`: Structure could not be mapped to any known asymptotic bound.

> [!NOTE]
> In `backend/app/schemas/analysis.py`, the `confidence` field is typed as `str` (not a restricted Pydantic `Literal`), though the analyzer strictly emits one of the four documented canonical values.

---

## 8. CFG and Phase 1B.2 Dynamic Metrics Integration

### 8.1 Runtime Analysis Paths

The `/api/analyze` endpoint executes two distinct runtime paths depending on whether the submitted Python code passes AST parsing:

```text
Path A: Successful Parsing Path
-------------------------------
POST /api/analyze
       │
       ▼
AnalyzeRequest
       │
       ▼
AnalysisService.analyze_code()
       │
       ▼
SafeASTParser.parse_code()
       │
       ▼
ComplexityAnalyzer.analyze()
       │
       ▼
UnifiedMetricsPipeline.run(tree)
       │
       ▼
AnalyzeResponse (scope_metrics, project_metrics populated)
```

```text
Path B: Parsing Failure Path
----------------------------
POST /api/analyze
       │
       ▼
AnalyzeRequest
       │
       ▼
AnalysisService.analyze_code()
       │
       ▼
SafeASTParser.parse_code()
       │
       ▼
Early SyntaxErrorInfo Return
(AnalyzeResponse with success=False, error populated)
```

#### Key Runtime Behaviors

1. **Successful Submissions**:
   - `SafeASTParser.parse_code()` validates resource limits and creates an AST tree.
   - `ComplexityAnalyzer.analyze()` runs `UnifiedMetricsPipeline.run(tree)`.
   - The returned `scope_metrics` (canonical per-scope records in lexical preorder) and `project_metrics` (project-wide summary, diagnostic populations, and 5-dimension correlation report) populate `AnalyzeResponse`.
2. **Parser Failures**:
   - When Python syntax errors or parser resource violations occur, `AnalysisService.analyze_code()` returns an early error response immediately.
   - **Neither `ComplexityAnalyzer` nor `UnifiedMetricsPipeline` is invoked.**
   - While the Pydantic response model defines default values (`scope_metrics = []` and `project_metrics = null`), the metrics pipeline does not execute on failed parses.
3. **Database Persistence Distinction**:
   - `scope_metrics` and `project_metrics` are computed dynamically on each request and serialized into the HTTP response.
   - They are **not persisted** to `AnalysisResult` in the relational database.
   - Responses retrieved from the history endpoint (`GET /api/history/{submission_id}`) omit these fields (returning them as `[]` and `null`).

---

## 9. Request and Response Examples

### 9.1 Working cURL Command

```bash
curl -X POST http://127.0.0.1:8000/api/analyze \
  -H "Content-Type: application/json" \
  -d '{"code":"def total(items):\n    return sum(items)\n","title":"Example Analysis"}'
```

### 9.2 Representative Successful Response (HTTP 200)

```json
{
  "success": true,
  "time_complexity": "O(n)",
  "tight_bound": "Θ(n)",
  "space_complexity": "O(1)",
  "space_breakdown": {
    "auxiliary": "O(1)",
    "recursion_stack": "O(1)",
    "output": "O(1)",
    "total_retained": "O(1)",
    "peak_live_heap": "O(1)",
    "active_frames": "O(1)",
    "cache_retained": "O(1)"
  },
  "confidence": "HIGH",
  "confidence_reasons": [
    "Evaluated analysis scope: function (target: total)"
  ],
  "complexity_reasoning": "Dominant computational cost derived as O(n).",
  "recurrence": {
    "present": false,
    "expression": null,
    "is_solved": false,
    "branching_factor": 0,
    "total_call_sites": 0,
    "derivation_steps": []
  },
  "statistics": {
    "function_count": 1,
    "loop_count": 0,
    "for_loop_count": 0,
    "while_loop_count": 0,
    "conditional_count": 0,
    "max_nesting_depth": 1,
    "recursion_detected": false,
    "recursion_count": 0,
    "operation_count": 1,
    "comprehension_count": 0,
    "imported_modules": []
  },
  "detected_patterns": [
    "Sequential call to 'sum' (O(n))"
  ],
  "optimization_suggestions": [],
  "structure": {
    "nodes": [
      {
        "id": "root_1",
        "label": "Module / Program Entry",
        "node_type": "root",
        "line": 1,
        "complexity": "O(1)",
        "details": "Program execution entry point"
      },
      {
        "id": "function_2",
        "label": "total(items)",
        "node_type": "function",
        "line": 1,
        "complexity": null,
        "details": "Function definition with 1 parameters"
      },
      {
        "id": "return_3",
        "label": "return sum(items)",
        "node_type": "return",
        "line": 2,
        "complexity": "O(1)",
        "details": "Function return point"
      }
    ],
    "edges": [
      {
        "id": "edge_1",
        "source": "root_1",
        "target": "function_2",
        "label": "defines"
      },
      {
        "id": "edge_2",
        "source": "function_2",
        "target": "return_3",
        "label": "returns"
      }
    ]
  },
  "graph": {
    "active_complexity": "O(n)",
    "growth_points": [
      {
        "n": 1,
        "O(1)": 1.0,
        "O(log n)": 0.0,
        "O(n)": 1.0,
        "O(n log n)": 0.0,
        "O(n²)": 1.0,
        "O(n³)": 1.0,
        "O(2^n)": 2.0,
        "O(3^n)": 3.0,
        "O(n!)": 1.0
      },
      {
        "n": 2,
        "O(1)": 1.0,
        "O(log n)": 1.0,
        "O(n)": 2.0,
        "O(n log n)": 2.0,
        "O(n²)": 4.0,
        "O(n³)": 8.0,
        "O(2^n)": 4.0,
        "O(3^n)": 9.0,
        "O(n!)": 2.0
      },
      {
        "n": 4,
        "O(1)": 1.0,
        "O(log n)": 2.0,
        "O(n)": 4.0,
        "O(n log n)": 8.0,
        "O(n²)": 16.0,
        "O(n³)": 64.0,
        "O(2^n)": 16.0,
        "O(3^n)": 81.0,
        "O(n!)": 24.0
      },
      {
        "n": 8,
        "O(1)": 1.0,
        "O(log n)": 3.0,
        "O(n)": 8.0,
        "O(n log n)": 24.0,
        "O(n²)": 64.0,
        "O(n³)": 512.0,
        "O(2^n)": 256.0,
        "O(3^n)": 5000.0,
        "O(n!)": 5000.0
      },
      {
        "n": 16,
        "O(1)": 1.0,
        "O(log n)": 4.0,
        "O(n)": 16.0,
        "O(n log n)": 64.0,
        "O(n²)": 256.0,
        "O(n³)": 4096.0,
        "O(2^n)": 5000.0,
        "O(3^n)": 5000.0,
        "O(n!)": 5000.0
      },
      {
        "n": 32,
        "O(1)": 1.0,
        "O(log n)": 5.0,
        "O(n)": 32.0,
        "O(n log n)": 160.0,
        "O(n²)": 1024.0,
        "O(n³)": 5000.0,
        "O(2^n)": 5000.0,
        "O(3^n)": 5000.0,
        "O(n!)": 5000.0
      },
      {
        "n": 64,
        "O(1)": 1.0,
        "O(log n)": 6.0,
        "O(n)": 64.0,
        "O(n log n)": 384.0,
        "O(n²)": 4096.0,
        "O(n³)": 5000.0,
        "O(2^n)": 5000.0,
        "O(3^n)": 5000.0,
        "O(n!)": 5000.0
      }
    ],
    "disclaimer": "Theoretical asymptotic growth rate. This illustrates mathematical scaling, not hardware-dependent runtime benchmarks."
  },
  "functions": [],
  "loops": [],
  "recursion": {},
  "analysis_scope": "function",
  "analysis_target": "total",
  "function_analyses": [
    {
      "func_id": "total@1",
      "name": "total",
      "func_type": "function",
      "time_complexity": "O(n)",
      "tight_bound": "Θ(n)",
      "known_time_complexity": "O(n)",
      "known_space_complexity": "O(1)",
      "space_complexity": "O(1)",
      "confidence": "HIGH",
      "is_recursive": false,
      "reasoning": "Dominant computational cost derived as O(n).",
      "patterns": [
        "Sequential call to 'sum' (O(n))"
      ],
      "unresolved_costs": [],
      "unresolved_calls": [],
      "limitations": [],
      "loops_count": 0,
      "call_graph_complete": true,
      "cost_model_complete": true,
      "analysis_complete": true,
      "analysis_status": "COMPLETE"
    }
  ],
  "call_graph_complete": true,
  "cost_model_complete": true,
  "analysis_complete": true,
  "analysis_status": "COMPLETE",
  "analysis_schema_version": "1.1",
  "known_time_complexity": "O(n)",
  "known_space_complexity": "O(1)",
  "unresolved_costs": [],
  "unresolved_calls": [],
  "unsupported_patterns": [],
  "limitations": [],
  "call_graph": {
    "functions": [
      {
        "func_id": "<module>",
        "name": "<module>",
        "qualified_name": "<module>",
        "func_type": "module",
        "lineno": 1,
        "end_lineno": 1,
        "parent_scope_id": null,
        "parameters": [],
        "decorators": [],
        "is_generator": false,
        "is_async": false,
        "is_async_generator": false,
        "has_unknown_decorator": false,
        "is_recursive": false
      },
      {
        "func_id": "total@1",
        "name": "total",
        "qualified_name": "total",
        "func_type": "function",
        "lineno": 1,
        "end_lineno": 2,
        "parent_scope_id": "<module>",
        "parameters": [
          "items"
        ],
        "decorators": [],
        "is_generator": false,
        "is_async": false,
        "is_async_generator": false,
        "has_unknown_decorator": false,
        "is_recursive": false
      }
    ],
    "call_sites": [
      {
        "caller_id": "total@1",
        "callee_id": null,
        "callee_name": "sum",
        "lineno": 2,
        "col_offset": 11,
        "is_in_loop": false,
        "loop_depth": 0,
        "is_resolved": false,
        "unresolved_reason": "builtin:sum",
        "args": [
          "var:items"
        ],
        "arg_classifications": [
          {
            "category": "SAME_INPUT_SIZE",
            "detail": "items"
          }
        ],
        "is_awaited": false,
        "is_consumed_generator": false,
        "is_builtin": true
      }
    ],
    "unresolved_calls": [],
    "recursion_components": [],
    "scc_count": 1,
    "mermaid": "flowchart TD\n    module[\"&lt;module&gt; (Module Entry)\"]\n    total_1[\"total (function)\"]"
  },
  "error": null,
  "submission_id": "cb3a17e5-236b-402f-9492-4d28e1c7969f",
  "persistence_status": "saved",
  "persistence_warning": null,
  "scope_metrics": [
    {
      "scope_id": "<module>",
      "name": "<module>",
      "scope_type": "module",
      "lineno": 1,
      "end_lineno": 1,
      "cyclomatic": {
        "cyclomatic_status": "COMPLETE",
        "cyclomatic_complexity": 1,
        "graph_cyclomatic": 1,
        "decision_cyclomatic": 1,
        "cyclomatic_discrepancy": 0,
        "risk_rank": "A",
        "is_provisional": false,
        "total_nodes": 3,
        "total_edges": 2,
        "reachable_nodes": 3,
        "reachable_edges": 2,
        "unreachable_basic_blocks": 0,
        "decision_points": {},
        "limitations": []
      },
      "structural": {
        "statement_count": 1,
        "top_level_statement_count": 1,
        "ast_node_count": 2,
        "ast_depth": 2,
        "control_nesting_depth": 0,
        "if_statement_count": 0,
        "if_expression_count": 0,
        "conditional_count": 0,
        "boolean_operator_count": 0,
        "assertion_count": 0,
        "loop_count": 0,
        "comprehension_count": 0,
        "parameter_count": null,
        "return_count": null,
        "diagnostics": []
      },
      "halstead": {
        "distinct_operators": 1,
        "distinct_operands": 1,
        "total_operators": 1,
        "total_operands": 1,
        "vocabulary": 2,
        "length": 2,
        "volume": 2.0,
        "difficulty": 0.5,
        "effort": 1.0,
        "theoretical_time_seconds": 0.05555555555555555,
        "theoretical_delivered_bugs": 0.0006666666666666666,
        "volume_status": "AVAILABLE",
        "difficulty_status": "AVAILABLE",
        "effort_status": "AVAILABLE",
        "undefined_reasons": [],
        "syntax_coverage_status": "FULL",
        "unclassified_syntax_nodes": [],
        "operator_inventory": {
          "op:def": 1
        },
        "operand_inventory": {
          "id:total": 1
        }
      }
    },
    {
      "scope_id": "total@1",
      "name": "total",
      "scope_type": "function",
      "lineno": 1,
      "end_lineno": 2,
      "cyclomatic": {
        "cyclomatic_status": "COMPLETE",
        "cyclomatic_complexity": 1,
        "graph_cyclomatic": 1,
        "decision_cyclomatic": 1,
        "cyclomatic_discrepancy": 0,
        "risk_rank": "A",
        "is_provisional": false,
        "total_nodes": 3,
        "total_edges": 2,
        "reachable_nodes": 3,
        "reachable_edges": 2,
        "unreachable_basic_blocks": 0,
        "decision_points": {},
        "limitations": []
      },
      "structural": {
        "statement_count": 1,
        "top_level_statement_count": 1,
        "ast_node_count": 7,
        "ast_depth": 4,
        "control_nesting_depth": 0,
        "if_statement_count": 0,
        "if_expression_count": 0,
        "conditional_count": 0,
        "boolean_operator_count": 0,
        "assertion_count": 0,
        "loop_count": 0,
        "comprehension_count": 0,
        "parameter_count": 1,
        "return_count": 1,
        "diagnostics": []
      },
      "halstead": {
        "distinct_operators": 2,
        "distinct_operands": 2,
        "total_operators": 2,
        "total_operands": 3,
        "vocabulary": 4,
        "length": 5,
        "volume": 10.0,
        "difficulty": 1.5,
        "effort": 15.0,
        "theoretical_time_seconds": 0.8333333333333334,
        "theoretical_delivered_bugs": 0.0033333333333333335,
        "volume_status": "AVAILABLE",
        "difficulty_status": "AVAILABLE",
        "effort_status": "AVAILABLE",
        "undefined_reasons": [],
        "syntax_coverage_status": "FULL",
        "unclassified_syntax_nodes": [],
        "operator_inventory": {
          "op:return": 1,
          "op:call": 1
        },
        "operand_inventory": {
          "id:items": 2,
          "id:sum": 1
        }
      }
    }
  ],
  "project_metrics": {
    "total_scopes": 2,
    "procedural_scopes": 1,
    "module_scopes": 1,
    "class_scopes": 0,
    "average_statement_count": 1.0,
    "average_ast_depth": 4.0,
    "average_control_nesting_depth": 0.0,
    "average_cyclomatic_complexity": 1.0,
    "cyclomatic_evaluated_scopes": 1,
    "average_halstead_volume": 10.0,
    "average_halstead_effort": 15.0,
    "halstead_volume_evaluated_scopes": 1,
    "halstead_effort_evaluated_scopes": 1,
    "partial_coverage_volume_scopes": 0,
    "average_partial_halstead_volume": null,
    "partial_coverage_effort_scopes": 0,
    "average_partial_halstead_effort": null,
    "unclassified_syntax_scopes": 0,
    "correlation": {
      "eligible_scope_count": 1,
      "dimensions": {
        "cyclomatic_vs_statement_count": {
          "dimension_name": "cyclomatic_vs_statement_count",
          "pearson_r": null,
          "spearman_rho": null,
          "sample_size": 1,
          "status": "INSUFFICIENT_SAMPLE",
          "diagnostic_message": "Insufficient sample size (n=1 < 3) for correlation analysis",
          "pairs": [
            {
              "scope_id": "total@1",
              "cyclomatic_complexity": 1,
              "metric_value": 1.0
            }
          ]
        },
        "cyclomatic_vs_ast_depth": {
          "dimension_name": "cyclomatic_vs_ast_depth",
          "pearson_r": null,
          "spearman_rho": null,
          "sample_size": 1,
          "status": "INSUFFICIENT_SAMPLE",
          "diagnostic_message": "Insufficient sample size (n=1 < 3) for correlation analysis",
          "pairs": [
            {
              "scope_id": "total@1",
              "cyclomatic_complexity": 1,
              "metric_value": 4.0
            }
          ]
        },
        "cyclomatic_vs_control_nesting_depth": {
          "dimension_name": "cyclomatic_vs_control_nesting_depth",
          "pearson_r": null,
          "spearman_rho": null,
          "sample_size": 1,
          "status": "INSUFFICIENT_SAMPLE",
          "diagnostic_message": "Insufficient sample size (n=1 < 3) for correlation analysis",
          "pairs": [
            {
              "scope_id": "total@1",
              "cyclomatic_complexity": 1,
              "metric_value": 0.0
            }
          ]
        },
        "cyclomatic_vs_halstead_volume": {
          "dimension_name": "cyclomatic_vs_halstead_volume",
          "pearson_r": null,
          "spearman_rho": null,
          "sample_size": 1,
          "status": "INSUFFICIENT_SAMPLE",
          "diagnostic_message": "Insufficient sample size (n=1 < 3) for correlation analysis",
          "pairs": [
            {
              "scope_id": "total@1",
              "cyclomatic_complexity": 1,
              "metric_value": 10.0
            }
          ]
        },
        "cyclomatic_vs_halstead_effort": {
          "dimension_name": "cyclomatic_vs_halstead_effort",
          "pearson_r": null,
          "spearman_rho": null,
          "sample_size": 1,
          "status": "INSUFFICIENT_SAMPLE",
          "diagnostic_message": "Insufficient sample size (n=1 < 3) for correlation analysis",
          "pairs": [
            {
              "scope_id": "total@1",
              "cyclomatic_complexity": 1,
              "metric_value": 15.0
            }
          ]
        }
      },
      "disclaimer": "Statistical correlation reflects descriptive co-variation across complete procedural scopes within this submission. It does not demonstrate causality or predict runtime performance."
    }
  }
}
```

### 9.3 Representative Syntax Error Response (HTTP 200)

```json
{
  "success": false,
  "time_complexity": "N/A",
  "tight_bound": null,
  "space_complexity": "N/A",
  "space_breakdown": {
    "auxiliary": "O(1)",
    "recursion_stack": "O(1)",
    "output": "O(1)",
    "total_retained": "O(1)",
    "peak_live_heap": "O(1)",
    "active_frames": "O(1)",
    "cache_retained": "O(1)"
  },
  "confidence": "LOW",
  "confidence_reasons": [],
  "complexity_reasoning": "Code could not be analyzed due to a syntax error on line 2: invalid syntax",
  "recurrence": {
    "present": false,
    "expression": null,
    "is_solved": false,
    "branching_factor": 0,
    "total_call_sites": 0,
    "derivation_steps": []
  },
  "statistics": {
    "function_count": 0,
    "loop_count": 0,
    "for_loop_count": 0,
    "while_loop_count": 0,
    "conditional_count": 0,
    "max_nesting_depth": 0,
    "recursion_detected": false,
    "recursion_count": 0,
    "operation_count": 0,
    "comprehension_count": 0,
    "imported_modules": []
  },
  "detected_patterns": [
    "Syntax Error"
  ],
  "optimization_suggestions": [],
  "structure": {
    "nodes": [],
    "edges": []
  },
  "graph": {
    "active_complexity": "O(1)",
    "growth_points": [],
    "disclaimer": "Theoretical asymptotic growth rate. This illustrates mathematical scaling, not hardware-dependent runtime benchmarks."
  },
  "functions": [],
  "loops": [],
  "recursion": {},
  "analysis_scope": null,
  "analysis_target": null,
  "function_analyses": [],
  "call_graph_complete": null,
  "cost_model_complete": null,
  "analysis_complete": null,
  "analysis_status": "LEGACY_RECORD",
  "analysis_schema_version": null,
  "known_time_complexity": null,
  "known_space_complexity": null,
  "unresolved_costs": [],
  "unresolved_calls": [],
  "unsupported_patterns": [],
  "limitations": [],
  "call_graph": {},
  "error": {
    "line": 2,
    "column": 9,
    "message": "invalid syntax",
    "snippet": "   print('missing parenthesis'"
  },
  "submission_id": null,
  "persistence_status": null,
  "persistence_warning": null,
  "scope_metrics": [],
  "project_metrics": null
}
```

### 9.4 Representative Validation Errors

#### Whitespace-Only Code (HTTP 400)
```json
{
  "detail": "Source code cannot be empty."
}
```

#### Missing Required `code` Field (HTTP 422)
```json
{
  "detail": [
    {
      "type": "missing",
      "loc": ["body", "code"],
      "msg": "Field required",
      "input": {
        "title": "Missing code"
      }
    }
  ]
}
```

---

## 10. Frontend Client Integration

The Next.js client interacts with the analysis API via `frontend/lib/api.ts` and `frontend/types/analysis.ts`.

### 10.1 `analyzeCode()` Implementation
```typescript
const API_BASE = process.env.NEXT_PUBLIC_API_URL || "http://localhost:8000/api";

export async function analyzeCode(code: string, title?: string): Promise<AnalyzeResponse> {
  const response = await fetch(`${API_BASE}/analyze`, {
    method: "POST",
    headers: {
      "Content-Type": "application/json",
    },
    body: JSON.stringify({
      code,
      title: title || "Analysis Session",
    }),
  });

  if (!response.ok) {
    const errorData = await response.json().catch(() => ({ detail: "Network request failed" }));
    throw new Error(errorData.detail || `Server error: ${response.status}`);
  }

  return response.json();
}
```

### 10.2 Contract Differences between Frontend and Backend

1. **Title Default Fallback**: The backend schema defaults `title` to `"Untitled Snippet"`. The frontend client helper `analyzeCode` defaults an omitted title to `"Analysis Session"` before sending the JSON body.
2. **`project_id` Field**: The backend schema accepts an optional `project_id`. The current frontend `analyzeCode()` client does not transmit `project_id`.
3. **Type Constraints**: In `frontend/types/analysis.ts`, `confidence` is strongly typed as `"HIGH" | "MEDIUM" | "LOW" | "UNSUPPORTED"`, aligning with backend analyzer behavior even though the backend Pydantic model declares `confidence: str`.

---

## 11. Source References and Regression Tests

### Published Implementation Modules
- API Route: [`backend/app/api/routes/analyze.py`](../../backend/app/api/routes/analyze.py)
- Application Entrypoint: [`backend/app/main.py`](../../backend/app/main.py)
- Analysis Schemas: [`backend/app/schemas/analysis.py`](../../backend/app/schemas/analysis.py)
- Metric Schemas: [`backend/app/schemas/metrics.py`](../../backend/app/schemas/metrics.py)
- Analysis Service: [`backend/app/services/analysis_service.py`](../../backend/app/services/analysis_service.py)
- Parser: [`backend/app/analyzers/ast_parser.py`](../../backend/app/analyzers/ast_parser.py)
- Complexity Analyzer: [`backend/app/analyzers/complexity_analyzer.py`](../../backend/app/analyzers/complexity_analyzer.py)
- Unified Pipeline: [`backend/app/analyzers/metrics_pipeline.py`](../../backend/app/analyzers/metrics_pipeline.py)
- Configuration: [`backend/app/core/config.py`](../../backend/app/core/config.py)
- Frontend Client: [`frontend/lib/api.ts`](../../frontend/lib/api.ts)
- Frontend TypeScript Contracts: [`frontend/types/analysis.ts`](../../frontend/types/analysis.ts)

### Verified Regression Tests
- Endpoint & Status Codes: [`backend/tests/test_api.py`](../../backend/tests/test_api.py)
- Error Sanitization & Detail Preservation: [`backend/tests/test_error_sanitization.py`](../../backend/tests/test_error_sanitization.py)
- Persistence Reporting & Status Semantics: [`backend/tests/test_persistence_reporting.py`](../../backend/tests/test_persistence_reporting.py)
- Metrics Pipeline & Serialization: [`backend/tests/test_metrics_pipeline_integration.py`](../../backend/tests/test_metrics_pipeline_integration.py)
- Schema Validators & Legacy Fallback: [`backend/tests/test_metrics_schemas.py`](../../backend/tests/test_metrics_schemas.py)
