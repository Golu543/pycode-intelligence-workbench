import pytest
from fastapi.testclient import TestClient

from app.analyzers.complexity_classes import ComplexityClass
from app.analyzers.cost_composer import FunctionCost
from app.analyzers.cost_evidence import (
    MAX_COST_EVIDENCE_RECORDS,
    MAX_EVIDENCE_TEXT_LENGTH,
    build_cost_evidence,
)
from app.schemas.analysis import (
    AnalyzeResponse,
    COST_EVIDENCE_SCHEMA_VERSION,
    CodeStatistics,
    CodeStructureData,
    TheoreticalGraphData,
)


def _analyze(client: TestClient, code: str) -> dict:
    response = client.post("/api/analyze", json={"title": "Cost evidence", "code": code})
    assert response.status_code == 200, response.text
    return response.json()


def _evidence_for(data: dict, operation: str) -> list[dict]:
    return [record for record in data["cost_evidence"] if record["operation"] == operation]


def test_cost_evidence_schema_is_versioned_and_legacy_defaults_are_empty(client: TestClient):
    data = _analyze(client, "def constant():\n    values = [1]\n    return len(values)\n")

    assert data["cost_evidence_schema_version"] == COST_EVIDENCE_SCHEMA_VERSION == "1.0"
    assert data["cost_evidence_truncated"] is False
    assert isinstance(data["cost_evidence"], list)
    assert "Structured cost evidence records for this conclusion" in data["complexity_reasoning"]
    for record in data["cost_evidence"]:
        assert record["evidence_id"].startswith("ev_")
        assert record["scope_id"]
        assert record["scope_name"]
        assert record["operation"]
        assert record["operation_kind"] in {
            "call", "builtin_operation", "loop", "callback",
            "recurrence", "allocation", "class_definition",
        }
        assert record["source_kind"] in {
            "proven_builtin", "resolved_user_function", "inferred", "unresolved",
        }
        assert record["line"] is None or record["line"] >= 1
        assert record["column"] is None or record["column"] >= 1
        assert record["operation_bound"]
        assert record["loop_depth"] >= 0
        assert record["composition"]
        assert record["confidence"] in {"HIGH", "MEDIUM", "LOW", "UNSUPPORTED"}

    legacy = AnalyzeResponse(
        success=True,
        time_complexity="O(1)",
        space_complexity="O(1)",
        confidence="HIGH",
        complexity_reasoning="Legacy response",
        statistics=CodeStatistics(),
        structure=CodeStructureData(),
        graph=TheoreticalGraphData(active_complexity="O(1)"),
    )
    assert legacy.cost_evidence == []
    assert legacy.cost_evidence_schema_version == "1.0"
    assert legacy.cost_evidence_truncated is False


def test_proven_list_append_and_inferred_builtin_operations_are_distinguished(
    client: TestClient,
):
    list_data = _analyze(
        client,
        """def build(n):
    items = []
    for i in range(n):
        items.append(i)
    return items
""",
    )

    appends = _evidence_for(list_data, "append")
    assert len(appends) == 1
    append = appends[0]
    assert append["scope_name"] == "build"
    assert append["operation_kind"] == "call"
    assert append["source_kind"] == "proven_builtin"
    assert append["target"] == "list.append"
    assert append["line"] == 4
    assert append["column"] == 9
    assert append["operation_bound"] == "O(1)"
    assert append["loop_depth"] == 1
    assert append["loop_multiplier"] == "n"
    assert any("list literal" in item for item in append["receiver_evidence"])
    assert "loop depth 1" in append["composition"]

    loops = [record for record in list_data["cost_evidence"] if record["operation_kind"] == "loop"]
    assert len(loops) == 1
    assert loops[0]["operation"] == "for"
    assert loops[0]["source_kind"] == "inferred"
    assert loops[0]["line"] == 3
    assert loops[0]["column"] == 5
    assert loops[0]["operation_bound"] == "O(n)"
    assert loops[0]["loop_depth"] == 1
    assert loops[0]["loop_multiplier"] == "n"
    assert "subtree bound O(n)" in loops[0]["composition"]

    inferred_data = _analyze(
        client,
        """def scan(values, target):
    seen = set()
    for value in values:
        if value in seen:
            seen.add(value)
        part = values[1:]
    return part
""",
    )
    (membership,) = _evidence_for(inferred_data, "membership")
    assert membership["operation_kind"] == "builtin_operation"
    assert membership["source_kind"] == "inferred"
    assert membership["line"] == 4
    assert membership["column"] == 12
    assert membership["operation_bound"] == "O(1)"
    assert any("classified the container as 'set'" in item for item in membership["receiver_evidence"])
    assert any("binding evidence" in item for item in membership["assumptions"])
    assert not any("name heuristic" in item for item in membership["assumptions"])

    (slice_record,) = _evidence_for(inferred_data, "slice")
    assert slice_record["operation_kind"] == "builtin_operation"
    assert slice_record["source_kind"] == "inferred"
    assert slice_record["target"] == "sequence.slice"
    assert slice_record["line"] == 6
    assert slice_record["loop_depth"] == 1
    assert any("receiver dispatch is not proven" in item for item in slice_record["assumptions"])


def test_nested_loops_record_source_locations_and_loop_multipliers(client: TestClient):
    data = _analyze(
        client,
        """def matrix(n):
    total = 0
    for i in range(n):
        for j in range(n):
            total += i * j
    return total
""",
    )

    loops = [record for record in data["cost_evidence"] if record["operation_kind"] == "loop"]
    assert len(loops) == 2
    outer, inner = loops
    assert outer["line"] == 3 and outer["column"] == 5
    assert outer["loop_depth"] == 1 and outer["loop_multiplier"] == "n"
    assert outer["operation_bound"] == "O(n)"
    assert "subtree bound O(n²)" in outer["composition"]
    assert inner["line"] == 4 and inner["column"] == 9
    assert inner["loop_depth"] == 2 and inner["loop_multiplier"] == "n^2"
    assert inner["enclosing_loop_id"] is not None
    assert "Loop depth 2 contributes multiplier n^2" in inner["composition"]
    assert all(record["source_kind"] == "inferred" for record in loops)


def test_logarithmic_loop_reports_log_multiplier_not_depth(client: TestClient):
    data = _analyze(
        client,
        """def halve(n):
    steps = 0
    while n > 1:
        n //= 2
        steps += 1
    return steps
""",
    )

    loops = [record for record in data["cost_evidence"] if record["operation_kind"] == "loop"]
    assert len(loops) == 1
    record = loops[0]
    assert record["operation_bound"] == "O(log n)"
    assert record["loop_multiplier"] == "log n"
    assert "Loop depth 1 contributes multiplier log n" in record["composition"]


def test_nested_loops_with_different_bounds_compose_actual_multiplier(
    client: TestClient,
):
    data = _analyze(
        client,
        """def mixed(n, m):
    total = 0
    for i in range(n):
        for j in range(m):
            total += i * j
    return total
""",
    )

    loops = [record for record in data["cost_evidence"] if record["operation_kind"] == "loop"]
    assert len(loops) == 2
    outer, inner = loops
    assert outer["loop_multiplier"] == "n"
    assert inner["operation_bound"] == "O(m)"
    assert inner["loop_multiplier"] == "n*m"
    assert "Loop depth 2 contributes multiplier n*m" in inner["composition"]


def test_nested_logarithmic_loop_composes_with_outer_linear_bound(
    client: TestClient,
):
    data = _analyze(
        client,
        """def scan(n, m):
    total = 0
    for i in range(n):
        while m > 1:
            m //= 2
            total += 1
    return total
""",
    )

    loops = [record for record in data["cost_evidence"] if record["operation_kind"] == "loop"]
    assert len(loops) == 2
    outer, inner = loops
    assert outer["loop_multiplier"] == "n"
    assert inner["loop_multiplier"] == "n log n"
    assert "Loop depth 2 contributes multiplier n log n" in inner["composition"]


def test_resolved_user_call_and_key_callback_evidence(client: TestClient):
    data = _analyze(
        client,
        """def helper(x):
    return sum(x)

def process(rows):
    return sorted(rows, key=lambda row: helper(row))
""",
    )

    assert data["analysis_status"] == "PARTIAL"
    helpers = _evidence_for(data, "helper")
    assert len(helpers) == 1
    helper = helpers[0]
    assert helper["scope_name"] == "process"
    assert helper["operation_kind"] == "call"
    assert helper["source_kind"] == "resolved_user_function"
    assert helper["line"] == 5
    assert helper["target"].startswith("helper@")
    assert helper["operation_bound"] == "O(n)"
    assert helper["arguments"] == ["var:row"]
    assert any("Resolved to user function 'helper'" in item for item in helper["receiver_evidence"])

    (sorted_record,) = _evidence_for(data, "sorted")
    assert sorted_record["source_kind"] == "proven_builtin"
    assert sorted_record["operation_bound"] == "O(n log n)"

    (callback,) = [record for record in data["cost_evidence"] if record["operation_kind"] == "callback"]
    assert callback["operation"] == "lambda"
    assert callback["source_kind"] == "unresolved"
    assert callback["line"] == 5
    assert callback["operation_bound"] == "Unknown"
    assert callback["confidence"] == "LOW"
    assert callback["loop_depth"] == 0
    assert any("callback_repetition" in item for item in callback["limitations"])
    assert "once per element" in callback["composition"]

    # The helper's own scope also records its resolved built-in sum call.
    helper_scope = [record for record in data["cost_evidence"] if record["scope_name"] == "helper"]
    assert any(
        record["operation"] == "sum"
        and record["source_kind"] == "proven_builtin"
        and record["operation_bound"] == "O(n)"
        for record in helper_scope
    )


def test_deferred_callback_and_unresolved_len_are_partial(client: TestClient):
    data = _analyze(
        client,
        """def outer(values):
    callback = lambda: sorted(values)
    return len(values)
""",
    )

    assert data["analysis_status"] == "PARTIAL"
    assert data["analysis_complete"] is False
    (callback,) = [record for record in data["cost_evidence"] if record["operation_kind"] == "callback"]
    assert callback["source_kind"] == "unresolved"
    assert callback["line"] == 2
    assert callback["column"] == 16
    assert callback["operation_bound"] == "Unknown"
    assert any("deferred_callback" in item for item in callback["limitations"])
    assert "Deferred lambda is not invoked" in callback["composition"]

    (length_record,) = _evidence_for(data, "len")
    assert length_record["source_kind"] == "unresolved"
    assert length_record["line"] == 3
    assert length_record["operation_bound"] == "Unknown"
    assert any("unproven receiver type" in item for item in length_record["limitations"])


def test_unresolved_call_in_loop_preserves_known_contribution_in_evidence(client: TestClient):
    data = _analyze(
        client,
        """def process(rows, n):
    for _ in range(n):
        transform(rows)
""",
    )

    assert data["analysis_status"] == "PARTIAL"
    assert data["cost_model_complete"] is False
    assert data["known_time_complexity"] == "O(n)"
    transform_records = _evidence_for(data, "transform")
    assert len(transform_records) == 1
    transform = transform_records[0]
    assert transform["scope_name"] == "process"
    assert transform["operation_kind"] == "call"
    assert transform["source_kind"] == "unresolved"
    assert transform["line"] == 3
    assert transform["column"] == 9
    assert transform["loop_depth"] == 1
    assert transform["loop_multiplier"] == "n"
    assert transform["operation_bound"] == "Unknown"
    assert transform["confidence"] == "LOW"
    assert any("unresolved external call 'transform' on line 3" in item for item in transform["limitations"])
    assert "known contribution remains O(n)" in transform["composition"]
    assert "PARTIAL" in transform["composition"]
    assert any(
        record["operation_kind"] == "loop" and record["line"] == 2
        for record in data["cost_evidence"]
    )


def test_async_for_loop_is_partial_and_has_unresolved_evidence(client: TestClient):
    data = _analyze(
        client,
        """async def stream(rows):
    async for row in rows:
        pass
""",
    )

    assert data["analysis_status"] == "PARTIAL"
    async_loops = [record for record in data["cost_evidence"] if record["operation"] == "async_for"]
    assert len(async_loops) == 1
    record = async_loops[0]
    assert record["operation_kind"] == "loop"
    assert record["source_kind"] == "inferred"
    assert record["operation_bound"] == "Unknown"
    assert record["confidence"] == "LOW"
    assert record["loop_multiplier"] is None
    assert "multiplier unresolved" in record["composition"]
    assert any("asynchronous iteration" in item.lower() for item in record["limitations"])


class _FakeCallSite:
    def __init__(self, index: int):
        self.caller_id = "many@1"
        self.callee_id = None
        self.callee_name = "op"
        self.lineno = index + 2
        self.col_offset = 4
        self.is_in_loop = False
        self.loop_depth = 0
        self.enclosing_loop_id = None
        self.arg_descriptions = ["x" * 1000]
        self.arg_classifications = []
        self.is_resolved = False
        self.is_builtin = False
        self.call_node = None
        self.delegation = None
        self.is_in_async_loop = False


class _FakeGraph:
    def __init__(self, count: int):
        self.call_sites = [_FakeCallSite(index) for index in range(count)]


class _FakeComposer:
    def __init__(self, count: int):
        cost = FunctionCost("many@1", "many")
        cost.time_complexity = ComplexityClass.constant()
        self.computed_costs = {"many@1": cost}
        self.operation_reports = {}
        self.call_graph = _FakeGraph(count)

    def _resolve_call_site_cost(self, site):
        return ComplexityClass.constant(), True, "Modeled operation " + "z" * 1000


def test_cost_evidence_inventory_is_bounded_and_strings_are_clipped():
    records, truncated = build_cost_evidence(
        _FakeComposer(MAX_COST_EVIDENCE_RECORDS + 25)
    )

    assert truncated is True
    assert len(records) == MAX_COST_EVIDENCE_RECORDS
    assert len({record.evidence_id for record in records}) == len(records)

    def assert_clipped(value):
        if isinstance(value, str):
            assert len(value) <= MAX_EVIDENCE_TEXT_LENGTH
        elif isinstance(value, dict):
            for child in value.values():
                assert_clipped(child)
        elif isinstance(value, list):
            for child in value:
                assert_clipped(child)
        elif hasattr(value, "model_dump"):
            assert_clipped(value.model_dump())

    for record in records:
        assert_clipped(record.model_dump())
        assert all(len(item) <= MAX_EVIDENCE_TEXT_LENGTH for item in record.arguments)
        assert all(len(item) <= MAX_EVIDENCE_TEXT_LENGTH for item in record.receiver_evidence)
