import pytest
from datetime import datetime, timezone
from fastapi.testclient import TestClient
from sqlalchemy.orm import Session

from app.models.models import CodeSubmission, AnalysisResult
from app.services.comparison_service import ComparisonService
from app.schemas.project import HistoryCompareRequest, HistoryComparisonResponse
from app.services.analysis_service import AnalysisService
from app.schemas.analysis import AnalyzeRequest


def test_comparison_snapshot_persisted_by_analysis_service(client: TestClient, db_session: Session):
    """Verifies that AnalysisService persists comparison_snapshot in AnalysisResult when db is active."""
    service = AnalysisService()
    req = AnalyzeRequest(
        code="""def compute_sum(arr):
    total = 0
    for x in arr:
        total += x
    return total
""",
        title="Sum Calculator"
    )
    res = service.analyze_code(req, db=db_session)
    assert res.submission_id is not None

    record = db_session.query(AnalysisResult).filter(AnalysisResult.submission_id == res.submission_id).first()
    assert record is not None
    assert record.comparison_snapshot is not None
    snap = record.comparison_snapshot
    assert snap.get("schema_version") == "1.0.0"
    assert snap["headline"]["time_complexity"] == "O(n)"
    assert "scope_metrics" in snap
    assert len(snap["scope_metrics"]) >= 1


def test_compare_identical_records(client: TestClient, db_session: Session):
    """Verifies comparison of two identical analysis runs:

    headline and statistics are IDENTICAL, deltas are 0.0.
    """
    service = AnalysisService()
    code = """def square_all(nums):
    result = []
    for x in nums:
        result.append(x * x)
    return result
"""
    res1 = service.analyze_code(AnalyzeRequest(code=code, title="Square V1"), db=db_session)
    res2 = service.analyze_code(AnalyzeRequest(code=code, title="Square V2"), db=db_session)

    rec1 = db_session.query(AnalysisResult).filter(AnalysisResult.submission_id == res1.submission_id).first()
    rec2 = db_session.query(AnalysisResult).filter(AnalysisResult.submission_id == res2.submission_id).first()

    diff: HistoryComparisonResponse = ComparisonService.compare_records(rec1, rec2)

    assert diff.headline.time_complexity.status == "IDENTICAL"
    assert diff.headline.time_complexity.base_value == diff.headline.time_complexity.target_value
    assert diff.headline.space_complexity.status == "IDENTICAL"

    # Statistics delta should be 0.0
    for stat_name, stat_diff in diff.statistics.items():
        if stat_diff.delta is not None:
            assert stat_diff.delta == 0.0, f"Expected 0 delta for {stat_name}, got {stat_diff.delta}"

    # Scope metrics: identical scope
    assert len(diff.scope_metrics) >= 1
    for s_diff in diff.scope_metrics:
        assert s_diff.status == "IDENTICAL"
        assert s_diff.cyclomatic_complexity.delta == 0.0


def test_compare_changed_source_complexity_diff(client: TestClient, db_session: Session):
    """Verifies comparison between an O(n²) quadratic loop and an optimized O(n) loop."""
    service = AnalysisService()

    # ``arr`` is annotated so the quadratic baseline stays a resolved O(n²)
    # result: len() on an unannotated parameter has an unproven receiver and
    # would leave the base complexity unresolved (issue #125).
    code_v1 = """def has_duplicate(arr: list):
    for i in range(len(arr)):
        for j in range(i + 1, len(arr)):
            if arr[i] == arr[j]:
                return True
    return False
"""
    code_v2 = """def has_duplicate(arr):
    seen = set()
    for x in arr:
        if x in seen:
            return True
        seen.add(x)
    return False
"""
    res1 = service.analyze_code(AnalyzeRequest(code=code_v1, title="Dup V1 Quadratic"), db=db_session)
    res2 = service.analyze_code(AnalyzeRequest(code=code_v2, title="Dup V2 Linear"), db=db_session)

    rec1 = db_session.query(AnalysisResult).filter(AnalysisResult.submission_id == res1.submission_id).first()
    rec2 = db_session.query(AnalysisResult).filter(AnalysisResult.submission_id == res2.submission_id).first()

    diff: HistoryComparisonResponse = ComparisonService.compare_records(rec1, rec2)

    assert diff.headline.time_complexity.status == "CHANGED"
    assert diff.headline.time_complexity.base_value == "O(n²)"
    assert diff.headline.time_complexity.target_value == "O(n)"

    # Loop count dropped from 2 to 1
    loop_stat = diff.statistics.get("loop_count")
    assert loop_stat is not None
    assert loop_stat.status == "CHANGED"
    assert loop_stat.base_value == 2
    assert loop_stat.target_value == 1
    assert loop_stat.delta == -1.0


def test_compare_added_and_removed_functions(client: TestClient, db_session: Session):
    """Verifies scope matching correctly tags added and removed procedural functions."""
    service = AnalysisService()

    code_v1 = """def alpha():
    return 1

def beta():
    return 2
"""
    code_v2 = """def beta():
    return 20

def gamma():
    return 30
"""
    res1 = service.analyze_code(AnalyzeRequest(code=code_v1, title="Base Functions"), db=db_session)
    res2 = service.analyze_code(AnalyzeRequest(code=code_v2, title="Target Functions"), db=db_session)

    rec1 = db_session.query(AnalysisResult).filter(AnalysisResult.submission_id == res1.submission_id).first()
    rec2 = db_session.query(AnalysisResult).filter(AnalysisResult.submission_id == res2.submission_id).first()

    diff: HistoryComparisonResponse = ComparisonService.compare_records(rec1, rec2)

    scope_names_by_status = {s.scope_name: s.status for s in diff.scope_metrics}

    assert scope_names_by_status.get("alpha") == "REMOVED"
    assert scope_names_by_status.get("gamma") == "ADDED"
    assert scope_names_by_status.get("beta") in ("IDENTICAL", "CHANGED")


def test_compare_legacy_records_without_snapshot(client: TestClient, db_session: Session):
    """Verifies that legacy records (comparison_snapshot is None) are compared gracefully

    preserving null and unavailable states without coercing missing values to 0.
    """
    sub = CodeSubmission(
        title="Legacy Snippet",
        code="def legacy_calc(x):\n    return x + 1\n",
    )
    db_session.add(sub)
    db_session.flush()

    legacy_res = AnalysisResult(
        submission_id=sub.id,
        time_complexity="O(1)",
        space_complexity="O(1)",
        confidence="HIGH",
        complexity_reasoning="Legacy constant calculation.",
        statistics={"function_count": 1, "loop_count": 0, "operation_count": 1},
        structure={"nodes": [], "edges": []},
        graph_data={"active_complexity": "O(1)", "growth_points": []},
        detected_patterns=["Constant scalar operations"],
        optimization_suggestions=[],
        comparison_snapshot=None,  # Legacy record without snapshot
    )
    db_session.add(legacy_res)
    db_session.commit()

    service = AnalysisService()
    modern_res = service.analyze_code(
        AnalyzeRequest(code="def modern_calc(x):\n    return x + 2\n", title="Modern Snippet"),
        db=db_session
    )
    modern_rec = db_session.query(AnalysisResult).filter(AnalysisResult.submission_id == modern_res.submission_id).first()

    diff: HistoryComparisonResponse = ComparisonService.compare_records(legacy_res, modern_rec)

    assert diff.base_is_legacy is True
    assert diff.target_is_legacy is False
    assert diff.base_schema_version is None
    assert diff.target_schema_version == "1.0.0"

    # Headline time and space are still compared from legacy columns
    assert diff.headline.time_complexity.status == "IDENTICAL"
    assert diff.headline.time_complexity.base_value == "O(1)"
    assert diff.headline.space_complexity.status == "IDENTICAL"

    # Missing tight_bound in legacy is UNAVAILABLE, NOT coerced to 0 or arbitrary string
    assert diff.headline.tight_bound.base_value is None
    assert diff.headline.tight_bound.status in ("CHANGED", "UNAVAILABLE")

    # Scope metrics are empty or have unavailable base metrics without throwing exceptions
    assert diff.disclaimer != ""


def test_api_history_compare_endpoints(client: TestClient, db_session: Session):
    """Verifies both POST /api/history/compare and GET /api/history/compare HTTP endpoints.

    Records are created through the API so they carry the authenticated owner
    required by the history authorization contract.
    """
    first = client.post("/api/analyze", json={"title": "First", "code": "def a(): pass\n"})
    second = client.post("/api/analyze", json={"title": "Second", "code": "def b(): pass\n"})
    assert first.status_code == 200 and second.status_code == 200
    res1_id = first.json()["submission_id"]
    res2_id = second.json()["submission_id"]

    # 1. POST endpoint
    payload = {
        "base_submission_id": res1_id,
        "target_submission_id": res2_id,
    }
    post_resp = client.post("/api/history/compare", json=payload)
    assert post_resp.status_code == 200
    post_data = post_resp.json()
    assert post_data["base_id"] == res1_id
    assert post_data["target_id"] == res2_id
    assert "headline" in post_data
    assert "statistics" in post_data
    assert "disclaimer" in post_data

    # 2. GET endpoint
    get_resp = client.get(f"/api/history/compare?base_id={res1_id}&target_id={res2_id}")
    assert get_resp.status_code == 200
    get_data = get_resp.json()
    assert get_data["base_id"] == res1_id
    assert get_data["target_id"] == res2_id

    # 3. 404 for missing ID
    missing_resp = client.post(
        "/api/history/compare",
        json={"base_submission_id": "non-existent-id-12345", "target_submission_id": res2_id}
    )
    assert missing_resp.status_code == 404


def test_legacy_baseline_vs_modern_target_scopes_remain_unavailable(db_session: Session):
    """Finding 1: Missing baseline scope data must not report every target scope as ADDED.

    All scopes must remain UNAVAILABLE.
    """
    sub_legacy = CodeSubmission(title="Legacy", code="def f1(): pass\ndef f2(): pass\n")
    db_session.add(sub_legacy)
    db_session.flush()

    rec_legacy = AnalysisResult(
        submission_id=sub_legacy.id,
        time_complexity="O(1)",
        space_complexity="O(1)",
        confidence="HIGH",
        complexity_reasoning="Legacy",
        statistics={"function_count": 2},
        structure={"nodes": [], "edges": []},
        graph_data={"active_complexity": "O(1)", "growth_points": []},
        detected_patterns=[],
        optimization_suggestions=[],
        comparison_snapshot=None,  # No snapshot -> no scope_metrics
    )
    db_session.add(rec_legacy)
    db_session.commit()

    service = AnalysisService()
    modern_res = service.analyze_code(
        AnalyzeRequest(code="def f1(): pass\ndef f2(): pass\ndef f3(): pass\n", title="Modern"),
        db=db_session,
    )
    modern_rec = db_session.query(AnalysisResult).filter(AnalysisResult.submission_id == modern_res.submission_id).first()

    diff = ComparisonService.compare_records(rec_legacy, modern_rec)

    # Scopes must NOT be classified as ADDED
    assert len(diff.scope_metrics) > 0
    for s in diff.scope_metrics:
        assert s.status == "UNAVAILABLE"
        assert s.cyclomatic_complexity.status == "UNAVAILABLE"
        assert s.cyclomatic_complexity.delta is None


def test_legacy_unresolved_costs_remain_unavailable(db_session: Session):
    """Finding 1: Missing legacy unresolved-cost data must NOT be treated as zero."""
    sub_legacy = CodeSubmission(title="Legacy", code="def compute(): pass\n")
    db_session.add(sub_legacy)
    db_session.flush()

    rec_legacy = AnalysisResult(
        submission_id=sub_legacy.id,
        time_complexity="O(1)",
        space_complexity="O(1)",
        confidence="HIGH",
        complexity_reasoning="Legacy",
        statistics={},
        structure={"nodes": [], "edges": []},
        graph_data={"active_complexity": "O(1)", "growth_points": []},
        detected_patterns=[],
        optimization_suggestions=[],
        comparison_snapshot=None,
    )
    db_session.add(rec_legacy)
    db_session.commit()

    sub_modern = CodeSubmission(title="Modern", code="async def fetch(s): async for x in s: pass\n")
    db_session.add(sub_modern)
    db_session.flush()

    rec_modern = AnalysisResult(
        submission_id=sub_modern.id,
        time_complexity="Unknown",
        space_complexity="O(1)",
        confidence="MEDIUM",
        complexity_reasoning="Modern async",
        statistics={},
        structure={"nodes": [], "edges": []},
        graph_data={"active_complexity": "Unknown", "growth_points": []},
        detected_patterns=[],
        optimization_suggestions=[],
        comparison_snapshot={
            "schema_version": "1.0.0",
            "unresolved_costs": [{"operation": "async_for", "context": "async_loop", "line": 1}],
            "unresolved_calls": [],
        },
    )
    db_session.add(rec_modern)
    db_session.commit()

    diff = ComparisonService.compare_records(rec_legacy, rec_modern)

    assert diff.unresolved_costs_diff.status == "UNAVAILABLE"
    assert diff.unresolved_costs_diff.base_count is None
    assert diff.unresolved_costs_diff.delta is None


def test_incompatible_schema_versions_marked_unavailable():
    """Finding 1: Comparison across incompatible schema versions marks metrics as UNAVAILABLE."""
    rec_v1 = AnalysisResult(
        submission_id="sub-1",
        time_complexity="O(n)",
        space_complexity="O(1)",
        confidence="HIGH",
        complexity_reasoning="v1",
        statistics={"loop_count": 1},
        structure={"nodes": [], "edges": []},
        graph_data={"active_complexity": "O(n)", "growth_points": []},
        detected_patterns=[],
        optimization_suggestions=[],
        comparison_snapshot={"schema_version": "1.0.0", "headline": {"time_complexity": "O(n)"}, "statistics": {"loop_count": 1}},
    )
    rec_v2 = AnalysisResult(
        submission_id="sub-2",
        time_complexity="O(n²)",
        space_complexity="O(1)",
        confidence="HIGH",
        complexity_reasoning="v2",
        statistics={"loop_count": 2},
        structure={"nodes": [], "edges": []},
        graph_data={"active_complexity": "O(n²)", "growth_points": []},
        detected_patterns=[],
        optimization_suggestions=[],
        comparison_snapshot={"schema_version": "2.0.0", "headline": {"time_complexity": "O(n²)"}, "statistics": {"loop_count": 2}},
    )

    diff = ComparisonService.compare_records(rec_v1, rec_v2)

    assert diff.schema_compatible is False
    assert diff.headline.time_complexity.status == "UNAVAILABLE"
    assert diff.statistics["loop_count"].status == "UNAVAILABLE"
    assert diff.statistics["loop_count"].delta is None


def test_missing_metrics_on_one_side_remain_unavailable():
    """Finding 1: Metrics missing on one side must be UNAVAILABLE, not CHANGED."""
    res = ComparisonService._diff_metric(None, 42.0)
    assert res.status == "UNAVAILABLE"
    assert res.delta is None

    res2 = ComparisonService._diff_metric(10.0, None)
    assert res2.status == "UNAVAILABLE"
    assert res2.delta is None


def test_canonical_scope_matching_with_same_named_functions_in_different_classes(db_session: Session):
    """Finding 2: Methods with the same name in different classes remain distinct comparison entries."""
    code = """
class UserValidator:
    def validate(self, data):
        return len(data) > 0

class OrderValidator:
    def validate(self, data):
        for item in data:
            if not item:
                return False
        return True
"""
    service = AnalysisService()
    res1 = service.analyze_code(AnalyzeRequest(code=code, title="Validators V1"), db=db_session)
    res2 = service.analyze_code(AnalyzeRequest(code=code, title="Validators V2"), db=db_session)

    rec1 = db_session.query(AnalysisResult).filter(AnalysisResult.submission_id == res1.submission_id).first()
    rec2 = db_session.query(AnalysisResult).filter(AnalysisResult.submission_id == res2.submission_id).first()

    diff = ComparisonService.compare_records(rec1, rec2)

    validate_scopes = [s for s in diff.scope_metrics if s.scope_name == "validate"]
    assert len(validate_scopes) == 2, f"Expected 2 separate validate scopes, got {len(validate_scopes)}"
    canonical_ids = {s.canonical_id for s in validate_scopes}
    assert len(canonical_ids) == 2, f"Expected distinct canonical_ids, got {canonical_ids}"


def test_unresolved_calls_and_costs_inventory_diff():
    """Finding 3: Compares both unresolved calls and unresolved costs with added/removed/retained items."""
    base_snap = {
        "schema_version": "1.0.0",
        "unresolved_costs": [
            {"operation": "async_for", "context": "async_loop", "line": 10},
            {"operation": "fetch_data", "context": "loop", "line": 15},
        ],
        "unresolved_calls": [
            {"callee_name": "unknown_helper", "caller_id": "caller@5", "lineno": 12},
        ],
    }
    target_snap = {
        "schema_version": "1.0.0",
        "unresolved_costs": [
            {"operation": "fetch_data", "context": "loop", "line": 15},
            {"operation": "async_comprehension", "context": "async_comprehension", "line": 20},
        ],
        "unresolved_calls": [
            {"callee_name": "unknown_helper", "caller_id": "caller@5", "lineno": 12},
            {"callee_name": "remote_api", "caller_id": "caller@5", "lineno": 22},
        ],
    }

    costs_diff = ComparisonService._compare_unresolved_inventory(
        base_snap, target_snap, "unresolved_costs",
        lambda u: f"{u.get('operation')}:{u.get('context')}:{u.get('line')}",
        schema_compatible=True,
    )
    assert costs_diff.base_count == 2
    assert costs_diff.target_count == 2
    assert costs_diff.delta == 0
    assert costs_diff.status == "CHANGED"
    assert len(costs_diff.added) == 1
    assert costs_diff.added[0]["operation"] == "async_comprehension"
    assert len(costs_diff.removed) == 1
    assert costs_diff.removed[0]["operation"] == "async_for"
    assert len(costs_diff.retained) == 1
    assert costs_diff.retained[0]["operation"] == "fetch_data"

    calls_diff = ComparisonService._compare_unresolved_inventory(
        base_snap, target_snap, "unresolved_calls",
        lambda c: f"{c.get('callee_name')}:{c.get('caller_id')}:{c.get('lineno')}",
        schema_compatible=True,
    )
    assert calls_diff.base_count == 1
    assert calls_diff.target_count == 2
    assert calls_diff.delta == 1
    assert len(calls_diff.added) == 1
    assert calls_diff.added[0]["callee_name"] == "remote_api"
    assert len(calls_diff.retained) == 1
    assert calls_diff.retained[0]["callee_name"] == "unknown_helper"


def test_percentage_change_and_zero_baseline_handling():
    """Finding 5: Percentage change calculation handles zero baselines and directionality."""
    # Positive delta
    res1 = ComparisonService._diff_metric(10.0, 15.0)
    assert res1.delta == 5.0
    assert res1.percentage_change == 50.0

    # Negative delta
    res2 = ComparisonService._diff_metric(20.0, 10.0)
    assert res2.delta == -10.0
    assert res2.percentage_change == -50.0

    # Zero baseline, zero target
    res3 = ComparisonService._diff_metric(0.0, 0.0)
    assert res3.delta == 0.0
    assert res3.percentage_change == 0.0

    # Zero baseline, non-zero target -> None (undefined)
    res4 = ComparisonService._diff_metric(0.0, 5.0)
    assert res4.delta == 5.0
    assert res4.percentage_change is None


def test_canonical_scope_matching_with_same_named_functions_in_conditional_branches(db_session: Session):
    """Verifies that same-named functions under separate conditional branches of the same parent

    retain distinct canonical scope identities and compare the correct definition without collision.
    """
    code_base = """def build(condition):
    if condition:
        def process(values):
            return values[0] if values else None
    else:
        def process(values):
            for item in values:
                if item:
                    return item
            return None

    return process
"""
    code_target = """def build(condition):
    if condition:
        def process(values):
            return values[0]
    else:
        def process(values):
            for item in values:
                if item:
                    return item
            return None

    return process
"""
    service = AnalysisService()
    res1 = service.analyze_code(AnalyzeRequest(code=code_base, title="Build V1"), db=db_session)
    res2 = service.analyze_code(AnalyzeRequest(code=code_target, title="Build V2"), db=db_session)

    rec1 = db_session.query(AnalysisResult).filter(AnalysisResult.submission_id == res1.submission_id).first()
    rec2 = db_session.query(AnalysisResult).filter(AnalysisResult.submission_id == res2.submission_id).first()

    assert rec1 is not None and rec1.comparison_snapshot is not None
    assert rec2 is not None and rec2.comparison_snapshot is not None

    base_proc_scopes = [s for s in rec1.comparison_snapshot["scope_metrics"] if s.get("name") == "process"]
    target_proc_scopes = [s for s in rec2.comparison_snapshot["scope_metrics"] if s.get("name") == "process"]

    # Assertions 1-4: Snapshot verification
    assert len(base_proc_scopes) == 2, f"Expected 2 baseline process scopes, got {len(base_proc_scopes)}"
    assert len(target_proc_scopes) == 2, f"Expected 2 target process scopes, got {len(target_proc_scopes)}"
    assert base_proc_scopes[0]["scope_id"] != base_proc_scopes[1]["scope_id"]
    assert target_proc_scopes[0]["scope_id"] != target_proc_scopes[1]["scope_id"]
    assert all("build.process" in s["scope_id"] for s in base_proc_scopes + target_proc_scopes)

    diff = ComparisonService.compare_records(rec1, rec2)
    process_diffs = [s for s in diff.scope_metrics if s.scope_name == "process"]

    # Assertions 5-10: Comparison output verification
    assert len(process_diffs) == 2, f"Expected 2 process comparison entries, got {len(process_diffs)}"
    canonical_ids = {s.canonical_id for s in process_diffs}
    assert len(canonical_ids) == 2, f"Expected distinct canonical IDs, got {canonical_ids}"

    diff_by_id = {s.canonical_id: s for s in process_diffs}
    first_branch_id = "build.process@3"
    second_branch_id = "build.process@6"

    assert first_branch_id in diff_by_id, f"Missing first branch {first_branch_id}"
    assert second_branch_id in diff_by_id, f"Missing second branch {second_branch_id}"

    # First branch changed, second branch remained identical
    assert diff_by_id[first_branch_id].status == "CHANGED"
    assert diff_by_id[second_branch_id].status == "IDENTICAL"


def test_canonical_scope_matching_unique_scope_across_line_number_changes(db_session: Session):
    """Verifies that a uniquely identifiable function matches across source line-number changes."""
    code_base = """def process(values):
    return values[0]
"""
    code_target = """# Added comment
# Another comment

def process(values):
    return values[0]
"""
    service = AnalysisService()
    res1 = service.analyze_code(AnalyzeRequest(code=code_base, title="Process V1"), db=db_session)
    res2 = service.analyze_code(AnalyzeRequest(code=code_target, title="Process V2"), db=db_session)

    rec1 = db_session.query(AnalysisResult).filter(AnalysisResult.submission_id == res1.submission_id).first()
    rec2 = db_session.query(AnalysisResult).filter(AnalysisResult.submission_id == res2.submission_id).first()

    assert rec1 is not None and rec1.comparison_snapshot is not None
    assert rec2 is not None and rec2.comparison_snapshot is not None

    base_proc = [s for s in rec1.comparison_snapshot["scope_metrics"] if s.get("name") == "process"]
    target_proc = [s for s in rec2.comparison_snapshot["scope_metrics"] if s.get("name") == "process"]

    # 1. Baseline contains one process scope
    assert len(base_proc) == 1
    # 2. Target contains one process scope
    assert len(target_proc) == 1

    # 3. Canonical scope IDs have different line-number suffixes
    assert base_proc[0]["scope_id"] != target_proc[0]["scope_id"]
    assert base_proc[0]["lineno"] != target_proc[0]["lineno"]

    # 4. Normalized logical identity is the same
    norm_base = ComparisonService._normalized_scope_key(base_proc[0])
    norm_target = ComparisonService._normalized_scope_key(target_proc[0])
    assert norm_base == norm_target

    diff = ComparisonService.compare_records(rec1, rec2)
    process_diffs = [s for s in diff.scope_metrics if s.scope_name == "process"]

    # 5. Matched as one comparison entry
    assert len(process_diffs) == 1
    matched_diff = process_diffs[0]

    # 6. Not represented as separate REMOVED and ADDED pair
    assert matched_diff.status != "ADDED"
    assert matched_diff.status != "REMOVED"

    # 7. Target's full canonical ID remains present in the comparison response
    assert matched_diff.canonical_id == target_proc[0]["scope_id"]

    # 8. Line-number difference is represented accurately
    assert matched_diff.line_number.base_value == base_proc[0]["lineno"]
    assert matched_diff.line_number.target_value == target_proc[0]["lineno"]
    assert matched_diff.line_number.delta == float(target_proc[0]["lineno"] - base_proc[0]["lineno"])

    # 9. Other comparable metrics remain identical
    assert matched_diff.cyclomatic_complexity.status == "IDENTICAL"
    assert matched_diff.ast_depth.status == "IDENTICAL"
    assert matched_diff.halstead_volume.status == "IDENTICAL"


def test_canonical_scope_matching_ambiguous_duplicate_scopes_remain_unavailable(db_session: Session):
    """Verifies that multiple unmatched candidates sharing a normalized identity remain UNAVAILABLE."""
    base_sub = CodeSubmission(title="Ambiguous Base", code="def process(): pass\n")
    target_sub = CodeSubmission(title="Ambiguous Target", code="def process(): pass\n")
    db_session.add_all([base_sub, target_sub])
    db_session.flush()

    base_snap = {
        "schema_version": "1.0.0",
        "scope_metrics": [
            {"scope_id": "build.process@3", "scope_type": "function", "name": "process", "lineno": 3},
            {"scope_id": "build.process@6", "scope_type": "function", "name": "process", "lineno": 6},
        ],
    }
    target_snap = {
        "schema_version": "1.0.0",
        "scope_metrics": [
            {"scope_id": "build.process@4", "scope_type": "function", "name": "process", "lineno": 4},
            {"scope_id": "build.process@7", "scope_type": "function", "name": "process", "lineno": 7},
        ],
    }
    rec1 = AnalysisResult(
        submission_id=base_sub.id,
        time_complexity="O(1)",
        space_complexity="O(1)",
        confidence="HIGH",
        complexity_reasoning="Base",
        statistics={},
        structure={"nodes": [], "edges": []},
        graph_data={"active_complexity": "O(1)", "growth_points": []},
        detected_patterns=[],
        optimization_suggestions=[],
        comparison_snapshot=base_snap,
    )
    rec2 = AnalysisResult(
        submission_id=target_sub.id,
        time_complexity="O(1)",
        space_complexity="O(1)",
        confidence="HIGH",
        complexity_reasoning="Target",
        statistics={},
        structure={"nodes": [], "edges": []},
        graph_data={"active_complexity": "O(1)", "growth_points": []},
        detected_patterns=[],
        optimization_suggestions=[],
        comparison_snapshot=target_snap,
    )
    db_session.add_all([rec1, rec2])
    db_session.commit()

    diff = ComparisonService.compare_records(rec1, rec2)
    proc_diffs = [s for s in diff.scope_metrics if s.scope_name == "process"]

    # All four individual records must be preserved with their full canonical IDs
    assert len(proc_diffs) == 4
    canonical_ids = {s.canonical_id for s in proc_diffs}
    assert canonical_ids == {
        "build.process@3",
        "build.process@6",
        "build.process@4",
        "build.process@7",
    }
    # None must be arbitrarily paired or reported as ADDED/REMOVED/CHANGED
    for s in proc_diffs:
        assert s.status == "UNAVAILABLE"
        assert s.cyclomatic_complexity.status == "UNAVAILABLE"

def test_compare_patterns_tracks_duplicate_occurrences():
    base_patterns = ["Nested loop", "Nested loop"]
    target_patterns = ["Nested loop"]

    added, removed, retained = ComparisonService._compare_patterns(
        None,
        None,
        {"detected_patterns": base_patterns},
        {"detected_patterns": target_patterns},
        schema_compatible=True,
    )

    assert added == []
    assert removed == ["Nested loop"]
    assert retained == ["Nested loop"]
