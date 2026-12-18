import pytest
from pydantic import ValidationError

from app.analyzers.project_analyzer import ProjectAnalyzer
from app.schemas.multi_module import (
    MAX_PROJECT_FILES,
    MAX_PROJECT_TOTAL_BYTES,
    ProjectAnalyzeRequest,
    ProjectFileInput,
)


def test_package_and_relative_imports_compose_cross_module_complexity():
    req = ProjectAnalyzeRequest(
        title="Package Project",
        entrypoint="app.py",
        files=[
            ProjectFileInput(
                path="pkg/__init__.py",
                code="from .helpers import linear_scan\n",
            ),
            ProjectFileInput(
                path="pkg/helpers.py",
                code=(
                    "def linear_scan(items):\n"
                    "    total = 0\n"
                    "    for x in items:\n"
                    "        total += x\n"
                    "    return total\n"
                ),
            ),
            ProjectFileInput(
                path="pkg/sub/__init__.py",
                code="",
            ),
            ProjectFileInput(
                path="pkg/sub/worker.py",
                code=(
                    "from ..helpers import linear_scan\n"
                    "def run_worker(items):\n"
                    "    return linear_scan(items)\n"
                ),
            ),
            ProjectFileInput(
                path="app.py",
                code=(
                    "from pkg import linear_scan\n"
                    "from pkg.sub import worker\n"
                    "def main(items):\n"
                    "    a = linear_scan(items)\n"
                    "    b = worker.run_worker(items)\n"
                    "    return a + b\n"
                ),
            ),
        ],
    )

    res = ProjectAnalyzer().analyze_project(req)
    assert res.success is True
    assert res.analysis_status == "COMPLETE"
    assert res.confidence == "HIGH"
    assert res.time_complexity == "O(n)"
    assert res.circular_imports == []
    assert res.unresolved_calls == []
    resolved_edges = [e for e in res.cross_module_edges if e.is_resolved]
    assert len(resolved_edges) == 3
    assert all(e.resolution_kind == "cross_module" for e in resolved_edges)


def test_import_aliases_and_same_named_functions_across_modules():
    req = ProjectAnalyzeRequest(
        entrypoint="main.py",
        files=[
            ProjectFileInput(
                path="fast.py",
                code=(
                    "def process(items: list):\n"
                    "    return len(items)\n"
                ),
            ),
            ProjectFileInput(
                path="slow.py",
                code=(
                    "def process(items):\n"
                    "    s = 0\n"
                    "    for i in items:\n"
                    "        for j in items:\n"
                    "            s += i + j\n"
                    "    return s\n"
                ),
            ),
            ProjectFileInput(
                path="main.py",
                code=(
                    "import fast as fast_mod\n"
                    "from slow import process as slow_process\n"
                    "def entry(items):\n"
                    "    return fast_mod.process(items) + slow_process(items)\n"
                ),
            ),
        ],
    )

    res = ProjectAnalyzer().analyze_project(req)
    assert res.success is True
    assert res.analysis_status == "COMPLETE"
    assert res.time_complexity == "O(n²)"
    callees = {(e.callee_module, e.callee_name) for e in res.cross_module_edges if e.is_resolved}
    assert ("fast", "process") in callees
    assert ("slow", "process") in callees


def test_circular_imports_are_detected_conservatively():
    req = ProjectAnalyzeRequest(
        files=[
            ProjectFileInput(
                path="a.py",
                code="import b\ndef fa(x):\n    return b.fb(x)\n",
            ),
            ProjectFileInput(
                path="b.py",
                code="import a\ndef fb(x):\n    return x\n",
            ),
        ],
    )
    res = ProjectAnalyzer().analyze_project(req)
    assert res.success is True
    assert res.circular_imports == [["a", "b"]]
    assert res.analysis_status == "PARTIAL"
    assert any("Circular local imports" in lim for lim in res.limitations)


def test_unresolved_external_and_wildcard_imports_remain_explicit():
    req = ProjectAnalyzeRequest(
        files=[
            ProjectFileInput(
                path="helpers.py",
                code="def helper(x):\n    return x\n",
            ),
            ProjectFileInput(
                path="main.py",
                code=(
                    "import numpy as np\n"
                    "from helpers import *\n"
                    "def run(items):\n"
                    "    return np.sum(items)\n"
                ),
            ),
        ],
    )
    res = ProjectAnalyzer().analyze_project(req)
    assert res.success is True
    assert res.analysis_status == "PARTIAL"
    assert any(u["resolution_kind"] == "external" for u in res.unresolved_calls)
    main_mod = next(m for m in res.modules if m.module_name == "main")
    assert "numpy" in main_mod.imported_external_modules
    assert any(u["reason"] == "wildcard_import_ambiguous" for u in main_mod.unresolved_imports)


def test_shadowed_local_parameter_does_not_resolve_to_imported_function():
    req = ProjectAnalyzeRequest(
        files=[
            ProjectFileInput(
                path="helpers.py",
                code="def compute(x):\n    return x\n",
            ),
            ProjectFileInput(
                path="main.py",
                code=(
                    "from helpers import compute\n"
                    "def run(compute, val):\n"
                    "    return compute(val)\n"
                ),
            ),
        ],
    )
    res = ProjectAnalyzer().analyze_project(req)
    assert res.success is True
    assert res.analysis_status == "PARTIAL"
    assert not any(e.is_resolved for e in res.cross_module_edges)


def test_zero_execution_boundary_never_imports_or_executes_submitted_code():
    req = ProjectAnalyzeRequest(
        files=[
            ProjectFileInput(
                path="danger.py",
                code=(
                    "raise RuntimeError('must never execute')\n"
                    "def f(x):\n"
                    "    return x\n"
                ),
            ),
            ProjectFileInput(
                path="caller.py",
                code="from danger import f\ndef g(x):\n    return f(x)\n",
            ),
        ],
    )
    res = ProjectAnalyzer().analyze_project(req)
    assert res.success is True
    assert any(e.is_resolved and e.callee_module == "danger" for e in res.cross_module_edges)


@pytest.mark.parametrize(
    "bad_path",
    [
        "../secret.py",
        "pkg/../../secret.py",
        "/etc/passwd.py",
        "C:\\evil.py",
        "pkg\\mod.py",
        "readme.md",
        "bad-name.py",
        "__init__.py",
        "",
    ],
)
def test_unsafe_or_invalid_paths_are_rejected(bad_path):
    with pytest.raises(ValidationError):
        ProjectFileInput(path=bad_path, code="x = 1\n")


def test_duplicate_paths_duplicate_modules_and_limits_rejected():
    with pytest.raises(ValidationError):
        ProjectAnalyzeRequest(
            files=[
                ProjectFileInput(path="dup.py", code="x = 1\n"),
                ProjectFileInput(path="dup.py", code="x = 2\n"),
            ]
        )

    with pytest.raises(ValidationError):
        ProjectAnalyzeRequest(
            files=[
                ProjectFileInput(path="pkg.py", code="x = 1\n"),
                ProjectFileInput(path="pkg/__init__.py", code="x = 2\n"),
            ]
        )

    with pytest.raises(ValidationError):
        ProjectAnalyzeRequest(
            files=[ProjectFileInput(path=f"m_{i}.py", code="x = 1\n") for i in range(MAX_PROJECT_FILES + 1)]
        )

    with pytest.raises(ValidationError):
        ProjectAnalyzeRequest(
            files=[ProjectFileInput(path="big.py", code="x" * (MAX_PROJECT_TOTAL_BYTES + 1))]
        )

    with pytest.raises(ValidationError):
        ProjectAnalyzeRequest(
            schema_version="99.0.0",
            files=[ProjectFileInput(path="a.py", code="x = 1\n")],
        )


def test_api_analyze_project_and_single_file_backward_compatibility(client):
    project_resp = client.post(
        "/api/analyze/project",
        json={
            "title": "API Project",
            "files": [
                {"path": "lib.py", "code": "def scan(xs):\n    return sum(xs)\n"},
                {"path": "main.py", "code": "from lib import scan\ndef run(xs):\n    return scan(xs)\n"},
            ],
        },
    )
    assert project_resp.status_code == 200
    body = project_resp.json()
    assert body["success"] is True
    assert body["analysis_status"] == "COMPLETE"
    assert body["time_complexity"] == "O(n)"

    bad_path_resp = client.post(
        "/api/analyze/project",
        json={
            "files": [{"path": "../escape.py", "code": "x = 1\n"}],
        },
    )
    assert bad_path_resp.status_code == 422

    single_resp = client.post(
        "/api/analyze",
        json={"code": "def f(n):\n    return n\n"},
    )
    assert single_resp.status_code == 200
    assert single_resp.json()["success"] is True


def test_cross_module_call_inside_loop_multiplies_complexity():
    req = ProjectAnalyzeRequest(
        entrypoint="main.py",
        files=[
            ProjectFileInput(
                path="helpers.py",
                code="def scan(xs):\n    return sum(xs)\n",
            ),
            ProjectFileInput(
                path="main.py",
                code=(
                    "from helpers import scan\n"
                    "def run(items):\n"
                    "    total = 0\n"
                    "    for x in items:\n"
                    "        total += scan(items)\n"
                    "    return total\n"
                ),
            ),
        ],
    )
    res = ProjectAnalyzer().analyze_project(req)
    assert res.success is True
    assert res.analysis_status == "COMPLETE"
    assert res.time_complexity == "O(n²)"


def test_fixed_and_logarithmic_loops_use_proven_iteration_bounds():
    req = ProjectAnalyzeRequest(
        entrypoint="main.py",
        files=[
            ProjectFileInput(
                path="helpers.py",
                code="def scan(xs):\n    return sum(xs)\n",
            ),
            ProjectFileInput(
                path="main.py",
                code=(
                    "from helpers import scan\n"
                    "def fixed_repeat(xs):\n"
                    "    total = 0\n"
                    "    for _ in range(5):\n"
                    "        total += scan(xs)\n"
                    "    return total\n"
                    "def log_repeat(n, xs):\n"
                    "    total = 0\n"
                    "    while n > 1:\n"
                    "        total += scan(xs)\n"
                    "        n //= 2\n"
                    "    return total\n"
                ),
            ),
        ],
    )
    res = ProjectAnalyzer().analyze_project(req)
    assert res.success is True
    assert res.analysis_status == "COMPLETE"
    main_mod = next(m for m in res.modules if m.module_name == "main")
    fa_by_name = {fa["name"]: fa for fa in main_mod.analysis.function_analyses}
    assert fa_by_name["fixed_repeat"]["known_time_complexity"] == "O(n)"
    assert fa_by_name["log_repeat"]["known_time_complexity"] == "O(n log n)"
    assert res.time_complexity == "O(n log n)"


def test_incomplete_module_analysis_propagates_partial_status_and_limitations():
    req = ProjectAnalyzeRequest(
        files=[
            ProjectFileInput(
                path="helpers.py",
                code=(
                    "def dynamic_step(expr):\n"
                    "    return eval(expr)\n"
                ),
            ),
            ProjectFileInput(
                path="main.py",
                code=(
                    "def clean(xs):\n"
                    "    return len(xs)\n"
                ),
            ),
        ],
    )
    res = ProjectAnalyzer().analyze_project(req)
    assert res.success is True
    assert res.analysis_status in ("PARTIAL", "UNSUPPORTED")
    assert res.confidence != "HIGH"
    assert any("[helpers]" in lim for lim in res.limitations)
