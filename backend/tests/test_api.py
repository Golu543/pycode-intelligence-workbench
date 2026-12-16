import pytest
from fastapi.testclient import TestClient
from app.main import app


def test_health_endpoint(client: TestClient):
    response = client.get("/api/health")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] in ("healthy", "degraded")
    assert "database" in data


def test_analyze_valid_code(client: TestClient):
    payload = {
        "title": "Pair Finder",
        "code": """def find_pairs(arr: list[int]):
    n = len(arr)
    for i in range(n):
        for j in range(i + 1, n):
            print(arr[i], arr[j])
    return True
"""
    }
    response = client.post("/api/analyze", json=payload)
    assert response.status_code == 200
    data = response.json()
    assert data["success"] is True
    assert data["persistence_status"] == "saved"
    assert data["persistence_warning"] is None
    assert isinstance(data["submission_id"], str) and len(data["submission_id"]) > 0
    # ``arr`` is annotated so len() has an established built-in receiver and
    # the endpoint still returns a complete, high-confidence result; on an
    # unannotated parameter the receiver is unproven (issue #125).
    assert data["time_complexity"] == "O(n²)"
    assert data["confidence"] == "HIGH"
    assert data["analysis_status"] == "COMPLETE"
    assert "Two nested loops" in data["complexity_reasoning"]
    assert len(data["structure"]["nodes"]) > 0
    assert len(data["graph"]["growth_points"]) > 0


@pytest.mark.parametrize(
    "loop,call,known_work,reason",
    [
        pytest.param("range(n)", "sum(*rows)", "O(n)", "unresolved arity", id="starred-sum"),
        pytest.param("range(3)", "sum(*rows)", "O(1)", "unresolved arity", id="fixed-loop"),
        pytest.param("range(3)", "sum(*rows, [])", "O(1)", "unresolved arity", id="starred-list-sum"),
        pytest.param("range(3)", "sum(rows, [])", "O(n)", "modeled outer work", id="list-sum"),
        pytest.param("range(n)", "max(*rows)", "O(n)", "unresolved arity", id="starred-max"),
        pytest.param("range(n)", "transform(rows)", "O(n)", "unresolved external call", id="external"),
    ],
)
def test_analyze_unresolved_call_inside_loop(client: TestClient, loop, call, known_work, reason):
    response = client.post("/api/analyze", json={
        "code": f"def process(rows, n):\n    for _ in {loop}:\n        {call}\n",
    })

    assert response.status_code == 200, response.text
    data = response.json()
    assert data["success"] is True
    assert data["analysis_status"] == "PARTIAL"
    assert data["analysis_complete"] is False
    assert data["cost_model_complete"] is False
    assert data["time_complexity"].startswith("Unknown")
    assert data["known_time_complexity"] == known_work

    operation = call.split("(", 1)[0]
    (unresolved_cost,) = data["unresolved_costs"]
    assert unresolved_cost["operation"] == operation
    assert unresolved_cost["line"] == 3
    assert unresolved_cost["context"] == "loop"
    assert unresolved_cost["loop_depth"] == 1
    assert reason in unresolved_cost["reason"]

    (function,) = data["function_analyses"]
    (unresolved_call,) = function["unresolved_calls"]
    assert unresolved_call["callee_name"] == operation
    assert unresolved_call["lineno"] == 3


def test_analyze_unresolved_sum_preserves_nested_loop_work(client: TestClient):
    response = client.post("/api/analyze", json={
        "code": """def process(rows, n):
    for _ in range(n):
        for _ in range(n):
            sum(rows, [])
""",
    })

    assert response.status_code == 200, response.text
    data = response.json()
    assert data["analysis_status"] == "PARTIAL"
    assert data["known_time_complexity"] == "O(n²)"
    (unresolved_cost,) = data["unresolved_costs"]
    assert unresolved_cost["operation"] == "sum"
    assert unresolved_cost["loop_depth"] == 2


def test_analyze_fibonacci_reports_upper_bound_without_false_tight_bound(client: TestClient):
    response = client.post("/api/analyze", json={
        "title": "Fibonacci",
        "code": "def fib(n):\n    if n < 2:\n        return n\n    return fib(n - 1) + fib(n - 2)\n",
    })
    assert response.status_code == 200
    data = response.json()
    assert data["success"] is True
    assert data["recurrence"]["expression"] == "T(n) = T(n - 1) + T(n - 2) + Θ(1)"
    assert data["time_complexity"] == data["recursion"]["solved_time"] == "O(2^n)"
    assert data["tight_bound"] == data["recursion"]["tight_bound"] == "Unknown"
    assert data["confidence"] == data["recursion"]["confidence"] == "HIGH"
    assert data["space_breakdown"]["recursion_stack"] == "O(n)"


def test_analyze_recursive_range_reports_fixed_branching(client: TestClient):
    response = client.post("/api/analyze", json={
        "title": "Fixed recursive branching",
        "code": """def repeat(n):
    if n <= 0:
        return 0
    for _ in range(3):
        repeat(n - 1)
""",
    })

    assert response.status_code == 200
    data = response.json()
    assert data["time_complexity"] == "O(3^n)"
    assert data["recurrence"]["expression"] == "T(n) = 3T(n - 1) + Θ(1)"
    assert data["recurrence"]["branching_factor"] == 3


def test_analyze_syntax_error(client: TestClient):
    payload = {
        "title": "Syntax Bug",
        "code": "def foo(\n   print('missing parenthesis'"
    }
    response = client.post("/api/analyze", json=payload)
    assert response.status_code == 200
    data = response.json()
    assert data["success"] is False
    assert data["error"] is not None
    assert data["error"]["line"] >= 1


def test_analyze_empty_code(client: TestClient):
    payload = {
        "title": "Empty Code",
        "code": "   "
    }
    response = client.post("/api/analyze", json=payload)
    assert response.status_code == 400


def test_history_endpoint(client: TestClient):
    response = client.get("/api/history")
    assert response.status_code == 200
    assert isinstance(response.json()["items"], list)
    assert "next_cursor" in response.json()

@pytest.mark.parametrize("limit", [1, 100])
def test_history_accepts_boundary_limits(client: TestClient, limit: int):
    response = client.get(f"/api/history?limit={limit}")

    assert response.status_code == 200
    assert isinstance(response.json()["items"], list)
    assert "next_cursor" in response.json()


@pytest.mark.parametrize("limit", [0, -1, -10, 101, 1000000])
def test_history_rejects_invalid_limits(client: TestClient, limit: int):
    response = client.get(f"/api/history?limit={limit}")

    assert response.status_code == 422


def test_history_default_limit(client: TestClient):
    response = client.get("/api/history")

    assert response.status_code == 200
    assert isinstance(response.json()["items"], list)
    assert "next_cursor" in response.json()


def test_delete_history_item_removes_record_and_reports_missing(client: TestClient):
    """Contract used by the history drawer delete control (issue #49):
    204 on success, the record disappears from list and detail, and a second
    delete of the same record returns 404."""
    created = client.post("/api/analyze", json={"title": "Delete Me", "code": "def f():\n    return 1\n"})
    assert created.status_code == 200
    submission_id = created.json()["submission_id"]
    assert any(item["submission_id"] == submission_id for item in client.get("/api/history").json()["items"])

    deleted = client.delete(f"/api/history/{submission_id}")
    assert deleted.status_code == 204
    assert deleted.content == b""

    assert not any(item["submission_id"] == submission_id for item in client.get("/api/history").json()["items"])
    assert client.get(f"/api/history/{submission_id}").status_code == 404

    again = client.delete(f"/api/history/{submission_id}")
    assert again.status_code == 404
    assert again.json()["detail"] == "Submission not found."


def test_analyze_distinguishes_generator_consumption_patterns(client: TestClient):
    response = client.post("/api/analyze", json={"title": "Generator consumers", "code": """
def values(n):
    for i in range(n):
        yield i

def lazy(n):
    return enumerate(values(n))

def eager(n):
    return any(values(n))

def first(n):
    return next(values(n))

def loop(n):
    for value in values(n):
        pass
"""})
    assert response.status_code == 200
    data = response.json()
    assert data["success"] is True
    costs = {item["name"]: item["time_complexity"] for item in data["function_analyses"]}
    assert costs == {"values": "O(n)", "lazy": "O(1)", "eager": "O(n)", "first": "O(1)", "loop": "O(n)"}
    modes = {
        site["caller_id"].split("@")[0]: site["generator_consumption"]
        for site in data["call_graph"]["call_sites"] if site["callee_name"] == "values"
    }
    assert modes == {"lazy": "deferred", "eager": "full", "first": "one", "loop": "full"}
