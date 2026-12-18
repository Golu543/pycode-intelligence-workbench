import sys
import pytest
from pydantic import ValidationError

from app.analyzers.ast_parser import SafeASTParser
from app.core import python_version as pv
from app.core.config import settings
from app.schemas.analysis import AnalyzeRequest
from app.services.analysis_service import AnalysisService


MATCH_SOURCE = """
def classify(x):
    match x:
        case 1:
            return "one"
        case _:
            return "other"
"""

EXCEPT_STAR_SOURCE = """
def handle():
    try:
        pass
    except* ValueError:
        pass
"""

WALRUS_SOURCE = """
def check(items):
    if (n := len(items)) > 0:
        return n
    return 0
"""

PEP695_TYPE_ALIAS_SOURCE = """
type Point = tuple[int, int]
"""


def test_default_parse_remains_backward_compatible():
    tree, err = SafeASTParser.parse_code(MATCH_SOURCE)
    assert err is None
    assert tree is not None

    res = AnalysisService().analyze_code(AnalyzeRequest(code=MATCH_SOURCE))
    assert res.success is True
    assert res.provenance is not None
    assert res.provenance.target_python_syntax_version == f"{sys.version_info.major}.{sys.version_info.minor}"
    assert res.provenance.target_python_syntax_explicit is False


def test_match_statement_rejected_before_310_and_accepted_from_310():
    tree_39, err_39 = SafeASTParser.parse_code(MATCH_SOURCE, target_python_version="3.9")
    assert tree_39 is None
    assert err_39 is not None
    assert err_39.line >= 1

    tree_310, err_310 = SafeASTParser.parse_code(MATCH_SOURCE, target_python_version="3.10")
    assert err_310 is None
    assert tree_310 is not None


def test_except_star_rejected_before_311_and_accepted_in_311():
    tree_310, err_310 = SafeASTParser.parse_code(EXCEPT_STAR_SOURCE, target_python_version="3.10")
    assert tree_310 is None
    assert err_310 is not None

    tree_311, err_311 = SafeASTParser.parse_code(EXCEPT_STAR_SOURCE, target_python_version="3.11")
    assert err_311 is None
    assert tree_311 is not None


def test_walrus_operator_rejected_before_38_and_accepted_in_38():
    tree_37, err_37 = SafeASTParser.parse_code(WALRUS_SOURCE, target_python_version="3.7")
    assert tree_37 is None
    assert err_37 is not None

    tree_38, err_38 = SafeASTParser.parse_code(WALRUS_SOURCE, target_python_version="3.8")
    assert err_38 is None
    assert tree_38 is not None


@pytest.mark.skipif(sys.version_info < (3, 12), reason="PEP 695 requires Python 3.12+ runtime")
def test_pep695_type_alias_rejected_before_312_and_accepted_from_312():
    tree_311, err_311 = SafeASTParser.parse_code(PEP695_TYPE_ALIAS_SOURCE, target_python_version="3.11")
    assert tree_311 is None
    assert err_311 is not None

    tree_312, err_312 = SafeASTParser.parse_code(PEP695_TYPE_ALIAS_SOURCE, target_python_version="3.12")
    assert err_312 is None
    assert tree_312 is not None


@pytest.mark.parametrize(
    "bad_version",
    [
        f"3.{sys.version_info.minor + 1}",
        "3.99",
        "2.7",
        "3.3",
        "3",
        "3.11.1",
        "invalid",
        "",
    ],
)
def test_unsupported_or_malformed_target_version_returns_structured_error(bad_version):
    tree, err = SafeASTParser.parse_code("x = 1\n", target_python_version=bad_version)
    assert tree is None
    assert err is not None
    assert err.line == 1
    assert err.column == 1
    assert err.message

    with pytest.raises(ValidationError):
        AnalyzeRequest(code="x = 1\n", target_python_version=bad_version)


def test_settings_default_target_python_version_and_request_override(monkeypatch):
    monkeypatch.setattr(settings, "DEFAULT_TARGET_PYTHON_VERSION", "3.9")
    service = AnalysisService()

    res_default = service.analyze_code(AnalyzeRequest(code=MATCH_SOURCE))
    assert res_default.success is False
    assert res_default.error is not None

    res_override = service.analyze_code(AnalyzeRequest(code=MATCH_SOURCE, target_python_version="3.10"))
    assert res_override.success is True
    assert res_override.provenance is not None
    assert res_override.provenance.target_python_syntax_version == "3.10"
    assert res_override.provenance.target_python_syntax_explicit is True


def test_api_analyze_target_python_version_success_and_validation_error(client):
    ok_resp = client.post(
        "/api/analyze",
        json={"code": MATCH_SOURCE, "target_python_version": "3.10"},
    )
    assert ok_resp.status_code == 200
    ok_body = ok_resp.json()
    assert ok_body["success"] is True
    assert ok_body["provenance"]["target_python_syntax_version"] == "3.10"
    assert ok_body["provenance"]["target_python_syntax_explicit"] is True

    syntax_err_resp = client.post(
        "/api/analyze",
        json={"code": MATCH_SOURCE, "target_python_version": "3.9"},
    )
    assert syntax_err_resp.status_code == 200
    err_body = syntax_err_resp.json()
    assert err_body["success"] is False
    assert err_body["error"] is not None

    future_version = f"3.{sys.version_info.minor + 1}"
    bad_resp = client.post(
        "/api/analyze",
        json={"code": "x = 1\n", "target_python_version": future_version},
    )
    assert bad_resp.status_code == 422
    assert "detail" in bad_resp.json()


@pytest.mark.parametrize("legacy_version", ["3.4", "3.5", "3.6"])
def test_runtime_aware_lower_bound_for_34_to_36_across_runtimes(legacy_version):
    tree, err = SafeASTParser.parse_code("x = 1\n", target_python_version=legacy_version)
    if sys.version_info >= (3, 13):
        assert tree is None
        assert err is not None
        assert "minimum supported syntax target" in err.message
        with pytest.raises(ValidationError):
            AnalyzeRequest(code="x = 1\n", target_python_version=legacy_version)
    else:
        assert err is None
        assert tree is not None


@pytest.mark.parametrize("runtime_tuple", [(3, 13), (3, 14)])
@pytest.mark.parametrize("legacy_version", ["3.4", "3.5", "3.6"])
def test_34_to_36_rejected_when_runtime_is_313_or_314(monkeypatch, runtime_tuple, legacy_version):
    monkeypatch.setattr(pv, "get_runtime_python_version", lambda: runtime_tuple)
    tree, err = SafeASTParser.parse_code("x = 1\n", target_python_version=legacy_version)
    assert tree is None
    assert err is not None
    assert "minimum supported syntax target" in err.message
    with pytest.raises(ValidationError):
        AnalyzeRequest(code="x = 1\n", target_python_version=legacy_version)


@pytest.mark.parametrize("runtime_tuple", [(3, 13), (3, 14)])
def test_37_accepted_when_runtime_is_313_or_314(monkeypatch, runtime_tuple):
    monkeypatch.setattr(pv, "get_runtime_python_version", lambda: runtime_tuple)
    assert pv.validate_target_python_version("3.7") == (3, 7)
    req = AnalyzeRequest(code="x = 1\n", target_python_version="3.7")
    assert req.target_python_version == "3.7"
