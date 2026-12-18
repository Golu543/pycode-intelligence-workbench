"""Pydantic schemas and resource limits for bounded multi-module static analysis."""

import posixpath
import re
from typing import Any, Dict, List, Literal, Optional
from pydantic import BaseModel, Field, field_validator, model_validator

from app.schemas.analysis import AnalyzeResponse, SyntaxErrorInfo
from app.schemas.provenance import AnalysisProvenance

PROJECT_ANALYSIS_SCHEMA_VERSION: str = "1.0.0"
MAX_PROJECT_FILES: int = 50
MAX_PROJECT_TOTAL_BYTES: int = 500_000
MAX_PROJECT_AST_NODES: int = 50_000
MAX_PROJECT_GRAPH_EDGES: int = 5_000

_DRIVE_PREFIX_RE = re.compile(r"^[A-Za-z]:")


def normalize_and_validate_relative_path(raw_path: str) -> str:
    """Validate and normalize a relative Python source path without touching the filesystem."""
    if not isinstance(raw_path, str):
        raise ValueError("File path must be a string.")
    cleaned = raw_path.strip()
    if not cleaned:
        raise ValueError("File path cannot be empty.")
    if "\x00" in cleaned or any(ord(ch) < 32 for ch in cleaned):
        raise ValueError("File path contains invalid control characters.")
    if "\\" in cleaned:
        raise ValueError("File path must use forward slashes ('/') and be relative.")
    if cleaned.startswith("/") or _DRIVE_PREFIX_RE.match(cleaned):
        raise ValueError(f"Absolute paths are not allowed: '{raw_path}'.")

    raw_parts = cleaned.split("/")
    if any(part in ("", ".", "..") for part in raw_parts):
        raise ValueError(f"Unsafe or non-canonical relative path: '{raw_path}'.")

    normalized = posixpath.normpath(cleaned)
    if normalized.startswith(("/", "..")) or normalized == ".":
        raise ValueError(f"Unsafe relative path: '{raw_path}'.")

    if not normalized.endswith(".py"):
        raise ValueError(f"Only Python (.py) source files are supported: '{raw_path}'.")

    parts = normalized.split("/")
    for pkg_dir in parts[:-1]:
        if not pkg_dir.isidentifier():
            raise ValueError(f"Invalid Python package directory name '{pkg_dir}' in '{raw_path}'.")
    stem = parts[-1][:-3]
    if stem != "__init__" and not stem.isidentifier():
        raise ValueError(f"Invalid Python module filename '{parts[-1]}' in '{raw_path}'.")

    return normalized


def path_to_module_name(normalized_path: str) -> tuple[str, bool]:
    """Convert a validated relative path into (dotted_module_name, is_package)."""
    parts = normalized_path.split("/")
    if parts[-1] == "__init__.py":
        pkg_parts = parts[:-1]
        if not pkg_parts:
            raise ValueError("Root '__init__.py' without a package directory is not a valid module layout.")
        return ".".join(pkg_parts), True
    parts[-1] = parts[-1][:-3]
    return ".".join(parts), False


class ProjectFileInput(BaseModel):
    path: str = Field(..., min_length=1, max_length=255, description="Relative POSIX path to a Python module")
    code: str = Field(..., description="Python source text for the module (may be empty for __init__.py)")

    @field_validator("path")
    @classmethod
    def _validate_path(cls, value: str) -> str:
        normalized = normalize_and_validate_relative_path(value)
        path_to_module_name(normalized)
        return normalized


class ProjectAnalyzeRequest(BaseModel):
    schema_version: str = Field(
        default=PROJECT_ANALYSIS_SCHEMA_VERSION,
        description="Version of the multi-module analysis request contract.",
    )
    files: List[ProjectFileInput] = Field(
        ...,
        min_length=1,
        max_length=MAX_PROJECT_FILES,
        description="Bounded list of relative-path/source-text pairs.",
    )
    title: Optional[str] = Field(default="Untitled Project", max_length=255)
    entrypoint: Optional[str] = Field(
        default=None,
        max_length=255,
        description="Optional relative path of the primary module entrypoint.",
    )

    @field_validator("schema_version")
    @classmethod
    def _validate_schema_version(cls, value: str) -> str:
        if value != PROJECT_ANALYSIS_SCHEMA_VERSION:
            raise ValueError(
                f"Unsupported project analysis schema_version '{value}'; "
                f"expected '{PROJECT_ANALYSIS_SCHEMA_VERSION}'."
            )
        return value

    @model_validator(mode="after")
    def _validate_project_layout_and_limits(self) -> "ProjectAnalyzeRequest":
        seen_paths: set[str] = set()
        seen_modules: dict[str, str] = {}
        total_bytes = 0

        for f in self.files:
            if f.path in seen_paths:
                raise ValueError(f"Duplicate file path in project payload: '{f.path}'.")
            seen_paths.add(f.path)

            mod_name, _ = path_to_module_name(f.path)
            if mod_name in seen_modules:
                raise ValueError(
                    f"Duplicate module name '{mod_name}' produced by '{seen_modules[mod_name]}' and '{f.path}'."
                )
            seen_modules[mod_name] = f.path

            try:
                total_bytes += len(f.code.encode("utf-8"))
            except UnicodeEncodeError as exc:
                raise ValueError(f"File '{f.path}' contains characters that cannot be encoded as UTF-8.") from exc

            if total_bytes > MAX_PROJECT_TOTAL_BYTES:
                raise ValueError(
                    f"Total project source size exceeds maximum allowed limit ({MAX_PROJECT_TOTAL_BYTES} bytes)."
                )

        if self.entrypoint is not None:
            norm_entry = normalize_and_validate_relative_path(self.entrypoint)
            if norm_entry not in seen_paths:
                raise ValueError(f"Entrypoint '{self.entrypoint}' does not match any submitted project file.")
            self.entrypoint = norm_entry

        return self


class CrossModuleCallEdge(BaseModel):
    caller_module: str
    caller_id: str
    caller_qualified_name: str
    callee_module: Optional[str] = None
    callee_id: Optional[str] = None
    callee_name: str
    lineno: int
    col_offset: int
    is_resolved: bool
    resolution_kind: Literal["local", "cross_module", "external", "ambiguous", "unresolved"]
    unresolved_reason: Optional[str] = None


class ModuleAnalysisSummary(BaseModel):
    path: str
    module_name: str
    is_package: bool
    imported_local_modules: List[str] = Field(default_factory=list)
    imported_external_modules: List[str] = Field(default_factory=list)
    unresolved_imports: List[Dict[str, Any]] = Field(default_factory=list)
    analysis: AnalyzeResponse


class ProjectAnalyzeResponse(BaseModel):
    schema_version: str = PROJECT_ANALYSIS_SCHEMA_VERSION
    success: bool
    title: str
    file_count: int
    total_bytes: int
    total_ast_nodes: int = 0
    time_complexity: str
    space_complexity: str
    confidence: str
    analysis_status: Literal["COMPLETE", "PARTIAL", "UNSUPPORTED"]
    circular_imports: List[List[str]] = Field(default_factory=list)
    cross_module_edges: List[CrossModuleCallEdge] = Field(default_factory=list)
    unresolved_calls: List[Dict[str, Any]] = Field(default_factory=list)
    modules: List[ModuleAnalysisSummary] = Field(default_factory=list)
    limitations: List[str] = Field(default_factory=list)
    provenance: Optional[AnalysisProvenance] = None
    error: Optional[SyntaxErrorInfo] = None
