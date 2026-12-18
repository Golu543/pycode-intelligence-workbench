"""Validation and normalization helpers for target Python syntax versions."""

import re
import sys
from typing import Optional, Tuple, Union

MIN_TARGET_PYTHON_VERSION: Tuple[int, int] = (3, 4)
_SYNTAX_VERSION_RE = re.compile(r"^(?:0|[1-9]\d*)\.(?:0|[1-9]\d*)$")


def get_runtime_python_version() -> Tuple[int, int]:
    """Return the active backend interpreter's (major, minor) version."""
    return (sys.version_info.major, sys.version_info.minor)


def get_min_target_python_version(
    runtime_version: Optional[Tuple[int, int]] = None,
) -> Tuple[int, int]:
    """Return the minimum ``ast.parse(..., feature_version=...)`` version for the runtime.

    Python 3.13 raised the minimum supported ``feature_version`` from (3, 4) to (3, 7).
    """
    rt = runtime_version if runtime_version is not None else get_runtime_python_version()
    return (3, 7) if rt >= (3, 13) else (3, 4)


def validate_target_python_version(
    target_python_version: Optional[Union[str, Tuple[int, int]]],
) -> Optional[Tuple[int, int]]:
    """Validate and normalize an optional target Python syntax version.

    Returns ``None`` when ``target_python_version`` is ``None`` (meaning the
    active backend interpreter's default grammar is used). Raises ``ValueError``
    when the format is invalid or the requested version is not supported by the
    running interpreter's ``ast.parse(..., feature_version=...)`` API.
    """
    if target_python_version is None:
        return None

    if isinstance(target_python_version, tuple):
        if (
            len(target_python_version) != 2
            or not all(isinstance(part, int) and not isinstance(part, bool) for part in target_python_version)
        ):
            raise ValueError(
                "Invalid target_python_version tuple: expected (major, minor) integers."
            )
        major, minor = target_python_version
    elif isinstance(target_python_version, str):
        cleaned = target_python_version.strip()
        if not _SYNTAX_VERSION_RE.fullmatch(cleaned):
            raise ValueError(
                f"Invalid target_python_version '{target_python_version}': "
                "expected 'major.minor' format (for example, '3.11')."
            )
        major_str, minor_str = cleaned.split(".", 1)
        major, minor = int(major_str), int(minor_str)
    else:
        raise ValueError(
            "Invalid target_python_version: expected a 'major.minor' string (for example, '3.11')."
        )

    runtime_version = get_runtime_python_version()
    min_version = get_min_target_python_version(runtime_version)
    if major != 3 or (major, minor) < min_version:
        raise ValueError(
            f"Unsupported target Python syntax version '{major}.{minor}': "
            f"minimum supported syntax target on Python {runtime_version[0]}.{runtime_version[1]} "
            f"is {min_version[0]}.{min_version[1]}."
        )

    if (major, minor) > runtime_version:
        raise ValueError(
            f"Unsupported target Python syntax version '{major}.{minor}': "
            f"running backend interpreter is Python {runtime_version[0]}.{runtime_version[1]}."
        )

    return (major, minor)


def format_target_python_version(version: Tuple[int, int]) -> str:
    """Format a validated (major, minor) tuple as 'major.minor'."""
    return f"{version[0]}.{version[1]}"
