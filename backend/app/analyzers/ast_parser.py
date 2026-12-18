import ast
import io
import tokenize
from typing import Optional, Tuple, Union
from app.schemas.analysis import SyntaxErrorInfo
from app.core.config import settings
from app.core.python_version import (
    MIN_TARGET_PYTHON_VERSION,
    validate_target_python_version,
)

_OPEN_DELIMITERS = {"(": ")", "[": "]", "{": "}"}
_CLOSE_DELIMITERS = {")", "]", "}"}


class SafeASTParser:
    """Safely parses Python source code into an AST without execution, enforcing strict resource boundaries."""

    MAX_CODE_BYTES: int = 100_000
    MAX_CODE_LENGTH_BYTES: int = 100_000
    MAX_CODE_LINES: int = 3_000
    MAX_BRACKET_NESTING: int = 128
    MAX_AST_NODES: int = 10_000
    MAX_AST_DEPTH: int = 200

    @staticmethod
    def _scan_fstring_field(body: str, open_brace_idx: int) -> tuple[list[str], int]:
        """Scan a single f-string replacement field `{expr[!conv][:format_spec]}`.

        Returns `(expressions, next_index)` where `expressions` excludes any
        literal format specification text after a top-level `:`, while still
        extracting nested replacement expressions inside dynamic format specs.
        """
        n = len(body)
        i = open_brace_idx + 1
        start = i
        expr_end: Optional[int] = None
        brace_depth = 1
        paren_depth = 0
        in_quote: Optional[str] = None
        in_format_spec = False
        nested_expressions: list[str] = []

        while i < n and brace_depth > 0:
            c = body[i]
            if in_format_spec:
                if c == "{":
                    nested, i = SafeASTParser._scan_fstring_field(body, i)
                    nested_expressions.extend(nested)
                    continue
                if c == "}":
                    brace_depth -= 1
                    i += 1
                    continue
                i += 1
                continue

            if in_quote:
                if c == "\\":
                    i += 2
                    continue
                if body.startswith(in_quote, i):
                    i += len(in_quote)
                    in_quote = None
                    continue
                i += 1
            else:
                if body.startswith(("'''", '"""'), i):
                    in_quote = body[i : i + 3]
                    i += 3
                elif c in ("'", '"'):
                    in_quote = c
                    i += 1
                elif c in ("(", "["):
                    paren_depth += 1
                    i += 1
                elif c in (")", "]"):
                    if paren_depth > 0:
                        paren_depth -= 1
                    i += 1
                elif c == "{":
                    brace_depth += 1
                    i += 1
                elif c == "}":
                    brace_depth -= 1
                    if brace_depth == 0:
                        end = expr_end if expr_end is not None else i
                        return [body[start:end], *nested_expressions], i + 1
                    i += 1
                elif c == ":" and brace_depth == 1 and paren_depth == 0:
                    if expr_end is None:
                        expr_end = i
                    in_format_spec = True
                    i += 1
                elif (
                    c == "!"
                    and brace_depth == 1
                    and paren_depth == 0
                    and body[i + 1 : i + 2] in ("r", "s", "a")
                    and (i + 2 >= n or body[i + 2] in (":", "}", " ", "\t"))
                ):
                    if expr_end is None:
                        expr_end = i
                    i += 2
                else:
                    i += 1

        return nested_expressions, i

    @staticmethod
    def _extract_fstring_expressions(token_text: str) -> list[str]:
        """Extract replacement expression substrings from a pre-PEP-701 f-string literal."""
        quote_idx = -1
        for idx, ch in enumerate(token_text):
            if ch in ("'", '"'):
                quote_idx = idx
                break
        if quote_idx <= 0:
            return []
        prefix = token_text[:quote_idx].lower()
        if "f" not in prefix:
            return []

        rest = token_text[quote_idx:]
        quote = rest[:3] if rest.startswith(("'''", '"""')) else rest[0]
        if len(rest) < 2 * len(quote) or not rest.endswith(quote):
            return []
        body = rest[len(quote) : -len(quote)]

        expressions: list[str] = []
        i = 0
        n = len(body)
        while i < n:
            ch = body[i]
            if ch == "{":
                if i + 1 < n and body[i + 1] == "{":
                    i += 2
                    continue
                field_exprs, i = SafeASTParser._scan_fstring_field(body, i)
                expressions.extend(field_exprs)
            elif ch == "}" and i + 1 < n and body[i + 1] == "}":
                i += 2
            else:
                i += 1
        return expressions

    @staticmethod
    def _nesting_limit_error(
        max_nesting: int, line_no: int, col_no: int, lines: list[str]
    ) -> SyntaxErrorInfo:
        snippet = lines[line_no - 1] if 1 <= line_no <= len(lines) else None
        return SyntaxErrorInfo(
            line=line_no,
            column=col_no + 1,
            message=(
                f"Static analysis resource limit reached: "
                f"bracket nesting depth exceeded limit ({max_nesting} levels)."
            ),
            snippet=snippet,
        )

    @staticmethod
    def _scan_nesting(
        code: str,
        max_nesting: int,
        base_depth: int = 0,
        line_offset: int = 0,
        source_lines: Optional[list[str]] = None,
    ) -> Optional[SyntaxErrorInfo]:
        depth = base_depth
        lines = source_lines if source_lines is not None else code.splitlines()
        try:
            for tok in tokenize.generate_tokens(io.StringIO(code).readline):
                if tok.type == tokenize.STRING:
                    for expr in SafeASTParser._extract_fstring_expressions(tok.string):
                        if depth + 1 > max_nesting:
                            return SafeASTParser._nesting_limit_error(
                                max_nesting, tok.start[0] + line_offset, tok.start[1], lines
                            )
                        err = SafeASTParser._scan_nesting(
                            expr,
                            max_nesting,
                            base_depth=depth + 1,
                            line_offset=tok.start[0] + line_offset - 1,
                            source_lines=lines,
                        )
                        if err is not None:
                            return err
                    continue
                if tok.type != tokenize.OP:
                    continue
                if tok.string in _OPEN_DELIMITERS:
                    depth += 1
                    if depth > max_nesting:
                        return SafeASTParser._nesting_limit_error(
                            max_nesting, tok.start[0] + line_offset, tok.start[1], lines
                        )
                elif tok.string in _CLOSE_DELIMITERS:
                    if depth > base_depth:
                        depth -= 1
        except (tokenize.TokenError, IndentationError):
            return None
        return None

    @staticmethod
    def _check_nesting_depth(code: str, max_nesting: int) -> Optional[SyntaxErrorInfo]:
        """Scan delimiter nesting with Python's tokenizer before invoking ast.parse().

        Ordinary strings and comments are ignored by the tokenizer, while f-string
        replacement expressions are scanned recursively for Python 3.11+ compatibility.
        """
        return SafeASTParser._scan_nesting(code, max_nesting)

    @staticmethod
    def parse_code(
        code: str,
        target_python_version: Optional[Union[str, Tuple[int, int]]] = None,
    ) -> Tuple[Optional[ast.AST], Optional[SyntaxErrorInfo]]:
        try:
            feature_version = validate_target_python_version(target_python_version)
        except ValueError as e:
            return None, SyntaxErrorInfo(
                line=1,
                column=1,
                message=str(e),
                snippet=None,
            )

        # Tier 1: Pre-parse source boundary checks
        try:
            encoded = code.encode("utf-8")
        except UnicodeEncodeError:
            return None, SyntaxErrorInfo(
                line=1,
                column=1,
                message="Source code contains characters that cannot be encoded as UTF-8.",
                snippet=None
            )
        max_bytes = getattr(settings, "MAX_CODE_LENGTH_BYTES", SafeASTParser.MAX_CODE_BYTES)
        if len(encoded) > max_bytes:
            return None, SyntaxErrorInfo(
                line=1,
                column=1,
                message=f"Source code exceeds maximum allowed size ({max_bytes} bytes).",
                snippet=code[:100] + "..."
            )

        line_count = len(code.splitlines())
        max_lines = getattr(settings, "MAX_CODE_LINES", SafeASTParser.MAX_CODE_LINES)
        if line_count > max_lines:
            return None, SyntaxErrorInfo(
                line=1,
                column=1,
                message=f"Source code exceeds maximum allowed line count ({max_lines} lines).",
                snippet=f"{line_count} lines"
            )

        max_nesting = getattr(settings, "MAX_BRACKET_NESTING", SafeASTParser.MAX_BRACKET_NESTING)
        nesting_error = SafeASTParser._check_nesting_depth(code, max_nesting)
        if nesting_error is not None:
            return None, nesting_error

        # Tier 2: Parser-stage execution with recoverable exception handling
        try:
            tree = ast.parse(code, feature_version=feature_version)
            
            # Tier 3: Post-parse AST validation using strictly bounded iterative traversal
            # (Prevents recursive call stack exhaustion when inspecting deep trees)
            node_count = 0
            stack = [(tree, 1)]
            
            while stack:
                curr_node, curr_depth = stack.pop()
                node_count += 1
                
                if node_count > SafeASTParser.MAX_AST_NODES:
                    raise ValueError(f"AST node count exceeded limit ({SafeASTParser.MAX_AST_NODES} nodes).")
                if curr_depth > SafeASTParser.MAX_AST_DEPTH:
                    raise RecursionError(f"AST nesting depth exceeded limit ({SafeASTParser.MAX_AST_DEPTH} levels).")
                
                # Push children to iterative stack
                for child in ast.iter_child_nodes(curr_node):
                    stack.append((child, curr_depth + 1))
            
            return tree, None

        except (ValueError, RecursionError) as e:
            return None, SyntaxErrorInfo(
                line=1,
                column=1,
                message=f"Static analysis resource limit reached: {str(e)}",
                snippet=None
            )
        except (MemoryError, TypeError) as e:
            return None, SyntaxErrorInfo(
                line=1,
                column=1,
                message=f"Static analysis resource or type constraint failure: {str(e)}",
                snippet=None
            )
        except SyntaxError as e:
            # Extract line snippet safely
            snippet = None
            lines = code.splitlines()
            if e.lineno and 1 <= e.lineno <= len(lines):
                snippet = lines[e.lineno - 1]

            return None, SyntaxErrorInfo(
                line=e.lineno or 1,
                column=e.offset or 1,
                message=str(e.msg) if hasattr(e, 'msg') and e.msg else str(e),
                snippet=snippet
            )
        except Exception as e:
            return None, SyntaxErrorInfo(
                line=1,
                column=1,
                message=f"Failed to parse source: {str(e)}",
                snippet=None
            )
