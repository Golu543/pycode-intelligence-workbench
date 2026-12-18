import logging
from typing import Optional
from sqlalchemy.orm import Session

from app.analyzers.ast_parser import SafeASTParser
from app.analyzers.complexity_analyzer import ComplexityAnalyzer
from app.analyzers.provenance import collect_analysis_provenance
from app.core.config import settings
from app.core.python_version import format_target_python_version, validate_target_python_version
from app.schemas.analysis import (
    AnalyzeRequest,
    AnalyzeResponse,
    CodeStatistics,
    CodeStructureData,
    TheoreticalGraphData,
)
from app.models.models import CodeSubmission, AnalysisResult

logger = logging.getLogger(__name__)


class AnalysisService:
    def __init__(self):
        self.parser = SafeASTParser()
        self.analyzer = ComplexityAnalyzer()

    def analyze_code(
        self,
        request: AnalyzeRequest,
        db: Optional[Session] = None,
        user_id: Optional[str] = None,
    ) -> AnalyzeResponse:
        effective_target_version = (
            request.target_python_version
            if request.target_python_version is not None
            else settings.DEFAULT_TARGET_PYTHON_VERSION
        )
        if effective_target_version is not None:
            try:
                parsed_target = validate_target_python_version(effective_target_version)
                effective_target_version = (
                    format_target_python_version(parsed_target)
                    if parsed_target is not None
                    else None
                )
            except ValueError as e:
                return AnalyzeResponse(
                    success=False,
                    time_complexity="N/A",
                    space_complexity="N/A",
                    confidence="LOW",
                    complexity_reasoning=f"Unsupported target Python syntax version: {e}",
                    statistics=CodeStatistics(),
                    detected_patterns=["Unsupported Target Python Version"],
                    optimization_suggestions=[],
                    structure=CodeStructureData(),
                    graph=TheoreticalGraphData(active_complexity="O(1)", growth_points=[]),
                )

        # 1. Parse AST
        tree, syntax_error = self.parser.parse_code(
            request.code,
            target_python_version=effective_target_version,
        )

        if syntax_error is not None:
            return AnalyzeResponse(
                success=False,
                time_complexity="N/A",
                space_complexity="N/A",
                confidence="LOW",
                complexity_reasoning=f"Code could not be analyzed due to a syntax error on line {syntax_error.line}: {syntax_error.message}",
                statistics=CodeStatistics(),
                detected_patterns=["Syntax Error"],
                optimization_suggestions=[],
                structure=CodeStructureData(),
                graph=TheoreticalGraphData(active_complexity="O(1)", growth_points=[]),
                error=syntax_error,
            )

        # 2. Perform static analysis
        response = self.analyzer.analyze(tree)
        if response.provenance is None or effective_target_version is not None:
            response.provenance = collect_analysis_provenance(
                target_python_syntax_version=effective_target_version
            )

        # 3. Optional persistence to Database
        if db is None:
            response.persistence_status = "skipped"
            return response

        try:
            submission = CodeSubmission(
                # Ownership always comes from the verified server-side identity.
                user_id=user_id,
                project_id=request.project_id,
                title=request.title or "Untitled Snippet",
                code=request.code,
            )
            db.add(submission)
            db.flush()

            comparison_snapshot = {
                "schema_version": "1.0.0",
                "headline": {
                    "time_complexity": response.time_complexity,
                    "tight_bound": response.tight_bound,
                    "space_complexity": response.space_complexity,
                    "confidence": response.confidence,
                    "analysis_status": response.analysis_status,
                    "analysis_complete": response.analysis_complete,
                    "cost_model_complete": response.cost_model_complete,
                },
                "statistics": response.statistics.model_dump(),
                "detected_patterns": response.detected_patterns,
                "unresolved_costs": [u.model_dump() for u in response.unresolved_costs] if response.unresolved_costs else [],
                "unresolved_calls": response.unresolved_calls or [],
                "space_breakdown": response.space_breakdown.model_dump() if response.space_breakdown else None,
                "recurrence": response.recurrence.model_dump() if response.recurrence else None,
                "scope_metrics": [s.model_dump() for s in response.scope_metrics] if response.scope_metrics else [],
                "project_metrics": response.project_metrics.model_dump() if response.project_metrics else None,
            }

            result_record = AnalysisResult(
                submission_id=submission.id,
                time_complexity=response.time_complexity,
                space_complexity=response.space_complexity,
                confidence=response.confidence,
                complexity_reasoning=response.complexity_reasoning,
                statistics=response.statistics.model_dump(),
                structure=response.structure.model_dump(),
                graph_data=response.graph.model_dump(),
                detected_patterns=response.detected_patterns,
                optimization_suggestions=response.optimization_suggestions,
                comparison_snapshot=comparison_snapshot,
                provenance=response.provenance.model_dump(),
            )
            db.add(result_record)
            db.commit()
            response.submission_id = submission.id
            response.persistence_status = "saved"
            response.persistence_warning = None
        except Exception:
            db.rollback()
            logger.exception("Failed to persist analysis result to database")
            response.submission_id = None
            response.persistence_status = "failed"
            response.persistence_warning = (
                "Analysis succeeded, but saving to history failed. "
                "This result will not appear in your analysis history."
            )

        return response
