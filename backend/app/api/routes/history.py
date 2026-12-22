import base64
import binascii
import json
import logging
from datetime import date, datetime, time, timedelta, timezone
from typing import Optional

from fastapi import APIRouter, Depends, HTTPException, Query, status
from sqlalchemy import desc, or_
from sqlalchemy.orm import Session

from app.core.auth import get_current_user
from app.db.database import get_db
from app.models.models import AnalysisResult, CodeSubmission, Project, User
from app.schemas.provenance import parse_stored_provenance
from app.schemas.project import (
    HistoryItemResponse,
    HistoryPageResponse,
    HistoryDetailResponse,
    HistoryCompareRequest,
    HistoryComparisonResponse,
    HistoryTrendsRequest,
    HistoryTrendsResponse,
)
from app.services.comparison_service import ComparisonService
from app.services.history_trends_service import HistoryTrendsService


router = APIRouter(prefix="/history", tags=["History"])
logger = logging.getLogger(__name__)

# Every history operation is scoped to the authenticated owner inside the SQL
# query. Foreign-owned and nonexistent records return the same 404 so the API
# never discloses that another user's record exists.


def _owned_result_query(db: Session, user: User):
    return (
        db.query(AnalysisResult)
        .join(CodeSubmission, AnalysisResult.submission_id == CodeSubmission.id)
        .filter(CodeSubmission.user_id == user.id)
    )


def _encode_cursor(result: AnalysisResult) -> str:
    """Encode the last returned record's ordering values."""
    payload = {
        "created_at": result.created_at.astimezone(timezone.utc).isoformat(),
        "id": result.id,
    }
    raw = json.dumps(payload, separators=(",", ":")).encode("utf-8")
    return base64.urlsafe_b64encode(raw).decode("ascii").rstrip("=")


def _decode_cursor(cursor: str) -> tuple[datetime, str]:
    """Decode and validate a history pagination cursor."""
    try:
        padded = cursor + ("=" * (-len(cursor) % 4))
        raw = base64.b64decode(
            padded.encode("ascii"),
            altchars=b"-_",
            validate=True,
        )
        payload = json.loads(raw.decode("utf-8"))

        created_at = datetime.fromisoformat(payload["created_at"])
        record_id = payload["id"]

        if created_at.tzinfo is None or created_at.utcoffset() is None:
            raise ValueError("Cursor timestamp must include a timezone.")

        if not isinstance(record_id, str) or not record_id:
            raise ValueError("Cursor ID must be a non-empty string.")

        return created_at.astimezone(timezone.utc), record_id

    except (
        ValueError,
        TypeError,
        KeyError,
        UnicodeError,
        binascii.Error,
    ):
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail="Invalid history cursor.",
        )


@router.get(
    "",
    response_model=HistoryPageResponse,
    summary="Retrieve searchable and filterable analysis history",
)
def get_history(
    limit: int = Query(default=20, ge=1, le=100),
    q: Optional[str] = Query(default=None, max_length=255),
    start_date: Optional[date] = Query(default=None),
    end_date: Optional[date] = Query(default=None),
    time_complexity: Optional[str] = Query(default=None, max_length=64),
    space_complexity: Optional[str] = Query(default=None, max_length=64),
    confidence: Optional[str] = Query(default=None, max_length=32),
    analysis_status: Optional[str] = Query(default=None, max_length=32),
    project_id: Optional[str] = Query(default=None, max_length=36),
    cursor: Optional[str] = Query(default=None, max_length=512),
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    if start_date and end_date and start_date > end_date:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail="start_date must be before or equal to end_date.",
        )

    query = _owned_result_query(db, current_user)

    # Search submission titles and source code.
    if q and q.strip():
        search_term = f"%{q.strip()}%"
        query = query.filter(
            or_(
                CodeSubmission.title.ilike(search_term),
                CodeSubmission.code.ilike(search_term),
            )
        )

    # Date boundaries are interpreted as UTC calendar dates.
    if start_date:
        start_datetime = datetime.combine(
            start_date, time.min, tzinfo=timezone.utc
        )
        query = query.filter(AnalysisResult.created_at >= start_datetime)

    if end_date:
        if end_date == date.max:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                detail="end_date is outside the supported date range.",
            )

        end_datetime = datetime.combine(
            end_date + timedelta(days=1),
            time.min,
            tzinfo=timezone.utc,
        )
        query = query.filter(AnalysisResult.created_at < end_datetime)

    if time_complexity:
        query = query.filter(
            AnalysisResult.time_complexity == time_complexity.strip()
        )

    if space_complexity:
        query = query.filter(
            AnalysisResult.space_complexity == space_complexity.strip()
        )

    if confidence:
        query = query.filter(
            AnalysisResult.confidence == confidence.strip().upper()
        )

    if analysis_status:
        normalized_status = analysis_status.strip().upper()

        status_expression = (
            AnalysisResult.comparison_snapshot[
                "headline"
            ]["analysis_status"].as_string()
        )

        if normalized_status == "LEGACY_RECORD":
            query = query.filter(
                or_(
                    status_expression.is_(None),
                    status_expression == "LEGACY_RECORD",
                )
            )
        else:
            query = query.filter(status_expression == normalized_status)

    if project_id is not None:
        normalized_project_id = project_id.strip()
        project = (
            db.query(Project)
            .filter(
                Project.id == normalized_project_id,
                Project.user_id == current_user.id,
            )
            .first()
        )
        if project is None:
            raise HTTPException(status_code=404, detail="Project not found.")
        query = query.filter(
            CodeSubmission.project_id == normalized_project_id
        )

    # Keyset pagination uses both timestamp and unique record ID.
    if cursor:
        cursor_created_at, cursor_id = _decode_cursor(cursor)

        query = query.filter(
            or_(
                AnalysisResult.created_at < cursor_created_at,
                (
                    AnalysisResult.created_at == cursor_created_at
                ) & (AnalysisResult.id < cursor_id),
            )
        )

    # Unique ID tie-breaker makes ordering deterministic.
    query = query.order_by(
        desc(AnalysisResult.created_at),
        desc(AnalysisResult.id),
    )

    results = query.limit(limit + 1).all()
    has_more = len(results) > limit
    results = results[:limit]

    items = []
    for result in results:
        submission = result.submission
        code = submission.code
        snippet = code[:120] + "..." if len(code) > 120 else code

        items.append(
            HistoryItemResponse(
                id=result.id,
                submission_id=result.submission_id,
                title=submission.title,
                code_snippet=snippet,
                time_complexity=result.time_complexity,
                space_complexity=result.space_complexity,
                confidence=result.confidence,
                created_at=result.created_at,
            )
        )

    next_cursor = _encode_cursor(results[-1]) if has_more and results else None

    return HistoryPageResponse(
        items=items,
        next_cursor=next_cursor,
    )



@router.post("/compare", response_model=HistoryComparisonResponse, summary="Compare two historical analysis runs")
def compare_history_records(
    request: HistoryCompareRequest,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    base_result = (
        _owned_result_query(db, current_user)
        .filter(AnalysisResult.submission_id == request.base_submission_id)
        .first()
    )
    if not base_result:
        base_result = (
            _owned_result_query(db, current_user)
            .filter(AnalysisResult.id == request.base_submission_id)
            .first()
        )

    if not base_result:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Base analysis record '{request.base_submission_id}' not found.",
        )

    target_result = (
        _owned_result_query(db, current_user)
        .filter(AnalysisResult.submission_id == request.target_submission_id)
        .first()
    )
    if not target_result:
        target_result = (
            _owned_result_query(db, current_user)
            .filter(AnalysisResult.id == request.target_submission_id)
            .first()
        )

    if not target_result:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Target analysis record '{request.target_submission_id}' not found.",
        )

    return ComparisonService.compare_records(base_result, target_result)


@router.post(
    "/trends",
    response_model=HistoryTrendsResponse,
    summary="Build metric trends across multiple historical analysis runs",
)
def get_history_trends(
    request: HistoryTrendsRequest,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    submission_ids = request.submission_ids

    if len(set(submission_ids)) != len(submission_ids):
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail="Duplicate analysis run IDs are not allowed.",
        )

    records = []

    for requested_id in submission_ids:
        result = (
            _owned_result_query(db, current_user)
            .filter(AnalysisResult.submission_id == requested_id)
            .first()
        )

        if result is None:
            result = (
                _owned_result_query(db, current_user)
                .filter(AnalysisResult.id == requested_id)
                .first()
            )

        if result is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="One or more requested analysis runs were not found.",
            )

        records.append(result)

    return HistoryTrendsService.build(records)


@router.get("/compare", response_model=HistoryComparisonResponse, summary="Compare two historical analysis runs via query parameters")
def compare_history_records_get(
    base_id: str,
    target_id: str,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    return compare_history_records(
        HistoryCompareRequest(base_submission_id=base_id, target_submission_id=target_id),
        db=db,
        current_user=current_user,
    )


@router.get("/{submission_id}", response_model=HistoryDetailResponse, summary="Retrieve detailed past analysis")
def get_history_detail(
    submission_id: str,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    result = (
        _owned_result_query(db, current_user)
        .filter(AnalysisResult.submission_id == submission_id)
        .first()
    )
    if not result:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Analysis result not found."
        )

    sub = result.submission
    provenance, provenance_present = parse_stored_provenance(result.provenance)
    if provenance_present and provenance is None:
        logger.warning(
            "Ignoring malformed or schema-incompatible provenance metadata for submission_id=%s",
            submission_id,
        )

    restored_snapshot = None
    stored_snapshot = result.analysis_snapshot

    if isinstance(stored_snapshot, dict):
        stored_analysis = stored_snapshot.get("analysis")
        if isinstance(stored_analysis, dict):
            restored_analysis = dict(stored_analysis)

            # Reconstruct fields intentionally omitted from the JSON envelope
            # because they are already stored in dedicated database columns.
            column_values = {
                "time_complexity": result.time_complexity,
                "space_complexity": result.space_complexity,
                "confidence": result.confidence,
                "complexity_reasoning": result.complexity_reasoning,
                "statistics": result.statistics,
                "structure": result.structure,
                "graph": result.graph_data,
                "detected_patterns": result.detected_patterns,
                "optimization_suggestions": result.optimization_suggestions,
                "provenance": provenance.model_dump(mode="json") if provenance else None,
            }

            stored_column_fields = stored_snapshot.get(
                "analysis_fields_in_columns", []
            )
            if isinstance(stored_column_fields, list):
                for field_name in stored_column_fields:
                    if field_name in column_values:
                        restored_analysis[field_name] = column_values[field_name]

            restored_snapshot = {
                "schema_version": stored_snapshot.get("schema_version"),
                "generated_at": stored_snapshot.get("generated_at"),
                "source": stored_snapshot.get("source"),
                "analysis": restored_analysis,
                "field_presence": stored_snapshot.get("field_presence", []),
            }

    return HistoryDetailResponse(
        id=result.id,
        submission_id=result.submission_id,
        title=sub.title,
        code=sub.code,
        time_complexity=result.time_complexity,
        space_complexity=result.space_complexity,
        confidence=result.confidence,
        complexity_reasoning=result.complexity_reasoning,
        statistics=result.statistics,
        structure=result.structure,
        graph_data=result.graph_data,
        detected_patterns=result.detected_patterns,
        optimization_suggestions=result.optimization_suggestions,
        comparison_snapshot=result.comparison_snapshot,
        provenance=provenance,
        analysis_snapshot=restored_snapshot,
        created_at=result.created_at,
    )


@router.delete("/{submission_id}", status_code=status.HTTP_204_NO_CONTENT, summary="Delete an analysis record")
def delete_history_item(
    submission_id: str,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    submission = (
        db.query(CodeSubmission)
        .filter(
            CodeSubmission.id == submission_id,
            CodeSubmission.user_id == current_user.id,
        )
        .first()
    )
    if not submission:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Submission not found."
        )
    db.delete(submission)
    db.commit()
    return None
