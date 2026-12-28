"""ExoSight V2 — Zero-dependency Scientific Report Generator routes."""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Query, Request
from fastapi.responses import HTMLResponse

from backend.app.services.report_service_v2 import ReportServiceV2

router = APIRouter(prefix="/api/v2/reports", tags=["V2 Scientific Reports"])


@router.get(
    "/scientific",
    summary="Generate dynamic scientific evaluation report payload (JSON)",
)
def get_scientific_report_json(
    request: Request,
    include_xai_example: bool = Query(default=True),
    include_uncertainty_example: bool = Query(default=True),
    sample_index: int = Query(default=0, ge=0, le=1068),
) -> dict[str, Any]:
    svc: ReportServiceV2 = request.app.state.report_service_v2
    return svc.build_report_data(
        include_xai_example=include_xai_example,
        include_uncertainty_example=include_uncertainty_example,
        sample_index=sample_index,
    )


@router.get(
    "/scientific/html",
    response_class=HTMLResponse,
    summary="Generate standalone zero-dependency print-ready HTML/SVG scientific report",
)
def get_scientific_report_html(
    request: Request,
    include_xai_example: bool = Query(default=True),
    include_uncertainty_example: bool = Query(default=True),
    sample_index: int = Query(default=0, ge=0, le=1068),
) -> HTMLResponse:
    svc: ReportServiceV2 = request.app.state.report_service_v2
    html_doc = svc.render_html_report(
        include_xai_example=include_xai_example,
        include_uncertainty_example=include_uncertainty_example,
        sample_index=sample_index,
    )
    return HTMLResponse(
        content=html_doc,
        headers={
            "Content-Disposition": 'inline; filename="exosight_scientific_report_v2.html"',
            "X-Content-Type-Options": "nosniff",
        },
    )
