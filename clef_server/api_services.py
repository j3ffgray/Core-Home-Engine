"""Service manager API: list services, switch them on and off, read their logs.

Listing services needs the ordinary API key; everything that changes a service or reads logs
needs admin rights (see ``clef_server.auth``).
"""

from __future__ import annotations

import logging
from typing import Any

from fastapi import APIRouter, Depends, Query, Request

from . import lifecycle, logbuffer
from .auth import require_admin, require_api_key
from .services import ServiceManager

router = APIRouter(tags=["services"], dependencies=[Depends(require_api_key)])
ADMIN = [Depends(require_admin)]


def manager(request: Request) -> ServiceManager:
    return request.app.state.services


@router.get("/v1/services", summary="Every service with its state, health and diagnostics")
async def list_services(request: Request) -> dict[str, Any]:
    m = manager(request)
    return {"services": [s.info() for s in m.services.values()], "system": m.system()}


@router.get("/v1/services/{service_id}", summary="One service's state and diagnostics")
async def get_service(request: Request, service_id: str) -> dict[str, Any]:
    return manager(request).get(service_id).info()


@router.post("/v1/services/{service_id}/start", summary="Switch a service on (remembered across restarts)",
             dependencies=ADMIN)
async def start_service(request: Request, service_id: str,
                        wait: bool = Query(False, description="Return only once it has started")) -> dict[str, Any]:
    lifecycle.refuse_if_shutting_down(request.app)
    return (await manager(request).set_enabled(service_id, True, wait=wait)).info()


@router.post("/v1/services/{service_id}/stop", summary="Switch a service off (remembered across restarts)",
             dependencies=ADMIN)
async def stop_service(request: Request, service_id: str, wait: bool = Query(False)) -> dict[str, Any]:
    return (await manager(request).set_enabled(service_id, False, wait=wait)).info()


@router.post("/v1/services/{service_id}/restart", summary="Stop and start a service", dependencies=ADMIN)
async def restart_service(request: Request, service_id: str, wait: bool = Query(False)) -> dict[str, Any]:
    lifecycle.refuse_if_shutting_down(request.app)
    return (await manager(request).restart(service_id, wait=wait)).info()


@router.get("/v1/services/{service_id}/logs", summary="Recent log lines from one service", dependencies=ADMIN)
async def service_logs(request: Request, service_id: str, after: int = 0, limit: int = Query(200, ge=1, le=2000),
                       level: str = Query("DEBUG")) -> dict[str, Any]:
    service = manager(request).get(service_id)
    lines = logbuffer.get().tail(service.log_prefixes, limit=limit, after=after,
                                 min_level=logging.getLevelName(level.upper()) if isinstance(
                                     logging.getLevelName(level.upper()), int) else logging.DEBUG)
    return {"service": service_id, "lines": lines}


@router.get("/v1/system/logs", summary="Recent log lines from the whole server", dependencies=ADMIN)
async def system_logs(after: int = 0, limit: int = Query(300, ge=1, le=2000), level: str = Query("DEBUG")) -> dict[str, Any]:
    min_level = logging.getLevelName(level.upper())
    return {"lines": logbuffer.get().tail(None, limit=limit, after=after,
                                          min_level=min_level if isinstance(min_level, int) else logging.DEBUG)}


@router.post("/v1/system/shutdown", status_code=202, dependencies=ADMIN,
             summary="Stop every service and shut the server down (admin)")
async def shutdown_server(request: Request) -> dict[str, Any]:
    """Returns at once; the shutdown runs in the background. Watch ``/health`` until it stops answering.

    The service switches are kept, so the next start brings back the same services. As a Windows
    service, the server asks Windows to stop it, so it doesn't restart itself.
    """
    host = request.client.host if request.client else "unknown"
    return {"shutdown": lifecycle.request_shutdown(request.app, source=f"POST /v1/system/shutdown from {host}")}
