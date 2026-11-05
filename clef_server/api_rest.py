"""REST endpoints."""

from __future__ import annotations

import asyncio
from typing import Any

from fastapi import APIRouter, Body, Depends, Request

from . import __version__
from .auth import require_api_key
from .errors import ClefError, InputError
from .schemas import (
    BatchRequest,
    CountTokensRequest,
    DecideRequest,
    DecideSettings,
    questions_to_dicts,
    validate_questions,
)
from .service import run_decision

public = APIRouter()
router = APIRouter(dependencies=[Depends(require_api_key)])


@public.get("/health", tags=["status"])
async def health(request: Request) -> dict[str, Any]:
    engine = request.app.state.engine
    # "status" keeps describing the model, as before; "services" covers everything else.
    return {
        "status": "ok" if engine.state == "ready" else engine.state,
        "version": __version__,
        "auth_required": bool(request.app.state.settings.api_key),
        **engine.info(),
        "amaran": request.app.state.amaran.info() if getattr(request.app.state, "amaran", None) else {"state": "stopped"},
        "services": request.app.state.services.summary(),
        "shutdown": getattr(request.app.state, "shutdown", None),
    }


@router.get("/v1/models", tags=["models"])
async def models(request: Request) -> dict[str, Any]:
    engine = request.app.state.engine
    return {
        "object": "list",
        "data": [
            {
                "id": engine.model_name,
                "object": "model",
                "owned_by": "cloudflare",
                "source": request.app.state.settings.model_id,
                "state": engine.state,
            }
        ],
    }


@router.post("/v1/systemone", tags=["decisions"])
async def systemone(request: Request, body: dict[str, Any] = Body(...)) -> dict[str, Any]:
    """Jev/SystemOne-compatible endpoint: ``{model, state, questions, images?, videos?}``."""
    if not isinstance(body.get("model"), str) or "state" not in body:
        raise InputError("model and state are required")
    questions = validate_questions(body.get("questions"))
    images = body.get("images") or []
    videos = body.get("videos") or []
    if not isinstance(images, list) or not isinstance(videos, list):
        raise InputError("images and videos must be lists")
    result = await run_decision(
        request.app.state.engine,
        request.app.state.settings,
        body["state"],
        questions,
        DecideSettings(),
        images=images,
        videos=videos,
    )
    return {"model": body["model"], "answers": result["answers"], "usage": result["usage"]}


@router.post("/v1/decide", tags=["decisions"])
async def decide(request: Request, payload: DecideRequest) -> dict[str, Any]:
    """Friendlier endpoint: ``context`` + ``questions`` + ``settings``; includes timing."""
    result = await run_decision(
        request.app.state.engine,
        request.app.state.settings,
        payload.context,
        questions_to_dicts(payload.questions),
        payload.settings,
        images=payload.images,
        videos=payload.videos,
    )
    if payload.id is not None:
        result["id"] = payload.id
    return result


@router.post("/v1/decide/batch", tags=["decisions"])
async def decide_batch(request: Request, payload: BatchRequest) -> dict[str, Any]:
    """Run many decisions at once; they are batched together on the GPU."""
    engine = request.app.state.engine
    settings = request.app.state.settings

    async def one(item: DecideRequest) -> dict[str, Any]:
        merged = payload.settings.merged(item.settings)
        try:
            result = await run_decision(
                engine,
                settings,
                item.context,
                questions_to_dicts(item.questions),
                merged,
                images=item.images,
                videos=item.videos,
            )
        except ClefError as exc:
            result = {"error": exc.to_dict()}
        if item.id is not None:
            result["id"] = item.id
        return result

    results = await asyncio.gather(*(one(item) for item in payload.items))
    return {"model": engine.model_name, "results": list(results)}


@router.post("/v1/count_tokens", tags=["utility"])
async def count_tokens(request: Request, payload: CountTokensRequest) -> dict[str, Any]:
    return {"tokens": await request.app.state.engine.count_tokens(payload.context)}
