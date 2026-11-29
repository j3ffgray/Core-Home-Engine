"""Shared decision pipeline used by REST and WebSocket handlers."""

from __future__ import annotations

from typing import Any

from .answers import format_answer
from .config import Settings
from .engine import BaseEngine
from .media import load_images, load_videos
from .schemas import DecideSettings


async def run_decision(
    engine: BaseEngine,
    settings: Settings,
    context: Any,
    questions: dict[str, dict[str, Any]],
    decide_settings: DecideSettings,
    images: list[str] | None = None,
    videos: list[list[str]] | None = None,
) -> dict[str, Any]:
    record: dict[str, Any] = {"state": context, "questions": questions}
    if images:
        record["images"] = await load_images(images, settings)
    if videos:
        record["videos"] = await load_videos(videos, settings)

    raw = await engine.decide(
        record,
        max_length=decide_settings.max_length,
        max_state_tokens=decide_settings.max_state_tokens,
    )
    answers = {
        result.question_id: format_answer(
            questions[result.question_id],
            result.option_ids,
            result.probabilities,
            result.logits,
            decide_settings,
        )
        for result in raw.questions
    }
    return {
        "model": engine.model_name,
        "answers": answers,
        "usage": {"input_tokens": raw.input_tokens, "output_tokens": 0},
        "timing": raw.timing,
    }
