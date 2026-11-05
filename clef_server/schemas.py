"""Request models and validation for the Jev/SystemOne question schema."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

from .errors import InputError

MAX_CHOICE_OPTIONS = 255
MAX_SCORE_LEVELS = 10


class Question(BaseModel):
    """One typed question. Mirrors the Jev/SystemOne question object."""

    model_config = ConfigDict(extra="allow")

    type: Literal["noul", "choice", "score"]
    instructions: Any | None = None
    criteria: dict[str, Any] | list[Any] | None = None

    @model_validator(mode="after")
    def _check_criteria(self) -> "Question":
        if self.type == "choice":
            if not isinstance(self.criteria, dict) or len(self.criteria) < 2:
                raise ValueError("choice questions need a criteria object with at least 2 options")
            if len(self.criteria) > MAX_CHOICE_OPTIONS:
                raise ValueError(f"choice questions allow at most {MAX_CHOICE_OPTIONS} options")
        elif self.type == "score":
            if not isinstance(self.criteria, list) or len(self.criteria) < 2:
                raise ValueError("score questions need a criteria list with at least 2 levels")
            if len(self.criteria) > MAX_SCORE_LEVELS:
                raise ValueError(f"score questions allow at most {MAX_SCORE_LEVELS} levels")
        elif self.criteria is not None:
            if not isinstance(self.criteria, dict) or set(self.criteria) - {"true", "false"}:
                raise ValueError("noul criteria may only describe 'true' and/or 'false'")
        return self


class DecideSettings(BaseModel):
    """Per-request knobs. All optional."""

    model_config = ConfigDict(extra="forbid")

    max_length: int | None = Field(default=None, ge=64, description="Token cap for the whole prompt")
    max_state_tokens: int | None = Field(default=None, ge=1, description="Truncate the context to N tokens")
    include_probabilities: bool = True
    include_logits: bool = False
    top_k: int | None = Field(default=None, ge=1, description="Keep only the top-k choice probabilities")
    threshold: float | None = Field(default=None, ge=0.0, le=1.0, description="Adds a boolean 'decision' to noul answers")
    precision: int = Field(default=4, ge=0, le=8)

    def merged(self, overrides: dict[str, Any] | "DecideSettings" | None) -> "DecideSettings":
        if overrides is None:
            return self
        if isinstance(overrides, DecideSettings):
            overrides = overrides.model_dump(exclude_unset=True)
        return DecideSettings.model_validate({**self.model_dump(), **overrides})


class DecideRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str | None = Field(default=None, description="Optional client correlation id, echoed back")
    context: Any = Field(..., description="The state: any string or JSON value")
    questions: dict[str, Question] = Field(..., min_length=1)
    images: list[str] = Field(default_factory=list, description="data: URLs, raw base64, or http(s) URLs")
    videos: list[list[str]] = Field(default_factory=list, description="Each video is a list of frame images")
    settings: DecideSettings = Field(default_factory=DecideSettings)


class BatchRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    items: list[DecideRequest] = Field(..., min_length=1, max_length=256)
    settings: DecideSettings = Field(default_factory=DecideSettings, description="Defaults for every item")


class CountTokensRequest(BaseModel):
    context: Any


def questions_to_dicts(questions: dict[str, Question]) -> dict[str, dict[str, Any]]:
    return {str(qid): q.model_dump(exclude_none=True) for qid, q in questions.items()}


def validate_questions(raw: Any) -> dict[str, dict[str, Any]]:
    """Validate a raw questions mapping (from SystemOne bodies or WS messages)."""
    if not isinstance(raw, dict) or not raw:
        raise InputError("at least one question is required")
    try:
        parsed = {str(qid): Question.model_validate(q) for qid, q in raw.items()}
    except ValidationError as exc:
        raise InputError(_format_validation(exc)) from exc
    return questions_to_dicts(parsed)


def validate_settings(raw: Any, base: DecideSettings | None = None) -> DecideSettings:
    base = base or DecideSettings()
    if raw is None:
        return base
    if not isinstance(raw, dict):
        raise InputError("settings must be an object")
    try:
        return base.merged(raw)
    except ValidationError as exc:
        raise InputError(_format_validation(exc)) from exc


def _format_validation(exc: ValidationError) -> str:
    parts = []
    for error in exc.errors():
        loc = ".".join(str(p) for p in error.get("loc", ()))
        parts.append(f"{loc}: {error.get('msg')}" if loc else str(error.get("msg")))
    return "; ".join(parts)
