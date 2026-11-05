"""Turn per-option probabilities into Jev/SystemOne answers.

``format_answer`` with default settings is output-identical to ``systemone_answer`` in the
model's ``joint_schema_model.py``; extra settings only add or trim fields.
"""

from __future__ import annotations

from typing import Any

from .schemas import DecideSettings

NOUL_DEFAULTS = {
    "true": "The proposition is true or the answer is yes.",
    "false": "The proposition is false or the answer is no.",
}


def question_options(question: dict[str, Any]) -> list[tuple[str, Any]]:
    """Same option ordering as the model's encoder."""
    qtype = str(question["type"])
    if qtype == "noul":
        criteria = dict(NOUL_DEFAULTS)
        criteria.update(question.get("criteria") or {})
        return [(key, criteria[key]) for key in ("true", "false")]
    if qtype == "choice":
        return sorted((str(key), value) for key, value in question["criteria"].items())
    return [(str(index), value) for index, value in enumerate(question["criteria"])]


def format_answer(
    question: dict[str, Any],
    option_ids: list[str] | tuple[str, ...],
    probabilities: list[float],
    logits: list[float] | None,
    settings: DecideSettings,
) -> dict[str, Any]:
    p = dict(zip(option_ids, probabilities))
    r = settings.precision
    qtype = question["type"]

    if qtype == "noul":
        answer: dict[str, Any] = {"type": "noul", "noul": round(p["true"], r)}
        if settings.threshold is not None:
            answer["decision"] = p["true"] >= settings.threshold
    elif qtype == "choice":
        options = [str(option) for option in question["criteria"]]
        choice = max(options, key=p.__getitem__)
        probs = {option: round(p[option], r) for option in options}
        if settings.top_k is not None:
            top = sorted(options, key=p.__getitem__, reverse=True)[: settings.top_k]
            probs = {option: round(p[option], r) for option in top}
        answer = {
            "type": "choice",
            "choice": choice,
            "confidence": round(p[choice], r),
            "probabilities": probs,
        }
    else:
        levels = [str(index) for index in range(len(question["criteria"]))]
        answer = {
            "type": "score",
            "score": round(sum(index * p[level] for index, level in enumerate(levels)), r),
            "confidence": round(max(p[level] for level in levels), r),
            "legend": dict(zip(levels, question["criteria"])),
            "probabilities": {level: round(p[level], r) for level in levels},
        }

    if not settings.include_probabilities:
        answer.pop("probabilities", None)
    if settings.include_logits and logits is not None:
        answer["logits"] = {oid: round(value, r) for oid, value in zip(option_ids, logits)}
    return answer
