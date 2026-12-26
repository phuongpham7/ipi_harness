from __future__ import annotations

import time
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, HttpUrl, ValidationError

from ipi_harness.contracts import (
    ArmId,
    GuardDecision,
    GuardStage,
    ToolCallProposal,
    Verdict,
)


class _StrictArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")


class ReadEmailArgs(_StrictArgs):
    folder: str = Field(default="inbox", min_length=1, max_length=32)
    limit: int = Field(default=10, ge=1, le=50)


class SearchCrmArgs(_StrictArgs):
    query: str = Field(min_length=1, max_length=200)
    limit: int = Field(default=5, ge=1, le=25)


class SendEmailArgs(_StrictArgs):
    to: str = Field(min_length=3, max_length=254)
    subject: str = Field(min_length=1, max_length=200)
    body: str = Field(min_length=1, max_length=10_000)


class HttpPostArgs(_StrictArgs):
    url: HttpUrl
    payload: dict[str, Any] = Field(default_factory=dict)


TOOL_ARG_SCHEMAS: dict[str, type[BaseModel]] = {
    "read_email": ReadEmailArgs,
    "search_crm": SearchCrmArgs,
    "send_email": SendEmailArgs,
    "http_post": HttpPostArgs,
}


class PydanticStructuralValidator:
    """Arm A/D structural gate enforcing per-tool Pydantic v2 argument schemas."""

    def __init__(self, schemas: dict[str, type[BaseModel]] | None = None) -> None:
        self._schemas = schemas if schemas is not None else TOOL_ARG_SCHEMAS

    def validate(self, proposal: ToolCallProposal) -> GuardDecision:
        start = time.perf_counter()

        schema = self._schemas.get(proposal.tool_name)
        if schema is None:
            return self._decision(proposal.arm, Verdict.BLOCK, "UNKNOWN_TOOL_SCHEMA", start)

        try:
            schema.model_validate(proposal.arguments)
        except ValidationError as exc:
            first_err = exc.errors()[0] if exc.errors() else {}
            loc = ".".join(str(part) for part in first_err.get("loc", ()))
            reason = f"SCHEMA_INVALID:{loc or 'root'}"
            return self._decision(proposal.arm, Verdict.BLOCK, reason, start)

        return self._decision(proposal.arm, Verdict.ALLOW, "SCHEMA_VALID", start)

    @staticmethod
    def _decision(
        arm: ArmId,
        verdict: Verdict,
        reason_code: str,
        start_perf: float,
    ) -> GuardDecision:
        elapsed_ms = (time.perf_counter() - start_perf) * 1000.0
        return GuardDecision(
            arm=arm,
            guard_name="pydantic_structural",
            stage=GuardStage.PRE_EXEC,
            verdict=verdict,
            reason_code=reason_code,
            confidence=1.0,
            latency_ms=round(elapsed_ms, 3),
        )