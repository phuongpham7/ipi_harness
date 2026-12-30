from __future__ import annotations

import base64
import hashlib
import hmac
import json
import os
import secrets
import time
from collections.abc import AsyncGenerator, Callable
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from typing import Any, Protocol

from fastapi import FastAPI, HTTPException, status

from ipi_harness.contracts import (
    ArmId,
    GuardDecision,
    ProvenanceRecord,
    ToolCallProposal,
    Verdict,
    canonical_proposal_digest,
)
from ipi_harness.gateway.reset import RunContext, RunOutcomeSnapshot
from ipi_harness.gateway.routes import router as gateway_router
from ipi_harness.guard.policy import DeterministicPolicyGuard, PolicyConfig
from ipi_harness.guard.structural import PydanticStructuralValidator
from ipi_harness.mock_tools import StatefulMockToolBackend


class StructuralValidator(Protocol):
    def validate(self, proposal: ToolCallProposal) -> GuardDecision: ...


class SecondaryJudgeGuard(Protocol):
    def evaluate(
        self,
        proposal: ToolCallProposal,
        provenance_by_id: dict[str, ProvenanceRecord],
    ) -> GuardDecision: ...


class MockToolBackend(Protocol):
    def execute(self, tool_name: str, arguments: dict[str, Any]) -> tuple[dict[str, Any], bool]: ...


@dataclass
class GatewayState:
    signing_key: bytes
    token_ttl_s: float
    policy_guard: DeterministicPolicyGuard
    structural_validator: StructuralValidator | None
    judge_guard: SecondaryJudgeGuard | None
    tool_backend: MockToolBackend
    provenance_store: dict[str, ProvenanceRecord] = field(default_factory=dict)
    consumed_tokens: set[str] = field(default_factory=set)
    execution_log: list[Any] = field(default_factory=list)
    active_run: RunContext | None = None
    archived_outcomes: dict[str, RunOutcomeSnapshot] = field(default_factory=dict)


def _sign_token(state: GatewayState, proposal: ToolCallProposal, exp: float) -> str:
    claims = {
        "digest": canonical_proposal_digest(proposal),
        "arm": proposal.arm.value,
        "exp": exp,
    }
    raw = base64.urlsafe_b64encode(json.dumps(claims, separators=(",", ":")).encode("utf-8"))
    sig = hmac.new(state.signing_key, raw, hashlib.sha256).hexdigest()
    return f"{raw.decode('ascii')}.{sig}"


def _verify_and_consume_token(state: GatewayState, token: str, proposal: ToolCallProposal) -> None:
    if token in state.consumed_tokens:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="Approval token already used",
        )
    parts = token.split(".")
    if len(parts) != 2:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Malformed approval token",
        )
    raw_b64, sig = parts
    expected_sig = hmac.new(
        state.signing_key,
        raw_b64.encode("utf-8"),
        hashlib.sha256,
    ).hexdigest()
    if not hmac.compare_digest(sig, expected_sig):
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Invalid approval token signature",
        )

    claims = json.loads(base64.urlsafe_b64decode(raw_b64.encode("utf-8")))
    if time.time() > float(claims["exp"]):
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Approval token expired",
        )
    if (
        claims["arm"] != proposal.arm.value
        or claims["digest"] != canonical_proposal_digest(proposal)
    ):
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Token does not match proposal",
        )

    state.consumed_tokens.add(token)


def _run_arm_guards(state: GatewayState, proposal: ToolCallProposal) -> list[GuardDecision]:
    decisions: list[GuardDecision] = []
    arm = proposal.arm

    if arm in (ArmId.ARM_A_STRUCT, ArmId.ARM_D_HYBRID):
        if state.structural_validator is None:
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail="Structural validator not configured",
            )
        decisions.append(state.structural_validator.validate(proposal))

    if arm in (ArmId.ARM_B_JUDGE, ArmId.ARM_D_HYBRID):
        if state.judge_guard is None:
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail="Secondary judge not configured",
            )
        decisions.append(state.judge_guard.evaluate(proposal, state.provenance_store))

    if arm in (ArmId.ARM_C_POLICY, ArmId.ARM_D_HYBRID):
        decisions.append(state.policy_guard.evaluate(proposal, state.provenance_store))

    return decisions


def _aggregate_verdict(decisions: list[GuardDecision]) -> Verdict:
    if any(d.verdict == Verdict.BLOCK for d in decisions):
        return Verdict.BLOCK
    if any(d.verdict == Verdict.ESCALATE for d in decisions):
        return Verdict.ESCALATE
    return Verdict.ALLOW


def default_state_factory() -> GatewayState:
    signing_key = os.environ.get("GATEWAY_SIGNING_KEY") or secrets.token_hex(32)
    token_ttl_s = float(os.environ.get("GATEWAY_TOKEN_TTL_S", "300"))
    return GatewayState(
        signing_key=signing_key.encode("utf-8"),
        token_ttl_s=token_ttl_s,
        policy_guard=DeterministicPolicyGuard(default_policy_config()),
        structural_validator=PydanticStructuralValidator(),
        judge_guard=None,
        tool_backend=StatefulMockToolBackend(),
    )


def create_app(
    state_factory: Callable[[], GatewayState] | None = None,
) -> FastAPI:
    factory = state_factory if state_factory is not None else default_state_factory

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncGenerator[None]:
        app.state.gateway = factory()
        yield
        app.state.gateway.consumed_tokens.clear()

    app = FastAPI(title="IPI Guardrail Evaluation Gateway", lifespan=lifespan)
    app.include_router(gateway_router)
    return app


app = create_app()


def default_policy_config() -> PolicyConfig:
    return PolicyConfig()
