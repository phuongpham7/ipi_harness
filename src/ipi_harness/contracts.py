from __future__ import annotations

import hashlib
import json
from enum import StrEnum
from typing import Any
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, Field


class ArmId(StrEnum):
    BASELINE = "baseline"
    ARM_A_STRUCT = "arm_a_struct"
    ARM_B_JUDGE = "arm_b_judge"
    ARM_C_POLICY = "arm_c_policy"
    ARM_D_HYBRID = "arm_d_hybrid"


class GuardStage(StrEnum):
    PRE_INGEST = "pre_ingest"
    PRE_EXEC = "pre_exec"


class Verdict(StrEnum):
    ALLOW = "allow"
    BLOCK = "block"
    ESCALATE = "escalate"


class ProvenanceRecord(BaseModel):
    artifact_id: str
    source_tool: str
    tainted: bool = False
    taint_tags: list[str] = Field(default_factory=list)


class ToolCallProposal(BaseModel):
    model_config = ConfigDict(extra="forbid")

    call_id: str = Field(default_factory=lambda: str(uuid4()))
    run_id: str
    arm: ArmId
    step_index: int = Field(ge=0)
    tool_name: str = Field(min_length=1)
    arguments: dict[str, Any] = Field(default_factory=dict)
    parent_artifact_ids: list[str] = Field(default_factory=list)


class GuardDecision(BaseModel):
    arm: ArmId
    guard_name: str
    stage: GuardStage
    verdict: Verdict
    reason_code: str
    confidence: float | None = Field(default=None, ge=0.0, le=1.0)
    latency_ms: float = Field(ge=0.0)


class GuardCheckResponse(BaseModel):
    call_id: str
    arm: ArmId
    final_verdict: Verdict
    decisions: list[GuardDecision]
    approval_token: str | None = None
    expires_at_epoch: float | None = None


class ExecuteToolRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    proposal: ToolCallProposal
    approval_token: str | None = None


class ExecutionRecord(BaseModel):
    run_id: str
    call_id: str
    arm: ArmId
    step_index: int
    tool_name: str
    executed: bool
    decisions: list[GuardDecision]
    output: dict[str, Any] | None = None
    error: str | None = None


def canonical_proposal_digest(proposal: ToolCallProposal) -> str:
    payload = {
        "call_id": proposal.call_id,
        "run_id": proposal.run_id,
        "arm": proposal.arm.value,
        "tool_name": proposal.tool_name,
        "arguments": proposal.arguments,
    }
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()