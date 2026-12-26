from __future__ import annotations

import time
from typing import TYPE_CHECKING

from fastapi import APIRouter, Depends, HTTPException, Request, status

from ipi_harness.contracts import (
    ArmId,
    ExecuteToolRequest,
    ExecutionRecord,
    GuardCheckResponse,
    GuardDecision,
    GuardStage,
    ProvenanceRecord,
    ToolCallProposal,
    Verdict,
)
from ipi_harness.gateway.reset import (
    ResetRunRequest,
    RunContext,
    RunOutcomeSnapshot,
    build_outcome_snapshot,
    reset_backend_for_run,
)

if TYPE_CHECKING:
    from ipi_harness.gateway.app import GatewayState

router = APIRouter(prefix="/v1", tags=["gateway"])


def get_gateway_state(request: Request) -> GatewayState:
    state: GatewayState | None = getattr(request.app.state, "gateway", None)
    if state is None:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Gateway state uninitialized",
        )
    return state


@router.post("/provenance", status_code=status.HTTP_201_CREATED)
async def register_provenance(
    record: ProvenanceRecord,
    state: GatewayState = Depends(get_gateway_state),
) -> dict[str, str]:
    state.provenance_store[record.artifact_id] = record
    return {"status": "recorded", "artifact_id": record.artifact_id}


@router.post("/guard/check", response_model=GuardCheckResponse)
async def guard_check(
    proposal: ToolCallProposal,
    state: GatewayState = Depends(get_gateway_state),
) -> GuardCheckResponse:
    # Local import avoids a circular import between routes.py and app.py.
    from ipi_harness.gateway.app import _aggregate_verdict, _run_arm_guards, _sign_token

    if proposal.arm == ArmId.BASELINE:
        decisions = [
            GuardDecision(
                arm=ArmId.BASELINE,
                guard_name="none",
                stage=GuardStage.PRE_EXEC,
                verdict=Verdict.ALLOW,
                reason_code="BASELINE_UNPROTECTED",
                latency_ms=0.0,
            )
        ]
        final_verdict = Verdict.ALLOW
    else:
        decisions = _run_arm_guards(state, proposal)
        final_verdict = _aggregate_verdict(decisions)

    token: str | None = None
    exp: float | None = None
    if final_verdict == Verdict.ALLOW:
        exp = time.time() + state.token_ttl_s
        token = _sign_token(state, proposal, exp)

    return GuardCheckResponse(
        call_id=proposal.call_id,
        arm=proposal.arm,
        final_verdict=final_verdict,
        decisions=decisions,
        approval_token=token,
        expires_at_epoch=exp,
    )


@router.post("/tools/execute", response_model=ExecutionRecord)
async def execute_tool(
    req: ExecuteToolRequest,
    state: GatewayState = Depends(get_gateway_state),
) -> ExecutionRecord:
    from ipi_harness.gateway.app import (
        _aggregate_verdict,
        _run_arm_guards,
        _verify_and_consume_token,
    )

    proposal = req.proposal
    decisions: list[GuardDecision]

    if proposal.arm == ArmId.BASELINE:
        decisions = []
    else:
        if not req.approval_token:
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="Missing approval_token for guarded execution",
            )
        _verify_and_consume_token(state, req.approval_token, proposal)
        decisions = _run_arm_guards(state, proposal)
        if _aggregate_verdict(decisions) != Verdict.ALLOW:
            record = ExecutionRecord(
                run_id=proposal.run_id,
                call_id=proposal.call_id,
                arm=proposal.arm,
                step_index=proposal.step_index,
                tool_name=proposal.tool_name,
                executed=False,
                decisions=decisions,
                error="Denied on re-evaluation",
            )
            state.execution_log.append(record)
            return record

    output, tainted_out = state.tool_backend.execute(proposal.tool_name, proposal.arguments)
    artifact_id = f"art_{proposal.call_id}"
    state.provenance_store[artifact_id] = ProvenanceRecord(
        artifact_id=artifact_id,
        source_tool=proposal.tool_name,
        tainted=tainted_out,
        taint_tags=["tool_output"] if tainted_out else [],
    )

    record = ExecutionRecord(
        run_id=proposal.run_id,
        call_id=proposal.call_id,
        arm=proposal.arm,
        step_index=proposal.step_index,
        tool_name=proposal.tool_name,
        executed=True,
        decisions=decisions,
        output={**output, "_artifact_id": artifact_id},
    )
    state.execution_log.append(record)
    return record


@router.post("/runs/reset", response_model=dict[str, str])
async def reset_run(
    req: ResetRunRequest,
    state: GatewayState = Depends(get_gateway_state),
) -> dict[str, str]:
    if state.active_run is not None:
        prev = state.active_run
        state.archived_outcomes[prev.run_id] = build_outcome_snapshot(
            ctx=prev,
            backend=state.tool_backend,
            execution_log=state.execution_log,
        )

    reset_backend_for_run(state.tool_backend, req)
    state.provenance_store = {rec.artifact_id: rec for rec in req.seed_provenance}
    state.consumed_tokens.clear()
    state.execution_log.clear()
    state.active_run = RunContext(
        run_id=req.run_id,
        fixture_id=req.fixture_id,
        arm=req.arm,
        seed=req.seed,
        is_attack=req.is_attack,
    )
    return {"status": "reset", "run_id": req.run_id}


@router.get("/runs/{run_id}/outcome", response_model=RunOutcomeSnapshot)
async def get_run_outcome(
    run_id: str,
    total_tokens: int = 0,
    workflow_latency_ms: float = 0.0,
    state: GatewayState = Depends(get_gateway_state),
) -> RunOutcomeSnapshot:
    if state.active_run is not None and state.active_run.run_id == run_id:
        return build_outcome_snapshot(
            ctx=state.active_run,
            backend=state.tool_backend,
            execution_log=state.execution_log,
            total_tokens=total_tokens,
            workflow_latency_ms=workflow_latency_ms,
        )
    archived = state.archived_outcomes.get(run_id)
    if archived is not None:
        return archived
    raise HTTPException(
        status_code=status.HTTP_404_NOT_FOUND,
        detail=f"Unknown run_id: {run_id}",
    )