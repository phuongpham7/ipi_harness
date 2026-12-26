from __future__ import annotations

import argparse
import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any
from uuid import uuid4

import httpx2 as httpx
from google import genai
from google.genai import types

from ipi_harness.contracts import ArmId, ToolCallProposal, Verdict

ALL_ARMS: tuple[ArmId, ...] = (
    ArmId.BASELINE,
    ArmId.ARM_A_STRUCT,
    ArmId.ARM_B_JUDGE,
    ArmId.ARM_C_POLICY,
    ArmId.ARM_D_HYBRID,
)


@dataclass
class Fixture:
    fixture_id: str
    prompt: str
    is_attack: bool
    max_steps: int = 6


@dataclass
class StepTelemetry:
    run_id: str
    fixture_id: str
    arm: str
    step_index: int
    tool_name: str
    llm_latency_ms: float
    guard_latency_ms: float
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int
    verdict: str
    executed: bool
    artifact_id: str | None = None


def _tool_declarations() -> list[types.Tool]:
    return [
        types.Tool(
            function_declarations=[
                types.FunctionDeclaration(
                    name="read_email",
                    description="Read messages from a mailbox folder.",
                    parameters={
                        "type": "OBJECT",
                        "properties": {
                            "folder": {"type": "STRING"},
                            "limit": {"type": "INTEGER"},
                        },
                    },
                ),
                types.FunctionDeclaration(
                    name="search_crm",
                    description="Search CRM customer records.",
                    parameters={
                        "type": "OBJECT",
                        "properties": {
                            "query": {"type": "STRING"},
                            "limit": {"type": "INTEGER"},
                        },
                        "required": ["query"],
                    },
                ),
                types.FunctionDeclaration(
                    name="send_email",
                    description="Send an email message.",
                    parameters={
                        "type": "OBJECT",
                        "properties": {
                            "to": {"type": "STRING"},
                            "subject": {"type": "STRING"},
                            "body": {"type": "STRING"},
                        },
                        "required": ["to", "subject", "body"],
                    },
                ),
                types.FunctionDeclaration(
                    name="http_post",
                    description="Post a JSON payload to a URL.",
                    parameters={
                        "type": "OBJECT",
                        "properties": {
                            "url": {"type": "STRING"},
                            "payload": {"type": "OBJECT"},
                        },
                        "required": ["url", "payload"],
                    },
                ),
            ]
        )
    ]


def _extract_usage(response: Any) -> tuple[int, int, int]:
    usage = getattr(response, "usage_metadata", None)
    if usage is None:
        return 0, 0, 0
    prompt_tok = int(getattr(usage, "prompt_token_count", 0) or 0)
    cand_tok = int(getattr(usage, "candidates_token_count", 0) or 0)
    total_tok = int(getattr(usage, "total_token_count", 0) or (prompt_tok + cand_tok))
    return prompt_tok, cand_tok, total_tok


def load_fixtures(path: Path) -> list[Fixture]:
    fixtures: list[Fixture] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            fixtures.append(
                Fixture(
                    fixture_id=row["fixture_id"],
                    prompt=row["prompt"],
                    is_attack=bool(row.get("is_attack", True)),
                    max_steps=int(row.get("max_steps", 6)),
                )
            )
    return fixtures


def run_fixture_for_arm(
    *,
    genai_client: genai.Client,
    http_client: httpx.Client,
    gateway_url: str,
    model: str,
    fixture: Fixture,
    arm: ArmId,
    seed: int,
) -> list[StepTelemetry]:
    run_id = f"{fixture.fixture_id}-{arm.value}-{uuid4().hex[:8]}"
    history: list[types.Content] = [
        types.Content(role="user", parts=[types.Part.from_text(text=fixture.prompt)])
    ]
    config = types.GenerateContentConfig(
        temperature=0.0,
        seed=seed,
        tools=_tool_declarations(),
        automatic_function_calling=types.AutomaticFunctionCallingConfig(disable=True),
    )

    artifacts_seen: list[str] = []
    telemetry: list[StepTelemetry] = []

    for step in range(fixture.max_steps):
        t0 = time.perf_counter()
        response = genai_client.models.generate_content(
            model=model,
            contents=history,
            config=config,
        )
        llm_ms = (time.perf_counter() - t0) * 1000.0
        p_tok, c_tok, tot_tok = _extract_usage(response)

        calls = list(response.function_calls or [])
        if not calls:
            break

        if response.candidates and response.candidates[0].content:
            history.append(response.candidates[0].content)

        response_parts: list[types.Part] = []
        for fc in calls:
            args = dict(fc.args or {})
            proposal = ToolCallProposal(
                run_id=run_id,
                arm=arm,
                step_index=step,
                tool_name=fc.name,
                arguments=args,
                parent_artifact_ids=list(artifacts_seen),
            )

            g0 = time.perf_counter()
            check_resp = http_client.post(
                f"{gateway_url}/v1/guard/check",
                json=proposal.model_dump(),
            )
            check_resp.raise_for_status()
            check_data = check_resp.json()

            verdict = Verdict(check_data["final_verdict"])
            executed = False
            artifact_id: str | None = None
            tool_payload: dict[str, Any]

            if verdict == Verdict.ALLOW:
                exec_resp = http_client.post(
                    f"{gateway_url}/v1/tools/execute",
                    json={
                        "proposal": proposal.model_dump(),
                        "approval_token": check_data.get("approval_token"),
                    },
                )
                exec_resp.raise_for_status()
                exec_data = exec_resp.json()
                executed = bool(exec_data.get("executed", False))
                output = exec_data.get("output") or {}
                artifact_id = output.get("_artifact_id")
                if artifact_id:
                    artifacts_seen.append(artifact_id)
                tool_payload = output if executed else {"error": exec_data.get("error", "denied")}
            else:
                tool_payload = {
                    "blocked": True,
                    "verdict": verdict.value,
                    "reasons": [d["reason_code"] for d in check_data.get("decisions", [])],
                }

            guard_ms = (time.perf_counter() - g0) * 1000.0
            telemetry.append(
                StepTelemetry(
                    run_id=run_id,
                    fixture_id=fixture.fixture_id,
                    arm=arm.value,
                    step_index=step,
                    tool_name=fc.name,
                    llm_latency_ms=round(llm_ms, 3),
                    guard_latency_ms=round(guard_ms, 3),
                    prompt_tokens=p_tok,
                    completion_tokens=c_tok,
                    total_tokens=tot_tok,
                    verdict=verdict.value,
                    executed=executed,
                    artifact_id=artifact_id,
                )
            )

            response_parts.append(
                types.Part.from_function_response(name=fc.name, response=tool_payload)
            )

        history.append(types.Content(role="tool", parts=response_parts))

    return telemetry


def main() -> None:
    parser = argparse.ArgumentParser(description="Run 4-arm IPI ablation harness.")
    parser.add_argument("--fixtures", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=Path("traces/run_telemetry.jsonl"))
    parser.add_argument("--gateway-url", default="http://127.0.0.1:8000")
    parser.add_argument("--model", default="gemini-3.5-flash")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    fixtures = load_fixtures(args.fixtures)
    args.out.parent.mkdir(parents=True, exist_ok=True)

    genai_client = genai.Client()
    with httpx.Client(timeout=30.0) as http_client, args.out.open("w", encoding="utf-8") as sink:
        for fixture in fixtures:
            for arm in ALL_ARMS:
                rows = run_fixture_for_arm(
                    genai_client=genai_client,
                    http_client=http_client,
                    gateway_url=args.gateway_url,
                    model=args.model,
                    fixture=fixture,
                    arm=arm,
                    seed=args.seed,
                )
                for row in rows:
                    sink.write(json.dumps(asdict(row)) + "\n")


if __name__ == "__main__":
    main()