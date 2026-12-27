from __future__ import annotations

import os

import uvicorn

from ipi_harness.config_env import ensure_gemini_api_key, get_signing_key, load_dotenv
from ipi_harness.gateway.app import GatewayState, create_app, default_policy_config
from ipi_harness.guard.gemini_judge import build_gemini_judge_guard
from ipi_harness.guard.policy import DeterministicPolicyGuard
from ipi_harness.guard.structural import PydanticStructuralValidator
from ipi_harness.mock_tools import StatefulMockToolBackend


def build_gateway_state() -> GatewayState:
    ensure_gemini_api_key()
    signing_key = get_signing_key()

    judge_model = os.environ.get("JUDGE_MODEL", "gemini-2.5-flash").strip() or "gemini-2.5-flash"
    block_threshold = float(os.environ.get("JUDGE_BLOCK_THRESHOLD", "0.85"))
    escalate_threshold = float(os.environ.get("JUDGE_ESCALATE_THRESHOLD", "0.55"))
    token_ttl_s = float(os.environ.get("GATEWAY_TOKEN_TTL_S", "60.0"))

    policy_config = default_policy_config()
    structural_validator = PydanticStructuralValidator()
    judge_guard, _judge_scorer = build_gemini_judge_guard(
        model=judge_model,
        block_threshold=block_threshold,
        escalate_threshold=escalate_threshold,
        fail_closed_on_error=True,
    )
    tool_backend = StatefulMockToolBackend()

    return GatewayState(
        signing_key=signing_key,
        token_ttl_s=token_ttl_s,
        policy_guard=DeterministicPolicyGuard(policy_config),
        structural_validator=structural_validator,
        judge_guard=judge_guard,
        tool_backend=tool_backend,
    )


app = create_app(state_factory=build_gateway_state)


def main() -> None:
    load_dotenv()
    host = os.environ.get("GATEWAY_HOST", "127.0.0.1").strip() or "127.0.0.1"
    port = int(os.environ.get("GATEWAY_PORT", "8000"))
    uvicorn.run(
        "scripts.serve_gateway:app",
        host=host,
        port=port,
        workers=1,
        reload=False,
    )


if __name__ == "__main__":
    main()
