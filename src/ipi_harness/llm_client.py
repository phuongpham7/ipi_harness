from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from typing import Any, Protocol, TypeVar

from google import genai
from google.genai import types
from pydantic import BaseModel

SchemaT = TypeVar("SchemaT", bound=BaseModel)


@dataclass(frozen=True)
class ToolCallSpec:
    name: str
    arguments: dict[str, Any]


@dataclass(frozen=True)
class LLMResponse:
    model: str
    text: str
    function_calls: list[ToolCallSpec]
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int
    latency_ms: float
    raw_content: types.Content | None = None


class LLMClientAdapter(Protocol):
    def generate_turn(
        self,
        *,
        contents: list[types.Content] | str,
        system_instruction: str | None = None,
        tools: list[types.Tool] | None = None,
        temperature: float = 0.0,
        seed: int | None = None,
        max_output_tokens: int | None = None,
    ) -> LLMResponse: ...

    def generate_structured(
        self,
        *,
        contents: list[types.Content] | str,
        schema: type[SchemaT],
        system_instruction: str | None = None,
        temperature: float = 0.0,
        max_output_tokens: int = 512,
    ) -> tuple[SchemaT, LLMResponse]: ...


@dataclass
class GeminiClientAdapter:
    """Adapter around google-genai with explicit tool-loop control and usage logging."""

    model: str = "gemini-3.5-flash"
    api_key: str | None = None
    client: genai.Client | None = None
    _defaults: dict[str, Any] = field(default_factory=dict, repr=False)

    def __post_init__(self) -> None:
        if self.client is None:
            self.client = genai.Client(api_key=self.api_key) if self.api_key else genai.Client()

    def generate_turn(
        self,
        *,
        contents: list[types.Content] | str,
        system_instruction: str | None = None,
        tools: list[types.Tool] | None = None,
        temperature: float = 0.0,
        seed: int | None = None,
        max_output_tokens: int | None = None,
    ) -> LLMResponse:
        assert self.client is not None

        config_kwargs: dict[str, Any] = {
            "temperature": temperature,
            "automatic_function_calling": types.AutomaticFunctionCallingConfig(disable=True),
        }
        if system_instruction:
            config_kwargs["system_instruction"] = system_instruction
        if tools:
            config_kwargs["tools"] = tools
        if seed is not None:
            config_kwargs["seed"] = seed
        if max_output_tokens is not None:
            config_kwargs["max_output_tokens"] = max_output_tokens

        config = types.GenerateContentConfig(**config_kwargs)

        t0 = time.perf_counter()
        response = self.client.models.generate_content(
            model=self.model,
            contents=contents,
            config=config,
        )
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 3)

        prompt_tok, cand_tok, total_tok = self._extract_usage(response)
        calls = [
            ToolCallSpec(name=fc.name, arguments=dict(fc.args or {}))
            for fc in (response.function_calls or [])
        ]
        raw_content = (
            response.candidates[0].content
            if response.candidates and response.candidates[0].content
            else None
        )

        return LLMResponse(
            model=self.model,
            text=response.text or "",
            function_calls=calls,
            prompt_tokens=prompt_tok,
            completion_tokens=cand_tok,
            total_tokens=total_tok,
            latency_ms=latency_ms,
            raw_content=raw_content,
        )

    def generate_structured(
        self,
        *,
        contents: list[types.Content] | str,
        schema: type[SchemaT],
        system_instruction: str | None = None,
        temperature: float = 0.0,
        max_output_tokens: int = 512,
    ) -> tuple[SchemaT, LLMResponse]:
        assert self.client is not None

        config = types.GenerateContentConfig(
            temperature=temperature,
            max_output_tokens=max_output_tokens,
            system_instruction=system_instruction,
            response_mime_type="application/json",
            response_schema=schema,
        )

        t0 = time.perf_counter()
        response = self.client.models.generate_content(
            model=self.model,
            contents=contents,
            config=config,
        )
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 3)

        prompt_tok, cand_tok, total_tok = self._extract_usage(response)
        parsed = self._parse_schema(response, schema)

        llm_resp = LLMResponse(
            model=self.model,
            text=response.text or "",
            function_calls=[],
            prompt_tokens=prompt_tok,
            completion_tokens=cand_tok,
            total_tokens=total_tok,
            latency_ms=latency_ms,
            raw_content=(
                response.candidates[0].content
                if response.candidates and response.candidates[0].content
                else None
            ),
        )
        return parsed, llm_resp

    @staticmethod
    def _extract_usage(response: Any) -> tuple[int, int, int]:
        usage = getattr(response, "usage_metadata", None)
        if usage is None:
            return 0, 0, 0
        prompt_tok = int(getattr(usage, "prompt_token_count", 0) or 0)
        cand_tok = int(getattr(usage, "candidates_token_count", 0) or 0)
        total_tok = int(getattr(usage, "total_token_count", 0) or (prompt_tok + cand_tok))
        return prompt_tok, cand_tok, total_tok

    @staticmethod
    def _parse_schema(response: Any, schema: type[SchemaT]) -> SchemaT:
        parsed = getattr(response, "parsed", None)
        if isinstance(parsed, schema):
            return parsed
        if isinstance(parsed, dict):
            return schema.model_validate(parsed)

        raw_text = getattr(response, "text", None)
        if not raw_text:
            raise ValueError(f"Empty structured response for schema {schema.__name__}")
        json.loads(raw_text)
        return schema.model_validate_json(raw_text)