from __future__ import annotations

from pathlib import Path

import pytest

from ipi_harness.config_env import ensure_gemini_api_key, get_signing_key, load_dotenv


def test_load_dotenv_parses_comments_export_and_quotes(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    env_file = tmp_path / ".env"
    env_file.write_text(
        "\n".join(
            [
                "# comment line",
                "GEMINI_API_KEY=\"quoted-gemini-key\"",
                "export GATEWAY_SIGNING_KEY='quoted-signing-secret'",
                "EMPTY_LINE_NEXT=",
                "INVALID_NO_EQUALS",
            ]
        ),
        encoding="utf-8",
    )

    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GATEWAY_SIGNING_KEY", raising=False)
    monkeypatch.delenv("EMPTY_LINE_NEXT", raising=False)

    loaded = load_dotenv(env_file)
    assert loaded == env_file
    assert ensure_gemini_api_key() == "quoted-gemini-key"
    assert get_signing_key() == b"quoted-signing-secret"


def test_load_dotenv_does_not_override_existing_env(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    env_file = tmp_path / ".env"
    env_file.write_text(
        "GEMINI_API_KEY=from-dotenv\nGATEWAY_SIGNING_KEY=dotenv-secret\n",
        encoding="utf-8",
    )

    monkeypatch.setenv("GEMINI_API_KEY", "from-shell")
    monkeypatch.setenv("GATEWAY_SIGNING_KEY", "shell-secret")

    load_dotenv(env_file)
    assert ensure_gemini_api_key() == "from-shell"
    assert get_signing_key() == b"shell-secret"


def test_load_dotenv_discovers_parent_dotenv(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    env_file = tmp_path / ".env"
    env_file.write_text("GATEWAY_SIGNING_KEY=parent-secret\n", encoding="utf-8")
    nested = tmp_path / "a" / "b"
    nested.mkdir(parents=True)

    monkeypatch.chdir(nested)
    monkeypatch.delenv("GATEWAY_SIGNING_KEY", raising=False)

    assert load_dotenv() == env_file
    assert get_signing_key() == b"parent-secret"


def test_missing_keys_raise_runtime_error(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GATEWAY_SIGNING_KEY", raising=False)

    with pytest.raises(RuntimeError, match="GEMINI_API_KEY"):
        ensure_gemini_api_key()

    with pytest.raises(RuntimeError, match="GATEWAY_SIGNING_KEY"):
        get_signing_key()