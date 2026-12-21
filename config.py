"""Settings for TaskPilot AI, read from environment variables / .env."""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR / ".env")

# OpenAI-compatible endpoints, so one client works for every provider.
PROVIDER_BASE_URLS = {
    "ollama": "http://localhost:11434/v1",
    "groq": "https://api.groq.com/openai/v1",
    "openai": "https://api.openai.com/v1",
    "gemini": "https://generativelanguage.googleapis.com/v1beta/openai/",
    "openrouter": "https://openrouter.ai/api/v1",
}
PROVIDER_DEFAULT_MODELS = {
    "ollama": "qwen3:4b-instruct-2507-q4_K_M",
    "groq": "llama-3.3-70b-versatile",
    "openai": "gpt-4o-mini",
    "gemini": "gemini-2.5-flash",
    "openrouter": "meta-llama/llama-3.3-70b-instruct",
}
PROVIDER_KEY_ENV = {
    "groq": "GROQ_API_KEY",
    "openai": "OPENAI_API_KEY",
    "gemini": "GEMINI_API_KEY",
    "openrouter": "OPENROUTER_API_KEY",
}


def _int(name: str, default: int) -> int:
    try:
        return int(os.getenv(name, default))
    except (TypeError, ValueError):
        return default


def _float(name: str, default: float) -> float:
    try:
        return float(os.getenv(name, default))
    except (TypeError, ValueError):
        return default


@dataclass
class Settings:
    # LLM
    llm_provider: str = field(default_factory=lambda: os.getenv("LLM_PROVIDER", "ollama").strip().lower())
    llm_model: str = field(default_factory=lambda: os.getenv("LLM_MODEL", "").strip())
    llm_base_url: str = field(default_factory=lambda: os.getenv("LLM_BASE_URL", "").strip())
    llm_api_key: str = field(default_factory=lambda: os.getenv("LLM_API_KEY", "").strip())
    llm_temperature: float = field(default_factory=lambda: _float("LLM_TEMPERATURE", 0.1))
    llm_timeout: float = field(default_factory=lambda: _float("LLM_TIMEOUT", 300.0))
    llm_max_tokens: int = field(default_factory=lambda: _int("LLM_MAX_TOKENS", 2500))

    # Agent limits (loop prevention + recovery)
    max_total_steps: int = field(default_factory=lambda: _int("MAX_TOTAL_STEPS", 80))
    max_steps_per_task: int = field(default_factory=lambda: _int("MAX_STEPS_PER_TASK", 10))
    max_tool_retries: int = field(default_factory=lambda: _int("MAX_TOOL_RETRIES", 2))
    max_task_recoveries: int = field(default_factory=lambda: _int("MAX_TASK_RECOVERIES", 2))
    max_plan_attempts: int = field(default_factory=lambda: _int("MAX_PLAN_ATTEMPTS", 3))
    retry_backoff_seconds: float = field(default_factory=lambda: _float("RETRY_BACKOFF_SECONDS", 1.0))
    max_tool_output_chars: int = field(default_factory=lambda: _int("MAX_TOOL_OUTPUT_CHARS", 3500))

    # External services
    http_timeout: float = field(default_factory=lambda: _float("HTTP_TIMEOUT", 12.0))
    tavily_api_key: str = field(default_factory=lambda: os.getenv("TAVILY_API_KEY", "").strip())
    smtp_host: str = field(default_factory=lambda: os.getenv("SMTP_HOST", "").strip())
    smtp_port: int = field(default_factory=lambda: _int("SMTP_PORT", 587))
    smtp_user: str = field(default_factory=lambda: os.getenv("SMTP_USER", "").strip())
    smtp_password: str = field(default_factory=lambda: os.getenv("SMTP_PASSWORD", "").strip())
    smtp_from: str = field(default_factory=lambda: os.getenv("SMTP_FROM", "").strip())

    # Storage
    data_dir: Path = field(default_factory=lambda: Path(os.getenv("DATA_DIR", BASE_DIR / "data")))

    @property
    def db_path(self) -> Path:
        return self.data_dir / "taskpilot.db"

    @property
    def checkpoint_path(self) -> Path:
        return self.data_dir / "checkpoints.db"

    @property
    def workspace_dir(self) -> Path:
        """Folder the agent may read documents from (put your input files here)."""
        return self.data_dir / "workspace"

    @property
    def output_dir(self) -> Path:
        """Folder the agent writes reports, files and email drafts to."""
        return self.data_dir / "outputs"

    @property
    def resolved_model(self) -> str:
        return self.llm_model or PROVIDER_DEFAULT_MODELS.get(self.llm_provider, "")

    @property
    def resolved_base_url(self) -> str:
        return self.llm_base_url or PROVIDER_BASE_URLS.get(self.llm_provider, "")

    @property
    def resolved_api_key(self) -> str:
        if self.llm_api_key:
            return self.llm_api_key
        env = PROVIDER_KEY_ENV.get(self.llm_provider)
        if env:
            return os.getenv(env, "").strip()
        return "ollama" if self.llm_provider == "ollama" else ""

    @property
    def smtp_configured(self) -> bool:
        return bool(self.smtp_host and self.smtp_from)

    def ensure_dirs(self) -> None:
        for d in (self.data_dir, self.workspace_dir, self.output_dir, self.output_dir / "reports",
                  self.output_dir / "emails", self.output_dir / "files"):
            d.mkdir(parents=True, exist_ok=True)


_settings: Settings | None = None


def get_settings() -> Settings:
    global _settings
    if _settings is None:
        _settings = Settings()
        _settings.ensure_dirs()
    return _settings


def set_settings(settings: Settings) -> None:
    """Used by tests to point everything at a temporary folder."""
    global _settings
    _settings = settings
    settings.ensure_dirs()
