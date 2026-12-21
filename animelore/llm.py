"""
Multi-provider OpenAI-compatible LLM configuration for AnimeloreGraph.

Enables free/local and cloud models without locking users into OpenAI GPT:
- Ollama (local, free, no API key required)
- Google Gemini (free tier via OpenAI-compatible endpoint)
- Groq (free tier)
- OpenRouter (free `:free` models)
- HuggingFace Inference Router
- OpenAI
- Any custom OpenAI-compatible endpoint (LM Studio, vLLM, DeepSeek, Mistral, ...)
"""
from __future__ import annotations

import logging
import os
from dataclasses import dataclass
from enum import Enum
from typing import Any, Dict, Optional, Tuple

from pydantic import BaseModel, Field

logger = logging.getLogger(__name__)


class LLMProvider(str, Enum):
    """Supported OpenAI-compatible LLM providers."""

    ollama = "ollama"
    gemini = "gemini"
    groq = "groq"
    openrouter = "openrouter"
    huggingface = "huggingface"
    openai = "openai"
    custom = "custom"


@dataclass(frozen=True)
class ProviderPreset:
    """Default connection and model settings for an LLM provider."""

    base_url: Optional[str]
    api_key_envs: Tuple[str, ...]
    default_extraction_model: str
    default_synthesis_model: str
    default_embedding_model: Optional[str]
    instructor_mode: str
    requires_api_key: bool = True
    default_api_key: Optional[str] = None


PROVIDER_PRESETS: Dict[LLMProvider, ProviderPreset] = {
    LLMProvider.ollama: ProviderPreset(
        base_url="http://localhost:11434/v1",
        api_key_envs=("OLLAMA_API_KEY",),
        default_extraction_model="qwen2.5:7b",
        default_synthesis_model="qwen2.5:7b",
        default_embedding_model="nomic-embed-text",
        instructor_mode="json",
        requires_api_key=False,
        default_api_key="ollama",
    ),
    LLMProvider.gemini: ProviderPreset(
        base_url="https://generativelanguage.googleapis.com/v1beta/openai/",
        api_key_envs=("GEMINI_API_KEY", "GOOGLE_API_KEY"),
        default_extraction_model="gemini-2.5-flash",
        default_synthesis_model="gemini-2.5-flash",
        default_embedding_model="gemini-embedding-001",
        instructor_mode="json",
    ),
    LLMProvider.groq: ProviderPreset(
        base_url="https://api.groq.com/openai/v1",
        api_key_envs=("GROQ_API_KEY",),
        default_extraction_model="llama-3.3-70b-versatile",
        default_synthesis_model="llama-3.3-70b-versatile",
        default_embedding_model=None,
        instructor_mode="json",
    ),
    LLMProvider.openrouter: ProviderPreset(
        base_url="https://openrouter.ai/api/v1",
        api_key_envs=("OPENROUTER_API_KEY",),
        default_extraction_model="meta-llama/llama-3.3-70b-instruct:free",
        default_synthesis_model="meta-llama/llama-3.3-70b-instruct:free",
        default_embedding_model=None,
        instructor_mode="md_json",
    ),
    LLMProvider.huggingface: ProviderPreset(
        base_url="https://router.huggingface.co/v1",
        api_key_envs=("HF_TOKEN",),
        default_extraction_model="Qwen/Qwen2.5-7B-Instruct",
        default_synthesis_model="Qwen/Qwen2.5-7B-Instruct",
        default_embedding_model=None,
        instructor_mode="json",
    ),
    LLMProvider.openai: ProviderPreset(
        base_url=None,
        api_key_envs=("OPENAI_API_KEY",),
        default_extraction_model="gpt-4o-mini",
        default_synthesis_model="gpt-4o-mini",
        default_embedding_model="text-embedding-3-small",
        instructor_mode="tools",
    ),
    LLMProvider.custom: ProviderPreset(
        base_url=None,
        api_key_envs=("ANIMELORE_LLM_API_KEY", "OPENAI_API_KEY"),
        default_extraction_model="default",
        default_synthesis_model="default",
        default_embedding_model=None,
        instructor_mode="json",
        requires_api_key=False,
        default_api_key="not-needed",
    ),
}

# Free-first auto-detection order when no explicit provider is specified.
_AUTO_DETECT_ORDER: Tuple[Tuple[LLMProvider, Tuple[str, ...]], ...] = (
    (LLMProvider.gemini, ("GEMINI_API_KEY", "GOOGLE_API_KEY")),
    (LLMProvider.groq, ("GROQ_API_KEY",)),
    (LLMProvider.openrouter, ("OPENROUTER_API_KEY",)),
    (LLMProvider.huggingface, ("HF_TOKEN",)),
    (LLMProvider.openai, ("OPENAI_API_KEY",)),
)


class LLMConfig(BaseModel):
    """Configuration for connecting to an OpenAI-compatible LLM endpoint."""

    provider: LLMProvider = LLMProvider.ollama
    model: Optional[str] = None
    api_key: Optional[str] = None
    base_url: Optional[str] = None
    instructor_mode: Optional[str] = None
    timeout: float = Field(default=60.0, gt=0.0)
    max_retries: int = Field(default=2, ge=0)

    def effective_model(self, task: str = "extraction") -> str:
        """Return the resolved model name for *task* ('extraction', 'synthesis', 'embedding')."""
        if self.model and task != "embedding":
            return self.model
        preset = PROVIDER_PRESETS[self.provider]
        if task == "synthesis":
            return preset.default_synthesis_model
        if task == "embedding":
            if self.model:
                return self.model
            return preset.default_embedding_model or "nomic-embed-text"
        return preset.default_extraction_model

    def effective_base_url(self) -> Optional[str]:
        """Return the resolved API base URL (or ``None`` for default OpenAI URL)."""
        if self.base_url:
            return self.base_url
        return PROVIDER_PRESETS[self.provider].base_url

    def effective_api_key(self) -> Optional[str]:
        """Return the explicit or env-resolved API key (or ``None`` if unavailable)."""
        if self.api_key:
            return self.api_key
        preset = PROVIDER_PRESETS[self.provider]
        for env_var in preset.api_key_envs:
            value = os.getenv(env_var)
            if value:
                return value
        if not preset.requires_api_key:
            return preset.default_api_key
        return None

    def effective_instructor_mode(self) -> str:
        """Return the instructor structured-output mode name."""
        if self.instructor_mode:
            return self.instructor_mode.lower()
        return PROVIDER_PRESETS[self.provider].instructor_mode


def resolve_llm_config(
    provider: Optional[LLMProvider | str] = None,
    model: Optional[str] = None,
    api_key: Optional[str] = None,
    base_url: Optional[str] = None,
    instructor_mode: Optional[str] = None,
    openai_api_key: Optional[str] = None,
    timeout: float = 60.0,
    max_retries: int = 2,
) -> LLMConfig:
    """
    Resolve an ``LLMConfig`` using explicit arguments and environment variables.

    Resolution order:
    1. Explicit ``provider`` argument or ``ANIMELORE_LLM_PROVIDER`` env var.
    2. Legacy ``openai_api_key`` argument without ``provider``/``base_url`` -> ``openai``.
    3. Explicit ``base_url`` argument or ``ANIMELORE_LLM_BASE_URL`` env var -> ``custom``.
    4. Auto-detect env keys in free-first order:
       ``GEMINI_API_KEY``/``GOOGLE_API_KEY`` -> ``gemini``,
       ``GROQ_API_KEY`` -> ``groq``,
       ``OPENROUTER_API_KEY`` -> ``openrouter``,
       ``HF_TOKEN`` -> ``huggingface``,
       ``OPENAI_API_KEY`` -> ``openai``.
    5. Fallback to local ``ollama`` (no API key required).
    """
    env_provider = os.getenv("ANIMELORE_LLM_PROVIDER")
    env_base_url = os.getenv("ANIMELORE_LLM_BASE_URL")
    env_model = os.getenv("ANIMELORE_LLM_MODEL")
    env_api_key = os.getenv("ANIMELORE_LLM_API_KEY")

    resolved_base_url = base_url or env_base_url
    resolved_model = model or env_model
    resolved_api_key = api_key or env_api_key

    chosen_provider: LLMProvider
    if provider is not None:
        chosen_provider = provider if isinstance(provider, LLMProvider) else LLMProvider(provider.lower())
    elif env_provider:
        chosen_provider = LLMProvider(env_provider.lower())
    elif openai_api_key and not resolved_base_url:
        chosen_provider = LLMProvider.openai
        resolved_api_key = resolved_api_key or openai_api_key
    elif resolved_base_url:
        chosen_provider = LLMProvider.custom
    else:
        chosen_provider = LLMProvider.ollama
        for candidate, envs in _AUTO_DETECT_ORDER:
            if any(os.getenv(env_name) for env_name in envs):
                chosen_provider = candidate
                break

    if chosen_provider == LLMProvider.openai and not resolved_api_key and openai_api_key:
        resolved_api_key = openai_api_key

    return LLMConfig(
        provider=chosen_provider,
        model=resolved_model,
        api_key=resolved_api_key,
        base_url=resolved_base_url,
        instructor_mode=instructor_mode,
        timeout=timeout,
        max_retries=max_retries,
    )


def build_openai_client(config: LLMConfig) -> Optional[Any]:
    """
    Construct an ``openai.OpenAI`` client for *config*.

    Returns ``None`` if the ``openai`` package is not installed or if a
    required cloud API key is missing.
    """
    try:
        from openai import OpenAI
    except ImportError:  # pragma: no cover
        logger.warning("openai package is not installed; LLM client unavailable.")
        return None

    api_key = config.effective_api_key()
    preset = PROVIDER_PRESETS[config.provider]
    if preset.requires_api_key and not api_key:
        logger.warning(
            "Provider '%s' requires an API key (%s), but none was found.",
            config.provider.value,
            " or ".join(preset.api_key_envs),
        )
        return None

    kwargs: Dict[str, Any] = {
        "api_key": api_key,
        "timeout": config.timeout,
        "max_retries": config.max_retries,
    }
    base_url = config.effective_base_url()
    if base_url:
        kwargs["base_url"] = base_url
    return OpenAI(**kwargs)


def _resolve_instructor_mode(instructor_mod: Any, mode_name: str) -> Any:
    """Map a string mode name to ``instructor.Mode`` with safe fallback."""
    mode_enum = getattr(instructor_mod, "Mode", None)
    if mode_enum is None:
        return None
    mapping = {
        "json": "JSON",
        "md_json": "MD_JSON",
        "tools": "TOOLS",
        "json_schema": "JSON_SCHEMA",
    }
    attr = mapping.get(mode_name.lower(), "JSON")
    return getattr(mode_enum, attr, getattr(mode_enum, "JSON", None))


def build_instructor_client(config: LLMConfig) -> Optional[Any]:
    """
    Build an instructor-patched OpenAI-compatible client for *config*.

    Returns ``None`` if ``instructor`` / ``openai`` are unavailable or if a
    required API key is missing.
    """
    try:
        import instructor
    except ImportError:  # pragma: no cover
        logger.warning(
            "instructor package is not installed; structured LLM extraction unavailable."
        )
        return None

    raw_client = build_openai_client(config)
    if raw_client is None:
        return None

    mode = _resolve_instructor_mode(instructor, config.effective_instructor_mode())
    if mode is not None:
        return instructor.from_openai(raw_client, mode=mode)
    return instructor.from_openai(raw_client)
