from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from dotenv import load_dotenv

# project root: <root>/src/rag_quality_studio/config.py
ROOT = Path(__file__).resolve().parents[2]
load_dotenv(ROOT / ".env", override=False)


def _env_bool(name: str, default: bool = False) -> bool:
    raw = os.getenv(name)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def _env_float(name: str, default: float = 0.0) -> float:
    raw = os.getenv(name)
    if raw is None or raw.strip() == "":
        return default
    return float(raw)


@dataclass(frozen=True)
class Settings:
    root: Path
    api_key: str = field(default="", repr=False)
    base_url: str = "https://api.deepseek.com"
    model: str = "deepseek-flash"
    judge_model: str = ""
    offline: bool = False
    input_cost_per_million: float = 0.0
    output_cost_per_million: float = 0.0
    cache_dir: Path = field(default_factory=lambda: ROOT / ".cache")

    @property
    def effective_judge_model(self) -> str:
        return self.judge_model or self.model

    def require_api_key(self) -> str:
        if not self.api_key:
            raise RuntimeError(
                "DEEPSEEK_API_KEY 未配置。请复制 .env.example 为 .env 并在本机填写，"
                "不要把密钥写入代码或提交到 Git。"
            )
        return self.api_key

    def estimated_cost(self, prompt_tokens: int, completion_tokens: int) -> float:
        """Estimated cost in the configured currency; 0 means rates were not set."""
        return (
            prompt_tokens * self.input_cost_per_million
            + completion_tokens * self.output_cost_per_million
        ) / 1_000_000


def get_settings() -> Settings:
    load_dotenv(ROOT / ".env", override=False)
    return Settings(
        root=ROOT,
        api_key=os.getenv("DEEPSEEK_API_KEY", ""),
        base_url=os.getenv("DEEPSEEK_BASE_URL", "https://api.deepseek.com").rstrip("/"),
        model=os.getenv("DEEPSEEK_MODEL", "deepseek-flash"),
        judge_model=os.getenv("DEEPSEEK_JUDGE_MODEL", ""),
        offline=_env_bool("RQS_OFFLINE", False),
        input_cost_per_million=_env_float("DEEPSEEK_INPUT_COST_PER_MILLION", 0.0),
        output_cost_per_million=_env_float("DEEPSEEK_OUTPUT_COST_PER_MILLION", 0.0),
        cache_dir=Path(os.getenv("RQS_CACHE_DIR", str(ROOT / ".cache"))),
    )


def load_json(path: Path | str) -> Any:
    path = Path(path)
    if not path.is_absolute():
        path = ROOT / path
    with path.open("r", encoding="utf-8") as fh:
        return json.load(fh)


def load_run_config(name_or_path: str) -> dict[str, Any]:
    candidate = Path(name_or_path)
    if candidate.suffix == ".json" and candidate.exists():
        path = candidate
    else:
        path = ROOT / "configs" / f"{name_or_path}.json"
    cfg = load_json(path)
    if "name" not in cfg:
        raise ValueError(f"配置缺少 name: {path}")
    cfg["_path"] = str(path)
    return cfg


def redact(text: str, settings: Settings | None = None) -> str:
    """Best-effort removal of the configured secret from logs/errors."""
    if not text:
        return text
    s = settings or get_settings()
    if s.api_key:
        text = text.replace(s.api_key, "[REDACTED]")
    return text
