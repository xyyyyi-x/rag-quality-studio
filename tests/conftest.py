from __future__ import annotations

import os
import sys
from pathlib import Path

os.environ.setdefault("DEEPEVAL_TELEMETRY_OPT_OUT", "YES")
os.environ.setdefault("DEEPEVAL_UPDATE_WARNING_OPT_OUT", "YES")
os.environ.setdefault("DEEPEVAL_DISABLE_PROGRESS_BAR", "YES")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import pytest

from rag_quality_studio.config import ROOT as PROJECT_ROOT, Settings
from rag_quality_studio.evaluation import load_eval_cases
from rag_quality_studio.knowledge_base import chunk_documents, load_documents


@pytest.fixture(scope="session")
def project_root():
    return PROJECT_ROOT


@pytest.fixture(scope="session")
def cases():
    return load_eval_cases()


@pytest.fixture(scope="session")
def docs():
    return load_documents(PROJECT_ROOT / "datasets" / "knowledge_base")


@pytest.fixture(scope="session")
def chunks(docs):
    return chunk_documents(docs)


def make_settings(tmp_path: Path, *, offline: bool = True) -> Settings:
    return Settings(
        root=tmp_path,
        api_key="test-secret-key-never-real",
        base_url="https://api.deepseek.com",
        model="deepseek-flash",
        judge_model="",
        offline=offline,
        cache_dir=tmp_path / ".cache",
    )
