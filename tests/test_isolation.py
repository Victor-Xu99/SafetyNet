"""The suite deletes rows, so it must never point at the configured database."""

import os
import subprocess
import sys
from pathlib import Path

import pytest

from src import config
from src.data import sql_store
from src.engine import model_cache

REPO_ROOT = Path(__file__).resolve().parent.parent


def test_default_engine_points_at_a_test_database() -> None:
    assert sql_store.DEFAULT_DATABASE.lower().endswith("_test")
    assert config.SQL_DATABASE == sql_store.DEFAULT_DATABASE
    if not sql_store._SQL_DEPS_AVAILABLE:
        pytest.skip("SQL dependencies are not installed")
    engine = sql_store.build_engine()
    assert engine.url.database == sql_store.DEFAULT_DATABASE
    engine.dispose()


def test_model_cache_is_not_the_app_folder() -> None:
    assert model_cache.DEFAULT_CACHE_DIR != REPO_ROOT / "models"


@pytest.mark.parametrize(
    "configured, test_name",
    [("Real", "Real"), ("Real", "Other"), ("Real_test", "Real_test")],
)
def test_suite_refuses_an_unsafe_database(configured: str, test_name: str) -> None:
    env = {
        **os.environ,
        "SAFETYNET_SQL_DATABASE": configured,
        "SAFETYNET_TEST_SQL_DATABASE": test_name,
    }
    result = subprocess.run(
        [sys.executable, "-m", "pytest", "tests/test_honesty.py", "--collect-only", "-q"],
        cwd=REPO_ROOT,
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert result.returncode != 0
    assert "Refusing to run" in result.stdout + result.stderr
