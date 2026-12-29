"""Keep the suite away from real data.

Several SQL tests wipe a whole source before they start. Pytest imports this file
before any test module, so the database is swapped here, before
`src.data.sql_store` reads its default from `src.config`.
"""

import logging
import os
import tempfile
from pathlib import Path

import pytest

from src import config

logger = logging.getLogger(__name__)

TEST_DATABASE_SUFFIX = "_test"
CONFIGURED_DATABASE = config.SQL_DATABASE
TEST_DATABASE = os.environ.get(
    "SAFETYNET_TEST_SQL_DATABASE", f"{CONFIGURED_DATABASE}{TEST_DATABASE_SUFFIX}"
)

if (
    not TEST_DATABASE.lower().endswith(TEST_DATABASE_SUFFIX)
    or TEST_DATABASE.lower() == CONFIGURED_DATABASE.lower()
):
    pytest.exit(
        f"Refusing to run: the SQL tests delete rows, and {TEST_DATABASE!r} is not a "
        f"separate database ending in {TEST_DATABASE_SUFFIX!r}. "
        "Check SAFETYNET_TEST_SQL_DATABASE.",
        returncode=2,
    )

os.environ["SAFETYNET_SQL_DATABASE"] = TEST_DATABASE
config.SQL_DATABASE = TEST_DATABASE

from src.data import sql_store  # noqa: E402  (must follow the swap above)
from src.engine import model_cache  # noqa: E402

if sql_store.DEFAULT_DATABASE != TEST_DATABASE:
    pytest.exit("Refusing to run: sql_store was imported before the test database was set.", 2)

# Fitted models go to a throwaway folder, not the app's models/.
_MODEL_DIR = tempfile.TemporaryDirectory(prefix="safetynet_test_models_")
model_cache.DEFAULT_CACHE_DIR = Path(_MODEL_DIR.name)


def _prepare_test_database() -> None:
    """Create the test database if a server is up; otherwise SQL tests skip."""
    if not sql_store._SQL_DEPS_AVAILABLE:
        return
    from sqlalchemy.exc import SQLAlchemyError

    try:
        sql_store.ensure_database()
        engine = sql_store.build_engine()
        try:
            sql_store.ensure_core_schema(engine)
        finally:
            engine.dispose()
    except (sql_store.pyodbc.Error, SQLAlchemyError) as exc:
        logger.warning("Test database unavailable, SQL tests will skip: %s", exc)


_prepare_test_database()
