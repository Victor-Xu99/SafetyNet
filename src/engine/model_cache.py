"""Persist a fitted HarmScoringModel so a restart does not retrain.

There is one file per (source, model_type), where source is the list being scored,
not the cohort it trained on: hospital and synthetic share a cohort but use
different features. Each file also carries a fingerprint of everything the fit
depends on, so changed data, features, settings or engine code means a retrain.
"""

from __future__ import annotations

import hashlib
import json
import logging
from pathlib import Path
from typing import Optional, Sequence

import sklearn

from src.domain.models import PatientCase
from src.engine.model import HarmScoringModel

logger = logging.getLogger(__name__)

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CACHE_DIR = REPO_ROOT / "models"
ENGINE_DIR = Path(__file__).resolve().parent


def training_fingerprint(model: HarmScoringModel, cases: Sequence[PatientCase]) -> str:
    """Hash what `model` would learn from `cases`; call it before training.

    Uses extracted features rather than raw events because the synthetic cohort
    is dated relative to today, which moves timestamps but not features.
    """
    X, y = model.build_matrix(cases)
    settings = {
        "features": model.feature_names,
        "shape": X.shape,
        "model_type": model.model_type,
        "threshold": model.threshold,
        "random_state": model.random_state,
        "estimator": model.model.get_params(),
        "extractors": [
            [type(item).__name__, getattr(item, "anchor", None)] for item in model.extractors
        ],
        "sklearn": sklearn.__version__,
    }
    digest = hashlib.sha256(json.dumps(settings, sort_keys=True, default=str).encode("utf-8"))
    digest.update(X.tobytes())
    digest.update(y.tobytes())
    for path in sorted(ENGINE_DIR.glob("*.py")):
        digest.update(path.name.encode("utf-8"))
        digest.update(path.read_bytes())
    return digest.hexdigest()


def cache_path(source: str, model_type: str, directory: Optional[Path] = None) -> Path:
    safe = source.replace("/", "_").replace("\\", "_")
    return (directory or DEFAULT_CACHE_DIR) / f"{safe}_{model_type}.joblib"


def load_cached(
    source: str, model_type: str, fingerprint: str, directory: Optional[Path] = None
) -> Optional[HarmScoringModel]:
    """Return the saved model if it was fit on exactly these inputs, or None."""
    try:
        import joblib
    except ImportError:
        logger.debug("joblib is not installed; skipping model cache.")
        return None

    path = cache_path(source, model_type, directory)
    if not path.exists():
        return None
    try:
        saved = joblib.load(path)
    except Exception as exc:  # noqa: BLE001 — a corrupt file should not crash ranking
        logger.warning("Could not load cached model (%s); will retrain.", exc)
        return None
    if not isinstance(saved, dict) or saved.get("fingerprint") != fingerprint:
        logger.info("Cached model for %s/%s is out of date; will retrain.", source, model_type)
        return None
    logger.info("Loaded cached model for %s/%s from %s", source, model_type, path)
    return saved["model"]


def save_cached(
    source: str,
    model_type: str,
    model: HarmScoringModel,
    fingerprint: str,
    directory: Optional[Path] = None,
) -> Optional[Path]:
    """Write the fitted model. Returns the path, or None if persistence failed."""
    try:
        import joblib
    except ImportError:
        logger.debug("joblib is not installed; skipping model cache.")
        return None

    path = cache_path(source, model_type, directory)
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump({"fingerprint": fingerprint, "model": model}, path)
        logger.info("Saved model for %s/%s to %s", source, model_type, path)
        return path
    except Exception as exc:  # noqa: BLE001
        logger.warning("Could not persist model: %s", exc)
        return None


def invalidate(
    source: Optional[str] = None,
    model_type: Optional[str] = None,
    directory: Optional[Path] = None,
) -> int:
    """Delete cached files. Omit source and model_type to wipe the directory."""
    folder = directory or DEFAULT_CACHE_DIR
    if not folder.exists():
        return 0
    removed = 0
    if source and model_type:
        path = cache_path(source, model_type, folder)
        # .pkl is the format used before fingerprints; it is never loaded now.
        for candidate in (path, path.with_suffix(".pkl")):
            if candidate.exists():
                candidate.unlink()
                removed += 1
        return removed
    for path in list(folder.glob("*.joblib")) + list(folder.glob("*.pkl")):
        path.unlink()
        removed += 1
    return removed
