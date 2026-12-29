from pathlib import Path
from typing import Tuple

import joblib
import pytest

from src.data.generator import generate_dataset
from src.engine.model import HarmScoringModel
from src.engine.model_cache import invalidate, load_cached, save_cached, training_fingerprint
from src.engine.watcher import StructuredDataWatcher
from src.domain.models import PatientCase
from src import service


def _tiny_model() -> Tuple[HarmScoringModel, PatientCase]:
    cases = generate_dataset(num_cases=40, harm_ratio=0.3, hard_negative_ratio=0.2, seed=3)
    model = HarmScoringModel([StructuredDataWatcher()], model_type="logistic", threshold=0.4)
    model.train(cases)
    return model, cases[0]


def test_round_trip_preserves_score(tmp_path: Path) -> None:
    model, case = _tiny_model()
    before = model.predict_score(case)
    saved = save_cached("safetyhops", "logistic", model, "fp", directory=tmp_path)
    assert saved is not None
    loaded = load_cached("safetyhops", "logistic", "fp", directory=tmp_path)
    assert loaded is not None
    assert loaded.predict_score(case) == before


def test_missing_file_returns_none(tmp_path: Path) -> None:
    assert load_cached("safetyhops", "tree", "fp", directory=tmp_path) is None


def test_invalidate_removes_one_file(tmp_path: Path) -> None:
    model, _case = _tiny_model()
    save_cached("safetyhops", "logistic", model, "fp", directory=tmp_path)
    save_cached("safetyhops", "tree", model, "fp", directory=tmp_path)
    removed = invalidate("safetyhops", "logistic", directory=tmp_path)
    assert removed == 1
    assert load_cached("safetyhops", "logistic", "fp", directory=tmp_path) is None
    assert load_cached("safetyhops", "tree", "fp", directory=tmp_path) is not None


def test_changed_inputs_are_a_miss(tmp_path: Path) -> None:
    model, _case = _tiny_model()
    save_cached("safetyhops", "logistic", model, "old", directory=tmp_path)
    assert load_cached("safetyhops", "logistic", "new", directory=tmp_path) is None


def test_file_without_a_fingerprint_is_a_miss(tmp_path: Path) -> None:
    model, _case = _tiny_model()
    joblib.dump(model, tmp_path / "safetyhops_logistic.joblib")
    assert load_cached("safetyhops", "logistic", "fp", directory=tmp_path) is None


def test_fingerprint_tracks_labels_and_features_but_not_the_calendar() -> None:
    def fingerprint(cases, anchor: str = "procedure") -> str:
        return training_fingerprint(HarmScoringModel([StructuredDataWatcher(anchor)]), cases)

    def cohort():
        return generate_dataset(num_cases=40, harm_ratio=0.3, hard_negative_ratio=0.2, seed=3)

    base = fingerprint(cohort())
    assert fingerprint(cohort()) == base  # generated again, so timestamps have moved
    assert fingerprint(cohort(), anchor="admission") != base
    relabeled = cohort()
    relabeled[0].is_harm_event = not relabeled[0].is_harm_event
    assert fingerprint(relabeled) != base


@pytest.mark.parametrize("first, second", [("hospital", "synthetic"), ("synthetic", "hospital")])
def test_hospital_and_synthetic_never_share_a_model(
    first: str, second: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Both train on the synthetic cohort, but only synthetic has notes to read."""
    monkeypatch.setattr("src.engine.model_cache.DEFAULT_CACHE_DIR", tmp_path)
    service.trained_model.cache_clear()
    try:
        service.trained_model(first, "logistic")
        service.trained_model(second, "logistic")
        service.trained_model.cache_clear()  # as after a restart: read back from disk
        monkeypatch.setattr(HarmScoringModel, "train", lambda *a, **k: pytest.fail("retrained"))
        hospital = service.trained_model("hospital", "logistic")
        synthetic = service.trained_model("synthetic", "logistic")
    finally:
        service.trained_model.cache_clear()
    assert [type(e).__name__ for e in hospital.extractors] == ["StructuredDataWatcher"]
    assert hospital.extractors[0].anchor == "admission"
    assert len(synthetic.extractors) == 2
    assert len(synthetic.feature_names) > len(hospital.feature_names)
