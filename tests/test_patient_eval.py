import numpy as np
import pytest

from src.data.generator import generate_dataset
from src.engine.model import HarmScoringModel
from src.engine.patient_eval import score_unseen_patients
from src.engine.watcher import StructuredDataWatcher


@pytest.fixture(scope="module")
def cases():
    return generate_dataset(num_cases=200, harm_ratio=0.3, hard_negative_ratio=0.4, seed=11)


@pytest.fixture(scope="module")
def patients(cases):
    return [f"p{index // 2}" for index in range(len(cases))]


@pytest.mark.parametrize("model_type", ["logistic", "tree"])
def test_every_case_is_scored_by_the_model_returned_for_it(cases, patients, model_type):
    model = HarmScoringModel([StructuredDataWatcher()], model_type=model_type)
    result = score_unseen_patients(model, cases, patients)
    assert not np.isnan(result.scores).any()
    for case, score, fold_model in zip(cases, result.scores, result.models):
        assert fold_model.predict_score(case) == pytest.approx(score)


def test_admissions_of_one_patient_share_a_model(cases, patients):
    result = score_unseen_patients(HarmScoringModel([StructuredDataWatcher()]), cases, patients)
    for first in range(0, len(cases), 2):
        assert result.models[first] is result.models[first + 1]


def test_no_patient_is_scored_by_a_model_trained_on_them(cases, patients, monkeypatch):
    """Record the rows each fold is fitted on, by giving every row a unique value."""
    model = HarmScoringModel([StructuredDataWatcher()])
    X, y = model.build_matrix(cases)
    X = np.column_stack([np.arange(len(cases)), X])
    monkeypatch.setattr(HarmScoringModel, "build_matrix", lambda self, _cases: (X, y))
    fitted_on = {}
    original_fit = type(model.model).fit

    def recording_fit(self, rows, labels, *args, **kwargs):
        fitted_on[id(self)] = {patients[int(row[0])] for row in rows}
        return original_fit(self, rows, labels, *args, **kwargs)

    monkeypatch.setattr(type(model.model), "fit", recording_fit)
    result = score_unseen_patients(model, cases, patients)
    for patient, fold_model in zip(patients, result.models):
        assert patient not in fitted_on[id(fold_model.model)]


def test_model_passed_in_is_not_changed(cases, patients):
    model = HarmScoringModel([StructuredDataWatcher()])
    model.train(cases)
    before = model.get_feature_weights()
    score_unseen_patients(model, cases, patients)
    assert model.get_feature_weights() == before


def test_mismatched_patients_are_rejected(cases, patients):
    with pytest.raises(ValueError, match="one patient per case"):
        score_unseen_patients(HarmScoringModel([StructuredDataWatcher()]), cases, patients[:-1])


def test_too_few_patients_are_rejected(cases):
    with pytest.raises(ValueError, match="at least 5 patients"):
        score_unseen_patients(HarmScoringModel([StructuredDataWatcher()]), cases, ["p"] * len(cases))
