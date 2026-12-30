"""Score every case with a model that never saw that patient.

`HarmScoringModel.train` splits by admission, which is fine when each case is a
different person. Where one person has several admissions, that person can land on
both sides of the split, and ranking the whole cohort with the fitted model also
scores the cases it learned from. Both make the numbers look better than they are.

Here the folds are split by patient, and each case is scored only by the model
whose training folds exclude every admission of that patient.
"""

from copy import copy
from dataclasses import dataclass
from typing import List, Sequence

import numpy as np
from sklearn.base import clone
from sklearn.model_selection import StratifiedGroupKFold

from src.domain.models import PatientCase
from src.engine.model import HarmScoringModel


@dataclass
class UnseenPatientScores:
    """One score per case, in the order given, and the model that produced it."""

    scores: np.ndarray
    models: List[HarmScoringModel]


def score_unseen_patients(
    model: HarmScoringModel,
    cases: Sequence[PatientCase],
    patients: Sequence[str],
    folds: int = 5,
    seed: int = 0,
) -> UnseenPatientScores:
    """Cross-fit `model`'s configuration by patient. `model` itself is not changed.

    `patients` names the person behind each case, in the same order as `cases`.
    """
    if len(patients) != len(cases):
        raise ValueError("Need exactly one patient per case.")
    groups = np.asarray(patients)
    template = copy(model)
    template.feature_names = list(model.feature_names)
    X, y = template.build_matrix(cases)
    for label in (0, 1):
        if len(set(groups[y == label])) < folds:
            raise ValueError(f"Need at least {folds} patients with and without the label.")

    scores = np.full(len(cases), np.nan)
    models: List[HarmScoringModel] = [template] * len(cases)
    splitter = StratifiedGroupKFold(n_splits=folds, shuffle=True, random_state=seed)
    for train, test in splitter.split(X, y, groups):
        fold_model = copy(template)
        fold_model.model = clone(template.model).fit(X[train], y[train])
        fold_model.is_trained = True
        fold_model.report = None
        scores[test] = fold_model.model.predict_proba(X[test])[:, 1]
        for index in test:
            models[index] = fold_model
    return UnseenPatientScores(scores=scores, models=models)
