"""Run the pipeline against real MIMIC-IV demo admissions.

Reports what the dataset can support before reporting any model numbers, because
a trigger that cannot fire is more important to know about than one that does.
"""

from collections import Counter
from typing import List, Sequence

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score

from src.data.mimic import MIMIC_ROOT_DEFAULT, load_mimic_cases, mimic_available
from src.engine.model import HarmScoringModel
from src.engine.patient_eval import UnseenPatientScores, score_unseen_patients
from src.engine.watcher import FEATURE_DESCRIPTIONS, StructuredDataWatcher

# Results on 100 patients move with how they are dealt into folds.
REPEATS = 20


def _spread(values: Sequence[float]) -> str:
    return f"{np.mean(values):.3f} +/- {np.std(values):.3f}"


def main() -> None:
    if not mimic_available():
        raise SystemExit(f"MIMIC demo not found under {MIMIC_ROOT_DEFAULT}")

    cases = load_mimic_cases()
    positives = sum(c.is_harm_event for c in cases)
    event_total = sum(len(c.events) for c in cases)
    print(f"admissions {len(cases)}   events {event_total}   mean {event_total / len(cases):.0f}/admission")
    print(f"proxy-labeled harm {positives}/{len(cases)} = {positives / len(cases):.1%}")
    print(f"note events: {sum(len(c.events_of_type('note')) for c in cases)} (demo excludes notes)\n")

    watcher = StructuredDataWatcher(anchor="admission")

    print("--- trigger coverage on real data ---")
    fired = Counter()
    for case in cases:
        for name, value in watcher.extract_features(case).items():
            if value > 0:
                fired[name] += 1
    for name in FEATURE_DESCRIPTIONS:
        count = fired.get(name, 0)
        verdict = "NEVER FIRES" if count == 0 else f"{count / len(cases):6.1%}"
        print(f"  {name:36s} {count:4d} admissions  {verdict}")

    print("\n--- lift: how often each trigger coincides with a coded complication ---")
    base = positives / len(cases)
    rows = []
    for name in FEATURE_DESCRIPTIONS:
        with_trigger = [c for c in cases if watcher.extract_features(c).get(name, 0.0) > 0]
        if len(with_trigger) < 5:
            continue
        rate = sum(c.is_harm_event for c in with_trigger) / len(with_trigger)
        rows.append((rate / base, rate, len(with_trigger), name))
    for lift, rate, n, name in sorted(rows, reverse=True):
        print(f"  {name:36s} n={n:4d}  harm rate {rate:5.1%}  lift {lift:4.2f}x  (base {base:.1%})")

    # One person can have several admissions, so evaluation is split by person.
    patients = [case.patient_id.split("-")[0] for case in cases]
    labels = np.array([case.is_harm_event for case in cases])

    print("\n--- structured-only model trained on the ICD proxy label ---")
    print(
        f"Every admission is scored by a model that never saw that patient "
        f"({len(set(patients))} patients, 5 folds)."
    )
    print(f"Figures are mean +/- sd over {REPEATS} random fold assignments.")
    logistic_runs: List[UnseenPatientScores] = []
    for model_type in ("logistic", "tree"):
        model = HarmScoringModel([watcher], model_type=model_type, threshold=0.4, random_state=3)
        runs = [score_unseen_patients(model, cases, patients, seed=seed) for seed in range(REPEATS)]
        flagged = [run.scores >= model.threshold for run in runs]
        print(f"\n{model_type}")
        print(f"  ROC AUC   {_spread([roc_auc_score(labels, run.scores) for run in runs])}")
        pr_auc = _spread([average_precision_score(labels, run.scores) for run in runs])
        print(f"  PR AUC    {pr_auc}   (chance = {base:.3f})")
        print(f"  at threshold {model.threshold:.2f}:")
        print(f"    recall     {_spread([labels[f].sum() / labels.sum() for f in flagged])}")
        print(f"    precision  {_spread([labels[f].mean() for f in flagged])}")
        if model_type == "logistic":
            logistic_runs = runs
            model.train(cases)
            print("  learned weights (one fit, for reading the model, not for judging it):")
            for row in model.feature_table():
                print(f"    {row['feature']:36s} {row['log_odds_weight']:+.3f}")

    print("\n--- top of the review queue (logistic, first fold assignment) ---")
    first = logistic_runs[0]
    for index in np.argsort(-first.scores, kind="stable")[:5]:
        case = cases[index]
        print(f"\n  {case.patient_id}  score {first.scores[index]:.2f}  coded complication={case.is_harm_event}")
        for contribution in first.models[index].get_evidence(case)[:4]:
            print(f"      {contribution.feature:34s} {contribution.contribution:+.2f}")
        for note in watcher.explain(case)[:4]:
            print(f"      trigger: {note}")

    print("\n--- precision at review capacity (logistic, unseen patients) ---")
    for k in (10, 25, 50, 100):
        caught = np.array(
            [labels[np.argsort(-run.scores, kind="stable")[:k]].sum() for run in logistic_runs]
        )
        print(
            f"  reviewing top {k:3d}: precision {caught.mean() / k:5.1%} +/- {caught.std() / k:.1%}, "
            f"catches {caught.mean():4.1f}/{labels.sum()} coded complications (chance {k * base:.1f})"
        )


if __name__ == "__main__":
    main()
