"""Hospital CSV ingest: stays, labs, meds, transfers.

Rows are appended to SafetyNet SQL. Ranking is not done here — that waits until
a stay's discharged column is filled in.
"""

from __future__ import annotations

import hashlib
from collections import Counter
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from src.data.hospital_adapt import load_mapped_tables, normalize_name
from src.data.hospital_normalize import (
    DateOrder,
    detect_date_order,
    parse_time,
    prepare_for_scoring,
    read_lab,
)
from src.domain.models import PatientCase, PatientEvent

HOSPITAL_SOURCE = "hospital"
EXTRACT_FILES = ("stays.csv", "labs.csv", "meds.csv", "transfers.csv")

STAY_COLUMNS = ("encounter_id", "age", "sex", "admitted", "discharged")
LAB_COLUMNS = ("encounter_id", "time", "name", "value", "units")
MED_COLUMNS = ("encounter_id", "time", "name")
TRANSFER_COLUMNS = ("encounter_id", "time", "to_unit")


def _event_id(event_type: str, timestamp: str, value: str, details: str) -> str:
    raw = f"{event_type}|{timestamp}|{value}|{details}"
    return hashlib.sha1(raw.encode("utf-8")).hexdigest()[:16]


def _event(event_type: str, timestamp: str, value: str, details: str = "") -> PatientEvent:
    return PatientEvent(
        event_id=_event_id(event_type, timestamp, value, details),
        event_type=event_type,
        timestamp=timestamp,
        value=value,
        details=details,
    )


def _age(value: str) -> int:
    text = str(value).strip()
    if not text:
        return 0
    try:
        return int(float(text))
    except ValueError:
        return 0


class _ImportNotes:
    """Counts what an import could not use, so nothing is dropped silently."""

    def __init__(self) -> None:
        self._counts: Counter[str] = Counter()

    def add(self, message: str) -> None:
        self._counts[message] += 1

    def as_list(self) -> List[str]:
        return [f"{message} ({count})" for message, count in self._counts.items()]


def _row_time(value: str, order: DateOrder, problem: str, notes: _ImportNotes) -> Optional[str]:
    """Parse one time, noting `problem` if it is blank or unreadable."""
    try:
        when = parse_time(value, order)
    except ValueError:
        when = None
    if when is None:
        notes.add(problem)
    return when


def _note_lab(name: str, details: str, notes: _ImportNotes) -> None:
    reading = read_lab(name, details)
    if reading.status == "no_rule":
        notes.add(f"Lab stored but not scored, no rule for it: {name}")
    elif reading.status == "unknown_unit":
        notes.add(f"{reading.name} result not scored, unit not recognized: {reading.unit}")
    elif reading.status == "unreadable":
        notes.add(f"{reading.name} result not scored, value is not a number")
    elif reading.status == "no_unit":
        notes.add(f"{reading.name} result had no unit, read as {reading.unit}")


def load_extract_dir(directory: Path) -> Tuple[List[PatientCase], Dict[str, object]]:
    """Build cases from a folder of tables. Filenames and headers may vary.

    Rows that cannot be used are skipped and listed under `warnings` in the report.
    """
    tables, report = load_mapped_tables(Path(directory))
    stays, labs, meds, transfers = tables["stays"], tables["labs"], tables["meds"], tables["transfers"]

    notes = _ImportNotes()
    order = detect_date_order(
        value
        for column in (stays.admitted, stays.discharged, labs.time, meds.time, transfers.time)
        for value in column
    )

    cases: Dict[str, PatientCase] = {}
    for row in stays.itertuples(index=False):
        admitted = _row_time(row.admitted, order, "Stay skipped, no readable admission time", notes)
        if admitted is None:
            continue
        discharged = None
        if str(row.discharged).strip():
            discharged = _row_time(
                row.discharged,
                order,
                "Stay kept as still in hospital, discharge time not readable",
                notes,
            )
        case = PatientCase(
            patient_id=str(row.encounter_id).strip(),
            age=_age(row.age),
            gender=str(row.sex).strip(),
            events=[_event("admission", admitted, "Inpatient admission", "")],
            is_harm_event=False,
            scenario="hospital",
            label_source="hospital",
            discharged_at=discharged,
        )
        cases[case.patient_id] = case
    if not cases:
        raise ValueError("No stay has a readable admission time, so nothing was imported.")

    def usable(row, kind: str) -> Tuple[Optional[PatientCase], Optional[str]]:
        case = cases.get(str(row.encounter_id).strip())
        if case is None:
            notes.add(f"{kind} row skipped, its stay is not in the stays file")
            return None, None
        return case, _row_time(row.time, order, f"{kind} row skipped, no readable time", notes)

    for row in labs.itertuples(index=False):
        case, when = usable(row, "Lab")
        if case is None or when is None:
            continue
        details = f"{str(row.value).strip()} {str(row.units).strip()}".strip()
        name = normalize_name(row.name)
        _note_lab(name, details, notes)
        case.events.append(_event("lab", when, name, details))

    for row in meds.itertuples(index=False):
        case, when = usable(row, "Medication")
        if case is not None and when is not None:
            case.events.append(_event("medication", when, normalize_name(row.name), ""))

    for row in transfers.itertuples(index=False):
        case, when = usable(row, "Transfer")
        if case is not None and when is not None:
            case.events.append(_event("transfer", when, str(row.to_unit).strip(), ""))

    warnings = notes.as_list()
    if order.ambiguous:
        warnings.insert(0, "Dates like 3/4/2026 were read as month/day/year")
    report["warnings"] = warnings
    return list(cases.values()), report


def read_hospital_cases(engine=None) -> List[PatientCase]:
    """Stored hospital stays, ready for the watcher. Use this rather than read_cases."""
    from src.data.sql_store import read_cases

    return [prepare_for_scoring(case) for case in read_cases(HOSPITAL_SOURCE, engine=engine)]


def ingest_extract(
    directory: Path,
    engine=None,
) -> Dict[str, object]:
    """Upsert stays and append new events. Returns census plus newly discharged ids."""
    from src.data.sql_store import append_events, discharged_unscored_ids, stay_census, upsert_stays

    source = HOSPITAL_SOURCE
    cases, mapping = load_extract_dir(directory)
    upsert_stays(cases, source, engine=engine)
    appended = append_events(cases, source, engine=engine)
    census = stay_census(source, engine=engine)
    pending = discharged_unscored_ids(source, engine=engine)
    return {
        "source": source,
        "stays_upserted": len(cases),
        "events_appended": appended,
        **census,
        "ready_to_rank": pending,
        "mapping": mapping,
    }


def rank_discharged(engine=None, model_type: str = "logistic") -> Dict[str, object]:
    """Score hospital stays that have a discharge time and no score yet."""
    from src.data.sql_store import (
        CaseScore,
        FeatureContribution,
        discharged_unscored_ids,
        write_scores,
    )
    from src.service import trained_model

    source = "hospital"
    pending_ids = set(discharged_unscored_ids(source, engine=engine))
    if not pending_ids:
        return {"scored": 0, "case_ids": []}

    hospital_cases = [case for case in read_hospital_cases(engine) if case.patient_id in pending_ids]
    model = trained_model("hospital", model_type)

    scores = []
    for case in hospital_cases:
        evidence = model.get_evidence(case)
        scores.append(
            CaseScore(
                source_case_id=case.patient_id,
                score=float(model.predict_score(case)),
                contributions=[
                    FeatureContribution(
                        feature=item.feature,
                        value=item.value,
                        weight=item.weight,
                        contribution=item.contribution,
                    )
                    for item in evidence
                ],
            )
        )
    write_scores(scores, source, model_type, engine=engine)
    return {
        "scored": len(scores),
        "case_ids": [item.source_case_id for item in scores],
        "scores": {item.source_case_id: item.score for item in scores},
    }


def write_extract_dir(folder: Path, files: Dict[str, bytes]) -> Path:
    """Write the four named CSVs into folder. Keys must be stays.csv, labs.csv, ..."""
    missing = [name for name in EXTRACT_FILES if name not in files or not files[name]]
    if missing:
        raise ValueError(f"Upload is missing: {', '.join(missing)}")
    folder.mkdir(parents=True, exist_ok=True)
    for name in EXTRACT_FILES:
        (folder / name).write_bytes(files[name])
    return folder


def ingest_and_rank(directory: Path, engine=None, model_type: str = "logistic") -> Dict[str, object]:
    ingest = ingest_extract(directory, engine=engine)
    ranked = rank_discharged(engine=engine, model_type=model_type)
    return {**ingest, "ranked": ranked}
