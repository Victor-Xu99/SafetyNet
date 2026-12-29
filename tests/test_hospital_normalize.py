"""Hospital dates, lab names, units, ICU moves, and upload cleanup."""

import asyncio
import tempfile
from io import BytesIO
from pathlib import Path
from typing import Dict

import pytest
from fastapi import HTTPException, UploadFile

import api
from src.data.hospital_adapt import unpacked_upload
from src.data.hospital_extract import load_extract_dir
from src.data.hospital_normalize import (
    canonical_lab,
    detect_date_order,
    parse_time,
    prepare_for_scoring,
    read_lab,
)
from src.domain.models import PatientCase, PatientEvent
from src.engine.watcher import LAB_RULES, StructuredDataWatcher

HEADERS = {
    "stays": "encounter_id,age,sex,admitted,discharged",
    "labs": "encounter_id,time,name,value,units",
    "meds": "encounter_id,time,name",
    "transfers": "encounter_id,time,to_unit",
}
STAY = "1,60,F,2026-09-01T08:00,2026-09-05T08:00"


def _extract(folder: Path, **rows: str) -> Path:
    for role, header in HEADERS.items():
        body = rows.get(role, STAY if role == "stays" else "")
        (folder / f"{role}.csv").write_text(f"{header}\n{body}\n", encoding="utf-8")
    return folder


def _features(folder: Path) -> Dict[str, float]:
    cases, _report = load_extract_dir(folder)
    return StructuredDataWatcher(anchor="admission").extract_features(prepare_for_scoring(cases[0]))


def _number(name: str, details: str) -> float:
    reading = read_lab(name, details)
    return PatientEvent("e", "lab", "2026-09-01T08:00:00", reading.name, reading.details).numeric_details


# ------------------------------------------------------------------------- dates


@pytest.mark.parametrize(
    "text",
    [
        "2026-09-01T08:00:00",
        "2026-09-01 08:00",
        "2026-09-01T08:00:00Z",
        "2026-09-01T08:00:00-04:00",
        "9/1/2026 8:00 AM",
        "09/01/2026 08:00",
        "9/1/26 8:00",
        "01-SEP-2026 08:00:00",
        "Sep 1, 2026 8:00 AM",
        "202609010800",
        "20260901080000",
    ],
)
def test_parse_time_reads_common_formats(text):
    assert parse_time(text) == "2026-09-01T08:00:00"


def test_parse_time_blank_is_none_and_nonsense_raises():
    assert parse_time("  ") is None
    with pytest.raises(ValueError):
        parse_time("yesterday")
    with pytest.raises(ValueError):
        parse_time("13/13/2026")


def test_one_clear_date_settles_the_order_for_the_whole_upload():
    order = detect_date_order(["3/4/2026", "25/4/2026"])
    assert parse_time("3/4/2026", order).startswith("2026-04-03")
    order = detect_date_order(["3/4/2026", "4/25/2026"])
    assert parse_time("3/4/2026", order).startswith("2026-03-04")
    assert not order.ambiguous


def test_ambiguous_dates_are_flagged_and_mixed_ones_rejected():
    assert detect_date_order(["3/4/2026"]).ambiguous
    assert not detect_date_order(["2026-03-04"]).ambiguous
    with pytest.raises(ValueError, match="mixes"):
        detect_date_order(["25/4/2026", "4/25/2026"])


def test_day_first_upload_is_read_day_first_in_every_file(tmp_path):
    _extract(
        tmp_path,
        stays="1,60,F,03/04/2026 08:00,20/04/2026 08:00",
        meds="1,04/04/2026 09:00,Aspirin",
    )
    cases, report = load_extract_dir(tmp_path)
    assert cases[0].events[0].timestamp == "2026-04-03T08:00:00"
    assert cases[0].events[1].timestamp == "2026-04-04T09:00:00"
    assert report["warnings"] == []


# --------------------------------------------------------------------- lab names


@pytest.mark.parametrize(
    "name, expected",
    [
        ("Potassium Serum", "Potassium"),
        ("K+", "Potassium"),
        ("Potassium [Moles/volume] in Serum or Plasma", "Potassium"),
        ("HGB", "Hemoglobin"),
        ("Hemoglobin [Mass/volume] in Blood", "Hemoglobin"),
        ("Platelet Count", "Platelets"),
        ("Leukocytes [#/volume] in Blood", "WBC"),
        ("Bilirubin, Total", "Bilirubin"),
        ("ALT (SGPT)", "ALT"),
        ("INR(PT)", "INR"),
        ("hs-Troponin T", "Troponin"),
        ("Blood Glucose", "Glucose"),
    ],
)
def test_lab_variants_map_to_the_scored_lab(name, expected):
    assert canonical_lab(name) == expected
    assert expected.lower() in LAB_RULES


@pytest.mark.parametrize(
    "name",
    [
        "Hemoglobin A1c",
        "Hemoglobin, Plasma",
        "Creatinine, Urine",
        "Creatinine Clearance",
        "Glucose, CSF",
        "Bilirubin, Direct",
        "Lactate Dehydrogenase",
        "Digoxin Level",
        "",
    ],
)
def test_different_tests_are_not_mistaken_for_a_scored_lab(name):
    assert canonical_lab(name) is None


# --------------------------------------------------------------------- lab units


@pytest.mark.parametrize(
    "name, details, expected",
    [
        ("Creatinine", "80 umol/L", 0.905),
        ("Creatinine", "80 µmol/L", 0.905),
        ("Creatinine", "80 μmol/L", 0.905),
        ("Hemoglobin", "124 g/L", 12.4),
        ("Glucose", "5.0 mmol/L", 90.08),
        ("Lactate", "36 mg/dL", 3.996),
        ("Troponin", "50 ng/L", 0.05),
        ("Bilirubin", "17.1 umol/L", 1.0),
        ("WBC", "8,200 cells/uL", 8.2),
        ("WBC", "8.2 x10^3/uL", 8.2),
        ("Platelets", "250 10*9/L", 250),
        ("Potassium", "7.2 mEq/L", 7.2),
        ("Potassium", "7.2 H mmol/L", 7.2),
        ("Potassium", "7.2H mmol/L", 7.2),
        ("Lactate", ">15 mmol/L", 15),
        ("Glucose", "<20 mg/dL", 20),
    ],
)
def test_results_are_converted_to_the_rule_unit(name, details, expected):
    assert _number(name, details) == pytest.approx(expected, rel=0.01)


def test_result_already_in_the_rule_unit_is_untouched():
    assert read_lab("Creatinine", "0.9 mg/dL").details == "0.9 mg/dL"


def test_converted_result_keeps_the_original_visible():
    assert "reported as 80 umol/L" in read_lab("Creatinine", "80 umol/L").details


@pytest.mark.parametrize(
    "details, status",
    [("80 furlongs", "unknown_unit"), ("HEMOLYZED", "unreadable"), ("0,9 mg/dL", "unreadable")],
)
def test_uninterpretable_results_are_not_scored(details, status):
    assert read_lab("Creatinine", details).status == status
    assert _number("Creatinine", details) is None


def test_limits_that_prove_nothing_are_not_scored():
    assert _number("Troponin", "<0.1 ng/mL") is None
    assert _number("Glucose", ">500 mg/dL") is None


def test_normal_creatinine_in_si_units_is_not_critical(tmp_path):
    _extract(tmp_path, labs="1,2026-09-01T09:00,Creatinine,80,umol/L")
    features = _features(tmp_path)
    assert features["abnormal_post_treatment_lab"] == 0.0


def test_critical_potassium_under_another_name_is_found(tmp_path):
    _extract(tmp_path, labs="1,2026-09-01T09:00,Potassium Serum,7.2,mmol/L")
    assert _features(tmp_path)["critical_post_treatment_lab"] == 1.0


def test_unit_switch_mid_stay_is_not_a_creatinine_jump(tmp_path):
    _extract(
        tmp_path,
        labs="1,2026-09-01T09:00,Creatinine,0.9,mg/dL\n1,2026-09-02T09:00,Creatinine,80,umol/L",
    )
    assert _features(tmp_path)["creatinine_doubled"] == 0.0


# --------------------------------------------------------------------- ICU moves


@pytest.mark.parametrize(
    "transfers, unplanned, repeat",
    [
        ("1,2026-09-01T08:00,Med/Surg\n1,2026-09-02T08:00,MICU", 1.0, 0.0),
        ("1,2026-09-01T08:00,MICU", 0.0, 0.0),
        ("1,2026-09-03T08:00,MICU", 1.0, 0.0),
        ("1,2026-09-01T08:00,ED Obs\n1,2026-09-02T08:00,MICU", 0.0, 0.0),
        ("1,2026-09-01T08:00,OR\n1,2026-09-01T18:00,SICU", 0.0, 0.0),
        ("1,2026-09-01T08:00,MICU\n1,2026-09-02T08:00,CCU", 0.0, 0.0),
        ("1,2026-09-01T08:00,MICU\n1,2026-09-02T08:00,Stepdown", 0.0, 0.0),
        ("1,2026-09-01T08:00,Stepdown\n1,2026-09-02T08:00,MICU", 1.0, 0.0),
        (
            "1,2026-09-01T08:00,Med/Surg\n1,2026-09-02T08:00,MICU\n"
            "1,2026-09-03T08:00,Med/Surg\n1,2026-09-04T08:00,MICU",
            1.0,
            1.0,
        ),
    ],
    ids=[
        "ward to ICU",
        "direct admission",
        "late with no earlier unit",
        "from ED",
        "from OR",
        "ICU to ICU",
        "ICU down to step-down",
        "step-down up to ICU",
        "bounced back",
    ],
)
def test_icu_moves(tmp_path, transfers, unplanned, repeat):
    features = _features(_extract(tmp_path, transfers=transfers))
    assert features["unplanned_icu_transfer"] == unplanned
    assert features["repeat_icu_escalation"] == repeat


def test_previous_unit_may_come_from_an_earlier_upload():
    """Stored events are in arrival order, so the earlier unit can come last."""
    case = PatientCase(
        patient_id="1",
        age=60,
        gender="F",
        events=[
            PatientEvent("a", "admission", "2026-09-01T08:00:00", "Inpatient admission", ""),
            PatientEvent("c", "transfer", "2026-09-02T08:00:00", "MICU", ""),
            PatientEvent("b", "transfer", "2026-09-01T09:00:00", "Emergency Department", ""),
        ],
    )
    prepared = prepare_for_scoring(case)
    assert StructuredDataWatcher("admission").extract_features(prepared)["unplanned_icu_transfer"] == 0.0
    assert all(event.details == "" for event in case.events), "the stored case must not change"


# ------------------------------------------------------------------------ report


def test_import_reports_everything_it_could_not_use(tmp_path):
    _extract(
        tmp_path,
        stays="1,60,F,2026-09-01T08:00,soon\n2,50,M,unknown,",
        labs=(
            "1,2026-09-01T09:00,Creatinine,1.0,\n"
            "1,2026-09-01T09:00,Creatinine,1.0,furlongs\n"
            "1,2026-09-01T09:00,Digoxin Level,1.0,ng/mL\n"
            "1,never,Creatinine,1.0,mg/dL\n"
            "99,2026-09-01T09:00,Creatinine,1.0,mg/dL"
        ),
    )
    cases, report = load_extract_dir(tmp_path)
    assert [case.patient_id for case in cases] == ["1"]
    assert cases[0].discharged_at is None
    text = "\n".join(report["warnings"])
    for expected in (
        "Stay skipped",
        "discharge time not readable",
        "had no unit, read as mg/dL",
        "unit not recognized: furlongs",
        "no rule for it: Digoxin Level",
        "Lab row skipped, no readable time",
        "not in the stays file",
    ):
        assert expected in text


def test_upload_with_no_usable_stay_is_rejected(tmp_path):
    with pytest.raises(ValueError, match="nothing was imported"):
        load_extract_dir(_extract(tmp_path, stays="1,60,F,unknown,"))


# ----------------------------------------------------------------------- cleanup


@pytest.fixture
def upload_root(tmp_path, monkeypatch):
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
    return tmp_path


def test_uploaded_files_are_deleted_after_use(upload_root):
    with unpacked_upload([("stays.csv", b"x")]) as folder:
        assert (folder / "stays.csv").exists()
    assert list(upload_root.iterdir()) == []


def test_uploaded_files_are_deleted_when_the_upload_is_rejected(upload_root):
    with pytest.raises(ValueError):
        with unpacked_upload([("notes.txt", b"x")]):
            pass
    assert list(upload_root.iterdir()) == []


@pytest.mark.parametrize("fails", [False, True])
def test_upload_endpoint_leaves_no_patient_files(upload_root, monkeypatch, fails):
    seen = []

    def fake_ingest(folder, model_type):
        seen.append((folder / "stays.csv").read_bytes())
        if fails:
            raise RuntimeError("database went away")
        return {"ok": True}

    monkeypatch.setattr(api, "sql_available", lambda: True)
    monkeypatch.setattr(api, "ingest_and_rank", fake_ingest)
    call = api.hospital_upload(
        files=[UploadFile(BytesIO(b"rows"), filename="stays.csv")], rank=True, model_type="logistic"
    )
    if fails:
        with pytest.raises(HTTPException, match="database went away"):
            asyncio.run(call)
    else:
        assert asyncio.run(call) == {"ok": True}
    assert seen == [b"rows"]
    assert list(upload_root.iterdir()) == []
