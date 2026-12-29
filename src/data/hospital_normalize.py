"""Turn a hospital's own dates, lab names, units and unit moves into what the watcher reads.

Labs and transfers are stored as the hospital sent them and interpreted here when
they are read for scoring. Extracts arrive in pieces, so a patient's previous unit
may be in an earlier upload, and changing stored rows would make a repeat upload
look like new events.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, replace
from datetime import datetime, timedelta
from typing import Dict, Iterable, List, Optional, Tuple

from src.domain.models import PatientCase, PatientEvent
from src.engine.watcher import ESCALATION_UNIT_TOKENS, LAB_RULES

# ------------------------------------------------------------------------- dates

_NUMERIC_DATE = re.compile(r"^(\d{1,2})[/-](\d{1,2})[/-](\d{4}|\d{2})(?=\D|$)")
_TIME_FORMATS = ("", " %H:%M", " %H:%M:%S", " %H:%M:%S.%f", " %I:%M %p", " %I:%M:%S %p")
_NAMED_MONTH_DATES = ("%d-%b-%Y", "%d-%b-%y", "%d %b %Y", "%b %d %Y", "%b %d, %Y")
_COMPACT_FORMATS = ("%Y%m%d%H%M%S", "%Y%m%d%H%M")


@dataclass(frozen=True)
class DateOrder:
    """Whether 3/4/2026 means March 4 or April 3 in one upload."""

    day_first: bool = False
    ambiguous: bool = False


def detect_date_order(values: Iterable[str]) -> DateOrder:
    """Work out the order from dates that only make sense one way.

    Pass every time in the upload: one system wrote it, so one date settles the rest.
    """
    first_over_12 = second_over_12 = seen = False
    for value in values:
        match = _NUMERIC_DATE.match(str(value).strip())
        if match is None:
            continue
        seen = True
        first_over_12 = first_over_12 or int(match.group(1)) > 12
        second_over_12 = second_over_12 or int(match.group(2)) > 12
    if first_over_12 and second_over_12:
        raise ValueError(
            "This upload mixes day-first and month-first dates. "
            "Export the times as YYYY-MM-DD HH:MM and try again."
        )
    return DateOrder(day_first=first_over_12, ambiguous=seen and not (first_over_12 or second_over_12))


def parse_time(value: str, order: DateOrder = DateOrder()) -> Optional[str]:
    """Return an ISO local time, or None if blank. Raises ValueError if unreadable."""
    text = " ".join(str(value).split())
    if not text:
        return None

    numeric = _NUMERIC_DATE.match(text)
    if numeric is None:
        try:
            # Hospital times are local wall-clock times; an offset would stop them
            # sorting against rows that lack one.
            return datetime.fromisoformat(text.replace("Z", "")).replace(tzinfo=None).isoformat()
        except ValueError:
            pass
        candidates = [day + clock for day in _NAMED_MONTH_DATES for clock in _TIME_FORMATS]
        candidates.extend(_COMPACT_FORMATS)
    else:
        first, second, year = numeric.groups()
        text = f"{first}/{second}/{year}{text[numeric.end():]}"
        day = "%d/%m/" if order.day_first else "%m/%d/"
        day += "%Y" if len(year) == 4 else "%y"
        candidates = [day + clock for clock in _TIME_FORMATS]

    for candidate in candidates:
        try:
            return datetime.strptime(text, candidate).isoformat()
        except ValueError:
            continue
    raise ValueError(f"Could not read the date {value!r}.")


# --------------------------------------------------------------------- lab names

# Words that say how or where a sample was taken without changing the test. Urine,
# CSF, A1c, ratio and so on are deliberately absent: those are different tests.
_SAMPLE_WORDS = frozenset(
    "serum plasma serpl ser plas blood bld venous arterial whole level lvl quant poc "
    "mass moles volume vol in or fasting random".split()
)

_LAB_ALIASES: Dict[str, Tuple[str, ...]] = {
    "Hemoglobin": ("hemoglobin", "haemoglobin", "hgb", "hb"),
    "Platelets": ("platelets", "platelet", "platelet count", "plt"),
    "Glucose": ("glucose",),
    "Creatinine": ("creatinine", "creat", "cr", "scr"),
    "Potassium": ("potassium", "k"),
    "Lactate": ("lactate", "lactic acid"),
    "INR": ("inr", "inr pt", "international normalized ratio"),
    "Troponin": (
        "troponin",
        "troponin i",
        "troponin t",
        "hs troponin",
        "hs troponin i",
        "hs troponin t",
        "troponin i hs",
        "troponin t hs",
        "troponin i high sensitivity",
        "troponin t high sensitivity",
        "high sensitivity troponin i",
        "high sensitivity troponin t",
    ),
    "WBC": ("wbc", "wbc count", "white blood cell", "white blood cells", "white blood cell count", "leukocytes"),
    "Bilirubin": ("bilirubin", "bilirubin total", "total bilirubin", "tbili"),
    "ALT": (
        "alt",
        "sgpt",
        "alt sgpt",
        "alanine aminotransferase",
        "alanine aminotransferase alt",
        "alanine transaminase",
    ),
}
_ALIAS_TO_LAB = {alias: lab for lab, aliases in _LAB_ALIASES.items() for alias in aliases}


def canonical_lab(name: str) -> Optional[str]:
    """The scored lab this name refers to, or None if there is no rule for it."""
    words = re.findall(r"[a-z0-9]+", str(name).lower())
    lab = _ALIAS_TO_LAB.get(" ".join(words))
    if lab is None:
        lab = _ALIAS_TO_LAB.get(" ".join(w for w in words if w not in _SAMPLE_WORDS))
        # Free hemoglobin in plasma is a different test, normally near zero.
        if lab == "Hemoglobin" and {"serum", "plasma", "serpl", "ser", "plas"} & set(words):
            return None
    return lab


# --------------------------------------------------------------------- lab units

_CELL_COUNT_UNITS = {
    **dict.fromkeys(
        ("k/ul", "10^3/ul", "10^9/l", "k/mm3", "10^3/mm3", "k/cumm", "thou/ul", "thousand/ul", "g/l"), 1.0
    ),
    **dict.fromkeys(("/ul", "cells/ul", "/mm3", "cells/mm3", "/cumm"), 0.001),
}

# Multiply a result by the factor to reach the unit LAB_RULES is written in, which
# is the first one listed.
_UNIT_FACTORS: Dict[str, Tuple[str, Dict[str, float]]] = {
    "Hemoglobin": ("g/dL", {"g/dl": 1.0, "g/l": 0.1, "mmol/l": 1.611}),
    "Platelets": ("K/uL", _CELL_COUNT_UNITS),
    "Glucose": ("mg/dL", {"mg/dl": 1.0, "mmol/l": 18.016}),
    "Creatinine": ("mg/dL", {"mg/dl": 1.0, "umol/l": 1 / 88.42, "mmol/l": 1000 / 88.42}),
    "Potassium": ("mmol/L", {"mmol/l": 1.0, "meq/l": 1.0}),
    "Lactate": ("mmol/L", {"mmol/l": 1.0, "meq/l": 1.0, "mg/dl": 1 / 9.008}),
    "INR": ("ratio", {"ratio": 1.0, "inr": 1.0, "1": 1.0}),
    "Troponin": ("ng/mL", {"ng/ml": 1.0, "ug/l": 1.0, "ng/l": 0.001, "pg/ml": 0.001}),
    "WBC": ("K/uL", _CELL_COUNT_UNITS),
    "Bilirubin": ("mg/dL", {"mg/dl": 1.0, "umol/l": 1 / 17.1}),
    "ALT": ("U/L", {"u/l": 1.0, "iu/l": 1.0, "units/l": 1.0}),
}

_RESULT = re.compile(
    r"^(?P<bound>[<>]=?)?\s*"
    r"(?P<number>[1-9]\d{0,2}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?|\.\d+)(?![\d,.])"
    r"(?:\s*(?:HH|LL|H|L|\*)(?=\s|$))?"
    r"\s*(?P<unit>.*)$"
)


def _unit_key(unit: str) -> str:
    key = "".join(unit.lower().split())
    key = key.replace("µ", "u").replace("μ", "u").replace("×", "x")
    key = key.replace("mcmol", "umol").replace("mcg", "ug").replace("mcl", "ul")
    return re.sub(r"^x?10[\^*e]?([39])/", r"10^\1/", key)


@dataclass(frozen=True)
class LabReading:
    """One lab result as the watcher should see it."""

    name: str
    details: str
    # ok, no_rule, no_unit, unknown_unit, unreadable
    status: str
    unit: str = ""


def read_lab(name: str, details: str) -> LabReading:
    """Express a result in the unit its rule expects.

    A result we cannot interpret gets text in front of the number, so the watcher
    leaves it unscored while a reviewer can still see it.
    """
    lab = canonical_lab(name)
    if lab is None:
        return LabReading(name, details, "no_rule")
    match = _RESULT.match(details.strip())
    if match is None:
        return LabReading(lab, f"Unreadable result: {details}", "unreadable")

    bound = match.group("bound") or ""
    unit = match.group("unit").strip()
    canonical_unit, factors = _UNIT_FACTORS[lab]
    factor = factors.get(_unit_key(unit)) if unit else 1.0
    if factor is None:
        return LabReading(lab, f"Unit not recognized: {details}", "unknown_unit", unit)

    # "<0.1" cannot show a value is too high, nor ">500" that it is too low.
    direction = LAB_RULES[lab.lower()][0]
    if bound and (bound[0] == "<") != (direction == "low"):
        return LabReading(lab, f"Limit only: {details}", "ok", unit)

    status = "ok" if unit or lab == "INR" else "no_unit"
    if factor == 1.0 and details.split()[0] == match.group("number") and "," not in match.group("number"):
        return LabReading(lab, details, status, canonical_unit)
    value = float(match.group("number").replace(",", "")) * factor
    return LabReading(lab, f"{value:.4g} {canonical_unit} (reported as {details})", status, canonical_unit)


# --------------------------------------------------------------------- ICU moves

_STEPDOWN_TOKENS = ("step-down", "stepdown", "neuro intermediate")

# Places a patient passes through on the expected way into intensive care.
_EXPECTED_ROUTE_WORDS = frozenset(
    "ed er emergency or operating pacu recovery perioperative cath procedural".split()
)

# With no earlier unit on record, an ICU arrival this soon after admission is taken
# as a direct admission. Later than that, the earlier unit is simply missing.
DIRECT_ADMISSION_WINDOW = timedelta(hours=6)


def _care_level(unit: str) -> int:
    """0 ward, 1 step-down, 2 intensive care."""
    text = unit.lower()
    if any(token in text for token in _STEPDOWN_TOKENS):
        return 1
    return 2 if any(token in text for token in ESCALATION_UNIT_TOKENS) else 0


def _describe_move(unit: str, previous: Optional[str], since_admission: Optional[timedelta]) -> str:
    """Wording the watcher reads: "Planned" is not a red flag, "Unplanned" is.

    Extracts do not say whether a move was planned, so this is inferred from where
    the patient came from, as the MIMIC loader does.
    """
    if previous is None:
        if since_admission is not None and since_admission <= DIRECT_ADMISSION_WINDOW:
            return "Planned or direct admission to a higher level of care."
        return "Unplanned escalation to a higher level of care; earlier unit not in the extract."
    if _care_level(previous) >= _care_level(unit):
        return f"Planned or lateral move from {previous}."
    if _EXPECTED_ROUTE_WORDS & set(re.findall(r"[a-z]+", previous.lower())):
        return f"Planned or direct admission to a higher level of care from {previous}."
    return f"Unplanned escalation to a higher level of care from {previous}."


# ------------------------------------------------------------------------- cases


def prepare_for_scoring(case: PatientCase) -> PatientCase:
    """Return a copy of a stored hospital stay with labs and ICU moves interpreted."""
    events: List[PatientEvent] = []
    admitted: Optional[datetime] = None
    previous_unit: Optional[str] = None
    for event in case.sorted_events():
        if event.event_type == "admission" and admitted is None:
            admitted = event.when
        elif event.event_type == "lab":
            reading = read_lab(event.value, event.details or "")
            event = replace(event, value=reading.name, details=reading.details)
        elif event.event_type == "transfer":
            unit = event.value
            if _care_level(unit) and not event.details:
                elapsed = event.when - admitted if admitted is not None else None
                event = replace(event, details=_describe_move(unit, previous_unit, elapsed))
            previous_unit = unit
        events.append(event)
    return replace(case, events=events)
