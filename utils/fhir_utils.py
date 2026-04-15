"""
fhir_utils.py
=============
Utilities for converting FHIR resources into Graphiti episode arguments.

Graphiti's add_episode uses OpenAI (gpt-4o-mini by default) to extract
named entities and infer relationships between them from the episode_body.
We pass each FHIR resource as EpisodeType.json so the LLM receives the
structured JSON and can reason about it fully.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from typing import Any

from graphiti_core.nodes import EpisodeType


# ---------------------------------------------------------------------------
# Timestamp extraction
# ---------------------------------------------------------------------------

def _parse_fhir_datetime(value: str | None) -> datetime | None:
    """Parse a FHIR dateTime / date string to an aware datetime, or return None."""
    if not value:
        return None
    # Try ISO 8601 with offset (e.g. "2013-11-03T15:47:22-03:00")
    for fmt in (
        "%Y-%m-%dT%H:%M:%S%z",
        "%Y-%m-%dT%H:%M:%S.%f%z",
        "%Y-%m-%d",
    ):
        try:
            dt = datetime.strptime(value[:25], fmt)
            if dt.tzinfo is None:
                dt = dt.replace(tzinfo=timezone.utc)
            return dt
        except ValueError:
            continue
    return None


def get_reference_time(resource: dict[str, Any]) -> datetime:
    """
    Extract the most semantically appropriate timestamp for a FHIR resource.
    Falls back to UTC now if no timestamp is found.
    """
    rt = resource.get("resourceType", "")

    candidates: list[str | None] = []

    if rt == "Patient":
        candidates = [resource.get("birthDate")]
    elif rt == "Condition":
        candidates = [resource.get("recordedDate"), resource.get("onsetDateTime")]
    elif rt == "Encounter":
        period = resource.get("period", {})
        candidates = [period.get("start")]
    elif rt == "Observation":
        candidates = [
            resource.get("effectiveDateTime"),
            resource.get("effectivePeriod", {}).get("start"),
            resource.get("issued"),
        ]
    elif rt == "MedicationRequest":
        candidates = [resource.get("authoredOn")]
    elif rt == "Procedure":
        candidates = [
            resource.get("performedDateTime"),
            resource.get("performedPeriod", {}).get("start"),
        ]
    elif rt == "DiagnosticReport":
        candidates = [
            resource.get("effectiveDateTime"),
            resource.get("effectivePeriod", {}).get("start"),
            resource.get("issued"),
        ]
    elif rt == "Immunization":
        candidates = [resource.get("occurrenceDateTime")]
    elif rt == "AllergyIntolerance":
        candidates = [resource.get("recordedDate"), resource.get("onsetDateTime")]
    elif rt == "ServiceRequest":
        candidates = [resource.get("authoredOn")]
    elif rt == "Device":
        candidates = [resource.get("manufactureDate")]
    elif rt == "Specimen":
        candidates = [resource.get("collection", {}).get("collectedDateTime")]
    elif rt == "EpisodeOfCare":
        candidates = [resource.get("period", {}).get("start")]
    elif rt == "DocumentReference":
        candidates = [resource.get("date")]
    elif rt in ("Organization", "Practitioner", "PractitionerRole", "Location"):
        candidates = []  # static master data — use now()

    for raw in candidates:
        dt = _parse_fhir_datetime(raw)
        if dt:
            return dt

    return datetime.now(timezone.utc)


# ---------------------------------------------------------------------------
# Episode argument builder
# ---------------------------------------------------------------------------

def resource_to_episode_args(resource: dict[str, Any]) -> dict[str, Any]:
    """
    Convert a FHIR resource dict into keyword arguments for graphiti.add_episode().

    Usage:
        await graphiti_client.add_episode(**resource_to_episode_args(resource))
    """
    resource_type = resource.get("resourceType", "Unknown")
    resource_id = resource.get("id", "unknown")
    episode_name = f"{resource_type}/{resource_id}"

    return {
        "name": episode_name,
        "episode_body": json.dumps(resource, ensure_ascii=False),
        "source": EpisodeType.json,
        "source_description": (
            f"FHIR {resource_type} resource — Synthea 100-patient bulk dataset"
        ),
        "reference_time": get_reference_time(resource),
    }


# ---------------------------------------------------------------------------
# Human-readable summary (optional, for debugging)
# ---------------------------------------------------------------------------

def fhir_to_human_readable(resource: dict[str, Any]) -> str:
    """
    Produce a short human-readable summary of a FHIR resource.
    Useful for logging and debugging.
    """
    rt = resource.get("resourceType", "Unknown")
    rid = resource.get("id", "")

    if rt == "Patient":
        names = resource.get("name", [{}])
        official = next((n for n in names if n.get("use") == "official"), names[0] if names else {})
        given = " ".join(official.get("given", []))
        family = official.get("family", "")
        dob = resource.get("birthDate", "unknown DOB")
        gender = resource.get("gender", "unknown")
        return f"Patient {given} {family} ({gender}, DOB {dob}) id={rid}"

    if rt == "Condition":
        code_text = resource.get("code", {}).get("text", "unknown condition")
        status = resource.get("clinicalStatus", {}).get("coding", [{}])[0].get("code", "")
        subject = resource.get("subject", {}).get("reference", "")
        return f"Condition '{code_text}' [{status}] for {subject} id={rid}"

    if rt == "Encounter":
        enc_type = (resource.get("type") or [{}])[0].get("text", "encounter")
        period = resource.get("period", {})
        start = period.get("start", "?")
        subject = resource.get("subject", {}).get("reference", "")
        return f"Encounter '{enc_type}' on {start} for {subject} id={rid}"

    if rt == "Observation":
        code_text = resource.get("code", {}).get("text", "observation")
        value = resource.get("valueQuantity", resource.get("valueString", ""))
        subject = resource.get("subject", {}).get("reference", "")
        return f"Observation '{code_text}' = {value} for {subject} id={rid}"

    # Generic fallback
    return f"{rt} id={rid}"
