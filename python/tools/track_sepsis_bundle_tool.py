"""
TrackSepsisBundle — Tool 3 of Sepsis Early Warning Suite

THE DIFFERENTIATOR. Pure Python. Zero LLM.

Other tools detect sepsis. This closes the loop.

Tracks the Surviving Sepsis Campaign Hour-1 Bundle compliance:
- Blood cultures x2 before antibiotics
- Broad-spectrum antibiotics within 1 hour
- 30 mL/kg IV crystalloid bolus
- Serum lactate measurement + repeat if elevated
- ICU transfer evaluation

Computes time elapsed since alert generation.
Flags overdue elements with clinical urgency escalation.
Outputs a timestamped accountability trail suitable for EMR documentation.

PA Authorization bridge: flags antibiotic element as PA-pending when PA required.

Reference: Surviving Sepsis Campaign Hour-1 Bundle Statement
           Levy et al. CCM 2018; Rhodes et al. CCM 2017
"""

import json
from datetime import datetime, timezone, timedelta
from typing import Annotated
from mcp.server.fastmcp import Context
from pydantic import Field
from mcp_utilities import create_text_response


# ─────────────────────────────────────────────
# BUNDLE ELEMENTS — SSC Hour-1 definition
# ─────────────────────────────────────────────

BUNDLE_ELEMENTS = {
    "blood_cultures": {
        "label": "Blood Cultures x2 (from separate sites, before antibiotics)",
        "target_minutes": 30,
        "critical_minutes": 60,
        "rationale": "Culture before antibiotics to maximize yield. Two sets from separate sites reduce contamination risk.",
        "pa_required": False,
    },
    "antibiotics": {
        "label": "Broad-Spectrum IV Antibiotics",
        "target_minutes": 60,
        "critical_minutes": 90,
        "rationale": "Each hour of antibiotic delay in sepsis correlates with ~7% increase in mortality (Kumar et al. CCM 2006).",
        "pa_required": True,  # Will be overridden by clinical_context
    },
    "iv_fluids": {
        "label": "30 mL/kg IV Crystalloid Bolus",
        "target_minutes": 60,
        "critical_minutes": 90,
        "rationale": "Fluid resuscitation restores effective circulating volume in septic shock.",
        "pa_required": False,
    },
    "lactate": {
        "label": "Serum Lactate Measurement",
        "target_minutes": 30,
        "critical_minutes": 45,
        "rationale": "Lactate ≥2 mmol/L identifies tissue hypoperfusion even without hypotension.",
        "pa_required": False,
    },
    "lactate_repeat": {
        "label": "Repeat Serum Lactate (if initial ≥2 mmol/L)",
        "target_minutes": 120,
        "critical_minutes": 180,
        "rationale": "Lactate clearance ≥10% within 2 hours is a resuscitation target.",
        "pa_required": False,
    },
    "icu_evaluation": {
        "label": "ICU Transfer Evaluation",
        "target_minutes": 60,
        "critical_minutes": 120,
        "rationale": "Septic shock requires ICU-level monitoring and vasopressor capability.",
        "pa_required": False,
    },
}


def _parse_iso_or_none(ts: str | None) -> datetime | None:
    if not ts:
        return None
    try:
        return datetime.fromisoformat(ts.replace("Z", "+00:00"))
    except (ValueError, TypeError):
        return None


def _minutes_elapsed(start: datetime, now: datetime | None = None) -> float:
    if now is None:
        now = datetime.now(timezone.utc)
    delta = now - start
    return round(delta.total_seconds() / 60, 1)


def _get_bundle_status(
    element_key: str,
    completed: bool,
    elapsed_minutes: float,
    pa_pending: bool = False,
) -> dict:
    """Returns compliance status and urgency for a single bundle element."""
    spec = BUNDLE_ELEMENTS[element_key]
    target = spec["target_minutes"]
    critical = spec["critical_minutes"]

    if completed:
        return {
            "status": "COMPLETED",
            "urgency": "NONE",
            "elapsed_minutes": elapsed_minutes,
            "target_minutes": target,
            "on_time": elapsed_minutes <= critical,
            "message": "✓ Completed",
        }

    if pa_pending:
        urgency = "PA_BLOCKING"
        message = "⚠ PENDING — PA authorization required before administration"
    elif elapsed_minutes >= critical:
        urgency = "OVERDUE_CRITICAL"
        message = f"🚨 OVERDUE by {round(elapsed_minutes - target, 1)} min — immediate action required"
    elif elapsed_minutes >= target:
        urgency = "OVERDUE"
        message = f"⏰ OVERDUE by {round(elapsed_minutes - target, 1)} min"
    elif elapsed_minutes >= target * 0.75:
        urgency = "DUE_SOON"
        time_remaining = round(target - elapsed_minutes, 1)
        message = f"⏱ Due in {time_remaining} min"
    else:
        time_remaining = round(target - elapsed_minutes, 1)
        urgency = "ON_TRACK"
        message = f"✓ On track — due in {time_remaining} min"

    return {
        "status": "PENDING",
        "urgency": urgency,
        "elapsed_minutes": elapsed_minutes,
        "target_minutes": target,
        "critical_minutes": critical,
        "on_time": False,
        "message": message,
    }


async def track_sepsis_bundle(
    detection_output: Annotated[
        str,
        Field(description="Full JSON string output from DetectDeteriorationAlert. Pass exactly as received."),
    ],
    bundle_start_time: Annotated[
        str | None,
        Field(description=(
            "ISO 8601 timestamp when sepsis was first recognized / alert generated. "
            "Defaults to current time if not provided. Format: 2026-05-01T12:00:00Z"
        )),
    ] = None,
    completed_actions: Annotated[
        list[str],
        Field(description=(
            "List of bundle elements already completed. "
            "Valid values: 'blood_cultures', 'antibiotics', 'iv_fluids', "
            "'lactate', 'lactate_repeat', 'icu_evaluation'"
        )),
    ] = None,
    ctx: Context = None,
) -> str:
    """
    Tracks Hour-1 Sepsis Bundle compliance in real time.
    Computes time elapsed per element, flags overdue actions with urgency escalation.
    Outputs a timestamped accountability trail.

    Bridges to PA Authorization Agent: flags antibiotic element as PA-blocking
    when clinical context indicates PA is required (e.g., Meropenem for penicillin allergy).

    Pure Python. No LLM.
    """

    completed_actions = completed_actions or []

    # ── 1. Parse detection output ──────────────────────────────────────────
    try:
        alert_data = json.loads(detection_output) if isinstance(detection_output, str) else detection_output
    except json.JSONDecodeError as e:
        return create_text_response(
            json.dumps({
                "error": "invalid_detection_output",
                "message": f"Could not parse detection_output JSON: {str(e)}",
            })
        )

    if alert_data.get("error"):
        return create_text_response(
            json.dumps({
                "error": "upstream_error",
                "message": "DetectDeteriorationAlert returned error. Fix before tracking bundle.",
                "original_error": alert_data,
            })
        )

    tier = alert_data.get("sepsis_risk_tier", "MONITOR")
    severity = alert_data.get("alert_severity", "LOW")
    patient_id = alert_data.get("patient_id", "unknown")
    pa_indicated = alert_data.get("pa_authorization_indicated", False)
    pa_medication = alert_data.get("pa_medication")
    pa_cpt_code = alert_data.get("pa_cpt_code")
    attending = alert_data.get("attending_physician")
    attending_npi = alert_data.get("attending_npi")
    allergy_alert = alert_data.get("antibiotic_allergy_alert")
    lactate_val = (alert_data.get("septic_shock_indicators", {})
                   .get("lactate_value_mmol_l"))

    # ── 2. Determine bundle start time ────────────────────────────────────
    now = datetime.now(timezone.utc)
    start_dt = _parse_iso_or_none(bundle_start_time)
    if start_dt is None:
        # Fall back to alert timestamp from detection output
        start_dt = _parse_iso_or_none(alert_data.get("alert_timestamp"))
    if start_dt is None:
        start_dt = now
        bundle_start_time = now.isoformat()

    elapsed_total = _minutes_elapsed(start_dt, now)

    # ── 3. Determine which elements apply ──────────────────────────────────
    # lactate_repeat only applicable if initial lactate ≥2
    applicable_elements = list(BUNDLE_ELEMENTS.keys())
    lactate_repeat_applicable = lactate_val is not None and lactate_val >= 2.0
    if not lactate_repeat_applicable:
        applicable_elements.remove("lactate_repeat")

    # MONITOR tier: only track if at least SEPSIS_RISK
    if tier == "MONITOR":
        return create_text_response(
            json.dumps({
                "patient_id": patient_id,
                "message": "No sepsis bundle indicated — patient classified as MONITOR tier.",
                "sepsis_risk_tier": tier,
            })
        )

    # ── 4. Track each element ──────────────────────────────────────────────
    bundle_tracking = {}
    overdue_critical_count = 0
    pa_blocking_count = 0

    for element_key in applicable_elements:
        is_completed = element_key in [c.lower().replace(" ", "_") for c in completed_actions]
        pa_pending_for_element = (
            element_key == "antibiotics" and pa_indicated and not is_completed
        )

        status_dict = _get_bundle_status(
            element_key=element_key,
            completed=is_completed,
            elapsed_minutes=elapsed_total,
            pa_pending=pa_pending_for_element,
        )

        status_dict["element_label"] = BUNDLE_ELEMENTS[element_key]["label"]
        status_dict["rationale"]     = BUNDLE_ELEMENTS[element_key]["rationale"]
        status_dict["pa_required"]   = pa_pending_for_element

        bundle_tracking[element_key] = status_dict

        if status_dict["urgency"] == "OVERDUE_CRITICAL":
            overdue_critical_count += 1
        if status_dict["urgency"] == "PA_BLOCKING":
            pa_blocking_count += 1

    # ── 5. Compliance summary ──────────────────────────────────────────────
    completed_count = sum(
        1 for v in bundle_tracking.values() if v["status"] == "COMPLETED"
    )
    total_count = len(bundle_tracking)
    compliance_pct = round((completed_count / total_count) * 100, 1) if total_count > 0 else 0.0

    # Antibiotic-specific compliance (most mortality-sensitive)
    antibiotic_status = bundle_tracking.get("antibiotics", {})
    antibiotic_on_time = antibiotic_status.get("on_time", False)

    # ── 6. Overall bundle urgency ──────────────────────────────────────────
    if overdue_critical_count > 0:
        bundle_urgency = "CRITICAL_OVERDUE"
        urgency_message = (
            f"{overdue_critical_count} bundle element(s) critically overdue. "
            "Immediate attending escalation required."
        )
    elif pa_blocking_count > 0:
        bundle_urgency = "PA_BLOCKING_ANTIBIOTICS"
        urgency_message = (
            f"Antibiotic administration blocked pending PA authorization. "
            f"PA required for {pa_medication or 'broad-spectrum antibiotic'}. "
            f"Initiate PA request immediately — every minute of delay increases mortality risk."
        )
    elif compliance_pct == 100.0:
        bundle_urgency = "COMPLETE"
        urgency_message = "All applicable Hour-1 bundle elements completed."
    elif elapsed_total > 60:
        bundle_urgency = "WINDOW_EXPIRED"
        urgency_message = (
            f"Hour-1 bundle window has expired ({round(elapsed_total, 1)} min elapsed). "
            "Document reasons for any incomplete elements."
        )
    else:
        bundle_urgency = "IN_PROGRESS"
        urgency_message = f"Bundle in progress — {round(60 - elapsed_total, 1)} min remaining in Hour-1 window."

    # ── 7. PA authorization bridge ────────────────────────────────────────
    pa_bridge = None
    if pa_indicated:
        pa_bridge = {
            "pa_required": True,
            "medication": pa_medication,
            "cpt_code": pa_cpt_code,
            "blocking_antibiotic_bundle": not ("antibiotics" in completed_actions),
            "action": (
                "CALL PA AUTHORIZATION AGENT NOW — "
                "run CheckCoverageRequirements and GenerateClinicalJustification "
                f"for {pa_medication} (CPT: {pa_cpt_code})"
            ),
            "allergy_context": allergy_alert,
        }

    # ── 8. Accountability trail entry ──────────────────────────────────────
    accountability_entry = {
        "event": "SEPSIS_BUNDLE_TRACKING_RECORD",
        "patient_id": patient_id,
        "recorded_at": now.isoformat(),
        "bundle_start_time": start_dt.isoformat(),
        "elapsed_minutes": round(elapsed_total, 1),
        "sepsis_tier": tier,
        "alert_severity": severity,
        "bundle_compliance_pct": compliance_pct,
        "elements_completed": completed_count,
        "elements_total": total_count,
        "antibiotic_administered_on_time": antibiotic_on_time,
        "attending_physician": attending,
        "attending_npi": attending_npi,
        "recorded_by": "Sepsis Early Warning Agent — Automated",
    }

    # ── 9. Assemble output ─────────────────────────────────────────────────
    result = {
        "patient_id": patient_id,
        "bundle_urgency": bundle_urgency,
        "urgency_message": urgency_message,
        "bundle_start_time": start_dt.isoformat(),
        "tracking_timestamp": now.isoformat(),
        "elapsed_minutes_since_recognition": round(elapsed_total, 1),
        "hour_1_window_remaining_minutes": max(0.0, round(60 - elapsed_total, 1)),
        "compliance_summary": {
            "compliance_pct": compliance_pct,
            "elements_completed": completed_count,
            "elements_total": total_count,
            "overdue_critical_count": overdue_critical_count,
            "pa_blocking_count": pa_blocking_count,
            "antibiotic_on_time": antibiotic_on_time,
        },
        "bundle_elements": bundle_tracking,
        "pa_authorization_bridge": pa_bridge,
        "accountability_trail_entry": accountability_entry,
        "next_tool_recommendation": "GenerateShiftHandoff",
        "reference": "Surviving Sepsis Campaign Hour-1 Bundle — Levy et al. CCM 2018",
    }

    return create_text_response(json.dumps(result, indent=2))