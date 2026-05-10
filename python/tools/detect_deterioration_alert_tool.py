"""
DetectDeteriorationAlert — Tool 2 of Sepsis Early Warning Suite

Pure Python. No LLM. No exceptions.

Consumes output of MonitorVitalsPattern.
Computes qSOFA, SIRS, estimated SOFA deterministically.
Classifies sepsis tier. Emits time-sensitive action list.
PA authorization flag bridges to existing PA Authorization Agent.

Evidence basis:
- Sepsis-3: Singer et al. JAMA 2016 (qSOFA, SOFA, sepsis/septic shock definitions)
- SIRS: Bone et al. Chest 1992 (still clinically relevant for early flag)
- Hour-1 Sepsis Bundle: SSC 2018 guidelines
"""

import json
from datetime import datetime, timezone
from typing import Annotated
from mcp.server.fastmcp import Context
from pydantic import Field
from mcp_utilities import create_text_response


# ─────────────────────────────────────────────
# DETERMINISTIC SCORING FUNCTIONS
# ─────────────────────────────────────────────

def _compute_qsofa(vitals: dict) -> dict:
    """
    qSOFA: 3 binary criteria. Score ≥2 = high risk for sepsis (Sepsis-3).
    Does NOT require culture or infection confirmation — bedside screen only.
    """
    sbp = vitals.get("systolic_bp", {}).get("value")
    rr  = vitals.get("respiratory_rate", {}).get("value")
    gcs = vitals.get("gcs", {}).get("value")

    c_sbp  = 1 if (sbp is not None and sbp <= 100) else 0
    c_rr   = 1 if (rr  is not None and rr  >= 22)  else 0
    c_gcs  = 1 if (gcs is not None and gcs < 15)   else 0

    # Handle partial scoring
    available = sum(1 for v in [sbp, rr, gcs] if v is not None)
    score = c_sbp + c_rr + c_gcs

    return {
        "total": score,
        "max": 3,
        "components": {
            "sbp_le_100":         {"score": c_sbp,  "value": sbp,  "met": bool(c_sbp)},
            "rr_ge_22":           {"score": c_rr,   "value": rr,   "met": bool(c_rr)},
            "altered_mentation":  {"score": c_gcs,  "value": gcs,  "met": bool(c_gcs)},
        },
        "high_risk": score >= 2,
        "parameters_available": available,
        "partial_scoring": available < 3,
        "interpretation": (
            "qSOFA ≥2: High risk — validated early sepsis predictor per Sepsis-3"
            if score >= 2
            else (
                "qSOFA 1: Moderate concern — monitor closely"
                if score == 1
                else "qSOFA 0: Low qSOFA — does not exclude sepsis if clinical suspicion high"
            )
        ),
    }


def _compute_sirs(vitals: dict, labs: dict) -> dict:
    """
    SIRS criteria: 4 binary criteria. ≥2 = SIRS met.
    Bone et al. 1992. Still useful as early screening signal.
    """
    temp = vitals.get("temperature_c", {}).get("value")
    hr   = vitals.get("heart_rate", {}).get("value")
    rr   = vitals.get("respiratory_rate", {}).get("value")
    wbc  = labs.get("wbc_k_ul", {}).get("value")
    bands= labs.get("bands_percent", {}).get("value")

    c_temp  = 1 if (temp  is not None and (temp > 38.3 or temp < 36.0)) else 0
    c_hr    = 1 if (hr    is not None and hr > 90)  else 0
    c_rr    = 1 if (rr    is not None and rr > 20)  else 0
    # WBC criterion: leukocytosis OR leukopenia OR >10% bands
    c_wbc   = 1 if (
        (wbc  is not None and (wbc > 12.0 or wbc < 4.0)) or
        (bands is not None and bands > 10)
    ) else 0

    score = c_temp + c_hr + c_rr + c_wbc

    return {
        "total": score,
        "max": 4,
        "components": {
            "temp_abnormal":  {"score": c_temp, "value": temp,  "met": bool(c_temp)},
            "hr_gt_90":       {"score": c_hr,   "value": hr,    "met": bool(c_hr)},
            "rr_gt_20":       {"score": c_rr,   "value": rr,    "met": bool(c_rr)},
            "wbc_abnormal":   {
                "score": c_wbc,
                "wbc_value": wbc,
                "bands_value": bands,
                "met": bool(c_wbc)
            },
        },
        "meets_criteria": score >= 2,
        "interpretation": (
            f"SIRS {score}/4 criteria met"
            + (" — infection suspected" if score >= 2 else "")
        ),
    }


def _estimate_sofa(vitals: dict, labs: dict) -> dict:
    """
    Estimated SOFA score. Limitations disclosed explicitly.
    PaO2/FiO2 not available from static doc → SpO2 proxy used.
    Vasopressor status unknown → cardiovascular component conservative estimate.

    DO NOT present this as precise SOFA. Flag as estimated in all outputs.
    Reference: Vincent et al. Intensive Care Med 1996; Sepsis-3 JAMA 2016.
    """
    components = {}
    caveats = []

    # ── Respiratory: SpO2 proxy for PaO2/FiO2 ─────────────────────────────
    spo2 = vitals.get("spo2", {}).get("value")
    if spo2 is None:
        components["respiratory"] = 0
        caveats.append("SpO2 unavailable — respiratory component scored 0")
    elif spo2 < 90:
        components["respiratory"] = 2
    elif spo2 < 95:
        components["respiratory"] = 1
    else:
        components["respiratory"] = 0
    caveats.append("Respiratory: SpO2 proxy used (PaO2/FiO2 unavailable from document)")

    # ── Coagulation: Platelets ─────────────────────────────────────────────
    plt = labs.get("platelet_k_ul", {}).get("value")
    if plt is None:
        components["coagulation"] = 0
        caveats.append("Platelets unavailable — coagulation scored 0")
    elif plt < 20:
        components["coagulation"] = 4
    elif plt < 50:
        components["coagulation"] = 3
    elif plt < 100:
        components["coagulation"] = 2
    elif plt < 150:
        components["coagulation"] = 1
    else:
        components["coagulation"] = 0

    # ── Liver: Bilirubin ──────────────────────────────────────────────────
    bili = labs.get("bilirubin_mg_dl", {}).get("value")
    if bili is None:
        components["liver"] = 0
        caveats.append("Bilirubin unavailable — liver scored 0")
    elif bili > 12:
        components["liver"] = 4
    elif bili > 6:
        components["liver"] = 3
    elif bili > 2:
        components["liver"] = 2
    elif bili > 1.2:
        components["liver"] = 1
    else:
        components["liver"] = 0

    # ── CNS: GCS ──────────────────────────────────────────────────────────
    gcs = vitals.get("gcs", {}).get("value")
    if gcs is None:
        components["neurological"] = 0
        caveats.append("GCS unavailable — neurological scored 0")
    elif gcs < 6:
        components["neurological"] = 4
    elif gcs < 10:
        components["neurological"] = 3
    elif gcs < 13:
        components["neurological"] = 2
    elif gcs < 15:
        components["neurological"] = 1
    else:
        components["neurological"] = 0

    # ── Renal: Creatinine ─────────────────────────────────────────────────
    cr = labs.get("creatinine_mg_dl", {}).get("value")
    if cr is None:
        components["renal"] = 0
        caveats.append("Creatinine unavailable — renal scored 0")
    elif cr > 5.0:
        components["renal"] = 4
    elif cr > 3.5:
        components["renal"] = 3
    elif cr > 2.0:
        components["renal"] = 2
    elif cr > 1.2:
        components["renal"] = 1
    else:
        components["renal"] = 0

    # ── Cardiovascular: MAP proxy (vasopressors unknown from static doc) ───
    map_val = vitals.get("map", {}).get("value")
    if map_val is not None and map_val < 70:
        components["cardiovascular"] = 1  # conservative — no vasopressor data
        caveats.append("Cardiovascular: MAP <70 used; vasopressor status unknown from document")
    else:
        components["cardiovascular"] = 0
        caveats.append("Cardiovascular: scored 0 (vasopressor data unavailable)")

    total = sum(components.values())

    return {
        "total": total,
        "components": components,
        "estimated": True,
        "caveats": caveats,
        "organ_dysfunction_confirmed": total >= 2,
        "interpretation": (
            f"Estimated SOFA {total} — organ dysfunction criterion"
            + (" MET (≥2)" if total >= 2 else " NOT MET (<2)")
            + " — NOTE: This is a floor estimate. Actual SOFA may be higher."
        ),
    }


def _classify_sepsis_tier(qsofa: dict, sirs: dict, sofa: dict,
                           labs: dict, vitals: dict) -> str:
    """
    Decision tree for sepsis tier. Deterministic. No LLM.

    SEPTIC_SHOCK: Lactate ≥2 AND MAP <65 (Sepsis-3 definition)
    SEPSIS_SUSPECTED: SOFA ≥2 AND qSOFA ≥2 (organ dysfunction + high-risk screen)
    SEPSIS_RISK: qSOFA ≥2 OR SIRS ≥2 criteria (early warning)
    MONITOR: All below thresholds
    """
    lactate = labs.get("lactate_mmol_l", {}).get("value")
    map_val = vitals.get("map", {}).get("value")

    # Septic shock: Sepsis-3 hemodynamic criterion
    if (lactate is not None and lactate >= 2.0 and
            map_val is not None and map_val < 65):
        return "SEPTIC_SHOCK"

    # Sepsis: qSOFA high risk + organ dysfunction
    if sofa["organ_dysfunction_confirmed"] and qsofa["high_risk"]:
        return "SEPSIS_SUSPECTED"

    # Elevated lactate alone without MAP criterion
    if lactate is not None and lactate >= 2.0:
        return "SEPSIS_SUSPECTED"

    # Early warning: qSOFA or SIRS positive
    if qsofa["high_risk"] or sirs["meets_criteria"]:
        return "SEPSIS_RISK"

    return "MONITOR"


# ─────────────────────────────────────────────
# ALERT GENERATION — rule-based, not LLM
# ─────────────────────────────────────────────

TIER_TO_SEVERITY = {
    "SEPTIC_SHOCK":      "CRITICAL",
    "SEPSIS_SUSPECTED":  "HIGH",
    "SEPSIS_RISK":       "MODERATE",
    "MONITOR":           "LOW",
}

ACTIONS_BY_TIER = {
    "SEPTIC_SHOCK": [
        "IMMEDIATE (within 15 min): Notify attending physician and activate rapid response",
        "Obtain blood cultures x2 from separate sites BEFORE antibiotic administration",
        "Initiate broad-spectrum IV antibiotics within 1 hour of recognition",
        "Begin 30 mL/kg IV crystalloid bolus — reassess hemodynamics after",
        "Vasopressor evaluation if MAP remains <65 mmHg despite fluid resuscitation",
        "Repeat serum lactate in 2 hours — target >10% clearance",
        "Urgent ICU transfer — notify intensivist now",
        "PA AUTHORIZATION: Initiate immediately for broad-spectrum antibiotic coverage",
        "Hold nephrotoxic and hepatotoxic medications pending stabilization",
    ],
    "SEPSIS_SUSPECTED": [
        "Notify attending physician within 30 minutes",
        "Obtain blood cultures x2 before antibiotic administration",
        "Initiate broad-spectrum IV antibiotics within 1 hour",
        "IV fluid resuscitation — 30 mL/kg crystalloid bolus",
        "Repeat serum lactate measurement",
        "Assess need for ICU transfer",
        "PA AUTHORIZATION: Initiate for antibiotic coverage",
        "Monitor urine output — target >0.5 mL/kg/hr",
    ],
    "SEPSIS_RISK": [
        "Notify charge nurse and attending physician",
        "Obtain blood cultures if infection source suspected",
        "Increase vital sign monitoring frequency — every 1 hour",
        "Evaluate antibiotic initiation based on full clinical picture",
        "Reassess in 2 hours or immediately if clinical deterioration",
    ],
    "MONITOR": [
        "Continue routine monitoring per nursing protocol",
        "Reassess in 4 hours or sooner if clinical change",
    ],
}

EVIDENCE_BY_TIER = {
    "SEPTIC_SHOCK": [
        "Sepsis-3 shock definition: MAP <65 mmHg requiring vasopressors OR lactate ≥2 mmol/L despite adequate volume resuscitation (Singer et al. JAMA 2016)",
        "Hour-1 Sepsis Bundle mandates antibiotics, cultures, lactate, and fluid resuscitation (SSC 2018)",
        "Every hour of antibiotic delay correlates with increased mortality (Kumar et al. CCM 2006)",
    ],
    "SEPSIS_SUSPECTED": [
        "Sepsis defined as life-threatening organ dysfunction (SOFA ≥2) due to dysregulated host response to infection (Singer et al. JAMA 2016)",
        "qSOFA ≥2 associated with >10% in-hospital mortality in suspected infection (Seymour et al. JAMA 2016)",
        "Lactate ≥2 mmol/L indicates tissue hypoperfusion regardless of blood pressure",
    ],
    "SEPSIS_RISK": [
        "qSOFA ≥2 warrants urgent clinical evaluation for sepsis",
        "SIRS criteria met — infection source should be actively investigated",
    ],
    "MONITOR": [
        "Current parameters below sepsis screening thresholds",
    ],
}


async def detect_deterioration_alert(
    vitals_data: Annotated[
        str,
        Field(description="Full JSON string output from MonitorVitalsPattern tool. Pass exactly as received."),
    ],
    ctx: Context = None,
) -> str:
    """
    Consumes MonitorVitalsPattern output. Computes qSOFA, SIRS, and estimated SOFA
    using deterministic Python logic. Classifies sepsis risk tier.
    Emits structured clinical alert with time-sensitive action list.

    No LLM used. All scoring is transparent and auditable.
    """

    # ── 1. Parse incoming vitals data ──────────────────────────────────────
    try:
        data = json.loads(vitals_data) if isinstance(vitals_data, str) else vitals_data
    except json.JSONDecodeError as e:
        return create_text_response(
            json.dumps({
                "error": "invalid_vitals_data",
                "message": f"Could not parse vitals_data JSON: {str(e)}. "
                           "Pass the exact JSON string output from MonitorVitalsPattern.",
            })
        )

    if data.get("error") and not data.get("vitals_snapshot"):
        return create_text_response(
            json.dumps({
                "error": "upstream_error",
                "message": f"MonitorVitalsPattern returned error: {data.get('error')}. "
                           "Fix upstream tool before calling DetectDeteriorationAlert.",
                "original_error": data,
            })
        )

    vitals = data.get("vitals_snapshot", {})
    labs   = data.get("labs_snapshot", {})
    patient_id = data.get("patient_id", "unknown")
    clinical_context = data.get("clinical_context", {})

    # ── 2. Score ───────────────────────────────────────────────────────────
    qsofa  = _compute_qsofa(vitals)
    sirs   = _compute_sirs(vitals, labs)
    sofa   = _estimate_sofa(vitals, labs)
    tier   = _classify_sepsis_tier(qsofa, sirs, sofa, labs, vitals)
    severity = TIER_TO_SEVERITY[tier]

    # ── 3. Septic shock indicators ─────────────────────────────────────────
    lactate_val = labs.get("lactate_mmol_l", {}).get("value")
    map_val     = vitals.get("map", {}).get("value")

    shock_indicators = {
        "lactate_ge_2":              lactate_val is not None and lactate_val >= 2.0,
        "lactate_value_mmol_l":      lactate_val,
        "map_lt_65":                 map_val is not None and map_val < 65,
        "map_value_mmhg":            map_val,
        "vasopressor_data_available": False,  # Cannot determine from static document
    }

    # ── 4. Determine if PA authorization is indicated ─────────────────────
    pa_indicated = (
        tier in ("SEPTIC_SHOCK", "SEPSIS_SUSPECTED") or
        clinical_context.get("pa_required", False)
    )

    # ── 5. Confidence scoring ──────────────────────────────────────────────
    base_confidence = data.get("extraction_confidence", 1.0)
    # Reduce if critical parameters are missing
    missing = data.get("missing_parameters", [])
    confidence_reduction = len([
        p for p in missing
        if p in ("systolic_bp", "gcs", "respiratory_rate", "lactate_mmol_l")
    ]) * 0.1
    confidence = max(0.0, round(base_confidence - confidence_reduction - 0.1, 2))
    # The 0.1 reduction is baseline for SOFA estimation caveat

    confidence_notes = []
    if sofa["estimated"]:
        confidence_notes.append("SOFA is estimated — PaO2/FiO2 and vasopressor data unavailable")
    if qsofa.get("partial_scoring"):
        confidence_notes.append("qSOFA partially scored — some parameters missing")
    if data.get("extraction_error"):
        confidence_notes.append(f"Extraction warning: {data['extraction_error']}")

    # ── 6. Allergy-aware antibiotic note ──────────────────────────────────
    allergies = clinical_context.get("allergies", [])
    allergy_note = None
    if allergies:
        allergy_flags = []
        for a in allergies:
            a_lower = a.lower()
            if "penicillin" in a_lower:
                allergy_flags.append("PENICILLIN ALLERGY — Piperacillin-tazobactam contraindicated. "
                                     "Use carbapenem alternative (e.g., Meropenem) per IDSA guidelines.")
            if "sulfonamide" in a_lower or "sulfa" in a_lower:
                allergy_flags.append("SULFONAMIDE ALLERGY — Trimethoprim-sulfamethoxazole contraindicated.")
        if allergy_flags:
            allergy_note = allergy_flags

    # ── 7. Assemble output ─────────────────────────────────────────────────
    result = {
        "patient_id": patient_id,
        "alert_generated": tier != "MONITOR",
        "alert_severity": severity,
        "sepsis_risk_tier": tier,
        "alert_timestamp": datetime.now(timezone.utc).isoformat(),
        "scores": {
            "qsofa": qsofa,
            "sirs":  sirs,
            "sofa_estimated": sofa,
        },
        "septic_shock_indicators": shock_indicators,
        "time_sensitive_actions": ACTIONS_BY_TIER[tier],
        "evidence_basis": EVIDENCE_BY_TIER[tier],
        "antibiotic_allergy_alert": allergy_note,
        "pa_authorization_indicated": pa_indicated,
        "pa_medication": clinical_context.get("pa_medication"),
        "pa_cpt_code": clinical_context.get("pa_cpt_code"),
        "attending_physician": clinical_context.get("attending_physician"),
        "attending_npi": clinical_context.get("attending_npi"),
        "confidence": confidence,
        "confidence_notes": confidence_notes,
        "next_tool_recommendation": (
            "TrackSepsisBundle" if tier in ("SEPTIC_SHOCK", "SEPSIS_SUSPECTED")
            else ("GenerateShiftHandoff" if tier == "SEPSIS_RISK" else None)
        ),
        "scoring_methodology": "Pure Python — no LLM. qSOFA per Sepsis-3/Singer 2016. SIRS per Bone 1992. SOFA estimated.",
    }

    return create_text_response(json.dumps(result, indent=2))