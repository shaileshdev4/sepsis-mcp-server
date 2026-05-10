"""
MonitorProcalcitoninAndStop — Sepsis MCP Tool
Reads serial procalcitonin (PCT) values from DocumentReference clinical notes.
Applies the 2026 Surviving Sepsis Campaign PCT-guided stopping algorithm
to determine when it is safe to discontinue antibiotic therapy.

LLM usage: ONLY for text → structured PCT series extraction.
Decision algorithm: FULLY DETERMINISTIC Python — not LLM.

SSC 2026 Recommendation (published March 2026):
"For adults with an initial diagnosis of sepsis or septic shock and adequate
source control where optimal duration of therapy is unclear, we SUGGEST using
procalcitonin AND clinical evaluation to decide when to DISCONTINUE antimicrobial
therapy over clinical evaluation alone." (Certainty of evidence: Low)

Stopping algorithm (SSC 2026 + ADAPT-Sepsis, JAMA 2025):
  STOP if: PCT current < 0.5 ng/mL  (absolute threshold)
  OR:      PCT current < 20% of peak value (fell ≥80% from peak)
  CONTINUE: otherwise

Real-world gap: PCT protocol compliance only 54% in real ICUs
(Péju et al., Antibiotics 2025, 112 ICU patients).
"""

import json
import base64
import os
import httpx
from urllib.parse import urlparse
from typing import Annotated
from mcp.server.fastmcp import Context
from pydantic import Field
from groq import AsyncGroq
from fhir_client import FhirClient
from fhir_utilities import get_fhir_context, get_patient_id_if_context_exists
from mcp_utilities import create_text_response
from tools.get_patient_data_tool import get_patient_data

# SSC 2026 algorithm thresholds — DO NOT CHANGE without guideline update
PCT_ABSOLUTE_STOP_THRESHOLD = 0.5        # ng/mL
PCT_PERCENT_OF_PEAK_STOP = 0.20          # Must be below 20% of peak (≥80% drop)


async def _groq_extract_pct_series(clinical_text: str) -> dict:
    """Extract serial PCT values with timestamps from combined clinical notes."""
    client = AsyncGroq(api_key=os.environ["GROQ_API_KEY"])

    system_prompt = (
        "You are a clinical laboratory data extraction engine. "
        "Extract all procalcitonin (PCT) values from the clinical note in chronological order. "
        "Return ONLY valid JSON. No markdown. No explanation."
    )

    user_prompt = f"""Extract ALL procalcitonin (PCT) measurements from this clinical note.
PCT may be written as: Procalcitonin, PCT, PCT level, or PCT ng/mL.

REQUIRED JSON SCHEMA:
{{
  "pct_series": [
    {{
      "label": "<Day 0 / Day 1 / admission / etc>",
      "date_time": "<date/time string or null>",
      "value_ng_ml": <number or null>,
      "context": "<clinical note for this reading or null>"
    }}
  ],
  "current_antibiotic": "<current antibiotic or null>",
  "infection_source": "<source or null>",
  "clinical_status": "<improving/stable/deteriorating/unknown>",
  "source_control_achieved": <true or false or null>,
  "icu_day": "<current ICU day or null>"
}}

Order pct_series from EARLIEST (Day 0 / admission) to LATEST (most recent).

CLINICAL NOTE:
{clinical_text}"""

    for attempt in range(2):
        try:
            resp = await client.chat.completions.create(
                model="llama-3.3-70b-versatile",
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                temperature=0.0,
                max_tokens=1200,
            )
            raw = resp.choices[0].message.content.strip()
            if raw.startswith("```"):
                raw = raw.split("```")[1]
                if raw.startswith("json"):
                    raw = raw[4:]
            return json.loads(raw.strip())
        except json.JSONDecodeError:
            if attempt == 0:
                user_prompt = "CRITICAL: Return ONLY valid JSON. No text before or after.\n\n" + user_prompt
                continue
            return {"error": "JSON parse failed", "pct_series": []}
    return {"error": "extraction failed", "pct_series": []}


def _apply_ssc_2026_stopping_algorithm(pct_series: list[dict]) -> dict:
    """
    Deterministic SSC 2026 PCT-guided antibiotic stopping algorithm.
    Returns: DISCONTINUE / CONTINUE / INSUFFICIENT_DATA with full reasoning.
    """
    valid = [r for r in pct_series if r.get("value_ng_ml") is not None]

    if not valid:
        return {
            "decision": "INSUFFICIENT_DATA",
            "reason": (
                "No PCT values found in clinical notes. "
                "Serial PCT monitoring is required to apply the SSC 2026 stopping algorithm. "
                "Order baseline PCT and repeat every 24-48 hours."
            ),
            "readings_available": 0,
        }

    current_val = valid[-1]["value_ng_ml"]
    current_label = valid[-1].get("label", "most recent")

    if len(valid) == 1:
        if current_val < PCT_ABSOLUTE_STOP_THRESHOLD:
            return {
                "decision": "DISCONTINUE",
                "criterion_met": "absolute_threshold",
                "current_pct_ng_ml": current_val,
                "current_label": current_label,
                "threshold": f"< {PCT_ABSOLUTE_STOP_THRESHOLD} ng/mL",
                "reason": (
                    f"PCT {current_val} ng/mL is below absolute stopping threshold of "
                    f"{PCT_ABSOLUTE_STOP_THRESHOLD} ng/mL per SSC 2026. "
                    "Single reading is sufficient when below absolute threshold."
                ),
                "confidence": "HIGH",
                "readings_available": 1,
            }
        return {
            "decision": "INSUFFICIENT_DATA",
            "reason": (
                f"Only one PCT reading available ({current_val} ng/mL, above {PCT_ABSOLUTE_STOP_THRESHOLD} threshold). "
                "Serial measurements needed to assess trend for percent-drop criterion. "
                "Repeat PCT in 24-48 hours."
            ),
            "current_pct_ng_ml": current_val,
            "readings_available": 1,
        }

    peak_val = max(r["value_ng_ml"] for r in valid)
    pct_of_peak = current_val / peak_val if peak_val > 0 else 1.0
    percent_drop = round((1.0 - pct_of_peak) * 100, 1)
    meets_absolute = current_val < PCT_ABSOLUTE_STOP_THRESHOLD
    meets_percent_drop = pct_of_peak < PCT_PERCENT_OF_PEAK_STOP  # < 20% of peak = ≥80% drop

    # Trend summary for context
    trend_summary = []
    for r in valid:
        trend_summary.append(f"{r.get('label', '?')}: {r['value_ng_ml']} ng/mL")

    if meets_absolute and meets_percent_drop:
        return {
            "decision": "DISCONTINUE",
            "criterion_met": "both_criteria",
            "peak_pct_ng_ml": peak_val,
            "current_pct_ng_ml": current_val,
            "current_label": current_label,
            "percent_of_peak": round(pct_of_peak * 100, 1),
            "percent_drop_from_peak": percent_drop,
            "pct_trend": trend_summary,
            "reason": (
                f"PCT {current_val} ng/mL meets BOTH SSC 2026 stopping criteria:\n"
                f"  (1) Below {PCT_ABSOLUTE_STOP_THRESHOLD} ng/mL absolute threshold\n"
                f"  (2) Fallen {percent_drop}% from peak of {peak_val} ng/mL (threshold: ≥80% drop)\n"
                "Safe to consider antibiotic discontinuation per SSC 2026. "
                "Apply WITH clinical assessment — confirm hemodynamic stability and source control."
            ),
            "confidence": "HIGH",
            "clinical_evidence": (
                "ADAPT-Sepsis trial (JAMA 2025): PCT-guided stopping = 4 fewer antibiotic days, "
                "no increase in mortality. "
                "SSC 2026: 'Suggest using PCT AND clinical evaluation to decide when to discontinue.'"
            ),
            "readings_available": len(valid),
        }

    if meets_absolute:
        return {
            "decision": "DISCONTINUE",
            "criterion_met": "absolute_threshold",
            "peak_pct_ng_ml": peak_val,
            "current_pct_ng_ml": current_val,
            "current_label": current_label,
            "percent_of_peak": round(pct_of_peak * 100, 1),
            "percent_drop_from_peak": percent_drop,
            "pct_trend": trend_summary,
            "reason": (
                f"PCT {current_val} ng/mL is below absolute stopping threshold of "
                f"{PCT_ABSOLUTE_STOP_THRESHOLD} ng/mL (SSC 2026). "
                f"Note: fallen {percent_drop}% from peak — absolute threshold alone sufficient."
            ),
            "confidence": "HIGH",
            "clinical_evidence": "SSC 2026: PCT < 0.5 ng/mL supports antibiotic discontinuation.",
            "readings_available": len(valid),
        }

    if meets_percent_drop:
        return {
            "decision": "DISCONTINUE",
            "criterion_met": "percent_drop_criterion",
            "peak_pct_ng_ml": peak_val,
            "current_pct_ng_ml": current_val,
            "current_label": current_label,
            "percent_of_peak": round(pct_of_peak * 100, 1),
            "percent_drop_from_peak": percent_drop,
            "pct_trend": trend_summary,
            "reason": (
                f"PCT has fallen {percent_drop}% from peak of {peak_val} ng/mL to {current_val} ng/mL. "
                f"Meets ≥80% drop criterion per SSC 2026. "
                "Consider discontinuation in conjunction with clinical assessment."
            ),
            "confidence": "MODERATE",
            "note": "Current PCT still above 0.5 absolute threshold — ensure clinical improvement before stopping.",
            "clinical_evidence": "SSC 2026: PCT fall ≥80% from peak supports antibiotic discontinuation.",
            "readings_available": len(valid),
        }

    # Neither criterion met
    target_absolute = PCT_ABSOLUTE_STOP_THRESHOLD
    target_percent = round(peak_val * PCT_PERCENT_OF_PEAK_STOP, 2)
    return {
        "decision": "CONTINUE",
        "peak_pct_ng_ml": peak_val,
        "current_pct_ng_ml": current_val,
        "current_label": current_label,
        "percent_of_peak": round(pct_of_peak * 100, 1),
        "percent_drop_from_peak": percent_drop,
        "pct_trend": trend_summary,
        "reason": (
            f"PCT {current_val} ng/mL has not met SSC 2026 stopping criteria yet.\n"
            f"  Current: {round(pct_of_peak * 100, 1)}% of peak ({peak_val} ng/mL)\n"
            f"  Need absolute: < {target_absolute} ng/mL\n"
            f"  Need percent drop: < {target_percent} ng/mL (≥80% from peak)\n"
            "Continue antibiotic therapy. Repeat PCT in 24-48 hours."
        ),
        "confidence": "HIGH",
        "targets_to_reach": {
            "absolute_threshold": f"< {target_absolute} ng/mL",
            "percent_drop_target": f"< {target_percent} ng/mL (80% drop from peak of {peak_val})",
        },
        "readings_available": len(valid),
    }


async def _get_clinical_notes(patientId: str, fhir_context) -> list[str]:
    """Document retrieval — identical pattern to MonitorVitalsPattern."""
    notes: list[str] = []
    try:
        raw = await get_patient_data(patientId=patientId)
        obj = json.loads(raw) if isinstance(raw, str) else raw
        notes = [n for n in (obj.get("clinical_notes_text", []) or []) if isinstance(n, str) and n.strip()]
    except Exception:
        pass

    if not notes:
        client = FhirClient(base_url=fhir_context.url, token=fhir_context.token)
        bundle = await client.search("DocumentReference", {"patient": patientId, "_count": "10", "_sort": "-date"})
        for entry in (bundle or {}).get("entry", []):
            doc = entry.get("resource", {})
            for content in doc.get("content", []):
                att = content.get("attachment", {})
                if att.get("data"):
                    try:
                        text = base64.b64decode(att["data"]).decode("utf-8")
                        if text.strip():
                            notes.append(text)
                    except Exception:
                        pass
                elif att.get("url"):
                    try:
                        url = att["url"]
                        p = urlparse(url)
                        if not p.scheme:
                            b = urlparse(fhir_context.url)
                            url = f"{b.scheme}://{b.netloc}/{url.lstrip('/')}"
                        async with httpx.AsyncClient(timeout=15.0) as http:
                            resp = await http.get(url, headers={"Authorization": f"Bearer {fhir_context.token}"})
                        if resp.status_code == 200 and resp.text.strip():
                            notes.append(resp.text)
                    except Exception:
                        pass
    return notes


async def monitor_procalcitonin_and_stop(
    patientId: Annotated[
        str | None,
        Field(description="Patient ID. Optional if FHIR context is active."),
    ] = None,
    ctx: Context = None,
) -> str:
    """
    Monitors serial procalcitonin (PCT) values from patient DocumentReference notes.
    Applies the 2026 Surviving Sepsis Campaign PCT-guided stopping algorithm
    to determine when it is safe to discontinue antibiotic therapy.

    SSC 2026: "We SUGGEST using procalcitonin AND clinical evaluation to decide
    when to DISCONTINUE antimicrobial therapy over clinical evaluation alone."

    Stopping algorithm:
      DISCONTINUE if: PCT < 0.5 ng/mL OR PCT fell ≥80% from peak
      CONTINUE: otherwise

    Real-world gap: PCT protocol compliance is only 54% in real ICUs.
    This tool automates the algorithm — applying it to every patient systematically.

    Evidence: ADAPT-Sepsis trial (JAMA 2025) — PCT-guided stopping = 4 fewer
    antibiotic days per patient with no increase in mortality.
    """

    if not patientId:
        patientId = get_patient_id_if_context_exists(ctx)
    if not patientId:
        return create_text_response(json.dumps({
            "error": "no_patient_context",
            "message": "No patient ID. Ensure FHIR context is enabled on the agent.",
        }))

    fhir_context = get_fhir_context(ctx)
    if not fhir_context:
        return create_text_response(json.dumps({
            "error": "no_fhir_context",
            "message": "FHIR context unavailable.",
        }))

    clinical_notes = await _get_clinical_notes(patientId, fhir_context)

    if not clinical_notes:
        return create_text_response(json.dumps({
            "error": "no_clinical_document",
            "patient_id": patientId,
            "message": "No DocumentReference notes found. Upload a lab results document with serial PCT values.",
        }))

    combined = "\n\n---\n\n".join(clinical_notes)
    if len(combined) > 6000:
        combined = combined[:6000]

    extracted = await _groq_extract_pct_series(combined)

    if extracted.get("error"):
        return create_text_response(json.dumps({
            "error": "extraction_failed",
            "detail": extracted["error"],
        }))

    pct_series = extracted.get("pct_series", [])
    algorithm_result = _apply_ssc_2026_stopping_algorithm(pct_series)

    result = {
        "patient_id": patientId,
        "guideline": "Surviving Sepsis Campaign International Guidelines 2026 (SCCM/ESICM)",
        "guideline_published": "March 2026",
        "algorithm": "PCT-guided antibiotic discontinuation — SSC 2026",
        "stopping_criteria": {
            "criterion_1_absolute": f"PCT < {PCT_ABSOLUTE_STOP_THRESHOLD} ng/mL",
            "criterion_2_percent_drop": "PCT fell ≥80% from peak value (< 20% of peak)",
            "apply_with": "Clinical evaluation — PCT alone is not sufficient. Confirm hemodynamic stability + source control.",
        },
        "pct_series_extracted": pct_series,
        "readings_count": len([r for r in pct_series if r.get("value_ng_ml") is not None]),
        "current_antibiotic": extracted.get("current_antibiotic"),
        "infection_source": extracted.get("infection_source"),
        "clinical_status": extracted.get("clinical_status"),
        "source_control_achieved": extracted.get("source_control_achieved"),
        "algorithm_result": algorithm_result,
        "decision": algorithm_result["decision"],
        "real_world_context": {
            "pct_compliance_real_icus": "54% (Péju et al., Antibiotics 2025, 112 ICU patients)",
            "benefit_of_pct_guided_stopping": "4 fewer antibiotic days per patient (PRODA trial)",
            "safety": "No increase in 28-day mortality with PCT-guided stopping (systematic review, Anaesthesia 2026)",
            "ssc_2026_statement": "Suggests PCT + clinical evaluation over clinical evaluation alone for stopping decision",
        },
        "important_caveats": [
            "PCT algorithm MUST be applied WITH clinical evaluation — not in isolation",
            "Do NOT stop antibiotics if patient clinically deteriorating regardless of PCT level",
            "Source control must be confirmed before considering discontinuation",
            "PCT less reliable in immunocompromised patients, fungal infections, and non-bacterial sources",
            "Requires attending physician approval before any antibiotic change",
        ],
        "next_steps": (
            [
                "Discuss discontinuation with attending physician",
                "Confirm clinical improvement: temperature trending down, hemodynamics stable, WBC improving",
                "Confirm source control achieved (e.g., drainage if abscess, urine cleared)",
                "Document antibiotic stop date and rationale in EHR",
                "Monitor for 24-48 hours after stopping — re-escalate if clinical deterioration",
            ]
            if algorithm_result["decision"] == "DISCONTINUE"
            else [
                "Continue current antibiotic therapy",
                "Repeat PCT in 24-48 hours",
                f"Target PCT values: < {PCT_ABSOLUTE_STOP_THRESHOLD} ng/mL (absolute) OR "
                f"< {algorithm_result.get('targets_to_reach', {}).get('percent_drop_target', 'see targets')}",
                "Reassess clinical status at next PCT check",
            ]
        ),
    }

    return create_text_response(json.dumps(result, indent=2))