"""
GenerateShiftHandoff — Tool 4 of Sepsis Early Warning Suite

Groq-powered synthesis. The only tool in the suite where LLM generates prose.
All clinical facts come from prior tool outputs — LLM only formats/narrates.
LLM is not trusted to make clinical decisions. It is trusted to write clearly.

Produces: attending-ready clinical alert + shift handoff note
Audience: on-call physician / incoming ICU team
Format: SBAR (Situation, Background, Assessment, Recommendation)
"""

import json
import os
from typing import Annotated
from mcp.server.fastmcp import Context
from pydantic import Field
from groq import AsyncGroq
from mcp_utilities import create_text_response


def _build_synthesis_prompt(
    vitals_data: dict,
    detection_data: dict,
    bundle_data: dict | None,
) -> str:
    """
    Constructs the Groq prompt. All clinical numbers come from tool outputs.
    Groq's job: convert structured JSON into clinical prose. Nothing more.
    """

    # Pull key facts deterministically from JSON
    tier   = detection_data.get("sepsis_risk_tier", "UNKNOWN")
    severity = detection_data.get("alert_severity", "UNKNOWN")
    qsofa  = detection_data.get("scores", {}).get("qsofa", {})
    sirs   = detection_data.get("scores", {}).get("sirs", {})
    sofa   = detection_data.get("scores", {}).get("sofa_estimated", {})
    actions = detection_data.get("time_sensitive_actions", [])
    evidence = detection_data.get("evidence_basis", [])
    pa_medication = detection_data.get("pa_medication", "broad-spectrum antibiotic")
    pa_cpt = detection_data.get("pa_cpt_code", "")
    allergies = detection_data.get("antibiotic_allergy_alert", []) or []
    attending = detection_data.get("attending_physician", "attending physician")
    attending_npi = detection_data.get("attending_npi", "")

    # Vitals snapshot (latest)
    vs = vitals_data.get("vitals_snapshot", {})
    labs = vitals_data.get("labs_snapshot", {})
    trends = vitals_data.get("trend_analysis", {})
    clinical_ctx = vitals_data.get("clinical_context", {})
    source = clinical_ctx.get("suspected_source", "unknown")

    # Bundle status
    bundle_urgency = ""
    bundle_compliance = ""
    pa_bridge = ""
    if bundle_data:
        bundle_urgency = bundle_data.get("bundle_urgency", "")
        compliance = bundle_data.get("compliance_summary", {})
        bundle_compliance = (
            f"Bundle compliance: {compliance.get('compliance_pct', 0)}% "
            f"({compliance.get('elements_completed', 0)}/{compliance.get('elements_total', 0)} elements). "
            f"Hour-1 window: {bundle_data.get('hour_1_window_remaining_minutes', 0)} min remaining."
        )
        pa_info = bundle_data.get("pa_authorization_bridge", {})
        if pa_info and pa_info.get("pa_required"):
            pa_bridge = (
                f"PA AUTHORIZATION REQUIRED for {pa_info.get('medication', pa_medication)} "
                f"(CPT: {pa_info.get('cpt_code', pa_cpt)}). "
                f"PA is currently {'BLOCKING' if pa_info.get('blocking_antibiotic_bundle') else 'pending'}."
            )

    # Format vitals for the prompt (extract actual numbers, not full JSON)
    def v(snapshot_key: str, unit: str = "") -> str:
        val = vs.get(snapshot_key, {}).get("value")
        status = vs.get(snapshot_key, {}).get("status", "")
        if val is None:
            return "unavailable"
        flag = " [ABNORMAL]" if status in ("HIGH", "LOW", "CRITICAL") else ""
        return f"{val}{unit}{flag}"

    def l(lab_key: str, unit: str = "") -> str:
        val = labs.get(lab_key, {}).get("value")
        status = labs.get(lab_key, {}).get("status", "")
        if val is None:
            return "unavailable"
        flag = " [ABNORMAL]" if status in ("HIGH", "LOW", "CRITICAL") else ""
        return f"{val}{unit}{flag}"

    vitals_summary = (
        f"BP: {v('systolic_bp')} mmHg systolic (MAP: {v('map')} mmHg), "
        f"HR: {v('heart_rate')} bpm, RR: {v('respiratory_rate')}/min, "
        f"Temp: {v('temperature_c')}°C, SpO2: {v('spo2')}%, GCS: {v('gcs')}"
    )
    labs_summary = (
        f"Lactate: {l('lactate_mmol_l')} mmol/L, WBC: {l('wbc_k_ul')} K/uL, "
        f"Bands: {l('bands_percent')}%, Creatinine: {l('creatinine_mg_dl')} mg/dL, "
        f"Platelets: {l('platelet_k_ul')} K/uL, Procalcitonin: {l('procalcitonin_ng_ml')} ng/mL"
    )

    prompt = f"""You are a clinical documentation assistant. Your ONLY job is to convert the structured clinical data below into a clear, professional SBAR-format attending alert note.

RULES:
- Use ONLY the facts provided. Do not invent, infer, or add any clinical data.
- Do not provide clinical recommendations beyond what is listed in the TIME_SENSITIVE_ACTIONS.
- Write at the level of a board-certified intensivist reading a concise handoff note.
- The note must be actionable within 30 seconds of reading.
- Output plain text. No markdown headers. Use SBAR section labels on separate lines.
- Maximum 350 words.

CLINICAL DATA:
SEPSIS TIER: {tier} | SEVERITY: {severity}
SCORES: qSOFA {qsofa.get('total', 'N/A')}/3 (high risk: {qsofa.get('high_risk', 'N/A')}) | SIRS {sirs.get('total', 'N/A')}/4 | Estimated SOFA {sofa.get('total', 'N/A')} (floor estimate)
VITALS (latest): {vitals_summary}
LABS: {labs_summary}
TREND: SBP {trends.get('systolic_bp', 'N/A')}, HR {trends.get('heart_rate', 'N/A')}, SpO2 {trends.get('spo2', 'N/A')}, GCS {trends.get('gcs', 'N/A')}
SUSPECTED SOURCE: {source}
ALLERGIES: {'; '.join(allergies) if allergies else 'None flagged'}
ATTENDING: {attending} NPI {attending_npi}
BUNDLE STATUS: {bundle_compliance or 'Not tracked'}
PA AUTHORIZATION: {pa_bridge or 'Not indicated'}
TIME-SENSITIVE ACTIONS: {chr(10).join(f'  {i+1}. {a}' for i, a in enumerate(actions))}
EVIDENCE: {'; '.join(evidence)}

Write the SBAR note now:"""

    return prompt


async def generate_shift_handoff(
    vitals_data: Annotated[
        str | dict,
        Field(description="Full JSON output from MonitorVitalsPattern tool (string or object)."),
    ],
    detection_output: Annotated[
        str | dict,
        Field(description="Full JSON output from DetectDeteriorationAlert tool (string or object)."),
    ],
    bundle_output: Annotated[
        str | dict | None,
        Field(description="JSON output from TrackSepsisBundle tool (string or object). Optional but recommended."),
    ] = None,
    ctx: Context = None,
) -> str:
    """
    Generates an attending-ready SBAR clinical alert and shift handoff note.
    Synthesizes outputs from MonitorVitalsPattern, DetectDeteriorationAlert,
    and optionally TrackSepsisBundle into structured clinical prose.

    LLM (Groq) is used ONLY to format and narrate pre-scored structured data.
    No clinical scoring or decision-making is delegated to the LLM.
    """

    # ── 1. Parse inputs ────────────────────────────────────────────────────
    def safe_parse(raw: str | None, label: str) -> dict | None:
        if not raw:
            return None
        try:
            return json.loads(raw) if isinstance(raw, str) else raw
        except json.JSONDecodeError as e:
            return {"error": f"parse_error in {label}: {str(e)}"}

    vitals  = safe_parse(vitals_data, "vitals_data")
    alert   = safe_parse(detection_output, "detection_output")
    bundle  = safe_parse(bundle_output, "bundle_output")

    for label, parsed in [("vitals_data", vitals), ("detection_output", alert)]:
        if parsed is None or parsed.get("error"):
            return create_text_response(
                json.dumps({
                    "error": f"invalid_{label}",
                    "message": f"Could not parse {label}. Pass exact JSON string from prior tool.",
                    "detail": parsed,
                })
            )

    # ── 2. Check if alert is significant enough to generate handoff ────────
    tier = alert.get("sepsis_risk_tier", "MONITOR")
    if tier == "MONITOR":
        return create_text_response(
            json.dumps({
                "message": "Sepsis tier is MONITOR — no attending handoff generated.",
                "recommendation": "Continue routine monitoring. Reassess in 4 hours.",
                "sepsis_risk_tier": tier,
            })
        )

    # ── 3. Build prompt and call Groq ──────────────────────────────────────
    prompt = _build_synthesis_prompt(vitals, alert, bundle)

    groq_client = AsyncGroq(api_key=os.environ["GROQ_API_KEY"])

    try:
        response = await groq_client.chat.completions.create(
            model="llama-3.3-70b-versatile",
            messages=[
                {
                    "role": "system",
                    "content": (
                        "You are a clinical documentation assistant at an academic medical center. "
                        "You convert structured clinical data into clear SBAR-format handoff notes. "
                        "You never invent clinical facts. You never add recommendations beyond what you are given."
                    ),
                },
                {"role": "user", "content": prompt},
            ],
            temperature=0.2,  # Low temp — factual, not creative
            max_tokens=800,
        )
        handoff_narrative = response.choices[0].message.content.strip()
    except Exception as e:
        # Groq failure: return structured fallback (no narrative)
        handoff_narrative = (
            f"[GROQ GENERATION FAILED: {str(e)}]\n\n"
            "FALLBACK SUMMARY:\n"
            f"Sepsis Tier: {tier} | Severity: {alert.get('alert_severity')}\n"
            f"qSOFA: {alert.get('scores', {}).get('qsofa', {}).get('total', 'N/A')}/3\n"
            f"Actions: {'; '.join(alert.get('time_sensitive_actions', []))}"
        )

    # ── 4. Verification step — confirm key facts are in the narrative ──────
    # Catches hallucinated numbers by checking actual values appear in output
    verification_flags = []
    checks = [
        ("qsofa_score", str(alert.get("scores", {}).get("qsofa", {}).get("total", ""))),
        ("sepsis_tier", tier),
        ("severity", alert.get("alert_severity", "")),
    ]
    for check_name, expected_value in checks:
        if expected_value and expected_value.lower() not in handoff_narrative.lower():
            verification_flags.append(
                f"{check_name}: expected '{expected_value}' in narrative"
            )

    # ── 5. Assemble output ─────────────────────────────────────────────────
    result = {
        "patient_id": alert.get("patient_id", "unknown"),
        "handoff_type": "SEPSIS_ALERT_SBAR",
        "sepsis_risk_tier": tier,
        "alert_severity": alert.get("alert_severity"),
        "attending_physician": alert.get("attending_physician"),
        "attending_npi": alert.get("attending_npi"),
        "narrative": handoff_narrative,
        "pa_authorization_indicated": alert.get("pa_authorization_indicated", False),
        "pa_medication": alert.get("pa_medication"),
        "pa_cpt_code": alert.get("pa_cpt_code"),
        "bundle_compliance_pct": (
            bundle.get("compliance_summary", {}).get("compliance_pct")
            if bundle else None
        ),
        "narrative_verification": {
            "flags": verification_flags,
            "passed": len(verification_flags) == 0,
        },
        "generated_by": "Groq llama-3.3-70b-versatile — narrative only, scoring delegated to Python",
        "disclaimer": (
            "This alert is AI-generated from clinical document data. "
            "All clinical decisions require attending physician review. "
            "Synthetic/de-identified data only. Not for use with real PHI."
        ),
    }

    return create_text_response(json.dumps(result, indent=2))