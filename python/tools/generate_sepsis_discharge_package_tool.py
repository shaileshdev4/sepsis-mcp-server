"""
GenerateSepsisDischargePackage — Sepsis MCP Tool
Generates a complete SSC 2026-aligned post-sepsis discharge package:
  1. PCP clinical handoff letter (specialist communication)
  2. Patient education document (plain language, ~6th grade reading level)
  3. 30-day structured follow-up care plan (FHIR CarePlan format)

Clinical basis: Surviving Sepsis Campaign International Guidelines 2026
  "We suggest offering post-critical illness follow-up services"
  "For adult survivors, clinicians should provide information about the hospital
   stay, sepsis and related diagnoses, treatments, and common impairments after
   sepsis in the written and verbal discharge summary."
  "We suggest offering written and verbal sepsis education before hospital discharge"

Gap addressed:
  - 17-35% 30-day readmission rate in sepsis survivors (Cleveland Clinic)
  - 62% of readmissions are infectious causes — largely preventable
  - Annual US cost of sepsis readmissions: $3.5 billion (CHEST Journal)
  - Many patients don't even know they had sepsis (UPenn, Dec 2025)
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


async def _groq_generate_package(clinical_text: str, patient_name: str) -> dict:
    """Generate all three discharge documents from full admission history."""
    client = AsyncGroq(api_key=os.environ["GROQ_API_KEY"])

    system_prompt = (
        "You are a senior intensivist and clinical educator generating a post-sepsis discharge package. "
        "Your outputs will be used directly by physicians and patients. "
        "Be specific, cite the patient's actual clinical details, and be clinically accurate. "
        "Return ONLY valid JSON. No markdown fences. No explanation."
    )

    user_prompt = f"""Generate a complete post-sepsis discharge package for {patient_name} based on their clinical history.

Return EXACTLY this JSON structure:
{{
  "patient_summary": {{
    "name": "<patient name>",
    "age": "<age>",
    "admission_diagnosis": "<primary diagnosis>",
    "infection_source": "<source>",
    "sepsis_severity": "<sepsis/severe sepsis/septic shock>",
    "organ_dysfunction_at_admission": ["<organ: e.g. AKI, altered mentation>"],
    "antibiotics_used": ["<drug name>"],
    "icu_days_estimate": "<number or estimate>",
    "key_allergies": ["<allergy and reaction>"],
    "comorbidities": ["<condition>"]
  }},
  "pcp_handoff_letter": {{
    "subject": "URGENT: Post-Sepsis Discharge — Action Required Within 7 Days",
    "salutation": "Dear Primary Care Provider,",
    "body": "<COMPLETE LETTER. Must include ALL of: (1) What happened — diagnosis, source, severity, dates; (2) Hospital course — key interventions, antibiotics used, duration; (3) Organ dysfunction — which organs, recovery status at discharge; (4) Medication changes — what was started, stopped, or changed and why; (5) Outstanding results — any pending cultures or labs; (6) Specific follow-up labs needed with exact timeframes: CBC at 7 days, CMP at 7 days, procalcitonin at 14 days if antibiotics stopped; (7) Warning signs requiring immediate ED return; (8) Post-sepsis syndrome education — patient counseled. Sign off professionally.>",
    "required_followup_labs": [
      {{"test": "CBC with differential", "timing": "7 days post-discharge", "reason": "Monitor WBC recovery, anemia"}},
      {{"test": "CMP (BMP + LFTs)", "timing": "7 days post-discharge", "reason": "Monitor renal/hepatic recovery from organ dysfunction"}},
      {{"test": "Procalcitonin", "timing": "14 days post-discharge", "reason": "Confirm infection resolution, guide antibiotic completion"}},
      {{"test": "HbA1c", "timing": "30 days if diabetic", "reason": "Reassess glycemic control after sepsis-induced stress hyperglycemia"}}
    ],
    "specialist_referrals_needed": ["<specialist: reason>"],
    "medications_changed_at_discharge": ["<drug: change and reason>"],
    "ed_return_criteria": ["<criterion>"]
  }},
  "patient_education_letter": {{
    "title": "Important: What You Need to Know After Sepsis",
    "opening": "<2-3 sentences. Warm, reassuring. Acknowledge they've been through something serious. 6th grade reading level.>",
    "what_happened_section": "<3-4 simple sentences. Explain sepsis in plain language. What happened in their body. What doctors did to help them. No medical jargon.>",
    "post_sepsis_syndrome_section": "<4-5 sentences. Explain that feeling tired, confused, or weak after sepsis is NORMAL and has a name: post-sepsis syndrome. These feelings can last weeks to months. It is not their fault. They should tell their doctor about these symptoms.>",
    "call_911_immediately_if": [
      "<critical warning sign in plain language>",
      "<critical warning sign>",
      "<critical warning sign>"
    ],
    "call_doctor_same_day_if": [
      "<non-emergency warning sign>",
      "<non-emergency warning sign>"
    ],
    "medication_reminders": ["<medication name: simple instruction>"],
    "followup_appointment_instruction": "<Tell them when and why to see their doctor. Simple language.>",
    "closing_message": "<1-2 sentences. Encouraging. You are getting better. We are here for you.>"
  }},
  "followup_care_plan": {{
    "day_7_actions": [
      "PCP visit — post-sepsis follow-up",
      "Labs: CBC with differential",
      "Labs: CMP (BMP + liver function tests)",
      "Medication reconciliation — confirm antibiotic completion",
      "Review discharge instructions with patient"
    ],
    "day_14_actions": [
      "Labs: Procalcitonin (if antibiotics stopped — confirm infection resolved)",
      "Review any medication changes made at discharge",
      "Screen for post-sepsis syndrome symptoms"
    ],
    "day_30_actions": [
      "PHQ-9 depression/anxiety screening",
      "Cognitive assessment if patient or family reports memory or concentration changes",
      "Functional status assessment — return to baseline activities?",
      "Specialist follow-up if organ dysfunction persisted at discharge"
    ],
    "day_90_actions": [
      "Reassess post-sepsis syndrome symptoms — fatigue, cognitive changes, PTSD",
      "Repeat organ function labs if AKI or liver dysfunction present at discharge",
      "Quality of life assessment"
    ],
    "post_sepsis_syndrome_watch_list": [
      "Persistent fatigue beyond 2 weeks",
      "Memory problems or brain fog",
      "Nightmares or flashbacks about the hospitalization (PTSD)",
      "Depression or anxiety that is new since discharge",
      "Weakness or reduced exercise tolerance",
      "Repeated infections — immune system may be temporarily weakened"
    ],
    "readmission_risk_factors_for_this_patient": ["<specific risk factor from this patient's chart>"],
    "estimated_readmission_risk": "<HIGH/MODERATE/LOW — justify with 1 sentence based on comorbidities and severity>"
  }}
}}

PATIENT CLINICAL HISTORY (all available notes):
{clinical_text}"""

    for attempt in range(2):
        try:
            resp = await client.chat.completions.create(
                model="llama-3.3-70b-versatile",
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                temperature=0.1,
                max_tokens=3500,
            )
            raw = resp.choices[0].message.content.strip()
            if raw.startswith("```"):
                raw = raw.split("```")[1]
                if raw.startswith("json"):
                    raw = raw[4:]
            return json.loads(raw.strip())
        except json.JSONDecodeError:
            if attempt == 0:
                user_prompt = "CRITICAL: Return ONLY the JSON object. No text before or after.\n\n" + user_prompt
                continue
            return {"error": "JSON parse failed after retry"}
    return {"error": "generation failed"}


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


async def generate_sepsis_discharge_package(
    patientId: Annotated[
        str | None,
        Field(description="Patient ID. Optional if FHIR context is active."),
    ] = None,
    ctx: Context = None,
) -> str:
    """
    Generates a complete SSC 2026-aligned post-sepsis discharge package with three components:
      1. PCP clinical handoff letter — specialist-to-specialist communication with
         specific follow-up labs, medication changes, and ED return criteria
      2. Patient education letter — plain language (6th grade), post-sepsis syndrome
         awareness, warning signs, medication reminders
      3. 30-day structured follow-up care plan — day 7/14/30/90 actions in FHIR CarePlan format

    Addresses the 17-35% 30-day readmission rate in sepsis survivors (Cleveland Clinic).
    62% of those readmissions are infectious causes — largely preventable with proper
    discharge education and structured follow-up.

    Clinical basis: Surviving Sepsis Campaign International Guidelines 2026 (SCCM/ESICM):
    "We suggest offering post-critical illness follow-up services" and
    "provide written and verbal sepsis education before hospital discharge."
    (Published March 2026 — most current sepsis guidelines available)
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
            "message": "No clinical notes found. Ensure patient has DocumentReference records uploaded.",
        }))

    # Use all notes — full admission context needed for comprehensive package
    combined = "\n\n--- DOCUMENT BREAK ---\n\n".join(clinical_notes)
    if len(combined) > 7000:
        combined = combined[:7000]

    # Extract patient name for letter personalization
    patient_name = "the patient"
    for note in clinical_notes:
        for line in note.strip().split("\n")[:10]:
            if "Patient:" in line:
                candidate = line.split("Patient:")[-1].strip().split("|")[0].strip()
                if candidate:
                    patient_name = candidate
                    break
        if patient_name != "the patient":
            break

    package = await _groq_generate_package(combined, patient_name)

    if package.get("error"):
        return create_text_response(json.dumps({
            "error": "generation_failed",
            "detail": package["error"],
            "patient_id": patientId,
        }))

    # Build FHIR CarePlan from structured follow-up plan
    followup = package.get("followup_care_plan", {})
    care_plan_activities = []
    for timeframe, task_list in [
        ("Day 7 post-discharge", followup.get("day_7_actions", [])),
        ("Day 14 post-discharge", followup.get("day_14_actions", [])),
        ("Day 30 post-discharge", followup.get("day_30_actions", [])),
        ("Day 90 post-discharge", followup.get("day_90_actions", [])),
    ]:
        for task in task_list:
            care_plan_activities.append({
                "detail": {
                    "description": task,
                    "status": "not-started",
                    "scheduledString": timeframe,
                }
            })

    fhir_care_plan_draft = {
        "resourceType": "CarePlan",
        "status": "active",
        "intent": "plan",
        "title": "Post-Sepsis 90-Day Follow-Up Care Plan",
        "description": (
            "Structured post-sepsis follow-up plan per Surviving Sepsis Campaign "
            "International Guidelines 2026 (SCCM/ESICM). "
            "Human clinician review required before implementation."
        ),
        "subject": {"reference": f"Patient/{patientId}"},
        "activity": care_plan_activities,
        "note": [{
            "text": (
                "Generated by Sepsis Early Warning + PA Orchestration System. "
                "Per SSC 2026: 'Offer post-critical illness follow-up services' and "
                "'provide written and verbal sepsis education before discharge.' "
                "All components require clinician review before delivery to patient."
            )
        }],
    }

    result = {
        "patient_id": patientId,
        "package_generated": True,
        "generation_basis": "Surviving Sepsis Campaign International Guidelines 2026 (SCCM/ESICM, published March 2026)",
        "ssc_2026_recommendations_addressed": [
            "Suggest offering post-critical illness follow-up services",
            "Provide written and verbal sepsis education before discharge",
            "Discharge plans should include follow-up for patients with new impairments",
            "Offer mental health support services after hospital discharge",
            "Shared decision-making with patient and family in discharge planning",
        ],
        "three_components_generated": [
            "PCP clinical handoff letter",
            "Patient education letter (plain language)",
            "30-day structured follow-up care plan (FHIR CarePlan format)",
        ],
        "patient_summary": package.get("patient_summary", {}),
        "pcp_handoff_letter": package.get("pcp_handoff_letter", {}),
        "patient_education_letter": package.get("patient_education_letter", {}),
        "followup_care_plan": package.get("followup_care_plan", {}),
        "fhir_care_plan_draft": fhir_care_plan_draft,
        "readmission_context": {
            "national_30_day_readmission_rate": "17-35% of sepsis survivors",
            "primary_cause_of_readmission": "62% infectious — largely preventable",
            "annual_us_cost": "$3.5 billion (CHEST Journal)",
            "key_prevention_strategies": [
                "Discharge education + structured follow-up within 7 days",
                "PCP informed with specific lab orders and warning signs",
                "Patient aware of post-sepsis syndrome symptoms",
                "Clear 911 criteria communicated before discharge",
            ],
            "awareness_gap": (
                "Many sepsis survivors are not told they had sepsis — "
                "unaware patients had higher readmission rates (UPenn School of Nursing, Dec 2025)"
            ),
        },
        "important_disclaimer": (
            "All documents require clinician review and approval before delivery to patient or PCP. "
            "Not a substitute for clinical judgment. "
            "Personalize based on current clinical assessment at time of discharge."
        ),
    }

    return create_text_response(json.dumps(result, indent=2))