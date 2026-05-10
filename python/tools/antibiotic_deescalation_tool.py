"""
RecommendAntibioticDeEscalation — Sepsis MCP Tool
Reads culture results from DocumentReference, applies IDSA-aligned
pathogen → antibiotic mapping, recommends de-escalation from broad-spectrum
empiric therapy to targeted narrow-spectrum antibiotic.
Checks whether the narrower antibiotic requires prior authorization.

LLM usage: ONLY for text → structured culture data extraction.
All de-escalation decision logic: deterministic Python.

Clinical basis:
  - IDSA/SCCM Surviving Sepsis Campaign 2026 Guidelines
  - IDSA Antimicrobial Stewardship Guidelines 2023
  - Harvard PINC AI study: de-escalation occurs in only 29.5% of
    appropriate cases nationally (124,577 patients, 236 US hospitals, 2025)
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

# ─────────────────────────────────────────────────────────────────────────────
# IDSA-ALIGNED PATHOGEN → DE-ESCALATION MAP
# Source: IDSA Antimicrobial Stewardship Guidelines 2023, IDSA UTI Guidelines 2024,
#         ATS/IDSA CAP Guidelines, IDSA MRSA Guidelines 2023
# ─────────────────────────────────────────────────────────────────────────────
DEESCALATION_MAP = {
    "escherichia coli": {
        "preferred": "Ceftriaxone 1g IV q24h",
        "oral_step_down": "Ciprofloxacin 500mg PO BID (if susceptible)",
        "spectrum": "narrow",
        "rationale": (
            "E.coli: Ceftriaxone provides adequate coverage if sensitive. "
            "No carbapenem required for non-ESBL strains. "
            "Reserve Meropenem for ESBL producers or pan-resistant organisms."
        ),
        "reference": "IDSA UTI Guidelines 2024; IDSA Antimicrobial Stewardship Guidelines 2023",
    },
    "klebsiella pneumoniae": {
        "preferred": "Ceftriaxone 1g IV q24h",
        "oral_step_down": "Ciprofloxacin 500mg PO BID (if susceptible)",
        "spectrum": "narrow",
        "rationale": (
            "K.pneumoniae (non-ESBL): Ceftriaxone appropriate if sensitive. "
            "Reserve carbapenems strictly for ESBL-producing or carbapenem-resistant strains."
        ),
        "reference": "IDSA Antimicrobial Stewardship Guidelines 2023",
    },
    "proteus mirabilis": {
        "preferred": "Ceftriaxone 1g IV q24h",
        "oral_step_down": "Amoxicillin-clavulanate 875mg PO BID (if susceptible)",
        "spectrum": "narrow",
        "rationale": "P.mirabilis: Ceftriaxone or ampicillin-sulbactam if sensitive. Intrinsically resistant to tetracyclines/colistin.",
        "reference": "IDSA UTI Guidelines 2024",
    },
    "staphylococcus aureus": {
        "preferred": "Cefazolin 2g IV q8h (MSSA) OR continue Vancomycin (MRSA)",
        "oral_step_down": "Dicloxacillin 500mg PO QID (MSSA, if hemodynamically stable)",
        "spectrum": "narrow",
        "rationale": (
            "MSSA bacteremia: de-escalate from broad-spectrum to beta-lactam. "
            "Cefazolin or nafcillin superior to vancomycin for MSSA (Fowler NEJM 2006). "
            "MRSA: continue vancomycin or daptomycin."
        ),
        "reference": "IDSA MRSA Guidelines 2023; Fowler et al. NEJM 2006",
    },
    "mssa": {
        "preferred": "Cefazolin 2g IV q8h OR Nafcillin 2g IV q4h",
        "oral_step_down": "Dicloxacillin 500mg PO QID",
        "spectrum": "narrow",
        "rationale": "MSSA: beta-lactam superior to vancomycin. Cefazolin preferred for tolerability.",
        "reference": "IDSA MRSA Guidelines 2023",
    },
    "streptococcus pneumoniae": {
        "preferred": "Amoxicillin 1g IV/PO TID (if penicillin-susceptible)",
        "oral_step_down": "Amoxicillin 875mg PO TID",
        "spectrum": "narrow",
        "rationale": "S.pneumoniae CAP: narrow to penicillin/amoxicillin if MIC-susceptible per CLSI breakpoints.",
        "reference": "ATS/IDSA CAP Guidelines 2019",
    },
    "streptococcus agalactiae": {
        "preferred": "Ampicillin 2g IV q4h",
        "oral_step_down": "Amoxicillin 500mg PO TID",
        "spectrum": "narrow",
        "rationale": "Group B Streptococcus: uniformly susceptible to penicillin/ampicillin.",
        "reference": "IDSA Antimicrobial Guidelines",
    },
    "enterococcus faecalis": {
        "preferred": "Ampicillin 2g IV q4h",
        "oral_step_down": "Amoxicillin 500mg PO TID",
        "spectrum": "narrow",
        "rationale": "E.faecalis (non-VRE): ampicillin preferred over vancomycin if susceptible.",
        "reference": "IDSA Antimicrobial Stewardship Guidelines 2023",
    },
    "bacteroides fragilis": {
        "preferred": "Metronidazole 500mg IV q8h",
        "oral_step_down": "Metronidazole 500mg PO TID",
        "spectrum": "narrow",
        "rationale": "B.fragilis: metronidazole provides targeted anaerobic coverage. No broad-spectrum needed.",
        "reference": "IDSA Intraabdominal Infection Guidelines",
    },
}

# Organisms where carbapenem de-escalation is contraindicated
NO_DEESCALATION_ORGANISMS = [
    "kpc", "esbl", "extended-spectrum beta-lactamase",
    "carbapenem-resistant", "cre", "klebsiella pneumoniae carbapenemase",
    "acinetobacter baumannii", "pseudomonas aeruginosa",
    "stenotrophomonas", "mrsa", "methicillin-resistant staphylococcus",
    "vre", "vancomycin-resistant enterococcus",
]

# Narrow antibiotics that typically do NOT require PA from major payers
NO_PA_NARROW = [
    "ceftriaxone", "cefazolin", "ampicillin", "amoxicillin",
    "metronidazole", "ciprofloxacin", "nafcillin", "dicloxacillin",
    "penicillin",
]


async def _groq_extract_culture_data(clinical_text: str) -> dict:
    """Extract culture results and current antibiotic from combined clinical notes."""
    client = AsyncGroq(api_key=os.environ["GROQ_API_KEY"])

    system_prompt = (
        "You are a clinical microbiology data extraction engine. "
        "Extract culture results and antibiotic therapy from the clinical note. "
        "Return ONLY valid JSON. No markdown. No explanation."
    )

    user_prompt = f"""Extract microbiology and antibiotic data.

REQUIRED JSON SCHEMA:
{{
  "current_empiric_antibiotic": "<drug currently being given, or null>",
  "culture_results": [
    {{
      "specimen_type": "<blood/urine/sputum/wound/other>",
      "organism": "<organism full name, or null>",
      "sensitivities": {{
        "sensitive": ["<drug>"],
        "intermediate": ["<drug>"],
        "resistant": ["<drug>"]
      }},
      "culture_date": "<date or null>",
      "result_status": "<final/preliminary/pending>"
    }}
  ],
  "infection_source": "<suspected source>",
  "clinical_improvement": <true or false or null>,
  "patient_allergies": ["<allergy>"]
}}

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
                max_tokens=1500,
            )
            raw = resp.choices[0].message.content.strip()
            if raw.startswith("```"):
                raw = raw.split("```")[1]
                if raw.startswith("json"):
                    raw = raw[4:]
            return json.loads(raw.strip())
        except json.JSONDecodeError:
            if attempt == 0:
                user_prompt = "CRITICAL: Return ONLY the JSON object. Nothing else.\n\n" + user_prompt
                continue
            return {"error": "JSON parse failed after retry", "culture_results": []}
    return {"error": "extraction failed", "culture_results": []}


def _build_recommendation(organism: str, sensitivities: dict, current_antibiotic: str, allergies: list) -> dict:
    """
    Deterministic IDSA-aligned de-escalation decision.
    Returns structured recommendation dict.
    """
    org_lower = (organism or "").lower().strip()

    # Check for resistant/no-deescalation organisms first
    for pattern in NO_DEESCALATION_ORGANISMS:
        if pattern in org_lower:
            return {
                "recommendation": "CONTINUE_BROAD_SPECTRUM",
                "organism": organism,
                "reason": (
                    f"Resistant or high-risk organism detected: {organism}. "
                    "Carbapenem therapy should continue. Infectious Disease consult recommended."
                ),
                "preferred_narrow": None,
                "pa_check_needed": False,
                "reference": "IDSA/SCCM Antimicrobial Stewardship Guidelines",
            }

    # Find matching de-escalation guidance
    matched = None
    for key, guidance in DEESCALATION_MAP.items():
        if key in org_lower:
            matched = guidance
            break

    if not matched:
        return {
            "recommendation": "CONSULT_ID",
            "organism": organism,
            "reason": (
                f"Organism '{organism}' not in de-escalation reference table. "
                "Infectious Disease consult recommended for targeted therapy."
            ),
            "preferred_narrow": None,
            "pa_check_needed": False,
            "reference": "IDSA Antimicrobial Stewardship Guidelines 2023",
        }

    # Check sensitivity confirmation
    preferred_drug = matched["preferred"].split(" ")[0].lower()
    sensitive_drugs = [s.lower() for s in sensitivities.get("sensitive", [])]
    sensitivity_confirmed = any(preferred_drug in s for s in sensitive_drugs)

    # Check allergy conflicts
    allergy_lower = [a.lower() for a in (allergies or [])]
    allergy_conflict = False
    conflict_detail = ""
    for allergy in allergy_lower:
        if "penicillin" in allergy and any(x in preferred_drug for x in ["ampicillin", "amoxicillin", "nafcillin", "piperacillin"]):
            allergy_conflict = True
            conflict_detail = f"Penicillin allergy — {matched['preferred']} is a penicillin derivative"
        if "cephalosporin" in allergy and any(x in preferred_drug for x in ["ceftriaxone", "cefazolin"]):
            allergy_conflict = True
            conflict_detail = f"Cephalosporin allergy — {matched['preferred']} is a cephalosporin"

    if allergy_conflict:
        return {
            "recommendation": "ALLERGY_CONFLICT",
            "organism": organism,
            "reason": f"Preferred narrow antibiotic ({matched['preferred']}) conflicts with documented allergy: {conflict_detail}. ID/pharmacy consult required.",
            "preferred_narrow": matched["preferred"],
            "allergy_conflict": conflict_detail,
            "pa_check_needed": False,
            "reference": matched["reference"],
        }

    # PA assessment for narrow antibiotic
    pa_typically_needed = not any(no_pa in preferred_drug for no_pa in NO_PA_NARROW)

    return {
        "recommendation": "DEESCALATE" if sensitivity_confirmed else "DEESCALATE_IF_CONFIRMED_SENSITIVE",
        "organism": organism,
        "current_broad_spectrum_antibiotic": current_antibiotic,
        "preferred_narrow_antibiotic": matched["preferred"],
        "oral_step_down_option": matched["oral_step_down"],
        "sensitivity_confirmed_in_chart": sensitivity_confirmed,
        "rationale": matched["rationale"],
        "pa_typically_needed_for_narrow_antibiotic": pa_typically_needed,
        "pa_assessment": (
            "PA typically NOT required for this narrow antibiotic — most payers cover first-line agents (ceftriaxone, cefazolin, ampicillin)."
            if not pa_typically_needed
            else "Verify PA requirements with payer before switching to this agent."
        ),
        "reference": matched["reference"],
        "stewardship_impact": {
            "aki_risk_reduction": "20% lower AKI risk with de-escalation",
            "icu_readmission_reduction": "41% lower ICU readmission risk",
            "in_hospital_mortality_reduction": "8% lower in-hospital mortality",
            "antimicrobial_resistance": "Reduces carbapenem selection pressure — critical for AMR prevention",
            "source": "Harvard PINC AI study, 124,577 patients, 236 US hospitals (JAMA Internal Medicine 2025)",
        },
    }


async def _get_clinical_notes(patientId: str, fhir_context) -> list[str]:
    """Shared document retrieval — identical pattern to MonitorVitalsPattern."""
    notes: list[str] = []
    try:
        from tools.get_patient_data_tool import get_patient_data as _gpd
        raw = await _gpd(patientId=patientId)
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


async def recommend_antibiotic_deescalation(
    patientId: Annotated[
        str | None,
        Field(description="Patient ID. Optional if FHIR context is active."),
    ] = None,
    ctx: Context = None,
) -> str:
    """
    Reads culture results from patient DocumentReference clinical notes.
    Applies IDSA-aligned pathogen → antibiotic mapping to recommend
    de-escalation from broad-spectrum empiric therapy to targeted narrow-spectrum antibiotic.

    Checks whether the narrower antibiotic requires prior authorization.
    Returns structured stewardship recommendation with clinical evidence.

    Clinical basis: IDSA/SCCM Surviving Sepsis Campaign 2026 Guidelines.
    Gap addressed: De-escalation occurs in only 29.5% of appropriate cases nationally
    (Harvard PINC AI, 124,577 patients, 236 US hospitals, JAMA Internal Medicine 2025).
    De-escalation is associated with: 20% lower AKI, 41% lower ICU readmission,
    8% lower in-hospital mortality.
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
            "message": "No DocumentReference notes found. Upload microbiology report for this patient.",
        }))

    combined = "\n\n---\n\n".join(clinical_notes)
    if len(combined) > 6000:
        combined = combined[:6000]

    extracted = await _groq_extract_culture_data(combined)

    if extracted.get("error"):
        return create_text_response(json.dumps({
            "error": "extraction_failed",
            "detail": extracted["error"],
        }))

    culture_results = extracted.get("culture_results", [])
    current_antibiotic = extracted.get("current_empiric_antibiotic") or "Broad-spectrum empiric therapy"
    allergies = extracted.get("patient_allergies", [])
    infection_source = extracted.get("infection_source")
    clinical_improvement = extracted.get("clinical_improvement")

    final_cultures = [c for c in culture_results if c.get("result_status") in ("final", "preliminary")]
    pending_cultures = [c for c in culture_results if c.get("result_status") == "pending"]

    if not final_cultures and pending_cultures:
        return create_text_response(json.dumps({
            "status": "CULTURES_PENDING",
            "patient_id": patientId,
            "message": "Cultures are still pending. Re-run when final results are available (typically 48-72 hours).",
            "pending_count": len(pending_cultures),
            "recommendation": "Continue current empiric therapy. Reassess at 48-72 hours per SSC 2026.",
        }))

    if not final_cultures:
        return create_text_response(json.dumps({
            "status": "NO_CULTURE_DATA",
            "patient_id": patientId,
            "message": "No finalized culture results found. Upload a microbiology report DocumentReference.",
        }))

    recommendations = []
    for culture in final_cultures:
        organism = culture.get("organism")
        if not organism:
            continue
        rec = _build_recommendation(
            organism,
            culture.get("sensitivities", {}),
            current_antibiotic,
            allergies,
        )
        rec["specimen_type"] = culture.get("specimen_type", "unknown")
        rec["culture_date"] = culture.get("culture_date")
        recommendations.append(rec)

    deescalation_indicated = any(
        r.get("recommendation") in ("DEESCALATE", "DEESCALATE_IF_CONFIRMED_SENSITIVE")
        for r in recommendations
    )

    fhir_task_draft = {
        "resourceType": "Task",
        "status": "requested",
        "intent": "proposal",
        "priority": "routine",
        "code": {
            "coding": [{
                "system": "http://snomed.info/sct",
                "code": "182922004",
                "display": "Antibiotic de-escalation",
            }]
        },
        "description": (
            f"Antibiotic stewardship: de-escalation recommended based on culture results. "
            f"Consider transitioning from {current_antibiotic} to targeted therapy per IDSA guidelines."
        ),
        "note": [{"text": "Requires attending physician approval before medication change."}],
    }

    result = {
        "patient_id": patientId,
        "clinical_basis": "IDSA/SCCM Surviving Sepsis Campaign 2026 — Antibiotic Stewardship",
        "assessment_timing": "Day 3-4 post-admission (standard culture result timeframe)",
        "current_empiric_antibiotic": current_antibiotic,
        "infection_source": infection_source,
        "clinical_improvement": clinical_improvement,
        "cultures_evaluated": len(final_cultures),
        "deescalation_indicated": deescalation_indicated,
        "recommendations": recommendations,
        "national_benchmark": {
            "current_deescalation_rate_nationally": "29.5%",
            "appropriate_deescalation_rate": "~70%",
            "gap": "70.5% of patients who should be de-escalated are not",
            "source": "Harvard PINC AI, 124,577 patients, JAMA Internal Medicine 2025",
        },
        "fhir_task_draft": fhir_task_draft,
        "next_steps": [
            "Review recommendation with attending physician and clinical pharmacist",
            "If de-escalation approved: update MedicationRequest in EHR",
            "Verify PA not required (most payers: NO PA for ceftriaxone/cefazolin/ampicillin)",
            "Consider oral step-down in 24-48 hours if hemodynamically stable",
            "Continue monitoring: temperature, WBC, clinical status",
            "Reassess if any clinical deterioration — do not hesitate to re-escalate",
        ],
    }

    return create_text_response(json.dumps(result, indent=2))