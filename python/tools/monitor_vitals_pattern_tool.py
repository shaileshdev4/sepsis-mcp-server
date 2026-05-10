"""
MonitorVitalsPattern — Tool 1 of Sepsis Early Warning Suite
Fetches patient's DocumentReference, uses Groq to extract structured vitals/labs
from clinical notes text, then applies deterministic threshold scoring + trend analysis.

LLM usage: ONLY for text → structured JSON extraction.
All threshold logic and trend math: pure Python.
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

DEBUG_SEPSIS_PIPELINE = os.getenv("DEBUG_SEPSIS_PIPELINE", "0").lower() in ("1", "true", "yes", "on")


def _debug_log(stage: str, **kwargs) -> None:
    if not DEBUG_SEPSIS_PIPELINE:
        return
    try:
        payload = json.dumps(kwargs, default=str)
    except Exception:
        payload = str(kwargs)
    print(f"[SEPSIS_DEBUG] {stage} | {payload}")


# ─────────────────────────────────────────────
# CLINICAL THRESHOLDS — Sepsis-3 + standard ICU
# ─────────────────────────────────────────────
THRESHOLDS = {
    "systolic_bp":        {"low": 100},          # qSOFA + septic shock
    "map":                {"low": 65},            # Septic shock (Singer 2016)
    "heart_rate":         {"high": 90},           # SIRS
    "respiratory_rate":   {"high": 22},           # qSOFA cutoff
    "temperature_c":      {"low": 36.0, "high": 38.3},  # SIRS fever/hypothermia
    "spo2":               {"low": 95},            # Respiratory compromise
    "gcs":                {"low": 15},            # Any deviation = SOFA CNS ≥1
    "lactate_mmol_l":     {"high": 2.0, "critical": 4.0},   # Sepsis-3 shock threshold
    "wbc_k_ul":           {"low": 4.0, "high": 12.0},       # SIRS leukocytosis
    "bands_percent":      {"high": 10.0},         # Left shift / immature granulocytes
    "creatinine_mg_dl":   {"high": 1.2},          # SOFA renal (baseline departure)
    "platelet_k_ul":      {"low": 150},           # SOFA coagulation
    "bilirubin_mg_dl":    {"high": 1.2},          # SOFA liver
    "procalcitonin_ng_ml":{"high": 0.5},          # Bacterial infection marker
}


def _compute_map(systolic: float | None, diastolic: float | None) -> float | None:
    """MAP = DBP + (SBP - DBP) / 3"""
    if systolic is None or diastolic is None:
        return None
    return round(diastolic + (systolic - diastolic) / 3, 1)


def _check_threshold(param: str, value: float | None) -> dict:
    """Returns status dict for a single vital/lab value."""
    if value is None:
        return {"value": None, "status": "UNKNOWN", "threshold": "N/A"}

    rules = THRESHOLDS.get(param, {})
    status = "NORMAL"
    threshold_note = "Within normal range"

    if "critical" in rules and value >= rules["critical"]:
        status = "CRITICAL"
        threshold_note = f">={rules['critical']} (critical)"
    elif "high" in rules and value >= rules["high"]:
        status = "HIGH"
        threshold_note = f">={rules['high']}"
    elif "low" in rules and value <= rules["low"]:
        status = "LOW"
        threshold_note = f"<={rules['low']}"

    # Temperature: check both bounds
    if param == "temperature_c":
        if value > rules.get("high", 99):
            status = "HIGH"
            threshold_note = f">{rules['high']}°C (fever)"
        elif value < rules.get("low", 0):
            status = "LOW"
            threshold_note = f"<{rules['low']}°C (hypothermia)"

    return {"value": value, "status": status, "threshold": threshold_note}


def _compute_trends(vitals_series: list[dict]) -> dict:
    """
    Given ordered list of vitals readings (oldest→newest),
    compute directional trend for each parameter.
    Uses first vs last value. Returns RISING/FALLING/STABLE/INSUFFICIENT_DATA.
    """
    if not vitals_series or len(vitals_series) < 2:
        return {"note": "Insufficient serial readings for trend analysis"}

    trend_params = [
        "systolic_bp", "heart_rate", "respiratory_rate",
        "temperature_c", "spo2", "gcs"
    ]
    trends = {}
    first = vitals_series[0]
    last = vitals_series[-1]

    for param in trend_params:
        v_first = first.get(param)
        v_last = last.get(param)
        if v_first is None or v_last is None:
            trends[param] = "INSUFFICIENT_DATA"
            continue
        delta = v_last - v_first
        # Normalize by number of readings as proxy for time
        n = len(vitals_series) - 1
        rate = delta / n if n > 0 else 0
        if abs(rate) < 0.5:
            trends[param] = "STABLE"
        elif rate > 0:
            # For GCS and SpO2: rising is good; for others: rising is bad
            if param in ("gcs", "spo2"):
                trends[param] = "IMPROVING"
            else:
                trends[param] = "RISING"
        else:
            if param in ("gcs", "spo2"):
                trends[param] = "DETERIORATING"
            else:
                trends[param] = "FALLING"

    trends["readings_count"] = len(vitals_series)
    trends["first_reading"] = first.get("time", "unknown")
    trends["last_reading"] = last.get("time", "unknown")
    return trends


def _extract_latest_vitals(vitals_series: list[dict]) -> dict:
    """Return the most recent (last) entry from the series."""
    if not vitals_series:
        return {}
    latest = vitals_series[-1]
    if latest.get("map") is None:
        latest["map"] = _compute_map(latest.get("systolic_bp"), latest.get("diastolic_bp"))
    return latest


async def _groq_extract_vitals(clinical_text: str) -> dict:
    """
    Sends clinical note text to Groq.
    Returns structured vitals + labs JSON.
    Retries once with stricter prompt if first attempt fails JSON parse.
    """
    _debug_log(
        "groq_extract:start",
        text_length=len(clinical_text or ""),
        text_preview=(clinical_text or "")[:600],
    )
    client = AsyncGroq(api_key=os.environ["GROQ_API_KEY"])

    system_prompt = """You are a clinical data extraction engine.
Extract ALL vital signs and laboratory values from the provided clinical note.
Return ONLY valid JSON. No markdown fences. No explanation. No preamble.
If a value appears multiple times (serial readings), include ALL occurrences in vitals_series ordered earliest to latest.
For blood pressure, extract systolic and diastolic separately.
Use null for any value not present in the document."""

    user_prompt = f"""Extract vitals and labs from this clinical note.

REQUIRED JSON SCHEMA (do not add extra keys):
{{
  "vitals_series": [
    {{
      "time": "<time string, e.g. 06:00>",
      "systolic_bp": <number or null>,
      "diastolic_bp": <number or null>,
      "heart_rate": <number or null>,
      "respiratory_rate": <number or null>,
      "temperature_c": <number or null>,
      "spo2": <number or null>,
      "gcs": <number or null>
    }}
  ],
  "labs": {{
    "wbc_k_ul": <number or null>,
    "bands_percent": <number or null>,
    "lactate_mmol_l": <number or null>,
    "creatinine_mg_dl": <number or null>,
    "platelet_k_ul": <number or null>,
    "bilirubin_mg_dl": <number or null>,
    "procalcitonin_ng_ml": <number or null>,
    "hemoglobin_g_dl": <number or null>,
    "bicarbonate_meq_l": <number or null>,
    "glucose_mg_dl": <number or null>
  }},
  "allergies": ["<allergy string>"],
  "current_medications": ["<medication string>"],
  "suspected_infection_source": "<string or null>",
  "pa_required": <true or false>,
  "pa_medication": "<string or null>",
  "pa_cpt_code": "<string or null>",
  "attending_physician": "<name or null>",
  "attending_npi": "<NPI or null>",
  "institution": "<name or null>"
}}

CLINICAL NOTE:
{clinical_text}"""

    for attempt in range(2):
        try:
            _debug_log("groq_extract:request", attempt=attempt + 1, model="llama-3.3-70b-versatile")
            response = await client.chat.completions.create(
                model="llama-3.3-70b-versatile",
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                temperature=0.0,
                max_tokens=2000,
            )
            raw = response.choices[0].message.content.strip()
            _debug_log(
                "groq_extract:response",
                attempt=attempt + 1,
                raw_length=len(raw),
                raw_preview=raw[:800],
            )
            # Strip any accidental markdown fences
            if raw.startswith("```"):
                raw = raw.split("```")[1]
                if raw.startswith("json"):
                    raw = raw[4:]
            parsed = json.loads(raw.strip())
            _debug_log(
                "groq_extract:parsed",
                keys=list(parsed.keys()) if isinstance(parsed, dict) else [],
                vitals_series_count=len(parsed.get("vitals_series", [])) if isinstance(parsed, dict) else 0,
                has_labs=bool(parsed.get("labs")) if isinstance(parsed, dict) else False,
            )
            return parsed
        except json.JSONDecodeError:
            _debug_log("groq_extract:json_decode_error", attempt=attempt + 1)
            if attempt == 0:
                # Retry with even more explicit instruction
                user_prompt = "CRITICAL: Return ONLY the JSON object. Nothing else. No text before or after.\n\n" + user_prompt
                continue
            return {
                "vitals_series": [],
                "labs": {},
                "allergies": [],
                "current_medications": [],
                "error": "Groq extraction failed after retry — malformed JSON",
                "extraction_confidence": 0.0,
            }
    return {}


async def monitor_vitals_pattern(
    get_patient_documents_output: Annotated[
        str | dict | None,
        Field(
            description=(
                "Optional raw output from GetPatientDocuments. Accepts either the raw JSON string "
                "or the full tool result object. If present, Documents[].Text is used as primary "
                "clinical note source."
            )
        ),
    ] = None,
    patientId: Annotated[
        str | None,
        Field(description="Patient ID. Optional if FHIR context is active."),
    ] = None,
    time_window_hours: Annotated[
        int,
        Field(description="How many hours of vitals to analyze. Default 24.", ge=1, le=72),
    ] = 24,
    ctx: Context = None,
) -> str:
    """
    Fetches patient clinical documents from FHIR DocumentReference,
    extracts structured vital signs and lab values using Groq,
    applies deterministic clinical threshold scoring and trend analysis.

    Returns JSON with:
    - vitals_snapshot: latest values with threshold status
    - labs_snapshot: latest labs with threshold status
    - trend_analysis: directional trends from serial readings
    - critical_flags: list of clinically significant abnormalities
    - abnormal_count, missing parameters, extraction confidence
    """

    _debug_log(
        "monitor_vitals_pattern:start",
        patientId=patientId,
        time_window_hours=time_window_hours,
        has_get_patient_documents_output=bool(get_patient_documents_output),
    )

    # ── 1. Resolve patient ID ──────────────────────────────────────────────
    if not patientId:
        patientId = get_patient_id_if_context_exists(ctx)
        _debug_log("patient_context:resolved", patientId=patientId)
        if not patientId:
            return create_text_response(
                json.dumps({"error": "no_patient_context",
                            "message": "No patient ID available. Ensure FHIR context extension is enabled on the BYO agent."})
            )

    # ── 2. Get FHIR context ────────────────────────────────────────────────
    fhir_context = get_fhir_context(ctx)
    _debug_log("fhir_context:resolved", has_context=bool(fhir_context), url=(fhir_context.url if fhir_context else None))
    if not fhir_context:
        return create_text_response(
            json.dumps({"error": "no_fhir_context",
                        "message": "FHIR context unavailable. Enable SHARP context extension on the agent."})
        )

    # ── 3. Reuse GetPatientData first (PA-style shared path) ───────────────
    # If clinical_notes_text is available, use it directly.
    # If empty (common when docs are URL-attached), fallback to direct
    # DocumentReference attachment resolution below.
    clinical_notes: list[str] = []
    doc_debug: list[dict] = []  # For troubleshooting empty docs

    # ── 3a. If caller already has GetPatientDocuments output, use it first ─
    if get_patient_documents_output:
        try:
            payload = (
                json.loads(get_patient_documents_output)
                if isinstance(get_patient_documents_output, str)
                else get_patient_documents_output
            )

            # Accept multiple shapes:
            # 1) {"Documents":[...]}
            # 2) full tool envelope: {"content":[{"text":"{\"Documents\":[...]}"}], ...}
            # 3) {"structuredContent":{"result":"{\"Documents\":[...]}"}}
            documents = []
            if isinstance(payload, dict):
                if isinstance(payload.get("Documents"), list):
                    documents = payload.get("Documents", [])
                elif isinstance(payload.get("content"), list):
                    for item in payload["content"]:
                        txt = item.get("text") if isinstance(item, dict) else None
                        if isinstance(txt, str) and txt.strip():
                            try:
                                parsed_inner = json.loads(txt)
                                if isinstance(parsed_inner, dict) and isinstance(parsed_inner.get("Documents"), list):
                                    documents = parsed_inner["Documents"]
                                    break
                            except Exception:
                                continue
                if not documents and isinstance(payload.get("structuredContent"), dict):
                    result_raw = payload["structuredContent"].get("result")
                    if isinstance(result_raw, str):
                        try:
                            parsed_result = json.loads(result_raw)
                            if isinstance(parsed_result, dict) and isinstance(parsed_result.get("Documents"), list):
                                documents = parsed_result["Documents"]
                        except Exception:
                            pass

            for d in documents:
                if isinstance(d, dict):
                    txt = d.get("Text")
                    if isinstance(txt, str) and txt.strip():
                        clinical_notes.append(txt)
            _debug_log(
                "get_patient_documents_output:notes",
                notes_count=len(clinical_notes),
                sample_lengths=[len(n) for n in clinical_notes[:3]],
            )
            doc_debug.append(
                {
                    "path": "get_patient_documents_output",
                    "clinical_notes_count": len(clinical_notes),
                }
            )
        except Exception as e:
            _debug_log("get_patient_documents_output:parse_failed", error=str(e))
            doc_debug.append({"path": "get_patient_documents_output_failed", "error": str(e)})

    try:
        patient_data_raw = await get_patient_data(patientId=patientId, ctx=ctx)
        patient_data_obj = json.loads(patient_data_raw) if isinstance(patient_data_raw, str) else patient_data_raw
        notes = patient_data_obj.get("clinical_notes_text", []) if isinstance(patient_data_obj, dict) else []
        if isinstance(notes, list):
            # IMPORTANT: Do not overwrite notes already recovered from
            # GetPatientDocuments output (PA-style upstream pass-through).
            from_patient_data = [n for n in notes if isinstance(n, str) and n.strip()]
            if from_patient_data:
                clinical_notes.extend(from_patient_data)
                # de-duplicate while preserving order
                deduped = []
                seen = set()
                for txt in clinical_notes:
                    key = txt.strip()
                    if key and key not in seen:
                        seen.add(key)
                        deduped.append(txt)
                clinical_notes = deduped
        _debug_log(
            "get_patient_data:notes",
            notes_count=len(clinical_notes),
            sample_lengths=[len(n) for n in clinical_notes[:3]],
        )
        doc_debug.append(
            {
                "path": "get_patient_data",
                "clinical_notes_count": len(clinical_notes),
            }
        )
    except Exception as e:
        doc_debug.append({"path": "get_patient_data_failed", "error": str(e)})

    # ── 4. Fetch DocumentReference fallback ────────────────────────────────
    # Only needed if GetPatientData did not provide note text.
    # PO platform stores uploaded documents in one of three ways:
    #   Path A: attachment.data  → inline base64-encoded text
    #   Path B: attachment.url   → hosted URL, must fetch with FHIR token
    #   Path C: attachment.data  → base64 but content is binary (skip)
    # We try all paths and take the first that yields readable text.

    client = FhirClient(base_url=fhir_context.url, token=fhir_context.token)
    documents_bundle = None
    if not clinical_notes:
        documents_bundle = await client.search(
            "DocumentReference", {"patient": patientId, "_count": "5", "_sort": "-date"}
        )
        _debug_log(
            "document_reference:fetched",
            documents_found=len(documents_bundle.get("entry", [])) if documents_bundle else 0,
        )

        if documents_bundle:
            for entry in documents_bundle.get("entry", []):
                doc = entry.get("resource", {})
                doc_id = doc.get("id", "unknown")

                for content in doc.get("content", []):
                    attachment = content.get("attachment", {})

                    # ── Path A: inline base64 data ─────────────────────────
                    if attachment.get("data"):
                        try:
                            text = base64.b64decode(attachment["data"]).decode("utf-8")
                            if text.strip():
                                clinical_notes.append(text)
                                _debug_log(
                                    "document_text:base64_extracted",
                                    doc_id=doc_id,
                                    length=len(text),
                                    preview=text[:300],
                                )
                                doc_debug.append({"doc_id": doc_id, "path": "base64_data", "length": len(text)})
                                continue
                        except Exception:
                            pass

                    # ── Path B: URL reference — fetch with FHIR auth token ─
                    attachment_url = attachment.get("url")
                    if attachment_url:
                        try:
                            # PO may return relative download URLs (no scheme/host).
                            # Convert them into absolute URLs using the FHIR host.
                            normalized_url = attachment_url
                            parsed = urlparse(attachment_url)
                            if not parsed.scheme or not parsed.netloc:
                                base_host = urlparse(fhir_context.url)
                                normalized_url = f"{base_host.scheme}://{base_host.netloc}/{attachment_url.lstrip('/')}"

                            headers = {"Authorization": f"Bearer {fhir_context.token}"}
                            async with httpx.AsyncClient(timeout=15.0) as http_client:
                                resp = await http_client.get(normalized_url, headers=headers)
                            if resp.status_code == 200:
                                text = resp.text.strip()
                                if text:
                                    # Detect SPA HTML shell and skip it as non-clinical content.
                                    if text.lstrip().lower().startswith("<!doctype html") or "<title>Po</title>" in text:
                                        _debug_log(
                                            "document_text:url_html_shell_detected",
                                            doc_id=doc_id,
                                            url=normalized_url,
                                            length=len(text),
                                        )
                                        doc_debug.append(
                                            {
                                                "doc_id": doc_id,
                                                "path": "url_fetch_html_shell",
                                                "url": normalized_url,
                                                "length": len(text),
                                            }
                                        )
                                        continue

                                    # Some endpoints may return JSON wrappers containing Documents[].Text.
                                    if text.startswith("{") and "\"Documents\"" in text:
                                        try:
                                            wrapped = json.loads(text)
                                            docs = wrapped.get("Documents", []) if isinstance(wrapped, dict) else []
                                            extracted_any = False
                                            for wd in docs:
                                                t = wd.get("Text") if isinstance(wd, dict) else None
                                                if isinstance(t, str) and t.strip():
                                                    clinical_notes.append(t)
                                                    extracted_any = True
                                            if extracted_any:
                                                _debug_log(
                                                    "document_text:url_json_wrapper_extracted",
                                                    doc_id=doc_id,
                                                    url=normalized_url,
                                                    extracted_count=len(docs),
                                                )
                                                continue
                                        except Exception:
                                            pass

                                    clinical_notes.append(text)
                                    _debug_log(
                                        "document_text:url_extracted",
                                        doc_id=doc_id,
                                        url=normalized_url,
                                        length=len(text),
                                        preview=text[:300],
                                    )
                                    doc_debug.append({"doc_id": doc_id, "path": "url_fetch", "url": normalized_url, "length": len(text)})
                                    continue
                        except Exception as fetch_err:
                            _debug_log(
                                "document_text:url_fetch_failed",
                                doc_id=doc_id,
                                url=attachment_url,
                                error=str(fetch_err),
                            )
                            doc_debug.append({"doc_id": doc_id, "path": "url_fetch_failed", "url": attachment_url, "error": str(fetch_err)})

    if not clinical_notes:
        _debug_log("document_text:none_found", doc_debug=doc_debug)
        return create_text_response(
            json.dumps({
                "error": "no_clinical_document",
                "patient_id": patientId,
                "documents_found": len(documents_bundle.get("entry", [])) if documents_bundle else 0,
                "doc_debug": doc_debug,
                "action_required": (
                    "Documents exist but content could not be extracted. "
                    "Ensure the document is uploaded as plain text (.txt) in PO Patient Data. "
                    "Both base64-inline and URL-referenced documents are supported."
                ),
            })
        )

    # Prefer the longest recovered note (usually full clinical narrative)
    # instead of assuming first item is best.
    primary_note = max(clinical_notes, key=lambda n: len(n or ""))
    _debug_log(
        "document_text:selected_primary_note",
        notes_available=len(clinical_notes),
        primary_length=len(primary_note),
        primary_preview=primary_note[:700],
    )

    # ── 4. Groq extraction: clinical text → structured dict ────────────────
    extracted = await _groq_extract_vitals(primary_note)

    extraction_error = extracted.get("error")
    extraction_confidence = extracted.get("extraction_confidence", 1.0)

    vitals_series: list[dict] = extracted.get("vitals_series", [])
    labs_raw: dict = extracted.get("labs", {})

    if not vitals_series and not labs_raw:
        extraction_confidence = 0.0
    elif extraction_error:
        extraction_confidence = 0.0
    _debug_log(
        "extraction:summary",
        extraction_error=extraction_error,
        extraction_confidence=extraction_confidence,
        vitals_series_count=len(vitals_series),
        labs_keys=list(labs_raw.keys()) if isinstance(labs_raw, dict) else [],
    )

    # ── 5. Compute MAPs for series ─────────────────────────────────────────
    for reading in vitals_series:
        if reading.get("map") is None:
            reading["map"] = _compute_map(
                reading.get("systolic_bp"), reading.get("diastolic_bp")
            )

    # ── 6. Latest vitals snapshot with threshold status ────────────────────
    latest = _extract_latest_vitals(vitals_series)

    vitals_snapshot = {}
    for param in ["systolic_bp", "map", "heart_rate", "respiratory_rate",
                  "temperature_c", "spo2", "gcs"]:
        vitals_snapshot[param] = _check_threshold(param, latest.get(param))

    # Add unit labels
    UNITS = {
        "systolic_bp": "mmHg", "map": "mmHg", "heart_rate": "bpm",
        "respiratory_rate": "/min", "temperature_c": "°C",
        "spo2": "%", "gcs": "points"
    }
    for k, v in vitals_snapshot.items():
        v["unit"] = UNITS.get(k, "")

    # ── 7. Labs snapshot ───────────────────────────────────────────────────
    labs_snapshot = {}
    for param in ["lactate_mmol_l", "wbc_k_ul", "bands_percent",
                  "creatinine_mg_dl", "platelet_k_ul", "bilirubin_mg_dl",
                  "procalcitonin_ng_ml"]:
        labs_snapshot[param] = _check_threshold(param, labs_raw.get(param))

    LAB_UNITS = {
        "lactate_mmol_l": "mmol/L", "wbc_k_ul": "K/uL",
        "bands_percent": "%", "creatinine_mg_dl": "mg/dL",
        "platelet_k_ul": "K/uL", "bilirubin_mg_dl": "mg/dL",
        "procalcitonin_ng_ml": "ng/mL"
    }
    for k, v in labs_snapshot.items():
        v["unit"] = LAB_UNITS.get(k, "")

    # ── 8. Trend analysis from serial readings ─────────────────────────────
    trend_analysis = _compute_trends(vitals_series)

    # Lactate trend (labs — need at least one prior value to compare)
    # If procalcitonin or lactate mentioned with prior value in doc, Groq would
    # ideally put them in vitals_series too; otherwise INSUFFICIENT_DATA
    labs_trends = {"lactate_trend": "INSUFFICIENT_DATA"}
    if labs_raw.get("lactate_mmol_l") is not None:
        lactate_val = labs_raw["lactate_mmol_l"]
        if lactate_val >= THRESHOLDS["lactate_mmol_l"]["critical"]:
            labs_trends["lactate_trend"] = "CRITICAL"
        elif lactate_val >= THRESHOLDS["lactate_mmol_l"]["high"]:
            labs_trends["lactate_trend"] = "ELEVATED"
        else:
            labs_trends["lactate_trend"] = "NORMAL"
    trend_analysis.update(labs_trends)

    # ── 9. Critical flags ──────────────────────────────────────────────────
    critical_flags = []

    sbp = latest.get("systolic_bp")
    map_val = latest.get("map")
    lactate = labs_raw.get("lactate_mmol_l")
    gcs = latest.get("gcs")
    rr = latest.get("respiratory_rate")
    spo2 = latest.get("spo2")
    wbc = labs_raw.get("wbc_k_ul")
    bands = labs_raw.get("bands_percent")
    temp = latest.get("temperature_c")

    if sbp is not None and sbp <= 100:
        critical_flags.append(f"sbp_le_100 ({sbp} mmHg)")
    if map_val is not None and map_val < 65:
        critical_flags.append(f"map_below_65 ({map_val} mmHg)")
    if lactate is not None and lactate >= 2.0:
        label = "critical" if lactate >= 4.0 else "elevated"
        critical_flags.append(f"lactate_{label} ({lactate} mmol/L)")
    if gcs is not None and gcs < 15:
        critical_flags.append(f"altered_mentation_gcs_{gcs}")
    if rr is not None and rr >= 22:
        critical_flags.append(f"respiratory_rate_ge_22 ({rr}/min)")
    if spo2 is not None and spo2 < 95:
        critical_flags.append(f"hypoxia_spo2_{spo2}pct")
    if wbc is not None and (wbc > 12.0 or wbc < 4.0):
        critical_flags.append(f"wbc_abnormal ({wbc} K/uL)")
    if bands is not None and bands > 10:
        critical_flags.append(f"left_shift_bands_{bands}pct")
    if temp is not None and (temp > 38.3 or temp < 36.0):
        label = "fever" if temp > 38.3 else "hypothermia"
        critical_flags.append(f"temp_{label} ({temp}°C)")

    # ── 10. Missing parameters ─────────────────────────────────────────────
    missing = []
    all_expected = list(vitals_snapshot.keys()) + list(labs_snapshot.keys())
    for p in all_expected:
        snap = vitals_snapshot if p in vitals_snapshot else labs_snapshot
        if snap[p]["value"] is None:
            missing.append(p)

    # ── 11. Assemble output ────────────────────────────────────────────────
    result = {
        "patient_id": patientId,
        "extraction_source": "DocumentReference",
        "observation_fhir_fallback": True,  # PO platform: Observation may 403
        "extraction_confidence": extraction_confidence,
        "extraction_error": extraction_error,
        "time_window_hours_requested": time_window_hours,
        "serial_readings_found": len(vitals_series),
        "vitals_snapshot": vitals_snapshot,
        "labs_snapshot": labs_snapshot,
        "trend_analysis": trend_analysis,
        "critical_flags": critical_flags,
        "abnormal_parameter_count": sum(
            1 for s in list(vitals_snapshot.values()) + list(labs_snapshot.values())
            if s.get("status") in ("HIGH", "LOW", "CRITICAL")
        ),
        "missing_parameters": missing,
        "clinical_context": {
            "allergies": extracted.get("allergies", []),
            "current_medications": extracted.get("current_medications", []),
            "suspected_source": extracted.get("suspected_infection_source"),
            "pa_required": extracted.get("pa_required", False),
            "pa_medication": extracted.get("pa_medication"),
            "pa_cpt_code": extracted.get("pa_cpt_code"),
            "attending_physician": extracted.get("attending_physician"),
            "attending_npi": extracted.get("attending_npi"),
            "institution": extracted.get("institution"),
        },
    }

    _debug_log(
        "monitor_vitals_pattern:complete",
        patient_id=patientId,
        serial_readings_found=result["serial_readings_found"],
        abnormal_parameter_count=result["abnormal_parameter_count"],
        missing_parameters_count=len(result["missing_parameters"]),
    )
    return create_text_response(json.dumps(result, indent=2))