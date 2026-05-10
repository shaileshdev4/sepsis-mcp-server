from dotenv import load_dotenv
from mcp.server.fastmcp import FastMCP

load_dotenv()

from tools.get_patient_data_tool import get_patient_data
from tools.patient_id_tool import find_patient_id
from tools.monitor_vitals_pattern_tool import monitor_vitals_pattern
from tools.detect_deterioration_alert_tool import detect_deterioration_alert
from tools.track_sepsis_bundle_tool import track_sepsis_bundle
from tools.generate_shift_handoff_tool import generate_shift_handoff
from tools.generate_sepsis_alert_tool import generate_sepsis_alert
from tools.antibiotic_deescalation_tool import recommend_antibiotic_deescalation
from tools.monitor_procalcitonin_stop_tool import monitor_procalcitonin_and_stop
from tools.generate_sepsis_discharge_package_tool import generate_sepsis_discharge_package

mcp = FastMCP("Sepsis MCP", stateless_http=True, host="0.0.0.0")

_original_get_capabilities = mcp._mcp_server.get_capabilities


def _patched_get_capabilities(notification_options, experimental_capabilities):
    caps = _original_get_capabilities(notification_options, experimental_capabilities)
    caps.model_extra["extensions"] = {"ai.promptopinion/fhir-context": {}}
    return caps


mcp._mcp_server.get_capabilities = _patched_get_capabilities

# ── DETECTION & MONITORING ────────────────────────────────────────────────────

mcp.tool(
    name="GetPatientData",
    description="Gets comprehensive patient data from FHIR including conditions, medications, encounters and documents.",
)(get_patient_data)

mcp.tool(
    name="FindPatientId",
    description="Finds a patient id from first/last name via FHIR Patient search.",
)(find_patient_id)

mcp.tool(
    name="MonitorVitalsPattern",
    description="Monitors patient vitals and surfaces concerning trend patterns for sepsis risk.",
)(monitor_vitals_pattern)

mcp.tool(
    name="DetectDeteriorationAlert",
    description="Computes qSOFA/SIRS/SOFA-based deterioration risk and emits a sepsis alert with actions.",
)(detect_deterioration_alert)

# ── TREATMENT TRACKING ────────────────────────────────────────────────────────

mcp.tool(
    name="TrackSepsisBundle",
    description="Tracks Hour-1 sepsis bundle compliance and escalation urgency.",
)(track_sepsis_bundle)

# ── CLINICAL COMMUNICATION ────────────────────────────────────────────────────

mcp.tool(
    name="GenerateShiftHandoff",
    description="Generates a concise clinician shift handoff note for sepsis monitoring continuity.",
)(generate_shift_handoff)

mcp.tool(
    name="GenerateSepsisAlert",
    description="Generates a structured sepsis alert message with urgency and recommended actions.",
)(generate_sepsis_alert)

# ── ANTIBIOTIC STEWARDSHIP ────────────────────────────────────────────────────

mcp.tool(
    name="RecommendAntibioticDeEscalation",
    description=(
        "Reads culture results from FHIR DocumentReference and applies IDSA-aligned de-escalation "
        "mapping. Recommends switching from broad-spectrum empiric therapy to targeted narrow-spectrum "
        "antibiotic based on organism sensitivities. Checks if narrower antibiotic requires PA. "
        "De-escalation occurs in only 29.5% of appropriate cases nationally — this tool automates "
        "the decision per IDSA/SCCM Surviving Sepsis Campaign 2026 guidelines."
    ),
)(recommend_antibiotic_deescalation)

mcp.tool(
    name="MonitorProcalcitoninAndStop",
    description=(
        "Reads serial PCT values from DocumentReference and applies the SSC 2026 PCT-guided "
        "antibiotic stopping algorithm. Returns DISCONTINUE/CONTINUE/INSUFFICIENT_DATA with full "
        "reasoning. Algorithm: STOP if PCT < 0.5 ng/mL OR fell ≥80% from peak. "
        "SSC 2026 (published March 2026): 'Suggest using PCT AND clinical evaluation to decide "
        "when to DISCONTINUE antimicrobial therapy.' PCT protocol compliance is only 54% in real "
        "ICUs — this tool automates the algorithm for every patient."
    ),
)(monitor_procalcitonin_and_stop)

# ── DISCHARGE & TRANSITION ────────────────────────────────────────────────────

mcp.tool(
    name="GenerateSepsisDischargePackage",
    description=(
        "Generates a complete SSC 2026-aligned post-sepsis discharge package with three components: "
        "(1) PCP clinical handoff letter with specific follow-up labs and ED return criteria, "
        "(2) Patient education document in plain language with post-sepsis syndrome awareness, "
        "(3) 30-day structured follow-up FHIR CarePlan (day 7/14/30/90 actions). "
        "Addresses the 17-35% 30-day readmission rate in sepsis survivors — 62% infectious causes, "
        "largely preventable with proper discharge planning."
    ),
)(generate_sepsis_discharge_package)