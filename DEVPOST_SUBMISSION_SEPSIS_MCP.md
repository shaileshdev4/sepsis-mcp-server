# Devpost submission — Sepsis MCP server

Use this as the **Description** (and summary fields as noted below). Replace bracketed placeholders before publishing.

---

## Title

**Sepsis Early Warning + Antibiotic Stewardship MCP — Detect, Assess, Treat, De-escalate, Stop, Discharge**

---

## Tagline / Short description

*AI-ready MCP tools that follow structured sepsis care from deterioration detection through stewardship and discharge planning — grounded in guidelines, deterministic clinical logic, and FHIR-shaped clinical documents.*

---

## What it does

Sepsis remains a leading cause of death and cost in US hospitals. Failures often cluster at repeatable decision points: delayed therapy when authorization or logistics stall, infrequent antibiotic narrowing after cultures return, inconsistent biomarker-guided stopping, and discharge without clear primary-care handoff.

This **Model Context Protocol (MCP) server** exposes **clinical decision-support tools** that plug into any MCP-capable agent (for example a **Bring Your Own** agent on Prompt Opinion). The server is focused on **open patterns**: clinical text and labs live in **FHIR R4 `DocumentReference`** content in your workspace; tools extract structure where needed and apply **deterministic thresholds and rules in Python** so scoring and stewardship recommendations are reproducible, not free‑formed by the LLM.

**Prior authorization** for restricted antibiotics is **not implemented inside this MCP**. For a full “authorize then treat” story, attach a separate **PA Tools MCP** (companion submission) to the **same** BYO agent alongside this server.

---

## Patient journey (demo narrative)

**Marcus Williams — representative ICU stewardship arc**

- **Detection & severity** — Vitals and screening scores (`MonitorVitalsPattern`, `DetectDeteriorationAlert`) support tiering consistent with common sepsis screening constructs (e.g. qSOFA / SIRS-style inputs where documented).
- **Hour‑1 bundle & barriers** — `TrackSepsisBundle` summarizes bundle elements and surfaces documentation gaps or workflow barriers (for example therapy pending authorization when described in notes).
- **Communication** — `GenerateShiftHandoff` drafts SBAR-style handoff text from structured inputs.
- **De‑escalation** — When microbiology is present in `DocumentReference` text, `RecommendAntibioticDeEscalation` proposes narrowing against documented sensitivities and stewardship context.
- **Stopping antibiotics** — `MonitorProcalcitoninAndStop` applies a published-style PCT trajectory interpretation for **support** (example series in repo sample: **18.4 → 10.2 → 4.8 → 1.2 → 0.3 ng/mL** through Day 4 in `MARCUS_WILLIAMS_DAY3_DOCUMENTREFERENCE.txt`).
- **Discharge** — `GenerateSepsisDischargePackage` drafts PCP-facing text, patient education, and a structured care-plan style outline for follow-up.

Exact wording of PA barriers, allergies, and organism panels depends on **what you upload** to `DocumentReference` for the patient; the repository includes one **Day 3** sample note to anchor microbiology and PCT.

---

## Why this submission is strong

| Capability | Typical “sepsis AI” demos | This MCP |
|------------|---------------------------|----------|
| Open protocol (MCP) | Varies | Streamable HTTP MCP server |
| Deterministic thresholds | Often blurred with LLM prose | Python implements cutoffs; LLM used for extraction only |
| Stewardship (narrow/stop) | Often omitted | Dedicated tools |
| Discharge / handoff package | Often omitted | Dedicated tool |
| FHIR document pattern | Varies | `DocumentReference`-centric |

---

## Clinical evidence (sources cited in tool outputs)

Tools are designed to **cite guideline and trial context** in outputs where implemented, including (depending on tool): Sepsis‑3–related constructs, Surviving Sepsis Campaign bundles, IDSA stewardship references, PCT stopping literature, and post–critical illness follow‑up themes. **All outputs remain decision support** — see Safety.

---

## Architecture

**LLM for extraction, deterministic Python for decisions.**  
Groq **Llama 3.3 70B** (configurable via environment) parses unstructured note text into structured fields when a tool requires it. Fixed clinical thresholds and rule outcomes are implemented in code.

```text
DocumentReference (clinical text)
       → Groq extraction (text → structured JSON)
       → Deterministic Python (scores, rules, drafts)
       → Structured JSON / narrative for the agent
```

**Stack:** FastMCP (Python), FastAPI, Groq for extraction, FHIR R4 document patterns, deployable to Railway or any HTTPS host. **Prompt Opinion SHARP** can inject patient and FHIR context for BYO agents.

**FHIR scope note:** In this workspace pattern, clinical content is embedded in `DocumentReference` — aligned with real-world document exchange, not a full simulation of every FHIR resource type.

---

## Tools (10 registered)

| Tool | Role |
|------|------|
| `GetPatientData` | Fetch patient-linked FHIR documents |
| `FindPatientId` | Resolve patient identifier from name |
| `MonitorVitalsPattern` | Vitals pattern extraction / flags |
| `DetectDeteriorationAlert` | Screening scores and tier |
| `TrackSepsisBundle` | Hour‑1 bundle checklist + barriers |
| `GenerateShiftHandoff` | SBAR handoff draft |
| `GenerateSepsisAlert` | Reserved **stub** (returns empty until completed) |
| `RecommendAntibioticDeEscalation` | Culture‑directed narrowing recommendation |
| `MonitorProcalcitoninAndStop` | PCT trend interpretation for stopping |
| `GenerateSepsisDischargePackage` | PCP letter + education + care-plan style output |

---

## Impact numbers (population context)

Illustrative epidemiology often cited in sepsis programs (use as background, not patient-specific predictions):

- Large US sepsis mortality burden and cost estimates annually  
- Mortality risk associated with delayed appropriate antibiotics in septic shock literature  
- National de‑escalation and biomarker protocol adherence gaps  
- 30‑day readmission range reported for sepsis survivors  

---

## Reproducing the demo

**Demo patient:** Marcus Williams  
**Example FHIR patient id (replace with your tenant’s id):** `61f96481-85f1-4e25-8fe8-cf8583e973f7`

**Repository artifact:** `MARCUS_WILLIAMS_DAY3_DOCUMENTREFERENCE.txt` — paste or upload as a `DocumentReference` for prompts covering cultures and PCT. Add your own admission and discharge notes as additional documents for the full five-prompt arc.

**Prompts (run in order):**

```text
1. Patient just arrived in the ED with fever, confusion, and low blood pressure.
   Assess sepsis risk at admission on May 1st with BP 88/54, HR 118, RR 22,
   temp 39.1°C, GCS 12, lactate 2.8.

2. Check if all required sepsis treatment steps were completed in the first hour
   and identify any barriers.

3. Culture results are back. Should we switch to a narrower antibiotic or keep
   the current one?

4. Look at the procalcitonin trend and tell me if it is safe to stop antibiotics now.

5. Patient is ready for discharge. Generate the complete discharge package for
   the PCP and the patient.
```

**Endpoints (replace before submit):**

- **MCP base URL:** `https://[YOUR_PUBLIC_HOST]/`  
  This server mounts the MCP Streamable HTTP app at **`/`** (see `python/main.py`). Use the exact URL Prompt Opinion’s MCP tester accepts for your deployment.

- **GitHub:** `https://github.com/shaileshdev4/sepsis-mcp-server`

---

## Human-in-the-loop / Safety

Every tool response should be read as **clinical decision support**. No tool prescribes, submits PA, or discharges autonomously. Where implemented, outputs reinforce **attending review** before action.

---

## Video

Embed your **unlisted YouTube** (or official platform) link in the Devpost **Video** field.

Suggested outline: see `DEMO_VIDEO_SCRIPT_3MIN.md` in this repo.

---

## Try it link

Use your **public MCP HTTPS URL** (and repo) as required by the hackathon form.
