# Sepsis Early Warning + Antibiotic Stewardship MCP

> MCP server for **sepsis screening, bundle accountability, antibiotic stewardship (narrow/stop), and discharge planning** using **FHIR `DocumentReference`** clinical text plus **deterministic Python** clinical logic.

Built for **Agents Assemble: Healthcare AI Endgame** (May 2026). Author: **Shailesh Hawale**.

| Resource | Link |
|----------|------|
| **GitHub** | [github.com/shaileshdev4/sepsis-mcp-server](https://github.com/shaileshdev4/sepsis-mcp-server) |
| **Companion — PA Tools MCP** | [github.com/shaileshdev4/pa-mcp-server](https://github.com/shaileshdev4/pa-mcp-server) |

---

## What this is

- **Streamable HTTP MCP** — **FastMCP** + **FastAPI** (`python/main.py` mounts the MCP app at **`/`**).
- **Groq** (default: **Llama 3.3 70B**) for **structured extraction from free text** — not for inventing numeric thresholds.
- **Clinical rules** live in **Python** under `python/tools/`.

**Prior authorization** is a **separate MCP**: attach **[pa-mcp-server](https://github.com/shaileshdev4/pa-mcp-server)** alongside this server on your BYO agent for Meropenem / UHC-style workflows.

---

## Demo data

Synthetic **Marcus Williams** bundle for judges (upload as **`DocumentReference`** content in Prompt Opinion):

| File | Role |
|------|------|
| `demo-data/marcus_williams_clinical_notes.txt` | ED / admission context |
| `demo-data/marcus_williams_day3_clinical_update.txt` | ICU update, **PCT series** (e.g. **18.4 → 9.2 → 4.1 → 0.8 → 0.3 ng/mL**), stewardship narrative |
| `demo-data/marcus_williams_culture_simple.txt` | Microbiology |
| `demo-data/marcus_williams_fhir_bundle.json` | Optional bundle reference |

**Example patient id** (replace with your tenant): `61f96481-85f1-4e25-8fe8-cf8583e973f7`

A shorter alternate sample also exists at repo root: `MARCUS_WILLIAMS_DAY3_DOCUMENTREFERENCE.txt` (different PCT numbers). Prefer **`demo-data/`** for consistency with the PA demo repo.

---

## Demo prompts (run in order)

Aligns with **`DEVPOST_SUBMISSION_SEPSIS_MCP.md`** and **`DEMO_VIDEO_SCRIPT_3MIN.md`**.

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

---

## Tools (10 registered)

| Tool | Purpose |
|------|---------|
| `GetPatientData` | Fetch patient-linked FHIR documents |
| `FindPatientId` | Resolve patient id from name |
| `MonitorVitalsPattern` | Vitals extraction / flags |
| `DetectDeteriorationAlert` | Screening scores and tier |
| `TrackSepsisBundle` | Hour‑1 bundle + barriers |
| `GenerateShiftHandoff` | SBAR handoff draft |
| `GenerateSepsisAlert` | **Stub** — returns empty until implemented |
| `RecommendAntibioticDeEscalation` | Culture-directed narrowing |
| `MonitorProcalcitoninAndStop` | PCT trend / stopping support |
| `GenerateSepsisDischargePackage` | PCP letter + education + care-plan style output |

---

## Architecture

```text
DocumentReference (clinical narratives)
        ↓
Groq Llama 3.3 70B — extraction where needed
        ↓
Deterministic Python — thresholds, tiers, stewardship branches
        ↓
Structured JSON / narrative for the agent
```

---

## Configuration

- `GROQ_API_KEY` — required for extraction-backed tools  
- `GROQ_MODEL` — optional override  
- FHIR / Prompt Opinion variables per your deployment  

See `python/.env.example` when present.

---

## Run locally

```bash
cd python
pip install -r requirements.txt
uvicorn main:app --host 0.0.0.0 --port 8000 --reload
```

MCP is at **`/`** unless a proxy adds a path.

---

## Deploy

Use **HTTPS** on Railway, Fly.io, Cloud Run, etc. Set secrets in the host environment.

**Public URL:** `https://[YOUR_HOST]/` — use the exact URL Prompt Opinion accepts for MCP Streamable HTTP.

---

## Clinical evidence & FHIR scope

Tools cite guideline/trial context where implemented. Integration emphasizes **`DocumentReference`**-embedded narratives — not a full inpatient FHIR simulator.

---

## Safety

- **Decision support only** — not autonomous prescribing or discharge.  
- **`GenerateSepsisAlert`** is not production-ready.  
- Attending review required before clinical action.

---

## Repo map

- `python/main.py` — FastAPI + MCP mount  
- `python/mcp_instance.py` — tool registration  
- `python/tools/` — tool implementations  

---

## Submission artifacts

- `DEVPOST_SUBMISSION_SEPSIS_MCP.md`  
- `DEMO_VIDEO_SCRIPT_3MIN.md`  

Replace **`[YOUR_PUBLIC_HOST]`** on Devpost with your deployed MCP URL.

---

## Hackathon

**Agents Assemble: Healthcare AI Endgame** — Prompt Opinion / Darena Health — May 2026
