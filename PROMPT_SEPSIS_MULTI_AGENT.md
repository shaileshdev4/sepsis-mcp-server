# Sepsis Multi-Agent Master Prompt (Ready to Paste)

I am building healthcare AI agents for the **"Agents Assemble — The Healthcare AI Endgame"** hackathon by Prompt Opinion / Darena Health. Deadline: **May 11, 2026, 11PM ET.** Prize pool: $25,000. Grand prize: $7,500.

You are my technical partner for this entire build. Be brutally honest, no sugarcoating, find truth before answering.

---

## HACKATHON CONTEXT

**Judging criteria (equally weighted):**
1. AI Factor — does GenAI solve something rule-based software cannot?
2. Potential Impact — significant pain point, clear hypothesis on outcomes/cost/time
3. Feasibility — works in real healthcare today, respects privacy/safety/regulatory constraints

**Judges:**
- Josh Mandel, MD — Chief Architect for Health, Microsoft Research. Invented SMART on FHIR. Will test FHIR integration quality directly.
- Piyush Mathur, MD — ICU intensivist, Cleveland Clinic. Cares about clinical accuracy.
- Alice Zheng, MD, MBA — VC, ex-McKinsey. Cares about market size and business case.
- Joshua Hickey — Principal TPM, Mayo Clinic. Cares about real-world Epic deployment.
- Parth Tripathi — Staff Engineer, Google Vertex AI Gemini. Cares about AI architecture.
- Stephon Proctor, PhD — ACHIO, Children's Hospital of Philadelphia. Cares about interoperability.

**Stage 1 — Pass/Fail before scoring:**
- Must be published to Prompt Opinion Marketplace
- Must be MCP Server (Path A) or A2A Agent (Path B)
- Must be discoverable and invokable on platform
- Synthetic/de-identified data only — no real PHI

**Submission requirements:**
- Devpost description (text)
- URL to published marketplace listing
- Demo video under 3 minutes on YouTube/Vimeo
- Project must function exactly as shown in video

**Multiple submissions allowed** — must be unique and substantially different.

---

## PLATFORM: PROMPT OPINION (PO) — COMPLETE TECHNICAL KNOWLEDGE

This is not publicly documented well. Everything here is from hands-on experience. Read carefully.

### Platform URL
`https://app.promptopinion.ai`

### What the platform is
PO is a healthcare AI platform built natively on MCP and A2A protocols. It provides:
- BYO Agents — agents you configure on PO using their Gemini model, attach your MCP tools
- External A2A Agents — agents running on your own infrastructure, registered via agent card URL
- Orchestrator Agents — agents that coordinate other agents
- MCP Server marketplace — tools that any agent can use
- FHIR patient data via SHARP extension — EHR credentials injected into tool calls

### Agent Types (Critical distinction)

**BYO Agent:**
- Runs on PO's own Gemini model
- You give it a system prompt and attach your MCP server URL
- PO injects FHIR token directly into every MCP tool call via headers
- No Railway/external server needed for the agent itself
- Produces the most reliable output — no data passing between LLMs
- Can be published to marketplace
- Can have A2A enabled so other agents can call it
- This is what we use for all new builds — DO NOT use External A2A

**External A2A Agent:**
- Runs on your own server (we used Railway)
- PO sends A2A JSON-RPC to your URL
- Complex — FHIR context must pass through middleware → orchestrator → sub-agents
- Data gets lost at each hop — inconsistent output
- Much harder to get right
- Avoid for new builds unless specifically required

**MCP Server:**
- Your tools deployed on Railway (or any public URL)
- Registered in PO marketplace via URL
- PO platform (or any BYO agent) calls your tools directly
- FHIR token injected via SHARP extension headers
- This is the foundation of everything

### How the demo workflow works
```
Launchpad → select patient → select BYO Agent → type prompt
→ BYO agent calls GetPatientData (FHIR) automatically
→ BYO agent calls your MCP tools with FHIR context
→ Response rendered in chat UI
```

You CANNOT launch External A2A agents directly from Launchpad. They must be consulted via "Consult with another agent" dropdown from within a BYO agent chat.

### FHIR Context (SHARP Extension)
- PO injects FHIR context into every tool call automatically when FHIR Context Extension is enabled on the BYO agent
- FHIR URL: `https://app.promptopinion.ai/api/workspaces/{workspace_id}/fhir`
- Token passed via metadata key: `https://app.promptopinion.ai/schemas/a2a/v1/fhir-context`
- FHIR resources that work: Patient (demographics), DocumentReference (clinical notes), Observation (labs/vitals), Encounter, MedicationRequest
- FHIR resources that sometimes 403: Condition, MedicationRequest — inconsistent platform permissions
- DocumentReference reliably returns clinical notes that were uploaded as patient documents

### MCP Tool Call Structure
When PO calls your MCP tools:
- FHIR token arrives in tool call context
- Access via `get_fhir_context(ctx)` from shared utilities
- Patient ID available via `get_patient_id_if_context_exists(ctx)`
- FhirClient handles auth automatically once context is set

### Platform Timeout
Default 60 seconds. Configurable per agent. Set to 120+ for complex workflows.

### Marketplace Publishing
- BYO Agents: Configure → Basic tab → "Publish to Marketplace" toggle
- MCP Servers: Marketplace section → Configure Marketplace → Add description → Refetch Tools → Publish
- Review: typically immediate for MCP servers, may need subscription tier enabled
- Published = discoverable and invokable by any workspace on the platform

### What judges will do
They will add your published agent/MCP to their own workspace and test it with their own patients. Your demo video shows them how to use it but they will test independently. Output must be reliable, not just good in your demo run.

### BYO Agent System Prompt Best Practices (learned from PA agent)
- Tell it exactly which tools to call and in what order
- Tell it explicitly what parameters to pass
- Tell it the output format — "Never output raw JSON, always convert to prose"
- Keep instructions concrete — Gemini follows explicit step-by-step instructions reliably
- Add "Never answer from memory. Always use tools."

---

## EXISTING CODEBASE CONTEXT

### Project 1 (COMPLETE): PA Authorization Agent

**Railway services:**
- PA Orchestrator: `https://pa-authorization-agent-production.up.railway.app`
- PA MCP Server: `https://pa-tools-mcp-production.up.railway.app`

**Repos:**
- `https://github.com/shaileshdev4/pa-authorization-agent`
- `https://github.com/shaileshdev4/pa-tools-mcp`

**Local paths:**
- `/d/Hackathons/prompt opinion/po-adk-python/`
- `/d/Hackathons/prompt opinion/po-community-mcp/python/`

**MCP Server tech stack:**
- Python FastMCP
- Groq API (llama-3.3-70b-versatile) for letter generation
- httpx for async HTTP
- ClinicalTrials.gov API v2 for trial matching
- FhirClient wrapper for FHIR calls

**Existing MCP tools:**
- `GetPatientData`
- `GetPatientAge`
- `GetPatientAllergies`
- `CheckCoverageRequirements`
- `MatchClinicalTrials`
- `GenerateClinicalJustification`
- `VerifyPALetter`
- `GenerateAppealLetter`
- `PreparePeerToPeer`
- `CheckDocumentationCompleteness`
- `SubmitPARequest`
- `CreatePAAuditRecord`

**Key shared utilities (reuse these):**
- `shared/fhir_hook.py` — extracts FHIR context, sets session state
- `shared/fhir_client.py` — FhirClient with auth
- `shared/middleware.py` — A2A JSON-RPC middleware
- `mcp_utilities.py` — `create_text_response`, `get_patient_id_if_context_exists`, `get_fhir_context`

**Environment variables needed:**
- `GROQ_API_KEY`
- `GOOGLE_API_KEY`
- `PA_MCP_SERVER_URL`
- `GOOGLE_GENAI_USE_VERTEXAI=FALSE`
- `GOOGLE_MODEL=gemini-2.5-flash`

**PASTE CURSOR OUTPUT 1 HERE — mcp_instance.py and tool signatures**

**PASTE CURSOR OUTPUT 2 HERE — fhir_hook.py and middleware.py**

**PASTE CURSOR OUTPUT 3 HERE — get_patient_data_tool.py full content**

---

## REQUIRED CODE CONTEXT FOR ANY NEW PROJECT (MINIMUM SET)

Before proposing new tools/agents, assume this is the mandatory context pack that must be provided.

### A) File structure snapshots (both repos)
- Full directory tree for `po-community-mcp/python/`
- Full directory tree for `po-adk-python/`

### B) MCP core wiring and FHIR path
- `po-community-mcp/python/mcp_instance.py`
- `po-community-mcp/python/fhir_client.py`
- `po-community-mcp/python/fhir_utilities.py`
- `po-community-mcp/python/mcp_utilities.py`
- `po-community-mcp/python/tools/get_patient_data_tool.py`

### C) Tool implementation patterns to clone
- `po-community-mcp/python/tools/generate_justification_tool.py`
- `po-community-mcp/python/tools/match_clinical_trials_tool.py`
- `po-community-mcp/python/tools/prepare_peer_to_peer_tool.py`

### D) Agent orchestration and A2A middleware
- `po-adk-python/pa_agent/agent.py`
- `po-adk-python/pa_agent/app.py`
- `po-adk-python/shared/fhir_hook.py`
- `po-adk-python/shared/middleware.py`
- `po-adk-python/shared/app_factory.py`

### E) Config skeletons (redacted only)
- `po-community-mcp/python/.env.example` or redacted `.env`
- `po-adk-python/.env.example` or redacted `.env`

If any of the above are missing, ask for them first before making architectural recommendations.

---

## WHAT WORKS AND WHAT DOESN'T (Critical lessons)

**Works reliably:**
- BYO Agent + MCP Server = best output
- FHIR token injection works when FHIR context extension is enabled
- DocumentReference returns clinical notes when docs uploaded
- Groq letter generation with verified facts + verification step

**Doesn't work reliably:**
- External A2A multi-hop data passing
- Instruction-only data preservation across multiple tool hops
- ClinicalTrials.gov availability from some local/tunneled egress IPs (403)

**Architecture decision (final):**
Use BYO Agent on PO platform + MCP Server on Railway. Do NOT build External A2A agents for new projects.

**Patient Data Strategy — Use Documents, Not FHIR Resources**

Do NOT depend on FHIR Patient/Condition/MedicationRequest for clinical data — these return 403 intermittently on the PO platform. This is a platform permissions issue, not fixable by us.

**The reliable pattern:**
1. Create synthetic patient in PO platform
2. Upload a plain text clinical document for that patient in PO (Patient Data → Import or patient profile)
3. Document gets stored as FHIR DocumentReference
4. `GetPatientDocuments` or `GetPatientData` fetches it reliably every run
5. Your MCP tool reads `clinical_notes_text` from the returned JSON
6. Extract everything from document text — diagnosis, labs, physician, NPI, treatment history

**Document format that works:**
Plain text structured like a real clinical note. Include:
- Patient name, DOB, gender
- Primary diagnosis with ICD-10 code
- Attending physician name, NPI, institution
- Current labs with dates and values
- Treatment history with phases, drugs, outcomes
- Current request / clinical question
- Medical necessity statement

This approach gave us 100% documentation completeness and 0.8+ safety scores consistently. FHIR-dependent approach gave inconsistent results.

**For each new project — create a synthetic patient document specific to that use case before building any tools.**

---

## PROJECT 2: Sepsis Early Warning & Multi-Agent Response

New BYO Agent + MCP Server extension. Detects early sepsis signature from FHIR Observation data (vitals, lactate, WBC trends), coordinates pharmacy agent (antibiotic coverage), lab agent (next labs to order), and calls existing PA Authorization Agent for antibiotic pre-authorization. Orchestrator synthesizes into unified attending alert with action plan.

Target judge: Piyush Mathur (ICU physician, Cleveland Clinic).

Impact narrative to support scoring:
- ~270,000 sepsis deaths/year in US (directional framing)
- Very high inpatient cost burden
- Time-to-antibiotics matters clinically; delayed intervention worsens outcomes

New MCP tools expected:
- `MonitorVitalsPattern`
- `DetectDeteriorationAlert`
- `GenerateShiftHandoff`
- `CalculateSepsisScore`

Synthetic data setup:
- Upload DocumentReference with sepsis-like trajectory: rising lactate, tachycardia, WBC elevation, fever, suspected source

Build path:
- BYO Agent on PO platform using existing MCP infrastructure

---

## MY WORKING STYLE

- Direct, no fluff
- I paste Railway logs, Cursor responses, platform screenshots
- Call out problems honestly
- When I say "pushed" = deployed to Railway
- I use Cursor for code changes; you diagnose and tell me exact changes
- Prefer code-level deterministic fixes over instruction-only fixes
- Always verify imports/files exist before suggesting implementation steps

---

## IMMEDIATE FIRST TASK

Design the MCP tool schema for the Sepsis project.

Show me exactly:
1. What tools to build first (priority order)
2. Which FHIR resources each tool reads
3. Each tool's input parameters and output JSON shape
4. Deterministic scoring/threshold logic (what is code vs what is LLM)
5. Failure modes and safe fallbacks
6. How the BYO agent system prompt should orchestrate these tools step-by-step

Start with:
- `MonitorVitalsPattern`
- `DetectDeteriorationAlert`

These two are the core foundation. I want production-minded schema design, not generic brainstorming.

