# Demo video script — ~3 minutes

**Format:** Single screen recording + voiceover. **Prompt Opinion**: patient **Marcus Williams** selected; **BYO agent** connected to this **Sepsis MCP** (and optionally **PA Tools MCP** for authorization beats — not required for core MCP scoring).

**Replace** any bracketed placeholders. Align on-screen tool names with live traces (**`GetPatientData`**, not `GetPatientDocuments`).

---

## 0:00–0:20 — Hook

**Visual:** Empty agent panel → select patient → open BYO Sepsis agent.

**Say:**

> “Sepsis remains one of the deadliest and costliest syndromes we manage in hospitals. Many demos stop at ‘flag sepsis.’ This MCP is built to support the **whole stewardship arc** — detection and severity, bundle accountability, narrowing antibiotics when cultures allow, biomarker-guided stopping, and discharge planning — using **MCP tools** and **deterministic Python logic**, not vibes.”

---

## 0:20–1:00 — Prompt 1: Admission assessment

**Do:** Paste **Prompt 1** from `DEVPOST_SUBMISSION_SEPSIS_MCP.md`.

**Expect:** Tools such as **`GetPatientData`** → **`MonitorVitalsPattern`** → **`DetectDeteriorationAlert`** → **`TrackSepsisBundle`** → **`GenerateShiftHandoff`** (exact sequence may vary by agent).

**Say:**

> “Marcus presents with hypotension, fever, and altered mentation. Watch the MCP tools pull structured signal from **`DocumentReference`** content and compute screening tiers. Here the bundle view matters as much as the score — what was done in the first hour, and **what blocked therapy** if notes say so.”

**Optional:** If **PA Tools MCP** is attached, mention PA as a **separate MCP**, not this repo.

---

## 1:00–1:20 — Prompt 2: Bundle compliance

**Do:** Paste **Prompt 2**.

**Say:**

> “Second prompt — bundle accountability. The agent should cite **cultures, lactate, antibiotics**, and surface **barriers** documented in the chart, such as authorization or formulary constraints.”

**Visual:** Scroll to any tabular bundle summary.

---

## 1:20–1:50 — Prompt 3: De-escalation

**Do:** Paste **Prompt 3**. Ensure **Day 3** microbiology is in a **`DocumentReference`** (upload from `demo-data/marcus_williams_day3_clinical_update.txt`).

**Expect:** **`RecommendAntibioticDeEscalation`**.

**Say:**

> “Day three — urine source **E. coli** with sensitivities in the note. The stewardship tool **narrows** from broad empiric therapy when the chart supports it and documents **ESBL / resistance** context if present. De‑escalation is a draft for the attending — not an order.”

---

## 1:50–2:15 — Prompt 4: PCT stopping

**Do:** Paste **Prompt 4**.

**Expect:** **`MonitorProcalcitoninAndStop`**.

**Say:**

> “Procalcitonin trajectory from the sample note goes **18.4 → 9.2 → 4.1 → 0.8 → 0.3 ng/mL**. The tool applies **coded thresholds** — the LLM does not invent cutoffs. Output should clearly state **support** vs **continue** and cite evidence framing used in the implementation.”

---

## 2:15–2:50 — Prompt 5: Discharge package

**Do:** Paste **Prompt 5**.

**Expect:** **`GenerateSepsisDischargePackage`**.

**Say:**

> “Before discharge, primary care needs a usable package — not a wall of text. This tool drafts **handoff**, **patient education**, and a **structured follow-up outline** so transitions are actionable.”

---

## 2:50–3:00 — Close

**Say:**

> “**Detect → treat → narrow → stop → transition.** Open **MCP** tools, **FHIR documents**, **deterministic medicine** where it matters. Repository and public endpoint on the Devpost page. **Clinical decision support only — physician approval required.**”

**Visual:** Cut to title card with **GitHub** ([github.com/shaileshdev4/sepsis-mcp-server](https://github.com/shaileshdev4/sepsis-mcp-server)), **MCP URL**, hackathon name.

---

## Recording checklist

- [ ] No PHI beyond synthetic Marcus scenario  
- [ ] Browser zoom readable; tool names visible in trace  
- [ ] Audio levels even; export 1080p if possible  
- [ ] End screen: repo + MCP URL + safety line  
