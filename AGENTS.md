# AGENTS.md — Project Memory

> Quick-reference for AI agents. Read this before touching any file.

---

## Project Overview

**graphiti-health** is a FHIR → Graphiti ingestion pipeline.

It reads Synthea-generated FHIR bulk datasets (NDJSON format, 100 patients),
converts each resource into a Graphiti "episode", and stores it as a
**temporal knowledge graph in Neo4j** using **OpenAI (gpt-4o-mini)** for
automatic entity + relationship extraction.

---

## Tech Stack

| Layer | Technology |
|---|---|
| Language | Python 3.11+ (asyncio) |
| Knowledge Graph | [Graphiti](https://github.com/getzep/graphiti) (`graphiti_core`) |
| Graph Database | Neo4j (local, port 7687) |
| LLM | OpenAI gpt-4o-mini (via Graphiti internals) |
| Embeddings | **Local** — `BAAI/bge-small-en-v1.5`(default) via `sentence-transformers` (free, no API) |
| FHIR Data | Synthea bulk export — NDJSON, 100 patients |
| Env management | `python-dotenv` (`.env` in root) |

---

## Project Structure

```
graphiti-health/
├── fhir_ingest.py                         # CLI entry point — run this
├── .env                                   # secrets (NEO4J_*, OPENAI_API_KEY)
├── .env.example                           # template
├── ingest_log.txt                         # runtime log (auto-generated)
├── sample-bulk-fhir-datasets-100-patients/  # FHIR NDJSON files (18 resource types)
│   ├── Patient.000.ndjson
│   ├── Condition.000.ndjson
│   ├── Observation.000.ndjson   # largest — two shards (*.000, *.001)
│   └── … (18 types total)
└── utils/
    ├── __init__.py
    ├── graphiti_client.py       # Graphiti singleton + init_graphiti()
    ├── fhir_utils.py            # resource_to_episode_args(), fhir_to_human_readable()
    └── extract_reference.py     # auto_ingest_to_graphiti() — core ingest fn
```

---

## Key Files

### `fhir_ingest.py` (entry point)
- Parses CLI args (`--resource-type`, `--limit`, `--batch-size`, `--delay`, `--skip-init`)
- Calls `init_graphiti()` once (creates Neo4j indexes), then loops over NDJSON files
- Batches resources and calls `auto_ingest_to_graphiti()` concurrently
- Ingestion order (master data first, then clinical): Patient → Organization → Practitioner
  → PractitionerRole → Location → EpisodeOfCare → Encounter → AllergyIntolerance →
  Condition → Device → Immunization → Specimen → MedicationRequest → ServiceRequest →
  Procedure → DiagnosticReport → Observation → DocumentReference

### `utils/graphiti_client.py`
- Creates a **module-level singleton** `graphiti_client = Graphiti(...)` on import
- `init_graphiti()` must be awaited once before any `add_episode` calls

### `utils/extract_reference.py`
- `auto_ingest_to_graphiti(resource: dict)` — converts one FHIR dict → episode args → Graphiti

### `utils/fhir_utils.py`
- `resource_to_episode_args(resource)` → builds kwargs for `graphiti_client.add_episode()`
- `fhir_to_human_readable(resource)` → short log-friendly summary string

---

## Environment Variables (`.env`)

```
NEO4J_URI      = neo4j://127.0.0.1:7687
NEO4J_USER     = neo4j
NEO4J_PASSWORD = <password>
OPENAI_API_KEY = <key>
```

---

## Running the Project

### Prerequisites
1. Neo4j running locally on port 7687
2. `.env` populated with valid credentials
3. Python venv activated (`.venv/` exists in root)

### Commands

```powershell
# Activate venv (Windows)
.\.venv\Scripts\Activate.ps1

# Quick test — 5 Patients only
python fhir_ingest.py --resource-type Patient --limit 5

# Single resource type
python fhir_ingest.py --resource-type Condition

# Full ingest (expensive — many OpenAI API calls)
python fhir_ingest.py

# Custom batch size / delay
python fhir_ingest.py --resource-type Encounter --batch-size 5 --delay 2.0

# Skip Neo4j index creation (if already done)
python fhir_ingest.py --skip-init
```

Logs go to both stdout and `ingest_log.txt`.

---

## Common Pitfalls

- **Neo4j must be running** before starting — the client connects at import time
- **`init_graphiti()` builds indexes** — only skip it (`--skip-init`) after the first successful run
- **OpenAI costs**: full ingest (all 18 resource types, 100 patients) makes many LLM calls;
  always test with `--limit 5` first
- **Rate limiting**: default `--delay 1.0` between batches; increase if hitting OpenAI 429s
- **Observation is double-sharded** (`Observation.000` + `Observation.001`) — handled automatically
