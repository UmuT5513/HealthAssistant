"""
fhir_ingest.py
==============
Entry point for ingesting the Synthea FHIR bulk dataset into Graphiti.

Provider flags
--------------
  --llm-provider        openai (default) | gemini
  --embedding-provider  openai (default) | huggingface

Usage examples
--------------
# Full test with 5 patients only (recommended first run)
python fhir_ingest.py --resource-type Patient --limit 5

# Use Gemini for extraction + local HuggingFace embedder
python fhir_ingest.py --llm-provider gemini --embedding-provider huggingface --resource-type Patient --limit 5

# Ingest all Conditions
python fhir_ingest.py --resource-type Condition

# Ingest everything
python fhir_ingest.py

# Ingest Encounters with custom batch size and delay
python fhir_ingest.py --resource-type Encounter --batch-size 5 --delay 2.0

Environment
-----------
Requires NEO4J_URI, NEO4J_USER, NEO4J_PASSWORD in .env.
OPENAI_API_KEY required when using openai provider (LLM or embedding).
GEMINI_API_KEY required when LLM_PROVIDER=gemini.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import os
import time
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

# ---------------------------------------------------------------------------
# Provider flags must be parsed and injected into env BEFORE importing the
# graphiti_client module, because it reads the env vars at import time.
# ---------------------------------------------------------------------------
_pre_parser = argparse.ArgumentParser(add_help=False)
_pre_parser.add_argument("--llm-provider", default=None)
_pre_parser.add_argument("--embedding-provider", default=None)
_pre_args, _ = _pre_parser.parse_known_args()

if _pre_args.llm_provider:
    os.environ["LLM_PROVIDER"] = _pre_args.llm_provider
if _pre_args.embedding_provider:
    os.environ["EMBEDDING_PROVIDER"] = _pre_args.embedding_provider

from utils.graphiti_client import graphiti_client, init_graphiti  # noqa: E402
from utils.extract_reference import auto_ingest_to_graphiti  # noqa: E402

# ---------------------------------------------------------------------------
# Logging — console + file
# ---------------------------------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
    handlers=[
        logging.StreamHandler(),
        logging.FileHandler("ingest_log.txt", encoding="utf-8"),
    ],
)
logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Dataset configuration
# ---------------------------------------------------------------------------

FHIR_DIR = Path("sample-bulk-fhir-datasets-100-patients")

# Ingestion order: independent master data first, then dependent clinical data.
# This way, when Graphiti extracts relationships, the referenced entities
# (Patient, Practitioner, etc.) are already present in the graph.
INGESTION_ORDER: list[str] = [
    "Patient",
    "Organization",
    "Practitioner",
    "PractitionerRole",
    "Location",
    "EpisodeOfCare",
    "Encounter",
    "AllergyIntolerance",
    "Condition",
    "Device",
    "Immunization",
    "Specimen",
    "MedicationRequest",
    "ServiceRequest",
    "Procedure",
    "DiagnosticReport",
    "Observation",
    "DocumentReference",
]

DEFAULT_BATCH_SIZE = 10   # episodes per async batch
DEFAULT_DELAY = 10.0       # seconds between batches (rate-limit buffer)


# ---------------------------------------------------------------------------
# NDJSON helpers
# ---------------------------------------------------------------------------

def iter_ndjson(path: Path):
    """Yield parsed JSON objects from an NDJSON file, skipping blank lines."""
    with path.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                try:
                    yield json.loads(line)
                except json.JSONDecodeError as exc:
                    logger.warning("Skipping malformed line in %s: %s", path.name, exc)


def find_ndjson_files(resource_type: str) -> list[Path]:
    """Return all NDJSON files matching a resource type (e.g. Observation.000, .001…)."""
    return sorted(FHIR_DIR.glob(f"{resource_type}.*.ndjson"))


# ---------------------------------------------------------------------------
# Batch ingestion
# ---------------------------------------------------------------------------

async def ingest_resource_type(
    resource_type: str,
    limit: int | None,
    batch_size: int,
    delay: float,
) -> tuple[int, int]:
    """
    Ingest all NDJSON files for a given resource type.

    Returns:
        (success_count, error_count)
    """
    files = find_ndjson_files(resource_type)
    if not files:
        logger.warning("No NDJSON files found for resource type: %s", resource_type)
        return 0, 0

    success, errors = 0, 0
    total_processed = 0

    for ndjson_file in files:
        logger.info("📂 Processing file: %s", ndjson_file.name)

        batch: list[dict] = []

        for resource in iter_ndjson(ndjson_file):
            if limit is not None and total_processed >= limit:
                break

            batch.append(resource)
            total_processed += 1

            if len(batch) >= batch_size:
                s, e = await _flush_batch(batch, resource_type)
                success += s
                errors += e
                batch.clear()
                if delay > 0:
                    await asyncio.sleep(delay)

        # Flush remaining
        if batch and (limit is None or total_processed <= limit):
            s, e = await _flush_batch(batch, resource_type)
            success += s
            errors += e

        if limit is not None and total_processed >= limit:
            logger.info("Reached --limit %d for %s, stopping.", limit, resource_type)
            break

    return success, errors


async def _flush_batch(batch: list[dict], resource_type: str) -> tuple[int, int]:
    """Run a batch of ingest coroutines concurrently. Returns (success, error) counts."""
    tasks = [auto_ingest_to_graphiti(r) for r in batch]
    results = await asyncio.gather(*tasks, return_exceptions=True)

    success, errors = 0, 0
    for i, result in enumerate(results):
        if isinstance(result, Exception):
            rid = batch[i].get("id", "?")
            logger.error(
                "❌ Failed to ingest %s/%s: %s",
                resource_type, rid, result,
            )
            errors += 1
        else:
            success += 1

    logger.info("  ✅ Batch done: %d ok, %d errors", success, errors)
    return success, errors


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Ingest a Synthea FHIR bulk dataset into Graphiti.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument(
        "--resource-type",
        metavar="TYPE",
        help=(
            "Only ingest this FHIR resource type (e.g. Patient, Condition). "
            "Omit to ingest all types in the recommended order."
        ),
    )
    parser.add_argument(
        "--limit",
        type=int,
        metavar="N",
        help="Stop after N records per resource type (useful for testing).",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=DEFAULT_BATCH_SIZE,
        metavar="N",
        help=f"Number of episodes to await concurrently per batch (default: {DEFAULT_BATCH_SIZE}).",
    )
    parser.add_argument(
        "--delay",
        type=float,
        default=DEFAULT_DELAY,
        metavar="SECS",
        help=f"Seconds to wait between batches to avoid rate limiting (default: {DEFAULT_DELAY}).",
    )
    parser.add_argument(
        "--skip-init",
        action="store_true",
        help="Skip build_indices_and_constraints() (if already done in a previous run).",
    )
    parser.add_argument(
        "--llm-provider",
        metavar="PROVIDER",
        default=os.environ.get("LLM_PROVIDER", "openai"),
        choices=["openai", "gemini"],
        help="LLM backend for entity/relationship extraction (default: openai).",
    )
    parser.add_argument(
        "--embedding-provider",
        metavar="PROVIDER",
        default=os.environ.get("EMBEDDING_PROVIDER", "openai"),
        choices=["openai", "huggingface"],
        help="Embedding backend (default: openai). 'huggingface' runs locally, no API key needed.",
    )
    return parser.parse_args()


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

async def main() -> None:
    args = parse_args()

    logger.info("=" * 60)
    logger.info("FHIR → Graphiti ingestion starting")
    logger.info("Neo4j URI         : %s", os.environ.get("NEO4J_URI"))
    logger.info("LLM provider      : %s", args.llm_provider)
    logger.info("Embedding provider: %s", args.embedding_provider)
    logger.info("Batch size: %d | Delay: %.1fs | Limit: %s",
                args.batch_size, args.delay, args.limit or "none")
    logger.info("=" * 60)

    # Step 1: Initialise Graphiti (creates Neo4j indexes)
    if not args.skip_init:
        await init_graphiti()

    # Step 2: Determine which resource types to process
    if args.resource_type:
        types_to_process = [args.resource_type]
    else:
        types_to_process = INGESTION_ORDER

    # Step 3: Ingest
    total_success = 0
    total_errors = 0
    wall_start = time.monotonic()

    for resource_type in types_to_process:
        logger.info("")
        logger.info("━━━ %s ━━━", resource_type)
        s, e = await ingest_resource_type(
            resource_type=resource_type,
            limit=args.limit,
            batch_size=args.batch_size,
            delay=args.delay,
        )
        total_success += s
        total_errors += e
        logger.info("   %s total: %d ingested, %d errors", resource_type, s, e)

    elapsed = time.monotonic() - wall_start
    logger.info("")
    logger.info("=" * 60)
    logger.info("Ingestion complete in %.1f s", elapsed)
    logger.info("Total success: %d | Total errors: %d", total_success, total_errors)
    logger.info("Logs saved to ingest_log.txt")
    logger.info("=" * 60)

    await graphiti_client.close()


if __name__ == "__main__":
    asyncio.run(main())
