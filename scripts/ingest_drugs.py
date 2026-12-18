#!/usr/bin/env python3
"""
Simple script to ingest drug data from OpenFDA into Pinecone.

Usage:
    python scripts/ingest_drugs.py metformin lisinopril warfarin
    python scripts/ingest_drugs.py --all  # Ingest common drugs
"""

import asyncio
import sys
import httpx

from src.vectorstore.pinecone_store import PineconeVectorStore
from src.embeddings.sentence_transformer import SentenceTransformerEmbedding
from src.models.documents import DocumentChunk, ChunkMetadata
from config.constants import SourceName, DocumentType
from config.logging_config import get_logger

logger = get_logger(__name__)

# Common drugs to ingest
COMMON_DRUGS = [
    "metformin", "lisinopril", "amlodipine", "metoprolol", "omeprazole",
    "simvastatin", "losartan", "gabapentin", "hydrochlorothiazide", "sertraline",
    "atorvastatin", "levothyroxine", "acetaminophen", "ibuprofen", "aspirin",
    "warfarin", "prednisone", "amoxicillin", "azithromycin", "albuterol",
]


async def fetch_drug_label(drug_name: str) -> dict | None:
    """Fetch drug label from OpenFDA API."""
    url = f"https://api.fda.gov/drug/label.json"
    params = {
        "search": f'openfda.generic_name:"{drug_name}" OR openfda.brand_name:"{drug_name}"',
        "limit": 1,
    }

    async with httpx.AsyncClient() as client:
        try:
            response = await client.get(url, params=params, timeout=30.0)
            if response.status_code == 200:
                data = response.json()
                if data.get("results"):
                    return data["results"][0]
        except Exception as e:
            logger.error(f"Failed to fetch {drug_name}: {e}")
    return None


def extract_sections(label: dict) -> list[dict]:
    """Extract relevant sections from drug label."""
    sections = []

    section_mapping = {
        "indications_and_usage": "INDICATIONS AND USAGE",
        "dosage_and_administration": "DOSAGE AND ADMINISTRATION",
        "contraindications": "CONTRAINDICATIONS",
        "warnings_and_cautions": "WARNINGS AND PRECAUTIONS",
        "warnings": "WARNINGS",
        "adverse_reactions": "ADVERSE REACTIONS",
        "drug_interactions": "DRUG INTERACTIONS",
        "use_in_specific_populations": "USE IN SPECIFIC POPULATIONS",
        "overdosage": "OVERDOSAGE",
        "clinical_pharmacology": "CLINICAL PHARMACOLOGY",
        "mechanism_of_action": "MECHANISM OF ACTION",
        "boxed_warning": "BOXED WARNING",
    }

    # Get drug names
    openfda = label.get("openfda", {})
    drug_names = openfda.get("generic_name", []) + openfda.get("brand_name", [])
    drug_names = [d.lower() for d in drug_names]

    for field, section_name in section_mapping.items():
        content_list = label.get(field, [])
        if content_list:
            content = " ".join(content_list) if isinstance(content_list, list) else content_list
            if len(content) > 50:  # Skip very short sections
                sections.append({
                    "content": content[:2000],  # Limit size
                    "section_name": section_name,
                    "drug_names": drug_names,
                })

    return sections


async def ingest_drugs(drug_names: list[str]):
    """Ingest drug labels into Pinecone."""
    print("=" * 50)
    print("Medical Intelligence - Drug Data Ingestion")
    print("=" * 50)
    print()

    # Initialize components
    print("Initializing embedding model...")
    embedder = SentenceTransformerEmbedding()

    print("Connecting to Pinecone...")
    store = PineconeVectorStore()
    await store.initialize()

    total_chunks = 0

    for drug_name in drug_names:
        print(f"\nProcessing: {drug_name}")

        # Fetch from OpenFDA
        label = await fetch_drug_label(drug_name)
        if not label:
            print(f"  - No data found for {drug_name}")
            continue

        # Extract sections
        sections = extract_sections(label)
        if not sections:
            print(f"  - No sections extracted for {drug_name}")
            continue

        print(f"  - Found {len(sections)} sections")

        # Create chunks
        chunks = []
        for i, section in enumerate(sections):
            embedding = embedder.embed_query(section["content"])

            metadata = ChunkMetadata(
                chunk_id=f"{drug_name}_{i}",
                document_id=f"openfda_{drug_name}",
                chunk_index=i,
                section_name=section["section_name"],
                source_name=SourceName.OPENFDA,
                source_url=f"https://api.fda.gov/drug/label.json?search={drug_name}",
                document_type=DocumentType.DRUG_LABEL,
                drug_names=section["drug_names"],
            )

            chunk = DocumentChunk(
                content=section["content"],
                metadata=metadata,
                embedding=embedding,
            )
            chunks.append(chunk)

        # Insert into Pinecone
        inserted = await store.insert(chunks)
        total_chunks += inserted
        print(f"  - Inserted {inserted} chunks")

    # Final stats
    print()
    print("=" * 50)
    count = await store.count()
    print(f"Total vectors in Pinecone: {count}")
    print("=" * 50)

    await store.close()


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python scripts/ingest_drugs.py drug1 drug2 ...")
        print("       python scripts/ingest_drugs.py --all")
        sys.exit(1)

    if sys.argv[1] == "--all":
        drugs = COMMON_DRUGS
    else:
        drugs = [d.lower().strip() for d in sys.argv[1:]]

    print(f"Drugs to ingest: {', '.join(drugs)}")
    asyncio.run(ingest_drugs(drugs))
