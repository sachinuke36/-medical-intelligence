#!/usr/bin/env python3
"""
Script to ingest drug labels from OpenFDA API.

Usage:
    python scripts/ingest_openfda.py --drugs aspirin ibuprofen
    python scripts/ingest_openfda.py --drugs aspirin --output data/processed
"""

import asyncio
import argparse
import json
from pathlib import Path
import sys

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.ingestion.pipeline import IngestionPipeline
from config.logging_config import setup_logging, get_logger

logger = get_logger(__name__)


async def main(
    drug_names: list[str],
    output_dir: str,
    chunk_size: int,
    chunk_overlap: int,
    chunker_type: str,
):
    """Run ingestion from OpenFDA."""
    setup_logging()

    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    logger.info(
        "Starting OpenFDA ingestion",
        drugs=drug_names,
        output_dir=output_dir,
    )

    # Initialize pipeline
    pipeline = IngestionPipeline(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        chunker_type=chunker_type,
    )

    # Track results
    all_documents = []
    all_chunks = []

    # Ingest drugs
    async for processed in pipeline.ingest_from_openfda(drug_names):
        doc_info = {
            "document_id": processed.document.document_id,
            "drug_names": processed.document.metadata.drug_names,
            "source_url": processed.document.metadata.source_url,
            "num_chunks": len(processed.chunks),
            "content_preview": processed.document.content[:500],
        }
        all_documents.append(doc_info)

        # Collect chunks
        for chunk in processed.chunks:
            chunk_info = {
                "chunk_id": chunk.chunk_id,
                "document_id": chunk.document_id,
                "chunk_index": chunk.metadata.chunk_index,
                "section_name": chunk.metadata.section_name,
                "content": chunk.content,
                "drug_names": chunk.metadata.drug_names,
            }
            all_chunks.append(chunk_info)

        logger.info(
            "Processed drug",
            drug_names=processed.document.metadata.drug_names,
            chunks=len(processed.chunks),
        )

    # Save results
    documents_file = output_path / "documents.json"
    with open(documents_file, "w") as f:
        json.dump(all_documents, f, indent=2, default=str)

    chunks_file = output_path / "chunks.json"
    with open(chunks_file, "w") as f:
        json.dump(all_chunks, f, indent=2, default=str)

    # Print summary
    print("\n" + "=" * 50)
    print("INGESTION SUMMARY")
    print("=" * 50)
    print(f"Total documents: {len(all_documents)}")
    print(f"Total chunks: {len(all_chunks)}")
    print(f"Output directory: {output_path}")
    print(f"Documents file: {documents_file}")
    print(f"Chunks file: {chunks_file}")
    print("=" * 50)

    # Print document details
    for doc in all_documents:
        print(f"\nDrug: {', '.join(doc['drug_names'])}")
        print(f"  Document ID: {doc['document_id']}")
        print(f"  Chunks: {doc['num_chunks']}")
        print(f"  Source: {doc['source_url']}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Ingest drug labels from OpenFDA"
    )
    parser.add_argument(
        "--drugs",
        nargs="+",
        required=True,
        help="Drug names to ingest",
    )
    parser.add_argument(
        "--output",
        default="data/processed",
        help="Output directory for processed data",
    )
    parser.add_argument(
        "--chunk-size",
        type=int,
        default=512,
        help="Chunk size in characters",
    )
    parser.add_argument(
        "--chunk-overlap",
        type=int,
        default=50,
        help="Overlap between chunks",
    )
    parser.add_argument(
        "--chunker",
        choices=["recursive", "semantic", "section"],
        default="section",
        help="Chunking strategy",
    )

    args = parser.parse_args()

    asyncio.run(main(
        drug_names=args.drugs,
        output_dir=args.output,
        chunk_size=args.chunk_size,
        chunk_overlap=args.chunk_overlap,
        chunker_type=args.chunker,
    ))
