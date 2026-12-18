#!/usr/bin/env python3
"""
Complete ingestion and embedding pipeline script.

Fetches drug data from OpenFDA, generates embeddings, and stores in Milvus.

Usage:
    python scripts/ingest_and_embed.py --drugs aspirin ibuprofen
    python scripts/ingest_and_embed.py --drugs aspirin --collection medical_docs
"""

import asyncio
import argparse
from pathlib import Path
import sys

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from config.logging_config import setup_logging, get_logger
from src.ingestion.pipeline import IngestionPipeline
from src.embeddings.sentence_transformer import SentenceTransformerEmbedding
from src.embeddings.batch_processor import BatchEmbeddingProcessor
from src.vectorstore.milvus_store import MilvusVectorStore
from src.vectorstore.collection_manager import MilvusHealthCheck

logger = get_logger(__name__)


async def main(
    drug_names: list[str],
    collection_name: str,
    chunk_size: int,
    batch_size: int,
    embedding_model: str,
):
    """Run the complete ingestion and embedding pipeline."""
    setup_logging()

    logger.info(
        "Starting ingestion pipeline",
        drugs=drug_names,
        collection=collection_name,
    )

    # Check Milvus health
    health_check = MilvusHealthCheck()
    health = health_check.full_health_check()

    if health["status"] != "healthy":
        logger.error(
            "Milvus is not healthy",
            status=health["status"],
            error=health.get("error"),
        )
        print("\nERROR: Cannot connect to Milvus.")
        print("Make sure Milvus is running:")
        print("  docker run -d --name milvus -p 19530:19530 milvusdb/milvus:latest")
        return

    logger.info("Milvus health check passed", version=health.get("version"))

    # Initialize components
    logger.info("Initializing embedding model", model=embedding_model)
    embedding_model_instance = SentenceTransformerEmbedding(
        model_name=embedding_model,
        cache_enabled=True,
    )

    batch_processor = BatchEmbeddingProcessor(
        embedding_model=embedding_model_instance,
        batch_size=batch_size,
    )

    ingestion_pipeline = IngestionPipeline(
        chunk_size=chunk_size,
        chunk_overlap=50,
        chunker_type="section",
    )

    # Initialize vector store
    vector_store = MilvusVectorStore(
        collection_name=collection_name,
        embedding_dim=embedding_model_instance.dimension,
    )
    await vector_store.initialize()

    # Track statistics
    total_documents = 0
    total_chunks = 0
    total_embedded = 0

    try:
        # Process each drug
        async for processed_doc in ingestion_pipeline.ingest_from_openfda(drug_names):
            total_documents += 1
            total_chunks += len(processed_doc.chunks)

            drug_name = ", ".join(processed_doc.document.metadata.drug_names) or "Unknown"
            logger.info(
                "Processing drug",
                drug=drug_name,
                chunks=len(processed_doc.chunks),
            )

            # Generate embeddings
            embedded_chunks = await batch_processor.process_chunks(
                processed_doc.chunks,
                show_progress=True,
            )

            # Insert into Milvus
            inserted = await vector_store.insert(embedded_chunks)
            total_embedded += inserted

            logger.info(
                "Inserted chunks",
                drug=drug_name,
                inserted=inserted,
            )

        # Print summary
        print("\n" + "=" * 60)
        print("INGESTION COMPLETE")
        print("=" * 60)
        print(f"Documents processed: {total_documents}")
        print(f"Chunks created: {total_chunks}")
        print(f"Chunks embedded and stored: {total_embedded}")
        print(f"Collection: {collection_name}")
        print(f"Embedding model: {embedding_model}")
        print(f"Embedding dimension: {embedding_model_instance.dimension}")
        print("=" * 60)

        # Collection stats
        stats = await vector_store.get_collection_stats()
        print(f"\nCollection statistics:")
        print(f"  Total entities: {stats['num_entities']}")
        print(f"  Index type: {stats['index_type']}")
        print(f"  Metric type: {stats['metric_type']}")

    finally:
        await vector_store.close()
        batch_processor.shutdown()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Ingest drugs from OpenFDA, embed, and store in Milvus"
    )
    parser.add_argument(
        "--drugs",
        nargs="+",
        required=True,
        help="Drug names to ingest",
    )
    parser.add_argument(
        "--collection",
        default="medical_docs",
        help="Milvus collection name",
    )
    parser.add_argument(
        "--chunk-size",
        type=int,
        default=512,
        help="Chunk size in characters",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=32,
        help="Embedding batch size",
    )
    parser.add_argument(
        "--embedding-model",
        default="sentence-transformers/all-MiniLM-L6-v2",
        help="Sentence Transformer model to use",
    )

    args = parser.parse_args()

    asyncio.run(main(
        drug_names=args.drugs,
        collection_name=args.collection,
        chunk_size=args.chunk_size,
        batch_size=args.batch_size,
        embedding_model=args.embedding_model,
    ))
