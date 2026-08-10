"""
Document ingestion pipeline: Load PDFs, chunk, embed, and store in ChromaDB.
"""

import os
import hashlib
from pathlib import Path
from typing import List, Dict, Tuple

from dotenv import load_dotenv
import chromadb
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings

from config import (
    DATA_DIR, CHROMA_DIR, PDF_FILES, CHUNK_SIZE, CHUNK_OVERLAP,
    COLLECTION_NAME, EMBEDDING_MODEL, OPENROUTER_BASE_URL
)

load_dotenv()

def get_chroma_client():
    """Get or create a persistent Chroma client."""
    # Ensure chroma_db directory exists
    CHROMA_DIR.mkdir(exist_ok=True)

    # Use new Chroma persistent client API
    client = chromadb.PersistentClient(path=str(CHROMA_DIR))
    return client

def load_and_chunk_pdfs() -> List[Dict]:
    """
    Load PDFs and chunk them with metadata preservation.

    Returns:
        List of dictionaries with: content, page, filename, chunk_id
    """
    chunks_data = []

    for pdf_filename in PDF_FILES:
        pdf_path = DATA_DIR / pdf_filename

        if not pdf_path.exists():
            print(f"Warning: {pdf_filename} not found at {pdf_path}")
            continue

        print(f"Loading {pdf_filename}...")
        loader = PyPDFLoader(str(pdf_path))
        pages = loader.load()

        print(f"  Loaded {len(pages)} pages")

        # Split into chunks
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=CHUNK_SIZE,
            chunk_overlap=CHUNK_OVERLAP,
            separators=["\n\n", "\n", " ", ""]
        )

        for page_num, page in enumerate(pages):
            page_chunks = splitter.split_text(page.page_content)

            for chunk_idx, chunk_text in enumerate(page_chunks):
                if not chunk_text.strip():
                    continue

                # Create unique chunk ID for deduplication
                chunk_id = hashlib.md5(
                    f"{pdf_filename}_{page_num}_{chunk_idx}_{chunk_text[:100]}".encode()
                ).hexdigest()

                chunks_data.append({
                    "id": chunk_id,
                    "content": chunk_text,
                    "page": page_num + 1,  # Human-readable page number (1-indexed)
                    "filename": pdf_filename,
                    "metadata": {
                        "page": page_num + 1,
                        "filename": pdf_filename,
                        "chunk_id": chunk_id
                    }
                })

    return chunks_data

def embed_and_store(chunks_data: List[Dict]) -> Tuple[int, int]:
    """
    Embed chunks and store in ChromaDB with deduplication.

    Returns:
        Tuple of (new_chunks_added, total_chunks_in_collection)
    """
    if not chunks_data:
        print("No chunks to store.")
        return 0, 0

    print(f"\nEmbedding {len(chunks_data)} chunks...")

    # Initialize embeddings (OpenRouter via OpenAI-compatible API)
    embeddings = OpenAIEmbeddings(
        model=EMBEDDING_MODEL,
        api_key=os.getenv("OPENROUTER_API_KEY"),
        base_url=OPENROUTER_BASE_URL
    )

    # Get Chroma client and collection
    client = get_chroma_client()

    try:
        collection = client.get_collection(COLLECTION_NAME)
        print(f"Using existing collection: {COLLECTION_NAME}")
        existing_ids = set(collection.get()["ids"] or [])
    except Exception:
        print(f"Creating new collection: {COLLECTION_NAME}")
        collection = client.create_collection(
            name=COLLECTION_NAME,
            metadata={"hnsw:space": "cosine"}
        )
        existing_ids = set()

    # Filter out duplicates
    new_chunks = [c for c in chunks_data if c["id"] not in existing_ids]

    if not new_chunks:
        print("All chunks already in database (no duplicates).")
        total = len(collection.get()["ids"] or [])
        return 0, total

    print(f"Adding {len(new_chunks)} new chunks (skipping {len(chunks_data) - len(new_chunks)} duplicates)")

    # Embed and add to collection
    for chunk in new_chunks:
        embedding = embeddings.embed_query(chunk["content"])

        collection.add(
            ids=[chunk["id"]],
            embeddings=[embedding],
            documents=[chunk["content"]],
            metadatas=[chunk["metadata"]]
        )

    # Get final count
    total = len(collection.get()["ids"] or [])

    return len(new_chunks), total

def ingest_documents() -> Tuple[int, int]:
    """
    Main ingestion pipeline: load, chunk, embed, store.

    Returns:
        Tuple of (new_chunks_added, total_chunks_in_collection)
    """
    print("=" * 60)
    print("DOCUMENT INGESTION PIPELINE")
    print("=" * 60)

    # Load and chunk
    chunks_data = load_and_chunk_pdfs()
    print(f"\nTotal chunks created: {len(chunks_data)}")

    # Embed and store
    new_added, total = embed_and_store(chunks_data)

    print("\n" + "=" * 60)
    print(f"INGESTION COMPLETE")
    print(f"New chunks added: {new_added}")
    print(f"Total chunks in collection: {total}")
    print("=" * 60)

    return new_added, total

if __name__ == "__main__":
    ingest_documents()
