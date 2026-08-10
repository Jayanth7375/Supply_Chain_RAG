"""
RAG pipeline: Retrieve relevant chunks, generate answer, manage citations.
"""

import os
from typing import Dict, List, Tuple
from collections import defaultdict

from dotenv import load_dotenv
import chromadb
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_core.messages import HumanMessage, SystemMessage

from config import (
    CHROMA_DIR, COLLECTION_NAME, EMBEDDING_MODEL, LLM_MODEL,
    LLM_TEMPERATURE, TOP_K, SYSTEM_PROMPT, OPENROUTER_BASE_URL
)

load_dotenv()

def get_chroma_collection():
    """Get ChromaDB collection for retrieval."""
    try:
        client = chromadb.PersistentClient(path=str(CHROMA_DIR))
        collection = client.get_collection(COLLECTION_NAME)
        return collection
    except Exception as e:
        print(f"Error getting collection: {e}")
        return None

def retrieve_context(question: str, top_k: int = TOP_K) -> Tuple[List[Dict], List[str]]:
    """
    Retrieve relevant chunks from ChromaDB.

    Args:
        question: User question
        top_k: Number of chunks to retrieve

    Returns:
        Tuple of (retrieved_chunks_with_metadata, raw_texts)
    """
    collection = get_chroma_collection()

    if not collection:
        return [], []

    # Embed the question (OpenRouter via OpenAI-compatible API)
    embeddings = OpenAIEmbeddings(
        model=EMBEDDING_MODEL,
        api_key=os.getenv("OPENROUTER_API_KEY"),
        base_url=OPENROUTER_BASE_URL
    )
    question_embedding = embeddings.embed_query(question)

    # Query collection
    results = collection.query(
        query_embeddings=[question_embedding],
        n_results=top_k
    )

    # Process results
    retrieved_chunks = []
    texts = []

    if results and results.get("documents"):
        for i, doc in enumerate(results["documents"][0]):
            metadata = results["metadatas"][0][i] if results.get("metadatas") else {}
            retrieved_chunks.append({
                "content": doc,
                "page": metadata.get("page"),
                "filename": metadata.get("filename")
            })
            texts.append(doc)

    return retrieved_chunks, texts

def extract_sources(retrieved_chunks: List[Dict]) -> List[Dict]:
    """
    Extract unique sources from retrieved chunks.

    Args:
        retrieved_chunks: List of chunks with metadata

    Returns:
        List of unique sources: [{"file": "...", "page": N}, ...]
    """
    sources = {}

    for chunk in retrieved_chunks:
        key = (chunk.get("filename"), chunk.get("page"))
        if key[0]:  # Only if filename exists
            sources[key] = {"file": key[0], "page": key[1]}

    return list(sources.values())

def generate_answer(
    question: str,
    context_texts: List[str],
    retrieved_chunks: List[Dict]
) -> Dict:
    """
    Generate answer using GPT-4o with retrieved context.

    Args:
        question: User question
        context_texts: Retrieved context chunks
        retrieved_chunks: Chunks with metadata for citation

    Returns:
        Dictionary with: answer, sources, retrieved_chunks
    """
    if not context_texts:
        return {
            "answer": "The information is not available in the uploaded documents.",
            "sources": [],
            "retrieved_chunks": []
        }

    # Build context
    context = "\n\n---\n\n".join(context_texts)

    # Build messages
    messages = [
        SystemMessage(content=SYSTEM_PROMPT),
        HumanMessage(content=f"""Context from documents:

{context}

---

User Question: {question}

Please provide a clear, direct answer based only on the context above.""")
    ]

    # Call GPT-4o (OpenRouter via OpenAI-compatible API)
    llm = ChatOpenAI(
        model=LLM_MODEL,
        temperature=LLM_TEMPERATURE,
        max_tokens=250,  # Reduced from 600 for additional credit conservation
        api_key=os.getenv("OPENROUTER_API_KEY"),
        base_url=OPENROUTER_BASE_URL
    )

    response = llm.invoke(messages)
    answer = response.content

    # Extract sources
    sources = extract_sources(retrieved_chunks)

    return {
        "answer": answer,
        "sources": sources,
        "retrieved_chunks": retrieved_chunks
    }

def answer_question(question: str) -> Dict:
    """
    Complete RAG pipeline: retrieve, generate, cite.

    Args:
        question: User question

    Returns:
        Dictionary with: answer, sources, retrieved_chunks
    """
    if not question.strip():
        return {
            "answer": "Please enter a question.",
            "sources": [],
            "retrieved_chunks": []
        }

    # Retrieve
    retrieved_chunks, context_texts = retrieve_context(question)

    # Generate
    result = generate_answer(question, context_texts, retrieved_chunks)

    return result

def check_collection_exists() -> bool:
    """Check if collection is indexed and ready."""
    collection = get_chroma_collection()
    if not collection:
        return False

    try:
        count = len(collection.get()["ids"] or [])
        return count > 0
    except Exception:
        return False

def get_collection_info() -> Dict:
    """Get information about the indexed collection."""
    collection = get_chroma_collection()

    if not collection:
        return {"exists": False, "chunks": 0, "documents": []}

    try:
        data = collection.get()
        chunk_count = len(data["ids"] or [])

        # Extract unique documents
        unique_docs = set()
        for meta in (data.get("metadatas") or []):
            if meta and "filename" in meta:
                unique_docs.add(meta["filename"])

        return {
            "exists": True,
            "chunks": chunk_count,
            "documents": sorted(list(unique_docs))
        }
    except Exception:
        return {"exists": False, "chunks": 0, "documents": []}

if __name__ == "__main__":
    # Test
    result = answer_question("Which supplier had the highest spend in Q1?")
    print("\nQuestion: Which supplier had the highest spend in Q1?")
    print(f"Answer: {result['answer']}")
    print(f"\nSources: {result['sources']}")
