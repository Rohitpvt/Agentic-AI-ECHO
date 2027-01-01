import json
import math
import os
from pathlib import Path
from dotenv import load_dotenv
from google import genai
from google.genai import types

load_dotenv()

BASE_DIR = Path(__file__).parent
SOURCE_DIRS = [BASE_DIR / "knowledge", BASE_DIR / "notes"]
INDEX_FILE = BASE_DIR / "rag_index.json"

EMBED_MODEL = "gemini-embedding-2"
EMBED_DIMENSIONS = 768
CHUNK_SIZE = 600
CHUNK_OVERLAP = 100
SUPPORTED_EXTENSIONS = {".md", ".txt"}


def _get_client() -> genai.Client:
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        raise RuntimeError("GEMINI_API_KEY is missing. Add it to .env and try again.")
    return genai.Client(api_key=api_key)


def _embed_text(client: genai.Client, text: str) -> list[float]:
    response = client.models.embed_content(
        model=EMBED_MODEL,
        contents=text,
        config=types.EmbedContentConfig(output_dimensionality=EMBED_DIMENSIONS),
    )
    return list(response.embeddings[0].values)


def _cosine_similarity(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    norm_a = math.sqrt(sum(x * x for x in a))
    norm_b = math.sqrt(sum(y * y for y in b))
    if norm_a == 0 or norm_b == 0:
        return 0.0
    return dot / (norm_a * norm_b)


def chunk_text(text: str, chunk_size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP) -> list[str]:
    """Split text on paragraph boundaries, keeping chunks near chunk_size with overlap."""
    paragraphs = [p.strip() for p in text.split("\n\n") if p.strip()]
    if not paragraphs:
        return []

    chunks: list[str] = []
    current = ""

    for para in paragraphs:
        if len(current) + len(para) + 2 <= chunk_size:
            current = f"{current}\n\n{para}" if current else para
            continue

        if current:
            chunks.append(current)
            tail = current[-overlap:] if overlap > 0 else ""
            current = f"{tail}\n\n{para}".strip() if tail else para
        else:
            # Single paragraph longer than chunk_size: slice with overlap
            step = max(chunk_size - overlap, 1)
            for start in range(0, len(para), step):
                part = para[start : start + chunk_size].strip()
                if part:
                    chunks.append(part)
            current = ""

    if current:
        chunks.append(current)

    return chunks


def _collect_documents() -> list[tuple[str, str]]:
    docs: list[tuple[str, str]] = []
    for folder in SOURCE_DIRS:
        if not folder.exists():
            continue
        for path in sorted(folder.rglob("*")):
            if path.is_file() and path.suffix.lower() in SUPPORTED_EXTENSIONS:
                text = path.read_text(encoding="utf-8", errors="ignore").strip()
                if text:
                    rel = path.relative_to(BASE_DIR).as_posix()
                    docs.append((rel, text))
    return docs


def build_index() -> dict:
    """Chunk and embed all .md/.txt files in knowledge/ and notes/ into rag_index.json."""
    (BASE_DIR / "knowledge").mkdir(exist_ok=True)
    docs = _collect_documents()
    client = _get_client()

    entries = []
    for source, text in docs:
        for idx, chunk in enumerate(chunk_text(text)):
            # gemini-embedding-2 retrieval format: embed each chunk individually
            formatted = f"title: {source} | text: {chunk}"
            vector = _embed_text(client, formatted)
            entries.append({
                "source": source,
                "chunk_id": idx,
                "text": chunk,
                "vector": vector,
            })

    index_data = {
        "model": EMBED_MODEL,
        "dimensions": EMBED_DIMENSIONS,
        "chunks": entries,
    }
    INDEX_FILE.write_text(json.dumps(index_data, ensure_ascii=False), encoding="utf-8")
    return {
        "documents": len(docs),
        "chunks": len(entries),
        "model": EMBED_MODEL,
        "dimensions": EMBED_DIMENSIONS,
    }


def load_index() -> dict:
    if not INDEX_FILE.exists():
        return {"model": EMBED_MODEL, "dimensions": EMBED_DIMENSIONS, "chunks": []}
    try:
        data = json.loads(INDEX_FILE.read_text(encoding="utf-8"))
        if isinstance(data, dict) and isinstance(data.get("chunks"), list):
            return data
    except (json.JSONDecodeError, OSError):
        pass
    return {"model": EMBED_MODEL, "dimensions": EMBED_DIMENSIONS, "chunks": []}


def search_knowledge(query: str, top_k: int = 3) -> str:
    """Retrieve the top_k most relevant chunks for a query with source citations."""
    index_data = load_index()
    chunks = index_data.get("chunks", [])
    if not chunks:
        return "Knowledge base index is empty. Add .md/.txt files to knowledge/ or notes/ and run /index."

    if index_data.get("model") != EMBED_MODEL or index_data.get("dimensions") != EMBED_DIMENSIONS:
        return "Knowledge base index was built with a different embedding model or dimension. Run /index to rebuild it."

    client = _get_client()
    query_vec = _embed_text(client, f"task: question answering | query: {query}")

    scored = []
    for entry in chunks:
        score = _cosine_similarity(query_vec, entry["vector"])
        scored.append((score, entry))

    scored.sort(key=lambda item: item[0], reverse=True)
    top = scored[:top_k]

    results = []
    for score, entry in top:
        results.append(
            f"[Source: {entry['source']} | chunk {entry['chunk_id']} | score: {score:.3f}]\n"
            f"{entry['text']}"
        )
    return "\n\n---\n\n".join(results)


if __name__ == "__main__":
    stats = build_index()
    print(f"Indexed {stats['documents']} document(s) into {stats['chunks']} chunk(s) using {stats['model']} ({stats['dimensions']} dims).")
