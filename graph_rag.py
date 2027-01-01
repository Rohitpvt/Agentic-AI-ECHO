import json
import os
from collections import deque
from pathlib import Path
from dotenv import load_dotenv
from google import genai

load_dotenv()

BASE_DIR = Path(__file__).parent
SOURCE_DIRS = [BASE_DIR / "knowledge", BASE_DIR / "notes"]
GRAPH_FILE = BASE_DIR / "graph_index.json"
MODEL = "gemini-3.1-flash-lite"
SUPPORTED_EXTENSIONS = {".md", ".txt"}


def _get_client() -> genai.Client:
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        raise RuntimeError("GEMINI_API_KEY is missing. Add it to .env and try again.")
    return genai.Client(api_key=api_key)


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


def _extract_triples(client: genai.Client, source: str, text: str) -> list[dict]:
    prompt = (
        "Extract the most important factual relationships from this document as a knowledge graph.\n"
        "Return ONLY a valid JSON array of objects with exact keys: "
        '"source", "relation", "target".\n'
        "Use short, canonical entity names (e.g., 'Rohit Ghosh', 'AI Study Portal', 'Python', 'FastAPI', 'FAISS').\n"
        "Use concise lowercase verb phrases for relations (e.g., 'built', 'uses', 'studied_at', 'interned_at', 'certified_in').\n"
        "Avoid duplicate, trivial, or vague entries. Aim for 5 to 25 high-value triples.\n"
        "Return JSON only—no markdown fences, no extra text.\n\n"
        f"Document ({source}):\n{text}"
    )

    try:
        interaction = client.interactions.create(model=MODEL, input=prompt)
        raw = (interaction.output_text or "").strip()
        if raw.startswith("```"):
            raw = raw.strip("`").removeprefix("json").strip()
        parsed = json.loads(raw)
        if not isinstance(parsed, list):
            return []
        triples = []
        for item in parsed:
            if not isinstance(item, dict):
                continue
            src = str(item.get("source", "")).strip()
            rel = str(item.get("relation", "")).strip()
            tgt = str(item.get("target", "")).strip()
            if src and rel and tgt:
                triples.append({"source": src, "relation": rel, "target": tgt, "doc": source})
        return triples
    except Exception:
        return []


def build_graph() -> dict:
    """Extract entity-relation triples from all .md/.txt files into graph_index.json."""
    (BASE_DIR / "knowledge").mkdir(exist_ok=True)
    docs = _collect_documents()
    client = _get_client()

    all_triples: list[dict] = []
    seen: set[tuple[str, str, str]] = set()
    entities: set[str] = set()

    for source, text in docs:
        for t in _extract_triples(client, source, text):
            key = (t["source"].lower(), t["relation"].lower(), t["target"].lower())
            if key not in seen:
                seen.add(key)
                all_triples.append(t)
                entities.add(t["source"])
                entities.add(t["target"])

    graph_data = {"model": MODEL, "triples": all_triples}
    GRAPH_FILE.write_text(json.dumps(graph_data, indent=2, ensure_ascii=False), encoding="utf-8")
    return {
        "documents": len(docs),
        "entities": len(entities),
        "triples": len(all_triples),
    }


def load_graph() -> list[dict]:
    if not GRAPH_FILE.exists():
        return []
    try:
        data = json.loads(GRAPH_FILE.read_text(encoding="utf-8"))
        if isinstance(data, dict) and isinstance(data.get("triples"), list):
            return data["triples"]
    except (json.JSONDecodeError, OSError):
        pass
    return []


def query_graph(entity: str, depth: int = 2) -> str:
    """Traverse up to `depth` hops around matching entities in the knowledge graph."""
    triples = load_graph()
    if not triples:
        return "Knowledge graph is empty. Run /index to build it."

    query_lower = entity.strip().lower()
    if not query_lower:
        return "Please provide an entity or topic name to search in the graph."

    depth = max(1, min(int(depth), 3))

    # Build undirected adjacency list so we can walk in both directions
    adj: dict[str, list[dict]] = {}
    all_nodes: set[str] = set()
    for t in triples:
        s_key = t["source"].lower()
        t_key = t["target"].lower()
        adj.setdefault(s_key, []).append(t)
        adj.setdefault(t_key, []).append(t)
        all_nodes.add(s_key)
        all_nodes.add(t_key)

    seeds = [node for node in all_nodes if query_lower in node]
    if not seeds:
        return f"No entities matching '{entity}' found in the knowledge graph."

    visited_nodes = set(seeds)
    queue = deque((node, 0) for node in seeds)
    collected: list[dict] = []
    seen_edges: set[tuple[str, str, str]] = set()

    while queue:
        node, hop = queue.popleft()
        if hop >= depth:
            continue
        for t in adj.get(node, []):
            edge_key = (t["source"].lower(), t["relation"].lower(), t["target"].lower())
            if edge_key not in seen_edges:
                seen_edges.add(edge_key)
                collected.append(t)
            for nxt in (t["source"].lower(), t["target"].lower()):
                if nxt not in visited_nodes:
                    visited_nodes.add(nxt)
                    queue.append((nxt, hop + 1))

    if not collected:
        return f"Found entity matching '{entity}', but no connected relationships."

    lines = [
        f"- {t['source']} --[{t['relation']}]--> {t['target']} (from {t['doc']})"
        for t in collected[:40]
    ]
    if len(collected) > 40:
        lines.append(f"... ({len(collected) - 40} more relationships omitted)")
    return f"Knowledge graph relationships around '{entity}' (depth={depth}):\n" + "\n".join(lines)


if __name__ == "__main__":
    stats = build_graph()
    print(f"Built graph from {stats['documents']} document(s): {stats['entities']} entities, {stats['triples']} relationships.")
