import json
from pathlib import Path

MEMORY_FILE = Path(__file__).parent / "memory.json"


def load_memories() -> list[str]:
    if not MEMORY_FILE.exists():
        return []
    try:
        data = json.loads(MEMORY_FILE.read_text(encoding="utf-8"))
        if isinstance(data, list):
            return [str(item).strip() for item in data if str(item).strip()]
    except (json.JSONDecodeError, OSError):
        pass
    return []


def save_memories(memories: list[str]) -> None:
    deduped = []
    seen = set()
    for item in memories:
        clean = item.strip()
        key = clean.lower()
        if clean and key not in seen:
            seen.add(key)
            deduped.append(clean)
    MEMORY_FILE.write_text(json.dumps(deduped, indent=2, ensure_ascii=False), encoding="utf-8")


def add_memory(fact: str) -> list[str]:
    memories = load_memories()
    if fact.strip():
        memories.append(fact.strip())
        save_memories(memories)
    return load_memories()


def clear_memories() -> None:
    save_memories([])


def format_memories_for_prompt(memories: list[str]) -> str:
    if not memories:
        return ""
    bullets = "\n".join(f"- {m}" for m in memories)
    return (
        "\n\n## Long-Term Memory (Important Facts About the User)\n"
        f"{bullets}\n"
        "Use these naturally when relevant, without repeating them awkwardly."
    )
