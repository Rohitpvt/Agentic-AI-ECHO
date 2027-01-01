import ast
import json
import math
import operator
import re
from datetime import datetime
from pathlib import Path
from memory import add_memory
from rag import search_knowledge as rag_search_knowledge
from graph_rag import query_graph as graph_query

BASE_DIR = Path(__file__).parent
NOTES_DIR = BASE_DIR / "notes"
TASKS_FILE = BASE_DIR / "tasks.json"

_OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
    ast.USub: operator.neg,
    ast.UAdd: operator.pos,
}

_SAFE_FUNCS = {
    "sqrt": math.sqrt,
    "abs": abs,
    "round": round,
}


def _safe_eval(node: ast.AST) -> float:
    if isinstance(node, ast.Expression):
        return _safe_eval(node.body)
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return node.value
    if isinstance(node, ast.BinOp) and type(node.op) in _OPS:
        return _OPS[type(node.op)](_safe_eval(node.left), _safe_eval(node.right))
    if isinstance(node, ast.UnaryOp) and type(node.op) in _OPS:
        return _OPS[type(node.op)](_safe_eval(node.operand))
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
        fn = _SAFE_FUNCS.get(node.func.id)
        if fn is None:
            raise ValueError(f"Unsupported function: {node.func.id}")
        args = [_safe_eval(a) for a in node.args]
        return fn(*args)
    raise ValueError("Unsupported expression.")


def _note_path(title: str) -> Path:
    NOTES_DIR.mkdir(exist_ok=True)
    slug = re.sub(r"[^a-zA-Z0-9_-]+", "_", title.strip()).strip("_").lower()
    if not slug:
        raise ValueError("Note title must contain letters or numbers.")
    path = (NOTES_DIR / f"{slug}.md").resolve()
    if NOTES_DIR.resolve() not in path.parents:
        raise ValueError("Invalid note path.")
    return path


def _load_tasks() -> list[dict]:
    if not TASKS_FILE.exists():
        return []
    try:
        data = json.loads(TASKS_FILE.read_text(encoding="utf-8"))
        if isinstance(data, list):
            return data
    except (json.JSONDecodeError, OSError):
        pass
    return []


def _save_tasks(tasks: list[dict]) -> None:
    TASKS_FILE.write_text(json.dumps(tasks, indent=2, ensure_ascii=False), encoding="utf-8")


# --- Tool implementations ---

def get_current_datetime() -> str:
    now = datetime.now()
    return now.strftime("%A, %B %d, %Y at %I:%M %p")


def calculate(expression: str) -> str:
    tree = ast.parse(expression, mode="eval")
    result = _safe_eval(tree)
    return str(result)


def save_note(title: str, content: str) -> str:
    path = _note_path(title)
    path.write_text(content.strip() + "\n", encoding="utf-8")
    return f"Saved note '{path.name}' in notes/."


def list_notes() -> str:
    if not NOTES_DIR.exists():
        return "No notes found."
    files = sorted(p.name for p in NOTES_DIR.glob("*.md"))
    return "Notes:\n" + "\n".join(f"- {f}" for f in files) if files else "No notes found."


def read_note(title: str) -> str:
    path = _note_path(title)
    if not path.exists():
        return f"Note '{path.name}' not found."
    return path.read_text(encoding="utf-8").strip()


def add_task(task: str) -> str:
    tasks = _load_tasks()
    next_id = max((t["id"] for t in tasks), default=0) + 1
    tasks.append({"id": next_id, "task": task.strip(), "done": False})
    _save_tasks(tasks)
    return f"Added task #{next_id}: {task.strip()}"


def list_tasks() -> str:
    tasks = _load_tasks()
    if not tasks:
        return "No tasks in the list."
    lines = [
        f"[{'x' if t.get('done') else ' '}] #{t['id']}: {t['task']}"
        for t in tasks
    ]
    return "\n".join(lines)


def complete_task(task_id: int) -> str:
    tasks = _load_tasks()
    for t in tasks:
        if t.get("id") == int(task_id):
            t["done"] = True
            _save_tasks(tasks)
            return f"Completed task #{task_id}: {t['task']}"
    return f"Task #{task_id} not found."


def remember_fact(fact: str) -> str:
    add_memory(fact)
    return f"Saved to long-term memory: {fact.strip()}"


def search_knowledge(query: str, top_k: int = 3) -> str:
    return rag_search_knowledge(query, top_k=int(top_k))


def query_graph(entity: str, depth: int = 2) -> str:
    return graph_query(entity, depth=int(depth))


# --- Tool registry & Interactions API declarations ---

TOOL_REGISTRY = {
    "get_current_datetime": get_current_datetime,
    "calculate": calculate,
    "save_note": save_note,
    "list_notes": list_notes,
    "read_note": read_note,
    "add_task": add_task,
    "list_tasks": list_tasks,
    "complete_task": complete_task,
    "remember_fact": remember_fact,
    "search_knowledge": search_knowledge,
    "query_graph": query_graph,
}

TOOL_DECLARATIONS = [
    {
        "type": "function",
        "name": "get_current_datetime",
        "description": "Get the current local date, day of week, and time.",
        "parameters": {"type": "object", "properties": {}},
    },
    {
        "type": "function",
        "name": "calculate",
        "description": "Safely evaluate a math expression (supports +, -, *, /, //, %, **, sqrt, abs, round).",
        "parameters": {
            "type": "object",
            "properties": {
                "expression": {"type": "string", "description": "The arithmetic expression to evaluate, e.g. '145 * 28'."},
            },
            "required": ["expression"],
        },
    },
    {
        "type": "function",
        "name": "save_note",
        "description": "Save a markdown note inside the agent's sandboxed notes/ folder.",
        "parameters": {
            "type": "object",
            "properties": {
                "title": {"type": "string", "description": "Short title for the note file."},
                "content": {"type": "string", "description": "Markdown content to save."},
            },
            "required": ["title", "content"],
        },
    },
    {
        "type": "function",
        "name": "list_notes",
        "description": "List all saved note filenames in the notes/ folder.",
        "parameters": {"type": "object", "properties": {}},
    },
    {
        "type": "function",
        "name": "read_note",
        "description": "Read the contents of a saved note by title from the notes/ folder.",
        "parameters": {
            "type": "object",
            "properties": {
                "title": {"type": "string", "description": "Title of the note to read."},
            },
            "required": ["title"],
        },
    },
    {
        "type": "function",
        "name": "add_task",
        "description": "Add a new to-do task to the persistent task list.",
        "parameters": {
            "type": "object",
            "properties": {
                "task": {"type": "string", "description": "Description of the task to add."},
            },
            "required": ["task"],
        },
    },
    {
        "type": "function",
        "name": "list_tasks",
        "description": "List all to-do tasks and their completion status.",
        "parameters": {"type": "object", "properties": {}},
    },
    {
        "type": "function",
        "name": "complete_task",
        "description": "Mark a to-do task as completed by its numeric task ID.",
        "parameters": {
            "type": "object",
            "properties": {
                "task_id": {"type": "integer", "description": "The ID number of the task to mark complete."},
            },
            "required": ["task_id"],
        },
    },
    {
        "type": "function",
        "name": "remember_fact",
        "description": "Save a durable, important fact about the user to long-term memory immediately.",
        "parameters": {
            "type": "object",
            "properties": {
                "fact": {"type": "string", "description": "Concise durable fact worth remembering across sessions."},
            },
            "required": ["fact"],
        },
    },
    {
        "type": "function",
        "name": "search_knowledge",
        "description": "Semantically search the user's indexed personal knowledge base (knowledge/ and notes/ folders) and return the most relevant chunks with source citations.",
        "parameters": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "The question or topic to search for."},
                "top_k": {"type": "integer", "description": "Number of top chunks to return (default 3)."},
            },
            "required": ["query"],
        },
    },
    {
        "type": "function",
        "name": "query_graph",
        "description": "Traverse the knowledge graph around an entity (e.g. a project, technology, certification, or person) to discover multi-hop relationships across documents.",
        "parameters": {
            "type": "object",
            "properties": {
                "entity": {"type": "string", "description": "Entity or concept name to traverse from (e.g., 'Python', 'AI Study Portal', 'Rohit')."},
                "depth": {"type": "integer", "description": "Number of hops to traverse (1 to 3, default 2)."},
            },
            "required": ["entity"],
        },
    },
]


def execute_tool(name: str, arguments: dict) -> tuple[str, bool]:
    fn = TOOL_REGISTRY.get(name)
    if fn is None:
        return f"Unknown tool: {name}", True
    try:
        result = fn(**(arguments or {}))
        return str(result), False
    except Exception as e:
        return f"Error running {name}: {type(e).__name__}: {e}", True
