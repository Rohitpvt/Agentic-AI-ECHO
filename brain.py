import json
import os
from pathlib import Path
from dotenv import load_dotenv
from google import genai
from memory import (
    add_memory,
    clear_memories,
    format_memories_for_prompt,
    load_memories,
    save_memories,
)
from mcp_client import MCPManager
from tools import TOOL_DECLARATIONS, execute_tool

load_dotenv()

MODEL = "gemini-3.1-flash-lite"
PROMPT_FILE = Path(__file__).parent / "system_prompt.md"
MAX_TOOL_ROUNDS = 6


def load_system_prompt() -> str:
    if not PROMPT_FILE.exists():
        raise FileNotFoundError(f"System prompt file not found: {PROMPT_FILE}")
    return PROMPT_FILE.read_text(encoding="utf-8").strip()


class EchoAgent:
    def __init__(self, model: str = MODEL, mcp_profile: str = "core"):
        api_key = os.getenv("GEMINI_API_KEY")
        if not api_key:
            raise RuntimeError("GEMINI_API_KEY is missing. Add it to .env and try again.")
        self.client = genai.Client(api_key=api_key)
        self.model = model
        self.base_system_prompt = load_system_prompt()
        self.memories: list[str] = load_memories()
        self.last_interaction_id: str | None = None
        self.session_notes: list[tuple[str, str]] = []
        self.mcp = MCPManager()
        self.mcp_tools: list[dict] = self.mcp.connect(profile=mcp_profile)

    def switch_mode(self, profile: str) -> list[dict]:
        self.mcp_tools = self.mcp.switch_profile(profile)
        return self.mcp_tools

    def _all_tools(self) -> list[dict]:
        return TOOL_DECLARATIONS + self.mcp_tools

    def _build_system_instruction(self) -> str:
        return self.base_system_prompt + format_memories_for_prompt(self.memories)

    def _extract_function_calls(self, interaction) -> list:
        steps = getattr(interaction, "outputs", None) or getattr(interaction, "steps", None) or []
        return [s for s in steps if getattr(s, "type", None) == "function_call"]

    def chat(self, user_input: str) -> str:
        next_input = user_input
        reply = ""

        for _ in range(MAX_TOOL_ROUNDS):
            kwargs = {
                "model": self.model,
                "system_instruction": self._build_system_instruction(),
                "tools": self._all_tools(),
                "input": next_input,
            }
            if self.last_interaction_id:
                kwargs["previous_interaction_id"] = self.last_interaction_id

            interaction = self.client.interactions.create(**kwargs)
            self.last_interaction_id = interaction.id

            calls = self._extract_function_calls(interaction)
            if not calls:
                reply = interaction.output_text or ""
                break

            tool_results = []
            for call in calls:
                args = dict(getattr(call, "arguments", None) or {})
                if self.mcp.has_tool(call.name):
                    result_text, is_error = self.mcp.call_tool(call.name, args)
                    label = "MCP Tool"
                else:
                    result_text, is_error = execute_tool(call.name, args)
                    label = "Tool"
                if call.name == "remember_fact" and not is_error:
                    self.memories = load_memories()
                preview = result_text.replace("\n", " ")[:100]
                print(f"[{label}] {call.name}({args}) -> {preview}")
                step = {
                    "type": "function_result",
                    "name": call.name,
                    "call_id": call.id,
                    "result": result_text,
                }
                if is_error:
                    step["is_error"] = True
                tool_results.append(step)

            next_input = tool_results

        self.session_notes.append((user_input, reply))
        return reply

    def remember(self, fact: str) -> list[str]:
        self.memories = add_memory(fact)
        return self.memories

    def wipe_long_term_memory(self) -> None:
        clear_memories()
        self.memories = []

    def consolidate_memory(self) -> list[str]:
        """Distill only durable, important facts from the session into long-term memory."""
        if not self.session_notes:
            return self.memories

        transcript = "\n".join(
            f"User: {u}\nECHO: {a}" for u, a in self.session_notes
        )
        existing = json.dumps(self.memories, ensure_ascii=False)

        prompt = (
            "You manage long-term memory for a personal AI agent named ECHO.\n"
            "Given the existing memories and the conversation transcript below, "
            "return ONLY a JSON array of plain strings (e.g., [\"User's name is Alex.\"]), "
            "each being a concise, durable, important fact worth keeping long-term "
            "(e.g., user's name, role, preferences, skill level, ongoing projects, long-term goals).\n"
            "Do NOT store greetings, trivia, one-off answers, or temporary chatter.\n"
            "Keep valid existing memories unless updated/contradicted.\n"
            "If nothing is worth storing, return [].\n"
            "Return valid JSON only—no markdown fences, no extra text.\n\n"
            f"Existing memories:\n{existing}\n\n"
            f"Conversation transcript:\n{transcript}"
        )

        try:
            interaction = self.client.interactions.create(
                model=self.model,
                input=prompt,
            )
            raw = (interaction.output_text or "").strip()
            if raw.startswith("```"):
                raw = raw.strip("`").removeprefix("json").strip()
            parsed = json.loads(raw)
            if isinstance(parsed, list):
                cleaned = []
                for item in parsed:
                    if isinstance(item, dict):
                        text = str(item.get("fact") or next(iter(item.values()), "")).strip()
                    else:
                        text = str(item).strip()
                    if text:
                        cleaned.append(text)
                save_memories(cleaned)
                self.memories = load_memories()
        except Exception:
            pass

        return self.memories

    def reset_session(self, save_important: bool = True) -> None:
        if save_important:
            self.consolidate_memory()
        self.last_interaction_id = None
        self.session_notes.clear()

    def close(self) -> None:
        self.mcp.close()
