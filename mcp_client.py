import asyncio
import json
import os
import re
import shutil
import sys
import threading
from contextlib import AsyncExitStack
from pathlib import Path
from dotenv import load_dotenv
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

load_dotenv()

BASE_DIR = Path(__file__).parent
CONFIG_FILE = BASE_DIR / "mcp_servers.json"
_ENV_PATTERN = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)\}")

MCP_PROFILES: dict[str, list[str] | None] = {
    "core": ["filesystem", "git", "fetch", "time", "context7", "sequential-thinking"],
    "coding": ["filesystem", "git", "context7", "github", "sequential-thinking"],
    "web": ["fetch", "duckduckgo", "tavily", "playwright", "youtube", "openstreetmap"],
    "google": ["google-workspace", "time"],
    "ms365": ["microsoft-365", "time"],
    "all": None,  # all enabled servers in mcp_servers.json
}


def _expand_value(value: str) -> str:
    return _ENV_PATTERN.sub(lambda m: os.getenv(m.group(1), ""), value)


def _resolve_command(cmd: str) -> str:
    if cmd == "python":
        return sys.executable
    resolved = shutil.which(cmd)
    if resolved:
        return resolved
    return cmd


def _normalize_schema(schema: dict | None) -> dict:
    """Return a clean JSON schema object compatible with Gemini function declarations."""
    if not isinstance(schema, dict):
        return {"type": "object", "properties": {}}
    result = {
        "type": schema.get("type", "object"),
        "properties": schema.get("properties", {}),
    }
    if "required" in schema and isinstance(schema["required"], list):
        result["required"] = schema["required"]
    return result


class MCPManager:
    """Manages stdio MCP server connections and exposes their tools synchronously."""

    def __init__(self, config_path: Path = CONFIG_FILE):
        self.config_path = config_path
        self._loop = asyncio.new_event_loop()
        self._thread = threading.Thread(target=self._run_loop, daemon=True)
        self._thread.start()
        self._exit_stack: AsyncExitStack | None = None
        self._sessions: dict[str, ClientSession] = {}
        self._routes: dict[str, tuple[str, str]] = {}  # prefixed -> (server, raw_tool_name)
        self.tool_declarations: list[dict] = []
        self.connected_servers: list[str] = []
        self.disabled_servers: list[str] = []
        self.active_profile: str = "core"

    def _run_loop(self) -> None:
        asyncio.set_event_loop(self._loop)
        self._loop.run_forever()

    def _submit(self, coro, timeout: float = 90):
        return asyncio.run_coroutine_threadsafe(coro, self._loop).result(timeout=timeout)

    def _disconnect_sessions(self) -> None:
        if self._exit_stack is not None:
            try:
                self._submit(self._exit_stack.aclose(), timeout=15)
            except Exception:
                pass
            self._exit_stack = None
        self._sessions.clear()
        self._routes.clear()
        self.tool_declarations = []
        self.connected_servers = []
        self.disabled_servers = []

    def connect(self, profile: str = "core") -> list[dict]:
        if profile not in MCP_PROFILES:
            raise ValueError(f"Unknown MCP profile '{profile}'. Valid: {', '.join(MCP_PROFILES)}")
        self._disconnect_sessions()
        self.active_profile = profile
        if not self.config_path.exists():
            return []
        try:
            data = json.loads(self.config_path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            return []

        servers = data.get("mcpServers", {})
        if not isinstance(servers, dict) or not servers:
            return []

        allowed = MCP_PROFILES[profile]
        enabled_servers = {}
        for name, cfg in servers.items():
            if not isinstance(cfg, dict):
                continue
            if cfg.get("enabled", True) is False:
                self.disabled_servers.append(name)
            elif allowed is not None and name not in allowed:
                self.disabled_servers.append(name)
            else:
                enabled_servers[name] = cfg

        if not enabled_servers:
            return []

        return self._submit(self._async_connect(enabled_servers), timeout=180)

    def switch_profile(self, profile: str) -> list[dict]:
        return self.connect(profile=profile)

    async def _async_connect(self, servers: dict) -> list[dict]:
        self._exit_stack = AsyncExitStack()
        await self._exit_stack.__aenter__()

        for server_name, cfg in servers.items():
            if not cfg.get("command"):
                continue
            cmd = _resolve_command(str(cfg["command"]))
            args = [_expand_value(str(a)) for a in cfg.get("args", [])]
            extra_env = {str(k): _expand_value(str(v)) for k, v in cfg.get("env", {}).items()}
            env = {**os.environ, **extra_env}

            params = StdioServerParameters(
                command=cmd,
                args=args,
                env=env,
                cwd=str(BASE_DIR),
            )
            try:
                read, write = await self._exit_stack.enter_async_context(stdio_client(params))
                session = await self._exit_stack.enter_async_context(ClientSession(read, write))
                await asyncio.wait_for(session.initialize(), timeout=45)
                listed = await asyncio.wait_for(session.list_tools(), timeout=20)

                self._sessions[server_name] = session
                self.connected_servers.append(server_name)

                for tool in listed.tools:
                    prefixed = f"mcp_{server_name.replace('-', '_')}__{tool.name}"
                    self._routes[prefixed] = (server_name, tool.name)
                    self.tool_declarations.append({
                        "type": "function",
                        "name": prefixed,
                        "description": tool.description or f"MCP tool '{tool.name}' from server '{server_name}'.",
                        "parameters": _normalize_schema(
                            getattr(tool, "input_schema", None) or getattr(tool, "inputSchema", None)
                        ),
                    })
            except Exception as e:
                print(f"[MCP] Failed to connect to '{server_name}': {type(e).__name__}: {e}")

        return self.tool_declarations

    def has_tool(self, name: str) -> bool:
        return name in self._routes

    def call_tool(self, prefixed_name: str, arguments: dict) -> tuple[str, bool]:
        if prefixed_name not in self._routes:
            return f"Unknown MCP tool: {prefixed_name}", True
        server_name, raw_name = self._routes[prefixed_name]
        try:
            return self._submit(self._async_call_tool(server_name, raw_name, arguments or {}), timeout=60)
        except Exception as e:
            return f"MCP error calling {prefixed_name}: {type(e).__name__}: {e}", True

    async def _async_call_tool(self, server_name: str, raw_name: str, arguments: dict) -> tuple[str, bool]:
        session = self._sessions[server_name]
        result = await session.call_tool(raw_name, arguments=arguments)
        is_error = bool(getattr(result, "is_error", False) or getattr(result, "isError", False))
        parts = []
        for item in getattr(result, "content", []) or []:
            text = getattr(item, "text", None)
            if text is not None:
                parts.append(text)
            else:
                parts.append(str(item))
        return "\n".join(parts).strip() or "(no output)", is_error

    def close(self) -> None:
        if self._exit_stack is not None:
            try:
                self._submit(self._exit_stack.aclose(), timeout=15)
            except Exception:
                pass
            self._exit_stack = None
        if self._loop.is_running():
            self._loop.call_soon_threadsafe(self._loop.stop)
            self._thread.join(timeout=2)
