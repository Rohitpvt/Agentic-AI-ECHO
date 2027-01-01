import platform
from pathlib import Path
from mcp.server import MCPServer

BASE_DIR = Path(__file__).parent
mcp = MCPServer("echo-demo")


@mcp.tool()
def get_system_info() -> str:
    """Return basic OS and Python runtime info for the local machine."""
    return (
        f"OS: {platform.system()} {platform.release()} | "
        f"Python: {platform.python_version()} | "
        f"Machine: {platform.machine()}"
    )


@mcp.tool()
def list_project_files() -> str:
    """List top-level source and config files in the ECHO project directory."""
    items = []
    for p in sorted(BASE_DIR.iterdir()):
        if p.name.startswith(".") or p.name == "__pycache__":
            continue
        label = f"{p.name}/" if p.is_dir() else p.name
        items.append(label)
    return "Project files:\n" + "\n".join(f"- {item}" for item in items)


if __name__ == "__main__":
    mcp.run(transport="stdio")
