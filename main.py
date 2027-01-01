from brain import EchoAgent
from graph_rag import build_graph
from mcp_client import MCP_PROFILES
from rag import build_index


def print_help() -> None:
    print(
        "\nCommands:\n"
        "  /mode            Show active MCP mode and available modes\n"
        "  /mode <name>     Switch MCP tool group (core, coding, web, google, ms365, all)\n"
        "  /mcp             List connected MCP servers and discovered tools\n"
        "  /index           Build/refresh RAG index & graph from knowledge/ and notes/\n"
        "  /memory          Show saved long-term memories\n"
        "  /remember <fact> Manually save an important fact\n"
        "  /reset           Save important info & start a fresh chat\n"
        "  /clear-memory    Delete all long-term memories\n"
        "  /exit            Save important info & quit\n"
    )


def main() -> None:
    agent = EchoAgent(mcp_profile="core")
    print(f"ECHO is online (model: {agent.model} | mode: {agent.mcp.active_profile}).")
    print(f"Loaded {len(agent.memories)} long-term memor{'y' if len(agent.memories) == 1 else 'ies'}.")
    print(
        f"Connected {len(agent.mcp.connected_servers)} MCP server(s), "
        f"{len(agent.mcp_tools)} MCP tool(s)."
    )
    print("Type /help for commands, /mode <name> to switch tools, or /exit to quit.\n")

    try:
        while True:
            try:
                user_input = input("You: ").strip()
            except EOFError:
                break

            if not user_input:
                continue

            lower = user_input.lower()

            if lower in ("/exit", "/quit", "exit", "quit"):
                break

            if lower == "/help":
                print_help()
                continue

            if lower == "/mode":
                print(f"ECHO: Active mode is '{agent.mcp.active_profile}'.")
                print(f"Available modes: {', '.join(MCP_PROFILES.keys())}\n")
                continue

            if lower.startswith("/mode "):
                target = user_input[len("/mode "):].strip().lower()
                if target not in MCP_PROFILES:
                    print(f"ECHO: Unknown mode '{target}'. Choose from: {', '.join(MCP_PROFILES.keys())}\n")
                    continue
                print(f"ECHO: Switching MCP mode to '{target}'...")
                agent.switch_mode(target)
                print(
                    f"ECHO: Mode '{target}' active — connected {len(agent.mcp.connected_servers)} "
                    f"server(s) ({', '.join(agent.mcp.connected_servers)}), {len(agent.mcp_tools)} MCP tool(s).\n"
                )
                continue

            if lower == "/mcp":
                if not agent.mcp_tools:
                    print("ECHO: No active MCP tools connected.")
                else:
                    print(f"ECHO (Active MCP servers: {', '.join(agent.mcp.connected_servers)}):")
                    for t in agent.mcp_tools:
                        print(f"  - {t['name']}: {t['description']}")
                if agent.mcp.disabled_servers:
                    print(f"Disabled (ready to enable): {', '.join(agent.mcp.disabled_servers)}")
                print()
                continue

            if lower == "/index":
                print("ECHO: Building vector index and knowledge graph from knowledge/ and notes/...")
                stats = build_index()
                gstats = build_graph()
                print(
                    f"ECHO: Vector RAG indexed {stats['documents']} doc(s) into "
                    f"{stats['chunks']} chunk(s) ({stats['model']}, {stats['dimensions']} dims)."
                )
                print(
                    f"ECHO: Graph RAG extracted {gstats['entities']} entities and "
                    f"{gstats['triples']} relationships.\n"
                )
                continue

            if lower == "/memory":
                if not agent.memories:
                    print("ECHO: No long-term memories saved yet.\n")
                else:
                    print("ECHO (long-term memory):")
                    for m in agent.memories:
                        print(f"  - {m}")
                    print()
                continue

            if lower.startswith("/remember "):
                fact = user_input[len("/remember "):].strip()
                if fact:
                    agent.remember(fact)
                    print(f"ECHO: Saved to long-term memory: {fact}\n")
                continue

            if lower == "/clear-memory":
                agent.wipe_long_term_memory()
                print("ECHO: Long-term memory cleared.\n")
                continue

            if lower == "/reset":
                print("ECHO: Saving important facts before resetting...")
                agent.reset_session(save_important=True)
                print(f"ECHO: Fresh conversation started ({len(agent.memories)} long-term memories kept).\n")
                continue

            reply = agent.chat(user_input)
            print(f"\nECHO:\n{reply}\n")
    except KeyboardInterrupt:
        print()
    finally:
        if agent.session_notes:
            print("ECHO: Saving important facts to long-term memory...")
            agent.consolidate_memory()
            print(f"Saved. Long-term memory now has {len(agent.memories)} item(s).")
        agent.close()
        print("Goodbye!")


if __name__ == "__main__":
    main()
