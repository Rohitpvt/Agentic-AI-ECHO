from brain import EchoAgent
from rag import build_index


def print_help() -> None:
    print(
        "\nCommands:\n"
        "  /index           Build/refresh RAG index from knowledge/ and notes/\n"
        "  /memory          Show saved long-term memories\n"
        "  /remember <fact> Manually save an important fact\n"
        "  /reset           Save important info & start a fresh chat\n"
        "  /clear-memory    Delete all long-term memories\n"
        "  /exit            Save important info & quit\n"
    )


def main() -> None:
    agent = EchoAgent()
    print(f"ECHO is online (model: {agent.model}).")
    print(f"Loaded {len(agent.memories)} long-term memor{'y' if len(agent.memories) == 1 else 'ies'}.")
    print("Type /help for commands, or /exit to quit.\n")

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

            if lower == "/index":
                print("ECHO: Indexing knowledge/ and notes/...")
                stats = build_index()
                print(
                    f"ECHO: Indexed {stats['documents']} document(s) into "
                    f"{stats['chunks']} chunk(s) ({stats['model']}, {stats['dimensions']} dims).\n"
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
        print("Goodbye!")


if __name__ == "__main__":
    main()
