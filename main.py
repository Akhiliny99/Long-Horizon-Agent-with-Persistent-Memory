"""Simple CLI to chat with the memory agent. Run this multiple times across
different sessions (i.e. restart the script) to see it actually recall
things from earlier conversations — that's the point of this project.

Setup:
    pip install -r requirements.txt
    export GROQ_API_KEY=...
    python main.py
"""
from agent.chat_agent import MemoryAgent


def main():
    print("Memory Agent — type 'exit' to quit, 'memories' to list stored memories.\n")
    agent = MemoryAgent()

    try:
        while True:
            user_input = input("You: ").strip()
            if not user_input:
                continue
            if user_input.lower() == "exit":
                break
            if user_input.lower() == "memories":
                mems = agent.memory.list_all()
                print(f"\n--- {len(mems)} stored memories ---")
                for m in mems[:20]:
                    print(f"[{m['memory_type']} | importance={m['importance']:.2f}] {m['content']}")
                print()
                continue

            result = agent.chat(user_input)
            print(f"\nAssistant: {result['reply']}\n")

            if result["retrieved_memories"]:
                print("  (used memory: " +
                      "; ".join(m["content"][:60] for m in result["retrieved_memories"][:2]) +
                      ")\n")
    finally:
        print("\nConsolidating session before exit ...")
        new_mems = agent.end_session()
        if new_mems:
            print(f"Saved {len(new_mems)} new long-term memories:")
            for m in new_mems:
                print(f"  - [{m['importance']:.2f}] {m['content']}")
        else:
            print("Nothing new worth remembering long-term from this session.")


if __name__ == "__main__":
    main()
