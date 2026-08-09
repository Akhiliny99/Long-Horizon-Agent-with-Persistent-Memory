"""The chat agent itself: retrieves relevant memories before responding,
logs the raw exchange as episodic memory, and periodically triggers
consolidation into semantic long-term memory.
"""
import os
import uuid
from groq import Groq

from memory_store.vector_memory import VectorMemory
from memory_store.decay import prune_memory_store
from agent.consolidator import consolidate_session

client = Groq(api_key=os.environ.get("GROQ_API_KEY"))
MODEL = "llama-3.3-70b-versatile"

CONSOLIDATE_EVERY_N_TURNS = 6  # consolidate after this many exchanges


class MemoryAgent:
    def __init__(self, session_id: str = None):
        self.session_id = session_id or str(uuid.uuid4())[:8]
        self.memory = VectorMemory()
        self.session_turns = []  # raw turns since last consolidation

    def chat(self, user_message: str) -> dict:
        """Returns a dict with the reply plus the memories that were used,
        so callers (e.g. the Streamlit UI) can show what informed the answer.
        """
        retrieved = self.memory.search(user_message, top_k=5)

        memory_context = ""
        if retrieved:
            memory_lines = [f"- {m['content']}" for m in retrieved]
            memory_context = (
                "Relevant things you remember about this user from past sessions:\n"
                + "\n".join(memory_lines)
                + "\n\n"
            )

        system_prompt = (
            "You are a helpful personal assistant with persistent long-term memory. "
            "Use the remembered context naturally if relevant, but don't force it in "
            "if it doesn't apply to the current message.\n\n" + memory_context
        )

        messages = [{"role": "system", "content": system_prompt}]
        # include recent raw turns from this session for short-term coherence
        for t in self.session_turns[-6:]:
            messages.append({"role": t["role"], "content": t["content"]})
        messages.append({"role": "user", "content": user_message})

        response = client.chat.completions.create(
            model=MODEL,
            messages=messages,
            temperature=0.5,
        )
        reply = response.choices[0].message.content

        # Log the raw exchange, both as short-term session context and as
        # an episodic memory in the vector store.
        self.session_turns.append({"role": "user", "content": user_message})
        self.session_turns.append({"role": "assistant", "content": reply})

        self.memory.add(
            content=f"User said: {user_message}",
            memory_type="episodic",
            importance=0.3,
            source_session=self.session_id,
        )

        if len(self.session_turns) >= CONSOLIDATE_EVERY_N_TURNS:
            self.consolidate()

        return {"reply": reply, "retrieved_memories": retrieved}

    def consolidate(self):
        """Summarizes recent raw turns into durable semantic memories, then
        clears the short-term buffer and runs a pruning pass so the store
        doesn't grow unbounded.
        """
        new_memories = consolidate_session(self.session_turns, self.session_id)
        for mem in new_memories:
            self.memory.add(
                content=mem["content"],
                memory_type=mem["memory_type"],
                importance=mem["importance"],
                source_session=mem["source_session"],
            )
        self.session_turns = []
        prune_memory_store(self.memory)
        return new_memories

    def end_session(self):
        """Call this when the chat session ends to force a final
        consolidation of anything not yet summarized."""
        if self.session_turns:
            return self.consolidate()
        return []
