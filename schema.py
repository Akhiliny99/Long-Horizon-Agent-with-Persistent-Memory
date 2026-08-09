"""Defines the structure of a memory entry stored in the vector database.

Two memory types:
- "episodic": a specific thing that happened ("user asked about X on date Y")
- "semantic": a general fact learned about the user/topic, consolidated from
  multiple episodic memories ("user prefers concise answers")

Each memory has an importance score (0-1) that decays over time and rises
when the memory is accessed/retrieved again, following the same broad idea
as the "recency + importance + relevance" scoring used in long-horizon
agent memory research (e.g. Generative Agents, Park et al.).
"""
import uuid
from datetime import datetime, timezone


def new_memory(content: str, memory_type: str, importance: float, source_session: str) -> dict:
    return {
        "id": str(uuid.uuid4()),
        "content": content,
        "memory_type": memory_type,          # "episodic" or "semantic"
        "importance": importance,             # 0.0 - 1.0
        "created_at": datetime.now(timezone.utc).isoformat(),
        "last_accessed_at": datetime.now(timezone.utc).isoformat(),
        "access_count": 0,
        "source_session": source_session,
    }
