"""Memory consolidation: turns raw conversation turns into durable
long-term memories, the way a human mentally summarizes a conversation
into "what I learned" rather than remembering every word verbatim.

Runs after every session (or every N turns) and produces a small number of
semantic memory entries, each with an importance score assigned by the LLM
itself — this is what stops the store from growing linearly with every
single message ever sent.
"""
import json
import os
from groq import Groq

client = Groq(api_key=os.environ.get("GROQ_API_KEY"))
MODEL = "llama-3.3-70b-versatile"

CONSOLIDATION_PROMPT = """You are consolidating a conversation into long-term memories
for a personal assistant agent.

Conversation:
{conversation}

Extract the durable facts, preferences, or context worth remembering long-term.
Skip small talk and anything only relevant to this single exchange.

For each memory, assign an importance score from 0.0 to 1.0:
- 0.8-1.0: stable facts/preferences that should heavily influence future responses
  (e.g. "user is allergic to peanuts", "user prefers concise answers")
- 0.4-0.7: useful context that's relevant but not critical
  (e.g. "user is working on a Python project called X")
- 0.0-0.3: minor detail, low long-term value

Respond ONLY with valid JSON, no markdown fences, no extra text:
{{"memories": [{{"content": "...", "importance": 0.0}}]}}
If there is nothing worth remembering, respond with {{"memories": []}}.
"""


def consolidate_session(turns: list, session_id: str) -> list:
    """Takes a list of {"role": ..., "content": ...} turns and returns a
    list of memory dicts ready to be written to the vector store."""
    if not turns:
        return []

    conversation_text = "\n".join(f"{t['role']}: {t['content']}" for t in turns)
    prompt = CONSOLIDATION_PROMPT.format(conversation=conversation_text)

    response = client.chat.completions.create(
        model=MODEL,
        messages=[{"role": "user", "content": prompt}],
        temperature=0.2,
    )
    content = response.choices[0].message.content.strip()

    if content.startswith("```"):
        content = content.split("```")[1]
        if content.startswith("json"):
            content = content[4:]

    try:
        parsed = json.loads(content)
        memories = parsed.get("memories", [])
    except json.JSONDecodeError:
        memories = []

    return [
        {
            "content": m["content"],
            "importance": float(m.get("importance", 0.5)),
            "memory_type": "semantic",
            "source_session": session_id,
        }
        for m in memories
        if m.get("content")
    ]
