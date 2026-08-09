"""Forgetting strategy: when the memory store exceeds a capacity limit,
prune the least valuable memories rather than let it grow unbounded.

"Value" combines importance and recency — the same scoring idea used in
retrieval (memory_store/vector_memory.py), so what gets forgotten is
consistent with what would rarely get retrieved anyway.
"""
from datetime import datetime, timezone
from dateutil import parser as date_parser

from memory_store.vector_memory import VectorMemory

MAX_MEMORIES = 500          # capacity before pruning kicks in
PRUNE_TO = 400               # target size after pruning
MIN_IMPORTANCE_TO_KEEP = 0.15  # semantic memories below this are pruned regardless of count


def _recency_score(timestamp_str: str) -> float:
    ts = date_parser.isoparse(timestamp_str)
    age_hours = (datetime.now(timezone.utc) - ts).total_seconds() / 3600
    decay_half_life_hours = 24 * 14
    return 0.5 ** (age_hours / decay_half_life_hours)


def prune_memory_store(store: VectorMemory) -> dict:
    """Runs the forgetting pass. Returns a summary of what was pruned."""
    all_memories = store.list_all()
    pruned_ids = []

    # Always drop very low-importance memories, regardless of capacity —
    # these are things like small talk or one-off clarifications that
    # aren't worth keeping long-term.
    for mem in all_memories:
        if mem["memory_type"] == "semantic" and mem["importance"] < MIN_IMPORTANCE_TO_KEEP:
            store.delete(mem["id"])
            pruned_ids.append(mem["id"])

    remaining = [m for m in all_memories if m["id"] not in pruned_ids]

    # If still over capacity, drop the lowest-value remainder.
    if len(remaining) > MAX_MEMORIES:
        scored = []
        for mem in remaining:
            value = (0.6 * mem["importance"]) + (0.4 * _recency_score(mem["last_accessed_at"]))
            scored.append((value, mem))
        scored.sort(key=lambda x: x[0])  # lowest value first

        num_to_prune = len(remaining) - PRUNE_TO
        for _, mem in scored[:num_to_prune]:
            store.delete(mem["id"])
            pruned_ids.append(mem["id"])

    return {"pruned_count": len(pruned_ids), "remaining_count": store.count()}
