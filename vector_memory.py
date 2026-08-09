"""Persistent vector memory store backed by ChromaDB.

Memories persist to disk under ./chroma_db, so they survive across process
restarts — this is what makes the agent's memory "long-horizon" rather than
just in-session context.
"""
import chromadb
from datetime import datetime, timezone
from dateutil import parser as date_parser

from memory_store.schema import new_memory

DB_PATH = "./chroma_db"
COLLECTION_NAME = "agent_memory"


class VectorMemory:
    def __init__(self, db_path: str = DB_PATH):
        self.client = chromadb.PersistentClient(path=db_path)
        self.collection = self.client.get_or_create_collection(COLLECTION_NAME)

    def add(self, content: str, memory_type: str, importance: float, source_session: str) -> dict:
        mem = new_memory(content, memory_type, importance, source_session)
        self.collection.add(
            ids=[mem["id"]],
            documents=[content],
            metadatas=[{
                "memory_type": mem["memory_type"],
                "importance": mem["importance"],
                "created_at": mem["created_at"],
                "last_accessed_at": mem["last_accessed_at"],
                "access_count": mem["access_count"],
                "source_session": mem["source_session"],
            }],
        )
        return mem

    def search(self, query: str, top_k: int = 5, memory_type: str = None) -> list:
        """Retrieves the most relevant memories for a query, blending semantic
        similarity with recency and importance (a simplified version of the
        Generative Agents retrieval scoring)."""
        where = {"memory_type": memory_type} if memory_type else None
        results = self.collection.query(
            query_texts=[query],
            n_results=min(top_k * 3, 30),  # over-fetch, then re-rank below
            where=where,
        )

        if not results["ids"] or not results["ids"][0]:
            return []

        candidates = []
        for i, mem_id in enumerate(results["ids"][0]):
            meta = results["metadatas"][0][i]
            distance = results["distances"][0][i]
            similarity = 1 - distance  # chroma returns distance; smaller = more similar

            recency_score = self._recency_score(meta["last_accessed_at"])
            importance_score = meta["importance"]

            # Weighted blend: similarity matters most, but recent + important
            # memories get a boost — this is what keeps old irrelevant chatter
            # from dominating retrieval forever.
            combined_score = (0.6 * similarity) + (0.25 * importance_score) + (0.15 * recency_score)

            candidates.append({
                "id": mem_id,
                "content": results["documents"][0][i],
                "memory_type": meta["memory_type"],
                "importance": meta["importance"],
                "created_at": meta["created_at"],
                "combined_score": combined_score,
            })

        candidates.sort(key=lambda c: c["combined_score"], reverse=True)
        top = candidates[:top_k]

        for c in top:
            self._mark_accessed(c["id"])

        return top

    def _recency_score(self, timestamp_str: str) -> float:
        """1.0 for something accessed just now, decaying toward 0 over ~30 days."""
        ts = date_parser.isoparse(timestamp_str)
        age_hours = (datetime.now(timezone.utc) - ts).total_seconds() / 3600
        decay_half_life_hours = 24 * 14  # ~2 week half-life
        return 0.5 ** (age_hours / decay_half_life_hours)

    def _mark_accessed(self, mem_id: str):
        result = self.collection.get(ids=[mem_id])
        if not result["ids"]:
            return
        meta = result["metadatas"][0]
        meta["last_accessed_at"] = datetime.now(timezone.utc).isoformat()
        meta["access_count"] = meta.get("access_count", 0) + 1
        self.collection.update(ids=[mem_id], metadatas=[meta])

    def list_all(self) -> list:
        result = self.collection.get()
        memories = []
        for i, mem_id in enumerate(result["ids"]):
            meta = result["metadatas"][i]
            memories.append({
                "id": mem_id,
                "content": result["documents"][i],
                **meta,
            })
        return sorted(memories, key=lambda m: m["created_at"], reverse=True)

    def delete(self, mem_id: str):
        self.collection.delete(ids=[mem_id])

    def count(self) -> int:
        return self.collection.count()
