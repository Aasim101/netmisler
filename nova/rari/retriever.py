"""
RARI — Retrieval-Augmented Risk Intelligence
FAISS-indexed knowledge base of 500+ operational scenarios.
Supports Turkish queries via multilingual-e5-large embeddings.
"""

from __future__ import annotations
import json
from pathlib import Path
from typing import Optional
import numpy as np


class RARI:

    def __init__(
        self,
        kb_path: str,
        index_path: str,
        embed_model: str = "intfloat/multilingual-e5-large",
        top_k: int = 3,
    ):
        self.top_k    = top_k
        self._kb      = self._load_kb(kb_path)
        self._embedder = self._load_embedder(embed_model)
        self._index   = self._load_index(index_path)

    # ── Public API ────────────────────────────────────────────────────

    def retrieve(self, query: str, top_k: Optional[int] = None) -> list[dict]:
        """
        Find the top-k most similar scenarios for `query`.
        Works in Turkish and English (multilingual model).
        """
        k = top_k or self.top_k
        if self._embedder is None or self._index is None:
            return self._keyword_fallback(query, k)

        # Encode with 'query: ' prefix (required by e5 model)
        vec = self._embedder.encode(
            [f"query: {query}"], normalize_embeddings=True
        )
        vec = np.array(vec, dtype=np.float32)

        distances, indices = self._index.search(vec, k)
        results = []
        for dist, idx in zip(distances[0], indices[0]):
            if idx < 0 or idx >= len(self._kb):
                continue
            entry = dict(self._kb[idx])
            entry["relevance_score"] = float(1.0 / (1.0 + max(0, 1 - dist)))
            results.append(entry)
        return results

    # ── Internals ─────────────────────────────────────────────────────

    def _load_kb(self, kb_path: str) -> list[dict]:
        path = Path(kb_path)
        if not path.exists():
            print(f"[RARI] ⚠ KB not found at {kb_path} — using empty KB")
            return []
        entries = []
        with open(path, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    try:
                        entries.append(json.loads(line))
                    except json.JSONDecodeError:
                        pass
        print(f"[RARI] Loaded {len(entries)} scenarios")
        return entries

    def _load_embedder(self, model_path: str):
        try:
            from sentence_transformers import SentenceTransformer
            if Path(model_path).exists():
                print(f"[RARI] Loading local embedder: {model_path}")
                return SentenceTransformer(model_path)
            else:
                fallback = "intfloat/multilingual-e5-large"
                print(f"[RARI] Local model not found. Downloading: {fallback}")
                return SentenceTransformer(fallback)
        except ImportError:
            print("[RARI] sentence-transformers not installed — keyword fallback active")
            return None
        except Exception as exc:
            print(f"[RARI] Embedder load failed: {exc} — keyword fallback active")
            return None

    def _load_index(self, index_path: str):
        try:
            import faiss
            path = Path(index_path)
            if path.exists():
                idx = faiss.read_index(str(path))
                print(f"[RARI] FAISS index loaded: {idx.ntotal} vectors")
                return idx
            else:
                print(f"[RARI] ⚠ Index not found at {index_path}")
                print("[RARI]   Run: python scripts/build_kb_index.py")
                return None
        except ImportError:
            print("[RARI] faiss not installed — keyword fallback active")
            return None

    def _keyword_fallback(self, query: str, k: int) -> list[dict]:
        """Simple keyword overlap when FAISS/embedder unavailable."""
        query_words = set(query.lower().split())
        scored = []
        for entry in self._kb:
            text = (
                entry.get("description", "")
                + " "
                + entry.get("type", "")
                + " "
                + " ".join(entry.get("tags", []))
            ).lower()
            overlap = len(query_words & set(text.split()))
            if overlap > 0:
                scored.append((overlap, entry))
        scored.sort(key=lambda x: x[0], reverse=True)
        results = []
        for score, entry in scored[:k]:
            e = dict(entry)
            e["relevance_score"] = min(1.0, score / max(len(query_words), 1))
            results.append(e)
        return results
