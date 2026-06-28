#!/usr/bin/env python3
"""Build FAISS index for the RARI knowledge base. Run once after setup."""
import json
import sys
import numpy as np
from pathlib import Path

KB_PATH    = "nova/rari/kb_data/scenarios.jsonl"
IDX_PATH   = "nova/rari/kb_data/faiss.index"
EMBED_MODEL_LOCAL = "./models/multilingual-e5-large"
EMBED_MODEL_HF    = "intfloat/multilingual-e5-large"


def build():
    if not Path(KB_PATH).exists():
        print(f"[RARI] KB not found: {KB_PATH}"); sys.exit(1)

    entries = []
    with open(KB_PATH, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                entries.append(json.loads(line))
    print(f"[RARI] Loaded {len(entries)} scenarios")

    texts = [
        f"passage: {e['description']} | {e['type']} | {' '.join(e.get('tags', []))}"
        for e in entries
    ]

    try:
        from sentence_transformers import SentenceTransformer
        model_path = EMBED_MODEL_LOCAL if Path(EMBED_MODEL_LOCAL).exists() else EMBED_MODEL_HF
        print(f"[RARI] Loading embedder: {model_path}")
        embedder = SentenceTransformer(model_path)
    except ImportError:
        print("[RARI] sentence-transformers not installed. pip install sentence-transformers")
        sys.exit(1)

    print("[RARI] Generating embeddings...")
    embeddings = embedder.encode(texts, batch_size=32, show_progress_bar=True,
                                  normalize_embeddings=True)
    embeddings = np.array(embeddings, dtype=np.float32)
    print(f"[RARI] Shape: {embeddings.shape}")

    try:
        import faiss
    except ImportError:
        print("[RARI] faiss not installed. pip install faiss-gpu OR faiss-cpu")
        sys.exit(1)

    dim = embeddings.shape[1]
    if len(entries) > 1000:
        nlist = min(100, len(entries) // 10)
        q = faiss.IndexFlatIP(dim)
        index = faiss.IndexIVFFlat(q, dim, nlist, faiss.METRIC_INNER_PRODUCT)
        index.train(embeddings)
    else:
        index = faiss.IndexFlatIP(dim)
    index.add(embeddings)

    Path(IDX_PATH).parent.mkdir(parents=True, exist_ok=True)
    faiss.write_index(index, IDX_PATH)
    print(f"[RARI] ✓ Index saved: {IDX_PATH} ({index.ntotal} vectors)")

    # Quick smoke test
    test = embedder.encode(["query: forklift kazası yaya"], normalize_embeddings=True)
    D, I = index.search(np.array(test, dtype=np.float32), k=3)
    print("\n[RARI] Test — 'forklift kazası yaya':")
    for rank, (dist, idx) in enumerate(zip(D[0], I[0])):
        e = entries[idx]
        print(f"  {rank+1}. [{dist:.3f}] {e['description']} (risk: {e['risk_level']})")


if __name__ == "__main__":
    build()
