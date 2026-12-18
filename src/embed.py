"""Step 3: embed chunks with BGE-small and store them in ChromaDB with metadata."""
import argparse
import json

from config import CHROMA_DIR, EMBED_MODEL, PROC_DIR

MIN_TOKENS = 20


def main(size: int, only, batch: int):
    import chromadb
    from sentence_transformers import SentenceTransformer
    from tqdm import tqdm

    path = PROC_DIR / f"chunks_{size}.jsonl"
    chunks = [json.loads(l) for l in open(path, encoding="utf-8")]
    n_all = len(chunks)
    chunks = [c for c in chunks if c["n_tokens"] >= MIN_TOKENS]
    print(f"Kept {len(chunks)} of {n_all} chunks (dropped {n_all - len(chunks)} under {MIN_TOKENS} tokens)")
    if only:
        chunks = [c for c in chunks if c["chunk_id"].startswith(only)]
        print(f"Subset '{only}': {len(chunks)} chunks")

    model = SentenceTransformer(EMBED_MODEL)
    model.max_seq_length = 512
    client = chromadb.PersistentClient(path=str(CHROMA_DIR))
    name = f"chunks_{size}"
    try:
        client.delete_collection(name)
    except Exception:
        pass
    col = client.create_collection(name, metadata={"hnsw:space": "cosine"})

    for i in tqdm(range(0, len(chunks), batch), desc=f"embedding@{size}"):
        b = chunks[i:i + batch]
        emb = model.encode([c["text"] for c in b], normalize_embeddings=True).tolist()
        col.add(
            ids=[c["chunk_id"] for c in b],
            embeddings=emb,
            documents=[c["text"] for c in b],
            metadatas=[{"company": c["company"], "year": c["year"], "page": c["page"],
                        "side": c.get("side", ""), "source": c["source"],
                        "is_table": c["is_table"], "n_tokens": c["n_tokens"]} for c in b],
        )
    print(f"Collection '{name}' now holds {col.count()} chunks")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--size", type=int, default=256)
    ap.add_argument("--only", default=None, help="prefix of chunk_id, e.g. infosys_FY25 (quick test)")
    ap.add_argument("--batch", type=int, default=64)
    a = ap.parse_args()
    main(a.size, a.only, a.batch)
