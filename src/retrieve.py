"""Step 4: retrieval. Modes: vector | hybrid | hybrid_expand | rerank."""
import argparse
import json
import math
import re

from config import CHROMA_DIR, EMBED_MODEL, PROC_DIR, QUERY_PREFIX, RERANK_MODEL

_model = _client = _reranker = None
_bm25_cache = {}


# ---------- lazy heavy objects ----------
def _get_model():
    global _model
    if _model is None:
        from sentence_transformers import SentenceTransformer
        _model = SentenceTransformer(EMBED_MODEL)
    return _model


def _get_client():
    global _client
    if _client is None:
        import chromadb
        _client = chromadb.PersistentClient(path=str(CHROMA_DIR))
    return _client


# ---------- helpers ----------
def _where(company, year):
    conds = []
    if company:
        conds.append({"company": company})
    if year:
        conds.append({"year": year})
    if not conds:
        return None
    return {"$and": conds} if len(conds) > 1 else conds[0]


# Rule-based query rewriting for the vocabulary gap ("attrition" in questions vs
# "turnover rate" in BRSR tables). Evaluated as its own mode, not assumed to help.
_SYNONYMS = [
    (r"\battrition\b", "turnover rate"),
    (r"\bheadcount\b", "permanent employees total"),
    (r"\brenewable energy\b", "energy consumed from renewable sources"),
]


def expand_query(query: str) -> str:
    extra = [add for pat, add in _SYNONYMS if re.search(pat, query, flags=re.I)]
    return query + (" " + " ".join(extra) if extra else "")


def rrf(rank_lists: list[list], k: int = 60) -> list[tuple]:
    """Reciprocal Rank Fusion. rank_lists: lists of hashable keys, best first."""
    scores = {}
    for lst in rank_lists:
        for rank, key in enumerate(lst, 1):
            scores[key] = scores.get(key, 0.0) + 1.0 / (k + rank)
    return sorted(scores.items(), key=lambda kv: kv[1], reverse=True)


def _tokenize(text: str):
    return re.findall(r"[a-z0-9\.%]+", text.lower())


# ---------- retrievers ----------
def retrieve_vector(query, size=256, k=5, company=None, year=None):
    col = _get_client().get_collection(f"chunks_{size}")
    emb = _get_model().encode([QUERY_PREFIX + query], normalize_embeddings=True).tolist()
    res = col.query(query_embeddings=emb, n_results=k, where=_where(company, year))
    return [{"chunk_id": i, "text": d, **m, "distance": dist}
            for i, d, m, dist in zip(res["ids"][0], res["documents"][0],
                                     res["metadatas"][0], res["distances"][0])]


def _get_bm25(size, company, year):
    key = (size, company, year)
    if key not in _bm25_cache:
        from rank_bm25 import BM25Okapi
        docs = []
        for line in open(PROC_DIR / f"chunks_{size}.jsonl", encoding="utf-8"):
            c = json.loads(line)
            if c["n_tokens"] < 20:
                continue
            if (company and c["company"] != company) or (year and c["year"] != year):
                continue
            docs.append(c)
        _bm25_cache[key] = (BM25Okapi([_tokenize(d["text"]) for d in docs]), docs)
    return _bm25_cache[key]


def retrieve_hybrid(query, size=256, k=5, company=None, year=None, pool=30, expand=False):
    q = expand_query(query) if expand else query
    vec = retrieve_vector(q, size=size, k=pool, company=company, year=year)
    bm25, docs = _get_bm25(size, company, year)
    scores = bm25.get_scores(_tokenize(q))
    top = sorted(range(len(docs)), key=lambda i: scores[i], reverse=True)[:pool]

    info = {r["chunk_id"]: r for r in vec}
    for i in top:
        d = docs[i]
        info.setdefault(d["chunk_id"], {**d, "distance": math.nan})
    fused = rrf([[r["chunk_id"] for r in vec], [docs[i]["chunk_id"] for i in top]])
    return [info[cid] for cid, _ in fused[:k]]


def retrieve_rerank(query, size=256, k=5, company=None, year=None, pool=30):
    global _reranker
    if _reranker is None:
        from sentence_transformers import CrossEncoder
        _reranker = CrossEncoder(RERANK_MODEL)
    cands = retrieve_hybrid(query, size=size, k=pool, company=company, year=year, pool=pool)
    scores = _reranker.predict([(query, c["text"]) for c in cands])
    order = sorted(range(len(cands)), key=lambda i: scores[i], reverse=True)[:k]
    return [cands[i] for i in order]


MODES = {
    "vector": retrieve_vector,
    "hybrid": retrieve_hybrid,
    "hybrid_expand": lambda q, **kw: retrieve_hybrid(q, expand=True, **kw),
    "rerank": retrieve_rerank,
}


def search(query, mode="hybrid", **kw):
    return MODES[mode](query, **kw)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("query", nargs="+")
    ap.add_argument("--company")
    ap.add_argument("--year")
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--mode", default="hybrid", choices=list(MODES))
    a = ap.parse_args()
    for r in search(" ".join(a.query), mode=a.mode, k=a.k, company=a.company, year=a.year):
        print(f'\n[{r["company"]} {r["year"]} p{r["page"]}{r["side"]}] dist={r["distance"]:.3f}')
        print(r["text"][:300].replace("\n", " "))
