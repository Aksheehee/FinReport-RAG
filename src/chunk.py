"""Step 2: text units -> token-bounded, sentence-aware chunks (never crossing page boundaries)."""
import argparse
import json
import re

from config import EMBED_MODEL, PAGES_FILE, PROC_DIR

_tok = None


def get_tokenizer():
    global _tok
    if _tok is None:
        from transformers import AutoTokenizer
        _tok = AutoTokenizer.from_pretrained(EMBED_MODEL)
        _tok.model_max_length = 10**9       # silence the "longer than 512" warning
    return _tok


def n_tokens(text: str) -> int:
    return len(get_tokenizer()(text, add_special_tokens=False)["input_ids"])


def digit_ratio(text: str) -> float:
    chars = [c for c in text if not c.isspace()]
    return sum(c.isdigit() for c in chars) / max(len(chars), 1)


def split_units(text: str, is_table: bool) -> list[str]:
    if is_table:
        return [l for l in text.split("\n") if l.strip()]
    text = re.sub(r"(?<![.!?:;])\n(?!\n)", " ", text)          # re-join wrapped lines
    parts = re.split(r"(?<=[.!?])\s+|\n\n", text)
    return [p.strip() for p in parts if p.strip()]


def hard_split(unit: str, max_tokens: int, count=n_tokens) -> list[str]:
    out, cur = [], []
    for w in unit.split():
        cur.append(w)
        if count(" ".join(cur)) >= max_tokens:
            out.append(" ".join(cur))
            cur = []
    if cur:
        out.append(" ".join(cur))
    return out


def pack(units: list[str], max_tokens: int, overlap: int, count=n_tokens) -> list[str]:
    """Greedily pack units into chunks up to max_tokens, carrying `overlap` tokens forward."""
    expanded = []
    for u in units:
        expanded.extend(hard_split(u, max_tokens, count) if count(u) > max_tokens else [u])
    sizes = [count(u) for u in expanded]

    chunks, cur, cur_sizes = [], [], []
    for u, s in zip(expanded, sizes):
        if cur and sum(cur_sizes) + s > max_tokens:
            chunks.append("\n".join(cur))
            keep, keep_sizes, total = [], [], 0
            for cu, cs in zip(reversed(cur), reversed(cur_sizes)):
                if total + cs > overlap:
                    break
                keep.insert(0, cu)
                keep_sizes.insert(0, cs)
                total += cs
            cur, cur_sizes = keep, keep_sizes
        cur.append(u)
        cur_sizes.append(s)
    if cur:
        chunks.append("\n".join(cur))
    return chunks


def main(max_tokens: int, overlap: int):
    from tqdm import tqdm
    out_file = PROC_DIR / f"chunks_{max_tokens}.jsonl"
    total_lines = sum(1 for _ in open(PAGES_FILE, encoding="utf-8"))
    n = 0
    with open(PAGES_FILE, encoding="utf-8") as fin, open(out_file, "w", encoding="utf-8") as fout:
        for line in tqdm(fin, total=total_lines, desc=f"chunking@{max_tokens}"):
            page = json.loads(line)
            is_table = digit_ratio(page["text"]) > 0.30
            for i, chunk in enumerate(pack(split_units(page["text"], is_table), max_tokens, overlap)):
                rec = {
                    "chunk_id": f'{page["company"]}_{page["year"]}_p{page["page"]}{page.get("side", "")}_c{i}',
                    "company": page["company"],
                    "year": page["year"],
                    "page": page["page"],
                    "side": page.get("side", ""),
                    "source": page["source"],
                    "is_table": is_table,
                    "n_tokens": n_tokens(chunk),
                    "text": chunk,
                }
                fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
                n += 1
    print(f"Saved {n} chunks to {out_file}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--size", type=int, default=256)
    ap.add_argument("--overlap", type=int, default=40)
    a = ap.parse_args()
    main(a.size, a.overlap)
