"""BM25 search over chunks.jsonl (built from sources/ on first use).

Usage:
  python3 -I tools/rules_rag/search.py "space cannon wormhole" [-k 8] [--src lrr,faq,cards,codex,te,pdf-lrr,...] [--full]
  python3 -I tools/rules_rag/search.py --grep "Nekro"          # literal/regex search, all matches (titles)
  python3 -I tools/rules_rag/search.py --id 123                # print one chunk in full
"""
import argparse
import collections
import contextlib
import json
import math
import pathlib
import re
import runpy
import sys

CHUNKS = pathlib.Path(__file__).resolve().parent / "chunks.jsonl"
STOP = set("a an the of to in on and or is are be can if do does it its for by with as at from that this "
           "when what which who how i my me you your their they them there not no yes".split())
# relative trust of each source (multiplier on score)
WEIGHT = {"lrr": 1.25, "faq": 1.2, "cards": 1.15, "codex": 1.1, "pdf-lrr": 1.0, "te": 1.0,
          "pdf-rulebook": 0.8, "pdf-ltp": 0.6}


def stem(w):
    for suf in ("ies", "es", "s", "ing", "ed"):
        if len(w) > len(suf) + 3 and w.endswith(suf):
            return w[: -len(suf)] + ("y" if suf == "ies" else "")
    return w


def tok(s):
    return [stem(w) for w in re.findall(r"[a-z0-9]+", s.lower().replace("’", "'")) if w not in STOP]


def load():
    if not CHUNKS.exists():
        with contextlib.redirect_stdout(sys.stderr):
            runpy.run_path(str(CHUNKS.with_name("build_index.py")))["main"]()
    with CHUNKS.open(encoding="utf-8") as fh:
        return [json.loads(line) for line in fh]


def bm25(chunks, query, k1=1.4, b=0.7):
    docs = [tok(c["title"] + " " + c["title"] + " " + c["text"]) for c in chunks]
    N = len(docs)
    avg = sum(map(len, docs)) / N
    df = collections.Counter(t for d in docs for t in set(d))
    q = tok(query)
    phrase = query.lower().strip()
    scores = []
    for c, d in zip(chunks, docs, strict=True):
        tf = collections.Counter(d)
        s = 0.0
        for t in q:
            if t in tf:
                idf = math.log(1 + (N - df[t] + 0.5) / (df[t] + 0.5))
                s += idf * tf[t] * (k1 + 1) / (tf[t] + k1 * (1 - b + b * len(d) / avg))
        if s and len(phrase) > 3 and phrase in (c["title"] + " " + c["text"]).lower():
            s *= 1.5  # exact phrase bonus
        scores.append(s * WEIGHT.get(c["src"], 1.0))
    return scores


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("query", nargs="?")
    ap.add_argument("-k", type=int, default=8)
    ap.add_argument("--src", help="comma list of sources to keep")
    ap.add_argument("--full", action="store_true", help="print full chunk text")
    ap.add_argument("--grep", help="regex, case-insensitive; lists matching chunks")
    ap.add_argument("--id", type=int)
    a = ap.parse_args()
    if a.query is None and a.grep is None and a.id is None:
        ap.error("give a query, --grep or --id")
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")  # Windows may default to cp1252
    chunks = load()
    if a.id is not None:
        c = chunks[a.id]
        print(f"[{c['id']}] {c['title']}  <{c['cite']}>\n{c['text']}")
        return
    if a.src:
        keep = set(a.src.split(","))
        chunks = [c for c in chunks if c["src"] in keep]
    if a.grep:
        rx = re.compile(a.grep, re.I)
        for c in chunks:
            if rx.search(c["title"] + "\n" + c["text"]):
                line = next((ln for ln in c["text"].splitlines() if rx.search(ln)), "")
                print(f"[{c['id']}] {c['title']} :: {line.strip()[:160]}")
        return
    scores = bm25(chunks, a.query)
    ranked = sorted(zip(scores, chunks, strict=True), key=lambda x: -x[0])[: a.k]
    for s, c in ranked:
        if s <= 0:
            break
        print(f"\n━━ [{c['id']}] {c['title']}  (score {s:.1f}) <{c['cite']}>")
        txt = c["text"].strip()
        print(txt if a.full else (txt[:900] + (" …" if len(txt) > 900 else "")))


if __name__ == "__main__":
    main()
