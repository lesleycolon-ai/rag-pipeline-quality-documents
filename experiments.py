"""Compare embedding models, similarity thresholds and three retrieval setups."""
import time
from pathlib import Path

import pandas as pd

from rag import EMBEDDERS, QUESTIONS, Retriever, complete, context_of, load_nodes

OUT = Path("results")
OUT.mkdir(exist_ok=True)


def score(fetch):
    hits, sizes, missed = 0, [], []
    for q, expected in QUESTIONS.items():
        results = fetch(q)
        sizes.append(len(results))
        if complete(context_of(results), expected):
            hits += 1
        else:
            missed.append(q)
    return {"complete": f"{hits}/{len(QUESTIONS)}", "avg_chunks": round(sum(sizes) / len(sizes), 1),
            "missed": " | ".join(missed)}


def save(rows, name):
    df = pd.DataFrame(rows)
    df.to_csv(OUT / name, index=False)
    print(f"\n{name}\n{df.to_string(index=False)}")


nodes = load_nodes(chunk_size=64, overlap=16)
print(f"{len(nodes)} chunks")

rows, retrievers = [], {}
for name in EMBEDDERS:
    start = time.time()
    r = retrievers[name] = Retriever(nodes, name)
    result = score(lambda q: r.vector(q, 2))
    rows.append({"embedding": name, **result, "seconds_incl_load": round(time.time() - start, 1)})
save(rows, "embedding_comparison.csv")

r = retrievers["E5-small"]
rows = []
for threshold in [0.0, 0.75, 0.78, 0.80, 0.82, 0.85]:
    rows.append({"threshold": threshold,
                 **score(lambda q: [x for x in r.vector(q, 8) if x.score >= threshold])})
save(rows, "threshold_tuning.csv")

configs = {
    "A: top 5": lambda q: r.vector(q, 5),
    "B: top 8 + threshold 0.781": lambda q: [x for x in r.vector(q, 8) if x.score >= 0.781],
    "C: B + rerank to top 3": lambda q: r.rerank(q, [x for x in r.vector(q, 8) if x.score >= 0.781], 3),
    "Hybrid top 8 + rerank to top 3": lambda q: r.rerank(q, r.hybrid(q, 8), 3),
}
save([{"setup": name, **score(f)} for name, f in configs.items()], "retrieval_setups.csv")
