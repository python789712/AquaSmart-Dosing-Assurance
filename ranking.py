"""Evaluate top-ten lists against the same judged pool for each query.

Pool the union of the four top-ten lists within each query. Give queries
with zero relevant items zero recall and zero nDCG for all four methods.
Retain full precision through aggregation and paired resampling.
"""
import csv
import json
import math
import random
from collections import defaultdict
from pathlib import Path


HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results" / "retrieval"
RESULTS.mkdir(parents=True, exist_ok=True)
POOL = HERE / "data" / "retrieval" / "retrieval_pool_flat_top10.jsonl"
SEMI = HERE / "data" / "retrieval" / "retrieval_qrels_semiauto.jsonl"

CONDITIONS = ("P1_dense", "P2_bm25", "P3_rrf", "P4_rrf_kg")
CATEGORIES = ("lexical", "semantic", "hybrid", "pathway", "unanswerable")
KS = (5, 10)
BOOTSTRAP = 2000
SEED = 20260919


def load_labels():
    path = SEMI
    key = "relevance_semiauto"
    labels = {}
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            row = json.loads(line)
            value = row.get(key)
            if row["pair_id"] in labels or value not in (0,1,2):
                raise ValueError("Duplicate or invalid relevance judgment")
            if value is not None:
                labels[row["pair_id"]] = int(value)
    return labels


def load_rankings():
    rankings = defaultdict(dict)
    categories = {}
    with POOL.open(encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            record = json.loads(line)
            categories[record["qid"]] = record["category"]
            for chunk in record["pooled_chunks"]:
                for hit in chunk["retrieved_by"]:
                    rankings[(record["qid"], hit["condition"])][chunk["item_id"]] = hit["rank"]
    return rankings, categories


def metrics_for(ranked, labels, pool):
    """ranked: list of pair_id in rank order."""
    out = {}
    rels = [labels[pair] for pair in ranked]
    judged = [labels[pair] for pair in pool]
    for k in KS:
        top = rels[:k]
        out[f"precision@{k}"] = sum(1 for r in top if r >= 1) / k
        relevant_total = sum(1 for rel in judged if rel >= 1)
        out[f"recall@{k}"] = (sum(1 for r in top if r >= 1) / relevant_total
                              if relevant_total else 0.0)
    first = next((i for i, r in enumerate(rels) if r >= 1), None)
    out["mrr@10"] = 1.0 / (first + 1) if first is not None else 0.0
    dcg = sum((2 ** rel - 1) / math.log2(i + 2) for i, rel in enumerate(rels[:10]))
    ideal = sorted(judged, reverse=True)[:10]
    idcg = sum((2 ** rel - 1) / math.log2(i + 2) for i, rel in enumerate(ideal))
    out["ndcg@10"] = dcg / idcg if idcg else 0.0
    out["_relevant_in_pool"] = sum(1 for r in rels if r >= 1)
    out["_judged_in_pool"] = len(judged)
    return out


def main():
    labels = load_labels()
    rankings, categories = load_rankings()
    queries = sorted({qid for qid, _ in rankings})
    metric_names = [f"precision@{k}" for k in KS] + [f"recall@{k}" for k in KS] \
        + ["mrr@10", "ndcg@10"]

    pools = {}
    for qid in queries:
        union = set()
        for condition in CONDITIONS:
            hits = rankings[(qid, condition)]
            if sorted(hits.values()) != list(range(1, 11)):
                raise ValueError("Missing or duplicate rank")
            union.update(f"{qid}|{item}" for item in hits)
        pools[qid] = union
    if set.union(*pools.values()) != set(labels):
        raise ValueError("Mismatch between ranking pool and judgments")
    print("Queries with no relevant items:", sum(not any(labels[x] for x in pool) for pool in pools.values()))
    per_query = []
    for qid in queries:
        for condition in CONDITIONS:
            ranked = [pair for pair, _ in sorted(
                rankings[(qid, condition)].items(), key=lambda item: item[1])]
            # The label keys are "<qid>|<chunk id>"; the ranking is chunk ids.
            keys = [f"{qid}|{chunk}" for chunk in ranked]
            scores = metrics_for(keys, labels, pools[qid])
            per_query.append({"qid": qid, "category": categories[qid],
                              "condition": condition,
                              **{name: scores[name] for name in metric_names}})

    with (RESULTS / "retrieval_metrics_by_query.csv").open(
            "w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(per_query[0]))
        writer.writeheader()
        writer.writerows(per_query)

    by_condition = []
    for condition in CONDITIONS:
        group = [row for row in per_query if row["condition"] == condition]
        by_condition.append({"condition": condition, "queries": len(group),
                             **{name: round(sum(row[name] for row in group) / len(group), 4)
                                for name in metric_names}})
    with (RESULTS / "retrieval_metrics_by_condition.csv").open(
            "w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(by_condition[0]))
        writer.writeheader()
        writer.writerows(by_condition)

    by_category = []
    for category in CATEGORIES:
        for condition in CONDITIONS:
            group = [row for row in per_query
                     if row["condition"] == condition and row["category"] == category]
            if not group:
                continue
            by_category.append({"category": category, "condition": condition,
                                "queries": len(group),
                                **{name: round(sum(row[name] for row in group) / len(group), 4)
                                   for name in metric_names}})
    with (RESULTS / "retrieval_metrics_by_category.csv").open(
            "w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(by_category[0]))
        writer.writeheader()
        writer.writerows(by_category)

    rng = random.Random(SEED)
    lookup = {(row["qid"], row["condition"]): row for row in per_query}
    comparisons = (("P3_rrf", "P1_dense"), ("P3_rrf", "P2_bm25"), ("P4_rrf_kg", "P3_rrf"))
    bootstrap = []
    for metric in ("ndcg@10", "precision@5"):
        for left, right in comparisons:
            deltas = []
            for _ in range(BOOTSTRAP):
                sample = [rng.choice(queries) for _ in queries]
                diffs = [lookup[(q, left)][metric] - lookup[(q, right)][metric]
                         for q in sample]
                deltas.append(sum(diffs) / len(diffs))
            deltas.sort()
            observed = sum(lookup[(q, left)][metric] - lookup[(q, right)][metric]
                           for q in queries) / len(queries)
            bootstrap.append({
                "metric": metric, "comparison": f"{left} - {right}",
                "observed_difference": round(observed, 4),
                "ci_low": round(deltas[int(0.025 * BOOTSTRAP)], 4),
                "ci_high": round(deltas[int(0.975 * BOOTSTRAP)], 4),
                "includes_zero": bool(deltas[int(0.025 * BOOTSTRAP)] <= 0
                                      <= deltas[int(0.975 * BOOTSTRAP)]),
            })
    with (RESULTS / "retrieval_metrics_bootstrap.csv").open(
            "w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(bootstrap[0]))
        writer.writeheader()
        writer.writerows(bootstrap)

    print(f"labels: {"semi"} ({len(labels)} judged pairs)")
    for row in by_condition:
        print("  %-10s P@5 %.3f P@10 %.3f R@5 %.3f R@10 %.3f MRR %.3f nDCG %.3f"
              % (row["condition"], row["precision@5"], row["precision@10"],
                 row["recall@5"], row["recall@10"], row["mrr@10"], row["ndcg@10"]))
    for row in bootstrap:
        print("  %s %s: %+.4f [%.4f, %.4f] zero-included=%s"
              % (row["metric"], row["comparison"], row["observed_difference"],
                 row["ci_low"], row["ci_high"], row["includes_zero"]))


if __name__ == "__main__":
    main()
