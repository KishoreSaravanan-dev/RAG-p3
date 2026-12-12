import csv
import json
from pathlib import Path
from typing import Callable, Dict, List


def reciprocal_rank(results: List[Dict], expected_source: str) -> float:
    for rank, item in enumerate(results, start=1):
        if item["source"] == expected_source:
            return 1 / rank
    return 0.0


def run_evaluation(pipeline, dataset_path: Path, output_csv: Path, top_k: int = 3) -> Dict:
    cases = json.loads(Path(dataset_path).read_text(encoding="utf-8"))
    rows = []
    hit_count = 0
    rr_total = 0.0
    retrieval_times = []
    generation_times = []

    for case in cases:
        retrieved, rt = pipeline.retrieve(case["question"], top_k)
        retrieval_times.append(rt)
        sources = [r["source"] for r in retrieved]
        expected = case["source"]
        hit = expected in sources
        rr = reciprocal_rank(retrieved, expected)
        hit_count += int(hit)
        rr_total += rr

        answer, _chunks, _retrieval_time, generation_time = pipeline.answer(case["question"], top_k)
        generation_times.append(generation_time)
        # Deterministic automated correctness check; not a claim of human semantic accuracy.
        answer_lower = answer.lower()
        key_terms = [t.lower() for t in case.get("answer_terms", [])]
        if key_terms:
            correct = all(term in answer_lower for term in key_terms)
        else:
            correct = case["expected_answer"].lower() in answer_lower
        status = "PASS" if hit and correct else "FAIL"
        rows.append({
            "id": case["id"], "question": case["question"], "expected_answer": case["expected_answer"],
            "expected_source": expected, "retrieved_sources": " | ".join(sources),
            "hit_at_k": int(hit), "reciprocal_rank": round(rr, 3),
            "answer_correct": int(correct), "status": status,
            "retrieval_time_seconds": round(rt, 4), "generation_time_seconds": round(generation_time, 4),
        })

    output_csv.parent.mkdir(parents=True, exist_ok=True)
    with output_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader(); writer.writerows(rows)

    return {
        "total": len(rows), "passed": sum(r["status"] == "PASS" for r in rows),
        "failed": sum(r["status"] == "FAIL" for r in rows),
        "hit_at_k": hit_count / len(rows) if rows else 0,
        "mrr": rr_total / len(rows) if rows else 0,
        "average_retrieval_time": sum(retrieval_times) / len(retrieval_times) if retrieval_times else 0,
        "average_generation_time": sum(generation_times) / len(generation_times) if generation_times else 0,
        "rows": rows,
    }
