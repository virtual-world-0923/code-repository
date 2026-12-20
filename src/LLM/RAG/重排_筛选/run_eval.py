import json
from pathlib import Path
from typing import Any, Dict, List

from LLM.RAG.重排_筛选.step6_pipeline_lc import build_pipeline, load_documents


def evaluate_cases() -> List[Dict[str, Any]]:
    current_file_path = Path(__file__).resolve()
    data_path = current_file_path.parent.parent / "data" / "data.json"
    cases_path = current_file_path.parent.parent / "data" / "eval_cases.json"

    docs = load_documents(data_path)
    chain = build_pipeline(docs)
    cases = json.loads(cases_path.read_text(encoding="utf-8"))

    report: List[Dict[str, Any]] = []
    for case in cases:
        out = chain.invoke({
            "query": case["query"],
            "pre_filter": case.get("pre_filter"),
            "post_filter": case.get("post_filter"),
            "score_threshold": case.get("score_threshold"),
            "top_k": case.get("top_k", 3),
        })
        got_ids = [d.metadata["doc_id"] for d in out["final_docs"]]
        top1_id = got_ids[0] if got_ids else None

        expected_top1 = case.get("expected_top1")
        expected_in_topk = case.get("expected_in_topk", [])
        forbidden_ids = set(case.get("forbidden_ids", []))

        top1_ok = (expected_top1 is None) or (top1_id == expected_top1)
        topk_ok = all(doc_id in got_ids for doc_id in expected_in_topk)
        forbidden_ok = not (set(got_ids) & forbidden_ids)
        passed = top1_ok and topk_ok and forbidden_ok

        row = {
            "id": case["id"],
            "type": case["case_type"],
            "passed": passed,
            "top1": top1_id,
            "expected_top1": expected_top1,
            "got_ids": got_ids,
        }
        report.append(row)
        print(
            f"[{'PASS' if passed else 'FAIL'}] {case['id']} ({case['case_type']}) "
            f"| top1={top1_id} (exp={expected_top1}) | got={got_ids}"
        )
    return report


if __name__ == "__main__":
    evaluate_cases()