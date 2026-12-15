"""골든셋으로 영화 RAG 의 RAGAS 6지표를 DeepEval 로 평가합니다."""

import json
import math
import sys
from collections import defaultdict
from pathlib import Path

import pandas as pd

ASSIGNMENT_DIR = Path(__file__).resolve().parent
DAY09_DIR = ASSIGNMENT_DIR.parent
GOLDEN_PATH = ASSIGNMENT_DIR / "outputs" / "movie_goldens.json"
OUTPUT_PATH = ASSIGNMENT_DIR / "outputs" / "movie_baseline_scores.json"

sys.path.insert(0, str(DAY09_DIR))
from eval_tools import METRIC_NAMES, run_goldens, six_metrics  # noqa: E402

sys.path.insert(0, str(ASSIGNMENT_DIR))
from movie_answer import answer_movie_question  # noqa: E402


def _is_missing(value):
    return value is None or bool(pd.isna(value))


def _optional_number(value):
    if _is_missing(value):
        return None
    number = float(value)
    return number if math.isfinite(number) else None


def _optional_bool(value):
    return None if _is_missing(value) else bool(value)


def _optional_text(value):
    return None if _is_missing(value) else str(value)


def evaluate_movie_goldens():
    """40개 골든 질문에 답하고, 문항별 평가와 평균을 JSON 으로 저장합니다.

    문서 안 질문에는 6개 지표를 모두 적용하고, 문서 밖 질문에는
    확인 불가 답변이 정답과 맞는지 Answer Correctness 만 적용합니다.
    """
    goldens = json.loads(GOLDEN_PATH.read_text(encoding="utf-8"))
    answers = []
    docs_list = []
    rag_outputs = {}

    for golden in goldens:
        answer, search_results = answer_movie_question(golden["input"])
        answers.append(answer)
        docs_list.append(search_results)
        rag_outputs[int(golden["id"])] = {
            "actual_output": answer,
            "retrieved_movies": [
                {
                    "id": document.metadata.get("id"),
                    "title": document.metadata.get("title"),
                    "similarity": float(score),
                }
                for document, score in search_results
            ],
        }

    metrics = six_metrics()
    score_rows = run_goldens(
        goldens=goldens,
        answers=answers,
        docs_list=docs_list,
        metrics=metrics,
        max_concurrent=3,
    )

    scores_by_id = defaultdict(list)
    scores_by_metric = defaultdict(list)
    scores_by_type = defaultdict(lambda: defaultdict(list))
    goldens_by_id = {int(golden["id"]): golden for golden in goldens}
    for _, row in score_rows.iterrows():
        golden_id = int(row["문항"])
        metric_name = str(row["지표"])
        score = _optional_number(row["점수"])
        passed = _optional_bool(row["통과"])
        reason = _optional_text(row["이유"])
        metric_result = {
            "score": score,
            "passed": passed,
            "reason": reason,
        }
        scores_by_id[golden_id].append({"metric": metric_name, **metric_result})
        if score is not None:
            scores_by_metric[metric_name].append(score)
            question_type = goldens_by_id[golden_id]["additional_metadata"]["question_type"]
            scores_by_type[question_type][metric_name].append(score)

    def _average(values):
        return round(sum(values) / len(values), 4) if values else None

    average_scores = {
        metric: {
            "mean": _average(scores_by_metric[metric]),
            "count": len(scores_by_metric[metric]),
        }
        for metric in METRIC_NAMES
    }
    type_averages = {
        question_type: {
            metric: {
                "mean": _average(metric_scores),
                "count": len(metric_scores),
            }
            for metric, metric_scores in metric_map.items()
        }
        for question_type, metric_map in scores_by_type.items()
    }

    per_question = []
    for golden in goldens:
        golden_id = int(golden["id"])
        additional_metadata = golden.get("additional_metadata") or {}
        per_question.append(
            {
                "id": golden_id,
                "question_type": additional_metadata.get("question_type"),
                "in_doc": bool(golden["in_doc"]),
                "input": golden["input"],
                "expected_output": golden["expected_output"],
                **rag_outputs[golden_id],
                "metrics": scores_by_id.get(golden_id, []),
            }
        )

    payload = {
        "golden_count": len(goldens),
        "in_doc_count": sum(bool(golden["in_doc"]) for golden in goldens),
        "out_of_doc_count": sum(not bool(golden["in_doc"]) for golden in goldens),
        "average_scores": average_scores,
        "question_type_average_scores": type_averages,
        "per_question": per_question,
    }
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_PATH.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return payload


if __name__ == "__main__":
    result = evaluate_movie_goldens()
    print(f"평가 저장: {OUTPUT_PATH}")
    print(f"문항 수: {result['golden_count']} (문서 안 {result['in_doc_count']}, 문서 밖 {result['out_of_doc_count']})")
    print("지표별 평균:")
    for metric, summary in result["average_scores"].items():
        print(f"- {metric}: {summary['mean']} (평가 문항 {summary['count']}개)")
