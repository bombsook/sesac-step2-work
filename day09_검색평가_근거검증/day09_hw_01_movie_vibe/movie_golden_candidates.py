"""DeepEval 로 영화 질문과 정답 후보를 만들고 검수용 JSON 으로 저장합니다."""

import json
import random
import re
import sys
from pathlib import Path

from deepeval.dataset import Golden
from deepeval.synthesizer import Synthesizer
from deepeval.synthesizer.config import StylingConfig

ASSIGNMENT_DIR = Path(__file__).resolve().parent
DAY09_DIR = ASSIGNMENT_DIR.parent
OUTPUT_PATH = ASSIGNMENT_DIR / "outputs" / "movie_golden_candidates.json"
TARGET_PER_TYPE = 10
REFUSAL = "찾은 영화 정보로는 답할 수 없어요."
HANGUL_PATTERN = re.compile(r"[\uac00-\ud7a3]")

sys.path.insert(0, str(DAY09_DIR))
from eval_tools import SolarJudge  # noqa: E402

sys.path.insert(0, str(ASSIGNMENT_DIR))
from movie_documents import build_movie_documents  # noqa: E402


QUESTION_TYPES = {
    "줄거리": "Ask about a plot detail, character, event, or relationship stated in the movie description.",
    "감독·출연": "Ask which director or cast member is listed. Keep every person name exactly as written in the context. Write the rest of the question in natural Korean.",
    "장르": "Ask which genre or genres the movie belongs to, using only the listed genres.",
    "개봉일·상영시간": "Ask for the release date or runtime. Use only values present in the context.",
    "평점·투표수·원어": "Ask for the rating, vote count, or original language. Use only values present in the context.",
    "여러 영화 비교": "Compare the two movies in the provided context using one or more listed facts. The question and answer must only use these movies and their stated facts.",
}


def _source_metadata(document):
    return {"id": document.metadata["id"], "title": document.metadata["title"]}


def _make_styling(question_type, instruction):
    return StylingConfig(
        scenario="2026년 개봉 영화 87편의 정보만 제공하는 한국어 영화 질문 도우미",
        task=(
            f"질문 유형 '{question_type}'에 맞는 자연스러운 한국어 질문과 정답을 생성한다. "
            f"{instruction} 질문은 한 가지를 묻고, 정답은 제공된 영화 정보로 확인되는 내용만 짧게 답한다. "
            "정답에 검색 순위, 인용 번호, 근거 문서 번호를 미리 붙이지 않는다."
        ),
        input_format="사용자가 영화 도우미에게 묻는 짧고 자연스러운 한국어 질문",
        expected_output_format="제공된 영화 정보만 근거로 답하는 짧은 한국어 문장. 근거가 되는 영화 제목은 필요할 때 쓴다.",
    )


def _generate_type(synthesizer, question_type, contexts, sources):
    styling = _make_styling(question_type, QUESTION_TYPES[question_type])
    synthesizer.styling_config = styling
    generated = synthesizer.generate_goldens_from_contexts(
        contexts=contexts,
        include_expected_output=True,
        max_goldens_per_context=2,
    )
    source_by_context = {tuple(context): source for context, source in zip(contexts, sources, strict=True)}
    rows = []
    for golden in generated:
        if not golden.input or not golden.expected_output or not golden.context:
            continue
        source_documents = source_by_context.get(tuple(golden.context))
        if source_documents is None:
            raise ValueError(f"'{question_type}' 질문의 생성 근거와 영화 원본을 연결하지 못했습니다.")
        rows.append(
            Golden(
                input=golden.input.strip(),
                expected_output=golden.expected_output.strip(),
                context=golden.context,
                additional_metadata={
                    "question_type": question_type,
                    "source_movie_ids": [source["id"] for source in source_documents],
                    "source_movie_titles": [source["title"] for source in source_documents],
                    "review_status": "검수 전 후보",
                },
            )
        )
        if len(rows) == TARGET_PER_TYPE:
            break
    if len(rows) < 5:
        raise RuntimeError(f"'{question_type}' 후보가 {len(rows)}개뿐입니다. 유형별 최소 5개를 확보하지 못했습니다.")
    return rows


def build_golden_candidates():
    documents = build_movie_documents()
    rng = random.Random(20261215)
    shuffled = list(documents)
    rng.shuffle(shuffled)
    synthesizer = Synthesizer(
        model=SolarJudge(model="solar-mini-4-5", fallback=None),
        async_mode=True,
        max_concurrent=3,
        styling_config=_make_styling("영화 정보", "영화 문서에 근거한다."),
    )

    rows = []
    single_movie_types = ["줄거리", "감독·출연", "장르", "개봉일·상영시간", "평점·투표수·원어"]
    cursor = 0
    for question_type in single_movie_types:
        if question_type == "감독·출연":
            selected = [
                document
                for document in shuffled
                if any(
                    not HANGUL_PATTERN.search(name)
                    for name in document.metadata["directors"] + document.metadata["cast"]
                )
            ][:5]
            if len(selected) < 5:
                raise RuntimeError("영어 표기 이름이 포함된 영화를 5편 찾지 못했습니다.")
            cursor += 5
        else:
            selected = shuffled[cursor : cursor + 5]
            cursor += 5
        contexts = [[document.page_content] for document in selected]
        sources = [[_source_metadata(document)] for document in selected]
        rows.extend(_generate_type(synthesizer, question_type, contexts, sources))

    selected = shuffled[cursor : cursor + 5]
    contexts = [[left.page_content, right.page_content] for left, right in zip(selected, selected[1:] + selected[:1], strict=True)]
    sources = [
        [_source_metadata(left), _source_metadata(right)]
        for left, right in zip(selected, selected[1:] + selected[:1], strict=True)
    ]
    rows.extend(_generate_type(synthesizer, "여러 영화 비교", contexts, sources))

    rows.extend(
        [
            Golden(
                input="2026년에 개봉한 영화 가운데 박스오피스 1위는 어떤 작품이야?",
                expected_output=REFUSAL,
                context=[],
                additional_metadata={
                    "question_type": "문서 밖",
                    "source_movie_ids": [],
                    "source_movie_titles": [],
                    "review_status": "문서 밖 질문 후보",
                },
            ),
            Golden(
                input="각 영화의 촬영 장소를 알려줘.",
                expected_output=REFUSAL,
                context=[],
                additional_metadata={
                    "question_type": "문서 밖",
                    "source_movie_ids": [],
                    "source_movie_titles": [],
                    "review_status": "문서 밖 질문 후보",
                },
            ),
        ]
    )
    return rows


def save_golden_candidates(rows):
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_PATH.write_text(
        json.dumps([row.model_dump(mode="json") for row in rows], ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return OUTPUT_PATH


if __name__ == "__main__":
    candidates = build_golden_candidates()
    output_path = save_golden_candidates(candidates)
    counts = {}
    source_ids = set()
    for candidate in candidates:
        metadata = candidate.additional_metadata or {}
        question_type = metadata.get("question_type", "유형 미지정")
        counts[question_type] = counts.get(question_type, 0) + 1
        source_ids.update(metadata.get("source_movie_ids", []))
    print(f"후보 저장: {output_path}")
    print(f"총 문항: {len(candidates)}")
    print(f"유형별 문항 수: {json.dumps(counts, ensure_ascii=False)}")
    print(f"근거 영화 수: {len(source_ids)}")
