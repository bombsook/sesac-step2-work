"""README의 말 유형과 면접관 선택을 Jev Choice로 확인하는 작은 시험."""

import json
import os
import re
from datetime import datetime
from pathlib import Path

from dotenv import dotenv_values
from langchain_typesafe import Choice, TypeSafeClassifier


HERE = Path(__file__).resolve().parent


def main():
    folders = [HERE, *HERE.parents]
    tops = [p for p in folders if (p / '.env').is_file() and (p / 'pyproject.toml').is_file()]
    nearest = [p for p in folders if (p / '.env').is_file()]
    for folder in (tops or nearest)[:1]:
        for key, value in dotenv_values(folder / '.env').items():
            if value:
                os.environ[key] = value
    if not os.getenv('TIMELY_API_KEY'):
        raise SystemExit('TIMELY_API_KEY가 설정되어 있지 않습니다.')

    readme = (HERE / 'README.md').read_text(encoding='utf-8')
    section = readme.rsplit('### 1단계 분류 노드와 면접관 고르기', 1)[1].split('### 2단계', 1)[0]
    criteria = dict(re.findall(r'\d+\. 유형 이름:\s*([^\n]+)\n\s*- 정의:\s*([^\n]+)', section))
    if len(criteria) != 4:
        raise SystemExit('README의 1단계 유형 목록에서 네 가지 정의를 확인하지 못했습니다.')
    criteria = {name.strip(): definition.strip() for name, definition in criteria.items()}
    interviewers = {
        '기술': '기술 지식과 실무 역량을 확인하는 기술 면접관',
        '인성': '성향, 태도, 협업 경험을 확인하는 인성 면접관',
        '압박': '날카롭게 되묻고 답변의 근거와 일관성을 검증하는 압박 면접관',
    }
    questions = {
        'utterance_type': Choice(
            instructions='면접 롤플레잉 앱에서 사용자의 말을 선택지의 정의에 따라 분류하라.',
            criteria=criteria,
        ),
        'interviewer': Choice(
            instructions='사용자가 선택하려는 면접관의 유형은 무엇인가?',
            criteria=interviewers,
        ),
    }
    classifier = TypeSafeClassifier(
        model='jev', api_key=os.environ['TIMELY_API_KEY'],
        base_url='https://api.timelyrouter.ai', timeout=45.0,
    )
    inputs = ['압박 면접으로 할래', '잘 모르겠습니다', '결과 보여 줘', '오늘 날씨 어때']
    output = {
        'recorded_at': datetime.now().astimezone().isoformat(),
        'model': 'jev',
        'input_context': '각 입력 문장만 state로 전달하며 이전 면접 대화는 제공하지 않음',
        'questions': {name: question.model_dump(mode='json') for name, question in questions.items()},
        'results': [],
    }
    for message in inputs:
        try:
            response = classifier.invoke({'state': message, 'questions': questions})
            record = {'input': message, 'response': response.model_dump(mode='json')}
        except Exception as exc:
            record = {'input': message, 'error_type': type(exc).__name__}
            status = getattr(getattr(exc, 'response', None), 'status_code', None)
            if status is not None:
                record['http_status'] = status
        output['results'].append(record)
        print(json.dumps(record, ensure_ascii=False), flush=True)

    path = HERE / 'outputs' / 'jev_choice_probe.json'
    path.parent.mkdir(exist_ok=True)
    path.write_text(json.dumps(output, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print('저장: outputs/jev_choice_probe.json', flush=True)
    if any('error_type' in item for item in output['results']):
        raise SystemExit(1)


if __name__ == '__main__':
    main()
