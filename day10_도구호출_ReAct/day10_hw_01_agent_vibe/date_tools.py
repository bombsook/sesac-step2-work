"""공휴일·기념일 조회와 날짜 계산 도구."""

from __future__ import annotations

import json
import os
import re
from datetime import date, datetime
from pathlib import Path

import requests
from langchain_core.tools import tool
from pydantic import BaseModel, Field


_SPECIAL_DAYS_URL = (
    "http://apis.data.go.kr/B090041/openapi/service/SpcdeInfoService"
)


class SpecialDaysInput(BaseModel):
    """특일 조회에 사용할 연도, 월, 조회 종류."""

    year: int = Field(description="조회할 연도. 예: 2026")
    month: int = Field(description="조회할 월. 1부터 12까지")
    day_type: str = Field(
        description=(
            "조회 종류. 공휴일이면 holiday, 기념일이면 anniversary"
        )
    )


class DaysUntilInput(BaseModel):
    """남은 날을 계산할 날짜."""

    target_date: str = Field(
        description="목표 날짜. YYYY-MM-DD 형식으로 입력합니다."
    )


def _read_data_go_kr_key() -> str | None:
    """환경변수 또는 이 파일의 상위 폴더에 있는 .env에서 키를 읽습니다."""
    environment_key = os.environ.get("DATA_GO_KR_KEY")
    if environment_key:
        return environment_key

    for folder in Path(__file__).resolve().parents:
        env_path = folder / ".env"
        if not env_path.is_file():
            continue

        try:
            lines = env_path.read_text(encoding="utf-8-sig").splitlines()
        except OSError:
            continue

        for line in lines:
            entry = line.strip()
            if not entry or entry.startswith("#"):
                continue
            if entry.startswith("export "):
                entry = entry[len("export ") :].lstrip()

            name, separator, value = entry.partition("=")
            if not separator or name.strip() != "DATA_GO_KR_KEY":
                continue

            value = value.strip()
            if len(value) >= 2 and value[0] == value[-1] and value[0] in "\"'":
                value = value[1:-1]
            if value:
                return value

    return None


def _tool_json(**payload: object) -> str:
    return json.dumps(payload, ensure_ascii=False)


def _api_error_message(payload: object) -> str | None:
    if not isinstance(payload, dict):
        return None

    service_error = payload.get("OpenAPI_ServiceResponse")
    if isinstance(service_error, dict):
        header = service_error.get("cmmMsgHeader", {})
        if isinstance(header, dict):
            reason_code = str(header.get("returnReasonCode", ""))
            if reason_code == "30":
                return "공공데이터포털 인증키가 등록되지 않았습니다. 키와 활용신청 상태를 확인해 주세요."
            if reason_code == "20":
                return "특일 정보 API 활용신청 또는 이용 권한을 확인해 주세요."
        return "특일 정보 API가 오류 응답을 반환했습니다."

    response_data = payload.get("response")
    if not isinstance(response_data, dict):
        return "특일 정보 API의 응답 형식을 확인할 수 없습니다."

    header = response_data.get("header", {})
    if isinstance(header, dict) and str(header.get("resultCode", "00")) != "00":
        return "특일 정보 API가 정상 응답을 반환하지 않았습니다."

    return None


@tool(args_schema=SpecialDaysInput)
def get_special_days(year: int, month: int, day_type: str) -> str:
    """한국의 특정 연도·월에 해당하는 공휴일 또는 기념일을 조회합니다.

    공휴일은 day_type을 holiday로, 기념일은 anniversary로 지정합니다.
    남은 날짜 수 계산에는 days_until 도구를 사용하세요.
    """
    if not 1000 <= year <= 9999:
        return _tool_json(
            status="invalid_input",
            message="연도는 4자리 숫자로 입력해 주세요. 예: 2026",
        )
    if not 1 <= month <= 12:
        return _tool_json(
            status="invalid_input",
            message="월은 1부터 12까지 입력해 주세요.",
        )
    if day_type not in ("holiday", "anniversary"):
        return _tool_json(
            status="invalid_input",
            message="조회 종류는 holiday 또는 anniversary로 입력해 주세요.",
        )

    service_key = _read_data_go_kr_key()
    if not service_key:
        return _tool_json(
            status="error",
            message="DATA_GO_KR_KEY를 찾지 못했습니다. 상위 폴더의 .env를 확인해 주세요.",
        )

    operation = "getHoliDeInfo" if day_type == "holiday" else "getAnniversaryInfo"
    try:
        response = requests.get(
            f"{_SPECIAL_DAYS_URL}/{operation}",
            params={
                "solYear": str(year),
                "solMonth": f"{month:02d}",
                "ServiceKey": service_key,
                "_type": "json",
                "numOfRows": "100",
            },
            timeout=15,
        )
    except requests.RequestException:
        return _tool_json(
            status="error",
            message="특일 정보 API에 연결할 수 없습니다. 잠시 후 다시 시도해 주세요.",
        )

    try:
        payload = response.json()
    except ValueError:
        return _tool_json(
            status="error",
            message="특일 정보 API에서 JSON 응답을 읽지 못했습니다.",
        )

    api_error = _api_error_message(payload)
    if api_error:
        return _tool_json(status="error", message=api_error)
    if response.status_code >= 400:
        return _tool_json(
            status="error",
            message="특일 정보 API 요청이 실패했습니다. 활용신청과 API 응답을 확인해 주세요.",
        )

    response_data = payload.get("response", {})
    body = response_data.get("body", {}) if isinstance(response_data, dict) else {}
    if not isinstance(body, dict):
        return _tool_json(
            status="error",
            message="특일 정보 API 응답에서 날짜 목록을 찾지 못했습니다.",
        )

    items = body.get("items", {})
    raw_events = items.get("item", []) if isinstance(items, dict) else []
    if isinstance(raw_events, dict):
        raw_events = [raw_events]
    if not isinstance(raw_events, list):
        raw_events = []

    events: list[dict[str, object]] = []
    for raw_event in raw_events:
        if not isinstance(raw_event, dict):
            continue

        raw_date = str(raw_event.get("locdate", ""))
        event_date = raw_date
        if re.fullmatch(r"\d{8}", raw_date):
            event_date = f"{raw_date[:4]}-{raw_date[4:6]}-{raw_date[6:8]}"

        holiday_value = raw_event.get("isHoliday")
        is_holiday = (
            True if holiday_value == "Y" else False if holiday_value == "N" else None
        )
        events.append(
            {
                "name": raw_event.get("dateName", ""),
                "date": event_date,
                "is_holiday": is_holiday,
                "date_kind": raw_event.get("dateKind", ""),
            }
        )

    count = body.get("totalCount", len(events))
    try:
        count = int(count)
    except (TypeError, ValueError):
        count = len(events)

    if not events:
        label = "공휴일" if day_type == "holiday" else "기념일"
        return _tool_json(
            status="no_data",
            year=year,
            month=month,
            day_type=day_type,
            count=count,
            events=[],
            message=f"{year}년 {month}월에 조회된 {label}이 없습니다.",
        )

    return _tool_json(
        status="ok",
        year=year,
        month=month,
        day_type=day_type,
        count=count,
        events=events,
    )


@tool(args_schema=DaysUntilInput)
def days_until(target_date: str) -> str:
    """오늘부터 목표 날짜까지 남은 달력 날짜 수를 계산합니다.

    target_date는 YYYY-MM-DD 형식이어야 합니다. 목표 날짜가 오늘이면 0일,
    지난 날짜이거나 형식이 잘못되면 이유를 안내합니다. 공휴일 조회는 하지 않습니다.
    """
    try:
        parsed_target = datetime.strptime(target_date, "%Y-%m-%d").date()
    except (TypeError, ValueError):
        return _tool_json(
            status="invalid_input",
            message="날짜를 YYYY-MM-DD 형식으로 입력해 주세요. 예: 2026-12-25",
        )

    if parsed_target.isoformat() != target_date:
        return _tool_json(
            status="invalid_input",
            message="날짜를 YYYY-MM-DD 형식으로 입력해 주세요. 예: 2026-12-25",
        )

    today = date.today()
    remaining_days = (parsed_target - today).days
    if remaining_days < 0:
        return _tool_json(
            status="past_date",
            today=today.isoformat(),
            target_date=target_date,
            message=f"{target_date}은(는) 이미 지난 날짜입니다.",
        )

    return _tool_json(
        status="ok",
        today=today.isoformat(),
        target_date=target_date,
        days_remaining=remaining_days,
        message=(
            f"오늘은 {today.isoformat()}이며, {target_date}까지 "
            f"{remaining_days}일 남았습니다."
        ),
    )
