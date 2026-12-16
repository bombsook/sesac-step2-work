"""YouTube 영상 검색 및 상세 조회 도구."""

from __future__ import annotations

import json
import os
import re
from pathlib import Path

import requests
from langchain_core.tools import tool
from pydantic import BaseModel, Field


_YOUTUBE_API_URL = "https://youtube.googleapis.com/youtube/v3"


class SearchVideosInput(BaseModel):
    """YouTube 영상 검색 조건."""

    query: str = Field(description="찾을 영상의 검색어. 예: 면접 준비")
    max_results: int = Field(
        default=5,
        ge=1,
        le=5,
        description="가져올 검색 결과 수. 1부터 5까지 입력합니다.",
    )


class VideoDetailsInput(BaseModel):
    """상세 정보를 조회할 YouTube 영상 ID."""

    video_id: str = Field(
        description="search_youtube_videos가 돌려준 영상 ID를 입력합니다."
    )


def _read_youtube_api_key() -> str | None:
    """환경변수 또는 이 파일의 상위 폴더에 있는 .env에서 키를 읽습니다."""
    environment_key = os.environ.get("YOUTUBE_API_KEY")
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
            if not separator or name.strip() != "YOUTUBE_API_KEY":
                continue

            value = value.strip()
            if len(value) >= 2 and value[0] == value[-1] and value[0] in "\"'":
                value = value[1:-1]
            if value:
                return value

    return None


def _tool_json(**payload: object) -> str:
    return json.dumps(payload, ensure_ascii=False)


def _call_youtube_api(
    endpoint: str, params: dict[str, object]
) -> tuple[int | None, dict[str, object] | None]:
    api_key = _read_youtube_api_key()
    if not api_key:
        return None, None

    request_params = {**params, "key": api_key}
    try:
        response = requests.get(
            f"{_YOUTUBE_API_URL}/{endpoint}",
            params=request_params,
            timeout=15,
        )
    except requests.RequestException:
        return None, None

    try:
        payload = response.json()
    except ValueError:
        payload = None

    if not isinstance(payload, dict):
        return response.status_code, None
    return response.status_code, payload


def _error_result(status_code: int | None, payload: dict[str, object] | None) -> str:
    if status_code is None:
        if not _read_youtube_api_key():
            return _tool_json(
                status="error",
                message="YOUTUBE_API_KEY를 찾지 못했습니다. 상위 폴더의 .env를 확인해 주세요.",
            )
        return _tool_json(
            status="api_error",
            message="YouTube API에 연결하지 못했습니다. 잠시 후 다시 시도해 주세요.",
        )

    api_error = payload.get("error", {}) if payload else {}
    if not isinstance(api_error, dict):
        api_error = {}
    errors = api_error.get("errors", [])
    first_error = errors[0] if isinstance(errors, list) and errors else {}
    reason = first_error.get("reason") if isinstance(first_error, dict) else None
    message = "YouTube API 요청을 처리하지 못했습니다."

    if reason == "quotaExceeded":
        status = "quota_exceeded"
        message = "YouTube API 할당량을 초과했습니다. 할당량이 갱신된 뒤 다시 시도해 주세요."
    elif status_code == 401 or reason in {
        "keyInvalid",
        "accessNotConfigured",
        "ipRefererBlocked",
    }:
        status = "auth_error"
        message = "YouTube API 키 또는 API 활성화 상태를 확인해 주세요."
    elif status_code == 429 or reason == "rateLimitExceeded":
        status = "rate_limited"
        message = "YouTube API 요청이 너무 많습니다. 잠시 후 다시 시도해 주세요."
    elif status_code >= 500:
        status = "api_unavailable"
        message = "YouTube API가 일시적으로 응답하지 않습니다. 잠시 후 다시 시도해 주세요."
    elif status_code == 400:
        status = "invalid_request"
        message = "YouTube API 요청 값이 올바른지 확인해 주세요."
    else:
        status = "api_error"

    result: dict[str, object] = {
        "status": status,
        "message": message,
    }
    if reason:
        result["api_code"] = reason
    return _tool_json(**result)


def _duration_seconds(duration: str) -> int | None:
    match = re.fullmatch(
        r"P(?:(\d+)D)?(?:T(?:(\d+)H)?(?:(\d+)M)?(?:(\d+(?:\.\d+)?)S)?)?",
        duration,
    )
    if not match:
        return None

    days, hours, minutes, seconds = match.groups()
    total = (
        int(days or 0) * 86400
        + int(hours or 0) * 3600
        + int(minutes or 0) * 60
        + float(seconds or 0)
    )
    return int(total)


def _format_duration(total_seconds: int) -> str:
    hours, remainder = divmod(total_seconds, 3600)
    minutes, seconds = divmod(remainder, 60)
    if hours:
        return f"{hours:02d}:{minutes:02d}:{seconds:02d}"
    return f"{minutes:02d}:{seconds:02d}"


@tool(args_schema=SearchVideosInput)
def search_youtube_videos(query: str, max_results: int = 5) -> str:
    """YouTube에서 영상을 검색합니다. 제목, 채널, 게시 시각, 영상 ID와 주소를 반환합니다.

    영상 조회수나 길이를 묻는 경우 검색 결과의 video_id를
    get_youtube_video_details에 전달하세요.
    """
    query = query.strip()
    if not query:
        return _tool_json(
            status="invalid_input",
            message="검색어를 입력해 주세요.",
        )

    status_code, payload = _call_youtube_api(
        "search",
        {
            "part": "snippet",
            "q": query,
            "type": "video",
            "maxResults": max_results,
            "relevanceLanguage": "ko",
            "regionCode": "KR",
        },
    )
    if status_code != 200:
        return _error_result(status_code, payload)

    items = payload.get("items", []) if payload else []
    if not isinstance(items, list):
        return _tool_json(
            status="api_error",
            message="YouTube 검색 응답 형식을 확인할 수 없습니다.",
        )

    videos: list[dict[str, object]] = []
    for item in items:
        if not isinstance(item, dict):
            continue
        video_id_data = item.get("id", {})
        snippet = item.get("snippet", {})
        if not isinstance(video_id_data, dict) or not isinstance(snippet, dict):
            continue
        video_id = video_id_data.get("videoId")
        if not video_id:
            continue
        videos.append(
            {
                "video_id": video_id,
                "title": snippet.get("title"),
                "channel_title": snippet.get("channelTitle"),
                "published_at": snippet.get("publishedAt"),
                "url": f"https://www.youtube.com/watch?v={video_id}",
            }
        )

    if not videos:
        return _tool_json(
            status="no_results",
            query=query,
            count=0,
            videos=[],
            message="검색 결과가 없습니다. 다른 검색어로 다시 찾아보세요.",
        )

    return _tool_json(
        status="ok",
        query=query,
        count=len(videos),
        videos=videos,
    )


@tool(args_schema=VideoDetailsInput)
def get_youtube_video_details(video_id: str) -> str:
    """YouTube 영상 ID로 조회수, 좋아요 수, 댓글 수와 영상 길이를 조회합니다.

    search_youtube_videos가 돌려준 video_id를 사용하세요.
    """
    video_id = video_id.strip()
    if not re.fullmatch(r"[A-Za-z0-9_-]{11}", video_id):
        return _tool_json(
            status="invalid_input",
            message="영상 ID 형식이 올바르지 않습니다. 검색 결과의 video_id를 사용해 주세요.",
        )

    status_code, payload = _call_youtube_api(
        "videos",
        {
            "part": "snippet,statistics,contentDetails",
            "id": video_id,
        },
    )
    if status_code != 200:
        return _error_result(status_code, payload)

    items = payload.get("items", []) if payload else []
    if not isinstance(items, list) or not items:
        return _tool_json(
            status="not_found",
            video_id=video_id,
            message="영상을 찾지 못했습니다. 삭제되었거나 공개되지 않은 영상일 수 있습니다.",
        )

    item = items[0]
    if not isinstance(item, dict):
        return _tool_json(
            status="api_error",
            message="YouTube 영상 상세 응답 형식을 확인할 수 없습니다.",
        )

    snippet = item.get("snippet", {})
    statistics = item.get("statistics", {})
    content_details = item.get("contentDetails", {})
    if not isinstance(snippet, dict):
        snippet = {}
    if not isinstance(statistics, dict):
        statistics = {}
    if not isinstance(content_details, dict):
        content_details = {}

    duration = content_details.get("duration")
    seconds = _duration_seconds(duration) if isinstance(duration, str) else None
    details: dict[str, object] = {
        "video_id": item.get("id", video_id),
        "title": snippet.get("title"),
        "channel_title": snippet.get("channelTitle"),
        "view_count": statistics.get("viewCount"),
        "like_count": statistics.get("likeCount"),
        "comment_count": statistics.get("commentCount"),
        "duration_iso8601": duration,
        "duration_seconds": seconds,
        "duration_readable": _format_duration(seconds) if seconds is not None else None,
    }
    return _tool_json(status="ok", video=details)
