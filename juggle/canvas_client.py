"""Read-only Canvas To-do client with same-origin and privacy safeguards."""

from __future__ import annotations

import json
from urllib.parse import parse_qs, urljoin, urlsplit

import httpx

from .canvas_import import (
    MAX_TODO_ITEMS,
    CanvasTodoTask,
    normalize_canvas_todo,
)

_TODO_PATH = "/api/v1/users/self/todo"
_PER_PAGE = 100
_MAX_PAGES = 20
_MAX_PAGE_BYTES = 2_000_000


class CanvasClientError(RuntimeError):
    """Safe-to-display Canvas connection or response error."""


class CanvasClient:
    """Fetch only the signed-in user's To-do items using GET requests."""

    def __init__(self, base_url: str, access_token: str):
        try:
            parsed = urlsplit(base_url.strip().rstrip("/"))
            parsed.port
        except (AttributeError, TypeError, ValueError):
            raise CanvasClientError("Canvas URL is malformed.") from None
        if (
            parsed.scheme != "https"
            or not parsed.hostname
            or parsed.username is not None
            or parsed.password is not None
            or parsed.path not in ("", "/")
            or parsed.query
            or parsed.fragment
        ):
            raise CanvasClientError(
                "Canvas URL must be an HTTPS site origin, such as "
                "https://canvas.example.edu."
            )
        token = access_token.strip()
        if not token or any(character.isspace() for character in token):
            raise CanvasClientError("Canvas access token is missing or malformed.")

        self.base_url = f"https://{parsed.netloc}"
        self._netloc = parsed.netloc.casefold()
        self._token = token

    def _validate_page_url(self, current_url: str, next_url: str) -> str:
        candidate = urljoin(current_url, next_url)
        parsed = urlsplit(candidate)
        if (
            parsed.scheme != "https"
            or parsed.netloc.casefold() != self._netloc
            or parsed.path != _TODO_PATH
            or parsed.fragment
            or any(
                key.casefold() == "access_token"
                for key in parse_qs(parsed.query)
            )
        ):
            raise CanvasClientError(
                "Canvas returned an unsafe pagination link; import stopped."
            )
        return candidate

    def fetch_todo(self) -> list[CanvasTodoTask]:
        """Fetch and normalize paginated submitting tasks; never log API bodies."""
        url = f"{self.base_url}{_TODO_PATH}"
        tasks: list[CanvasTodoTask] = []
        seen: set[tuple[str, str, str]] = set()
        total_items = 0

        try:
            with httpx.Client(
                timeout=httpx.Timeout(20.0),
                follow_redirects=False,
                headers={
                    "Authorization": f"Bearer {self._token}",
                    "Accept": "application/json",
                },
            ) as client:
                for page_number in range(_MAX_PAGES):
                    with client.stream(
                        "GET",
                        url,
                        params={"per_page": _PER_PAGE} if page_number == 0 else None,
                    ) as response:
                        if 300 <= response.status_code < 400:
                            raise CanvasClientError(
                                "Canvas redirected the request; check CANVAS_BASE_URL."
                            )
                        if response.status_code == 401:
                            raise CanvasClientError(
                                "Canvas rejected the token or site URL."
                            )
                        if response.status_code == 403:
                            raise CanvasClientError(
                                "Canvas denied access to the To-do endpoint."
                            )
                        if response.status_code != 200:
                            raise CanvasClientError(
                                f"Canvas returned HTTP {response.status_code}."
                            )

                        content_type = response.headers.get(
                            "content-type", ""
                        ).split(";", 1)[0].strip().casefold()
                        if content_type != "application/json":
                            raise CanvasClientError(
                                "Canvas returned a non-JSON response; import stopped."
                            )

                        content_length = response.headers.get("content-length")
                        if content_length:
                            try:
                                if int(content_length) > _MAX_PAGE_BYTES:
                                    raise CanvasClientError(
                                        "Canvas response exceeded the page size limit."
                                    )
                            except ValueError:
                                raise CanvasClientError(
                                    "Canvas returned an invalid response size."
                                ) from None

                        body = bytearray()
                        for chunk in response.iter_bytes():
                            body.extend(chunk)
                            if len(body) > _MAX_PAGE_BYTES:
                                raise CanvasClientError(
                                    "Canvas response exceeded the page size limit."
                                )

                        try:
                            page = json.loads(body)
                        except (json.JSONDecodeError, UnicodeDecodeError):
                            raise CanvasClientError(
                                "Canvas returned invalid JSON; import stopped."
                            ) from None

                        next_link = response.links.get("next", {}).get("url")

                    if not isinstance(page, list):
                        raise CanvasClientError(
                            "Canvas To-do response was not a list."
                        )
                    total_items += len(page)
                    if total_items > MAX_TODO_ITEMS:
                        raise CanvasClientError(
                            "Canvas To-do list exceeded the import item limit."
                        )
                    try:
                        page_tasks = normalize_canvas_todo(page)
                    except (TypeError, ValueError):
                        raise CanvasClientError(
                            "Canvas To-do data did not match the expected safe format."
                        ) from None
                    del page, body

                    for task in page_tasks:
                        key = (
                            task.kind,
                            task.source_course_id,
                            task.source_assignment_id,
                        )
                        if key not in seen:
                            seen.add(key)
                            tasks.append(task)

                    if not next_link:
                        break
                    url = self._validate_page_url(url, next_link)
                else:
                    raise CanvasClientError(
                        "Canvas To-do pagination exceeded the page limit."
                    )
        except CanvasClientError:
            raise
        except httpx.TimeoutException:
            raise CanvasClientError("Canvas request timed out.") from None
        except httpx.RequestError:
            raise CanvasClientError(
                "Could not reach Canvas. Check the site URL and network."
            ) from None

        return tasks
