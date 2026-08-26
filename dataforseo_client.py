from __future__ import annotations

import base64
import time
from dataclasses import dataclass
from typing import Any, Iterable

import requests


@dataclass
class DataForSEOClient:
    login: str
    password: str
    base_url: str = "https://api.dataforseo.com/v3"
    timeout: int = 60

    def __post_init__(self) -> None:
        if not self.login or not self.password:
            raise ValueError("DataForSEO credentials are required.")
        token = base64.b64encode(f"{self.login}:{self.password}".encode("utf-8")).decode("ascii")
        self._headers = {
            "Authorization": f"Basic {token}",
            "Content-Type": "application/json",
        }

    def _request(self, method: str, endpoint: str, payload: list[dict[str, Any]] | None = None) -> dict[str, Any]:
        response = requests.request(
            method=method,
            url=f"{self.base_url.rstrip('/')}/{endpoint.lstrip('/')}",
            headers=self._headers,
            json=payload,
            timeout=self.timeout,
        )
        response.raise_for_status()
        return response.json()

    @staticmethod
    def _non_empty(value: Any) -> bool:
        return value is not None and str(value).strip() != ""

    @staticmethod
    def extract_task_ids(response: dict[str, Any]) -> list[str]:
        task_ids: list[str] = []
        for task in response.get("tasks", []) or []:
            task_id = task.get("id")
            status_code = int(task.get("status_code") or 0)
            if task_id and status_code < 40000:
                task_ids.append(str(task_id))
        return task_ids

    @staticmethod
    def extract_ready_task_ids(response: dict[str, Any]) -> list[str]:
        task_ids: list[str] = []
        for task in response.get("tasks", []) or []:
            for result in task.get("result", []) or []:
                if isinstance(result, dict):
                    result_id = result.get("id") or result.get("task_id")
                    if result_id:
                        task_ids.append(str(result_id))
        return sorted(set(task_ids))

    def create_google_reviews_tasks(self, tasks: list[dict[str, Any]]) -> dict[str, Any]:
        if not tasks:
            raise ValueError("At least one DataForSEO task payload is required.")
        return self._request("POST", "business_data/google/reviews/task_post", tasks)

    def create_tripadvisor_search_tasks(self, tasks: list[dict[str, Any]]) -> dict[str, Any]:
        if not tasks:
            raise ValueError("At least one DataForSEO TripAdvisor search task payload is required.")
        return self._request("POST", "business_data/tripadvisor/search/task_post", tasks)

    def create_tripadvisor_reviews_tasks(self, tasks: list[dict[str, Any]]) -> dict[str, Any]:
        if not tasks:
            raise ValueError("At least one DataForSEO TripAdvisor reviews task payload is required.")
        return self._request("POST", "business_data/tripadvisor/reviews/task_post", tasks)

    def create_google_reviews_task(
        self,
        keyword: str | None = None,
        location_name: str | None = None,
        language_name: str | None = None,
        priority: int = 1,
        depth: int = 50,
        sort_by: str | None = None,
        cid: str | None = None,
        place_id: str | None = None,
        tag: str | None = None,
    ) -> dict[str, Any]:
        task: dict[str, Any] = {
            "priority": priority,
            "depth": depth,
        }
        if self._non_empty(keyword):
            task["keyword"] = str(keyword).strip()
        if self._non_empty(location_name):
            task["location_name"] = str(location_name).strip()
        if self._non_empty(language_name):
            task["language_name"] = str(language_name).strip()
        if self._non_empty(sort_by):
            task["sort_by"] = str(sort_by).strip()
        if self._non_empty(cid):
            task["cid"] = str(cid).strip()
        if self._non_empty(place_id):
            task["place_id"] = str(place_id).strip()
        if self._non_empty(tag):
            task["tag"] = str(tag).strip()
        if not any(key in task for key in ("keyword", "cid", "place_id")):
            raise ValueError("At least one of keyword, cid, or place_id must be provided.")
        if not any(key in task for key in ("language_name",)):
            raise ValueError("language_name is required for Google Reviews tasks.")
        return self.create_google_reviews_tasks([task])

    def get_task_ready_results(self) -> dict[str, Any]:
        return self._request("GET", "business_data/google/reviews/tasks_ready")

    def get_task_result(self, task_id: str) -> dict[str, Any]:
        return self._request("GET", f"business_data/google/reviews/task_get/{task_id}")

    def get_tripadvisor_search_ready_results(self) -> dict[str, Any]:
        return self._request("GET", "business_data/tripadvisor/search/tasks_ready")

    def get_tripadvisor_search_result(self, task_id: str) -> dict[str, Any]:
        return self._request("GET", f"business_data/tripadvisor/search/task_get/{task_id}")

    def get_tripadvisor_reviews_ready_results(self) -> dict[str, Any]:
        return self._request("GET", "business_data/tripadvisor/reviews/tasks_ready")

    def get_tripadvisor_reviews_result(self, task_id: str) -> dict[str, Any]:
        return self._request("GET", f"business_data/tripadvisor/reviews/task_get/{task_id}")

    def _wait_until_ready_with_fetcher(
        self,
        ready_fetcher,
        task_ids: Iterable[str],
        poll_interval_seconds: int = 30,
        timeout_seconds: int = 900,
    ) -> tuple[list[str], list[str], dict[str, Any] | None]:
        remaining = {str(task_id) for task_id in task_ids if str(task_id).strip()}
        if not remaining:
            return [], [], None

        deadline = time.time() + max(timeout_seconds, 1)
        latest_ready_response: dict[str, Any] | None = None

        while remaining and time.time() < deadline:
            latest_ready_response = ready_fetcher()
            ready_ids = set(self.extract_ready_task_ids(latest_ready_response))
            remaining -= ready_ids
            if not remaining:
                break
            time.sleep(max(poll_interval_seconds, 1))

        finished = sorted({str(task_id) for task_id in task_ids if str(task_id).strip()} - remaining)
        return finished, sorted(remaining), latest_ready_response

    def wait_until_ready(
        self,
        task_ids: Iterable[str],
        poll_interval_seconds: int = 30,
        timeout_seconds: int = 900,
    ) -> tuple[list[str], list[str], dict[str, Any] | None]:
        return self._wait_until_ready_with_fetcher(
            self.get_task_ready_results,
            task_ids,
            poll_interval_seconds=poll_interval_seconds,
            timeout_seconds=timeout_seconds,
        )

    def wait_until_tripadvisor_search_ready(
        self,
        task_ids: Iterable[str],
        poll_interval_seconds: int = 30,
        timeout_seconds: int = 900,
    ) -> tuple[list[str], list[str], dict[str, Any] | None]:
        return self._wait_until_ready_with_fetcher(
            self.get_tripadvisor_search_ready_results,
            task_ids,
            poll_interval_seconds=poll_interval_seconds,
            timeout_seconds=timeout_seconds,
        )

    def wait_until_tripadvisor_reviews_ready(
        self,
        task_ids: Iterable[str],
        poll_interval_seconds: int = 30,
        timeout_seconds: int = 900,
    ) -> tuple[list[str], list[str], dict[str, Any] | None]:
        return self._wait_until_ready_with_fetcher(
            self.get_tripadvisor_reviews_ready_results,
            task_ids,
            poll_interval_seconds=poll_interval_seconds,
            timeout_seconds=timeout_seconds,
        )
