"""slumbot.com HTTP API 客户端。

端点:
  POST /api/login     可选，获取 session token
  POST /api/new_hand  开始新一手牌
  POST /api/act       提交增量动作 incr (如 "k", "c", "b500")
"""

from __future__ import annotations

import json
from typing import Any, Optional
from urllib import error, request

from .config import SLUMBOT_HOST


class SlumbotClient:
    def __init__(self, host: str = SLUMBOT_HOST, timeout: int = 30):
        self.host = host
        self.timeout = timeout
        self.token: Optional[str] = None

    def _post(self, path: str, payload: dict) -> dict[str, Any]:
        url = f"https://{self.host}{path}"
        data = json.dumps(payload).encode("utf-8")
        req = request.Request(
            url,
            data=data,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with request.urlopen(req, timeout=self.timeout) as resp:
                body = resp.read().decode("utf-8")
        except error.HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")
            raise RuntimeError(f"HTTP {exc.code} for {path}: {detail}") from exc
        except error.URLError as exc:
            raise RuntimeError(f"Network error for {path}: {exc}") from exc

        try:
            result = json.loads(body)
        except json.JSONDecodeError as exc:
            raise RuntimeError(f"Invalid JSON from {path}: {body[:200]}") from exc

        if "error_msg" in result:
            raise RuntimeError(result["error_msg"])
        return result

    def login(self, username: str, password: str) -> str:
        result = self._post("/api/login", {"username": username, "password": password})
        token = result.get("token")
        if not token:
            raise RuntimeError("login succeeded but token missing")
        self.token = token
        return token

    def new_hand(self, token: Optional[str] = None) -> dict[str, Any]:
        """开新局。响应含 hole_cards / client_pos / action，若 bot 先行动 action 已含 bot 操作。"""
        payload: dict[str, Any] = {}
        tok = token or self.token
        if tok:
            payload["token"] = tok
        result = self._post("/api/new_hand", payload)
        if result.get("token"):
            self.token = result["token"]
        return result

    def act(self, incr: str, token: Optional[str] = None) -> dict[str, Any]:
        """提交 hero 的增量动作，返回更新后的局面；终局时含 winnings 字段。"""
        tok = token or self.token
        if not tok:
            raise RuntimeError("token required for /api/act")
        result = self._post("/api/act", {"token": tok, "incr": incr})
        if result.get("token"):
            self.token = result["token"]
        return result
