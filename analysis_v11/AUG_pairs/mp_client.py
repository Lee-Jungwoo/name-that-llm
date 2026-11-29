"""Kaggle Model Proxy 최소 클라이언트 (표준 라이브러리만).

자격 증명은 `kaggle benchmarks auth -y --env-file out/aug_pairs/secrets/model_proxy.env`로 받은
git 제외 파일에서 읽는다. 키 값은 절대 출력하지 않는다.
토큰은 약 2시간 뒤 만료되므로, 만료 10분 전이면 같은 명령으로 다시 받는다.
"""
from __future__ import annotations

import datetime as dt
import json
import os
import subprocess
import time
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
ENV_FILE = ROOT / "out/aug_pairs/secrets/model_proxy.env"
KAGGLE = ROOT / ".venv/bin/kaggle"
UA = "generic-research-client/0.1"


def _read_env() -> dict[str, str]:
    env = {}
    for line in ENV_FILE.read_text().splitlines():
        if "=" in line and not line.startswith("#"):
            k, v = line.split("=", 1)
            env[k.strip()] = v.strip().strip('"').strip("'")
    return env


def refresh(force: bool = False) -> dict[str, str]:
    need = force or not ENV_FILE.exists()
    env = {} if need else _read_env()
    if not need:
        exp = env.get("MODEL_PROXY_EXPIRY_TIME", "")
        try:
            t = dt.datetime.fromisoformat(exp.replace("Z", "+00:00"))
            need = (t - dt.datetime.now(dt.timezone.utc)).total_seconds() < 600
        except ValueError:
            need = True
    if need:
        ENV_FILE.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run([str(KAGGLE), "benchmarks", "auth", "-y", "--env-file", str(ENV_FILE)],
                       check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        os.chmod(ENV_FILE, 0o600)
        env = _read_env()
    return env


def _base(env: dict[str, str]) -> str:
    b = env["MODEL_PROXY_URL"].rstrip("/")
    for suf in ("/openapi", "/genai"):
        if b.endswith(suf):
            b = b[: -len(suf)]
    return b + "/openapi"


def request(path: str, payload: dict | None = None, timeout: float = 180.0) -> tuple[int, dict | str]:
    env = refresh()
    url = _base(env) + path
    data = None if payload is None else json.dumps(payload).encode()
    req = urllib.request.Request(url, data=data, method="GET" if payload is None else "POST")
    req.add_header("Authorization", "Bearer " + env["MODEL_PROXY_API_KEY"])
    req.add_header("Content-Type", "application/json")
    req.add_header("User-Agent", UA)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            body = r.read().decode("utf-8", "replace")
            code = r.status
    except urllib.error.HTTPError as e:
        body = e.read().decode("utf-8", "replace")
        code = e.code
    except Exception as e:  # 네트워크 오류
        return -1, f"{type(e).__name__}: {e}"
    try:
        return code, json.loads(body)
    except json.JSONDecodeError:
        return code, body[:2000]


def list_models() -> tuple[int, dict | str]:
    return request("/models")


def chat(model: str, messages: list[dict], **kw) -> tuple[int, dict | str, float]:
    t0 = time.time()
    code, body = request("/chat/completions", {"model": model, "messages": messages, **kw})
    return code, body, time.time() - t0
