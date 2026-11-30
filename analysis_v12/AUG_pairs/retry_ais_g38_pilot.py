"""S5 v12: Google AI Studio gemini-3.8-flash 10분 간격 재시도 + 설정 비교 파일럿 러너.

동작:
1. 10분 간격으로 gemini-3.8-flash(default) 1건 헬스체크 (최대 12회 = 2시간, 무료 한도 안전).
2. HTTP 200 응답이 확인되면 즉시:
   - gemini-3.7-flash 1건 modelVersion 리라우팅 진위 확인(out/aug_pairs/ais_g37_route_check.json)
   - gemini-3.8-flash default(프롬프트 20개, max_tokens=8192, rpm=3) 생성
   - gemini-3.8-flash thinkingBudget=0(동일 프롬프트 20개, max_tokens=8192, rpm=3) 생성
3. 429 일일 한도/할당량 소진 시 즉시 종료. 키 값은 절대 출력하지 않음.
"""
from __future__ import annotations

import json
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from analysis_v12.AUG_pairs.api_generate import call_gemini_rest, load_key_from_env_file  # noqa: E402

SECRETS = ROOT / "out/aug_pairs/secrets/google_ai_studio.env"
PROMPTS = ROOT / "data/aug_pairs/pilot_prompts_v12/prompts_gemini38_with_37.parquet"
ROUTE_JSON = ROOT / "out/aug_pairs/ais_g37_route_check.json"
URL_TPL = "https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"


def probe_once(key: str, model: str, tb: int | None = None) -> dict:
    return call_gemini_rest(
        URL_TPL, key, model,
        "Explain why shadows lengthen in late afternoon. Write a single paragraph of about 70 words, with no title or headings.",
        temperature=None, top_p=None, max_tokens=2048, thinking_budget=tb, timeout_s=45,
    )


def main():
    key = load_key_from_env_file(SECRETS, "GEMINI_API_KEY")
    max_checks = 12
    interval_s = 600
    print(f"=== AI Studio gemini-3.8-flash 10분 간격 재시도 감시 시작 ({datetime.now(timezone.utc).isoformat()}) ===", flush=True)

    ready = False
    for i in range(1, max_checks + 1):
        res = probe_once(key, "gemini-3.8-flash", tb=None)
        ts = datetime.now(timezone.utc).isoformat()
        if res["ok"]:
            print(f"[{i}/{max_checks} {ts}] OK! served={res.get('served_model')} lat={res.get('latency_s')}s tok={res.get('total_tokens')}", flush=True)
            ready = True
            break
        code = int(res.get("http_code") or 0)
        err = str(res.get("error_msg") or "")[:180]
        print(f"[{i}/{max_checks} {ts}] 아직 불가 HTTP {code}: {err}", flush=True)
        if code in (401, 403):
            print("[중단] 인증 오류", flush=True)
            return
        if i < max_checks:
            time.sleep(interval_s)

    if not ready:
        print("=== 12회(2시간) 재시도 동안 503 지속 -> 종료 ===", flush=True)
        return

    # 1) gemini-3.7-flash 리라우팅 여부 1건 실측 확인
    r37 = probe_once(key, "gemini-3.7-flash", tb=None)
    ROUTE_JSON.parent.mkdir(parents=True, exist_ok=True)
    ROUTE_JSON.write_text(json.dumps({
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "requested_model": "gemini-3.7-flash",
        "ok": r37.get("ok"),
        "http_code": r37.get("http_code"),
        "served_model": r37.get("served_model"),
        "finish_reason": r37.get("finish_reason"),
        "reasoning_tokens": r37.get("reasoning_tokens"),
        "error_msg": str(r37.get("error_msg") or "")[:250],
    }, ensure_ascii=False, indent=2))
    print(f"  gemini-3.7-flash 1건 실측: ok={r37.get('ok')} served={r37.get('served_model')} http={r37.get('http_code')}", flush=True)

    # 2) gemini-3.8-flash 설정 비교 파일럿: default 20개 vs thinkingBudget=0 20개 (동일 프롬프트 0..19)
    py = str(ROOT / ".venv/bin/python")
    gen = str(ROOT / "analysis_v12/AUG_pairs/api_generate.py")
    cmds = [
        [py, "-I", gen, "--provider", "google_ai_studio", "--model", "gemini-3.8-flash",
         "--prompts", str(PROMPTS), "--run-name", "pilot_ais_g38_default_n20",
         "--start", "0", "--limit", "20", "--max-tokens", "8192", "--rpm", "3", "--resume"],
        [py, "-I", gen, "--provider", "google_ai_studio", "--model", "gemini-3.8-flash",
         "--prompts", str(PROMPTS), "--run-name", "pilot_ais_g38_tb0_n20",
         "--start", "0", "--limit", "20", "--max-tokens", "8192", "--thinking-budget", "0", "--rpm", "3", "--resume"],
    ]
    for cmd in cmds:
        print(">>> 실행:", " ".join(cmd), flush=True)
        rc = subprocess.run(cmd, cwd=str(ROOT)).returncode
        print(f"<<< 종료 rc={rc}", flush=True)
    print("== S5_AIS_G38_RETRY_DONE ==", flush=True)


if __name__ == "__main__":
    main()
