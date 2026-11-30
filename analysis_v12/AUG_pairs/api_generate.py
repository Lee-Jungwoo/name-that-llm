"""S5 v12: 무료 외부 API 생성기 (NVIDIA NIM, AIHubMix, Google AI Studio, Alibaba DashScope).

보안·규칙:
- 키 파일은 out/aug_pairs/secrets/<서비스>.env 에서만 읽으며, 키 값을 절대 출력·로그·커밋하지 않음.
- train.csv 지문·프롬프트 절대 전송 금지(오직 data/aug_pairs/pilot_prompts_v12/*.parquet 공개 프롬프트만).
- User-Agent는 일반 이름(generic-research-client/0.1), 개인 정보 미포함.
- 무료 한도 안전 마진 + 과금/할당량 오류(402/403/quota) 시 즉시 중단.
- DashScope는 콘솔 "Free Quota Only" 스위치 확인 플래그(--confirm-free-quota-only) 없이는 실행 거부.
- JSONL 체크포인트로 재개 가능, 기존 출력 파일 덮어쓰기 금지.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import re
import sys
import threading
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
SECRETS_DIR = ROOT / "out/aug_pairs/secrets"
RUNS_DIR = ROOT / "out/aug_pairs/gen_runs"
DATA_DIR = ROOT / "data/aug_pairs"
USER_AGENT = "generic-research-client/0.1"

END_PUNCT_RE = re.compile(r'[.!?]["”’\')\]]*\s*$')
BOLD_WRAP_RE = re.compile(r"^\*\*(.+)\*\*$", re.S)
MARKDOWN_RE = re.compile(r"(^|\n)\s*(#{1,6}\s|[-*+]\s|\d+\.\s|```)")
REFUSAL_RE = re.compile(r"\b(I cannot|I can't|I'm sorry|As an AI|I am unable to)\b", re.I)

PROVIDERS = {
    "nvidia_nim": {
        "env_file": "nvidia_nim.env",
        "env_var": "NVIDIA_API_KEY",
        "kind": "openai",
        "url": "https://integrate.api.nvidia.com/v1/chat/completions",
        "default_rpm": 30.0,
        "max_rpd": 2000,
        "allowed_models": {
            "z-ai/glm-5.3-flash": "glm-5.3-flash",
        },
    },
    "aihubmix": {
        "env_file": "aihubmix.env",
        "env_var": "AIHUBMIX_API_KEY",
        "kind": "openai",
        "url": "https://aihubmix.com/v1/chat/completions",
        "default_rpm": 4.0,
        "max_rpd": 95,
        "allowed_models": {
            "coding-glm-5.3-free": "glm-5.3",
            "coding-glm-5.3-flash-free": "glm-5.3-flash",
            "coding-kimi-k3-free": "kimi-k3",
        },
    },
    "google_ai_studio": {
        "env_file": "google_ai_studio.env",
        "env_var": "GEMINI_API_KEY",
        "kind": "gemini",
        "url_tpl": "https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent",
        "default_rpm": 4.0,
        "max_rpd": 400,
        "allowed_models": {
            "gemini-3.8-flash": "gemini-3.8-flash",
            "gemini-3.6-flash": "gemini-3.6-flash",
        },
    },
    "dashscope": {
        "env_file": "dashscope.env",
        "env_var": "DASHSCOPE_API_KEY",
        "kind": "openai",
        "url": "https://dashscope-intl.aliyuncs.com/compatible-mode/v1/chat/completions",
        "default_rpm": 20.0,
        "max_rpd": 1500,
        "max_total_tokens": 850_000,  # 1M 무료 한도 대비 안전 상한
        "requires_free_quota_confirm": True,
        "allowed_models": {
            "glm-5.3": "glm-5.3",
            "qwen3.8-max": "qwen3.8-max",
        },
    },
    "orcarouter": {
        "env_file": "orcarouter.env",
        "env_var": "ORCAROUTER_API_KEY",
        "kind": "openai",
        "url": "https://api.orcarouter.ai/v1/chat/completions",
        "default_rpm": 8.0,
        "max_rpd": 48,
        "allowed_models": {
            "z-ai/glm-5.3-flash-free": "glm-5.3-flash",
        },
    },
    "beatapi": {
        "env_file": "beatapi.env",
        "env_var": "BEATAPI_API_KEY",
        "kind": "openai",
        "url": "https://api.beatapi.io/v1/chat/completions",
        "default_rpm": 0.9,
        "max_rpd": 50,
        "allowed_models": {
            "glm-5.3-flash-free": "glm-5.3-flash",
        },
    },
}


def load_key_from_env_file(env_path: Path, var_name: str) -> str:
    if not env_path.is_file() or env_path.stat().st_size == 0:
        raise FileNotFoundError(f"키 파일이 없거나 비어 있습니다: {env_path}")
    val = None
    for raw_line in env_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[len("export "):].strip()
        if "=" not in line:
            continue
        k, v = line.split("=", 1)
        k = k.strip()
        v = v.strip().strip('"').strip("'")
        if k == var_name and v:
            val = v
            break
    if not val:
        raise ValueError(f"{env_path.name}에서 {var_name} 변수를 찾지 못했습니다.")
    return val


def light_cleanup(text: str) -> str:
    s = (text or "").strip()
    m = BOLD_WRAP_RE.match(s)
    if m and "**" not in m.group(1):
        s = m.group(1).strip()
    return s


def check_format(text: str) -> tuple[bool, int, bool]:
    s = (text or "").strip()
    ws = len(s.split())
    ok = (
        (36 <= ws <= 275)
        and ("\n" not in s)
        and (not MARKDOWN_RE.search(s))
        and (not REFUSAL_RE.search(s))
        and bool(END_PUNCT_RE.search(s))
    )
    return ok, ws, ("—" in s)


def call_openai_compat(
    url: str,
    api_key: str,
    model_id: str,
    user_message: str,
    temperature: float | None,
    top_p: float | None,
    max_tokens: int,
    reasoning_effort: str | None,
    extra_body: dict | None,
    timeout_s: int = 120,
) -> dict:
    payload: dict = {
        "model": model_id,
        "messages": [{"role": "user", "content": user_message}],
        "max_tokens": max_tokens,
    }
    if temperature is not None:
        payload["temperature"] = temperature
    if top_p is not None:
        payload["top_p"] = top_p
    if reasoning_effort:
        payload["reasoning_effort"] = reasoning_effort
    if extra_body:
        payload.update(extra_body)

    body = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=body,
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {api_key}",
            "User-Agent": USER_AGENT,
        },
        method="POST",
    )
    t0 = time.time()
    try:
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            code = resp.status
            raw = resp.read().decode("utf-8", "replace")
            dt = time.time() - t0
            data = json.loads(raw)
    except urllib.error.HTTPError as e:
        dt = time.time() - t0
        err_txt = ""
        try:
            err_txt = e.read().decode("utf-8", "replace")[:400]
        except Exception:
            pass
        return {"ok": False, "http_code": e.code, "error_msg": err_txt, "latency_s": round(dt, 3)}
    except Exception as e:
        dt = time.time() - t0
        return {"ok": False, "http_code": 0, "error_msg": type(e).__name__ + ": " + str(e)[:300], "latency_s": round(dt, 3)}

    choice = (data.get("choices") or [{}])[0]
    msg = choice.get("message") or {}
    content = msg.get("content") or ""
    reasoning_content = msg.get("reasoning_content") or msg.get("reasoning") or ""
    usage = data.get("usage") or {}
    comp_details = usage.get("completion_tokens_details") or {}
    return {
        "ok": True,
        "http_code": code,
        "served_model": data.get("model") or "",
        "finish_reason": choice.get("finish_reason") or "",
        "text": content,
        "has_reasoning_trace": bool(reasoning_content),
        "prompt_tokens": int(usage.get("prompt_tokens") or 0),
        "completion_tokens": int(usage.get("completion_tokens") or 0),
        "reasoning_tokens": int(comp_details.get("reasoning_tokens") or usage.get("reasoning_tokens") or 0),
        "total_tokens": int(usage.get("total_tokens") or 0),
        "latency_s": round(dt, 3),
    }


def call_gemini_rest(
    url_tpl: str,
    api_key: str,
    model_id: str,
    user_message: str,
    temperature: float | None,
    top_p: float | None,
    max_tokens: int,
    thinking_budget: int | None,
    timeout_s: int = 120,
) -> dict:
    url = url_tpl.format(model=model_id)
    gen_cfg: dict = {"maxOutputTokens": max_tokens}
    if temperature is not None:
        gen_cfg["temperature"] = temperature
    if top_p is not None:
        gen_cfg["topP"] = top_p
    if thinking_budget is not None:
        gen_cfg["thinkingConfig"] = {"thinkingBudget": thinking_budget}
    payload = {
        "contents": [{"role": "user", "parts": [{"text": user_message}]}],
        "generationConfig": gen_cfg,
    }
    body = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=body,
        headers={
            "Content-Type": "application/json",
            "x-goog-api-key": api_key,
            "User-Agent": USER_AGENT,
        },
        method="POST",
    )
    t0 = time.time()
    try:
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            code = resp.status
            raw = resp.read().decode("utf-8", "replace")
            dt = time.time() - t0
            data = json.loads(raw)
    except urllib.error.HTTPError as e:
        dt = time.time() - t0
        err_txt = ""
        try:
            err_txt = e.read().decode("utf-8", "replace")[:400]
        except Exception:
            pass
        return {"ok": False, "http_code": e.code, "error_msg": err_txt, "latency_s": round(dt, 3)}
    except Exception as e:
        dt = time.time() - t0
        return {"ok": False, "http_code": 0, "error_msg": type(e).__name__ + ": " + str(e)[:300], "latency_s": round(dt, 3)}

    cands = data.get("candidates") or [{}]
    c0 = cands[0]
    parts = (c0.get("content") or {}).get("parts") or []
    # thought=True 파트는 제외하고 본문 텍스트만 합침
    text_parts = [p.get("text", "") for p in parts if not p.get("thought")]
    content = "".join(text_parts)
    usage = data.get("usageMetadata") or {}
    return {
        "ok": True,
        "http_code": code,
        "served_model": data.get("modelVersion") or "",
        "finish_reason": c0.get("finishReason") or "",
        "text": content,
        "has_reasoning_trace": any(p.get("thought") for p in parts),
        "prompt_tokens": int(usage.get("promptTokenCount") or 0),
        "completion_tokens": int(usage.get("candidatesTokenCount") or 0),
        "reasoning_tokens": int(usage.get("thoughtsTokenCount") or 0),
        "total_tokens": int(usage.get("totalTokenCount") or 0),
        "latency_s": round(dt, 3),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--provider", required=True, choices=list(PROVIDERS.keys()))
    ap.add_argument("--model", required=True, help="제공사 모델 ID (예: z-ai/glm-5.3-flash)")
    ap.add_argument("--prompts", required=True, help="프롬프트 parquet 경로")
    ap.add_argument("--run-name", required=True, help="고유 실행 이름 (기존 파일 덮어쓰기 방지)")
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--limit", type=int, default=50)
    ap.add_argument("--temperature", type=float, default=None)
    ap.add_argument("--top-p", type=float, default=None)
    ap.add_argument("--max-tokens", type=int, default=4096)
    ap.add_argument("--reasoning-effort", type=str, default=None)
    ap.add_argument("--thinking-budget", type=int, default=None, help="Gemini thinkingBudget (예: 0)")
    ap.add_argument("--enable-thinking", type=str, default=None, choices=["true", "false"], help="OpenAI 호환 extra_body enable_thinking")
    ap.add_argument("--rpm", type=float, default=None)
    ap.add_argument("--workers", type=int, default=1, help="동시 요청 스레드 수 (RPM 한도 안에서 대기 시간 단축)")
    ap.add_argument("--timeout", type=int, default=240, help="요청당 소켓 타임아웃(초)")
    ap.add_argument("--max-retries", type=int, default=3)
    ap.add_argument("--confirm-free-quota-only", action="store_true", help="DashScope Free Quota Only 콘솔 설정 확인")
    ap.add_argument("--resume", action="store_true", help="기존 jsonl 실행 이어서 진행")
    args = ap.parse_args()

    pcfg = PROVIDERS[args.provider]
    if args.model not in pcfg["allowed_models"]:
        sys.exit(f"허용되지 않은 모델입니다: {args.model} (허용: {list(pcfg['allowed_models'].keys())})")
    if pcfg.get("requires_free_quota_confirm") and not args.confirm_free_quota_only:
        sys.exit("DashScope는 자동 과금 방지를 위해 콘솔 'Free Quota Only' 확인 후 --confirm-free-quota-only를 넘겨야 합니다.")

    comp_label = pcfg["allowed_models"][args.model]
    api_key = load_key_from_env_file(SECRETS_DIR / pcfg["env_file"], pcfg["env_var"])

    RUNS_DIR.mkdir(parents=True, exist_ok=True)
    jsonl_path = RUNS_DIR / f"{args.run_name}.jsonl"
    out_pq_dir = DATA_DIR / f"gen_{comp_label.replace('.', '_')}"
    out_pq_dir.mkdir(parents=True, exist_ok=True)
    pq_path = out_pq_dir / f"{args.run_name}.parquet"

    if not args.resume and (jsonl_path.exists() or pq_path.exists()):
        sys.exit(f"기존 파일 덮어쓰기 금지: {jsonl_path} 또는 {pq_path} 이미 존재 (--resume 또는 새 --run-name 사용)")

    done_pids: set[str] = set()
    cum_tokens = 0
    if args.resume and jsonl_path.exists():
        for line in jsonl_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            rec = json.loads(line)
            if rec.get("status") == "ok":
                done_pids.add(rec["prompt_canon"])
            cum_tokens += int(rec.get("total_tokens") or 0)

    df_p = pd.read_parquet(args.prompts).iloc[args.start:args.start + args.limit].reset_index(drop=True)
    rpm = args.rpm if args.rpm is not None else pcfg["default_rpm"]
    min_interval = 60.0 / max(rpm, 0.1)
    max_rpd = pcfg["max_rpd"]
    max_tot_tok = pcfg.get("max_total_tokens")

    extra_body = None
    if args.enable_thinking is not None:
        extra_body = {"chat_template_kwargs": {"enable_thinking": args.enable_thinking == "true"}}

    print(
        f"=== S5 API 생성 시작 === provider={args.provider}, model={args.model} ({comp_label}), "
        f"run={args.run_name}, prompts={len(df_p)} (already_ok={len(done_pids)}), "
        f"temp={args.temperature}, top_p={args.top_p}, reasoning={args.reasoning_effort}, "
        f"thinking_budget={args.thinking_budget}, rpm={rpm}, workers={args.workers}, timeout={args.timeout}s",
        flush=True,
    )

    state = {
        "n_req": 0,
        "n_ok": 0,
        "n_fmt_ok": 0,
        "n_em": 0,
        "n_err": 0,
        "consecutive_hard_err": 0,
        "cum_tokens": cum_tokens,
        "stop": False,
        "last_call_t": 0.0,
    }
    rate_lock = threading.Lock()
    write_lock = threading.Lock()

    def acquire_slot() -> bool:
        with rate_lock:
            if state["stop"]:
                return False
            if state["n_req"] >= max_rpd:
                print(f"[중단] 일 안전 한도 도달 ({state['n_req']}/{max_rpd})", flush=True)
                state["stop"] = True
                return False
            if max_tot_tok and state["cum_tokens"] >= max_tot_tok:
                print(f"[중단] 누적 토큰 안전 상한 도달 ({state['cum_tokens']:,}/{max_tot_tok:,})", flush=True)
                state["stop"] = True
                return False
            now = time.time()
            wait = min_interval - (now - state["last_call_t"])
            if wait > 0:
                time.sleep(wait)
            state["last_call_t"] = time.time()
            state["n_req"] += 1
            return True

    def process_row(row_dict: dict, fout):
        pid = str(row_dict["prompt_canon"])
        if pid in done_pids or state["stop"]:
            return
        res = None
        hard_stop = False
        for attempt in range(args.max_retries + 1):
            if not acquire_slot():
                return
            if pcfg["kind"] == "openai":
                res = call_openai_compat(
                    pcfg["url"], api_key, args.model, str(row_dict["user_message"]),
                    args.temperature, args.top_p, args.max_tokens,
                    args.reasoning_effort, extra_body, timeout_s=args.timeout,
                )
            else:
                res = call_gemini_rest(
                    pcfg["url_tpl"], api_key, args.model, str(row_dict["user_message"]),
                    args.temperature, args.top_p, args.max_tokens, args.thinking_budget,
                    timeout_s=args.timeout,
                )
            if res["ok"]:
                break
            code = int(res.get("http_code") or 0)
            err_low = str(res.get("error_msg") or "").lower()
            if code in (401, 402, 403) or any(k in err_low for k in ("insufficient", "quota", "billing", "balance", "payment", "credit")):
                print(f"[즉시 중단] 인증/할당량/과금 오류 HTTP {code}: {res.get('error_msg', '')[:200]}", flush=True)
                hard_stop = True
                break
            if code in (429, 500, 502, 503, 504, 0) and attempt < args.max_retries:
                backoff = min(60.0, 5.0 * (2 ** attempt))
                print(f"  [재시도 {attempt+1}/{args.max_retries}] pid={pid} HTTP {code}, {backoff:.0f}s 대기", flush=True)
                time.sleep(backoff)
                continue
            break

        ts = datetime.now(timezone.utc).isoformat()
        with write_lock:
            if res and res["ok"]:
                txt = light_cleanup(res["text"])
                txt_low = txt.lower()
                if "have not been recharged" in txt_low or "aihubmix.com/topup" in txt_low or "increase the free quota after recharging" in txt_low:
                    print(f"[즉시 중단] 미충전 계정 무료 체험 한도 도달 (HTTP 200 메시지): {txt[:200]}", flush=True)
                    state["consecutive_hard_err"] = 999
                    state["stop"] = True
                    status = "quota_wall"
                    fmt_ok, n_words, has_em = False, len(txt.split()), False
                else:
                    fmt_ok, n_words, has_em = check_format(txt)
                    if not txt:
                        status = "empty"
                    elif REFUSAL_RE.search(txt):
                        status = "refusal"
                    else:
                        status = "ok"
                        state["n_ok"] += 1
                        if fmt_ok:
                            state["n_fmt_ok"] += 1
                        if has_em:
                            state["n_em"] += 1
                    state["consecutive_hard_err"] = 0
                state["cum_tokens"] += int(res.get("total_tokens") or 0)
                rec = {
                    "id": f"{args.run_name}_{pid}",
                    "prompt_canon": pid,
                    "base_prompt": str(row_dict["base_prompt"]),
                    "target_words": int(row_dict["target_words"]),
                    "user_message": str(row_dict["user_message"]),
                    "model": comp_label,
                    "requested_model": args.model,
                    "served_model": res.get("served_model", ""),
                    "provider": args.provider,
                    "temperature": args.temperature,
                    "top_p": args.top_p,
                    "reasoning_setting": args.reasoning_effort or (f"budget={args.thinking_budget}" if args.thinking_budget is not None else (f"thinking={args.enable_thinking}" if args.enable_thinking else "default")),
                    "status": status,
                    "http_code": res["http_code"],
                    "finish_reason": res.get("finish_reason", ""),
                    "text": txt,
                    "n_words": n_words,
                    "format_ok": fmt_ok,
                    "has_em_dash": has_em,
                    "has_reasoning_trace": bool(res.get("has_reasoning_trace")),
                    "prompt_tokens": res["prompt_tokens"],
                    "completion_tokens": res["completion_tokens"],
                    "reasoning_tokens": res["reasoning_tokens"],
                    "total_tokens": res["total_tokens"],
                    "latency_s": res["latency_s"],
                    "timestamp_utc": ts,
                    "error_msg": "",
                }
            else:
                state["n_err"] += 1
                state["consecutive_hard_err"] = 999 if hard_stop else (state["consecutive_hard_err"] + 1)
                rec = {
                    "id": f"{args.run_name}_{pid}",
                    "prompt_canon": pid,
                    "base_prompt": str(row_dict["base_prompt"]),
                    "target_words": int(row_dict["target_words"]),
                    "user_message": str(row_dict["user_message"]),
                    "model": comp_label,
                    "requested_model": args.model,
                    "served_model": "",
                    "provider": args.provider,
                    "temperature": args.temperature,
                    "top_p": args.top_p,
                    "reasoning_setting": args.reasoning_effort or "default",
                    "status": "http_error",
                    "http_code": int((res or {}).get("http_code") or 0),
                    "finish_reason": "",
                    "text": "",
                    "n_words": 0,
                    "format_ok": False,
                    "has_em_dash": False,
                    "has_reasoning_trace": False,
                    "prompt_tokens": 0,
                    "completion_tokens": 0,
                    "reasoning_tokens": 0,
                    "total_tokens": 0,
                    "latency_s": float((res or {}).get("latency_s") or 0.0),
                    "timestamp_utc": ts,
                    "error_msg": str((res or {}).get("error_msg") or "")[:300],
                }
            fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
            fout.flush()

            done_cnt = state["n_ok"] + state["n_err"]
            if done_cnt % 10 == 0 or state["consecutive_hard_err"] >= 5:
                print(
                    f"  진행: ok={state['n_ok']}, fmt_ok={state['n_fmt_ok']}, em={state['n_em']}, err={state['n_err']}, "
                    f"reqs={state['n_req']}, tokens={state['cum_tokens']:,}, last_served={rec['served_model']}",
                    flush=True,
                )
            if state["consecutive_hard_err"] >= 5 and not state["stop"]:
                print("[중단] 연속 오류 5회 이상 또는 할당량/과금 오류로 안전 중단", flush=True)
                state["stop"] = True

    rows_todo = [r.to_dict() for _, r in df_p.iterrows() if str(r["prompt_canon"]) not in done_pids]
    with jsonl_path.open("a", encoding="utf-8") as fout:
        if args.workers <= 1:
            for r in rows_todo:
                if state["stop"]:
                    break
                process_row(r, fout)
        else:
            with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as ex:
                futs = [ex.submit(process_row, r, fout) for r in rows_todo]
                for f in concurrent.futures.as_completed(futs):
                    f.result()

    # Parquet 내보내기 (재개 시 실패 후 재시도 성공 행이 우선되도록 prompt_canon 중복 정리)
    rows = [json.loads(l) for l in jsonl_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    if rows:
        df_out = pd.DataFrame(rows)
        df_out["_pri"] = (df_out["status"] == "ok").astype(int)
        df_out = df_out.sort_values("_pri").drop_duplicates("prompt_canon", keep="last").drop(columns=["_pri"]).reset_index(drop=True)
        df_out.to_parquet(pq_path, index=False)
        ok_df = df_out[df_out["status"] == "ok"]
        print(
            f"\n=== 생성 종료 === total={len(df_out)}, ok={len(ok_df)}, "
            f"format_ok={int(ok_df['format_ok'].sum())}, em_rate={ok_df['has_em_dash'].mean() if len(ok_df) else 0:.3f}, "
            f"served_models={ok_df['served_model'].value_counts().to_dict() if len(ok_df) else {}}, "
            f"parquet={pq_path}",
            flush=True,
        )


if __name__ == "__main__":
    main()
