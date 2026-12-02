"""S5 v14: 기존 무료 API 키 3종(NVIDIA NIM, Google AI Studio, AIHubMix) 실시간 상태 스모크 점검.
키 내용은 절대 출력하지 않는다. train 지문은 절대 보내지 않는다(일반 프롬프트 1건만).
"""
from __future__ import annotations

import json
import time
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SECRETS = ROOT / "out/aug_pairs/secrets"
UA = "generic-research-client/0.1"


def load_env(path: Path, var: str) -> str:
    for line in path.read_text(encoding="utf-8").splitlines():
        s = line.strip()
        if s.startswith("export "):
            s = s[7:].strip()
        if "=" in s:
            k, v = s.split("=", 1)
            if k.strip() == var:
                return v.strip().strip("'\"")
    raise ValueError(f"{var} not found in {path.name}")


def main():
    msg = (
        "Explain why rivers meander across flat floodplains.\n\n"
        "Write a single paragraph of about 70 words, with no title or headings."
    )

    # 1. NVIDIA NIM z-ai/glm-5.3-flash
    nim_key = load_env(SECRETS / "nvidia_nim.env", "NVIDIA_API_KEY")
    t0 = time.time()
    try:
        req = urllib.request.Request(
            "https://integrate.api.nvidia.com/v1/chat/completions",
            data=json.dumps(
                {
                    "model": "z-ai/glm-5.3-flash",
                    "messages": [{"role": "user", "content": msg}],
                    "temperature": 1.0,
                    "top_p": 0.95,
                    "max_tokens": 4096,
                }
            ).encode(),
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {nim_key}",
                "User-Agent": UA,
            },
        )
        with urllib.request.urlopen(req, timeout=120) as r:
            d = json.loads(r.read().decode())
        c = d["choices"][0]["message"].get("content", "")
        print(
            f"NIM z-ai/glm-5.3-flash: 200 OK ({time.time()-t0:.1f}s) "
            f"served={d.get('model')} words={len(c.split())} em={'—' in c} usage={d.get('usage')}",
            flush=True,
        )
    except urllib.error.HTTPError as e:
        print(f"NIM z-ai/glm-5.3-flash: HTTP {e.code} ({time.time()-t0:.1f}s) {e.read().decode()[:250]}", flush=True)
    except Exception as e:
        print(f"NIM z-ai/glm-5.3-flash: ERR ({time.time()-t0:.1f}s) {e}", flush=True)

    # 2. Google AI Studio gemini-3.8-flash and gemini-3.7-flash
    g_key = load_env(SECRETS / "google_ai_studio.env", "GEMINI_API_KEY")
    for gm in ["gemini-3.8-flash", "gemini-3.7-flash"]:
        t0 = time.time()
        try:
            req = urllib.request.Request(
                f"https://generativelanguage.googleapis.com/v1beta/models/{gm}:generateContent",
                data=json.dumps(
                    {
                        "contents": [{"role": "user", "parts": [{"text": msg}]}],
                        "generationConfig": {"maxOutputTokens": 2048},
                    }
                ).encode(),
                headers={
                    "Content-Type": "application/json",
                    "x-goog-api-key": g_key,
                    "User-Agent": UA,
                },
            )
            with urllib.request.urlopen(req, timeout=60) as r:
                d = json.loads(r.read().decode())
            parts = d.get("candidates", [{}])[0].get("content", {}).get("parts", [])
            txt = "".join(p.get("text", "") for p in parts if not p.get("thought"))
            print(
                f"AI Studio {gm}: 200 OK ({time.time()-t0:.1f}s) "
                f"modelVersion={d.get('modelVersion')} words={len(txt.split())} em={'—' in txt} usage={d.get('usageMetadata')}",
                flush=True,
            )
        except urllib.error.HTTPError as e:
            print(f"AI Studio {gm}: HTTP {e.code} ({time.time()-t0:.1f}s) {e.read().decode()[:250]}", flush=True)
        except Exception as e:
            print(f"AI Studio {gm}: ERR ({time.time()-t0:.1f}s) {e}", flush=True)

    # 3. AIHubMix coding-glm-5.3-free, coding-glm-5.3-flash-free, coding-kimi-k3-free
    ahm_key = load_env(SECRETS / "aihubmix.env", "AIHUBMIX_API_KEY")
    for am in ["coding-glm-5.3-free", "coding-kimi-k3-free"]:
        t0 = time.time()
        try:
            req = urllib.request.Request(
                "https://aihubmix.com/v1/chat/completions",
                data=json.dumps(
                    {
                        "model": am,
                        "messages": [{"role": "user", "content": msg}],
                        "max_tokens": 2048,
                    }
                ).encode(),
                headers={
                    "Content-Type": "application/json",
                    "Authorization": f"Bearer {ahm_key}",
                    "User-Agent": UA,
                },
            )
            with urllib.request.urlopen(req, timeout=60) as r:
                d = json.loads(r.read().decode())
            c = d["choices"][0]["message"].get("content", "")
            print(
                f"AIHubMix {am}: 200 OK ({time.time()-t0:.1f}s) "
                f"served={d.get('model')} words={len(c.split())} preview={c[:140]!r}",
                flush=True,
            )
        except urllib.error.HTTPError as e:
            print(f"AIHubMix {am}: HTTP {e.code} ({time.time()-t0:.1f}s) {e.read().decode()[:250]}", flush=True)
        except Exception as e:
            print(f"AIHubMix {am}: ERR ({time.time()-t0:.1f}s) {e}", flush=True)


if __name__ == "__main__":
    main()
