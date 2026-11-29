"""대회 18개 모델이 Kaggle Model Proxy에 있는지 이름 후보로 확인한다.

없는 이름은 404(비용 0)로 돌아온다. 있는 이름에는 "OK" 한 단어만 시킨다.
결과: out/aug_pairs/probe_models.json (응답 모델명, 비용, 상태).
"""
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import mp_client as m  # noqa: E402

LABELS = {
    "claude-fable-5": ["anthropic/claude-fable-5@default", "anthropic/claude-fable-5"],
    "claude-opus-4-6": ["anthropic/claude-opus-4-6@default", "anthropic/claude-opus-4-6"],
    "claude-opus-4-8": ["anthropic/claude-opus-4-8@default", "anthropic/claude-opus-4-8"],
    "claude-opus-5": ["anthropic/claude-opus-5@default", "anthropic/claude-opus-5"],
    "claude-sonnet-5": ["anthropic/claude-sonnet-5@default"],
    "gemini-3.1-pro-preview": ["google/gemini-3.1-pro-preview", "google/gemini-3.1-pro"],
    "gemini-3.6-flash": ["google/gemini-3.6-flash", "google/gemini-3.6-flash-preview"],
    "gemini-3.7-flash": ["google/gemini-3.7-flash", "google/gemini-3.7-flash-preview"],
    "gemini-3.8-flash": ["google/gemini-3.8-flash", "google/gemini-3.8-flash-preview"],
    "gpt-5.5": ["openai/gpt-5.5", "openai/gpt-5.5-2026-04-23"],
    "gpt-5.6-luna": ["openai/gpt-5.6-luna"],
    "gpt-5.6-sol": ["openai/gpt-5.6-sol"],
    "gpt-5.6-terra": ["openai/gpt-5.6-terra"],
    "gpt-6-astra": ["openai/gpt-6-astra"],
    "qwen3.8-max": ["qwen/qwen3.8-max", "qwen/qwen3.8-max-preview"],
    "glm-5.3": ["zai/glm-5.3", "zai-org/glm-5.3", "z-ai/glm-5.3", "thudm/glm-5.3"],
    "glm-5.3-flash": ["zai/glm-5.3-flash", "zai-org/glm-5.3-flash", "z-ai/glm-5.3-flash"],
    "kimi-k3": ["moonshotai/kimi-k3", "moonshot/kimi-k3", "moonshotai/kimi-k3-instruct"],
}

out = []
for label, cands in LABELS.items():
    for mod in cands:
        code, body, t = m.chat(mod, [{"role": "user", "content": "Reply with the single word OK."}])
        rec = {"label": label, "model_id": mod, "http": code, "sec": round(t, 2)}
        if code == 200 and isinstance(body, dict):
            rec["served_model"] = body.get("model")
            rec["content"] = body["choices"][0]["message"].get("content")
            u = body.get("usage", {})
            c = u.get("cost", {})
            rec["cost_usd"] = (c.get("input_tokens_cost_nanodollars", 0) + c.get("output_tokens_cost_nanodollars", 0)) / 1e9
            rec["completion_tokens"] = u.get("completion_tokens")
        else:
            rec["error"] = (body.get("message") if isinstance(body, dict) else str(body))[:300]
        out.append(rec)
        print(json.dumps(rec, ensure_ascii=False), flush=True)
        time.sleep(1.0)
        if code == 200:
            break

p = Path(m.ROOT) / "out/aug_pairs/probe_models.json"
p.write_text(json.dumps(out, ensure_ascii=False, indent=1))
print("saved", p)
