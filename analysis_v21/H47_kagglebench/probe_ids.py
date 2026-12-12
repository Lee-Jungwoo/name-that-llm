"""v21-H47: 대회 라벨 모델 id 후보를 Kaggle Model Proxy(OpenAI 호환)에 1토큰 요청으로 확인. 없는 id는 404(비용 0)."""
import sys, json, time
sys.path.insert(0, 'analysis_v21/H47_kagglebench')
import kb_api
C = {
 'gemini-3.1-pro-preview': ['google/gemini-3.1-pro-preview'],
 'gemini-3.6-flash': ['google/gemini-3.6-flash'],
 'gemini-3.7-flash': ['google/gemini-3.7-flash', 'google/gemini-3.7-flash-preview'],
 'gemini-3.8-flash': ['google/gemini-3.8-flash', 'google/gemini-3.8-flash-preview'],
 'gpt-5.5': ['openai/gpt-5.5', 'openai/gpt-5.5-2026-04-23'],
 'gpt-5.6-luna': ['openai/gpt-5.6-luna'],
 'gpt-5.6-sol': ['openai/gpt-5.6-sol'],
 'gpt-5.6-terra': ['openai/gpt-5.6-terra'],
 'gpt-6-astra': ['openai/gpt-6-astra'],
 'glm-5.3': ['zai/glm-5.3', 'zai-org/glm-5.3', 'z-ai/glm-5.3', 'zhipu/glm-5.3', 'thudm/glm-5.3'],
 'glm-5.3-flash': ['zai/glm-5.3-flash', 'zai-org/glm-5.3-flash', 'z-ai/glm-5.3-flash'],
 'kimi-k3': ['moonshotai/kimi-k3', 'moonshot/kimi-k3', 'moonshotai/kimi-k3.1-pro'],
 'qwen3.8-max': ['qwen/qwen3.8-max', 'alibaba/qwen3.8-max'],
 'claude-opus-4-6': ['anthropic/claude-opus-4-6@default'],
 'claude-opus-4-8': ['anthropic/claude-opus-4-8@default'],
 'claude-opus-5': ['anthropic/claude-opus-5@default'],
 'claude-sonnet-5': ['anthropic/claude-sonnet-5@default'],
 'claude-fable-5': ['anthropic/claude-fable-5@default'],
}
tot = 0
for lab, ids in C.items():
    for m in ids:
        st, js = kb_api.chat(m, [{'role': 'user', 'content': 'Reply with the single word: ok'}], max_tokens=16)
        if st == 200:
            u = js.get('usage', {}); c = u.get('cost', {})
            n = (c.get('input_tokens_cost_nanodollars') or 0) + (c.get('output_tokens_cost_nanodollars') or 0); tot += n
            print(f'{lab:24s} {m:40s} 200 OK cost_nd={n} model_echo={js.get("model")}', flush=True)
        else:
            t = js.get('error_text', '')
            try: t = json.loads(t).get('message', t)
            except Exception: pass
            print(f'{lab:24s} {m:40s} {st} {t[:120]}', flush=True)
        time.sleep(0.3)
print('total_cost_usd', tot / 1e9)
