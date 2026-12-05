"""v15-H10 CPU smoke: 노트북 셀 원문(famlm.py가 들어간 셀)을 exec해 작은 무작위 Qwen3·GLM4·GPT-OSS(진짜 토크나이저)로 끝까지 돌립니다.

점검
  S1 끝 표시와 모델 셋의 npz, 행 순서(train → H41 → R7)
  S2 저장 토큰 값 = 지문 하나씩 순전파한 텍스트 토큰 lp (앞 토큰이 여럿인 GLM 포함), 최대 차이 ≤ 1e-4 (fp32)
  S3 h8lib.lm_feats가 26개 특징을 냄, NaN 없음(단어 시작 토큰이 없는 행 제외)
  S4 시간 규칙: STOP_HARD_H를 음수로 두면 행 0개로 저장하고 멈춤 표시, 다음 모델은 '시간 규칙' 또는 계산 (오류 없음)
사용: <venv python> -I analysis_v15/H10_family_lm/smoke_cpu.py <작업 폴더>
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[2]
W = Path(sys.argv[1])
W.mkdir(parents=True, exist_ok=True)
torch.manual_seed(0)
ok = True


def check(name, cond, detail=""):
    global ok
    ok &= bool(cond)
    print(f"{'PASS' if cond else 'FAIL'} {name} {detail}", flush=True)


# ---------------------------------------------------------------- 가짜 입력
inp = W / "input"
(inp / "competitions/name-that-llm").mkdir(parents=True, exist_ok=True)
(inp / "datasets/h41").mkdir(parents=True, exist_ok=True)
(inp / "datasets/r7").mkdir(parents=True, exist_ok=True)
tr = pd.read_csv(ROOT / "data/name-that-llm/train.csv").iloc[:12]
tr.to_csv(inp / "competitions/name-that-llm/train.csv", index=False)
h41 = pd.read_parquet(ROOT / "out/v14/H41/proxy/h41_proxy.parquet").iloc[:5]
r7 = pd.read_parquet(ROOT / "out/v15/R7/proxy/r7_proxy.parquet").iloc[:5]
h41.to_parquet(inp / "datasets/h41/h41_proxy.parquet")
r7.to_parquet(inp / "datasets/r7/r7_proxy.parquet")

# ---------------------------------------------------------------- 작은 모델 (진짜 토크나이저)
from huggingface_hub import snapshot_download  # noqa: E402
from transformers import AutoTokenizer, GptOssConfig, GptOssForCausalLM, Glm4Config, Glm4ForCausalLM, Qwen3Config, Qwen3ForCausalLM  # noqa: E402

man = json.load(open(ROOT / "analysis_v15/H10_family_lm/hf_manifest.json"))
TOKP = ["tokenizer*", "special_tokens_map.json", "vocab.json", "merges.txt", "chat_template.jinja"]
models = {}
for name, rid, Cfg, Cls in (("qwen3_8b", "Qwen/Qwen3-8B-Base", Qwen3Config, Qwen3ForCausalLM), ("glm4_9b", "zai-org/GLM-4-9B-0414", Glm4Config, Glm4ForCausalLM),
                            ("gptoss_20b", "openai/gpt-oss-20b", GptOssConfig, GptOssForCausalLM)):
    d = W / f"m_{name}"
    tdir = snapshot_download(rid, revision=man[rid]["revision"], allow_patterns=TOKP, local_dir=str(W / f"tok_{name}"))
    tok = AutoTokenizer.from_pretrained(tdir)
    V = len(tok)
    kw = dict(vocab_size=V, hidden_size=32, intermediate_size=64, num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2, head_dim=8,
              max_position_embeddings=1024)
    if name == "gptoss_20b":
        kw.update(num_local_experts=4, num_experts_per_tok=2, layer_types=["sliding_attention", "full_attention"], sliding_window=128)
    cfg = Cfg(**kw)
    m = Cls(cfg).eval()
    m.save_pretrained(d)
    tok.save_pretrained(d)
    models[name] = str(d)
    print(f"작은 {name}: {type(m).__name__} 어휘 {V} 파라미터 {sum(p.numel() for p in m.parameters()) / 1e6:.1f}M | 토크나이저 {type(tok).__name__}")

# ---------------------------------------------------------------- 노트북 셀 원문 exec
nb = json.load(open(ROOT / "analysis_v15/H10_family_lm/kernel/ntl-v15-h10-famlm.ipynb"))
code = ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]
G = {"__name__": "__h10_smoke__"}
exec(compile(code[0], "<cell famlm>", "exec"), G)
for s in G["H10"]["MODELS"]:
    s.pop("fallback", None)
    s["dtype"] = "fp32"
G["H10"]["R2_N"] = 4
G["H10"]["BUDGET"] = 1024
work = W / "work"
rep = G["main"](inp=str(inp), work=str(work), smoke_models=models, manifest=G["MANIFEST"])
log_ok = all(not r.get("skip") for r in rep["models"].values())
check("S1 세 모델 모두 계산, npz 셋", log_ok and all((work / f"famlm_{n}.npz").exists() for n in models),
      str({n: (r.get("skip"), r.get("rows_done"), r.get("prefix_how"), r.get("prefix_str")) for n, r in rep["models"].items()}))
ids_exp = np.r_[tr.id.astype(str).values, h41.id.astype(str).values, r7.id.astype(str).values]
check("S1 행 순서 train → H41 → R7", all((np.load(work / f"famlm_{n}.npz")["ids"] == ids_exp).all() for n in models))

# S2: 지문 하나씩 순전파와 같은지
texts = tr.text.astype(str).tolist() + h41.text.astype(str).tolist() + r7.text.astype(str).tolist()
for n, d in models.items():
    z = np.load(work / f"famlm_{n}.npz")
    tok = AutoTokenizer.from_pretrained(d)
    m = G["AutoModelForCausalLM"].from_pretrained(d) if "AutoModelForCausalLM" in G else __import__("transformers").AutoModelForCausalLM.from_pretrained(d)
    m.eval()
    pre = list(z["prefix"])
    mx = 0.0
    for i in (0, 3, len(texts) - 1):
        x = pre + tok(texts[i], add_special_tokens=False)["input_ids"][:256]
        with torch.no_grad():
            ls = torch.log_softmax(m(input_ids=torch.tensor([x])).logits[0, :-1].float(), -1)
        lp = ls.gather(1, torch.tensor(x[1:]).view(-1, 1)).squeeze(1).numpy()[len(pre) - 1:]
        a, b = z["offsets"][i], z["offsets"][i + 1]
        mx = max(mx, float(np.abs(z["lp"][a:b] - lp).max()))
        assert b - a == len(lp)
    check(f"S2 {n} 저장 lp = 지문 하나씩 텍스트 토큰 lp (앞 토큰 {len(pre)}개)", mx <= 1e-4, f"최대 차이 {mx:.2e}")

# S3: 특징
sys.path.insert(0, str(ROOT / "analysis_v12/H8_lm_stats"))
import h8lib  # noqa: E402
for n in models:
    ids, X, names, nu, nt = h8lib.lm_feats(str(work / f"famlm_{n}.npz"))
    nanr = int(np.isnan(X).any(1).sum())
    check(f"S3 {n} 특징 {X.shape}", X.shape == (len(texts), 26) and nanr <= 2, f"NaN 행 {nanr}")

# S4: 시간 규칙
G["H10"]["STOP_HARD_H"] = -1.0
rep2 = G["main"](inp=str(inp), work=str(W / "work_stop"), smoke_models={"qwen3_8b": models["qwen3_8b"]}, manifest=G["MANIFEST"])
r = rep2["models"]["qwen3_8b"]
z = np.load(W / "work_stop/famlm_qwen3_8b.npz")
check("S4 멈춤: 행 0개로 저장, stopped 참", r.get("stopped") is True and r.get("rows_done") == 0 and not z["done"].any() and z["offsets"][-1] == 0, str({k: r.get(k) for k in ("stopped", "rows_done")}))
print("### H10 SMOKE 끝" if ok else "### H10 SMOKE 실패", flush=True)
sys.exit(0 if ok else 1)
