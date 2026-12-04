"""재는 일 v15-R1 (가): 커널 v1의 GPU 메모리 부족(Stage 1 2,700 ~ 2,812스텝 사이) 진단. CPU만.

실행 사본 노트북의 tokenize_all·make_batches를 그대로 꺼내(ast) 90,000행 표본의 마이크로 배치 순서와 폭(토큰 수)을 다시 만듭니다.
보는 것: (1) 죽은 구간의 배치가 가장 넓은 배치인지, 그 전에 같은 폭의 배치가 몇 번 지나갔는지,
(2) 넓은 배치만 반으로 나눠 돌릴 때(기울기는 같음) 문턱별로 나뉘는 배치 비율.
사용: <transformers가 있는 python> -I oom_diag.py <실행 사본 nb> <토크나이저 폴더>
"""
import ast, hashlib, json, math, re, sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))
from strat_sample import strat_sample  # noqa: E402

NB, TOK = Path(sys.argv[1]), Path(sys.argv[2])
src = "\n".join("".join(c["source"]) for c in json.load(open(NB, encoding="utf-8"))["cells"] if c["cell_type"] == "code")
tree = ast.parse(src)
want = {"tokenize_all", "make_batches"}
code = "\n\n".join(ast.get_source_segment(src, n) for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in want)
CFG = dict(echo_input=True, max_len=384)
G = dict(np=np, CFG=CFG, ECHO_SEP="\n\n")
exec(code, G)
print("노트북에서 꺼낸 함수:", sorted(want), "| CFG", CFG)

LABELS = ["gpt-5.5", "gpt-5.6-luna", "gpt-5.6-sol", "gpt-5.6-terra", "gpt-6-astra", "gemini-3.1-pro-preview", "gemini-3.6-flash",
          "gemini-3.7-flash", "gemini-3.8-flash", "claude-fable-5", "claude-opus-4-6", "claude-opus-4-8", "claude-opus-5",
          "claude-sonnet-5", "qwen3.8-max", "glm-5.3", "glm-5.3-flash", "kimi-k3"]
L2I = {l: i for i, l in enumerate(LABELS)}
train = pd.read_csv(ROOT / "data/name-that-llm/train.csv")
pool = pd.read_parquet(ROOT / "data/open-pool/ntl_open_pool.parquet", columns=["text", "model", "prompt_group"])
pool = pool[pool.model.isin(LABELS)].reset_index(drop=True)
norm = lambda s: re.sub(r"\W+", " ", s.lower()).strip()
pool = pool[~pool.text.map(norm).isin(set(train.text.astype(str).map(norm)))].reset_index(drop=True)
tail = pool.prompt_group.fillna("").astype(str).str.split(":").str[-1]
lp = pool[~tail.isin(set(train.prompt_id.astype(str))).values].reset_index(drop=True)
idx, _ = strat_sample(lp.model.map(L2I).values, 90000, 42, len(LABELS))
texts = lp.text.values[idx].tolist()
h = hashlib.md5("".join(hashlib.md5(t.encode()).hexdigest() for t in texts).encode()).hexdigest()
print(f"표본 {len(texts):,}행 | 행 번호 합 {int(idx.sum())} | 지문 md5의 md5 {h} | 커널 로그와 같음 {h == 'b00ce0811fa474a6498b1426f5bebc1b'}")

from transformers import AutoTokenizer  # noqa: E402
tok = AutoTokenizer.from_pretrained(TOK, padding_side="right")
if tok.pad_token is None:
    tok.pad_token = tok.eos_token
ids_list, starts = G["tokenize_all"](tok, texts)
lengths = np.array([len(s) for s in ids_list])
print(f"echo 뒤 토큰 수: 최대 {lengths.max()} | 중앙값 {int(np.median(lengths))} | 99% {int(np.percentile(lengths, 99))} | 최대 길이인 행 {int((lengths == lengths.max()).sum()):,}개 "
      f"({(lengths == lengths.max()).mean():.3f})")
BS, ACC = 4, 2
batches = G["make_batches"](lengths, BS, True, seed=42 + 0)  # train_stage: batch_seed = CFG["seed"] + epoch
width = np.array([lengths[b].max() for b in batches])
rows = np.array([len(b) for b in batches])
n_steps = math.ceil(len(batches) / ACC)
print(f"마이크로 배치 {len(batches):,}개 → {n_steps:,}스텝 | 폭 최대 {width.max()} | 폭이 최대인 배치 {int((width == width.max()).sum()):,}개")
tokens = width * rows
# 죽은 구간: 로그의 마지막 줄 2,700스텝(77.5분) 뒤, 2,812스텝 검증 점 전
lo, hi = 2700 * ACC, 2812 * ACC
full = width == width.max()
print(f"\n== 1. 죽은 구간 (스텝 2,700 ~ 2,812 = 마이크로 배치 {lo} ~ {hi})")
print(f"  구간 안 폭 최대 {width[lo:hi].max()} | 폭이 최대인 배치 {int(full[lo:hi].sum())}개 | 그 전(0 ~ {lo})에 지나간 폭 최대 배치 {int(full[:lo].sum())}개")
t_fail = 4888 - 4748  # 죽은 시각 − 2,700스텝 로그 줄의 시각 (커널 로그의 초)
est = lo + int(round(t_fail / (77.5 * 60 / lo)))
print(f"  속도로 본 죽은 자리(추정): 마이크로 배치 {est} 부근 (스텝 {est // ACC}) | 그 앞뒤 20개의 폭 {width[est - 20:est + 20].tolist()}")
# 연속한 두 마이크로 배치(같은 스텝)가 모두 최대 폭인 경우
pair_full = full[0:len(batches) - 1:2] & full[1:len(batches):2]
print(f"  한 스텝의 두 마이크로 배치가 모두 폭 최대인 스텝: 전체 {int(pair_full.sum())}개, 그중 2,700스텝 전 {int(pair_full[:2700].sum())}개, "
      f"죽은 구간 {int(pair_full[2700:2812].sum())}개")
print("\n== 2. 넓은 배치만 반으로 나눠 돌릴 때 (행 수 × 폭 > 문턱이면 2행씩 두 번, 손실은 4행 평균 그대로)")
print("  | 문턱(토큰) | 4행일 때 폭 | 나뉘는 배치 | 비율 | 나뉘는 배치의 토큰 비율 | 나뉘지 않는 배치의 최대 토큰 |")
for th in (1536, 2048, 2400, 2800):
    sp = (tokens > th) & (rows > 2)
    print(f"  | {th} | > {th // 4} | {int(sp.sum()):,} | {sp.mean():.3f} | {tokens[sp].sum() / tokens.sum():.3f} | {int(tokens[~sp].max())} |")
print(f"  참고: 가장 넓은 배치 {int(tokens.max())}토큰(4 × {width.max()}), 반으로 나누면 {int(tokens.max()) // 2}토큰")
print("### OOM 진단 끝")
