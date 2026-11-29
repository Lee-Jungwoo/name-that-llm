"""name_that_llm_v10.ipynb -> name_that_llm_v11_H2.ipynb (실험 11-H2: 프롬프트 중심화 피처 n-gram, Centered Twins).

v10에서 바뀌는 것은 n-gram 분기뿐입니다. LoRA(v9 가중치)·DeBERTa(v10 가중치) 추론, blend3, 게이트, 중심화 0.5, Sinkhorn은 그대로입니다.
- 셀 0·1: v11-H2 한 줄씩
- 셀 8 CFG: ngram_twins, twins_beta, twins_k, twins_min_group 추가 (ngram_twins=False면 v10과 같음)
- 셀 10 데이터: ngram_twins일 때 Open Pool의 prompt_canon 열도 읽음 (행은 그대로)
- 셀 16 n-gram: raw fit 직전의 난수 상태를 NG_RNG_STATE로 저장(이것만 추가). 끝의 풀 행렬 삭제 부분은 새 셀 끝으로 옮김
- 셀 16 뒤: "3-1. Centered Twins" 마크다운 + 코드 셀(analysis_v11/H2_centered_twins/twins_cell.py 그대로)

사용: <python> analysis_v11/H2_centered_twins/make_v11_H2.py                       # name_that_llm_v11_H2.ipynb
      <python> analysis_v11/H2_centered_twins/make_v11_H2.py --kernel analysis_v11/H2_centered_twins/kernel
      <python> analysis_v11/H2_centered_twins/make_v11_H2.py --result "<결과 줄>"
"""
import argparse
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent

ap = argparse.ArgumentParser()
ap.add_argument("--result", default="Kaggle 실행 전 (OOF: 게이트 뒤 0.6401, test 파이프라인 M3 0.6620, 실험 11-H2)")
ap.add_argument("--out", default=str(ROOT / "name_that_llm_v11_H2.ipynb"))
ap.add_argument("--kernel", default="")
args = ap.parse_args()

nb = json.load(open(ROOT / "name_that_llm_v10.ipynb", encoding="utf-8"))
cells = nb["cells"]


def get(i):
    return "".join(cells[i]["source"])


def put(i, text):
    cells[i]["source"] = text.splitlines(keepends=True)


def sub(i, old, new, count=1):
    s = get(i)
    assert s.count(old) == count, (i, old[:70], s.count(old))
    put(i, s.replace(old, new))


assert get(0).startswith("> **v10 · v9 + DeBERTa Stage 1을 Open Pool 전체로 다시 학습**")
assert get(1).startswith("# Name That LLM: 짧은 지문으로 작성 모델 식별하기 (v10:")
assert get(8).startswith("import gc, glob, json")
assert get(10).startswith("COMP = locate_competition_dir()")
assert get(15).startswith("## 3. n-gram 모델")
assert get(16).startswith("FUNCTION_WORDS = set(")
assert get(17).startswith("## 4. LoRA 분류기")
assert len(cells) == 36

# 셀 0, 1: 머리말
put(0, f"> **v11-H2 · v10 + 프롬프트 중심화 피처 n-gram (Centered Twins, beta 0.5)** · {args.result}\n>\n" + get(0))
title_end = get(1).index("\n\n") + 2
s1 = get(1)
put(1, s1[:title_end] + "> v11-H2 변경점: n-gram 분기에 **묶음 평균을 뺀 피처로 학습한 모델(cent)** 을 더해 raw 모델과 log 확률을 반씩 섞습니다"
       "(아래 \"3-1\" 참고). LoRA·DeBERTa·블렌드·게이트·중심화·Sinkhorn은 v10과 같습니다.\n>\n" + s1[title_end:])

# 셀 8: CFG 키
sub(8, "    svc_c=0.1,\n",
    "    svc_c=0.1,\n"
    "    # Centered Twins (v11-H2, analysis_v11/H2_centered_twins/design.md). False면 v10과 같은 n-gram\n"
    "    ngram_twins=True,            # 묶음 평균을 뺀 피처로 학습한 n-gram 모델(cent)을 raw 모델과 섞음\n"
    "    twins_beta=0.5,              # L = (1 - beta) * raw log 확률 + beta * cent log 확률 (온도는 분기마다 OOF NLL로)\n"
    "    twins_k=2000,                # TF-IDF 묶음 평균을 절댓값 상위 k개로 잘라서 뺌 (fold 0 train 묶음 포착률 중앙값 0.84)\n"
    "    twins_min_group=6,           # 풀 묶음은 크기·서로 다른 라벨 수가 이 이상인 것만 학습에 씀. 검증·test 묶음 크기가 이보다 작으면 raw만\n")

# 셀 10: prompt_canon 열
sub(10, 'pool_cols = ["text", "model", "match_weight"] + [c for c in ["prompt_group"] if c in pq.ParquetFile(pool_path).schema_arrow.names]',
    'pool_cols = ["text", "model", "match_weight"] + [c for c in ["prompt_group"] + (["prompt_canon"] if CFG["ngram_twins"] else [])\n'
    '                                                 if c in pq.ParquetFile(pool_path).schema_arrow.names]  # v11-H2: prompt_canon은 Centered Twins에서만 씀')

# 셀 16: 난수 상태 저장, 끝의 삭제 부분을 새 셀로
sub(16, 'weight_grid = CFG["ngram_train_weights"] if X_pool is not None else [1.0]\n',
    'NG_RNG_STATE = np.random.get_state()  # v11-H2: cent 모델(3-1)이 raw 모델과 같은 난수 상태에서 시작하도록\n'
    'weight_grid = CFG["ngram_train_weights"] if X_pool is not None else [1.0]\n')
s16 = get(16)
cut = s16.index("del X_pool, ng_pool, S_pool, w_pool")
tail = s16[cut:]
twins = (HERE / "twins_cell.py").read_text(encoding="utf-8")
for fn in ("def log_softmax_np", "def best_temperature"):  # 블렌드 셀(24)의 정의를 그대로 복사했는지
    blk = twins[twins.index(fn):].split("\n\n\n")[0]
    assert blk in get(24), fn
assert twins.rstrip("\n").endswith(tail.rstrip("\n")), "twins_cell.py의 끝이 v10 셀 16의 끝(풀 행렬 삭제)과 다릅니다"
put(16, s16[:cut].rstrip("\n") + "\n")

md = """## 3-1. Centered Twins (v11-H2)

같은 프롬프트에 답한 지문들은 주제 때문에 피처가 함께 움직입니다. 그래서 묶음 평균을 뺀 피처로 n-gram 모델을 하나 더 학습하고(cent), 원래 모델(raw)과 log 확률을 반씩 섞습니다.

| 단계 | train | Open Pool | 검증(OOF) | test |
|---|---|---|---|---|
| 묶음 | `prompt_id` | 표본 안 `prompt_canon` (크기 ≥ 6, 서로 다른 라벨 ≥ 6인 묶음만) | train 2,699개 전체의 주제 군집(거리 0.9) | test 텍스트의 주제 군집(거리 0.9) |
| 빼는 것 | TF-IDF 묶음 평균의 절댓값 상위 `twins_k`개, 문체 블록(fold 통계로 표준화)의 묶음 평균 전부 | 같음 | 같음 | 같음 |

- 학습은 raw와 같습니다(LinearSVC C 0.1, train 가중치 12, 남은 풀 행으로 다시 잰 라벨 균형 가중치).
- 묶음 크기가 `twins_min_group`(6)보다 작은 검증·test 지문은 raw 점수만 씁니다.
- \\(L_{tw} = (1-\\beta)\\,\\log\\mathrm{softmax}(s_{raw}/T_{raw}) + \\beta\\,\\log\\mathrm{softmax}(s_{cent}/T_{cent})\\), \\(\\beta = 0.5\\). 이 값이 블렌드의 n-gram 자리에 들어갑니다.
- OOF(실험 11-H2): n-gram 단독 BA 0.5012 → 0.5438, 게이트 뒤 0.6390 → 0.6401, test 파이프라인(게이트 + 중심화 0.5) 0.6546 → 0.6620. H1 할당 뒤에는 0.7672 → 0.7602로 내립니다(`analysis_v11/H2_centered_twins/logs/centered_eval.log`).
"""
cells[17:17] = [dict(cell_type="markdown", metadata={}, source=md.splitlines(keepends=True)),
                dict(cell_type="code", metadata={}, execution_count=None, outputs=[],
                     source=twins.rstrip("\n").splitlines(keepends=True))]
assert get(17).startswith("## 3-1. Centered Twins") and get(19).startswith("## 4. LoRA 분류기") and len(cells) == 38

out = Path(args.out)
out.write_text(json.dumps(nb, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
print(f"저장: {out} (셀 {len(cells)}개)")
if args.kernel:
    meta = json.load(open(Path(args.kernel) / "kernel-metadata.json", encoding="utf-8"))
    assert meta.get("is_private") is True
    dst = Path(args.kernel) / meta["code_file"]
    dst.write_text(out.read_text(encoding="utf-8"), encoding="utf-8")
    print(f"커널 사본: {dst} (id {meta['id']})")
