"""v14-H41 제출 전 점검 R1~R5 (design.md 6.1). 커널 로그와 출력(out/v14/H41/kernel_out/)으로만 봅니다.

R1 커널 로그 OOF가 v11 커널 로그와 같음: n-gram 0.5016, LoRA 0.6072, DeBERTa 0.5972, 블렌드 0.6342, 게이트 0.6427, Sinkhorn ρ 0.35 0.6446
R2 로그에 "테스트 로짓: fold 모델 5개 평균", 저장한 LoRA test = lora_folds.mean(0) (최대 차이 ≤ 1e-5)
R3 3행 lora_full과 v11 커널 저장 test 로짓(out/v11/final_kernel_out/ntl_lora_v9_oof.npz 키 test)의 최대 절대 차이 ≤ 0.05
R4 노트북 코드 차이가 머리말·lora_test·4.2 저장뿐 (logs/make_v14_H41.log의 diff와 커널에 올린 노트북 md5)
R5 submission.parquet 3행, 형식 맞음

사용: .venv/bin/python -I analysis_v14/H41_test_folds/r_checks.py [kernel_out 폴더] > analysis_v14/H41_test_folds/logs/r_checks.log
"""
import hashlib
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
KO = Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else ROOT / "out/v14/H41/kernel_out"
V11 = ROOT / "out/v11/final_kernel_out"
LABELS = ["gpt-5.5", "gpt-5.6-luna", "gpt-5.6-sol", "gpt-5.6-terra", "gpt-6-astra",
          "gemini-3.1-pro-preview", "gemini-3.6-flash", "gemini-3.7-flash", "gemini-3.8-flash",
          "claude-fable-5", "claude-opus-4-6", "claude-opus-4-8", "claude-opus-5", "claude-sonnet-5",
          "qwen3.8-max", "glm-5.3", "glm-5.3-flash", "kimi-k3"]


def log_lines(path):
    """Kaggle 커널 로그(JSON 배열의 stream 조각)를 줄 목록으로."""
    raw = path.read_text(encoding="utf-8")
    try:
        txt = "".join(e.get("data", "") for e in json.loads(raw))
    except json.JSONDecodeError:
        txt = "".join(e.get("data", "") for e in json.loads(raw.rstrip().rstrip(",") + "]"))
    return txt.splitlines()


logs = sorted(KO.glob("*.log"))
assert logs, f"{KO}에 로그가 없습니다."
L = log_lines(logs[0])
L11 = log_lines(V11 / "name-that-llm-v11.log")
print(f"커널 로그 {logs[0].relative_to(ROOT)} ({len(L)}줄) | v11 로그 ({len(L11)}줄)")
ok_all = True


def res(name, ok, detail):
    global ok_all
    ok_all &= bool(ok)
    print(f"{name}: {'맞음' if ok else '틀림'} | {detail}")


PAT = [("n-gram", r"선택한 train 가중치: .* n-gram OOF BA: ([0-9.]+)", "0.5016"),
       ("LoRA", r"^LoRA OOF BA: ([0-9.]+)", "0.6072"),
       ("DeBERTa", r"^DeBERTa OOF BA: ([0-9.]+)", "0.5972"),
       ("블렌드", r"최종 검증 BA \(OOF, n=2699\): ([0-9.]+)", "0.6342"),
       ("게이트", r"OOF BA: 블렌드 [0-9.]+ -> 게이트 ([0-9.]+)", "0.6427"),
       ("Sinkhorn ρ 0.35", r"rho=0\.35: BA ([0-9.]+) .*<- 사용", "0.6446")]


def grab(lines, pat):
    for l in lines:
        m = re.search(pat, l.strip())
        if m:
            return m.group(1)
    return None


r1 = []
for name, pat, want in PAT:
    got, got11 = grab(L, pat), grab(L11, pat)
    r1.append((name, got, got11, want, got == want == got11))
res("R1", all(x[-1] for x in r1), "; ".join(f"{n} {g} (v11 로그 {g11}, 기준 {w})" for n, g, g11, w, _ in r1))
print("  관련 로그 줄:")
for l in L:
    if any(re.search(p, l.strip()) for _, p, _ in PAT) or l.startswith(("n-gram 온도", "LoRA 온도", "DeBERTa 온도")):
        print("   ", l)

zt = np.load(KO / "h41_test_logits.npz")
folds, full, lt = zt["lora_folds"], zt["lora_full"], zt["lora_test"]
d2 = float(np.abs(lt - folds.mean(0)).max())
msg = "테스트 로짓: fold 모델 5개 평균"
has = any(l.strip() == msg for l in L)
extra = ""
if (KO / "ntl_lora_v9_oof.npz").exists():
    zo = np.load(KO / "ntl_lora_v9_oof.npz")
    d2o = float(np.abs(zo["test"] - folds.mean(0)).max())
    extra = f", ntl_lora_v9_oof.npz test − fold 평균 최대 차이 {d2o:.3g}"
    has_ok = d2o <= 1e-5
else:
    has_ok = True
res("R2", has and d2 <= 1e-5 and has_ok and folds.shape[0] == 5,
    f"로그 문구 {'있음' if has else '없음'}, lora_folds {folds.shape}, 저장 lora_test − lora_folds.mean(0) 최대 차이 {d2:.3g}{extra}")
for l in L:
    if "H41" in l or l.startswith(("테스트 로짓", "저장된")):
        print("   ", l[:300])

z11 = np.load(V11 / "ntl_lora_v9_oof.npz")
ids, ids11 = list(zt["ids"]), list(z11["test_ids"])
order = [ids11.index(i) for i in ids]
d3 = float(np.abs(full - z11["test"][order]).max())
res("R3", sorted(ids) == sorted(ids11) and d3 <= 0.05, f"3행 lora_full − v11 저장 test 로짓 최대 절대 차이 {d3:.4g} (기준 ≤ 0.05), ids 같음 {sorted(ids) == sorted(ids11)}")
d_ff = np.abs(folds.mean(0) - full)
print(f"   참고: 3행 fold 평균 − full 최대 차이 {d_ff.max():.4f}, 1순위 다름 {int((folds.mean(0).argmax(1) != full.argmax(1)).sum())}행")

mk = (HERE / "logs/make_v14_H41.log").read_text(encoding="utf-8")
md5 = lambda p: hashlib.md5(p.read_bytes()).hexdigest()
same = md5(ROOT / "name_that_llm_v14_H41.ipynb") == md5(HERE / "kernel/name-that-llm-v14-h41.ipynb")
line = next(l for l in mk.splitlines() if l.startswith("== 바뀐 코드 셀"))
res("R4", "바뀐 코드 셀 [8, 10, 16, 18, 19, 22]" in line and "바뀐 마크다운 셀 [0]" in line and same,
    f"{line} | 커널 노트북 = 저장소 노트북 md5 {same} (바뀐 줄 내용은 logs/make_v14_H41.log; 셀 8 lora_test, 10·16·18·19·22는 4.2 저장)")

sub = pd.read_parquet(KO / "submission.parquet")
tst = pd.read_csv(ROOT / "data/name-that-llm/test.csv")
ok5 = (sub.shape == (3, 2) and list(sub.columns) == ["id", "model"] and set(sub.id) == set(tst.id)
       and sub.id.is_unique and sub.model.isin(LABELS).all())
res("R5", ok5, f"{sub.shape} {list(sub.columns)} {sub.to_dict('records')}")
s11 = pd.read_parquet(V11 / "submission.parquet").set_index("id").model
chg = int((sub.set_index("id").model != s11.reindex(sub.id).values).sum())
print(f"   참고: v11 submission 대비 1순위가 바뀐 행 {chg} / 3")

fails = [l for l in L if "FAILED" in l or "Traceback" in l]
print(f"로그의 FAILED·Traceback 줄 {len(fails)}개" + ("".join(f"\n    {l[:300]}" for l in fails)))
print(f"\nR1~R5: {'모두 맞음' if ok_all else '틀림 있음'}")
sys.exit(0 if ok_all else 1)
