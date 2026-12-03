"""v14-H42 셀 점검 (design.md 7장). CPU만.

- sibres_cell.py 안의 공개 본문 문자열(_H42_PNGY_SRC)이 pngy_residual.py 본문(출처 주석 한 줄 뺀 것)과 바이트로 같은지.
- 셀을 exec해 2,699행(test = train 행, test_lp = eval_lp = v11 G)에서 c_full(out/v14/H42/sel.json)을 M_full로 적용한 점수가
  h42lib의 같은 계산(stage(c_full, G, ResModel(train 전체).q))과 같은지 (argmax 다른 지문 0, lp ≤ 1e-9).
  c_full이 ZERO여도 셀 코드를 시험하도록 참고 설정 5개(A s0.1 네 회사, B s0.1 k0.55 네 회사, B s0 k1 gpt, A s0.5 glm, PUB_b)도 같은 비교.
- 작은 test(0·1·2·3·5행)에서 H42 셀 → v11 셀 30·32가 죽지 않는지 (c_full과 참고 설정).
- 로컬 3행 smoke: data/name-that-llm/test.csv로 H42 셀 → 셀 30·32·34(제출 파일, out/v14/H42/smoke/). test_lp는 OOF G 3행을 대신 씀.
노트북·커널 폴더는 만들지 않습니다.

사용: .venv/bin/python -I -W ignore analysis_v14/H42_sibres/check_cell.py
"""
import ast
import contextlib
import io
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from h42lib import (CANDS, COMPS, K, LAB, LABELS, OUT, ROOT, SPEC_PUB_B, ResModel, bas, cname, load_all, spec_of, stage,  # noqa: E402
                    text_features)
from common import AgglomerativeClustering, TfidfVectorizer  # noqa: E402  (h24lib가 sys.path에 넣은 H1 common)

T0 = time.time()
NB11 = ROOT / "name_that_llm_v11.ipynb"
CELL = (HERE / "sibres_cell.py").read_text(encoding="utf-8")
BODY = (HERE / "pngy_residual.py").read_text(encoding="utf-8").split("\n", 1)[1]
DONE, FAIL = "### H42 셀 점검 끝", "### H42 셀 점검 실패"


def cfg_of(sp):
    """후보 튜플 또는 단계 dict → CFG["sibres42"] 값."""
    if not isinstance(sp, dict):
        if tuple(sp)[0] == "ZERO":
            return "off"
        sp = spec_of(sp)
    return dict(s=float(sp["s"]), rc=list(sp["rc"]), k=float(sp["k"]), sc=list(sp["sc"]))


def cells_of(path):
    nb = json.load(open(path, encoding="utf-8"))
    return ["".join(c["source"]) for c in nb["cells"]]


src11 = cells_of(NB11)
i26 = next(i for i, s in enumerate(src11) if s.startswith("from scipy.special import log_softmax, logsumexp") and "apply_gate" in s)
i30 = next(i for i, s in enumerate(src11) if s.startswith("def topic_clusters("))
i32 = next(i for i, s in enumerate(src11) if s.startswith("def sinkhorn_balance("))
i34 = next(i for i, s in enumerate(src11) if s.startswith("submission = pd.DataFrame("))
assert (i26, i30, i32, i34) == (26, 30, 32, 34), (i26, i30, i32, i34)
cfg_node = next(n for n in ast.parse(src11[8]).body if isinstance(n, ast.Assign) and n.targets[0].id == "CFG")
CFG = eval(compile(ast.Expression(cfg_node.value), "<cfg>", "eval"))

all_ok = True
emb = {}
exec(compile(CELL.split("\nimport numpy as _h42np", 1)[0], "<셀 머리>", "exec"), emb)
same_body = emb["_H42_PNGY_SRC"] == BODY
all_ok &= same_body
print(f"셀 안 공개 본문 문자열 = pngy_residual.py 본문 (바이트): {same_body} ({len(BODY)}자)")

sel = json.loads((OUT / "sel.json").read_text(encoding="utf-8"))
C_FULL = tuple(CANDS[sel["c_full"]])
REFS = [("A", 0.10, 0.0, COMPS), ("B", 0.10, 0.55, COMPS), ("B", 0.0, 1.0, ("gpt",)), ("A", 0.50, 0.0, ("glm",)), SPEC_PUB_B]
print(f"c_full (sel.json, 수정 시각 {time.strftime('%Y-%m-%d %H:%M:%S', time.localtime((OUT / 'sel.json').stat().st_mtime))}): "
      f"{cname(C_FULL)} → CFG['sibres42'] = {cfg_of(C_FULL)}")
print(f"v11 노트북 셀 위치: 게이트 {i26}, 중심화 {i30}, Sinkhorn {i32}, 제출 {i34} | CFG use_centering={CFG['use_centering']}, "
      f"center_gamma={CFG['center_gamma']}, sinkhorn_min_rows={CFG['sinkhorn_min_rows']}")

X = load_all()
G, y, train = X["G"], X["y"], X["train"]
TEXT = train.text.fillna("").astype(str).values
TRAIN_DF = train[["text", "model"]].copy()
QF = ResModel(text_features(TEXT), LAB[y]).q(text_features(TEXT))


def run_cells(test, test_lp, cells, extra=None, work=None):
    from sklearn.metrics import balanced_accuracy_score
    ns = dict(np=np, pd=pd, TfidfVectorizer=TfidfVectorizer, AgglomerativeClustering=AgglomerativeClustering,
              balanced_accuracy_score=balanced_accuracy_score, K=K, LABELS=LABELS, CFG=dict(CFG), test=test,
              test_lp=test_lp, eval_lp=G.copy(), ng_oof_lp=G, y=y, eval_idx=np.arange(len(y)), WORK_DIR=work, train=TRAIN_DF,
              elapsed=lambda: f"{(time.time() - T0) / 60:.1f}분")
    if extra:
        ns.update(extra)
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        for c in cells:
            code, nm = (src11[c], f"<cell {c}>") if isinstance(c, int) else (c, "<sibres_cell>")
            exec(compile(code, nm, "exec"), ns)
    return ns, buf.getvalue()


def keep(out):
    return " / ".join(l for l in out.strip().splitlines() if l.startswith(("테스트 묶음", "테스트에 적용", "테스트 지문", "H42")))


def nm(c):
    return cname(c) if not isinstance(c, dict) else f"PUB_b 설정 {cfg_of(c)}"


print("\n[2,699행] test = train 행, test_lp = eval_lp = v11 G, M_full = train 전체")
test_all = pd.DataFrame(dict(id=train.id.values, text=TEXT))
for c in [C_FULL] + REFS:
    t = time.time()
    ns, out = run_cells(test_all, G.copy(), [CELL], extra=dict(CFG=dict(CFG, sibres42=cfg_of(c))))
    ref = stage(c, G, QF)
    ok = True
    parts = []
    for v in ("test_lp", "eval_lp"):
        nd = int((ns[v].argmax(1) != ref.argmax(1)).sum())
        ld = float(np.abs(ns[v] - ref).max())
        ok &= nd == 0 and ld <= 1e-9
        parts.append(f"{v}: 다른 지문 {nd}, lp 최대 차이 {ld:.3g}")
    all_ok &= ok
    p0, p1 = G.argmax(1), ns["test_lp"].argmax(1)
    chg = int((p0 != p1).sum())
    fix = int(((p0 != p1) & (p1 == y) & (p0 != y)).sum())
    brk = int(((p0 != p1) & (p0 == y) & (p1 != y)).sum())
    print(f"  {'c_full ' if c == C_FULL else '참고 '}{nm(c)}: 셀 대 h42lib " + "; ".join(parts) + f" (기준 0, ≤ 1e-9) -> "
          f"{'통과' if ok else '실패'} | 게이트 뒤 argmax 바뀜 {chg}, 고침 {fix} / 망침 {brk} (학습 행 그대로, 참고) | {keep(out)[:300]} "
          f"({time.time() - t:.0f}초)")

print()
for n in (0, 1, 2, 3, 5):
    tt = pd.DataFrame(dict(id=train.id.values[:n], text=TEXT[:n]))
    for c in [C_FULL] + REFS:
        try:
            ns3, out3 = run_cells(tt, G[:n].copy(), [CELL, i30, i32], extra=dict(CFG=dict(CFG, sibres42=cfg_of(c))))
            res = f"통과, final_lp {ns3['final_lp'].shape}"
        except Exception as e:  # noqa: BLE001
            res, all_ok = f"실패: {type(e).__name__}: {e}", False
        print(f"test {n}행 {nm(c)}: {res}")

print("\n[로컬 3행 smoke] data/name-that-llm/test.csv, test_lp = OOF G 3행(대신 씀), H42 셀 → 셀 30·32·34")
tst = pd.read_csv(ROOT / "data/name-that-llm/test.csv")
work = OUT / "smoke"
work.mkdir(parents=True, exist_ok=True)
try:
    ns_s, out_s = run_cells(tst, G[:len(tst)].copy(), [CELL, i30, i32, i34], extra=dict(CFG=dict(CFG, sibres42=cfg_of(C_FULL))), work=work)
    sub = pd.read_parquet(work / "submission.parquet")
    ok_s = len(sub) == len(tst) == 3 and list(sub.columns) == ["id", "model"]
    print(f"  셀 출력: {keep(out_s)}")
    print(f"  submission.parquet {sub.shape} {list(sub.columns)} → {work / 'submission.parquet'} | {sub.to_dict('records')} -> "
          f"{'통과' if ok_s else '실패'}")
except Exception as e:  # noqa: BLE001
    ok_s = False
    print(f"  실패: {type(e).__name__}: {e}")
all_ok &= ok_s
print(f"\ncheck_cell 결과: {'모두 같음' if all_ok else '다름 있음'} [{(time.time() - T0) / 60:.1f}분]")
print(DONE if all_ok else FAIL)
sys.exit(0 if all_ok else 1)
