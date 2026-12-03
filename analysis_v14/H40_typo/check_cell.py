"""v14-H40 셀 점검 (design.md 6장). CPU만.

- typo_cell.py를 v11 노트북 셀 30(중심화)·32(Sinkhorn) 뒤에 exec해(커널과 같은 순서), m18(2,699행)·m6 seed 0·mvar seed 0
  (H29 평가 난수 default_rng([crc32("h29_" + 이름), 0]), sim_h40.py와 같은 표본)에서 c_full(out/v14/H40/sel.json)을 T_full로 모든 행에 적용한
  예측·lp가 sim 코드의 같은 계산(h24lib.path_lp(G[rows], fast_clusters) → h40lib.apply_one(c_full, T_full))과 같은지(바뀐 지문 0, lp ≤ 1e-9).
- c_full이 ZERO여도 셀 코드를 시험하도록 참고 설정 4개(INV M_ALL e5 ε0.01, INV M_R1 e0 ε0, BAY_WA λ1, BAY_L λ0.1)도 m18에서 같은 비교.
- 작은 test(0·1·2·3·5행)에서 셀 30·32·H40 셀이 죽지 않는지 (c_full과 참고 설정).
- 로컬 3행 smoke: data/name-that-llm/test.csv로 셀 30·32·H40·34(제출 파일, out/v14/H40/smoke/). test_lp는 OOF G 3행을 대신 씀.
노트북·커널 폴더는 만들지 않습니다.

사용: .venv/bin/python -I -W ignore analysis_v14/H40_typo/check_cell.py
"""
import ast
import contextlib
import io
import json
import sys
import time
import zlib
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from h40lib import (CANDS, CLUSTER_DISTANCE, K, LABELS, OUT, ROOT, Table, Universe, apply_one, bas, cname, fast_clusters,  # noqa: E402
                    load_all, path_lp)
from common import AgglomerativeClustering, TfidfVectorizer  # noqa: E402  (h24lib가 sys.path에 넣은 H1 common)
from h24lib import Sampler  # noqa: E402

T0 = time.time()
NB11 = ROOT / "name_that_llm_v11.ipynb"
CELL = (HERE / "typo_cell.py").read_text(encoding="utf-8")
DONE, FAIL = "### H40 셀 점검 끝", "### H40 셀 점검 실패"


def spec_of(c):
    c = tuple(c)
    if c[0] == "ZERO":
        return "off"
    if c[0] == "INV":
        return dict(kind="INV", M=c[1], e_min=c[2], eps=c[3])
    return dict(kind=c[0], lam=c[1])


def cells_of(path):
    nb = json.load(open(path, encoding="utf-8"))
    return ["".join(c["source"]) for c in nb["cells"]]


src11 = cells_of(NB11)
i30 = next(i for i, s in enumerate(src11) if s.startswith("def topic_clusters("))
i32 = next(i for i, s in enumerate(src11) if s.startswith("def sinkhorn_balance("))
i34 = next(i for i, s in enumerate(src11) if s.startswith("submission = pd.DataFrame("))
assert (i30, i32, i34) == (30, 32, 34), (i30, i32, i34)
cfg_node = next(n for n in ast.parse(src11[8]).body if isinstance(n, ast.Assign) and n.targets[0].id == "CFG")
CFG = eval(compile(ast.Expression(cfg_node.value), "<cfg>", "eval"))

sel = json.loads((OUT / "sel.json").read_text(encoding="utf-8"))
C_FULL = tuple(CANDS[sel["c_full"]])
REFS = [("INV", "M_ALL", 5, 0.01), ("INV", "M_R1", 0, 0.0), ("BAY_WA", 1.0), ("BAY_L", 0.1)]
print(f"c_full (sel.json, 수정 시각 {time.strftime('%Y-%m-%d %H:%M:%S', time.localtime((OUT / 'sel.json').stat().st_mtime))}): "
      f"{cname(C_FULL)} → CFG['typo40'] = {spec_of(C_FULL)}")
print(f"v11 노트북 CFG: use_centering={CFG['use_centering']}, center_gamma={CFG['center_gamma']}, cluster_distance={CFG['cluster_distance']}, "
      f"sinkhorn rho/iters/damping/min_rows={CFG['sinkhorn_rho']}/{CFG['sinkhorn_iters']}/{CFG['sinkhorn_damping']}/{CFG['sinkhorn_min_rows']}")

X = load_all()
G, y, fold, PROMPT, train = X["G"], X["y"], X["fold"], X["PROMPT"], X["train"]
TEXT = train.text.fillna("").astype(str).values
U = Universe(TEXT, "train")
TF = Table(U.X, y, "full")
sm = Sampler(y, PROMPT, TEXT)
TRAIN_DF = train[["text", "model"]].copy()


def eval_rng(name, seed):
    return np.random.default_rng([zlib.crc32(("h29_" + name).encode()), seed])


def run_cells(test, test_lp, cells, extra=None, work=None):
    from sklearn.metrics import balanced_accuracy_score
    ns = dict(np=np, pd=pd, TfidfVectorizer=TfidfVectorizer, AgglomerativeClustering=AgglomerativeClustering,
              balanced_accuracy_score=balanced_accuracy_score, K=K, LABELS=LABELS, CFG=dict(CFG), test=test,
              test_lp=test_lp, eval_lp=G, ng_oof_lp=G, y=y, eval_idx=np.arange(len(y)), WORK_DIR=work, train=TRAIN_DF,
              elapsed=lambda: f"{(time.time() - T0) / 60:.1f}분")
    if extra:
        ns.update(extra)
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        for c in cells:
            code, nm = (src11[c], f"<cell {c}>") if isinstance(c, int) else (c, "<typo_cell>")
            exec(compile(code, nm, "exec"), ns)
    return ns, buf.getvalue()


def keep(out):
    return " / ".join(l for l in out.strip().splitlines() if l.startswith(("테스트 묶음", "테스트에 적용", "테스트 지문", "H40 타이포")))


def typo_on(ns, lp_pre, spec):
    ns2 = dict(ns)
    ns2["final_lp"] = lp_pre.copy()
    ns2["CFG"] = dict(ns["CFG"], typo40=spec)
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        exec(compile(CELL, "<typo_cell>", "exec"), ns2)
    return ns2, buf.getvalue()


all_ok = True
samples = {"m18": np.arange(len(y)), "m6 seed 0": sm.sub_m(eval_rng("m6", 0), 6),
           "mvar seed 0": sm.sub_m(eval_rng("mvar", 0), lambda r: int(r.integers(2, 19)))}
for sname, rows in samples.items():
    t = time.time()
    test = pd.DataFrame(dict(id=train.id.values[rows], text=TEXT[rows]))
    S, yy = G[rows], y[rows]
    ns, out = run_cells(test, S, [i30, i32])
    lp_pre = ns["final_lp"].copy()
    cl = fast_clusters(TEXT[rows].tolist(), CLUSTER_DISTANCE)
    ct = pd.crosstab(ns["clusters"], cl).astype(bool)
    same_part = bool(ct.sum(1).max() == 1 and ct.sum(0).max() == 1)
    base = path_lp(S, cl)
    d_base = float(np.abs(lp_pre - base).max())
    print(f"\n[{sname}] {len(rows)}행, 묶음 {len(np.unique(cl))}개 | topic_clusters와 fast_clusters 분할 같음 {same_part} | "
          f"셀 30·32 lp − h24lib path_lp 최대 차이 {d_base:.3g} | 셀 출력: {keep(out)}")
    specs = [C_FULL] + (REFS if sname == "m18" else [])
    for c in specs:
        ns2, out2 = typo_on(ns, lp_pre, spec_of(c))
        ref = apply_one(c, base, U, rows, TF)
        p_nb, p_ref = ns2["final_lp"].argmax(1), ref.argmax(1)
        nd = int((p_nb != p_ref).sum())
        ld = float(np.abs(ns2["final_lp"] - ref).max())
        p0 = lp_pre.argmax(1)
        chg = int((p_nb != p0).sum())
        fix = int(((p_nb != p0) & (p_nb == yy) & (p0 != yy)).sum())
        brk = int(((p_nb != p0) & (p0 == yy) & (p_nb != yy)).sum())
        ok = same_part and nd == 0 and ld <= 1e-9
        all_ok &= ok
        print(f"  {'c_full ' if c == C_FULL else '참고 '}{cname(c)}: 셀 대 h40lib(T_full) 예측 다른 지문 {nd}, lp 최대 차이 {ld:.3g} "
              f"(기준 0, ≤ 1e-9) -> {'통과' if ok else '실패'} | v11 대비 바뀜 {chg}, 고침 {fix} / 망침 {brk}, BA {bas(yy, p0):.4f} → "
              f"{bas(yy, p_nb):.4f} | {keep(out2)[:200]}")
    print(f"  ({time.time() - t:.0f}초)")

print()
for n in (0, 1, 2, 3, 5):
    tt = pd.DataFrame(dict(id=train.id.values[:n], text=TEXT[:n]))
    for c in [C_FULL] + REFS:
        try:
            ns3, out3 = run_cells(tt, G[:n], [i30, i32, CELL], extra=dict(CFG=dict(CFG, typo40=spec_of(c))))
            res = f"통과, final_lp {ns3['final_lp'].shape}"
        except Exception as e:  # noqa: BLE001
            res, all_ok = f"실패: {type(e).__name__}: {e}", False
        print(f"test {n}행 {cname(c)}: {res}")

print("\n[로컬 3행 smoke] data/name-that-llm/test.csv, test_lp = OOF G 3행(대신 씀), 셀 30·32·H40·34")
tst = pd.read_csv(ROOT / "data/name-that-llm/test.csv")
work = OUT / "smoke"
work.mkdir(parents=True, exist_ok=True)
try:
    ns_s, out_s = run_cells(tst, G[:len(tst)], [i30, i32, CELL, i34], extra=dict(CFG=dict(CFG, typo40=spec_of(C_FULL))), work=work)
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
