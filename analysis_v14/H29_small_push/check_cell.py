"""노트북 name_that_llm_v14_H29.ipynb의 후처리 셀(셀 30 = 중심화 + H29 보정, 셀 32 = Sinkhorn)을 OOF로 그대로 실행해
h29lib로 같은 (k 9, a 3)을 모든 지문에 적용한 예측과 같은지 확인합니다 (spec_S3_lb.md 2·3번). CPU만.

- test_lp = 게이트 뒤 OOF G (h24lib.load_all의 G), test.text = 남긴 train text.
- 표본: m18(2,699행), m6·m3 seed 0 (새 난수 default_rng([crc32("h29_" + 이름), 0]), sim_h29.py와 같은 표본).
- 기준: h29lib.correct(G, fast_clusters, fold, [(9, 3.0)] × 5) → h24lib.path_lp → argmax. 노트북 셀의 최종 lp·예측과 비교.
- 노트북 topic_clusters와 fast_clusters의 분할이 같은지.
- v11 경로(v11 노트북 셀 30·32 그대로) 대비 바뀐 지문 수·비율과 BA Δ (test 예측 차이의 대리값).
- 작은 test(0·1·2·3·5행)에서 셀이 죽지 않는지.
- 로컬 3행 smoke: 대회 data/name-that-llm/test.csv(3행)로 셀 30·32·34(제출 파일) 실행. test_lp는 OOF G 3행을 대신 씀
  (out/v11/final_kernel_out/에는 블렌드·게이트 뒤 test 로짓이 없고 LoRA test 로짓만 있음). submission은 out/v14/H29/smoke/에 씀.

사용: .venv/bin/python -I -W ignore analysis_v14/H29_small_push/check_cell.py > analysis_v14/H29_small_push/logs/check_cell.log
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
from h29lib import CLUSTER_DISTANCE, K, LABELS, OUT, ROOT, Sampler, bas, correct, eval_rng, fast_clusters, load_all, path_lp  # noqa: E402
from common import AgglomerativeClustering, TfidfVectorizer  # noqa: E402  (h24lib가 sys.path에 넣은 H1 common)

T0 = time.time()
NB = ROOT / "name_that_llm_v14_H29.ipynb"
NB11 = ROOT / "name_that_llm_v11.ipynb"
KA = (9, 3.0)


def cells_of(path):
    nb = json.load(open(path, encoding="utf-8"))
    return ["".join(c["source"]) for c in nb["cells"]]


src, src11 = cells_of(NB), cells_of(NB11)
i30 = next(i for i, s in enumerate(src) if s.startswith("def topic_clusters("))
i32 = next(i for i, s in enumerate(src) if s.startswith("def sinkhorn_balance("))
i34 = next(i for i, s in enumerate(src) if s.startswith("submission = pd.DataFrame("))
assert (i30, i32, i34) == (30, 32, 34), (i30, i32, i34)
assert src[32] == src11[32] and src[34] == src11[34]
cfg_node = next(n for n in ast.parse(src[8]).body if isinstance(n, ast.Assign) and n.targets[0].id == "CFG")
CFG = eval(compile(ast.Expression(cfg_node.value), "<cfg>", "eval"))
print(f"노트북 {NB.name}: CFG push_k={CFG['push_k']}, push_a={CFG['push_a']}, center_gamma={CFG['center_gamma']}, "
      f"cluster_distance={CFG['cluster_distance']}, use_centering={CFG['use_centering']}, sinkhorn rho/iters/damping/min_rows="
      f"{CFG['sinkhorn_rho']}/{CFG['sinkhorn_iters']}/{CFG['sinkhorn_damping']}/{CFG['sinkhorn_min_rows']}")
assert (CFG["push_k"], CFG["push_a"]) == KA and CFG["cluster_distance"] == CLUSTER_DISTANCE

X = load_all()
G, y, fold, PROMPT, TEXT, train = X["G"], X["y"], X["fold"], X["PROMPT"], X["TEXT"], X["train"]
sm = Sampler(y, PROMPT, TEXT)


def run_cells(cells_src, test, test_lp, cells, work=None):
    from sklearn.metrics import balanced_accuracy_score
    ns = dict(np=np, pd=pd, TfidfVectorizer=TfidfVectorizer, AgglomerativeClustering=AgglomerativeClustering,
              balanced_accuracy_score=balanced_accuracy_score, K=K, LABELS=LABELS, CFG=dict(CFG), test=test,
              test_lp=test_lp, eval_lp=G, ng_oof_lp=G, y=y, eval_idx=np.arange(len(y)), WORK_DIR=work,
              elapsed=lambda: f"{(time.time() - T0) / 60:.1f}분")
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        for i in cells:
            exec(compile(cells_src[i], f"<cell {i}>", "exec"), ns)
    return ns, buf.getvalue()


def keep(out):
    return " / ".join(l for l in out.strip().splitlines() if l.startswith(("테스트 묶음", "작은 묶음", "테스트에 적용", "테스트 지문")))


all_ok = True
samples = {"m18": np.arange(len(y))}
for nm, m in (("m6", 6), ("m3", 3)):
    samples[f"{nm} seed 0"] = sm.sub_m(eval_rng(nm, 0), m)
for sname, rows in samples.items():
    test = pd.DataFrame(dict(id=train.id.values[rows], text=TEXT[rows]))
    S, yy = G[rows], y[rows]
    t = time.time()
    ns, out = run_cells(src, test, S, [i30, i32])
    ns11, out11 = run_cells(src11, test, S, [i30, i32])
    cl = fast_clusters(TEXT[rows].tolist(), CLUSTER_DISTANCE)
    ct = pd.crosstab(ns["clusters"], cl).astype(bool)
    same_part = bool(ct.sum(1).max() == 1 and ct.sum(0).max() == 1)
    ref_lp = path_lp(correct(S, cl, fold[rows], [KA] * 5), cl)
    p_nb, p_ref = ns["final_lp"].argmax(1), ref_lp.argmax(1)
    n_diff = int((p_nb != p_ref).sum())
    lp_diff = float(np.abs(ns["final_lp"] - ref_lp).max())
    p11 = ns11["final_lp"].argmax(1)
    base_diff = int((p11 != path_lp(S, cl).argmax(1)).sum())
    chg = int((p_nb != p11).sum())
    okb = p11 == yy
    fix, brk = int(((p_nb != p11) & (p_nb == yy) & ~okb).sum()), int(((p_nb != p11) & okb & (p_nb != yy)).sum())
    ok = same_part and n_diff == 0 and lp_diff <= 1e-9 and base_diff == 0
    all_ok &= ok
    print(f"\n[{sname}] {len(rows)}행, 묶음 {len(np.unique(cl))}개 ({time.time() - t:.0f}초)")
    print(f"  topic_clusters와 fast_clusters 분할 같음: {same_part}")
    print(f"  노트북 셀 30·32 대 h29lib (k 9, a 3, 모든 지문) → path_lp: 예측이 다른 지문 {n_diff}개, 최종 lp 최대 절대 차이 {lp_diff:.3g} "
          f"(기준 0개, ≤ 1e-9) | v11 노트북 셀 대 h24lib BASE 예측 다른 지문 {base_diff}개 -> {'통과' if ok else '실패'}")
    print(f"  v11 경로 대비: 바뀐 지문 {chg}개 / {len(rows)}개 ({chg / len(rows):.4f}), 고침 {fix} / 망침 {brk} | "
          f"BA v11 {bas(yy, p11):.4f} → H29 {bas(yy, p_nb):.4f} (Δ {bas(yy, p_nb) - bas(yy, p11):+.4f})")
    print(f"  셀 출력(H29): {keep(out)}")
    print(f"  셀 출력(v11): {keep(out11)}")

print()
for n in (0, 1, 2, 3, 5):
    t = pd.DataFrame(dict(id=train.id.values[:n], text=TEXT[:n]))
    try:
        ns3, out3 = run_cells(src, t, G[:n], [i30, i32])
        res = f"통과, final_lp {ns3['final_lp'].shape} | {keep(out3)}"
    except Exception as e:  # noqa: BLE001
        res, all_ok = f"실패: {type(e).__name__}: {e}", False
    print(f"test {n}행: {res}")

# 3행 smoke
print("\n[로컬 3행 smoke] 대회 data/name-that-llm/test.csv, test_lp = OOF G 3행(대신 씀: out/v11/final_kernel_out/에 블렌드·게이트 뒤 test 로짓 없음)")
tst = pd.read_csv(ROOT / "data/name-that-llm/test.csv")
work = OUT / "smoke"
work.mkdir(parents=True, exist_ok=True)
try:
    ns_s, out_s = run_cells(src, tst, G[:len(tst)], [i30, i32, i34], work=work)
    sub = pd.read_parquet(work / "submission.parquet")
    chg_s = int((np.abs(ns_s["push_lp"] - G[:len(tst)]).max(1) > 0).sum())
    ok_s = len(sub) == len(tst) == 3 and chg_s == 0 and list(sub.columns) == ["id", "model"]
    print(f"  test {len(tst)}행, 셀 출력: {keep(out_s)}")
    print(f"  보정으로 점수가 바뀐 지문 {chg_s}개 (기대 0, 묶음 크기 1) | submission.parquet {sub.shape} {list(sub.columns)} → "
          f"{work / 'submission.parquet'} | {sub.to_dict('records')} -> {'통과' if ok_s else '실패'}")
except Exception as e:  # noqa: BLE001
    ok_s = False
    print(f"  실패: {type(e).__name__}: {e}")
all_ok &= ok_s
print(f"\ncheck_cell 결과: {'모두 같음' if all_ok else '다름 있음'} [{(time.time() - T0) / 60:.1f}분]")
sys.exit(0 if all_ok else 1)
