"""노트북 name_that_llm_v11_H1.ipynb의 후처리 셀(6장 중심화, 7장 Sinkhorn, 7-1장 할당)을 OOF로 그대로 실행해
sim.py와 같은 예측이 나오는지 확인합니다 (test_lp = 게이트 뒤 OOF G, test.text = train text).

- CFG는 노트북 셀 8의 CFG = dict(...)를 그대로 읽습니다(assign_variant 기본값 포함).
- 노트북의 기본 변형과 나머지 변형 전부를, sim.py의 같은 계산(common.base_lp + variant_pred, fast_clusters)과 비교합니다.
- 작은 test(0·1·2·3·5행)와 묶음이 없는 경우에도 셀이 죽지 않는지 봅니다.

사용: .venv/bin/python -I -W ignore analysis_v11/H1_assign/check_cell.py [노트북 경로] > analysis_v11/H1_assign/logs/check_cell.log
"""
import ast
import contextlib
import io
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from common import (K, LABELS, ROOT, VARIANTS, AgglomerativeClustering, TfidfVectorizer, base_lp, fast_clusters,  # noqa
                    load_oof, sk_bas, variant_pred)

NB = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "name_that_llm_v11_H1.ipynb"
nb = json.load(open(NB, encoding="utf-8"))
src = ["".join(c["source"]) for c in nb["cells"]]
i30 = next(i for i, s in enumerate(src) if s.startswith("def topic_clusters("))
i32 = next(i for i, s in enumerate(src) if s.startswith("def sinkhorn_balance("))
i_as = next(i for i, s in enumerate(src) if s.startswith("# v11-H1: 묶음 안 라벨 중복 없는 할당"))
i_sub = next(i for i, s in enumerate(src) if s.startswith("submission = pd.DataFrame("))
assert i30 < i32 < i_as < i_sub, (i30, i32, i_as, i_sub)
assert src[i_as] == (HERE / "assign_cell.py").read_text(encoding="utf-8").rstrip("\n"), "노트북 셀과 assign_cell.py가 다름"
cfg_node = next(n for n in ast.parse(src[8]).body if isinstance(n, ast.Assign) and n.targets[0].id == "CFG")
CFG = eval(compile(ast.Expression(cfg_node.value), "<cfg>", "eval"))
print(f"노트북 {NB.name}: 셀 {i30}(중심화), {i32}(Sinkhorn), {i_as}(할당), {i_sub}(제출). "
      f"CFG use_assign={CFG['use_assign']}, assign_variant={CFG['assign_variant']}")

_gc = os.environ.get("H1_G_CACHE")
if _gc and Path(_gc).exists():
    z = np.load(_gc, allow_pickle=True)
    G, y, train = z["G"], z["y"], pd.read_pickle(_gc + ".train.pkl")
    print(f"(점검용 캐시 {_gc} 사용)")
else:
    G, y, train = load_oof()


def run_cells(test, test_lp, cfg, cells, quiet=True):
    from sklearn.metrics import balanced_accuracy_score
    ns = dict(np=np, pd=pd, TfidfVectorizer=TfidfVectorizer, AgglomerativeClustering=AgglomerativeClustering,
              balanced_accuracy_score=balanced_accuracy_score, K=K, LABELS=LABELS, CFG=dict(cfg), test=test,
              test_lp=test_lp, eval_lp=G, ng_oof_lp=G, y=y, eval_idx=np.arange(len(y)))
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        for i in cells:
            exec(compile(src[i], f"<cell {i}>", "exec"), ns)
    return ns, buf.getvalue()


test = pd.DataFrame(dict(id=train.id.values, text=train.text.values))
texts = test.text.tolist()

# 1. 노트북 셀 30, 32 (중심화 + Sinkhorn) -> sim.py의 BASE와 같은가
ns, out = run_cells(test, G, dict(CFG, use_assign=False), [i30, i32])
print("[셀 30·32 출력]\n" + "\n".join("  " + l for l in out.strip().splitlines()))
nb_base, nb_cl = ns["final_lp"], ns["clusters"]
cl = fast_clusters(texts, CFG["cluster_distance"])
B = base_lp(G, cl)
ok_cl = (nb_cl == cl).all()
ok_base = np.allclose(nb_base, B, rtol=0, atol=1e-9) and (nb_base.argmax(1) == B.argmax(1)).all()
print(f"군집 라벨 같음 {ok_cl} | BASE 점수 같음(atol 1e-9) {ok_base} | BASE OOF BA {sk_bas(y, B.argmax(1)):.4f}")

# 2. 할당 셀: 변형마다 노트북 셀 출력 vs sim.py
all_ok = ok_cl and ok_base
for v in [CFG["assign_variant"]] + [v for v in VARIANTS if v != CFG["assign_variant"]]:
    ns2 = dict(ns, CFG=dict(CFG, assign_variant=v), final_lp=nb_base.copy())
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        exec(compile(src[i_as], "<assign>", "exec"), ns2)
    p_nb = ns2["final_lp"].argmax(1)
    p_sim = variant_pred(v, B, G, cl, texts)
    same = (p_nb == p_sim).all()
    all_ok &= same
    tag = " (노트북 기본값)" if v == CFG["assign_variant"] else ""
    print(f"{v}{tag}: 예측 완전히 같음 {same} (다른 지문 {(p_nb != p_sim).sum()}개) | OOF BA 노트북 {sk_bas(y, p_nb):.4f}, "
          f"sim {sk_bas(y, p_sim):.4f} | 셀 출력: {buf.getvalue().strip()}")

# 3. 작은 test와 묶음 없음
for n in (0, 1, 2, 3, 5):
    t = test.iloc[:n].reset_index(drop=True)
    try:
        ns3, out3 = run_cells(t, G[:n], CFG, [i30, i32, i_as])
        res = f"통과, final_lp {ns3['final_lp'].shape} | " + " / ".join(out3.strip().splitlines()[-2:])
    except Exception as e:  # noqa
        res, all_ok = f"실패: {type(e).__name__}: {e}", False
    print(f"test {n}행: {res}")
# 묶음이 모두 크기 1 (중심화 끔, 서로 다른 프롬프트 지문 3개)
t = test.iloc[[0, 100, 2000]].reset_index(drop=True)
ns4, out4 = run_cells(t, G[[0, 100, 2000]], dict(CFG, use_centering=False), [i30, i32, i_as])
print("묶음 없음(중심화 끔, 3행): " + out4.strip().splitlines()[-1])
print("check_cell 결과: " + ("모두 같음" if all_ok else "다름 있음"))
sys.exit(0 if all_ok else 1)
