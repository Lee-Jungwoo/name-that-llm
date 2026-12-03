"""실험 14-H34 할당 셀(assign34_cell.py) 점검 (design.md 9장). CPU만.

- 셀 파일을 exec해 (k_big, τ)_full(out/v14/H34/sel_d0.json full.SEL)을 모든 지문에 적용한 예측이 sim 코드(h34lib.Assigner) 예측과 같은지
  (바뀐 지문 0): m18(2,699행), merge_m12_f0.3 seed 0, mvar seed 0 (새 난수 default_rng([crc32("h29_" + 이름), 0]), sim_h34.py와 같은 표본).
  final_lp = h24lib.path_lp(G, 묶음) (셀 32 뒤 값), m18·merge는 묶음을 넘기고(merge는 텍스트로 만들 수 없음),
  mvar는 셀이 노트북 topic_clusters(v11 셀 30 함수)로 직접 만들게 둡니다(fast_clusters와 분할이 같은지도 봄).
- 작은 test(0·1·2·3·5행)에서 죽지 않는지 (full, 강제 soft k 2 τ 1, hard k 2, off).
- 묶음 크기 분포 줄 출력 (off여도 출력).

사용: .venv/bin/python -I -W ignore analysis_v14/H34_big_soft/check34_cell.py [--selftest]
"""
import argparse
import ast
import contextlib
import io
import json
import sys
import time
import traceback
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from h34lib import (CLUSTER_DISTANCE, ZERO, Assigner, Sampler, bas, cname, eval_plain_sample, eval_rng, fast_clusters,  # noqa: E402
                    load_all, load_full, path_lp, OUT, ROOT)
from common import AgglomerativeClustering, TfidfVectorizer  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--selftest", action="store_true")
args = ap.parse_args()
T0 = time.time()
DONE, FAIL = "### H34 셀 점검 끝", "### H34 셀 점검 실패"
CELL = (HERE / "assign34_cell.py").read_text(encoding="utf-8")


def log(*a):
    print(*a, flush=True)


def nb_topic_clusters():
    nb = json.load(open(ROOT / "name_that_llm_v11.ipynb", encoding="utf-8"))
    src = "".join(nb["cells"][30]["source"])
    assert src.startswith("def topic_clusters(")
    node = next(n for n in ast.parse(src).body if isinstance(n, ast.FunctionDef) and n.name == "topic_clusters")
    ns = dict(np=np, TfidfVectorizer=TfidfVectorizer, AgglomerativeClustering=AgglomerativeClustering)
    exec(compile(ast.Module(body=[node], type_ignores=[]), "<v11 cell 30>", "exec"), ns)
    return ns["topic_clusters"]


def to_cfg(c):
    if c[0] == "Z":
        return dict(assign34_mode="off", assign34_k=18, assign34_tau=1.0)
    return dict(assign34_mode="soft" if c[0] == "S" else "hard", assign34_k=int(c[1]), assign34_tau=float(c[2]) if c[0] == "S" else 1.0)


def run_cell(test, final_lp, cfg, clusters=None, topic_clusters=None):
    ns = dict(np=np, pd=pd, K=18, test=test, final_lp=final_lp, CFG=dict(cluster_distance=CLUSTER_DISTANCE, **cfg),
              topic_clusters=topic_clusters)
    if clusters is not None:
        ns["clusters"] = clusters
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        exec(compile(CELL, "assign34_cell.py", "exec"), ns)
    return ns, buf.getvalue().strip()


def main():
    full = ZERO if args.selftest else load_full()
    cfg = to_cfg(full)
    log(f"== H34 셀 점검{' — SELFTEST (full = ZERO)' if args.selftest else ''}: (k_big, τ)_full = {cname(full)} -> CFG {cfg}")
    tc = nb_topic_clusters()
    X = load_all()
    G, y, fold, PROMPT, TEXT, train = X["G"], X["y"], X["fold"], X["PROMPT"], X["TEXT"], X["train"]
    sm = Sampler(y, PROMPT, TEXT)
    all_ok = True
    for name in ("m18", "merge_m12_f0.3", "mvar"):
        t = time.time()
        rows, merge = eval_plain_sample(sm, name, eval_rng(name, 0))
        cl = sm.apply_merge(fast_clusters(TEXT[rows].tolist(), CLUSTER_DISTANCE), rows, merge)
        L = path_lp(G[rows], cl)
        test = pd.DataFrame(dict(id=train.id.values[rows], text=TEXT[rows]))
        ns, out = run_cell(test, L.copy(), cfg, clusters=None if name == "mvar" else cl, topic_clusters=tc)
        same_part = True
        if name == "mvar":
            ct = pd.crosstab(ns["clusters"], cl).astype(bool)
            same_part = bool(ct.sum(1).max() == 1 and ct.sum(0).max() == 1)
        A = Assigner(L, cl)
        p_ref = A.pred(full)
        p_cell = ns["final_lp"].argmax(1)
        nd = int((p_cell != p_ref).sum())
        yy = y[rows]
        pB = L.argmax(1)
        chg = int((p_cell != pB).sum())
        okb = pB == yy
        fix, brk = int(((p_cell != pB) & (p_cell == yy) & ~okb).sum()), int(((p_cell != pB) & okb & (p_cell != yy)).sum())
        ok = nd == 0 and same_part
        all_ok &= ok
        log(f"\n[{name} seed 0] {len(rows)}행, 묶음 {len(np.unique(cl))}개{' (merge 뒤)' if merge else ''} ({time.time() - t:.0f}초)")
        if name == "mvar":
            log(f"  셀이 만든 topic_clusters와 fast_clusters 분할 같음: {same_part}")
        log(f"  셀 대 h34lib Assigner ({cname(full)}, 모든 지문): 예측이 다른 지문 {nd}개 (기준 0) -> {'통과' if ok else '실패'}")
        log(f"  BASE 대비: 바뀐 지문 {chg}개 / {len(rows)}개, 고침 {fix} / 망침 {brk} | BA {bas(yy, pB):.4f} → {bas(yy, p_cell):.4f} "
            f"(Δ {bas(yy, p_cell) - bas(yy, pB):+.4f})")
        log("  셀 출력: " + " / ".join(out.splitlines()))
    log("")
    cfgs = [("full", cfg), ("soft k2 τ1", dict(assign34_mode="soft", assign34_k=2, assign34_tau=1.0)),
            ("hard k2", dict(assign34_mode="hard", assign34_k=2, assign34_tau=1.0)), ("off", dict(assign34_mode="off"))]
    for n in (0, 1, 2, 3, 5):
        for lab, c in cfgs:
            t = pd.DataFrame(dict(id=train.id.values[:n], text=TEXT[:n]))
            try:
                ns, out = run_cell(t, G[:n].copy(), c, topic_clusters=tc)
                res = f"통과, final_lp {ns['final_lp'].shape} | " + " / ".join(out.splitlines())
                has = "H34 묶음 크기 분포" in out
                if not has:
                    res, all_ok = res + " [분포 줄 없음: 실패]", False
            except Exception as e:  # noqa: BLE001
                res, all_ok = f"실패: {type(e).__name__}: {e}", False
            log(f"test {n}행 [{lab}]: {res}")
    log(f"\ncheck34_cell 결과: {'모두 같음' if all_ok else '다름 있음'} [{(time.time() - T0) / 60:.1f}분]")
    if not all_ok:
        log(FAIL)
        sys.exit(1)
    log(DONE)


if __name__ == "__main__":
    try:
        main()
    except SystemExit:
        raise
    except BaseException:
        traceback.print_exc()
        print(FAIL, flush=True)
        sys.exit(1)
