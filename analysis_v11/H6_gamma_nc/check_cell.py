"""노트북 name_that_llm_v11_H6.ipynb의 후처리 셀(6장 중심화 셀 30, 7장 Sinkhorn 셀 32)을 OOF로 그대로 실행해
sim_h6.py와 같은 예측이 나오는지 확인합니다 (test_lp = 게이트 뒤 OOF G, test.text = 남긴 train text).

- CFG는 노트북 셀 8의 CFG = dict(...)를 그대로 읽습니다(center_gamma 기본값 포함).
- 셀 30에 gamma_cell.py가 글자 그대로 들어 있는지 봅니다.
- 표본: m18(전체 2,699행), m6 seed 0 (sim_h6.py와 같은 난수 규칙 default_rng([crc32("m6"), 0])).
- 비교 기준: sim_h6.py와 같은 계산(gamma_cell.center_by_cluster_gamma + 노트북 sinkhorn_balance, fast_clusters)과
  out/v11/H6/sim_runs.csv의 ba_<군>. center_gamma="const"는 H1 base_lp(v10 BASE)와 비교합니다.
- 작은 test(0·1·2·3·5행)에서도 셀이 죽지 않는지 봅니다.

사용: .venv/bin/python -I -W ignore analysis_v11/H6_gamma_nc/check_cell.py [노트북 경로] > analysis_v11/H6_gamma_nc/logs/check_cell.log
"""
import ast
import contextlib
import io
import json
import sys
import zlib
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "H1_assign"))
from common import (K, LABELS, ROOT, SINKHORN, SINKHORN_MIN_ROWS, AgglomerativeClustering, TfidfVectorizer,  # noqa: E402
                    base_lp, bas, fast_clusters, load_oof, sinkhorn_balance)

NB = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "name_that_llm_v11_H6.ipynb"
nb = json.load(open(NB, encoding="utf-8"))
src = ["".join(c["source"]) for c in nb["cells"]]
i30 = next(i for i, s in enumerate(src) if s.startswith("def topic_clusters("))
i32 = next(i for i, s in enumerate(src) if s.startswith("def sinkhorn_balance("))
i_sub = next(i for i, s in enumerate(src) if s.startswith("submission = pd.DataFrame("))
assert i30 < i32 < i_sub, (i30, i32, i_sub)
GAMMA_SRC = (HERE / "gamma_cell.py").read_text(encoding="utf-8")
cell_has_gamma = GAMMA_SRC in src[i30]
cfg_node = next(n for n in ast.parse(src[8]).body if isinstance(n, ast.Assign) and n.targets[0].id == "CFG")
CFG = eval(compile(ast.Expression(cfg_node.value), "<cfg>", "eval"))
print(f"노트북 {NB.name}: 셀 {i30}(중심화), {i32}(Sinkhorn), {i_sub}(제출). CFG center_gamma={CFG['center_gamma']}, "
      f"cluster_distance={CFG['cluster_distance']}, sinkhorn rho/iters/damping/min_rows="
      f"{CFG['sinkhorn_rho']}/{CFG['sinkhorn_iters']}/{CFG['sinkhorn_damping']}/{CFG['sinkhorn_min_rows']}")
print(f"셀 30에 gamma_cell.py가 글자 그대로 있음: {cell_has_gamma}")
assert (CFG["sinkhorn_rho"], CFG["sinkhorn_iters"], CFG["sinkhorn_damping"], CFG["sinkhorn_min_rows"]) == \
    (SINKHORN["rho"], SINKHORN["n_iter"], SINKHORN["damping"], SINKHORN_MIN_ROWS)

_ns = dict(np=np)
exec(compile(GAMMA_SRC, "gamma_cell.py", "exec"), _ns)
GAMMA_FNS, center_by_cluster_gamma = _ns["GAMMA_FNS"], _ns["center_by_cluster_gamma"]

G, y, train = load_oof()
TEXT, PROMPT = train.text.values, train.prompt_id.values
PROMPTS = np.unique(PROMPT)
P_ROWS = {p: np.where(PROMPT == p)[0] for p in PROMPTS}
SIM = pd.read_csv(ROOT / "out/v11/H6/sim_runs.csv")


def sub_m(rng, m):
    """sim_h6.py(= H1 sim.py)와 같은 코드: 프롬프트마다 m개를 무작위로 남김."""
    keep = []
    for p in PROMPTS:
        r = P_ROWS[p]
        keep.append(rng.choice(r, min(m, len(r)), replace=False))
    return np.sort(np.concatenate(keep))


def sim_pred(S, cl, grp):
    """sim_h6.py의 군 계산 (arm_lp) 그대로. const는 H1 base_lp (v10 BASE)."""
    if grp == "const":
        return base_lp(S, cl).argmax(1)
    lp = center_by_cluster_gamma(S, cl, GAMMA_FNS[grp])
    if len(S) >= SINKHORN_MIN_ROWS:
        lp = sinkhorn_balance(lp, SINKHORN["rho"], SINKHORN["n_iter"], SINKHORN["damping"])
    return lp.argmax(1)


def run_cells(test, test_lp, cfg, cells):
    from sklearn.metrics import balanced_accuracy_score
    ns = dict(np=np, pd=pd, TfidfVectorizer=TfidfVectorizer, AgglomerativeClustering=AgglomerativeClustering,
              balanced_accuracy_score=balanced_accuracy_score, K=K, LABELS=LABELS, CFG=dict(cfg), test=test,
              test_lp=test_lp, eval_lp=G, ng_oof_lp=G, y=y, eval_idx=np.arange(len(y)))
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        for i in cells:
            exec(compile(src[i], f"<cell {i}>", "exec"), ns)
    return ns, buf.getvalue()


all_ok = cell_has_gamma
samples = {"m18": np.arange(len(y)), "m6 seed 0": sub_m(np.random.default_rng([zlib.crc32(b"m6"), 0]), 6)}
csv_key = {"m18": ("m18", 0), "m6 seed 0": ("m6", 0)}
groups = [CFG["center_gamma"]] + [g for g in ("const", "G1", "G2") if g != CFG["center_gamma"]]
for sname, rows in samples.items():
    test = pd.DataFrame(dict(id=train.id.values[rows], text=TEXT[rows]))
    S, yy = G[rows], y[rows]
    cl = fast_clusters(TEXT[rows].tolist(), CFG["cluster_distance"])
    rec = SIM[(SIM.scen == csv_key[sname][0]) & (SIM.seed == csv_key[sname][1])].iloc[0]
    assert int(rec.n) == len(rows), (sname, rec.n, len(rows))
    print(f"\n[{sname}] {len(rows)}행")
    for grp in groups:
        ns, out = run_cells(test, S, dict(CFG, center_gamma=grp), [i30, i32])
        p_nb = ns["final_lp"].argmax(1)
        same_cl = (ns["clusters"] == cl).all()
        p_sim = sim_pred(S, cl, grp)
        n_diff = int((p_nb != p_sim).sum())
        ba_nb = bas(yy, p_nb)
        ref_col = "ba_BASE" if grp == "const" else f"ba_{grp}"
        ba_csv = float(rec[ref_col])
        ok = same_cl and n_diff == 0 and abs(ba_nb - ba_csv) < 1e-12
        all_ok &= ok
        tag = " (노트북 기본값)" if grp == CFG["center_gamma"] else ""
        ref = "v10 BASE (H1 base_lp)" if grp == "const" else f"sim_h6 {grp}"
        lines = [l for l in out.strip().splitlines() if l.startswith(("테스트 묶음", "테스트에 적용", "테스트 지문"))]
        print(f"  center_gamma={grp}{tag}: {ref}와 예측 완전히 같음 {n_diff == 0} (달라진 지문 {n_diff}개) | 군집 라벨 같음 {same_cl} | "
              f"BA 노트북 {ba_nb:.6f}, sim_runs.csv {ref_col} {ba_csv:.6f} -> {'통과' if ok else '실패'}")
        print("    셀 출력: " + " / ".join(lines))

print()
for n in (0, 1, 2, 3, 5):
    t = pd.DataFrame(dict(id=train.id.values[:n], text=TEXT[:n]))
    try:
        ns3, out3 = run_cells(t, G[:n], CFG, [i30, i32])
        res = f"통과, final_lp {ns3['final_lp'].shape} | " + " / ".join(
            l for l in out3.strip().splitlines() if l.startswith(("테스트 묶음", "테스트 지문")))
    except Exception as e:  # noqa: BLE001
        res, all_ok = f"실패: {type(e).__name__}: {e}", False
    print(f"test {n}행: {res}")
print("check_cell 결과: " + ("모두 같음" if all_ok else "다름 있음"))
sys.exit(0 if all_ok else 1)
