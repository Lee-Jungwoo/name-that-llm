"""v15-B3k 로컬 점검 L1 ~ L4 (design.md 6장): 커널 노트북의 셀 코드를 exec해 OOF 로짓·짝 점수 표를 상수로 넣고 tools/eval/ntl_eval.py와 비교합니다.

- L1 ntl_eval 기준 재현 (블렌드 0.6342, 게이트 뒤 0.6420, SK 0.6446)
- L2 커널 셀(블렌드, 회사 게이트, X 슬롯 정의 셀의 b3_oof_check, Sinkhorn)로 계산한 B3 OOF SK = ntl_eval(몫 w 고정)의 SK (±0.0005), 1순위 다른 지문 수
- L3 커널의 test용 X 슬롯 함수(b3_x_plan → b3_x_cdict → b3_x_apply, 전체 OOF T)에 V11 게이트 뒤 G와 표의 점수를 넣은 결과 = h22lib.redistribute_slots (≤ 1e-9)
- L4 β = 0이면 G′ = G
블렌드·게이트·X 슬롯·Sinkhorn을 이 파일에 새로 쓰지 않습니다. 커널 쪽은 노트북 셀 원문, 비교 쪽은 ntl_eval / h22lib 함수입니다.

사용: .venv/bin/python -I -W ignore analysis_v15/B3k_kernel/local_check.py   (1코어, 약 3분, 로그는 stdout)
"""
import contextlib
import io
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

T0 = time.time()
HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
NB = HERE / "kernel/ntl-v15-b3k.ipynb"
CONF = json.loads((HERE / "b3k_config.json").read_text(encoding="utf-8"))
WORK = ROOT / "out/v15/B3k/local_check"
WORK.mkdir(parents=True, exist_ok=True)
os.environ.update(MPLBACKEND="Agg", NTL_INPUT=str(ROOT / "data"), NTL_WORK=str(WORK), NTL_CFG="{}")
sys.path.insert(0, str(ROOT / "tools/eval"))
import ntl_eval as E  # noqa: E402

ok = True


def check(name, cond, detail=""):
    global ok
    ok &= bool(cond)
    print(f"{'PASS' if cond else 'FAIL'} {name} {detail}", flush=True)


cells = ["".join(c["source"]) for c in json.load(open(NB, encoding="utf-8"))["cells"] if c["cell_type"] == "code"]
pick = lambda head: next(s for s in cells if s.startswith(head))
C_CFG, C_BLEND, C_GATE = pick("import gc, glob, json"), pick("import itertools"), pick("from scipy.special import log_softmax, logsumexp")
C_XDEF, C_CENTER, C_SK = pick("# v15-B3k: X 슬롯 재분배 정의"), pick("def topic_clusters"), pick("def sinkhorn_balance")

# ---------------------------------------------------------------- 비교 쪽: ntl_eval
B = E.Base()
y = B.y
T = {k: B.best_t(v) for k, v in B.raw.items()}
L = {k: E.lsm(v, T[k]) for k, v in B.raw.items()}
r0 = B.run(L, E.FIXED)
got = dict(blend=E.wba(y, r0["blend"]), gate=E.wba(y, r0["gate"]), sk=E.wba(y, r0["sk"]))
check("L1 ntl_eval 기준 재현", all(abs(got[k] - E.REF[k]) <= 0.0005 for k in got), f"블렌드 {got['blend']:.4f} 게이트 뒤 {got['gate']:.4f} SK {got['sk']:.4f}")
name, cand, have, cfolds, src = E.load_cand(CONF["cand"], B)
tc = B.best_t(cand)
w = CONF["w"]
wt = dict(E.FIXED)
wt["lora"] = round(wt["lora"] - w, 4)
wt["cand"] = w
rr = B.run(dict(L, cand=E.lsm(cand, tc)), wt)
X = E.XSlot(B, CONF["xslot"], "avail")
TN, G2, st, nx = X.fit(rr["gate_lp"])
ref = dict(blend=E.wba(y, rr["blend"]), gate=E.wba(y, rr["gate"]), gate_x=E.wba(y, G2.argmax(1)), sk_pred=E.sinkhorn_balance(G2, **E.SK).argmax(1))
ref["sk"] = E.wba(y, ref["sk_pred"])
print(f"ntl_eval (w {w} 고정 + X 슬롯): 블렌드 {ref['blend']:.4f} 게이트 뒤 {ref['gate']:.4f} X 슬롯 뒤 {ref['gate_x']:.4f} SK {ref['sk']:.4f} | "
      f"X {st['used']} / {st['x']}, 순서쌍 {st['got']} / {st['need']} | {time.time() - T0:.0f}초")

# ---------------------------------------------------------------- 커널 쪽: 노트북 셀 원문을 exec
train = pd.read_csv(ROOT / "data/name-that-llm/train.csv")
train["text"] = train["text"].astype(str)
test = pd.read_csv(ROOT / "data/name-that-llm/test.csv")
test["text"] = test["text"].fillna("").astype(str)
assert (train.id.astype(str).values == B.ids).all(), "train 순서가 기준 OOF와 다릅니다."
G = {"__name__": "__b3k_local__"}
buf = io.StringIO()
with contextlib.redirect_stdout(buf):
    exec(compile(C_CFG, "<cell CFG>", "exec"), G)
    cv_folds = [(np.where(B.fold != k)[0], np.where(B.fold == k)[0]) for k in range(5)]
    v10 = np.load(ROOT / "analysis_v10/oof_v10.npz", allow_pickle=True)
    G.update(train=train, test=test, y=y, cv_folds=cv_folds, holdout_idx=cv_folds[0][1],
             oof_ng=B.raw["ng"], ng_test=B.raw["ng"][:3], lora_oof=B.raw["lora"], lora_test=B.raw["lora"][:3],
             deb_oof=B.raw["deb"], deb_test=B.raw["deb"][:3], b8_oof=cand.astype(np.float32), b8_test=cand[:3].astype(np.float32))
    exec(compile(C_BLEND, "<cell blend>", "exec"), G)
    exec(compile(C_GATE, "<cell gate>", "exec"), G)
    if "torch" not in G:  # 평가용 venv에는 torch가 없습니다. 이 점검은 교차 인코더를 돌리지 않으므로(순전파는 CPU smoke에서 봄) 클래스 정의만 통과시킵니다
        import types
        G.update(torch=types.SimpleNamespace(no_grad=lambda: (lambda f: f)), nn=types.SimpleNamespace(Module=object))
    exec(compile(C_XDEF, "<cell xdef>", "exec"), G)
    exec(compile(C_CENTER, "<cell center>", "exec"), G)
    exec(compile(C_SK, "<cell sinkhorn>", "exec"), G)
log_txt = buf.getvalue()
print("커널 셀 출력(일부):", [l for l in log_txt.splitlines() if "온도" in l or "고정한 가중치" in l or l.startswith("OOF BA")])
CFG = G["CFG"]
check("커널 상수 = b3k_config.json", CFG["b3_w"] == w and {k: float(v) for k, v in CFG["b3_x_T"].items()} == CONF["T_full"]
      and G["weights"] == {"ng": 0.2, "lora": round(0.6 - w, 4), "deb": 0.2, "b8": w}, f"가중치 {G['weights']} | T {CFG['b3_x_T']}")
check("커널 분기 온도 = ntl_eval", (G["T_NG"], G["T_LORA"], G["T_DEB"], G["T_B8"]) == (T["ng"], T["lora"], T["deb"], tc),
      f"{(G['T_NG'], G['T_LORA'], G['T_DEB'], G['T_B8'])}")
t1 = time.time()
with contextlib.redirect_stdout(io.StringIO()):
    rk = G["b3_oof_check"](ROOT / CONF["xslot"].split("=")[1],
                           lambda lp: G["sinkhorn_balance"](lp, CFG["sinkhorn_rho"], CFG["sinkhorn_iters"], CFG["sinkhorn_damping"]))
print(f"커널 셀 (b3_oof_check): 블렌드 {rk['blend']:.4f} 게이트 뒤 {rk['gate']:.4f} X 슬롯 뒤 {rk['gate_x']:.4f} SK {rk['sk']:.4f} | "
      f"X {rk['stat']['used']} / {rk['stat']['x']}, 순서쌍 {rk['stat']['got']} / {rk['stat']['need']} | 묶음 {rk['clusters']}개 | {time.time() - t1:.0f}초")
d = {k: rk[k] - ref[k] for k in ("blend", "gate", "gate_x", "sk")}
ndiff = int((rk["pred_sk"] != ref["sk_pred"]).sum())
check("L2 커널 경로 B3 OOF SK = ntl_eval SK (±0.0005)", abs(d["sk"]) <= 0.0005,
      f"커널 {rk['sk']:.6f} / ntl_eval {ref['sk']:.6f} / 차이 {d['sk']:+.6f} | SK 1순위 다른 지문 {ndiff}개")
check("L2 단계별 (블렌드, 게이트 뒤, X 슬롯 뒤) ±0.0005", max(abs(d[k]) for k in ("blend", "gate", "gate_x")) <= 0.0005,
      " ".join(f"{k} {d[k]:+.6f}" for k in ("blend", "gate", "gate_x")))
check("L2 로그 값(w_grid.log·select_w.py)과도 같음", abs(rk["sk"] - CONF["expect"]["sk"]) <= 0.0005 and abs(rk["gate_x"] - CONF["expect"]["gate_x"]) <= 0.0005,
      f"기대 SK {CONF['expect']['sk']}")
check("L2 X 슬롯 수·순서쌍 수·T가 ntl_eval과 같음 (커널 topic_clusters = fast_clusters 분할)",
      rk["stat"]["used"] == st["used"] and rk["stat"]["x"] == st["x"] and rk["stat"]["need"] == st["need"] and rk["stat"]["got"] == st["got"]
      and rk["T_nested"] == {k: [float(v) for v in t] for k, t in TN.items()} and rk["T_full"] == CONF["T_full"],
      f"nested T {rk['T_nested']} | 전체 OOF T {rk['T_full']}")
# 커널은 8B OOF 로짓을 float32로 둡니다(4B LoRA·DeBERTa 분기와 같음). ntl_eval은 후보를 float64로 바꿔 log-softmax를 계산하므로
# 같은 값에서 자릿수 차이(log-softmax 한 번에 약 2e-6)가 납니다. 그래서 허용값은 1e-5이고, 1순위가 같은지는 위에서 따로 봅니다.
check("L2 게이트 뒤 log 확률 최대 차이 (커널 eval_lp − ntl_eval gate_lp) < 1e-5 (float32 대 float64)", np.abs(G["eval_lp"] - rr["gate_lp"]).max() < 1e-5,
      f"{np.abs(G['eval_lp'] - rr['gate_lp']).max():.2e} | X 슬롯 뒤 {np.abs(rk['G2'] - G2).max():.2e} | 게이트 뒤 1순위 다른 지문 "
      f"{int((G['eval_lp'].argmax(1) != rr['gate_lp'].argmax(1)).sum())}개, X 슬롯 뒤 {int((rk['G2'].argmax(1) != G2.argmax(1)).sum())}개")

# ---------------------------------------------------------------- L3, L4: test용 X 슬롯 함수 대 h22lib (V11 게이트 뒤 G, 표가 모든 짝을 가짐)
h = X.h
G0 = r0["gate_lp"]
Tdict = {k: float(v) for k, v in CONF["T_full"].items()}
st_k, nA, pairs, capped = G["b3_x_plan"](G0, X.cl18)
s = np.array([X.xs.s[(i, j, n)] for i, j, n in pairs])
c = G["b3_x_cdict"](pairs, s)
Gk, zx_k = G["b3_x_apply"](G0, st_k, c, Tdict, CFG["b3_x_beta"])
st_l, _ = h.partner_struct(G0, X.cl18, np.arange(B.n))
Gl = h.redistribute_slots(G0, h.zvals(st_l, X.xs), Tdict, h.BETA)
nX = sum(len(st_k[n][0]) for n in h.NAMES)
check("L3 커널 test용 X 슬롯 함수 = h22lib.redistribute_slots (전체 OOF T)", np.abs(Gk - Gl).max() <= 1e-9 and not capped and CFG["b3_x_beta"] == h.BETA,
      f"최대 차이 {np.abs(Gk - Gl).max():.2e} | X {nX}개 (기대 393), 순서쌍 {len(pairs)}개, 1순위 바뀐 지문 {int((Gk.argmax(1) != G0.argmax(1)).sum())}개")
check("L3 X 슬롯 수 = H22 설계 2.2절 (gem 171, glm 114, fg53 52, fgfl 56)", {n: len(st_k[n][0]) for n in h.NAMES} == dict(gem=171, glm=114, fg53=52, fgfl=56),
      str({n: len(st_k[n][0]) for n in h.NAMES}))
check("L3 짝 상대를 줄이는 안전 장치: 순서쌍 수가 cap보다 한참 작음", len(pairs) < CFG["b3_x_pair_cap"] / 10
      and max(len(js) for n in h.NAMES for js in st_k[n][2]) <= CFG["b3_x_partner_cap"], f"순서쌍 {len(pairs)}, 짝 상대 최대 {max(len(js) for n in h.NAMES for js in st_k[n][2])}")
G00, _ = G["b3_x_apply"](G0, st_k, c, Tdict, 0.0)
check("L4 β = 0이면 G′ = G", int((G00.argmax(1) != G0.argmax(1)).sum()) == 0 and np.abs(G00 - G0).max() < 1e-9, f"최대 차이 {np.abs(G00 - G0).max():.2e}")
# 짝 상대 줄이기 경로도 한 번 실행 (cap을 낮춰서): 줄인 뒤에도 필요한 두 순서가 모두 목록에 있어야 함
CFG.update(b3_x_pair_cap=10, b3_x_partner_cap=1)
st_c, _, pairs_c, cap_c = G["b3_x_plan"](G0, X.cl18)
pc = set(pairs_c)
check("안전 장치 실행: 짝 상대 1개로 줄임, 두 순서 모두 있음", cap_c and max(len(js) for n in h.NAMES for js in st_c[n][2]) == 1
      and all((j, i, n) in pc for i, j, n in pairs_c), f"순서쌍 {len(pairs_c)}개")
CFG.update(b3_x_pair_cap=20000, b3_x_partner_cap=8)
# b3_gate_path(test 경로 게이트)가 게이트 셀의 test_lp와 같은 값을 내는지 (test 3행 = OOF 앞 3행 로짓)
gp = G["b3_gate_path"](G["test_lps"], G["weights"])
check("b3_gate_path = 게이트 셀의 test 게이트 뒤 값", np.abs(gp - G["test_lp"]).max() < 1e-9, f"최대 차이 {np.abs(gp - G['test_lp']).max():.2e}")

print(f"\n== 로컬 점검 {'통과' if ok else '실패'} == {time.time() - T0:.0f}초")
print("### B3K LOCAL CHECK 끝" if ok else "### B3K LOCAL CHECK 실패")
sys.exit(0 if ok else 1)
