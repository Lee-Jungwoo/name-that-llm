"""v15-H10 5장 (iii) 대리 전이: 넓힌 대리 B 6,295행에서 v15 경로 대 v15 + FAM 더하기 경로. CPU, 모델 없음.

계산은 R15 r15_eval.py 2·3절 방식: H3n 커널 노트북 사본(analysis_v15/R15_h3m_proxy/ref/ntl-v15-h3n.ipynb)의 셀 원문을 exec해
h3k_gate_path(블렌드 → 회사 게이트, 게이트 입력은 기준 세 분기)와 h3k_final_path(G2 중심화 → Sinkhorn)를 씁니다. lora 자리 OOF는 v15 4B(저장 lora4_oof).
FAM 대리 로짓 = OOF 전체로 맞춘 LR의 log 확률(h10_feats.py), 온도 = 커널 best_temperature(FAM OOF log 확률, y).
몫 w는 0.1·0.2·0.3을 모두 계산하고, 판정 입력은 w* = OOF nested가 가장 많이 고른 몫(인자, 같으면 작은 쪽)입니다. w* = 0이면 경로가 v15와 같습니다.
bootstrap: tools/eval/proxy_boot.py paired_group_boot, R7 고친 프롬프트 키, 2,000회.
사용: .venv/bin/python -I -W ignore analysis_v15/H10_family_lm/h10_proxy.py --wstar 0.2 [--cand FAM] [--dir out/v15/H10]
"""
import argparse
import ast
import contextlib
import hashlib
import io
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

T0 = time.time()
ROOT = Path(__file__).resolve().parents[2]
ap = argparse.ArgumentParser()
ap.add_argument("--wstar", type=float, required=True)
ap.add_argument("--cand", default="FAM")
ap.add_argument("--dir", default=str(ROOT / "out/v15/H10"))
a = ap.parse_args()
D = Path(a.dir)
OUT = D / "eval"
OUT.mkdir(parents=True, exist_ok=True)
NB, NB_MD5 = ROOT / "analysis_v15/R15_h3m_proxy/ref/ntl-v15-h3n.ipynb", "32d255d0c451cfc7cca18ec2bc731ab5"
SAVED, SAVED_MD5 = ROOT / "out/v15/H3n/proxy_ds/h3k_proxy_saved.npz", "4bd31110686fd30757191426c977b2fc"
os.environ.update(MPLBACKEND="Agg", NTL_INPUT=str(ROOT / "data"), NTL_WORK=str(OUT / "nbwork"), NTL_CFG="{}")
(OUT / "nbwork").mkdir(exist_ok=True)
sys.path.insert(0, str(ROOT / "tools/eval"))
import ntl_eval as E  # noqa: E402
from proxy_boot import bas, paired_group_boot  # noqa: E402

K = 18
ok = True


def check(name, cond, detail=""):
    global ok
    ok &= bool(cond)
    print(f"{'PASS' if cond else 'FAIL'} {name} {detail}", flush=True)


md5 = lambda p: hashlib.md5(Path(p).read_bytes()).hexdigest()
check("노트북 사본 md5", md5(NB) == NB_MD5)
check("대리 저장 로짓 md5 (H3n·R15와 같은 파일)", md5(SAVED) == SAVED_MD5)
B = E.Base()
y = B.y
train = pd.read_csv(ROOT / "data/name-that-llm/train.csv")
train["text"] = train["text"].astype(str)
test = pd.read_csv(ROOT / "data/name-that-llm/test.csv")
test["text"] = test["text"].fillna("").astype(str)
assert (train.id.astype(str).values == B.ids).all()
sv = np.load(SAVED)
assert (sv["oof_ids"] == B.ids).all()
cells = ["".join(c["source"]) for c in json.load(open(NB, encoding="utf-8"))["cells"] if c["cell_type"] == "code"]
pick_cell = lambda head: next(s_ for s_ in cells if s_.startswith(head))
C_CFG, C_BLEND, C_GATE = pick_cell("import gc, glob, json"), pick_cell("import itertools"), pick_cell("from scipy.special import log_softmax, logsumexp")
C_CENTER, C_SK, C_RUN, C_SUM = pick_cell("def topic_clusters"), pick_cell("def sinkhorn_balance"), pick_cell("# v15-H3k: lora 자리"), pick_cell("# v15-H3k: 요약")
defs_only = lambda src: "\n\n".join(ast.get_source_segment(src, n) for n in ast.parse(src).body if isinstance(n, ast.FunctionDef))
G = {"__name__": "__h10_proxy__"}
l4_oof = sv["lora4_oof"].astype(np.float32)  # 커널·R15 h3k_proxy_eval과 같은 dtype (float64로 바꾸면 게이트 뒤 1행이 달라짐, dry 점검)
buf = io.StringIO()
with contextlib.redirect_stdout(buf):
    exec(compile(C_CFG, "<cell CFG>", "exec"), G)
    cv_folds = [(np.where(B.fold != kk)[0], np.where(B.fold == kk)[0]) for kk in range(5)]
    G.update(train=train, test=test, y=y, cv_folds=cv_folds, holdout_idx=cv_folds[0][1], oof_ng=B.raw["ng"], ng_test=B.raw["ng"][:3],
             lora_oof=l4_oof, lora_test=l4_oof[:3], deb_oof=B.raw["deb"], deb_test=B.raw["deb"][:3])
    for src_, nm_ in ((C_BLEND, "blend"), (C_GATE, "gate"), (C_CENTER, "center"), (C_SK, "sinkhorn")):
        exec(compile(src_, f"<cell {nm_}>", "exec"), G)
    exec(compile(defs_only(C_RUN), "<cell run defs>", "exec"), G)
    exec(compile(defs_only(C_SUM), "<cell summary defs>", "exec"), G)
print(f"셀 온도 ng {G['T_NG']} / lora(v15 4B) {G['T_LORA']} / deb {G['T_DEB']} | 가중치 {G['weights']} | 4B OOF = ntl_eval lora_logits: "
      f"{np.allclose(l4_oof, B.raw['lora'], atol=1e-5)}")
check("셀 가중치 = v15 (ng 0.2 / lora 0.6 / deb 0.2)", G["weights"] == {"ng": 0.2, "lora": 0.6, "deb": 0.2}, str(G["weights"]))

cz = np.load(D / "cand" / f"{a.cand}.npz")
pz = np.load(D / "cand" / f"{a.cand}_proxy.npz")
assert (cz["ids"].astype(str) == B.ids).all() and (pz["ids"].astype(str) == sv["ids"].astype(str)).all() and (pz["y"] == sv["y"]).all()
T_F = G["best_temperature"](cz["oof"], y)
pok = pz["ok"].astype(bool)
print(f"{a.cand}: OOF 온도(커널 best_temperature) {T_F} | 대리 행 {int(pok.sum())}/{len(pok)} | 단독 대리 BA {bas(sv['y'][pok], pz['lp'][pok].argmax(1)):.4f}")
lsn = G["log_softmax_np"]
m_ = pok
Sx = {k: (sv[k][:, m_] if k == "lora4_folds" else sv[k][m_]) for k in ("ids", "y", "part", "ng", "deb", "lora4_folds", "G3")}
full = bool(pok.all())
l4_px = Sx["lora4_folds"].mean(0)
lp = dict(ng=lsn(Sx["ng"], G["T_NG"]), deb=lsn(Sx["deb"], G["T_DEB"]), lora=lsn(l4_px, G["T_LORA"]))
G_v15 = G["h3k_gate_path"](lp, G["weights"], G["gate_oof_lps"])
h41 = pd.read_parquet(ROOT / "out/v14/H41/proxy/h41_proxy.parquet")
ov = pd.read_parquet(ROOT / "out/v15/R7/proxy/r7_h41_overlap.parquet")
new = pd.read_parquet(ROOT / "out/v15/R7/proxy/r7_proxy.parquet")
meta = pd.concat([pd.DataFrame(dict(id=h41.id.astype(str).values, key=ov.prompt_key.values, text=h41.text.astype(str).values)),
                  pd.DataFrame(dict(id=new.id.astype(str).values, key=new.prompt_key.values, text=new.text.astype(str).values))],
                 ignore_index=True).set_index("id").loc[Sx["ids"].astype(str)]
cl = sv["clusters_B"] if full else G["topic_clusters"](meta.text.tolist(), G["CFG"]["cluster_distance"])
pred = dict(v15=G["h3k_final_path"](G_v15, cl=cl), v15_gate=G_v15.argmax(1))
g3d = int((G_v15.argmax(1) != Sx["G3"].argmax(1)).sum())
nd = int((pred["v15"] != sv["pred_v15_B"]).sum()) if full else None
n = len(Sx["y"])
check("배선: v15 경로 게이트 뒤 1순위 = 저장 G3 (다른 행 0)" + (", 끝 1순위가 저장값과 다른 행 ≤ 0.2%" if full else " (부분 표본: 끝 비교 없음)"),
      g3d == 0 and (nd is None or nd <= 0.002 * n), f"게이트 뒤 다른 행 {g3d}, 끝 다른 행 {nd} | 묶음 {'저장 B' if full else 'topic_clusters로 새로'} {len(np.unique(cl))}개")
lpF = lsn(pz["lp"][m_], T_F)
for w in (0.1, 0.2, 0.3):
    wt = dict(G["weights"])
    wt["lora"] = round(wt["lora"] - w, 4)
    wt["h10"] = w
    Gw = G["h3k_gate_path"](dict(lp, h10=lpF), wt, G["gate_oof_lps"])
    pred[f"w{w}"], pred[f"w{w}_gate"] = G["h3k_final_path"](Gw, cl=cl), Gw.argmax(1)
yv, key, part = Sx["y"], meta.key.values, Sx["part"]
print(f"\n== 대리 B {n:,}행 (H41 {int((part == 0).sum()):,} + 새 행 {int((part == 1).sum()):,}), 프롬프트(고친 키) {len(set(key)):,}개, paired bootstrap 2,000회. Δ = 뒤 − 앞")
print("| 비교 | ΔBA | 95% 구간 | P(Δ > 0) | 고침 / 망침 | f | 대리 BA | 행 / 프롬프트 |\n|---|:-:|:-:|:-:|:-:|:-:|:-:|:-:|")
R = {}
for nm_, pa, pb, keep in ([(f"v15 + {a.cand} w {w} − v15" + (" (w*, 판정 입력)" if abs(w - a.wstar) < 1e-9 else ""), "v15", f"w{w}", None) for w in (0.1, 0.2, 0.3)]
                          + [(f"게이트 뒤(후처리 전) w {a.wstar}", "v15_gate", f"w{a.wstar}_gate", None)] * (a.wstar > 0)
                          + [(f"w {a.wstar}, H41 부분", "v15", f"w{a.wstar}", part == 0), (f"w {a.wstar}, 새 행 부분", "v15", f"w{a.wstar}", part == 1)] * (a.wstar > 0)):
    kp = np.ones(n, bool) if keep is None else keep
    rb = paired_group_boot(yv[kp], pred[pa][kp], pred[pb][kp], key[kp], K)
    rb.pop("deltas")
    rb["f"] = rb["diff"] / rb["n"]
    R[nm_] = rb
    print(f"| {nm_} | {rb['delta']:+.4f} | [{rb['lo']:+.4f}, {rb['hi']:+.4f}] | {rb['p_pos']:.3f} | {rb['fix']} / {rb['broke']} | {rb['f']:.4f} | "
          f"{rb['ba_a']:.4f} → {rb['ba_b']:.4f} | {rb['n']:,} / {rb['n_groups']:,} |")
if a.wstar <= 0:
    reading, line = "w* = 0 (OOF nested가 더하지 않음을 고름) → 대리 경로가 v15와 같음", None
    m = None
else:
    m = R[next(k for k in R if "판정 입력" in k)]
    reading = "대리로 넘어감 (P ≥ 0.90)" if m["p_pos"] >= 0.90 else ("안 넘어감 (P ≤ 0.10)" if m["p_pos"] <= 0.10 else "못 가림 (0.10 < P < 0.90)")
print(f"\n해석(design.md 5장, 미리 적음): {reading}")
line = (f"대리 입력: v15 + {a.cand} w* {a.wstar} − v15, 대리 B {n:,}행" + (f" ΔBA {m['delta']:+.4f} [{m['lo']:+.4f}, {m['hi']:+.4f}] P(Δ > 0) {m['p_pos']:.3f} "
        f"고침 {m['fix']} / 망침 {m['broke']} f {m['f']:.4f}" if m else "") + f" → \"{reading}\" | 배선 게이트 뒤 다른 행 {g3d}, 끝 {nd}")
print(line)
json.dump(dict(cmp=R, reading=reading, line=line, wstar=a.wstar, T_F=T_F, rows=n, full=full), open(OUT / f"h10_proxy_{a.cand}.json", "w", encoding="utf-8"),
          ensure_ascii=False, indent=1, default=float)
print(f"{time.time() - T0:.0f}초")
print("### H10 PROXY 끝" if ok else "### H10 PROXY: 확인 실패 있음")
sys.exit(0 if ok else 1)
