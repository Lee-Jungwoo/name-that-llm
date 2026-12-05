"""재는 일 v15-R15 평가 (design.md 4장). CPU, 모델 없음.

  0. Colab 출력 확인: 끝 표시, fold 모델 10개, 어댑터 md5, 표본이 모든 모델에서 같음
  1. 재현 점검(4.1): fold 모델마다 Colab 검증 로짓 대 PC OOF(시드 42 out/v15/H3/oof.npz, 시드 1042 out/v15/H3/s1042/oof.npz)
     1순위 일치율·BA·로짓 차이. 조건: 10개 모두 ≥ 0.98
  2. 대리 경로(4.2): H3n 커널 노트북 사본(ref/ntl-v15-h3n.ipynb)의 셀 원문을 exec (analysis_v15/H3k_kernel/local_check.py 방식).
     h3k_proxy_eval(S, 저장 n-gram, 저장 DeBERTa, H3m 대리 로짓 = 시드별 fold 평균의 평균) → v15 경로·H3m 경로.
     lora 자리 OOF(온도·게이트 특화 분류기)는 PC 두 시드 평균 out/v15/H3/s1042/oof_mean2.npz. 산출은 h3k_proxy.npz와 같은 형식(r15_xeval.py가 읽음)
  3. bootstrap(4.3): tools/eval/proxy_boot.py paired_group_boot, R7 고친 프롬프트 키, 2,000회. 표와 해석 줄은 analysis_v15/H3n_kernel/h3n_eval.py 1절 사본
  4. 참고(4.5): 단독 대리 BA, nf4(Colab) 대 fp16(H3k) 대리 로짓, 라벨별 recall, 시간
블렌드·게이트·Sinkhorn·bootstrap을 새로 쓰지 않습니다.

사용: .venv/bin/python -I -W ignore analysis_v15/R15_h3m_proxy/r15_eval.py [--r15 out/v15/R15] [--out out/v15/R15/eval] [--smoke]
  --smoke: C2·C3 점검(make_fake_c2.py가 만든 가짜 Colab 출력). 0절의 로그·md5 확인을 건너뛰고 H3k 커널 값과 비교하는 줄을 찍음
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
HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
ap = argparse.ArgumentParser()
ap.add_argument("--r15", default=str(ROOT / "out/v15/R15"))
ap.add_argument("--out", default=str(ROOT / "out/v15/R15/eval"))
ap.add_argument("--smoke", action="store_true")
a = ap.parse_args()
RD, OUT = Path(a.r15), Path(a.out)
OUT.mkdir(parents=True, exist_ok=True)
NB = HERE / "ref/ntl-v15-h3n.ipynb"
NB_MD5 = "32d255d0c451cfc7cca18ec2bc731ab5"  # analysis_v15/H3n_kernel/kernel/ntl-v15-h3n.ipynb (12-06 02:50 복사)
SAVED = ROOT / "out/v15/R15/proxy_ds/h3k_proxy_saved.npz"
CAND = "H3m2=out/v15/H3/s1042/oof_mean2.npz:oof"
os.environ.update(MPLBACKEND="Agg", NTL_INPUT=str(ROOT / "data"), NTL_WORK=str(OUT / "nbwork"), NTL_CFG="{}")
(OUT / "nbwork").mkdir(exist_ok=True)
sys.path.insert(0, str(ROOT / "tools/eval"))
import ntl_eval as E  # noqa: E402
from proxy_boot import bas, paired_group_boot  # noqa: E402

K = 18
SEEDS, FOLDS = (42, 1042), (0, 1, 2, 3, 4)
ORDER = [(s, k) for k in FOLDS for s in SEEDS]
S = dict(smoke=a.smoke)
ok = True


def check(name, cond, detail=""):
    global ok
    ok &= bool(cond)
    print(f"{'PASS' if cond else 'FAIL'} {name} {detail}", flush=True)


# ---------------------------------------------------------------- 0. Colab 출력 확인
print(f"== 0. Colab 출력 확인 ({RD})")
F = {}
for s, k in ORDER:
    p = RD / f"r15_s{s}_f{k}.npz"
    if p.exists():
        F[(s, k)] = np.load(p)
recs = {key: json.loads(str(z["rec"])) for key, z in F.items()}
run = json.load(open(RD / "r15_run.json")) if (RD / "r15_run.json").exists() else {}
plan = json.load(open(RD / "r15_plan.json")) if (RD / "r15_plan.json").exists() else {}
check("fold 모델 파일 10개", len(F) == 10, f"있는 것 {sorted(F)}")
if not a.smoke:
    log = (RD / "R15.log").read_text(errors="replace") if (RD / "R15.log").exists() else ""
    check("R15.log 끝 표시 '== R15 INFER DONE ==', 실패 표시 없음", "\n== R15 INFER DONE ==" in "\n" + log and "== R15 FAIL ==" not in log)
    ad = json.load(open(ROOT / "out/v15/R15/inputs/adapters_md5.json"))
    check("VM이 읽은 어댑터 md5 = 서버 기록", all(r["md5"] == ad[f"ntl_lora_v15h3_fold{r['fold']}_s{r['seed']}.pt"]["md5"] for r in recs.values()),
          " ".join(f"s{r['seed']}f{r['fold']}:{r['md5'][:8]}" for r in recs.values()))
    print(f"환경: {run.get('env')}")
    print(f"표본 정하기: {plan}")
    S.update(env=run.get("env"), plan=plan)
px_sets = {r["px_set"] for r in recs.values()}
px_n = {int(z["px_idx"].size) for z in F.values()}
same_px = len(F) == 10 and len(px_sets) == 1 and len(px_n) == 1 and all(np.array_equal(z["px_idx"], F[ORDER[0]]["px_idx"]) for z in F.values())
pick = next(iter(px_sets)) if len(px_sets) == 1 else None
print(f"대리 표본: {px_sets} 행 {px_n} | 모든 fold 모델이 같은 행 {same_px}")

# ---------------------------------------------------------------- 1. 재현 점검 (design.md 4.1)
print("\n== 1. 재현 점검: Colab nf4 검증 로짓 대 PC OOF (fold 모델마다, 미리 적은 조건 10개 모두 ≥ 0.98)")
PC = {42: np.load(ROOT / "out/v15/H3/oof.npz"), 1042: np.load(ROOT / "out/v15/H3/s1042/oof.npz")}
train = pd.read_csv(ROOT / "data/name-that-llm/train.csv")
train["text"] = train["text"].astype(str)
test = pd.read_csv(ROOT / "data/name-that-llm/test.csv")
test["text"] = test["text"].fillna("").astype(str)
RK = json.load(open(ROOT / "out/v15/H3k/kernel_out/h3k_report.json", encoding="utf-8"))
fk = {(f["seed"], f["fold"]): f for f in RK["folds"]}
print("| 시드 | fold | 검증 행 | 1순위 일치율 | 다른 행 | fold BA (Colab nf4) | fold BA (PC) | 로짓 최대 차이 | 평균 차이 | 일치율 H3k fp16 | 검증 초/행 | 대리 초/행 |\n"
      "|:-:|:-:|:-:|:-:|:-:|:-:|:-:|:-:|:-:|:-:|:-:|:-:|")
RC = []
for s, k in ORDER:
    if (s, k) not in F:
        continue
    z, r = F[(s, k)], recs[(s, k)]
    rows = z["val_idx"]
    assert (z["val_ids"] == PC[s]["ids"][rows]).all() and (PC[s]["fold"][rows] == k).all() and len(rows) == int((PC[s]["fold"] == k).sum())
    pc, cl, yy = PC[s]["oof"][rows], z["val"], PC[s]["y"][rows]
    d = np.abs(cl - pc)
    v = dict(seed=s, fold=k, rows=int(len(rows)), agree=float((cl.argmax(1) == pc.argmax(1)).mean()), n_diff=int((cl.argmax(1) != pc.argmax(1)).sum()),
             ba=bas(yy, cl.argmax(1)), ba_pc=bas(yy, pc.argmax(1)), maxdiff=float(d.max()), meandiff=float(d.mean()), fp16=fk.get((s, k), {}).get("re_top1_agree"),
             val_spr=r["val_s"] / r["val_rows"], px_spr=(r["px_s"] / r["px_rows"]) if r["px_rows"] else None)
    RC.append(v)
    print(f"| {s} | {k} | {v['rows']} | {v['agree']:.4f} | {v['n_diff']} | {v['ba']:.4f} | {v['ba_pc']:.4f} | {v['maxdiff']:.4g} | {v['meandiff']:.4g} | "
          f"{v['fp16'] if v['fp16'] is None else format(v['fp16'], '.4f')} | {v['val_spr']:.4f} | {'—' if v['px_spr'] is None else format(v['px_spr'], '.4f')} |")
n_all = sum(v["rows"] for v in RC)
agree_all = sum(v["agree"] * v["rows"] for v in RC) / max(n_all, 1)
cond = len(RC) == 10 and all(v["agree"] >= 0.98 for v in RC)
print(f"전체: fold 모델 {len(RC)}개 {n_all:,}행, 1순위 일치율 {agree_all:.4f} (최소 {min(v['agree'] for v in RC):.4f}, 다른 행 {sum(v['n_diff'] for v in RC)}) | "
      f"fold BA 평균 Colab {np.mean([v['ba'] for v in RC]):.4f} / PC {np.mean([v['ba_pc'] for v in RC]):.4f} | H3k fp16 0.8783 | "
      f"조건(10개 모두 ≥ 0.98): **{'충족' if cond else '미충족 → 대리 값은 참고만'}**")
S["recheck"] = dict(models=RC, rows=n_all, agree=agree_all, min=min(v["agree"] for v in RC), cond=bool(cond))

# ---------------------------------------------------------------- 2. 대리 경로 (H3n 커널 노트북 셀 원문 exec)
print("\n== 2. 대리 경로: H3n 커널 노트북 사본의 셀 원문 (local_check.py 방식)")
check("노트북 사본 md5 = H3n 원본(복사 때)", hashlib.md5(NB.read_bytes()).hexdigest() == NB_MD5)
B = E.Base()
y = B.y
assert (train.id.astype(str).values == B.ids).all()
T = {kk: B.best_t(vv) for kk, vv in B.raw.items()}
L = {kk: E.lsm(vv, T[kk]) for kk, vv in B.raw.items()}
r0 = B.run(L, E.FIXED)
ref0 = dict(blend=E.wba(y, r0["blend"]), gate=E.wba(y, r0["gate"]), sk=E.wba(y, r0["sk"]))
check("ntl_eval 기준 재현", all(abs(ref0[kk] - E.REF[kk]) <= 0.0005 for kk in ref0), str({kk: round(vv, 4) for kk, vv in ref0.items()}))
name, cand, have, cfolds, src = E.load_cand(CAND, B)
assert have.all() and cfolds == [0, 1, 2, 3, 4]
tc = B.best_t(cand)
rr = B.run(dict(L, lora=E.lsm(cand, tc)), E.FIXED)
ref = dict(blend=E.wba(y, rr["blend"]), gate=E.wba(y, rr["gate"]), sk=E.wba(y, rr["sk"]))
cells = ["".join(c["source"]) for c in json.load(open(NB, encoding="utf-8"))["cells"] if c["cell_type"] == "code"]
pick_cell = lambda head: next(s_ for s_ in cells if s_.startswith(head))
C_CFG, C_BLEND, C_GATE = pick_cell("import gc, glob, json"), pick_cell("import itertools"), pick_cell("from scipy.special import log_softmax, logsumexp")
C_CENTER, C_SK, C_RUN, C_SUM = pick_cell("def topic_clusters"), pick_cell("def sinkhorn_balance"), pick_cell("# v15-H3k: lora 자리"), pick_cell("# v15-H3k: 요약")
defs_only = lambda src: "\n\n".join(ast.get_source_segment(src, n) for n in ast.parse(src).body if isinstance(n, ast.FunctionDef))
pc2 = np.load(ROOT / CAND.split("=")[1].split(":")[0])
assert (pc2["ids"] == B.ids).all() and (pc2["fold"] == B.fold).all()
G = {"__name__": "__r15_eval__"}
buf = io.StringIO()
with contextlib.redirect_stdout(buf):
    exec(compile(C_CFG, "<cell CFG>", "exec"), G)
    cv_folds = [(np.where(B.fold != kk)[0], np.where(B.fold == kk)[0]) for kk in range(5)]
    G.update(train=train, test=test, y=y, cv_folds=cv_folds, holdout_idx=cv_folds[0][1], oof_ng=B.raw["ng"], ng_test=B.raw["ng"][:3],
             lora_oof=pc2["oof"].astype(np.float64), lora_test=pc2["oof"][:3].astype(np.float64), deb_oof=B.raw["deb"], deb_test=B.raw["deb"][:3])
    for src_, nm_ in ((C_BLEND, "blend"), (C_GATE, "gate"), (C_CENTER, "center"), (C_SK, "sinkhorn")):
        exec(compile(src_, f"<cell {nm_}>", "exec"), G)
    exec(compile(defs_only(C_RUN), "<cell run defs>", "exec"), G)
    exec(compile(defs_only(C_SUM), "<cell summary defs>", "exec"), G)
check("셀의 분기 온도 = ntl_eval (lora 자리 = PC 두 시드 평균)", (G["T_NG"], G["T_LORA"], G["T_DEB"]) == (T["ng"], tc, T["deb"]) and G["weights"] == {"ng": 0.2, "lora": 0.6, "deb": 0.2},
      f"{(G['T_NG'], G['T_LORA'], G['T_DEB'])} 가중치 {G['weights']}")
rk = G["h3k_oof_check"]()
check("셀 경로 OOF SK = ntl_eval 교체 lora SK (±0.0005)", abs(rk["sk"] - ref["sk"]) <= 0.0005, f"셀 {rk['sk']:.6f} / ntl_eval {ref['sk']:.6f} (기록 0.648688)")

sv = np.load(SAVED)
keep = dict(B=np.ones(len(sv["ids"]), dtype=bool), B1=(sv["part"] == 0) | (sv["tier"] == 1), H41=sv["part"] == 0)
verdict_line = None
if pick is None or not same_px:
    print(f"대리 경로: 없음 (표본 {px_sets}, 같은 행 {same_px})")
    reading = "대리 값 없음 (" + ("검증 행 일치율 98% 미만이라 대리를 끔" if not cond else "대리 계산이 꺼짐(시간)") + ")"
    S["reading"] = reading
    verdict_line = f"판정 입력: 대리 값 없음 → \"{reading}\" | 재현 점검 {agree_all:.4f} (최소 {S['recheck']['min']:.4f}, 조건 {'충족' if cond else '미충족'})"
else:
    m_ = keep[pick]
    Sx = {kk: (sv[kk][:, m_] if kk == "lora4_folds" else sv[kk][m_]) for kk in ("ids", "y", "part", "tier", "ng", "deb", "lora4_folds", "G3")}
    Sx.update(lora4_oof=sv["lora4_oof"], oof_ids=sv["oof_ids"], set=pick)
    for kk in ("clusters", "pred_v15"):
        Sx[kk] = sv[f"{kk}_{pick}"] if f"{kk}_{pick}" in sv.files else None
    z0 = F[ORDER[0]]
    assert (z0["px_ids"] == Sx["ids"]).all(), "Colab 대리 행 순서가 저장 로짓과 다릅니다."
    PXL = {key: F[key]["px"].astype(np.float32) for key in ORDER}
    h3m_px = G["h3k_seed_mean"](PXL)  # 시드별 fold 평균의 평균 (커널과 같은 식)
    inp = pd.read_parquet(ROOT / "out/v15/R15/inputs/r15_inputs.parquet")
    texts = inp[inp.kind == "proxy"].set_index("id").loc[Sx["ids"]].text.tolist()
    t = time.time()
    r = G["h3k_proxy_eval"](Sx, Sx["ng"], Sx["deb"], h3m_px, texts)
    pred, G_v15, G_h3m = r["preds"], r["G_v15"], r["G_h3m"]
    ids, yv, part = Sx["ids"].astype(str), Sx["y"], Sx["part"]
    n = len(yv)
    g3d = int((G_v15.argmax(1) != Sx["G3"].argmax(1)).sum())
    nd = int((pred["v15"] != Sx["pred_v15"]).sum()) if Sx["pred_v15"] is not None else None
    wire_ok = g3d == 0 and (nd is None or nd <= 0.002 * n)
    print(f"표본 {pick} {n:,}행 (H41 {int((part == 0).sum()):,} + 새 행 {int((part == 1).sum()):,}), 묶음 {len(np.unique(r['clusters'])):,}개 ({'저장 묶음' if Sx['clusters'] is not None else 'topic_clusters로 새로'}) | "
          f"{time.time() - t:.0f}초 | 4B 온도 {r['T_L4']}")
    check("배선: 서버 v15 경로 게이트 뒤 1순위 = R7 저장 G3 (다른 행 0), 끝 1순위가 R7 저장값과 다른 행 ≤ 0.2%", wire_ok,
          f"게이트 뒤 다른 행 {g3d}, 끝 다른 행 {nd} (≤ {0.002 * n:.0f}), G3 최대 차이 {np.abs(G_v15 - Sx['G3']).max():.2e} | v15 경로 BA {bas(yv, pred['v15']):.4f}"
          + (f" (R7 저장 {bas(yv, Sx['pred_v15']):.4f})" if Sx["pred_v15"] is not None else ""))
    np.savez(OUT / "h3k_proxy.npz", ids=ids.astype("U"), y=yv, part=part, tier=Sx["tier"], clusters=r["clusters"], labels=sv["labels"], G_v15=G_v15, G_h3m=G_h3m,
             h3m_px=h3m_px, **{f"pred_{kk}": vv for kk, vv in pred.items()})

    # ---------------------------------------------------------------- 3. bootstrap (h3n_eval.py 1절 사본)
    h41 = pd.read_parquet(ROOT / "out/v14/H41/proxy/h41_proxy.parquet")
    ov = pd.read_parquet(ROOT / "out/v15/R7/proxy/r7_h41_overlap.parquet")
    new = pd.read_parquet(ROOT / "out/v15/R7/proxy/r7_proxy.parquet")
    assert list(ov.id) == list(h41.id.astype(str))
    LABELS = [str(v) for v in sv["labels"]]
    meta = pd.concat([pd.DataFrame(dict(id=h41.id.astype(str).values, key=ov.prompt_key.values, key_orig=ov.prompt_key_orig.values, model=h41.model.values)),
                      pd.DataFrame(dict(id=new.id.astype(str).values, key=new.prompt_key.values, key_orig=new.prompt_key_orig.values, model=new.model.values))],
                     ignore_index=True).set_index("id").loc[ids]
    assert (meta.model.map({l: i for i, l in enumerate(LABELS)}).values == yv).all()
    key, key_orig = meta.key.values, meta.key_orig.values
    print(f"\n== 3. 대리 test 경로 (프롬프트(고친 키) {len(set(key)):,}개 단위 paired bootstrap 2,000회)")

    def boot(pa, pb, keep_=None, g=None):
        keep_ = np.ones(n, dtype=bool) if keep_ is None else keep_
        rb = paired_group_boot(yv[keep_], pred[pa][keep_], pred[pb][keep_], (key if g is None else g)[keep_], K)
        rb.pop("deltas")
        rb["f"] = rb["diff"] / rb["n"]
        return rb

    fmt = lambda rb: (f"{rb['delta']:+.4f} | [{rb['lo']:+.4f}, {rb['hi']:+.4f}] | {rb['p_pos']:.3f} | {rb['fix']} / {rb['broke']} | {rb['f']:.4f} | "
                      f"{rb['ba_a']:.4f} → {rb['ba_b']:.4f} | {rb['n']:,} / {rb['n_groups']:,}")
    HEAD = "| 비교 | ΔBA | 95% 구간 | P(Δ > 0) | 고침 / 망침 | f (1순위 다른 비율) | 대리 BA | 행 / 프롬프트 |\n|---|:-:|:-:|:-:|:-:|:-:|:-:|:-:|"
    rows = [("H3m 경로 − v15 경로 (판정 대상: 게이트 → 중심화 → Sinkhorn)", "v15", "h3m", None, None),
            ("같은 비교, 원래 키(민감도)", "v15", "h3m", None, key_orig),
            ("같은 비교, H41 2,700행 부분", "v15", "h3m", part == 0, None),
            ("같은 비교, 새 행 부분", "v15", "h3m", part == 1, None),
            ("게이트 뒤(후처리 전) H3m − v15", "v15_gate", "h3m_gate", None, None),
            ("게이트 뒤, H41 부분", "v15_gate", "h3m_gate", part == 0, None),
            ("게이트 뒤, 새 행 부분", "v15_gate", "h3m_gate", part == 1, None),
            ("단독: H3m fold 평균 − 4B fold 평균", "l4", "h3m_alone", None, None),
            ("단독, H41 부분", "l4", "h3m_alone", part == 0, None),
            ("단독, 새 행 부분", "l4", "h3m_alone", part == 1, None)]
    print(HEAD)
    S["cmp"] = {}
    for nm_, pa, pb, keep_, g in rows:
        if keep_ is not None and not keep_.any():
            continue
        rb = boot(pa, pb, keep_, g)
        S["cmp"][nm_] = rb
        print(f"| {nm_} | {fmt(rb)} |")
    m = S["cmp"][rows[0][0]]
    harm = m["delta"] <= -0.010 and m["p_pos"] <= 0.05
    print(f"해 문턱(미리 적음): ΔBA {m['delta']:+.4f}, P(Δ > 0) {m['p_pos']:.3f} → {'**해 문턱에 걸림**' if harm else '걸리지 않음'}")
    if not (cond and wire_ok):
        reading = "판정에 쓰지 않음 (" + ("검증 행 1순위 일치율 98% 미만인 fold 모델 있음" if not cond else "배선 의심") + ")"
    elif m["p_pos"] >= 0.90:
        reading = "H3m 교체가 대리로 넘어감 (P ≥ 0.90)"
    elif m["p_pos"] <= 0.10:
        reading = "안 넘어감 (P ≤ 0.10)"
    else:
        reading = "못 가림 (0.10 < P < 0.90)"
    print(f"해석(design.md 4.3, 미리 적음, 표본 {pick} {n:,}행): P(Δ > 0) {m['p_pos']:.3f} → **{reading}**")
    S.update(reading=reading, harm=bool(harm), wire=dict(g3_top1_diff=g3d, pred_v15_diff=nd, ok=bool(wire_ok)), set=pick, rows=n)
    verdict_line = (f"판정 입력: H3m 경로 − v15 경로, 표본 {pick} {n:,}행 ΔBA {m['delta']:+.4f} [{m['lo']:+.4f}, {m['hi']:+.4f}] P(Δ > 0) {m['p_pos']:.3f} "
                    f"고침 {m['fix']} / 망침 {m['broke']} f {m['f']:.4f} → 미리 적은 해석 \"{reading}\" | 재현 점검 1순위 일치 {agree_all:.4f} (최소 {S['recheck']['min']:.4f}, "
                    f"10개 모두 ≥ 0.98 {'예' if cond else '아니오'}) | 배선 게이트 뒤 다른 행 {g3d}, 끝 {nd} | 해 문턱 {'걸림' if harm else '안 걸림'}")

    # ---------------------------------------------------------------- 4. 참고
    zk = np.load(ROOT / "out/v15/H3k/kernel_out/h3k_proxy.npz")
    pk = dict(zip(zk["ids"].astype(str), zk["h3m_px"].argmax(1)))
    pk2 = dict(zip(zk["ids"].astype(str), zk["pred_h3m"]))
    f16, f16p = np.array([pk[i] for i in ids]), np.array([pk2[i] for i in ids])
    S["nf4_vs_fp16"] = dict(alone_top1_agree=float((f16 == h3m_px.argmax(1)).mean()), alone_ba_fp16=bas(yv, f16), alone_ba_nf4=bas(yv, h3m_px.argmax(1)),
                            path_top1_agree=float((f16p == pred["h3m"]).mean()), path_ba_fp16_kernel=bas(yv, f16p))
    print(f"\n== 4. 참고\nnf4(Colab) 대 fp16(H3k 커널) H3m 대리 로짓, 같은 {n:,}행: {S['nf4_vs_fp16']}")
    if a.smoke:  # C2: 가짜 Colab 출력 = H3k fp16 대리 로짓이면 H3k 커널 값과 같아야 함
        dk = (f"C2: H3m − v15 {m['delta']:+.4f} (H3k 커널 +0.0022) | H3m 경로 1순위가 커널 pred_h3m과 다른 행 {int((f16p != pred['h3m']).sum())} / {n}")
        print(dk)
        check("C2 H3k 값 재현 (ΔBA ±0.002, H3m 경로 1순위 다른 행 ≤ 1%, v15 끝 다른 행 ≤ 13)", abs(m["delta"] - 0.0022) <= 0.002 and (f16p != pred["h3m"]).mean() <= 0.01
              and nd is not None and nd <= 13, dk)
    al = {nm_: dict(h3m=bas(yv[kk], pred["h3m_alone"][kk]), l4=bas(yv[kk], pred["l4"][kk])) for nm_, kk in (("전체", np.ones(n, bool)), ("H41", part == 0), ("새 행", part == 1)) if kk.any()}
    print("단독 대리 BA (4B fold 평균 0.5294, H3k fp16 0.5387): " + " | ".join(f"{nm_}: H3m nf4 {v['h3m']:.4f}, 4B {v['l4']:.4f} ({v['h3m'] - v['l4']:+.4f})" for nm_, v in al.items()))
    S["alone"] = al
    print("\n라벨별 recall (판정 대상 경로)\n| 라벨 | 행 | v15 경로 | H3m 경로 | 차이 | 단독 4B | 단독 H3m nf4 | 예측 수 v15 → H3m |\n|---|:-:|:-:|:-:|:-:|:-:|:-:|:-:|")
    S["labels"] = {}
    for kk, lab in enumerate(LABELS):
        mk = yv == kk
        v = dict(n=int(mk.sum()), **{p: float((pred[p][mk] == kk).mean()) for p in ("v15", "h3m", "l4", "h3m_alone")})
        S["labels"][lab] = v
        print(f"| {lab} | {v['n']} | {v['v15']:.3f} | {v['h3m']:.3f} | {v['h3m'] - v['v15']:+.3f} | {v['l4']:.3f} | {v['h3m_alone']:.3f} | "
              f"{int((pred['v15'] == kk).sum())} → {int((pred['h3m'] == kk).sum())} |")

if not a.smoke and run:
    tot_val = sum(r["val_s"] for r in recs.values())
    tot_px = sum(r["px_s"] or 0 for r in recs.values())
    print(f"\n시간: 검증 행 {tot_val / 60:.1f}분 ({tot_val / sum(r['val_rows'] for r in recs.values()):.4f}초/행), 대리 {tot_px / 60:.1f}분"
          + (f" ({tot_px / sum(r['px_rows'] for r in recs.values()):.4f}초/행)" if tot_px else "") + f" | 끝 VM 경과 {max(r['end_h'] for r in recs.values()):.2f}시간 | "
          f"GPU 최대 할당 {run.get('env', {}).get('peak_alloc_gib')}GiB")
print(f"\n{verdict_line}")
S["verdict_line"] = verdict_line
json.dump(S, open(OUT / "r15_eval.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o))
print(f"저장: {OUT / 'r15_eval.json'}, {OUT / 'h3k_proxy.npz'} | {time.time() - T0:.0f}초")
print("### R15 EVAL 끝" if ok else "### R15 EVAL: 확인 실패 있음")
sys.exit(0 if ok else 1)
