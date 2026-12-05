"""v15-H3n 평가 (analysis_v15/H3k_kernel/h3k_eval.py 사본, design.md 7장). 바꾼 것: 기본 경로 out/v15/H3n, "H3N 대리 표본" 알림은 기록만,
해석 줄은 design.md 7.2(H3m 교체가 대리로 넘어감 / 안 넘어감 / 못 가림), 5절 nf4 대 fp16(H3k) 비교를 더함. X 구성(7.3)은 h3n_xeval.py.
아래는 H3k 설명 그대로.

v15-H3k 커밋 실행 출력 확인과 대리 test 경로 평가 (design.md 6장, 8장).

bootstrap은 tools/eval/proxy_boot.py의 paired_group_boot만 씁니다(새로 쓰지 않음). 묶음 단위는 R7과 같은 고친 프롬프트 키입니다
(H41 행 = out/v15/R7/proxy/r7_h41_overlap.parquet의 prompt_key, 새 행 = out/v15/R7/proxy/r7_proxy.parquet의 prompt_key).
  0. 커널 출력 확인: 끝 표시, 제출 파일 형식, fold 모델, 커널 안 OOF 점검(±0.0005), 검증 행 다시 계산(PC OOF와 1순위 일치율), 배선 점검
  1. 대리 test 경로: H3m 경로 − v15 경로 ΔBA, 95% 구간, P(Δ > 0), 고침·망침, 1순위 다른 비율. 부분별(H41 / 새 행), 게이트 뒤, 원래 키 민감도
  2. 단독 대리 BA: H3m fold 평균 대 4B fold 평균 (S1 요청: 4B보다 낮으면 경고)
  3. 라벨별 recall
  4. 시간: 실측 초/행으로 재실행 예상 (4,000행, 6,000행, 8.0시간에 닿는 행 수)
  해 문턱(미리 적음): ΔBA ≤ −0.010 그리고 P(Δ > 0) ≤ 0.05 → 결정 요청의 기본값 "제출하지 않음"

사용: .venv/bin/python -I analysis_v15/H3k_kernel/h3k_eval.py [--kernel-out DIR] [--out DIR]
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools/eval"))
from proxy_boot import bas, paired_group_boot  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--kernel-out", default=str(ROOT / "out/v15/H3n/kernel_out"))
ap.add_argument("--out", default=str(ROOT / "out/v15/H3n/eval"))
a = ap.parse_args()
KO, OUT = Path(a.kernel_out), Path(a.out)
OUT.mkdir(parents=True, exist_ok=True)
K = 18
CONF = json.loads((Path(__file__).resolve().parent / "h3k_config.json").read_text(encoding="utf-8"))
R = json.load(open(KO / "h3k_report.json", encoding="utf-8"))
S = dict(conf=CONF)
ok = True


def check(name, cond, detail=""):
    global ok
    ok &= bool(cond)
    print(f"{'PASS' if cond else 'FAIL'} {name} {detail}", flush=True)


# ---------------------------------------------------------------- 0. 커널 출력 확인
print("== 0. 커널 출력 확인")
logs = sorted(KO.glob("*.log"))
txt = "\n".join(p.read_text(encoding="utf-8", errors="replace") for p in logs)
check("끝 표시 있음, 실패 표시 없음", "== H3K DONE ==" in txt and "== H3K FAIL ==" not in txt, f"로그 {[p.name for p in logs]}")
soft = [s for s in R["notes"] if not s.startswith("H3N 대리 표본")]  # v15-H3n: 표본 줄임·끔은 미리 적은 규칙(design.md 4장)이라 기록만
print(f"대리 표본 정하기(design.md 4장): {R.get('proxy_pick')} | 알림 {[s for s in R['notes'] if s.startswith('H3N')]}")
check("알림(H3K PROXY FAILED / H3K CHECK FAILED / 커밋 멈춤의 대리 끔) 없음", not soft and "FAILED" not in txt, str(soft))
check("nf4 사전 점검 통과, 판독기 nf4-bf16·Linear4bit 126", "[H3N] nf4 사전 점검 통과" in txt and R["build"]["mode"] == "nf4-bf16" and R["build"]["n_linear4bit"] == 126,
      next((l for l in txt.splitlines() if "nf4 사전 점검" in l), "")[:300])
print(f"환경: {R['env']}")
print(f"판독기: {({k: R['build'][k] for k in ('mode', 'model_class', 'hidden_size', 'layers_orig', 'keep', 'n_lora', 'n_linear4bit', 'trainable', 'missing', 'unexpected_kept_layers', 'attn', 'emb_dtype', 'amp', 'bitsandbytes', 'read_s')})}")
want = [(s, k) for k in CONF["folds"] for s, _ in CONF["seeds"]]
check("fold 모델을 설정대로 모두 돌림, 건너뜀 없음", [(f["seed"], f["fold"]) for f in R["folds"]] == want and R["skipped"] == [], f"{R['folds_done']}")
kds = (ROOT / "out/v15/H3k/kds_md5.txt").read_text().split()
md5_up = dict(zip(kds[1::2], kds[0::2]))
check("커널이 읽은 어댑터 md5 = 올린 파일 md5 = PC 기록", all(md5_up.get(Path(f["file"]).name) == f["md5"] for f in R["folds"]),
      " ".join(f"{Path(f['file']).name[-14:-3]}:{f['md5'][:8]}" for f in R["folds"]))
check("PC OOF md5 = 올린 파일", R["oof"]["md5"] == md5_up.get(CONF["oof_file"]) and R["oof"]["fold_same"] is True, f"{R['oof']}")
sub = pd.read_parquet(KO / "submission.parquet")
test = pd.read_csv(ROOT / "data/name-that-llm/test.csv")
check("submission.parquet: (3, 2), 열 id·model, id = 공개 test, 라벨 유효", sub.shape == (len(test), 2) and list(sub.columns) == ["id", "model"]
      and (sub.id.astype(str).values == test.id.astype(str).values).all() and sub.model.notna().all(), f"{sub.model.tolist()}")
oc = R.get("oof_check") or {}
check("커널 안 OOF 점검: 서버 ntl_eval 교체 lora 값과 ±0.0005", oc.get("ok") is True, f"블렌드 {oc.get('blend'):.6f} / 게이트 뒤 {oc.get('gate'):.6f} / SK {oc.get('sk'):.6f} | "
      f"기대 {oc.get('expect')} | 차이 {({k: round(v, 6) for k, v in (oc.get('diff') or {}).items()})}")
rc = R.get("recheck")
agree_ok = bool(rc) and rc["top1_agree"] >= 0.98  # design.md 7.1: 이 일치율이 판정 조건(미만이면 대리 값은 참고만)
if rc:
    check("검증 행 다시 계산: PC OOF와 1순위 일치율 ≥ 98% (design.md 7.1: 미만이면 대리 값은 참고만)", rc["top1_agree"] >= 0.98,
          f"fold 모델 {rc['models']}개 {rc['rows']:,}행, 일치율 {rc['top1_agree']:.4f} (다른 행 {rc['n_diff']}), 로짓 최대 차이 {rc['maxdiff']:.4g}, {rc['s_per_row']:.4f}초/행")
    print("| 시드 | fold | 어댑터 읽기 초 | test 3행 초 | 대리 행 | 대리 초/행 | 검증 행 | 검증 초/행 | fold BA (T4) | fold BA (PC) | 1순위 일치율 | 로짓 최대 차이 | test 3행 1순위 같음 |\n|:-:|:-:|:-:|:-:|:-:|:-:|:-:|:-:|:-:|:-:|:-:|:-:|:-:|")
    for f in R["folds"]:
        print(f"| {f['seed']} | {f['fold']} | {f['load_s']:.1f} | {f['test_s']:.1f} | {f['proxy_rows']} | " + (f"{f['proxy_s'] / f['proxy_rows']:.4f}" if f["proxy_rows"] else "—")
              + f" | {f['re_rows']} | " + (f"{f['re_s'] / f['re_rows']:.4f} | {f['re_ba']:.4f} | {f.get('re_ba_pc', float('nan')):.4f} | {f.get('re_top1_agree', float('nan')):.4f} | "
                                         f"{f.get('re_maxdiff', float('nan')):.4g} | {f.get('test_top1_same')}" if f["re_rows"] else "— | — | — | — | — | —") + " |")
else:
    check("검증 행 다시 계산 기록 있음", False)
print(f"공개 test: {R.get('test')} | 게이트 함수와 5-1장 셀의 최대 차이 {R.get('gate_fn_maxdiff')}")
S.update(report={k: R.get(k) for k in ("env", "build", "oof", "oof_check", "recheck", "folds_done", "skipped", "notes", "segments_s", "marks", "test_s_per_row", "proxy_s_per_row",
                                       "infer_peak_alloc_gib", "infer_peak_reserved_gib")})

# ---------------------------------------------------------------- 1. 대리 test 경로
pr = R.get("proxy")
verdict_proxy = "대리 경로 없음"
if pr and (KO / "h3k_proxy.npz").exists():
    z = np.load(KO / "h3k_proxy.npz")
    LABELS = [str(v) for v in z["labels"]]
    ids, y, part = z["ids"].astype(str), z["y"], z["part"]
    h41 = pd.read_parquet(ROOT / "out/v14/H41/proxy/h41_proxy.parquet")
    ov = pd.read_parquet(ROOT / "out/v15/R7/proxy/r7_h41_overlap.parquet")
    new = pd.read_parquet(ROOT / "out/v15/R7/proxy/r7_proxy.parquet")
    assert list(ov.id) == list(h41.id.astype(str))
    meta = pd.concat([pd.DataFrame(dict(id=h41.id.astype(str).values, key=ov.prompt_key.values, key_orig=ov.prompt_key_orig.values, model=h41.model.values)),
                      pd.DataFrame(dict(id=new.id.astype(str).values, key=new.prompt_key.values, key_orig=new.prompt_key_orig.values, model=new.model.values))],
                     ignore_index=True).set_index("id").loc[ids]
    assert (meta.model.map({l: i for i, l in enumerate(LABELS)}).values == y).all()
    key, key_orig = meta.key.values, meta.key_orig.values
    pred = {k[5:]: z[k] for k in z.files if k.startswith("pred_")}
    w = pr["wire"]
    n = len(y)
    print(f"\n== 1. 대리 test 경로: 표본 {pr['set']} {n:,}행 (H41 {pr['rows_h41']:,} + 새 행 {pr['rows_new']:,}), 프롬프트(고친 키) {len(set(key)):,}개, 묶음 {pr['clusters']:,}개, H3m fold 모델 {pr['folds']}개")
    print(f"배선 점검 (커널 안, 같은 환경): {w}")
    frac = max(w["ng_top1_diff"], w["deb_top1_diff"], w["G3_top1_diff"]) / n
    wire_ok = max(w["ng_maxdiff"], w["deb_maxdiff"], w["G3_maxdiff"]) <= 1e-3
    use = frac <= 0.02
    print(f"배선 읽기(미리 적음): 새로 계산한 n-gram·DeBERTa 대리 로짓과 v15 게이트 뒤 값이 저장값과 최대 차이 ≤ 1e-3 {'맞음' if wire_ok else '어긋남'} | "
          f"1순위 다른 행 비율 최대 {frac:.4f} → 대리 경로를 {'판정에 씀' if use else '판정에 쓰지 않음(2% 초과)'}"
          + (f" | v15 경로 끝 1순위가 R7·B3k 저장값과 다른 행 {w['pred_v15_diff']}" if w.get("pred_v15_diff") is not None else " | 저장 묶음 없음(표본 B1: 커널에서 새로 묶음)"))
    if pr["set"] == "B":  # R7이 같은 표본으로 낸 v15 경로 BA 0.5719와 같은지
        r7 = np.load(ROOT / "out/v15/R7/kernel_out/r7_proxy.npz")
        same_ids = len(r7["B_ids"]) == n and (r7["B_ids"] == ids).all()
        nd = int((r7["B_pred_v15"] != pred["v15"]).sum()) if same_ids else -1
        check("v15 경로 1순위 = R7 커널의 B_pred_v15 (다른 행 ≤ 0.2%)", same_ids and nd <= 0.002 * n,
              f"다른 행 {nd} | v15 경로 BA {bas(y, pred['v15']):.4f} (R7 0.5719)" + ("" if same_ids else f" | 행이 R7 표본 B와 다름({n}행)"))

    def boot(pa, pb, keep=None, g=None):
        keep = np.ones(n, dtype=bool) if keep is None else keep
        r = paired_group_boot(y[keep], pred[pa][keep], pred[pb][keep], (key if g is None else g)[keep], K)
        r.pop("deltas")
        r["f"] = r["diff"] / r["n"]
        return r

    fmt = lambda r: (f"{r['delta']:+.4f} | [{r['lo']:+.4f}, {r['hi']:+.4f}] | {r['p_pos']:.3f} | {r['fix']} / {r['broke']} | {r['f']:.4f} | {r['ba_a']:.4f} → {r['ba_b']:.4f} | "
                     f"{r['n']:,} / {r['n_groups']:,}")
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
    for name, pa, pb, keep, g in rows:
        if keep is not None and not keep.any():
            continue
        r = boot(pa, pb, keep, g)
        S["cmp"][name] = r
        print(f"| {name} | {fmt(r)} |")
    m = S["cmp"][rows[0][0]]
    harm = m["delta"] <= -0.010 and m["p_pos"] <= 0.05
    verdict_proxy = ("해 문턱에 걸림 (ΔBA ≤ −0.010 그리고 P ≤ 0.05) → 기본값 '제출하지 않음'" if harm else "해 문턱에 걸리지 않음") if use else "판정에 쓰지 않음(배선 1순위 차이 2% 초과)"
    print(f"해 문턱(미리 적음): ΔBA {m['delta']:+.4f}, P(Δ > 0) {m['p_pos']:.3f} → **{verdict_proxy}**")
    # design.md 10.3 (S1이 준 해석 줄, 결과 전에 적음). 10.4: 검증 행 1순위 일치율 98% 미만이면 판정에 쓰지 않음
    if not (use and agree_ok):
        reading = "판정에 쓰지 않음 (" + ("배선 1순위 차이 2% 초과" if not use else "검증 행 1순위 일치율 98% 미만") + ")"
    elif m["p_pos"] >= 0.90:
        reading = "H3m 교체가 대리로 넘어감 (P ≥ 0.90)"
    elif m["p_pos"] <= 0.10:
        reading = "안 넘어감 (P ≤ 0.10)"
    else:
        reading = "못 가림 (0.10 < P < 0.90)"
    print(f"해석(design.md 7.2, 미리 적음, 표본 {pr['set']} {n:,}행): P(Δ > 0) {m['p_pos']:.3f} → **{reading}**")
    S["reading"] = reading
    # ---- (v15-H3n) nf4 대 fp16(H3k 커널) H3m 대리 로짓
    try:
        zk = np.load(ROOT / "out/v15/H3k/kernel_out/h3k_proxy.npz")
        pk = dict(zip(zk["ids"].astype(str), zk["h3m_px"].argmax(1)))
        f16 = np.array([pk[i] for i in ids])
        pk2 = dict(zip(zk["ids"].astype(str), zk["pred_h3m"]))
        S["nf4_vs_fp16"] = dict(alone_top1_agree=float((f16 == z["h3m_px"].argmax(1)).mean()), alone_ba_fp16=bas(y, f16), alone_ba_nf4=bas(y, z["h3m_px"].argmax(1)),
                                path_top1_agree=float((np.array([pk2[i] for i in ids]) == pred["h3m"]).mean()), path_ba_fp16=bas(y, np.array([pk2[i] for i in ids])))
        print(f"\n== nf4 대 fp16(H3k) H3m 대리 로짓 (같은 행 {n:,}): {S['nf4_vs_fp16']}")
    except Exception as e:  # noqa: BLE001
        print(f"nf4 대 fp16 비교 못 함: {type(e).__name__}: {e}")
    # ---- 2. 단독 대리 BA
    sa = S["cmp"]["단독: H3m fold 평균 − 4B fold 평균"]
    al = {nm: dict(h3m=bas(y[k], pred["h3m_alone"][k]), l4=bas(y[k], pred["l4"][k])) for nm, k in (("전체", np.ones(n, bool)), ("H41", part == 0), ("새 행", part == 1)) if k.any()}
    print(f"\n== 2. 단독 대리 BA (R7: 4B fold 평균 0.5294, 8B 예산 A 두 시드 평균 0.4751): " + " | ".join(f"{nm}: H3m {v['h3m']:.4f}, 4B fold 평균 {v['l4']:.4f} ({v['h3m'] - v['l4']:+.4f})" for nm, v in al.items()))
    warn = sa["delta"] < 0
    print(f"경고(S1 요청: 단독 대리 BA가 4B보다 낮으면): {'**있음** — H3m 단독 대리 BA가 4B fold 평균보다 낮음' if warn else '없음'} (Δ {sa['delta']:+.4f} [{sa['lo']:+.4f}, {sa['hi']:+.4f}] P {sa['p_pos']:.3f}; "
          f"OOF에서는 H3m {'두 시드 평균 0.6172' if len(CONF['seeds']) == 2 else '0.6164'} 대 4B 0.6072)")
    S.update(alone=al, alone_warn=bool(warn), wire=dict(w, top1_frac_max=frac, ok=bool(wire_ok), use=bool(use)))
    # ---- 3. 라벨별
    print("\n== 3. 라벨별 recall (판정 대상 경로)\n| 라벨 | 행 | v15 경로 | H3m 경로 | 차이 | 단독 4B fold 평균 | 단독 H3m | 예측 수 v15 → H3m |\n|---|:-:|:-:|:-:|:-:|:-:|:-:|:-:|")
    S["labels"] = {}
    for k, lab in enumerate(LABELS):
        mk = y == k
        v = dict(n=int(mk.sum()), **{p: float((pred[p][mk] == k).mean()) for p in ("v15", "h3m", "l4", "h3m_alone")})
        S["labels"][lab] = v
        print(f"| {lab} | {v['n']} | {v['v15']:.3f} | {v['h3m']:.3f} | {v['h3m'] - v['v15']:+.3f} | {v['l4']:.3f} | {v['h3m_alone']:.3f} | {int((pred['v15'] == k).sum())} → {int((pred['h3m'] == k).sum())} |")
else:
    print(f"\n== 1. 대리 test 경로: 없음 (알림 {R['notes']})")
S["verdict_proxy"] = verdict_proxy
if not pr:
    S["reading"] = "대리 값 없음 (" + ("검증 행 일치율 98% 미만이라 어차피 참고값" if not agree_ok else "대리 계산이 꺼짐") + ")"
    print(f"해석(design.md 7.2): {S['reading']}")
# ---- (v15-H3n) 검증 행 다시 계산: nf4 대 fp16(H3k) fold 모델별
try:
    RK = json.load(open(ROOT / "out/v15/H3k/kernel_out/h3k_report.json", encoding="utf-8"))
    fk = {(f["seed"], f["fold"]): f for f in RK["folds"]}
    print("\n| 시드 | fold | 일치율 nf4 | 일치율 fp16(H3k) | fold BA nf4 | fold BA fp16 | fold BA PC |\n|:-:|:-:|:-:|:-:|:-:|:-:|:-:|")
    for f in R["folds"]:
        if "re_top1_agree" in f:
            g_ = fk.get((f["seed"], f["fold"]), {})
            print(f"| {f['seed']} | {f['fold']} | {f['re_top1_agree']:.4f} | {g_.get('re_top1_agree', float('nan')):.4f} | {f['re_ba']:.4f} | {g_.get('re_ba', float('nan')):.4f} | {f['re_ba_pc']:.4f} |")
    if rc:
        print(f"전체: nf4 {rc['top1_agree']:.4f} (fold BA 평균 {np.mean([f['re_ba'] for f in R['folds'] if 're_ba' in f]):.4f}) | fp16 {RK['recheck']['top1_agree']:.4f} | "
              f"PC fold BA 평균 {np.mean([f['re_ba_pc'] for f in R['folds'] if 're_ba_pc' in f]):.4f}")
except Exception as e:  # noqa: BLE001
    print(f"H3k 비교 못 함: {type(e).__name__}: {e}")

# ---------------------------------------------------------------- 4. 시간
print("\n== 4. 시간")
seg = R.get("segments_s") or {}
print("구간(분): " + " + ".join(f"{k} {v / 60:.1f}" for k, v in seg.items()) + f" = {R['marks']['end'] / 60:.1f} | 추론 구간 GPU 최대 할당 {R.get('infer_peak_alloc_gib')} / 예약 {R.get('infer_peak_reserved_gib')} GiB")
fd = R["folds"]
px = [f for f in fd if f["proxy_rows"]]
re_ = [f for f in fd if f["re_rows"]]
s8 = sum(f["proxy_s"] for f in px) / sum(f["proxy_rows"] for f in px) if px else (sum(f["re_s"] for f in re_) / sum(f["re_rows"] for f in re_) if re_ else None)
if s8:
    n_models = len(fd)
    spent = sum((f["proxy_s"] or 0) + (f["re_s"] or 0) for f in fd)          # 재실행에는 없는 H3m 대리·다시 계산 시간
    n_px = px[0]["proxy_rows"] if px else 0
    fixed = R["marks"]["end"] - spent - n_px * 0.019                           # 대리 행의 n-gram·DeBERTa 몫(행당 0.019초, B3k 실측)을 뺀 고정 구간
    T = lambda n, k, fx: (fx + n * (k * s8 + 0.019)) / 3600
    n_at = lambda k, fx: int((8.0 * 3600 - fx) / (k * s8 + 0.019))
    print(f"실측: H3m 대리 행 초/행·fold 모델 {s8:.4f} (설계 때 쓴 값 0.1632 × 방식 비율) | 이 실행의 고정 구간 {fixed / 60:.1f}분 (설계 때 쓴 값 29.8분) | fold 모델 {n_models}개")
    print("| 고정 구간 | fold 모델 수 | 4,000행 재실행 | 6,000행 재실행 | 8.0시간에 닿는 행 수 |\n|---|:-:|:-:|:-:|:-:|")
    S["time"] = dict(s8=s8, fixed_s=fixed, rows=[])
    for nm, fx in (("설계 29.8분", 29.8 * 60), (f"이 실행 {fixed / 60:.1f}분", fixed)):
        for k in sorted({n_models, 5, 10}):
            print(f"| {nm} | {k} | {T(4000, k, fx):.2f}시간 | {T(6000, k, fx):.2f}시간 | 약 {n_at(k, fx):,} |")
            S["time"]["rows"].append(dict(fixed=nm, k=k, T4000=T(4000, k, fx), T6000=T(6000, k, fx), n_at_8h=n_at(k, fx)))
    worst = max(T(4000, n_models, 29.8 * 60), T(4000, n_models, fixed))
    check("시간 규칙: 4,000행 재실행 예상 ≤ 8.0시간 (fold 수를 줄이지 않음)", worst <= 8.0, f"{worst:.2f}시간")

json.dump(S, open(OUT / "h3k_eval.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o))
print(f"\n저장: {OUT / 'h3k_eval.json'}")
print("### H3K EVAL 끝" if ok else "### H3K EVAL: 확인 실패 있음")
sys.exit(0 if ok else 1)
