"""재는 일 v15-R7 평가 (design.md 4장). 커널이 저장한 대리 test 경로 1순위를 프롬프트 단위 paired bootstrap으로 비교합니다.

bootstrap은 tools/eval/proxy_boot.py의 paired_group_boot만 씁니다(새로 쓰지 않음). 여기서는 표본을 고르고 표를 찍기만 합니다.
- 표본: (가) A = 새 행, (나) B = H41 2,700행 + 새 행.
- 비교: ① 8B 더하기만 − v15, ② B3 − v15, ③ (v15 + X 슬롯) − v15. ③의 (나) 주 값은 교차 인코더 학습 짝과 본문이 겹친 H41 행을 평가에서 뺀 값.
- 묶음 단위: 고친 프롬프트 키(design.md 2-1). 민감도: 원래 키(프롬프트 id가 빈 키의 행을 한 덩어리로).
- 미리 적은 해석: ① (나) P(Δ > 0) ≤ 0.10 "8B 더하기 test 전이 없음" / ≥ 0.90 "LB 1회가 못 본 것" / 그 사이 "못 가림".

사용: .venv/bin/python -I analysis_v15/R7_proxy_wide/r7_eval.py [--kernel-out DIR --new PARQUET --h41 PARQUET --overlap PARQUET --saved NPZ --out DIR --smoke]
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
ap.add_argument("--kernel-out", default=str(ROOT / "out/v15/R7/kernel_out"))
ap.add_argument("--new", default=str(ROOT / "out/v15/R7/proxy/r7_proxy.parquet"))
ap.add_argument("--h41", default=str(ROOT / "out/v14/H41/proxy/h41_proxy.parquet"))
ap.add_argument("--overlap", default=str(ROOT / "out/v15/R7/proxy/r7_h41_overlap.parquet"))
ap.add_argument("--saved", default=str(ROOT / "out/v15/R7/proxy/r7_h41_saved.npz"))
ap.add_argument("--b3k-proxy", default=str(ROOT / "out/v15/B3k/kernel_out/b3k_proxy.npz"))
ap.add_argument("--out", default=str(ROOT / "out/v15/R7/eval"))
ap.add_argument("--smoke", action="store_true", help="작은 가짜 모델 출력: B3k 재현 줄과 행 수 확인을 건너뜀")
a = ap.parse_args()
KO, OUT = Path(a.kernel_out), Path(a.out)
OUT.mkdir(parents=True, exist_ok=True)
K = 18

rep = json.load(open(KO / "r7_report.json", encoding="utf-8"))
z = np.load(KO / "r7_proxy.npz")
nl = np.load(KO / "r7_new_logits.npz")
sv = np.load(a.saved)
LABELS = [str(v) for v in z["labels"]]
new = pd.read_parquet(a.new)
h41 = pd.read_parquet(a.h41)
ov = pd.read_parquet(a.overlap)
if a.smoke:  # smoke의 H41 행은 진짜 H41 행의 일부
    ov = ov.set_index("id").loc[h41.id.astype(str)].reset_index()
assert list(ov.id) == list(h41.id.astype(str)) and (sv["ids"] == h41.id.astype(str).values).all()
meta = pd.concat([pd.DataFrame(dict(id=h41.id.astype(str).values, key=ov.prompt_key.values, key_orig=ov.prompt_key_orig.values,
                                    overlap=ov.in_xenc_pairs.values.astype(bool), source=h41.source.values, tier=0)),
                  pd.DataFrame(dict(id=new.id.astype(str).values, key=new.prompt_key.values, key_orig=new.prompt_key_orig.values,
                                    overlap=False, source=new.source.values, tier=new.tier.values))], ignore_index=True).set_index("id")
assert meta.index.is_unique
summary = dict(report=dict(time_rule=rep.get("time_rule"), h41_gate=rep.get("h41_gate"), notes=rep.get("notes"), ok=rep.get("ok")), cmp={}, single={})

# ---------------------------------------------------------------- 0. 저장 로짓 다시 계산 (design.md 3.1)
print("== 0. H41 저장 로짓 다시 계산 (커널 r7_report.json)")
rc = rep["recheck"]
print(f"다시 계산한 행: {rep['recheck_rows']}")
print("| 분기 | 행 | 최대 차이 | 평균 차이 | 99% 분위 | 1순위 다른 행 |\n|---|:-:|:-:|:-:|:-:|:-:|")
for k, v in rc.items():
    print(f"| {k} | {v['rows']} | {v['maxdiff']:.2e} | {v['meandiff']:.2e} | {v['p99diff']:.2e} | {v['top1_diff']} |")
hg = rep.get("h41_gate") or {}
print(f"H41 2,700행 게이트 뒤 값 재현(저장 로짓 → 이 커널의 게이트): {hg}")
want = ["ng"] + [f"lora_fold{k}" for k in range(5)] + ["lora_full", "deb"] + [f"b8_{t}_fold{k}" for t in ("s42", "s1042") for k in range(5)]
missing = [k for k in want if k not in rc]
mx = max([v["maxdiff"] for v in rc.values()] + [hg.get("G3_maxdiff", np.inf), hg.get("G4_maxdiff", np.inf)]) if rc else np.inf
top_frac = max([v["top1_diff"] / v["rows"] for v in rc.values()], default=1.0)
if missing or not hg:
    rc_verdict = "다시 계산 값이 모자람(배선 의심)"
elif mx <= 1e-3:
    rc_verdict = "통과"
elif max(v["maxdiff"] for v in rc.values()) <= 0.05 and top_frac <= 0.02:
    rc_verdict = "수치 잡음(추정)"
else:
    rc_verdict = "저장 로짓과 다름(배선 의심)"
use_b = rc_verdict in ("통과", "수치 잡음(추정)")
print(f"다시 계산 읽기(미리 적은 표): **{rc_verdict}** | 전체 최대 차이 {mx:.2e}, 분기별 1순위 다른 행 비율 최대 {top_frac:.4f}, 빠진 분기 {missing or '없음'} "
      f"→ (나) 합친 표본을 {'씀' if use_b else '판정에 쓰지 않음'}")
summary["recheck"] = dict(verdict=rc_verdict, maxdiff=float(mx), top1_frac_max=float(top_frac), missing=missing, use_b=use_b, by_key=rc)

# ---------------------------------------------------------------- 1. 표본
sets = {}
for nm in ("A", "B"):
    if f"{nm}_ids" not in z.files:
        continue
    ids = z[f"{nm}_ids"].astype(str)
    m = meta.loc[ids]
    sets[nm] = dict(ids=ids, y=z[f"{nm}_y"], part=z[f"{nm}_part"], key=m.key.values, key_orig=m.key_orig.values, overlap=m.overlap.values,
                    source=m.source.values, pred={k: z[f"{nm}_pred_{k}"] for k in ("v15", "v15x", "b3_noX", "b3")})
    S = sets[nm]
    assert (S["y"] == np.array([LABELS.index(v) for v in pd.concat([h41, new]).set_index(pd.concat([h41, new]).id.astype(str)).loc[ids].model.values])).all()
    print(f"\n== 표본 {'(가) A = 새 행' if nm == 'A' else '(나) B = H41 + 새 행'}: {len(ids):,}행 (H41 {int((S['part'] == 0).sum()):,} / 새 행 {int((S['part'] == 1).sum()):,}), "
          f"프롬프트(고친 키) {len(set(S['key'])):,}개, 원래 키 {len(set(S['key_orig'])):,}개 | 짝 파일과 겹친 행 {int(S['overlap'].sum())} | "
          f"라벨별 행 수 최소 {np.bincount(S['y'], minlength=K).min()} / 최대 {np.bincount(S['y'], minlength=K).max()}")
if not a.smoke:
    assert set(sets) == {"A", "B"} and (sets["B"]["part"] == 0).sum() == 2700 and sets["B"]["overlap"].sum() == 212


def boot(S, pa, pb, keep=None, key="key"):
    keep = np.ones(len(S["y"]), dtype=bool) if keep is None else keep
    r = paired_group_boot(S["y"][keep], S["pred"][pa][keep], S["pred"][pb][keep], S[key][keep], K)
    r.pop("deltas")
    r["f"] = r["diff"] / r["n"]
    return r


def fmt(r):
    return (f"{r['delta']:+.4f} | [{r['lo']:+.4f}, {r['hi']:+.4f}] | {r['p_pos']:.3f} | {r['fix']} / {r['broke']} | {r['f']:.4f} | {r['ba_a']:.4f} → {r['ba_b']:.4f} | "
            f"{r['n']:,} / {r['n_groups']:,}")


CMPS = [("① 8B 더하기만 − v15", "v15", "b3_noX"), ("② B3 − v15", "v15", "b3"), ("③ (v15 + X 슬롯) − v15", "v15", "v15x"),
        ("X 슬롯, B3k 정의 (B3 − 8B 더하기만)", "b3_noX", "b3")]
HEAD = "| 비교 | ΔBA | 95% 구간 | P(Δ > 0) | 고침 / 망침 | f (1순위 다른 비율) | 대리 BA | 행 / 프롬프트 |\n|---|:-:|:-:|:-:|:-:|:-:|:-:|:-:|"

# ---------------------------------------------------------------- 2. ① ② ③ 표
for nm, S in sets.items():
    title = "(가) 새 행만" if nm == "A" else "(나) 합친 표본"
    print(f"\n== 2{nm}. {title}: 프롬프트(고친 키) 단위 paired bootstrap 2,000회\n{HEAD}")
    summary["cmp"][nm] = {}
    for name, pa, pb in CMPS:
        r = boot(S, pa, pb)
        summary["cmp"][nm][name] = r
        print(f"| {name} | {fmt(r)} |")
    if S["overlap"].any():
        keep = ~S["overlap"]
        print(f"\n짝 파일과 겹친 H41 {int(S['overlap'].sum())}행을 평가에서 뺀 {int(keep.sum()):,}행 (③의 주 값)\n{HEAD}")
        for name, pa, pb in CMPS:
            r = boot(S, pa, pb, keep)
            summary["cmp"][nm][name + " [겹침 뺌]"] = r
            print(f"| {name} | {fmt(r)} |")
    print(f"\n민감도: 원래 키(프롬프트 id가 빈 키 'dhruvtibarewal:'의 행 {int((S['key_orig'] != S['key']).sum())}개를 한 덩어리로)\n{HEAD}")
    for name, pa, pb in CMPS[:3]:
        r = boot(S, pa, pb, key="key_orig")
        summary["cmp"][nm][name + " [원래 키]"] = r
        print(f"| {name} | {fmt(r)} |")
    if nm == "B":
        print(f"\n(나) 표본의 예측을 부분별로 본 값 (묶음·Sinkhorn은 합친 표본에서 계산한 것)\n{HEAD}")
        for pn, pv in (("H41 2,700행 부분", 0), ("새 행 부분", 1)):
            for name, pa, pb in CMPS[:3]:
                r = boot(S, pa, pb, S["part"] == pv)
                summary["cmp"][nm][f"{name} [{pn}]"] = r
                print(f"| {name}, {pn} | {fmt(r)} |")

# ---------------------------------------------------------------- 3. 참고: B3k 커널의 H41 2,700행 값 재현 (이 스크립트의 bootstrap 호출이 B3k와 같은지)
if not a.smoke:
    b = np.load(a.b3k_proxy)
    assert (b["ids"] == h41.id.astype(str).values).all()
    r = paired_group_boot(b["y"], b["pred_v15"], b["pred_b3_noX"], h41.prompt_key.values, K)
    r2 = paired_group_boot(b["y"], b["pred_v15"], b["pred_b3"], h41.prompt_key.values, K)
    print(f"\n== 3. 참고: B3k 커널의 H41 2,700행(그 표본만으로 계산한 경로): 8B 더하기만 − v15 {r['delta']:+.4f} [{r['lo']:+.4f}, {r['hi']:+.4f}] P {r['p_pos']:.3f} "
          f"고침 {r['fix']} / 망침 {r['broke']} | B3 − v15 {r2['delta']:+.4f} [{r2['lo']:+.4f}, {r2['hi']:+.4f}] P {r2['p_pos']:.3f} (B3k result.md: −0.0048 [−0.0136, +0.0042] 0.152, +0.0007 [−0.0088, +0.0102] 0.557)")
    # B3k result.md에 적힌 값(소수 넷째·셋째 자리로 반올림한 값)과 같은 자리까지 비교합니다.
    got = (f"{r['delta']:+.4f}", f"{r['p_pos']:.3f}", f"{r2['delta']:+.4f}", f"{r2['p_pos']:.3f}")
    assert got == ("-0.0048", "0.152", "+0.0007", "0.557"), f"B3k 값이 재현되지 않습니다: {got}"
    summary["b3k_h41_only"] = {k: {kk: vv for kk, vv in rr.items() if kk != "deltas"} for k, rr in (("8b_only", r), ("b3", r2))}

# ---------------------------------------------------------------- 4. 라벨별: ① recall 차이와 새 행의 출처
print("\n== 4. 라벨별 (① 8B 더하기만 − v15의 recall 차이, 새 행의 출처)")
print("| 라벨 | (가) 행 | (가) recall v15 → 8B만 (차이) | (나) 행 | (나) recall v15 → 8B만 (차이) | 새 행의 가장 많은 출처 (행) | 원래 키가 dhruvtibarewal:인 새 행 |\n|---|:-:|:-:|:-:|:-:|---|:-:|")
lab_tab = {}
SA = sets.get("A")
for k, lab in enumerate(LABELS):
    cells = []
    for nm in ("A", "B"):
        if nm not in sets:
            cells += ["—", "—"]
            continue
        S = sets[nm]
        m = S["y"] == k
        ra, rb = (S["pred"]["v15"][m] == k).mean(), (S["pred"]["b3_noX"][m] == k).mean()
        lab_tab.setdefault(lab, {})[nm] = dict(n=int(m.sum()), recall_v15=float(ra), recall_8b=float(rb))
        cells += [str(int(m.sum())), f"{ra:.3f} → {rb:.3f} ({rb - ra:+.3f})"]
    if SA is not None:
        m = SA["y"] == k
        vc = pd.Series(SA["source"][m]).str.split("|").str[1].value_counts()
        nd = int((SA["key_orig"][m] == "dhruvtibarewal:").sum())
        lab_tab[lab]["top_source"] = [str(vc.index[0]), int(vc.iloc[0])] if len(vc) else None
        lab_tab[lab]["dhruv_rows"] = nd
        cells += [f"{vc.index[0]} ({vc.iloc[0]})" if len(vc) else "—", str(nd)]
    print(f"| {lab} | " + " | ".join(cells) + " |")
summary["labels"] = lab_tab

# ---------------------------------------------------------------- 5. 단독 BA (라벨별 recall 포함)
print("\n== 5. 분기 단독 대리 BA (argmax, 블렌드·후처리 없음)")
used = nl["b8_rows"] if "b8_rows" in nl.files else np.arange(len(nl["ids"]))
if "A" in sets:
    assert (nl["ids"][used].astype(str) == sets["A"]["ids"]).all()
yn, yh = nl["y"][used], sv["y"]
br_new = dict(ng=nl["ng"][used], lora_fold_mean=nl["lora_folds"].mean(0)[used], lora_full=nl["lora_full"][used], deb=nl["deb"][used],
              b8_s42=nl["b8_folds_s42"].mean(0), b8_s1042=nl["b8_folds_s1042"].mean(0))
br_new["b8_avg"] = (br_new["b8_s42"] + br_new["b8_s1042"]) / 2
br_old = dict(ng=sv["ng"], lora_fold_mean=sv["lora_folds"].mean(0), lora_full=sv["lora_full"], deb=sv["deb"], b8_s42=sv["b8_folds_s42"].mean(0),
              b8_s1042=sv["b8_folds_s1042"].mean(0))
br_old["b8_avg"] = (br_old["b8_s42"] + br_old["b8_s1042"]) / 2
NAMES = dict(ng="n-gram", lora_fold_mean="4B fold 평균", lora_full="4B full", deb="DeBERTa", b8_s42="8B s42 (fold 평균)", b8_s1042="8B s1042 (fold 평균)",
             b8_avg="8B 두 시드 평균")
print("| 분기 | (가) 새 행 | H41 2,700행 | (나) 합친 표본 |\n|---|:-:|:-:|:-:|")
rec = {}
for k, nmk in NAMES.items():
    pn, ph = br_new[k].argmax(1), br_old[k].argmax(1)
    pb, yb = np.concatenate([ph, pn]), np.concatenate([yh, yn])
    summary["single"][k] = dict(A=bas(yn, pn), H41=bas(yh, ph), B=bas(yb, pb))
    rec[k] = [float((pb[yb == c] == c).mean()) for c in range(K)]
    print(f"| {nmk} | {bas(yn, pn):.4f} | {bas(yh, ph):.4f} | {bas(yb, pb):.4f} |")
print("\n라벨별 recall, (나) 합친 표본 기준")
print("| 라벨 | " + " | ".join(NAMES.values()) + " |\n|---|" + ":-:|" * len(NAMES))
for c, lab in enumerate(LABELS):
    print(f"| {lab} | " + " | ".join(f"{rec[k][c]:.3f}" for k in NAMES) + " |")
summary["single_recall_B"] = {k: dict(zip(LABELS, v)) for k, v in rec.items()}

# ---------------------------------------------------------------- 6. 판정 입력
print("\n== 6. 판정 입력 (판정은 S1)")
tr = rep.get("time_rule") or {}
if "B" in sets and use_b:
    r = summary["cmp"]["B"]["① 8B 더하기만 − v15"]
    reading = "8B 더하기 test 전이 없음" if r["p_pos"] <= 0.10 else "LB 1회가 못 본 것" if r["p_pos"] >= 0.90 else "못 가림"
    ra = summary["cmp"]["A"]["① 8B 더하기만 − v15"]
    line = (f"판정 입력: ① 8B 더하기만 − v15, (나) 합친 {r['n']:,}행 ΔBA {r['delta']:+.4f} [{r['lo']:+.4f}, {r['hi']:+.4f}] P(Δ > 0) {r['p_pos']:.3f} "
            f"고침 {r['fix']} / 망침 {r['broke']} f {r['f']:.4f} → 미리 적은 해석 \"{reading}\" | (가) 새 {ra['n']:,}행 {ra['delta']:+.4f} [{ra['lo']:+.4f}, {ra['hi']:+.4f}] "
            f"P {ra['p_pos']:.3f} | 다시 계산 {rc_verdict} (최대 차이 {mx:.1e}) | 새 행 줄임 {'예(단 1만)' if tr.get('cut_to_tier1') else '아니오'}")
else:
    reading = "(나) 없음, 해석 보류"
    line = f"판정 입력: (나) 합친 표본을 쓰지 못함 ({rc_verdict}; 표본 {sorted(sets)}) → \"{reading}\". (가)는 위 표에 보고만."
print(line)
summary["verdict_input"] = dict(reading=reading, line=line)
with open(OUT / "r7_eval.json", "w", encoding="utf-8") as f:
    json.dump(summary, f, ensure_ascii=False, indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o))
print(f"\n저장: {OUT / 'r7_eval.json'}")
print("### R7 eval 끝")
