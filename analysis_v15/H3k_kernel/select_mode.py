"""v15-H3k: 추론 방식 재기 커널 출력(h3k_probe.json)에 design.md 3장의 미리 적은 규칙을 적용하고, 시간 규칙(5장)으로 fold 수와 대리 표본을 정합니다.

규칙 (design.md 3.3, 요약):
  1. (가) = nf4 두 변형 중 PC OOF와 1순위 일치율이 높은 것 (0.5%p 안이면 빠른 쪽, 540행을 끝낸 것이 하나면 그것)
  2. (가)와 (나) fp16 중 일치율이 높은 것 (0.5%p 안이면 빠른 쪽)
  3. 둘 다 98% 미만이면 멈춤 → 결정 요청 (기본값: 커밋 실행 안 함)
  4. bitsandbytes 설치 실패 → (나)가 98% 이상이면 (나), 아니면 3
  5. 베이스 sha256이 PC와 다르면 멈춤 → 결정 요청
  6. 가장 긴 배치 OOM → 배치 8 (이 스크립트는 알리기만 함)
사용: .venv/bin/python -I analysis_v15/H3k_kernel/select_mode.py [--write]   (--write: h3k_config.json의 mode·folds·proxy_set을 고침)
"""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
P = json.loads((ROOT / "out/v15/H3k/probe_out/h3k_probe.json").read_text(encoding="utf-8"))
CONF_PATH = HERE / "h3k_config.json"
CONF = json.loads(CONF_PATH.read_text(encoding="utf-8"))
M = P["modes"]
TH, NEAR = 0.98, 0.005
S8_FP16, FIXED_MIN, ROW_OTHER = 0.1632, 29.8, 0.019  # design.md 5장 (B3k 커널 실측: 8B fp16 초/행·fold, 고정 구간, 행당 n-gram·DeBERTa)

print(f"환경: {P['env']}")
print(f"입력: {P['input']}")
print(f"베이스 sha256 모두 같음: {P.get('sha256_all_same')} | 폴더 파일 {P.get('base_files')}")
for k, v in (P.get("sha256") or {}).items():
    print(f"  {k}: {'같음' if v['same'] else '다름'} ({v['got']})")
print(f"토큰: {P.get('tokens')}")
print("\n| 방식 | 540행 끝냄 | PC OOF와 1순위 일치율 (다른 행) | 로짓 최대 차이 | 평균 차이 | fold 0 BA (PC {:.4f}) | 초/행 | 몸통 읽기 초 | GPU 최대 할당 GiB | 가장 긴 배치(16 × 769) 초/배치·OOM | test 3행 1순위 같음·최대 차이 |".format(P["input"]["ba_pc"]))
print("|---|:-:|:-:|:-:|:-:|:-:|:-:|:-:|:-:|:-:|:-:|")
for name, r in M.items():
    if r["done"]:
        lg = r.get("longest") or {}
        print(f"| {name} | 예 | {r['top1_agree']:.4f} ({r['n_top1_diff']}) | {r['maxdiff']:.4g} | {r['meandiff']:.4g} | {r['ba']:.4f} | {r['s_per_row']:.4f} | "
              f"{r['build']['read_s']:.1f} | {r.get('peak_alloc_gib', float('nan')):.2f} | {lg.get('s_per_batch')} · {lg.get('oom')} (최대 할당 {lg.get('peak_alloc_gib')}) | "
              f"{r.get('test_top1_same')} · {r.get('test_maxdiff')} |")
    else:
        pre = r.get("pre")
        print(f"| {name} | 아니오: {r['reason']} | " + (f"먼저 잰 {pre['rows']}행 {pre['top1_agree']:.4f} | {pre['maxdiff']:.4g} | — | — | {pre['s_per_row']:.4f}" if pre else "— | — | — | — | —") + " | — | — | — | — |")
print(f"방식끼리 1순위 일치: {P.get('pairs')} | 커널 합 {P.get('minutes'):.1f}분 | 알림 {P.get('notes')}")

done = {k: r for k, r in M.items() if r["done"]}


def better(a, b):
    """일치율이 높은 쪽, 0.5%p 안이면 빠른 쪽."""
    if a is None or b is None:
        return a or b
    da = done[a]["top1_agree"] - done[b]["top1_agree"]
    if abs(da) <= NEAR:
        return a if done[a]["s_per_row"] <= done[b]["s_per_row"] else b
    return a if da > 0 else b


nf4 = [k for k in ("nf4-fp16", "nf4-bf16") if k in done]
ga = better(nf4[0], nf4[1]) if len(nf4) == 2 else (nf4[0] if nf4 else None)
na = "fp16" if "fp16" in done else None
print(f"\n규칙 1: (가) = {ga} (540행을 끝낸 nf4 변형 {nf4})")
stop = None
if P.get("sha256_all_same") is False:
    stop = "규칙 5: 베이스 파일 sha256이 PC와 다름"
pick = better(ga, na)
cands = [k for k in (ga, na) if k]
if not cands:
    stop = stop or "끝낸 방식이 없음"
elif all(done[k]["top1_agree"] < TH for k in cands):
    stop = stop or f"규칙 3: 끝낸 방식이 모두 98% 미만 ({ {k: round(done[k]['top1_agree'], 4) for k in cands} })"
elif done[pick]["top1_agree"] < TH:
    pick = max(cands, key=lambda k: done[k]["top1_agree"])
print(f"규칙 2: (가) {ga} " + (f"{done[ga]['top1_agree']:.4f} / {done[ga]['s_per_row']:.4f}초·행" if ga else "없음") + " 대 (나) fp16 "
      + (f"{done[na]['top1_agree']:.4f} / {done[na]['s_per_row']:.4f}초·행" if na else "없음") + f" → **{pick}**")
if stop:
    print(f"\n== 멈춤: {stop} → 결정 요청 (기본값: 커밋 실행 안 함)")
    sys.exit(2)
r = done[pick]
if (r.get("longest") or {}).get("oom"):
    print("규칙 6: 가장 긴 배치 OOM → 배치 8로 내려야 함 (predict_batch_size)")

# ---------------------------------------------------------------- 시간 규칙 (design.md 5장)
ratio = r["s_per_row"] / done["fp16"]["s_per_row"] if "fp16" in done else 1.0
s8 = S8_FP16 * ratio
T = lambda n, k: (FIXED_MIN * 60 + n * (k * s8 + ROW_OTHER)) / 3600
n_at = lambda k: int((8.0 * 3600 - FIXED_MIN * 60) / (k * s8 + ROW_OTHER))
print(f"\n시간 규칙: 고른 방식 {pick}의 초/행 {r['s_per_row']:.4f} = fp16의 {ratio:.3f}배 → s8 = 0.1632 × {ratio:.3f} = {s8:.4f}초/행·fold (B3k 실측 fp16 0.1632 기준)")
print("| fold 모델 수 | 4,000행 재실행 | 6,000행 재실행 | 8.0시간에 닿는 행 수 |\n|:-:|:-:|:-:|:-:|")
for k in (5, 10):
    print(f"| {k} | {T(4000, k):.2f}시간 | {T(6000, k):.2f}시간 | 약 {n_at(k):,} |")
n_models = 5 * len(CONF["seeds"])
k_use = n_models
while k_use > 1 and T(4000, k_use) > 8.0:
    k_use -= 1
print(f"fold 수 규칙: 지금 구성 fold 모델 {n_models}개 → 4,000행 예상 {T(4000, n_models):.2f}시간 {'≤' if T(4000, n_models) <= 8.0 else '>'} 8.0 → fold 모델 {k_use}개"
      + (" (줄이지 않음)" if k_use == n_models else " (줄임)") + f" | 6,000행 민감도 {T(6000, k_use):.2f}시간")
# 커밋 실행 예상: 고정 + 대리 행 n × (k × s8 + 행당 n-gram·DeBERTa) + 검증 행 다시 계산 2,699 × s8 × (시드 수)
commit = lambda n: (FIXED_MIN * 60 + n * (k_use * s8 + ROW_OTHER) + 2699 * s8 * len(CONF["seeds"])) / 3600
sets = [("B", 6295), ("B1", 5400), ("H41", 2700)]
CAP = CONF.get("commit_cap_h", 2.4)  # 설계 5장은 2.4시간. 10 fold 한 번으로 바뀐 뒤 4.0시간(design.md 10.3)
print("커밋 실행 예상 (대리 표본별): " + ", ".join(f"{nm} {n:,}행 {commit(n):.2f}시간" for nm, n in sets) + f" | 규칙: {CAP}시간 넘으면 다음 표본으로")
pset = next((nm for nm, n in sets if commit(n) <= CAP), "H41")
print(f"대리 표본: **{pset}** (예상 {commit(dict(sets)[pset]):.2f}시간)")
out = dict(mode=pick, top1_agree=r["top1_agree"], s_per_row=r["s_per_row"], ratio=ratio, s8=s8, folds=list(range(5))[: max(1, k_use // len(CONF["seeds"]))] if k_use < n_models else CONF["folds"],
           proxy_set=pset, T4000=T(4000, k_use), T6000=T(6000, k_use), n_at_8h=n_at(k_use), commit_est_h=commit(dict(sets)[pset]))
print("고른 값:", json.dumps(out, ensure_ascii=False))
if "--write" in sys.argv:
    CONF.update(mode=pick, proxy_set=pset, folds=out["folds"])
    CONF_PATH.write_text(json.dumps(CONF, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print("h3k_config.json 고침:", {k: CONF[k] for k in ("mode", "proxy_set", "folds")})
