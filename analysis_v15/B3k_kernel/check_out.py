"""v15-B3k: 커널 커밋 실행 출력 점검 (design.md 7.1). 제출 전 판단 자료를 만듭니다.

보는 것:
  C1 submission.parquet 형식(열 id·model, 3행, id = 공개 test id, 라벨 18개 안)과 v15 커널 커밋 실행 제출 파일과 다른 행 수
  C2 v15와 같은 부분이 같은 값인지: 4B fold별 test 로짓, 대리 행 분기 로짓(ng, lora_folds, deb)을 v15 커널 출력과 비교
  C3 8B: fold 10개 끝냄·건너뜀 없음, 어댑터 md5 = 올린 파일 md5, 알림 없음
  C4 대리 test 경로: v15 경로와 B3 경로의 1순위가 다른 비율, 라벨 분포, ΔBA(프롬프트 단위 paired bootstrap, tools/eval/proxy_boot.py)
     해 문턱(ΔBA ≤ −0.010이고 P(Δ > 0) ≤ 0.05)이면 기본값 "제출하지 않음"
  C5 커널 안 OOF 점검: 서버 기대값과 ±0.0005 안인지 (밖이면 기본값 "제출하지 않음")
  C6 시간 표와 채점 재실행 예상 T(N) (이 커널이 잰 행당 초로)
블렌드·게이트·X 슬롯·Sinkhorn은 여기서 다시 계산하지 않습니다(커널이 저장한 예측을 읽기만 함).

사용: .venv/bin/python -I -W ignore analysis_v15/B3k_kernel/check_out.py [커널 출력 폴더]
"""
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
sys.path.insert(0, str(ROOT / "tools/eval"))
from proxy_boot import paired_group_boot  # noqa: E402

KO = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "out/v15/B3k/kernel_out"
V15 = ROOT / "out/v14/H41/kernel_out"
CONF = json.loads((HERE / "b3k_config.json").read_text(encoding="utf-8"))
ok = True
default = "제출"
why = []


def check(name, cond, detail=""):
    global ok
    ok &= bool(cond)
    print(f"{'PASS' if cond else 'FAIL'} {name} {detail}", flush=True)
    return bool(cond)


R = json.load(open(KO / "b3k_report.json"))
logs = sorted(KO.glob("*.log"))
log_txt = "\n".join(p.read_text(encoding="utf-8", errors="replace") for p in logs)
print(f"커널 출력 {KO.relative_to(ROOT)}: {sorted(p.name for p in KO.iterdir())}")
check("C0 끝 표시, 실패 표시·알림 없음", "== B3K DONE ==" in log_txt and "== B3K FAIL ==" not in log_txt and not R["notes"] and "PROXY FAILED" not in log_txt
      and "CHECK FAILED" not in log_txt and R["rerun"] is False, f"알림 {R['notes']}")

# ---------------------------------------------------------------- C1 제출 파일
test = pd.read_csv(ROOT / "data/name-that-llm/test.csv")
sub = pd.read_parquet(KO / "submission.parquet")
sub15 = pd.read_parquet(V15 / "submission.parquet")
zc = np.load(KO / "b3k_test_compare.npz")
LABELS = [str(v) for v in zc["labels"]]
check("C1 submission.parquet: 열 id·model, 3행, id = 공개 test id, 라벨 18개 안", list(sub.columns) == ["id", "model"] and len(sub) == len(test) == 3
      and (sub.id.astype(str).values == test.id.astype(str).values).all() and sub.model.isin(LABELS).all() and len(LABELS) == 18, str(sub.model.tolist()))
nd = int((sub.model.values != sub15.model.values).sum())
print(f"   v15 커널 커밋 실행 제출 파일과 1순위가 다른 행: {nd} / 3 | v15 {sub15.model.tolist()} | 커널 안 v15 경로 다시 계산과 다른 행 {R['test_compare']['diff_v15']}, "
      f"X 슬롯만 뺀 경로와 다른 행 {R['test_compare']['diff_noX']}")
check("C1 커널 안에서 다시 계산한 v15 경로의 1순위 = v15 커널의 제출 파일", [LABELS[i] for i in zc["pred_v15"]] == sub15.model.tolist()
      and [LABELS[i] for i in zc["pred_b3"]] == sub.model.tolist())

# ---------------------------------------------------------------- C2 v15와 같은 부분
t15, tb = np.load(V15 / "h41_test_logits.npz"), np.load(KO / "h41_test_logits.npz")
p15, pb = np.load(V15 / "h41_proxy_logits.npz"), np.load(KO / "h41_proxy_logits.npz")
d_test = float(np.abs(t15["lora_folds"] - tb["lora_folds"]).max())
d_px = {k: float(np.abs(p15[k].astype(np.float64) - pb[k].astype(np.float64)).max()) for k in ("ng", "lora_folds", "deb")}
top = {k: float((p15[k].argmax(-1) != pb[k].argmax(-1)).mean()) for k in ("ng", "lora_folds", "deb")}
check("C2 v15와 같은 분기(4B fold 5개, n-gram, DeBERTa)의 로짓이 v15 커널 출력과 같음 (GPU fp16이라 작은 차이는 허용: 1순위 다른 비율 ≤ 0.002)",
      (p15["ids"] == pb["ids"]).all() and max(top.values()) <= 0.002,
      f"test 4B fold 로짓 최대 차이 {d_test:.3g} | 대리 로짓 최대 차이 {({k: round(v, 5) for k, v in d_px.items()})} | 대리 1순위 다른 비율 {top}")

# ---------------------------------------------------------------- C3 8B
md5 = dict(l.split()[::-1] for l in (ROOT / "out/v15/B3k/kds_md5.txt").read_text().splitlines() if l.strip())
fd = R["folds"]
check("C3 8B fold 10개 끝냄(seed 42 0~4, seed 1042 0~4), 건너뜀 없음, 어댑터 md5 = 올린 파일", [(f["seed"], f["fold"]) for f in fd] == [(s, k) for s in ("s42", "s1042") for k in range(5)]
      and R["skipped"] == [] and all(md5[Path(f["file"]).name] == f["md5"] for f in fd) and all(f["zero_rows"] == 0 for f in fd)
      and R["b8_folds_done"] == {"s42": 5, "s1042": 5}, f"8B 모델 {R['build8']['hidden_size']} / {R['build8']['layers_orig']}층, 학습 파라미터 {R['build8']['trainable']:,}")
check("C3 블렌드 가중치와 X 슬롯 상수", R["weights"] == {"ng": 0.2, "lora": round(0.6 - CONF["w"], 4), "deb": 0.2, "b8": CONF["w"]} and R["x_test"]["T"] == CONF["T_full"]
      and R["xenc"]["seeds"] == [42, 142], f"{R['weights']} | T {R['x_test']['T']}")
zt = np.load(KO / "b3k_test_logits.npz")
check("C3 8B test 로짓 = 두 시드 fold 평균의 평균, 유한", np.abs(zt["b8_test"] - (zt["b8_folds_s42"].mean(0) + zt["b8_folds_s1042"].mean(0)) / 2).max() < 1e-5
      and np.isfinite(zt["b8_test"]).all(), f"8B 단독 test 1순위 {[LABELS[i] for i in zt['b8_test'].argmax(1)]}")

# ---------------------------------------------------------------- C4 대리 test 경로
zp = np.load(KO / "b3k_proxy.npz")
P = pd.read_parquet(ROOT / "out/v14/H41/proxy/h41_proxy.parquet")
P = P.set_index(P.id.astype(str)).loc[[str(v) for v in zp["ids"]]]
y = zp["y"]
assert (P.model.map({n: i for i, n in enumerate(LABELS)}).values == y).all()
pv, pn, pb3 = zp["pred_v15"], zp["pred_b3_noX"], zp["pred_b3"]
r = paired_group_boot(y, pv, pb3, P.prompt_key.values, 18)
r8 = paired_group_boot(y, pv, pn, P.prompt_key.values, 18)
rx = paired_group_boot(y, pn, pb3, P.prompt_key.values, 18)
h41 = json.load(open(ROOT / "out/v14/H41/p0b/summary.json"))
print(f"\n== C4 대리 test 경로 ({len(y):,}행, 프롬프트 {r['n_groups']}개, 프롬프트 단위 paired bootstrap 2,000회)")
print(f"   대리 BA: v15 경로 {r['ba_a']:.4f} (H41 P0-b의 H41 경로 {h41['BA_H41']:.4f}) → B3 경로 {r['ba_b']:.4f}")
print(f"   ΔBA (B3 − v15) {r['delta']:+.4f} [{r['lo']:+.4f}, {r['hi']:+.4f}], P(Δ > 0) {r['p_pos']:.3f} | 1순위 다른 비율 {r['diff'] / r['n']:.4f} ({r['diff']} / {r['n']}) | "
      f"고침 {r['fix']} / 망침 {r['broke']}")
print(f"   나눠 보기: 8B 더하기만(X 슬롯 없이) Δ {r8['delta']:+.4f} [{r8['lo']:+.4f}, {r8['hi']:+.4f}] P {r8['p_pos']:.3f} 고침 {r8['fix']} / 망침 {r8['broke']} | "
      f"그 위에 X 슬롯 Δ {rx['delta']:+.4f} [{rx['lo']:+.4f}, {rx['hi']:+.4f}] P {rx['p_pos']:.3f} 고침 {rx['fix']} / 망침 {rx['broke']} (바뀐 {rx['diff']}행)")
xs = R["proxy"]["x"]
print(f"   대리 X 슬롯 {xs['x_total']}개 {xs['X']} (순서쌍 {xs['pairs']}개, 짝 상대 최대 {xs['partners_max']}개), 대리 묶음 {R['proxy']['clusters']}개")
cb, cv = np.bincount(pb3, minlength=18), np.bincount(pv, minlength=18)
print("   라벨별 예측 수 (대리 행은 라벨당 150): " + ", ".join(f"{LABELS[i]} {cv[i]}→{cb[i]}" for i in range(18)))
print(f"   예측 수 범위: v15 {cv.min()} ~ {cv.max()}, B3 {cb.min()} ~ {cb.max()} | 150에서 벗어난 절댓값 평균 v15 {np.abs(cv - 150).mean():.1f}, B3 {np.abs(cb - 150).mean():.1f}")
check("C4 커널의 대리 v15 경로 BA가 H41 P0-b의 값과 가까움 (±0.003: 같은 구성, GPU 실행 차이)", abs(r["ba_a"] - h41["BA_H41"]) <= 0.003, f"{r['ba_a']:.4f} 대 {h41['BA_H41']:.4f}")
check("C4 report의 값과 다시 센 값이 같음", abs(R["proxy"]["ba"]["b3"] - r["ba_b"]) < 1e-9 and abs(R["proxy"]["ba"]["v15"] - r["ba_a"]) < 1e-9 and R["proxy"]["rows"] == len(y))
harm = r["delta"] <= -0.010 and r["p_pos"] <= 0.05
print(f"   해 문턱 (ΔBA ≤ −0.010이고 P(Δ > 0) ≤ 0.05): {'걸림' if harm else '안 걸림'}")
if harm:
    default = "제출하지 않음"
    why.append(f"대리 test 해 문턱에 걸림 (ΔBA {r['delta']:+.4f}, P {r['p_pos']:.3f})")

# ---------------------------------------------------------------- C5 커널 안 OOF 점검
oc = R.get("oof_check")
print("\n== C5 커널 안 OOF 점검")
if oc is None:
    check("C5 OOF 점검이 돌았음", False)
    default = "제출하지 않음"
    why.append("커널 안 OOF 점검이 돌지 않음")
else:
    print(f"   커널: 블렌드 {oc['blend']:.4f} / 게이트 뒤 {oc['gate']:.4f} / X 슬롯 뒤 {oc['gate_x']:.4f} / SK {oc['sk']:.4f} | 서버 기대 {oc['expect']} | 차이 "
          f"{({k: round(v, 5) for k, v in oc['diff'].items()})}")
    print(f"   전체 OOF T {oc['T_full']} (상수와 {'같음' if oc['T_full_same'] else '다름'}) | X {oc['stat']['used']} / {oc['stat']['x']}, 순서쌍 {oc['stat']['got']} / {oc['stat']['need']} "
          f"(서버 {CONF['expect']['x_used']} / {CONF['expect']['x_all']}, {CONF['expect']['got']} / {CONF['expect']['need']})")
    if not check("C5 커널 OOF 단계별 BA가 서버 기대값과 ±0.0005 안", oc["ok"], f"최대 차이 {max(abs(v) for v in oc['diff'].values()):.5f}"):
        default = "제출하지 않음"
        why.append(f"커널 안 OOF 점검이 기대값과 어긋남 (최대 차이 {max(abs(v) for v in oc['diff'].values()):.4f})")

# ---------------------------------------------------------------- C6 시간
print("\n== C6 시간")
seg, m = R["segments_s"], R["marks"]
print("   구간(분): " + " + ".join(f"{k} {v / 60:.1f}" for k, v in seg.items()) + f" = {m['end'] / 60:.1f}분 ({m['end'] / 3600:.2f}시간)")
px4 = [int(s) for s in re.findall(r"H41 대리 lora_folds: \(\d+, 18\) \((\d+)초\)", log_txt)]
pxo = {k: int(v) for k, v in re.findall(r"H41 대리 (ng|deb|lora_full): \(\d+, 18\) \((\d+)초\)", log_txt)}
ng_min = re.findall(r"n-gram 구간까지 프로세스 최대 메모리\(RSS\): [0-9.]+GB \| ([0-9.]+)분", log_txt)
n_px = int(pb["ids"].shape[0])
r4 = float(np.mean(px4)) / n_px if px4 else float("nan")
r8s, r8p = R["b8_test_s_per_row"], R["b8_proxy_s_per_row"]
load8 = float(np.mean([f["load_s"] for f in fd]))
px8 = sum(f["proxy_s"] or 0 for f in fd)
print(f"   8B: 모델 올리기 {R['build8']['total_s']:.0f}초, 어댑터 읽기 평균 {load8:.1f}초, 대리 행당 {r8p:.4f}초 ({1 / r8p:.1f}행/초), fold별 대리 "
      f"{[round(f['proxy_s']) for f in fd]}초, 8B 대리 합 {px8 / 60:.1f}분 | GPU 최대 할당 {R.get('infer8_peak_alloc_gib')}GiB / 예약 {R.get('infer8_peak_reserved_gib')}GiB")
print(f"   4B: 대리 fold당 {px4}초 (행당 {r4:.4f}초), full {pxo.get('lora_full')}초 | DeBERTa 대리 {pxo.get('deb')}초 | n-gram 대리 {pxo.get('ng')}초 | n-gram 구간 끝 {ng_min}분")
print(f"   X 슬롯: 교차 인코더 {R['xenc']['s']:.0f}초 (test 순서쌍 {R['x_test']['pairs']}개 + 대리 {xs['pairs']}개, 두 시드), GPU 최대 {R['xenc'].get('peak_alloc_gib')}GiB")
# 채점 재실행 예상: 커밋 실행 전체에서 대리 계산·요약을 빼고, test 행 수 N에 비례하는 몫을 더함
proxy_total = sum(px4) + sum(pxo.values()) + px8
fixed = m["end"] - proxy_total - seg["요약"] - seg["X 슬롯"]
x_fixed = 60.0  # 교차 인코더 두 번 읽기 + 묶음 계산의 고정 몫(추정). 순서쌍 몫은 아래 x_row
x_row = R["xenc"]["s"] / max(R["x_test"]["pairs"] + xs["pairs"], 1) / 1.0 * (xs["pairs"] / max(n_px, 1))  # 대리 행당 교차 인코더 초(순서쌍 밀도는 대리와 같다고 봄)
per_row = 6 * r4 + (pxo.get("deb", 0) + pxo.get("ng", 0)) / n_px + 10 * r8p + x_row
print(f"   재실행 예상 T(N) = 고정 {fixed / 60:.1f}분 + X 고정 {x_fixed / 60:.0f}분 + N × {per_row:.3f}초 (4B 6회 {6 * r4:.3f} + 8B 10회 {10 * r8p:.3f} + DeBERTa·n-gram "
      f"{(pxo.get('deb', 0) + pxo.get('ng', 0)) / n_px:.3f} + X {x_row:.4f})")
for n in (4000, 5000, 6000, 8000):
    t = (fixed + x_fixed + n * per_row) / 3600
    print(f"     N = {n:,}: {t:.2f}시간 {'(멈춤 8.0시간 안)' if t <= 8.0 else '(멈춤 8.0시간을 넘음: 남은 8B fold 건너뜀)'}")
n_max = (8.0 * 3600 - fixed - x_fixed) / per_row
print(f"     8.0시간에 닿는 N ≈ {n_max:,.0f}행")

print(f"\n== 점검 {'통과' if ok else '실패 항목 있음'} | 결정 요청 기본값: {default}" + (f" ({'; '.join(why)})" if why else ""))
print("### B3K CHECK_OUT 끝")
