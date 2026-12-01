"""v13-H1 사전 점검 R1 (design.md 5장). 커널이 저장한 OOF를 로컬 h1lib로 잽니다. CPU만.

입력 (커널 출력, out/v13/H1/kernel_out/):
  oof_v10.npz          ng_logits, lora_logits(v9), deb_logits, lora4_logits(v4), y, ids
  ntl_lora_v4_oof.npz  oof, test, y, fold, ids, test_ids
  *.log                커널 로그 (v4 OOF BA, 온도, 게이트 뒤, SK 줄을 옮김)
R1 (제출 조건):
  D4B 쪽(ng 0.2 / v9 0.4 / v4 0.2 / deb 0.2) SK = 0.6479 ± 0.001
  V11 쪽(ng 0.2 / v9 0.6 / deb 0.2)          SK = 0.6446 ± 0.001
SK = 게이트 뒤 + Sinkhorn(rho 0.35, 10회, damping 0.5) OOF BA. 계산은 h1lib Blend·best_t·lsm·sinkhorn_balance
(h6_eval.py의 D4B와 같은 식: V11.blend(ng 0.2 / v9 0.4 / deb 0.2) + 0.2 · lsm(z_v4 / T_v4), 게이트 특화 LR은 V11의 ng·v9·deb).
함께 보고(조건 아님): 커널 로짓과 로컬의 최대 차이, v4 OOF와 analysis_v4/oof_v4.npz lora_oof의 최대 차이·argmax 차이 수.

사용: .venv/bin/python -I -W ignore analysis_v13/H1_lora4_blend/h1_r1.py [--dir out/v13/H1/kernel_out] > analysis_v13/H1_lora4_blend/logs/h1_r1.log
끝 줄: "R1 통과" 또는 "R1 실패"
"""
import argparse
import glob
import json
import re
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "analysis_v12/H1_blend_w"))
from h1lib import DEB_PATHS, W_BASE, Blend, bas, best_t, load_base, load_deb, lsm, sinkhorn_balance  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--dir", default=str(ROOT / "out/v13/H1/kernel_out"))
args = ap.parse_args()
KD = Path(args.dir)
TOL = 0.001
REF = dict(D4B=0.6479, V11=0.6446)
W_REST, W_ADD = dict(lora=0.4, deb=0.2, ng=0.2), 0.2

mt = lambda p: time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(p.stat().st_mtime))
D = load_base()
y, folds, N = D["y"], D["folds"], len(D["y"])
deb_local = load_deb(DEB_PATHS["H4"], D)
v4_local = np.load(ROOT / "analysis_v4/oof_v4.npz", allow_pickle=True)["lora_oof"]

kz = np.load(KD / "oof_v10.npz")
k4 = np.load(KD / "ntl_lora_v4_oof.npz")
print(f"== 0. 입력 (커널 출력 {KD})")
print(f"  oof_v10.npz 키 {sorted(kz.files)} | 수정 시각 {mt(KD / 'oof_v10.npz')}")
print(f"  ntl_lora_v4_oof.npz 키 {sorted(k4.files)}, oof {k4['oof'].shape} {k4['oof'].dtype}, test {k4['test'].shape} | 수정 시각 {mt(KD / 'ntl_lora_v4_oof.npz')}")
assert sorted(k4.files) == sorted(["oof", "test", "y", "fold", "ids", "test_ids"])
assert "lora4_logits" in kz.files
same = dict(ids=bool((kz["ids"] == D["ids"].astype(str)).all()), y=bool((kz["y"] == y).all()),
            v4_ids=bool((k4["ids"] == D["ids"].astype(str)).all()), v4_y=bool((k4["y"] == y).all()),
            v4_fold=bool((k4["fold"] == D["fold"]).all()))
print(f"  커널 ids·y·fold가 로컬(oof_v10·oof_v4)과 같음 {same}")
assert all(same.values())

ng, v9, deb, v4 = kz["ng_logits"], kz["lora_logits"], kz["deb_logits"], kz["lora4_logits"]
for a in (ng, v9, deb, v4):
    assert a.shape == (N, 18) and np.isfinite(a).all()

print("\n== 1. 커널 로짓 vs 로컬 (함께 보고, 조건 아님)")
for name, k, loc in (("n-gram", ng, D["ng"]), ("LoRA v9", v9, D["lora"]), ("DeBERTa H4", deb, deb_local),
                     ("LoRA v4 (oof_v4.npz lora_oof)", v4, v4_local)):
    print(f"  {name:30s}: 최대 |차이| {np.abs(k.astype(np.float64) - loc.astype(np.float64)).max():.3e}, "
          f"argmax 차이 {int((k.argmax(1) != loc.argmax(1)).sum())}개 / {N}")
print(f"  oof_v10.npz lora4_logits = ntl_lora_v4_oof.npz oof: {np.array_equal(v4, k4['oof'])}")
print(f"  v4 단독 OOF BA (온도 1 argmax): 커널 {bas(y, v4.argmax(1)):.4f}, 로컬 oof_v4 {bas(y, v4_local.argmax(1)):.4f}")

print("\n== 2. 커널 OOF를 h1lib로 잼 (n = 2,699, 회사 게이트 특화 LR = ng·v9·deb, Sinkhorn rho 0.35)")
b = Blend(ng, v9, deb, y, folds)
T4 = best_t(v4, y)
print(f"  분기 온도 {b.T} | v4 온도 {T4}")
BL = {"V11": b.blend(W_BASE), "D4B": b.blend(W_REST) + W_ADD * lsm(v4, T4)}
RES = {}
for arm, bl in BL.items():
    g = b.gate(bl)
    sk = sinkhorn_balance(g)
    RES[arm] = dict(M1=bas(y, bl.argmax(1)), M2=bas(y, g.argmax(1)), SK=bas(y, sk.argmax(1)))
    lab = "ng 0.2 / v9 0.6 / deb 0.2" if arm == "V11" else "ng 0.2 / v9 0.4 / v4 0.2 / deb 0.2"
    print(f"  [{arm}] {lab}: M1 블렌드 {RES[arm]['M1']:.4f} | M2 게이트 뒤 {RES[arm]['M2']:.4f} | SK 게이트 뒤 + Sinkhorn {RES[arm]['SK']:.4f}")
print(f"  D4B − V11: M1 {RES['D4B']['M1'] - RES['V11']['M1']:+.4f}, M2 {RES['D4B']['M2'] - RES['V11']['M2']:+.4f}, "
      f"SK {RES['D4B']['SK'] - RES['V11']['SK']:+.4f}")

print("\n== 3. 커널 로그 줄")
logs = sorted(glob.glob(str(KD / "*.log")))
print(f"  로그 파일: {logs}")
KEYS = ("v4 fold", "v4 LoRA OOF BA", "v4 LoRA 온도", "LoRA OOF BA", "n-gram 온도", "LoRA 온도", "DeBERTa 온도", "고정한 가중치",
        "최종 검증 BA", "게이트 입력 분기", "OOF BA: 블렌드", "rho=0.35", "[블렌드 OOF]", "테스트에 적용", "submission.parquet 저장 완료")
for lp in logs:
    raw = Path(lp).read_text(encoding="utf-8", errors="replace")
    try:
        texts = "".join(e.get("data", "") for e in json.loads(raw))
    except ValueError:
        texts = raw
    for line in texts.splitlines():
        if any(k in line for k in KEYS):
            print("  | " + line.rstrip())
    m = re.findall(r"(\d+\.\d)분", texts)
    if m:
        print(f"  마지막 경과 시간 표시: {m[-1]}분")

print("\n== 4. R1 판정 (design.md 5장)")
ok = True
for arm in ("D4B", "V11"):
    v = RES[arm]["SK"]
    good = abs(v - REF[arm]) <= TOL + 1e-12
    ok &= good
    print(f"  {arm} SK {v:.4f} (기대 {REF[arm]} ± {TOL}, {REF[arm] - TOL:.4f} ~ {REF[arm] + TOL:.4f}) -> {'맞음' if good else '틀림'}")
print("R1 통과" if ok else "R1 실패")
