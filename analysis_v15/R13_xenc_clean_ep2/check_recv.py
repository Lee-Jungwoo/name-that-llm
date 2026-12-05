"""재는 일 v15-R13: 받은 뒤 점검 (R11 check_recv.py 사본, 1a5a1fd의 T1 확인 그대로. 견주는 표를 원 s142 대신 R11 clean s142로, seed 42, 스텝 2 × 1,328, 1 epoch 끝 표도 봄)
원 설명: 재는 일 v15-R11: 받은 뒤 점검 (design.md 6장 "받은 뒤"). CPU, 모델 없음, 1분 안.

out/v15/R11/clean/의 산출이 다 왔고 맞는지 봅니다(평가 식 없음: 파일·키·md5·끝 표시만).
  - xenc_scores_clean_s142.parquet 14,344행의 키(i, j, pair)·id·needed·true_pair = 원 s142 표 = R8 clean 표, 학습 전 점수 s_s1h 최대 차이(기대 0)
  - times_clean_s142.json: seed 142, T1~T7·T4c 맞음, T4c 수 = r8_expect.json, 학습 21,242짝 1,328스텝, 서버 md5 = VM md5(점수 표·검증 표·가중치·대리 표)
  - 대리 순서쌍 표 r8_pxs_h41·r8_pxs_r7: R8 목록과 키가 같음(두 순서 모두), 값 유한
  - clean.log 끝 표시 "== H22 TRAIN DONE ==", "== R8 PX DONE ==", Traceback·"== H22 FAIL ==" 없음. 라이브러리 판(원 s142·R8 clean과 견줌)
  - 곡선: 검증 짝 대칭화 정확도·손실 중간 점검 횟수
사용: .venv/bin/python -I analysis_v15/R11_xenc_clean_s142/check_recv.py   (끝 표시 "### R11 받은 뒤 점검 끝" / "실패")
"""
import hashlib
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
O = ROOT / "out/v15/R13/clean"
WD = ROOT / "out/v15/R13/weights"
W = WD / "xenc_clean_ep2_seed42.pt"
W1 = WD / "xenc_clean_ep2e1_seed42.pt"
INP = ROOT / "out/v15/R8/inputs"
TAG = "clean_ep2"
KEY, SAME, SC = ["i", "j", "pair"], ["id_i", "id_j", "needed", "true_pair"], ["s_gem", "s_glm", "s_fg53", "s_fgfl"]
ok = []


def check(cond, what):
    ok.append(bool(cond))
    print(f"[점검] {'맞음' if cond else '틀림'}: {what}", flush=True)


def md5(p):
    h = hashlib.md5()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


need = [O / f"xenc_scores_{TAG}.parquet", O / f"val_scores_{TAG}.parquet", O / f"curve_{TAG}.csv", O / f"times_{TAG}.json", O / f"h22_s1h_{TAG}.npz",
        O / "r8_pxs_h41.parquet", O / "r8_pxs_r7.parquet", O / "clean.log", O / "chain.log", W,
        O / f"xenc_scores_{TAG}_e1.parquet", O / f"val_scores_{TAG}_e1.parquet", O / "r8_pxs_e1_h41.parquet", O / "r8_pxs_e1_r7.parquet", W1]
miss = [str(p.relative_to(ROOT)) for p in need if not p.exists()]
check(not miss, f"산출 {len(need)}개가 모두 있음 (없는 것 {miss})")
if miss:
    print("### R13 받은 뒤 점검 실패")
    sys.exit(1)

T = json.load(open(O / f"times_{TAG}.json"))
X = json.loads((HERE / "r8_expect.json").read_text(encoding="utf-8"))
T8 = json.load(open(ROOT / "out/v15/R8/clean/times_clean.json"))
T142 = json.load(open(ROOT / "out/v15/R11/clean/times_clean_s142.json"))
print(f"라이브러리: R13 torch {T['torch']} / transformers {T['transformers']} | R8 clean {T8['torch']} / {T8['transformers']} | R11 clean s142 {T142['torch']} / {T142['transformers']} | GPU {T.get('gpu')}")
# T1에는 ok 키가 없음(노트북이 fold_rows·ids_same·y_same만 적음): ids_same·y_same으로 봄
t1 = T["checks"]["T1"]
t1ok = bool(t1.get("ids_same")) and bool(t1.get("y_same"))
check(T["seed"] == 42 and t1ok and all(T["checks"][k]["ok"] for k in ("T2", "T3", "T4", "T4c", "T5", "T6", "T7")),
      f"times json seed {T['seed']}, T1(ids_same·y_same {t1ok}, fold {t1.get('fold_rows')})·T2~T7·T4c 맞음 ({ {k: v.get('ok') for k, v in T['checks'].items()} })")
c4 = T["checks"]["T4c"]
check(c4["scope_rows"] == 6295 and c4["left"] == 0 and c4["kept"] == X["total"]["kept"]
      and all(c4["info"][n][k] == X["pairs"][n][k] for n in X["pairs"] for k in ("first", "cand_a", "cand_b", "dropped", "kept", "val"))
      and c4["info"] == T8["checks"]["T4c"]["info"],
      f"T4c: 쌍별 수 = r8_expect.json = R8 clean 실행 (뺀 짝 {sum(v['dropped'] for v in c4['info'].values())}, 남은 짝 {c4['kept']:,}, 남은 짝 중 대리 행 {c4['left']})")
tr = T["train"]
check(tr["n_pairs"] == X["total"]["train"] and tr["n_steps"] == 2 * X["steps"] == tr["steps"] and tr["seed"] == 42 and tr["skipped"] == 0,
      f"학습 {tr['n_pairs']:,}짝 {tr['steps']:,} / {tr['n_steps']:,}스텝, 건너뜀 {tr['skipped']}, overflow {tr.get('overflow')}, {tr['minutes']:.1f}분 ({tr['s_per_step']:.2f}초/스텝), 마지막 손실 {tr['final_loss']:.4f} "
      f"| 순서 일치 {T.get('order_consistency')} | 최대 GPU {T.get('gpu_peak_gib'):.2f} GiB | 노트북 {T.get('total_min'):.1f}분 | 단계 {T.get('stages_min')}")
for f, m in T["md5"].items():
    p = WD / f if f.endswith(".pt") else O / f
    check(p.exists() and md5(p) == m, f"md5 {f}: 서버 {md5(p) if p.exists() else None} = VM {m}")

a = pd.read_parquet(O / f"xenc_scores_{TAG}.parquet")
b = pd.read_parquet(ROOT / "out/v15/R11/clean/xenc_scores_clean_s142.parquet")
c = pd.read_parquet(ROOT / "out/v15/R8/clean/xenc_scores_clean.parquet")
check(list(a.columns) == list(b.columns) == list(c.columns) and len(a) == len(b) == len(c) == 14344 and all((a[k].values == b[k].values).all() and (a[k].values == c[k].values).all() for k in KEY + SAME),
      f"xenc_scores_{TAG}.parquet {len(a):,}행: 열과 키(i, j, pair)·id·needed·true_pair가 R11 clean s142 표·R8 clean 표와 같음 (needed {int(a.needed.sum()):,}, 진짜 짝 {int(a.true_pair.sum()):,})")
num = ["s", "s_s1h"] + SC
check(bool(np.isfinite(a[num].values.astype(float)).all()), "점수 열이 모두 유한")
d1, d2 = float(np.abs(a.s_s1h.values - b.s_s1h.values).max()), float(np.abs(a.s_s1h.values - c.s_s1h.values).max())
check(d1 <= 1e-3 and d2 <= 1e-3, f"학습 전 점수 s_s1h 최대 차이: R11 clean s142 대비 {d1:.6g}, R8 clean 대비 {d2:.6g} (기대 0. 0이 아니면 GPU 실행의 자릿수 차이로 적음)")
for nm, t in (("R11 clean s142", b), ("R8 clean s42", c)):
    x, y = a.s.values.astype(float), t.s.values.astype(float)
    print(f"  s: clean ep2 대 {nm} |차이| 최대 {np.abs(x - y).max():.4f} 평균 {np.abs(x - y).mean():.4f} 상관 {np.corrcoef(x, y)[0, 1]:.4f} 부호 같은 비율 {np.mean(np.sign(x) == np.sign(y)):.4f}")
v = pd.read_parquet(O / f"val_scores_{TAG}.parquet")
v8 = pd.read_parquet(ROOT / "out/v15/R8/clean/val_scores_clean.parquet")
check(len(v) == X["total"]["val"] == len(v8) and (v[["pair", "prompt_canon"]].values == v8[["pair", "prompt_canon"]].values).all(), f"검증 짝 표 {len(v):,}행 = r8_expect {X['total']['val']:,}, 키가 R8 clean 검증 표와 같음")
cv = (v.s_ab.values.astype(float) - v.s_ba.values.astype(float)) / 2
c0 = (v.s1h_ab.values.astype(float) - v.s1h_ba.values.astype(float)) / 2
print(f"  검증 짝 대칭화 정확도 학습 전 → 후: 전체 {np.mean(c0 > 0):.4f} → {np.mean(cv > 0):.4f} | " + ", ".join(f"{n} {np.mean(c0[v.pair.values == n] > 0):.4f} → {np.mean(cv[v.pair.values == n] > 0):.4f}" for n in ("gem", "glm", "fg53", "fgfl")))


# v15-R13: 1 epoch 끝 표 (epoch 경계에서 저장, 1 epoch fp16 가중치로 추론)
e = pd.read_parquet(O / f"xenc_scores_{TAG}_e1.parquet")
check(list(e.columns) == list(a.columns) and all((e[k].values == a[k].values).all() for k in KEY + SAME + ["s_s1h"]) and bool(np.isfinite(e[num].values.astype(float)).all()),
      f"xenc_scores_{TAG}_e1.parquet {len(e):,}행: 열·키·id·needed·true_pair·s_s1h가 2 epoch 표와 같음, 값 유한")
x, y = a.s.values.astype(float), e.s.values.astype(float)
print(f"  s: 2 epoch 끝 대 1 epoch 끝 |차이| 최대 {np.abs(x - y).max():.4f} 평균 {np.abs(x - y).mean():.4f} 상관 {np.corrcoef(x, y)[0, 1]:.4f} 부호 같은 비율 {np.mean(np.sign(x) == np.sign(y)):.4f}")
TE = T.get("epoch1") or next((json.load(open(p)).get("epoch1") for p in sorted(O.glob(f"times_{TAG}.*.prevvm.json")) if json.load(open(p)).get("epoch1")), None)
check(TE is not None and all((WD / f if f.endswith(".pt") else O / f).exists() and md5(WD / f if f.endswith(".pt") else O / f) == m for f, m in TE["md5"].items()),
      f"1 epoch 끝 md5(표·검증 표·가중치) 서버 = VM 기록 | 스텝 {TE and TE['step']}, 학습 {TE and round(TE['train_min'], 1)}분, 추론 {TE and round(TE['infer_min'], 1)}분, 시간 점검 {TE and TE.get('guard')}")
ve = pd.read_parquet(O / f"val_scores_{TAG}_e1.parquet")
ce = (ve.s_ab.values.astype(float) - ve.s_ba.values.astype(float)) / 2
print(f"  검증 짝 대칭화 정확도 1 epoch 끝(fp16 가중치): 전체 {np.mean(ce > 0):.4f} | " + ", ".join(f"{n} {np.mean(ce[ve.pair.values == n] > 0):.4f}" for n in ("gem", "glm", "fg53", "fgfl")))
for nm in ("h41", "r7"):
    L = pd.read_parquet(INP / f"r8_px_{nm}.parquet")
    px = pd.read_parquet(O / f"r8_pxs_e1_{nm}.parquet")
    info = (TE or {}).get("r8_px", {}).get(nm, {})
    check(len(px) == len(L) and set(zip(px.id_i, px.id_j)) == set(zip(L.id_i, L.id_j)) and bool(np.isfinite(px[SC].values.astype(float)).all())
          and info.get("md5") == md5(O / f"r8_pxs_e1_{nm}.parquet"), f"r8_pxs_e1_{nm}.parquet {len(px)}행 = R8 목록, 값 유한, 표 md5 = VM 기록")

for nm in ("h41", "r7"):
    L = pd.read_parquet(INP / f"r8_px_{nm}.parquet")
    px = pd.read_parquet(O / f"r8_pxs_{nm}.parquet")
    kp = set(zip(px.id_i, px.id_j))
    info = T.get("r8_px", {}).get(nm, {})
    check(len(px) == len(L) and kp == set(zip(L.id_i, L.id_j)) and all((j, i) in kp for i, j in kp) and bool(np.isfinite(px[SC].values.astype(float)).all())
          and info.get("pairs") == len(L) and info.get("list_md5") == md5(INP / f"r8_px_{nm}.parquet") and info.get("md5") == md5(O / f"r8_pxs_{nm}.parquet"),
          f"r8_pxs_{nm}.parquet {len(px)}행 = R8 목록 {len(L)}행(두 순서 모두, 값 유한), 목록 md5·표 md5 = VM 기록")
check("r8_px_failed" not in T, "times json에 r8_px_failed 없음")

log = (O / "clean.log").read_text(errors="replace")
chain = (O / "chain.log").read_text(errors="replace")
check("== H22 TRAIN DONE ==" in log and "== R8 PX DONE == ['h41', 'r7']" in log and "== H22 FAIL ==" not in log and "Traceback (most recent call last)" not in log and "R8 PX FAILED" not in log
      and "== CHAIN DONE: CLEAN DONE ==" in chain,
      "clean.log 끝 표시 '== H22 TRAIN DONE ==', '== R8 PX DONE == ['h41', 'r7']', chain.log '== CHAIN DONE: CLEAN DONE ==', 실패 표시·Traceback 없음")
m = re.search(r"T2[^\n]*", log)
print("  " + (m.group(0)[:200] if m else "T2 줄 없음"))
cu = pd.read_csv(O / f"curve_{TAG}.csv")
al = cu[cu.pair == "all"]
check(len(al) >= 5 and 1328 in set(al.step) and 2656 in set(al.step), f"중간 점검(검증 짝 {int(al.n_val.iloc[0]):,}개 대칭화 정확도·손실) {len(al)}번 (≥ 4번 + 처음)")
print("  곡선(all): " + " | ".join(f"{int(r.step)}: {r.val_acc:.4f} / {r.val_loss:.4f}" for r in al.itertuples()))

print(f"\n점검 {sum(ok)}/{len(ok)} 맞음")
print("### R13 받은 뒤 점검 끝" if all(ok) else "### R13 받은 뒤 점검 실패")
sys.exit(0 if all(ok) else 1)
