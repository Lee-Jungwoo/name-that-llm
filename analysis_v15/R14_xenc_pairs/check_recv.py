"""재는 일 v15-R14: 받은 뒤 점검 (design.md 7장 "받은 뒤"). CPU, 모델 없음, 1분 안.
(analysis_v15/R11_xenc_clean_s142/check_recv.py를 복사해 쌍 일곱·r14_expect.json·R14 경로로 바꿨습니다. 평가 식 없음: 파일·키·md5·끝 표시만.)
  - xenc_scores_pairs7.parquet: 키 = needed_pairs_r14 ∪ 진짜 짝(15,368행), 네 쌍 행의 키·id·needed·true_pair = R8 clean 표, 네 쌍 학습 전 점수 = R8 것
  - times_pairs7.json: seed 42, T1~T7·T4c 맞음, T4c 수 = r14_expect.json(네 쌍은 R8 실행과 같음), 학습 37,562짝 2,348스텝, 서버 md5 = VM md5
  - 대리 순서쌍 표 r8_pxs_h41·r7·r14new: 목록과 키가 같음, 7열, 값 유한
  - clean.log 끝 표시, Traceback·"== H22 FAIL ==" 없음. 곡선 점 수
사용: .venv/bin/python -I analysis_v15/R14_xenc_pairs/check_recv.py   (끝 표시 "### R14 받은 뒤 점검 끝" / "실패")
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
O = ROOT / "out/v15/R14/clean"
W = ROOT / "out/v15/R14/weights/xenc_pairs7_seed42.pt"
INP, INP14 = ROOT / "out/v15/R8/inputs", ROOT / "out/v15/R14/inputs"
TAG = "pairs7"
X = json.loads((HERE / "r14_expect.json").read_text(encoding="utf-8"))
NAMES = list(X["pairs"])
OLD = ["gem", "glm", "fg53", "fgfl"]
KEY, SAME, SC = ["i", "j", "pair"], ["id_i", "id_j", "needed", "true_pair"], [f"s_{n}" for n in NAMES]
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
        O / "r8_pxs_h41.parquet", O / "r8_pxs_r7.parquet", O / "r8_pxs_r14new.parquet", O / "clean.log", O / "chain.log", W]
miss = [str(p.relative_to(ROOT)) for p in need if not p.exists()]
check(not miss, f"산출 {len(need)}개가 모두 있음 (없는 것 {miss})")
if miss:
    print("### R14 받은 뒤 점검 실패")
    sys.exit(1)

T = json.load(open(O / f"times_{TAG}.json"))
T8 = json.load(open(ROOT / "out/v15/R8/clean/times_clean.json"))
print(f"라이브러리: R14 torch {T['torch']} / transformers {T['transformers']} | R8 clean {T8['torch']} / {T8['transformers']} | GPU {T.get('gpu')}")
t1 = T["checks"]["T1"]
t1ok = bool(t1.get("ids_same")) and bool(t1.get("y_same"))
check(T["seed"] == 42 and t1ok and all(T["checks"][k]["ok"] for k in ("T2", "T3", "T4", "T4c", "T5", "T6", "T7")),
      f"times json seed {T['seed']}, T1(ids·y {t1ok})·T2~T7·T4c 맞음 ({ {k: v.get('ok') for k, v in T['checks'].items()} })")
c4 = T["checks"]["T4c"]
check(c4["scope_rows"] == 6295 and c4["left"] == 0 and c4["kept"] == X["total"]["kept"] and list(c4["info"]) == NAMES
      and all(c4["info"][n][k] == X["r8"][n][k] for n in NAMES for k in ("first", "dropped", "kept", "val"))
      and all(c4["info"][n] == T8["checks"]["T4c"]["info"][n] for n in OLD),
      f"T4c: 쌍별 수 = r14_expect.json, 네 쌍은 R8 clean 실행과 같음 (남은 짝 {c4['kept']:,}, 남은 짝 중 대리 행 {c4['left']})")
t7 = T["checks"]["T7"]
check(t7["needed"] == X["needed"] and t7["true_pairs"] == X["true_pairs"], f"T7 {t7}")
tr = T["train"]
steps = -(-(-(-X["total"]["train"] // 4)) // 4)
check(tr["n_pairs"] == X["total"]["train"] and tr["n_steps"] == tr["steps"] == steps and tr["seed"] == 42 and tr["skipped"] == 0,
      f"학습 {tr['n_pairs']:,}짝 {tr['steps']:,} / {tr['n_steps']:,}스텝 (기대 {steps}), 건너뜀 {tr['skipped']}, overflow {tr.get('overflow')}, {tr['minutes']:.1f}분 ({tr['s_per_step']:.2f}초/스텝), "
      f"마지막 손실 {tr['final_loss']:.4f} | 시간 점검 {tr.get('probe_s_per_step')} | 순서 일치 {T.get('order_consistency')} | 최대 GPU {T.get('gpu_peak_gib'):.2f} GiB | 노트북 {T.get('total_min'):.1f}분 | 단계 {T.get('stages_min')}")
for f, m in T["md5"].items():
    p = W if f.endswith(".pt") else O / f
    check(p.exists() and md5(p) == m, f"md5 {f}: 서버 {md5(p) if p.exists() else None} = VM {m}")

a = pd.read_parquet(O / f"xenc_scores_{TAG}.parquet")
c = pd.read_parquet(ROOT / "out/v15/R8/clean/xenc_scores_clean.parquet")
nd = pd.read_parquet(INP14 / "needed_pairs_r14.parquet")
ka = set(zip(a.i, a.j, a.pair))
check(len(a) == t7["union"] and set(zip(nd.i, nd.j, nd.pair)) == set(zip(a.i[a.needed], a.j[a.needed], a.pair[a.needed])) and all((j, i, p) in ka for i, j, p in ka)
      and list(a.columns) == ["i", "j", "id_i", "id_j", "pair", "s", "s_s1h", "needed", "true_pair"] + SC,
      f"xenc_scores_{TAG}.parquet {len(a):,}행: needed 행 = needed_pairs_r14 {len(nd):,}개, 두 순서 모두, 열 {len(a.columns)}개")
ao = a[a.pair.isin(OLD)].reset_index(drop=True)
check(len(ao) == len(c) and all((ao[k].values == c[k].values).all() for k in KEY + SAME), f"네 쌍 행 {len(ao):,}개의 키·id·needed·true_pair = R8 clean 표")
check(bool(np.isfinite(a[["s", "s_s1h"] + SC].values.astype(float)).all()), "점수 열이 모두 유한")
d2 = float(np.abs(ao.s_s1h.values - c.s_s1h.values).max())
check(d2 <= 1e-3, f"네 쌍 학습 전 점수 s_s1h 최대 차이 R8 clean 대비 {d2:.6g} (기대 0. 같은 시작 가중치·같은 입력)")
x, yv = ao.s.values.astype(float), c.s.values.astype(float)
print(f"  네 쌍 s: R14 대 R8 clean |차이| 최대 {np.abs(x - yv).max():.4f} 평균 {np.abs(x - yv).mean():.4f} 상관 {np.corrcoef(x, yv)[0, 1]:.4f} 부호 같은 비율 {np.mean(np.sign(x) == np.sign(yv)):.4f}")
v = pd.read_parquet(O / f"val_scores_{TAG}.parquet")
v8 = pd.read_parquet(ROOT / "out/v15/R8/clean/val_scores_clean.parquet")
vo = v[v.pair.isin(OLD)].reset_index(drop=True)
check(len(v) == X["total"]["val"] and len(vo) == len(v8) and (vo[["pair", "prompt_canon"]].values == v8[["pair", "prompt_canon"]].values).all(),
      f"검증 짝 표 {len(v):,}행 = r14_expect {X['total']['val']:,}, 네 쌍 행 키 = R8 clean 검증 표")
cv = (v.s_ab.values.astype(float) - v.s_ba.values.astype(float)) / 2
c0 = (v.s1h_ab.values.astype(float) - v.s1h_ba.values.astype(float)) / 2
cv8 = (v8.s_ab.values.astype(float) - v8.s_ba.values.astype(float)) / 2
print(f"  검증 짝 대칭화 정확도 학습 전 → 후: 전체 {np.mean(c0 > 0):.4f} → {np.mean(cv > 0):.4f} | " + ", ".join(f"{n} {np.mean(c0[v.pair.values == n] > 0):.4f} → {np.mean(cv[v.pair.values == n] > 0):.4f}" for n in NAMES)
      + f" || 네 쌍만 R14 {np.mean(cv[v.pair.isin(OLD).values] > 0):.4f} 대 R8 clean {np.mean(cv8 > 0):.4f}")

for nm, src in (("h41", INP), ("r7", INP), ("r14new", INP14)):
    L = pd.read_parquet(src / f"r8_px_{nm}.parquet")
    px = pd.read_parquet(O / f"r8_pxs_{nm}.parquet")
    kp = set(zip(px.id_i, px.id_j))
    info = T.get("r8_px", {}).get(nm, {})
    check(len(px) == len(L) and kp == set(zip(L.id_i, L.id_j)) and all((j, i) in kp for i, j in kp) and list(px.columns) == ["id_i", "id_j"] + SC
          and bool(np.isfinite(px[SC].values.astype(float)).all()) and info.get("pairs") == len(L) and info.get("list_md5") == md5(src / f"r8_px_{nm}.parquet")
          and info.get("md5") == md5(O / f"r8_pxs_{nm}.parquet"),
          f"r8_pxs_{nm}.parquet {len(px)}행 = 목록 {len(L)}행(두 순서 모두, 7열, 값 유한), md5 = VM 기록")
check("r8_px_failed" not in T, "times json에 r8_px_failed 없음")

log = (O / "clean.log").read_text(errors="replace")
chain = (O / "chain.log").read_text(errors="replace")
check("== H22 TRAIN DONE ==" in log and "== R8 PX DONE == ['h41', 'r14new', 'r7']" in log and "== H22 FAIL ==" not in log and "Traceback (most recent call last)" not in log
      and "R8 PX FAILED" not in log and "== CHAIN DONE: CLEAN DONE ==" in chain,
      "clean.log 끝 표시 '== H22 TRAIN DONE ==', '== R8 PX DONE == ['h41', 'r14new', 'r7']', chain.log '== CHAIN DONE: CLEAN DONE ==', 실패 표시·Traceback 없음")
m = re.search(r"T2[^\n]*", log)
print("  " + (m.group(0)[:200] if m else "T2 줄 없음"))
cu = pd.read_csv(O / f"curve_{TAG}.csv")
al = cu[cu.pair == "all"]
check(len(al) >= 5, f"중간 점검(검증 짝 {int(al.n_val.iloc[0]):,}개 대칭화 정확도·손실) {len(al)}번 (≥ 4번 + 처음)")
print("  곡선(all): " + " | ".join(f"{int(r.step)}: {r.val_acc:.4f} / {r.val_loss:.4f}" for r in al.itertuples()))
for n in NAMES:
    cn = cu[cu.pair == n]
    print(f"  곡선({n}): " + " | ".join(f"{int(r.step)}: {r.val_acc:.4f}" for r in cn.itertuples()))

print(f"\n점검 {sum(ok)}/{len(ok)} 맞음")
print("### R14 받은 뒤 점검 끝" if all(ok) else "### R14 받은 뒤 점검 실패")
sys.exit(0 if all(ok) else 1)
