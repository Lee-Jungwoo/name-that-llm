"""재는 일 v15-R14 준비 (CPU, 모델 없음): 새 세 쌍의 학습 짝 파일, 일곱 쌍 추론 순서쌍 목록, 기대값 json, 대리 순서쌍 목록.

새 쌍(count_pairs.py가 고른 것, design.md 2장): lusol = gpt-5.6-luna · gpt-5.6-sol, g55k3 = gpt-5.5 · kimi-k3, solte = gpt-5.6-sol · gpt-5.6-terra.
1. 짝 파일 out/v15/R14/inputs/r14_pair_<쌍>.parquet (열 prompt_canon, model, text, gen_reasoning): 풀(ntl_open_pool.parquet)에서 count_pairs.py 3장 규칙
   (같은 prompt_canon 안 a 1개·b 1개, train 정규화 본문 같음 제외, 대리 6,295행 본문 sha1·prompt_key 제외)으로 남은 짝의 두 지문만. 노트북 h22_pair_table이
   이 파일을 다시 묶으면 같은 짝이 나옵니다(키마다 a 1개·b 1개).
2. 추론 순서쌍 out/v15/R14/inputs/needed_pairs_r14.parquet = 기존 needed_pairs.parquet(13,398개, 네 쌍, 그대로) ∪ 새 세 쌍의 순서쌍:
   (가) OOF m18(ntl_eval 기준 게이트 뒤 G, train 전체 fast_clusters 0.9), (나) ntl_eval 작은 묶음 경로의 m3·m2·m1 표본(R 20, 같은 난수)에서 생기는 것.
   (h22lib을 일곱 쌍으로 바꿔 h22lib.partner_struct·need_keys로 셉니다. 기존 네 쌍 몫은 R8과 같게 두므로 비교가 같은 표 범위에서 됩니다.)
3. 기대값 analysis_v15/R14_xenc_pairs/r14_expect.json: T4(쌍별 최종 짝), T4c(R8 규칙 빼기: 새 쌍은 0이어야 함), T7(needed 수, 진짜 짝 수).
4. 대리 순서쌍: 커널 셀 원문(r8lib.load_kernel)의 PAIRS·NAMES를 일곱 쌍으로 바꿔 b3_x_plan으로 표본 H41·A·B, 구성 v15(G3)·B3(G4)의 순서쌍을 만들고,
   R8 목록(r8_px_h41·r8_px_r7)에 없는 (id_i, id_j)만 out/v15/R14/inputs/r8_px_r14new.parquet에 씁니다(노트북 r8_px_run이 r8_px_*.parquet을 모두 계산).
사용: nice -n 10 .venv/bin/python -I -W ignore analysis_v15/R14_xenc_pairs/prep_r14.py
"""
import hashlib
import json
import sys
import time
import zlib
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
import r14lib as RL  # noqa: E402  (h22lib을 일곱 쌍으로 바꿔 둠)

sys.path.insert(0, str(ROOT / "tools/eval"))
import ntl_eval as E  # noqa: E402
sys.path.insert(0, str(ROOT / "analysis_v15/R11_xenc_clean_s142"))
import r8lib as R8  # noqa: E402

T0 = time.time()
H = RL.h22lib
OUT = ROOT / "out/v15/R14/inputs"
OUT.mkdir(parents=True, exist_ok=True)
OLD_NEED = ROOT / "out/v14/H22/s2/needed_pairs.parquet"
R8_INP = ROOT / "out/v15/R8/inputs"
md5 = lambda p: hashlib.md5(Path(p).read_bytes()).hexdigest()
nrm1 = lambda s: " ".join(str(s).lower().split())
sha = lambda s: hashlib.sha1(nrm1(s).encode("utf-8")).hexdigest()


def log(*a):
    print(*a, flush=True)


log(f"쌍 (머리 순서): {H.NAMES} | 새 쌍 {RL.NEW}")

# ---------------------------------------------------------------- 1. 짝 파일
train = pd.read_csv(ROOT / "data/name-that-llm/train.csv")
train_norm = set(train.text.astype(str).map(nrm1))
h41 = pd.read_parquet(ROOT / "out/v14/H41/proxy/h41_proxy.parquet")
r7 = pd.read_parquet(ROOT / "out/v15/R7/proxy/r7_proxy.parquet")
px_sha = set(h41.text.map(sha)) | set(r7.text.map(sha))
px_key = set(h41.prompt_key) | set(r7.prompt_key) | set(r7.prompt_key_orig)
assert len(px_sha) == 6295
labs = sorted({l for n in RL.NEW for l in H.PAIRS[n]})
pool = pd.read_parquet(ROOT / "data/open-pool/ntl_open_pool.parquet", columns=["text", "model", "gen_reasoning", "prompt_canon"])
pool = pool[pool.model.isin(labs) & pool.prompt_canon.notna()].reset_index(drop=True)
EXP = dict(pairs={}, r8={}, files={})
for n in RL.NEW:
    a, bb = H.PAIRS[n]
    sub = pool[pool.model.isin([a, bb])]
    keep = []
    for k, g in sub.groupby("prompt_canon"):
        ga, gb = g[g.model == a], g[g.model == bb]
        if len(ga) == 1 and len(gb) == 1:
            ta, tb = ga.text.iloc[0], gb.text.iloc[0]
            if nrm1(ta) in train_norm or nrm1(tb) in train_norm or sha(ta) in px_sha or sha(tb) in px_sha or k in px_key:
                continue
            keep.append(ga.index[0])
            keep.append(gb.index[0])
    f = sub.loc[keep, ["prompt_canon", "model", "text", "gen_reasoning"]].reset_index(drop=True)
    dst = OUT / f"r14_pair_{n}.parquet"
    f.to_parquet(dst, index=False)
    npair = len(f) // 2
    val = int(sum(zlib.crc32(str(k).encode()) % 20 == 0 for k in f.prompt_canon.unique()))
    EXP["pairs"][n] = npair
    EXP["r8"][n] = dict(first=npair, dropped=0, kept=npair, val=val)
    EXP["files"][dst.name] = md5(dst)
    log(f"  {n} ({a} · {bb}): 짝 {npair:,}개 (검증 {val}, 학습 {npair - val:,}) -> {dst.name} md5 {EXP['files'][dst.name]}")
del pool

# ---------------------------------------------------------------- 2. 추론 순서쌍
log(f"\n== 2. 추론 순서쌍 (ntl_eval 기준 V11 게이트 뒤 G) [{time.time() - T0:.0f}초]")
B = E.Base()
Lt = {k: E.lsm(v, B.best_t(v)) for k, v in B.raw.items()}
r0 = B.run(Lt, E.FIXED)
assert abs(E.wba(B.y, r0["sk"]) - 0.6446) <= 0.0005
sys.path.insert(0, str(ROOT / "analysis_v11/H1_assign"))
from common import CLUSTER_DISTANCE, fast_clusters  # noqa: E402
cl18 = fast_clusters(E.train_text(B).tolist(), CLUSTER_DISTANCE)
G = r0["gate_lp"]
st, nA = H.partner_struct(G, cl18, np.arange(B.n))
need_oof = {k for k in H.need_keys(st) if k[2] in RL.NEW}
log("  OOF m18: A " + ", ".join(f"{n} {nA[n]}" for n in H.NAMES) + " | X " + ", ".join(f"{n} {len(st[n][0])}" for n in H.NAMES)
    + f" | 새 쌍 순서쌍 {len(need_oof)}")
old = pd.read_parquet(OLD_NEED)
old_keys = set(zip(old.i, old.j, old.pair))
miss_old = {k for k in H.need_keys(st) if k[2] not in RL.NEW} - old_keys
log(f"  참고: OOF m18의 네 쌍 순서쌍 중 기존 needed_pairs에 없는 것 {len(miss_old)}개 (R8과 같게 두므로 더하지 않음; 진짜 짝 목록이 노트북에서 더해짐)")
need_path = set()
cnt = dict(samples=0, x_new=0)


def rec(Gs, cl, rows):
    s2, _ = H.partner_struct(Gs, cl, rows)
    cnt["samples"] += 1
    cnt["x_new"] += sum(len(s2[n][0]) for n in RL.NEW)
    need_path.update(k for k in H.need_keys(s2) if k[2] in RL.NEW)
    return Gs


E.small_bundle_path(B, G, G, np.ones(B.n, bool), 20, rec)
log(f"  작은 묶음 경로(m3·m2·m1 × R 20, 표본 {cnt['samples']}개): 새 쌍 X 슬롯 합 {cnt['x_new']} | 새 쌍 순서쌍 {len(need_path)}개 (OOF 목록에 없는 것 {len(need_path - need_oof)})")
new_keys = need_oof | need_path
assert all((j, i, n) in new_keys for i, j, n in new_keys), "새 쌍 순서쌍에 반대 순서가 없는 것이 있습니다"
nd = pd.DataFrame(sorted(new_keys), columns=["i", "j", "pair"])
nd["id_i"] = B.ids[nd.i.values].astype(str)
nd["id_j"] = B.ids[nd.j.values].astype(str)
assert (train.id.astype(str).values[nd.i.values] == nd.id_i.values).all()
allp = pd.concat([old, nd], ignore_index=True)
assert not allp.duplicated(["i", "j", "pair"]).any()
allp = allp.sort_values(["pair", "i", "j"]).reset_index(drop=True)
allp.to_parquet(OUT / "needed_pairs_r14.parquet", index=False)
EXP["needed"] = len(allp)
EXP["files"]["needed_pairs_r14.parquet"] = md5(OUT / "needed_pairs_r14.parquet")
log(f"  저장 needed_pairs_r14.parquet: {len(allp):,}개 (기존 {len(old):,} + 새 쌍 {len(nd):,}: " + ", ".join(f"{n} {int((nd.pair == n).sum())}" for n in RL.NEW) + ")")
tp = H.true_pairs(B.pid, B.y)
EXP["true_pairs"] = {n: int((tp.pair == n).sum()) for n in H.NAMES}
log(f"  진짜 짝(쌍마다 프롬프트 수): {EXP['true_pairs']}")
uij = pd.concat([allp[["i", "j"]], tp[["i", "j"]], tp[["j", "i"]].rename(columns={"j": "i", "i": "j"})]).drop_duplicates()
log(f"  순전파할 (i, j) 대략 {len(uij):,}개 (R8 14,212)")

# ---------------------------------------------------------------- 3. 기대값
r8x = json.loads((ROOT / "analysis_v15/R8_xenc_clean/r8_expect.json").read_text(encoding="utf-8"))
for n in ("gem", "glm", "fg53", "fgfl"):
    EXP["pairs"][n] = r8x["pairs"][n]["first"]
    EXP["r8"][n] = {k: r8x["pairs"][n][k] for k in ("first", "dropped", "kept", "val")}
EXP["pairs"] = {n: EXP["pairs"][n] for n in H.NAMES}
EXP["r8"] = {n: EXP["r8"][n] for n in H.NAMES}
EXP["total"] = dict(first=sum(v["first"] for v in EXP["r8"].values()), kept=sum(v["kept"] for v in EXP["r8"].values()),
                    val=sum(v["val"] for v in EXP["r8"].values()))
EXP["total"]["train"] = EXP["total"]["kept"] - EXP["total"]["val"]
EXP["pair_names"] = {n: list(H.PAIRS[n]) for n in H.NAMES}
log(f"\n== 3. 기대값: 짝 {EXP['pairs']} | 합 처음 {EXP['total']['first']:,}, 남은 짝 {EXP['total']['kept']:,}, 검증 {EXP['total']['val']:,}, 학습 {EXP['total']['train']:,}")

# ---------------------------------------------------------------- 4. 대리 순서쌍
log(f"\n== 4. 대리 순서쌍 (커널 셀 원문, 일곱 쌍) [{time.time() - T0:.0f}초]")
g = RL.load_kernel7()
have = set()
for f in ("r8_px_h41.parquet", "r8_px_r7.parquet"):
    d = pd.read_parquet(R8_INP / f)
    have |= set(zip(d.id_i.astype(str), d.id_j.astype(str)))
SAMPLES = {"H41": R8.sample_h41()}
SAMPLES.update(R8.samples_r7())
parts, PXN = [], {}
for nm, S in SAMPLES.items():
    for c, Gk in (("v15", "G3"), ("b3", "G4")):
        st7, nA7, pairs7, cap = g["b3_x_plan"](np.asarray(S[Gk], dtype=np.float64), S["cl"])
        d = R8.id_pairs(S["ids"], pairs7)
        newp = [(i, j, n) for i, j, n in pairs7 if n in RL.NEW]
        dn = R8.id_pairs(S["ids"], newp) if newp else pd.DataFrame(columns=["id_i", "id_j"])
        miss = [(a, b) for a, b in zip(d.id_i, d.id_j) if (a, b) not in have]
        PXN[f"{nm}·{c}"] = dict(rows=len(S["ids"]), X={n: len(st7[n][0]) for n in g["NAMES"]}, pairs=len(pairs7), new_pairs=len(newp), capped=bool(cap))
        log(f"  {nm}·{c}: {len(S['ids']):,}행 | X " + ", ".join(f"{n} {len(st7[n][0])}" for n in g["NAMES"]) + f" | 순서쌍 {len(pairs7)} (새 쌍 {len(newp)}, 줄임 {cap}) "
            f"| (i, j) 중 R8 목록에 없는 것 {len(miss)}")
        assert not cap
        parts.append(pd.DataFrame(miss, columns=["id_i", "id_j"]))
px = pd.concat(parts, ignore_index=True).drop_duplicates().reset_index(drop=True)
k = set(zip(px.id_i, px.id_j))
assert all((b, a) in k for a, b in k)
tx = set(pd.read_parquet(R8_INP / "r8_px_texts.parquet").id.astype(str))
assert set(px.id_i) | set(px.id_j) <= tx
px.to_parquet(OUT / "r8_px_r14new.parquet", index=False)
EXP["px_new"] = len(px)
EXP["px_samples"] = PXN
EXP["files"]["r8_px_r14new.parquet"] = md5(OUT / "r8_px_r14new.parquet")
log(f"  저장 r8_px_r14new.parquet: (i, j) {len(px)}개 (두 순서 모두, 본문은 r8_px_texts.parquet에 있음)")
(HERE / "r14_expect.json").write_text(json.dumps(EXP, ensure_ascii=False, indent=1), encoding="utf-8")
log(f"저장: {HERE / 'r14_expect.json'} | {time.time() - T0:.0f}초")
log("### R14 PREP 끝")
