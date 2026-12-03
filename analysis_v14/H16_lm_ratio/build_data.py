"""실험 14-H16 학습 데이터 (design.md 3.2절, 6.3절 R7). CPU, 약 2분, 메모리 약 3GB.

1. 묶음 F 행: analysis_v14/H13_fg3_expert/build_e1.py의 규칙을 그대로 복사해 out/v14/H16/data/f_rows.parquet에 다시 만듭니다
   (H13 파일은 이 서버에 없음. 다른 가설 경로에는 쓰지 않음). 열은 H13과 같고 출처 열 src를 더합니다(colajia 점검용).
   기대 라벨 × 출처 표 = H13 logs/build_e1.log (R7).
2. 묶음 G 행: out/v14/H10/data/gem_U.parquet (md5 16ad135370f8ec92089bdc9ae9848a4f, 읽기만).
3. 학습 행 (seed 0·1, 라벨마다 따로 np.random.default_rng(seed)를 새로 만들어 rng.choice(짝 없는 행 수, 뽑을 수, replace=False)):
   G: gemini-3.7-flash 7,148행 전부, gemini-3.8-flash = 짝 파일 행(in_pair_file) 6,166 + 짝 없는 18,800행 중 982행 = 7,148.
   F: 라벨마다 3자 짝 행 4,838 + 짝 없는 행 6,184행(glm-5.3은 전부, fable·flash는 뽑음) = 11,022.
   저장 out/v14/H16/data/kds/e1_{G,F}_s{0,1}.parquet (열 text, label, is_pair, origin; 행 순서 = 라벨 순서 → 원 파일 순서).
4. train 표: out/v14/H16/data/kds/train_folds.parquet (id, prompt_id, model, y, fold). fold = analysis_v4/oof_v4.npz fold,
   ids 순서 = analysis_v10/oof_v10.npz ids. 커널은 지문 글을 대회 train.csv에서 id로 읽습니다.
5. R7: F 표, gem U md5, 학습 행 수, 학습 행 train 정규화 중복 0, colajia 0, E2 fold k 학습 행(정답 c, fold ≠ k)에 fold k 지문 0.
   dataset-metadata.json (id blkbeansoymilk/ntl-v14h16-data, isPrivate true).
끝 표시 "### H16 data 끝", 실패 "### H16 data 실패".
사용: .venv/bin/python -I -W ignore analysis_v14/H16_lm_ratio/build_data.py
"""
import hashlib
import json
import sys
import traceback
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "analysis_corpus"))
import common  # noqa: E402

OUTD = ROOT / "out/v14/H16/data"
KDS = OUTD / "kds"
LABELS = ["gpt-5.5", "gpt-5.6-luna", "gpt-5.6-sol", "gpt-5.6-terra", "gpt-6-astra",
          "gemini-3.1-pro-preview", "gemini-3.6-flash", "gemini-3.7-flash", "gemini-3.8-flash",
          "claude-fable-5", "claude-opus-4-6", "claude-opus-4-8", "claude-opus-5", "claude-sonnet-5",
          "qwen3.8-max", "glm-5.3", "glm-5.3-flash", "kimi-k3"]
GEM = ["gemini-3.7-flash", "gemini-3.8-flash"]
T3 = ["claude-fable-5", "glm-5.3", "glm-5.3-flash"]
GEM_MD5 = "16ad135370f8ec92089bdc9ae9848a4f"
N_G, N_F, N_TRI, N_F_UNP = 7148, 11022, 4838, 6184
# H13 logs/build_e1.log 라벨 × 출처 표 (is_triple, origin) -> 행 수
H13_TABLE = {"claude-fable-5": {(False, "cc_fable"): 1438, (False, "maniceet"): 0, (False, "pool30"): 8290,
                                (True, "cc_fable"): 1347, (True, "nim_f6"): 0, (True, "pool30"): 3491},
             "glm-5.3": {(False, "cc_fable"): 0, (False, "maniceet"): 1694, (False, "pool30"): 4490,
                         (True, "cc_fable"): 0, (True, "nim_f6"): 0, (True, "pool30"): 4838},
             "glm-5.3-flash": {(False, "cc_fable"): 0, (False, "maniceet"): 2680, (False, "pool30"): 6655,
                               (True, "cc_fable"): 0, (True, "nim_f6"): 30, (True, "pool30"): 4808}}
R7 = []


def chk(cond, what):
    R7.append(bool(cond))
    print(f"[R7] {'맞음' if cond else '틀림'}: {what}", flush=True)


def build_f(train):
    """H13 build_e1.py 복사 (규칙·순서 그대로, 저장 경로와 src 열만 다름)."""
    LOW_FID = {"glm-5.3": {"kilupy/ntl-18-model-corpus", "hansamaqht/name-that-llm-glm-extra"},
               "glm-5.3-flash": {"kilupy/ntl-18-model-corpus", "hansamaqht/name-that-llm-glm-extra"},
               "claude-fable-5": {"bingli283/ntl-gen-pilot-v1"}}
    tr_norm = set(train["text"].astype(str).map(common.norm))
    tr_pid = set(train["prompt_id"].astype(str))
    p = pd.read_parquet(ROOT / "data/aug_pairs/open_pool_20261130/ntl_open_pool.parquet",
                        columns=["text", "model", "prompt_canon", "prompt_group", "source_dataset", "gen_reasoning", "max_sim_train_prompt",
                                 "max_cos_train", "flag_near_train_prompt", "flag_train_prompt_regen"])
    p = p[p["model"].isin(T3)].copy()
    p["text"] = p["text"].fillna("").astype(str)
    p["norm"] = p["text"].map(common.norm)
    n0 = p["model"].value_counts().reindex(T3).tolist()
    bad = np.zeros(len(p), bool)
    for m, s in LOW_FID.items():
        bad |= (p["model"] == m).values & p["source_dataset"].isin(s).values
    leak_ok = ((p["max_sim_train_prompt"].fillna(0.0) < 0.1840) & (p["max_cos_train"].fillna(0.0) < 0.30)
               & ~p["flag_near_train_prompt"].fillna(False).astype(bool) & ~p["flag_train_prompt_regen"].fillna(False).astype(bool)).values
    low = ((p["model"] == "glm-5.3") & (p["gen_reasoning"] == "low")).values
    trdup = p["norm"].isin(tr_norm).values
    pid = p["prompt_group"].fillna("").astype(str).str.split(":").str[-1].isin(tr_pid).values
    print(f"pool30 세 라벨 {n0} | train 정규화 중복 {trdup.sum()} | 저충실도 출처 {bad.sum()} | 누수 엄격 {(~leak_ok).sum()} | "
          f"glm-5.3 low {low.sum()} | v9 train prompt id {pid.sum()}")
    P = p[~trdup & ~bad & leak_ok & ~low].copy()
    print(f"  S5 p30_nolow 세 라벨: {P['model'].value_counts().reindex(T3).tolist()} (S5 JSON: fable 11,781 / glm-5.3 9,328 / flash 11,463)")
    P = P[~P["prompt_group"].fillna("").astype(str).str.split(":").str[-1].isin(tr_pid).values]
    P["origin"] = "pool30"
    P["src"] = P["source_dataset"].astype(str)

    cc = pd.read_parquet(ROOT / "data/aug_pairs/filtered_v14/ystsuji_claude_code_f2_filtered.parquet")
    cc = cc[cc["model"] == "claude-fable-5"].assign(origin="cc_fable")
    cc["src"] = cc["source"].astype(str)
    man = pd.read_parquet(ROOT / "data/aug_pairs/filtered_v14/ystsuji_maniceet_glm_f2_filtered.parquet").assign(origin="maniceet")
    man["src"] = man["source"].astype(str)
    tri = pd.read_parquet(ROOT / "data/aug_pairs/matched_v14/triples_fable_glm53_flash_v14.parquet")
    tri["origin"] = np.where(tri["source_dataset"] == "self/claude-code-cli", "cc_fable",
                             np.where(tri["source_dataset"] == "nvidia_nim", "nim_f6", "pool30"))
    tri["is_triple"] = True
    tri["src"] = tri["source_dataset"].astype(str)
    cols = ["text", "model", "prompt_canon", "origin", "src"]
    rest = pd.concat([P[cols], cc[cols], man[cols]], ignore_index=True).assign(is_triple=False)
    allr = pd.concat([tri[cols + ["is_triple"]], rest], ignore_index=True)
    allr["text"] = allr["text"].astype(str)
    allr["norm"] = allr["text"].map(common.norm)
    n_tr = int(allr["norm"].isin(tr_norm).sum())
    allr = allr[~allr["norm"].isin(tr_norm)]
    nb = len(allr)
    allr = allr.drop_duplicates("norm", keep="first").reset_index(drop=True)
    print(f"합치기: train 정규화 중복 {n_tr}행 뺌, 서로 중복 {nb - len(allr)}행 뺌")
    assert allr["is_triple"].sum() == 14514, allr["is_triple"].sum()
    assert (allr["text"].str.strip() != "").all()
    allr["y3"] = allr["model"].map({m: i for i, m in enumerate(T3)}).astype(int)
    tri_key = allr["prompt_canon"].where(allr["is_triple"], None)
    codes = {k: i for i, k in enumerate(pd.unique(tri_key[allr["is_triple"]]))}
    unit = np.where(allr["is_triple"], tri_key.map(codes).fillna(-1).astype(int), -1)
    nxt = len(codes)
    unit[unit < 0] = np.arange(nxt, nxt + (unit < 0).sum())
    allr["unit"] = unit
    assert (allr[allr["is_triple"]].groupby("unit")["y3"].apply(lambda s: sorted(s) == [0, 1, 2])).all()
    allr["norm_sha1"] = allr["norm"].map(lambda s: hashlib.sha1(s.encode()).hexdigest())
    return allr[["text", "model", "y3", "unit", "is_triple", "origin", "prompt_canon", "norm_sha1", "src"]]


def pick(n, k, seed):
    rng = np.random.default_rng(seed)
    return np.sort(rng.choice(n, k, replace=False))


def main():
    KDS.mkdir(parents=True, exist_ok=True)
    train = pd.read_csv(ROOT / "data/name-that-llm/train.csv")
    tr_norm = set(train["text"].astype(str).map(common.norm))

    # ------------------------------------------------------------ 1. 묶음 F (H13 규칙)
    print("== 1. 묶음 F 행 (H13 build_e1.py 규칙 복사)", flush=True)
    F = build_f(train)
    F.to_parquet(OUTD / "f_rows.parquet", index=False)
    tab = pd.crosstab(F["model"], [F["is_triple"], F["origin"]], margins=True)
    print("\n라벨 × 출처 (행 수):")
    print(tab.to_string())
    same = True
    for m, d in H13_TABLE.items():
        for key, v in d.items():
            got = int(tab.loc[m, key]) if key in tab.columns else 0
            same &= got == v
    chk(same and len(F) == 39761, f"묶음 F {len(F):,}행 (기대 39,761), 라벨 × 출처 표가 H13 build_e1.log와 같음")
    unp = F[~F["is_triple"]]["model"].value_counts().reindex(T3).tolist()
    chk(unp == [9728, 6184, 9335], f"짝 없는 행 fable / glm-5.3 / flash {unp} (기대 [9728, 6184, 9335])")
    print(f"저장 {OUTD / 'f_rows.parquet'} md5 {hashlib.md5((OUTD / 'f_rows.parquet').read_bytes()).hexdigest()} "
          "(H13 e1_rows.parquet md5 7dcd559c…와 열이 다름(src 더함) — 비교는 위 표로 함)")

    # ------------------------------------------------------------ 2. 묶음 G
    print("\n== 2. 묶음 G 행 (H10 gem U)", flush=True)
    gpath = ROOT / "out/v14/H10/data/gem_U.parquet"
    gmd5 = hashlib.md5(gpath.read_bytes()).hexdigest()
    chk(gmd5 == GEM_MD5, f"gem U md5 {gmd5} (기대 {GEM_MD5})")
    G = pd.read_parquet(gpath)
    print(pd.crosstab(G["model"], G["in_pair_file"]).to_string())

    # ------------------------------------------------------------ 3. 학습 행
    print("\n== 3. 학습 행 (라벨마다 default_rng(seed) 새로)", flush=True)
    for seed in (0, 1):
        parts = []
        g37 = G[G["model"] == GEM[0]]
        parts.append(pd.DataFrame(dict(text=g37["text"].values, label=GEM[0], is_pair=g37["in_pair_file"].values, origin=g37["origin"].values)))
        g38 = G[G["model"] == GEM[1]]
        pr, un = g38[g38["in_pair_file"]], g38[~g38["in_pair_file"]]
        sel = un.iloc[pick(len(un), N_G - len(pr), seed)]
        g38s = pd.concat([pr, sel])
        parts.append(pd.DataFrame(dict(text=g38s["text"].values, label=GEM[1], is_pair=g38s["in_pair_file"].values, origin=g38s["origin"].values)))
        eG = pd.concat(parts, ignore_index=True)
        parts = []
        for m in T3:
            fm = F[F["model"] == m]
            tr, un = fm[fm["is_triple"]], fm[~fm["is_triple"]]
            sel = un if len(un) == N_F_UNP else un.iloc[pick(len(un), N_F_UNP, seed)]
            fs = pd.concat([tr, sel])
            parts.append(pd.DataFrame(dict(text=fs["text"].values, label=m, is_pair=fs["is_triple"].values, origin=fs["origin"].values,
                                           src=fs["src"].values)))
        eF = pd.concat(parts, ignore_index=True)
        for nm, e, nl, labs in (("G", eG, N_G, GEM), ("F", eF, N_F, T3)):
            cnt = e["label"].value_counts().reindex(labs).tolist()
            npair = e[e["is_pair"]]["label"].value_counts().reindex(labs).tolist()
            ndup = int(e["text"].astype(str).map(common.norm).isin(tr_norm).sum())
            chk(cnt == [nl] * len(labs), f"e1_{nm}_s{seed}: 라벨별 {cnt} (기대 {nl} × {len(labs)}), 짝 행 {npair}")
            chk(ndup == 0, f"e1_{nm}_s{seed}: train 정규화 중복 {ndup} (기대 0)")
            srcs = e["src"].astype(str) if "src" in e else pd.Series(dtype=str)
            ncol = int(srcs.str.contains("colajia", case=False).sum()) if len(srcs) else 0
            if nm == "G":
                ncol = int(G[G["text"].isin(e["text"])]["source_dataset"].astype(str).str.contains("colajia", case=False).sum())
            chk(ncol == 0, f"e1_{nm}_s{seed}: colajia 출처 {ncol}행 (기대 0)")
            chk((e["text"].str.strip() != "").all(), f"e1_{nm}_s{seed}: 빈 글 없음")
            out = KDS / f"e1_{nm}_s{seed}.parquet"
            e[["text", "label", "is_pair", "origin"]].to_parquet(out, index=False)
            print(f"  저장 {out.name} {len(e):,}행 md5 {hashlib.md5(out.read_bytes()).hexdigest()} | 프롬프트 수는 F 표 참고")
    a0, a1 = (pd.read_parquet(KDS / f"e1_G_s{s}.parquet") for s in (0, 1))
    b0, b1 = (pd.read_parquet(KDS / f"e1_F_s{s}.parquet") for s in (0, 1))
    print(f"  seed 0·1 겹침: G gemini-3.8-flash 짝 없는 뽑은 행 공통 "
          f"{len(set(a0[(a0.label == GEM[1]) & ~a0.is_pair].text) & set(a1[(a1.label == GEM[1]) & ~a1.is_pair].text))} / 982 | "
          f"F fable 공통 {len(set(b0[(b0.label == T3[0]) & ~b0.is_pair].text) & set(b1[(b1.label == T3[0]) & ~b1.is_pair].text))} / 6184, "
          f"flash 공통 {len(set(b0[(b0.label == T3[2]) & ~b0.is_pair].text) & set(b1[(b1.label == T3[2]) & ~b1.is_pair].text))} / 6184")

    # ------------------------------------------------------------ 4. train 표
    print("\n== 4. train 표 (id, prompt_id, model, y, fold)", flush=True)
    v4 = np.load(ROOT / "analysis_v4/oof_v4.npz", allow_pickle=True)
    v10 = np.load(ROOT / "analysis_v10/oof_v10.npz", allow_pickle=True)
    assert list(v4["labels"]) == LABELS
    ids = v10["ids"].astype(str)
    tr = train.set_index("id").loc[ids].reset_index()
    y = tr["model"].map({l: i for i, l in enumerate(LABELS)}).values
    chk((y == v4["y"]).all() and (y == v10["y"]).all(), "train.csv 라벨(v10 ids 순서) = oof_v4 y = oof_v10 y")
    tt = pd.DataFrame(dict(id=ids, prompt_id=tr["prompt_id"].astype(str).values, model=tr["model"].values, y=y.astype(int),
                           fold=v4["fold"].astype(int)))
    tt.to_parquet(KDS / "train_folds.parquet", index=False)
    print(f"  저장 train_folds.parquet {len(tt)}행, fold별 {np.bincount(tt.fold).tolist()}")
    bad = 0
    for m in GEM + T3:
        c = LABELS.index(m)
        for k in range(5):
            rows = tt[(tt.y == c) & (tt.fold != k)]
            bad += int((rows.fold == k).sum())
        print(f"  {m}: train 지문 {int((tt.y == c).sum())}, E2 fold k 학습 행 수 "
              + str([int(((tt.y == c) & (tt.fold != k)).sum()) for k in range(5)]))
    chk(bad == 0, f"E2 fold k 학습 행(정답 c, fold ≠ k)에 fold k 지문 {bad}개 (기대 0)")
    pf = tt.groupby("prompt_id")["fold"].nunique().max()
    chk(pf == 1, f"프롬프트가 한 fold에만 있음 (프롬프트별 fold 수 최대 {pf})")

    meta = {"title": "ntl-v14h16-data", "id": "blkbeansoymilk/ntl-v14h16-data", "isPrivate": True,
            "licenses": [{"name": "other"}]}
    (KDS / "dataset-metadata.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8")
    chk(json.loads((KDS / "dataset-metadata.json").read_text())["isPrivate"] is True, "dataset-metadata.json isPrivate true")
    print("\n데이터셋 폴더:", KDS)
    for f in sorted(KDS.iterdir()):
        print(f"  {f.name} {f.stat().st_size:,} bytes")
    print(f"\nR7 {'모두 맞음' if all(R7) else '어긋남'} ({sum(R7)}/{len(R7)})")
    if not all(R7):
        print("### H16 data 실패: R7 어긋남")
        sys.exit(2)
    print("### H16 data 끝")


if __name__ == "__main__":
    try:
        main()
    except SystemExit:
        raise
    except BaseException:
        traceback.print_exc()
        print("### H16 data 실패", flush=True)
        sys.exit(1)
