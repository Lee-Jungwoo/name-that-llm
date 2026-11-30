"""실험 12-H9 풀 준비 (설계 2장): 11/18 고정판 Open Pool을 정제(P0~P2)하고 새 데이터(A1~A5)를 붙여
out/v12/H9/ntl_pool_v12h9.parquet와 pool_manifest.json을 만듭니다.

- 입력은 모두 읽기만 합니다: data/open-pool/ntl_open_pool.parquet (md5 10d1c13b…), data/aug_pairs/ 아래 파일 4개, train.csv.
- 노트북이 DeBERTa Stage 1 풀에 거는 처리와 같은 순서: 라벨 18개만 → train과 같은 지문(norm) 제거 → P0(prompt_group 끝 id = train prompt_id).
- P1: kimi-k3는 gen_reasoning == "high"만. P2: glm-5.3, glm-5.3-flash에서 kilupy·hansamaqht 소스 제거.
- A1~A5: 설계 2.2 표. 누수 필터(sim_train_prompt < 0.184 그리고 max_cos_train < 0.30), 중복(11/18 풀 전체·train과 같은 지문 → 새 행을 뺌).
- 새 행의 prompt_group = "v12h9_<출처>:<출처 행 id>". 새 행에도 P0를 다시 겁니다(기대 0).
- 라벨별 행 수가 설계 2.3 표와 하나라도 다르면 파일을 쓰지 않고 종료 코드 3으로 멈춥니다(D1).

사용: .venv/bin/python -I analysis_v12/H9_clean_pool_s1b/prep_pool_h9.py
"""
import hashlib, json, re, sys, time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "out/v12/H9"
POOL = ROOT / "data/open-pool/ntl_open_pool.parquet"
POOL_MD5 = "10d1c13b5a9f9a8c3c2cf64a1d4508b8"
AUG = ROOT / "data/aug_pairs"
LABELS = sorted(["claude-fable-5", "claude-opus-4-6", "claude-opus-4-8", "claude-opus-5", "claude-sonnet-5",
                 "gemini-3.1-pro-preview", "gemini-3.6-flash", "gemini-3.7-flash", "gemini-3.8-flash",
                 "glm-5.3", "glm-5.3-flash", "gpt-5.5", "gpt-5.6-luna", "gpt-5.6-sol", "gpt-5.6-terra", "gpt-6-astra",
                 "kimi-k3", "qwen3.8-max"])
LAB_OF = {"gemini-3.7-flash": "google", "gemini-3.8-flash": "google", "kimi-k3": "moonshot", "glm-5.3-flash": "zai"}
BAD_GLM = {"kilupy/ntl-18-model-corpus", "hansamaqht/name-that-llm-glm-extra"}
SIM_MAX, COS_MAX = 0.184, 0.30

# 설계 2.3 표 (H4 / H9)
EXPECT_H4 = {"gemini-3.8-flash": 23537, "gpt-5.6-luna": 18874, "gemini-3.6-flash": 18447, "gpt-5.6-terra": 15697,
             "gpt-5.6-sol": 14720, "gpt-5.5": 14315, "claude-sonnet-5": 13218, "claude-fable-5": 12764, "glm-5.3-flash": 12745,
             "glm-5.3": 12450, "claude-opus-4-8": 12158, "gpt-6-astra": 11841, "claude-opus-4-6": 11168, "kimi-k3": 10516,
             "gemini-3.1-pro-preview": 10513, "claude-opus-5": 9880, "qwen3.8-max": 4566, "gemini-3.7-flash": 3541}
EXPECT_H9 = {**EXPECT_H4, "gemini-3.8-flash": 27426, "glm-5.3-flash": 12597, "glm-5.3": 11947, "kimi-k3": 3578,
             "gemini-3.7-flash": 9293}
assert sum(EXPECT_H4.values()) == 230950 and sum(EXPECT_H9.values()) == 233002


def md5(p):
    h = hashlib.md5()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 24), b""):
            h.update(b)
    return h.hexdigest()


norm = lambda s: re.sub(r"\W+", " ", s.lower()).strip()  # 노트북·analysis_corpus/common.py와 같음
nows = lambda s: re.sub(r"\s+", "", s)                   # 설계 2.2 "공백 제거 후 비교"


def main():
    t0 = time.time()
    print("=== 실험 12-H9 풀 준비 (prep_pool_h9.py) ===", flush=True)
    m = md5(POOL)
    print(f"11/18 풀 md5 {m}", flush=True)
    assert m == POOL_MD5, f"풀 md5가 고정판({POOL_MD5})과 다릅니다."
    train = pd.read_csv(ROOT / "data/name-that-llm/train.csv")
    train["text"] = train["text"].astype(str)
    tr_pids = set(train.prompt_id.astype(str))
    tr_norm, tr_nows = set(train.text.map(norm)), set(train.text.map(nows))

    raw = pd.read_parquet(POOL)
    cols = list(raw.columns)
    man = {"pool_src": str(POOL.relative_to(ROOT)), "pool_src_md5": m, "pool_src_rows": len(raw), "rules": {}}
    print(f"11/18 풀 {len(raw):,}행, 열 {len(cols)}개", flush=True)
    all_pool_norm, all_pool_nows = set(raw.text.astype(str).map(norm)), set(raw.text.astype(str).map(nows))

    p = raw[raw.model.isin(LABELS)]
    n_lab = len(raw) - len(p)
    keep = ~p.text.astype(str).map(norm).isin(tr_norm)
    n_trdup = int((~keep).sum())
    p = p[keep.values]
    tail = p.prompt_group.fillna("").astype(str).str.split(":").str[-1]
    d0 = tail.isin(tr_pids)
    p = p[~d0.values]
    man["rules"]["label_filter"] = n_lab
    man["rules"]["train_text_dup"] = n_trdup
    man["rules"]["P0"] = int(d0.sum())
    print(f"라벨 밖 {n_lab}행, train과 같은 지문(norm) {n_trdup}행, P0(prompt_group 끝 id = train prompt_id) {int(d0.sum())}행 제거 -> {len(p):,}행",
          flush=True)
    h4_counts = p.model.value_counts().to_dict()
    h4_ok = all(h4_counts.get(k, 0) == v for k, v in EXPECT_H4.items()) and len(p) == 230950
    print(f"H4 풀(P0 뒤) 라벨별 행 수가 설계 2.3 H4 열과 같은가: {h4_ok}", flush=True)

    p1 = (p.model == "kimi-k3") & (p.gen_reasoning.astype(str) != "high")
    print("P1 kimi-k3 gen_reasoning 분포(제거 대상):", p.loc[p1, "gen_reasoning"].astype(str).value_counts().to_dict(), flush=True)
    p = p[~p1.values]
    p2 = p.model.isin(["glm-5.3", "glm-5.3-flash"]) & p.source_dataset.isin(BAD_GLM)
    p2_by = p.loc[p2, "model"].value_counts().to_dict()
    p = p[~p2.values]
    man["rules"]["P1"] = int(p1.sum())
    man["rules"]["P2"] = int(p2.sum())
    man["rules"]["P2_by_label"] = p2_by
    print(f"P1 {int(p1.sum())}행, P2 {int(p2.sum())}행 {p2_by} 제거 -> 정제 풀 {len(p):,}행", flush=True)

    # 새 데이터 A1~A5
    def take(rule, file, label_mask, src, id_col="id", extra=None):
        d = pd.read_parquet(AUG / file)
        d = d[label_mask(d)].copy()
        d["text"] = d["text"].astype(str)
        n0 = len(d)
        lk = ~((d.sim_train_prompt.astype(float) < SIM_MAX) & (d.max_cos_train.astype(float) < COS_MAX))
        dn, dw = d.text.map(norm), d.text.map(nows)
        dup_pool = dn.isin(all_pool_norm) | dw.isin(all_pool_nows)
        dup_train = dn.isin(tr_norm) | dw.isin(tr_nows)
        drop = lk | dup_pool | dup_train
        r = {"file": file, "rows_in": n0, "leak_drop": int(lk.sum()), "dup_pool_drop": int((dup_pool & ~lk).sum()),
             "dup_train_drop": int((dup_train & ~lk & ~dup_pool).sum()),
             "max_sim_train_prompt": round(float(d.sim_train_prompt.max()), 5), "max_max_cos_train": round(float(d.max_cos_train.max()), 5)}
        d = d[~drop.values]
        ids = d[id_col].astype(str)
        r["ids_with_colon"] = int(ids.str.contains(":").sum())
        nd = pd.DataFrame({"id": (f"v12h9_{src}_" + ids).values})  # 풀에만 있는 열은 concat에서 결측이 됨
        nd["text"] = d.text.values
        nd["model"] = d.model.values
        nd["lab"] = d.model.map(LAB_OF).values
        nd["prompt_group"] = (f"v12h9_{src}:" + ids).values
        nd["source_dataset"] = f"v12h9/{src}"
        nd["source_file"] = str(Path("data/aug_pairs") / file)
        nd["n_words"] = d.text.str.split().str.len().values.astype("int64")
        nd["max_cos_train"] = d.max_cos_train.astype(float).values
        if extra:
            for k, v in extra(d).items():
                nd[k] = v
        r["rows_out"] = len(nd)
        r["by_label"] = nd.model.value_counts().to_dict()
        man["rules"][rule] = r
        print(f"{rule} {file}: {n0}행 -> 누수 {r['leak_drop']}, 풀 중복 {r['dup_pool_drop']}, train 중복 {r['dup_train_drop']} 제거 -> "
              f"{len(nd)}행 {r['by_label']} | 최대 sim {r['max_sim_train_prompt']} / cos {r['max_max_cos_train']}", flush=True)
        return nd

    new = [
        take("A1", "filtered_v12/colajia_f2_filtered.parquet", lambda d: d.model == "gemini-3.7-flash", "colajia"),
        take("A2", "filtered_v12/markbarney_4labels_f2_filtered.parquet", lambda d: d.model == "gemini-3.7-flash", "markbarney"),
        take("A3", "filtered_v12/markbarney_4labels_f2_filtered.parquet",
             lambda d: (d.model == "kimi-k3") & (d.reasoning_setting == "high"), "markbarney",
             extra=lambda d: {"gen_reasoning": "high"}),
        take("A4", "filtered_v12/c0nn1e_f2_filtered.parquet", lambda d: d.model.isin(["gemini-3.7-flash", "gemini-3.8-flash"]), "c0nn1e"),
        take("A5", "gen_glm-5_3-flash/nim_glm53flash_v12_clean.parquet",
             lambda d: (d.model == "glm-5.3-flash") & (d.pass_f6_prop70 == True), "nim",  # noqa: E712
             extra=lambda d: {"gen_reasoning": "default"}),
    ]
    new = pd.concat(new, ignore_index=True)
    # 새 행끼리 같은 지문(보고만)
    man["new_internal_dup_nows"] = int(new.text.map(nows).duplicated().sum())
    # 새 행에도 P0
    tail = new.prompt_group.str.split(":").str[-1]
    d0n = tail.isin(tr_pids)
    new = new[~d0n.values]
    man["rules"]["P0_new"] = int(d0n.sum())
    print(f"새 행 {len(new):,}행 (새 행끼리 같은 지문 {man['new_internal_dup_nows']}건, 보고만) | 새 행 P0 {int(d0n.sum())}행", flush=True)

    out = pd.concat([p.reset_index(drop=True), new.reset_index(drop=True)], ignore_index=True)[cols]
    assert out.id.is_unique
    counts = out.model.value_counts().to_dict()
    n = len(out)
    yl = out.model.map({l: i for i, l in enumerate(LABELS)}).values
    c = np.bincount(yl, minlength=len(LABELS))
    w = (n / (c > 0).sum() / np.maximum(c, 1))[yl]
    man.update(rows=n, by_label=dict(sorted(counts.items(), key=lambda kv: -kv[1])), h4_rows=230950, h4_by_label=EXPECT_H4,
               weight_min=round(float(w.min()), 4), weight_max=round(float(w.max()), 4), weight_mean=round(float(w.mean()), 6),
               steps=int(np.ceil(n / 16)), warmup=max(1, int(int(np.ceil(n / 16)) * 0.05)))
    print("\n라벨별 행 수 (H4 -> H9, 설계 2.3 기대값):", flush=True)
    bad = []
    for lab in sorted(EXPECT_H9, key=lambda k: -EXPECT_H9[k]):
        got = counts.get(lab, 0)
        ok = got == EXPECT_H9[lab]
        bad += [] if ok else [lab]
        wl = n / 18 / max(got, 1)
        print(f"  {lab:24s} {h4_counts.get(lab, 0):>7,} -> {got:>7,} (기대 {EXPECT_H9[lab]:>7,}) {'OK' if ok else '다름'} | 가중치 {wl:.3f}", flush=True)
    print(f"  {'합계':24s} {sum(h4_counts.values()):>7,} -> {n:>7,} (기대 233,002) {'OK' if n == 233002 else '다름'}", flush=True)
    print(f"행 가중치(라벨 균형): 최소 {w.min():.3f} / 최대 {w.max():.3f} / 평균 {w.mean():.3f} | 스텝 {man['steps']} | warmup {man['warmup']}", flush=True)
    d2 = sum(man["rules"][a][k] for a in ("A1", "A2", "A3", "A4", "A5") for k in ("leak_drop", "dup_pool_drop", "dup_train_drop"))
    print(f"D2 새 행 누수 필터·중복으로 뺀 수: {d2} (기대 0)", flush=True)
    man["D2_dropped"] = d2
    man["D1_ok"] = not bad and n == 233002 and h4_ok
    OUT.mkdir(parents=True, exist_ok=True)
    if not man["D1_ok"]:
        (OUT / "pool_manifest_FAILED.json").write_text(json.dumps(man, ensure_ascii=False, indent=1))
        print(f"D1 실패: 다른 라벨 {bad}, 합계 {n}. 풀 파일을 쓰지 않습니다.", flush=True)
        print("== H9 POOL D1 FAIL ==", flush=True)
        sys.exit(3)
    dst = OUT / "ntl_pool_v12h9.parquet"
    out.to_parquet(dst, index=False)
    man["file"] = str(dst.relative_to(ROOT))
    man["md5"] = md5(dst)
    man["bytes"] = dst.stat().st_size
    (OUT / "pool_manifest.json").write_text(json.dumps(man, ensure_ascii=False, indent=1))
    print(f"\n저장: {dst} ({man['bytes'] / 1e6:.1f}MB, md5 {man['md5']}), 매니페스트 {OUT / 'pool_manifest.json'} | {time.time() - t0:.0f}초", flush=True)
    print("D1 OK: 라벨별 행 수가 설계 2.3 표와 같습니다.", flush=True)
    print("== H9 POOL DONE ==", flush=True)


if __name__ == "__main__":
    main()
