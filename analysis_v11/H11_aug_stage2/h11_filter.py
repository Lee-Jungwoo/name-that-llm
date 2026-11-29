"""실험 11-H11 1단계: DeBERTa Stage 2에 더할 공개 행 2,400개를 고릅니다 (design.md 3장). CPU만 씁니다.

analysis_v11/H9_aug_gemini/h9_pool.py(load_pool18, dist, md5, 상수)와 analysis_v11/H3_pool1125/h3_pool.py(leak_space)는
고치지 않고 import해서 씁니다. 두 파일과 그 의존 파일의 md5를 로그 첫머리에 남깁니다.

필터 (설계 3.1절 표 순서):
  c0nn1e  (data/aug_pairs/c0nn1e_gemini_37_38/generations.csv): 라벨 {gemini-3.7-flash, gemini-3.8-flash} → format_ok → has_em_dash 없음
          → 단어 수 [36, 275] → sim_train_prompt < 0.1840 → cos_train < 0.30 → 중복 제외 → 짝(같은 prompt_id의 두 라벨 모두 통과)
          → 통과 프롬프트에서 600개 (np.random.default_rng(0))
  markbarney (data/aug_pairs/markbarney_five_models_1k/passages.csv): 라벨 {kimi-k3, qwen3.8-max} → (형식 열 없음) → (em dash 걸지 않음)
          → 단어 수 → sim → cos → 중복 → 짝 → 600개 (np.random.default_rng(1))
  - 단어 수 = text.str.split().str.len(). sim·cos는 H9 cmd_filter와 같은 계산(h3_pool.leak_space 공간).
  - 중복: 정규화 텍스트(common.norm)가 train, 11/18 풀(노트북 필터 뒤), 더할 행 안 앞 행(c0nn1e 먼저, 파일 순서)과 같으면 뺌.
  - 추출: 통과 프롬프트 id를 문자열 순으로 정렬한 뒤 rng.choice(개수, 600, replace=False)로 고르고 두 행을 모두 씀.

산출물: out/v11/H11/ntl_h11_aug_stage2.csv (열 id, model, text, source, prompt_id, 2,400행)
        out/v11/H11/aug_rows_all.parquet (라벨 필터 뒤 모든 행 + 필터 값 + 단계별 통과 여부, picked)
        out/v11/H11/filter.json
사용: .venv/bin/python -I -W ignore analysis_v11/H11_aug_stage2/h11_filter.py   (expq kind cpu)
대회 지문 원문은 출력하지 않습니다.
"""
import hashlib, json, resource, sys, time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
sys.path.insert(0, str(ROOT / "analysis_pool"))
sys.path.insert(0, str(ROOT / "analysis_corpus"))
sys.path.insert(0, str(ROOT / "analysis_v11" / "H3_pool1125"))
sys.path.insert(0, str(ROOT / "analysis_v11" / "H9_aug_gemini"))
import numpy as np
import pandas as pd

import h3_pool  # noqa: E402  (고치지 않음: leak_space)
import h9_pool  # noqa: E402  (고치지 않음: load_pool18, dist, md5, 상수)
from common import norm  # noqa: E402

OUT = ROOT / "out" / "v11" / "H11"
H9_AUG = ROOT / "out" / "v11_H9" / "aug_rows.parquet"
G37, G38, KIMI, QWEN = "gemini-3.7-flash", "gemini-3.8-flash", "kimi-k3", "qwen3.8-max"
TAU1, COS_MAX, WORDS = h9_pool.TAU1, h9_pool.COS_MAX, h9_pool.WORDS
N_PAIRS = 600
SRC = {"c0nn1e": (h9_pool.C0NN1E, [G37, G38], 0), "markbarney": (h9_pool.MARKBARNEY, [KIMI, QWEN], 1)}
FAIL = "### H11 필터 실패"
DONE = "### H11 필터 끝"


def say(*a):
    print(*a, flush=True)


def main():
    t0 = time.time()
    assert TAU1 == 0.1840 and COS_MAX == 0.30 and WORDS == (36, 275), (TAU1, COS_MAX, WORDS)
    say("import한 파일 md5 (고치지 않음):")
    for p in ["analysis_v11/H9_aug_gemini/h9_pool.py", "analysis_v11/H3_pool1125/h3_pool.py", "analysis_pool/pool_oof.py",
              "analysis_corpus/common.py", "data/aug_pairs/c0nn1e_gemini_37_38/generations.csv",
              "data/aug_pairs/markbarney_five_models_1k/passages.csv", "data/name-that-llm/train.csv"]:
        say(f"  {p}: {h9_pool.md5(ROOT / p)}")

    train = pd.read_csv(h9_pool.TRAIN_CSV)
    train["text"] = train["text"].astype(str)
    pool18 = h9_pool.load_pool18(train)
    say(f"train {len(train):,}행, 11/18 판 풀(노트북 필터 뒤) {len(pool18):,}행")
    vec, C, pids, tau1, tau5 = h3_pool.leak_space(train, pool18)
    tau_ok = abs(tau1 - 0.184) <= 0.0005
    say(f"누수 공간 (h3_pool.leak_space): 다시 잰 τ1 = {tau1:.4f} (기대 0.184 ± 0.0005: {tau_ok}), τ5 = {tau5:.4f} | "
        f"필터에 쓰는 τ1은 상수 {TAU1:.4f} | {(time.time() - t0) / 60:.1f}분")
    Xt = vec.transform(train.text)

    def leak_vals(texts):  # h9_pool.cmd_filter 안의 leak_vals와 같은 계산
        X = vec.transform(texts)
        sim = np.asarray(X @ C.T, dtype=np.float32).max(1) if X.shape[0] else np.zeros(0, np.float32)
        cos = np.zeros(X.shape[0], dtype=np.float32)
        for i in range(0, X.shape[0], 1000):
            cos[i:i + 1000] = (X[i:i + 1000] @ Xt.T).toarray().max(1)
        return sim, cos

    tr_norm, pool_norm, seen = set(train.text.map(norm)), set(pool18.text.map(norm)), set()
    stages, alls, picked_all, pair_info = {}, [], [], {}
    for name, (path, labs, seed) in SRC.items():
        df = pd.read_csv(path)
        df["text"] = df["text"].fillna("").astype(str)
        df["id"], df["prompt_id"] = df["id"].astype(str), df["prompt_id"].astype(str)
        d = df[df.model.isin(labs)].copy().reset_index(drop=True)
        d["n_words"] = d.text.str.split().str.len().astype(np.int64)
        d["has_em"] = d.text.str.contains("—", regex=False)
        flags = {}
        if name == "c0nn1e":
            em_col = d["has_em_dash"].astype(bool).values
            say(f"[c0nn1e] has_em_dash 열이 text.str.contains('—')와 같은가: {bool((em_col == d.has_em.values).all())} "
                f"(다른 행 {int((em_col != d.has_em.values).sum())})")
            flags["형식 format_ok"] = d["format_ok"].astype(bool).values
            flags["em dash 없음 (has_em_dash 열)"] = ~em_col
        else:
            flags["형식 (열 없음)"] = np.ones(len(d), bool)
            flags["em dash (걸지 않음)"] = np.ones(len(d), bool)
        flags[f"단어 수 [{WORDS[0]}, {WORDS[1]}]"] = ((d.n_words >= WORDS[0]) & (d.n_words <= WORDS[1])).values
        sim, cos = leak_vals(d.text)
        d["sim"], d["cos"] = sim, cos
        flags[f"누수: 프롬프트 sim < {TAU1:.4f}"] = d.sim.values < TAU1
        flags[f"누수: 지문 cos < {COS_MAX:.2f}"] = d.cos.values < COS_MAX
        alive = np.ones(len(d), bool)
        cum = {"라벨": alive.copy()}
        for s, f in flags.items():
            alive &= f
            cum[s] = alive.copy()
        nrm = d.text.map(norm).values
        dup_tr = np.array([s in tr_norm for s in nrm])
        dup_pool = np.array([s in pool_norm for s in nrm])
        dup_in = np.zeros(len(d), bool)
        for i in np.where(alive)[0]:  # 더할 행 안: 앞(c0nn1e 먼저, 파일 순서)에 같은 행이 있으면 뺌
            dup_in[i] = nrm[i] in seen
            if not (dup_tr[i] or dup_pool[i] or dup_in[i]):
                seen.add(nrm[i])
        say(f"[{name}] 중복 (앞 단계 통과 행 중): train {int((dup_tr & alive).sum())}행, 11/18 풀(필터 뒤) {int((dup_pool & alive).sum())}행, "
            f"더할 행 안 {int(dup_in.sum())}행")
        alive &= ~(dup_tr | dup_pool | dup_in)
        cum["중복 제외"] = alive.copy()
        # 짝: 같은 prompt_id의 두 라벨이 모두 통과
        ok = d[alive]
        assert not ok.duplicated(["prompt_id", "model"]).any(), f"{name}: 통과 행에 (prompt_id, model) 중복"
        both = ok.groupby("prompt_id").model.nunique()
        pair_pids = np.array(sorted(both.index[both == 2]))
        paired = alive & d.prompt_id.isin(set(pair_pids)).values
        cum["짝 (두 라벨 모두 통과)"] = paired.copy()
        say(f"[{name}] 통과 짝 수 {len(pair_pids):,} (기준 ≥ {N_PAIRS})")
        pair_info[name] = len(pair_pids)
        if len(pair_pids) < N_PAIRS:
            say(f"{FAIL}: {name} 통과 짝 {len(pair_pids)} < {N_PAIRS} (설계 3.2절: 학습 전에 멈추고 S2에게 묻기)")
            sys.exit(2)
        rng = np.random.default_rng(seed)
        chosen = set(pair_pids[rng.choice(len(pair_pids), N_PAIRS, replace=False)])
        pick = paired & d.prompt_id.isin(chosen).values
        cum[f"추출 {N_PAIRS}짝 (rng {seed})"] = pick.copy()
        assert int(pick.sum()) == 2 * N_PAIRS
        stages[name] = (labs, cum)
        # 분포 (단어 수 필터 뒤, 누수 필터 전) — 설계 7장 1번
        w = cum[f"단어 수 [{WORDS[0]}, {WORDS[1]}]"]
        say(f"[{name}] 단어 수 필터 뒤 {int(w.sum()):,}행 | sim_train_prompt(train 프롬프트 150개 중심과의 최대 코사인) {h9_pool.dist(d.sim.values[w])} | "
            f"cos_train(train 지문 2,699개와의 최대 코사인) {h9_pool.dist(d.cos.values[w])} | sim ≥ τ1 {int((d.sim.values[w] >= TAU1).sum())}행, "
            f"cos ≥ 0.30 {int((d.cos.values[w] >= COS_MAX).sum())}행")
        for lab in labs:
            m = w & (d.model.values == lab)
            mp = pick & (d.model.values == lab)
            say(f"    {lab}: 단어 수 필터 뒤 sim {h9_pool.dist(d.sim.values[m])} | cos {h9_pool.dist(d.cos.values[m])} || "
                f"뽑은 행 sim {h9_pool.dist(d.sim.values[mp])} | cos {h9_pool.dist(d.cos.values[mp])}")
        keep = d.assign(source=name, **{f"pass_{i}": v for i, v in enumerate(cum.values())}, picked=pick)
        alls.append(keep[["id", "prompt_id", "model", "source", "text", "n_words", "has_em", "sim", "cos", "picked"]
                         + [c for c in keep.columns if c.startswith("pass_")]])
        picked_all.append(keep[pick])

    say("\n단계마다 남은 행 수 (출처 · 라벨, 설계 3.1절 표 순서)")
    for name, (labs, cum) in stages.items():
        d = alls[list(stages).index(name)]
        for lab in labs:
            m = d.model.values == lab
            say(f"  {name:10s} {lab:17s} " + " → ".join(f"{s} {int((v & m).sum()):,}" for s, v in cum.items()))
    aug = pd.concat(picked_all, ignore_index=True)
    by = aug.model.value_counts().to_dict()
    say(f"\n뽑은 행 {len(aug):,}개, 라벨별 {by} (각 {N_PAIRS}이어야 함: {all(by.get(l) == N_PAIRS for l in (G37, G38, KIMI, QWEN))})")
    tr = train.assign(n_words=train.text.str.split().str.len(), has_em=train.text.str.contains("—", regex=False))
    for lab in (G37, G38, KIMI, QWEN):
        a, t = aug[aug.model == lab], tr[tr.model == lab]
        say(f"  {lab:17s} 뽑은 행: 단어 수 평균 {a.n_words.mean():.1f}, em dash DF {a.has_em.mean():.3f}, 프롬프트 {a.prompt_id.nunique()}개 | "
            f"train: 단어 수 평균 {t.n_words.mean():.1f}, em dash DF {t.has_em.mean():.3f} ({len(t)}행)")
    assert aug.groupby(["source", "prompt_id"]).model.nunique().eq(2).all()  # 짝은 출처 안에서 (두 출처가 같은 prompt_id를 함께 씀)
    pc, pm = set(aug.prompt_id[aug.source == "c0nn1e"]), set(aug.prompt_id[aug.source == "markbarney"])
    say(f"  두 출처가 함께 쓰는 프롬프트(같은 prompt_id): 원본 전체 {len(set(pd.read_csv(h9_pool.C0NN1E).prompt_id) & set(pd.read_csv(h9_pool.MARKBARNEY).prompt_id))}개, "
        f"뽑은 행 사이 {len(pc & pm)}개 (그 프롬프트에는 대상 4개 라벨 지문이 모두 들어감. 짝은 출처 안에서만 맞춤)")
    assert not aug.text.map(norm).duplicated().any()

    # H9 aug_rows.parquet과 같은 id의 sim·cos 비교 (c0nn1e)
    h9 = pd.read_parquet(H9_AUG)
    h9 = h9[h9.source == "c0nn1e"].set_index("id")
    c0 = alls[0]
    common_ids = c0.id[c0.id.isin(h9.index)]
    cc = c0.set_index("id").loc[common_ids]
    dsim = float(np.abs(cc.sim.values - h9.loc[common_ids, "sim"].values).max())
    dcos = float(np.abs(cc.cos.values - h9.loc[common_ids, "cos"].values).max())
    same_ok = dsim == 0.0 and dcos == 0.0
    say(f"H9 {H9_AUG.relative_to(ROOT)}와 c0nn1e 같은 id {len(common_ids):,}행 비교: sim 최대 절대 차이 {dsim:.3e}, cos 최대 절대 차이 {dcos:.3e} "
        f"(같음: {same_ok}) | H9 c0nn1e 행 {len(h9):,}개 중 이번 라벨 필터 뒤 행에 없는 id {int((~h9.index.isin(c0.id)).sum())}개")
    h9_pass = set(h9.index)
    c0_dd = c0[c0["pass_6"]]  # 중복 제외까지 통과 (pass 번호: 0 라벨, 1 형식, 2 em, 3 단어, 4 sim, 5 cos, 6 중복, 7 짝, 8 추출)
    say(f"  c0nn1e 중복 제외까지 통과 {len(c0_dd):,}행 vs H9 c0nn1e {len(h9):,}행: 같은 id 집합 {set(c0_dd.id) == h9_pass}")
    say(f"최대 RSS {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20:.2f}GB | {(time.time() - t0) / 60:.1f}분")
    if not (tau_ok and same_ok and all(by.get(l) == N_PAIRS for l in (G37, G38, KIMI, QWEN))):
        say(f"{FAIL}: τ1 범위 {tau_ok}, H9 값 일치 {same_ok}, 라벨별 행 수 {by}")
        sys.exit(2)

    OUT.mkdir(parents=True, exist_ok=True)
    csv = aug[["id", "model", "text", "source", "prompt_id"]]
    csv.to_csv(OUT / "ntl_h11_aug_stage2.csv", index=False)
    back = pd.read_csv(OUT / "ntl_h11_aug_stage2.csv", keep_default_na=False)
    assert len(back) == 2 * N_PAIRS * 2 and (back.text.values == csv.text.values).all() and (back.model.values == csv.model.values).all()
    pass_names = {f"pass_{i}": s for i, s in enumerate(next(iter(stages.values()))[1])}
    allp = pd.concat(alls, ignore_index=True)
    allp.to_parquet(OUT / "aug_rows_all.parquet", index=False)
    (OUT / "filter.json").write_text(json.dumps(dict(
        tau1_measured=tau1, tau5=tau5, tau1_used=TAU1, cos_max=COS_MAX, words=WORDS, n_pairs=N_PAIRS, passed_pairs=pair_info,
        rows=len(aug), by=by, h9_max_abs_diff=dict(sim=dsim, cos=dcos, n=len(common_ids)),
        pass_columns_c0nn1e=pass_names,
        pass_columns_markbarney={f"pass_{i}": s for i, s in enumerate(stages["markbarney"][1])},
        stages={name: {lab: [[s, int((v & (alls[j].model.values == lab)).sum())] for s, v in cum.items()] for lab in labs}
                for j, (name, (labs, cum)) in enumerate(stages.items())}), indent=1, ensure_ascii=False))
    say(f"저장: {(OUT / 'ntl_h11_aug_stage2.csv').relative_to(ROOT)} ({len(csv):,}행, md5 {h9_pool.md5(OUT / 'ntl_h11_aug_stage2.csv')}), "
        f"aug_rows_all.parquet ({len(allp):,}행), filter.json")
    say(f"{DONE} ({time.strftime('%Y-%m-%d %H:%M:%S')})")


if __name__ == "__main__":
    main()
