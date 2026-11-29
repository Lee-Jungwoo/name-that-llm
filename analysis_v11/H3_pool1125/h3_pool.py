"""실험 11-H3: n-gram 분기의 풀 표본을 11/25 판에서 뽑으면 나아지는가 (design.md). CPU만 씁니다.

analysis_pool/pool_oof.py의 prepare/fit을 고치지 않고 감싸서 씁니다.
  - pool_oof.OUT을 out/v11_H3/<군>/으로 바꿉니다(캐시 out/v11_H3/<군>/cache_n5000/, OOF out/v11_H3/<군>/ngram_oof_n5000_bal.npz).
  - 판은 NTL_INPUT(입력 폴더)로 고릅니다. 노트북 셀이 NTL_INPUT 아래에서 ntl_open_pool.parquet을 glob으로 찾으므로
    판마다 out/v11_H3/input_<판>/을 만들고 대회 데이터 폴더와 풀 파일을 심볼릭 링크로 둡니다.
  - 시드는 n-gram 셀의 `ng_pool = sample_pool(CFG["ngram_pool_per_label"])` 한 곳만 seed를 넘기는 호출로 바꿉니다
    (pool_oof의 src 분기와 같은 문자열 치환). 나머지 난수(fold, LinearSVC)는 그대로입니다.

군: A0 = 11/18 판 시드 0 (기존 out/pool/ngram_oof_n5000_bal.npz, 읽기만), A1 = 11/18 시드 1, B0 = 11/25 시드 0, B1 = 11/25 시드 1.

사용법 (저장소 루트에서, 군마다 따로 프로세스):
  python -I -W ignore analysis_v11/H3_pool1125/h3_pool.py inputs          입력 폴더 만들기 + 풀 파일 하나·md5 확인
  python -I -W ignore analysis_v11/H3_pool1125/h3_pool.py check           작은 확인: 감싼 노트북 셀로 다시 뽑은 A0 표본이 기존 캐시와 같은가
  NTL_INPUT=out/v11_H3/input_1125 python ... h3_pool.py prepare B0        (NTL_INPUT은 군의 판과 맞아야 함)
  NTL_INPUT=out/v11_H3/input_1125 python ... h3_pool.py fit B0            fit n5000_bal
  python -I -W ignore analysis_v11/H3_pool1125/h3_pool.py diag            표본 구성·누수 진단 (out/v11_H3/diag.json)
  NTL_INPUT=... python ... h3_pool.py fit_lk A0|B0                        누수 통제 fit n5000_bal_lk (누수 조건을 못 넘을 때만)

대회 지문 원문은 출력하지 않습니다.
"""
import hashlib, json, os, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
sys.path.insert(0, str(ROOT / "analysis_pool"))
sys.path.insert(0, str(ROOT / "analysis_corpus"))
import numpy as np
import pandas as pd

import pool_oof  # noqa: E402  (analysis_pool/pool_oof.py, 고치지 않음)
from common import LABELS, L2I, norm, sample_pool, stylo_raw  # noqa: E402

OUT = ROOT / "out" / "v11_H3"
N = 5000
EDITIONS = {
    "1118": dict(src=ROOT / "data" / "open-pool" / "ntl_open_pool.parquet", md5="10d1c13b5a9f9a8c3c2cf64a1d4508b8", rows=231_036),
    "1125": dict(src=ROOT / "out" / "pool_new_20261125" / "ntl_open_pool.parquet", md5="d140c8c1e601546782c56bc89be4ed9a", rows=238_750),
}
GROUPS = {"A0": ("1118", 0), "A1": ("1118", 1), "B0": ("1125", 0), "B1": ("1125", 1)}
A0_CACHE = ROOT / "out" / "pool" / "cache_n5000"
A0_OOF = ROOT / "out" / "pool" / "ngram_oof_n5000_bal.npz"
OLD_PICK = 'ng_pool = sample_pool(CFG["ngram_pool_per_label"])'


def say(*a):
    print(*a, flush=True)


def input_dir(ed):
    return OUT / f"input_{ed}"


def md5(path):
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def pool_file(ed):
    """노트북의 find_optional과 같은 glob으로 찾고, 정확히 하나이며 md5가 맞는지 확인합니다. 아니면 멈춥니다."""
    import glob
    hits = sorted(glob.glob(str(input_dir(ed) / "**/ntl_open_pool.parquet"), recursive=True))
    if len(hits) != 1:
        sys.exit(f"멈춤: {input_dir(ed)} 아래 풀 파일이 하나가 아님: {hits}")
    got = md5(hits[0])
    if got != EDITIONS[ed]["md5"]:
        sys.exit(f"멈춤: {hits[0]} md5 {got} (기대 {EDITIONS[ed]['md5']})")
    return Path(hits[0]), got


def cmd_inputs():
    for ed, e in EDITIONS.items():
        d = input_dir(ed)
        (d / "open-pool").mkdir(parents=True, exist_ok=True)
        for link, target in ((d / "name-that-llm", ROOT / "data" / "name-that-llm"), (d / "open-pool" / "ntl_open_pool.parquet", e["src"])):
            if link.is_symlink():
                assert Path(os.readlink(link)) == target, f"{link}가 {os.readlink(link)}를 가리킴 (기대 {target})"
            else:
                assert not link.exists(), f"{link}가 링크가 아닌 파일로 있음"
                link.symlink_to(target)
        p, got = pool_file(ed)
        say(f"입력 폴더 {d.relative_to(ROOT)}: 풀 파일 1개 {p.relative_to(ROOT)} -> {p.resolve().relative_to(ROOT)}, md5 {got} 일치")


def group_env(g):
    """이 프로세스의 NTL_INPUT이 군의 판 입력 폴더인지 확인합니다."""
    ed, seed = GROUPS[g]
    want = input_dir(ed).resolve()
    got = os.environ.get("NTL_INPUT")
    if got is None or Path(got).resolve() != want:
        sys.exit(f"멈춤: 군 {g}은 NTL_INPUT={want.relative_to(ROOT)}이어야 함 (지금 {got})")
    p, h = pool_file(ed)
    say(f"군 {g}: 판 {ed}, 추출 시드 {seed}, 풀 {p.relative_to(ROOT)} md5 {h}")
    return ed, seed


def patch_seed(seed):
    """pool_oof.prepare가 읽는 n-gram 셀에서 표본 추출 시드만 바꿉니다."""
    orig = pool_oof.nb_cell

    def nb_cell(prefix):
        src = orig(prefix)
        if prefix == "FUNCTION_WORDS":
            assert src.count(OLD_PICK) == 1
            src = src.replace(OLD_PICK, f'ng_pool = sample_pool(CFG["ngram_pool_per_label"], seed={int(seed)})')
        return src
    pool_oof.nb_cell = nb_cell


def wait_for_memory(minutes=120):
    """pool_oof의 메모리 검사(MemAvailable >= 예상 + 3GB)는 그대로 두고, 모자랄 때 바로 끝내지 않고 최대 minutes분 기다리게 합니다.
    (다른 세션의 작업과 겹치는 공유 서버라서. 결과에는 영향이 없습니다.)"""
    orig = pool_oof.require_memory

    def require_memory(need_gb, what, wait_min=0):
        avail = pool_oof.mem_available_gb()
        if avail < need_gb + pool_oof.MARGIN_GB:
            say(f"메모리 기다림: {what} 예상 {need_gb:.1f}GB + 여유 {pool_oof.MARGIN_GB:.0f}GB > 남은 {avail:.1f}GB (최대 {max(wait_min, minutes)}분)")
        return orig(need_gb, what, wait_min=max(wait_min, minutes))
    pool_oof.require_memory = require_memory


def set_out(g):
    pool_oof.OUT = OUT / g
    pool_oof.OUT.mkdir(parents=True, exist_ok=True)
    wait_for_memory()


def cmd_prepare(g):
    assert g in ("A1", "B0", "B1"), "prepare는 A1, B0, B1만 (A0는 기존 캐시)"
    _, seed = group_env(g)
    set_out(g); patch_seed(seed)
    pool_oof.prepare(N)


def cmd_fit(g, name="n5000_bal"):
    if g == "A0":
        assert name.endswith("_lk"), "A0의 n5000_bal은 기존 OOF를 읽기만 함"
        link_a0_cache()
    group_env(g)
    set_out(g)
    if (pool_oof.OUT / f"ngram_oof_{name}.npz").exists():
        say(f"fit {g} {name}: 이미 있음 ({(pool_oof.OUT / f'ngram_oof_{name}.npz').relative_to(ROOT)})"); return
    pool_oof.fit(name)


def link_a0_cache():
    """A0의 _lk fit용: out/v11_H3/A0/cache_n5000/에 기존 캐시 파일을 심볼릭 링크로 두고 leak.npz만 diag가 새로 씁니다."""
    d = OUT / "A0" / "cache_n5000"
    d.mkdir(parents=True, exist_ok=True)
    for f in ("meta.json", "Xp_data.npy", "Xp_indices.npy", "Xp_indptr.npy", "X_train.npz", "S_train.npy", "S_pool.npy", "y_pool.npy"):
        if not (d / f).is_symlink():
            (d / f).symlink_to(A0_CACHE / f)
    return d


def load_edition(ed, columns):
    """노트북 데이터 셀과 같은 필터: 라벨 18개, train과 정규화 텍스트가 같은 지문 제외. (필터 전후 행 수도 돌려줌)"""
    p, _ = pool_file(ed)
    raw = pd.read_parquet(p, columns=list(columns))
    assert len(raw) == EDITIONS[ed]["rows"]
    pool = raw[raw.model.isin(LABELS)].reset_index(drop=True)
    n_lab = pool.groupby("model").size().reindex(LABELS, fill_value=0)
    train = pd.read_csv(ROOT / "data" / "name-that-llm" / "train.csv")
    train["text"] = train["text"].astype(str)
    pool = pool[~pool.text.map(norm).isin(set(train.text.map(norm)))].reset_index(drop=True)
    removed = n_lab - pool.groupby("model").size().reindex(LABELS, fill_value=0)
    return pool, dict(raw=len(raw), after_labels=int(n_lab.sum()), after_dedup=len(pool), removed_by_label=removed), train


def check_aligned(s, cache, what):
    """다시 뽑은 표본 s가 cache의 표본과 같은 행·같은 순서인지 (라벨 전부 + 문체 피처 40행, leak_check.py와 같은 방식)."""
    yp, Sp = np.load(cache / "y_pool.npy"), np.load(cache / "S_pool.npy")
    pick = np.random.default_rng(0).choice(len(s), 40, replace=False)
    ok = bool(len(s) == len(yp) and (s.model.map(L2I).values == yp).all() and np.array_equal(stylo_raw(s.text.iloc[pick]), Sp[pick]))
    say(f"  {what}: 다시 뽑은 표본 {len(s):,}행이 {cache.relative_to(ROOT)}의 표본과 같은가: {ok}")
    return ok


def cmd_check():
    """작은 확인 (벡터화 없음). 1) 감싼 노트북 셀(데이터 셀 + n-gram 셀의 표본 뽑기까지, 시드 0, 11/18 판)로 뽑은 표본이
    기존 A0 캐시와 같은가. 2) 시드 1로 바꾸면 표본이 달라지는가. 3) A0 meta.json의 행 수·라벨별 수."""
    os.environ["NTL_INPUT"] = str(input_dir("1118"))
    pool_file("1118")
    meta = json.loads((A0_CACHE / "meta.json").read_text())
    yp = np.load(A0_CACHE / "y_pool.npy")
    cnt = np.bincount(yp, minlength=len(LABELS)).tolist()
    say(f"A0 meta.json: 행 {meta['rows']:,} (기대 88,107: {meta['rows'] == 88107}), 라벨별 수가 y_pool과 같은가: {meta['counts'] == cnt}")
    assert meta["rows"] == 88107 and meta["counts"] == cnt
    res = {}
    for seed in (0, 1):
        orig = pool_oof.nb_cell
        patch_seed(seed)
        ngram = pool_oof.nb_cell("FUNCTION_WORDS").split("weight_grid = ")[0]
        pool_oof.nb_cell = orig
        cut = ngram.index("vectorizer = MultiViewVectorizer()")  # 표본 뽑기까지만 실행
        assert ngram[:cut].rstrip().endswith(f'seed={seed})')
        G = pool_oof.run_notebook([pool_oof.nb_cell("import gc, glob"), pool_oof.nb_cell("COMP = locate_competition_dir()"), ngram[:cut]],
                                  {"ngram_pool_per_label": N})
        res[seed] = G["ng_pool"]
        say(f"시드 {seed}: 노트북 셀로 뽑은 표본 {len(G['ng_pool']):,}행, 라벨별 {np.bincount(G['ng_pool'].model.map(L2I), minlength=18).tolist()}")
        pool = G["pool"]
    ok0 = check_aligned(res[0], A0_CACHE, "시드 0 (노트북 셀)")
    # diag가 쓰는 재추출(common.sample_pool, 같은 필터)이 노트북 셀과 같은 표본을 내는가
    mine, _, _ = load_edition("1118", ["text", "model", "match_weight"])
    same_pool = len(mine) == len(pool) and (mine.text.values == pool.text.values).all()
    same = [bool((sample_pool(mine, N, seed=s).text.values == res[s].text.values).all()) for s in (0, 1)]
    say(f"  diag의 재추출: 필터 뒤 풀이 노트북과 같은가 {same_pool}, 표본이 같은가 (시드 0, 1) {same}")
    overlap = len(set(res[0].text) & set(res[1].text))
    say(f"  시드 0과 시드 1 표본의 겹치는 지문 {overlap:,}개 / {len(res[1]):,}행")
    if not (ok0 and same_pool and all(same)):
        sys.exit("check 실패")
    say("check 통과")


def leak_space(train, pool18):
    """leak_check.py 2절과 같은 내용어 TF-IDF(train + 11/18 판 필터 뒤 풀로 어휘를 맞춤)와 train 프롬프트 150개 중심, τ1·τ5.
    메모리를 줄이려고 train 행렬을 묶음으로 나눠 계산합니다(행마다의 계산은 같음)."""
    from sklearn.feature_extraction.text import TfidfVectorizer
    vec = TfidfVectorizer(lowercase=True, stop_words="english", token_pattern=r"[a-z]{3,}", sublinear_tf=True, min_df=2, dtype=np.float32)
    vec.fit(pd.concat([train.text, pool18.text]))
    Xt = vec.transform(train.text)
    pids = np.array(sorted(train.prompt_id.unique()))
    pidx = np.searchsorted(pids, train.prompt_id.values)
    sums = np.zeros((len(pids), Xt.shape[1]), dtype=np.float32)
    for i in range(0, Xt.shape[0], 300):
        np.add.at(sums, pidx[i:i + 300], Xt[i:i + 300].toarray())
    unit = lambda a: a / np.maximum(np.linalg.norm(a, axis=1, keepdims=True), 1e-9)
    C = unit(sums)
    own = []
    for i in range(0, Xt.shape[0], 300):
        Xd = Xt[i:i + 300].toarray()
        own.append(np.einsum("ij,ij->i", Xd, unit(sums[pidx[i:i + 300]] - Xd)))
    own = np.concatenate(own)
    return vec, C, pids, float(np.percentile(own, 1)), float(np.percentile(own, 5))


def cmd_diag(only=None):
    """설계 5장 진단. 군마다 표본을 common.sample_pool로 다시 뽑아(check에서 노트북 셀과 같음을 확인) 캐시와 맞는지 확인한 뒤 셉니다."""
    cols = ["text", "model", "match_weight", "prompt_canon", "flag_kb_proxy_after_ruling", "max_sim_train_prompt", "max_cos_train"]
    pools, info, train = {}, {}, None
    for ed in EDITIONS:
        pools[ed], info[ed], train = load_edition(ed, cols)
        say(f"판 {ed}: 전체 {info[ed]['raw']:,}행 → 라벨 18개 {info[ed]['after_labels']:,}행 → train 중복 제외 {info[ed]['after_dedup']:,}행 "
            f"(빠진 행 {info[ed]['after_labels'] - info[ed]['after_dedup']:,}) | match_weight > 0 행 {(pools[ed].match_weight.fillna(0) > 0).sum():,}")
    say("train 중복 제외로 빠진 행 (라벨별, 11/18 → 11/25):")
    for lab in LABELS:
        a, b = int(info["1118"]["removed_by_label"][lab]), int(info["1125"]["removed_by_label"][lab])
        if a or b:
            say(f"  {lab:24s} {a:5d} → {b:5d}")
    old_text = set(pd.read_parquet(EDITIONS["1118"]["src"], columns=["text"]).text)
    vec, C, pids, tau1, tau5 = leak_space(train, pools["1118"])
    say(f"누수 기준 (leak_check.py와 같은 방식, 어휘는 train + 11/18 판 풀): τ1 = {tau1:.4f} (같은 프롬프트 train 지문의 1% 분위), τ5 = {tau5:.4f}")
    assert abs(tau1 - 0.184) < 0.0005, "τ1이 leak_check.py의 0.184와 다름"
    out = dict(tau1=tau1, tau5=tau5, groups={}, editions={ed: dict(raw=v["raw"], after_labels=v["after_labels"], after_dedup=v["after_dedup"],
                                                                   removed_by_label=v["removed_by_label"].astype(int).to_dict()) for ed, v in info.items()})
    for g, (ed, seed) in GROUPS.items():
        if only and g not in only:
            continue
        s = sample_pool(pools[ed], N, seed=seed)
        cache = A0_CACHE if g == "A0" else OUT / g / "cache_n5000"
        assert check_aligned(s, cache, f"군 {g}"), f"군 {g}: 다시 뽑은 표본이 캐시와 다름"
        meta = json.loads((cache / "meta.json").read_text())
        lab = s.model.values
        canon_empty = s.prompt_canon.isna() | (s.prompt_canon.astype(str).str.strip() == "")
        kb = s.flag_kb_proxy_after_ruling.fillna(False).astype(bool)
        new = ~s.text.isin(old_text)
        nrm = s.text.map(norm)
        X = vec.transform(s.text)
        S = np.asarray(X @ C.T, dtype=np.float32)
        sim, nn = S.max(1), S.argmax(1)
        if g == "A0":  # 기존 leak.npz(leak_check.py가 쓴 것)와 같은 값인가
            old = np.load(A0_CACHE / "leak.npz", allow_pickle=True)
            say(f"  A0 누수 코사인 대 기존 {A0_CACHE.relative_to(ROOT)}/leak.npz: 최대 차이 {np.abs(old['sim'] - sim).max():.2e}, "
                f"τ1 {float(old['tau1']):.4f}")
            leak_dir = link_a0_cache()
        else:
            leak_dir = cache
        np.savez_compressed(leak_dir / "leak.npz", sim=sim, nn_prompt=pids[nn].astype(str), bsim=s.max_sim_train_prompt.values.astype(np.float32),
                            bcos=s.max_cos_train.values.astype(np.float32), tau1=tau1, tau5=tau5, prompt_ids=pids, sim_all=S.astype(np.float16))
        per = {}
        for k, name in enumerate(LABELS):
            m = lab == name
            per[name] = dict(rows=int(m.sum()), new_share=float(new[m].mean()), kb_share=float(kb[m].mean()), canon_empty_share=float(canon_empty[m].mean()),
                             norm_dups=int(m.sum() - nrm[m].nunique()), tau1_share=float((sim[m] >= tau1).mean()), tau5_share=float((sim[m] >= tau5).mean()))
        out["groups"][g] = dict(edition=ed, seed=seed, rows=len(s), new_share=float(new.mean()), kb_share=float(kb.mean()),
                                canon_empty_share=float(canon_empty.mean()), norm_dups=int(len(s) - nrm.nunique()),
                                tau1_share=float((sim >= tau1).mean()), tau5_share=float((sim >= tau5).mean()),
                                drift_auc=meta["drift_auc"], drift_label_dist_mean=meta["drift_label_dist_mean"],
                                drift_label_dist_max=meta["drift_label_dist_max"], n_features=meta["n_features"], nnz_pool=meta["nnz_pool"],
                                match_weight_mean=meta["match_weight_mean"], per_label=per)
        o = out["groups"][g]
        say(f"군 {g} (판 {ed}, 시드 {seed}): 표본 {o['rows']:,}행 | 11/25 판에만 있는 행 비율 {o['new_share']:.4f} | kb 표시 비율 {o['kb_share']:.4f} | "
            f"빈 prompt_canon 비율 {o['canon_empty_share']:.4f} | 정규화 텍스트 중복 {o['norm_dups']}행 | τ1 이상 비율 {o['tau1_share']:.4f} "
            f"(τ5 {o['tau5_share']:.4f}) | train 대 표본 AUC {o['drift_auc']:.3f}, 라벨 평균 거리 {o['drift_label_dist_mean']:.3f} "
            f"(최대 {o['drift_label_dist_max']:.3f}) | 특성 {o['n_features']:,}, match_weight 평균 {o['match_weight_mean']:.3f}")
    say("\n라벨별 (군 A0 / A1 / B0 / B1): 행 수 | 11/25 판에만 있는 행 비율 | kb 표시 비율 | 빈 prompt_canon 비율 | 정규화 중복 | τ1 이상 비율")
    G = out["groups"]
    if only:  # 시험 실행: 일부 군만 (diag.json을 쓰지 않음)
        return
    f = lambda key, fmt: " / ".join(format(G[g]["per_label"][name][key], fmt) for g in GROUPS)
    for name in LABELS:
        say(f"  {name:24s} {f('rows', 'd')} | {f('new_share', '.3f')} | {f('kb_share', '.3f')} | {f('canon_empty_share', '.3f')} | "
            f"{f('norm_dups', 'd')} | {f('tau1_share', '.3f')}")
    inc = {name: G["B0"]["per_label"][name]["tau1_share"] - G["A0"]["per_label"][name]["tau1_share"] for name in LABELS}
    worst = max(inc, key=inc.get)
    out["leak_increase_B0_A0"] = inc
    out["leak_max_increase"] = dict(label=worst, value=inc[worst])
    out["leak_pass"] = bool(inc[worst] <= 0.020)
    say(f"\n누수 조건 (B0 표본의 τ1 이상 비율이 어느 라벨에서도 A0보다 2.0%p 넘게 늘지 않음): 최대 증가 {worst} {inc[worst] * 100:+.2f}%p → "
        f"{'통과' if out['leak_pass'] else '넘음 (A0·B0 누수 통제 fit _lk 필요)'}")
    inc1 = {name: G["B1"]["per_label"][name]["tau1_share"] - G["A1"]["per_label"][name]["tau1_share"] for name in LABELS}
    w1 = max(inc1, key=inc1.get)
    say(f"(참고) B1 − A1 τ1 이상 비율 최대 증가: {w1} {inc1[w1] * 100:+.2f}%p")
    (OUT / "diag.json").write_text(json.dumps(out, indent=1, ensure_ascii=False))
    say(f"저장: {(OUT / 'diag.json').relative_to(ROOT)}")


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    cmd, args = sys.argv[1], sys.argv[2:]
    if cmd == "inputs":
        cmd_inputs()
    elif cmd == "check":
        cmd_check()
    elif cmd == "prepare":
        cmd_prepare(args[0])
    elif cmd == "fit":
        cmd_fit(args[0])
    elif cmd == "fit_lk":
        assert args[0] in ("A0", "B0")
        cmd_fit(args[0], "n5000_bal_lk")
    elif cmd == "diag":
        cmd_diag(args or None)
    elif cmd == "leak_needed":  # run_h3.sh가 씀: 누수 조건을 못 넘으면 yes, 넘으면 no
        print("no" if json.loads((OUT / "diag.json").read_text())["leak_pass"] else "yes")
    else:
        sys.exit(f"알 수 없는 명령 {cmd}")
