"""실험 14-H23 1단계: 주제 군집 (design.md 2장, 2.1 A0, R4). CPU만 씁니다. 대회 지문 원문은 출력하지 않습니다.

H4 Stage 1b 풀 230,950행 재현 (노트북 name_that_llm_v11_H4.ipynb 셀 10 데이터 필터 + 셀 21 deb_stage1_pool()):
  11/18 판 풀 (md5 10d1c13b…) → 라벨 18개 → train 정규화 텍스트 같은 행 제외 → prompt_group 끝 id가 train prompt_id인 행 86개 제외.
  행 순서 = 풀 순서. out/v14/H8/emb/pool_meta.npz(H4 Stage 1b 임베딩 추출 때 행 순서)의 text_md5와 같아야 합니다.
묶음: prompt_canon이 같은 행. prompt_canon == ""(또는 없음)은 행마다 따로 묶음.
묶음 벡터: 묶음 행을 id 순 정렬, 8행 넘으면 default_rng(0)로 8행 비복원 추출 (묶음을 prompt_canon 순으로 돌며).
  MiniLM(all-MiniLM-L6-v2) 앞 128토큰, 마스크 평균 풀링 → L2 정규화 → 묶음 평균 → L2 정규화.
군집: KMeans(64, n_init=4, random_state=0) on 풀 묶음 벡터. K8 = 64 중심을 KMeans(8, n_init=10, random_state=0).
train 프롬프트: 18(17)행 임베딩 평균 → L2 정규화 → 가장 가까운 c64 중심.
풀 탐침 표본: default_rng(0).choice(230,950, 20,000, replace=False) → 풀 순서로 정렬한 id (probe_ids.npy).

사용법 (저장소 루트에서): out/v11/H4/smoke/venv/bin/python -I -W ignore analysis_v14/H23_topic_grl/topic_build.py [prep|all]
  prep: 풀 재현·묶음·표본만 (임베딩 없음, 점검용)
  all : 전부 → out/v14/H23/topic/
"""
import hashlib
import json
import os
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
sys.path.insert(0, str(ROOT / "analysis_corpus"))
sys.path.insert(0, str(ROOT))
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from common import LABELS, norm  # noqa: E402  (고치지 않음)

OUT = ROOT / "out" / "v14" / "H23" / "topic"
POOL_SRC = ROOT / "data" / "open-pool" / "ntl_open_pool.parquet"
POOL_MD5, POOL_ROWS = "10d1c13b5a9f9a8c3c2cf64a1d4508b8", 231_036
S1B_ROWS, S1B_DROP_PID = 230_950, 86
# 설계 2장 "설계 전 확인"의 41,994 / 139,312는 풀 전체 231,036행 기준이었음(S3가 직접 셈). 설계 본문대로 230,950행이면 41,973 / 139,230
# (빠진 86행에만 있는 prompt_canon 21개). S2 확인(2026-12-03): 설계 숫자 41,994는 풀 전체 기준 오기, 230,950행 기준으로 진행.
N_BUNDLES, N_EMPTY_CANON, N_EMBED_POOL = 41_973, 5_926, 139_230
TRAIN_CSV = ROOT / "data" / "name-that-llm" / "train.csv"
H8_META = ROOT / "out" / "v14" / "H8" / "emb" / "pool_meta.npz"
ENC_NAME = "sentence-transformers/all-MiniLM-L6-v2"
MAX_TOK, BATCH, THREADS = 128, 64, 4
MAX_PER_BUNDLE = 8
K64, K8 = 64, 8
N_PROBE = 20_000
W_MIN, W_MAX = 0.545, 3.623
K = len(LABELS)
L2I = {l: i for i, l in enumerate(LABELS)}
FAIL = "### H23 topic 실패"
T0 = time.time()


def say(*a):
    print(f"[{(time.time() - T0) / 60:6.1f}분]", *a, flush=True)


def stop(msg):
    say(f"{FAIL}: {msg}")
    sys.exit(2)


def md5_file(path):
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def md5_arr(a):
    return hashlib.md5(np.ascontiguousarray(a).tobytes()).hexdigest()


def load_train():
    tr = pd.read_csv(TRAIN_CSV)
    tr["text"] = tr["text"].astype(str)
    return tr


def load_s1b_pool(train, check_h8=True):
    """H4 Stage 1b 풀 230,950행 (풀 순서). 열: id, text, model, prompt_group, prompt_canon, y, bundle."""
    got = md5_file(POOL_SRC)
    if got != POOL_MD5:
        stop(f"풀 md5 {got} (기대 {POOL_MD5})")
    raw = pd.read_parquet(POOL_SRC, columns=["id", "text", "model", "prompt_group", "prompt_canon"])
    if len(raw) != POOL_ROWS:
        stop(f"풀 행 {len(raw)} (기대 {POOL_ROWS})")
    pool = raw[raw.model.isin(LABELS)].reset_index(drop=True)
    n18 = len(pool)
    pool = pool[~pool.text.map(norm).isin(set(train.text.map(norm)))].reset_index(drop=True)
    n_dup = n18 - len(pool)
    tail = pool.prompt_group.fillna("").astype(str).str.split(":").str[-1]
    drop = tail.isin(set(train.prompt_id.astype(str))).values
    pool = pool[~drop].reset_index(drop=True)
    say(f"H4 Stage 1b 풀: {POOL_SRC.relative_to(ROOT)} (md5 {got}) {len(raw):,}행 → 라벨 18개 {n18:,} → train 정규화 중복 {n_dup:,}행 제외 → "
        f"prompt_group 끝 id가 train prompt_id인 행 {int(drop.sum())}개 제외 → {len(pool):,}행 (기대 {S1B_ROWS:,}, {S1B_DROP_PID}개)")
    if len(pool) != S1B_ROWS or int(drop.sum()) != S1B_DROP_PID:
        stop(f"풀 행 수 {len(pool)} / 제외 {int(drop.sum())}가 H4와 다름")
    pool["id"] = pool["id"].astype(str)
    if not pool["id"].is_unique:
        stop("풀 id가 유일하지 않음")
    pool["y"] = pool.model.map(L2I).astype(np.int64)
    counts = np.bincount(pool.y.values, minlength=K)
    w = (len(pool) / (counts > 0).sum() / np.maximum(counts, 1))[pool.y.values]
    say(f"라벨 균형 가중치: 최소 {w.min():.3f} / 최대 {w.max():.3f} (H4 {W_MIN} / {W_MAX})")
    if abs(w.min() - W_MIN) > 5e-4 or abs(w.max() - W_MAX) > 5e-4:
        stop("가중치 최소/최대가 H4와 다름")
    if check_h8 and H8_META.exists():
        meta = np.load(H8_META, allow_pickle=False)
        tm = np.array([hashlib.md5(t.encode("utf-8")).hexdigest() for t in pool.text.values])
        same_md5 = bool((meta["text_md5"] == tm).all())
        same_y = bool((meta["y"].astype(np.int64) == pool.y.values).all())
        same_pg = bool((meta["prompt_group"] == pool.prompt_group.fillna("").astype(str).values).all())
        say(f"H8 pool_meta와 행 순서 대조: text_md5 같음 {same_md5}, 라벨 같음 {same_y}, prompt_group 같음 {same_pg}")
        if not (same_md5 and same_y):
            stop("H8 pool_meta(H4 Stage 1b 행 순서)와 다름")
    pc = pool.prompt_canon.fillna("").astype(str)
    n_empty = int((pc == "").sum())
    pool["bundle"] = np.where(pc == "", "row:" + pool["id"], "pc:" + pc)
    nb = pool.bundle.nunique()
    say(f"묶음: prompt_canon 빈 행 {n_empty:,} (설계 {N_EMPTY_CANON:,}) | 묶음 {nb:,} (설계 {N_BUNDLES:,})")
    if nb != N_BUNDLES or n_empty != N_EMPTY_CANON:
        stop(f"묶음 수 {nb} / 빈 prompt_canon {n_empty}가 설계와 다름")
    pool["prompt_canon"] = pc
    return pool


def bundle_rows(pool):
    """묶음 순서(bundle 정렬)와 묶음마다 임베딩할 풀 행 번호(풀 순서 위치). rng는 prompt_canon 순으로 돌며 8행 넘는 묶음에서만 씀."""
    rng = np.random.default_rng(0)
    order = np.lexsort((pool["id"].values, pool["bundle"].values))  # 묶음 → 묶음 안 id 순
    b_sorted = pool["bundle"].values[order]
    starts = np.flatnonzero(np.r_[True, b_sorted[1:] != b_sorted[:-1]])
    ends = np.r_[starts[1:], len(order)]
    names = b_sorted[starts]
    # prompt_canon 순 = "pc:<canon>" 묶음들의 정렬 순서 ("pc:"가 "row:"보다 앞이라 bundle 정렬 순서와 같음. 빈 canon 묶음은 1행이라 rng를 안 씀)
    chosen = []
    n_big = 0
    for s, e in zip(starts, ends):
        rows = order[s:e]
        if len(rows) > MAX_PER_BUNDLE:
            n_big += 1
            pick = rng.choice(len(rows), MAX_PER_BUNDLE, replace=False)
            rows = rows[np.sort(pick)]
        chosen.append(rows)
    n_emb = sum(len(r) for r in chosen)
    sizes = ends - starts
    say(f"묶음 {len(names):,}개 | 8행 넘는 묶음 {n_big:,} | 묶음 크기 최소 {sizes.min()} / 중앙 {int(np.median(sizes))} / 최대 {sizes.max()} | "
        f"임베딩할 풀 행 {n_emb:,} (설계 {N_EMBED_POOL:,})")
    if n_emb != N_EMBED_POOL:
        stop(f"임베딩할 풀 행 {n_emb}가 설계 {N_EMBED_POOL}와 다름")
    return names, chosen


def probe_sample(pool):
    rng = np.random.default_rng(0)
    idx = np.sort(rng.choice(len(pool), N_PROBE, replace=False))
    ids = pool["id"].values[idx].astype(str)
    say(f"풀 탐침 표본 {len(ids):,}행 (default_rng(0), 풀 순서) | 라벨별 최소 {np.bincount(pool.y.values[idx], minlength=K).min()} | "
        f"묶음 {len(set(pool.bundle.values[idx]))}개")
    return idx, ids


class Encoder:
    def __init__(self):
        import torch
        from transformers import AutoModel, AutoTokenizer
        torch.set_num_threads(THREADS)
        self.torch = torch
        self.tok = AutoTokenizer.from_pretrained(ENC_NAME, local_files_only=True)
        self.model = AutoModel.from_pretrained(ENC_NAME, local_files_only=True).float().eval()
        snap = Path(getattr(self.model.config, "_name_or_path", ""))
        self.commit = None
        hub = Path.home() / ".cache/huggingface/hub/models--sentence-transformers--all-MiniLM-L6-v2"
        ref = hub / "refs" / "main"
        if ref.exists():
            self.commit = ref.read_text().strip()
        say(f"인코더 {ENC_NAME} | HF commit {self.commit} | torch {torch.__version__} 스레드 {torch.get_num_threads()} | {snap}")

    def encode(self, texts, tag):
        torch = self.torch
        texts = list(texts)
        enc = self.tok(texts, truncation=True, max_length=MAX_TOK)["input_ids"]
        lens = np.array([len(e) for e in enc])
        order = np.argsort(-lens, kind="stable")  # 길이순 배치(패딩 줄임). 마스크 평균이라 값은 배치 구성과 무관(반올림 차이만)
        out = np.zeros((len(texts), self.model.config.hidden_size), dtype=np.float32)
        pad = self.tok.pad_token_id
        t0, last = time.time(), time.time()
        with torch.inference_mode():
            for bi in range(0, len(order), BATCH):
                idx = order[bi:bi + BATCH]
                w = int(lens[idx].max())
                ids = torch.full((len(idx), w), pad, dtype=torch.long)
                mask = torch.zeros((len(idx), w), dtype=torch.long)
                for r, i in enumerate(idx):
                    ids[r, :lens[i]] = torch.tensor(enc[i])
                    mask[r, :lens[i]] = 1
                h = self.model(input_ids=ids, attention_mask=mask).last_hidden_state
                m = mask.unsqueeze(-1).float()
                z = (h * m).sum(1) / m.sum(1).clamp(min=1e-9)
                z = torch.nn.functional.normalize(z, p=2, dim=1)
                out[idx] = z.numpy()
                if time.time() - last > 300:
                    done = bi + len(idx)
                    say(f"  {tag}: {done:,}/{len(texts):,} ({done / (time.time() - t0):.1f}행/초)")
                    last = time.time()
        say(f"  {tag}: {len(texts):,}행 {(time.time() - t0) / 60:.1f}분 ({len(texts) / max(1e-9, time.time() - t0):.1f}행/초)")
        return out


def l2n(x):
    return x / np.linalg.norm(x, axis=1, keepdims=True).clip(1e-12)


def nearest(x, cents):
    d = (x * x).sum(1)[:, None] - 2 * x @ cents.T + (cents * cents).sum(1)[None, :]
    return d.argmin(1)


def fit_kmeans(bvec):
    from sklearn.cluster import KMeans
    km64 = KMeans(n_clusters=K64, n_init=4, random_state=0).fit(bvec)
    c64 = km64.labels_.astype(np.int64)
    cent64 = km64.cluster_centers_.astype(np.float64)
    km8 = KMeans(n_clusters=K8, n_init=10, random_state=0).fit(cent64)
    map8 = km8.labels_.astype(np.int64)
    return c64, cent64, map8, km8.cluster_centers_


def a0(pool, train, tr_emb, c64_pool_rows, c64_bundle, names, cent64, map8, tr_c64_prompt, tr_c8_prompt):
    from sklearn.metrics import normalized_mutual_info_score as nmi
    say("== A0 군집 점검 (기록만) ==")
    rows_per = np.bincount(c64_pool_rows, minlength=K64)
    bund_per = np.bincount(c64_bundle, minlength=K64)
    say(f"A0-a 풀 행/c64: 최소 {rows_per.min():,} / 중앙 {int(np.median(rows_per)):,} / 최대 {rows_per.max():,} | "
        f"묶음/c64: 최소 {bund_per.min():,} / 중앙 {int(np.median(bund_per)):,} / 최대 {bund_per.max():,}")
    r8 = np.bincount(map8[c64_pool_rows], minlength=K8)
    say(f"A0-a 풀 행/c8: {r8.tolist()} | c8별 c64 수: {np.bincount(map8, minlength=K8).tolist()}")
    say(f"A0-a train 프롬프트 150개가 들어간 c64 수: {len(set(tr_c64_prompt.tolist()))} | "
        f"train 프롬프트 c8 분포: {np.bincount(tr_c8_prompt, minlength=K8).tolist()}")
    # A0-b
    c64_row = nearest(tr_emb.astype(np.float64), cent64)
    pid = train.prompt_id.astype(str).values
    pmap = dict(zip(sorted(set(pid)), range(len(set(pid)))))
    tr_c64_of_row = tr_c64_prompt[np.array([pmap[p] for p in pid])]
    same = float((c64_row == tr_c64_of_row).mean())
    n_model = nmi(c64_row, train.model.values)
    n_pid = nmi(c64_row, pid)
    say(f"A0-b train 행 단위 c64_row: 자기 프롬프트 c64와 같은 비율 {same:.4f} | NMI(c64_row, model) {n_model:.4f} vs NMI(c64_row, prompt_id) {n_pid:.4f}")
    # A0-c
    n_lab = nmi(c64_pool_rows, pool.y.values)
    say(f"A0-c 풀 NMI(c64, 라벨) {n_lab:.4f}")
    tab = np.zeros((K, K64), dtype=np.int64)
    np.add.at(tab, (pool.y.values, c64_pool_rows), 1)
    share = tab / tab.sum(1, keepdims=True)
    for l in range(K):
        j = int(share[l].argmax())
        say(f"  A0-c {LABELS[l]:<24} 행 {tab[l].sum():>6,} | 가장 큰 c64 {j:>2} 몫 {share[l, j]:.4f}")
    return dict(a0a=dict(rows_min=int(rows_per.min()), rows_med=float(np.median(rows_per)), rows_max=int(rows_per.max()),
                         bund_min=int(bund_per.min()), bund_med=float(np.median(bund_per)), bund_max=int(bund_per.max()),
                         train_c64_used=len(set(tr_c64_prompt.tolist())), train_c8=np.bincount(tr_c8_prompt, minlength=K8).tolist()),
                a0b=dict(same_prompt_c64=same, nmi_model=n_model, nmi_prompt=n_pid),
                a0c=dict(nmi_label=n_lab, top_share={LABELS[l]: float(share[l].max()) for l in range(K)}))


def main():
    mode = sys.argv[1] if len(sys.argv) > 1 else "all"
    assert mode in ("prep", "all"), mode
    say(f"== H23 topic_build ({mode}) 시작 ==")
    train = load_train()
    say(f"train {len(train):,}행, 프롬프트 {train.prompt_id.nunique()}개")
    pool = load_s1b_pool(train)
    names, chosen = bundle_rows(pool)
    probe_idx, probe_ids = probe_sample(pool)
    if mode == "prep":
        say("== H23 topic_build prep 끝 ==")
        return
    OUT.mkdir(parents=True, exist_ok=True)
    enc = Encoder()
    # 1) train 2,699행
    tr_emb = enc.encode(train.text.values, "train")
    np.save(OUT / "train_emb_minilm.npy", tr_emb)
    # 2) 풀 행 (묶음 순서대로 이어 붙인 행)
    flat = np.concatenate(chosen)
    seg = np.r_[0, np.cumsum([len(r) for r in chosen])]
    pe = enc.encode(pool.text.values[flat], "pool")
    # R4 일부: 앞 1,000행을 한 번 더 임베딩해 같은 값인지 (결정성)
    re_n = 1000
    pe2 = enc.encode(pool.text.values[flat[:re_n]], "pool-재현")
    det_max = float(np.abs(pe2 - pe[:re_n]).max())
    say(f"R4 임베딩 결정성: 앞 {re_n}행 다시 계산 최대 차이 {det_max:.3e} (배치 구성이 달라 반올림 차이만 허용)")
    np.save(OUT / "pool_emb_minilm_rows.npy", pe)
    np.save(OUT / "pool_emb_minilm_rowidx.npy", flat.astype(np.int64))
    bvec = l2n(np.add.reduceat(pe.astype(np.float64), seg[:-1], axis=0) / np.diff(seg)[:, None])
    np.save(OUT / "bundle_vec.npy", bvec.astype(np.float32))
    # 3) 군집 (float32로 저장한 bundle_vec 그대로 fit → 파일에서 다시 만들면 같음)
    bv = np.load(OUT / "bundle_vec.npy").astype(np.float64)
    c64_b, cent64, map8, cent8 = fit_kmeans(bv)
    c64_b2, cent64_2, map8_2, _ = fit_kmeans(np.load(OUT / "bundle_vec.npy").astype(np.float64))
    r4_same = md5_arr(c64_b) == md5_arr(c64_b2) and md5_arr(map8) == md5_arr(map8_2)
    say(f"R4 군집 재현: c64 md5 {md5_arr(c64_b)} / 다시 {md5_arr(c64_b2)} | c8 map md5 {md5_arr(map8)} / 다시 {md5_arr(map8_2)} → 같음 {r4_same}")
    if not r4_same:
        stop("R4 같은 입력으로 다시 만든 군집이 다름")
    np.save(OUT / "centroids64.npy", cent64.astype(np.float32))
    np.save(OUT / "centroids8.npy", cent8.astype(np.float32))
    b2c = dict(zip(names, c64_b))
    pool_c64 = pool.bundle.map(b2c).values
    if pd.isna(pool_c64).any():
        stop("c64 없는 풀 행")
    pool_c64 = pool_c64.astype(np.int64)
    pool_c8 = map8[pool_c64]
    say(f"R4 풀 230,950행 모두 c64 있음: {len(pool_c64) == S1B_ROWS} | 묶음 {len(names):,}")
    pt = pd.DataFrame({"id": pool["id"].values, "bundle": pool.bundle.values, "c64": pool_c64, "c8": pool_c8})
    pt.to_parquet(OUT / "pool_topic.parquet", index=False)
    # 4) train 프롬프트
    pids = sorted(train.prompt_id.astype(str).unique())
    pidx = train.prompt_id.astype(str).map(dict(zip(pids, range(len(pids))))).values
    pvec = np.zeros((len(pids), tr_emb.shape[1]))
    np.add.at(pvec, pidx, tr_emb.astype(np.float64))
    pvec = l2n(pvec / np.bincount(pidx)[:, None])
    tr_c64_prompt = nearest(pvec, cent64)
    tr_c8_prompt = map8[tr_c64_prompt]
    tt = pd.DataFrame({"id": train["id"].values, "prompt_id": train.prompt_id.values,
                       "c64": tr_c64_prompt[pidx], "c8": tr_c8_prompt[pidx]})
    tt.to_csv(OUT / "train_topic.csv", index=False)
    # 5) 탐침 표본
    np.save(OUT / "probe_ids.npy", probe_ids.astype("U"))
    # 6) A0
    a0res = a0(pool, train, tr_emb, pool_c64, c64_b, names, cent64, map8, tr_c64_prompt, tr_c8_prompt)
    man = dict(encoder=ENC_NAME, encoder_commit=enc.commit, max_tokens=MAX_TOK, batch=BATCH, threads=THREADS,
               pool_src_md5=POOL_MD5, pool_rows=int(len(pool)), bundles=int(len(names)), empty_canon=int((pool.prompt_canon == "").sum()),
               embedded_pool_rows=int(len(flat)), probe_rows=int(len(probe_ids)), k64=K64, k8=K8,
               c64_bundle_md5=md5_arr(c64_b), c8_map_md5=md5_arr(map8), emb_det_maxdiff=det_max,
               files={f: md5_file(OUT / f) for f in ["pool_topic.parquet", "train_topic.csv", "centroids64.npy", "centroids8.npy",
                                                     "train_emb_minilm.npy", "bundle_vec.npy", "probe_ids.npy"]},
               a0=a0res)
    (OUT / "topic_manifest.json").write_text(json.dumps(man, ensure_ascii=False, indent=1))
    for f, h in man["files"].items():
        say(f"  저장 {OUT.relative_to(ROOT)}/{f} md5 {h}")
    say("== H23 topic_build 끝 ==")


if __name__ == "__main__":
    main()
