"""실험 14-H23 P0a (design.md 3장: A1·A2·A3·참고 탐침·R7). CPU만 씁니다. 대회 지문 원문은 출력하지 않습니다.

입력: out/v14/H23/topic/ (topic_build.py), out/v11/H4/ntl_deb_v11h4_oof.npz (H4 OOF 로짓),
      out/v14/H8/emb/train_logits.npy · train_emb.npy · train_ids.npy (H4 Stage 1b, 읽기만).
출력: analysis_v14/H23_topic_grl/logs/p0a_eval.log (expq 로그), out/v14/H23/p0a.json

A1 탐침: X = 로짓 − 행 평균 → 학습 fold 평균·표준편차로 표준화 → LogisticRegression(C=1.0, max_iter=5000), GroupKFold(5) 그룹 = prompt_id.
  목표 = train 행의 K8 (그 프롬프트의 c8). 정확도 = 5 fold 평가 행 전체의 정답 비율.
  우연 수준 = max(① fold마다 학습 fold 최빈 K8을 답으로 쓴 정확도, ② 프롬프트 → K8 대응을 150프롬프트 사이에서 섞은 순열 200회
  (default_rng(0))의 같은 탐침 정확도 평균).
A2: 풀 230,950행, GroupKFold(5) 그룹 = 묶음. 학습 fold 군집별 라벨 수(+1 평활)로 p(l|c64), 예측 = argmax_l p(l|c)/p(l)
  (p(l) = 학습 fold 라벨 비율). 5 fold 평가 예측을 모아 18라벨 BA.
A3: u_c[l] = log q(l|c) − log q(l) (q = 풀 전체 라벨 수 +1 평활, q(l)도 +1 평활). T = 행 평균 피어슨 corr(로짓_i − 행 평균, u_c(i)) (18라벨 위).
  귀무: 프롬프트 → c64 대응을 섞은 순열 1,000회 (default_rng(0)). 한쪽 p = (1 + #{T_null ≥ T}) / 1001.
  (u_c에서 라벨 평균을 빼는지와 무관: 피어슨 상관은 상수 이동에 불변.)
사용법: .venv/bin/python -I -W ignore analysis_v14/H23_topic_grl/p0a_eval.py
"""
import json
import sys
import time
import warnings
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
sys.path.insert(0, str(ROOT / "analysis_corpus"))
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(HERE))
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from joblib import Parallel, delayed  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.metrics import balanced_accuracy_score  # noqa: E402
from sklearn.model_selection import GroupKFold  # noqa: E402

from common import LABELS  # noqa: E402
import topic_build as tb  # noqa: E402  (같은 폴더, 풀 재현 함수)

warnings.filterwarnings("ignore")
TOPIC = ROOT / "out" / "v14" / "H23" / "topic"
H4_OOF = ROOT / "out" / "v11" / "H4" / "ntl_deb_v11h4_oof.npz"
H8 = ROOT / "out" / "v14" / "H8" / "emb"
OUT_JSON = ROOT / "out" / "v14" / "H23" / "p0a.json"
K = len(LABELS)
N_PERM_A1, N_PERM_A3 = 200, 1000
N_JOBS = 2
FAIL = "### H23 P0a 실패"
T0 = time.time()


def say(*a):
    print(f"[{(time.time() - T0) / 60:6.1f}분]", *a, flush=True)


def stop(msg):
    say(f"{FAIL}: {msg}")
    sys.exit(2)


def center(X):
    return X - X.mean(1, keepdims=True)


def probe_acc(X, target, folds):
    """X는 이미 행 평균을 뺀(또는 그대로 쓰는) 특징. fold마다 학습 fold로 표준화 후 LR. 반환: 정확도, 예측."""
    pred = np.full(len(target), -1)
    for a, b in folds:
        mu, sd = X[a].mean(0), X[a].std(0)
        sd[sd < 1e-12] = 1.0
        if len(np.unique(target[a])) < 2:
            pred[b] = target[a][0]
            continue
        lr = LogisticRegression(C=1.0, max_iter=5000).fit((X[a] - mu) / sd, target[a])
        pred[b] = lr.predict((X[b] - mu) / sd)
    return float((pred == target).mean()), pred


def _perm_acc(X, target, folds):
    return probe_acc(X, target, folds)[0]


def majority_acc(target, folds):
    hit = 0
    for a, b in folds:
        vals, cnt = np.unique(target[a], return_counts=True)
        hit += int((target[b] == vals[cnt.argmax()]).sum())
    return hit / len(target)


def probe_with_chance(name, X, prompt_target, row_pidx, folds, n_perm, rng_seed=0, log_every=50):
    """prompt_target: 프롬프트(150)별 목표, row_pidx: 행 → 프롬프트 번호. 순열은 프롬프트 사이에서 섞음."""
    target = prompt_target[row_pidx]
    acc, _ = probe_acc(X, target, folds)
    maj = majority_acc(target, folds)
    rng = np.random.default_rng(rng_seed)
    perms = [prompt_target[rng.permutation(len(prompt_target))] for _ in range(n_perm)]  # 순열은 차례로 미리 뽑음(결정적)
    t0 = time.time()
    perm_accs = Parallel(n_jobs=N_JOBS)(delayed(_perm_acc)(X, pt[row_pidx], folds) for pt in perms)
    say(f"  {name}: 순열 {n_perm}회 {(time.time() - t0) / 60:.1f}분 ({N_JOBS}프로세스)")
    perm_mean = float(np.mean(perm_accs)) if perm_accs else float("nan")
    chance = max(maj, perm_mean) if perm_accs else maj
    ratio = acc / chance
    say(f"{name}: 탐침 정확도 {acc:.4f} | 우연 ① 최빈 {maj:.4f} ② 순열 {n_perm}회 평균 {perm_mean:.4f} (표준편차 {np.std(perm_accs) if perm_accs else float('nan'):.4f}, "
        f"최대 {max(perm_accs) if perm_accs else float('nan'):.4f}) → 우연 수준 {chance:.4f} | 비율 {ratio:.3f}")
    return dict(acc=acc, maj=maj, perm_mean=perm_mean, perm_sd=float(np.std(perm_accs)) if perm_accs else None,
                perm_max=float(max(perm_accs)) if perm_accs else None, chance=chance, ratio=ratio)


def a3_stat(L, u, c_row):
    Lc = center(L.astype(np.float64))
    U = u[c_row]
    Uc = U - U.mean(1, keepdims=True)
    num = (Lc * Uc).sum(1)
    den = np.sqrt((Lc * Lc).sum(1) * (Uc * Uc).sum(1)).clip(1e-12)
    return float((num / den).mean())


def a3(name, L, u, prompt_c64, row_pidx):
    T = a3_stat(L, u, prompt_c64[row_pidx])
    rng = np.random.default_rng(0)
    null = np.array([a3_stat(L, u, prompt_c64[rng.permutation(len(prompt_c64))][row_pidx]) for _ in range(N_PERM_A3)])
    z = (T - null.mean()) / null.std()
    p = (1 + int((null >= T).sum())) / (N_PERM_A3 + 1)
    say(f"A3 {name}: T {T:.5f} | 귀무 평균 {null.mean():.5f} 표준편차 {null.std():.5f} | z {z:.2f} | 한쪽 p {p:.4f}")
    return dict(T=T, null_mean=float(null.mean()), null_sd=float(null.std()), z=float(z), p=p)


def main():
    say("== H23 P0a 시작 ==")
    train = tb.load_train()
    tt = pd.read_csv(TOPIC / "train_topic.csv")
    if not (tt["id"].astype(str).values == train["id"].astype(str).values).all():
        stop("train_topic.csv 순서가 train과 다름")
    z = np.load(H4_OOF)
    if not (z["ids"] == train["id"].astype(str).values).all():
        stop("H4 OOF 순서가 train과 다름")
    oof = z["oof"].astype(np.float64)
    y = train.model.map(tb.L2I).values
    pids = sorted(train.prompt_id.astype(str).unique())
    row_pidx = train.prompt_id.astype(str).map(dict(zip(pids, range(len(pids))))).values
    p_c8 = np.zeros(len(pids), dtype=np.int64)
    p_c64 = np.zeros(len(pids), dtype=np.int64)
    p_c8[row_pidx] = tt.c8.values
    p_c64[row_pidx] = tt.c64.values
    if not ((p_c8[row_pidx] == tt.c8.values).all() and (p_c64[row_pidx] == tt.c64.values).all()):
        stop("프롬프트 안에서 군집이 다름")
    folds = list(GroupKFold(5).split(oof, groups=row_pidx))
    say(f"train {len(train):,}행, 프롬프트 {len(pids)} | GroupKFold(5) 평가 fold 프롬프트 수 {[len(set(row_pidx[b])) for _, b in folds]}")
    say(f"train 프롬프트 K8 분포 {np.bincount(p_c8, minlength=8).tolist()} | 들어간 c64 수 {len(set(p_c64.tolist()))}")
    res = {}

    # ---- A1 (판정)
    say("== A1 주제 탐침: H4 OOF 로짓 → K8 ==")
    res["A1"] = probe_with_chance("A1 H4 OOF 로짓 → K8", center(oof), p_c8, row_pidx, folds, N_PERM_A1)
    # ---- R7
    onehot = np.eye(K)[y]
    res["R7"] = probe_with_chance("R7 라벨 원핫 → K8", onehot, p_c8, row_pidx, folds, N_PERM_A1)
    r7_ok = res["R7"]["acc"] <= 1.2 * res["R7"]["chance"]
    say(f"R7 라벨 원핫 탐침 ≤ 1.2 × 우연: {r7_ok} ({res['R7']['acc']:.4f} vs {1.2 * res['R7']['chance']:.4f})")
    res["R7"]["ok"] = bool(r7_ok)

    # ---- 참고 탐침
    say("== 참고 탐침 (판정 안 함) ==")
    pm = np.zeros((len(pids), K))
    np.add.at(pm, row_pidx, oof)
    pm /= np.bincount(row_pidx)[:, None]
    pfolds = list(GroupKFold(5).split(pm, groups=np.arange(len(pids))))
    res["ref_a"] = probe_with_chance("(a) 프롬프트 평균 H4 OOF 로짓(150행) → K8", center(pm), p_c8, np.arange(len(pids)), pfolds, N_PERM_A1)
    tid = np.load(H8 / "train_ids.npy").astype(str)
    if not (tid == train["id"].astype(str).values).all():
        stop("H8 train_ids 순서가 train과 다름")
    s1b_logits = np.load(H8 / "train_logits.npy").astype(np.float64)
    s1b_emb = np.load(H8 / "train_emb.npy").astype(np.float64)
    res["ref_b"] = probe_with_chance("(b) H4 Stage 1b train 로짓 → K8", center(s1b_logits), p_c8, row_pidx, folds, N_PERM_A1)
    res["ref_c"] = probe_with_chance("(c) H4 Stage 1b train 임베딩 1024차원 → K8", s1b_emb, p_c8, row_pidx, folds, N_PERM_A1, log_every=20)
    res["ref_d"] = probe_with_chance("(d) H4 OOF 로짓 → K64", center(oof), p_c64, row_pidx, folds, N_PERM_A1)

    # ---- A2 (판정)
    say("== A2 풀 주제 → 라벨 ==")
    pool = tb.load_s1b_pool(train, check_h8=False)
    pt = pd.read_parquet(TOPIC / "pool_topic.parquet")
    if not ((pt["id"].astype(str).values == pool["id"].values).all() and (pt.bundle.values == pool.bundle.values).all()):
        stop("pool_topic.parquet 순서·묶음이 풀과 다름")
    c = pt.c64.values.astype(np.int64)
    yl = pool.y.values
    if len(c) != tb.S1B_ROWS:
        stop("풀 행 수 다름")
    bcodes = pd.factorize(pool.bundle.values)[0]
    pred = np.full(len(c), -1)
    fold_ba = []
    for a, b in GroupKFold(5).split(c, groups=bcodes):
        tab = np.ones((tb.K64, K))
        np.add.at(tab, (c[a], yl[a]), 1)
        p_lc = tab / tab.sum(1, keepdims=True)
        p_l = np.bincount(yl[a], minlength=K) / len(a)
        score = p_lc / p_l[None, :]
        pred[b] = score[c[b]].argmax(1)
        fold_ba.append(balanced_accuracy_score(yl[b], pred[b]))
    a2 = float(balanced_accuracy_score(yl, pred))
    say(f"A2 풀 주제(c64) → 라벨 BA {a2:.4f} (fold별 {[round(v, 4) for v in fold_ba]}) | 우연 {1 / K:.4f} | 문턱 1.5/18 = {1.5 / K:.4f}")
    # 참고: c8로도
    pred8 = np.full(len(c), -1)
    c8 = pt.c8.values.astype(np.int64)
    for a, b in GroupKFold(5).split(c, groups=bcodes):
        tab = np.ones((8, K))
        np.add.at(tab, (c8[a], yl[a]), 1)
        score = (tab / tab.sum(1, keepdims=True)) / (np.bincount(yl[a], minlength=K) / len(a))[None, :]
        pred8[b] = score[c8[b]].argmax(1)
    a2_8 = float(balanced_accuracy_score(yl, pred8))
    say(f"참고: 풀 주제(c8) → 라벨 BA {a2_8:.4f}")
    res["A2"] = dict(ba=a2, fold_ba=[float(v) for v in fold_ba], ba_c8=a2_8)

    # ---- A3 (참고)
    say("== A3 지름길 통계 T (참고) ==")
    tab = np.ones((tb.K64, K))
    np.add.at(tab, (c, yl), 1)
    q_lc = tab / tab.sum(1, keepdims=True)
    ql = np.bincount(yl, minlength=K) + 1.0
    ql /= ql.sum()
    u = np.log(q_lc) - np.log(ql)[None, :]
    res["A3_oof"] = a3("H4 OOF 로짓", oof, u, p_c64, row_pidx)
    res["A3_s1b"] = a3("H4 Stage 1b train 로짓", s1b_logits, u, p_c64, row_pidx)

    # ---- 판정
    p1 = res["A1"]["acc"] >= 1.5 * res["A1"]["chance"]
    p2 = res["A2"]["ba"] >= 1.5 / K
    res["P0a-1"], res["P0a-2"] = bool(p1), bool(p2)
    OUT_JSON.write_text(json.dumps(res, ensure_ascii=False, indent=1))
    say(f"저장 {OUT_JSON.relative_to(ROOT)}")
    say(f"P0a-1: A1 탐침 정확도 {res['A1']['acc']:.4f} ≥ 1.5 × 우연 수준 {res['A1']['chance']:.4f} = {1.5 * res['A1']['chance']:.4f} "
        f"(비율 {res['A1']['ratio']:.3f}) → {'참' if p1 else '거짓'}")
    say(f"P0a-2: A2 풀 주제 → 라벨 BA {res['A2']['ba']:.4f} ≥ 0.0833 → {'참' if p2 else '거짓'}")
    print(f"P0a {'참' if (p1 and p2) else '거짓'} (P0a-1 {res['A1']['acc']:.4f} / 우연 {res['A1']['chance']:.4f} = {res['A1']['ratio']:.3f}, "
          f"P0a-2 BA {res['A2']['ba']:.4f})", flush=True)
    say("== H23 P0a 끝 ==")


if __name__ == "__main__":
    main()
