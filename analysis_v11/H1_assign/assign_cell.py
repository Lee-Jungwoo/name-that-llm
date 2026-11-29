# v11-H1: 묶음 안 라벨 중복 없는 할당 (analysis_v11/H1_assign/design.md 3장)
# 이 셀의 함수는 analysis_v11/H1_assign/common.py가 그대로 읽어 시뮬레이션에도 씁니다(같은 코드).
from scipy.optimize import linear_sum_assignment
from scipy.special import logsumexp

ASSIGN_VARIANTS = ("V1", "V2", "V3", "V4", "V5", "V6")


def hungarian_capped(lp, cap):
    """라벨마다 정원 cap. 비용 열을 cap번 반복한 직사각 Hungarian(log p 합 최대). 행 수 <= 18 * cap이면 모든 행이 할당됩니다."""
    k = lp.shape[1]
    rows, cols = linear_sum_assignment(-np.tile(lp, (1, cap)))
    pred = lp.argmax(1)
    pred[rows] = cols % k
    return pred


def capped_sinkhorn(lp, cap, n_iter):
    """묶음 안 상한 Sinkhorn(log 영역): 행 정규화(합 1)와, 열 합이 cap을 넘는 열만 cap으로 줄이기를 n_iter번 번갈아 합니다."""
    logp = lp - logsumexp(lp, axis=1, keepdims=True)
    for _ in range(n_iter):
        logp = logp - logsumexp(logp, axis=1, keepdims=True)
        logp = logp - np.maximum(logsumexp(logp, axis=0, keepdims=True) - np.log(cap), 0.0)
    return logp - logsumexp(logp, axis=1, keepdims=True)


def cluster_mean_distance(texts, groups):
    """묶음마다 지문 쌍의 평균 코사인 거리(topic_clusters와 같은 TF-IDF). groups는 행 번호 배열의 목록."""
    X = TfidfVectorizer(stop_words="english", sublinear_tf=True, dtype=np.float32).fit_transform(texts)
    out = []
    for g in groups:
        S = (X[g] @ X[g].T).toarray()
        n = len(g)
        out.append(1.0 - (S.sum() - np.trace(S)) / (n * (n - 1)))
    return np.array(out)


def mark_choice(lp, pred):
    """argmax가 pred가 되게 표시: 행 최댓값을 0으로 옮긴 뒤 고른 칸만 1로 둡니다."""
    z = lp - lp.max(1, keepdims=True)
    z[np.arange(len(z)), pred] = 1.0
    return z


def assign_by_cluster(base_lp, raw_lp, clusters, texts, cfg):
    """base_lp = 중심화·Sinkhorn 뒤 점수, raw_lp = 그 전 점수(게이트 뒤). 반환: (새 점수, 정보). 할당하지 않은 행은 base_lp 그대로."""
    variant = cfg["assign_variant"]
    assert variant in ASSIGN_VARIANTS, variant
    out = base_lp.copy()
    k = base_lp.shape[1]
    clusters = np.asarray(clusters)
    groups = [np.where(clusters == c)[0] for c in np.unique(clusters)] if len(clusters) else []
    groups = [g for g in groups if len(g) >= cfg["assign_min_size"]]
    info = dict(n_groups=len(groups), n_assigned_groups=0, n_assigned_rows=0)
    if variant == "V3" and groups:
        groups = [g for g in groups if cfg["assign_v3_min_size"] <= len(g) <= cfg["assign_v3_max_size"]]
        if groups:
            dist = cluster_mean_distance(texts, groups)
            groups = [g for g, d in zip(groups, dist) if d <= cfg["assign_v3_max_dist"]]
    src = raw_lp if variant == "V2" else base_lp
    for g in groups:
        cap = -(-len(g) // k) * (2 if variant == "V4" else 1)
        if variant in ("V5", "V6"):
            soft = capped_sinkhorn(base_lp[g], cap, cfg["assign_soft_iters"])
            out[g] = soft if variant == "V5" else base_lp[g] + cfg["assign_soft_mix"] * (soft - base_lp[g])
        else:
            out[g] = mark_choice(base_lp[g], hungarian_capped(src[g], cap))
        info["n_assigned_groups"] += 1
        info["n_assigned_rows"] += len(g)
    return out, info


if CFG.get("use_assign", False):
    if "clusters" not in globals() or len(clusters) != len(test):
        clusters = topic_clusters(test.text.tolist(), CFG["cluster_distance"])
    before = final_lp.argmax(1)
    final_lp, assign_info = assign_by_cluster(final_lp, test_lp, clusters, test.text.tolist(), CFG)
    print(f"할당 {CFG['assign_variant']}: 묶음(크기 {CFG['assign_min_size']} 이상) {assign_info['n_groups']}개, "
          f"할당한 묶음 {assign_info['n_assigned_groups']}개, 할당한 지문 {assign_info['n_assigned_rows']}개 / {len(test)}개, "
          f"예측이 바뀐 지문 {(final_lp.argmax(1) != before).sum()}개 | {pred_spread(final_lp)}")
else:
    print("할당을 건너뜁니다 (use_assign=False).")
