# v14-H34: 큰 추정 묶음(n_c ≥ k_big)에서만 묶음 안 부드러운 할당 (analysis_v14/H34_big_soft/design.md 3.1·9장)
# 노트북 셀 32(Sinkhorn) 뒤, 셀 34(제출 파일) 앞에 넣습니다. 쓰는 값: final_lp(Sinkhorn 뒤), clusters(셀 30), test, CFG.
# CFG: assign34_mode = "soft" | "off" (그 밖에 진단용 "hard"), assign34_k = k_big, assign34_tau = τ.
# hungarian_capped·capped_sinkhorn은 analysis_v11/H1_assign/assign_cell.py 함수를 그대로 복사했습니다.
from scipy.optimize import linear_sum_assignment
from scipy.special import logsumexp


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


def assign_big(lp, clusters, k_big, tau, mode, n_iter=50):
    """n_c ≥ k_big인 묶음만 할당한 예측(cap = ⌈n_c / 18⌉). mode "soft" = argmax capped_sinkhorn(lp_c / τ), "hard" = Hungarian, "off" = argmax."""
    pred = lp.argmax(1)
    if mode == "off" or len(lp) == 0:
        return pred
    assert mode in ("soft", "hard"), mode
    clusters = np.asarray(clusters)
    for c in np.unique(clusters):
        idx = np.where(clusters == c)[0]
        n = len(idx)
        if n < k_big:
            continue
        cap = -(-n // lp.shape[1])
        if mode == "soft":
            pred[idx] = capped_sinkhorn(lp[idx] / tau, cap, n_iter).argmax(1)
        else:
            pred[idx] = hungarian_capped(lp[idx], cap)
    return pred


def cluster_size_report(clusters):
    """묶음 크기 분포 (점수에 영향 없음): 구간별 묶음 수 / 지문 수."""
    clusters = np.asarray(clusters)
    if len(clusters) == 0:
        return "묶음 0개", np.zeros(0, dtype=int)
    _, inv, cnt = np.unique(clusters, return_inverse=True, return_counts=True)
    n_row = cnt[inv]
    bins = [("1", 1, 1), ("2~3", 2, 3), ("4~6", 4, 6), ("7~9", 7, 9), ("10~11", 10, 11), ("12~14", 12, 14), ("15~17", 15, 17),
            ("18", 18, 18), ("19 이상", 19, 10 ** 9)]
    parts = [f"{nm} {int(((cnt >= lo) & (cnt <= hi)).sum())}/{int(((n_row >= lo) & (n_row <= hi)).sum())}" for nm, lo, hi in bins]
    return (f"묶음 {len(cnt)}개 | 크기 구간별 묶음/지문: " + ", ".join(parts)
            + f" | n_c ≥ 12 지문 {int((n_row >= 12).sum())}개, ≥ 15 {int((n_row >= 15).sum())}개, ≥ 18 {int((n_row >= 18).sum())}개"), n_row


if "clusters" not in globals() or len(clusters) != len(test):
    clusters = topic_clusters(test.text.tolist(), CFG["cluster_distance"])
_a34_mode = CFG.get("assign34_mode", "off")
_a34_k, _a34_tau = CFG.get("assign34_k", 18), CFG.get("assign34_tau", 1.0)
_a34_rep, _ = cluster_size_report(clusters)
_a34_before = final_lp.argmax(1)
_a34_pred = assign_big(final_lp, clusters, _a34_k, _a34_tau, _a34_mode)
_a34_chg = _a34_pred != _a34_before
if _a34_chg.any():                                             # 바뀐 지문만: 행 최댓값을 0으로 옮기고 고른 라벨을 1로 표시
    final_lp = final_lp.copy()
    _a34_r = np.where(_a34_chg)[0]
    _a34_z = final_lp[_a34_r] - final_lp[_a34_r].max(1, keepdims=True)
    _a34_z[np.arange(len(_a34_r)), _a34_pred[_a34_r]] = 1.0
    final_lp[_a34_r] = _a34_z
assert (final_lp.argmax(1) == _a34_pred).all()
print(f"H34 묶음 크기 분포 (test 추정 묶음, 거리 {CFG['cluster_distance']}): {_a34_rep}")
print(f"H34 할당 {_a34_mode} (k_big {_a34_k}, τ {_a34_tau}): 할당이 바꾼 지문 {int(_a34_chg.sum())}개 / {len(test)}개")
