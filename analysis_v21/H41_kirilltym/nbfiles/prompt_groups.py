import numpy as np


def capped_agglo(similarity, cap=18, thr=0.02):
    """Average-link clustering with the reference's row-major tie breaking."""
    count = len(similarity)
    rows = np.arange(count)
    labels = rows.copy()
    if count <= 1 or cap < 2:
        return labels

    scores = similarity.astype(np.float32, copy=True)
    np.fill_diagonal(scores, -np.inf)
    sizes = np.ones(count, dtype=np.int32)
    active = np.ones(count, dtype=bool)
    best_neighbor = scores.argmax(axis=1)
    best_score = scores[rows, best_neighbor].copy()

    while True:
        left = int(best_score.argmax())
        if not np.isfinite(best_score[left]) or best_score[left] < thr:
            break
        right = int(best_neighbor[left])
        merged_size = sizes[left] + sizes[right]
        scores[left] = (sizes[left] * scores[left] + sizes[right] * scores[right]) / merged_size
        scores[:, left] = scores[left]
        scores[left, left] = -np.inf
        scores[right, :] = -np.inf
        scores[:, right] = -np.inf
        active[right] = False
        best_score[right] = -np.inf
        sizes[left] = merged_size
        labels[labels == right] = left

        # Only the two merged columns changed for every other row.
        needs_search = (best_neighbor == left) | (best_neighbor == right) | (rows == left)
        for row in np.flatnonzero(active & needs_search):
            eligible = np.where(sizes[row] + sizes <= cap, scores[row], -np.inf)
            best_neighbor[row] = eligible.argmax()
            best_score[row] = eligible[best_neighbor[row]]

        candidate = scores[:, left]
        preferred = (candidate > best_score) | ((candidate == best_score) & (left < best_neighbor))
        improves = active & (sizes + merged_size <= cap) & np.isfinite(candidate) & preferred
        best_neighbor[improves] = left
        best_score[improves] = candidate[improves]
    return labels