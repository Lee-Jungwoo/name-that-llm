"""v19-H2 D (ours): blend the public Qwen3.8-27B reader (Run 6A-closest) into A's final probabilities.

numpy only, no GPU. Used by the kernel cell after A's post-processing (cell 32) and by the CPU unit tests.
- map_columns: reorder probability columns by label name (the 27B head is alphabetical; never trust positions).
- a_probs: A's P_final with the A label made the argmax of every row (swap the two cells; mass kept).
- blend: (1 - w) * P_A + w * P_27B, with P_27B masked to A's support (A's typographic invariants stay) and
  rows the 27B did not score left as A.
- guard_ok / kernel_t0 / sub_timeout: the deadline guard (27B starts only while elapsed < limit - margin).
- apply_to_submission: everything above on the real OUT, written atomically; any failure leaves A's file.
"""
import json
import os
import time

import numpy as np

FAMILIES = ("claude-", "gemini-", "glm-", "gpt-")


def softmax(z):
    z = np.asarray(z, dtype=np.float64)
    e = np.exp(z - z.max(1, keepdims=True))
    return e / e.sum(1, keepdims=True)


def map_columns(P, src_labels, dst_labels):
    """Columns of P are in src_labels order; return them in dst_labels order (by name)."""
    src, dst = [str(x) for x in src_labels], [str(x) for x in dst_labels]
    if len(set(src)) != len(src) or len(set(dst)) != len(dst):
        raise ValueError("duplicate labels")
    if set(src) != set(dst):
        raise ValueError(f"label sets differ: only src {sorted(set(src) - set(dst))}, only dst {sorted(set(dst) - set(src))}")
    P = np.asarray(P)
    if P.ndim != 2 or P.shape[1] != len(src):
        raise ValueError(f"shape {P.shape} vs {len(src)} labels")
    return P[:, [src.index(l) for l in dst]]


def a_probs(P_final, a_pred, labels):
    """A's probabilities with argmax == A's written label on every row (swap the label's cell with the argmax cell)."""
    P = np.array(P_final, dtype=np.float64, copy=True)
    labels = [str(x) for x in labels]
    if P.ndim != 2 or P.shape != (len(a_pred), len(labels)):
        raise ValueError(f"P_final {P.shape} vs {len(a_pred)} rows x {len(labels)} labels")
    if not np.isfinite(P).all() or (P < 0).any():
        raise ValueError("P_final not finite / negative")
    s = P.sum(1, keepdims=True)
    if (s <= 0).any():
        raise ValueError("P_final row with zero mass")
    P /= s
    col = np.array([labels.index(str(x)) for x in a_pred])
    top = P.argmax(1)
    rows = np.flatnonzero(top != col)
    if len(rows):
        a = P[rows, col[rows]].copy()
        P[rows, col[rows]] = P[rows, top[rows]]
        P[rows, top[rows]] = a
    # ties: make the A label strictly first (tiny epsilon, renormalised)
    tie = (P == P.max(1, keepdims=True)).sum(1) > 1
    if tie.any():
        r = np.flatnonzero(tie)
        P[r, col[r]] += 1e-9
        P[r] /= P[r].sum(1, keepdims=True)
    assert (P.argmax(1) == col).all()
    return P, int(len(rows))


def blend(P_A, P_B, w, scored=None):
    """(1 - w) P_A + w P_B; P_B masked to P_A > 0 and renormalised; unscored / zero-support rows stay P_A."""
    P_A = np.asarray(P_A, dtype=np.float64)
    P_B = np.asarray(P_B, dtype=np.float64)
    if P_A.shape != P_B.shape:
        raise ValueError(f"shapes {P_A.shape} {P_B.shape}")
    if not (0.0 <= w <= 1.0):
        raise ValueError(f"w {w}")
    ok = np.ones(len(P_A), bool) if scored is None else np.asarray(scored, bool).copy()
    ok &= np.isfinite(P_B).all(1)
    B = np.where(P_A > 0, np.nan_to_num(P_B, nan=0.0, posinf=0.0, neginf=0.0), 0.0)
    s = B.sum(1)
    ok &= s > 0
    B[ok] /= s[ok, None]
    P_D = P_A.copy()
    P_D[ok] = (1.0 - w) * P_A[ok] + w * B[ok]
    return P_D, dict(rows=int(len(P_A)), blended=int(ok.sum()), kept_a=int((~ok).sum()))


def guard_ok(elapsed_s, limit_h, margin_h):
    """27B may start only while elapsed < limit - margin."""
    return float(elapsed_s) < (float(limit_h) - float(margin_h)) * 3600.0


def proc_start_epoch(pid="self"):
    """Start time (epoch s) of a process from /proc; None where /proc is missing."""
    try:
        with open(f"/proc/{pid}/stat") as f:
            ticks = float(f.read().rsplit(")", 1)[1].split()[19])
        with open("/proc/stat") as f:
            btime = next(float(l.split()[1]) for l in f if l.startswith("btime"))
        return btime + ticks / os.sysconf("SC_CLK_TCK")
    except Exception:
        return None


def kernel_t0(nb_t0=None, proc_t0=None):
    """The earliest known start of this kernel run (A's NB_T0, the notebook process start)."""
    c = [float(x) for x in (nb_t0, proc_t0) if x is not None]
    if not c:
        raise ValueError("no start time")
    return min(c)


def sub_timeout(deadline_epoch, now, slack_s=120.0):
    """Wall-clock timeout for the 27B subprocess: until the scoring deadline plus a little slack, never below 60 s."""
    return max(60.0, float(deadline_epoch) - float(now) + slack_s)


def run_stream(cmd, timeout_s, env=None):
    """Run cmd, print its output line by line (a notebook does not show a child's own stdout), kill it after timeout_s.
    Returns (exit code, timed_out); a killed child gives a negative code."""
    import subprocess
    import threading
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1, env=env)
    fired = []

    def kill():
        fired.append(1)
        proc.kill()
    timer = threading.Timer(float(timeout_s), kill)
    timer.start()
    try:
        for line in proc.stdout:
            print(line, end="", flush=True)
        rc = proc.wait()
    finally:
        timer.cancel()
    return rc, bool(fired)


def family(l):
    return next((f[:-1] for f in FAMILIES if l.startswith(f)), "other")


def apply_to_submission(out_path, ids, P_final, labels, npz_path, w):
    """Blend the 27B npz into A's OUT. Writes OUT atomically; on any exception OUT is untouched (A kept)."""
    import pandas as pd
    labels = [str(x) for x in labels]
    sub = pd.read_parquet(out_path)
    if sub.columns.tolist() != ["id", "model"]:
        raise ValueError(f"OUT columns {sub.columns.tolist()}")
    if [str(x) for x in sub.id] != [str(x) for x in ids]:
        raise ValueError("OUT ids differ from the test order")
    a_pred = sub.model.astype(str).tolist()
    P_A, n_swap = a_probs(P_final, a_pred, labels)
    with np.load(npz_path, allow_pickle=False) as z:
        z_ids = [str(x) for x in z["ids"]]
        z_labels = [str(x) for x in z["labels"]]
        logits = np.asarray(z["logits"], dtype=np.float64)
        scored = np.asarray(z["scored"], bool)
    if z_ids != [str(x) for x in ids]:
        raise ValueError("27B ids differ from the test order")
    P_B = map_columns(softmax(np.where(np.isfinite(logits), logits, 0.0)), z_labels, labels)
    scored = scored & np.isfinite(logits).all(1)
    P_D, rec = blend(P_A, P_B, w, scored)
    new = np.asarray(labels)[P_D.argmax(1)]
    old = np.asarray(a_pred)
    ch = new != old
    fam_old = np.array([family(x) for x in old])
    fam_new = np.array([family(x) for x in new])
    b_top = np.asarray(labels)[P_B.argmax(1)]
    rec.update(w=float(w), swapped_a_rows=n_swap, changed=int(ch.sum()), changed_within_family=int((ch & (fam_old == fam_new)).sum()),
               changed_across_family=int((ch & (fam_old != fam_new)).sum()),
               agree_27b_a=float((b_top[scored] == old[scored]).mean()) if scored.any() else None,
               changed_from={k: int(v) for k, v in zip(*np.unique(old[ch], return_counts=True))},
               changed_to={k: int(v) for k, v in zip(*np.unique(new[ch], return_counts=True))})
    out = sub.copy()
    out["model"] = new
    if not out.model.isin(labels).all() or len(out) != len(sub):
        raise ValueError("bad blended labels")
    tmp = out_path + ".d_tmp.parquet"
    out.to_parquet(tmp, index=False)
    os.replace(tmp, out_path)
    rec["applied"] = True
    return rec


def selftest(seed=0):
    """Small checks the commit run executes (CPU, < 1 s)."""
    rng = np.random.default_rng(seed)
    labels = sorted("abcdefghijklmnopqr")
    perm = list(rng.permutation(labels))
    P = rng.dirichlet(np.ones(18), size=50)
    Q = map_columns(P, labels, perm)
    assert np.array_equal(map_columns(Q, perm, labels), P)
    a_pred = [labels[i] for i in rng.integers(0, 18, 50)]
    PA, n = a_probs(P, a_pred, labels)
    assert (np.asarray(labels)[PA.argmax(1)] == np.asarray(a_pred)).all() and np.allclose(PA.sum(1), 1)
    PD, r = blend(PA, P, 0.0)
    assert np.allclose(PD, PA)
    assert guard_ok(7.39 * 3600, 9.0, 1.6) and not guard_ok(7.40 * 3600, 9.0, 1.6)
    return dict(ok=True, swapped=n)


if __name__ == "__main__":
    print(json.dumps(selftest()))


# ---- D'' (v19-H2, S1 msg_0320b70fbb53): which rows the 27B scores when it runs before V1 on a time budget ----
# V1's own selection rule (A cell 27 V1_COST, cell 30 --max-cover 0.40, v1_stage.py defaults reserve 180 s, ll_model.json
# tok_per_char / max_text_tokens / prefix_rows); make_kernel_d.py checks these against the notebook text.
V1_SEL = dict(glm=("glm-5.3", "glm-5.3-flash"), max_cover=0.40, deadline_h=8.8, reserve_s=180.0, safety=1.1,
              fixed_s=638.4 + 1325.7, row_s=0.01172 + 0.019489, tok_per_char=0.19383936500423704, max_text_tokens=160,
              prefix_rows=30)


def v1_candidates(z, labels, text_len, left_s, p=V1_SEL):
    """The texts V1 would pick if it started with left_s seconds before its deadline (v1_stage.py's rule): the top of the
    GLM-mass ranking that fits the time left, at most max_cover of the test. Returns (order by GLM mass, n picked)."""
    z = np.asarray(z, np.float64)
    zl = z - z.max(1, keepdims=True)
    zl = zl - np.log(np.exp(zl).sum(1, keepdims=True))
    mass = np.exp(zl[:, [list(labels).index(c) for c in p["glm"]]]).sum(1)
    order = np.argsort(-mass, kind="stable")
    rows = np.minimum(np.asarray(text_len, np.float64) * p["tok_per_char"] * 1.05, p["max_text_tokens"]) + p["prefix_rows"]
    cum = np.cumsum(rows[order])
    fits = p["safety"] * (p["fixed_s"] + p["row_s"] * cum) <= left_s
    return order, int(min(fits.sum(), int(p["max_cover"] * len(z))))


def dpp_priority(z, labels, text_len, left_s, p=V1_SEL):
    """Rows for the 27B, most important first: not among V1's candidates (counted as if V1 started now, an upper bound:
    V1 really starts after the 27B and picks fewer), then smallest A top1 - top2 margin first."""
    order, n_v1 = v1_candidates(z, labels, text_len, left_s, p)
    P = softmax(np.asarray(z, np.float64))
    s = np.sort(P, 1)
    margin = s[:, -1] - s[:, -2]
    rest = order[n_v1:]
    pri = rest[np.argsort(margin[rest], kind="stable")]
    info = dict(n=len(P), v1_excluded=n_v1, priority=len(pri), left_v1_s=round(float(left_s), 1),
                margin_q=[round(float(x), 4) for x in np.quantile(margin[pri], [0.05, 0.1, 0.25, 0.5])] if len(pri) else None)
    return pri, info
