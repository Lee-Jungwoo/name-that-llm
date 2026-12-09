"""v19-H2 D'': which 27B time budget, 0.4 h or 0.25 h? (CPU, our OOF as a stand-in; every number here is an estimate)

The two sides of the trade, per budget b (the 27B stage runs before V1 and holds the GPUs for b hours):
  V1 loss   = G_V1 x (R(c_A) - R(c_D)) / R(0.40): V1 covers fewer texts (b x 3600 / 5.28 s fewer), R(c) = share of the true
              GLM rows inside the top c by GLM mass (v18-H7 coverage.md, same proxy), G_V1 = V1's whole gain (0.010 .. 0.030).
  27B gain  = blending 0.15 of a second reader into A on the rows the 27B reaches: outside the V1 candidates, lowest A
              top1 - top2 margin first, (b x 3600 - load) / s_per_row rows. Our OOF stand-in: A = v18 reader (0.4 H9 + 0.6 H11
              log-probs, BA 0.653), second reader = v9 LoRA OOF (BA 0.607: weaker than A by about as much as the public 27B,
              fold-0 BA 0.711, is below A's 0.730). The gain is shown both as BA and accuracy, and as the share of what the
              same blend gives on all the rows outside the V1 candidates.
Use: .venv/bin/python analysis_v19/H2_D/dpp_budget.py [--load-s 432] [--s-per-row 0.9]   (log: logs/dpp_budget.log)
"""
import argparse
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
import d_blend  # noqa: E402

H9, H11, V9 = (ROOT / p for p in ("out/v15/H9/ntl_lora_v15h9_oof.npz", "out/v15/H11/oof.npz", "out/v18/H2/kernel_out_w08/ntl_lora_v9_oof.npz"))
GLM = ["glm-5.3", "glm-5.3-flash"]
N_TEST = 4000          # hidden test size the V22 notes plan with
V1_TEXTS_A = 980       # A: V1 window 8.8 - 6.7 h = 2.1 h -> about 980 texts (design 13.3)
V1_S_PER_TEXT = 5.28   # 1.1 x (0.01172 + 0.019489) x 153.9 rows (coverage.md 2)
W = 0.15


def lsm(z):
    z = z - z.max(1, keepdims=True)
    return z - np.log(np.exp(z).sum(1, keepdims=True))


def ba(pred, y):
    return float(np.mean([np.mean(pred[y == k] == k) for k in np.unique(y)]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--load-s", type=float, default=432.0, help="27B install + copy + load (design 3.5 estimate: about 0.12 h)")
    ap.add_argument("--s-per-row", type=float, default=0.9)
    a = ap.parse_args()
    h9, h11, v9 = np.load(H9), np.load(H11), np.load(V9)
    assert (h9["ids"] == h11["ids"]).all() and (h9["ids"] == v9["ids"]).all() and (h9["y"] == v9["y"]).all()
    labels = [str(x) for x in h9["labels"]]
    assert list(h11["labels"]) == list(h9["labels"])   # one order (not alphabetical) for all three; v9 has no labels key, its y = H9 y
    y = h9["y"]
    n = len(y)
    pa = np.exp(lsm(0.4 * lsm(h9["oof"]) + 0.6 * lsm(h11["oof"])))
    pb = np.exp(lsm(v9["oof"].astype(np.float64)))
    gi = [labels.index(g) for g in GLM]
    mass = pa[:, gi].sum(1)
    order_glm = np.argsort(-mass, kind="stable")
    srt = np.sort(pa, 1)
    margin = srt[:, -1] - srt[:, -2]
    pred_a = pa.argmax(1)
    print(f"stand-in: {n} train rows | A BA {ba(pred_a, y):.4f} acc {np.mean(pred_a == y):.4f} | second reader BA {ba(pb.argmax(1), y):.4f}")
    pos = np.isin(y, gi)

    def R(c):
        k = int(round(c * n))
        return pos[order_glm[:k]].sum() / pos.sum()

    c_a = V1_TEXTS_A / N_TEST
    excl = order_glm[:int(round(c_a * n))]          # the stage excludes V1's candidates as if V1 started now (upper bound)
    rest = np.setdiff1d(np.arange(n), excl)
    rest = rest[np.argsort(margin[rest], kind="stable")]

    def gain(k):
        sel = rest[:k]
        pd_ = pa.copy()
        pd_[sel] = (1 - W) * pa[sel] + W * pb[sel]
        p2 = pd_.argmax(1)
        return ba(p2, y) - ba(pred_a, y), float(np.mean(p2 == y) - np.mean(pred_a == y)), int((p2 != pred_a).sum())

    full = gain(len(rest))
    print(f"V1 candidates excluded: top {c_a:.3f} by GLM mass ({len(excl)} rows); blend 0.15 on all {len(rest)} other rows: "
          f"BA {full[0]:+.4f}, acc {full[1]:+.4f}, changed {full[2]}")
    print("\n| budget h | 27B rows (of 4,000) | share | V1 texts | V1 cover | R(c) | V1 loss G=0.010 | G=0.030 | 27B BA gain (stand-in) | acc gain | changed | share of all-rows gain |")
    print("|---|---|---|---|---|---|---|---|---|---|---|---|")
    out = {}
    for b in (0.25, 0.40):
        rows27 = max(0, int((b * 3600 - a.load_s) / a.s_per_row))
        rows27 = min(rows27, int(round(len(rest) / n * N_TEST)))
        share = rows27 / N_TEST
        v1 = max(0, V1_TEXTS_A - int(b * 3600 / V1_S_PER_TEXT))
        c_d = v1 / N_TEST
        loss = [g * (R(c_a) - R(c_d)) / R(0.40) for g in (0.010, 0.030)]
        g_ba, g_acc, ch = gain(int(round(share * n)))
        frac = g_ba / full[0] if full[0] else float("nan")
        out[b] = dict(rows27=rows27, v1=v1, loss=loss, g_ba=g_ba)
        print(f"| {b:.2f} | {rows27:,} | {share:.3f} | {v1} | {c_d:.3f} | {R(c_d):.4f} (A {R(c_a):.4f}) | {-loss[0]:+.4f} | {-loss[1]:+.4f} | "
              f"{g_ba:+.4f} | {g_acc:+.4f} | {ch} | {frac:.2f} |")
    print("\ncurve: 27B rows share -> stand-in BA gain (lowest margin first, V1 candidates excluded)")
    for s in (0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.40, 0.50, len(rest) / n):
        g = gain(int(round(s * n)))
        print(f"  {s:.3f}: BA {g[0]:+.4f} acc {g[1]:+.4f} changed {g[2]}")
    for G in (0.010, 0.030):
        net = {b: out[b]["g_ba"] - G * (R(c_a) - R(out[b]["v1"] / N_TEST)) / R(0.40) for b in out}
        best = max(net, key=net.get)
        print(f"net (stand-in 27B gain - V1 loss, G_V1 = {G}): " + ", ".join(f"{b:.2f} h {v:+.4f}" for b, v in net.items()) + f" -> {best:.2f} h")
    return 0


if __name__ == "__main__":
    sys.exit(main())
