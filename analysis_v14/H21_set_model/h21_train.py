"""실험 14-H21 집합 모델 학습 (design.md 3.3). torch venv(out/v11/H4/smoke/venv/bin/python)로 실행합니다.

- 데이터: TRAIN_P 묶음. epoch마다 rng = default_rng([seed, epoch]) (세 군이 같은 묶음을 봄):
  묶음 순서를 섞고, 묶음마다 m ~ 균등{2, …, 그 묶음 라벨 수}, 라벨 m개를 비복원 추출해 그 칸만 씀.
  그다음 묶음의 15%를 다른 무작위 묶음과 합침: 짝 수 = int(0.15 × 묶음 수 / 2 + 0.5)개, 2 × 짝 수 묶음을 비복원으로 골라
  둘씩 합침(sim_h1se.py with_merge의 f와 같은 뜻: 합침에 들어간 묶음 비율 f = 0.15).
- 손실: 지문별 18라벨 CE × w_k, w_k = N / (18 · TRAIN_P 라벨 k 칸 수) (TRAIN_P 칸 평균 1), 배치 안 칸 평균.
- AdamW lr 1e-3, wd 0.01, 배치 32묶음, epoch ≤ 30, VAL_P 손실(같은 가중 CE, 칸 평균) early stopping patience 4, 가장 좋은 epoch 가중치.
- VAL_P 평가 묶음: default_rng(0)로 묶음마다 m ~ 균등{2, …, 라벨 수}와 라벨을 한 번 뽑아 고정, 합침 없음.
- 군 SET·IND·IND0 × 시드 0·1·2. torch.manual_seed(seed), set_num_threads(4), use_deterministic_algorithms(True).
- 군 점수 온도: T_arm = best_t(VAL_P 평가 묶음의 시드 3개 평균 로짓, y). 시드 하나짜리 T도 저장.
- 기록: epoch별 TRAIN·VAL 손실, 고른 epoch, VAL_P BA, VAL_P m18(라벨 ≥ 12 묶음 전부)·m6·m3 BA(SET·IND·IND0·f argmax).
저장: out/v14/H21/models/{arm}_s{seed}.pt, meta.json, val_logits.npz.

사용: python -I -W ignore analysis_v14/H21_set_model/h21_train.py [--smoke]
      --smoke: TRAIN_P 묶음 300개·VAL_P 100개, epoch 1, 출력 out/v14/H21/smoke/models/ (코드 경로 확인용)
"""
import argparse
import copy
import json
import sys
import time
import traceback
import zlib
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as Fn

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import h21lib as L  # noqa: E402
from h21lib import ARMS, K, LABELS, ROOT, SEEDS, SetNet, n_params, pad_groups  # noqa: E402

sys.path.insert(0, str(ROOT / "analysis_v12/H1_blend_w"))
from h1lib import bas, best_t, lsm  # noqa: E402

DONE, FAIL = "### H21 학습 끝", "### H21 학습 실패"
LR, WD, BATCH, MAX_EP, PATIENCE, MERGE_F = 1e-3, 0.01, 32, 30, 4, 0.15
T0 = time.time()
ap = argparse.ArgumentParser()
ap.add_argument("--smoke", action="store_true")
args = ap.parse_args()
SMOKE = args.smoke
OUTD = (L.OUT / "smoke/models") if SMOKE else L.MODELS
if SMOKE:
    MAX_EP = 1


def el():
    return f"[{(time.time() - T0) / 60:.1f}분]"


def log(*a):
    print(*a, flush=True)


def bundles_of(idx, canon):
    """idx 칸들을 prompt_canon별로 묶음(묶음 순서 = prompt_canon 정렬, 칸 순서 = pool_set 순서)."""
    out = {}
    for i in idx:
        out.setdefault(canon[i], []).append(i)
    return [np.array(out[k]) for k in sorted(out)]


def epoch_groups(bundles, seed, epoch):
    rng = np.random.default_rng([seed, epoch])
    groups = []
    for b in rng.permutation(len(bundles)):
        cells = bundles[b]
        m = int(rng.integers(2, len(cells) + 1))
        groups.append(np.sort(rng.choice(cells, m, replace=False)))
    n_pairs = int(MERGE_F * len(groups) / 2 + 0.5)
    ch = rng.choice(len(groups), 2 * n_pairs, replace=False)
    drop = set()
    for a, b in zip(ch[0::2], ch[1::2]):
        groups[a] = np.concatenate([groups[a], groups[b]])
        drop.add(int(b))
    return [g for i, g in enumerate(groups) if i not in drop], n_pairs


def fixed_groups(bundles, rng, m_fn):
    out = []
    for cells in bundles:
        m = m_fn(rng, len(cells))
        if m is None:
            continue
        out.append(np.sort(rng.choice(cells, m, replace=False)) if m < len(cells) else cells.copy())
    return out


def wce(model, F, y, groups, w, train):
    X, V = pad_groups(F, groups)
    Z = model(X, V)
    yy = torch.from_numpy(np.concatenate([y[g] for g in groups]))
    z = Z[V]
    ce = Fn.cross_entropy(z, yy, reduction="none")
    return (w[yy] * ce).mean(), len(yy)


def run_one(arm, seed, F, y, tr_b, val_groups, w):
    torch.manual_seed(seed)
    model = SetNet(arm)
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WD)
    best, best_ep, best_state, bad, hist = np.inf, -1, None, 0, []
    for ep in range(MAX_EP):
        t1 = time.time()
        groups, npair = epoch_groups(tr_b, seed, ep)
        model.train()
        tot, n = 0.0, 0
        for s in range(0, len(groups), BATCH):
            loss, c = wce(model, F, y, groups[s:s + BATCH], w, True)
            opt.zero_grad()
            loss.backward()
            opt.step()
            tot += float(loss) * c
            n += c
        model.eval()
        with torch.no_grad():
            vt, vn = 0.0, 0
            for s in range(0, len(val_groups), 256):
                vl, c = wce(model, F, y, val_groups[s:s + 256], w, False)
                vt += float(vl) * c
                vn += c
        tl, vl = tot / n, vt / vn
        hist.append(dict(epoch=ep, train=tl, val=vl, n_groups=len(groups), n_cells=n, merged_pairs=npair, sec=time.time() - t1))
        imp = vl < best
        if imp:
            best, best_ep, best_state, bad = vl, ep, copy.deepcopy(model.state_dict()), 0
        else:
            bad += 1
        log(f"    [{arm} s{seed}] epoch {ep:2d}: TRAIN 손실 {tl:.4f} (묶음 {len(groups)}, 칸 {n}, 합친 짝 {npair}) | VAL 손실 {vl:.4f}"
            f"{' *' if imp else ''} | {time.time() - t1:.1f}초")
        if bad >= PATIENCE:
            break
    model.load_state_dict(best_state)
    model.eval()
    return model, best_ep, best, hist


def main():
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    log(f"== 0. 입력 {el()}{' — SMOKE' if SMOKE else ''} | torch {torch.__version__}, 스레드 {torch.get_num_threads()}")
    FE = L.load_features()
    P = FE["pool"]
    F, y = P["F"], P["y"]
    assert F.shape[1] == L.N_F + L.N_S and np.isfinite(F).all()
    tr_idx, va_idx = np.where(P["split"] == "TRAIN_P")[0], np.where(P["split"] == "VAL_P")[0]
    tr_b, va_b = bundles_of(tr_idx, P["canon"]), bundles_of(va_idx, P["canon"])
    if SMOKE:
        tr_b, va_b = tr_b[:300], va_b[:100]
    cnt = np.bincount(np.concatenate(tr_b), minlength=0)  # 칸 번호 확인용
    assert cnt.max() == 1
    tr_cells = np.concatenate(tr_b)
    ck = np.bincount(y[tr_cells], minlength=K).astype(np.float64)
    w_np = len(tr_cells) / (K * ck)
    log(f"  풀 칸 {len(y)}, 피처 {F.shape[1]}열 (f 18 + s_z 35), T_ng {FE['T_ng']} | TRAIN_P 묶음 {len(tr_b)} / 칸 {len(tr_cells)}, "
        f"VAL_P 묶음 {len(va_b)} / 칸 {sum(len(b) for b in va_b)}")
    log(f"  라벨 가중치 w_k (TRAIN_P 칸 평균 {float(w_np[y[tr_cells]].mean()):.4f}): " + ", ".join(f"{l} {w_np[k]:.3f}" for k, l in enumerate(LABELS)))
    w = torch.tensor(w_np, dtype=torch.float32)
    val_groups = fixed_groups(va_b, np.random.default_rng(0), lambda r, n: int(r.integers(2, n + 1)))
    vrows = np.concatenate(val_groups)
    log(f"  VAL_P 평가 묶음 {len(val_groups)}개, 칸 {len(vrows)} (m ~ 균등{{2..라벨 수}}, default_rng(0))")
    for a in ARMS:
        log(f"  {a}: 입력 {L.in_dim(a)}차원, 파라미터 {n_params(SetNet(a))}개")

    OUTD.mkdir(parents=True, exist_ok=True)
    meta = dict(T={}, T_seed={}, best_epoch={}, best_val={}, params={a: n_params(SetNet(a)) for a in ARMS}, hist={}, sec={},
                w_k=w_np.tolist(), T_ng=FE["T_ng"], smoke=SMOKE, cfg=dict(lr=LR, wd=WD, batch=BATCH, max_ep=MAX_EP, patience=PATIENCE,
                                                                          merge_f=MERGE_F, d_model=L.D_MODEL, heads=L.N_HEADS,
                                                                          d_ff=L.D_FF, blocks=L.N_BLOCKS, drop=L.DROP))
    MODELS, VLOG = {}, {}
    for a in ARMS:
        meta["T_seed"][a] = {}
        for sd in SEEDS:
            t1 = time.time()
            log(f"\n== 학습 {a} 시드 {sd} {el()}")
            m, be, bv, hist = run_one(a, sd, F, y, tr_b, val_groups, w)
            MODELS[(a, sd)] = m
            torch.save(m.state_dict(), OUTD / f"{a}_s{sd}.pt")
            Z = L.logits_groups(m, F, val_groups)[vrows]
            VLOG[(a, sd)] = Z
            ts = best_t(Z, y[vrows])
            meta["T_seed"][a][str(sd)] = ts
            meta["best_epoch"][f"{a}_s{sd}"], meta["best_val"][f"{a}_s{sd}"] = be, bv
            meta["hist"][f"{a}_s{sd}"], meta["sec"][f"{a}_s{sd}"] = hist, time.time() - t1
            log(f"  고른 epoch {be} (VAL 손실 {bv:.4f}) | VAL_P BA {bas(y[vrows], Z.argmax(1)):.4f} | 시드 T {ts} | "
                f"{(time.time() - t1) / 60:.1f}분 {el()}")
        avg = np.mean([VLOG[(a, sd)] for sd in SEEDS], axis=0)
        meta["T"][a] = best_t(avg, y[vrows])
        log(f"  [{a}] 시드 3개 평균 로짓 VAL_P BA {bas(y[vrows], avg.argmax(1)):.4f}, T_{a} = {meta['T'][a]}, "
            f"NLL {-lsm(avg, meta['T'][a])[np.arange(len(vrows)), y[vrows]].mean():.4f}")

    (OUTD / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8")
    np.savez_compressed(OUTD / "val_logits.npz", rows=vrows, y=y[vrows], **{f"{a}_s{sd}": VLOG[(a, sd)] for a in ARMS for sd in SEEDS})
    log(f"\n  저장 {OUTD}: {', '.join(p.name for p in sorted(OUTD.iterdir()))}")

    # VAL_P 표 (설계 3.3 기록)
    log(f"\n== VAL_P 표: 지문 BA(argmax). 평가 묶음 + m18(라벨 ≥ 12 묶음 전부)·m6(라벨 ≥ 6 묶음에서 6개)·m3(3개) {el()}")
    SM = L.SetModels(OUTD)
    tabs = {"평가 묶음(m ~ 균등)": val_groups,
            "m18": fixed_groups(va_b, np.random.default_rng(zlib.crc32(b"val_m18")), lambda r, n: n if n >= 12 else None),
            "m6": fixed_groups(va_b, np.random.default_rng(zlib.crc32(b"val_m6")), lambda r, n: 6 if n >= 6 else None),
            "m3": fixed_groups(va_b, np.random.default_rng(zlib.crc32(b"val_m3")), lambda r, n: 3)}
    VT = {}
    log(f"  {'묶음':18s} {'묶음 수':>6s} {'칸':>7s} " + " ".join(f"{a:>7s}" for a in ARMS) + f" {'f':>7s} | SET − IND")
    for nm, gs in tabs.items():
        rows = np.concatenate(gs)
        cl = np.zeros(len(F), dtype=np.int64) - 1
        for i, g in enumerate(gs):
            cl[g] = i
        ba = {}
        for a in ARMS:
            pr = SM.predict(a, F[rows], cl[rows])
            ba[a] = bas(y[rows], pr.argmax(1))
        ba["f"] = bas(y[rows], F[rows, :L.N_F].argmax(1))
        VT[nm] = ba
        log(f"  {nm:18s} {len(gs):6d} {len(rows):7d} " + " ".join(f"{ba[a]:7.4f}" for a in (*ARMS, 'f')) + f" | {ba['SET'] - ba['IND']:+.4f}")
    meta["val_table"] = VT
    (OUTD / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8")
    log(f"  학습 시간 합 {sum(meta['sec'].values()) / 60:.1f}분 | 파라미터 {meta['params']}")
    log(f"{DONE} {el()}")


if __name__ == "__main__":
    try:
        main()
    except SystemExit:
        raise
    except BaseException:
        traceback.print_exc()
        print(FAIL, flush=True)
        sys.exit(1)
