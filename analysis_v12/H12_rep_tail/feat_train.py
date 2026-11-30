"""실험 12-H12 피처 계산 (design.md 3.1·3.3, 4.1 T0 표, 재현 점검 R7). CPU, .venv.

- 지문: data/train.csv(없으면 data/name-that-llm/train.csv)의 text를 analysis_v10/oof_v10.npz ids 순서로. 정규화 없음.
- h12feat.rt_feats -> out/v12/H12/rt_feats.npz (ids, X 2,699 × 21 float64, names, logwc, lognc, zlib_version).
- T0 표: 라벨별·전체 end_open 비율, 공개 test 3행 값, 라벨별 끝 문자 분포. T0 규칙(train 전체 > 2% 또는 어느 라벨 > 5%이면 RT12).
- R7: 저장 ids = oof_v10 ids, 2,699 × 21 모두 유한값, 두 번 계산한 X가 같음(결정성).
끝 표시 '### H12 피처 끝' / 실패 '### H12 피처 실패'.
사용: .venv/bin/python -I -W ignore analysis_v12/H12_rep_tail/feat_train.py [--out out/v12/H12/rt_feats.npz]
"""
import argparse
import resource
import sys
import time
import traceback
import zlib
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
import h12feat as HF  # noqa: E402

DONE, FAIL = "### H12 피처 끝", "### H12 피처 실패"
LABELS = ["gpt-5.5", "gpt-5.6-luna", "gpt-5.6-sol", "gpt-5.6-terra", "gpt-6-astra",
          "gemini-3.1-pro-preview", "gemini-3.6-flash", "gemini-3.7-flash", "gemini-3.8-flash",
          "claude-fable-5", "claude-opus-4-6", "claude-opus-4-8", "claude-opus-5", "claude-sonnet-5",
          "qwen3.8-max", "glm-5.3", "glm-5.3-flash", "kimi-k3"]   # h1lib.LABELS와 같은 순서 (아래에서 확인)
T0_ALL, T0_LABEL = 0.02, 0.05   # 설계 4.1 고정 문턱
T_START = time.time()


def log(*a):
    print(*a, flush=True)


def el():
    return f"[{time.time() - T_START:.1f}초]"


def tf(v):
    return "맞음" if v else "틀림"


def end_class(t):
    """라벨별 끝 문자 분포용: 끝 공백을 지운 원문의 마지막 문자 분류."""
    t = t.rstrip()
    c = t[-1] if t else ""
    if c == ".":
        return "."
    if c == "?":
        return "?"
    if c == "!":
        return "!"
    if c in HF.CLOSE_QUOTES:
        return "닫는따옴표"
    return "기타"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "out/v12/H12/rt_feats.npz"))
    args = ap.parse_args()
    sys.path.insert(0, str(ROOT / "analysis_v12/H1_blend_w"))
    from h1lib import LABELS as H1L   # import만
    assert list(H1L) == LABELS

    log(f"== 0. 입력 {el()}")
    oof = np.load(ROOT / "analysis_v10/oof_v10.npz", allow_pickle=True)
    ids = np.asarray(oof["ids"]).astype(str)
    y = np.asarray(oof["y"])
    csv = next(p for p in (ROOT / "data/train.csv", ROOT / "data/name-that-llm/train.csv") if p.exists())
    train = pd.read_csv(csv).set_index("id").loc[ids].reset_index()
    assert (train.model.map(LABELS.index).values == y).all()
    texts = train.text.tolist()
    log(f"  {csv.relative_to(ROOT)} -> oof_v10 ids 순서 {len(texts)}행 | 라벨 확인 맞음 | zlib {zlib.ZLIB_RUNTIME_VERSION}")

    log(f"\n== 1. rt_feats 두 번 계산 (R7 결정성) {el()}")
    X, names, logwc, lognc = HF.rt_feats(texts)
    t1 = time.time() - T_START
    X2, names2, logwc2, lognc2 = HF.rt_feats(texts)
    same = bool(np.array_equal(X, X2) and names == names2 and np.array_equal(logwc, logwc2) and np.array_equal(lognc, lognc2))
    fin = bool(np.isfinite(X).all() and np.isfinite(logwc).all() and np.isfinite(lognc).all())
    shp = X.shape == (len(ids), 21) and X.dtype == np.float64
    log(f"  첫 계산 {t1:.1f}초 | 모양 {X.shape} {X.dtype} | 이름 = design 3.3 순서 {tf(names == HF.RT_NAMES)}")
    log("  피처 21개: 번호, 이름, 평균, 표준편차, 최솟값, 최댓값, 0 아닌 행 수")
    for j, nm in enumerate(names):
        c = X[:, j]
        log(f"    {j + 1:2d} {nm:11s} {c.mean():+.5f} {c.std():.5f} {c.min():+.5f} {c.max():+.5f} {int((c != 0).sum())}")
    log(f"  logwc 평균 {logwc.mean():.4f} (단어 {np.exp(logwc).min():.0f}~{np.exp(logwc).max():.0f}), lognc 평균 {lognc.mean():.4f}")

    # ------------------------------------------------------------ T0
    log(f"\n== 2. T0 잘림 점검 (end_open = 1 비율; design 4.1) {el()}")
    eo = X[:, names.index("end_open")]
    lab = train.model.values
    rate_all = float(eo.mean())
    log("  | 라벨 | 행 | end_open 행 | 비율 |")
    log("  |---|---|---|---|")
    rates = {}
    for l in LABELS:
        m = lab == l
        rates[l] = float(eo[m].mean())
        log(f"  | {l} | {int(m.sum())} | {int(eo[m].sum())} | {rates[l]:.4f} |")
    log(f"  | 전체 | {len(eo)} | {int(eo.sum())} | {rate_all:.4f} |")
    mx_l = max(rates, key=rates.get)
    pick12 = rate_all > T0_ALL or rates[mx_l] > T0_LABEL
    log(f"  train 전체 비율 {rate_all:.4f} (문턱 > {T0_ALL}) | 라벨 최대 {mx_l} {rates[mx_l]:.4f} (문턱 > {T0_LABEL})")
    log(f"  T0 결과: {'RT12' if pick12 else 'RT21'} ({'END 9개를 빼고 RT12(12개)로 진행' if pick12 else 'RT 21개 그대로 진행'})")

    test = pd.read_csv(ROOT / "data/name-that-llm/test.csv")
    Xt = HF.rt_feats(test.text.tolist())[0]
    log(f"  공개 test {len(test)}행: id, end_open, end_q, end_quote, 끝 문자")
    for i, r in test.iterrows():
        log(f"    {r.id}: end_open {Xt[i, names.index('end_open')]:.0f}, end_q {Xt[i, names.index('end_q')]:.0f}, "
            f"end_quote {Xt[i, names.index('end_quote')]:.0f}, 끝 문자 {r.text.rstrip()[-1]!r}")
    log(f"  공개 test end_open 비율 {Xt[:, names.index('end_open')].mean():.4f}")
    log("  참고: 공개 test 3행 피처 21개")
    for i in range(len(test)):
        log("    " + ", ".join(f"{nm} {Xt[i, j]:+.4f}" for j, nm in enumerate(names)))

    log("\n  라벨별 끝 문자 분포 (끝 공백을 지운 원문의 마지막 문자):")
    cats = [".", "?", "!", "닫는따옴표", "기타"]
    ec = np.array([end_class(t) for t in texts])
    log("  | 라벨 | " + " | ".join(cats) + " |")
    log("  |---|" + "---|" * len(cats))
    for l in LABELS + ["전체"]:
        m = np.ones(len(ec), bool) if l == "전체" else lab == l
        log(f"  | {l} | " + " | ".join(str(int((ec[m] == c).sum())) for c in cats) + " |")
    oth = [(train.id[i], train.model[i], repr(texts[i].rstrip()[-25:])) for i in np.where(eo == 1)[0]]
    log(f"  end_open = 1 지문 {len(oth)}개: {oth}")
    log(f"  기타 끝 문자 지문: {[(train.model[i], repr(texts[i].rstrip()[-1])) for i in np.where(ec == '기타')[0]]}")

    # ------------------------------------------------------------ 저장, R7
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, ids=ids, X=X, names=np.array(names), logwc=logwc, lognc=lognc,
                        zlib_version=np.array(zlib.ZLIB_RUNTIME_VERSION))
    z = np.load(out, allow_pickle=True)
    ok_ids = bool((np.asarray(z["ids"]).astype(str) == ids).all() and len(z["ids"]) == len(ids))
    ok_x = bool(np.array_equal(z["X"], X))
    ok7 = ok_ids and ok_x and fin and same and shp and names == HF.RT_NAMES
    log(f"\n== 3. 저장 {out} (키 {sorted(z.files)}) {el()}")
    log(f"  R7: 저장 ids = oof_v10 ids {tf(ok_ids)}, 저장 X = 계산 X {tf(ok_x)}, 2,699행 × 21 모두 유한값 {tf(fin)}, "
        f"두 번 계산한 X 같음 {tf(same)}, 모양·형 {tf(shp)} -> {'맞음' if ok7 else '틀림'}")
    log(f"  최대 RSS {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024 ** 2:.2f} GB")
    if not ok7:
        log(f"{FAIL}: 재현 점검 R7 어긋남")
        sys.exit(2)
    log(f"\n{DONE} {el()}")


if __name__ == "__main__":
    try:
        main()
    except SystemExit:
        raise
    except BaseException:
        traceback.print_exc()
        print(FAIL, flush=True)
        sys.exit(1)
