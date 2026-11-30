"""S5 v12: NVIDIA NIM z-ai/glm-5.3-flash 3설정 비교(default / t1.0 p0.95 / t0.7 p0.95) 초경량 분석 스크립트.

메모리 ~150MB(train.csv + 3x30 parquet + 해당 30 프롬프트의 Open Pool v18 glm-5.3 / fable-5만 로드).
"""
from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.svm import LinearSVC

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "analysis_corpus"))
sys.path.insert(0, str(ROOT))
import common  # noqa: E402
from analysis_v12.AUG_pairs.eval_generated import build_4view, drift_auc, marker_summary  # noqa: E402

LABELS = common.LABELS
L2I = common.L2I

RUNS = [
    ("provider_default", ROOT / "data/aug_pairs/gen_glm-5_3-flash/cmp_nim_glm53flash_default_n30.parquet"),
    ("t10_p095", ROOT / "data/aug_pairs/gen_glm-5_3-flash/cmp_nim_glm53flash_t10_p095_n30.parquet"),
    ("t07_p095", ROOT / "data/aug_pairs/gen_glm-5_3-flash/cmp_nim_glm53flash_t07_p095_n30.parquet"),
]
OUT_JSON = ROOT / "out/aug_pairs/nim_glm53flash_cfg_cmp.json"


def pair_dz(texts_a: list[str], texts_b: list[str]) -> dict:
    Fa = np.array([common.stylo_feats(t) for t in texts_a], dtype=float)
    Fb = np.array([common.stylo_feats(t) for t in texts_b], dtype=float)
    wa = np.array([len(t.split()) for t in texts_a], dtype=float)
    wb = np.array([len(t.split()) for t in texts_b], dtype=float)

    def dz(a, b):
        d = a - b
        sd = float(d.std(ddof=1)) if len(d) > 1 else 0.0
        return round(float(d.mean() / sd), 4) if sd > 1e-12 else 0.0

    return {
        "n_pairs": len(texts_a),
        "ws_dz": dz(wa, wb),
        "sent_len_dz": dz(Fa[:, 2], Fb[:, 2]),
        "word_len_dz": dz(Fa[:, 4], Fb[:, 4]),
        "long_word_dz": dz(Fa[:, 5], Fb[:, 5]),
        "em_dash_dz": dz(Fa[:, 8], Fb[:, 8]),
    }


def main():
    tr = pd.read_csv(ROOT / "data/name-that-llm/train.csv")
    tr["text"] = tr["text"].astype(str)
    lab = "glm-5.3-flash"
    li = L2I[lab]
    tr_flash = tr.loc[tr["model"] == lab, "text"].tolist()

    # train glm-5.3 vs glm-5.3-flash 기준 dz
    piv_tr = tr[tr["model"].isin(["glm-5.3", "glm-5.3-flash"])].pivot_table(
        index="prompt_id", columns="model", values="text", aggfunc="first"
    ).dropna()
    tr_pair_ref = pair_dz(piv_tr["glm-5.3"].tolist(), piv_tr["glm-5.3-flash"].tolist())

    # 로드된 3개 설정 데이터
    loaded = {}
    all_pids = set()
    for name, path in RUNS:
        if not path.exists():
            continue
        df = pd.read_parquet(path)
        loaded[name] = df
        all_pids.update(df["prompt_canon"].astype(str))

    # Open Pool v18에서 해당 30 프롬프트의 glm-5.3만 필터 로드 (pyarrow filters -> 초경량!)
    pool_g53 = pd.read_parquet(
        ROOT / "data/aug_pairs/open_pool_20261130/ntl_open_pool.parquet",
        columns=["prompt_canon", "model", "text", "gen_reasoning", "source_dataset"],
        filters=[("model", "=", "glm-5.3"), ("prompt_canon", "in", sorted(all_pids))],
    )
    mb_g53 = pd.read_csv(ROOT / "data/aug_pairs/markbarney_five_models_1k/passages.csv", usecols=["prompt_id", "model", "text"])
    mb_g53 = mb_g53[(mb_g53["model"] == "glm-5.3") & (mb_g53["prompt_id"].astype(str).isin(all_pids))].rename(columns={"prompt_id": "prompt_canon"})
    ref_g53_map = {}
    for _, r in pool_g53.iterrows():
        ref_g53_map.setdefault(str(r["prompt_canon"]), str(r["text"]))
    for _, r in mb_g53.iterrows():
        ref_g53_map.setdefault(str(r["prompt_canon"]), str(r["text"]))

    # train-only 4-view SVC + word+char LR
    y_tr = np.array([L2I[m] for m in tr["model"]])
    sgkf = StratifiedGroupKFold(n_splits=5)
    all_eval_texts = []
    slices = {}
    for name, df in loaded.items():
        ok = df[(df["status"] == "ok") & (df["format_ok"] == True)].reset_index(drop=True)
        s0 = len(all_eval_texts)
        all_eval_texts.extend(ok["text"].tolist())
        slices[name] = (s0, len(all_eval_texts), ok)

    X_tr_4v, X_ev_4v = build_4view(tr["text"].tolist(), all_eval_texts)
    oof_svc = np.zeros((len(tr), len(LABELS)))
    for ti, vi in sgkf.split(X_tr_4v, y_tr, groups=tr["prompt_id"]):
        oof_svc[vi] = LinearSVC(C=0.1, random_state=0).fit(X_tr_4v[ti], y_tr[ti]).decision_function(X_tr_4v[vi])
    tr_rec_svc = float(np.mean(oof_svc.argmax(axis=1)[y_tr == li] == li))
    sc_ev = LinearSVC(C=0.1, random_state=0).fit(X_tr_4v, y_tr).decision_function(X_ev_4v)

    vw = TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=100_000, sublinear_tf=True, lowercase=False)
    vc = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), min_df=3, max_features=200_000, sublinear_tf=True, lowercase=False)
    X_tr_lr = sp.hstack([vw.fit_transform(tr["text"]), vc.fit_transform(tr["text"])], format="csr")
    oof_lr = np.zeros(len(tr), dtype=int)
    for ti, vi in sgkf.split(X_tr_lr, y_tr, groups=tr["prompt_id"]):
        oof_lr[vi] = LogisticRegression(C=2.0, max_iter=2000).fit(X_tr_lr[ti], y_tr[ti]).predict(X_tr_lr[vi])
    tr_rec_lr = float(np.mean(oof_lr[y_tr == li] == li))
    pr_ev_lr = LogisticRegression(C=2.0, max_iter=2000).fit(X_tr_lr, y_tr).predict(
        sp.hstack([vw.transform(all_eval_texts), vc.transform(all_eval_texts)], format="csr")
    )

    tr_mk = marker_summary(tr_flash)
    print(f"=== 기준 train glm-5.3-flash (n=150, SVC OOF={tr_rec_svc:.3f}, LR OOF={tr_rec_lr:.3f}) ===")
    print("  markers:", tr_mk)
    print("  train pair dz (glm-5.3 vs flash):", tr_pair_ref)

    out = {"train_ref_markers": tr_mk, "train_pair_dz": tr_pair_ref, "configs": {}}
    for name, df in loaded.items():
        s0, s1, ok = slices[name]
        sc = sc_ev[s0:s1]
        lr_p = pr_ev_lr[s0:s1]
        preds = sc.argmax(axis=1)
        rec_svc = float(np.mean(preds == li)) if len(ok) else 0.0
        rec_lr = float(np.mean(lr_p == li)) if len(ok) else 0.0
        # GLM 가족 인식률 (glm-5.3 또는 glm-5.3-flash)
        fam_svc = float(np.mean(np.isin(preds, [L2I["glm-5.3"], L2I["glm-5.3-flash"]]))) if len(ok) else 0.0
        mk = marker_summary(ok["text"].tolist())
        d_auc = drift_auc(tr_flash, ok["text"].tolist())
        # 같은 프롬프트 glm-5.3 대비 dz
        pa, pb = [], []
        for _, r in ok.iterrows():
            pid = str(r["prompt_canon"])
            if pid in ref_g53_map:
                pa.append(ref_g53_map[pid])
                pb.append(str(r["text"]))
        p_dz = pair_dz(pa, pb) if len(pa) >= 5 else {"n_pairs": len(pa)}
        top4 = [(LABELS[k], round(v / len(ok), 3)) for k, v in Counter(preds).most_common(4)] if len(ok) else []
        info = {
            "total": int(len(df)),
            "ok": int((df["status"] == "ok").sum()),
            "format_ok": int(len(ok)),
            "served_models": ok["served_model"].value_counts().to_dict(),
            "latency_med": round(float(ok["latency_s"].median()), 1) if len(ok) else None,
            "reasoning_tok_med": round(float(ok["reasoning_tokens"].median()), 1) if len(ok) else None,
            "drift_auc": d_auc,
            "rec_svc": round(rec_svc, 4),
            "fid_svc": round(rec_svc / max(tr_rec_svc, 1e-6), 3),
            "fam_glm_svc": round(fam_svc, 4),
            "rec_lr": round(rec_lr, 4),
            "fid_lr": round(rec_lr / max(tr_rec_lr, 1e-6), 3),
            "top4_svc": top4,
            "markers": mk,
            "pair_dz_vs_ref_glm53": p_dz,
        }
        out["configs"][name] = info
        print(f"\n[{name}] fmt_ok={len(ok)}/{len(df)} | drift={d_auc} | fid_svc={info['fid_svc']} (fam={fam_svc:.3f}) | fid_lr={info['fid_lr']} | top4={top4}")
        print(f"  em={mk.get('df_em_dash')} (sp={mk.get('df_spaced_em_dash')}), semi={mk.get('df_semicolon')}, colon={mk.get('df_colon')}, apos'={mk.get('df_straight_apos')}, hyph={mk.get('df_hyphen_word')}, sl={mk.get('sent_len_mean')}, wl={mk.get('word_len_mean')}")
        print(f"  pair dz vs ref glm-5.3: {p_dz}")

    OUT_JSON.write_text(json.dumps(out, ensure_ascii=False, indent=2))
    print(f"\n저장 완료 -> {OUT_JSON}")


if __name__ == "__main__":
    main()
