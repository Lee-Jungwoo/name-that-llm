"""실험 14-H49 P0-0 (CPU, 설계 3.2·3.3절과 4장). 지문 원문은 출력하지 않습니다.

모드
  arms  : 3.2·3.3절 군 데이터 -> out/v14/H49/arms.npz (군마다 행 번호·라벨·출처 표시, 텍스트는 원본 파일에서 다시 읽음).
          N과 단계별 제거 수를 출력. 3.2절 5번에서 우리 풀 밖 행의 5% 넘게 빠지면 arms.npz를 쓰지 않고 "== H49 ARMS STOP =="로 멈춤.
          끝 표시 "== H49 ARMS DONE ==". 이미 arms.npz가 있으면 덮어쓰지 않고 멈춤(지우고 다시 하려면 직접 판단).
  audit : 4장 A1~A7 -> out/v14/H49/p00_audit.json (로그는 run 쪽에서 logs/p00_audit.log로). 끝 표시 "== H49 AUDIT DONE ==".
사용: OMP_NUM_THREADS=4 $PY -I analysis_v14/H49_cleanpool/p00_audit.py arms|audit
"""
import json
import sys
import time
import traceback
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import h49_data as D  # noqa: E402

ROOT = D.ROOT
OUT = ROOT / "out/v14/H49"
ARMS = OUT / "arms.npz"
T0 = time.time()


def say(*a):
    print(f"[{(time.time() - T0) / 60:6.1f}분]", *a, flush=True)


def mode_arms():
    OUT.mkdir(parents=True, exist_ok=True)
    if ARMS.exists():
        say(f"{ARMS} 이미 있음: 덮어쓰지 않습니다. (md5 {D.md5(ARMS)})")
        print("== H49 ARMS STOP ==", flush=True)
        sys.exit(3)
    res = D.build_arms(say=say)
    if "stop" in res:
        say("멈춤:", res["stop"], "-> S2에 ask")
        print("== H49 ARMS STOP ==", flush=True)
        sys.exit(3)
    a = res["arrays"]
    np.savez(str(ARMS) + ".tmp.npz", **a)
    Path(str(ARMS) + ".tmp.npz").replace(ARMS)
    hy, cy = np.bincount(a["h49_y"], minlength=D.K), np.bincount(a["c_y"], minlength=D.K)
    say("라벨별 행 수 (H49 / C): " + ", ".join(f"{l} {hy[i]:,}/{cy[i]:,}" for i, l in enumerate(D.LABELS)))
    say(f"H49 군 중 우리 풀에 있는 행 {int(a['h49_inpool'].sum()):,} / 없는 행 {int((~a['h49_inpool']).sum()):,}")
    say(f"C 군: default_rng({D.C_SEED}).choice({D.N_STAGE1:,}, {int(a['N']):,}, replace=False) 정렬 | 첫 5개 위치 {a['c_idx'][:5].tolist()}")
    say(f"digest H49 {a['h49_digest']} | C {a['c_digest']}")
    say(f"저장 {ARMS} ({ARMS.stat().st_size:,}B, md5 {D.md5(ARMS)})")
    print("== H49 ARMS DONE ==", flush=True)


def q(v, qs=(50, 90, 99, 100)):
    v = np.asarray(v, dtype=np.float64)
    return {str(k): float(np.percentile(v, k)) for k in qs} | {"mean": float(v.mean())} if len(v) else {}


def top(s, n):
    return {str(k): int(v) for k, v in pd.Series(s).value_counts().head(n).items()}


def mode_audit():
    R = {}
    tr = D.load_train()
    trn = set(tr.text.map(D.norm))
    z = np.load(ARMS)
    N = int(z["N"])
    # ---- A1
    say("== A1 메타데이터·라이선스·크기 ==")
    A1 = {}
    for p in [D.V5_PATH, ROOT / "data/nlm-matched-clean/nlm_pool_v2.parquet", ROOT / "data/nlm-matched-clean/nlm_matched_clean.parquet",
              ROOT / "data/nlm-matched-clean/dataset-metadata.json", D.POOL_PATH, ROOT / "data/open-pool-v13/ntl_open_pool.parquet",
              ROOT / "data/open-pool-v13/dataset-metadata.json"]:
        A1[str(p.relative_to(ROOT))] = dict(bytes=p.stat().st_size, md5=D.md5(p))
        say(f"  {p.relative_to(ROOT)}: {p.stat().st_size:,}B md5 {A1[str(p.relative_to(ROOT))]['md5']}")
    for mp in [ROOT / "data/nlm-matched-clean/dataset-metadata.json", ROOT / "data/open-pool-v13/dataset-metadata.json"]:
        m = json.loads(mp.read_text())
        m = m.get("info", m)
        lic = m.get("licenses")
        A1[f"{mp.parent.name}_license"] = lic
        A1[f"{mp.parent.name}_title"] = m.get("title")
        desc = str(m.get("description", ""))
        hits = [ln.strip()[:200] for ln in desc.splitlines() if "licen" in ln.lower()][:6]
        A1[f"{mp.parent.name}_license_lines"] = hits
        say(f"  {mp.parent.name} 메타데이터: title {m.get('title')} | licenses {lic} | 설명 중 라이선스 언급 줄 {len(hits)}개: {hits}")
    R["A1"] = A1

    # ---- 데이터 읽기
    s1, p18, drop86 = D.stage1_pool(tr, D.load_pool_raw(("id", "text", "model", "prompt_group", "source_dataset", "flag_train_prompt_regen",
                                                          "flag_near_train_prompt", "flag_kb_proxy", "flag_kb_proxy_after_ruling")), say=say)
    s1["n"] = s1.text.map(D.norm)
    s1n = dict(zip(s1.n, range(len(s1))))
    v5 = pd.read_parquet(D.V5_PATH)
    v5["text"] = v5.text.astype(str)
    v5["n"] = v5.text.map(D.norm)
    v2 = pd.read_parquet(ROOT / "data/nlm-matched-clean/nlm_pool_v2.parquet", columns=["text", "model"])
    mc = pd.read_parquet(ROOT / "data/nlm-matched-clean/nlm_matched_clean.parquet", columns=["text", "model"])
    v18 = pd.read_parquet(ROOT / "data/open-pool-v13/ntl_open_pool.parquet", columns=["text", "model"])
    for d in (v2, mc, v18):
        d["n"] = d.text.astype(str).map(D.norm)
    harm = v5.iloc[z["h49_row"]].reset_index(drop=True)
    carm = s1.iloc[z["c_idx"]].reset_index(drop=True)
    assert len(harm) == len(carm) == N

    # ---- A2
    say("== A2 라벨 대응·라벨별 행 수 ==")
    sets = {"ours_stage1": s1.model, "v5": v5.model, "v2": v2.model, "matched_clean": mc.model, "H49": harm.model, "C": carm.model}
    A2 = dict(label_names_equal_train={k: bool(set(v.unique()) <= set(D.LABELS)) for k, v in sets.items()},
              train_labels_equal=bool(set(tr.model) == set(D.LABELS)), counts={})
    for k, v in sets.items():
        c = v.value_counts()
        A2["counts"][k] = {l: int(c.get(l, 0)) for l in D.LABELS}
    say("  라벨 이름이 train 18라벨 안인가: " + str(A2["label_names_equal_train"]))
    say("  라벨 | " + " | ".join(sets))
    for l in D.LABELS:
        say(f"  {l:24s} | " + " | ".join(f"{A2['counts'][k][l]:,}" for k in sets))
    R["A2"] = A2

    # ---- A3
    say("== A3 누수 ==")
    d86n = set(drop86.text.map(D.norm))
    trp = set(tr.prompt_id.astype(str))
    A3 = dict(train_text_equal={k: int(d.n.isin(trn).sum()) for k, d in (("v5", v5), ("v2", v2), ("matched_clean", mc))},
              prompt_key_eq_train=int(v5.prompt_key.astype(str).isin(trp).sum()),
              prompt_key_tail_eq_train=int(v5.prompt_key.astype(str).str.split(":").str[-1].isin(trp).sum()),
              v5_in_drop86=int(v5.n.isin(d86n).sum()), drop86=len(drop86))
    say(f"  train 정규화 텍스트 같음: {A3['train_text_equal']} | v5 prompt_key = train prompt_id {A3['prompt_key_eq_train']} "
        f"(':' 마지막 부분 기준 {A3['prompt_key_tail_eq_train']}) | v5 중 86행과 norm 같음 {A3['v5_in_drop86']} (86행 = {len(drop86)})")
    space = D.LeakSpace(tr, p18.text.tolist())
    v5_inpool = v5.n.isin(set(s1.n)).values
    sp_in, mc_in = space.score(v5.text.values[v5_inpool])
    dist = {}
    for nm, (sv, mv) in {"v5_out_ours(5번 대상)": (z["leak_out_sim"], z["leak_out_maxcos"]), "v5_in_ours": (sp_in, mc_in),
                         "ours_sample_20k": (z["ours_sample_sim"], z["ours_sample_maxcos"])}.items():
        dist[nm] = dict(n=int(len(sv)), sim_train_prompt=q(sv, (50, 90, 99, 99.9, 100)), max_cos_train=q(mv, (50, 90, 99, 99.9, 100)),
                        over_sim=int((sv >= D.TAU_PROMPT).sum()), over_maxcos=int((mv >= D.TAU_MAXCOS).sum()),
                        over_any=int(((sv >= D.TAU_PROMPT) | (mv >= D.TAU_MAXCOS)).sum()))
        o = dist[nm]
        say(f"  {nm}: {o['n']:,}행 | sim_train_prompt 50/90/99/99.9/최대 " + "/".join(f"{o['sim_train_prompt'][k]:.4f}" for k in ("50", "90", "99", "99.9", "100"))
            + f" | max_cos_train " + "/".join(f"{o['max_cos_train'][k]:.4f}" for k in ("50", "90", "99", "99.9", "100"))
            + f" | ≥{D.TAU_PROMPT} {o['over_sim']:,}, ≥{D.TAU_MAXCOS} {o['over_maxcos']:,}, 둘 중 하나 {o['over_any']:,} ({100 * o['over_any'] / max(1, o['n']):.2f}%)")
    A3["leak_dist"] = dist
    A3["steps"] = {str(a): int(b) for a, b in zip(z["steps_name"], z["steps_n"])}
    R["A3"] = A3

    # ---- A4
    say("== A4 출처 ==")
    out_rows = ~v5_inpool
    in_src = s1.source_dataset.values[[s1n[n] for n in v5.n.values[v5_inpool]]]
    A4 = dict(v5_src_top30=top(v5.src, 30), v5_out_ours_src_top30=top(v5.src[out_rows], 30), v5_in_ours_source_dataset_top20=top(in_src, 20),
              H49_src_top30=top(harm.src, 30))
    for k, v in A4.items():
        say(f"  {k}: {v}")
    R["A4"] = A4

    # ---- A5
    say("== A5 교집합·차집합 ==")
    v5n = set(v5.n)
    ours_minus = s1[~s1.n.isin(v5n)]
    v18n = set(v18.n)
    A5 = dict(v5_and_ours=int(v5_inpool.sum()), v5_minus_ours=int(out_rows.sum()), ours_minus_v5=len(ours_minus),
              ours_minus_v5_by_label={l: int(c) for l, c in ours_minus.model.value_counts().items()},
              ours_minus_v5_source_top20=top(ours_minus.source_dataset, 20),
              ours_source_top20=top(s1.source_dataset, 20),
              v5_in_v18=int(v5.n.isin(v18n).sum()), v5_minus_v18=int((~v5.n.isin(v18n)).sum()), v18_minus_v5=int((~v18.n.isin(v5n)).sum()),
              H49_in_ours=int(z["h49_inpool"].sum()), H49_out_ours=int((~z["h49_inpool"]).sum()))
    for k, v in A5.items():
        say(f"  {k}: {v}")
    R["A5"] = A5

    # ---- A6
    say("== A6 플래그 ==")
    fl = ["flag_train_prompt_regen", "flag_near_train_prompt", "flag_kb_proxy", "flag_kb_proxy_after_ruling"]
    raw = D.load_pool_raw(("id", "model") + tuple(fl))
    A6 = dict(ours_raw={f: int(raw[f].fillna(False).astype(bool).sum()) for f in fl}, ours_stage1={f: int(s1[f].fillna(False).astype(bool).sum()) for f in fl})
    hin = harm.n.isin(s1n).values
    hpos = np.array([s1n[n] for n in harm.n.values[hin]])
    for f in ("flag_kb_proxy", "flag_kb_proxy_after_ruling"):
        A6[f"H49_{f}"] = dict(rows_in_ours=int(hin.sum()), flagged=int(s1[f].fillna(False).astype(bool).values[hpos].sum()),
                              frac_of_in_ours=float(s1[f].fillna(False).astype(bool).values[hpos].mean()))
        A6[f"C_{f}"] = dict(rows=N, flagged=int(carm[f].fillna(False).astype(bool).sum()), frac=float(carm[f].fillna(False).astype(bool).mean()))
    for k, v in A6.items():
        say(f"  {k}: {v}")
    R["A6"] = A6

    # ---- A7
    say("== A7 길이 (단어 수, v11 토크나이저 토큰 수 max_len 512) ==")
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(ROOT / "out/v11/H4/kaggle_ds/ntl_deb_base")
    A7 = {}
    for nm, d in (("H49", harm), ("C", carm), ("train", tr)):
        w = d.text.astype(str).str.split().str.len().values
        ids = tok(d.text.astype(str).tolist(), truncation=True, max_length=512)["input_ids"]
        tl = np.array([len(x) for x in ids])
        A7[nm] = dict(words=q(w), tokens=q(tl), trunc512=int((tl >= 512).sum()))
        say(f"  {nm}: 단어 50/90/99/최대 " + "/".join(f"{A7[nm]['words'][k]:.0f}" for k in ("50", "90", "99", "100"))
            + f" (평균 {A7[nm]['words']['mean']:.1f}) | 토큰 " + "/".join(f"{A7[nm]['tokens'][k]:.0f}" for k in ("50", "90", "99", "100"))
            + f" (평균 {A7[nm]['tokens']['mean']:.1f}) | 512 잘림 {A7[nm]['trunc512']}")
    R["A7"] = A7
    (OUT / "p00_audit.json").write_text(json.dumps(R, ensure_ascii=False, indent=1))
    say(f"저장 {OUT / 'p00_audit.json'}")
    print("== H49 AUDIT DONE ==", flush=True)


if __name__ == "__main__":
    m = sys.argv[1] if len(sys.argv) > 1 else ""
    assert m in ("arms", "audit"), m
    try:
        mode_arms() if m == "arms" else mode_audit()
    except SystemExit:
        raise
    except BaseException:
        traceback.print_exc()
        print("== H49 FAIL ==", flush=True)
        sys.exit(1)
