"""실험 14-H14: 같은 프롬프트 짝 데이터 (design.md 3.1절, 4장 E-ext). CPU만 씁니다. 대회 지문 원문은 출력하지 않습니다.

입력(읽기만): data/aug_pairs/matched_v14/ 의 triples_fable_glm53_flash_v14.parquet, pair_glm53_flash_matched_clean.parquet,
             pair_gemini37_38_matched_clean.parquet, data/name-that-llm/train.csv. 정규화는 analysis_corpus/common.py norm(고치지 않음).
종류: FG = triples (claude-fable-5, glm-5.3), FF = triples (claude-fable-5, glm-5.3-flash), GF = GF 파일 (glm-5.3, glm-5.3-flash),
      GM = gemini 파일 (gemini-3.7-flash, gemini-3.8-flash).
거르기 (종류별로 셈): (1) norm(text)가 train 2,699행의 norm과 같은 행, (2) flag_near_train_prompt 또는 flag_train_prompt_regen이 참인 행
  (열이 있는 파일만), (3) 빈 텍스트, (4) 그 종류의 두 라벨이 다 남지 않은 프롬프트. 어느 종류든 프롬프트가 5%를 넘게 빠지면 멈춥니다(종료 코드 5).
보류 (E-ext): np.random.default_rng(14014)로 triples 300(FG·FF 두 라벨쌍이 모두 남은 프롬프트) → GF 300 → GM 300 프롬프트를 차례로 뽑습니다
  (후보 = 거르기를 통과한 프롬프트를 정렬한 목록에서 이미 뽑힌 프롬프트를 뺀 것, rng.choice(n, 300, replace=False)).
  보류 프롬프트의 prompt_canon은 모든 종류의 학습에서 뺍니다(다른 파일의 같은 prompt_canon 행 포함).
  E-ext 행 = triples 보류 프롬프트의 FG·FF 행, GF 보류 프롬프트의 GF 행, GM 보류 프롬프트의 GM 행.
E-ext 고정 사각 묶음: rng 14015, 종류 FG, FF, GF, GM 차례로 그 종류 보류 프롬프트(정렬) 300개를 rng.permutation으로 섞어 앞에서부터 두 개씩
  = 종류당 150개. 사각 묶음 = [(p1, A), (p1, B), (p2, A), (p2, B)]의 E-ext 고유 행 위치(eext_rows 순서).
저장: out/v14/H14/pairs/pairs_train.parquet, pairs_heldout.parquet (열 kind, prompt_canon, model, text, source_dataset, sha1;
  종류 → prompt_canon → 라벨 A, B 순서. triples의 fable 행은 FG와 FF에 한 번씩 들어갑니다), eext_squares.json, manifest.json.
점검: T7 누수 (학습·보류 행의 norm이 train과 겹치는 수, 학습 행에 보류 prompt_canon 수, 학습·보류 텍스트 sha1 겹침 수),
  결정성 (같은 코드로 임시 폴더에 한 번 더 만들어 네 파일 md5 비교).

사용: .venv/bin/python -I -W ignore analysis_v14/H14_pair_supcon/h14_data.py
"""
import hashlib
import json
import shutil
import sys
import tempfile
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
sys.path.insert(0, str(ROOT / "analysis_corpus"))
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from common import norm  # noqa: E402  (analysis_corpus/common.py, 고치지 않음)

SRC = ROOT / "data/aug_pairs/matched_v14"
FILES = {"TRI": "triples_fable_glm53_flash_v14.parquet", "GF": "pair_glm53_flash_matched_clean.parquet",
         "GM": "pair_gemini37_38_matched_clean.parquet"}
FABLE, GLM, FLASH, G37, G38 = "claude-fable-5", "glm-5.3", "glm-5.3-flash", "gemini-3.7-flash", "gemini-3.8-flash"
KINDS = {"FG": ("TRI", FABLE, GLM), "FF": ("TRI", FABLE, FLASH), "GF": ("GF", GLM, FLASH), "GM": ("GM", G37, G38)}
KIND_ORDER = ["FG", "FF", "GF", "GM"]
N_HELD, HELD_SEED, EEXT_SEED, EEXT_PER_KIND = 300, 14014, 14015, 150
MAX_DROP = 0.05
OUT = ROOT / "out/v14/H14/pairs"
COLS = ["kind", "prompt_canon", "model", "text", "source_dataset", "sha1"]


def md5(p):
    return hashlib.md5(Path(p).read_bytes()).hexdigest()


def sha1(s):
    return hashlib.sha1(s.encode("utf-8")).hexdigest()


def build(out_dir, verbose=True):
    say = print if verbose else (lambda *a, **k: None)
    train = pd.read_csv(ROOT / "data/name-that-llm/train.csv")
    assert len(train) == 2699
    train_norm = set(train.text.astype(str).map(norm))
    raw = {g: pd.read_parquet(SRC / f) for g, f in FILES.items()}
    src_md5 = {f: md5(SRC / f) for f in FILES.values()}
    stats, keep_rows = {}, {}
    say("== 3.1 거르기 (종류별, 행 수는 그 종류 두 라벨의 행)")
    say(f"{'종류':<4} {'파일':<42} {'행':>6} {'(1)train':>9} {'(2)flag':>8} {'(3)빈':>6} {'프롬프트':>8} {"뺀 프롬프트":>6} {'남은':>6} {'뺀 비율':>8}")
    for kind in KIND_ORDER:
        g, a, b = KINDS[kind]
        d = raw[g]
        d = d[d.model.isin([a, b])].copy()
        d["text"] = d.text.astype(str)
        n_rows, n_prompts = len(d), d.prompt_canon.nunique()
        assert d.groupby(["prompt_canon", "model"]).size().max() == 1, (kind, "프롬프트·라벨당 행이 하나가 아님")
        m1 = d.text.map(norm).isin(train_norm)
        m2 = np.zeros(len(d), bool)
        for c in ("flag_near_train_prompt", "flag_train_prompt_regen"):
            if c in d.columns:
                m2 |= d[c].fillna(False).astype(bool).values
        m3 = d.text.str.strip().eq("")
        bad = m1.values | m2 | m3.values
        d2 = d[~bad]
        both = d2.groupby("prompt_canon").model.nunique()
        ok_prompts = set(both[both == 2].index)
        d3 = d2[d2.prompt_canon.isin(ok_prompts)]
        drop_frac = 1 - len(ok_prompts) / n_prompts
        stats[kind] = dict(file=FILES[g], labels=[a, b], rows=n_rows, prompts=n_prompts, drop_train_norm=int(m1.sum()), drop_flag=int(m2.sum()),
                           drop_empty=int(m3.sum()), drop_prompts_unpaired=int(n_prompts - len(ok_prompts) - (n_prompts - d2.prompt_canon.nunique())),
                           prompts_lost=int(n_prompts - len(ok_prompts)), prompts_kept=len(ok_prompts), rows_kept=len(d3), drop_frac=round(drop_frac, 6))
        say(f"{kind:<4} {FILES[g]:<42} {n_rows:>6} {int(m1.sum()):>9} {int(m2.sum()):>8} {int(m3.sum()):>6} {n_prompts:>8} "
            f"{n_prompts - len(ok_prompts):>6} {len(ok_prompts):>6} {drop_frac:>8.2%}")
        keep_rows[kind] = d3
    over = [k for k in KIND_ORDER if stats[k]["drop_frac"] > MAX_DROP]
    if over:
        say(f"멈춤: 프롬프트가 5%를 넘게 빠진 종류 {over} (설계 3.1절: S2에 ask)")
        return None, stats
    say("5% 규칙: 모든 종류 통과 (뺀 비율 최대 " + f"{max(stats[k]['drop_frac'] for k in KIND_ORDER):.2%})")

    # 보류 프롬프트
    rng = np.random.default_rng(HELD_SEED)
    held = {}
    tri_cands = sorted(set(keep_rows["FG"].prompt_canon) & set(keep_rows["FF"].prompt_canon))
    taken = set()
    for grp, cands in (("TRI", tri_cands), ("GF", sorted(set(keep_rows["GF"].prompt_canon))), ("GM", sorted(set(keep_rows["GM"].prompt_canon)))):
        cands = [p for p in cands if p not in taken]
        pick = rng.choice(len(cands), N_HELD, replace=False)
        held[grp] = sorted(cands[i] for i in pick)
        taken |= set(held[grp])
    held_all = set().union(*held.values())
    assert len(held_all) == 3 * N_HELD
    say(f"== 보류 프롬프트 (rng {HELD_SEED}): triples {len(held['TRI'])} (후보 {len(tri_cands)}), GF {len(held['GF'])}, GM {len(held['GM'])} | 서로 다른 prompt_canon {len(held_all)}")

    tr_parts, ho_parts = [], []
    say(f"{'종류':<4} {'남은 프롬프트':>10} {'보류(E-ext)':>11} {'보류 때문에 학습에서 뺀':>20} {'학습 프롬프트':>12} {'학습 행':>8} {'E-ext 행':>8}")
    for kind in KIND_ORDER:
        g, a, b = KINDS[kind]
        d = keep_rows[kind]
        ho = d[d.prompt_canon.isin(set(held[g]))]
        tr = d[~d.prompt_canon.isin(held_all)]
        removed_other = d.prompt_canon.isin(held_all).sum() // 2 - ho.prompt_canon.nunique()
        stats[kind].update(heldout_prompts=int(ho.prompt_canon.nunique()), train_prompts=int(tr.prompt_canon.nunique()),
                           train_rows=len(tr), heldout_rows=len(ho), removed_for_other_heldout=int(removed_other))
        say(f"{kind:<4} {d.prompt_canon.nunique():>10} {ho.prompt_canon.nunique():>11} {removed_other:>20} {tr.prompt_canon.nunique():>12} {len(tr):>8} {len(ho):>8}")
        for part, lst in ((tr, tr_parts), (ho, ho_parts)):
            p = part[["prompt_canon", "model", "text", "source_dataset"]].copy()
            p.insert(0, "kind", kind)
            p["_m"] = (p.model == b).astype(int)  # 라벨 A = 0, B = 1
            lst.append(p.sort_values(["prompt_canon", "_m"], kind="mergesort").drop(columns="_m"))
    tr = pd.concat(tr_parts, ignore_index=True)
    ho = pd.concat(ho_parts, ignore_index=True)
    for d in (tr, ho):
        d["sha1"] = d.text.map(sha1)
    tr, ho = tr[COLS].reset_index(drop=True), ho[COLS].reset_index(drop=True)
    assert len(tr) % 2 == 0 and len(ho) % 2 == 0

    # E-ext 고유 행과 고정 사각 묶음
    eext_rows = list(dict.fromkeys(ho.sha1))
    pos = {s: i for i, s in enumerate(eext_rows)}
    rng2 = np.random.default_rng(EEXT_SEED)
    squares = []
    for kind in KIND_ORDER:
        g, a, b = KINDS[kind]
        hk = ho[ho.kind == kind]
        look = {(p, m): s for p, m, s in zip(hk.prompt_canon, hk.model, hk.sha1)}
        prompts = sorted(hk.prompt_canon.unique())
        assert len(prompts) == N_HELD
        perm = rng2.permutation(len(prompts))
        for j in range(EEXT_PER_KIND):
            p1, p2 = prompts[perm[2 * j]], prompts[perm[2 * j + 1]]
            squares.append([kind, pos[look[(p1, a)]], pos[look[(p1, b)]], pos[look[(p2, a)]], pos[look[(p2, b)]]])
    say(f"== E-ext: 행 {len(ho):,}개 (고유 텍스트 {len(eext_rows):,}개), 고정 사각 묶음 {len(squares)}개 (rng {EEXT_SEED}, 종류당 {EEXT_PER_KIND})")

    out_dir.mkdir(parents=True, exist_ok=True)
    tr.to_parquet(out_dir / "pairs_train.parquet", index=False, compression="zstd")
    ho.to_parquet(out_dir / "pairs_heldout.parquet", index=False, compression="zstd")
    json.dump({"kinds": KIND_ORDER, "labels": {k: list(KINDS[k][1:]) for k in KIND_ORDER}, "seed": EEXT_SEED,
               "eext_rows": eext_rows, "squares": squares}, open(out_dir / "eext_squares.json", "w"), indent=0)

    # T7 누수
    t7 = dict(train_rows_norm_in_train=int(tr.text.map(norm).isin(train_norm).sum()),
              heldout_rows_norm_in_train=int(ho.text.map(norm).isin(train_norm).sum()),
              train_rows_with_heldout_prompt=int(tr.prompt_canon.isin(held_all).sum()),
              train_heldout_sha1_overlap=int(len(set(tr.sha1) & set(ho.sha1))))
    manifest = dict(
        made="analysis_v14/H14_pair_supcon/h14_data.py", design="analysis_v14/H14_pair_supcon/design.md 3.1",
        sources={f: m for f, m in src_md5.items()}, train_csv_md5=md5(ROOT / "data/name-that-llm/train.csv"),
        kinds={k: stats[k] for k in KIND_ORDER}, heldout_seed=HELD_SEED, eext_seed=EEXT_SEED, n_heldout_per_group=N_HELD,
        heldout_prompts={g: held[g] for g in ("TRI", "GF", "GM")},
        square_order_seed="np.random.default_rng(14000 + lora_stage2_seed) (노트북 train_stage)",
        files={f: md5(out_dir / f) for f in ("pairs_train.parquet", "pairs_heldout.parquet", "eext_squares.json")},
        rows=dict(train=len(tr), heldout=len(ho), eext_unique=len(eext_rows), eext_squares=len(squares)), T7=t7)
    json.dump(manifest, open(out_dir / "manifest.json", "w"), indent=1, ensure_ascii=False)
    return manifest, stats


def main():
    t0 = time.time()
    print("### H14 data 시작", time.strftime("%F %T"), flush=True)
    for f in FILES.values():
        print("입력", f, "md5", md5(SRC / f))
    man, stats = build(OUT)
    if man is None:
        print("### H14 data 멈춤 (5% 규칙)", flush=True)
        sys.exit(5)
    print("== T7 누수 점검 (기대 모두 0)")
    for k, v in man["T7"].items():
        print(f"  T7 {k}: {v}")
    t7_ok = all(v == 0 for v in man["T7"].values())
    print("  T7", "통과" if t7_ok else "어긋남")
    print("== 파일 md5")
    for f, m in man["files"].items():
        print(f"  {f}: {m} ({(OUT / f).stat().st_size / 1e6:.1f}MB)")
    print(f"  manifest.json: {md5(OUT / 'manifest.json')}")
    tmp = Path(tempfile.mkdtemp(prefix="h14data_", dir=str(OUT.parent)))
    try:
        man2, _ = build(tmp, verbose=False)
        same = man2["files"] == man["files"] and md5(tmp / "manifest.json") == md5(OUT / "manifest.json")
        print("== 결정성: 두 번 만든 파일 md5 같음:", same, {f: m == man["files"][f] for f, m in man2["files"].items()})
    finally:
        shutil.rmtree(tmp, ignore_errors=True)  # 이 스크립트가 만든 임시 폴더만 지움
    if not (t7_ok and same):
        print("### H14 data 실패 (T7 또는 결정성)", flush=True)
        sys.exit(1)
    print(f"### H14 data 끝 ({(time.time() - t0) / 60:.1f}분)", flush=True)


if __name__ == "__main__":
    main()
