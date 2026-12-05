"""재는 일 v15-R8 준비: H22 학습 짝 표에서 "대리 후보와 본문이 같은 지문이 든 짝"을 세고 기대값 파일을 씁니다 (CPU, 모델 없음).

- 짝 표는 노트북 name_that_llm_v14_H22.ipynb의 h22_pair_table 함수 원문을 잘라 exec해 만듭니다(새로 쓰지 않음). 쌍별 최종 짝 수가 H22 설계 3.2절
  (gem 6,166 / glm 5,860 / fg53 4,704 / fgfl 5,940)과 같은지 확인합니다.
- 후보 파일 = out/v15/R7/proxy/r7_candidates_ids.parquet (R7 make_proxy.py가 쓴 정제 뒤 후보 전체 52,077행, 열 sha1 = 정규화 본문(소문자, 공백 하나) sha1).
- **빼는 범위(S1 결정 msg_4e5fe027b2ba, 12-05): 실제 대리 6,295행(in_h41 2,700 + in_r7_new 3,595)의 sha1.** 후보 전체(52,077행)로 셌을 때의 표도 참고로 찍습니다.
- 빼는 규칙(실행 사본의 R8 줄과 같은 식): 짝의 a 지문 또는 b 지문의 정규화 본문 sha1이 그 목록에 있으면 그 짝을 뺍니다.
- 쓰는 파일:
    analysis_v15/R8_xenc_clean/r8_expect.json        쌍별 (처음 / 뺀 짝 / 남은 짝 / 검증 짝 / 학습 짝). 실행 사본이 VM에서 같은 수를 확인합니다(T4c)
    out/v15/R8/inputs/r8_cand_sha1.parquet           실제 대리 6,295행의 sha1(열 sha1 하나). VM에 올리는 파일
사용: .venv/bin/python -I analysis_v15/R8_xenc_clean/prep_r8.py   (1코어, 1GB 아래, 1분 안)
"""
import ast
import hashlib
import json
import sys
import zlib
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
NB = ROOT / "name_that_llm_v14_H22.ipynb"
CAND = ROOT / "out/v15/R7/proxy/r7_candidates_ids.parquet"
PAIR_DIR = ROOT / "data/aug_pairs/matched_v14"
LOW = ROOT / "out/v14/H22/inputs/glm53_low_texts_pool.parquet"
OUT = ROOT / "out/v15/R8/inputs"
H22_FINAL = dict(gem=6166, glm=5860, fg53=4704, fgfl=5940)   # analysis_v14/H22_pair_xenc/design.md 3.2절
VAL_MOD = 20                                                  # 노트북 CFG["h22_val_mod"]


def norm_sha1(s):  # analysis_v15/R7_proxy_wide/make_proxy.py의 norm_sha1과 같은 식
    return hashlib.sha1(" ".join(str(s).lower().split()).encode("utf-8")).hexdigest()


# ---------------------------------------------------------------- 노트북 원문에서 상수와 h22_pair_table만 잘라 exec
cell = next("".join(c["source"]) for c in json.load(open(NB, encoding="utf-8"))["cells"] if "".join(c["source"]).startswith("# v14-H22: 쌍 교차 인코더 정의"))
tree = ast.parse(cell)
want_assign = {"H22_PAIRS", "H22_NAMES", "H22_TRIPLES", "H22_LOW"}
parts = [ast.get_source_segment(cell, n) for n in tree.body
         if (isinstance(n, ast.Assign) and getattr(n.targets[0], "id", None) in want_assign) or (isinstance(n, ast.FunctionDef) and n.name == "h22_pair_table")]
assert len(parts) == 5, len(parts)
train = pd.read_csv(ROOT / "data/name-that-llm/train.csv")
train["text"] = train["text"].astype(str)
g = dict(pd=pd, np=np, train=train, h22_find=lambda name: (LOW if name == LOW.name else PAIR_DIR / name))
exec("\n\n".join(parts), g)
PT, info = g["h22_pair_table"]()
NAMES = g["H22_NAMES"]
print(f"노트북 {NB.name} (md5 {hashlib.md5(NB.read_bytes()).hexdigest()})의 h22_pair_table 원문으로 만든 짝 표: {len(PT):,}짝")
for n in NAMES:
    print(f"  T4 {n}: {info[n]}")
assert {n: info[n]["final"] for n in NAMES} == H22_FINAL and all(info[n]["struct_ok"] for n in NAMES), "짝 수가 H22 설계 3.2절과 다릅니다."

# ---------------------------------------------------------------- 대리 후보
cand = pd.read_parquet(CAND)
assert len(cand) == 52077 and cand.sha1.is_unique, (len(cand), cand.sha1.nunique())
print(f"\n대리 후보 {CAND.relative_to(ROOT)} (md5 {hashlib.md5(CAND.read_bytes()).hexdigest()}): {len(cand):,}행, sha1 {cand.sha1.nunique():,}개 | "
      f"H41 2,700행 {int(cand.in_h41.sum()):,} / R7 새 행 {int(cand.in_r7_new.sum()):,} / 짝 파일과 본문이 겹친 후보 {int(cand.in_xenc_pairs.sum()):,}")
# sha1 식 확인: H41 2,700행과 R7 새 행의 본문으로 다시 계산한 sha1 = 후보 파일의 sha1
h41 = pd.read_parquet(ROOT / "out/v14/H41/proxy/h41_proxy.parquet")
new = pd.read_parquet(ROOT / "out/v15/R7/proxy/r7_proxy.parquet")
px = pd.concat([h41[["id", "text"]], new[["id", "text"]]], ignore_index=True)
ref = cand.set_index("id").sha1
same = bool((px.text.map(norm_sha1).values == ref.loc[px.id.astype(str)].values).all())
print(f"sha1 식 확인: 대리 행 {len(px):,}개(H41 {len(h41):,} + 새 행 {len(new):,})의 본문으로 다시 계산한 sha1 = 후보 파일의 sha1 → {same}")
assert same and set(h41.id.astype(str)) == set(cand.id[cand.in_h41]) and set(new.id.astype(str)) == set(cand.id[cand.in_r7_new])
SCOPES = {"proxy6295": set(cand.sha1[cand.in_h41 | cand.in_r7_new]), "cand52077": set(cand.sha1)}
assert len(SCOPES["proxy6295"]) == 6295
RES = {}
for scope, CS in SCOPES.items():  # ---------------------------------------------------------------- 빼기 (범위마다)
    print(f"\n######## 빼는 범위 {scope}: sha1 {len(CS):,}개" + (" (S1 결정 msg_4e5fe027b2ba, 실행에 씀)" if scope == "proxy6295" else " (참고: 처음 스펙의 후보 전체)"))

    PT["sha_a"], PT["sha_b"] = PT.ta.map(norm_sha1), PT.tb.map(norm_sha1)
    PT["cand_a"], PT["cand_b"] = PT.sha_a.isin(CS), PT.sha_b.isin(CS)
    PT["drop"] = PT.cand_a | PT.cand_b
    PT["val"] = PT.prompt_canon.map(lambda k: zlib.crc32(str(k).encode()) % VAL_MOD == 0)
    flag = cand.set_index("sha1")[["in_h41", "in_r7_new", "in_xenc_pairs", "model", "origin"]]
    hit = pd.concat([PT.loc[PT.cand_a, ["pair", "sha_a"]].rename(columns={"sha_a": "sha1"}), PT.loc[PT.cand_b, ["pair", "sha_b"]].rename(columns={"sha_b": "sha1"})])
    hit = hit.join(flag, on="sha1")
    e = dict(notebook_md5=hashlib.md5(NB.read_bytes()).hexdigest(), cand_md5=hashlib.md5(CAND.read_bytes()).hexdigest(), cand_rows=len(cand), scope=scope, scope_rows=len(CS), pairs={})
    print("\n| 쌍 | H22 짝 | a 지문이 후보 | b 지문이 후보 | 둘 다 | **뺀 짝** | 비율 | **남은 짝** | 검증 짝 (H22 → R8) | 학습 짝 (H22 → R8) |\n|---|:-:|:-:|:-:|:-:|:-:|:-:|:-:|:-:|:-:|")
    for n in NAMES + ["합"]:
        t = PT if n == "합" else PT[PT.pair == n]
        d = dict(first=len(t), cand_a=int(t.cand_a.sum()), cand_b=int(t.cand_b.sum()), both=int((t.cand_a & t.cand_b).sum()), dropped=int(t["drop"].sum()),
                 kept=int((~t["drop"]).sum()), val_h22=int(t.val.sum()), val=int((t.val & ~t["drop"]).sum()), train_h22=int((~t.val).sum()),
                 train=int((~t.val & ~t["drop"]).sum()))
        e["pairs" if n != "합" else "total"] = {**e.get("pairs", {}), n: d} if n != "합" else d
        print(f"| {n} | {d['first']:,} | {d['cand_a']:,} | {d['cand_b']:,} | {d['both']:,} | **{d['dropped']:,}** | {d['dropped'] / d['first']:.4f} | **{d['kept']:,}** | "
              f"{d['val_h22']:,} → {d['val']:,} | {d['train_h22']:,} → {d['train']:,} |")
    print(f"\n뺀 짝에 든 후보 지문(짝 표 지문 기준, 겹쳐 셈 없음) {hit.sha1.nunique():,}개: H41 2,700행에 든 것 {int(hit.drop_duplicates('sha1').in_h41.sum())}, "
          f"R7 새 행에 든 것 {int(hit.drop_duplicates('sha1').in_r7_new.sum())} (기대 0), 그 밖의 후보 {int((~hit.drop_duplicates('sha1').in_h41 & ~hit.drop_duplicates('sha1').in_r7_new).sum())}")
    print("  후보 라벨별:", hit.drop_duplicates("sha1").model.value_counts().to_dict())
    print("  후보 출처별:", hit.drop_duplicates("sha1").origin.value_counts().to_dict())
    print(f"  후보 파일의 in_xenc_pairs(짝 파일 다섯 개의 모든 행 기준) {int(cand.in_xenc_pairs.sum()):,}개 중 짝 표(정제 뒤 22,670짝)의 지문인 것 {int(cand.sha1[cand.in_xenc_pairs].isin(set(PT.sha_a) | set(PT.sha_b)).sum()):,}개")
    assert hit.drop_duplicates("sha1").in_xenc_pairs.all() and int(hit.drop_duplicates("sha1").in_r7_new.sum()) == 0
    steps = int(np.ceil(np.ceil(e["total"]["train"] / 4) / 4))
    e["steps"] = steps
    print(f"학습 스텝(마이크로 배치 4짝 × 누적 4, 1 epoch): {steps:,} (H22 1,341)")
    KEEP = PT[~PT["drop"]]
    left = (set(KEEP.sha_a) | set(KEEP.sha_b)) & CS
    print(f"남은 짝 {len(KEEP):,}개의 지문 {len(set(KEEP.sha_a) | set(KEEP.sha_b)):,}개 중 후보와 본문이 같은 것 {len(left)}개 (기대 0)")
    assert not left
    e["hit_texts"] = dict(n=int(hit.sha1.nunique()), in_h41=int(hit.drop_duplicates("sha1").in_h41.sum()))

    RES[scope] = e
exp, CS = RES["proxy6295"], SCOPES["proxy6295"]
exp["ref_cand52077"] = dict(total=RES["cand52077"]["total"], steps=RES["cand52077"]["steps"])

OUT.mkdir(parents=True, exist_ok=True)
pd.DataFrame(dict(sha1=sorted(CS))).to_parquet(OUT / "r8_cand_sha1.parquet", index=False)
exp["cand_sha1_file_md5"] = hashlib.md5((OUT / "r8_cand_sha1.parquet").read_bytes()).hexdigest()
(HERE / "r8_expect.json").write_text(json.dumps(exp, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
print(f"\n저장: {(OUT / 'r8_cand_sha1.parquet').relative_to(ROOT)} ({(OUT / 'r8_cand_sha1.parquet').stat().st_size:,}바이트, md5 {exp['cand_sha1_file_md5']}), "
      f"{(HERE / 'r8_expect.json').relative_to(ROOT)}")
print("### R8 PREP 끝")
