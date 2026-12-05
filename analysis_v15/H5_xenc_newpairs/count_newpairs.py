"""실험 v15-H5 1단계 (CPU): 새 공개 행(out/v15/H4/h4_new_rows.parquet)에서 H22 규칙으로 만들 수 있는 짝 수를 쌍별로 셉니다.
규칙 = analysis_v14/H22_pair_xenc/s2_ref.py 4장 그대로: 같은 프롬프트 키 안에 쌍의 a 라벨 텍스트 1개·b 라벨 텍스트 1개면 짝 하나.
더한 것(과제 카드): prompt_key가 'row:'로 시작하면(프롬프트 정보 없음) 짝을 만들지 않음.
빼는 것(s2_ref와 같음): glm-5.3 쪽 텍스트가 glm-5.3 low 목록(짝 파일·풀의 gen_reasoning == "low")에 있음, train 정규화 본문과 같음.
더 빼는 것(H5 고유, 겹침 방지): 텍스트가 기존 짝 파일·3자 짝 파일 텍스트와 같음, 프롬프트 키가 기존 짝 파일 prompt_canon과 같음.
참고로 '한 프롬프트에 a·b가 여러 개면 모든 조합' 수도 찍습니다(규칙 밖, 상한).
문턱: 새 짝 합 < R8 clean 짝 22,445의 10%(2,245)면 GPU를 쓰지 않음.
사용: nice -n 10 .venv/bin/python -I -W ignore analysis_v15/H5_xenc_newpairs/count_newpairs.py
"""
import hashlib
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
PAIRS = {"gem": ("gemini-3.7-flash", "gemini-3.8-flash"), "glm": ("glm-5.3", "glm-5.3-flash"),
         "fg53": ("claude-fable-5", "glm-5.3"), "fgfl": ("claude-fable-5", "glm-5.3-flash")}  # h10lib.PAIRS
FILES = {"gem": "pair_gemini37_38_matched_clean", "glm": "pair_glm53_flash_matched_clean",
         "fg53": "pair_fable_glm53_matched_clean", "fgfl": "pair_fable_glm53flash_matched_clean"}
MD = ROOT / "data/aug_pairs/matched_v14"
R8_CLEAN = 22445
THR = round(R8_CLEAN * 0.10)

src = ROOT / "out/v15/H4/h4_new_rows.parquet"
print(f"새 행 {src} md5 {hashlib.md5(src.read_bytes()).hexdigest()}")
new = pd.read_parquet(src)
print(f"새 행 {len(new):,}, 프롬프트 키 {new.prompt_key.nunique():,}, 'row:' 키 행 {int(new.prompt_key.str.startswith('row:').sum()):,}")

nrm = lambda s: s.str.lower().str.split().str.join(" ")
low_txt, old_txt, old_keys = set(), set(), {n: set() for n in PAIRS}
for n in PAIRS:
    p = pd.read_parquet(MD / f"{FILES[n]}.parquet")
    old_txt |= set(nrm(p.text))
    old_keys[n] = set(p.prompt_canon)
    if n in ("glm", "fg53"):
        low_txt |= set(p.loc[(p.model == "glm-5.3") & (p.gen_reasoning == "low"), "text"])
tri = pd.read_parquet(MD / "triples_fable_glm53_flash_v14.parquet")
old_txt |= set(nrm(tri.text))
tri_keys = set(tri.prompt_canon)
pool = pd.read_parquet(ROOT / "data/open-pool/ntl_open_pool.parquet", columns=["text", "model", "gen_reasoning"])
low_txt |= set(pool.loc[(pool.model == "glm-5.3") & (pool.gen_reasoning == "low"), "text"])
train = pd.read_csv(ROOT / "data/name-that-llm/train.csv")
train_norm = set(nrm(train.text))

keyed = new[~new.prompt_key.str.startswith("row:")]
total, total_combo = 0, 0
rows_all = []
print("\n| 쌍 | a 행 / b 행 (키 있음) | 두 라벨 다 있는 키 | 규칙 짝(1·1) | 모든 조합(상한) | glm-5.3 low 제외 | train 누수 제외 | 기존 짝 텍스트 겹침 제외 | 기존 짝 키 겹침 제외 | **최종** |")
print("|---|---|---|---|---|---|---|---|---|---|")
for n, (a, b) in PAIRS.items():
    sub = keyed[keyed.model.isin([a, b])]
    na, nb = int((sub.model == a).sum()), int((sub.model == b).sum())
    rows, both, combo = [], 0, 0
    for k, g in sub.groupby("prompt_key"):
        ta = g.loc[g.model == a, "text"].tolist()
        tb = g.loc[g.model == b, "text"].tolist()
        if ta and tb:
            both += 1
            combo += len(ta) * len(tb)
        if len(ta) == 1 and len(tb) == 1:
            o = g.loc[g.model == a, "origin"].iloc[0] + "|" + g.loc[g.model == b, "origin"].iloc[0]
            rows.append((k, ta[0], tb[0], o))
    t = pd.DataFrame(rows, columns=["prompt_key", "ta", "tb", "origins"])
    n0 = len(t)
    glm53 = "ta" if a == "glm-5.3" else ("tb" if b == "glm-5.3" else None)
    lowm = t[glm53].isin(low_txt) if glm53 else pd.Series(False, index=t.index)
    leak = nrm(t.ta).isin(train_norm) | nrm(t.tb).isin(train_norm)
    oldt = nrm(t.ta).isin(old_txt) | nrm(t.tb).isin(old_txt)
    oldk = t.prompt_key.isin(old_keys[n] | tri_keys)
    m1 = ~lowm
    m2 = m1 & ~leak
    m3 = m2 & ~oldt
    m4 = m3 & ~oldk
    fin = t[m4]
    total += len(fin)
    total_combo += combo
    rows_all.append(fin.assign(pair=n))
    print(f"| {n} | {na:,} / {nb:,} | {both:,} | {n0:,} | {combo:,} | {int((~m1).sum())} | {int((m1 & leak).sum())} "
          f"| {int((m2 & oldt).sum())} | {int((m3 & oldk).sum())} | **{len(fin):,}** |")
print(f"| 합 | | | | {total_combo:,} | | | | | **{total:,}** |")
allp = pd.concat(rows_all)
print("\n최종 짝의 출처(origin a|b):")
print(allp.groupby(["pair", "origins"]).size().to_string())
# 상한 점검: 규칙(1·1) 대신 모든 조합을 쓰고 같은 네 가지 제외를 걸어도 문턱 밑인가
ub = 0
for n, (a, b) in PAIRS.items():
    sub = keyed[keyed.model.isin([a, b])]
    sub = sub[~nrm(sub.text).isin(train_norm | old_txt) & ~sub.prompt_key.isin(old_keys[n] | tri_keys)]
    if "glm-5.3" in (a, b):
        sub = sub[~((sub.model == "glm-5.3") & sub.text.isin(low_txt))]
    c = sub.groupby("prompt_key").model.agg(lambda m: int((m == a).sum()) * int((m == b).sum()))
    print(f"  모든 조합 + 같은 제외 {n}: {int(c.sum()):,}")
    ub += int(c.sum())
print(f"  모든 조합 + 같은 제외 합(상한): {ub:,} = R8 clean 짝의 {ub / R8_CLEAN:.1%}")
print(f"\n새 짝 합 {total:,} = R8 clean 짝 {R8_CLEAN:,}의 {total / R8_CLEAN:.1%} (문턱 10% = {THR:,})")
print(f"판단: {'GPU 씀(10% 이상)' if total >= THR else 'H5 띄우지 않음: 새 짝 ' + format(total, ',') + '개'}")
print("### H5 count 끝")
