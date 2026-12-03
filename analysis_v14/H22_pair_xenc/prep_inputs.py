"""실험 14-H22 VM 입력 준비 (CPU, 가벼움). 노트북이 짝 표를 만들 때 쓰는 '풀의 glm-5.3 low 텍스트 목록'을 작은 parquet로 뽑습니다.
s2_ref.py 4장과 같은 규칙: data/open-pool/ntl_open_pool.parquet에서 model == "glm-5.3" & gen_reasoning == "low"인 행의 text.
(짝 파일 안의 low 행은 노트북이 짝 파일에서 직접 찾습니다.) 풀 파일은 읽기만 합니다.
출력: out/v14/H22/inputs/glm53_low_texts_pool.parquet (열 text), 행 수와 md5를 찍습니다.
사용: nice -n 10 .venv/bin/python -I -W ignore analysis_v14/H22_pair_xenc/prep_inputs.py
"""
import hashlib
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "out/v14/H22/inputs"
OUT.mkdir(parents=True, exist_ok=True)
pool = pd.read_parquet(ROOT / "data/open-pool/ntl_open_pool.parquet", columns=["text", "model", "gen_reasoning"])
low = pool.loc[(pool.model == "glm-5.3") & (pool.gen_reasoning == "low"), ["text"]].drop_duplicates().reset_index(drop=True)
dst = OUT / "glm53_low_texts_pool.parquet"
low.to_parquet(dst, index=False)
print(f"풀 {len(pool):,}행 중 glm-5.3 low 텍스트 {len(low):,}개 (중복 제거) -> {dst} md5 {hashlib.md5(dst.read_bytes()).hexdigest()}")
print("### H22 prep 끝")
