"""재는 일 v15-R8: 대리 표본에서 교차 인코더가 순전파할 순서쌍 목록을 만듭니다 (design.md 5장). CPU, 모델 없음.

  make_px.py h41   H41 2,700행 (B3k 커널 출력의 묶음·게이트 뒤 값). v15 구성(G3)은 커널 함수 b3_x_plan으로 만들고, B3 구성(G4)은 커널이 저장한 것 그대로
                   -> out/v15/R8/inputs/r8_px_h41.parquet, r8_px_texts.parquet(대리 6,295행의 id·본문)
  make_px.py r7    R7 커널 출력(out/v15/R7/kernel_out/r7_proxy.npz)이 저장한 표본 A·B의 v15 구성·B3 구성 순서쌍 그대로
                   -> out/v15/R8/inputs/r8_px_r7.parquet (h41 목록에 이미 있는 순서쌍은 뺌)
열: id_i, id_j (대리 행 id의 순서쌍, 겹침 없음, 두 순서 모두 있음).
사용: .venv/bin/python -I analysis_v15/R8_xenc_clean/make_px.py h41|r7   (1코어, 1GB 아래, 1분 안)
"""
import hashlib
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import r8lib as R  # noqa: E402

mode = sys.argv[1]
assert mode in ("h41", "r7")
R.INPUTS.mkdir(parents=True, exist_ok=True)
g = R.load_kernel()
md5 = lambda p: hashlib.md5(Path(p).read_bytes()).hexdigest()


def both_orders(df):
    k = set(zip(df.id_i, df.id_j))
    return all((b, a) in k for a, b in k)


if mode == "h41":
    S = R.sample_h41()
    st, nA, pairs_v15, capped = g["b3_x_plan"](np.asarray(S["G3"], dtype=np.float64), S["cl"])
    # 커널 함수가 같은 값을 내는지: B3 구성(G4)의 순서쌍 목록을 서버에서 다시 만들어 커널이 저장한 322개와 견줌
    _, _, pairs_b3_srv, _ = g["b3_x_plan"](np.asarray(S["G4"], dtype=np.float64), S["cl"])
    same = pairs_b3_srv == S["pairs"]["b3"]
    print(f"H41 2,700행: 묶음 {len(np.unique(S['cl']))}개 | v15 구성 A {nA} | X {({n: len(st[n][0]) for n in g['NAMES']})} | 순서쌍 {len(pairs_v15)}개 (짝 상대 줄임 {capped})")
    print(f"B3 구성 순서쌍: 서버에서 다시 만든 것 {len(pairs_b3_srv)}개 = 커널이 저장한 {len(S['pairs']['b3'])}개 → {same}")
    assert same and not capped
    a, b = R.id_pairs(S["ids"], pairs_v15), R.id_pairs(S["ids"], S["pairs"]["b3"])
    df = pd.concat([a, b], ignore_index=True).drop_duplicates().reset_index(drop=True)
    print(f"순전파할 (i, j): v15 구성 {len(a)}개 ∪ B3 구성 {len(b)}개 = {len(df)}개 (겹침 {len(a) + len(b) - len(df)}) | 두 순서 모두 있음 {both_orders(df)} | "
          f"겹친 212행이 든 순서쌍 {int((df.id_i.isin(S['ids'][S['overlap']]) | df.id_j.isin(S['ids'][S['overlap']])).sum())}개")
    assert both_orders(df)
    df.to_parquet(R.INPUTS / "r8_px_h41.parquet", index=False)
    h, new = pd.read_parquet(R.H41), pd.read_parquet(R.R7_NEW)
    tx = pd.concat([h[["id", "text"]], new[["id", "text"]]], ignore_index=True)
    tx["id"] = tx.id.astype(str)
    assert tx.id.is_unique and len(tx) == 6295
    tx.to_parquet(R.INPUTS / "r8_px_texts.parquet", index=False)
    print(f"저장: r8_px_h41.parquet {len(df)}행 (md5 {md5(R.INPUTS / 'r8_px_h41.parquet')}), r8_px_texts.parquet {len(tx):,}행 "
          f"({(R.INPUTS / 'r8_px_texts.parquet').stat().st_size:,}바이트, md5 {md5(R.INPUTS / 'r8_px_texts.parquet')})")
else:
    SS = R.samples_r7()
    assert SS, "r7_proxy.npz에 표본이 없습니다."
    src7 = R.kernel_sources(R.R7_NB)
    print("R7 커널 노트북의 X 슬롯·중심화·Sinkhorn·test 경로 원문 = B3k 노트북 원문:", {k: src7[k] == g["_src"][k] for k in ("xdef", "center", "sk", "final")})
    parts = []
    for nm, S in SS.items():
        for c in ("v15", "b3"):
            _, _, srv, cap = g["b3_x_plan"](np.asarray(S["G3" if c == "v15" else "G4"], dtype=np.float64), S["cl"])
            d = R.id_pairs(S["ids"], S["pairs"][c])
            parts.append(d)
            print(f"표본 {nm} ({len(S['ids']):,}행) 구성 {c}: 커널이 저장한 순서쌍 {len(S['pairs'][c])}개 | 서버에서 다시 만든 목록과 같음 {srv == S['pairs'][c]} "
                  f"(서버 {len(srv)}개, 줄임 {cap}) | (i, j) {len(d)}개")
    df = pd.concat(parts, ignore_index=True).drop_duplicates().reset_index(drop=True)
    assert both_orders(df)
    n_all = len(df)
    hp = R.INPUTS / "r8_px_h41.parquet"
    if hp.exists():
        have = set(zip(*[pd.read_parquet(hp)[c] for c in ("id_i", "id_j")]))
        df = df[[(a, b) not in have for a, b in zip(df.id_i, df.id_j)]].reset_index(drop=True)
    tx = set(pd.read_parquet(R.INPUTS / "r8_px_texts.parquet").id)
    assert set(df.id_i) | set(df.id_j) <= tx, "본문이 없는 id가 있습니다."
    df.to_parquet(R.INPUTS / "r8_px_r7.parquet", index=False)
    print(f"저장: r8_px_r7.parquet {len(df)}행 (표본 A·B, 구성 둘의 (i, j) {n_all}개 중 h41 목록에 없는 것. 두 순서 모두 있음 {both_orders(df)}, md5 {md5(R.INPUTS / 'r8_px_r7.parquet')})")
print("### R8 MAKE_PX 끝")
