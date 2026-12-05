"""재는 일 v15-R7: H41 2,700행의 저장 로짓을 한 파일(r7_h41_saved.npz)로 모읍니다 (design.md 3장). 커널이 이 파일을 읽습니다.

원본은 B3k 커밋 실행 출력입니다(읽기만): out/v15/B3k/kernel_out/h41_proxy_logits.npz (ng, lora_full, lora_folds, deb, ids),
b3k_proxy.npz (b8_folds_s42, b8_folds_s1042, G3, G4, y, ids, labels). 값은 바꾸지 않고 그대로 옮깁니다.
smoke_cpu.py도 build()를 불러 가짜 저장 로짓을 같은 형식으로 만듭니다.

사용: .venv/bin/python -I analysis_v15/R7_proxy_wide/make_saved.py <출력 폴더>
"""
import hashlib
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
KEYS2 = ("ng", "lora_full", "deb", "G3", "G4")
KEYS3 = ("lora_folds", "b8_folds_s42", "b8_folds_s1042")


def build(out_path, ids, y, labels, **arr):
    """형식 확인 뒤 저장. arr: KEYS2는 (n, 18), KEYS3는 (5, n, 18) float32."""
    n = len(ids)
    assert set(arr) == set(KEYS2) | set(KEYS3), sorted(arr)
    for k in KEYS2:
        assert arr[k].shape == (n, 18) and arr[k].dtype == np.float32 and np.isfinite(arr[k]).all(), (k, arr[k].shape, arr[k].dtype)
    for k in KEYS3:
        assert arr[k].shape == (5, n, 18) and arr[k].dtype == np.float32 and np.isfinite(arr[k]).all(), (k, arr[k].shape, arr[k].dtype)
    assert len(y) == n and len(labels) == 18
    np.savez(out_path, ids=np.asarray(ids).astype("U"), y=np.asarray(y).astype(np.int64), labels=np.asarray(labels).astype("U"), **arr)
    return out_path


if __name__ == "__main__":
    import pandas as pd
    out_dir = Path(sys.argv[1])
    out_dir.mkdir(parents=True, exist_ok=True)
    K_OUT = ROOT / "out/v15/B3k/kernel_out"
    h = np.load(K_OUT / "h41_proxy_logits.npz")
    z = np.load(K_OUT / "b3k_proxy.npz")
    px = pd.read_parquet(ROOT / "out/v14/H41/proxy/h41_proxy.parquet")
    assert (h["ids"] == px.id.astype(str).values).all() and (z["ids"] == px.id.astype(str).values).all() and (z["row"] == np.arange(len(px))).all()
    labels = [str(v) for v in z["labels"]]
    assert (z["y"] == px.model.map({l: i for i, l in enumerate(labels)}).values).all()
    dst = build(out_dir / "r7_h41_saved.npz", h["ids"], z["y"], labels, ng=h["ng"], lora_full=h["lora_full"], deb=h["deb"], lora_folds=h["lora_folds"],
                b8_folds_s42=z["b8_folds_s42"], b8_folds_s1042=z["b8_folds_s1042"], G3=z["G3"], G4=z["G4"])
    chk = np.load(dst)
    for k in KEYS2 + KEYS3:
        src = h[k] if k in h.files else z[k]
        assert np.array_equal(chk[k], src), k
    print(f"저장: {dst} ({dst.stat().st_size / 2**20:.2f}MB) md5 {hashlib.md5(dst.read_bytes()).hexdigest()} | {len(px):,}행 | "
          f"키 {sorted(chk.files)} | 원본(h41_proxy_logits.npz, b3k_proxy.npz)과 값이 같음")
    print("### R7 saved 끝")
