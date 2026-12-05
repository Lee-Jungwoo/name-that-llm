"""재는 일 v15-R15 점검 C2·C3 (design.md 5장): 가짜 Colab 출력을 만듭니다(평가 배선 점검용, 판정에 쓰지 않음).
  검증 로짓 = PC OOF 그 시드·그 fold 행 (C3: 일치율 1.0000이어야 함)
  대리 로짓 = H3k 커널의 fp16 대리 로짓 h3m_folds (C2: r15_eval.py가 H3k 커널 값 +0.0022를 재현해야 함)
사용: .venv/bin/python -I analysis_v15/R15_h3m_proxy/make_fake_c2.py out/v15/R15/smoke_c2
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(sys.argv[1])
OUT.mkdir(parents=True, exist_ok=True)
zk = np.load(ROOT / "out/v15/H3k/kernel_out/h3k_proxy_logits.npz")
sv = np.load(ROOT / "out/v15/R15/proxy_ds/h3k_proxy_saved.npz")
assert (zk["ids"] == sv["ids"]).all()
PC = {42: np.load(ROOT / "out/v15/H3/oof.npz"), 1042: np.load(ROOT / "out/v15/H3/s1042/oof.npz")}
for j, (s, k) in enumerate(zip(zk["h3m_seed"], zk["h3m_k"])):
    s, k = int(s), int(k)
    rows = np.where(PC[s]["fold"] == k)[0]
    rec = dict(seed=s, fold=k, md5="fake", load_s=1.0, val_rows=int(len(rows)), val_s=1.0, agree=1.0, px_set="B", px_rows=int(len(sv["ids"])), px_s=1.0, end_h=0.0)
    np.savez(OUT / f"r15_s{s}_f{k}.npz", seed=s, fold=k, val_idx=rows, val_ids=PC[s]["ids"][rows], val=PC[s]["oof"][rows], px_idx=np.arange(len(sv["ids"])),
             px_ids=sv["ids"], px=zk["h3m_folds"][j], labels=sv["labels"], rec=json.dumps(rec))
json.dump(dict(pick="B"), open(OUT / "r15_plan.json", "w"))
print(f"가짜 Colab 출력 {len(zk['h3m_seed'])}개 -> {OUT}")
