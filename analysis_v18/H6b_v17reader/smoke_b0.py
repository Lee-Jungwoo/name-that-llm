"""v18-H6b B0 변환 smoke (design 5장): b0_convert.py가 가짜 공개 OOF 세 형식을 우리 순서 npz로 바꾸는지, 모르는 꼴·빠진 행이면 멈추는지.
가짜 재료는 우리 OOF(H9, 4B v10)를 공개 라벨 순서(sorted)·섞은 행 순서로 바꾼 것(남의 파일 아님). 마지막에 대역 PUB를
out/v18/H6b/b0_standin/pub.npz로 남겨 b0_two.sh standin이 계산 경로를 끝까지 도는지 보게 한다(숫자는 판정에 쓰지 않음).
사용: .venv/bin/python -I -W ignore analysis_v18/H6b_v17reader/b0_convert.py ... 를 subprocess로 부름: .venv/bin/python -I analysis_v18/H6b_v17reader/smoke_b0.py <빈 새 폴더>
"""
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "tools/eval"))
import ntl_eval as E  # noqa: E402

WORK = Path(sys.argv[1]).resolve()
assert not WORK.exists() or not any(WORK.iterdir()), f"{WORK}는 빈 새 폴더여야 합니다."
WORK.mkdir(parents=True, exist_ok=True)
STANDIN = ROOT / "out/v18/H6b/b0_standin"
n_ok = n_all = 0


def check(name, cond, detail=""):
    global n_ok, n_all
    n_all += 1
    n_ok += bool(cond)
    print(f"{'PASS' if cond else 'FAIL'} {name} {detail}", flush=True)


def conv(src, out, *extra):
    r = subprocess.run([sys.executable, "-I", "-W", "ignore", str(HERE / "b0_convert.py"), "--src", str(src), "--out", str(out), *extra],
                       capture_output=True, text=True)
    return r.returncode, r.stdout + r.stderr


def lsm(x):
    x = x - x.max(1, keepdims=True)
    return x - np.log(np.exp(x).sum(1, keepdims=True))


train = pd.read_csv(ROOT / "data/name-that-llm/train.csv", usecols=["id", "model"])
tids = train.id.astype(str).values
PUB = sorted(train.model.unique())
h9 = np.load(ROOT / "out/v15/H9/ntl_lora_v15h9_oof.npz")
assert (h9["ids"].astype(str) == tids).all() and [str(v) for v in h9["labels"]] == E.LABELS
v10 = np.load(ROOT / "analysis_v10/oof_v10.npz")
pos10 = {str(i): k for k, i in enumerate(v10["ids"])}
l4b = v10["lora_logits"][[pos10[t] for t in tids]].astype(np.float64)
to_pub = [E.LABELS.index(l) for l in PUB]
rng = np.random.default_rng(0)
perm = rng.permutation(len(tids))
a14 = lsm(h9["oof"].astype(np.float64))            # 우리 순서 log 확률
a8 = lsm(l4b)
all8 = lsm(a14 + rng.normal(size=a14.shape))

# ① 한 배열(확률, 공개 순서, 섞은 행) + ids + labels
np.savez(WORK / "f1.npz", ids=tids[perm].astype("U"), labels=np.array(PUB), oof_probs=np.exp(a14)[perm][:, to_pub], fold=np.zeros(len(tids)))
rc, log = conv(WORK / "f1.npz", WORK / "o1.npz")
z = np.load(WORK / "o1.npz") if rc == 0 else None
check("F1 한 배열·확률·공개 순서·섞은 행 → 우리 순서·train 순서 log 확률(원본과 같음)", rc == 0 and np.abs(z["oof"] - a14).max() < 1e-6
      and (z["ids"].astype(str) == tids).all() and "prob" in log, log.strip().splitlines()[-1][:120])
# ② 판독기별 배열(로짓) + ids + labels → V22 가중 3/2/1
np.savez(WORK / "f2.npz", ids=tids[perm].astype("U"), labels=np.array(PUB), q14v5=(a14 * 1.7)[perm][:, to_pub], q8v5=l4b[perm][:, to_pub],
         ll8v5=all8[perm][:, to_pub], y=np.zeros(len(tids)))
rc, log = conv(WORK / "f2.npz", WORK / "o2.npz")
want = lsm(3 * lsm(a14 * 1.7) + 2 * lsm(l4b) + 1 * all8)
z = np.load(WORK / "o2.npz") if rc == 0 else None
check("F2 판독기별 배열 q14v5·q8v5·ll8v5 → Σ w·log_softmax(3·2·1) 정규화", rc == 0 and np.abs(z["oof"] - want).max() < 1e-9, log.strip().splitlines()[-1][:120])
# ③ parquet: id + 18 라벨 열
df = pd.DataFrame(np.exp(a8)[perm][:, to_pub], columns=PUB)
df.insert(0, "id", tids[perm])
df.to_parquet(WORK / "f3.parquet", index=False)
rc, log = conv(WORK / "f3.parquet", WORK / "o3.npz")
z = np.load(WORK / "o3.npz") if rc == 0 else None
check("F3 parquet id + 라벨 열 → 같은 값", rc == 0 and np.abs(z["oof"] - a8).max() < 1e-6, log.strip().splitlines()[-1][:120])
# 멈춤 경우
np.savez(WORK / "e1.npz", ids=tids[perm].astype("U"), oof=a14[perm][:, to_pub])
rc, log = conv(WORK / "e1.npz", WORK / "x1.npz")
rc2, _ = conv(WORK / "e1.npz", WORK / "x1b.npz", "--labels-sorted")
check("E1 labels 없음 → 멈춤, --labels-sorted면 통과", rc != 0 and "--labels-sorted" in log and rc2 == 0)
np.savez(WORK / "e2.npz", ids=tids[:2000].astype("U"), labels=np.array(PUB), oof=a14[:2000][:, to_pub])
rc, log = conv(WORK / "e2.npz", WORK / "x2.npz")
rc2, _ = conv(WORK / "e2.npz", WORK / "x2b.npz", "--allow-partial")
z = np.load(WORK / "x2b.npz") if rc2 == 0 else None
check("E2 train 행을 다 덮지 못함 → 멈춤, --allow-partial이면 빠진 행 NaN", rc != 0 and rc2 == 0 and np.isnan(z["oof"][2000:]).all() and np.isfinite(z["oof"][:2000]).all())
np.savez(WORK / "e3.npz", ids=tids.astype("U"), labels=np.array(PUB), a=a14[:, to_pub], b=a8[:, to_pub])
rc, log = conv(WORK / "e3.npz", WORK / "x3.npz")
rc2, _ = conv(WORK / "e3.npz", WORK / "x3b.npz", "--key", "b")
check("E3 이름 모르는 (N,18) 배열 둘 → 멈춤(내용 목록 찍음), --key로 고르면 통과", rc != 0 and "npz 내용" in log and rc2 == 0)
np.savez(WORK / "e4.npz", ids=tids.astype("U"), labels=np.array(PUB[:17] + ["other"]), oof=a14)
rc, log = conv(WORK / "e4.npz", WORK / "x4.npz")
check("E4 라벨 집합 다름 → 멈춤", rc != 0 and "라벨 집합" in log)
# 대역 PUB 남김 (② 결과)
STANDIN.mkdir(parents=True, exist_ok=True)
rc, log = conv(WORK / "f2.npz", STANDIN / "pub.npz")
check("S 대역 PUB(우리 OOF로 만든 가짜) → out/v18/H6b/b0_standin/pub.npz", rc == 0 and (STANDIN / "pub.npz").exists())
print(f"### smoke_b0: {n_ok}/{n_all} PASS ({WORK})")
sys.exit(0 if n_ok == n_all else 1)
