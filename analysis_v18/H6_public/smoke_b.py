"""v18-H6 B CPU smoke: 우리 코드 경로만(h6_h11.py, h6_mix.py, B 실행 셀). 남의 가중치·진짜 H11 가중치 없이 가짜로.

- 14B 자리: 작은 무작위 Qwen3 40층(v16-H7 smoke와 같은 방법, hidden은 out/v12/H4/cpu_check/tiny_qwen3 설정), 토크나이저 = H11 학습 파일(md5 대조)
- 가짜 H11 데이터셋: fold 어댑터 5개(무작위, 키 = 작은 40층 모델의 학습 파라미터), OOF(fold 0 검증 행은 fold 0 어댑터 예측 그대로)
- 공개 쪽: 가짜 final-logits.npz(라벨 = sorted, 공개 순서)와 submission.parquet

사용: out/venv_torch/venv/bin/python -I analysis_v18/H6_public/smoke_b.py <빈 새 폴더>
"""
import contextlib
import hashlib
import importlib.util
import io
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
WORK = Path(sys.argv[1]).resolve()
assert not WORK.exists() or not any(WORK.iterdir()), f"{WORK}는 빈 새 폴더여야 합니다."
WORK.mkdir(parents=True, exist_ok=True)
PY = sys.executable
ok = True


def check(name, cond, detail=""):
    global ok
    ok &= bool(cond)
    print(f"{'PASS' if cond else 'FAIL'} {name} {detail}", flush=True)


import torch  # noqa: E402
from transformers import Qwen3Config, Qwen3Model  # noqa: E402

INP = WORK / "input"
H11DS = INP / "datasets/blkbeansoymilk/ntl-v15-h11-weights"
H11DS.mkdir(parents=True)
TINY = ROOT / "out/v12/H4/cpu_check/tiny_qwen3"
TINY14 = WORK / "tiny14"
c0 = json.load(open(TINY / "config.json"))
c0 = {k: v for k, v in c0.items() if k not in ("dtype", "transformers_version", "architectures")}
c0.update(num_hidden_layers=40, layer_types=["full_attention"] * 40, max_window_layers=40)
torch.manual_seed(0)
Qwen3Model(Qwen3Config(**c0)).save_pretrained(TINY14, safe_serialization=True)
TOK11 = ROOT / "out/v15/H9/smoke/tok8b"
for f_, (g_, m_) in {"ntl_v15h11_tokenizer.json": ("tokenizer.json", "3f99a313c3754208a7f3acfccadc53cd"),
                     "ntl_v15h11_tokenizer_config.json": ("tokenizer_config.json", "5a655ca7878bcd7dd398020de8f7df9b")}.items():
    assert hashlib.md5((TOK11 / g_).read_bytes()).hexdigest() == m_
    shutil.copy(TOK11 / g_, H11DS / f_)
    shutil.copy(TOK11 / g_, TINY14 / g_)

# 데이터: 진짜 train(공개 대회 데이터), 가짜 test = train 앞 40행(id 바꿈)
train = pd.read_csv(ROOT / "data/name-that-llm/train.csv")
test = train.iloc[:40][["id", "text"]].copy()
test["id"] = ["t%03d" % i for i in range(len(test))]
DATA = WORK / "data"
DATA.mkdir()
train.to_csv(DATA / "train.csv", index=False)
test.to_csv(DATA / "test.csv", index=False)

# h6_h11.py를 모듈로 읽어 작은 40층 판독기를 만들고 가짜 어댑터·OOF를 만든다
os.environ.update(NTL_INPUT=str(INP), NTL_H3K_CPU_CHECK="1", CUDA_VISIBLE_DEVICES="")
spec = importlib.util.spec_from_file_location("h6_h11_mod", HERE / "h6_h11.py")
M = importlib.util.module_from_spec(spec)
spec.loader.exec_module(M)
M.train, M.y = train, train.model.map(M.L2I).values
cpu = torch.device("cpu")
with contextlib.redirect_stdout(io.StringIO()):
    m14, tok14, info14, _ = M.h14_build(str(TINY14), "cpu", [cpu])
check("P1 작은 14B = L27A 구조(앞 27층, LoRA 108, 깊이 8)", info14["keep"] == 27 and info14["n_lora"] == 108 and info14["depths"] == [2, 4, 6, 8, 12, 16, 20, 27])
C14, CFG = M.CFG["h14"], M.CFG
CFG_KEYS = ("echo_input", "echo_sep", "lora_targets", "lora_r", "lora_alpha", "max_len", "bos_id", "pad_id")
ck_cfg = dict({k: CFG[k] for k in CFG_KEYS}, **{k: C14[k] for k in ("struct", "keep_layers", "depths", "lora_pool_mode")})
fold_of = np.load(ROOT / "out/v15/H3/oof.npz")["fold"].astype(int)
assert len(fold_of) == len(train)
paths = {}
for k in range(5):
    g = torch.Generator().manual_seed(4200 + k)
    state = {n_: torch.randn(p.shape, generator=g) * 0.05 for n_, p in m14.named_parameters() if p.requires_grad}
    paths[k] = H11DS / C14["file"].format(k=k)
    torch.save({"state": state, "cfg": ck_cfg, "labels": M.LABELS, "seed": 42, "fold": k}, paths[k])
CHECK_ROWS = 24
rows0 = np.where(fold_of == 0)[0][:CHECK_ROWS]
with contextlib.redirect_stdout(io.StringIO()):
    M.h14_load_adapter(m14, paths[0], fold=0)
    pred0 = M.h14_predict_logits(m14, tok14, cpu, train.text.values[rows0], "prep")
    M.h14_load_adapter(m14, paths[1], fold=1)
    test1 = M.h14_predict_logits(m14, tok14, cpu, test.text.values, "prep1")
rng = np.random.default_rng(0)
oof = rng.normal(size=(len(train), 18)).astype(np.float32)
oof[rows0] = pred0
y = train.model.map(M.L2I).values
OOF = H11DS / C14["oof_file"]
np.savez(OOF, ids=train.id.astype(str).values.astype("U"), y=y, labels=np.array(M.LABELS), oof=oof, fold=fold_of)
del m14


def run(tag, extra, env=None):
    out = WORK / f"h11_{tag}.npz"
    cmd = [PY, "-I", str(HERE / "h6_h11.py"), "--train-csv", str(DATA / "train.csv"), "--test-csv", str(DATA / "test.csv"), "--out", str(out),
           "--base", str(TINY14), "--mode", "cpu", "--check-rows", str(CHECK_ROWS)] + extra
    t = time.time()
    r = subprocess.run(cmd, capture_output=True, text=True, env=dict(os.environ, **(env or {})))
    log = r.stdout + r.stderr
    (WORK / f"h11_{tag}.log").write_text(log)
    z = np.load(out) if out.exists() else None
    recd = json.loads(str(z["rec"])) if z is not None else {}
    print(f"   [{tag}] 종료 {r.returncode}, {time.time() - t:.1f}초, status {None if z is None else str(z['status'])}, "
          f"folds {recd.get('folds')}, skipped {recd.get('skipped')}, check {recd.get('check', {}).get('agree')}, error {recd.get('error', '')[:120]}", flush=True)
    return r.returncode, z, recd, log


# S1 정상: 검증 일치 1.0 → fold 3개
rc, z, rd, log = run("ok", ["--max-folds", "3"])
check("S1 정상 경로: 종료 0, status ok, fold [0,1,2], 검증 일치 1.0, 로짓 (40,18) 유한, T는 격자 값, 끝 표시",
      rc == 0 and z is not None and str(z["status"]) == "ok" and rd.get("folds") == [0, 1, 2] and rd["check"]["agree"] == 1.0
      and z["logits"].shape == (40, 18) and np.isfinite(z["logits"]).all() and float(z["T"]) in (0.05, 0.1, 0.2, 0.3, 0.5, 0.75, 1, 1.5, 2, 3)
      and "== H6 H11 OK ==" in log and [str(v) for v in z["labels"]] == M.LABELS and list(z["ids"]) == list(test.id))
# fold 평균이 직접 계산과 같은지 (fold 1 예측을 따로 만든 값과 비교: 평균에 들어간 fold 1 몫)
with contextlib.redirect_stdout(io.StringIO()):
    m14b, tok14b, _, _ = M.h14_build(str(TINY14), "cpu", [cpu])
    outs = []
    for k in (0, 1, 2):
        M.h14_load_adapter(m14b, paths[k], fold=k)
        outs.append(M.h14_predict_logits(m14b, tok14b, cpu, test.text.values, f"re{k}"))
check("S2 fold 평균 = 같은 어댑터로 따로 계산한 세 fold 평균(최대 차 < 1e-4), fold 1 = 앞서 만든 값", np.abs(np.mean(outs, 0) - z["logits"]).max() < 1e-4
      and np.abs(outs[1] - test1).max() < 1e-4, f"{np.abs(np.mean(outs, 0) - z['logits']).max():.2e}")
del m14b
# S3 검증 불일치 → skip
oof_bad = oof.copy()
oof_bad[rows0] = np.roll(pred0, 1, axis=1)
np.savez(OOF, ids=train.id.astype(str).values.astype("U"), y=y, labels=np.array(M.LABELS), oof=oof_bad, fold=fold_of)
rc, z, rd, log = run("disagree", ["--max-folds", "3"])
check("S3 검증 1순위 일치 < 0.98 → status skip, fold 0개, 종료 0", rc == 0 and str(z["status"]) == "skip" and "folds" not in rd and rd["check"]["agree"] < 0.98
      and "== H6 H11 SKIP ==" in log)
np.savez(OOF, ids=train.id.astype(str).values.astype("U"), y=y, labels=np.array(M.LABELS), oof=oof, fold=fold_of)
# S4 마감이 이미 지남 → fold 0개 skip
rc, z, rd, log = run("deadline", ["--max-folds", "3", "--deadline", str(time.time() - 1)])
check("S4 마감 지남 → fold 0 건너뜀, status skip", rc == 0 and str(z["status"]) == "skip" and rd.get("skipped") == [0] and rd.get("folds") == [])
# S5 fold 상한 1
rc, z, rd, log = run("max1", ["--max-folds", "1"])
check("S5 --max-folds 1 → fold [0]", rc == 0 and str(z["status"]) == "ok" and rd.get("folds") == [0])
# S6 어댑터 하나 없음 → 예외를 잡아 skip (공개 결과 그대로 가게)
shutil.move(paths[2], WORK / "fold2.bak")
rc, z, rd, log = run("missing", ["--max-folds", "3"])
shutil.move(WORK / "fold2.bak", paths[2])
check("S6 어댑터 없음 → 종료 0, status skip, error 기록", rc == 0 and str(z["status"]) == "skip" and "어댑터 없음" in rd.get("error", ""))

# ---------------- 섞기 (h6_mix.py)
sys.path.insert(0, str(HERE))
import h6_mix  # noqa: E402

PUB = sorted(train.model.unique())
check("X0 공개 라벨 순서(sorted) ≠ 우리 LABELS 순서 (이름으로 맞추기가 필요)", PUB != M.LABELS and sorted(M.LABELS) == PUB)


def fake_public(tag, seed=1):
    r = np.random.default_rng(seed)
    lg = r.normal(size=(40, 18)) * 2
    fp = WORK / f"final_{tag}.npz"
    np.savez(fp, ids=test.id.astype(str).values.astype("U"), labels=np.array(PUB), logits=lg)
    sp = WORK / f"sub_{tag}.parquet"
    pd.DataFrame({"id": test.id.values, "model": [PUB[i] for i in lg.argmax(1)]}).to_parquet(sp, index=False)
    return fp, sp, lg


def fake_h11(tag, logits, status="ok", ids=None, T=1.0):
    p = WORK / f"h11fake_{tag}.npz"
    np.savez(p, status=np.array(status), rec=np.array(json.dumps({"x": 1})), ids=np.array(ids if ids is not None else test.id.astype(str).values).astype("U"),
             labels=np.array(M.LABELS), logits=logits, T=np.array(T), folds=np.array([0]))
    return p


# X1 w = 0 → 바뀜 없음
fp, sp, lg = fake_public("w0")
r = h6_mix.mix_into_final(fp, fake_h11("a", np.zeros((40, 18))), 0.0, sp)
check("X1 w 0 → 적용 안 함, 파일 그대로", r["applied"] is False and np.array_equal(np.load(fp)["logits"], lg))
# X2 라벨 맞추기: 우리 쪽에서 행 i마다 '우리 LABELS의 i % 18번째'에 큰 값 → w 0.9면 공개 순서로 그 이름이 1순위
fp, sp, lg = fake_public("map")
big = np.zeros((40, 18))
for i in range(40):
    big[i, i % 18] = 50.0
r = h6_mix.mix_into_final(fp, fake_h11("b", big), 0.9, sp)
zz = np.load(fp)
names = [PUB[j] for j in zz["logits"].argmax(1)]
sub = pd.read_parquet(sp)
check("X2 라벨 이름 맞추기: 1순위 = 우리가 민 라벨, submission도 같음, id 순서 그대로", names == [M.LABELS[i % 18] for i in range(40)]
      and list(sub.model) == names and list(sub.id) == list(test.id) and r["applied"] and Path(str(fp).replace(".npz", ".h6_orig.npz")).exists())
check("X3 섞은 로짓은 행마다 정규화(logsumexp 0), 유한, 키 ids·labels·logits 그대로", np.allclose(np.log(np.exp(zz["logits"]).sum(1)), 0) and np.isfinite(zz["logits"]).all()
      and set(zz.files) == {"ids", "labels", "logits"} and [str(v) for v in zz["labels"]] == PUB)
# X4 w 0.10 실제 값: 공식과 같은지
fp, sp, lg = fake_public("w10", seed=3)
ours = np.random.default_rng(5).normal(size=(40, 18)) * 3
r = h6_mix.mix_into_final(fp, fake_h11("c", ours, T=1.5), 0.10, sp)
order = [M.LABELS.index(l) for l in PUB]
want = h6_mix.log_softmax(0.9 * h6_mix.log_softmax(lg) + 0.1 * h6_mix.log_softmax(ours[:, order] / 1.5))
check("X4 w 0.10, T 1.5: 결과 = (0.9·공개 + 0.1·우리/T) 정규화, 바뀐 행 수 기록", np.abs(np.load(fp)["logits"] - want).max() < 1e-12 and r["changed"] == int((want.argmax(1) != lg.argmax(1)).sum()),
      f"바뀐 행 {r['changed']}/40")
# X5 H11 skip → 그대로
fp, sp, lg = fake_public("skip")
r = h6_mix.mix_into_final(fp, fake_h11("d", np.zeros((40, 18)), status="skip"), 0.10, sp)
check("X5 H11 status skip → 적용 안 함, 파일 그대로", r["applied"] is False and np.array_equal(np.load(fp)["logits"], lg))
# X6 id 순서 다름 → 예외 (노트북 셀이 잡아 A 결과 유지)
fp, sp, lg = fake_public("ids")
try:
    h6_mix.mix_into_final(fp, fake_h11("e", ours, ids=list(reversed(test.id.astype(str).values))), 0.10, sp)
    raised = False
except AssertionError:
    raised = True
check("X6 id 순서 다름 → AssertionError, 공개 파일 그대로", raised and np.array_equal(np.load(fp)["logits"], lg))

# ---------------- B 실행 셀(노트북 셀 원문)을 가짜 노트북 전역에서 실행 (채점 실행 경로)
nb = json.loads((HERE / "kernel_B/ntl-v18-h6-b.ipynb").read_text())
cells = ["".join(c["source"]) for c in nb["cells"]]
run_cell = [c for c in cells if c.startswith("# === v18-H6 B (our cell)")][0]
work_nb = WORK / "nbcwd"
work_nb.mkdir()
for c in cells:
    if c.startswith("%%writefile h6_"):
        name, body = c.split("\n", 1)
        (work_nb / name.split()[-1]).write_text(body)
fp, sp, lg = fake_public("cell", seed=7)
cell_src = (run_cell.replace("'/kaggle/input/competitions/name-that-llm', '/kaggle/input/name-that-llm'", f"'{DATA}', '{DATA}'")
            .replace("'/kaggle/temp/h6_h11.npz'", f"'{WORK / 'cell_h11.npz'}'").replace("'/kaggle/temp'", f"'{WORK}'"))
cell_src = cell_src.replace("_h6_cmd = [_h6_sys.executable, 'h6_h11.py',", "_h6_cmd = [_h6_sys.executable, 'h6_h11.py', '--mode', 'cpu', '--check-rows', '24',")
assert cell_src.count("'--mode', 'cpu'") == 2 and str(DATA) in cell_src
G = dict(FAST_COMMIT=False, NB_T0=time.time(), FINAL_LOGITS=str(fp), OUT=str(sp))
old = os.getcwd()
os.chdir(work_nb)
sys.path.insert(0, str(work_nb))
sys.modules.pop("h6_mix", None)
buf = io.StringIO()
os.environ["NTL_H14_BASE"] = str(TINY14)
with contextlib.redirect_stdout(buf):
    exec(compile(cell_src, "<B run cell>", "exec"), G)
os.chdir(old)
cell_log = buf.getvalue()
(WORK / "cell_run.log").write_text(cell_log)
zc = np.load(fp)
check("C1 B 실행 셀(채점 경로): h6_h11 fold 3개 → 섞기 적용, final-logits·submission 다시 씀, '== H6 B DONE =='",
      G["_h6_rec"].get("applied") is True and G["_h6_rec"]["h11_rec"].get("folds") == [0, 1, 2] and "== H6 B DONE ==" in cell_log
      and not np.array_equal(zc["logits"], lg) and list(pd.read_parquet(sp).model) == [PUB[j] for j in zc["logits"].argmax(1)],
      f"바뀐 행 {G['_h6_rec'].get('changed')}/40, 기록 {json.dumps({k: G['_h6_rec'].get(k) for k in ('rc', 'w', 'T', 'changed')})}")
# 커밋 경로(FAST_COMMIT): 검증 + test fold 1개, 섞기 없음
fp2, sp2, lg2 = fake_public("commit", seed=9)
G2 = dict(FAST_COMMIT=True, OUT=str(sp2))
os.chdir(work_nb)
buf = io.StringIO()
with contextlib.redirect_stdout(buf):
    exec(compile(cell_src, "<B run cell commit>", "exec"), G2)
os.chdir(old)
check("C2 B 실행 셀(커밋 경로): status ok·fold [0] 기록만, submission 그대로, '== H6 B DONE =='", G2["_h6_rec"].get("status") == "ok"
      and G2["_h6_rec"]["h11"].get("folds") == [0] and "== H6 B DONE ==" in buf.getvalue() and np.array_equal(pd.read_parquet(sp2).model.values, [PUB[i] for i in lg2.argmax(1)]))
# 셀 안 예외(가짜 final-logits 없음) → A 결과 유지 표시
G3 = dict(FAST_COMMIT=False, NB_T0=time.time(), FINAL_LOGITS=str(WORK / "nope.npz"), OUT=str(sp2))
os.chdir(work_nb)
buf = io.StringIO()
with contextlib.redirect_stdout(buf):
    exec(compile(cell_src, "<B run cell fail>", "exec"), G3)
os.chdir(old)
check("C3 섞기 실패(파일 없음) → 예외 잡음, '== H6 B SKIPPED (A kept) ==', submission 그대로", "error" in G3["_h6_rec"] and "== H6 B SKIPPED (A kept) ==" in buf.getvalue()
      and np.array_equal(pd.read_parquet(sp2).model.values, [PUB[i] for i in lg2.argmax(1)]))

print(f"== SMOKE B {'PASS' if ok else 'FAIL'} ==")
sys.exit(0 if ok else 1)
