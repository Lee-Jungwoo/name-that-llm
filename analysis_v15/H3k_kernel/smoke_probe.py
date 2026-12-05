"""v15-H3k 추론 방식 재기 커널의 CPU 점검 (design.md 7장 P1, L9 일부).

작은 무작위 Qwen3(out/v12/H4/cpu_check/tiny_qwen3, 18층, hidden 32, 실제 Qwen3 토크나이저)로 재기 커널 노트북 전체를 CPU(fp32, 양자화 없음)로 돌립니다.
- 가짜 fold 0 어댑터: 판독기 셀로 올린 작은 모델의 학습 파라미터에 무작위 값을 넣어 H3m 어댑터와 같은 형식으로 저장
- 가짜 "PC OOF": train_h3.py의 tokenize_all·predict_logits와 같은 원문으로 같은 어댑터를 따로 추론한 값(fold 0 행). 다른 fold 행은 0
- 기대: 방식 cpu가 끝까지 돌고 1순위 일치율 1.0, 최대 차이 ≤ 1e-4, sha256 대조 코드가 돎, h3k_probe.json·h3k_probe_logits.npz, 끝 표시
- L9: 판독기 셀의 정의 일곱 개가 train_h3.py 원문과 같음, 토큰화 결과(접두 151643 + 지문 + 구분 + 지문, 사본당 383토큰)가 손으로 만든 기대와 같음
사용: out/v11/H4/smoke/venv/bin/python -I -W ignore analysis_v15/H3k_kernel/smoke_probe.py <작업 폴더(새 폴더)>
"""
import contextlib, hashlib, io, json, os, shutil, sys, time
from pathlib import Path

import numpy as np
import pandas as pd

T0 = time.time()
HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
sys.path.insert(0, str(HERE))
import h3k_common as C  # noqa: E402

NB = HERE / "probe/ntl-v15-h3k-probe.ipynb"
WORK = Path(sys.argv[1]).resolve()
assert not WORK.exists() or not any(WORK.iterdir()), f"{WORK}는 빈 새 폴더여야 합니다."
WORK.mkdir(parents=True, exist_ok=True)
MODEL = WORK / "tiny_qwen3"
shutil.copytree(ROOT / "out/v12/H4/cpu_check/tiny_qwen3", MODEL)
INP, RUN = WORK / "input", WORK / "run"
WDS = INP / "datasets/blkbeansoymilk/ntl-v15-h3k-weights"
COMP = INP / "competitions/name-that-llm"
for d in (WDS, COMP, RUN):
    d.mkdir(parents=True)
for f in ("train.csv", "test.csv"):
    os.symlink(ROOT / "data/name-that-llm" / f, COMP / f)
ok = True


def check(name, cond, detail=""):
    global ok
    ok &= bool(cond)
    print(f"{'PASS' if cond else 'FAIL'} {name} {detail}", flush=True)


def rss_gb():
    for line in open("/proc/self/status"):
        if line.startswith("VmHWM"):
            return int(line.split()[1]) / 2**20


cells = ["".join(c["source"]) for c in json.load(open(NB, encoding="utf-8"))["cells"] if c["cell_type"] == "code"]
assert len(cells) == 3
SETUP, READER, RUNC = cells
sha_cfg = {"config.json": hashlib.sha256((MODEL / "config.json").read_bytes()).hexdigest(), "없는파일.bin": "0" * 64}
os.environ.update(NTL_INPUT=str(INP), NTL_WORK=str(RUN), NTL_BASE_MODEL=str(MODEL), NTL_H3K_CPU_CHECK="1", CUDA_VISIBLE_DEVICES="",
                  NTL_CFG=json.dumps(dict(probe_modes=["cpu"], base_sha256=sha_cfg)))

# ---- L9: 판독기 원문 = train_h3.py 원문
src = C.taken_source()
check("L9 판독기 정의 일곱 개가 train_h3.py 원문 그대로 셀에 있음", all(src[n] in READER for n in C.TAKE), f"train_h3.py md5 {C.md5(C.TRAIN_H3)}")

# ---- 가짜 어댑터와 가짜 PC OOF (노트북 셀과 따로: 같은 원문을 다른 이름 공간에서 실행)
G0 = {"__name__": "__h3k_fake__"}
buf = io.StringIO()
with contextlib.redirect_stdout(buf):
    exec(compile(SETUP, "<setup>", "exec"), G0)
    exec(compile(READER, "<reader>", "exec"), G0)
torch = G0["torch"]
train = pd.read_csv(ROOT / "data/name-that-llm/train.csv")
train["text"] = train["text"].astype(str)
test = pd.read_csv(ROOT / "data/name-that-llm/test.csv")
pc = np.load(ROOT / "out/v15/H3/oof.npz")  # fold 번호만 씀 (커널 분할 = analysis_v4/oof_v4.npz의 fold)
assert (pc["ids"] == train.id.astype(str).values).all()
fold = pc["fold"].astype(int)
y = train.model.map({l: i for i, l in enumerate(C.LABELS)}).values
rows = np.where(fold == 0)[0]
with contextlib.redirect_stdout(buf):
    model, tok, info = G0["h3k_build"](str(MODEL), torch.device("cpu"), "cpu")
g = torch.Generator().manual_seed(7)
state = {n: (torch.randn(p.shape, generator=g) * 0.05) for n, p in model.named_parameters() if p.requires_grad}
ad_cfg = dict(G0["CFG"], lora_stage2_seed=42)
torch.save({"state": state, "cfg": ad_cfg, "labels": C.LABELS, "seed": 42, "fold": 0}, WDS / "ntl_lora_v15h3_fold0_s42.pt")
G0["h3k_load_adapter"](model, WDS / "ntl_lora_v15h3_fold0_s42.pt", seed=42, fold=0)
with contextlib.redirect_stdout(buf):
    ref = G0["predict_logits"](model, tok, torch.device("cpu"), train.text.values[rows], tag="fake_ref")
    ref_test = G0["predict_logits"](model, tok, torch.device("cpu"), test.text.fillna("").astype(str).values, tag="fake_test")
oof = np.zeros((len(train), 18), dtype=np.float32)
oof[rows] = ref
np.savez(WDS / "ntl_lora_v15h3m_s42_oof.npz", oof=oof, test=ref_test, y=y, fold=fold, ids=train.id.astype(str).values.astype("U"),
         test_ids=test.id.astype(str).values.astype("U"), labels=np.array(C.LABELS))
np.savez(WDS / "ntl_lora_v15h3_oof_fold0_s42.npz", oof=ref, idx=rows, fold=0, y=y[rows], ids=train.id.astype(str).values[rows].astype("U"), seed=42,
         test=ref_test, test_ids=test.id.astype(str).values.astype("U"))
print(f"가짜 입력 만듦: 어댑터 키 {len(state)}개, fold 0 {len(rows)}행 | {time.time() - T0:.0f}초")

# ---- L9: 토큰화 기대 (접두 + 지문[:383] + 구분 + 지문[:383], 풀링은 두 번째 사본)
sub = train.text.values[:200]
ids_list, starts = G0["tokenize_all"](tok, sub)
sep = tok("\n\n", add_special_tokens=False)["input_ids"]
good = True
for t, ids, st in zip(sub, ids_list, starts):
    raw = tok(t, add_special_tokens=False)["input_ids"][:383]
    good &= list(ids) == [151643] + raw + sep + raw and st == 1 + len(raw) + len(sep)
check("L9 토큰화 = 접두 151643 + 지문(383토큰까지) + 구분 + 지문, 풀링 시작 = 두 번째 사본", good, f"구분 {sep}, 최대 {max(map(len, ids_list))}토큰")
bad = dict(ad_cfg, struct="L24M")
torch.save({"state": state, "cfg": bad, "labels": C.LABELS, "seed": 42, "fold": 0}, WORK / "bad_struct.pt")
torch.save({"state": state, "cfg": ad_cfg, "labels": C.LABELS[::-1], "seed": 42, "fold": 0}, WORK / "bad_labels.pt")
torch.save({"state": dict(list(state.items())[:-1]), "cfg": ad_cfg, "labels": C.LABELS, "seed": 42, "fold": 0}, WORK / "bad_keys.pt")
for name, kw in (("bad_struct", {}), ("bad_labels", {}), ("bad_keys", {}), ("seed", dict(seed=1042)), ("fold", dict(fold=3))):
    p = WORK / f"{name}.pt" if name.startswith("bad") else WDS / "ntl_lora_v15h3_fold0_s42.pt"
    try:
        G0["h3k_load_adapter"](model, p, **kw)
        raised = False
    except AssertionError:
        raised = True
    check(f"어댑터 확인이 어긋난 파일을 막음 ({name})", raised)
del model

# ---- P1: 노트북 전체 실행
G = {"__name__": "__h3k_probe__"}
t = time.time()
out = io.StringIO()
with contextlib.redirect_stdout(out):
    for i, c in enumerate(cells):
        exec(compile(c, f"<cell {i}>", "exec"), G)
log = out.getvalue()
(WORK / "probe_run.log").write_text(log, encoding="utf-8")
print(log[-2500:])
P = json.loads((RUN / "h3k_probe.json").read_text(encoding="utf-8"))
r = P["modes"]["cpu"]
check("P1 끝 표시", "== H3K PROBE DONE ==" in log and "== H3K PROBE FAIL ==" not in log and "Traceback" not in log)
check("P1 방식 cpu 끝까지", r["done"] and r["rows"] == len(rows), f"{r.get('s_per_row')}초/행")
check("P1 가짜 PC OOF와 1순위 일치 1.0, 최대 차이 ≤ 1e-4", r["top1_agree"] == 1.0 and r["maxdiff"] <= 1e-4, f"일치 {r['top1_agree']} 최대 차이 {r['maxdiff']:.3g}")
check("P1 test 3행 비교", r.get("test_top1_same") is True and r["test_maxdiff"] <= 1e-4, f"{r.get('test_maxdiff')}")
check("P1 sha256 대조 코드", P["sha256"]["config.json"]["same"] is True and P["sha256"]["없는파일.bin"]["same"] is False and P["sha256_all_same"] is False)
z = np.load(RUN / "h3k_probe_logits.npz")
check("P1 로짓 저장", set(["ref", "rows", "cpu", "cpu_test", "ref_test"]) <= set(z.files) and z["cpu"].shape == (len(rows), 18), str(sorted(z.files)))
check("P1 가장 긴 배치 탐침", r["longest"]["tokens"] == 1 + 383 + len(sep) + 383 and r["longest"]["oom"] is False, f"{r['longest']['tokens']}토큰")
check("P1 토큰 통계", P["tokens"]["bos_first"] is True and P["tokens"]["echo"] is True, str({k: P['tokens'][k] for k in ('max', 'truncated')}))
print(f"노트북 실행 {time.time() - t:.0f}초 | 합 {time.time() - T0:.0f}초 | 최대 메모리 {rss_gb():.2f}GB")
print("### H3k 재기 커널 CPU 점검 끝" if ok else "== SMOKE 실패 ==")
sys.exit(0 if ok else 1)
