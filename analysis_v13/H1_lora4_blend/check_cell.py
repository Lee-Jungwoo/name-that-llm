"""v13-H1 로컬 셀 점검 (design.md 4장 P2). CPU만, GPU·Qwen 없음.

노트북 name_that_llm_v13_H1.ipynb의 셀을 그대로 exec합니다.
A. 블렌드 셀(25)·게이트 셀(27)·Sinkhorn 셀(33, OOF 부분)을 로컬 OOF로 실행해 h1lib와 비교
   입력: ng·v9 = analysis_v10/oof_v10.npz, deb = out/v11/H4/ntl_deb_v11h4_oof.npz, v4 = analysis_v4/oof_v4.npz lora_oof
   (a) 노트북 기본 CFG(blend3 ng 0.2 / lora 0.4 / lora4 0.2 / deb 0.2): M1(블렌드), M2(게이트 뒤), SK(게이트 뒤 + Sinkhorn
       rho 0.35)의 argmax가 h1lib D4B(h6_eval.py와 같은 식)와 2,699행 모두 같음. 기대 M1 0.6375, M2 0.6446, SK 0.6479
   (b) blend3 ng 0.2 / lora 0.6 / lora4 0 / deb 0.2 -> h1lib V11과 모두 같음(SK 0.6446). v11 노트북 셀 24·26을 같은 입력으로
       돌린 결과와도 같음. use_lora4=False(lora4_oof None)에 v11 blend3(세 키)도 같음
   (c) v4 온도 1
B. v4 추론 셀(20)의 함수 단위 점검 (CPU 가짜 상태): load_lora_v4의 assert, save_lora4_npz의 키, GPU·가중치 없음 예외
   - 로더 cfg는 실제 v4 가중치 data/weights_v4/ntl_lora_full.pt의 cfg·labels를 쓰고 state만 가짜 모델 것으로 바꿈

사용: out/v11/H4/smoke/venv/bin/python -I -W ignore analysis_v13/H1_lora4_blend/check_cell.py > analysis_v13/H1_lora4_blend/logs/check_cell.log
끝 줄: "check_cell 결과: 모두 통과" 또는 "check_cell 결과: 실패 있음"
"""
import ast
import contextlib
import io
import json
import sys
import tempfile
import time
import types
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "analysis_v12/H1_blend_w"))
from h1lib import DEB_PATHS, LABELS, W_BASE, Blend, best_t, load_base, load_deb, lsm, sinkhorn_balance  # noqa: E402
from sklearn.metrics import balanced_accuracy_score  # noqa: E402

T0 = time.time()
NB = ROOT / "name_that_llm_v13_H1.ipynb"
NB11 = ROOT / "name_that_llm_v11.ipynb"
src = ["".join(c["source"]) for c in json.load(open(NB, encoding="utf-8"))["cells"]]
src11 = ["".join(c["source"]) for c in json.load(open(NB11, encoding="utf-8"))["cells"]]
I_V4, I_BLEND, I_GATE, I_SK = 20, 25, 27, 33
assert src[I_V4].startswith("# v13-H1: v4 LoRA 추론")
assert src[I_BLEND].startswith("import itertools") and src[I_GATE].startswith("from scipy.special import log_softmax")
assert src[I_SK].startswith("def sinkhorn_balance(")
assert src11[24].startswith("import itertools") and src11[26].startswith("from scipy.special import log_softmax")
cfg_node = next(n for n in ast.parse(src[8]).body if isinstance(n, ast.Assign) and n.targets[0].id == "CFG")
CFG = eval(compile(ast.Expression(cfg_node.value), "<cfg>", "eval"))
cfg11_node = next(n for n in ast.parse(src11[8]).body if isinstance(n, ast.Assign) and n.targets[0].id == "CFG")
CFG11 = eval(compile(ast.Expression(cfg11_node.value), "<cfg11>", "eval"))
print(f"노트북 {NB.name}: 셀 {I_V4}(v4 추론), {I_BLEND}(블렌드), {I_GATE}(게이트), {I_SK}(Sinkhorn)")
print(f"CFG use_lora4={CFG['use_lora4']}, lora4_fold_files={CFG['lora4_fold_files']}, lora4_full_file={CFG['lora4_full_file']}, "
      f"blend3={CFG['blend3']}, gate_alpha={CFG['gate_alpha']}, gate_c={CFG['gate_c']}, sinkhorn rho/iters/damping="
      f"{CFG['sinkhorn_rho']}/{CFG['sinkhorn_iters']}/{CFG['sinkhorn_damping']}")
print(f"v11 CFG와 다른 키: {sorted(k for k in set(CFG) | set(CFG11) if CFG.get(k) != CFG11.get(k))}")

all_ok = True


def check(name, ok, detail=""):
    global all_ok
    all_ok &= bool(ok)
    print(f"  {'통과' if ok else '실패'} | {name}" + (f" | {detail}" if detail else ""))


# ------------------------------------------------------------------ 입력
D = load_base()
y, folds = D["y"], D["folds"]
N, K = len(y), len(LABELS)
deb = load_deb(DEB_PATHS["H4"], D)
v4z = np.load(ROOT / "analysis_v4/oof_v4.npz", allow_pickle=True)
assert (v4z["y"] == y).all() and (v4z["fold"] == D["fold"]).all()
v4 = v4z["lora_oof"].astype(np.float32)
train = pd.DataFrame(dict(id=D["ids"].astype(str), text=[""] * N))
TEST_N = 3
test = pd.DataFrame(dict(id=[f"t{i}" for i in range(TEST_N)], text=[""] * TEST_N))
rng = np.random.default_rng(0)
fake_test = {k: rng.normal(size=(TEST_N, K)).astype(np.float32) for k in ("ng", "lora", "deb", "lora4")}
print(f"\n입력: 지문 {N}개 | ng {D['ng'].shape} {D['ng'].dtype}, v9 {D['lora'].shape} {D['lora'].dtype}, deb {deb.shape} {deb.dtype}, "
      f"v4 {v4.shape} {v4.dtype} | test 가짜 {TEST_N}행")

# ------------------------------------------------------------------ h1lib 기준 (h6_eval.py와 같은 식)
b = Blend(D["ng"], D["lora"], deb, y, folds)
T4 = best_t(v4, y)
W_REST = dict(lora=0.4, deb=0.2, ng=0.2)
REF = {}
for arm, bl in (("V11", b.blend(W_BASE)), ("D4B", b.blend(W_REST) + 0.2 * lsm(v4, T4))):
    g = b.gate(bl)
    REF[arm] = dict(M1=bl.argmax(1), M2=g.argmax(1), SK=sinkhorn_balance(g).argmax(1))
ba = lambda p: balanced_accuracy_score(y, p)
print("h1lib 기준: " + " | ".join(f"{a} " + " / ".join(f"{k} {ba(v):.4f}" for k, v in R.items()) for a, R in REF.items())
      + f" | v4 온도 {T4}, h1lib 분기 온도 {b.T}")


def run_cells(cells, cfg, lora4_oof, lora4_test, source=src, deb_on=True):
    ns = dict(np=np, pd=pd, balanced_accuracy_score=balanced_accuracy_score, K=K, LABELS=LABELS, CFG=dict(cfg),
              train=train, test=test, y=y, cv_folds=folds, holdout_idx=folds[0][1], WORK_DIR=Path(tempfile.mkdtemp()),
              oof_ng=D["ng"], ng_test=fake_test["ng"], lora_oof=D["lora"], lora_test=fake_test["lora"],
              deb_oof=deb if deb_on else None, deb_test=fake_test["deb"] if deb_on else None,
              lora4_oof=lora4_oof, lora4_test=lora4_test, L2I={l: i for i, l in enumerate(LABELS)})
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        for i in cells:
            exec(compile(source[i], f"<cell {i}>", "exec"), ns)
    return ns, buf.getvalue()


def nb_preds(ns):
    sk = ns["sinkhorn_balance"](ns["eval_lp"], CFG["sinkhorn_rho"], CFG["sinkhorn_iters"], CFG["sinkhorn_damping"])
    return dict(M1=ns["eval_lp_pre"].argmax(1), M2=ns["eval_lp"].argmax(1), SK=sk.argmax(1))


def compare(tag, P, R, expect):
    for k in ("M1", "M2", "SK"):
        nd = int((P[k] != R[k]).sum())
        v = ba(P[k])
        ok = nd == 0 and (expect.get(k) is None or abs(v - expect[k]) < 5e-5)
        check(f"{tag} {k}: argmax 차이 {nd}개 / {N}행", ok, f"노트북 BA {v:.4f}, h1lib {ba(R[k]):.4f}"
              + (f", 기대 {expect[k]}" if expect.get(k) else ""))


def kernel_lines(out, keys=("v4 LoRA 온도", "n-gram 온도", "LoRA 온도", "DeBERTa 온도", "고정한 가중치", "최종 검증 BA",
                            "게이트 입력 분기", "OOF BA: 블렌드", "  rho=0.35")):
    return [l for l in out.splitlines() if l.startswith(keys)]


# ------------------------------------------------------------------ A(a) 노트북 기본 CFG = D4B
print(f"\n== A(a) 노트북 기본 CFG (blend3 {CFG['blend3']}) vs h1lib D4B")
ns, out = run_cells([I_BLEND, I_GATE, I_SK], CFG, v4, fake_test["lora4"])
compare("D4B", nb_preds(ns), REF["D4B"], dict(M1=0.6375, M2=0.6446, SK=0.6479))
check("(c) v4 온도 1", ns["T_LORA4"] == 1, f"노트북 T_LORA4 {ns['T_LORA4']}, h1lib best_t {T4}")
check("분기 온도가 h1lib와 같음", (ns["T_NG"], ns["T_LORA"], ns["T_DEB"]) == (b.T["ng"], b.T["lora"], b.T["deb"]),
      f"노트북 ng/lora/deb {ns['T_NG']}/{ns['T_LORA']}/{ns['T_DEB']}")
check("게이트 입력은 ng·v9·deb 세 분기 (v4 없음)", len(ns["gate_oof_lps"]) == 3 and all(
    a is bb for a, bb in zip(ns["gate_oof_lps"], [ns["ng_oof_lp"], ns["lora_lp"], ns["deb_lp"]])))
z = np.load(ns["WORK_DIR"] / "oof_v10.npz")
check("oof_v10.npz 키에 lora4_logits", sorted(z.files) == sorted(["y", "ids", "ng_logits", "lora_logits", "deb_logits", "lora4_logits"])
      and np.array_equal(z["lora4_logits"], v4), f"키 {sorted(z.files)}")
check("test 블렌드도 네 분기 (몫 0.2·0.4·0.2·0.2)", np.allclose(ns["test_lp_pre"], sum(
    w * ns["test_lps"][k] for k, w in CFG["blend3"].items())), f"test_lps 키 {list(ns['test_lps'])}")
print("  셀 출력 줄: " + "\n  셀 출력 줄: ".join(kernel_lines(out)))

# ------------------------------------------------------------------ A(b) lora4 몫 0 = V11
print("\n== A(b) blend3 ng 0.2 / lora 0.6 / lora4 0 / deb 0.2 vs h1lib V11 (그리고 v11 노트북 셀 24·26)")
cfg0 = dict(CFG, blend3=dict(ng=0.2, lora=0.6, lora4=0.0, deb=0.2))
ns0, _ = run_cells([I_BLEND, I_GATE, I_SK], cfg0, v4, fake_test["lora4"])
compare("lora4 몫 0", nb_preds(ns0), REF["V11"], dict(M1=0.6342, M2=0.6420, SK=0.6446))
ns11, _ = run_cells([24, 26, 32], CFG11, None, None, source=src11)
P11 = nb_preds(ns11)
compare("v11 노트북 셀(같은 입력)", P11, REF["V11"], dict(M1=0.6342, M2=0.6420, SK=0.6446))
check("lora4 몫 0의 게이트 뒤 OOF 로그 확률 = v11 노트북 (최대 차이)", np.abs(ns0["eval_lp"] - ns11["eval_lp"]).max() < 1e-9,
      f"{np.abs(ns0['eval_lp'] - ns11['eval_lp']).max():.2e}")
cfg_off = dict(CFG, use_lora4=False, blend3=CFG11["blend3"])
ns_off, _ = run_cells([I_BLEND, I_GATE, I_SK], cfg_off, None, None)
compare("use_lora4=False + v11 blend3", nb_preds(ns_off), REF["V11"], {})
try:
    run_cells([I_BLEND], dict(CFG, use_lora4=False), None, None)
    check("lora4 없는데 blend3에 lora4 0.2 -> assert로 멈춤", False, "멈추지 않음")
except AssertionError as e:
    check("lora4 없는데 blend3에 lora4 0.2 -> assert로 멈춤", True, f"AssertionError {str(e)[:80]}")
try:
    run_cells([I_BLEND], dict(CFG, blend3=dict(ng=0.2, lora=0.5, lora4=0.2, deb=0.2)), v4, fake_test["lora4"])
    check("blend3 합 1.1 -> assert로 멈춤", False, "멈추지 않음")
except AssertionError:
    check("blend3 합 1.1 -> assert로 멈춤", True)

# ------------------------------------------------------------------ B. v4 추론 셀 단위 점검
print("\n== B. v4 추론 셀(셀 20) 단위 점검 (CPU 가짜 상태)")
import torch  # noqa: E402
from torch import nn  # noqa: E402

real = torch.load(ROOT / "data/weights_v4/ntl_lora_full.pt", map_location="cpu", weights_only=True)
print(f"  실제 v4 full cfg: " + ", ".join(f"{k}={real['cfg'].get(k)!r}" for k in
                                      ("echo_input", "keep_layers", "depths", "max_len", "lora_r", "lora_alpha", "lora_pool_mode"))
      + f" | 'lora_pool_mode' 키 있음 {'lora_pool_mode' in real['cfg']} | 상태 키 {len(real['state'])}개")


class Fake(nn.Module):
    def __init__(self):
        super().__init__()
        self.base = nn.Linear(4, 4)
        self.A = nn.Linear(4, 2, bias=False)
        self.head = nn.Linear(2, 3)
        for p in self.base.parameters():
            p.requires_grad_(False)


tree = ast.parse(src[I_V4])
defs = ast.Module(body=[n for n in tree.body if not isinstance(n, ast.If)], type_ignores=[])
ns4 = dict(np=np, torch=torch, CFG=dict(CFG), LABELS=LABELS, train=train, test=test, y=y, cv_folds=folds)
exec(compile(defs, "<cell 20 defs>", "exec"), ns4)
load_lora_v4, save_lora4_npz = ns4["load_lora_v4"], ns4["save_lora4_npz"]
tmp = Path(tempfile.mkdtemp())
m_src = Fake()
good_state = {n: p.detach().clone() + 1.0 for n, p in m_src.named_parameters() if p.requires_grad}


def ck(path, cfg=None, state=None, labels=None):
    torch.save({"state": good_state if state is None else state, "cfg": dict(real["cfg"]) if cfg is None else cfg,
                "labels": list(real["labels"]) if labels is None else labels}, path)
    return path


m = Fake()
load_lora_v4(m, ck(tmp / "good.pt"))
same = all(torch.equal(dict(m.named_parameters())[n], v) for n, v in good_state.items())
check("실제 v4 cfg·labels + 맞는 키 -> 불러오고 값이 같음", same)
load_lora_v4(Fake(), ck(tmp / "sample.pt", cfg=dict(real["cfg"], lora_pool_mode="sample")))
check("lora_pool_mode=\"sample\" 명시 -> 통과", True)
bad = {
    "lora_pool_mode=\"full\" (v9 가중치)": dict(cfg=dict(real["cfg"], lora_pool_mode="full")),
    "echo_input False": dict(cfg=dict(real["cfg"], echo_input=False)),
    "echo_input 없음": dict(cfg={k: v for k, v in real["cfg"].items() if k != "echo_input"}),
    "keep_layers 20": dict(cfg=dict(real["cfg"], keep_layers=20)),
    "depths 다름": dict(cfg=dict(real["cfg"], depths=[2, 4, 6])),
    "max_len 512": dict(cfg=dict(real["cfg"], max_len=512)),
    "lora_r 8": dict(cfg=dict(real["cfg"], lora_r=8)),
    "lora_alpha 16": dict(cfg=dict(real["cfg"], lora_alpha=16)),
    "라벨 순서 다름": dict(labels=list(reversed(real["labels"]))),
    "남는 키": dict(state=dict(good_state, extra=torch.zeros(1))),
    "없는 키 (head.bias 빠짐)": dict(state={k: v for k, v in good_state.items() if k != "head.bias"}),
}
for name, kw in bad.items():
    try:
        load_lora_v4(Fake(), ck(tmp / "bad.pt", **kw))
        check(f"{name} -> assert로 멈춤", False, "멈추지 않음")
    except (AssertionError, KeyError) as e:
        check(f"{name} -> assert로 멈춤", True, f"{type(e).__name__}: {str(e)[:90]}")
# 실제 가중치 하나(full)를 진짜 키 집합으로 점검: 키 160개가 v11 StyleClassifier의 학습 파라미터 이름 꼴인지
keys = sorted(real["state"])
n_lora = sum(k.endswith((".A.weight", ".B.weight")) for k in keys)
n_norm = sum(k.startswith("norms.") for k in keys)
n_head = sum(k.startswith("head.") for k in keys)
check("실제 v4 키 160개 = LoRA A·B 144 (18층 × q/k/v/o × 2) + norms 14 (깊이 7 × 2) + head 2",
      (len(keys), n_lora, n_norm, n_head) == (160, 144, 14, 2), f"{len(keys)} = {n_lora} + {n_norm} + {n_head}")

oof_f = rng.normal(size=(N, K)).astype(np.float32)
test_f = rng.normal(size=(TEST_N, K)).astype(np.float32)
save_lora4_npz(tmp / "ntl_lora_v4_oof.npz", oof_f, test_f)
z = np.load(tmp / "ntl_lora_v4_oof.npz")
v9k = np.load(ROOT / "out/v11/final_kernel_out/ntl_lora_v9_oof.npz")
check("ntl_lora_v4_oof.npz 키 = oof, test, y, fold, ids, test_ids (v9 커널 OOF 파일과 같은 키)",
      sorted(z.files) == sorted(["oof", "test", "y", "fold", "ids", "test_ids"]) == sorted(v9k.files), f"키 {sorted(z.files)}")
check("npz 값: oof·test 그대로, y·ids·fold가 oof_v10·oof_v4와 같음",
      np.array_equal(z["oof"], oof_f) and np.array_equal(z["test"], test_f) and (z["y"] == y).all()
      and (z["ids"] == D["ids"].astype(str)).all() and (z["fold"] == D["fold"]).all() and list(z["test_ids"]) == list(test.id))

# 주 블록: GPU 없음, 가중치 없음 -> 예외
def build_stub(*a, **k):
    raise RuntimeError("build_classifier가 불렸습니다 (점검에서는 불리면 안 됨)")


def run_main(device_type, found):
    ns_m = dict(ns4, device=types.SimpleNamespace(type=device_type), base_dir="/fake/qwen3-4b-base",
                find_optional=lambda f: (Path("/kaggle/input/x") / f) if found(f) else None, build_classifier=build_stub,
                gc=__import__("gc"), K=K, holdout_idx=folds[0][1], balanced_accuracy_score=balanced_accuracy_score,
                elapsed=lambda: "0분", WORK_DIR=tmp)
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        exec(compile(src[I_V4], "<cell 20>", "exec"), ns_m)
    return buf.getvalue()


for name, dev, found, exc in [("GPU 없음 (cpu)", "cpu", lambda f: True, AssertionError),
                              ("ntl_lora_fold3.pt 없음", "cuda", lambda f: f != "ntl_lora_fold3.pt", FileNotFoundError),
                              ("ntl_lora_full.pt 없음", "cuda", lambda f: f != "ntl_lora_full.pt", FileNotFoundError)]:
    try:
        run_main(dev, found)
        check(f"{name} -> 멈춤", False, "멈추지 않음")
    except exc as e:
        check(f"{name} -> 멈춤 ({exc.__name__}, 모델을 만들기 전)", True, str(e)[:100])
try:
    run_main("cuda", lambda f: True)
    check("가중치 6개가 다 있으면 build_classifier까지 감", False)
except RuntimeError as e:
    check("가중치 6개가 다 있으면 build_classifier까지 감", "build_classifier" in str(e))
ns4["CFG"]["use_lora4"] = False
out_off = run_main("cpu", lambda f: False)
check("use_lora4=False면 건너뜀", "건너뜁니다" in out_off, out_off.strip())

print(f"\n소요 {time.time() - T0:.0f}초")
print("check_cell 결과: " + ("모두 통과" if all_ok else "실패 있음"))
sys.exit(0 if all_ok else 1)
