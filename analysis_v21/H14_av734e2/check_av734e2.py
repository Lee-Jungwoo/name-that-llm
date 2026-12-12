"""v21-H14 check (design.md 3장): kernel_Av734e2 vs kernel_Av734p20 + E2 rule on fake tests. PASS 아니면 push 안 함.

Use: .venv/bin/python -I analysis_v21/H14_av734e2/check_av734e2.py   (log: logs/check_av734e2.log)
"""
import ast
import difflib
import json
import sys
import tempfile
import types
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import make_av734e2 as mb  # noqa: E402

ROOT = mb.ROOT
ok = True


def check(name, cond, detail=""):
    global ok
    ok &= bool(cond)
    print(f"{'PASS' if cond else 'FAIL'} {name} {detail}", flush=True)


def load(d):
    m = json.loads((d / "kernel-metadata.json").read_text(encoding="utf-8"))
    return m, json.loads((d / m["code_file"]).read_text(encoding="utf-8"))


mb_meta, nb_b = load(mb.BASE)
kd = HERE / "kernel_Av734e2"
md, nb_d = load(kd)
rec = json.loads((kd / "make_record.json").read_text(encoding="utf-8"))
cb, cd = nb_b["cells"], nb_d["cells"]
src = mb.src_of

# ---- N ----
check("N1 셀 수 = 기준 + 1", len(cd) == len(cb) + 1, f"{len(cb)} -> {len(cd)}")
pos = rec["new_cell"]
check("N2 새 셀 = NEW_CELL, 후처리 셀 바로 뒤", src(cd[pos]) == mb.NEW_CELL and mb.POST_MARK in src(cd[pos - 1]), f"자리 {pos}")
kept = cd[:pos] + cd[pos + 1:]
diffs = [i for i, (a, b) in enumerate(zip(cb, kept)) if json.dumps(a, sort_keys=True) != json.dumps(b, sort_keys=True)]
check("N3 바뀐 기존 셀 = infer.py 셀 하나", diffs == [rec["infer_cell"]], diffs)
a, b = src(cb[rec["infer_cell"]]), src(kept[rec["infer_cell"]])
ops = [(op, a.splitlines()[i1:i2], b.splitlines()[j1:j2]) for op, i1, i2, j1, j2 in
       difflib.SequenceMatcher(None, a.splitlines(), b.splitlines(), autojunk=False).get_opcodes() if op != "equal"]
removed = [x for _, la, _ in ops for x in la]
want_removed = ["def write_pred(pred, tag):", "    write_pred(decide(P), tag)", "            write_pred(probs.argmax(1), 'final blend with native q8')"]
check("N4 infer.py에서 없어진 줄 = 지정 세 줄뿐", sorted(removed) == sorted(want_removed), removed)
check("N5 save_final_logits 줄 그대로(FINAL_LOGITS 안 바뀜)", [l for l in a.splitlines() if "save_final_logits(" in l] == [l for l in b.splitlines() if "save_final_logits(" in l])
check("N6 마크다운 · 노트북 metadata 같음", all(x["cell_type"] == y["cell_type"] for x, y in zip(cb, kept)) and nb_d["metadata"] == nb_b["metadata"])
check("N7 pool 판 20 assert 셀 그대로", sum("245586" in src(c) or "245,586" in src(c) for c in cd) == sum("245586" in src(c) or "245,586" in src(c) for c in cb) >= 1)
check("N8 기준 노트북 sha = 제출한 Av734p20(ce234b4f…)", rec["base_ipynb_sha256"].startswith("ce234b4f"), rec["base_ipynb_sha256"][:12])

# ---- M ----
keys = sorted(k for k in set(mb_meta) | set(md) if mb_meta.get(k) != md.get(k))
check("M1 메타 차이 = id · title · code_file", set(keys) == {"id", "title", "code_file"}, keys)
check("M2 비공개 · 인터넷 끔 · GPU T4 · docker_image 없음", md.get("is_private") is True and md.get("enable_internet") is False
      and md.get("enable_gpu") is True and md.get("machine_shape") == "NvidiaTeslaT4" and "docker_image" not in md)
check("M3 폴더 노트북 하나", [p.name for p in kd.glob("*.ipynb")] == [md["code_file"]])

# ---- F: e2_assign ----
ns = {"np": np}
exec(mb.E2_FN, ns)
e2 = ns["e2_assign"]
rs = np.random.RandomState(0)
S = np.log(rs.dirichlet(np.ones(18), size=40))
G = np.repeat(np.arange(10), 4)
p_distinct = np.concatenate([rs.choice(18, 4, replace=False) for _ in range(10)])
n1, i1 = e2(p_distinct, S, G)
check("F1 겹침 없는 묶음 → 그대로", (n1 == p_distinct).all() and i1["changed"] == 0, i1)
p_dup = p_distinct.copy(); p_dup[1] = p_dup[0]; p_dup[5] = p_dup[6] = p_dup[7] = p_dup[4]   # 묶음 0 · 1만 겹침
n2, i2 = e2(p_dup, S, G)
inj = all(len(set(n2[G == g])) == (G == g).sum() for g in np.unique(G))
untouched = all((n2[G == g] == p_dup[G == g]).all() for g in np.unique(G) if len(set(p_dup[G == g])) == (G == g).sum())
# 바뀐 묶음은 (지금 라벨을 올린) 점수 합이 가능한 단사 배정 중 최대인지: 전수 검사(4행 × 18열 순열은 많아서, 바뀐 행만 다시 고른 것과 비교)
import itertools
def best_total(rows, cur):
    T = S[rows].copy(); T[np.arange(len(rows)), cur] = T.max(1) + 1e-6
    best = -np.inf
    for perm in itertools.permutations(range(18), len(rows)):
        v = T[np.arange(len(rows)), list(perm)].sum()
        best = max(best, v)
    return best, T
gg = 0; rows = np.flatnonzero(G == gg); best, T = best_total(rows, p_dup[rows])
check("F2 겹치는 묶음 → 묶음 안 라벨 모두 다름, 겹침 없던 묶음은 그대로, 최대 합", inj and untouched and i2["groups"] == 2
      and abs(T[np.arange(len(rows)), n2[rows]].sum() - best) < 1e-9, i2)
n3, i3 = e2(p_dup, S, np.arange(40))
check("F3 묶음 없음(모두 1행) → 그대로", (n3 == p_dup).all() and i3["groups"] == 0, i3)
S19 = np.log(rs.dirichlet(np.ones(18), size=19))
n4, i4 = e2(np.zeros(19, int), S19, np.zeros(19, int))
check("F4 크기 19 묶음 → 건너뜀", (n4 == 0).all() and i4["groups"] == 0, i4)

# ---- F5: 새 셀을 가짜 OUT · P_final · Gte 파일로 ----
labels = sorted(pd.read_csv(ROOT / "data/name-that-llm/train.csv", usecols=["model"]).model.unique())
with tempfile.TemporaryDirectory() as td:
    td = Path(td)
    ids = [f"t{i:03d}" for i in range(40)]
    pd.DataFrame({"id": ids, "text": ["x"] * 40}).to_csv(td / "test.csv", index=False)
    cell = mb.NEW_CELL.replace("/kaggle/temp/e2_gte.npy", str(td / "e2_gte.npy"))

    def run_cell(pred, gte, fast=False):
        out = td / "submission.parquet"
        pd.DataFrame({"id": ids, "model": np.asarray(labels)[pred]}).to_parquet(out, index=False)
        if gte is None:
            (td / "e2_gte.npy").unlink(missing_ok=True)
        else:
            np.save(td / "e2_gte.npy", gte)
        before = out.read_bytes()
        g = dict(FAST_COMMIT=fast, OUT=str(out), V1_TEST_CSV=str(td / "test.csv"), P_final=np.exp(S), labels=labels)
        exec(compile(cell, "e2_cell", "exec"), g)
        after = pd.read_parquet(out)
        return np.array([labels.index(m) for m in after.model]), before == out.read_bytes()

    r1, same1 = run_cell(p_distinct, G)
    check("F5a 새 셀: 겹침 없음 → OUT 바이트 그대로", same1 and (r1 == p_distinct).all())
    r2, same2 = run_cell(p_dup, G)
    check("F5b 새 셀: 겹침 → e2_assign과 같은 라벨로 OUT 고침", (not same2) and (r2 == n2).all())
    r3, same3 = run_cell(p_dup, None)
    check("F5c 새 셀: Gte 파일 없음 → OUT 바이트 그대로(SKIPPED)", same3)
    r4, same4 = run_cell(p_dup, np.arange(40))
    check("F5d 새 셀: 묶음 없음 → OUT 바이트 그대로", same4)
    r5, same5 = run_cell(p_dup, G, fast=True)
    check("F5e FAST_COMMIT 경로: selftest만, OUT 그대로", same5)

# ---- F6: 패치한 infer.py ----
isrc = src(cd[rec["infer_cell"]]).split("\n", 1)[1]
tree = ast.parse(isrc)
fns = {n.name: n for n in tree.body if isinstance(n, ast.FunctionDef)}
calls = [l.strip() for l in isrc.splitlines() if "write_pred(" in l and "def " not in l]
check("F6a infer.py compile, e2_assign · write_pred(S=None) 정의, 부르는 두 곳이 점수를 넘김",
      "e2_assign" in fns and [x.arg for x in fns["write_pred"].args.args] == ["pred", "tag", "S"]
      and calls == ["write_pred(decide(P), tag, decide_scores(P))",
                    "write_pred(probs.argmax(1), 'final blend with native q8', np.log(np.maximum(probs, 1e-15)))"], calls)
mod = ast.Module(body=[fns["e2_assign"], fns["write_pred"]], type_ignores=[])
with tempfile.TemporaryDirectory() as td:
    out = Path(td) / "sub.parquet"; logs = []
    g = dict(np=np, pd=pd, os=types.SimpleNamespace(makedirs=lambda *x, **k: None), LABELS=labels, Gte=G,
             test=pd.DataFrame({"id": [f"t{i}" for i in range(40)]}), a=types.SimpleNamespace(out=str(out)), log=lambda *x: logs.append(x))
    np_save = np.save
    g["np"] = types.SimpleNamespace(**{k: getattr(np, k) for k in dir(np) if not k.startswith("__")})
    g["np"].save = lambda path, arr: logs.append(("save", path, len(arr)))
    exec(compile(mod, "infer_fns", "exec"), g)
    g["write_pred"](p_dup, "t", S)
    w = pd.read_parquet(out).model.map(labels.index).values
    check("F6b write_pred(S) → e2_assign 라벨을 씀, Gte 저장 부름", (w == n2).all() and any(x[0] == "save" and x[1] == "/kaggle/temp/e2_gte.npy" for x in logs), logs[:2])
    g["write_pred"](p_dup, "t")
    w = pd.read_parquet(out).model.map(labels.index).values
    check("F6c write_pred(S 없음) → 그대로", (w == p_dup).all())

# ---- R ----
rd = json.loads((HERE / "req/av734e2.json").read_text(encoding="utf-8"))
check("R1 요청자 = T1 v21-H14 ctx_2e6c8cd95fa5, kaggle_kernel, timeout 0.3h", rd["requester_dispatch"] == "ctx_2e6c8cd95fa5"
      and rd["kind"] == "kaggle_kernel" and rd["timeout_h"] == 0.3 and rd["kernel_dir"] == "analysis_v21/H14_av734e2/kernel_Av734e2")
errs, _ = mb.expq.validate(rd, mb.expq.Config(repo_root=str(ROOT)))
check("R2 expq.validate 오류 0", errs == [], errs)
check("R3 download_dir 비었거나 없음", not (ROOT / rd["download_dir"]).exists() or not any((ROOT / rd["download_dir"]).iterdir()))

print("== CHECK AV734E2 " + ("PASS" if ok else "FAIL") + " ==")
sys.exit(0 if ok else 1)
