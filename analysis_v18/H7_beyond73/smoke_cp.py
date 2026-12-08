"""v18-H7 C′ 우리 코드 경로 CPU smoke (가짜 입력, 네트워크·GPU·외부 가중치 없음).

E1~E6: h7_ext.ext_lp — 라벨 이름 맞추기(우리 순서 → 공개 sorted), 온도·가중, status skip·id 순서·라벨·비정상 값이면 멈춤
I1~I2: 바뀐 infer.py 셀이 문법상 맞고 RUNNERS에 'ext'가 있음, run_ext가 infer.py 이름(LP, test, LABELS, log)만 씀
R1~R3: 실행 셀을 경로만 바꿔 직접 실행 — 가짜 h6_h11.py가 ok npz를 쓰면 READY, skip이면 DEGENERATE, 프로세스가 죽어도 DEGENERATE
사용: .venv/bin/python -I analysis_v18/H7_beyond73/smoke_cp.py
"""
import ast
import contextlib
import io
import json
import os
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
import h7_ext  # noqa: E402
import make_kernel_cp as cp  # noqa: E402

OURS = ['gpt-5.5', 'gpt-5.6-luna', 'gpt-5.6-sol', 'gpt-5.6-terra', 'gpt-6-astra', 'gemini-3.1-pro-preview', 'gemini-3.6-flash', 'gemini-3.7-flash',
        'gemini-3.8-flash', 'claude-fable-5', 'claude-opus-4-6', 'claude-opus-4-8', 'claude-opus-5', 'claude-sonnet-5', 'qwen3.8-max', 'glm-5.3',
        'glm-5.3-flash', 'kimi-k3']
PUB = sorted(OURS)
n_ok = n_all = 0


def check(name, cond, detail=""):
    global n_ok, n_all
    n_all += 1
    n_ok += bool(cond)
    print(f"{'PASS' if cond else 'FAIL'} {name} {detail}", flush=True)


def fake_npz(path, ids, status="ok", T=1.7, logits=None, labels=OURS):
    rng = np.random.default_rng(0)
    lg = rng.normal(size=(len(ids), 18)) if logits is None else logits
    np.savez(path, status=np.array(status), rec=np.array(json.dumps(dict(error="x" if status != "ok" else ""))), ids=np.array(ids, dtype="U"),
             labels=np.array(labels), logits=lg, T=np.array(T), folds=np.array([0]))


def raises(f):
    try:
        f()
        return False
    except Exception:  # noqa: BLE001
        return True


def main():
    tmp = Path(tempfile.mkdtemp(prefix="h7cp_", dir=os.environ.get("H7_SMOKE_DIR", str(ROOT / "out/v18/H7"))))
    ids = [f"id{i:03d}" for i in range(7)]
    # E1 라벨 이름 맞추기: 행 i의 1순위를 우리 순서 열 i로 둠 → 공개 열에서 같은 이름이어야 함
    lg = np.full((7, 18), -5.0)
    for i in range(7):
        lg[i, i * 2] = 5.0
    fake_npz(tmp / "a.npz", ids, logits=lg)
    lp = h7_ext.ext_lp(tmp / "a.npz", ids, PUB, 2.0, log=lambda *x: None)
    names = [PUB[j] for j in lp.argmax(1)]
    check("E1 라벨 이름 맞추기", names == [OURS[i * 2] for i in range(7)], str(names[:3]))
    x = lg[:, [OURS.index(l) for l in PUB]] / 1.7
    ref = (x - x.max(1, keepdims=True)) - np.log(np.exp(x - x.max(1, keepdims=True)).sum(1, keepdims=True))
    check("E2 값 = log_softmax(로짓/T) × w", np.allclose(lp, 2.0 * ref) and np.allclose(np.exp(lp / 2.0).sum(1), 1.0))
    fake_npz(tmp / "s.npz", ids, status="skip")
    check("E3 status skip → 멈춤", raises(lambda: h7_ext.ext_lp(tmp / "s.npz", ids, PUB, 2.0, log=lambda *x: None)))
    check("E4 id 순서 다름 → 멈춤", raises(lambda: h7_ext.ext_lp(tmp / "a.npz", ids[::-1], PUB, 2.0, log=lambda *x: None)))
    fake_npz(tmp / "l.npz", ids, labels=OURS[:17] + ["other"])
    check("E5 라벨 집합 다름 → 멈춤", raises(lambda: h7_ext.ext_lp(tmp / "l.npz", ids, PUB, 2.0, log=lambda *x: None)))
    bad = np.zeros((7, 18))
    bad[2, 3] = np.nan
    fake_npz(tmp / "n.npz", ids, logits=bad)
    check("E6 비정상 값 → 멈춤", raises(lambda: h7_ext.ext_lp(tmp / "n.npz", ids, PUB, 2.0, log=lambda *x: None)))

    nb = json.loads((cp.OUT / f"{cp.SLUG}.ipynb").read_text())
    src = lambda c: "".join(c["source"])  # noqa: E731
    rec = json.loads((cp.OUT / "make_record.json").read_text())
    i_inf = rec["changed_src_cells"][0]
    inf = src(nb["cells"][i_inf]).split("\n", 1)[1]
    tree = ast.parse(inf)
    runners = [n for n in ast.walk(tree) if isinstance(n, ast.Assign) and getattr(n.targets[0], "id", "") == "RUNNERS"]
    keys = [k.value for k in runners[0].value.keys] if runners else []
    check("I1 바뀐 infer.py 문법 OK, RUNNERS = l24·enc·ext", keys == ["l24", "enc", "ext"], str(keys))
    fn = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "run_ext"]
    used = {n.id for n in ast.walk(fn[0]) if isinstance(n, ast.Name)} if fn else set()
    defined = {n.id for n in ast.walk(tree) if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store)} | {n.name for n in tree.body if isinstance(n, ast.FunctionDef)}
    check("I2 run_ext 이름 = infer.py에 있는 것(LP, test, LABELS, log)", {"LP", "test", "LABELS", "log"} <= used and {"LP", "test", "LABELS"} <= defined
          and "log" in defined, str(sorted(used)))

    # R: 실행 셀을 경로만 바꿔 직접 실행
    run = src(nb["cells"][rec["inserted"][2]])
    data = tmp / "data"
    data.mkdir()
    tr = pd.read_csv(ROOT / "data/name-that-llm/train.csv", usecols=["id", "model"]).groupby("model").head(2)   # 18 라벨 모두
    tr.to_csv(data / "train.csv", index=False)
    te = pd.read_csv(ROOT / "data/name-that-llm/test.csv")
    te.to_csv(data / "test.csv", index=False)
    work = tmp / "work"
    work.mkdir()
    (work / "h7_ext.py").write_text((HERE / "h7_ext.py").read_text())
    for case, body, want in [("ok", "status='ok'", "READY"), ("skip", "status='skip'", "DEGENERATE"), ("crash", "raise SystemExit(3)", "DEGENERATE")]:
        out = tmp / f"h11_{case}.npz"
        fake = f'''import sys, json, numpy as np, pandas as pd
a = sys.argv
out = a[a.index('--out') + 1]
assert a[a.index('--max-folds') + 1] == ('1' if {case!r} != 'ok2' else '1')
{body}
ids = pd.read_csv(a[a.index('--test-csv') + 1]).id.astype(str).values
np.savez(out, status=np.array(status), rec=np.array(json.dumps(dict(argv=a[1:]))), ids=ids.astype('U'), labels=np.array({OURS!r}),
         logits=np.random.default_rng(1).normal(size=(len(ids), 18)), T=np.array(1.5), folds=np.array([0]))
'''
        (work / "h6_h11.py").write_text(fake)
        cell = (run.replace("'/kaggle/input/competitions/name-that-llm'", repr(str(data))).replace(repr(cp.EXT_PATH), repr(str(out)))
                .replace("'/kaggle/temp'", repr(str(tmp))))
        for fast in (True, False):
            g = dict(FAST_COMMIT=fast, NB_T0=0.0, __name__="__cell__")
            buf = io.StringIO()
            cwd = os.getcwd()
            os.chdir(work)
            try:
                with contextlib.redirect_stdout(buf):
                    exec(compile(cell, "run_cell", "exec"), g)  # noqa: S102  (우리 셀, 경로만 바꿈)
            finally:
                os.chdir(cwd)
                sys.modules.pop("h7_ext", None)
            txt = buf.getvalue()
            good = f"== H7 CP " in txt and want in txt.split("== H7 CP ")[-1]
            check(f"R {case} FAST_COMMIT={fast} → {want}", good, txt.strip().split("\n")[-1][:120])
            if not good:
                print("    record:", [x for x in txt.split("\n") if x.startswith("H7 C′ record")][:1])
    print(f"### smoke_cp: {n_ok}/{n_all} PASS ({tmp})")
    sys.exit(0 if n_ok == n_all else 1)


if __name__ == "__main__":
    main()
