"""v19-H8 CPU checks: as27_plan arithmetic (= ledger.py numbers), floor exclusion and margin order, and the BUILT notebook's
27B stage cell (30) + blend cell (37) executed on CPU against a fake OUT / final logits with the real d27b.py in --dry-run
on fake inputs (v19-H2 test_d.py's fake_inputs): applied path, no-time skip path, FAST_COMMIT check path.

No torch, no network, no external weights. Use: .venv/bin/python analysis_v19/H8_as27/test_as27.py | tee analysis_v19/H8_as27/logs/test_as27.log
"""
import contextlib
import io
import json
import math
import os
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
H2 = ROOT / "analysis_v19/H2_D"
sys.path.insert(0, str(H2))
sys.path.insert(0, str(HERE))
import test_d  # noqa: E402  (v19-H2, read only: fake_inputs, LABELS)
import ledger  # noqa: E402

ok = True


def check(name, cond, detail=""):
    global ok
    ok &= bool(cond)
    print(f"{'PASS' if cond else 'FAIL'} {name} {detail}", flush=True)


def src_of(c):
    s = c.get("source", "")
    return "".join(s) if isinstance(s, list) else s


def load_dblend(nb, where):
    code = src_of(nb["cells"][29])
    assert code.startswith("%%writefile d_blend.py\n")
    (where / "d_blend.py").write_text(code.split("\n", 1)[1])
    sys.modules.pop("d_blend", None)
    sys.path.insert(0, str(where))
    import d_blend  # noqa: E402
    sys.path.pop(0)
    return d_blend


def main():
    V = sys.argv[1] if len(sys.argv) > 1 else "AS27"
    meta = json.loads((HERE / f"kernel_{V}/kernel-metadata.json").read_text())
    nb = json.loads((HERE / f"kernel_{V}" / meta["code_file"]).read_text())
    stage_src, blend_src = src_of(nb["cells"][30]), src_of(nb["cells"][37])
    c = float(stage_src.split("D27_FLOOR, D27_ROW_C, D27_TAIL_S, D27_MIN_S = ")[1].split(",")[1])
    w = float(blend_src.split("D_W = ")[1].split("\n")[0])
    print(f"## {V}: c {c}, D_W {w}")
    comp = sorted(test_d.LABELS)
    rng = np.random.default_rng(0)
    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        work = td / "work"
        work.mkdir()
        dbl = load_dblend(nb, work)

        print("## 1. as27_plan = ledger.py (N 4,000, 글당 154 row)")
        N = 4000
        tl = np.full(N, 124.0 / (dbl.V1_SEL["tok_per_char"] * 1.05))      # rows = 124 + 30 = 154 per text
        z = rng.normal(size=(N, 18)) * 2
        for s10 in (6.7, 7.0, 5.2):
            left = (8.8 - s10) * 3600 - 180.0
            pri, budget, info = dbl.as27_plan(z, comp, tl, left, floor=0.20, row_c=c, tail_s=240.0)
            want_need = ledger.v1_need_s(800, c) - ledger.V1_RESERVE
            want_budget = (8.8 - s10) * 3600 - ledger.v1_need_s(800, c) - ledger.TAIL_S
            want_rows = min(ledger.d27_rows(want_budget), N - 800)
            check(f"S10 {s10}h: need·budget = ledger (c {c})", abs(info["v1_need_s"] - want_need) < 0.2 and abs(budget - want_budget) < 0.2,
                  f"need {info['v1_need_s']} vs {want_need:.1f}, budget {budget:.1f} vs {want_budget:.1f}, 27B 행 약 {min(info['est_rows_at_0645'], N - 800)} (ledger {want_rows})")
        check("floor 20% → 800글 제외, 27B 목록 3,200", info["v1_floor_texts"] == 800 and len(pri) == 3200 and info["priority"] == 3200)
        zl = z - np.log(np.exp(z).sum(1, keepdims=True))
        mass = np.exp(zl[:, [comp.index("glm-5.3"), comp.index("glm-5.3-flash")]]).sum(1)
        top = np.argsort(-mass, kind="stable")[:800]
        P = dbl.softmax(z)
        s = np.sort(P, 1)
        mg = s[:, -1] - s[:, -2]
        check("27B 목록: V1 바닥(GLM 질량 위 800)과 겹치지 않고 합치면 전부", set(pri).isdisjoint(set(top)) and len(set(pri) | set(top)) == N)
        check("27B 목록: 여백 오름차순", bool(np.all(np.diff(mg[pri]) >= 0)))
        tl2 = rng.integers(20, 3000, N)
        pri2, b2, i2 = dbl.as27_plan(z, comp, tl2, 7000.0, floor=0.20, row_c=c, tail_s=240.0)
        rows2 = np.minimum(tl2 * dbl.V1_SEL["tok_per_char"] * 1.05, 160) + 30
        need2 = 1.1 * (dbl.V1_SEL["fixed_s"] + c * dbl.V1_SEL["row_s"] * rows2[top].sum())
        check("실제 글 길이: need = 1.1 × (고정 + c × row_s × 바닥 글 누적 row) (손 계산)", abs(i2["v1_need_s"] - need2) < 0.2 and abs(b2 - (7000 - need2 - 240)) < 0.2)
        pc = dict(dbl.V1_SEL, row_s=dbl.V1_SEL["row_s"] * c)     # V1 in the kernel plans with V1_COST row costs x c
        _, nv = dbl.v1_candidates(z, comp, tl2, need2 + 1e-6, pc)
        _, nv2 = dbl.v1_candidates(z, comp, tl2, need2 - 1.0, pc)
        check("V1 자기 규칙(행 비용 × c)이 need 시간으로 바닥 800글을 고름(1초 모자라면 799)", nv == 800 and nv2 == 799, (nv, nv2))

        print("## 2. 빌드한 노트북의 27B 단계 셀 + 섞기 셀을 CPU에서 실행(d27b --dry-run, 가짜 입력)")
        inp = test_d.fake_inputs(td / "input")
        n2 = 30
        texts = [" ".join(["w"] * (k % 50 + 1)) for k in range(n2)]
        rows = pd.DataFrame({"id": [f"r{k}" for k in range(n2)], "text": texts})
        test_csv = td / "test.csv"
        rows.to_csv(test_csv, index=False)
        out = str(td / "submission.parquet")
        pf = rng.dirichlet(np.ones(18) * 0.3, size=n2)
        apred = np.asarray(comp)[pf.argmax(1)]
        flog = td / "final-logits.npz"
        np.savez(flog, ids=np.asarray(rows.id.tolist(), dtype="U"), labels=np.asarray(comp, dtype="U"), logits=np.log(pf).astype(np.float32))
        local = td / "local"
        wrapper = (f"import os, sys\nos.makedirs({str(local)!r}, exist_ok=True)\nopen(os.path.join({str(local)!r}, 'shard.bin'), 'w').write('x')\n"
                   f"sys.path.insert(0, {str(H2)!r})\nimport d27b\n"
                   f"sys.exit(d27b.main(sys.argv[1:] + ['--dry-run', '--input-root', {str(inp)!r}, '--temp', {str(td / 'temp')!r}]))\n")
        rep = lambda x: (x.replace("'/kaggle/temp/d27b_test.npz'", repr(str(td / "t.npz"))).replace("'/kaggle/tmp/d27b_nf4'", repr(str(local)))
                         .replace("'/kaggle/temp/d27b_priority.txt'", repr(str(td / "pri.txt"))))

        def run(fast=False, nb_t0_h=5.0, wrapper_text=None):
            pd.DataFrame({"id": rows.id, "model": apred}).to_parquet(out, index=False)
            (work / "d27b.py").write_text(wrapper if wrapper_text is None else wrapper_text)
            g = dict(FAST_COMMIT=fast, OUT=out, V1_TEST_CSV=str(test_csv), pd=pd, labels=list(comp), NB_T0=time.time() - nb_t0_h * 3600,
                     FINAL_LOGITS=str(flog))
            cwd = os.getcwd()
            os.chdir(work)
            buf = io.StringIO()
            err = None
            sys.modules.pop("d_blend", None)
            try:
                with contextlib.redirect_stdout(buf):
                    exec(compile(rep(stage_src), "AS27_STAGE_CELL", "exec"), g)
                    g["P_final"] = pf
                    exec(compile(rep(blend_src), "AS27_BLEND_CELL", "exec"), g)
            except Exception as e:
                err = e
            finally:
                os.chdir(cwd)
                sys.modules.pop("d_blend", None)
            return buf.getvalue(), err, pd.read_parquet(out), g

        txt, err, sub, g = run(nb_t0_h=5.0)
        rec = g["D27_REC"]
        sel = rec.get("select") or {}
        zq = np.load(td / "t.npz")
        scored = set(np.asarray(zq["ids"])[zq["scored"]])
        pri_ids = [x for x in (td / "pri.txt").read_text().split() if x]
        n_floor = math.ceil(0.2 * n2)
        check("적용 길(경과 5.0h): '== D27 DONE ==' → '== D APPLIED ==', 예외 없음", "== D27 DONE ==" in txt and "== D APPLIED ==" in txt and err is None,
              json.dumps({k: rec.get(k) for k in ("budget_h", "rc", "npz")}))
        check("적용 길: 바닥 6행 빼고 24행 전부 채점, 예산 = left − need − 240 s", sel.get("v1_floor_texts") == n_floor and scored == set(pri_ids)
              and len(pri_ids) == n2 - n_floor and abs(sel["budget_s"] - (sel["left_v1_s"] - sel["v1_need_s"] - 240.0)) < 0.2, json.dumps(sel)[:300])
        PB = dbl.map_columns(dbl.softmax(zq["logits"].astype(np.float64)), [str(x) for x in zq["labels"]], comp)
        expect = np.asarray(comp)[dbl.blend(dbl.a_probs(pf, apred, comp)[0], PB, w, zq["scored"])[0].argmax(1)]
        notsel = ~rows.id.isin(list(scored)).values
        check(f"적용 길: OUT = 손 계산(1 − {w}) A + {w} 27B(채점한 행), 바닥 행 = A", (sub.model.values == expect).all() and (sub.model.values[notsel] == apred[notsel]).all(),
              f"바뀐 행 {(sub.model.values != apred).sum()}")
        check("적용 길: 로컬 샤드 폴더 지움", not local.exists())

        txt, err, sub, g = run(nb_t0_h=8.4)
        rec = g["D27_REC"]
        check("시간 없음(경과 8.4h): 27B 안 돎(skip 사유 기록), 섞기 SKIPPED, OUT = A, 예외 없음",
              "skip" in rec and rec.get("rc") is None and "== D SKIPPED (A kept) ==" in txt and (sub.model.values == apred).all() and err is None,
              rec.get("skip", "")[:160])
        txt, err, sub, g = run(nb_t0_h=5.0, wrapper_text="import sys\nsys.exit(3)\n")
        check("27B exit 3 → SKIPPED, OUT = A", "== D27 FAILED (A will be kept) ==" in txt and "== D SKIPPED (A kept) ==" in txt and (sub.model.values == apred).all() and err is None)
        txt, err, sub, g = run(fast=True)
        check("FAST_COMMIT: '== D CHECK OK ==' + 섞기 셀 아무것도 안 함", "== D CHECK OK ==" in txt and "nothing to blend" in txt and err is None)
        txt, err, sub, g = run(fast=True, wrapper_text="import sys\nsys.exit(2)\n")
        check("FAST_COMMIT 점검 실패 → '== D FAIL' + 예외(커밋 실패)", "== D FAIL" in txt and err is not None)

    print(f"== AS27 CPU CHECKS ({V}) " + ("PASS" if ok else "FAIL") + " ==")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
