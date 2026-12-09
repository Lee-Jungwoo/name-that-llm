"""v19-H2 CPU checks (design 6장): label mapping, A-probability fix + blend, deadline guard with a fake clock,
d27b.py on fake inputs (check-only, dry scoring, copy path, deadline), and the real D run cell executed on CPU
(applied / guard skip / missing P_final / failing 27B / FAST_COMMIT check) against a fake OUT.

No torch, no network, no external weights. Use: .venv/bin/python analysis_v19/H2_D/test_d.py | tee analysis_v19/H2_D/logs/cpu_checks.log
"""
import hashlib
import json
import os
import struct
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import d27b  # noqa: E402
import d_blend  # noqa: E402
import make_kernel_d  # noqa: E402

ok = True
LABELS = d27b.LABELS


def check(name, cond, detail=""):
    global ok
    ok &= bool(cond)
    print(f"{'PASS' if cond else 'FAIL'} {name} {detail}", flush=True)


def raises(f, *a, **k):
    try:
        f(*a, **k)
    except Exception:
        return True
    return False


def fake_inputs(root, n_wheels=6, drop=None):
    """A /kaggle/input look-alike: adapter config (+ a fake adapter file), 4 shards with real safetensors headers,
    the reference config/tokenizer, n fake wheels."""
    def ds(owner, slug):
        p = root / "datasets" / owner / slug
        p.mkdir(parents=True, exist_ok=True)
        return p
    if drop != "adapter":
        a = ds("tarunnn123", "ntl-run6a-closest-fold0")
        (a / "adapter_config.json").write_text(json.dumps(dict(labels=LABELS, task_type="SEQ_CLS", r=16, lora_alpha=32)))
        (a / "adapter_model.safetensors").write_bytes(b"x" * 1000)
    keys = [["model.language_model.embed_tokens.weight", "model.language_model.layers.0.mlp.up_proj.weight"],
            ["model.language_model.layers.1.mlp.up_proj.weight"], ["model.language_model.layers.2.mlp.up_proj.weight"],
            ["model.language_model.norm.weight", "score.weight"]]
    for i in range(1, 5):
        if drop == f"shard{i}":
            continue
        h = {k: {"dtype": "F16", "shape": [4], "data_offsets": [8 * j, 8 * j + 8]} for j, k in enumerate(keys[i - 1])}
        hb = json.dumps(h).encode()
        (ds("nischaydnk", f"ntl-27b-nf4-shard{i}") / f"model-{i:05d}-of-00004.safetensors").write_bytes(
            struct.pack("<Q", len(hb)) + hb + b"\0" * (8 * len(h)) + os.urandom(1 << 16))
    b = ds("takasuh168", "qwen38-27b-nf4-name-that-llm") / "base"
    b.mkdir(exist_ok=True)
    for f in ("config.json", "tokenizer.json", "tokenizer_config.json"):
        (b / f).write_text("{}")
    w = ds("lightningv08", "ntl-olmo2-native24-final-inference-assets") / "name-that-llm-artifacts" / "qwen38-offline-linux"
    w.mkdir(parents=True, exist_ok=True)
    for k in range(n_wheels):
        (w / f"pkg{k}-1.0-py3-none-any.whl").write_bytes(b"w")
    return root


def main():
    rng = np.random.default_rng(0)
    comp = sorted(LABELS)

    # 1. label mapping ------------------------------------------------------------------------------------------
    print("## 1. 라벨 순서 사상")
    check("머리 순서 = 알파벳 순(sorted)", LABELS == comp)
    P = rng.dirichlet(np.ones(18), size=200)
    for t in range(5):
        perm = list(rng.permutation(LABELS))
        Q = d_blend.map_columns(P, LABELS, perm)
        same = all(np.array_equal(Q[:, perm.index(l)], P[:, LABELS.index(l)]) for l in LABELS)
        back = np.array_equal(d_blend.map_columns(Q, perm, LABELS), P)
        names = (np.asarray(perm)[Q.argmax(1)] == np.asarray(LABELS)[P.argmax(1)]).all()
        check(f"무작위 순열 {t}: 칸별 이름 일치·되돌림·argmax 이름 같음", same and back and names)
    rev = LABELS[::-1]
    check("거꾸로 순서도 이름으로 맞음", (np.asarray(rev)[d_blend.map_columns(P, LABELS, rev).argmax(1)] == np.asarray(LABELS)[P.argmax(1)]).all())
    check("라벨 집합이 다르면 예외", raises(d_blend.map_columns, P, LABELS, LABELS[:-1] + ["gpt-7"]))
    check("중복 라벨이면 예외", raises(d_blend.map_columns, P, LABELS, LABELS[:-1] + [LABELS[0]]))
    check("칸 수가 다르면 예외", raises(d_blend.map_columns, P[:, :17], LABELS, LABELS))

    # 2. A probabilities and blend -----------------------------------------------------------------------------
    print("## 2. A 확률 맞추기·섞기")
    n = 500
    PF = rng.dirichlet(np.ones(18) * 0.5, size=n)
    PF[:50, 3] = 0.0                                                 # typographic mask on 50 rows
    PF[:50] /= PF[:50].sum(1, keepdims=True)
    a_pred = np.asarray(comp)[PF.argmax(1)].copy()
    flip = rng.choice(np.arange(50, n), 60, replace=False)          # A wrote a non-argmax label on 60 rows
    a_pred[flip] = [comp[(comp.index(x) + 1 + rng.integers(0, 17)) % 18] for x in a_pred[flip]]
    PA, nsw = d_blend.a_probs(PF, a_pred, comp)
    check("맞바꾼 뒤 argmax = A 라벨(모든 행)", (np.asarray(comp)[PA.argmax(1)] == a_pred).all())
    check("맞바꾼 행 수 = 라벨이 argmax가 아닌 행 수", nsw == int((np.asarray(comp)[PF.argmax(1)] != a_pred).sum()) == 60, nsw)
    check("행 합 1·질량 보존(정렬 값 같음)", np.allclose(PA.sum(1), 1) and np.allclose(np.sort(PA, 1), np.sort(PF / PF.sum(1, keepdims=True), 1), atol=1e-8))
    check("막힌 칸(0) 그대로 0", (PA[:50, 3] == 0).all() or (a_pred[:50] == comp[3]).any())
    PB = rng.dirichlet(np.ones(18) * 0.5, size=n)
    PD0, r0 = d_blend.blend(PA, PB, 0.0)
    check("몫 0 → D = A", np.allclose(PD0, PA) and (PD0.argmax(1) == PA.argmax(1)).all())
    PD, r = d_blend.blend(PA, PB, 0.15)
    Bm = np.where(PA > 0, PB, 0)
    Bm /= Bm.sum(1, keepdims=True)
    check("몫 0.15 = 0.85·A + 0.15·(A 지지로 막은 27B)", np.allclose(PD, 0.85 * PA + 0.15 * Bm))
    check("막힌 칸은 D에서도 0", (PD[PA == 0] == 0).all())
    check("D 행 합 1", np.allclose(PD.sum(1), 1))
    sc = np.ones(n, bool)
    sc[::7] = False
    PB2 = PB.copy()
    PB2[1, 0] = np.nan
    PD2, r2 = d_blend.blend(PA, PB2, 0.15, sc)
    keep = ~sc
    keep[1] = True
    check("못 채점한 행·비유한 행 = A", np.allclose(PD2[keep], PA[keep]) and r2["kept_a"] == int(keep.sum()), r2)
    check("몫 범위 밖이면 예외", raises(d_blend.blend, PA, PB, 1.5))
    PD1, _ = d_blend.blend(PA, PB, 1.0)
    check("몫 1 → 막힌 27B", np.allclose(PD1, Bm))
    t = rng.dirichlet(np.ones(18), size=3)
    t[0, :] = 1 / 18
    PT, _ = d_blend.a_probs(t, [comp[5], comp[0], comp[9]], comp)
    check("동률 행도 argmax = A 라벨", (np.asarray(comp)[PT.argmax(1)] == np.asarray([comp[5], comp[0], comp[9]])).all())

    # 3. deadline guard (fake clock) ----------------------------------------------------------------------------
    print("## 3. 마감 가드(가짜 시계)")
    check("경과 7.39h → 27B 시작", d_blend.guard_ok(7.39 * 3600, 9.0, 1.6))
    check("경과 7.40h → 건너뜀(A 그대로)", not d_blend.guard_ok(7.40 * 3600, 9.0, 1.6))
    check("경과 8.5h → 건너뜀", not d_blend.guard_ok(8.5 * 3600, 9.0, 1.6))
    check("가드 2.5h(R31′ 재시도 판): 6.49h 시작·6.50h 건너뜀", d_blend.guard_ok(6.49 * 3600, 9.0, 2.5) and not d_blend.guard_ok(6.5 * 3600, 9.0, 2.5))
    check("t0 = NB_T0·프로세스 시작 중 이른 쪽", d_blend.kernel_t0(1000.0, 900.0) == 900.0 and d_blend.kernel_t0(1000.0, None) == 1000.0)
    check("t0 없으면 예외(→ 셀이 A 그대로)", raises(d_blend.kernel_t0, None, None))
    ps = d_blend.proc_start_epoch()
    check("/proc 프로세스 시작 시각이 지금보다 앞·1일 안", ps is not None and time.time() - 86400 < ps <= time.time() + 1, ps)
    check("하위 프로세스 timeout = 마감 − 지금 + 120초", d_blend.sub_timeout(10_000, 4_000) == 6_120 and d_blend.sub_timeout(100, 4_000) == 60)

    class Clock:
        def __init__(self):
            self.t = 0.0

        def __call__(self):
            self.t += 0.5
            return self.t
    clk = Clock()
    texts = [" ".join(["w"] * (k % 50 + 1)) for k in range(40)]
    lg, scd, st = d27b.score(d27b.DryReader(), texts, deadline=10.0, batch=4, what="fake", clock=clk)
    check("가짜 시계: 마감에서 멈춤, 일부만 채점, 나머지 0", st["deadline_hit"] and 0 < scd.sum() < 40 and (lg[~scd] == 0).all(), st["scored"])
    lg, scd, st = d27b.score(d27b.DryReader(oom_at={1, 2}), texts, deadline=time.time() + 1e6, batch=4, what="fake")
    check("OOM 두 번 → 배치 4→2→1, 모두 채점", st["halvings"] == 2 and scd.all() and np.isfinite(lg).all(), st["halvings"])
    check("배치 1에서 OOM이면 예외(치명)", raises(d27b.score, d27b.DryReader(oom_at={1, 2, 3}), texts, time.time() + 1e6, 4, "fake"))

    # 4. d27b on fake inputs -----------------------------------------------------------------------------------
    print("## 4. d27b.py 가짜 입력")
    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        inp = fake_inputs(td / "input")
        rows = pd.DataFrame({"id": [f"r{k}" for k in range(30)], "text": texts[:30]})
        rows.to_csv(td / "rows.csv", index=False)
        common = ["--input-root", str(inp), "--temp", str(td / "temp"), "--local", str(td / "local")]
        check("check-only 통과(가짜 크기라 dry 모드)", d27b.main(common + ["--check-only", "--dry-run"]) == 0)
        check("check-only 엄격 크기: 가짜 샤드 크기 다름 → 예외", raises(d27b.main, common + ["--check-only"]))
        rc = d27b.main(common + ["--rows-csv", str(td / "rows.csv"), "--out", str(td / "o.npz"), "--dry-run", "--deadline-epoch", repr(time.time() + 600)])
        z = np.load(td / "o.npz")
        rec = json.loads(str(z["rec"]))
        check("dry 채점: npz 열쇠·모양·ids 순서", rc == 0 and z["logits"].shape == (30, 18) and z["scored"].all()
              and [str(x) for x in z["ids"]] == rows.id.tolist() and [str(x) for x in z["labels"]] == LABELS)
        check("지역 복사 길 사용·끝나고 복사본 지움", rec["stage"]["path"] == "copy" and not any((td / "local").glob("*.safetensors")), rec["stage"])
        check("어댑터 sha 불일치는 기록만(계속)", rec["check"]["adapter_sha_ok"] is False)
        for drop in ("adapter", "shard3"):
            with tempfile.TemporaryDirectory() as t2:
                i2 = fake_inputs(Path(t2) / "input", drop=drop)
                check(f"입력 빠짐({drop}) → check-only 예외", raises(d27b.main, ["--input-root", str(i2), "--check-only", "--dry-run"]))
        with tempfile.TemporaryDirectory() as t2:
            i2 = fake_inputs(Path(t2) / "input", n_wheels=3)
            check("휠 3개 → 예외", raises(d27b.main, ["--input-root", str(i2), "--check-only", "--dry-run"]))
        with tempfile.TemporaryDirectory() as t2:
            i2 = fake_inputs(Path(t2) / "input")
            cfgp = i2 / "datasets/tarunnn123/ntl-run6a-closest-fold0/adapter_config.json"
            cfgp.write_text(json.dumps(dict(labels=LABELS[::-1], task_type="SEQ_CLS", r=16, lora_alpha=32)))
            check("adapter_config 라벨 순서 다르면 예외", raises(d27b.main, ["--input-root", str(i2), "--check-only", "--dry-run"]))
        staged, srec = d27b.stage_shards(d27b.locate(inp)["shards"], td / "local2", reserve_gb=1e6)
        check("디스크 여유 부족 → 미리 읽기 길", srec["path"] == "preread" and staged == d27b.locate(inp)["shards"], srec)

        # 5. the real D run cell on CPU ----------------------------------------------------------------------
        print("## 5. D 실행 셀을 CPU에서 그대로 실행")
        cell = make_kernel_d.D_RUN_CELL.format(w=0.15)
        work = td / "work"
        work.mkdir()
        (work / "d_blend.py").write_text((HERE / "d_blend.py").read_text())
        wrapper = (f"import sys\nsys.path.insert(0, {str(HERE)!r})\nimport d27b\n"
                   f"sys.exit(d27b.main(sys.argv[1:] + ['--dry-run', '--input-root', {str(inp)!r}, '--temp', {str(td / 'temp')!r}, '--local', {str(td / 'local')!r}]))\n")
        (work / "d27b.py").write_text(wrapper)
        test_csv = td / "test.csv"
        rows.to_csv(test_csv, index=False)
        out = str(td / "submission.parquet")
        n2 = len(rows)
        pf = rng.dirichlet(np.ones(18) * 0.3, size=n2)
        apred = np.asarray(comp)[pf.argmax(1)]

        def run_cell(fast=False, nb_t0=None, p_final=True, labels=comp, wrapper_text=None, kaggle_temp=str(td / "ktemp")):
            pd.DataFrame({"id": rows.id, "model": apred}).to_parquet(out, index=False)
            if wrapper_text is not None:
                (work / "d27b.py").write_text(wrapper_text)
            else:
                (work / "d27b.py").write_text(wrapper)
            g = dict(FAST_COMMIT=fast, OUT=out, V1_TEST_CSV=str(test_csv), pd=pd, labels=list(labels),
                     NB_T0=time.time() - 60 if nb_t0 is None else nb_t0)
            if p_final:
                g["P_final"] = pf
            src = cell.replace("'/kaggle/temp/d27b_test.npz'", repr(str(td / "d27b_test.npz")))
            cwd = os.getcwd()
            os.chdir(work)
            from io import StringIO
            import contextlib
            buf = StringIO()
            err = None
            try:
                with contextlib.redirect_stdout(buf):
                    exec(compile(src, "D_RUN_CELL", "exec"), g)
            except Exception as e:
                err = e
            finally:
                os.chdir(cwd)
                sys.modules.pop("d_blend", None)
            return buf.getvalue(), err, pd.read_parquet(out)

        before = hashlib.sha256(Path(out).read_bytes()).hexdigest() if Path(out).exists() else None
        txt, err, sub = run_cell()
        recl = next((l for l in txt.splitlines() if l.startswith("D record")), "")
        check("적용 길: '== D APPLIED ==', 예외 없음", "== D APPLIED ==" in txt and err is None, recl[:300])
        check("적용 길: OUT 3열 아님·id 순서·라벨 유효", sub.columns.tolist() == ["id", "model"] and sub.id.tolist() == rows.id.tolist()
              and sub.model.isin(comp).all())
        z = np.load(td / "d27b_test.npz")
        PBx = d_blend.map_columns(d_blend.softmax(z["logits"].astype(np.float64)), [str(x) for x in z["labels"]], comp)
        PAx, _ = d_blend.a_probs(pf, apred, comp)
        exp = np.asarray(comp)[d_blend.blend(PAx, PBx, 0.15)[0].argmax(1)]
        check("적용 길: OUT 라벨 = 손으로 계산한 argmax(0.85 A + 0.15 27B)", (sub.model.values == exp).all(), f"바뀐 행 {(exp != apred).sum()}/{n2}")
        txt, err, sub = run_cell(nb_t0=time.time() - 7.45 * 3600)
        check("가드(경과 7.45h): SKIPPED·OUT = A", "== D SKIPPED (A kept) ==" in txt and "guard" in txt and (sub.model.values == apred).all() and err is None)
        txt, err, sub = run_cell(nb_t0=time.time() - 7.35 * 3600)
        check("가드(경과 7.35h): 27B 돎", "== D APPLIED ==" in txt and err is None)
        txt, err, sub = run_cell(p_final=False)
        check("P_final 없음 → SKIPPED·OUT = A", "== D SKIPPED (A kept) ==" in txt and (sub.model.values == apred).all() and err is None)
        txt, err, sub = run_cell(labels=comp[:-1])
        check("셀 32 labels 이상 → SKIPPED·OUT = A", "== D SKIPPED (A kept) ==" in txt and (sub.model.values == apred).all() and err is None)
        txt, err, sub = run_cell(wrapper_text="import sys\nprint('boom')\nsys.exit(3)\n")
        check("27B 하위 프로세스 실패(exit 3) → SKIPPED·OUT = A", "== D SKIPPED (A kept) ==" in txt and "exit 3" in txt and (sub.model.values == apred).all() and err is None)
        txt, err, sub = run_cell(wrapper_text="raise SystemExit(0)\n")
        check("27B가 npz 없이 0으로 끝남 → SKIPPED·OUT = A", "== D SKIPPED (A kept) ==" in txt and (sub.model.values == apred).all() and err is None)
        bad_ids = wrapper.replace("sys.exit(d27b.main(", "rc = d27b.main(").rstrip(")\n") + ")\nimport numpy as np\nz = dict(np.load(sys.argv[sys.argv.index('--out') + 1]))\nz['ids'] = z['ids'][::-1]\nnp.savez(sys.argv[sys.argv.index('--out') + 1], **z)\nsys.exit(rc)\n"
        txt, err, sub = run_cell(wrapper_text=bad_ids)
        check("27B ids 순서 다름 → 예외 잡힘·SKIPPED·OUT = A", "== D SKIPPED (A kept) ==" in txt and "ids differ" in txt and (sub.model.values == apred).all() and err is None)
        txt, err, sub = run_cell(fast=True)
        check("FAST_COMMIT: check-only + selftest → '== D CHECK OK =='", "== D CHECK OK ==" in txt and err is None and (sub.model.values == apred).all())
        txt, err, sub = run_cell(fast=True, wrapper_text="import sys\nsys.exit(2)\n")
        check("FAST_COMMIT 점검 실패 → '== D FAIL' + 예외(커밋 실패)", "== D FAIL" in txt and err is not None)
        txt, err, sub = run_cell(nb_t0=time.time() - 8.71 * 3600)
        check("경과 8.71h(마감 8.7h 지남) → 가드에서 먼저 건너뜀", "== D SKIPPED (A kept) ==" in txt and err is None)

        # 6. D-prime (Dv20p): the 27B stage cell (before V1) + the blend cell (after APEX), both executed on CPU -----------
        print("## 6. D′ 27B 단계 셀(V1 앞) + 섞기 셀(APEX 뒤)을 CPU에서 그대로 실행")
        stage_src = make_kernel_d.DP_STAGE_CELL
        blend_src = make_kernel_d.DP_BLEND_CELL.replace("@@W@@", "0.15")
        local = td / "dp_local"
        mk_local = f"import os\nos.makedirs({str(local)!r}, exist_ok=True)\nopen(os.path.join({str(local)!r}, 'shard.bin'), 'w').write('x')\n"

        def run_dp(fast=False, nb_t0=None, p_final=True, wrapper_text=None, between=None):
            pd.DataFrame({"id": rows.id, "model": apred}).to_parquet(out, index=False)
            (work / "d27b.py").write_text(mk_local + (wrapper if wrapper_text is None else wrapper_text))
            g = dict(FAST_COMMIT=fast, OUT=out, V1_TEST_CSV=str(test_csv), pd=pd, labels=list(comp),
                     NB_T0=time.time() - 60 if nb_t0 is None else nb_t0)
            rep = lambda x: x.replace("'/kaggle/temp/d27b_test.npz'", repr(str(td / "dp_test.npz"))).replace("'/kaggle/tmp/d27b_nf4'", repr(str(local)))
            cwd = os.getcwd()
            os.chdir(work)
            from io import StringIO
            import contextlib
            buf = StringIO()
            err = None
            try:
                with contextlib.redirect_stdout(buf):
                    exec(compile(rep(stage_src), "DP_STAGE_CELL", "exec"), g)
                    if between:
                        between(g)
                    if p_final:
                        g["P_final"] = pf
                    exec(compile(rep(blend_src), "DP_BLEND_CELL", "exec"), g)
            except Exception as e:
                err = e
            finally:
                os.chdir(cwd)
                sys.modules.pop("d_blend", None)
            return buf.getvalue(), err, pd.read_parquet(out), g

        txt, err, sub, g = run_dp()
        check("D′ 정상: '== D27 DONE ==' → '== D APPLIED =='", "== D27 DONE ==" in txt and "== D APPLIED ==" in txt and err is None,
              next((l for l in txt.splitlines() if l.startswith("D record")), "")[:300])
        z = np.load(td / "dp_test.npz")
        PBx = d_blend.map_columns(d_blend.softmax(z["logits"].astype(np.float64)), [str(x) for x in z["labels"]], comp)
        exp = np.asarray(comp)[d_blend.blend(d_blend.a_probs(pf, apred, comp)[0], PBx, 0.15)[0].argmax(1)]
        check("D′ 정상: OUT 라벨 = 손 계산 argmax(0.85 A + 0.15 27B), 셀 5 D 실행 셀과 같은 답", (sub.model.values == exp).all())
        check("D′ 정상: 로컬 샤드 복사 폴더 지움", not local.exists())
        txt, err, sub, g = run_dp(nb_t0=time.time() - 7.45 * 3600)
        check("D′ 경과 7.45h(옛 가드면 건너뜀) → 시작 가드 없이 돎·적용", "== D APPLIED ==" in txt and err is None and abs(g["D27_REC"]["start_elapsed_h"] - 7.45) < 0.01)
        txt, err, sub, g = run_dp(nb_t0=time.time() - 8.2 * 3600)
        check("D′ 경과 8.2h(채점 마감 8.0h 지남) → 0행 채점·OUT = A·예외 없음", (sub.model.values == apred).all() and err is None
              and not np.load(td / "dp_test.npz")["scored"].any(), next((l for l in txt.splitlines() if l.startswith("D record")), "")[:200])
        txt, err, sub, g = run_dp(wrapper_text="import sys\nprint('boom')\nsys.exit(3)\n")
        check("D′ 27B exit 3 → '== D27 FAILED' → SKIPPED·OUT = A·로컬 폴더 지움", "== D27 FAILED (A will be kept) ==" in txt and "== D SKIPPED (A kept) ==" in txt
              and (sub.model.values == apred).all() and err is None and not local.exists())
        (td / "dp_test.npz").write_bytes(b"stale")
        txt, err, sub, g = run_dp(wrapper_text="raise SystemExit(0)\n")
        check("D′ 옛 npz 남음 + 27B가 npz 없이 0 → 옛 것 지워짐·SKIPPED·OUT = A", "== D SKIPPED (A kept) ==" in txt and not (td / "dp_test.npz").exists()
              and (sub.model.values == apred).all() and err is None)
        txt, err, sub, g = run_dp(p_final=False)
        check("D′ P_final 없음 → SKIPPED·OUT = A", "== D27 DONE ==" in txt and "== D SKIPPED (A kept) ==" in txt and (sub.model.values == apred).all() and err is None)
        txt, err, sub, g = run_dp(between=lambda g: g.pop("D27_REC"))
        check("D′ 27B 단계 기록 없음 → SKIPPED·OUT = A", "== D SKIPPED (A kept) ==" in txt and (sub.model.values == apred).all() and err is None)
        txt, err, sub, g = run_dp(fast=True)
        check("D′ FAST_COMMIT: '== D CHECK OK ==' + 섞기 셀은 아무것도 안 함", "== D CHECK OK ==" in txt and "nothing to blend" in txt
              and err is None and (sub.model.values == apred).all())
        txt, err, sub, g = run_dp(fast=True, wrapper_text="import sys\nsys.exit(2)\n")
        check("D′ FAST_COMMIT 점검 실패 → '== D FAIL' + 예외(커밋 실패)", "== D FAIL" in txt and err is not None)

        # 6b. our one-dataset bundle (Dv20pp): locate() prefers it, the six public datasets stay the fallback ----------
        print("## 6b. 우리 묶음 데이터셋(blkbeansoymilk/ntl-27b-run6a-bundle)")
        import shutil as _sh
        inb = td / "input_bundle"
        _sh.copytree(inp, inb)
        bun = inb / "datasets" / "blkbeansoymilk" / "ntl-27b-run6a-bundle"
        (bun / "base").mkdir(parents=True)
        src_ad = inb / "datasets" / "tarunnn123" / "ntl-run6a-closest-fold0"
        for f in ("adapter_config.json", "adapter_model.safetensors"):
            _sh.copy(src_ad / f, bun / f)
        for i in range(1, 5):
            _sh.copy(inb / "datasets" / "nischaydnk" / f"ntl-27b-nf4-shard{i}" / f"model-{i:05d}-of-00004.safetensors", bun)
        for f in ("config.json", "tokenizer.json", "tokenizer_config.json"):
            _sh.copy(inb / "datasets" / "takasuh168" / "qwen38-27b-nf4-name-that-llm" / "base" / f, bun / "base" / f)
        for d in ("tarunnn123", "nischaydnk", "takasuh168"):
            _sh.rmtree(inb / "datasets" / d)
        locb = d27b.locate(inb)
        check("묶음: locate가 묶음 폴더를 씀(어댑터·샤드 4·base)", locb.get("bundle") == bun and locb["adapter"] == bun and locb["reference"] == bun / "base"
              and all(x.parent == bun for x in locb["shards"]) and len(locb["wheels"]) == 6)
        rc = d27b.main(["--input-root", str(inb), "--temp", str(td / "temp"), "--local", str(td / "local_b"), "--rows-csv", str(td / "rows.csv"),
                        "--out", str(td / "ob.npz"), "--dry-run", "--deadline-epoch", repr(time.time() + 600)])
        check("묶음: check + dry 채점 0으로 끝남", rc == 0 and np.load(td / "ob.npz")["scored"].all())
        check("묶음 없으면 공개 6개로(기존 길)", "bundle" not in d27b.locate(inp))
        (bun / "adapter_config.json").unlink()
        check("묶음에 어댑터 설정 없음 → 예외", raises(d27b.locate, inb))

        # 7. D-double-prime (Dv20pp): priority scoring, V1-candidate exclusion, the budget stage cell + blend cell ----------
        print("## 7. D″: 우선순위 채점·V1 후보 빼기·예산 27B 단계 셀 + 섞기 셀")
        check("priority_order: 묶음 순서 유지·묶음 안 긴 것 먼저", d27b.priority_order([5, 1, 3, 9, 2], [4, 0, 2], chunk=2).tolist() == [0, 4, 2])
        rd = d27b.DryReader()
        pri = [29, 3, 17, 8, 0, 12]
        lg, sc, st = d27b.score(rd, rows.text.tolist(), time.time() + 600, batch=4, priority=pri, chunk=4)
        check("score(priority): 고른 행만 채점", set(np.flatnonzero(sc)) == set(pri) and st["planned"] == len(pri) and st["scored"] == len(pri))
        lg, sc, st = d27b.score(rd, rows.text.tolist(), time.time() - 1, batch=4, priority=pri, chunk=4)
        check("score(priority): 마감 지남 → 0행", not sc.any() and st["deadline_hit"])
        tick = iter(range(10**6))
        lg, sc, st = d27b.score(rd, rows.text.tolist(), 6.5, batch=2, priority=pri, chunk=2, clock=lambda: float(next(tick)))
        first = d27b.priority_order([len(str(t).split()) for t in rows.text], pri, 2)
        check("score(priority): 마감이 우선순위 끝을 자름(앞쪽 묶음만 채점)", 0 < sc.sum() < len(pri) and set(np.flatnonzero(sc)) == set(first[:int(sc.sum())].tolist()),
              (int(sc.sum()), first.tolist()))
        (td / "pri.txt").write_text("\n".join(rows.id.iloc[pri]) + "\n")
        rc = d27b.main(common + ["--rows-csv", str(td / "rows.csv"), "--out", str(td / "op.npz"), "--dry-run", "--deadline-epoch", repr(time.time() + 600),
                                 "--priority-ids", str(td / "pri.txt")])
        zp = np.load(td / "op.npz")
        check("d27b --priority-ids: npz는 모든 행·채점은 고른 행만", rc == 0 and len(zp["ids"]) == 30 and set(np.flatnonzero(zp["scored"])) == set(pri))
        (td / "pri_bad.txt").write_text("r1\nnope\n")
        check("d27b --priority-ids: 모르는 id → 예외", raises(d27b.main, common + ["--rows-csv", str(td / "rows.csv"), "--out", str(td / "op2.npz"), "--dry-run",
                                                                                "--priority-ids", str(td / "pri_bad.txt")]))
        # V1 candidates
        N = 400
        zr = rng.normal(size=(N, 18)) * 2
        tl = rng.integers(20, 3000, N)
        P = d_blend.V1_SEL
        order, nv = d_blend.v1_candidates(zr, comp, tl, 10 * 3600)
        check("V1 후보: 시간 넉넉 → 40% 상한", nv == int(0.40 * N), nv)
        order, nv = d_blend.v1_candidates(zr, comp, tl, 1.1 * P["fixed_s"] - 1)
        check("V1 후보: 고정비도 안 들어감 → 0", nv == 0)
        left = 1.1 * P["fixed_s"] + 1.1 * P["row_s"] * 30 * 190.0
        order, nv = d_blend.v1_candidates(zr, comp, tl, left)
        zl = zr - np.log(np.exp(zr).sum(1, keepdims=True))
        mass = np.exp(zl[:, [comp.index("glm-5.3"), comp.index("glm-5.3-flash")]]).sum(1)
        rows_i = np.minimum(tl * P["tok_per_char"] * 1.05, 160) + 30
        cum = np.cumsum(rows_i[np.argsort(-mass, kind="stable")])
        exp_n = int(min((1.1 * (P["fixed_s"] + P["row_s"] * cum) <= left).sum(), int(0.4 * N)))
        check("V1 후보: 셀 28 식을 손으로 다시 계산한 수와 같음", nv == exp_n and 0 < nv < int(0.4 * N), (nv, exp_n))
        pri2, info = d_blend.dpp_priority(zr, comp, tl, left)
        Pz = d_blend.softmax(zr)
        sz = np.sort(Pz, 1)
        mg = sz[:, -1] - sz[:, -2]
        check("D″ 우선순위: V1 후보(GLM 질량 위 nv개)와 겹치지 않고 합치면 전부", set(pri2).isdisjoint(set(order[:nv])) and len(pri2) + nv == N
              and info["v1_excluded"] == nv)
        check("D″ 우선순위: 여백 오름차순", bool(np.all(np.diff(mg[pri2]) >= 0)))
        # the stage cell + the blend cell
        flog = td / "final-logits.npz"
        np.savez(flog, ids=np.asarray(rows.id.astype(str).tolist(), dtype="U"), labels=np.asarray(comp, dtype="U"), logits=np.log(pf).astype(np.float32))
        dpp_src = make_kernel_d.DPP_STAGE_CELL.replace("@@BUDGET@@", "0.25")

        def run_dpp(fast=False, budget=None, flog_path=None, wrapper_text=None):
            pd.DataFrame({"id": rows.id, "model": apred}).to_parquet(out, index=False)
            (work / "d27b.py").write_text(mk_local + (wrapper if wrapper_text is None else wrapper_text))
            g = dict(FAST_COMMIT=fast, OUT=out, V1_TEST_CSV=str(test_csv), pd=pd, labels=list(comp), NB_T0=time.time() - 7 * 3600,
                     FINAL_LOGITS=str(flog_path or flog))
            src = dpp_src if budget is None else dpp_src.replace("D27_BUDGET_H = 0.25", f"D27_BUDGET_H = {budget}")
            rep = lambda x: (x.replace("'/kaggle/temp/d27b_test.npz'", repr(str(td / "dpp_test.npz"))).replace("'/kaggle/tmp/d27b_nf4'", repr(str(local)))
                             .replace("'/kaggle/temp/d27b_priority.txt'", repr(str(td / "dpp_pri.txt"))))
            cwd = os.getcwd()
            os.chdir(work)
            from io import StringIO
            import contextlib
            buf = StringIO()
            err = None
            try:
                with contextlib.redirect_stdout(buf):
                    exec(compile(rep(src), "DPP_STAGE_CELL", "exec"), g)
                    g["P_final"] = pf
                    exec(compile(rep(blend_src), "DP_BLEND_CELL", "exec"), g)
            except Exception as e:
                err = e
            finally:
                os.chdir(cwd)
                sys.modules.pop("d_blend", None)
            return buf.getvalue(), err, pd.read_parquet(out), g

        txt, err, sub, g = run_dpp()
        sel = g["D27_REC"].get("select") or {}
        zq = np.load(td / "dpp_test.npz")
        scored_ids = set(np.asarray(zq["ids"])[zq["scored"]])
        pri_ids = [x for x in (td / "dpp_pri.txt").read_text().split() if x]
        check("D″ 정상: '== D27 DONE ==' → '== D APPLIED =='·예외 없음", "== D27 DONE ==" in txt and "== D APPLIED ==" in txt and err is None,
              next((l for l in txt.splitlines() if l.startswith("D27 record")), "")[:300])
        check("D″ 정상: 채점한 행 = 우선순위 목록 행(V1 후보 빠짐)", scored_ids == set(pri_ids) and sel.get("v1_excluded", -1) + len(pri_ids) == n2, sel)
        PBq = d_blend.map_columns(d_blend.softmax(zq["logits"].astype(np.float64)), [str(x) for x in zq["labels"]], comp)
        expq = np.asarray(comp)[d_blend.blend(d_blend.a_probs(pf, apred, comp)[0], PBq, 0.15, zq["scored"])[0].argmax(1)]
        notsel = ~np.isin(rows.id.astype(str), list(scored_ids))
        check("D″ 정상: OUT = 고른 행만 섞은 손 계산, 나머지 행 = A", (sub.model.values == expq).all() and (sub.model.values[notsel] == apred[notsel]).all())
        check("D″ 정상: 로컬 샤드 폴더 지움", not local.exists())
        txt, err, sub, g = run_dpp(budget=0.0)
        check("D″ 예산 0 → 0행 채점·OUT = A·예외 없음", (sub.model.values == apred).all() and err is None and not np.load(td / "dpp_test.npz")["scored"].any())
        bad = td / "final-bad.npz"
        np.savez(bad, ids=np.asarray(rows.id.astype(str).tolist()[::-1], dtype="U"), labels=np.asarray(comp, dtype="U"), logits=np.log(pf).astype(np.float32))
        txt, err, sub, g = run_dpp(flog_path=bad)
        check("D″ final logits ids 순서 다름 → 27B 안 돎·SKIPPED·OUT = A", "skip" in g["D27_REC"] and "== D SKIPPED (A kept) ==" in txt and (sub.model.values == apred).all() and err is None)
        txt, err, sub, g = run_dpp(flog_path=td / "missing.npz")
        check("D″ final logits 없음 → 예외 잡힘·SKIPPED·OUT = A", "error" in g["D27_REC"] and "== D SKIPPED (A kept) ==" in txt and (sub.model.values == apred).all() and err is None)
        txt, err, sub, g = run_dpp(wrapper_text="import sys\nsys.exit(3)\n")
        check("D″ 27B exit 3 → SKIPPED·OUT = A·로컬 폴더 지움", "== D27 FAILED (A will be kept) ==" in txt and (sub.model.values == apred).all() and err is None and not local.exists())
        txt, err, sub, g = run_dpp(fast=True)
        check("D″ FAST_COMMIT: '== D CHECK OK ==' + 섞기 셀 아무것도 안 함", "== D CHECK OK ==" in txt and "nothing to blend" in txt and err is None)
        txt, err, sub, g = run_dpp(fast=True, wrapper_text="import sys\nsys.exit(2)\n")
        check("D″ FAST_COMMIT 점검 실패 → '== D FAIL' + 예외", "== D FAIL" in txt and err is not None)

    print("== D CPU CHECKS " + ("PASS" if ok else "FAIL") + " ==")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
