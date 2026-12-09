"""v19-H8: build kernel_AS27 (ntl-v19-h8-as27, blend weight 0.15) and kernel_AS27w (ntl-v19-h8-as27w, 0.30) from
kernel_ApackD (v19-H6, commit DONE apackd v1; read only). No network, no push.

What changes against ApackD (design.md 2):
  cell 29 (d_blend.py): the original text + one appended function, as27_plan (the elastic 27B budget)
  cell 30 (27B stage):  fixed D27_BUDGET_H = 0.25 -> every second V1 does not need for a 20 % floor, rows = all texts
                        outside V1's floor, smallest A margin first
  cell 31 (V1 consts):  only if c != 1.0: V1_COST row costs x c (the v19-H7 probe decides c, design 4)
  cell 37 (blend):      D_W = 0.15 / 0.30
Checks (all must hold): only those cells differ; cell 29 keeps the original as an exact prefix; AS27 vs AS27w differ in
one line; metadata differs only in id / title / code_file, no docker_image, inputs <= 50, private; GLM mount names are
the fixed (jinghengwu) ones; the c in cell 31 equals the c in cell 30; expq.validate has no errors.
Use: .venv/bin/python analysis_v19/H8_as27/make_as27.py --c 0.83 --c-source "<H7 판정 입력 줄>" | tee analysis_v19/H8_as27/logs/make_as27.log
"""
import argparse
import hashlib
import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "tools/exp_queue"))
import expq  # noqa: E402

SRC = ROOT / "analysis_v19/H6_apackd/kernel_ApackD"
SRC_REQ = ROOT / "analysis_v19/H6_apackd/req/commit_ApackD.json"
OWNER = "blkbeansoymilk"
C_DBLEND, C_STAGE, C_V1, C_BLEND = 29, 30, 31, 37
REQUESTER = dict(requester_name="T1 v19-H8", requester_dispatch="ctx_14de97dfecaa")
META_KEYS_CHANGED = {"id", "title", "code_file"}
COST_OLD = "    V1_COST = dict(fixed_s_flash=638.4, row_s_flash=0.01172, fixed_s_glm53=1325.7, row_s_glm53=0.019489)\n"

AS27_PLAN = '''

# ---- v19-H8 AS27 (ours): the elastic 27B budget. The 27B gets every second V1 does not need to keep its floor ----
def as27_plan(z, labels, text_len, left_s, floor=0.20, row_c=1.0, tail_s=240.0, p=V1_SEL):
    """V1's floor = the top ceil(floor * N) texts of V1's own GLM-mass ranking. need = what V1's rule (v1_stage.py:
    1.1 * (fixed + row_s * cumulative rows) <= left) asks for those texts, row costs x row_c exactly as the V1_COST cell.
    budget = left_s - need - tail_s (tail: the 27B's stop overrun + V1's check cell). Rows for the 27B: every text outside
    the floor, smallest A top1 - top2 margin first. Returns (priority, budget_s, info)."""
    order, _ = v1_candidates(z, labels, text_len, float("inf"), p)
    n = len(order)
    n_floor = int(min(n, np.ceil(floor * n - 1e-9)))
    rows = np.minimum(np.asarray(text_len, np.float64) * p["tok_per_char"] * 1.05, p["max_text_tokens"]) + p["prefix_rows"]
    need = p["safety"] * (p["fixed_s"] + row_c * p["row_s"] * float(rows[order[:n_floor]].sum()))
    budget = float(left_s) - need - float(tail_s)
    P = softmax(np.asarray(z, np.float64))
    s = np.sort(P, 1)
    margin = s[:, -1] - s[:, -2]
    rest = order[n_floor:]
    pri = rest[np.argsort(margin[rest], kind="stable")]
    info = dict(n=n, floor=floor, v1_floor_texts=n_floor, row_c=row_c, left_v1_s=round(float(left_s), 1), v1_need_s=round(need, 1),
                tail_s=tail_s, budget_s=round(budget, 1), priority=len(pri), est_rows_at_0645=int(min(len(pri), max(0.0, (budget - 134.3) / 0.645))),
                margin_q=[round(float(x), 4) for x in np.quantile(margin[pri], [0.05, 0.1, 0.25, 0.5])] if len(pri) else None)
    return pri, budget, info
'''

STAGE_CELL = '''# === v19-H8 AS27 27B stage (our cell, not part of the original notebook; v19-H2 D-double-prime stage with an elastic budget) ===
# The public Qwen3.8-27B reader "Run 6A closest, fold 0" (tarunnn123, Apache 2.0) BEFORE V1 (GLM likelihood). Budget: every
# second V1 does not need to keep a 20 % floor (its own ranking and cost rule, V1_COST row costs x D27_ROW_C), so V1 never
# drops below the floor because of the 27B. Rows: every text outside V1's floor, smallest top1 - top2 margin first; the
# deadline cuts the end of that list. Only the rows it reaches are blended (after APEX, the blend cell, D_W); every other
# row and any failure keep A's answer. Too little time for the floor plus D27_MIN_S: no 27B at all (= A-prime).
import json as _d_json, os as _d_os, shutil as _d_sh, subprocess as _d_sp, sys as _d_sys, time as _d_time
D27_FLOOR, D27_ROW_C, D27_TAIL_S, D27_MIN_S = 0.20, @@C@@, 240.0, 400.0   # chosen before results (v19-H8 design 1-4); D27_ROW_C = V1_COST cell's factor
D27_V1_DEADLINE_H = 8.8      # = V1_DEADLINE_H (A cell 27, checked when the kernel is built)
D27_NPZ = '/kaggle/temp/d27b_test.npz'
D27_PRI = '/kaggle/temp/d27b_priority.txt'
D27_LOCAL = '/kaggle/tmp/d27b_nf4'
_d_sys.path.insert(0, _d_os.getcwd())
import d_blend as _d_blend


def _d_gpu():
    try:
        return _d_sp.run(['nvidia-smi', '--query-gpu=index,memory.used,memory.total', '--format=csv,noheader'],
                         capture_output=True, text=True, timeout=60).stdout.strip()
    except Exception as _e:
        return repr(_e)[:200]


D27_REC = dict(floor=D27_FLOOR, row_c=D27_ROW_C, rc=None, npz=False)
if FAST_COMMIT:
    _d_rc, _d_to = _d_blend.run_stream([_d_sys.executable, 'd27b.py', '--check-only'], 1800)
    D27_REC.update(check_rc=_d_rc, selftest=_d_blend.selftest())
    print('D27 record', _d_json.dumps(D27_REC, default=str), flush=True)
    if _d_rc != 0:
        print('== D FAIL: 27B input check failed (exit %s) ==' % _d_rc, flush=True)
        raise RuntimeError('D: 27B input check failed')
    print('== D CHECK OK ==', flush=True)
else:
    try:
        _d_start = _d_time.time()
        _d_t0 = _d_blend.kernel_t0(globals().get('NB_T0'), _d_blend.proc_start_epoch())
        D27_REC.update(t0=_d_t0, start_elapsed_h=round((_d_start - _d_t0) / 3600, 3), gpu_before=_d_gpu())
        for _d_p in (D27_NPZ, D27_PRI):
            if _d_os.path.exists(_d_p):
                _d_os.remove(_d_p)
        import numpy as _d_np
        _d_test = pd.read_csv(V1_TEST_CSV, dtype={'id': str})
        with _d_np.load(FINAL_LOGITS, allow_pickle=False) as _d_f:
            _d_fids, _d_flab, _d_z = _d_f['ids'].astype(str).tolist(), _d_f['labels'].astype(str).tolist(), _d_f['logits'].astype(_d_np.float64)
        if _d_fids != _d_test.id.astype(str).tolist() or _d_z.shape != (len(_d_fids), 18) or not _d_np.isfinite(_d_z).all():
            D27_REC['skip'] = 'final logits do not match the test (%s rows vs %s)' % (len(_d_fids), len(_d_test))
        else:
            # V1's time left if it started now (NB_T0: the same clock V1 uses), minus its 180 s reserve
            _d_left = NB_T0 + D27_V1_DEADLINE_H * 3600 - _d_time.time() - _d_blend.V1_SEL['reserve_s']
            _d_pri, _d_budget, _d_info = _d_blend.as27_plan(_d_z, _d_flab, _d_test.text.fillna('').astype(str).str.len().to_numpy(), _d_left,
                                                            floor=D27_FLOOR, row_c=D27_ROW_C, tail_s=D27_TAIL_S)
            D27_REC['select'] = _d_info
            if _d_budget < D27_MIN_S or not len(_d_pri):
                D27_REC['skip'] = 'budget %.0f s < %.0f s after V1 floor %.0f%% (need %.0f s): no 27B, A kept' % (
                    _d_budget, D27_MIN_S, 100 * D27_FLOOR, _d_info['v1_need_s'])
            else:
                _d_dl = _d_time.time() + _d_budget
                D27_REC['budget_h'] = round(_d_budget / 3600, 3)
                with open(D27_PRI, 'w') as _d_fh:
                    _d_fh.write('\\n'.join(_d_test.id.astype(str).iloc[_d_pri].tolist()) + '\\n')
                print('D27: 27B starts at %.2f h, budget %.2f h, rows' % (D27_REC['start_elapsed_h'], D27_REC['budget_h']), _d_json.dumps(_d_info),
                      D27_REC['gpu_before'], flush=True)
                _d_rc, _d_to = _d_blend.run_stream([_d_sys.executable, 'd27b.py', '--rows-csv', V1_TEST_CSV, '--out', D27_NPZ,
                                                    '--deadline-epoch', repr(_d_dl), '--local', D27_LOCAL, '--priority-ids', D27_PRI],
                                                   _d_blend.sub_timeout(_d_dl, _d_time.time()))
                D27_REC.update(rc=_d_rc, timed_out=_d_to, npz=_d_os.path.exists(D27_NPZ))
                if _d_rc == 0 and D27_REC['npz']:
                    with _d_np.load(D27_NPZ, allow_pickle=False) as _d_zz:
                        D27_REC['d27b'] = _d_json.loads(str(_d_zz['rec'])).get('score')
    except Exception as _d_e:
        D27_REC['error'] = repr(_d_e)[:600]
    finally:
        _d_sh.rmtree(D27_LOCAL, ignore_errors=True)   # a killed child would leave its local shard copy behind
        D27_REC['gpu_after'] = _d_gpu()
    D27_REC['end_elapsed_h'] = round((_d_time.time() - D27_REC.get('t0', _d_time.time())) / 3600, 3)
    print('D27 record', _d_json.dumps(D27_REC, default=str)[:4000], flush=True)
    print('== D27 DONE ==' if D27_REC['rc'] == 0 and D27_REC['npz'] else '== D27 FAILED (A will be kept) ==', flush=True)
'''

results = []


def check(name, ok, detail=""):
    results.append(bool(ok))
    print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f": {detail}" if detail else ""), flush=True)


def sha(b):
    return hashlib.sha256(b).hexdigest()


def src_of(c):
    s = c.get("source", "")
    return "".join(s) if isinstance(s, list) else s


def cost_line(c):
    return (f"    V1_COST = dict(fixed_s_flash=638.4, row_s_flash={0.01172 * c:.6f}, fixed_s_glm53=1325.7, row_s_glm53={0.019489 * c:.6f})"
            f"   # ours (v19-H8 AS27): row costs x {c} (--pack, v19-H7 probe), the same factor as the 27B stage's D27_ROW_C\n")


def build(V, w, slug, c, meta_s, nb_bytes, rec_src):
    print(f"---- {V} ({OWNER}/{slug}, D_W {w}, c {c}) ----", flush=True)
    base = json.loads(nb_bytes)
    nb = json.loads(nb_bytes)
    # cell 29: append as27_plan
    d0 = src_of(nb["cells"][C_DBLEND])
    check("cell 29 is d_blend.py with V1_SEL, v1_candidates, softmax", d0.startswith("%%writefile d_blend.py") and "def v1_candidates(" in d0
          and "V1_SEL = dict(" in d0 and "def softmax(" in d0)
    nb["cells"][C_DBLEND]["source"] = (d0.rstrip("\n") + "\n" + AS27_PLAN.rstrip("\n") + "\n").splitlines(keepends=True)
    # cell 30: the elastic stage
    s0 = src_of(nb["cells"][C_STAGE])
    check("cell 30 is the D'' stage with D27_BUDGET_H = 0.25", "D27_BUDGET_H = 0.25" in s0 and "dpp_priority" in s0)
    nb["cells"][C_STAGE]["source"] = STAGE_CELL.replace("@@C@@", repr(float(c))).splitlines(keepends=True)
    # cell 31: V1_COST x c
    l31 = src_of(nb["cells"][C_V1]).splitlines(keepends=True)
    check("cell 31 holds the original V1_COST line once", l31.count(COST_OLD) == 1)
    if c != 1.0:
        l31[l31.index(COST_OLD)] = cost_line(c)
    nb["cells"][C_V1]["source"] = l31
    # cell 37: D_W
    l37 = src_of(nb["cells"][C_BLEND]).splitlines(keepends=True)
    check("cell 37 holds 'D_W = 0.15' once", l37.count("D_W = 0.15\n") == 1)
    l37[l37.index("D_W = 0.15\n")] = f"D_W = {w}\n"   # AS27 (0.15): unchanged
    nb["cells"][C_BLEND]["source"] = l37

    meta = dict(meta_s)
    meta.update(id=f"{OWNER}/{slug}", title=slug, code_file=f"{slug}.ipynb")
    meta.pop("docker_image", None)
    meta.pop("id_no", None)
    d = HERE / f"kernel_{V}"
    d.mkdir(exist_ok=True)
    for old in d.glob("*.ipynb"):
        old.unlink()
    text = json.dumps(nb, ensure_ascii=False, indent=1) + "\n"
    (d / meta["code_file"]).write_text(text, encoding="utf-8")
    (d / "kernel-metadata.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    # 1. diff against ApackD, re-reading what was written
    out = json.loads((d / meta["code_file"]).read_text(encoding="utf-8"))
    check("same cell count and types", len(out["cells"]) == len(base["cells"])
          and [c_["cell_type"] for c_ in out["cells"]] == [c_["cell_type"] for c_ in base["cells"]], f"{len(out['cells'])} cells")
    changed = [i for i, (a, b) in enumerate(zip(base["cells"], out["cells"])) if src_of(a) != src_of(b)
               or a.get("metadata") != b.get("metadata") or a.get("outputs") != b.get("outputs")]
    want = sorted([C_DBLEND, C_STAGE] + ([C_V1] if c != 1.0 else []) + ([C_BLEND] if w != 0.15 else []))
    check("changed cells = exactly " + str(want), changed == want, str(changed))
    check("notebook metadata unchanged", out.get("metadata") == base.get("metadata") and out.get("nbformat") == base.get("nbformat"))
    check("cell 29 = ApackD d_blend.py text + as27_plan only", src_of(out["cells"][C_DBLEND]).startswith(d0.rstrip("\n") + "\n")
          and src_of(out["cells"][C_DBLEND])[len(d0.rstrip("\n")) + 1:].strip() == AS27_PLAN.strip())
    a31 = src_of(base["cells"][C_V1]).splitlines(keepends=True)
    b31 = src_of(out["cells"][C_V1]).splitlines(keepends=True)
    d31 = [(x, y) for x, y in zip(a31, b31) if x != y]
    check("cell 31: only the V1_COST line changes (or nothing when c = 1.0)", len(a31) == len(b31)
          and (d31 == [] if c == 1.0 else d31 == [(COST_OLD, cost_line(c))]), str([y.strip()[:120] for _, y in d31]))
    ns = {}
    exec(compile(re.search(r"V1_COST = dict\(.*", src_of(out["cells"][C_V1])).group(0).split("#")[0].strip(), "c31", "exec"), ns)
    ratio_f, ratio_g = ns["V1_COST"]["row_s_flash"] / 0.01172, ns["V1_COST"]["row_s_glm53"] / 0.019489
    stage = src_of(out["cells"][C_STAGE])
    m = re.search(r"D27_FLOOR, D27_ROW_C, D27_TAIL_S, D27_MIN_S = ([0-9.]+), ([0-9.]+), ([0-9.]+), ([0-9.]+)", stage)
    check("stage constants: floor 0.20, tail 240 s, min 400 s, D27_ROW_C = V1_COST factor (cell 31)",
          m is not None and float(m.group(1)) == 0.20 and float(m.group(3)) == 240.0 and float(m.group(4)) == 400.0
          and abs(float(m.group(2)) - c) < 1e-12 and abs(ratio_f - c) < 1e-4 and abs(ratio_g - c) < 1e-4,
          f"D27_ROW_C {m.group(2) if m else None}, V1_COST x {ratio_f:.6f} / {ratio_g:.6f}, fixed {ns['V1_COST']['fixed_s_flash']} / {ns['V1_COST']['fixed_s_glm53']}")
    c31 = src_of(out["cells"][C_V1])
    check("V1 constants the stage copies: V1_DEADLINE_H 8.8, fixed costs 638.4 / 1325.7, V1_PACK True",
          "V1_DEADLINE_H = 8.8" in c31 and ns["V1_COST"]["fixed_s_flash"] == 638.4 and ns["V1_COST"]["fixed_s_glm53"] == 1325.7
          and re.search(r"V1_PACK, V1_UBATCH_DIV, V1_SEQ_BATCH, V1_PREFETCH = True, 1, 8, False", c31) is not None
          and "D27_V1_DEADLINE_H = 8.8" in stage)
    dbl = src_of(out["cells"][C_DBLEND])
    check("d_blend V1_SEL = the notebook's V1 rule (fixed 638.4 + 1325.7, rows 0.01172 + 0.019489, reserve 180, safety 1.1, cap 0.40)",
          "fixed_s=638.4 + 1325.7, row_s=0.01172 + 0.019489" in dbl and "reserve_s=180.0, safety=1.1" in dbl and "max_cover=0.40" in dbl
          and "'--max-cover', '0.40'" in src_of(out["cells"][34]))
    check("blend cell: D_W line", f"D_W = {w}\n" in src_of(out["cells"][C_BLEND]) and src_of(out["cells"][C_BLEND]).count("D_W = ") == 1)
    # GLM mount names (fix_glm_names.py): no withdrawn mirror names left in any cell
    # same rule as analysis_v19/H3_pool20/fix_glm_names.py: '_SLUGS' list items only ('_m={' sort-key dicts keep the old keys)
    glm_map = ('"glm53-iq3xxs-segs-a-mirror"', '"glm53-iq3xxs-segs-b-mirror"', '"glm53-flash-iq3xxs-segs-mirror"')
    slug_cells = [i for i, c_ in enumerate(out["cells"]) if "_SLUGS" in src_of(c_)]
    left = [i for i in slug_cells if any((k + x) in src_of(out["cells"][i]) for k in glm_map for x in (",", "]", "\n"))]
    check("GLM mount names fixed (fix_glm_names.py rule: no mirror name left in any _SLUGS list; jinghengwu x3 attached)",
          slug_cells and not left and all(s in meta["dataset_sources"] for s in ("jinghengwu/ntl-glm53-iq3xxs-segs-a",
          "jinghengwu/ntl-glm53-iq3xxs-segs-b", "jinghengwu/ntl-flash-iq3xxs-segs")), f"_SLUGS cells {slug_cells}, mirror left {left}")

    # 2. metadata
    m2 = json.loads((d / "kernel-metadata.json").read_text(encoding="utf-8"))
    changed_m = {k for k in set(m2) | set(meta_s) if m2.get(k) != meta_s.get(k)} - {"docker_image", "id_no"}
    check("metadata differs only in id/title/code_file", changed_m == META_KEYS_CHANGED, str(sorted(changed_m)))
    n_in = sum(len(m2.get(k, [])) for k in ("dataset_sources", "kernel_sources", "model_sources", "competition_sources"))
    check("no docker_image, private, GPU, no internet, inputs <= 50, 27B bundle attached", "docker_image" not in m2 and m2["is_private"] is True
          and m2["enable_gpu"] is True and m2["enable_internet"] is False and n_in <= 50
          and "blkbeansoymilk/ntl-27b-run6a-bundle" in m2["dataset_sources"], f"inputs {n_in}")

    # 3. request
    r = json.loads(SRC_REQ.read_text(encoding="utf-8"))
    r.update(REQUESTER)
    title = (f"v19-H8 {V}: ApackD(A′ + 27B)에서 27B 예산을 고정 0.25h → V1 덮개 20% 바닥을 남기는 탄력 예산(V1 밖 전 행, 여백 작은 순), "
             f"V1_COST 행 비용 ×{c}, 몫 {w} 커밋 실행 — FAST_COMMIT 짧은 경로, 제출은 S1 / 실험 v19-H8 (ctx_14de97dfecaa)")
    r.update(title=title, job_id=f"v19_h8_{V.lower()}_commit", kernel_dir=f"analysis_v19/H8_as27/kernel_{V}",
             download_dir=f"out/v19/H8/kernel_out_{V}", outputs=[f"out/v19/H8/kernel_out_{V}/submission.parquet"])
    (HERE / "req").mkdir(exist_ok=True)
    (HERE / f"req/commit_{V}.json").write_text(json.dumps(r, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    errs, _ = expq.validate(r, expq.Config(repo_root=str(ROOT)))
    check("expq.validate", not errs, str(errs))

    rec = dict(variant=V, slug=meta["id"], w=w, c=c, base=str(SRC.relative_to(ROOT)), base_ipynb_sha256=sha(nb_bytes),
               base_recorded_sha256=rec_src.get("ipynb_sha256"), ipynb_sha256=sha(text.encode()), changed_cells=want, inputs=n_in)
    (d / "make_record.json").write_text(json.dumps(rec, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(rec, ensure_ascii=False), flush=True)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--c", type=float, required=True, help="V1_COST row-cost factor (design 4: H7 probe)")
    ap.add_argument("--c-source", required=True, help="the H7 line the factor comes from")
    a = ap.parse_args()
    print(f"c = {a.c} | source: {a.c_source}", flush=True)
    check("c in (0.5, 1.0]", 0.5 < a.c <= 1.0)
    meta_s = json.loads((SRC / "kernel-metadata.json").read_text(encoding="utf-8"))
    nb_bytes = (SRC / meta_s["code_file"]).read_bytes()
    rec_src = json.loads((SRC / "make_record.json").read_text(encoding="utf-8"))
    check("ApackD notebook = the bytes that ran (make_record ipynb_sha256)", sha(nb_bytes) == rec_src.get("ipynb_sha256"), sha(nb_bytes)[:12])
    outs = {}
    for V, w, slug in (("AS27", 0.15, "ntl-v19-h8-as27"), ("AS27w", 0.30, "ntl-v19-h8-as27w")):
        outs[V] = build(V, w, slug, a.c, meta_s, nb_bytes, rec_src)
    diffs = [(i, x, y) for i, (ca, cb) in enumerate(zip(outs["AS27"]["cells"], outs["AS27w"]["cells"]))
             for x, y in zip(src_of(ca).splitlines(), src_of(cb).splitlines()) if x != y]
    check("AS27 vs AS27w: one line (D_W 0.15 -> 0.3)", diffs == [(C_BLEND, "D_W = 0.15", "D_W = 0.3")], str(diffs))
    ok = all(results)
    print(f"== MAKE AS27 {'PASS' if ok else 'FAIL'} ({sum(results)}/{len(results)}) ==", flush=True)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
