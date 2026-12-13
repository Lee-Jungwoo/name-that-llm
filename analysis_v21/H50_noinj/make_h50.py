"""v21-H50 build: Av734noinj (주, V2: gauss inj · repel 끔, 셀 24 + 셀 25) · Av734noinj1 (B안, V1: 셀 24 inj만 끔). 바탕 = H15 Av734tp(LB 0.734).
점검(모두 PASS여야 요청서를 씀): 바탕 sha, 바뀐 셀 · 줄 수, infer.py · comp_stack.py compile, 실제 prm_q8v5(H11 데이터셋) + manifest cfg에
패치 줄을 걸어 점수 비교(크기 1 같음, 2 ~ 5 = cfg 덮어쓰기와 같고 기준과 다름, 6+ V2만 다름), TRPRE 열쇠 입력(_gcfg 줄) 그대로, metadata, expq.validate 0.

    .venv/bin/python -I analysis_v21/H50_noinj/make_h50.py | tee analysis_v21/H50_noinj/logs/make_h50.log
"""
import hashlib, json, sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[2]; HERE = ROOT / "analysis_v21/H50_noinj"
SRC = ROOT / "analysis_v21/H15_av734tp/kernel_Av734tp"; SRC_NB = SRC / "ntl-v21-h11-av734tp.ipynb"
SHA_SRC = "1a7a4139b77e1410403968881096fcc057431ac95196bfa086b3c2f514a4a9c3"
DISPATCH = "ctx_4462d4fe10f3"
L24_OLD = "        prm['T1'] = prm['Tg'] = 3.0"
L25_OLD = "GAUSS_SETTING = dict(red='wpca', se_shrink='lw', sp_shrink='lw', lam_floor=1e-4, n_exact=3, inj=True, iters=5, repel=True, sp_scale=1.0)"
BUILDS = {
    "av734noinj": dict(tag="V2", over="inj=False, repel=False",
                       c25=L25_OLD.replace("inj=True", "inj=False").replace("repel=True", "repel=False") + "   # ours v21-H50: same-model-once assumption off (weight 0 here: --comp_w 0.0)"),
    "av734noinj1": dict(tag="V1", over="inj=False", c25=None),
}
ok = True


def check(name, cond, info=""):
    global ok; ok &= bool(cond); print(("PASS " if cond else "FAIL ") + name + (f"  [{info}]" if info else ""), flush=True)


sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
txt = lambda c: "".join(c["source"])
check("H15 Av734tp sha", sha(SRC_NB) == SHA_SRC, sha(SRC_NB)[:12])
nb = json.loads(SRC_NB.read_text(encoding="utf-8")); meta0 = json.loads((SRC / "kernel-metadata.json").read_text())
c24, c25 = txt(nb["cells"][24]), txt(nb["cells"][25])
check("cell 24 = infer.py, target line once", c24.startswith("%%writefile infer.py") and c24.split("\n").count(L24_OLD) == 1)
check("cell 25 = comp_stack.py, GAUSS_SETTING line once", c25.startswith("%%writefile comp_stack.py") and c25.split("\n").count(L25_OLD) == 1)
check("cell 27: --comp_w 0.0 (cell 25 gauss weight 0)", "'--comp_w', '0.0'" in txt(nb["cells"][27]))
GCFG = "        _gcfg = dict(red='wpca', d=128, se_shrink='lw', sp_shrink='lw', lam_floor=1e-4, n_exact=5, inj=True, iters=5, repel=True, sp_scale=1.0)"

# gauss.py = cell 13 원문
gsrc = txt(nb["cells"][13]).split("\n", 1)[1]; ga = type(sys)("gauss"); exec(gsrc, ga.__dict__)
man = json.load(open(ROOT / "out/v21/H11/ds/trpre_manifest.json")); ent = man["readers"]["q8v5"]
z = np.load(ROOT / "out/v21/H11/ds/prm_q8v5.npz")
records = {}
for name, b in BUILDS.items():
    new24_line = L24_OLD + f"; prm['cfg'] = dict(prm['cfg'], {b['over']})   # ours v21-H50 ({b['tag']}): scoring only, fit/_gcfg/TRPRE key unchanged"
    out = json.loads(json.dumps(nb))
    s24 = c24.split("\n"); s24[s24.index(L24_OLD)] = new24_line; out["cells"][24]["source"] = "\n".join(s24).splitlines(keepends=True)
    if b["c25"]:
        s25 = c25.split("\n"); s25[s25.index(L25_OLD)] = b["c25"]; out["cells"][25]["source"] = "\n".join(s25).splitlines(keepends=True)
    diff = [i for i, (a, c) in enumerate(zip(nb["cells"], out["cells"])) if a != c]
    want = [24, 25] if b["c25"] else [24]
    check(f"{name}: vs Av734tp only cells {want}, cell count + nb metadata same", diff == want and len(out["cells"]) == len(nb["cells"]) and out["metadata"] == nb["metadata"], diff)
    for i in want:
        a_, c_ = txt(nb["cells"][i]).split("\n"), txt(out["cells"][i]).split("\n")
        nd = [k for k, (x, w) in enumerate(zip(a_, c_)) if x != w]
        check(f"{name}: cell {i} exactly one line differs", len(a_) == len(c_) and len(nd) == 1, nd)
    n24 = txt(out["cells"][24])
    check(f"{name}: _gcfg (fit + TRPRE key input) line unchanged", n24.split("\n").count(GCFG) == 1)
    compile(n24.split("\n", 1)[1], "infer.py", "exec"); compile(txt(out["cells"][25]).split("\n", 1)[1], "comp_stack.py", "exec"); check(f"{name}: infer.py · comp_stack.py compile", True)
    # 기능: 실제 prm + manifest cfg(= _prm_load 결과 꼴)에 패치 줄을 그대로 실행
    prm = {k: z[k] for k in ("mx", "sx", "W", "m", "lam")}; prm.update(T1=float(ent["T1"]), Tg=float(ent["Tg"]), info=ent["info"], cfg=dict(ent["cfg"]))
    base = dict(prm, cfg=dict(prm["cfg"])); base["T1"] = base["Tg"] = 3.0
    ns = dict(prm=prm); exec(new24_line.strip(), ns); prm = ns["prm"]
    exp = dict(inj=False, repel=False) if b["tag"] == "V2" else dict(inj=False)
    check(f"{name}: patched prm T1=Tg=3, cfg {exp}, n_exact 5 kept", prm["T1"] == prm["Tg"] == 3.0 and all(prm["cfg"][k] == v for k, v in exp.items())
          and prm["cfg"]["n_exact"] == 5 and prm["cfg"]["repel"] == (b["tag"] == "V1"))
    rs = np.random.RandomState(0); res = {}
    for n in (1, 3, 5, 8):
        labs = np.array([2, 2, 7, 11, 2, 5, 7, 0][:n]); U = prm["m"][labs] + 0.6 * rs.randn(n, prm["m"].shape[1])
        g = np.zeros(n, int)
        sb, sp_, so = ga.scores(None, g, base, U=U), ga.scores(None, g, prm, U=U), ga.scores(None, g, base, U=U, cfg=exp)
        res[n] = dict(eq_base=bool(np.allclose(sb, sp_)), eq_override=bool(np.allclose(sp_, so)), max_diff=float(np.abs(sb - sp_).max()))
    v2 = b["tag"] == "V2"
    check(f"{name}: size 1 same, 3 · 5 differ from base and = cfg override, 8 {'differs' if v2 else 'same'}",
          res[1]["eq_base"] and not res[3]["eq_base"] and not res[5]["eq_base"] and res[3]["eq_override"] and res[5]["eq_override"] and res[8]["eq_base"] == (not v2), res)
    dst = HERE / f"kernel_{name}"; dst.mkdir(exist_ok=True); slug = f"ntl-v21-h50-{name}"
    (dst / f"{slug}.ipynb").write_text(json.dumps(out, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    meta = dict(meta0, id=f"blkbeansoymilk/{slug}", title=slug, code_file=f"{slug}.ipynb")
    (dst / "kernel-metadata.json").write_text(json.dumps(meta, indent=2) + "\n")
    dk = [k for k in meta if meta[k] != meta0.get(k)]
    check(f"{name}: metadata vs Av734tp only id · title · code_file; private, T4, no internet, trpre-ds", sorted(dk) == ["code_file", "id", "title"] and meta["is_private"]
          and meta["machine_shape"] == "NvidiaTeslaT4" and not meta["enable_internet"] and "blkbeansoymilk/ntl-v21-h11-trpre-ds" in meta["dataset_sources"], dk)
    nsha = sha(dst / f"{slug}.ipynb")
    what = "gauss inj · repel 끔(셀 24 채점 cfg + 셀 25 GAUSS_SETTING, 무게 0)" if v2 else "gauss inj만 끔(셀 24 채점 cfg)"
    req = dict(requester_name="T1 v21-H50", requester_dispatch=DISPATCH, kind="kaggle_kernel",
               title=f"v21-H50 {name} ({b['tag']}): Av734tp(LB 0.734) + {what}, n_exact 5 · 무게 · fit · TRPRE 그대로. FAST_COMMIT 짧은 경로, hard 1.0h, T4×2. 제출은 S1 / T1 v21-H50 ({DISPATCH})",
               job_id=f"v21_h50_{name}", kernel_dir=str(dst.relative_to(ROOT)), download_dir=f"out/v21/H50/kernel_out_{name}",
               outputs=[f"out/v21/H50/kernel_out_{name}/submission.parquet", f"out/v21/H50/kernel_out_{name}/variant-proof.json"],
               done_marker="rows: [245586] (v20 = 245,586)", fail_marker="H3 FAIL", timeout_h=1.0)
    sub = dict(title=f"v21-H50 {name} 제출 (S1 결정 때만): 커널 {slug} v1, Av734tp + {what}",
               requester_name="S1", requester_dispatch="ctx_e33261833b1a", kind="kaggle_submit", job_id=f"v21_h50_{name}_submit", s1_decision=True,
               competition="name-that-llm", kernel=f"blkbeansoymilk/{slug}", kernel_version=1, file="submission.parquet",
               message=f"v21-H50 {name}: Av734tp (public 0.734 copy, Open Pool v20, precomputed gauss) + gauss head " + ("inj/repel off" if v2 else "inj off") + " (test groups may repeat a model)")
    (HERE / f"req/{name}.json").write_text(json.dumps(req, ensure_ascii=False, indent=2) + "\n")
    (HERE / f"req/submit_{name}.json").write_text(json.dumps(sub, ensure_ascii=False, indent=2) + "\n")
    records[name] = dict(ipynb_sha256=nsha, changed_vs_av734tp=diff, patch_line=new24_line, scores_check=res)
    json.dump(dict(base=str(SRC_NB.relative_to(ROOT)), base_sha=SHA_SRC, **records[name]), open(dst / "make_record.json", "w"), indent=1)
    print(name, "ipynb sha", nsha, flush=True)
sys.path.insert(0, str(ROOT / "tools/exp_queue")); import expq
cfg = expq.Config(repo_root=str(ROOT))
errs = [e for n in BUILDS for f in (f"{n}.json", f"submit_{n}.json") for e in expq.validate(json.loads((HERE / "req" / f).read_text()), cfg)[0]]
check("expq.validate 0 errors (4 files)", not errs, errs)
print("== MAKE H50 PASS ==" if ok else "== MAKE H50 FAIL =="); sys.exit(0 if ok else 1)
