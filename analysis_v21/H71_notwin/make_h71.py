"""v21-H71 build (design ebb1177 1장): 셀 27 MODELS 다섯 판독기 "twin": 0.35만 바꿈.
  av734notwin      (주, N2)  : Av734tp(H15) + twin 1e-9  — twin 항은 남아 blend 항 수 16 유지, 기여 ≈ 0
  av734notwin0     (B안, N1) : Av734tp(H15) + twin 0.0   — twin 항 0 → 항 수 11(로짓 ×16/11)
  av734noinj1notwin (합친 판): Av734noinj1(H50 V1) + twin 1e-9
점검(모두 PASS여야 요청서를 씀): 바탕 sha, 셀 27만 · 그 셀 "twin" 값 다섯 곳만 다름, MODELS 리터럴 실행, infer.py run_l24 twin 줄 + blend 원문
가짜 항 실행(N2 항 16 · N1 항 11), _gcfg · 셀 24 그대로, metadata, expq.validate 0.

    .venv/bin/python -I analysis_v21/H71_notwin/make_h71.py | tee analysis_v21/H71_notwin/logs/make_h71.log
"""
import ast, hashlib, json, re, sys
from pathlib import Path
from types import SimpleNamespace
import numpy as np

ROOT = Path(__file__).resolve().parents[2]; HERE = ROOT / "analysis_v21/H71_notwin"
DISPATCH = "ctx_29b19013213e"
BASES = dict(
    tp=dict(dir=ROOT / "analysis_v21/H15_av734tp/kernel_Av734tp", nb="ntl-v21-h11-av734tp.ipynb",
            sha="1a7a4139b77e1410403968881096fcc057431ac95196bfa086b3c2f514a4a9c3", name="Av734tp(H15, LB 0.734)"),
    noinj1=dict(dir=ROOT / "analysis_v21/H50_noinj/kernel_av734noinj1", nb="ntl-v21-h50-av734noinj1.ipynb",
                sha="1140b29ba9b31f180ae46bcecf0e443a0b6cee7923c50200b01a59682bd34c54", name="Av734noinj1(H50 V1, 59782127 채점 중)"),
)
OLD = '"twin": 0.35'
BUILDS = {
    "av734notwin": dict(base="tp", tag="N2", val="1e-9", what="twin 1e-9(같은 prompt 중심화 몫 0, blend 항 수 16 유지)"),
    "av734notwin0": dict(base="tp", tag="N1", val="0.0", what="twin 0.0(twin 항 0, blend 항 수 16 → 11)"),
    "av734noinj1notwin": dict(base="noinj1", tag="N2+V1", val="1e-9", what="H50 V1(gauss inj 끔) + twin 1e-9"),
}
READERS = ["q14v5", "q8v5", "ll8v5", "n14b_clean", "q25_14"]
ok = True


def check(name, cond, info=""):
    global ok; ok &= bool(cond); print(("PASS " if cond else "FAIL ") + name + (f"  [{info}]" if info else ""), flush=True)


sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
txt = lambda c: "".join(c["source"])


class _Fake(str):
    def __getitem__(self, k): return _Fake(f"{self}[{k}]")


class _NS(dict):
    def __missing__(self, k): return _Fake(k)


def models_of(cell27):
    """셀 27의 MODELS = [...] 리터럴만 떼어 실행(경로 이름은 가짜 문자열)."""
    tree = ast.parse(cell27)
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "MODELS" for t in node.targets):
            ns = _NS(); exec(compile(ast.Module(body=[node], type_ignores=[]), "cell27", "exec"), {}, ns); return ns["MODELS"]
    raise KeyError("MODELS")


def infer_funcs(cell24):
    src = cell24.split("\n", 1)[1]; tree = ast.parse(src)
    body = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "blend"]
    ns = dict(np=np, a=SimpleNamespace(sk_div=1, comp_w=0.0), COMP_P=None); exec(compile(ast.Module(body=body, type_ignores=[]), "infer.py", "exec"), ns)
    twin_line = [l.strip() for l in src.split("\n") if "out[spec['name'] + '_twin']" in l]
    return ns["blend"], twin_line


records = {}
for name, b in BUILDS.items():
    B = BASES[b["base"]]; SRC_NB = B["dir"] / B["nb"]
    check(f"{name}: base {b['base']} sha", sha(SRC_NB) == B["sha"], sha(SRC_NB)[:12])
    nb = json.loads(SRC_NB.read_text(encoding="utf-8")); meta0 = json.loads((B["dir"] / "kernel-metadata.json").read_text())
    c27 = txt(nb["cells"][27])
    check(f"{name}: cell 27 has '{OLD}' exactly 5 times (5 l24 readers)", c27.count(OLD) == 5 and c27.count('"twin"') == 5)
    new27 = c27.replace(OLD, f'"twin": {b["val"]}')
    out = json.loads(json.dumps(nb)); out["cells"][27]["source"] = new27.splitlines(keepends=True)
    diff = [i for i, (x, w) in enumerate(zip(nb["cells"], out["cells"])) if x != w]
    check(f"{name}: vs base only cell 27, cell count + nb metadata same", diff == [27] and len(out["cells"]) == len(nb["cells"]) and out["metadata"] == nb["metadata"], diff)
    a_, c_ = c27.split("\n"), new27.split("\n")
    nd = [k for k, (x, w) in enumerate(zip(a_, c_)) if x != w]
    check(f"{name}: cell 27 changed lines = the 5 MODELS lines with twin", len(a_) == len(c_) and len(nd) == 5 and all(OLD in a_[k] for k in nd), nd)
    rest_same = all(re.sub(r'"twin": [0-9.e-]+', '"twin": X', a_[k]) == re.sub(r'"twin": [0-9.e-]+', '"twin": X', c_[k]) for k in nd)
    check(f"{name}: changed lines differ only in the twin value", rest_same)
    m0, m1 = models_of(c27.split("\n", 1)[1] if c27.startswith("%%") else c27), models_of(new27)
    tw = {m["name"]: m.get("twin") for m in m1}
    same_other = all({k: v for k, v in x.items() if k != "twin"} == {k: v for k, v in w.items() if k != "twin"} for x, w in zip(m0, m1))
    check(f"{name}: MODELS exec — twin {b['val']} on {READERS}, deb no twin, other keys same", [m["name"] for m in m1] == READERS + ["deb"]
          and all(tw[r] == float(b["val"]) for r in READERS) and tw["deb"] is None and same_other and all(m.get("twin") == 0.35 for m in m0 if m["type"] == "l24"), tw)
    check(f"{name}: --adapt_w 1.0 kept (cent still computed: same time · Gte)", "'--adapt_w', '1.0'" in new27)
    c24 = txt(out["cells"][24]); check(f"{name}: cell 24 (infer.py) untouched vs base", c24 == txt(nb["cells"][24]))
    blend, twin_line = infer_funcs(c24)
    check(f"{name}: infer.py twin line unchanged (cent * adapt_w * w * twin)",
          twin_line == ["out[spec['name'] + '_twin'] = np.where(rows[:, None], cent, 0.0) * a.adapt_w * spec.get('w', 1.0) * spec.get('twin', 1.0)"], twin_line)
    # blend 원문 가짜 항: plain 9 · gauss 2 · twin 5(무게 w · 0.35 / val), 행 0 · 1 묶음, 2 · 3 단독
    rs = np.random.RandomState(0); grp = np.array([1, 1, 0, 0], bool)
    lsm = lambda x: x - x.max(1, keepdims=True) - np.log(np.exp(x - x.max(1, keepdims=True)).sum(1, keepdims=True))
    plain = {f"p{i}": lsm(rs.randn(4, 18)) * (i + 1) for i in range(9)}; gauss = {f"g{i}": np.where(grp[:, None], lsm(rs.randn(4, 18)), 0) for i in range(2)}
    cent = {r: np.where(grp[:, None], rs.randn(4, 18) * 20, 0) for r in READERS}
    W = dict(q14v5=3.0, q8v5=2.0, ll8v5=1.0, n14b_clean=2.5, q25_14=1.0)
    mk = lambda t: {f"{r}_twin": cent[r] * 1.0 * W[r] * t for r in READERS}
    P_base = blend({**plain, **gauss, **mk(0.35)}); P_new = blend({**plain, **gauss, **mk(float(b["val"]))})
    nterm = lambda d: sum(abs(v).max() > 0 for v in d.values())
    tot = sum(plain.values()) + sum(gauss.values())
    if b["val"] == "0.0":
        cond = nterm({**plain, **gauss, **mk(0.0)}) == 11 and np.allclose(P_new, np.exp(lsm(tot / 11)))
    else:
        cond = nterm({**plain, **gauss, **mk(1e-9)}) == 16 and np.abs(P_new - np.exp(lsm(tot / 16))).max() <= 1e-6 and (P_new.argmax(1) == lsm(tot / 16).argmax(1)).all()
    check(f"{name}: blend fake terms — base 16 terms, new {'11 terms (sum/11)' if b['val'] == '0.0' else '16 terms, = (plain+gauss)/16 within 1e-6'}, single rows of base unaffected by twin",
          cond and nterm({**plain, **gauss, **mk(0.35)}) == 16 and not np.allclose(P_base[grp], P_new[grp]), dict(maxdiff_grouped=float(np.abs(P_base - P_new)[grp].max())))
    dst = HERE / f"kernel_{name}"; dst.mkdir(exist_ok=True); slug = f"ntl-v21-h71-{name}"
    (dst / f"{slug}.ipynb").write_text(json.dumps(out, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    meta = dict(meta0, id=f"blkbeansoymilk/{slug}", title=slug, code_file=f"{slug}.ipynb")
    (dst / "kernel-metadata.json").write_text(json.dumps(meta, indent=2) + "\n")
    dk = [k for k in meta if meta[k] != meta0.get(k)]
    check(f"{name}: metadata vs base only id · title · code_file; private, T4, no internet, trpre-ds", sorted(dk) == ["code_file", "id", "title"] and meta["is_private"]
          and meta["machine_shape"] == "NvidiaTeslaT4" and not meta["enable_internet"] and "blkbeansoymilk/ntl-v21-h11-trpre-ds" in meta["dataset_sources"], dk)
    rt = json.loads((dst / f"{slug}.ipynb").read_text(encoding="utf-8"))
    check(f"{name}: written ipynb round-trips (cells == built)", rt["cells"] == out["cells"] and rt["metadata"] == out["metadata"])
    nsha = sha(dst / f"{slug}.ipynb")
    req = dict(requester_name="T1 v21-H71", requester_dispatch=DISPATCH, kind="kaggle_kernel",
               title=f"v21-H71 {name} ({b['tag']}): {B['name']} + 셀 27 {b['what']}, 그 밖 바이트 · 입력 같음. FAST_COMMIT 짧은 경로(H50 V1 실측 5분), T4×2. 제출은 S1 / T1 v21-H71 ({DISPATCH})",
               job_id=f"v21_h71_{name}", kernel_dir=str(dst.relative_to(ROOT)), download_dir=f"out/v21/H71/kernel_out_{name}",
               outputs=[f"out/v21/H71/kernel_out_{name}/submission.parquet", f"out/v21/H71/kernel_out_{name}/variant-proof.json"],
               done_marker="rows: [245586] (v20 = 245,586)", fail_marker="H3 FAIL", timeout_h=4.0)
    sub = dict(title=f"v21-H71 {name} 제출 (S1 결정 때만, H50 LB 뒤): 커널 {slug} v1, {B['name']} + {b['what']}",
               requester_name="S1", requester_dispatch="ctx_e33261833b1a", kind="kaggle_submit", job_id=f"v21_h71_{name}_submit", s1_decision=True,
               competition="name-that-llm", kernel=f"blkbeansoymilk/{slug}", kernel_version=1, file="submission.parquet",
               message=f"v21-H71 {name}: " + ("Av734noinj1 (gauss inj off)" if b["base"] == "noinj1" else "Av734tp (public 0.734 copy, Open Pool v20, precomputed gauss)")
               + (" + same-prompt centred twin off (weight 1e-9, blend divisor kept)" if b["val"] != "0.0" else " + same-prompt centred twin 0 (blend divisor 16 -> 11)"))
    (HERE / f"req/{name}.json").write_text(json.dumps(req, ensure_ascii=False, indent=2) + "\n")
    (HERE / f"req/submit_{name}.json").write_text(json.dumps(sub, ensure_ascii=False, indent=2) + "\n")
    records[name] = dict(base=str(SRC_NB.relative_to(ROOT)), base_sha=B["sha"], ipynb_sha256=nsha, changed_vs_base=diff, twin=b["val"])
    json.dump(records[name], open(dst / "make_record.json", "w"), indent=1)
    print(name, "ipynb sha", nsha, flush=True)
sys.path.insert(0, str(ROOT / "tools/exp_queue")); import expq
cfg = expq.Config(repo_root=str(ROOT))
errs = [e for n in BUILDS for f in (f"{n}.json", f"submit_{n}.json") for e in expq.validate(json.loads((HERE / "req" / f).read_text()), cfg)[0]]
check(f"expq.validate 0 errors ({2 * len(BUILDS)} files)", not errs, errs)
print("== MAKE H71 PASS ==" if ok else "== MAKE H71 FAIL =="); sys.exit(0 if ok else 1)
