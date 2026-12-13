"""v21-H72 (design a87b108): 0.735 공개 프리셋(areebbb V66 꼴 = IceFire v4 Ember 상수)을 어떤 A 사본 커널에도 붙이는 패치.
  바꾸는 줄 셋: V1 '--hybrid-alpha' '0.50' → '0.55' · CLM_W 0.5 → 0.6 (+ STYLE_SCALE = 0.5 한 줄) · style_decisions 인자 CLM_W → STYLE_SCALE.
점검(모두 PASS여야 씀): 바탕 sha, 세 줄 각 한 번, 바뀐 셀 둘 · 바뀐 줄 3 → 4, 주석 뺀 코드 = 상수 토큰만 다름, 파일 바이트 줄 diff,
출처 대조(proamari · leoprovorov 사본 · V46), R80 CPU(compile · 상수 exec · argparse 실제 _cmd · compute_hybrid_delta · AST 순서),
metadata(id · title · code_file만), round-trip, expq.validate 0.

    .venv/bin/python -I analysis_v21/H72_preset/make_h72.py --base analysis_v21/H15_av734tp/kernel_Av734tp --name av734tppre
    .venv/bin/python -I analysis_v21/H72_preset/make_h72.py --check-only --base <dir> [--base <dir> ...]
"""
import argparse, ast, difflib, hashlib, importlib.util, io, json, re, sys, tempfile, tokenize
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[2]; HERE = ROOT / "analysis_v21/H72_preset"
DISPATCH = "ctx_0e226d33c88a"
V46 = ROOT / "analysis_v20/H19_av734/src/0-734-qwen3-8-27b-glm-gpt-style-pairs.ipynb"
PUB = {  # V66 사본 둘(받은 파일 sha 고정; 없으면 출처 대조만 SKIP)
    "proamari": (ROOT / "out/v21/H67/pull/proamari_ntl-the-line-up-who-is-mistaken-for-whom/ntl-the-line-up-who-is-mistaken-for-whom.ipynb",
                 "a71edd4d84106b16b58f3de6f1e0939a0e1b5c82e782dc8f81d96ba2333413d3"),
    "leoprovorov": (ROOT / "out/v21/H67/pull/leoprovorov_he-who-must-not-be-named/he-who-must-not-be-named.ipynb",
                    "4fc72943eebc3134bb78fe89e67bde684b6a4c74a90fed5e545852f813db4fe3"),
}
_CMD_HEAD = ("                '--final-logits', FINAL_LOGITS, '--post-logits', '/kaggle/temp/prefix-votes.npz', '--pb115-dir', PB115_DIR, "
             "'--train-csv', os.path.join(DATA, 'train.csv'), '--hybrid-alpha', ")
OLD1 = _CMD_HEAD + "'0.50', '--max-cover', '0.40',   # ours (this notebook): alpha 0.50 (was 0.35); the ramp adds 0.10 at the tail"
NEW1 = _CMD_HEAD + ("'0.55', '--max-cover', '0.40',   # v21-H72 (R85): GLM share 0.55, IceFire v4 Ember / areebbb V66 public 0.735 "
                    "setting (was 0.50); the ramp adds 0.10 at the tail")
OLD2 = "CLM_ENABLED, CLM_W, CLM_MAX_CHANGED, CLM_BS = True, 0.5, 0.25, 8"
NEW2 = ["CLM_ENABLED, CLM_W, CLM_MAX_CHANGED, CLM_BS = True, 0.6, 0.25, 8  # v21-H72 (R85): class-LM weight 0.6, IceFire v4 Ember / areebbb V66 (was 0.5)",
        "STYLE_SCALE = 0.5  # v21-H72: the GPT style model keeps the scale it was scored with (it read CLM_W = 0.5), as in areebbb V66"]
OLD3 = "        _styled = style_decisions(_q.text.to_numpy()[_ix], _full_score4, _new, CLM_GPT4, CLM_W, STYLE_FILE)"
NEW3 = "        _styled = style_decisions(_q.text.to_numpy()[_ix], _full_score4, _new, CLM_GPT4, STYLE_SCALE, STYLE_FILE)"
REPL = [([OLD1], [NEW1]), ([OLD2], NEW2), ([OLD3], [NEW3])]
ok = True


def check(name, cond, info=""):
    global ok; ok &= bool(cond); print(("PASS " if cond else "FAIL ") + name + (f"  [{info}]" if info else ""), flush=True)


sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
txt = lambda c: "".join(c["source"])


def code_only(line):
    """주석 뺀 코드 토큰(공백 무시) — 줄 하나. 혼자 토큰화되지 않는 줄은 None."""
    toks = []
    try:
        for t in tokenize.generate_tokens(io.StringIO(line.strip() + "\n").readline):
            if t.type in (tokenize.COMMENT, tokenize.NL, tokenize.NEWLINE, tokenize.INDENT, tokenize.DEDENT, tokenize.ENDMARKER): continue
            toks.append(t.string)
    except (tokenize.TokenError, SyntaxError):
        return None
    return toks


def to_source(s):
    """ipynb source 리스트: '\n'에서만 자름(splitlines는 \u2028 · \x0c에서도 잘라 바이트가 달라짐)."""
    parts = s.split("\n")
    return [p + "\n" for p in parts[:-1]] + ([parts[-1]] if parts[-1] else [])


def nb_lines(nb):
    return [(i, k, l) for i, c in enumerate(nb["cells"]) if c["cell_type"] == "code" for k, l in enumerate(txt(c).split("\n"))]


def py_body(src):
    """compile할 몸: %%writefile 셀은 .py일 때 몸만, 그 밖 매직 · ! 줄은 pass로."""
    if src.lstrip().startswith("%%"):
        head, _, body = src.partition("\n")
        return body if head.split()[0] == "%%writefile" and head.split()[-1].endswith(".py") else None
    return "\n".join(("pass" if l.lstrip().startswith(("!", "%")) else l) for l in src.split("\n"))


def compiles(src):
    b = py_body(src)
    if b is None: return None
    try: compile(b, "cell", "exec"); return True
    except SyntaxError: return False


class _Fake(str):
    def __truediv__(self, o): return _Fake(f"{self}/{o}")
    def __getattr__(self, k): return _Fake(f"{self}.{k}")
    def __call__(self, *a, **k): return _Fake(f"{self}(" + ",".join(map(str, a)) + ")")


class _NS(dict):
    def __missing__(self, k): return _Fake(f"<{k}>")


def stage_args(nb, tmp):
    """노트북의 prefix_variant_stage.py(v1_stage.py로 복사됨)를 scratch에 쓰고, V1 셀의 실제 _cmd 리스트로 argparse."""
    st = [txt(c) for c in nb["cells"] if txt(c).startswith("%%writefile /kaggle/working/prefix_variant_stage.py")]
    assert len(st) == 1
    p = Path(tmp) / f"pvs_{hashlib.md5(st[0].encode()).hexdigest()[:8]}.py"; p.write_text(st[0].split("\n", 1)[1])
    spec = importlib.util.spec_from_file_location(p.stem, p); mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
    v1 = [txt(c) for c in nb["cells"] if "_cmd = [sys.executable, str(V1_DIR / 'v1_stage.py')" in txt(c)]
    assert len(v1) == 1
    node = next(n for n in ast.walk(ast.parse(v1[0])) if isinstance(n, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "_cmd" for t in n.targets))
    from types import SimpleNamespace as _SN
    ns = _NS(sys=_SN(executable="python"), str=str, repr=repr, os=_SN(path=_SN(join=lambda *a: "/".join(map(str, a)))),
             _deadline=1.0e9, V1_SEQ_BATCH=8, V1_UBATCH_DIV=1); exec(compile(ast.Module(body=[node], type_ignores=[]), "v1cell", "exec"), {}, ns)
    cmd = [str(x) for x in ns["_cmd"]][2:]

    class _Got(Exception): pass
    import argparse as _ap
    orig = _ap.ArgumentParser.parse_args
    def grab(self, args=None, namespace=None): raise _Got(orig(self, cmd))
    _ap.ArgumentParser.parse_args = grab
    try: mod.main()
    except _Got as g: return mod, vars(g.args[0])
    finally: _ap.ArgumentParser.parse_args = orig
    raise RuntimeError("main() did not parse")


def patch_one(base_dir, name, write, tmp):
    base_dir = Path(base_dir); nbs = sorted(base_dir.glob("*.ipynb")); tag = name or base_dir.name
    check(f"{tag}: one ipynb in base dir", len(nbs) == 1, [p.name for p in nbs]); src = nbs[0]
    bsha = sha(src); print(f"{tag}: base {src.relative_to(ROOT)} sha256 {bsha}", flush=True)
    raw = src.read_text(encoding="utf-8"); nb = json.loads(raw)
    check(f"{tag}: base file = json.dumps(indent=1, ensure_ascii=False) + newline (byte diff valid)", json.dumps(nb, ensure_ascii=False, indent=1) + "\n" == raw)
    L = nb_lines(nb)
    where = {}
    for old, _ in REPL:
        hits = [(i, k) for i, k, l in L if l == old[0]]
        check(f"{tag}: old line occurs exactly once: {old[0].strip()[:60]}…", len(hits) == 1, hits); where[old[0]] = hits[0] if hits else None
    check(f"{tag}: style_decisions called once, CLM_W in 4 decision lines", sum("style_decisions(" in l and "def " not in l for _, _, l in L) == 1
          and sum(bool(re.search(r"\bCLM_W\b", l)) for _, _, l in L) == 5)
    if not all(where.values()): return None
    out = json.loads(json.dumps(nb))
    for old, new in sorted(REPL, key=lambda r: where[r[0][0]], reverse=True):  # 아래 줄부터(넣은 줄이 위치를 밀지 않게)
        i, k = where[old[0]]; lines = txt(out["cells"][i]).split("\n"); assert lines[k] == old[0]
        lines[k:k + 1] = new; new_s = "\n".join(lines); out["cells"][i]["source"] = new_s if isinstance(nb["cells"][i]["source"], str) else to_source(new_s)
    ch = [i for i, (a, b) in enumerate(zip(nb["cells"], out["cells"])) if a != b]
    exp = sorted({where[o[0]][0] for o, _ in REPL})
    check(f"{tag}: only cells {exp} changed; cell count · nb metadata · cell metadata/outputs same", ch == exp and len(out["cells"]) == len(nb["cells"])
          and out["metadata"] == nb["metadata"] and all({k: v for k, v in a.items() if k != "source"} == {k: v for k, v in b.items() if k != "source"}
                                                         for a, b in zip(nb["cells"], out["cells"])), ch)
    rem, add = [], []
    for i in ch:
        sm = difflib.SequenceMatcher(None, txt(nb["cells"][i]).split("\n"), txt(out["cells"][i]).split("\n"), autojunk=False)
        for t, a1, a2, b1, b2 in sm.get_opcodes():
            if t != "equal": rem += txt(nb["cells"][i]).split("\n")[a1:a2]; add += txt(out["cells"][i]).split("\n")[b1:b2]
    check(f"{tag}: changed lines in cells = 3 old → 4 new (exactly the patch)", sorted(rem) == sorted(o[0] for o, _ in REPL) and sorted(add) == sorted(sum((n for _, n in REPL), [])),
          f"-{len(rem)} +{len(add)}")
    c1, c2a, c2b, c3 = code_only(OLD1), code_only(NEW2[0]), code_only(NEW2[1]), code_only(OLD3)
    d1 = [(a, b) for a, b in zip(c1, code_only(NEW1)) if a != b]; d2 = [(a, b) for a, b in zip(code_only(OLD2), c2a) if a != b]
    d3 = [(a, b) for a, b in zip(c3, code_only(NEW3)) if a != b]
    check(f"{tag}: code (comments stripped) differs only in constant tokens", len(c1) == len(code_only(NEW1)) and d1 == [("'0.50'", "'0.55'")]
          and len(code_only(OLD2)) == len(c2a) and d2 == [("0.5", "0.6")] and c2b == ["STYLE_SCALE", "=", "0.5"] and d3 == [("CLM_W", "STYLE_SCALE")], (d1, d2, d3))
    # 파일 바이트 diff
    new_raw = json.dumps(out, ensure_ascii=False, indent=1) + "\n"
    fd = [l for l in difflib.unified_diff(raw.split("\n"), new_raw.split("\n"), lineterm="", n=0) if l[:1] in "+-" and l[:3] not in ("+++", "---")]
    # source가 문자열 한 줄인 셀이면 JSON 파일에서 셀 하나 = 한 줄 → 바뀐 파일 줄 = 바뀐 셀 수, 디코드한 줄들의 차 = 패치 줄
    def dec(l):
        x = l[1:].strip().rstrip(",")
        try: return json.loads("{" + x + "}")
        except json.JSONDecodeError: return json.loads(x)
    fm, fp = [l for l in fd if l[0] == "-"], [l for l in fd if l[0] == "+"]
    def _lines(ls):
        out_ = []
        for l in ls:
            v = dec(l); v = v.get("source", v) if isinstance(v, dict) else v; out_ += (v if isinstance(v, list) else [v])
        return "".join(out_).split("\n")
    a_, b_ = _lines(fm), _lines(fp)
    sm_ = difflib.SequenceMatcher(None, a_, b_, autojunk=False); rm_ = []; ad_ = []
    for t, a1, a2, b1, b2 in sm_.get_opcodes():
        if t != "equal": rm_ += a_[a1:a2]; ad_ += b_[b1:b2]
    check(f"{tag}: file byte diff — only the JSON lines of the changed cells differ, and inside them only the 3 → 4 patch lines",
          len(fm) == len(fp) == len(ch) and sorted(rm_) == sorted(o[0] for o, _ in REPL) and sorted(ad_) == sorted(sum((n for _, n in REPL), [])), dict(file_lines=f"-{len(fm)} +{len(fp)}", inner=f"-{len(rm_)} +{len(ad_)}"))
    # 출처 대조
    v46 = {l for _, _, l in nb_lines(json.load(open(V46)))}
    check(f"{tag}: old lines present in V46 (lightningv08 original)", all(o[0] in v46 for o, _ in REPL))
    for pn, (pp, psha) in PUB.items():
        if not pp.exists(): print(f"SKIP {tag}: {pn} copy not on disk"); continue
        check(f"{tag}: {pn} copy sha pinned", sha(pp) == psha)
        pl = [l for _, _, l in nb_lines(json.load(open(pp)))]
        mine = [code_only(x) for x in [NEW1] + NEW2 + [NEW3]]
        found = [any(code_only(l) == m for l in pl if l.strip()) for m in mine]
        check(f"{tag}: new lines' code == {pn} (areebbb V66 copy) lines", all(found), found)
    # R80 CPU
    cb, cn = [compiles(txt(c)) for c in nb["cells"] if c["cell_type"] == "code"], [compiles(txt(c)) for c in out["cells"] if c["cell_type"] == "code"]
    check(f"{tag}: R80 compile — every code cell same compile result as base, patched cells compile", cb == cn and all(cn[j] for j in range(len(cn)) if cn[j] is not None and
          [c for c in out["cells"] if c["cell_type"] == "code"][j] in [out["cells"][i] for i in ch]), dict(ok=sum(x is True for x in cn), bad=sum(x is False for x in cn), skip=sum(x is None for x in cn)))
    clm = txt(out["cells"][where[OLD2][0]]); tree = ast.parse(clm)
    asg = [n for n in tree.body if isinstance(n, ast.Assign) and any(isinstance(t, (ast.Name, ast.Tuple)) and ("STYLE_SCALE" in ast.dump(t) or "CLM_W" in ast.dump(t)) for t in n.targets)]
    ns = {}; exec(compile(ast.Module(body=asg, type_ignores=[]), "clm", "exec"), {}, ns)
    check(f"{tag}: R80 constants exec — CLM_W 0.6, STYLE_SCALE 0.5, CLM_ENABLED True, MAX_CHANGED 0.25, BS 8", (ns.get("CLM_W"), ns.get("STYLE_SCALE"), ns.get("CLM_ENABLED"),
          ns.get("CLM_MAX_CHANGED"), ns.get("CLM_BS")) == (0.6, 0.5, True, 0.25, 8), ns)
    use = [n.lineno for n in ast.walk(tree) if isinstance(n, ast.Name) and n.id == "STYLE_SCALE" and isinstance(n.ctx, ast.Load)]
    dfn = [n.lineno for n in tree.body if isinstance(n, ast.Assign) and "STYLE_SCALE" in ast.dump(n.targets[0])]
    check(f"{tag}: R80 STYLE_SCALE defined once at top level before its one use", len(dfn) == 1 and len(use) == 1 and dfn[0] < use[0], (dfn, use))
    modb, ab = stage_args(nb, tmp); modn, an = stage_args(out, tmp)
    dk = {k: (ab[k], an[k]) for k in ab if ab[k] != an[k]}
    check(f"{tag}: R80 argparse on real _cmd — hybrid_alpha 0.50 → 0.55, every other arg same (max_cover 0.40)", dk == {"hybrid_alpha": (0.5, 0.55)} and an["max_cover"] == 0.40, dk)
    rs = np.random.RandomState(0); labs = list(range(18)); zl = rs.randn(64, 18); ll = rs.randn(64, 18); m3 = rs.randn(64, 18)
    dn, info = modn.compute_hybrid_delta(zl, ll, labs, 1.3, 1.5, hybrid_alpha=an["hybrid_alpha"], marg_w=an["marg_w"], marg_href=an["marg_href"], ll_m3_override=m3)
    db, _ = modb.compute_hybrid_delta(zl, ll, labs, 1.3, 1.5, hybrid_alpha=ab["hybrid_alpha"], marg_w=ab["marg_w"], marg_href=ab["marg_href"], ll_m3_override=m3)
    want = 0.45 * info["w18"] * ll + 0.55 * info["w3"] * m3
    check(f"{tag}: R80 compute_hybrid_delta — 0.55 enters as (1-α)·w18·ll + α·w3·m3, differs from base, ramp max α+0.10 = 0.65 ≤ 1",
          np.allclose(dn, want) and not np.allclose(dn, db) and info["hybrid_alpha"] == 0.55 and an["hybrid_alpha"] + 0.10 <= 1.0, dict(maxdiff_vs_base=float(np.abs(dn - db).max())))
    rec = dict(base=str(src.relative_to(ROOT)), base_sha=bsha, changed_cells=ch, patch=dict(hybrid_alpha=[0.50, 0.55], CLM_W=[0.5, 0.6], STYLE_SCALE=0.5))
    if not write: return rec
    meta0 = json.loads((base_dir / "kernel-metadata.json").read_text())
    dst = HERE / f"kernel_{name}"; dst.mkdir(exist_ok=True); slug = f"ntl-v21-h72-{name}"
    (dst / f"{slug}.ipynb").write_text(new_raw, encoding="utf-8")
    meta = dict(meta0, id=f"blkbeansoymilk/{slug}", title=slug, code_file=f"{slug}.ipynb")
    (dst / "kernel-metadata.json").write_text(json.dumps(meta, indent=2) + "\n")
    dk = [k for k in meta if meta[k] != meta0.get(k)]
    check(f"{name}: metadata vs base only id · title · code_file (same dataset/model/kernel sources); private, T4, no internet", sorted(dk) == ["code_file", "id", "title"]
          and meta["is_private"] and meta["machine_shape"] == "NvidiaTeslaT4" and not meta["enable_internet"], dk)
    check(f"{name}: written ipynb round-trips (bytes == built)", (dst / f"{slug}.ipynb").read_text(encoding="utf-8") == new_raw)
    rec.update(ipynb_sha256=sha(dst / f"{slug}.ipynb"), slug=f"blkbeansoymilk/{slug}")
    json.dump(rec, open(dst / "make_record.json", "w"), indent=1)
    bname = f"{base_dir.name}(base sha {bsha[:8]})"
    req = dict(requester_name="T1 v21-H72", requester_dispatch=DISPATCH, kind="kaggle_kernel",
               title=f"v21-H72 {name} (R85 순위용): {bname} + 0.735 공개 프리셋(GLM 몫 0.55 · CLM_W 0.6 · STYLE_SCALE 0.5), 그 밖 바이트 · 입력 같음. "
                     f"FAST_COMMIT 짧은 경로, T4×2(1 GPU 불가: GSQ 셀 SM ≥ 7.5 assert, 재채점이 커밋 가속기). push · 제출은 S1",
               job_id=f"v21_h72_{name}", kernel_dir=str(dst.relative_to(ROOT)), download_dir=f"out/v21/H72/kernel_out_{name}",
               outputs=[f"out/v21/H72/kernel_out_{name}/submission.parquet", f"out/v21/H72/kernel_out_{name}/variant-proof.json"],
               done_marker="rows: [245586] (v20 = 245,586)", fail_marker="H3 FAIL", timeout_h=4.0)
    sub = dict(title=f"v21-H72 {name} 제출 (S1 결정 때만 — 결정 나무 '07:30 KST까지 LB 안 옴' 줄 또는 12-14 칸, R85 순위용): 커널 {slug} v1, {bname} + 0.735 프리셋",
               requester_name="S1", requester_dispatch="ctx_e33261833b1a", kind="kaggle_submit", job_id=f"v21_h72_{name}_submit", s1_decision=True,
               competition="name-that-llm", kernel=f"blkbeansoymilk/{slug}", kernel_version=1, file="submission.parquet",
               message=f"v21-H72 {name}: {base_dir.name} + public 0.735 preset (IceFire v4 Ember / areebbb V66: GLM share 0.55, class-LM weight 0.6, style scale 0.5)")
    (HERE / "req").mkdir(exist_ok=True)
    (HERE / f"req/{name}.json").write_text(json.dumps(req, ensure_ascii=False, indent=2) + "\n")
    (HERE / f"req/submit_{name}.json").write_text(json.dumps(sub, ensure_ascii=False, indent=2) + "\n")
    sys.path.insert(0, str(ROOT / "tools/exp_queue")); import expq
    errs = [e for f in (f"{name}.json", f"submit_{name}.json") for e in expq.validate(json.loads((HERE / "req" / f).read_text()), expq.Config(repo_root=str(ROOT)))[0]]
    check(f"{name}: expq.validate 0 errors (2 files)", not errs, errs)
    print(name, "ipynb sha", rec["ipynb_sha256"], flush=True)
    return rec


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--base", action="append", required=True); ap.add_argument("--name", action="append", default=[])
    ap.add_argument("--check-only", action="store_true"); a = ap.parse_args()
    assert a.check_only or len(a.name) == len(a.base), "--name per --base (or --check-only)"
    with tempfile.TemporaryDirectory() as tmp:
        recs = {b: patch_one(ROOT / b if not Path(b).is_absolute() else b, (a.name[j] if a.name else None), not a.check_only, tmp) for j, b in enumerate(a.base)}
    print(json.dumps(recs, indent=1, default=str))
    print("== MAKE H72 PASS ==" if ok else "== MAKE H72 FAIL =="); sys.exit(0 if ok else 1)
