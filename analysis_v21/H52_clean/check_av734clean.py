"""v21-H52 check (design.md 3장 N · M · L · C · W · S · R): kernel_Av734clean vs kernel_Av734p20. PASS 아니면 끝내지 않음.

Use: .venv/bin/python -I analysis_v21/H52_clean/check_av734clean.py   (log: logs/check_av734clean.log)
"""
import ast
import difflib
import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import make_av734clean as mb  # noqa: E402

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
kd = HERE / "kernel_Av734clean"
md, nb_d = load(kd)
rec = json.loads((kd / "make_record.json").read_text(encoding="utf-8"))
cb, cd = nb_b["cells"], nb_d["cells"]
src = mb.src_of


def line_diff(a, b):
    sm = difflib.SequenceMatcher(None, a.splitlines(), b.splitlines(), autojunk=False)
    rem, add = [], []
    for op, i1, i2, j1, j2 in sm.get_opcodes():
        if op != "equal":
            rem += a.splitlines()[i1:i2]; add += b.splitlines()[j1:j2]
    return rem, add


# ---- N ----
check("N1 셀 수 같음", len(cd) == len(cb), f"{len(cb)} -> {len(cd)}")
diffs = [i for i, (a, b) in enumerate(zip(cb, cd)) if json.dumps(a, sort_keys=True) != json.dumps(b, sort_keys=True)]
check("N2 바뀐 셀 = {3, 6, 7, 9, 27}", diffs == [3, 6, 7, 9, 27], diffs)
check("N3 셀 종류 같음, 출력 · 셀 metadata 같음", all(x["cell_type"] == y["cell_type"] and x.get("outputs") == y.get("outputs")
                                               and x.get("metadata") == y.get("metadata") for x, y in zip(cb, cd)))
for i in (3, 7):
    rem, add = line_diff(src(cb[i]), src(cd[i]))
    vb = ast.literal_eval(rem[0].split("=", 1)[1].strip()) if len(rem) == 1 else None
    va = ast.literal_eval(add[0].split("=", 1)[1].strip()) if len(add) == 1 else None
    check(f"N4 셀 {i}: _SLUGS 한 줄만, 정확히 6개 빠짐 · 순서 그대로", vb is not None and va == [v for v in vb if v not in mb.NAMES]
          and len(vb) - len(va) == 6 and rem[0].split("=")[0] == add[0].split("=")[0], (len(vb or []), len(va or [])))
rem, add = line_diff(src(cb[6]), src(cd[6]))
check("N5 셀 6: 빠진 줄 = 이름 6줄, 더한 줄 0", add == [] and sorted(x.strip().rstrip(",").strip('"') for x in rem) == sorted(mb.NAMES), rem)
try:
    t6 = ast.parse(src(cd[6]))
    sl6 = [ast.literal_eval(n.value) for n in ast.walk(t6) if isinstance(n, ast.Assign) and getattr(n.targets[0], "id", "") == "_SLUGS"]
    sl6b = [ast.literal_eval(n.value) for n in ast.walk(ast.parse(src(cb[6]))) if isinstance(n, ast.Assign) and getattr(n.targets[0], "id", "") == "_SLUGS"]
    check("N5b 셀 6 _SLUGS = 기준 − 6개", sl6 == [[v for v in sl6b[0] if v not in mb.NAMES]], (len(sl6b[0]), len(sl6[0])))
except SyntaxError as e:
    check("N5b 셀 6 parse", False, e)
rem, add = line_diff(src(cb[9]), src(cd[9]))
check("N6 셀 9: 빠진 줄 = OQ1 · OQ4 두 줄 + 'if wheels:' 자리, 더한 줄 = OQ None 두 줄 + wheel 두 경로 블록",
      sorted(rem) == sorted(mb.OQ_OLD.splitlines()) and add == mb.OQ_NEW.splitlines() + mb.WHL_NEW.splitlines()[1:-1]
      or (sorted(rem) == sorted(mb.OQ_OLD.splitlines()) and sorted(add) == sorted(mb.OQ_NEW.splitlines() + mb.WHL_NEW.splitlines()[1:-1])),
      (rem, add))
rem, add = line_diff(src(cb[27]), src(cd[27]))
check("N7 셀 27: 한 줄만, n14b_clean adapters · weights만", len(rem) == len(add) == 1 and rem[0].replace(mb.N14_OLD, mb.N14_NEW) == add[0], (rem, add))
pool = lambda cells: [i for i, c in enumerate(cells) if "245586" in src(c) or "245,586" in src(c)]
check("N8 pool 판 20 assert 셀 그대로", pool(cd) == pool(cb) and len(pool(cb)) >= 1 and all(src(cd[i]) == src(cb[i]) for i in pool(cb)), pool(cd))
check("N9 바탕 노트북 sha = 제출한 Av734p20(ce234b4f…)", rec["base_ipynb_sha256"].startswith("ce234b4f"), rec["base_ipynb_sha256"][:12])

# ---- M ----
keys = sorted(k for k in set(mb_meta) | set(md) if mb_meta.get(k) != md.get(k))
check("M1 메타 차이 = id · title · code_file · dataset_sources", set(keys) == {"id", "title", "code_file", "dataset_sources"}, keys)
check("M2 dataset_sources = 기준 − 6개(순서 그대로)", md["dataset_sources"] == [d for d in mb_meta["dataset_sources"] if d not in mb.REMOVED]
      and len(mb_meta["dataset_sources"]) - len(md["dataset_sources"]) == 6, (len(mb_meta["dataset_sources"]), len(md["dataset_sources"])))
check("M3 kernel_sources · model_sources · competition 같음", all(md[k] == mb_meta[k] for k in ("kernel_sources", "model_sources", "competition_sources")))
check("M4 비공개 · 인터넷 끔 · GPU T4 · docker_image 없음", md.get("is_private") is True and md.get("enable_internet") is False
      and md.get("enable_gpu") is True and md.get("machine_shape") == "NvidiaTeslaT4" and "docker_image" not in md)
check("M5 ipynb metadata.kaggle = 손 노트북 5키", nb_d["metadata"]["kaggle"] == mb.KAGGLE_META, nb_d["metadata"]["kaggle"])
check("M6 ipynb metadata 나머지 같음", {k: v for k, v in nb_d["metadata"].items() if k != "kaggle"} == {k: v for k, v in nb_b["metadata"].items() if k != "kaggle"})
check("M7 폴더 노트북 하나 · id 슬러그", [p.name for p in kd.glob("*.ipynb")] == [md["code_file"]] and md["id"] == f"{mb.OWNER}/{mb.SLUG}")

# ---- L: 뺀 이름이 남은 곳 ----
left = {}
for i, c in enumerate(cd):
    s = src(c)
    for n in mb.NAMES:
        if re.search(r'(?<![\w-])' + re.escape(n) + r'(?![\w-])', s):
            left.setdefault(i, set()).add(n)
meta_txt = json.dumps(md)
check("L1 kernel-metadata에 뺀 슬러그 0", not any(r in meta_txt for r in mb.REMOVED))
check("L2 실행 경로 셀 3 · 6 · 7 · 27에 뺀 이름 0", not any(i in left for i in (3, 6, 7, 27)), {i: sorted(v) for i, v in left.items() if i in (3, 6, 7, 27)})
ok_cells = {}
for i, v in left.items():
    s = src(cd[i])
    kind = cd[i]["cell_type"]
    hits = [l for l in s.splitlines() if any(re.search(r'(?<![\w-])' + re.escape(n) + r'(?![\w-])', l) for n in v)]
    sortkey = all("_m={" in l for l in hits)
    ok_cells[i] = dict(names=sorted(v), kind=kind, only_sortkey_dict=sortkey, comp_stack=src(cd[i]).startswith("%%writefile comp_stack.py"),
                       oq=[l.strip()[:90] for l in hits if not "_m={" in l])
print("L3 남은 곳:", json.dumps(ok_cells, ensure_ascii=False))
check("L3 남은 곳 = glob 정렬 키 dict(셀 9 · 25 · 31) · 셀 9 OQ None 주석 · 마크다운 감사 글뿐",
      all(v["kind"] == "markdown" or v["only_sortkey_dict"] or (i == 9 and all("OQ" in x or "nlm-offline-wheels" in x for x in v["oq"]))
          for i, v in ok_cells.items()), sorted(ok_cells))
s26 = src(cd[26]); runs_comp = [i for i, c in enumerate(cd) if "comp_stack.py" in src(c) and not src(c).startswith("%%writefile")]
check("L4 comp_stack.py(qwen35 tokattn) 실행 안 함: COMP_SEC 0.0 · --comp_w 0.0 · 부르는 셀 0", "COMP_SEC = 0.0" in s26
      and "'--comp_w', '0.0'" in src(cd[27]) and runs_comp == [], runs_comp)

# ---- C ----
bad = []
for i, c in enumerate(cd):
    if c["cell_type"] != "code":
        continue
    s = src(c)
    body = s.split("\n", 1)[1] if s.startswith("%%writefile") else "\n".join(l for l in s.splitlines() if not l.lstrip().startswith(("%", "!")))
    try:
        compile(body, f"cell{i}", "exec")
    except SyntaxError as e:
        bad.append((i, str(e)[:80]))
check("C1 모든 코드 셀 compile(매직 뺌, %%writefile 본문 포함)", bad == [], bad)

# ---- S: 셀 9 · 27 ast ----
t9 = ast.parse(src(cd[9]))
oq = {n.targets[0].id: n.value for n in ast.walk(t9) if isinstance(n, ast.Assign) and isinstance(n.targets[0], ast.Name) and n.targets[0].id in ("OQ1", "OQ4")}
check("S1 셀 9 OQ1 · OQ4 = None 상수", all(isinstance(v, ast.Constant) and v.value is None for v in oq.values()) and set(oq) == {"OQ1", "OQ4"})
t27 = ast.parse(src(cd[27]))
names27 = {n.id for n in ast.walk(t27) if isinstance(n, ast.Name)}
check("S2 셀 27에 OQ4 · OQ1 참조 0", not ({"OQ4", "OQ1"} & names27))
mods = [n for n in ast.walk(t27) if isinstance(n, ast.Assign) and getattr(n.targets[0], "id", "") == "MODELS"][0].value
specs = {}
for e in mods.elts:
    dd = {k.value: v for k, v in zip(e.keys, e.values)}
    specs[dd["name"].value] = dd
n14 = specs["n14b_clean"]
check("S3 n14b_clean adapters = [N14B], adapter_weights = [1.0], w 2.5, twin 0.35",
      [x.id for x in n14["adapters"].elts] == ["N14B"] and [x.value for x in n14["adapter_weights"].elts] == [1.0]
      and n14["w"].value == 2.5 and n14["twin"].value == 0.35)
mods_b = [n for n in ast.walk(ast.parse(src(cb[27]))) if isinstance(n, ast.Assign) and getattr(n.targets[0], "id", "") == "MODELS"][0].value
same_other = all(ast.dump(x) == ast.dump(y) for x, y in zip(mods_b.elts, mods.elts) if {k.value: v for k, v in zip(x.keys, x.values)}["name"].value != "n14b_clean")
check("S4 다른 칸 5개(q14v5 · q8v5 · ll8v5 · q25_14 · deb) 그대로", same_other and len(mods.elts) == len(mods_b.elts) == 6)
oq_uses = [i for i, c in enumerate(cd) if c["cell_type"] == "code" and re.search(r"\bOQ[14]\b", src(c)) and i not in (9,)]
check("S5 셀 9 밖 OQ1 · OQ4 참조 0", oq_uses == [], oq_uses)

# ---- W ----
wl = (HERE / "logs/wheel_sha.log").read_text(encoding="utf-8")
shas = re.findall(r"^([0-9a-f]{64})\s", wl, re.M)
check("W1 두 wheel sha256 같음(55348a9a…)", len(shas) == 2 and len(set(shas)) == 1 and shas[0].startswith("55348a9a"), shas)
w9 = src(cd[9])
check("W2 셀 9 wheel 블록: 한 벌이면 /kaggle/temp/h52-whl/ 복사본을 더해 두 경로", mb.WHL_NEW in w9 and w9.index(mb.WHL_NEW) < w9.index("subprocess.run([sys.executable, '-m', 'pip'"))
g = {}
blk = "import glob, os, shutil\n" + "\n".join(l[4:] for l in mb.WHL_NEW.splitlines() if not l.strip().startswith("if wheels:"))
import tempfile, glob as _g, os as _os, shutil as _sh  # noqa: E401,E402
with tempfile.TemporaryDirectory() as td:
    _os.makedirs(f"{td}/in/datasets/lv/x/qwen38-offline-linux"); open(f"{td}/in/datasets/lv/x/qwen38-offline-linux/bitsandbytes-0.50.2-py3-none-any.whl", "wb").write(b"w")
    b2 = blk.replace("/kaggle/input", f"{td}/in").replace("/kaggle/temp", f"{td}/tmp")
    exec(compile(b2, "whl", "exec"), g)
    check("W3 가짜 트리(한 벌) → 서로 다른 두 경로 · 같은 바이트", len(g["wheels"]) == 2 and g["wheels"][0] != g["wheels"][1]
          and open(g["wheels"][0], "rb").read() == open(g["wheels"][1], "rb").read(), g["wheels"])

# ---- R ----
rd = json.loads((HERE / "req/av734clean.json").read_text(encoding="utf-8"))
check("R1 요청자 = T1 v21-H52 ctx_a85802670a96, kaggle_kernel, timeout 1.0h", rd["requester_dispatch"] == "ctx_a85802670a96"
      and rd["kind"] == "kaggle_kernel" and rd["timeout_h"] == 1.0 and rd["kernel_dir"] == "analysis_v21/H52_clean/kernel_Av734clean")
errs, _ = mb.expq.validate(rd, mb.expq.Config(repo_root=str(ROOT)))
check("R2 expq.validate 오류 0", errs == [], errs)
qd = ROOT / "out/orchestration/queue"
queued = [p for p in qd.rglob("*.json") if "av734clean" in p.read_text(encoding="utf-8", errors="ignore")] if qd.exists() else []
check("R3 expq 대기열에 넣지 않음(push 0)", queued == [], [str(p) for p in queued])

print("== CHECK AV734CLEAN " + ("PASS" if ok else "FAIL") + " ==")
sys.exit(0 if ok else 1)
