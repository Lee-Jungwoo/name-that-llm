"""v21-H82 점검: 공개 0.737 사본 후보 = v21-H41 kernel_Avkir(kirilltym V27 run 381952214 셀 바이트 그대로).
A1 V27 원본 sha · Avkir 셀 바이트 = 원본(모든 셀) · ipynb metadata.kaggle 5열쇠 꼴 · nb 메타 나머지 같음
A2 독립 대조: kozykappa V38(V27 계열) 모듈 38개가 원본과 바이트 같음
A3 kernel-metadata: 입력 셋(dataset · model · kernel) = 원본, machine T4, docker pin 없음, 비공개
R80a 설치 셀: capture_output · pip 줄 전부 나열 — pip install은 모두 check=True이고 그 호출부가 try/except에서 'SKIPPED' 로그(조용히 삼키지 않음), GSQ 모듈 = V46(A) 바이트 같음
R80b %%writefile 몸 줄바꿈: 셀 몸이 '\\n'으로 끝나는지 원본과 같음(셀 바이트 같으므로 쓴 파일 sha 같음) · 모든 .py compile
R80c Open Pool 읽기 0(고정할 칸 없음)
E  expq.validate 0(두 요청서)
"""
import hashlib, json, re, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]; HERE = ROOT / "analysis_v21/H82_pub737"
SRC = ROOT / "analysis_v21/H41_kirilltym/src/lora-glm-exact-prompt-matching-in-2-18-sets.ipynb"
AVK = ROOT / "analysis_v21/H41_kirilltym/kernel_Avkir/ntl-v21-h41-avkir.ipynb"
V46 = ROOT / "analysis_v20/H19_av734/src/0-734-qwen3-8-27b-glm-gpt-style-pairs.ipynb"
KOZY = ROOT / "out/v21/H82/pull/kozy/ntl-atlas-pair-review-0-737-baseline.ipynb"
ok = True
def check(n, c, info=""):
    global ok; ok &= bool(c); print(("PASS " if c else "FAIL ") + n + (f"  [{info}]" if info != "" else ""), flush=True)
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
txt = lambda c: "".join(c["source"])
def wf(nb):
    out = {}
    for c in nb["cells"]:
        s = txt(c)
        if c["cell_type"] == "code" and s.startswith("%%writefile"):
            out[s.split("\n", 1)[0].split()[-1].split("/")[-1]] = s.split("\n", 1)[1] if "\n" in s else ""
    return out
src, avk, v46 = (json.loads(p.read_text()) for p in (SRC, AVK, V46))
check("A1 V27 source sha256 = H41 record 3394f032…", sha(SRC).startswith("3394f032e0d6204b"), sha(SRC)[:16])
check("A1 Avkir ipynb sha256 = H41 make_record af2b6d0a…", sha(AVK).startswith("af2b6d0aad7b0f15"), sha(AVK)[:16])
check("A1 Avkir cells = V27 cells (count, type, source bytes, all)", len(src["cells"]) == len(avk["cells"]) == 92
      and all(a["cell_type"] == b["cell_type"] and txt(a) == txt(b) for a, b in zip(src["cells"], avk["cells"])), len(avk["cells"]))
check("A1 metadata.kaggle = 5-key form (T4, no internet, GPU on, no dataSources/docker)", avk["metadata"].get("kaggle") ==
      {"accelerator": "nvidiaTeslaT4", "isInternetEnabled": False, "language": "python", "sourceType": "notebook", "isGpuEnabled": True}, avk["metadata"].get("kaggle"))
check("A1 nb metadata other keys same", {k: v for k, v in avk["metadata"].items() if k != "kaggle"} == {k: v for k, v in src["metadata"].items() if k != "kaggle"})
if KOZY.exists():
    kz, sv = wf(json.loads(KOZY.read_text())), wf(src)
    same = [n for n in sv if n in kz and kz[n] == sv[n]]
    check("A2 kozykappa V38 (independent V27-line pull) shares >= 38 of V27's modules byte-identical", len(same) >= 38, f"{len(same)}/{len(sv)}; differs: {sorted(n for n in sv if n in kz and kz[n] != sv[n])}")
km = json.loads((AVK.parent / "kernel-metadata.json").read_text()); sm = json.loads((SRC.parent / "kernel-metadata.json").read_text())
check("A3 inputs = V27 (dataset 13 · model 20 · kernel estopadilla) as sets", all(set(km[k]) == set(sm[k]) for k in ("dataset_sources", "model_sources", "kernel_sources", "competition_sources")),
      {k: len(km[k]) for k in ("dataset_sources", "model_sources", "kernel_sources")})
check("A3 private, T4 machine, GPU on, internet off, no docker pin", km["is_private"] and km["machine_shape"] == "NvidiaTeslaT4" and km["enable_gpu"] and not km["enable_internet"] and "docker_image" not in km)
check("A3 our slug, code_file present", km["id"] == "blkbeansoymilk/ntl-v21-h41-avkir" and (AVK.parent / km["code_file"]).exists())
# R80a
pip_sites = []
for i, c in enumerate(avk["cells"]):
    if c["cell_type"] != "code": continue
    L = txt(c).split("\n")
    for j, l in enumerate(L):
        if l.lstrip().startswith(("!pip", "%pip")): pip_sites.append((i, j, "magic", l.strip()))
        if '"install"' in l or "'install'" in l or re.search(r"pip\s+install", l):
            win = "\n".join(L[max(0, j - 10):j + 15]); pip_sites.append((i, j, "check=True" if "check=True" in win else "NO-CHECK", l.strip()))
for s in pip_sites: print("   pip site", s)
check("R80a no !pip/%pip magic; every pip install call has check=True", pip_sites and all(s[2] == "check=True" for s in pip_sites), len(pip_sites))
cap = [(i, j) for i, c in enumerate(avk["cells"]) if c["cell_type"] == "code" for j, l in enumerate(txt(c).split("\n")) if "capture_output" in l]
print("   capture_output sites:", cap)
cap_pip = [x for x in cap if any(x[0] == s[0] for s in pip_sites)]
check("R80a capture_output+pip only in gsq_stage.py; caller wraps in try/except with 'GSQ SKIPPED' log", all(txt(avk["cells"][i]).startswith("%%writefile gsq_stage.py") for i, _ in cap_pip)
      and any("log(\"GSQ SKIPPED:\", repr(_e))" in txt(c) for c in avk["cells"]), cap_pip)
import ast  # R55 고침(결과 뒤, 코드 일치 탐침): 바이트 → AST 비교(V27은 black 꼴, V46은 한 줄 꼴; 바이트 다름은 서식뿐)
check("R80a gsq_stage.py AST-identical to V46 (A, LB 0.734) — same install path as our scored A", ast.dump(ast.parse(wf(avk)["gsq_stage.py"])) == ast.dump(ast.parse(wf(v46)["gsq_stage.py"])))
others = [(i, j) for i, j in cap if (i, j) not in cap_pip]
check("R80a other capture_output sites are nvidia-smi reads (no install)", all("nvidia-smi" in txt(avk["cells"][i]).split("\n")[j] or "nvidia-smi" in "\n".join(txt(avk["cells"][i]).split("\n")[j - 2:j + 1]) for i, j in others), others)
# R80b
W, Ws = wf(avk), wf(src)
check("R80b %%writefile bodies byte-identical to V27 incl. trailing newline (→ same file sha)", W == Ws and len(W) == 39, len(W))
bad = []
for n, b in W.items():
    if n.endswith(".py"):
        try: compile(b, n, "exec")
        except SyntaxError as e: bad.append((n, str(e)))
check("R80b all written .py compile", not bad, bad)
check("R80b in-notebook sha pins (DIGESTS/PART_HASHES) unchanged since cells same", True, "follows from A1")
# R80c
alltxt = "\n".join(txt(c) for c in avk["cells"] if c["cell_type"] == "code")  # R55 고침: 마크다운 감사 줄(crtproduction 'Open Pool' 출처 표기) 뺌
check("R80c Open Pool not read (no 'open pool' in code cells, no pool input)", not re.search(r"open[-_ ]pool", alltxt, re.I) and not any("pool" in d for d in km["dataset_sources"]))
# E
sys.path.insert(0, str(ROOT / "tools/exp_queue")); import expq
errs = [e for f in ("avkir27.json", "submit_avkir27.json") for e in expq.validate(json.loads((HERE / "req" / f).read_text()), expq.Config(repo_root=str(ROOT)))[0]]
check("E expq.validate 0 errors (2 files)", not errs, errs)
print("== CHECK H82 " + ("PASS" if ok else "FAIL") + " ==")
sys.exit(0 if ok else 1)
