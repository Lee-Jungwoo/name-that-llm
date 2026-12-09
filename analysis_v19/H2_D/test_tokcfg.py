"""v19-H2: CPU test of the smoke kernel's config/tokenizer comparison (S1 12-09 request), run on the built notebook's
own cell code with /kaggle/input pointed at a temp folder. Official files: out/v18/H8/kds/small (HF Qwen/Qwen3.8-27B
rev 37561816, tokenizer.json sha256 checked at download).

Use: out/venv_torch/venv/bin/python analysis_v19/H2_D/test_tokcfg.py | tee analysis_v19/H2_D/logs/test_tokcfg.log
"""
import json
import re
import shutil
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
OFF = ROOT / "out/v18/H8/kds/small"
ok = True


def check(name, cond, detail=""):
    global ok
    ok &= bool(cond)
    print(f"{'PASS' if cond else 'FAIL'} {name} {detail}", flush=True)


nb = json.loads(next((HERE / "kernel_Dsmoke").glob("*.ipynb")).read_text())
src = "".join(nb["cells"][-1]["source"])
head = src.split("# === v19-H2 D smoke (ours) ===")[0]            # OFFICIAL_CONFIG, OFFICIAL_CONFIG_MD5
fn = re.search(r"(def _tokcfg\(texts\):.*?\n    return out\n)", src, re.S).group(1)
texts = ["Hello world, this is a test.", "Ünïcödé — “quotes” and ’apostrophes’", "", "def f(x):\n    return x * 2\n", "数字 12345 と日本語"] * 8


def run(td, mutate_cfg=None, mutate_tok=None, with_p1=True):
    inp = Path(td) / "input"
    t = inp / "datasets/takasuh168/qwen38-27b-nf4-name-that-llm/base"
    t.mkdir(parents=True)
    cfg = json.loads((OFF / "config.json").read_text())
    cfg["quantization_config"] = {"load_in_4bit": True, "bnb_4bit_quant_type": "nf4"}
    cfg["torch_dtype"] = "float16"
    cfg["transformers_version"] = "9.9.9"
    if mutate_cfg:
        mutate_cfg(cfg)
    (t / "config.json").write_text(json.dumps(cfg, indent=2))
    tok = json.loads((OFF / "tokenizer.json").read_text())
    if mutate_tok:
        mutate_tok(tok)
    (t / "tokenizer.json").write_text(json.dumps(tok, indent=1))       # different bytes on purpose (re-serialised)
    shutil.copy(OFF / "tokenizer_config.json", t / "tokenizer_config.json")
    if with_p1:
        p = inp / "datasets/blkbeansoymilk/ntl-qwen38-27b-t32-p1"
        p.mkdir(parents=True)
        for f in ("tokenizer.json", "tokenizer_config.json"):
            shutil.copy(OFF / f, p / f)
    g = {}
    exec(head + "import json, os\n" + fn.replace("/kaggle/input", str(inp)), g)
    return g["_tokcfg"](texts)


with tempfile.TemporaryDirectory() as td:
    r = run(td)
    check("같은 내용(바이트 다름, 양자화 키 더함) → same", r["same"] is True and r["config_diff"] == [] and r["ids_same_rows"] == len(texts)
          and r["md5_takasuh"]["tokenizer.json"] != r["md5_official"]["tokenizer.json"], {k: r[k] for k in ("config_diff", "ids_same_rows", "tok_vocab_same", "tok_merges_same")})
with tempfile.TemporaryDirectory() as td:
    r = run(td, mutate_cfg=lambda c: c["text_config"].__setitem__("num_hidden_layers", 32))
    check("config 층 수 다름 → DIFF, 키 이름 나옴", r["same"] is False and r["config_diff"] == ["text_config.num_hidden_layers"], r["config_diff_vals"])


def swap_vocab(tok):
    v = tok["model"]["vocab"]
    a, b = "Hello", "world"
    v[a], v[b] = v[b], v[a]


with tempfile.TemporaryDirectory() as td:
    r = run(td, mutate_tok=swap_vocab)
    check("토크나이저 어휘 두 개 맞바꿈 → DIFF(ids 다름)", r["same"] is False and r["ids_same_rows"] < len(texts) and not r["tok_vocab_same"], r["ids_same_rows"])
with tempfile.TemporaryDirectory() as td:
    r = run(td, with_p1=False)
    check("p1 안 붙음 → same None(UNKNOWN), 예외 없음", r["same"] is None and r["config_diff"] == [], r.get("config_diff"))
print("== TOKCFG TEST " + ("PASS" if ok else "FAIL") + " ==")
sys.exit(0 if ok else 1)
