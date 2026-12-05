"""v15-R6b: 실행 사본이 v12-H4 s43 사본과 seed만 다른지 줄 단위로 봅니다(design 4절). GPU 없이 몇 초.
(가) 같은 도구(make_r6b_run.py)로 만든 seed 43 사본과 seed 45 사본: 다른 줄이 seed·태그·군 이름뿐인지.
(나) v12-H4가 실제로 돌린 Kaggle 사본(kernel_train/ntl-v12h4-lora-seeds.ipynb)과 S45 사본: 학습 노트북에서 온 셀 6개
     (설정, 데이터, fold, 표본 함수, LoRA 함수, LoRA 실행)의 차이가 design 4절 표의 줄뿐인지.
(다) REF43 사본과 S45 사본의 LoRA 함수 셀 차이(REF43의 멈춤 줄, S45의 fold 시작 조건).
사용(저장소 루트): .venv/bin/python analysis_v15/R6b_4b_seed3/diff_check.py <작업 폴더(실행 사본을 만들 곳)>
"""
import difflib, hashlib, json, re, subprocess, sys, textwrap
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
W = Path(sys.argv[1])
W.mkdir(parents=True, exist_ok=True)
NB, H4 = ROOT / "name_that_llm_v12_H4.ipynb", ROOT / "analysis_v12/H4_lora_seed_avg/kernel_train/ntl-v12h4-lora-seeds.ipynb"
ok = True


def check(name, cond, detail=""):
    global ok
    ok &= bool(cond)
    print(f"{'PASS' if cond else 'FAIL'} {name} {detail}", flush=True)


def code(p):
    return ["".join(c["source"]) for c in json.load(open(p, encoding="utf-8"))["cells"] if c["cell_type"] == "code"]


def diff(a, b):
    return [l for l in difflib.unified_diff(a.splitlines(), b.splitlines(), lineterm="", n=0) if not l.startswith(("---", "+++", "@@"))]


def md5(p):
    return hashlib.md5(open(p, "rb").read()).hexdigest()


for g in ("S45", "S43", "REF43"):
    subprocess.run([sys.executable, str(ROOT / "analysis_v15/R6b_4b_seed3/make_r6b_run.py"), str(NB), str(W / f"v15r6b_{g}.ipynb"), g],
                   check=True, capture_output=True)
print("md5 | 학습 노트북", md5(NB), "| v12-H4 Kaggle 사본", md5(H4), "| S45", md5(W / "v15r6b_S45.ipynb"), "| REF43", md5(W / "v15r6b_REF43.ipynb"),
      "| (비교용) S43", md5(W / "v15r6b_S43.ipynb"))
s45, s43, ref, h4 = code(W / "v15r6b_S45.ipynb"), code(W / "v15r6b_S43.ipynb"), code(W / "v15r6b_REF43.ipynb"), code(H4)

print("\n== (가) 같은 도구의 seed 43 사본 ↔ seed 45 사본 ==")
d = [l for x, y in zip(s43, s45) for l in diff(x, y)]
for l in d:
    print("  " + l[:230])
strip = lambda s: re.sub(r"S4[35]|s4[35]|\b4[35]\b", "#", s)
left = [l for x, y in zip(s43, s45) for l in diff(strip(x), strip(y))]
seed_lines = [l for l in d if l.startswith("+") and "lora_stage2_seed" in l]
check("(가) 셀 수 같음, 다른 줄은 seed·태그·군 이름뿐", len(s43) == len(s45) and not left, f"| 다른 줄 {len(d)}개(짝 {len(d) // 2}), 그 가운데 lora_stage2_seed 줄 {len(seed_lines)}개")

print("\n== (나) v12-H4 Kaggle 사본(s43) ↔ S45 사본: 학습 노트북에서 온 셀 ==")
KEYS = [("설정(CFG)", "import gc, glob"), ("데이터", "COMP = locate_competition_dir()"), ("fold", "cv_folds = list("),
        ("표본 함수", "FUNCTION_WORDS = set("), ("LoRA 함수", "import torch"), ("LoRA 실행", "holdout_idx = cv_folds[0][1]")]


def pick(cells, key, mine):
    if key.startswith("holdout_idx"):
        if mine:  # try로 감싼 셀: 머리 주석과 try 줄을 떼고 except 앞까지를 내어 씀
            s = next(c for c in cells if c.startswith("# 실행 사본 전용(v15-R6b): 실패·멈춤 표시"))
            return textwrap.dedent(s[s.index("try:\n") + 5:s.index("except BaseException as _e:")])
        s = next(c for c in cells if c.startswith(key))  # H4: 첫 시드(43)의 실행 셀. 뒤에 붙인 끝 표시 줄은 뗌
        return s[:s.index("\n_z = np.load(WORK_DIR / LORA_OOF_FILE)")] + "\n"
    return next(c for c in cells if c.startswith(key))


EXPECT = {"설정(CFG)": 0, "데이터": 0, "fold": 0, "표본 함수": 0, "LoRA 함수": 5, "LoRA 실행": 2}
for name, key in KEYS:
    a, b = pick(h4, key, False), pick(s45, key, True)
    d = diff(a.rstrip("\n"), b.rstrip("\n"))
    check(f"(나) {name} 셀: 다른 줄 {len(d)}개 (기대 {EXPECT[name]}개)", len(d) == EXPECT[name])
    for l in d:
        print("  " + l[:230])
lf_h4, lf_45 = pick(h4, "import torch", False), pick(s45, "import torch", True)
fn = lambda s, n: s[s.index(f"def {n}("):s.index("\n\n\n", s.index(f"def {n}("))]
for n in ("train_stage", "make_batches", "build_classifier", "predict_logits", "tokenize_all", "collate", "add_lora", "load_lora", "trainable_state", "batch_order_hash"):
    check(f"(나) 함수 {n}: 글자까지 같음", fn(lf_h4, n) == fn(lf_45, n))
check("(나) 클래스 LoRALinear·StyleClassifier: 글자까지 같음",
      lf_h4[lf_h4.index("class LoRALinear"):lf_h4.index("def build_classifier")] == lf_45[lf_45.index("class LoRALinear"):lf_45.index("def build_classifier")])
d = diff(fn(lf_h4, "cv_after_stage1"), fn(lf_45, "cv_after_stage1"))
check("(나) cv_after_stage1: 더한 줄 5개뿐(fold 시작 조건), 뺀 줄 없음", len(d) == 5 and all(l.startswith("+") for l in d))
# NTL_CFG: H4 사본 첫 셀의 값과 이 사본 첫 셀의 값
c_h4 = json.loads(re.search(r'os\.environ\["NTL_CFG"\] = \'(.*)\'', h4[0]).group(1))
c_45 = eval(re.search(r"_CFGX = (\{.*\})", s45[0]).group(1))  # 도구가 repr로 쓴 dict
dk = {k: (c_h4.get(k, "(없음: 기본 'full')" if k == "lora_test" else None), c_45.get(k)) for k in sorted(set(c_h4) | set(c_45)) if c_h4.get(k) != c_45.get(k)}
print("  NTL_CFG | H4 사본:", c_h4, "\n          | S45 사본:", c_45)
check("(나) NTL_CFG 차이 = lora_stage2_seed, lora_file_tag, lora_test 셋", sorted(dk) == ["lora_file_tag", "lora_stage2_seed", "lora_test"], f"| {dk}")
check("(나) H4 사본의 시드 셀은 CFG.update(seed, tag)와 파일 이름 다시 계산뿐", any(
    c.startswith("# 실행 사본 전용(v12-H4): Stage 2 시드 43.") and "CFG.update(lora_stage2_seed=43, lora_file_tag='v12h4_s43')" in c for c in h4))

print("\n== (다) REF43 사본 ↔ S45 사본: LoRA 함수 셀 ==")
d = diff(pick(s45, "import torch", True), pick(ref, "import torch", True))
for l in d:
    print("  " + l[:230])
check("(다) REF43은 fold 시작 조건 5줄이 없고 train_stage에 멈춤 4줄이 있음", sum(l.startswith("-") for l in d) == 5 and sum(l.startswith("+") for l in d) == 4)
check("(다) REF43 사본 앞 셀 5개 가운데 LoRA 함수 말고는 S45와 같음", all(pick(ref, k, True) == pick(s45, k, True) for _, k in KEYS[:4]))

print("\n### R6b DIFF 끝" if ok else "\n### R6b DIFF 실패")
sys.exit(0 if ok else 1)
