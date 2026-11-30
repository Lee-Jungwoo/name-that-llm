"""name_that_llm_v11_H4.ipynb -> name_that_llm_v12_H9_train.ipynb (실험 12-H9: 정제한 풀 + 새 외부 데이터로 DeBERTa Stage 1b).

설계: analysis_v12/H9_clean_pool_s1b/design.md 2·3장. H4 노트북(md5 aeb225d1d56138d4ad50e2893922c05a, 읽기만)에서 바뀌는 것:
- DeBERTa Stage 1b 데이터: CFG["deb_stage1_pool_file"](기본 "ntl_pool_v12h9.parquet")을 입력 폴더(find_optional) 또는 WORK_DIR에서 찾아
  md5(CFG["deb_stage1_pool_md5"], out/v12/H9/pool_manifest.json의 값)를 확인하고 읽습니다. 노트북의 다른 곳(n-gram 표본, LoRA,
  1장 데이터 셀)이 읽는 풀 `pool`(ntl_open_pool.parquet 11/18 고정판)은 그대로 둡니다. 키를 None으로 두면 H4처럼 `pool`을 씁니다.
  읽은 뒤 처리는 1장 셀과 같습니다: 라벨 18개만, train과 같은 지문(norm) 제거, 그 뒤 H4의 P0(prompt_group 끝 id = train prompt_id) 제거.
  H9 풀 파일에는 P0가 이미 걸려 있으므로 두 제거 모두 0행이어야 합니다(로그로 확인).
- 파일 이름: deb_file_tag "v12h9" -> ntl_deb_v12h9_*, 곡선 deb_curve_v12h9.csv. H9r 실행 사본(colab/make_deb_run.py에서 덮어쓰기):
  deb_file_tag "v12h9r", deb_stage1_init "ntl_deb_v12h9_stage1.pt", deb_stage1b False, deb_skip_full True.
- 그대로: 시작 가중치(v10 Stage 1), Stage 1b 설정(lr 1e-5, warmup 5%, seed 43, 1 epoch), 이어 하기, 체크포인트, Stage 2, 블렌드 이하.

사용: .venv/bin/python analysis_v12/H9_clean_pool_s1b/make_v12_H9.py            # name_that_llm_v12_H9_train.ipynb를 새로 만듦
      .venv/bin/python analysis_v12/H9_clean_pool_s1b/make_v12_H9.py "<결과 줄>"  # 첫 셀 첫 줄에 결과를 붙여서 만듦
"""
import ast, hashlib, json, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RESULT = sys.argv[1] if len(sys.argv) > 1 else "학습 전"
SRC = ROOT / "name_that_llm_v11_H4.ipynb"
SRC_MD5 = "aeb225d1d56138d4ad50e2893922c05a"
got = hashlib.md5(SRC.read_bytes()).hexdigest()
assert got == SRC_MD5, f"{SRC.name} md5 {got} (기대 {SRC_MD5})"
MAN = json.load(open(ROOT / "out/v12/H9/pool_manifest.json", encoding="utf-8"))
assert MAN["D1_ok"] and MAN["rows"] == 233002, MAN.get("rows")
POOL_FILE, POOL_MD5 = Path(MAN["file"]).name, MAN["md5"]
assert POOL_FILE == "ntl_pool_v12h9.parquet"
assert hashlib.md5((ROOT / MAN["file"]).read_bytes()).hexdigest() == POOL_MD5, "풀 파일 md5가 매니페스트와 다릅니다."

nb = json.load(open(SRC, encoding="utf-8"))
cells = nb["cells"]


def get(i):
    return "".join(cells[i]["source"])


def put(i, text):
    cells[i]["source"] = text.splitlines(keepends=True)


def sub(i, old, new, count=1):
    s = get(i)
    assert s.count(old) == count, (i, old[:70], s.count(old))
    put(i, s.replace(old, new))


assert get(0).startswith("> **v11-H4")
assert get(6).startswith("# Colab 전용 준비")
assert get(8).startswith("import gc, glob, json")
assert get(10).startswith("COMP = locate_competition_dir()")
assert get(20).startswith("## 4-2. DeBERTa 분류기")
assert get(21).startswith("# v11-H4: 파일 이름을 deb_file_tag로")
assert get(22).startswith("deb_oof, deb_test = None, None")

# 0. 머리말
put(0, f"""> **v12-H9 · v11 + DeBERTa Stage 1b를 정제한 풀 + 새 외부 데이터로** · {RESULT}
>
> v11-H4에서 바뀐 것은 **DeBERTa Stage 1b의 학습 데이터 하나**입니다(4-2장). v11-H4는 v10 Stage 1 가중치에서 11/18 Open Pool 전체(230,950행)로 1 epoch를 더 학습했습니다. v12-H9는 같은 Stage 1b를 정제한 풀 + 새 외부 데이터(`ntl_pool_v12h9.parquet`, 233,002행)로 합니다. kimi-k3는 reasoning high 행만 남기고, glm-5.3·glm-5.3-flash에서 충실도가 낮은 두 소스를 빼고, gemini-3.7-flash·gemini-3.8-flash·kimi-k3·glm-5.3-flash에 train 분포 필터를 거친 외부 지문을 더합니다. 시작 가중치(v10 Stage 1), Stage 1b 설정(본체 lr 1e-5, warmup 5%, 배치 seed 43, 1 epoch, 라벨 균형 가중치), Stage 2, n-gram(v8), LoRA(v9), 블렌드·게이트·Sinkhorn은 v11과 같습니다. 파일 이름은 `ntl_deb_v12h9_*`입니다. 설계는 `analysis_v12/H9_clean_pool_s1b/design.md`, 노트북을 만든 스크립트는 `analysis_v12/H9_clean_pool_s1b/make_v12_H9.py`입니다.
""")

# 1. 제목
sub(1, "# Name That LLM: 짧은 지문으로 작성 모델 식별하기 (v11-H4: v10 + DeBERTa Stage 1을 1 epoch 더)\n\n",
    "# Name That LLM: 짧은 지문으로 작성 모델 식별하기 (v12-H9: DeBERTa Stage 1b를 정제한 풀 + 새 외부 데이터로)\n\n"
    "> v12-H9 변경점: DeBERTa Stage 1b의 학습 데이터만 `ntl_pool_v12h9.parquet`로 바꿉니다(아래 \"4-2. DeBERTa 분류기\"의 \"v12-H9\" 참고). "
    "나머지는 v11-H4와 같습니다.\n>\n")

# 6. Colab 준비 셀: 안내 문구만
sub(6, '''    # v11-H4: 이어 할 파일(ntl_deb_v11*)이 있으면 알려 줍니다. 시작 가중치(ntl_deb_v10_stage1.pt)는 /content/data 아래에 올려 둡니다.
    import glob as _glob
    _have = sorted(os.path.basename(p) for p in _glob.glob("/content/out/ntl_deb_v11*") + _glob.glob("/content/out/deb_curve_v11*"))
    print("v11-H4: /content/out에 있는 DeBERTa 파일(있으면 그 자리에서 이어 함):", _have or "없음")
    print("v11-H4: 시작 가중치:", _glob.glob("/content/data/**/ntl_deb_v10_stage1.pt", recursive=True) or "없음")
''', '''    # v12-H9: 이어 할 파일(ntl_deb_v12h9*)이 있으면 알려 줍니다. 시작 가중치(ntl_deb_v10_stage1.pt)와 Stage 1b 풀(ntl_pool_v12h9.parquet)은
    # /content/data 아래에 올려 둡니다(풀 md5는 DeBERTa 셀이 확인).
    import glob as _glob
    _have = sorted(os.path.basename(p) for p in _glob.glob("/content/out/ntl_deb_v12h9*") + _glob.glob("/content/out/deb_curve_v12h9*"))
    print("v12-H9: /content/out에 있는 DeBERTa 파일(있으면 그 자리에서 이어 함):", _have or "없음")
    print("v12-H9: 시작 가중치:", _glob.glob("/content/data/**/ntl_deb_v10_stage1.pt", recursive=True) or "없음")
    print("v12-H9: Stage 1b 풀:", _glob.glob("/content/data/**/ntl_pool_v12h9.parquet", recursive=True) or "없음")
''')

# 8. CFG
sub(8, '''    deb_file_tag="v11h4",        # v11-H4: 파일 이름 ntl_deb_<tag>_*, 곡선 deb_curve_<tag>.csv (v10은 ntl_deb_v10_*). 대조군 C0는 "v11c0"
''', f'''    deb_file_tag="v12h9",        # v12-H9: 파일 이름 ntl_deb_<tag>_*, 곡선 deb_curve_<tag>.csv (v11-H4는 "v11h4"). Stage 2 재실행 대조 H9r는 "v12h9r"
    deb_stage1_pool_file="{POOL_FILE}",  # v12-H9: DeBERTa Stage 1b 데이터 파일(입력 폴더 또는 WORK_DIR). None이면 v11-H4처럼 Open Pool(pool) 전체
    deb_stage1_pool_md5="{POOL_MD5}",  # v12-H9: 위 파일의 md5 (out/v12/H9/pool_manifest.json). 다르면 멈춤
''')

# 10. 1장 데이터 셀: 그대로 (n-gram·LoRA용 pool은 11/18 고정판)

# 20. DeBERTa 설명: v12-H9 절
sub(20, "### v11-H4: Stage 1을 1 epoch 더 (Stage 1b)\n", """### v12-H9: Stage 1b를 정제한 풀 + 새 외부 데이터로

v11-H4의 Stage 1b와 설정은 같고 **학습 데이터만** 바꿉니다(`deb_stage1_pool_file`). 노트북의 다른 곳(n-gram 표본 등)이 쓰는 Open Pool은 11/18 고정판 그대로입니다.

| 규칙 | 대상 | 내용 | 행 |
|---|---|---|--:|
| P0 | 전체 | v11-H4와 같음: `prompt_group` 끝 id가 train `prompt_id`와 같은 행 제거 | −86 |
| P1 | kimi-k3 | `gen_reasoning == "high"`만 남김 | −7,843 |
| P2 | glm-5.3, glm-5.3-flash | 충실도가 낮은 두 소스(kilupy, hansamaqht) 제거 | −1,014 |
| A1~A4 | gemini-3.7-flash, gemini-3.8-flash, kimi-k3 | colajia·markbarney·c0nn1e 지문 중 train 분포 필터(F2)를 거친 것 | +10,546 |
| A5 | glm-5.3-flash | NIM 생성 지문 중 문체 필터(F6)를 거친 것 | +363 |

- 결과는 233,002행입니다(v11-H4 230,950행). 스텝은 14,563, warmup은 728스텝입니다. 라벨 균형 가중치는 최소 0.472 / 최대 3.618입니다.
- 새 지문은 모두 누수 필터(train 프롬프트 유사도 < 0.184, train 지문 코사인 < 0.30)를 거쳤고, Open Pool·train과 같은 지문은 없습니다.
- 0스텝 검증 손실·BA는 v11-H4의 0스텝 값(1.1683 / 0.5572)과 같아야 합니다(같은 시작 가중치).
- 파일 이름은 `ntl_deb_v12h9_*`입니다. Stage 2 재실행 대조 H9r(`deb_file_tag="v12h9r"`, `deb_stage1_init="ntl_deb_v12h9_stage1.pt"`, `deb_stage1b=False`, `deb_skip_full=True`)은 H9 Stage 1b 가중치에서 Stage 2 fold만 다시 학습합니다.

### v11-H4: Stage 1을 1 epoch 더 (Stage 1b)
""")

# 21. deb_stage1_pool: H9 풀 파일을 읽음
sub(21, '''def deb_stage1_pool():
    """v10: DeBERTa Stage 1 데이터와 행 가중치. LoRA의 lora_stage1_pool(v9)과 같은 규칙이고 deb_* 설정을 씁니다."""
    if pool is None:
        return None, None
    if CFG["deb_pool_mode"] == "full":
        dp = pool
''', '''def deb_stage1_pool():
    """v10: DeBERTa Stage 1 데이터와 행 가중치. LoRA의 lora_stage1_pool(v9)과 같은 규칙이고 deb_* 설정을 씁니다.
    v12-H9: CFG["deb_stage1_pool_file"]이 있으면 그 파일(md5 확인)을 Stage 1 데이터로 씁니다. 1장 셀과 같게 라벨 18개만 남기고
    train과 같은 지문을 뺀 뒤, 아래 P0도 그대로 겁니다(H9 풀은 이미 걸려 있어 둘 다 0행이어야 함)."""
    if CFG.get("deb_stage1_pool_file"):
        import hashlib
        pf = find_optional(CFG["deb_stage1_pool_file"])
        if pf is None and (WORK_DIR / CFG["deb_stage1_pool_file"]).exists():
            pf = WORK_DIR / CFG["deb_stage1_pool_file"]
        assert pf is not None, f"Stage 1b 풀 {CFG['deb_stage1_pool_file']}을 {INPUT_ROOT} 아래나 {WORK_DIR}에서 찾지 못했습니다."
        with open(pf, "rb") as f:
            _h = hashlib.md5()
            for _blk in iter(lambda: f.read(1 << 24), b""):
                _h.update(_blk)
        print(f"DeBERTa Stage 1b 풀 파일: {pf} (md5 {_h.hexdigest()})")
        assert _h.hexdigest() == CFG["deb_stage1_pool_md5"], f"Stage 1b 풀 md5 {_h.hexdigest()}가 {CFG['deb_stage1_pool_md5']}와 다릅니다."
        dp = pd.read_parquet(pf, columns=["text", "model", "prompt_group"])
        n0 = len(dp)
        dp = dp[dp.model.isin(LABELS)]
        _norm = lambda s: re.sub(r"\\W+", " ", s.lower()).strip()  # 1장 셀의 norm과 같음
        dp = dp[~dp.text.astype(str).map(_norm).isin(set(train.text.map(_norm)))].reset_index(drop=True)
        print(f"DeBERTa Stage 1b 풀 {n0:,}행 -> 라벨 밖·train과 같은 지문 {n0 - len(dp)}행 제거 -> {len(dp):,}행")
    elif pool is None:
        return None, None
    elif CFG["deb_pool_mode"] == "full":
        dp = pool
''')

# 22. 실행 셀: C0 문구
sub(22, '''                print("v11-H4 C0: 시작 가중치를 그대로 Stage 1 결과로 씁니다(Stage 1b 없음).")''',
    '''                print("Stage 1b 없음(v11-H4 C0 / v12-H9 H9r): 시작 가중치를 그대로 Stage 1 결과로 씁니다.")''')

for c in cells:
    if c["cell_type"] == "code":
        ast.parse("".join(c["source"]))
        c["outputs"] = []
        c["execution_count"] = None
dst = ROOT / "name_that_llm_v12_H9_train.ipynb"
with open(dst, "w", encoding="utf-8") as f:
    f.write(json.dumps(nb, indent=1, ensure_ascii=False) + "\n")
print("원본:", SRC.name, "md5", got)
print("풀:", POOL_FILE, "md5", POOL_MD5, "행", MAN["rows"])
print("저장:", dst, "md5", hashlib.md5(dst.read_bytes()).hexdigest())
