"""v17-H1 제출 커널 틀 (design.md 11장, S1 msg_2735d1fc3ec6): v16-H7 노트북(kernel_h7, 제출한 ntl-v16-h7-s의 노트북 판, 읽기만)에서
4B·H3m 추론을 빼고(가중 0) 14B 판독기 셀(H11)을 하나 더 만들어 V17H1(H11 Stage 1에서 이어 한 epoch 더, 우리가 학습)을 H11 셀 뒤에 둡니다.
v18-H2 (나) make_ll.py와 같은 방식(셀 치환 + 새 셀, 나머지 셀은 v16-H7과 한 글자도 같음을 assert)이고, 새 셀은 Llama 셀 대신 v16-H7 14B 셀의 이름 바꾼 사본입니다.

  kernel_k/ntl-v17-h1-k.ipynb (smoke가 읽음), kernel_k_s/ntl-v17-h1-k-s.py (push하는 스크립트 커널, 코드 셀을 순서대로 이은 것)
  LoRA 자리 = lsm(Σ w · 판독기) (H9 fold 5개 평균, H11 fold 3개 평균, V17H1 fold 3개 평균; 각자 OOF 온도, 게이트 입력도 섞은 값) + 게이트 뒤 clean3 X.
  mode add     = H9 + H11 + V17H1 (구성 일곱 r_<판독기들>, 못 쓴 판독기는 빼고 다시 정규화)
  mode replace = H9 + V17H1 (H11 셀은 h14_run False로 몸통을 올리지 않음; 구성 셋 r_h9_h17 / r_h9 / r_h17)
  가중·X T·OOF 기대값 = select_k.py (k_config.json). R22(결과 전 고정): 14B는 둘 다 fold 3(0·1·2), H9 fold 5.
  시간 규칙: H11 셀이 V17H1 fold 3개 몫(H11 검증 속도로 잰 값 + 고정 300초)을 남겨 두고 자기 fold 수를 정함.

v16-H7에서 바꾸는 곳: 셀 0 머리말, 셀 8 설정, 셀 19(4B 실행) → 자리 표시, 셀 25(H3m 실행) → 정의 원문 + 준비만, 셀 29(H11 14B) R22·남길 몫·h14_run,
  새 셀 둘(마크다운, V17H1 14B 실행 = 바꾼 셀 29의 이름 사본 h14 → h17) = 셀 29 뒤, 셀 31 판독기 섞기 식, 셀 45 요약, 메타데이터(데이터셋 하나 더).

사용: .venv/bin/python -I analysis_v17/H1_14b_ep2/kernel/make_k.py [k_config.json|k_config_standin.json] > analysis_v17/H1_14b_ep2/kernel/logs/make_k.log
  standin 설정으로 만들면 kernel_k_standin/, kernel_k_s_standin/ 에 만들고 push하지 않습니다(CPU 점검용 틀).
"""
import ast
import difflib
import hashlib
import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
CONF_NAME = sys.argv[1] if len(sys.argv) > 1 else "k_config.json"
CONF = json.loads((HERE / CONF_NAME).read_text(encoding="utf-8"))
STANDIN = bool(CONF["standin"])
assert STANDIN == ("standin" in CONF_NAME), CONF_NAME
MODE = CONF["mode"]
assert MODE in ("add", "replace"), MODE
H7NB = ROOT / "analysis_v16/H7_ens14b/kernel_h7/ntl-v16-h7.ipynb"
H7META = ROOT / "analysis_v16/H7_ens14b/kernel_h7_s/kernel-metadata.json"
H7_MD5 = "105b69a1f6b2e32009687d368aadcd25"
h7_bytes = H7NB.read_bytes()
assert hashlib.md5(h7_bytes).hexdigest() == H7_MD5, "v16-H7 노트북이 제출한 판과 다릅니다."
OWN = "blkbeansoymilk"
V17_DS = f"{OWN}/ntl-v17-h1-weights"
KN = ("4B", "H3m", "H9", "H14", "H17")
ORDER = ("H9", "H14", "H17") if MODE == "add" else ("H9", "H17")
W = CONF["w"]
NAME = dict(H9="H9", H14="H11", H17="V17H1")
wtxt = " / ".join(f"{NAME[n]} {x:.3f}" for n, x in zip(ORDER, W))
WSRC = {"e1_nested_mode": "E1 nested 가중", "equal_rule": "같은 가중 (design.md 11.2 규칙)", "--w": "가중 --w 고정 (틀 점검)"}[CONF["pick"]["source"]]
TAGS = (("r_h9_h14_h17", "r_h9_h14", "r_h9_h17", "r_h14_h17", "r_h9", "r_h14", "r_h17") if MODE == "add" else ("r_h9_h17", "r_h9", "r_h17"))
MAIN = "r_h9_h14_h17" if MODE == "add" else "r_h9_h17"
RD_NAME = dict(H9="H9 fold 5개 평균", H14="H11(14B) fold 평균", H17="V17H1(14B) fold 평균")

cfgs = {}
assert set(CONF["cfgs"]) == set(TAGS), (sorted(CONF["cfgs"]), TAGS)
for tag in TAGS:
    c = CONF["cfgs"][tag]
    m = c["mix"]
    assert set(m) == set(KN) and m["4B"] == 0 and m["H3m"] == 0 and abs(sum(m.values()) - 1) < 1e-9, (tag, m)
    assert all(bool(m[k]) == (f"_{k.lower()}_" in tag + "_") for k in ("H9", "H14", "H17")), (tag, m)
    desc = " / ".join(f"{RD_NAME[k]} {m[k]:.3f}" for k in ("H9", "H14", "H17") if m[k]) + f" + clean3 X ({WSRC}, {MODE})"
    cfgs[tag] = dict(mix=m, T_full=c["T_full"], expect=c["expect"], desc=desc)

nb = json.loads(h7_bytes)
cells = nb["cells"]


def get(i):
    return "".join(cells[i]["source"])


def put(i, text):
    cells[i]["source"] = text.splitlines(keepends=True)


def sub(i, old, new):
    s = get(i)
    assert s.count(old) == 1, (i, old[:80], s.count(old))
    put(i, s.replace(old, new))


def new_cell(kind, text):
    c = {"cell_type": kind, "metadata": {}, "source": text.splitlines(keepends=True)}
    if kind == "code":
        c.update(outputs=[], execution_count=None)
    return c


assert len(cells) == 47 and get(0).startswith("> **v16-H7 · 4B + 8B(H3m·H9) + 14B(H11) 판독기 앙상블 제출 커널") and get(8).startswith("import gc, glob, json")
assert get(19).startswith("holdout_idx = cv_folds[0][1]") and get(25).startswith("# v15-H3s(b′): H3m 판독기 test 추론")
assert get(27).startswith("# v15-H3s(b″): H9 판독기 test 추론") and get(28).startswith("## 4-2d. 14B 판독기 (v16-H7)")
assert get(29).startswith("# v16-H7: 14B(H11) 판독기 test 추론") and get(31).startswith("import itertools") and get(45).startswith("# v15-H3s: 요약")
assert get(29) == (ROOT / "analysis_v16/H7_ens14b/h7_cell_h14.py").read_text(encoding="utf-8")
src_cells = [dict(c) for c in json.loads(h7_bytes)["cells"]]

# ---------------------------------------------------------------- 셀 0 머리말
head_old = get(0).split("\n>\n", 1)[0] + "\n>\n"
put(0, ("> **v17-H1 · H9 + 14B 판독기 앙상블 제출 커널: v16-H7의 LoRA 자리 판독기 앙상블에서 가중 0이던 4B·H3m 추론을 빼고, "
        + ("14B 판독기를 둘(H11, 그리고 H11 Stage 1에서 이어 한 epoch 더 학습한 V17H1, 둘 다 우리가 학습)로 합니다"
           if MODE == "add" else "14B 판독기 H11을 V17H1(H11 Stage 1에서 이어 한 epoch 더 학습, 우리가 학습)로 바꿉니다")
        + f"({wtxt}, {WSRC}, log 확률 가중 평균을 다시 정규화, 게이트 입력도 섞은 값). 판독기는 H9 → "
        + ("H11 → V17H1" if MODE == "add" else "V17H1") + " 순서로 돌리고, 14B는 fp16 두 장 나누기로 첫 fold의 검증 행에서 학습 때 OOF와 1순위 일치(98% 이상)와 넘침(NaN·inf 0)을 잰 뒤 "
        "fold 3개(R22: 12B 이상은 fold 3, 결과 전 고정)만 씁니다. 못 쓴 판독기는 빼고 가중을 다시 정규화합니다(모두 못 쓰면 실패). "
        "게이트 뒤 clean3 교차 인코더 X 슬롯, 블렌드 0.2 / 0.6 / 0.2, 회사 게이트, G2 중심화, Sinkhorn은 v15 그대로입니다.**\n>\n"
        "> v16-H7 판(`analysis_v16/H7_ens14b/kernel_h7`)에서 만든 스크립트: `analysis_v17/H1_14b_ep2/kernel/make_k.py`. 설계: `analysis_v17/H1_14b_ep2/design.md` 11장.\n>\n")
    + get(0)[len(head_old):])

# ---------------------------------------------------------------- 셀 8 설정
s8 = get(8)
old_cfgs = next(l for l in s8.splitlines(keepends=True) if l.startswith("    h3s_cfgs={"))
sub(8, old_cfgs, f"    h3s_cfgs={cfgs!r},\n"
                 "    # v17-H1: 구성 r_<판독기들>. H3m 준비 셀이 r(판독기 없음), H9·H11·V17H1 실행 셀이 쓰면 _h9·_h14·_h17을 붙임. 못 쓴 판독기는 빼고 다시 정규화한 가중\n")
old_mix = next(l for l in s8.splitlines(keepends=True) if l.startswith("    h3s_mix={"))
sub(8, old_mix, f"    h3s_mix={cfgs[MAIN]['mix']!r},  # 판독기 가중 (H9·H11·V17H1 실행 셀이 고른 구성 값으로 다시 넣음)\n")
old_h14 = next(l for l in s8.splitlines(keepends=True) if l.startswith("    h14={"))
c14 = ast.literal_eval(old_h14.split("=", 1)[1].split("},  #", 1)[0] + "}")
assert c14["file"] == "ntl_lora_v15h11_fold{k}_s42.pt" and c14["oof_file"] == "ntl_lora_v15h11_oof.npz" and c14["mode"] == "fp16-split", c14
c17 = dict(c14, file="ntl_lora_v17h1_fold{k}_s42.pt", oof_file="ntl_lora_v17h1_oof.npz")   # 같은 몸통·구조·토크나이저 파일(H11 데이터셋), 어댑터·OOF만 다름
old_h14min = next(l for l in s8.splitlines(keepends=True) if l.startswith("    h14_min_folds=1,"))
sub(8, old_h14min, old_h14min
    + f"    h14_run={MODE == 'add'!r},  # v17-H1: H11 셀을 돌릴지 (replace = V17H1만이면 False: 몸통을 올리지 않고 H11 없이)\n"
    "    h14_next='h17',              # v17-H1: H11 뒤에 돌 14B 판독기. H11 셀의 시간 규칙이 그 fold 몫을 남겨 둠\n"
    f"    h17={c17!r},  # v17-H1: V17H1(H11 Stage 1 + 한 epoch, Colab bf16) fold 어댑터·OOF. 몸통·구조·토크나이저는 H11과 같음\n"
    "    h17_run=True,\n"
    "    h17_next=None,\n"
    "    h17_rest_h=0.25,             # v17-H1: V17H1 추론 뒤 남은 구간 여유 (H11의 h14_rest_h와 같음)\n"
    "    h17_min_folds=1,\n"
    "    r22_h14_folds=3,             # v17-H1 R22(결과 전 고정, S8 반성 9회): 12B 이상은 fold 3 (0·1·2), 7~8B(H9)는 fold 5 — 판독기 수를 fold 수보다 먼저 지킴\n"
    "    r22_h17_folds=3,\n"
    "    r22_next_fixed_s=300.0,      # 뒤 14B 판독기 몫의 고정 부분(몸통 올리기 + 검증 540행, H7 커밋 실행 39초 + 174초 + 여유). 나머지 = fold 수 x (test 행 x 앞 판독기 검증 초/행 + 읽기)\n")
old_xT = next(l for l in s8.splitlines(keepends=True) if l.startswith("    b3_x_T="))
sub(8, old_xT, f"    b3_x_T={cfgs[MAIN]['T_full']!r},  # 실행 셀이 고른 구성의 전체 OOF T_p로 바꿈\n")
old_exp = next(l for l in s8.splitlines(keepends=True) if l.startswith("    h3s_expect="))
sub(8, old_exp, f"    h3s_expect={cfgs[MAIN]['expect']!r},  # 실행 셀이 고른 구성 값으로 바꿈\n")

# ---------------------------------------------------------------- 셀 19 (4B 실행) → 자리 표시
put(19, '''# v17-H1: 4B(v9 LoRA) 추론을 뺌 (v16-H7 nested 가중 0). 4B 몸통·어댑터를 읽지 않습니다.
# lora_oof·lora_test는 모양만 같은 0 행렬(자리 표시): 판독기 섞기(5장 셀)에서 몫 0이라 빠지고, 게이트·X 셀의 'LoRA 있음' 조건만 그대로 둡니다.
holdout_idx = cv_folds[0][1]  # v3(fold 0 홀드아웃)과 비교할 때 씁니다.
device = pick_device()
base_dir = None
run_lora = False
lora_oof = np.zeros((len(train), K), dtype=np.float32)
lora_test = np.zeros((len(test), K), dtype=np.float32)
print(f"device={device} | v17-H1: 4B 추론 뺌 (lora_oof·lora_test = 0 자리 표시, 몫 0) | {elapsed()}")
''')

# ---------------------------------------------------------------- 셀 25 (H3m 실행) → 앞 정의 원문 + 준비만
s25 = get(25)
cut = "\ntry:\n    import transformers\n    device = pick_device()\n"
assert s25.count(cut) == 1
defs25 = s25.split(cut, 1)[0]
assert defs25.count("\ndef ") == 9 and 'h3k_mark("h3s_start")' in defs25, defs25.count("\ndef ")
put(25, "# v17-H1: H3m 실행 부분을 뺌(v16-H7 nested 가중 0). 아래 정의 아홉(토큰화 잠금·장치·나누기·올리기·내리기·검증 등)은 v16-H7 셀 원문 그대로이고 H9·14B 셀이 씁니다.\n"
    + defs25 + '''
try:   # v17-H1: H9·14B 셀이 쓰는 이름만 만듦 (H3m 몸통·어댑터는 읽지 않음)
    import transformers
    device = pick_device()
    base_dir8 = h3k_find_base()
    assert base_dir8 is not None and (device.type == "cuda" or CFG["force_lora"]), "GPU 또는 Qwen3-8B 베이스 입력이 없습니다."
    devs = h3s_devices()
    C2 = CFG["h3s_cfgs"]
    _fold_pc = np.load(find_optional(CFG["h3k_oof_file"]))["fold"].astype(int)   # H3m OOF의 fold (H9·14B OOF 대조용)
    H3["env"] = dict(torch=torch.__version__, transformers=transformers.__version__, numpy=np.__version__, devices=[str(d) for d in devs],
                     test_rows=len(test), commit=bool(H3K_COMMIT), slot="lora_mix", n_gpu=torch.cuda.device_count() if torch.cuda.is_available() else 0)
    if torch.cuda.is_available():
        H3["env"].update(gpu=[torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())], capability=list(torch.cuda.get_device_capability(0)))
    print("[H3S] 환경:", H3["env"], flush=True)
    h3m_oof = h3m_test = None
    H3["pick"] = dict(mode="none", cfg="r", desc="판독기 없음 (H9·H11·V17H1 실행 셀이 쓰면 더함)")
    CFG["h3s_mix"] = {k_: 0.0 for k_ in ("4B", "H3m", "H9", "H14", "H17")}   # 판독기를 하나도 못 쓰면 몫이 모두 0 → 블렌드 셀에서 실패
    print(f"[H3] v17-H1: H3m 추론 뺌 | 8B 몸통 {base_dir8} | 장치 {[str(d) for d in devs]} | fold 표 {np.bincount(_fold_pc).tolist()} | {elapsed()}", flush=True)
except Exception as e:  # noqa: BLE001
    print(f"== H3S FAIL == (판독기 준비) {type(e).__name__}: {e}", flush=True)
    raise
h3k_mark("prep8")
h3k_save()
''')

# ---------------------------------------------------------------- 셀 29 (H11 14B): 돌릴지, 뒤 14B 몫 남김, R22 fold 3, fold 3 예상
sub(29, '''h14_use = False
try:
    h14_paths = ''', '''h14_use = False
try:
    assert CFG["h14_run"], "설정 h14_run False (v17-H1 design.md 11장: 바꾸기 = 이 판독기 가중 0) — 몸통을 올리지 않음"
    h14_paths = ''')
sub(29, '''    _avail_h = CFG["h3s_budget_h"] - (time.time() - T0) / 3600 - CFG["h14_rest_h"]
''', '''    _nx14 = CFG["h14_next"]   # v17-H1: 뒤에 돌 14B 판독기 몫(그 R22 fold 수 x (test 행 x 이 판독기 검증 초/행 + 읽기) + 고정)을 남김
    _rsv14 = ((CFG["r22_next_fixed_s"] + CFG[f"r22_{_nx14}_folds"] * (len(test) * max(_rg14.values()) + max(_ld14.values()))) / 3600
              if _nx14 and CFG[f"{_nx14}_run"] and _rg14 else 0.0)
    _avail_h = CFG["h3s_budget_h"] - (time.time() - T0) / 3600 - CFG["h14_rest_h"] - _rsv14
''')
sub(29, '''    _k = min(len(_ks), sum(_fit.values()))
''', '''    _kfit = min(len(_ks), sum(_fit.values()))
    _k = min(_kfit, CFG["r22_h14_folds"])   # v17-H1 R22(결과 전 고정): 12B 이상은 fold 3 (들어가는 것이 3보다 적으면 그만큼)
''')
sub(29, '''    H3["h14"]["k_rule"] = dict(avail_h=_avail_h, s_per_row''', '''    H3["h14"]["k_rule"] = dict(avail_h=_avail_h, k_fit=_kfit, r22_cap=CFG["r22_h14_folds"], reserve_next_h=_rsv14, s_per_row''')
sub(29, '''        H3["h14"]["rerun_est_h"] = {str(N): float(max(len(_pl5[u]) * N * _rg14[u] for u in h14_units) / 3600) for N in (4000, 6000)}
''', '''        H3["h14"]["rerun_est_h"] = {str(N): float(max(len(_pl5[u]) * N * _rg14[u] for u in h14_units) / 3600) for N in (4000, 6000)}
        _pl3 = {u: _ks[:CFG["r22_h14_folds"]][u::_nU] for u in h14_units}   # v17-H1: 숨은 test에서 실제로 돌 fold 3개 예상
        H3["h14"]["rerun_est_h_r22"] = {str(N): float(max(len(_pl3[u]) * (N * _rg14[u] + _ld14[u]) for u in h14_units) / 3600) for N in (4000, 6000)}
''')
c29 = get(29)

# ---------------------------------------------------------------- 새 셀: V17H1 14B 실행 = 바꾼 셀 29의 이름 사본 (h14 → h17)


def to17(s):
    s = s.replace("NTL_H14_BASE", "\0B\0")   # 몸통(Qwen3-14B-Base) 찾기는 H11과 같은 것
    s = re.sub(r"(?<![A-Za-z0-9_])[A-Za-z_][A-Za-z0-9_]*", lambda m: m.group(0).replace("14", "17"), s)   # 한글이 붙은 이름도 (\w는 한글 포함이라 쓰지 않음)
    s = re.sub(r"(?<![-\w])14B(?![-\w(])", "14B(V17H1)", s)
    s = s.replace("[H7]", "[V17]").replace("H7 14B(V17H1)", "V17 14B(V17H1)").replace("H11 OOF와", "V17H1 OOF와").replace("\0B\0", "NTL_H14_BASE")
    return s


head29, body29 = c29.split('h3k_mark("h14_start")\n', 1)
defs29 = body29.split("\nh14_use = False\n", 1)[0]
run29 = body29[len(defs29):]
RUN17 = ("# v17-H1: 둘째 14B(V17H1) 판독기 test 추론 — v16-H7 14B(H11) 셀(이 노트북 셀 29, v17-H1 바꿈 포함)의 이름 사본(h14 → h17, 만든 곳 make_k.py to17).\n"
         "# 몸통(Qwen3-14B-Base)·구조(L27A)·토크나이저 파일(H11 데이터셋)·계산 방식(fp16 두 장 나누기)은 H11과 같고, 어댑터·OOF만 ntl-v17-h1-weights의 V17H1 파일입니다.\n"
         "# H11 셀이 모델을 내린 뒤 몸통을 다시 올립니다(두 번째 읽기). 검증 일치 ≥ 0.98·비정상 0이면 fold 3개(R22) → 구성 <그때 구성>_h17, 아니면 V17H1 없이.\n"
         + to17('h3k_mark("h14_start")\n' + defs29 + run29))
assert RUN17.count("\nh17_use = False\n") == 1 and RUN17.count("class StyleClassifier17(") == 1
_left14 = re.findall(r"(?<![A-Za-z0-9_])[A-Za-z_][A-Za-z0-9_]*14[A-Za-z0-9_]*", to17('h3k_mark("h14_start")\n' + defs29 + run29).replace("NTL_H14_BASE", ""))
assert not _left14, _left14[:5]
assert 'CFG["h17_run"]' in RUN17 and 'CFG["h17_next"]' in RUN17 and 'CFG["r22_h17_folds"]' in RUN17
ast.parse(RUN17)
(HERE / "k_cell_h17.py").write_text(RUN17, encoding="utf-8")   # 읽기용 사본 (노트북 셀과 같음)
MD17 = ("## 4-2e. 둘째 14B 판독기 V17H1 (v17-H1)\n\nv17-H1(H11 Stage 1 끝에서 이어 Stage 1을 한 epoch 더, lr 5e-5, 그 뒤 Stage 2 5 fold, Colab A100 bf16)의 fold 어댑터를 "
        "H11과 같은 Qwen3-14B-Base 몸통(fp16 두 장 나누기)에 얹어 test 로짓을 내고 평균합니다. 첫 fold의 검증 행으로 학습 때 OOF와 1순위 일치·넘침을 잰 뒤 쓸지 정하고, "
        "fold는 3개(R22)만 돌립니다. 못 쓰면 V17H1 없이 갑니다. 섞는 것은 5장 블렌드 셀입니다.\n")

# ---------------------------------------------------------------- 셀 31 섞기 식: H3m 없음, V17H1 더함, 판독기 없으면 실패
sub(31, '''    T_H3M = best_temperature(h3m_oof, y)
    _rd = [(_mw["4B"], lora_lp, lora_test_lp), (_mw["H3m"], log_softmax_np(h3m_oof, T_H3M), log_softmax_np(h3m_test, T_H3M))]
''', '''    T_H3M = None if h3m_oof is None else best_temperature(h3m_oof, y)   # v17-H1: H3m 추론 뺌 (몫 0)
    assert h3m_oof is not None or not _mw.get("H3m", 0), "H3m 몫이 있는데 H3m 로짓이 없습니다."
    _rd = [(_mw["4B"], lora_lp, lora_test_lp)] + ([] if h3m_oof is None else [(_mw["H3m"], log_softmax_np(h3m_oof, T_H3M), log_softmax_np(h3m_test, T_H3M))])
''')
sub(31, '''    _nz = [r_ for r_ in _rd if r_[0]]
''', '''    T_H17 = None   # v17-H1: 둘째 14B(V17H1) 판독기 (몫 0이면 뺌)
    if _mw.get("H17", 0):
        assert h17_oof is not None and h17_test is not None, "V17H1 몫이 있는데 V17H1 로짓이 없습니다."
        T_H17 = best_temperature(h17_oof, y)
        _rd.append((_mw["H17"], log_softmax_np(h17_oof, T_H17), log_softmax_np(h17_test, T_H17)))
    _nz = [r_ for r_ in _rd if r_[0]]
    if not _nz:   # v17-H1: H9·H11·V17H1을 모두 못 씀 (4B·H3m은 돌리지 않음)
        print(f"== H3S FAIL == (판독기 없음) 구성 {H3.get('pick')} | 알림 {H3.get('notes')}", flush=True)
        raise RuntimeError("v17-H1: 쓸 수 있는 판독기가 없습니다 (H9·H11·V17H1 모두 못 씀).")
''')
sub(31, '''    H3["mix"] = dict(w=dict(_mw), T_4B=float(T_LORA), T_H3M=float(T_H3M), T_H9=None if T_H9 is None else float(T_H9), T_H14=None if T_H14 is None else float(T_H14))
    print(f"LoRA 자리 = 판독기 앙상블 " + " / ".join(f"{n_} {w_:.2f}" for n_, w_ in _mw.items()) + f" (H3m 온도 {T_H3M}, H9 온도 {T_H9}, 14B 온도 {T_H14}, 구성 {H3.get('pick')})")
''', '''    H3["mix"] = dict(w=dict(_mw), T_4B=float(T_LORA), T_H3M=None if T_H3M is None else float(T_H3M), T_H9=None if T_H9 is None else float(T_H9),
                     T_H14=None if T_H14 is None else float(T_H14), T_H17=None if T_H17 is None else float(T_H17))
    print(f"LoRA 자리 = 판독기 앙상블 " + " / ".join(f"{n_} {w_:.3f}" for n_, w_ in _mw.items()) + f" (H9 온도 {T_H9}, H11 온도 {T_H14}, V17H1 온도 {T_H17}, 구성 {H3.get('pick')})")
''')

# ---------------------------------------------------------------- 요약 셀: V17H1 기록, 숨은 test 합 예상(fold 3)
sub(45, '''        print("[H7] 숨은 test 판독기 추론 합 예상(H3m + H9 + 14B fold 5개, 검증 행 속도): " + str({N: round(sum(float(d_.get(N, float("nan"))) for d_ in (H3.get("rerun_est_h", {}), H3.get("h9", {}).get("rerun_est_h", {}), _h14["rerun_est_h"])), 2) for N in _h14["rerun_est_h"]})
              + " 시간 (n-gram·4B·DeBERTa·X 약 1.5 ~ 2.0시간은 따로, (b″) 실측)")
''', '''        print(f"[H7] H11 숨은 test fold 3개(R22) 예상 {_h14.get('rerun_est_h_r22')}")
''')
sub(45, '''h3k_save()
print("== H3S DONE ==", flush=True)''', '''try:   # v17-H1: V17H1 기록, 숨은 test 판독기 합 예상
    _h17 = H3.get("h17", {})
    print(f"[V17] 14B(V17H1): 씀 {_h17.get('used')} | 방식 {CFG['h17']['mode']} | 구성 {H3.get('pick')} | 검증 " + str({u: (v.get("re_top1_agree"), v.get("re_s", 0) / max(v.get("re_rows", 1), 1), v.get("re_zero_rows"), v.get("re_h_nonfinite"), v.get("re_h_maxabs")) for u, v in _h17.get("check", {}).items()})
          + f" | fold 수 규칙 {_h17.get('k_rule')} | 끝낸 fold {_h17.get('folds_done')} 건너뜀 {len(_h17.get('skipped', []))} 뺌 {_h17.get('dropped')} | 숨은 test fold 3개(R22) 예상 {_h17.get('rerun_est_h_r22')} | GPU 최대 할당 {_h17.get('peak_alloc_gib')}")
    _e = [H3.get("h9", {}).get("rerun_est_h", {})] + [H3.get(k_, {}).get("rerun_est_h_r22", {}) for k_ in ("h14", "h17") if H3.get(k_, {}).get("used")]
    print("[V17] 숨은 test 판독기 추론 합 예상(H9 fold 5 + 쓴 14B 판독기 fold 3씩, 검증 행 속도): " + str({N: round(sum(float(d_.get(N, float("nan"))) for d_ in _e), 2) for N in ("4000", "6000")})
          + f" 시간 (n-gram·DeBERTa·X 약 0.8시간, 14B 몸통 읽기·검증은 따로) | 이 실행 경과 {elapsed()}")
except Exception as e:  # noqa: BLE001
    H3["notes"].append(f"H3S CHECK FAILED (V17H1 기록): {type(e).__name__}: {str(e)[:200]}")
    print(H3["notes"][-1], flush=True)
h3k_save()
print("== H3S DONE ==", flush=True)''')

cells.insert(30, new_cell("code", RUN17))
cells.insert(30, new_cell("markdown", MD17))
for c in cells:
    if c["cell_type"] == "code":
        ast.parse("".join(c["source"]))
        c["outputs"], c["execution_count"] = [], None
name = "ntl-v17-h1-k"
kdir = HERE / ("kernel_k_standin" if STANDIN else "kernel_k")
kdir.mkdir(parents=True, exist_ok=True)
path = kdir / f"{name}.ipynb"
path.write_text(json.dumps(nb, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
md5 = hashlib.md5(path.read_bytes()).hexdigest()
print(f"######## 저장: {path.relative_to(ROOT)} md5 {md5} | 셀 {len(cells)}개 | 설정 {CONF_NAME} (가짜 V17H1 {STANDIN}) | mode {MODE} | 가중 {wtxt} ({CONF['pick']['source']})")

# v16-H7 대비: 바뀐 셀과 diff, 나머지는 한 글자도 같음
added = {30, 31}
rest = [c for i, c in enumerate(cells) if i not in added]
assert len(rest) == len(src_cells) == 47
changed = [i for i, (a, b) in enumerate(zip(src_cells, rest)) if a["source"] != b["source"]]
for i in changed:
    d = list(difflib.unified_diff("".join(src_cells[i]["source"]).splitlines(), "".join(rest[i]["source"]).splitlines(), lineterm="", n=0))
    print(f"-- v16-H7 셀 {i} diff (줄은 앞 300자)\n" + "\n".join(l_[:300] for l_ in d[2:]))
print(f"== v16-H7 대비 바뀐 셀 {changed}, 새 셀 위치(새 번호) {sorted(added)}")
assert changed == [0, 8, 19, 25, 29, 31, 45], changed

# 메타데이터 (v16-H7 스크립트 커널 메타에서): 데이터셋 V17H1 하나 더 (H11 데이터셋은 토크나이저 파일 때문에 replace에서도 남김)
meta = json.loads(H7META.read_text(encoding="utf-8"))
assert "docker_image" not in meta and meta["kernel_type"] == "script", "v16-H7 메타가 예상과 다릅니다."
meta.update(id=f"{OWN}/{name}", title=name, code_file=path.name, kernel_type="notebook")
meta["dataset_sources"] = meta["dataset_sources"] + [V17_DS]
assert f"{OWN}/ntl-v15-h11-weights" in meta["dataset_sources"]
assert meta["is_private"] is True and meta["enable_gpu"] is True and meta["enable_internet"] is False and meta["competition_sources"] == ["name-that-llm"]
assert meta["machine_shape"] == "NvidiaTeslaT4" and "docker_image" not in meta
assert meta["kernel_sources"] == [] and all(d.split("/")[0] == OWN for d in meta["dataset_sources"]), "우리 계정 밖의 dataset 입력이 있습니다."
assert all(m.startswith("qwen-lm/qwen-3/Transformers/") for m in meta["model_sources"]), "Qwen 공식 원본 밖의 model 입력이 있습니다."
(kdir / "kernel-metadata.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
print(json.dumps(meta, indent=2, ensure_ascii=False))
# 스크립트 커널 판 — 코드 셀을 순서대로 이은 것, 코드는 노트북과 같음
sname = name + "-s"
sdir = HERE / ("kernel_k_s_standin" if STANDIN else "kernel_k_s")
sdir.mkdir(parents=True, exist_ok=True)
code_cells = [(i, "".join(c["source"])) for i, c in enumerate(cells) if c["cell_type"] == "code"]
script = (f"# {sname}: {path.name}(md5 {md5})의 코드 셀 {len(code_cells)}개를 순서대로 이은 스크립트 커널입니다. 만든 곳: analysis_v17/H1_14b_ep2/kernel/make_k.py\n"
          + "".join(f"\n# ======== 노트북 셀 {i} ========\n{src}\n" for i, src in code_cells))
ast.parse(script)
spath = sdir / f"{sname}.py"
spath.write_text(script, encoding="utf-8")
smeta = dict(meta, id=f"{OWN}/{sname}", title=sname, code_file=spath.name, kernel_type="script")
(sdir / "kernel-metadata.json").write_text(json.dumps(smeta, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
print(f"######## 스크립트 판 저장: {spath.relative_to(ROOT)} md5 {hashlib.md5(spath.read_bytes()).hexdigest()} | 코드 셀 {len(code_cells)}개 | id {smeta['id']} kernel_type script")
assert H7NB.read_bytes() == h7_bytes, "v16-H7 노트북이 바뀌었습니다."
print(f"v16-H7 노트북 md5 (바꾸지 않음): {hashlib.md5(h7_bytes).hexdigest()}")
print("make_k 끝")
