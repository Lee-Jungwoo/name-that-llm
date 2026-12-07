"""v18-H2 제출 커널 만들기 (design.md 4장): v16-H7 노트북(kernel_h7, 제출한 ntl-v16-h7-s의 노트북 판, 읽기만)에서
4B·H3m 추론을 빼고(가중 0) H5(Llama-3.1-8B base 앞 24층 L24A) 판독기 셀을 H9과 14B 사이에 더합니다.

  kernel_ll/ntl-v18-h2-ll.ipynb (smoke가 읽음), kernel_ll_s/ntl-v18-h2-ll-s.py (push하는 스크립트 커널, 코드 셀을 순서대로 이은 것)
  LoRA 자리 = lsm(Σ w · 판독기) (H9 fold 5개 평균, H5 fold k개 평균, H11 fold k개 평균; 각자 OOF 온도, 게이트 입력도 섞은 값) + 게이트 뒤 clean3 X.
  가중·X T·OOF 기대값 = select_ll.py (ll_config.json). 구성 일곱 r_<판독기들>: 못 쓴 판독기는 빼고 다시 정규화(셋 다 없으면 커널 실패).

v16-H7에서 바꾸는 곳 (모두 문자열 치환 1번씩 또는 셀 바꿈, 나머지 셀은 v16-H7과 한 글자도 같음을 assert):
  셀 0 머리말, 셀 8 설정(구성 일곱, 가중 dict LL 자리, ll 설정·여유 시간), 셀 19(4B 실행) → 자리 표시 셀,
  셀 25(H3m 실행) → 앞 정의는 원문 그대로 + 준비 부분만, 새 셀 둘(마크다운, H5 실행) = H9 실행 셀 뒤,
  셀 31 판독기 섞기 식(H3m 없음, LL 더함, 판독기 없으면 실패), 요약 셀(H5 기록, 판독기 합 예상), 메타데이터(id, 데이터셋 둘).

사용: .venv/bin/python -I analysis_v18/H2_probe_w08/make_ll.py [ll_config.json|ll_config_standin.json] > analysis_v18/H2_probe_w08/logs/make_ll.log
  standin 설정으로 만들면 kernel_ll_standin/, kernel_ll_s_standin/ 에 만들고 push하지 않습니다(CPU 점검용 틀).
"""
import ast
import difflib
import hashlib
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
CONF_NAME = sys.argv[1] if len(sys.argv) > 1 else "ll_config.json"
CONF = json.loads((HERE / CONF_NAME).read_text(encoding="utf-8"))
STANDIN = bool(CONF["standin"])
assert STANDIN == ("standin" in CONF_NAME), CONF_NAME
H7NB = ROOT / "analysis_v16/H7_ens14b/kernel_h7/ntl-v16-h7.ipynb"
H7META = ROOT / "analysis_v16/H7_ens14b/kernel_h7_s/kernel-metadata.json"
H7_MD5 = "105b69a1f6b2e32009687d368aadcd25"
h7_bytes = H7NB.read_bytes()
assert hashlib.md5(h7_bytes).hexdigest() == H7_MD5, "v16-H7 노트북이 제출한 판과 다릅니다."
OWN = "blkbeansoymilk"
LL_BASE_DS, LL_DS = f"{OWN}/ntl-llama31-8b-base", f"{OWN}/ntl-v16-h5-weights"
# v18-K2 표 (Meta 공식 meta-llama/Llama-3.1-8B base revision d04e592b, 서버·PC sha256 = HF etag 대조함; md5는 v16-H5 design.md 2장·서버 사본 out/v18/H2/tok_llama)
BASE_FILES = dict(sizes={"model-00001-of-00004.safetensors": 4976698672, "model-00002-of-00004.safetensors": 4999802720,
                         "model-00003-of-00004.safetensors": 4915916176, "model-00004-of-00004.safetensors": 1168138808},
                  md5={"config.json": "2131dc32d5494dd600afe4fd2bbed70c", "tokenizer.json": "c78db1e4b2b306efca2b39555ee69106",
                       "tokenizer_config.json": "53cf4cf12df1da52a733f02170292cbd"})
# H5 학습(analysis_v16/H5_llama8b_l24/train_h5.py STRUCTS["L24A-Llama"]·CFG)과 같은 구조·입력. 어댑터 cfg에서 adapter_cfg_keys를 대조합니다.
LL = dict(file="ntl_lora_v16h5_fold{k}_s42.pt", seed=42, oof_file="ntl_lora_v16h5_oof.npz", modes=["nf4-fp16", "nf4-bf16"],
          struct="L24A-Llama", keep_layers=24, depths=[2, 4, 6, 8, 12, 16, 20, 24], echo_input=True, echo_sep="\n\n",
          lora_targets=["q_proj", "k_proj", "v_proj", "o_proj"], lora_r=16, lora_alpha=32, max_len=384, bos_id=128000, pad_id=128001, lora_pool_mode="full",
          adapter_cfg_keys=["struct", "keep_layers", "depths", "echo_input", "echo_sep", "lora_targets", "lora_r", "lora_alpha", "max_len", "bos_id", "pad_id", "lora_pool_mode"],
          model_type="llama", hidden=4096, layers_orig=32, n_lora=96, n_linear4bit=168, trainable=10878994, vocab=128256,
          bos_tok="<|begin_of_text|>", pad_tok="<|end_of_text|>",
          tok_check={"\n\n": [271], "Hello world": [9906, 1917]},
          bs=16, tok_budget=16 * 512, design_s_per_row=[0.15, 0.20], base_files=BASE_FILES)

KN = ("4B", "H3m", "H9", "LL", "H14")
W = CONF["w"]   # H9 / LL / H14
wtxt = " / ".join(f"{n} {x:.3f}" for n, x in zip(("H9", "H5", "H11"), W))
WSRC = {"e1_nested_mode": "E1 nested 가중", "equal_1/3_rule": "같은 가중 1/3 (design.md 나.3 규칙)", "--w": "가중 --w 고정 (틀 점검)"}[CONF["pick"]["source"]]
if CONF["pick"].get("r24"):
    WSRC += " + R24(H11 + 0.2)"
TAGS = ("r_h9_ll_h14", "r_h9_h14", "r_h9_ll", "r_ll_h14", "r_h9", "r_ll", "r_h14")
RD_NAME = dict(H9="H9 fold 5개 평균", LL="H5(Llama) fold 평균", H14="H11(14B) fold 평균")

cfgs = {}
for tag in TAGS:
    c = CONF["cfgs"][tag]
    m = c["mix"]
    assert set(m) == set(KN) and m["4B"] == 0 and m["H3m"] == 0 and abs(sum(m.values()) - 1) < 1e-9, (tag, m)
    assert all(bool(m[k]) == (f"_{k.lower()}" in tag + "_") for k in ("H9", "LL", "H14")), (tag, m)
    desc = " / ".join(f"{RD_NAME[k]} {m[k]:.3f}" for k in ("H9", "LL", "H14") if m[k]) + f" + clean3 X ({WSRC})"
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
src_cells = [dict(c) for c in json.loads(h7_bytes)["cells"]]

# ---------------------------------------------------------------- 셀 0 머리말
head_old = get(0).split("\n>\n", 1)[0] + "\n>\n"
put(0, ("> **v18-H2 · H9 + H11(14B) + H5(Llama) 판독기 앙상블 제출 커널: v16-H7의 LoRA 자리 판독기 앙상블에서 가중 0이던 4B·H3m 추론을 빼고, "
        "Qwen이 아닌 계열 판독기 v16-H5(Llama-3.1-8B base 앞 24층 L24A-Llama, PC 3060 nf4·bf16, 우리가 학습) fold 평균을 더합니다"
        f"({wtxt}, {WSRC}, log 확률 가중 평균을 다시 정규화, 게이트 입력도 섞은 값). 판독기는 H9 → H5 → H11 순서로 돌리고, "
        "H5는 nf4(계산 fp16, 못 미치면 bf16), H11은 fp16으로 첫 fold의 검증 행에서 학습 때 OOF와 1순위 일치(98% 이상)와 넘침(NaN·inf 0)을 잰 뒤 남은 시간에 들어가는 fold만 씁니다. "
        "못 쓴 판독기는 빼고 가중을 다시 정규화합니다(셋 다 못 쓰면 실패). 게이트 뒤 clean3 교차 인코더 X 슬롯, 블렌드 0.2 / 0.6 / 0.2, 회사 게이트, G2 중심화, Sinkhorn은 v15 그대로입니다.**\n>\n"
        "> v16-H7 판(`analysis_v16/H7_ens14b/kernel_h7`)에서 만든 스크립트: `analysis_v18/H2_probe_w08/make_ll.py`. 설계: `analysis_v18/H2_probe_w08/design.md`.\n>\n")
    + get(0)[len(head_old):])

# ---------------------------------------------------------------- 셀 8 설정
s8 = get(8)
old_cfgs = next(l for l in s8.splitlines(keepends=True) if l.startswith("    h3s_cfgs={"))
sub(8, old_cfgs, f"    h3s_cfgs={cfgs!r},\n"
                 "    # v18-H2: 구성 일곱 r_<판독기들>. H3m 준비 셀이 r(판독기 없음), H9·H5·14B 실행 셀이 쓰면 _h9·_ll·_h14를 붙임. 못 쓴 판독기는 빼고 다시 정규화한 가중\n")
old_mix = next(l for l in s8.splitlines(keepends=True) if l.startswith("    h3s_mix={"))
sub(8, old_mix, f"    h3s_mix={cfgs['r_h9_ll_h14']['mix']!r},  # 판독기 가중 (H9·H5·14B 실행 셀이 고른 구성 값으로 다시 넣음)\n")
old_h14min = next(l for l in s8.splitlines(keepends=True) if l.startswith("    h14_min_folds=1,"))
sub(8, old_h14min, old_h14min
    + f"    ll={LL!r},  # v18-H2: H5(Llama-3.1-8B 앞 24층 L24A-Llama) fold 어댑터·OOF(PC nf4·bf16)·구조·입력(BOS 128000·패딩 128001)·몸통 파일 표 (modes = 계산 dtype 차례, GPU마다 nf4 하나)\n"
    "    ll_rest_h=0.25,              # v18-H2: H5 fold 수 = 남은 시간(h3s_budget_h − 경과 − 이 값)에 들어가는 만큼(최대 5). 14B는 그 뒤 자기 규칙\n"
    "    ll_min_folds=1,              # v18-H2: 시간 규칙의 H5 fold 수가 이보다 작으면 H5를 쓰지 않음\n"
    "    r22_h14_folds=3,             # v18-H2 R22(결과 전, v17-H3 design.md 5.2 그대로): 넘칠 때 ≥ 12B(14B)는 fold 3, 7~8B(H9·H5)는 fold 5 — 판독기 수를 fold 수보다 먼저 지킴\n"
    "    r22_h14_fixed_s=300.0,       # R22: H5 시간 규칙이 남겨 둘 14B 몫 = 이 값(14B 몸통 올리기 + 검증 540행, H7 커밋 실행 39초 + 174초) + 3 x (test 행 x 초/행 + 읽기)\n"
    "    r22_h14_s_per_row=0.33,      # R22: 14B 초/행 (H7 커밋 실행 실측 0.3219, fp16 두 장 나누기)\n"
    "    r22_h14_load_s=1.0,          # R22: 14B fold 어댑터 읽기 (H7 실측 0.09초)\n")
old_xT = next(l for l in s8.splitlines(keepends=True) if l.startswith("    b3_x_T="))
sub(8, old_xT, f"    b3_x_T={cfgs['r_h9_ll_h14']['T_full']!r},  # 실행 셀이 고른 구성의 전체 OOF T_p로 바꿈\n")
old_exp = next(l for l in s8.splitlines(keepends=True) if l.startswith("    h3s_expect="))
sub(8, old_exp, f"    h3s_expect={cfgs['r_h9_ll_h14']['expect']!r},  # 실행 셀이 고른 구성 값으로 바꿈\n")

# ---------------------------------------------------------------- 셀 19 (4B 실행) → 자리 표시
put(19, '''# v18-H2: 4B(v9 LoRA) 추론을 뺌 (v16-H7 nested 가중 0, design.md 2·3.2장). 4B 몸통·어댑터를 읽지 않습니다.
# lora_oof·lora_test는 모양만 같은 0 행렬(자리 표시): 판독기 섞기(5장 셀)에서 몫 0이라 빠지고, 게이트·X 셀의 'LoRA 있음' 조건만 그대로 둡니다.
holdout_idx = cv_folds[0][1]  # v3(fold 0 홀드아웃)과 비교할 때 씁니다.
device = pick_device()
base_dir = None
run_lora = False
lora_oof = np.zeros((len(train), K), dtype=np.float32)
lora_test = np.zeros((len(test), K), dtype=np.float32)
print(f"device={device} | v18-H2: 4B 추론 뺌 (lora_oof·lora_test = 0 자리 표시, 몫 0) | {elapsed()}")
''')

# ---------------------------------------------------------------- 셀 25 (H3m 실행) → 앞 정의 원문 + 준비만
s25 = get(25)
cut = "\ntry:\n    import transformers\n    device = pick_device()\n"
assert s25.count(cut) == 1
defs25 = s25.split(cut, 1)[0]
assert defs25.count("\ndef ") == 9 and 'h3k_mark("h3s_start")' in defs25, defs25.count("\ndef ")
put(25, "# v18-H2: H3m 실행 부분을 뺌(v16-H7 nested 가중 0). 아래 정의 아홉(토큰화 잠금·장치·나누기·올리기·내리기·검증 등)은 v16-H7 셀 원문 그대로이고 H9·H5·14B 셀이 씁니다.\n"
    + defs25 + '''
try:   # v18-H2: H9·H5·14B 셀이 쓰는 이름만 만듦 (H3m 몸통·어댑터는 읽지 않음)
    import transformers
    device = pick_device()
    base_dir8 = h3k_find_base()
    assert base_dir8 is not None and (device.type == "cuda" or CFG["force_lora"]), "GPU 또는 Qwen3-8B 베이스 입력이 없습니다."
    devs = h3s_devices()
    C2 = CFG["h3s_cfgs"]
    _fold_pc = np.load(find_optional(CFG["h3k_oof_file"]))["fold"].astype(int)   # H3m OOF의 fold (H9·H5·14B OOF 대조용)
    H3["env"] = dict(torch=torch.__version__, transformers=transformers.__version__, numpy=np.__version__, devices=[str(d) for d in devs],
                     test_rows=len(test), commit=bool(H3K_COMMIT), slot="lora_mix", n_gpu=torch.cuda.device_count() if torch.cuda.is_available() else 0)
    if torch.cuda.is_available():
        H3["env"].update(gpu=[torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())], capability=list(torch.cuda.get_device_capability(0)))
    print("[H3S] 환경:", H3["env"], flush=True)
    h3m_oof = h3m_test = None
    H3["pick"] = dict(mode="none", cfg="r", desc="판독기 없음 (H9·H5·14B 실행 셀이 쓰면 더함)")
    CFG["h3s_mix"] = {k_: 0.0 for k_ in ("4B", "H3m", "H9", "LL", "H14")}   # 판독기를 하나도 못 쓰면 몫이 모두 0 → 블렌드 셀에서 실패
    print(f"[H3] v18-H2: H3m 추론 뺌 | 8B 몸통 {base_dir8} | 장치 {[str(d) for d in devs]} | fold 표 {np.bincount(_fold_pc).tolist()} | {elapsed()}", flush=True)
except Exception as e:  # noqa: BLE001
    print(f"== H3S FAIL == (판독기 준비) {type(e).__name__}: {e}", flush=True)
    raise
h3k_mark("prep8")
h3k_save()
''')

# ---------------------------------------------------------------- 셀 31 섞기 식: H3m 없음, LL 더함, 판독기 없으면 실패
sub(31, '''    T_H3M = best_temperature(h3m_oof, y)
    _rd = [(_mw["4B"], lora_lp, lora_test_lp), (_mw["H3m"], log_softmax_np(h3m_oof, T_H3M), log_softmax_np(h3m_test, T_H3M))]
''', '''    T_H3M = None if h3m_oof is None else best_temperature(h3m_oof, y)   # v18-H2: H3m 추론 뺌 (몫 0)
    assert h3m_oof is not None or not _mw.get("H3m", 0), "H3m 몫이 있는데 H3m 로짓이 없습니다."
    _rd = [(_mw["4B"], lora_lp, lora_test_lp)] + ([] if h3m_oof is None else [(_mw["H3m"], log_softmax_np(h3m_oof, T_H3M), log_softmax_np(h3m_test, T_H3M))])
''')
sub(31, '''    T_H14 = None   # v16-H7: 14B(H11) 판독기 (몫 0이면 뺌)
''', '''    T_LL = None   # v18-H2: H5(Llama) 판독기 (몫 0이면 뺌)
    if _mw.get("LL", 0):
        assert ll_oof is not None and ll_test is not None, "H5 몫이 있는데 H5 로짓이 없습니다."
        T_LL = best_temperature(ll_oof, y)
        _rd.append((_mw["LL"], log_softmax_np(ll_oof, T_LL), log_softmax_np(ll_test, T_LL)))
    T_H14 = None   # v16-H7: 14B(H11) 판독기 (몫 0이면 뺌)
''')
sub(31, '''    _nz = [r_ for r_ in _rd if r_[0]]
''', '''    _nz = [r_ for r_ in _rd if r_[0]]
    if not _nz:   # v18-H2: H9·H5·14B를 모두 못 씀 (4B·H3m은 돌리지 않음)
        print(f"== H3S FAIL == (판독기 없음) 구성 {H3.get('pick')} | 알림 {H3.get('notes')}", flush=True)
        raise RuntimeError("v18-H2: 쓸 수 있는 판독기가 없습니다 (H9·H5·14B 모두 못 씀).")
''')
sub(31, '''    H3["mix"] = dict(w=dict(_mw), T_4B=float(T_LORA), T_H3M=float(T_H3M), T_H9=None if T_H9 is None else float(T_H9), T_H14=None if T_H14 is None else float(T_H14))
    print(f"LoRA 자리 = 판독기 앙상블 " + " / ".join(f"{n_} {w_:.2f}" for n_, w_ in _mw.items()) + f" (H3m 온도 {T_H3M}, H9 온도 {T_H9}, 14B 온도 {T_H14}, 구성 {H3.get('pick')})")
''', '''    H3["mix"] = dict(w=dict(_mw), T_4B=float(T_LORA), T_H3M=None if T_H3M is None else float(T_H3M), T_H9=None if T_H9 is None else float(T_H9),
                     T_LL=None if T_LL is None else float(T_LL), T_H14=None if T_H14 is None else float(T_H14))
    print(f"LoRA 자리 = 판독기 앙상블 " + " / ".join(f"{n_} {w_:.3f}" for n_, w_ in _mw.items()) + f" (H9 온도 {T_H9}, H5 온도 {T_LL}, 14B 온도 {T_H14}, 구성 {H3.get('pick')})")
''')

# ---------------------------------------------------------------- 14B 실행 셀 (v16-H7 셀 29): R22 fold 수 (넘치면 3)
sub(29, '''    _k = min(len(_ks), sum(_fit.values()))
''', '''    _kfit = min(len(_ks), sum(_fit.values()))
    _k = _kfit if _kfit >= len(_ks) else min(_kfit, CFG["r22_h14_folds"])   # v18-H2 R22: 5개가 안 들어가면 fold 3(들어가는 것이 3보다 적으면 그만큼)
''')
sub(29, '''    H3["h14"]["k_rule"] = dict(avail_h=_avail_h, s_per_row''', '''    H3["h14"]["k_rule"] = dict(avail_h=_avail_h, k_fit=_kfit, r22_cap=CFG["r22_h14_folds"], s_per_row''')

# ---------------------------------------------------------------- 요약 셀: H5 기록, 판독기 합 예상
sub(45, '''try:   # v16-H7: 14B 기록
''', '''try:   # v18-H2: H5 기록
    _ll = H3.get("ll", {})
    print(f"[H3] H5: 씀 {_ll.get('used')} | 계산 {_ll.get('mode')} 시도 {[(t_['mode'], t_['ok']) for t_ in _ll.get('tries', [])]} | 구성 {H3.get('pick')} | 몸통 파일 {(_ll.get('base_files') or {}).get('ok')} | 토크나이저 {(_ll.get('tok') or {}).get('ok')} | 검증 "
          + str({u: (v.get("re_top1_agree"), v.get("re_s", 0) / max(v.get("re_rows", 1), 1), v.get("re_zero_rows"), v.get("re_h_nonfinite"), v.get("re_h_maxabs")) for u, v in _ll.get("check", {}).items()})
          + f" | fold 수 규칙 {_ll.get('k_rule')} | 끝낸 fold {_ll.get('folds_done')} 건너뜀 {len(_ll.get('skipped', []))} 뺌 {_ll.get('dropped')} | 숨은 test H5 fold 5개 예상 {_ll.get('rerun_est_h')} | GPU 최대 할당 {_ll.get('peak_alloc_gib')}")
except Exception as e:  # noqa: BLE001
    H3["notes"].append(f"H3S CHECK FAILED (H5 기록): {type(e).__name__}: {str(e)[:200]}")
    print(H3["notes"][-1], flush=True)
try:   # v16-H7: 14B 기록
''')
sub(45, '''        print("[H7] 숨은 test 판독기 추론 합 예상(H3m + H9 + 14B fold 5개, 검증 행 속도): " + str({N: round(sum(float(d_.get(N, float("nan"))) for d_ in (H3.get("rerun_est_h", {}), H3.get("h9", {}).get("rerun_est_h", {}), _h14["rerun_est_h"])), 2) for N in _h14["rerun_est_h"]})
              + " 시간 (n-gram·4B·DeBERTa·X 약 1.5 ~ 2.0시간은 따로, (b″) 실측)")
''', '''        print("[H3] 숨은 test 판독기 추론 합 예상(H9 + H5 + 14B fold 5개씩, 검증 행 속도): " + str({N: round(sum(float(d_.get(N, float("nan"))) for d_ in (H3.get("h9", {}).get("rerun_est_h", {}), H3.get("ll", {}).get("rerun_est_h", {}), _h14["rerun_est_h"])), 2) for N in _h14["rerun_est_h"]})
              + " 시간 (n-gram·DeBERTa·X 약 0.8시간, 몸통 읽기·검증은 따로)")
''')

# ---------------------------------------------------------------- 새 셀: H5 실행 (H9 실행 셀 뒤, 14B 마크다운 앞)
RUN_LL = (HERE / "h2_cell_ll.py").read_text(encoding="utf-8")
assert RUN_LL.startswith("# v18-H2: H5(Llama-3.1-8B base 앞 24층 L24A-Llama) 판독기 test 추론")
MD_LL = ("## 4-2e. H5 Llama 판독기 (v18-H2)\n\nv16-H5(Llama-3.1-8B base 앞 24층 L24A-Llama, 깊이 [2, 4, 6, 8, 12, 16, 20, 24], PC 3060 nf4·bf16)의 fold 어댑터를 얹어 test 로짓을 내고 평균합니다. "
         "몸통은 우리 비공개 데이터셋의 Meta 공식 Llama-3.1-8B base 사본(Built with Llama)을 nf4(계산 fp16, 검증이 못 미치면 bf16)로 GPU마다 하나 싣습니다. "
         "입력은 학습과 같게 BOS 128000 + 지문 + 빈 줄 + 지문, 패딩 128001입니다. "
         "첫 fold의 검증 행으로 학습 때 OOF와 1순위 일치·넘침을 잰 뒤 쓸지 정하고, 남은 시간에 들어가는 만큼만 fold를 돌립니다. 못 쓰면 H5 없이 갑니다. 섞는 것은 5장 블렌드 셀입니다.\n")
cells.insert(28, new_cell("code", RUN_LL))
cells.insert(28, new_cell("markdown", MD_LL))
for c in cells:
    if c["cell_type"] == "code":
        ast.parse("".join(c["source"]))
        c["outputs"], c["execution_count"] = [], None
name = "ntl-v18-h2-ll"
kdir = HERE / ("kernel_ll_standin" if STANDIN else "kernel_ll")
kdir.mkdir(parents=True, exist_ok=True)
path = kdir / f"{name}.ipynb"
path.write_text(json.dumps(nb, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
md5 = hashlib.md5(path.read_bytes()).hexdigest()
print(f"######## H3 저장: {path.relative_to(ROOT)} md5 {md5} | 셀 {len(cells)}개 | 설정 {CONF_NAME} (가짜 H5 {STANDIN}) | 가중 {wtxt} ({CONF['pick']['source']})")

# v16-H7 대비: 바뀐 셀과 diff, 나머지는 한 글자도 같음
added = {28, 29}
rest = [c for i, c in enumerate(cells) if i not in added]
assert len(rest) == len(src_cells) == 47
changed = [i for i, (a, b) in enumerate(zip(src_cells, rest)) if a["source"] != b["source"]]
for i in changed:
    d = list(difflib.unified_diff("".join(src_cells[i]["source"]).splitlines(), "".join(rest[i]["source"]).splitlines(), lineterm="", n=0))
    print(f"-- v16-H7 셀 {i} diff (줄은 앞 300자)\n" + "\n".join(l_[:300] for l_ in d[2:]))
print(f"== H3 v16-H7 대비 바뀐 셀 {changed}, 새 셀 위치(새 번호) {sorted(added)}")
assert changed == [0, 8, 19, 25, 29, 31, 45], changed

# 메타데이터 (v16-H7 스크립트 커널 메타에서)
meta = json.loads(H7META.read_text(encoding="utf-8"))
assert "docker_image" not in meta and meta["kernel_type"] == "script", "v16-H7 메타가 예상과 다릅니다."
meta.update(id=f"{OWN}/{name}", title=name, code_file=path.name, kernel_type="notebook")
meta["dataset_sources"] = meta["dataset_sources"] + [LL_BASE_DS, LL_DS]
assert meta["is_private"] is True and meta["enable_gpu"] is True and meta["enable_internet"] is False and meta["competition_sources"] == ["name-that-llm"]
assert meta["machine_shape"] == "NvidiaTeslaT4" and "docker_image" not in meta
assert meta["kernel_sources"] == [] and all(d.split("/")[0] == OWN for d in meta["dataset_sources"]), "우리 계정 밖의 dataset 입력이 있습니다."
assert all(m.startswith("qwen-lm/qwen-3/Transformers/") for m in meta["model_sources"]), "Qwen 공식 원본 밖의 model 입력이 있습니다."
(kdir / "kernel-metadata.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
print(json.dumps(meta, indent=2, ensure_ascii=False))
# 스크립트 커널 판 (v16-H2·H7: 노트북 커널은 새 슬러그도 QUEUED, 스크립트 커널은 바로 RUNNING) — 코드 셀을 순서대로 이은 것, 코드는 노트북과 같음
sname = name + "-s"
sdir = HERE / ("kernel_ll_s_standin" if STANDIN else "kernel_ll_s")
sdir.mkdir(parents=True, exist_ok=True)
code_cells = [(i, "".join(c["source"])) for i, c in enumerate(cells) if c["cell_type"] == "code"]
script = (f"# {sname}: {path.name}(md5 {md5})의 코드 셀 {len(code_cells)}개를 순서대로 이은 스크립트 커널입니다. 만든 곳: analysis_v18/H2_probe_w08/make_ll.py\n"
          + "".join(f"\n# ======== 노트북 셀 {i} ========\n{src}\n" for i, src in code_cells))
ast.parse(script)
spath = sdir / f"{sname}.py"
spath.write_text(script, encoding="utf-8")
smeta = dict(meta, id=f"{OWN}/{sname}", title=sname, code_file=spath.name, kernel_type="script")
(sdir / "kernel-metadata.json").write_text(json.dumps(smeta, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
print(f"######## H3 스크립트 판 저장: {spath.relative_to(ROOT)} md5 {hashlib.md5(spath.read_bytes()).hexdigest()} | 코드 셀 {len(code_cells)}개 | id {smeta['id']} kernel_type script")
assert H7NB.read_bytes() == h7_bytes, "v16-H7 노트북이 바뀌었습니다."
print(f"v16-H7 노트북 md5 (바꾸지 않음): {hashlib.md5(h7_bytes).hexdigest()}")
print("make_ll 끝")
