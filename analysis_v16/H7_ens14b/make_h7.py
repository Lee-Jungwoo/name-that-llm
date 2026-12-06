"""v16-H7 제출 커널 만들기 (design.md 4장): (b″) 노트북(kernel_b3, push·제출한 판, 읽기만)에 14B(H11) 판독기를 더합니다.

  kernel_h7/ntl-v16-h7.ipynb  LoRA 자리 = lsm(Σ w · 판독기) (4B fold 평균, H3m 두 시드 fold 10개 평균, H9 fold 5개 평균, H11 fold k개 평균; 각자 OOF 온도, 게이트 입력도 섞은 값)
                              + 게이트 뒤 clean3 X. 가중·X T·OOF 기대값 = select_h7.py
  H11(Qwen3-14B-Base 앞 27층 L27A, Colab bf16, 우리가 학습)은 CFG h14.mode대로 올림: fp16-split(fp16 몸통을 T4 두 장에 나눔, device_map) / nf4-fp16(GPU마다 하나).
  H9 단계가 끝나 모델을 내린 뒤 14B를 올리고, 단위마다 첫 fold의 검증 행을 계산해 H11 OOF(bf16)와 1순위 일치·넘침을 잽니다.
  일치 ≥ 0.98, 넘침 0이고 시간 규칙의 fold 수 k ≥ 1이면 14B fold k개 test 추론 → 구성 <그때 구성>_h14, 아니면(또는 14B 단계 오류) 14B 없이 (b″) 구성 그대로.

(b″)에서 바꾸는 곳 (모두 문자열 치환 1번씩, 나머지 셀은 (b″)와 한 글자도 같음을 assert):
  셀 0 머리말, 셀 8 설정(4B 베이스 찾기 경계, 구성 여덟, 가중 dict H14 자리, 14B 설정·여유 시간), 새 셀 둘(마크다운, 14B 실행) = H9 실행 셀(27) 뒤,
  셀 29 판독기 섞기 식(H14 더함), 요약 셀 끝 14B 기록, 메타데이터(id, H11 데이터셋, 14B 모델).

사용: .venv/bin/python -I analysis_v16/H7_ens14b/make_h7.py [h7_config.json|h7_config_standin.json] [fp16-split|nf4-fp16] > analysis_v16/H7_ens14b/logs/make_h7.log
  standin 설정으로 만들면 kernel_h7_standin/ 에 만들고 push하지 않습니다(CPU 점검용 틀).
"""
import ast
import difflib
import hashlib
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
CONF_NAME = sys.argv[1] if len(sys.argv) > 1 else "h7_config.json"
MODE14 = sys.argv[2] if len(sys.argv) > 2 else "fp16-split"
assert MODE14 in ("fp16-split", "nf4-fp16"), MODE14
CONF = json.loads((HERE / CONF_NAME).read_text(encoding="utf-8"))
STANDIN = bool(CONF["standin"])
assert STANDIN == ("standin" in CONF_NAME), CONF_NAME
B3NB = ROOT / "analysis_v15/H3s_kernel/kernel_b3/ntl-v15-h3s-b3.ipynb"
B3META = ROOT / "analysis_v15/H3s_kernel/kernel_b3/kernel-metadata.json"
B3_MD5 = "fd956e59b28c134e5afde9fd6f6fa12c"
b3_bytes = B3NB.read_bytes()
assert hashlib.md5(b3_bytes).hexdigest() == B3_MD5, "(b″) 노트북이 push한 판과 다릅니다."
B3CONF = json.loads((ROOT / "analysis_v15/H3s_kernel/h3s_b3_config.json").read_text(encoding="utf-8"))
assert CONF["b3_config_md5"] == hashlib.md5((ROOT / "analysis_v15/H3s_kernel/h3s_b3_config.json").read_bytes()).hexdigest()
OWN = "blkbeansoymilk"
H11_DS = f"{OWN}/ntl-v15-h11-weights"
M14 = "qwen-lm/qwen-3/Transformers/14b-base/1"
H14 = dict(file="ntl_lora_v15h11_fold{k}_s42.pt", seed=42, oof_file="ntl_lora_v15h11_oof.npz", mode=MODE14, split_last_gpu0=12,
           struct="L27A", keep_layers=27, depths=[2, 4, 6, 8, 12, 16, 20, 27], lora_pool_mode="full",
           n_lora=108, trainable=14974994, hidden=5120, layers_orig=40, n_linear4bit=189,
           # S1 msg_e924b28f49f9: 배치는 길이순 16행, 폭 x 행 수 > 16 x 640이면 반으로 쪼갬(H2 1차: 16x768 합성 배치만 GPU 0 OOM), 그래도 OOM이면 그 배치만 반으로 다시.
           bs=16, tok_budget=16 * 640, h2_s_per_row=0.3152,
           # 토크나이저: Kaggle 14B tokenizer_config.json(md5 064a4c8b…)이 H11 학습 때(5a655ca7…)와 달라 우리 데이터셋의 H11 파일 두 개를 씀(HF Qwen/Qwen3-14B-Base 공식 파일).
           tok_files={"ntl_v15h11_tokenizer.json": ["tokenizer.json", "3f99a313c3754208a7f3acfccadc53cd"],
                      "ntl_v15h11_tokenizer_config.json": ["tokenizer_config.json", "5a655ca7878bcd7dd398020de8f7df9b"]}, tok_cmp_rows=200)

W = CONF["w"]
wtxt = " / ".join(f"{n} {x:.2f}" for n, x in zip(("4B", "H3m", "H9", "H14"), W))
WSRC = {"e1_nested_mode": "E1 nested 가중", "equal_1/4": "같은 가중 1/4 (design.md 3장 규칙)", "--w": "가중 --w 고정 (틀 점검)"}[CONF["pick"]["source"]]
P42, P1042 = "ntl_lora_v15h3_fold{k}_s42.pt", "ntl_lora_v15h3_fold{k}_s1042.pt"
SEEDS = dict(ii=[[42, P42], [1042, P1042]], i=[[42, P42]])
OOFF = dict(ii="ntl_lora_v15h3m_mean2_oof.npz", i="ntl_lora_v15h3m_s42_oof.npz")


def desc(tag):
    h3 = {"ii": "H3m 두 시드 fold 10개 평균", "i": "H3m seed 42 fold 5개 평균"}[tag.split("_")[0]]
    m = CONF["cfgs"][tag]["mix"]
    parts = [f"4B {m['4B']:.3f}", f"{h3} {m['H3m']:.3f}"] + ([f"H9 fold 5개 평균 {m['H9']:.3f}"] if m["H9"] else []) + ([f"H11(14B) fold 평균 {m['H14']:.3f}"] if m["H14"] else [])
    src = "(b″) 상수 그대로" if CONF["cfgs"][tag].get("from_b3") else WSRC
    return " / ".join(parts) + f" + clean3 X ({src})"


cfgs = {}
for tag in ("ii", "i", "ii_h9", "i_h9", "ii_h14", "i_h14", "ii_h9_h14", "i_h9_h14"):
    c = CONF["cfgs"][tag]
    h = tag.split("_")[0]
    assert set(c["mix"]) == {"4B", "H3m", "H9", "H14"} and abs(sum(c["mix"].values()) - 1) < 1e-9, (tag, c["mix"])
    assert bool(c["mix"]["H9"]) == ("_h9" in tag) and bool(c["mix"]["H14"]) == tag.endswith("_h14"), (tag, c["mix"])
    if c.get("from_b3"):   # 14B 없는 넷 = (b″) 노트북에 들어간 값 그대로
        b = B3CONF["cfgs"][tag]
        assert c["T_full"] == b["T_full"] and c["expect"] == b["expect"] and {k: v for k, v in c["mix"].items() if k != "H14"} == b["mix"], tag
    cfgs[tag] = dict(seeds=SEEDS[h], oof_file=OOFF[h], mix=c["mix"], h9="_h9" in tag, h14=tag.endswith("_h14"), T_full=c["T_full"], expect=c["expect"], desc=desc(tag))

nb = json.loads(b3_bytes)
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


assert len(cells) == 45 and get(0).startswith("> **v15-H3s(b″) · 4B + H3m + H9 판독기 앙상블 제출 커널") and get(8).startswith("import gc, glob, json")
assert get(27).startswith("# v15-H3s(b″): H9 판독기 test 추론") and get(29).startswith("import itertools") and get(43).startswith("# v15-H3s: 요약")
assert get(18).startswith("import torch") and "for wanted in CFG[\"base_preference\"]:\n        for path in found:\n            if wanted in path:" in get(18)
src_cells = [dict(c) for c in json.loads(b3_bytes)["cells"]]

# ---------------------------------------------------------------- 셀 0 머리말
head_old = get(0).split("\n>\n", 1)[0] + "\n>\n"
put(0, ("> **v16-H7 · 4B + 8B(H3m·H9) + 14B(H11) 판독기 앙상블 제출 커널: (b″)의 LoRA 자리 판독기 앙상블(4B fold 평균, H3m 두 시드 fold 10개 평균, H9 fold 5개 평균)에 "
        "H11(Qwen3-14B-Base 앞 27층 L27A, Colab bf16, 우리가 학습) fold 평균을 넷째 판독기로 더합니다"
        f"({wtxt}, {WSRC}, log 확률 가중 평균을 다시 정규화, 게이트 입력도 섞은 값). 게이트 뒤 clean3 교차 인코더 X 슬롯 재분배는 (b″) 그대로입니다. "
        f"14B 몸통은 {'fp16을 T4 두 장에 나눠 싣고(device_map: GPU 0 = 임베딩 + 층 0~12, GPU 1 = 층 13~26 + 머리)' if MODE14 == 'fp16-split' else 'nf4(계산 fp16)로 GPU마다 하나 싣고'}, "
        "첫 fold의 검증 행으로 bf16 OOF와 1순위 일치(98% 이상)와 fp16 넘침(NaN·inf 0)을 잽니다. 남은 시간으로 14B fold 수를 줄이고(시간 규칙), "
        "못 쓰면 14B 없이 (b″) 구성 그대로 냅니다. 블렌드 0.2 / 0.6 / 0.2, 회사 게이트, G2 중심화, Sinkhorn은 v15 그대로입니다.**\n>\n"
        "> (b″) 판(`analysis_v15/H3s_kernel/kernel_b3`)에서 만든 스크립트: `analysis_v16/H7_ens14b/make_h7.py`. 설계: `analysis_v16/H7_ens14b/design.md`.\n>\n")
    + get(0)[len(head_old):])

# ---------------------------------------------------------------- 셀 8 설정
s8 = get(8)
sub(8, '    base_preference=["4b-base", "8b-base", "1.7b-base", "0.6b-base"],',
    '    base_preference=["/4b-base/", "/8b-base/", "/1.7b-base/", "/0.6b-base/"],  # v16-H7: 경로 조각 경계 (14B 입력 …/14b-base/1에도 "4b-base"가 들어 있음)')
old_cfgs = next(l for l in s8.splitlines(keepends=True) if l.startswith("    h3s_cfgs={"))
sub(8, old_cfgs, f"    h3s_cfgs={cfgs!r},\n"
                 "    # v16-H7: 구성 여덟. H3m 실행 셀이 ii/i, H9 실행 셀이 <그 구성>_h9, 14B 실행 셀이 <그 구성>_h14로 바꿈. mix = 판독기 가중 (몫 0은 뺌)\n")
old_mix = next(l for l in s8.splitlines(keepends=True) if l.startswith("    h3s_mix={"))
sub(8, old_mix, f"    h3s_mix={cfgs['ii_h9_h14']['mix']!r},  # 판독기 가중 (H3m·H9·14B 실행 셀이 고른 구성 값으로 다시 넣음)\n")
sub(8, "    h3s_h9_rest_h=0.25,          # H9 추론 뒤 남은 구간 여유 (H9 시간 예상에 더함, 예산은 h3s_budget_h)\n",
    "    h3s_h9_rest_h=0.25,          # H9 추론 뒤 남은 구간 여유 (H9 시간 예상에 더함, 예산은 h3s_budget_h)\n"
    f"    h14={H14!r},  # v16-H7: 14B(H11) fold 어댑터·OOF(bf16 Colab)·구조·몸통 방식 (mode fp16-split = 두 장 나누기, nf4-fp16 = GPU마다 하나)\n"
    "    h14_rest_h=0.25,             # v16-H7: 14B 추론 뒤 남은 구간(블렌드·게이트·X·제출) 여유. 14B fold 수 = 남은 시간(h3s_budget_h − 경과 − 이 값)에 들어가는 만큼(최대 5)\n"
    "    h14_min_folds=1,             # v16-H7: 시간 규칙의 fold 수가 이보다 작으면 14B를 쓰지 않음\n")
sub(8, f"    b3_x_T={B3CONF['cfgs']['ii_h9']['T_full']!r},  # 실행 셀이 고른 구성의 전체 OOF T_p로 바꿈\n",
    f"    b3_x_T={cfgs['ii_h9_h14']['T_full']!r},  # 실행 셀이 고른 구성의 전체 OOF T_p로 바꿈\n")
sub(8, f"    h3s_expect={B3CONF['cfgs']['ii_h9']['expect']!r},  # 실행 셀이 고른 구성 값으로 바꿈\n",
    f"    h3s_expect={cfgs['ii_h9_h14']['expect']!r},  # 실행 셀이 고른 구성 값으로 바꿈\n")

# ---------------------------------------------------------------- 새 셀: 14B 실행
RUN_H14 = (HERE / "h7_cell_h14.py").read_text(encoding="utf-8")
assert RUN_H14.startswith("# v16-H7: 14B(H11) 판독기 test 추론")
MD_H14 = ("## 4-2d. 14B 판독기 (v16-H7)\n\nv15-H11(Qwen3-14B-Base 앞 27층 L27A, 깊이 [2, 4, 6, 8, 12, 16, 20, 27], Colab bf16)의 fold 어댑터를 얹어 test 로짓을 내고 평균합니다. "
          "몸통은 설정 h14.mode대로 fp16 두 장 나누기 또는 GPU마다 nf4입니다. 첫 fold의 검증 행으로 bf16 OOF와 1순위 일치·fp16 넘침을 잰 뒤 쓸지 정하고, "
          "남은 시간에 들어가는 만큼만 fold를 돌립니다. 못 쓰면 14B 없이 (b″) 구성으로 갑니다. 섞는 것은 5장 블렌드 셀입니다.\n")

# ---------------------------------------------------------------- 셀 29 섞기 식: H14 더함
sub(29, '''        _rd.append((_mw["H9"], log_softmax_np(h9_oof, T_H9), log_softmax_np(h9_test, T_H9)))
    _nz = [r_ for r_ in _rd if r_[0]]
''', '''        _rd.append((_mw["H9"], log_softmax_np(h9_oof, T_H9), log_softmax_np(h9_test, T_H9)))
    T_H14 = None   # v16-H7: 14B(H11) 판독기 (몫 0이면 뺌)
    if _mw.get("H14", 0):
        assert h14_oof is not None and h14_test is not None, "14B 몫이 있는데 14B 로짓이 없습니다."
        T_H14 = best_temperature(h14_oof, y)
        _rd.append((_mw["H14"], log_softmax_np(h14_oof, T_H14), log_softmax_np(h14_test, T_H14)))
    _nz = [r_ for r_ in _rd if r_[0]]
''')
sub(29, '''    H3["mix"] = dict(w=dict(_mw), T_4B=float(T_LORA), T_H3M=float(T_H3M), T_H9=None if T_H9 is None else float(T_H9))
    print(f"LoRA 자리 = 판독기 앙상블 " + " / ".join(f"{n_} {w_:.2f}" for n_, w_ in _mw.items()) + f" (H3m 온도 {T_H3M}, H9 온도 {T_H9}, 구성 {H3.get('pick')})")
''', '''    H3["mix"] = dict(w=dict(_mw), T_4B=float(T_LORA), T_H3M=float(T_H3M), T_H9=None if T_H9 is None else float(T_H9), T_H14=None if T_H14 is None else float(T_H14))
    print(f"LoRA 자리 = 판독기 앙상블 " + " / ".join(f"{n_} {w_:.2f}" for n_, w_ in _mw.items()) + f" (H3m 온도 {T_H3M}, H9 온도 {T_H9}, 14B 온도 {T_H14}, 구성 {H3.get('pick')})")
''')

# ---------------------------------------------------------------- 요약 셀 끝: 14B 기록
sub(43, 'h3k_save()\nprint("== H3S DONE ==", flush=True)\n',
    '''try:   # v16-H7: 14B 기록
    _h14 = H3.get("h14", {})
    print(f"[H7] 14B: 씀 {_h14.get('used')} | 방식 {CFG['h14']['mode']} | 구성 {H3.get('pick')} | 검증 " + str({u: (v.get("re_top1_agree"), v.get("re_s", 0) / max(v.get("re_rows", 1), 1), v.get("re_zero_rows"), v.get("re_h_nonfinite"), v.get("re_h_maxabs")) for u, v in _h14.get("check", {}).items()})
          + f" | fold 수 규칙 {_h14.get('k_rule')} | 끝낸 fold {_h14.get('folds_done')} 건너뜀 {len(_h14.get('skipped', []))} 뺌 {_h14.get('dropped')} | 숨은 test 14B fold 5개 예상 {_h14.get('rerun_est_h')} | GPU 최대 할당 {_h14.get('peak_alloc_gib')}")
    if _h14.get("rerun_est_h"):
        print("[H7] 숨은 test 판독기 추론 합 예상(H3m + H9 + 14B fold 5개, 검증 행 속도): " + str({N: round(sum(float(d_.get(N, float("nan"))) for d_ in (H3.get("rerun_est_h", {}), H3.get("h9", {}).get("rerun_est_h", {}), _h14["rerun_est_h"])), 2) for N in _h14["rerun_est_h"]})
              + " 시간 (n-gram·4B·DeBERTa·X 약 1.5 ~ 2.0시간은 따로, (b″) 실측)")
except Exception as e:  # noqa: BLE001
    H3["notes"].append(f"H3S CHECK FAILED (14B 기록): {type(e).__name__}: {str(e)[:200]}")
    print(H3["notes"][-1], flush=True)
h3k_save()
print("== H3S DONE ==", flush=True)
''')

# ---------------------------------------------------------------- 넣기, 문법, 저장
cells.insert(28, new_cell("code", RUN_H14))
cells.insert(28, new_cell("markdown", MD_H14))
for c in cells:
    if c["cell_type"] == "code":
        ast.parse("".join(c["source"]))
        c["outputs"], c["execution_count"] = [], None
name = "ntl-v16-h7"
kdir = HERE / ("kernel_h7_standin" if STANDIN else "kernel_h7")
kdir.mkdir(parents=True, exist_ok=True)
path = kdir / f"{name}.ipynb"
path.write_text(json.dumps(nb, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
md5 = hashlib.md5(path.read_bytes()).hexdigest()
print(f"######## H7 저장: {path.relative_to(ROOT)} md5 {md5} | 셀 {len(cells)}개 | 설정 {CONF_NAME} (가짜 H11 {STANDIN}) | 가중 {wtxt} ({CONF['pick']['source']}) | 14B 방식 {MODE14}")

# (b″) 대비: 바뀐 셀과 diff, 나머지는 한 글자도 같음
added = {28, 29}
rest = [c for i, c in enumerate(cells) if i not in added]
assert len(rest) == len(src_cells) == 45
changed = [i for i, (a, b) in enumerate(zip(src_cells, rest)) if a["source"] != b["source"]]
for i in changed:
    d = list(difflib.unified_diff("".join(src_cells[i]["source"]).splitlines(), "".join(rest[i]["source"]).splitlines(), lineterm="", n=0))
    print(f"-- (b″) 셀 {i} diff (줄은 앞 300자)\n" + "\n".join(l_[:300] for l_ in d[2:]))
print(f"== H7 (b″) 대비 바뀐 셀 {changed}, 새 셀 위치(새 번호) {sorted(added)}")
assert changed == [0, 8, 29, 43], changed

# 메타데이터
meta = json.loads(B3META.read_text(encoding="utf-8"))
assert "docker_image" not in meta, "(b″) 메타에 docker_image가 있습니다."
meta.update(id=f"{OWN}/{name}", title=name, code_file=path.name)
meta["dataset_sources"] = meta["dataset_sources"] + [H11_DS]
meta["model_sources"] = meta["model_sources"] + [M14]
assert meta["is_private"] is True and meta["enable_gpu"] is True and meta["enable_internet"] is False and meta["competition_sources"] == ["name-that-llm"]
assert meta["machine_shape"] == "NvidiaTeslaT4" and "docker_image" not in meta
assert meta["kernel_sources"] == [] and all(d.split("/")[0] == OWN for d in meta["dataset_sources"]), "우리 계정 밖의 dataset 입력이 있습니다."
assert all(m.startswith("qwen-lm/qwen-3/Transformers/") for m in meta["model_sources"]), "Qwen 공식 원본 밖의 model 입력이 있습니다."
(kdir / "kernel-metadata.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
print(json.dumps(meta, indent=2, ensure_ascii=False))
# 스크립트 커널 판 (v16-H2 12-07: 노트북 커널은 새 슬러그도 QUEUED, 같은 메타 스크립트 커널은 바로 RUNNING) — 코드 셀을 순서대로 이은 것, 코드는 노트북과 같음
sname = name + "-s"
sdir = HERE / ("kernel_h7_s_standin" if STANDIN else "kernel_h7_s")
sdir.mkdir(parents=True, exist_ok=True)
code_cells = [(i, "".join(c["source"])) for i, c in enumerate(cells) if c["cell_type"] == "code"]
script = (f"# {sname}: {path.name}(md5 {md5})의 코드 셀 {len(code_cells)}개를 순서대로 이은 스크립트 커널입니다. 만든 곳: analysis_v16/H7_ens14b/make_h7.py\n"
          + "".join(f"\n# ======== 노트북 셀 {i} ========\n{src}\n" for i, src in code_cells))
ast.parse(script)
spath = sdir / f"{sname}.py"
spath.write_text(script, encoding="utf-8")
smeta = dict(meta, id=f"{OWN}/{sname}", title=sname, code_file=spath.name, kernel_type="script")
(sdir / "kernel-metadata.json").write_text(json.dumps(smeta, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
print(f"######## H7 스크립트 판 저장: {spath.relative_to(ROOT)} md5 {hashlib.md5(spath.read_bytes()).hexdigest()} | 코드 셀 {len(code_cells)}개 | id {smeta['id']} kernel_type script")
assert B3NB.read_bytes() == b3_bytes, "(b″) 노트북이 바뀌었습니다."
print(f"(b″) 노트북 md5 (바꾸지 않음): {hashlib.md5(b3_bytes).hexdigest()}")
print("make_h7 끝")
