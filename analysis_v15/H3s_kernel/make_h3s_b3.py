"""v15-H3s (b″) 제출 커널 만들기 (design.md 9장): (b′) 노트북(kernel_b2, push·제출한 판, 읽기만)을 바탕으로 H9 판독기를 더합니다.

  kernel_b3/ntl-v15-h3s-b3.ipynb  LoRA 자리 = lsm(w4 · 4B fold 평균 + w8 · H3m 두 시드 fold 10개 평균 + w9 · H9 fold 5개 평균) (각자 OOF 온도, 게이트 입력도 섞은 값)
                                  + 게이트 뒤 clean3 X. 가중·X T·OOF 기대값 = select_h3s_b3.py (E1 next의 nested 가중)
  H9(Qwen3-8B-Base 앞 18층 L18A, Colab bf16 2 epoch, 우리가 학습)은 양자화 없이 몸통 fp16, 계산 fp16 autocast (h3k_build mode "fp16").
  H3m 단계가 끝나 모델을 내린 뒤 같은 두 GPU에 H9 몸통을 올리고, GPU마다 첫 fold의 검증 행을 계산해 H9 OOF(bf16)와 1순위 일치를 잽니다.
  일치 ≥ h3s_fp16_min_agree이고 시간 예상이 예산 안이면 H9 fold 5개 test 추론 → 구성 <H3m 구성>_h9, 아니면(또는 H9 단계 오류) H9 없이 (b′) 구성 그대로.

(b′)에서 바꾸는 곳 (모두 문자열 치환 1번씩, 나머지 셀은 (b′)와 한 글자도 같음을 assert):
  셀 0 머리말, 셀 8 설정(구성 넷·판독기 가중 dict·H9 자리·H3m 단계 여유 시간), 셀 25 (H3m 실행) CFG.update 한 줄(h3s_mix_w8 → h3s_mix),
  새 셀 둘(마크다운, H9 실행) = 셀 25 뒤, 셀 27 판독기 섞기 식(판독기 셋, 몫 0은 뺌 = ntl_eval config()), 요약 셀 끝 H9 기록 몇 줄, 메타데이터(id, H9 데이터셋).

사용: .venv/bin/python -I analysis_v15/H3s_kernel/make_h3s_b3.py [h3s_b3_config.json|h3s_b3_config_standin.json] > analysis_v15/H3s_kernel/logs/make_h3s_b3.log
  standin 설정으로 만들면 kernel_b3_standin/ 에 만들고 push하지 않습니다(CPU 점검용 틀).
"""
import ast
import difflib
import hashlib
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
CONF_NAME = sys.argv[1] if len(sys.argv) > 1 else "h3s_b3_config.json"
CONF = json.loads((HERE / CONF_NAME).read_text(encoding="utf-8"))
STANDIN = bool(CONF["standin"])
assert STANDIN == ("standin" in CONF_NAME), CONF_NAME
B2NB = HERE / "kernel_b2/ntl-v15-h3s-b2.ipynb"
B2META = HERE / "kernel_b2/kernel-metadata.json"
B2_MD5 = "2b7c6009201e7e2ce7bc98f6cd347a79"
b2_bytes = B2NB.read_bytes()
assert hashlib.md5(b2_bytes).hexdigest() == B2_MD5, "(b′) 노트북이 push한 판과 다릅니다."
OWN = "blkbeansoymilk"
H9_DS = f"{OWN}/ntl-v15-h9-weights"
H9_FILE, H9_OOF = "ntl_lora_v15h9_fold{k}_s42.pt", "ntl_lora_v15h9_oof.npz"

P42, P1042 = "ntl_lora_v15h3_fold{k}_s42.pt", "ntl_lora_v15h3_fold{k}_s1042.pt"
W = CONF["w"]
wtxt = " / ".join(f"{n} {x:.2f}" for n, x in zip(("4B", "H3m", "H9"), W))
WSRC = "E1 next nested 가중" if CONF["pick"]["source"] == "e1_nested_mode" else ("같은 가중 1/3 고정, S1 msg_ad5f6b3e12bf" if all(abs(x - 1 / 3) < 1e-6 for x in W) else "가중 --w 고정")
SEEDS = dict(ii=[[42, P42], [1042, P1042]], i=[[42, P42]])
OOFF = dict(ii="ntl_lora_v15h3m_mean2_oof.npz", i="ntl_lora_v15h3m_s42_oof.npz")
DESC = dict(ii_h9=f"4B / H3m 두 시드 fold 10개 평균 / H9 fold 5개 평균 = {wtxt} + clean3 X ({WSRC})",
            i_h9=f"4B / H3m seed 42 fold 5개 평균 / H9 fold 5개 평균 = {wtxt} + clean3 X (H3m fp16 검증 미달 대체)",
            ii="4B 0.2 / H3m 두 시드 fold 10개 평균 0.8 + clean3 X (E1 iv-ii, H9 없이 = (b′))",
            i="4B 0.2 / H3m seed 42 fold 5개 평균 0.8 + clean3 X (E1 iv-i, H9 없이 = (b′) 대체)")
cfgs = {}
for tag in ("ii", "i", "ii_h9", "i_h9"):
    c = CONF["cfgs"][tag]
    h = tag.split("_")[0]
    cfgs[tag] = dict(seeds=SEEDS[h], oof_file=OOFF[h], mix=c["mix"], h9=tag.endswith("_h9"), T_full=c["T_full"], expect=c["expect"], desc=DESC[tag])
    if not tag.endswith("_h9"):
        assert c["mix"] == {"4B": 0.2, "H3m": 0.8, "H9": 0.0}, c["mix"]

nb = json.loads(b2_bytes)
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


assert len(cells) == 43 and get(0).startswith("> **v15-H3s(b′) · H3m 판독기 앙상블 제출 커널") and get(8).startswith("import gc, glob, json")
assert get(25).startswith("# v15-H3s(b′): H3m 판독기 test 추론") and get(27).startswith("import itertools") and get(41).startswith("# v15-H3s: 요약")
src_cells = [dict(c) for c in json.loads(b2_bytes)["cells"]]

# ---------------------------------------------------------------- 셀 0 머리말
head_old = get(0).split("\n>\n", 1)[0] + "\n>\n"
put(0, ("> **v15-H3s(b″) · 4B + H3m + H9 판독기 앙상블 제출 커널: v15의 LoRA 자리를 4B fold 평균(v15 셀 그대로), H3m(Qwen3-8B-Base 앞 18층 L18A, PC nf4 학습) "
        "두 시드 fold 10개 평균, H9(같은 구조, Colab bf16 2 epoch 학습) fold 5개 평균의 log 확률 가중 평균"
        f"({wtxt}, {WSRC}, 다시 정규화, 게이트 입력도 섞은 값)으로 바꾸고, 게이트 뒤에 clean3 교차 인코더로 X 슬롯을 재분배합니다. "
        "H3m은 bitsandbytes nf4(계산 fp16, 검증 행 일치 98% 미만이면 bf16 seed 42 5개), H9은 양자화 없는 fp16 몸통이고 GPU마다 첫 fold의 검증 행으로 bf16 OOF와 일치를 잽니다. "
        "H9 일치가 98% 미만이거나 시간이 모자라거나 H9 단계가 실패하면 H9 없이 (b′)(4B 0.2 / H3m 0.8) 그대로 냅니다. "
        "T4 두 장에 모델을 나눠 동시에 돌립니다. 블렌드 0.2 / 0.6 / 0.2, 회사 게이트, G2 중심화, Sinkhorn은 v15 그대로입니다.**\n>\n"
        "> (b′) 판(`kernel_b2`)에서 만든 스크립트: `analysis_v15/H3s_kernel/make_h3s_b3.py`. 설계: `analysis_v15/H3s_kernel/design.md` 9장.\n>\n")
    + get(0)[len(head_old):])

# ---------------------------------------------------------------- 셀 8 설정
s8 = get(8)
old_cfgs = next(l for l in s8.splitlines(keepends=True) if l.startswith("    h3s_cfgs={"))
sub(8, old_cfgs, f"    h3s_cfgs={cfgs!r},\n"
                 "    # v15-H3s(b″): 구성 넷. H3m 실행 셀이 ii/i(계산 dtype)를 고르고, H9 실행 셀이 H9을 쓰면 <그 구성>_h9로 바꿈. mix = 판독기 가중 (몫 0은 뺌)\n")
sub(8, "    h3s_rest_h=0.25,             # H3m 추론 뒤 남은 구간(블렌드·게이트·교차 인코더·제출) 여유\n",
    "    h3s_rest_h=1.0,              # v15-H3s(b″): H3m 추론 뒤 남은 구간 여유 = H9 단계(몸통 올리기 + fold 5개, 추정 0.4 ~ 0.7시간) + 블렌드·게이트·교차 인코더·제출\n")
sub(8, "    h3s_mix_w8=0.8,               # H3m 판독기 가중 (실행 셀이 고른 구성 값으로 다시 넣음)\n",
    f"    h3s_mix={cfgs['ii_h9']['mix']!r},  # 판독기 가중 (H3m·H9 실행 셀이 고른 구성 값으로 다시 넣음)\n"
    f'    h3s_h9=dict(file="{H9_FILE}", seed=42, oof_file="{H9_OOF}", mode="fp16"),  # v15-H3s(b″): H9 fold 어댑터·OOF(bf16 Colab 계산)·몸통 방식\n'
    "    h3s_h9_rest_h=0.25,          # H9 추론 뒤 남은 구간 여유 (H9 시간 예상에 더함, 예산은 h3s_budget_h)\n")
sub(8, f"    b3_x_T={CONF['cfgs']['ii']['T_full']!r},  # 실행 셀이 고른 구성의 전체 OOF T_p로 바꿈\n",
    f"    b3_x_T={cfgs['ii_h9']['T_full']!r},  # 실행 셀이 고른 구성의 전체 OOF T_p로 바꿈\n")
sub(8, f"    h3s_expect={CONF['cfgs']['ii']['expect']!r},  # 실행 셀이 고른 구성 값으로 바꿈\n",
    f"    h3s_expect={cfgs['ii_h9']['expect']!r},  # 실행 셀이 고른 구성 값으로 바꿈\n")

# ---------------------------------------------------------------- 셀 25 (H3m 실행): 고른 구성의 판독기 가중을 dict로
sub(25, 'CFG.update(h3k_mode=mode, h3k_seeds=cc["seeds"], h3k_oof_file=cc["oof_file"], h3s_mix_w8=cc["w8"], b3_x_T=cc["T_full"], h3s_expect=cc["expect"])\n',
    'CFG.update(h3k_mode=mode, h3k_seeds=cc["seeds"], h3k_oof_file=cc["oof_file"], h3s_mix=cc["mix"], b3_x_T=cc["T_full"], h3s_expect=cc["expect"])  # v15-H3s(b″): 가중 dict\n')

# ---------------------------------------------------------------- 새 셀: H9 실행
RUN_H9 = r'''# v15-H3s(b″): H9 판독기 test 추론 (학습 없음. OOF는 Colab이 bf16으로 저장한 파일). H3m 단계가 모델을 내린 뒤 같은 GPU들에 H9 몸통(fp16, 양자화 없음)을 올립니다.
# 1) GPU마다 첫 fold 어댑터로 그 fold 검증 행을 계산해 H9 OOF와 1순위 일치를 잽니다(GPU 0: fold 0, GPU 1: fold 1).
# 2) 모두 ≥ h3s_fp16_min_agree, 0으로 바꾼 행 없음, 시간 예상(검증 행 속도 × 그 GPU의 fold 수 × test 행 + 경과 + h3s_h9_rest_h)이 h3s_budget_h 안이면
#    fold 5개 test 추론(GPU마다 멈춤 규칙 h3k_stop_h, 실패한 GPU의 fold는 다른 GPU에서 이어 돌림) → 구성 <H3m 구성>_h9.
# 3) 아니면, 또는 이 단계에서 오류가 나면 H9 없이 H3m 실행 셀이 고른 (b′) 구성 그대로 갑니다(알림 기록, 멈추지 않음).
h3k_mark("h9_start")
H9_TESTS = {}
h9_oof = h9_test = None
H3["h9"] = dict(used=False, folds=[], skipped=[])
_c9 = CFG["h3s_h9"]
h9_models = None


def h9_job(gi, dev, model, tok, k, rows=None):
    """fold k H9 어댑터를 얹어 test 로짓을 냅니다. rows를 주면 test 대신 그 train 행(검증 행)을 계산해 H9 OOF와 비교한 기록을 냅니다."""
    p = h9_paths[k]
    md5 = hashlib.md5(Path(p).read_bytes()).hexdigest()
    h3k_sync(dev)
    t0 = time.time()
    h3k_load_adapter(model, p, seed=_c9["seed"], fold=k)
    h3k_sync(dev)
    rec = dict(fold=k, gpu=gi, device=str(dev), file=str(p), md5=md5, load_s=time.time() - t0)
    if rows is not None:
        tag = f"h9_re_fold{k}"
        re_, s = h3k_timed_predict(model, tok, dev, train.text.values[rows], tag)
        ref = _h9_raw[rows]
        rec.update(re_rows=int(len(rows)), re_s=s, re_ba=float(balanced_accuracy_score(y[rows], re_.argmax(1))), re_ba_bf16=float(balanced_accuracy_score(y[rows], ref.argmax(1))),
                   re_top1_agree=float((re_.argmax(1) == ref.argmax(1)).mean()), re_n_diff=int((re_.argmax(1) != ref.argmax(1)).sum()),
                   re_maxdiff=float(np.abs(re_ - ref).max()), re_meandiff=float(np.abs(re_ - ref).mean()), re_zero_rows=int(BAD_LOGITS.get(tag, 0)))
        return None, rec
    tag = f"h9_test_fold{k}"
    tst, test_s = h3k_timed_predict(model, tok, dev, test.text.values, tag)
    assert tst.shape == (len(test), K)
    h3k_sync(dev)
    rec.update(test_rows=len(test), test_s=test_s, zero_rows=int(BAD_LOGITS.get(tag, 0)), fold_s=time.time() - t0, elapsed_min=(time.time() - T0) / 60)
    print(f"[H3S] GPU {gi} ({dev}) H9 fold {k}: {Path(p).name} md5 {md5} 읽기 {rec['load_s']:.1f}초 | test {len(test)}행 {test_s:.1f}초 "
          f"({test_s / max(len(test), 1):.4f}초/행) | 0으로 바꾼 행 {rec['zero_rows']} | 모델 합 {rec['fold_s']:.1f}초 | {elapsed()}", flush=True)
    return tst, rec


def h9_check_worker(gi, dev, model, tok, k, res):
    try:
        if dev.type == "cuda":
            torch.cuda.set_device(dev)
        res[gi] = h9_job(gi, dev, model, tok, k, rows=np.where(_h9_fold == k)[0])[1]
    except BaseException as e:  # noqa: BLE001
        res[gi] = dict(fold=k, error=f"{type(e).__name__}: {str(e)[:300]}")


def h9_worker(gi, dev, model, tok, ks, errs):
    try:
        if dev.type == "cuda":
            torch.cuda.set_device(dev)
        for j, k in enumerate(ks):
            el_h = (time.time() - T0) / 3600
            mine = [f["fold_s"] for f in H3["h9"]["folds"] if f["gpu"] == gi]
            avg_h = float(np.mean(mine)) / 3600 if mine else 0.0
            if j > 0 and el_h + avg_h > CFG["h3k_stop_h"]:
                with H3S_LOCK:
                    H3["h9"]["skipped"].append(dict(fold=k, gpu=gi, elapsed_h=el_h, avg_fold_h=avg_h))
                print(f"[H3S] SKIP GPU {gi} H9 fold {k}: 경과 {el_h:.2f}시간 + 이 GPU의 H9 모델 평균 {avg_h:.2f}시간 > 멈춤 {CFG['h3k_stop_h']}시간", flush=True)
                continue
            tst, rec = h9_job(gi, dev, model, tok, k)
            with H3S_LOCK:
                H9_TESTS[k] = tst
                H3["h9"]["folds"].append(rec)
            h3k_save()
    except BaseException as e:  # noqa: BLE001
        import traceback
        errs[gi] = (e, traceback.format_exc()[-1500:])
        print(f"[H3S] GPU {gi} H9 스레드 예외: {type(e).__name__}: {str(e)[:300]}", flush=True)


h9_use = False
try:
    h9_paths = {k: find_optional(_c9["file"].format(k=k)) for k in CFG["h3k_folds"]}
    assert all(p is not None for p in h9_paths.values()), f"H9 fold 어댑터가 입력에 없습니다: {h9_paths}"
    _p9 = find_optional(_c9["oof_file"])
    assert _p9 is not None, f"{_c9['oof_file']}가 입력에 없습니다."
    _z9 = np.load(_p9)
    assert (_z9["ids"].astype(str) == train.id.astype(str).values).all() and (_z9["y"] == y).all(), "H9 OOF의 지문 순서가 train과 다릅니다."
    assert [str(v) for v in _z9["labels"]] == LABELS, "H9 OOF의 라벨 순서가 노트북 LABELS와 다릅니다."
    _h9_raw = _z9["oof"].astype(np.float64)  # ntl_eval.py가 판독기 로짓을 float64로 읽으므로 같은 값이 나오게
    assert _h9_raw.shape == (len(train), K) and np.isfinite(_h9_raw).all()
    _h9_fold = _z9["fold"].astype(int)
    assert (_h9_fold == _fold_pc).all(), "H9 OOF의 fold가 H3m OOF의 fold와 다릅니다."
    H3["h9"]["oof"] = dict(file=_p9.name, md5=hashlib.md5(_p9.read_bytes()).hexdigest(), ba=float(balanced_accuracy_score(y, _h9_raw.argmax(1))))
    print(f"[H3S] H9 OOF {_p9.name} md5 {H3['h9']['oof']['md5']} | 단독 OOF BA {H3['h9']['oof']['ba']:.4f}", flush=True)
    _ks = list(CFG["h3k_folds"])
    h9_plan = {g: _ks[g::len(devs)] for g in range(len(devs)) if _ks[g::len(devs)]}
    H3["h9"]["plan"] = {str(g): v for g, v in h9_plan.items()}
    h9_models = {}
    for gi in h9_plan:
        _dev = devs[gi]
        _mode = _c9["mode"] if _dev.type == "cuda" else "cpu"
        if _dev.type == "cuda":
            torch.cuda.set_device(_dev)
            torch.cuda.reset_peak_memory_stats(_dev)
        h9_models[gi] = h3k_build(base_dir8, _dev, _mode)
        H3.setdefault("build", {})[f"{gi}_h9_{_mode}"] = h9_models[gi][2]
    if devs[0].type == "cuda":
        torch.cuda.set_device(devs[0])
    h3k_mark("h9_ready")
    _res9 = {}
    _th = [threading.Thread(target=h9_check_worker, args=(gi, devs[gi], h9_models[gi][0], h9_models[gi][1], h9_plan[gi][0], _res9), name=f"h9_chk{gi}") for gi in h9_plan]
    for t in _th:
        t.start()
    for t in _th:
        t.join()
    H3["h9"]["check"] = {str(g): v for g, v in _res9.items()}
    for g, v in sorted(_res9.items()):
        print(f"[H3S] H9 fp16 검증: GPU {g} fold {v['fold']} " + (f"오류 {v['error']}" if "error" in v else
              f"{v['re_rows']}행 {v['re_s']:.1f}초 ({v['re_s'] / v['re_rows']:.4f}초/행) BA {v['re_ba']:.4f} (bf16 OOF {v['re_ba_bf16']:.4f}) | 1순위 일치 {v['re_top1_agree']:.4f} "
              f"(다른 행 {v['re_n_diff']}), 로짓 최대 차이 {v['re_maxdiff']:.4g}, 0으로 바꾼 행 {v['re_zero_rows']}"), flush=True)
    _ok9 = len(_res9) == len(h9_plan) and all("error" not in v and v["re_top1_agree"] >= CFG["h3s_fp16_min_agree"] and v["re_zero_rows"] == 0 for v in _res9.values())
    _rg9 = {g: v["re_s"] / v["re_rows"] for g, v in _res9.items() if "error" not in v}
    _est9 = (time.time() - T0) / 3600 + max(len(h9_plan[g]) * len(test) * _rg9.get(g, float("inf")) for g in h9_plan) / 3600 + CFG["h3s_h9_rest_h"]
    H3["h9"]["est_h"] = _est9
    if len(_rg9) == len(h9_plan):
        H3["h9"]["rerun_est_h"] = {str(N): float(max(len(h9_plan[g]) * N * _rg9[g] for g in h9_plan) / 3600) for N in (4000, 6000)}
    h9_use = _ok9 and _est9 <= CFG["h3s_budget_h"]
    print(f"[H3S] H9 일치 기준 {CFG['h3s_fp16_min_agree']} → {'통과' if _ok9 else '못 미침'} | 끝 예상 {_est9:.2f}시간 (예산 {CFG['h3s_budget_h']}시간) → "
          f"{'H9 씀' if h9_use else 'H9 안 씀'} | 숨은 test H9 추론 예상 {H3['h9'].get('rerun_est_h')}", flush=True)
    if h9_use:
        _errs9 = {}
        _th = [threading.Thread(target=h9_worker, args=(gi, devs[gi], h9_models[gi][0], h9_models[gi][1], h9_plan[gi], _errs9), name=f"h9_gpu{gi}") for gi in h9_plan]
        for t in _th:
            t.start()
        for t in _th:
            t.join()
        if _errs9:
            for gi, (e, tb) in _errs9.items():
                H3["notes"].append(f"H3S H9 GPU {gi} 스레드 실패: {type(e).__name__}: {str(e)[:200]}")
                print(f"[H3S] GPU {gi} H9 스레드 추적:\n{tb}", flush=True)
            _okg = [gi for gi in h9_plan if gi not in _errs9]
            _left = [k for gi in _errs9 for k in h9_plan[gi] if k not in H9_TESTS and not any(s_["fold"] == k for s_ in H3["h9"]["skipped"])]
            assert _okg, f"모든 H9 GPU 스레드가 실패했습니다: {[repr(v[0])[:200] for v in _errs9.values()]}"
            H3["notes"].append(f"H3S H9 이어 돌림: 실패한 GPU의 fold {_left}를 GPU {_okg[0]}에서 차례로")
            print(f"[H3S] {H3['notes'][-1]}", flush=True)
            if devs[_okg[0]].type == "cuda":
                torch.cuda.set_device(devs[_okg[0]])
            for k in _left:
                tst, rec = h9_job(_okg[0], devs[_okg[0]], h9_models[_okg[0]][0], h9_models[_okg[0]][1], k)
                rec["rescued_from"] = [gi for gi in _errs9 if k in h9_plan[gi]][0]
                H9_TESTS[k] = tst
                H3["h9"]["folds"].append(rec)
        assert H9_TESTS, "끝낸 H9 fold 모델이 없습니다."
except Exception as e:  # noqa: BLE001
    h9_use = False
    H3["notes"].append(f"H3S H9 쓰지 못함 → H9 없이 (b′) 구성: {type(e).__name__}: {str(e)[:200]}")
    print(f"[H3S] {H3['notes'][-1]}", flush=True)
if h9_models is not None:
    for gi, dev in enumerate(devs):
        if dev.type == "cuda":
            H3.setdefault("peak_alloc_gib_h9", {})[str(gi)] = torch.cuda.max_memory_allocated(dev) / 2**30
    h3s_free(h9_models)
    del h9_models
if torch.cuda.is_available():
    torch.cuda.set_device(device)
if h9_use:
    _done9 = sorted(H9_TESTS)
    h9_test = np.mean([H9_TESTS[k] for k in _done9], axis=0).astype(np.float32).astype(np.float64)
    h9_oof = _h9_raw
    _ct = H3["pick"]["cfg"] + "_h9"
    _cc = CFG["h3s_cfgs"][_ct]
    CFG.update(h3s_mix=_cc["mix"], b3_x_T=_cc["T_full"], h3s_expect=_cc["expect"])
    H3["pick"].update(cfg=_ct, desc=_cc["desc"])
    H3["h9"].update(used=True, folds_done=_done9)
    np.savez(WORK_DIR / "h3s_h9_test_logits.npz", h9_test=h9_test, h9_folds=np.stack([H9_TESTS[k] for k in _done9]), fold_k=np.array(_done9),
             ids=test.id.astype(str).values.astype("U"), labels=np.array(LABELS))
    print(f"[H3S] H9 판독기 test = fold 평균: 끝낸 fold {_done9}, 건너뜀 {len(H3['h9']['skipped'])}개 | NaN {int((~np.isfinite(h9_test)).sum())} | "
          f"구성 {_ct} = {_cc['desc']} | X T {_cc['T_full']} | {elapsed()}", flush=True)
else:
    print(f"[H3S] H9 안 씀: 구성 {H3['pick']['cfg']} = {H3['pick']['desc']} 그대로 | {elapsed()}", flush=True)
h3k_mark("h9")
h3k_save()
'''
MD_H9 = ("## 4-2c. H9 판독기 (v15-H3s(b″))\n\nH3m과 같은 구조(Qwen3-8B-Base 앞 18층 L18A)에 Colab에서 bf16으로 학습한 H9 fold 어댑터 5개를 얹어 test 로짓을 내고 평균합니다. "
         "몸통은 양자화하지 않은 fp16이고, GPU마다 첫 fold의 검증 행으로 bf16 OOF와 1순위 일치를 잰 뒤 쓸지 정합니다. 못 쓰면 H9 없이 (b′) 구성으로 갑니다. "
         "4B·H3m과 섞는 것은 5장 블렌드 셀입니다.\n")

# ---------------------------------------------------------------- 셀 27 섞기 식
sub(27, '''    # v15-H3s(b′): LoRA 자리 = 4B·H3m 판독기 log 확률(각자 OOF 온도)의 가중 평균을 다시 정규화 (E1 ntl_eval --readers, 게이트 입력 mix)
    T_H3M = best_temperature(h3m_oof, y)
    _w8 = CFG["h3s_mix_w8"]
    lora_lp = log_softmax_np((1 - _w8) * lora_lp + _w8 * log_softmax_np(h3m_oof, T_H3M))
    lora_test_lp = log_softmax_np((1 - _w8) * lora_test_lp + _w8 * log_softmax_np(h3m_test, T_H3M))
    oof_lps["lora"], test_lps["lora"] = lora_lp, lora_test_lp
    H3["mix"] = dict(w8=_w8, T_4B=float(T_LORA), T_H3M=float(T_H3M))
    print(f"LoRA 자리 = 판독기 앙상블 4B {1 - _w8:.1f} / H3m {_w8:.1f} (H3m 온도 {T_H3M}, 구성 {H3.get('pick')})")
''', '''    # v15-H3s(b″): LoRA 자리 = 4B·H3m·H9 판독기 log 확률(각자 OOF 온도)의 가중 평균을 다시 정규화 (E1 ntl_eval --readers config(), 게이트 입력 mix).
    # 몫 0인 판독기는 빼고(H9을 못 쓴 구성은 H9 몫 0), 몫 1 하나면 그 log 확률 그대로
    _mw = CFG["h3s_mix"]
    T_H3M = best_temperature(h3m_oof, y)
    _rd = [(_mw["4B"], lora_lp, lora_test_lp), (_mw["H3m"], log_softmax_np(h3m_oof, T_H3M), log_softmax_np(h3m_test, T_H3M))]
    T_H9 = None
    if _mw.get("H9", 0):
        assert h9_oof is not None and h9_test is not None, "H9 몫이 있는데 H9 로짓이 없습니다."
        T_H9 = best_temperature(h9_oof, y)
        _rd.append((_mw["H9"], log_softmax_np(h9_oof, T_H9), log_softmax_np(h9_test, T_H9)))
    _nz = [r_ for r_ in _rd if r_[0]]
    if len(_nz) == 1 and _nz[0][0] == 1:
        lora_lp, lora_test_lp = _nz[0][1], _nz[0][2]
    else:
        lora_lp = log_softmax_np(sum(w_ * a_ for w_, a_, _ in _nz))
        lora_test_lp = log_softmax_np(sum(w_ * b_ for w_, _, b_ in _nz))
    oof_lps["lora"], test_lps["lora"] = lora_lp, lora_test_lp
    H3["mix"] = dict(w=dict(_mw), T_4B=float(T_LORA), T_H3M=float(T_H3M), T_H9=None if T_H9 is None else float(T_H9))
    print(f"LoRA 자리 = 판독기 앙상블 " + " / ".join(f"{n_} {w_:.2f}" for n_, w_ in _mw.items()) + f" (H3m 온도 {T_H3M}, H9 온도 {T_H9}, 구성 {H3.get('pick')})")
''')

# ---------------------------------------------------------------- 요약 셀 끝: H9 기록
sub(41, 'h3k_save()\nprint("== H3S DONE ==", flush=True)\n',
    '''try:   # v15-H3s(b″): H9 기록
    _h9 = H3.get("h9", {})
    print(f"[H3S] H9: 씀 {_h9.get('used')} | 구성 {H3.get('pick')} | 검증 " + str({g: (v.get("re_top1_agree"), v.get("re_s", 0) / max(v.get("re_rows", 1), 1)) for g, v in _h9.get("check", {}).items()})
          + f" | fold {_h9.get('folds_done')} 건너뜀 {len(_h9.get('skipped', []))} | 숨은 test H9 추론 예상 {_h9.get('rerun_est_h')} | GPU 최대 할당 {H3.get('peak_alloc_gib_h9')}")
except Exception as e:  # noqa: BLE001
    H3["notes"].append(f"H3S CHECK FAILED (H9 기록): {type(e).__name__}: {str(e)[:200]}")
    print(H3["notes"][-1], flush=True)
h3k_save()
print("== H3S DONE ==", flush=True)
''')

# ---------------------------------------------------------------- 넣기, 문법, 저장
cells.insert(26, new_cell("code", RUN_H9))
cells.insert(26, new_cell("markdown", MD_H9))
for c in cells:
    if c["cell_type"] == "code":
        ast.parse("".join(c["source"]))
        c["outputs"], c["execution_count"] = [], None
name = "ntl-v15-h3s-b3"
kdir = HERE / ("kernel_b3_standin" if STANDIN else "kernel_b3")
kdir.mkdir(parents=True, exist_ok=True)
path = kdir / f"{name}.ipynb"
path.write_text(json.dumps(nb, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
md5 = hashlib.md5(path.read_bytes()).hexdigest()
print(f"######## (b″) 저장: {path.relative_to(ROOT)} md5 {md5} | 셀 {len(cells)}개 | 설정 {CONF_NAME} (가짜 H9 {STANDIN}) | 가중 {wtxt} ({CONF['pick']['source']})")

# (b′) 대비: 바뀐 셀과 diff, 나머지는 한 글자도 같음
added = {26, 27}
rest = [c for i, c in enumerate(cells) if i not in added]
assert len(rest) == len(src_cells) == 43
changed = [i for i, (a, b) in enumerate(zip(src_cells, rest)) if a["source"] != b["source"]]
for i in changed:
    if i == 8:
        continue
    d = list(difflib.unified_diff("".join(src_cells[i]["source"]).splitlines(), "".join(rest[i]["source"]).splitlines(), lineterm="", n=0))
    print(f"-- (b′) 셀 {i} diff\n" + "\n".join(d[2:]))
d8 = list(difflib.unified_diff("".join(src_cells[8]["source"]).splitlines(), "".join(rest[8]["source"]).splitlines(), lineterm="", n=0))
print("-- (b′) 셀 8 diff (h3s_cfgs 줄은 길어서 앞 300자)\n" + "\n".join(l_[:300] for l_ in d8[2:]))
print(f"== (b″) (b′) 대비 바뀐 셀 {changed}, 새 셀 위치(새 번호) {sorted(added)}")
assert changed == [0, 8, 25, 27, 41], changed

# 메타데이터
meta = json.loads(B2META.read_text(encoding="utf-8"))
meta.update(id=f"{OWN}/{name}", title=name, code_file=path.name)
meta["dataset_sources"] = meta["dataset_sources"] + [H9_DS]
assert meta["is_private"] is True and meta["enable_gpu"] is True and meta["enable_internet"] is False and meta["competition_sources"] == ["name-that-llm"]
assert meta["kernel_sources"] == [] and all(d.split("/")[0] == OWN for d in meta["dataset_sources"]), "우리 계정 밖의 dataset 입력이 있습니다."
assert all(m.startswith("qwen-lm/qwen-3/Transformers/") for m in meta["model_sources"]), "Qwen 공식 원본 밖의 model 입력이 있습니다."
(kdir / "kernel-metadata.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
print(json.dumps(meta, indent=2, ensure_ascii=False))
assert B2NB.read_bytes() == b2_bytes, "(b′) 노트북이 바뀌었습니다."
print(f"(b′) 노트북 md5 (바꾸지 않음): {hashlib.md5(b2_bytes).hexdigest()}")
print("make_h3s_b3 끝")
