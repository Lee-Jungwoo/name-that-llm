"""실험 v18-H9 (design.md, S1 msg_2713d2f89c07): v17-H1 실행 사본 train_v17h1_run.py -> train_v18h9_run.py. 14B 앞 27층 셋째 epoch.
v17-H1과 같은 레시피(lr 5e-5·warmup 5%·탐침 안 함·Stage 1 예산 8.0h·R17 발산 규칙·Stage 2 fold 0~4 시드 42)에서 바꾸는 것은 시작점과 그에 딸린 것뿐입니다:
  - 시작 가중치: V17H1 Stage 1 끝 가중치 out/v17/H1/run_main/ntl_lora_v17h1_stage1.pt (md5 2870ce63…, H11 + 둘째 epoch).
  - 시작 점검 기대: V17H1 100% 점(fold 0 540행 검증 손실 1.0191, BA 0.6222) ±0.02.
  - Stage 1 배치 순서 seed 43 -> 44 (= H11 seed 42 + epoch 2, 셋째 epoch 순서).
  - 실패 기준: Stage 1 끝 fold 0 검증 손실 > V17H1 끝 1.0191이면 Stage 2를 하지 않음(종료 코드 6).
  - probe.json: V17H1 작업 폴더의 것(= H11 probe.json, md5 a6b4f076…, P3 8 x 1 checkpointing).
  - 이름·경로: tag v18h9, out/v18/H9/, v18h9_gpu_main.json. 기능 이름 v17_*·표시 줄 "v17-H1 …"·"== H8 … =="·"H11 발산 점검"은 Colab 도구와 smoke가 읽으므로 그대로
    (줄 문구의 비교 대상만 "H11 끝" -> "앞 epoch 끝").
사용: make_v18h9_run.py [<train_v17h1_run.py> <실행 사본 .py>]
"""
import ast
import hashlib
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
src = sys.argv[1] if len(sys.argv) > 1 else str(HERE.parents[1] / "analysis_v17/H1_14b_ep2/train_v17h1_run.py")
dst = sys.argv[2] if len(sys.argv) > 2 else str(HERE / "train_v18h9_run.py")
s = open(src, encoding="utf-8").read()
SRC_MD5 = hashlib.md5(s.encode()).hexdigest()
assert SRC_MD5 == "5139221fcc9449a5afb1a3c74b1f77f1", f"train_v17h1_run.py가 v17-H1 판과 다릅니다: {SRC_MD5}"


def rep(old, new, count=1):
    global s
    assert s.count(old) == count, (s.count(old), old[:90])
    s = s.replace(old, new)


s = ("# v18-H9: make_v18h9_run.py가 v17-H1 실행 사본(md5 " + SRC_MD5 + ")에서 만듦. V17H1 Stage 1 끝 가중치에서 이어 셋째 epoch, 같은 레시피. "
     "직접 고치지 마세요.\n" + s)
# ---- 시작점 ----
rep('    v17_init_path="out/v15/H11/run_main/ntl_lora_v15h11_stage1.pt",  # v17-H1:',
    '    v17_init_path="out/v17/H1/run_main/ntl_lora_v17h1_stage1.pt",  # v18-H9: V17H1 Stage 1 끝(셋째 epoch 시작점). v17-H1:')
rep('    v17_init_md5="6b21c110660e17339145856696640665",  # v17-H1:',
    '    v17_init_md5="2870ce631362d9044d1a2746fd5719e4",  # v18-H9: V17H1 stage1.pt md5. v17-H1:')
rep('    v17_init_expect={"loss": 1.0999, "ba": 0.5741, "tol": 0.02},  # v17-H1:',
    '    v17_init_expect={"loss": 1.0191, "ba": 0.6222, "tol": 0.02},  # v18-H9: V17H1 100% 점. v17-H1:')
rep('    v17_probe_path="out/v15/H11/run_main/probe.json",  # v17-H1:',
    '    v17_probe_path="out/v17/H1/run_main/probe.json",  # v18-H9: V17H1 작업 폴더의 probe.json(= H11 것, md5 같음). v17-H1:')
rep('    v17_stage1_batch_seed=43,    # v17-H1:', '    v17_stage1_batch_seed=44,    # v18-H9: H11 42 + epoch 2. v17-H1:')
rep('    v17_stage1_end_max_loss=1.0999,  # v17-H1 실패 기준:',
    '    v17_stage1_end_max_loss=1.0191,  # v18-H9 실패 기준: V17H1 끝 1.0191 (design.md 5장). v17-H1 실패 기준:')
# ---- 이름·경로 ----
rep('os.environ.setdefault("NTL_WORK", str(ROOT / "out/v17/H1/run_main"))  # v17-H1', 'os.environ.setdefault("NTL_WORK", str(ROOT / "out/v18/H9/run_main"))  # v18-H9')
rep('os.environ.setdefault("NTL_OUT", str(ROOT / "out/v17/H1"))  # v17-H1:', 'os.environ.setdefault("NTL_OUT", str(ROOT / "out/v18/H9"))  # v18-H9:')
rep('GPU_JSON = OUT_DIR / "v17h1_gpu_main.json"  # v17-H1', 'GPU_JSON = OUT_DIR / "v18h9_gpu_main.json"  # v18-H9')
rep('    lora_file_tag="v17h1",       # v17-H1:', '    lora_file_tag="v18h9",       # v18-H9:')
rep('print(f"== H8 시작 (v17-H1:', 'print(f"== H8 시작 (v18-H9 셋째 epoch) (v17-H1:')
# ---- 줄 문구: 비교 대상 ----
rep("vs H11 끝 {CFG['v17_stage1_end_max_loss']}", "vs 앞 epoch 끝 {CFG['v17_stage1_end_max_loss']}")
rep("> H11 끝 {CFG['v17_stage1_end_max_loss']}", "> 앞 epoch 끝 {CFG['v17_stage1_end_max_loss']}")
rep('''def predict_logits(model, tok, device, texts, tag="predict"):
    model.eval()
''', '''def predict_logits(model, tok, device, texts, tag="predict"):
    model.eval()
    if device.type == "cuda":  # v18-H9 12.6: 학습 중 곡선 점 추론 전에 캐시를 비움(L4 OOM)
        torch.cuda.empty_cache()
''')
# ==== L4 판 (design.md 12장, S1 msg_2744da7c5b63·S8 반성 12회 4.1) ====
# (1) 순서 배치: 데이터 순서·스텝 수를 GPU와 무관하게 고정. 배치 순서는 늘 8행 묶음(make_batches(8), A100 판과 같은 해시)으로 만들고,
#     마이크로 배치 크기(A100 8, L4 4)로 나눠 누적. 손실은 행 수 비로 맞춰 갱신 하나 = 8행 평균(A100과 같음). 학습 손실 EMA도 8행 묶음마다.
# (2) 체크포인트는 순서 배치 번호(order_bi)를 적어 A100 8 x 1 <-> L4 4 x 2로 서로 이어 함.
# (3) L4 VM이면 L4 탐침(P2 = 4 x 2, 최대 21GiB 이하, probe_l4.json, 첫 L4 VM에서 한 번) → Stage 1 예산 = max(8.0, L4 예상 Stage 1 x 1.2).
#     A100 VM은 그대로 V17H1 probe.json(P3 8 x 1). L4 첫 VM에서도 A100이 이어 받을 probe.json을 복사해 둠.
rep('    h8_rows_md5=', '''    v18_order_bs=8,              # v18-H9 L4 판: 순서 배치(실효 배치) 8행. 배치 순서·스텝 수를 GPU와 무관하게 고정(A100 8 x 1, L4 4 x 2). None이면 원래대로
    v18_l4={"cands": ["P2"], "max_gib": 21.0, "budget_mult": 1.2, "probe_file": "probe_l4.json", "predict_bs": 4},  # v18-H9: L4 VM이면 이 탐침(P2 = 4 x 2 checkpointing, 최대 21GiB 이하), 추론 배치 4(design 12.6: 16이면 학습 중 곡선 점 추론 OOM). None이면 안 씀
    v18_force_gpu=None,          # v18-H9: CPU smoke 전용 GPU 이름(예 "L4"). 본 실행 None = torch가 알려 주는 이름
    h8_rows_md5=''')
rep('''    accum = CFG["grad_accum"]
''', '''    accum = CFG["grad_accum"]
    _obs = CFG.get("v18_order_bs")  # v18-H9: 순서 배치(실효 배치) 크기. 있으면 배치 순서는 늘 이 크기로 만들고 마이크로 배치로 나눔
    _ck_obi = None
    if _obs:
        assert CFG["batch_size"] * accum == _obs, f"v18-H9: 마이크로 배치 {CFG['batch_size']} x 누적 {accum} != 순서 배치 {_obs}"
''')
rep('''        assert (ck.get("batch_size", CFG["batch_size"]), ck.get("grad_accum", accum)) == (CFG["batch_size"], accum), (''',
    '''        if _obs:  # v18-H9: 순서 배치가 같으면 마이크로 배치 설정은 달라도 이어 함(A100 8 x 1 <-> L4 4 x 2)
            assert ck.get("order_bs") == _obs and ck.get("order_bi") is not None, f"v18-H9: 체크포인트의 순서 배치 {ck.get('order_bs')}가 지금 {_obs}와 다릅니다."
        else:
          assert (ck.get("batch_size", CFG["batch_size"]), ck.get("grad_accum", accum)) == (CFG["batch_size"], accum), (''')
rep('        resume_epoch, resume_bi = ck["epoch"], ck["bi"]', '''        resume_epoch, resume_bi = ck["epoch"], ck["bi"]
        _ck_obi = ck.get("order_bi") if _obs else None  # v18-H9: 순서 배치 번호(이 epoch 안)''')
rep('"batch_size": CFG["batch_size"], "grad_accum": accum, "rng_cpu": torch.get_rng_state(),',
    '"batch_size": CFG["batch_size"], "grad_accum": accum, "rng_cpu": torch.get_rng_state(), '
    '"order_bs": _obs, "order_bi": ((_om[next_bi] if next_bi < len(_om) else len(_olen)) if _obs else None),  # v18-H9\n                   ')
rep('        batches = make_batches(lengths, CFG["batch_size"], True, seed=batch_seed + epoch)', '''        batches = make_batches(lengths, CFG["batch_size"], True, seed=batch_seed + epoch)
        if _obs:  # v18-H9: 8행 순서 배치를 마이크로 배치로 나눔(A100 8 x 1이면 원래 배치와 같음)
            _ob = make_batches(lengths, _obs, True, seed=batch_seed + epoch)
            batches = [o_[i_:i_ + CFG["batch_size"]] for o_ in _ob for i_ in range(0, len(o_), CFG["batch_size"])]
            _om = [j_ for j_, o_ in enumerate(_ob) for i_ in range(0, len(o_), CFG["batch_size"])]  # 마이크로 배치 -> 순서 배치 번호
            _olen = [len(o_) for o_ in _ob]
            _ofirst = {}
            for b_, j_ in enumerate(_om):
                _ofirst.setdefault(j_, b_)
            _oacc = [0.0, 0]
            assert len(_ob) * epochs == n_steps_full or frac < 1, f"v18-H9: 순서 배치 {len(_ob)} x {epochs} != 스텝 {n_steps_full}"
            if epoch == resume_epoch and _ck_obi is not None:
                resume_bi = _ofirst.get(_ck_obi, len(batches))
                print(f"[{name}] v18-H9 순서 배치 {_obs}: 체크포인트 순서 배치 {_ck_obi} -> 마이크로 배치 {resume_bi}부터 "
                      f"(마이크로 {CFG['batch_size']} x 누적 {accum})", flush=True)''')
s = s.replace('make_batches(lengths, CFG["batch_size"], True, seed=', 'make_batches(lengths, _obs or CFG["batch_size"], True, seed=') if s.count('make_batches(lengths, CFG["batch_size"], True, seed=') == 4 else None
assert s is not None and s.count('make_batches(lengths, _obs or CFG["batch_size"], True, seed=') == 4
rep('make_batches(lengths, _obs or CFG["batch_size"], True, seed=batch_seed + epoch)\n        if _obs:',
    'make_batches(lengths, CFG["batch_size"], True, seed=batch_seed + epoch) if not _obs else None\n        if _obs:')
rep('            smoke_cut = name == "stage1"', '''            _b0 = (_ofirst[_om[bi]] == bi) if _obs else (bi % accum == 0)  # v18-H9: 순서 배치(갱신)의 첫 마이크로 배치
            smoke_cut = name == "stage1"''')
assert s.count("bi % accum == 0") == 4, s.count("bi % accum == 0")
s = s.replace("if vm_cut and bi % accum == 0:", "if vm_cut and _b0:").replace("(vm_cut and bi % accum == 0)) and (not use_ckpt or bi % accum == 0)",
                                                                                "(vm_cut and _b0)) and (not use_ckpt or _b0)")
assert s.count("bi % accum == 0") == 1
rep('''                scaler.scale(loss / accum).backward()
                running = 0.98 * running + 0.02 * loss.item() if running else loss.item()''',
    '''                scaler.scale(loss * len(batch) / _olen[_om[bi]] if _obs else loss / accum).backward()  # v18-H9: 순서 배치 8행 평균과 같게
                if _obs:
                    _oacc[0] += loss.item() * len(batch)
                    _oacc[1] += len(batch)
                else:
                    running = 0.98 * running + 0.02 * loss.item() if running else loss.item()''')
rep('''            if (bi + 1) % accum and bi + 1 < len(batches):
                continue
            scaler.unscale_(optim)''', '''            if (((bi + 1) < len(batches) and _om[bi + 1] == _om[bi]) if _obs else ((bi + 1) % accum and bi + 1 < len(batches))):
                continue
            if _obs and _oacc[1]:  # v18-H9: 학습 손실 EMA는 순서 배치(8행)마다 = A100 판과 같음
                _lo = _oacc[0] / _oacc[1]
                running = 0.98 * running + 0.02 * _lo if running else _lo
                _oacc[0], _oacc[1] = 0.0, 0
            scaler.unscale_(optim)''')
rep('def stage1_val_points():', '''def v18_on_l4(device):
    """v18-H9: 이 VM이 L4인지(CPU smoke는 v18_force_gpu)."""
    n = CFG.get("v18_force_gpu") or (torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu")
    return "L4" in str(n)


def v18_apply_gpu_probe(model, tok, device, texts, labels, weights):
    """v18-H9 (design.md 12장): A100(또는 L4 판 꺼짐)이면 probe.json 그대로. L4이면 probe_l4.json(없으면 L4 탐침 P2, 최대 21GiB 이하)을 쓰고
    Stage 1 예산을 max(지금, L4 예상 Stage 1 x 1.2)로 올림. 고른 설정이 없으면 False."""
    global PROBE_CANDIDATES, PROBE_MAX_GIB, PROBE_FILE
    c = CFG.get("v18_l4")
    if not (c and v18_on_l4(device)):
        return apply_probe(probe_source(), model)
    p = WORK_DIR / c["probe_file"]
    if p.exists():
        print(f"v18-H9 L4: 저장된 {p.name}를 씀 (md5 {md5_file(p)})", flush=True)
    else:
        keep = (PROBE_CANDIDATES, PROBE_MAX_GIB, PROBE_FILE, CFG["main_budget_h"])
        PROBE_CANDIDATES = [x for n_ in c["cands"] for x in keep[0] if x[0] == n_]
        PROBE_MAX_GIB, PROBE_FILE, CFG["main_budget_h"] = c["max_gib"], c["probe_file"], 1e9  # 시간은 아래 예산 셈과 design 12장 상한이 봄
        print(f"v18-H9 L4 탐침: 후보 {[x[0] for x in PROBE_CANDIDATES]}, 최대 메모리 {PROBE_MAX_GIB}GiB 이하 -> {p.name}", flush=True)
        try:
            pick = mem_probe(model, tok, device, texts, labels, weights)
        finally:
            PROBE_CANDIDATES, PROBE_MAX_GIB, PROBE_FILE, CFG["main_budget_h"] = keep
        if pick is None:
            print(f"v18-H9 L4 탐침 멈춤: {c['cands']} 중 최대 {c['max_gib']}GiB 이하 설정 없음", flush=True)
            return False
    if not apply_probe(p, model):
        return False
    if c.get("predict_bs") and CFG["predict_batch_size"] != c["predict_bs"]:  # v18-H9 12.6: L4는 추론 배치를 줄임(곡선 점·OOF·fp16 점검 모두)
        print(f"v18-H9 L4: 추론 배치 {CFG['predict_batch_size']} -> {c['predict_bs']} (design 12.6)", flush=True)
        CFG["predict_batch_size"] = c["predict_bs"]
    d = json.load(open(p))
    new_b = round(d["est_stage1_h"] * c["budget_mult"], 2)
    old_b = CFG["stage1_budget_h"]
    CFG["stage1_budget_h"] = max(old_b, new_b)
    e = d.get("estimate") or {}
    print(f"v18-H9 L4: {d['chosen']} {d['batch_size']} x {d['grad_accum']} | 최대 {d['peak_gib']:.2f}GiB | {d['s_per_step']:.3f} s/스텝 x {d['n_steps']}스텝 = "
          f"L4 예상 Stage 1 {d['est_stage1_h']:.2f}h (+ Stage 2 {e.get('stage2_h', float('nan')):.2f}h + 예측 {e.get('predict_h', float('nan')):.2f}h = "
          f"{e.get('total_h', float('nan')):.2f}h) | Stage 1 예산 {old_b} -> {CFG['stage1_budget_h']}h (x {c['budget_mult']})", flush=True)
    CHECKS["V18_L4"] = dict(chosen=d["chosen"], peak_gib=d["peak_gib"], s_per_step=d["s_per_step"], est_stage1_h=d["est_stage1_h"],
                            est_total_h=e.get("total_h"), stage1_budget_h=CFG["stage1_budget_h"], gpu=d.get("gpu"))
    return True


def stage1_val_points():''')
rep('''    if (WORK_DIR / STAGE1_CKPT).exists():
        assert apply_probe(find_saved(PROBE_FILE), model), "이어 하기에는''', '''    if CFG.get("v18_l4") and v18_on_l4(device):  # v18-H9: L4 VM (design.md 12장)
        if CFG.get("v17_probe_path"):
            v17_copy_probe()  # A100 VM이 이어 받을 probe.json(P3)도 둠
        if not v18_apply_gpu_probe(model, tok, device, texts, labels, lora_w):
            print("STAGE1 시작 안 함: v18-H9 L4 탐침에 맞는 설정 없음", flush=True)
            return False
    elif (WORK_DIR / STAGE1_CKPT).exists():
        assert apply_probe(find_saved(PROBE_FILE), model), "이어 하기에는''')
rep('    assert apply_probe(probe_source(), model), "탐침이 고른 설정(probe.json)이 없습니다."',
    '    assert v18_apply_gpu_probe(model, tok, device, train.text.values, y, None), "탐침이 고른 설정(probe.json / L4면 probe_l4.json)이 없습니다."  # v18-H9')
ast.parse(s)
open(dst, "w", encoding="utf-8").write(s)
print("만듦", dst, hashlib.md5(s.encode()).hexdigest())
