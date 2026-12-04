"""재는 일 v15-R1 (가): name_that_llm_v12_H6.ipynb -> Kaggle 실행 사본 kernel/ntl-v15r1-ladder90k.ipynb (설계 2.3절).

원본 노트북은 읽기만 합니다. v12-H6 노트북은 v9 LoRA 학습 코드에 v12-H4(Stage 2 시드 키, 42면 v9와 같은 배치 순서)와
v12-H6(fold 부분 실행, Stage 1 검증 점, 체크포인트 함수)을 더한 것입니다. 실행 사본을 만드는 틀은
analysis_v12/H6_qwen8b_lora/make_h6_run.py의 stage1 모드를 복사해 고쳤습니다(원본은 그대로).

고치는 곳 (학습 식은 그대로):
1. 백본 확인: 8B(hidden 4096) -> 4B(hidden 2560, 36층). CPU 점검(NTL_R1_CPU_CHECK=1)에서만 끕니다.
2. Stage 1 표본 규칙 "strat": 예산 B의 230,950행에서 라벨 층화 무작위 lora_pool_n행(strat_sample.py의 함수를 그대로 넣음).
   행 수·행 번호 합·지문 md5의 md5가 로컬 고정판으로 미리 뽑은 값(R1_EXPECT)과 같은지 확인합니다(학습 전에 멈춤).
3. Stage 1이 끝난 가중치의 fold 0 로짓을 fold 부분 실행에서도 재고 npz로 저장(ids·y 포함).
4. 풀 파일 md5 확인(고정판 10d1c13b...). 체크포인트는 30분마다, Stage 1이 끝나도 지우지 않습니다(출력에 남김).
NTL_CFG(맨 앞 셀): 4B, strat 90,000행, 탐침 끔(마이크로 배치 4 x 누적 2 = v9), fold 0만, Stage 1 검증 8점, 태그 v15r1_90k.
끝 표시 줄: "== R1 DONE ==" / "== R1 STAGE1 INCOMPLETE ==" / "== R1 FAIL ==".

--resume (이어 하기 커널 kernel_b/ntl-v15r1-ladder90k-b.ipynb, 커널 v1이 Stage 1 2,780스텝 부근에서 GPU 메모리 부족으로 죽은 뒤 더함):
5. 입력(커널 v1 출력)의 체크포인트(2,087스텝)와 검증 점 파일을 실행 폴더로 복사해 그 자리에서 이어 합니다(v12-H6 K1b와 같은 방식).
6. Stage 1에서 넓은 마이크로 배치(행 수 x 폭 > lora_split_tokens)는 2행씩 두 번에 돌립니다. 조각 손실을 마이크로 배치 행 수로 나누므로
   조각 기울기의 합이 원래 4행 평균의 기울기와 같습니다(배치 순서·갱신 횟수·학습률은 그대로).
7. 마이크로 배치에서 메모리 부족이 나면 기울기를 그 마이크로 배치 전 상태로 되돌리고 한 행씩 다시 돌립니다(Stage 1·2 모두).
8. 로그 줄에 GPU 메모리(지금·구간 최대)와 나눠 돌린 배치 수·다시 돌린 횟수를 적습니다. 체크포인트는 15분마다.

사용: .venv/bin/python analysis_v15/R1_ladder90k/make_r1_kernel.py [실행 사본 경로] [--resume]
"""
import ast, hashlib, json, sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
SRC = ROOT / "name_that_llm_v12_H6.ipynb"
SRC_MD5_EXPECT = "c62d2de34eb126018c981b7d66efb37e"
RESUME = "--resume" in sys.argv
_args = [a for a in sys.argv[1:] if a != "--resume"]
DST = Path(_args[0]) if _args else HERE / ("kernel_b/ntl-v15r1-ladder90k-b.ipynb" if RESUME else "kernel/ntl-v15r1-ladder90k.ipynb")
TAG = "v15r1_90k"
POOL_MD5 = "10d1c13b5a9f9a8c3c2cf64a1d4508b8"
# 로컬 고정판으로 미리 뽑은 표본의 요약 (logs/strat_sample_local.log). 커널에서 같아야 학습을 시작합니다.
R1_EXPECT = dict(n_pool=230950, n=90000, idx_sum=10382285878, text_md5="b00ce0811fa474a6498b1426f5bebc1b")
BASE = {"batch_size": 4, "grad_accum": 2, "ngram_train_weights": [12.0], "use_deberta": False,
        "base_preference": ["4b-base"], "lora_pool_mode": "strat", "lora_pool_n": 90000,
        "lora_mem_probe": False, "lora_fold_subset": [0], "lora_stage1_eval_points": 8,
        "lora_file_tag": TAG, "stage1_budget_h": 6.0, "stage1_ckpt_min": 30, "lora_test": "folds"}
RESUME_STEP = 2087  # 커널 v1 출력의 체크포인트 (60.0분에 저장한 것)
if RESUME:
    # 커널 v1이 GPU 1.36시간을 썼습니다. 이어 하기 Stage 1 예산 5.1시간 + Stage 2 약 0.32시간이면 합계 7시간 안입니다.
    BASE.update(stage1_budget_h=5.1, stage1_ckpt_min=15, lora_split_tokens=1536)

# ---- --resume: 넓은 마이크로 배치 나눠 돌리기 + 메모리 부족 뒤 다시 하기 (노트북의 import torch 셀 끝에 붙임) ----
R1_MICRO_SRC = '''
# ---- v15-R1 이어 하기: 넓은 마이크로 배치 나눠 돌리기 + 메모리 부족 뒤 다시 하기 (기울기는 원래 마이크로 배치와 같음) ----
R1_MEM = dict(split=0, oom=0, calls=0, peak=0.0)
_R1_FAKE_OOM = {int(x) for x in os.environ.get("NTL_R1_FAKE_OOM", "").split(",") if x}  # CPU 점검에서만: 이 번째 마이크로 배치에서 가짜 메모리 부족


def r1_micro(model, tok, device, ids_list, starts, labels, weights, batch, n_parts, scaler, accum, fake_oom=False):
    """마이크로 배치 하나의 순전파·역전파. n_parts = 1이면 v9 코드 그대로(행 평균). 2 이상이면 행을 n_parts 조각으로 나눠 조각마다 돌립니다.
    조각 손실 = (행 손실 x 행 가중치)의 합 / 마이크로 배치 행 수라서, 조각 기울기의 합이 n_parts = 1의 기울기와 같습니다.
    돌려주는 값: 손실(float). 손실이 비정상이면 None(이때 부른 쪽이 기울기를 마이크로 배치 전 상태로 되돌립니다)."""
    if n_parts == 1:
        ids, mask, pool = collate(ids_list, starts, batch, tok.pad_token_id, device)
        if weights is None:
            loss = F.cross_entropy(model(ids, mask, pool), labels[batch].to(device), label_smoothing=0.05)
        else:  # v9: 가중치 평균이 1이므로 배치 크기로만 나눕니다(가중치 합으로 다시 나누지 않음).
            per_row = F.cross_entropy(model(ids, mask, pool), labels[batch].to(device), label_smoothing=0.05, reduction="none")
            loss = (per_row * weights[batch].to(device)).mean()
        if not torch.isfinite(loss):
            return None
        scaler.scale(loss / accum).backward()
        if fake_oom:
            raise torch.cuda.OutOfMemoryError("CPU 점검용 가짜 메모리 부족 (역전파 뒤)")
        return loss.item()
    total = 0.0
    for part in np.array_split(np.asarray(batch), n_parts):
        ids, mask, pool = collate(ids_list, starts, part, tok.pad_token_id, device)
        per_row = F.cross_entropy(model(ids, mask, pool), labels[part].to(device), label_smoothing=0.05, reduction="none")
        if weights is not None:
            per_row = per_row * weights[part].to(device)
        loss = per_row.sum() / len(batch)
        if not torch.isfinite(loss):
            return None
        scaler.scale(loss / accum).backward()
        total += loss.item()
        if fake_oom:
            raise torch.cuda.OutOfMemoryError("CPU 점검용 가짜 메모리 부족 (첫 조각 역전파 뒤)")
    return total


def r1_micro_step(model, tok, device, ids_list, starts, lengths, labels, weights, batch, scaler, accum, params, name, split_tokens):
    """마이크로 배치 하나. 넓으면(행 수 x 폭 > split_tokens, 3행 이상) 2조각으로 돌립니다. 메모리 부족이 나면 기울기를 이 마이크로 배치 전
    상태로 되돌리고 메모리를 비운 뒤 한 행씩 다시 돌립니다. 그래도 나면 예외를 그대로 올립니다.
    돌려주는 값: 손실 또는 None(비정상 손실, 기울기는 이 마이크로 배치 전 상태)."""
    R1_MEM["calls"] += 1
    wide = split_tokens > 0 and len(batch) > 2 and len(batch) * int(lengths[batch].max()) > split_tokens
    first = 2 if wide else 1
    plan = [first] + ([len(batch)] if len(batch) > first else [])
    R1_MEM["split"] += int(wide)
    saved = [None if p.grad is None else p.grad.detach().clone() for p in params]

    def restore():
        for p, g in zip(params, saved):
            p.grad = None if g is None else g.clone()

    for attempt, n_parts in enumerate(plan):
        err = None
        try:
            lv = r1_micro(model, tok, device, ids_list, starts, labels, weights, batch, n_parts, scaler, accum,
                          fake_oom=attempt == 0 and R1_MEM["calls"] in _R1_FAKE_OOM)
        except torch.cuda.OutOfMemoryError as e:
            if attempt + 1 == len(plan):
                raise
            err = str(e).splitlines()[0][:200]
        if err is None:
            if lv is None and n_parts > 1:
                restore()  # 뒤 조각에서 비정상 손실이 나오면 앞 조각이 더한 기울기를 되돌림
            return lv
        restore()
        R1_MEM["oom"] += 1
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()
        print(f"[{name}] 메모리 부족: 마이크로 배치 {R1_MEM['calls']}번째 ({len(batch)}행 x 폭 {int(lengths[batch].max())}, {n_parts}조각) → "
              f"기울기를 되돌리고 {plan[attempt + 1]}조각으로 다시 돌립니다 | {err}", flush=True)


def r1_mem_note(device):
    """로그 줄 끝에 붙이는 메모리 기록. 구간 최대값을 읽고 다시 0부터 잽니다."""
    note = f" | 나눠 돌린 배치 {R1_MEM['split']} | 메모리 부족 뒤 다시 {R1_MEM['oom']}"
    if device.type != "cuda":
        return note
    now, peak, res = (f() / 2**30 for f in (torch.cuda.memory_allocated, torch.cuda.max_memory_allocated, torch.cuda.memory_reserved))
    R1_MEM["peak"] = max(R1_MEM["peak"], peak)
    gc.collect()
    torch.cuda.reset_peak_memory_stats()
    return f" | GPU 메모리 지금 {now:.2f} / 구간 최대 {peak:.2f} / 잡아 둔 {res:.2f}GiB" + note
'''

src_md5 = hashlib.md5(SRC.read_bytes()).hexdigest()
print("원본:", SRC.name, "md5", src_md5, "(기대", SRC_MD5_EXPECT, ")", src_md5 == SRC_MD5_EXPECT)
assert src_md5 == SRC_MD5_EXPECT, "시작 노트북 md5가 다릅니다."
nb = json.load(open(SRC, encoding="utf-8"))


def rep(s, old, new, count=1):
    assert s.count(old) == count, (s.count(old), old[:70])
    return s.replace(old, new)


def code_cell(text):
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": text.splitlines(keepends=True)}


# strat_sample.py의 두 함수를 소스 그대로 꺼냅니다(커널과 로컬이 같은 코드).
_ss = (HERE / "strat_sample.py").read_text(encoding="utf-8")
_tree = ast.parse(_ss)
STRAT_SRC = "\n\n\n".join(ast.get_source_segment(_ss, n) for n in _tree.body
                          if isinstance(n, ast.FunctionDef) and n.name in ("strat_counts", "strat_sample"))
assert "def strat_counts" in STRAT_SRC and "def strat_sample" in STRAT_SRC

pre, run_cell = [], None  # pre: LoRA 실행 셀 앞의 코드 셀들
for c in nb["cells"]:
    s = "".join(c["source"])
    if c["cell_type"] != "code":
        continue
    if "drive.mount" in s or s.startswith("plt.rcParams.update") or s.startswith("# Colab 전용 준비"):
        continue
    if s.startswith("COMP = locate_competition_dir()"):
        # 4. 풀 파일 md5 확인 (고정판)
        s = rep(s, "pool = None\nif pool_path is not None:\n", f"""pool = None
if pool_path is not None:
    import hashlib  # 실행 사본 전용(v15-R1): Open Pool 고정판인지 확인
    _pool_md5 = hashlib.md5(Path(pool_path).read_bytes()).hexdigest()
    print("Open Pool 파일:", pool_path, "| md5", _pool_md5, "| 고정판", _pool_md5 == "{POOL_MD5}")
    assert _pool_md5 == "{POOL_MD5}", "Open Pool이 고정판(11/18)이 아닙니다."
""")
    elif s.startswith("cv_folds = list("):
        z = np.load(ROOT / "analysis_v4/oof_v4.npz", allow_pickle=True)
        ref = "".join(map(str, z["fold"].astype(int)))
        assert len(ref) == 2699 and set(ref) == set("01234")
        s = rep(s, 'print(f"프롬프트 그룹 KFold BA: {quick_cv(cv_folds):.4f}")', f'''# 실행 사본 전용(v15-R1, Kaggle): fold는 Kaggle 커널의 분할(analysis_v4/oof_v4.npz의 fold, 아래 2,699자리)을 그대로 씁니다.
_ref = np.array(list("{ref}"), dtype=int)
assert len(_ref) == len(train)
_f = np.zeros(len(train), dtype=int)
for _k, (_, _b) in enumerate(cv_folds):
    _f[_b] = _k
print("StratifiedGroupKFold가 Kaggle 커널 분할과 같은가:", bool((_f == _ref).all()), "| scikit-learn", __import__("sklearn").__version__)
cv_folds = [(np.where(_ref != k)[0], np.where(_ref == k)[0]) for k in range(CFG["n_folds"])]
print(f"fold별 행 수: {{[len(b) for _, b in cv_folds]}}")
print(f"프롬프트 그룹 KFold BA: {{quick_cv(cv_folds):.4f}}")''')
    elif s.startswith("FUNCTION_WORDS = set("):
        s = s.split("class MultiViewVectorizer")[0]  # sample_pool까지만 (n-gram 학습은 뺌)
        assert "def sample_pool" in s
    elif s.startswith("import torch"):
        # 1. 백본 확인: 4B
        s = rep(s, '''    assert mc.hidden_size == 4096 and mc.num_hidden_layers == 36, (
        f"8B가 아닙니다: hidden_size {mc.hidden_size}, num_hidden_layers {mc.num_hidden_layers}")''',
                '''    assert mc.hidden_size == 2560 and mc.num_hidden_layers == 36, (  # v15-R1: Qwen3-4B-Base (v9와 같은 백본)
        f"4B가 아닙니다: hidden_size {mc.hidden_size}, num_hidden_layers {mc.num_hidden_layers}")''')
        # 2. Stage 1 표본 규칙 strat
        s = rep(s, '''    if CFG["lora_pool_mode"] == "full":
        lp = pool
    else:
''', '''    if CFG["lora_pool_mode"] in ("full", "strat"):  # v15-R1: strat은 아래에서 프롬프트 id 겹침을 뺀 뒤 층화 추출
        lp = pool
    else:
''')
        s = rep(s, '''        lp = lp[~drop.values]
    lp = lp.reset_index(drop=True)
    yl = lp.model.map(L2I).values
''', '''        lp = lp[~drop.values]
    lp = lp.reset_index(drop=True)
    if CFG["lora_pool_mode"] == "strat":  # v15-R1: 예산 B의 행에서 라벨 층화 무작위 lora_pool_n행 (seed = CFG["seed"])
        import hashlib
        n_pool = len(lp)
        _idx, _take = strat_sample(lp.model.map(L2I).values, CFG["lora_pool_n"], CFG["seed"], K)
        lp = lp.iloc[_idx].reset_index(drop=True)
        _sig = hashlib.md5("".join(hashlib.md5(t.encode()).hexdigest() for t in lp.text).encode()).hexdigest()
        got = dict(n_pool=n_pool, n=len(lp), idx_sum=int(_idx.sum()), text_md5=_sig)
        print(f"Stage 1 strat 표본: 풀 {n_pool:,}행 → {len(lp):,}행 (seed {CFG['seed']}) | 행 번호 합 {got['idx_sum']} | "
              f"첫 5개 {_idx[:5].tolist()} | 지문 md5의 md5 {_sig}")
        if R1_EXPECT is not None:
            print("로컬 고정판으로 미리 뽑은 표본과 같은가:", got == R1_EXPECT, "| 기대", R1_EXPECT)
            assert got == R1_EXPECT, (got, R1_EXPECT)
    yl = lp.model.map(L2I).values
''')
        # 3. Stage 1만의 fold 0 로짓: fold 부분 실행에서도 재고 저장
        s = rep(s, '''    if CFG["lora_fold_subset"] is None or len(CFG["lora_fold_subset"]) == 0:
        s1 = predict_logits(model, tok, device, train.text.values[cv_folds[0][1]])
        print(f"stage1 fold 0 BA: {balanced_accuracy_score(y[cv_folds[0][1]], s1.argmax(1)):.4f} | {elapsed()}")
''', '''    if True:  # v15-R1: fold 부분 실행에서도 Stage 1만의 fold 0 로짓을 재고 저장
        _b0 = cv_folds[0][1]
        s1 = predict_logits(model, tok, device, train.text.values[_b0])
        print(f"stage1 fold 0 BA: {balanced_accuracy_score(y[_b0], s1.argmax(1)):.4f} | {elapsed()}")
        np.savez(WORK_DIR / STAGE1_FOLD0_FILE, oof=s1, idx=_b0, fold=0, y=y[_b0], ids=train.id.astype(str).values[_b0].astype("U"))
''')
        s = rep(s, '''STAGE1_VAL_FILE = f"ntl_lora_{CFG['lora_file_tag']}_stage1_val.jsonl"
''', '''STAGE1_VAL_FILE = f"ntl_lora_{CFG['lora_file_tag']}_stage1_val.jsonl"
STAGE1_FOLD0_FILE = f"ntl_lora_{CFG['lora_file_tag']}_stage1_fold0.npz"  # v15-R1
''')
        # 4. Stage 1이 끝나도 체크포인트를 지우지 않음 (출력에 남김)
        s = rep(s, '''    (WORK_DIR / STAGE1_CKPT).unlink(missing_ok=True)  # Stage 1 가중치를 저장했으므로 체크포인트는 지움
''', '''    # v15-R1: 체크포인트는 지우지 않고 출력에 남깁니다(결과 뒤 요청자가 지움)
''')
        if RESUME:
            # 6·7. 마이크로 배치 순전파·역전파를 r1_micro_step으로 (넓은 배치 나눠 돌리기는 Stage 1만, 메모리 부족 뒤 다시 하기는 Stage 1·2)
            s = rep(s, '''            ids, mask, pool = collate(ids_list, starts, batch, tok.pad_token_id, device)
            if weights is None:
                loss = F.cross_entropy(model(ids, mask, pool), labels[batch].to(device), label_smoothing=0.05)
            else:  # v9: 가중치 평균이 1이므로 배치 크기로만 나눕니다(가중치 합으로 다시 나누지 않음).
                per_row = F.cross_entropy(model(ids, mask, pool), labels[batch].to(device), label_smoothing=0.05, reduction="none")
                loss = (per_row * weights[batch].to(device)).mean()
            if torch.isfinite(loss):
                scaler.scale(loss / accum).backward()
                running = 0.98 * running + 0.02 * loss.item() if running else loss.item()
            else:
''', '''            # v15-R1 이어 하기: 식은 r1_micro(n_parts = 1)에 그대로 옮김. Stage 2는 넓은 배치를 나누지 않음(seed 42의 난수 순서 유지)
            _lv = r1_micro_step(model, tok, device, ids_list, starts, lengths, labels, weights, batch, scaler, accum, params, name,
                                CFG.get("lora_split_tokens", 0) if name == "stage1" else 0)
            if _lv is not None:
                running = 0.98 * running + 0.02 * _lv if running else _lv
            else:
''')
            # 8. 로그 줄에 메모리 기록
            s = rep(s, '''                print(f"[{name}] {step}/{n_steps} loss {running:.3f} | {(time.time() - start) / 60:.1f}분", flush=True)''',
                    '''                print(f"[{name}] {step}/{n_steps} loss {running:.3f} | {(time.time() - start) / 60:.1f}분" + r1_mem_note(device), flush=True)''')
            s = rep(s, '''        print(f"Stage 1 GPU 메모리 최대 사용량: {torch.cuda.max_memory_allocated() / 2**30:.1f}GB")''',
                    '''        print(f"Stage 1 GPU 메모리 최대 사용량: {max(R1_MEM['peak'], torch.cuda.max_memory_allocated() / 2**30):.1f}GB")''')
            # 5. 탐침을 쓰지 않은 실행의 이어 하기: probe.json을 요구하지 않음
            s = rep(s, '''    if (WORK_DIR / STAGE1_CKPT).exists():
        assert apply_probe(find_saved(PROBE_FILE), model), "이어 하기에는 첫 실행의 probe.json이 필요합니다(같은 배치 설정)."
''', '''    if (WORK_DIR / STAGE1_CKPT).exists() and not CFG["lora_mem_probe"]:
        print("이어 하기: 탐침을 쓰지 않은 실행이라 배치 설정은 CFG 그대로입니다(체크포인트의 배치 설정과 같은지는 train_stage가 확인).")
    elif (WORK_DIR / STAGE1_CKPT).exists():
        assert apply_probe(find_saved(PROBE_FILE), model), "이어 하기에는 첫 실행의 probe.json이 필요합니다(같은 배치 설정)."
''')
            s = s.rstrip("\n") + "\n\n" + R1_MICRO_SRC
        s = (s.rstrip("\n") + "\n\n\n# ---- v15-R1: Stage 1 표본 규칙 strat (analysis_v15/R1_ladder90k/strat_sample.py와 같은 코드) ----\n"
             + STRAT_SRC + "\n\n\n" + f"R1_EXPECT = {R1_EXPECT!r}\n"
             + 'if os.environ.get("NTL_R1_CPU_CHECK") == "1":  # 실행 사본 전용: CPU 점검(작은 가짜 모델)에서만 4B config assert를 끔\n'
               '    def check_backbone_config(mc):\n'
               '        print(f"CPU 점검: 4B config assert 끔 (hidden_size {mc.hidden_size}, num_hidden_layers {mc.num_hidden_layers})")\n'
               '    if os.environ.get("NTL_R1_EXPECT") == "none":  # 작은 표본으로 끝까지 돌리는 점검에서만 표본 요약 비교를 끔\n'
               '        R1_EXPECT = None\n')
    elif s.startswith("holdout_idx = cv_folds[0][1]"):
        s = rep(s, "print(f\"device={device}, base={base_dir}, LoRA 실행={run_lora}\")",
                "print(f\"device={device}, base={base_dir}, LoRA 실행={run_lora}\")\n"
                "if device.type == \"cuda\":\n"
                "    print(\"GPU:\", torch.cuda.get_device_name(0), \"| capability\", torch.cuda.get_device_capability(0), \"| torch\", torch.__version__,\n"
                "          \"| transformers\", __import__(\"transformers\").__version__, \"| 정밀도\", \"bf16\" if torch.cuda.get_device_capability(0)[0] >= 8 else \"fp16 + GradScaler\",\n"
                "          \"| GPU 수\", torch.cuda.device_count())")
        run_cell = s
        break
    pre.append(s)
assert run_cell is not None and len(pre) == 5, len(pre)
if RESUME:
    ast.parse(R1_MICRO_SRC)

PRELUDE = ("# Kaggle 실행 사본 전용(재는 일 v15-R1, 예산 사다리 90,000행 점): 설정 덮어쓰기를 여기서 합니다.\n"
           "import os\n"
           f"os.environ[\"NTL_CFG\"] = {json.dumps(BASE)!r}\n"
           "os.environ[\"PYTORCH_CUDA_ALLOC_CONF\"] = \"expandable_segments:True\"\n")
cells = [code_cell(PRELUDE)] + [code_cell(s) for s in pre]
if RESUME:
    cells.append(code_cell(
        "# 실행 사본 전용(v15-R1 이어 하기): 입력(커널 v1 출력)의 체크포인트와 검증 점을 실행 폴더로 복사해 그 자리에서 이어 합니다.\n"
        "import shutil\n"
        "_ck = find_optional(STAGE1_CKPT)\n"
        "assert _ck is not None, f\"입력에 {STAGE1_CKPT}가 없습니다(이어 할 체크포인트 없음).\"\n"
        "for _name in [STAGE1_CKPT, STAGE1_VAL_FILE]:\n"
        "    _p = find_optional(_name)\n"
        "    if _p is not None and not (WORK_DIR / _name).exists():\n"
        "        shutil.copy(_p, WORK_DIR / _name)\n"
        "        print(\"이어 하기 입력 복사:\", _p, \"->\", WORK_DIR / _name)\n"
        "_c = torch.load(WORK_DIR / STAGE1_CKPT, map_location=\"cpu\", weights_only=False)\n"
        "print(f\"이어 할 체크포인트: {_c['step']}/{_c['n_steps']} 스텝, 행 {_c['n_rows']:,}개, 마이크로 배치 {_c.get('batch_size')} x 누적 {_c.get('grad_accum')}, \"\n"
        "      f\"다음 마이크로 배치 {_c['bi']}, 건너뜀 {_c['skipped']}\")\n"
        f"R1_RESUME_STEP = None if os.environ.get(\"NTL_R1_EXPECT\") == \"none\" else {RESUME_STEP}  # CPU 점검에서만 끔\n"
        "assert R1_RESUME_STEP is None or (_c[\"step\"], _c[\"n_rows\"], _c[\"n_steps\"]) == (R1_RESUME_STEP, 90000, 11250), (_c[\"step\"], _c[\"n_rows\"], _c[\"n_steps\"])\n"
        "assert CFG.get(\"lora_split_tokens\", 0) > 0\n"
        "del _c\n"))
cells.append(code_cell(
    "# 실행 사본 전용(v15-R1): 시작 확인. 입력에 이 태그의 가중치가 있으면 멈춥니다.\n"
    "assert CFG[\"lora_fold_subset\"] == [0], CFG[\"lora_fold_subset\"]\n"
    "assert CFG[\"lora_pool_mode\"] == \"strat\" and CFG[\"base_preference\"] == [\"4b-base\"] and not CFG[\"lora_mem_probe\"]\n"
    "assert (CFG[\"batch_size\"], CFG[\"grad_accum\"]) == (4, 2), (CFG[\"batch_size\"], CFG[\"grad_accum\"])\n"
    "assert find_optional(STAGE1_FILE) is None and not any(find_optional(f) for f in FOLD_FILES), \"입력에 이 태그의 가중치가 이미 있습니다.\"\n"
    "print(\"== R1 START ==\", \"| 실행 폴더\", WORK_DIR.resolve(), \"| 파일\", STAGE1_FILE, STAGE1_CKPT, FOLD_FILES[0], OOF_PIECE_FILES[0],\n"
    "      \"| lora_pool_n\", CFG[\"lora_pool_n\"], \"| stage1_budget_h\", CFG[\"stage1_budget_h\"], \"| stage1_ckpt_min\", CFG[\"stage1_ckpt_min\"],\n"
    "      \"| 검증 점\", CFG[\"lora_stage1_eval_points\"], \"|\", elapsed(), flush=True)\n"))
# LoRA 실행 셀은 문자열로 넣고 try 안에서 돌립니다. 중간에 실패해도 커널이 정상 종료해 그때까지의 출력(Stage 1 가중치·체크포인트)이 남습니다.
cells.append(code_cell(
    "# 실행 사본 전용(v15-R1): LoRA 실행 셀(v12-H6 노트북 셀 그대로 + GPU 정보 줄). 실패해도 출력 파일이 남게 try 안에서 돌립니다.\n"
    f"_RUN_SRC = {run_cell!r}\n"
    "_r1_error = None\n"
    "try:\n"
    "    exec(compile(_RUN_SRC, \"<v15-R1 LoRA 실행 셀>\", \"exec\"), globals())\n"
    "except BaseException as _e:  # noqa: BLE001\n"
    "    import traceback\n"
    "    _r1_error = repr(_e)\n"
    "    traceback.print_exc()\n"
    "    print(\"LoRA 실행 셀 실패:\", _r1_error, \"|\", elapsed(), flush=True)\n"))
cells.append(code_cell(
    "# 실행 사본 전용(v15-R1): 요약과 끝 표시 줄\n"
    "_val = [json.loads(l) for l in open(WORK_DIR / STAGE1_VAL_FILE)] if (WORK_DIR / STAGE1_VAL_FILE).exists() else []\n"
    "print(\"Stage 1 검증 점(fold 0): 스텝, 검증 손실, BA =\", [(d[\"step\"], round(d[\"val_loss\"], 4), round(d[\"val_ba\"], 4)) for d in _val])\n"
    "_ok = False\n"
    "if (WORK_DIR / STAGE1_FOLD0_FILE).exists():\n"
    "    _z = np.load(WORK_DIR / STAGE1_FOLD0_FILE)\n"
    "    print(f\"[R1] Stage 1만 fold 0 BA {balanced_accuracy_score(_z['y'], _z['oof'].argmax(1)):.4f} ({len(_z['y'])}행) | {STAGE1_FOLD0_FILE}\")\n"
    "if (WORK_DIR / OOF_PIECE_FILES[0]).exists():\n"
    "    _z = np.load(WORK_DIR / OOF_PIECE_FILES[0])\n"
    "    print(f\"[R1] Stage 2 fold 0 단독 BA(BA90) {balanced_accuracy_score(_z['y'], _z['oof'].argmax(1)):.4f} ({len(_z['y'])}행) | {OOF_PIECE_FILES[0]}\")\n"
    "    _ok = _z[\"oof\"].shape == (len(cv_folds[0][1]), K) and bool(np.isfinite(_z[\"oof\"]).all()) and (WORK_DIR / FOLD_FILES[0]).exists()\n"
    "print(\"실행 폴더 파일:\", sorted((p.name, p.stat().st_size) for p in WORK_DIR.iterdir() if p.is_file()))\n"
    "if _ok and _r1_error is None and len(_val) == CFG[\"lora_stage1_eval_points\"]:\n"
    "    print(\"== R1 DONE ==\", elapsed(), flush=True)\n"
    "elif _r1_error is None and not (WORK_DIR / STAGE1_FILE).exists() and (WORK_DIR / STAGE1_CKPT).exists():\n"
    "    print(\"STAGE1 미완료: 체크포인트만 남김.\", \"== R1 STAGE1 INCOMPLETE ==\", elapsed(), flush=True)\n"
    "else:\n"
    "    print(\"== R1 FAIL ==\", _r1_error, \"| 검증 점\", len(_val), elapsed(), flush=True)\n"))

nb["cells"] = cells
for c in cells:
    ast.parse("".join(c["source"]))
    c["outputs"], c["execution_count"] = [], None
ast.parse(run_cell)
DST.parent.mkdir(parents=True, exist_ok=True)
json.dump(nb, open(DST, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print(DST, len(cells), "cells | NTL_CFG", BASE, "| md5", hashlib.md5(DST.read_bytes()).hexdigest())
