"""실험 v17-H1 (design.md, S1 task_32692c5c7d6f, S8 반성 6회 3.2·R19): v15-H11 실행 사본 train_h11_run.py -> train_v17h1_run.py.
H11(2판)과 같은 설정에서 바꾸는 것은 **시작 가중치와 lr**뿐입니다(그리고 그에 딸린 것):
  - 시작 가중치: H11 Stage 1 끝 가중치 out/v15/H11/run_main/ntl_lora_v15h11_stage1.pt(LoRA 108개·깊이 LayerNorm·머리, md5 6b21c110…)를 읽고
    Stage 1을 한 epoch 더(풀 전체 230,950행, 28,869스텝). 옵티마이저 상태는 없으므로 새 AdamW·새 warmup·cosine.
  - lr 1e-4 -> 5e-5, warmup 10% -> 5% (design.md 2장: 2 epoch cosine(최고 1e-4)의 뒤 절반이 5e-5에서 0으로 내려가는 것과 같은 모양).
  - Stage 1 배치 순서 seed 42 -> 43 (= H11 seed 42 + epoch 1, 한 번에 2 epoch을 돌렸을 때의 둘째 epoch 순서). LoRA·머리 초기값은 읽은 가중치라 seed와 무관.
  - 탐침은 다시 하지 않고 H11 probe.json(P3 8 x 1, checkpointing, md5 a6b4f076…)을 그대로 씀(같은 A100·같은 배치 설정). 그래서 Stage 1 예산을 직접 줌(8.0h).
  - 곡선(R17): 50% 전 점은 기록만. H3m 비교(h8_curve_stop)는 끔. 발산 규칙(H11 2판) 중 '두 점 연속 오름'은 점 4(50%)부터만, NaN·inf는 모든 점.
  - 실패 기준(결과 전): Stage 1 끝(100% 점) fold 0 검증 손실 > H11 끝 1.0999이면 Stage 2를 하지 않음(== H8 CURVE STOP ==, 종료 코드 6).
  - 시작 점검: 읽은 가중치로 fold 0 540행을 예측해 H11 100% 점(검증 손실 1.0999, BA 0.5741)과 ±0.02 안인지 봄(아니면 멈춤).
그 밖은 이름·경로만: tag v17h1, out/v17/H1/, v17h1_gpu_main.json. 표시 줄("== H8 ... ==")과 H11 줄 문구는 Colab 도구(vm_chain.py)가 읽으므로 그대로.
사용: make_v17h1_run.py [<train_h11_run.py> <실행 사본 .py>]
"""
import ast
import hashlib
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
src = sys.argv[1] if len(sys.argv) > 1 else str(HERE.parents[1] / "analysis_v15/H11_14b_lr1e4_50/train_h11_run.py")
dst = sys.argv[2] if len(sys.argv) > 2 else str(HERE / "train_v17h1_run.py")
s = open(src, encoding="utf-8").read()
SRC_MD5 = hashlib.md5(s.encode()).hexdigest()
assert SRC_MD5 == "b50e700c87f06a29bde497f464ecc349", f"train_h11_run.py가 H11 2판과 다릅니다: {SRC_MD5}"


def rep(old, new, count=1):
    global s
    assert s.count(old) == count, (s.count(old), old[:90])
    s = s.replace(old, new)


s = ("# v17-H1: make_v17h1_run.py가 H11 실행 사본(md5 " + SRC_MD5 + ")에서 만듦. H11 Stage 1 끝 가중치에서 이어 둘째 epoch, lr 5e-5·warmup 5%. "
     "직접 고치지 마세요.\n" + s)
# ---- 설정 ----
rep('    stage1_epochs=1, stage1_lr=1e-4,  # H8b:', '    stage1_epochs=1, stage1_lr=5e-5,  # v17-H1: 1e-4 -> 5e-5 (둘째 epoch, design.md 2장). H8b:')
rep('    h8b_stage1_warmup_frac=0.10,  # H8b:', '    h8b_stage1_warmup_frac=0.05,  # v17-H1: 10% -> 5%. H8b:')
rep('    main_budget_h=9.0,           # H11:', '    main_budget_h=9.0,           # v17-H1: GPU 한도 10시간 - VM 준비 몫 1.0시간(탐침 안 함이라 출력용). H11:')
rep('''                 stage1_budget_h=None, probe_max_stage1_h=None, h3_expect_stage1_rows=230950),''',
    '''                 stage1_budget_h=8.0, probe_max_stage1_h=None, h3_expect_stage1_rows=230950),  # v17-H1: 탐침을 안 하므로 Stage 1 예산을 직접 줌(H11 실측 7.07h x 1.13)''')
rep("    h8_curve_stop={'2': 0.4537, '4': 0.4741, 'margin': 0.03},  # H8:",
    "    h8_curve_stop=None,  # v17-H1: H3m 비교 곡선 점검 끔(R17, 이어 학습이라 기준이 다름). H8:")
rep("    h11_train_ema_given={'1': 2.3107, '2': 2.1423},  # H11 2판:",
    "    h11_train_ema_given=None,  # v17-H1: 처음부터 2판 코드라 곡선 파일에 학습 EMA가 다 적힘. H11 2판은 {'1': 2.3107, '2': 2.1423}:")
rep('    h8_rows_md5=', '''    v17_init_path="out/v15/H11/run_main/ntl_lora_v15h11_stage1.pt",  # v17-H1: 시작 가중치(ROOT 기준). None이면 H11처럼 처음부터
    v17_init_md5="6b21c110660e17339145856696640665",  # v17-H1: H11 Stage 1 끝 가중치 md5 (None이면 안 봄, CPU smoke)
    v17_init_expect={"loss": 1.0999, "ba": 0.5741, "tol": 0.02},  # v17-H1: 시작 가중치의 fold 0 검증 손실·BA = H11 100% 점 (±tol 밖이면 멈춤, None이면 기록만)
    v17_probe_path="out/v15/H11/run_main/probe.json",  # v17-H1: 탐침 대신 이 probe.json을 작업 폴더로 복사해 씀(md5 아래). None이면 H11처럼 탐침
    v17_probe_md5="a6b4f076b4d1a776f3c314eb58e21993",
    v17_stage1_batch_seed=43,    # v17-H1: Stage 1 배치 순서 seed (H11 42 + epoch 1)
    v17_div_min_j=4,             # v17-H1(R17): '두 점 연속 오름' 발산 규칙은 점 4(50%)부터. NaN·inf는 모든 점
    v17_stage1_end_max_loss=1.0999,  # v17-H1 실패 기준: Stage 1 끝 fold 0 검증 손실이 이보다 크면 Stage 2 안 함 (None이면 안 봄)
    h8_rows_md5=''')
# ---- 이름·경로 ----
rep('os.environ.setdefault("NTL_WORK", str(ROOT / "out/v15/H11/run_main"))  # H11', 'os.environ.setdefault("NTL_WORK", str(ROOT / "out/v17/H1/run_main"))  # v17-H1')
rep('os.environ.setdefault("NTL_OUT", str(ROOT / "out/v15/H11"))  # H11:', 'os.environ.setdefault("NTL_OUT", str(ROOT / "out/v17/H1"))  # v17-H1:')
rep('GPU_JSON = OUT_DIR / "h11_gpu_main.json"  # H11', 'GPU_JSON = OUT_DIR / "v17h1_gpu_main.json"  # v17-H1')
rep('    lora_file_tag="v15h11",      # H11:', '    lora_file_tag="v17h1",       # v17-H1:')
rep("print(f\"== H8 시작 (H11:",
    "print(f\"== H8 시작 (v17-H1: 시작 가중치 {CFG['v17_init_path']}, Stage 1 배치 seed {CFG['v17_stage1_batch_seed']}, "
    "Stage 1 끝 검증 손실 상한 {CFG['v17_stage1_end_max_loss']}) (H11:")
# ---- Stage 1 배치 순서 seed ----
rep('''    batch_seed = CFG["seed"]
    hashes = {}''', '''    batch_seed = CFG["v17_stage1_batch_seed"] if name == "stage1" and CFG.get("v17_stage1_batch_seed") is not None else CFG["seed"]  # v17-H1
    hashes = {}''')
# ---- 탐침 대신 H11 probe.json, 시작 가중치 읽기·점검 ----
rep('''    if (WORK_DIR / STAGE1_CKPT).exists():
        assert apply_probe(find_saved(PROBE_FILE), model), "이어 하기에는 첫 실행의 probe.json이 필요합니다(같은 배치 설정)."
    elif CFG["lora_mem_probe"]:''', '''    if (WORK_DIR / STAGE1_CKPT).exists():
        assert apply_probe(find_saved(PROBE_FILE), model), "이어 하기에는 첫 실행의 probe.json이 필요합니다(같은 배치 설정)."
    elif CFG.get("v17_probe_path"):  # v17-H1: 탐침 안 함, H11 probe.json을 그대로
        v17_copy_probe()
        assert apply_probe(find_saved(PROBE_FILE), model), "v17-H1: H11 probe.json에 고른 설정이 없습니다."
    elif CFG["lora_mem_probe"]:''')
rep('''    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    val_idx = cv_folds[0][1]
''', '''    if not (WORK_DIR / STAGE1_CKPT).exists() and CFG.get("v17_init_path"):  # v17-H1: 첫 VM(체크포인트 없음)에서만 시작 가중치를 읽음
        v17_load_init(model, tok, device)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    val_idx = cv_folds[0][1]
''')
rep('''def run_stage1(model, tok, device, lora_pool, lora_w):''', '''def v17_copy_probe():
    """v17-H1: H11 probe.json(md5 확인)을 작업 폴더로 복사(이미 있으면 그대로 = 이어 하는 VM이 받은 것)."""
    if (WORK_DIR / PROBE_FILE).exists():
        print(f"v17-H1: 작업 폴더의 {PROBE_FILE}를 씀 (md5 {md5_file(WORK_DIR / PROBE_FILE)})", flush=True)
        return
    p = ROOT / CFG["v17_probe_path"]
    m = md5_file(p)
    assert CFG.get("v17_probe_md5") in (None, m), f"v17-H1: {p} md5 {m} != {CFG['v17_probe_md5']}"
    shutil.copy2(p, WORK_DIR / PROBE_FILE)
    print(f"v17-H1: 탐침 안 함, {p} (md5 {m})를 {WORK_DIR / PROBE_FILE}로 복사해 씀", flush=True)


def v17_load_init(model, tok, device):
    """v17-H1: H11 Stage 1 끝 가중치를 읽고(md5·구조·echo·풀 모드·파라미터 수 확인) fold 0 540행으로 시작 점검(H11 100% 점과 비교)."""
    p = ROOT / CFG["v17_init_path"]
    m = md5_file(p)
    assert CFG.get("v17_init_md5") in (None, m), f"v17-H1: 시작 가중치 {p} md5 {m} != {CFG['v17_init_md5']}"
    load_lora(model, p)
    vi = cv_folds[0][1]
    t = time.time()
    lg = predict_logits(model, tok, device, train.text.values[vi], tag="v17_init")
    loss = F.cross_entropy(torch.from_numpy(lg).float(), torch.from_numpy(y[vi]).long()).item()
    ba = balanced_accuracy_score(y[vi], lg.argmax(1))
    ex = CFG.get("v17_init_expect")
    ok = True if not ex else all(abs(v - ex[k]) <= ex["tol"] for k, v in (("loss", loss), ("ba", ba)) if ex.get(k) is not None)
    print(f"v17-H1 시작 가중치 {p} (md5 {m}): fold 0 {len(vi)}행 검증 손실 {loss:.4f} | BA {ba:.4f} | 기대 {ex} -> {ok} | "
          f"{(time.time() - t) / 60:.1f}분 | {elapsed()}", flush=True)
    CHECKS["V17_init"] = dict(path=str(p), md5=m, loss=float(loss), ba=float(ba), expect=ex, ok=bool(ok))
    if not ok:
        save_gpu_json()
    assert ok, f"v17-H1 시작 점검 실패: 손실 {loss:.4f} BA {ba:.4f}, 기대 {ex}"


def run_stage1(model, tok, device, lora_pool, lora_w):''')
# ---- 발산 규칙: 두 점 연속 오름은 점 v17_div_min_j부터 (R17) ----
rep('''            if len(_hist) >= 3 and _hist[-1] > _hist[-2] > _hist[-3]:
                _w = f"검증 손실 두 점 연속 오름 {_hist[-3]:.4f} -> {_hist[-2]:.4f} -> {_hist[-1]:.4f}"
                (_why if _trup(_js[-1], _js[-3]) else _rec2).append(''', '''            if len(_hist) >= 3 and _hist[-1] > _hist[-2] > _hist[-3]:
                _w = f"검증 손실 두 점 연속 오름 {_hist[-3]:.4f} -> {_hist[-2]:.4f} -> {_hist[-1]:.4f}"
                if _j < (CFG.get("v17_div_min_j") or 0):  # v17-H1(R17): 50% 전 점은 기록만
                    _w += f" (v17-H1 R17: 점 {_j} < {CFG['v17_div_min_j']}, 50% 전은 기록만)"
                    _rec2.append(_w)
                    _w = None
                if _w is not None:
                    (_why if _trup(_js[-1], _js[-3]) else _rec2).append(''')
# ---- 실패 기준: Stage 1 끝 검증 손실 > H11 끝이면 Stage 2 안 함 ----
rep('''if not lora_stage_ok:
    print(f"{FAIL_MARK} LoRA 학습을 마치지 못했습니다(STAGE1 미완료 또는 탐침 멈춤). | {elapsed()}", flush=True)
    sys.exit(1)
''', '''if not lora_stage_ok:
    print(f"{FAIL_MARK} LoRA 학습을 마치지 못했습니다(STAGE1 미완료 또는 탐침 멈춤). | {elapsed()}", flush=True)
    sys.exit(1)
if CFG.get("v17_stage1_end_max_loss") is not None:  # v17-H1 실패 기준(design.md 5장): 곡선 파일의 100% 점
    _v17p = [d_ for d_ in stage1_val_points() if d_["step"] == d_["n_steps"]]
    _v17l = _v17p[-1]["val_loss"] if _v17p else None
    _v17ok = _v17l is not None and math.isfinite(_v17l) and _v17l <= CFG["v17_stage1_end_max_loss"]
    print(f"v17-H1 Stage 1 끝 점검: fold 0 검증 손실 {_v17l} vs H11 끝 {CFG['v17_stage1_end_max_loss']} -> {'Stage 2로 계속' if _v17ok else '멈춤'} | "
          f"BA {_v17p[-1]['val_ba'] if _v17p else None}", flush=True)
    CHECKS["V17_end"] = dict(val_loss=_v17l, max_loss=CFG["v17_stage1_end_max_loss"], ok=bool(_v17ok), ba=_v17p[-1]["val_ba"] if _v17p else None)
    if not _v17ok:
        save_gpu_json()
        print(f"== H8 CURVE STOP == v17-H1 Stage 1 끝 검증 손실 {_v17l} > H11 끝 {CFG['v17_stage1_end_max_loss']}: Stage 2를 하지 않습니다"
              f"(design.md 5장, Stage 1 가중치는 남김). | {elapsed()}", flush=True)
        sys.exit(6)
''')
ast.parse(s)
open(dst, "w", encoding="utf-8").write(s)
print("만듦", dst, hashlib.md5(s.encode()).hexdigest())
