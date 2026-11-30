"""name_that_llm_v12_H4.ipynb -> name_that_llm_v12_H6.ipynb (v12-H6: Qwen3-8B-Base LoRA를 네 번째 분기로 학습).

설계: analysis_v12/H6_qwen8b_lora/design.md 5장(1~5)과 3.7절(S1 조건). 원본은 읽기만 합니다.
1. CFG: base_preference=["8b-base"], lora_pool_mode="sample", lora_pool_per_label=2500, stage1_budget_h=10.5,
   stage1_ckpt_min=60(3.7절), lora_file_tag="v12h6_8b", 새 키 lora_grad_ckpt(False), lora_mem_probe(True),
   lora_fold_subset(None = 전부), lora_stage1_eval_points(10, 3.7절의 Stage 1 검증 10점).
2. config assert(T2: hidden 4096, 36층), 메모리 탐침과 설정 선택(3.3절, probe.json), gradient checkpointing(P3),
   첫 갱신의 LoRA B grad norm 출력.
3. 예산에 닿으면 가중치 갱신 경계에서 체크포인트만 저장하고 Stage 1 가중치 파일은 쓰지 않음("STAGE1 미완료", 3.5절).
4. fold 부분 실행(lora_fold_subset)과 fold별 OOF 조각 저장, 합치기(merge_lora_pieces, 3.5절 K2).
5. 파일 이름 tag: Stage 1·체크포인트 파일도 ntl_lora_{lora_file_tag}_stage1*.pt.
머리말(셀 0)과 4장 설명(셀 17)에 v12-H6 문단을 넣습니다. 끝에 원본과의 코드 셀 줄 단위 diff를 출력합니다.

사용: .venv/bin/python analysis_v12/H6_qwen8b_lora/make_v12_H6.py
"""
import ast, difflib, hashlib, json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "name_that_llm_v12_H4.ipynb"
DST = ROOT / "name_that_llm_v12_H6.ipynb"
SRC_MD5 = hashlib.md5(SRC.read_bytes()).hexdigest()
print("원본:", SRC.name, "md5", SRC_MD5)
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


assert get(0).startswith("> **v12-H4 학습 노트북")
assert get(8).startswith("import gc, glob, json")
assert get(17).startswith("## 4. LoRA 분류기")
assert get(18).startswith("import torch")
assert get(19).startswith("holdout_idx = cv_folds[0][1]")
old_code = {i: get(i) for i, c in enumerate(cells) if c["cell_type"] == "code"}

# ---------------------------------------------------------------- 셀 0: 머리말
put(0, """> **v12-H6 학습 노트북 · Qwen3-8B-Base LoRA (네 번째 분기)** · 학습 전
>
> v12-H4 노트북의 LoRA 분기를 Qwen3-8B-Base로 학습하는 노트북입니다. 구조(앞 18층, 깊이 7개 풀링, LoRA r 16, echo 입력)는 v9와 같고 백본만 바뀝니다(`analysis_v12/H6_qwen8b_lora/design.md`).
>
> - Stage 1은 라벨당 2,500개 표본(`lora_pool_mode="sample"`, 약 45,000행)으로 합니다.
> - Stage 1 전에 T4 메모리 탐침으로 마이크로 배치 설정(P1 2 x 4, P2 1 x 8, P3 4 x 2 + gradient checkpointing)을 고르고 `probe.json`에 남깁니다.
> - Stage 1이 시간 예산(10.5시간)에 닿으면 체크포인트만 남기고 Stage 1 가중치는 쓰지 않습니다. 이어 하기 커널로 마저 합니다.
> - `lora_fold_subset`으로 일부 fold만 학습하고, fold별 OOF 조각을 합칠 수 있습니다(GPU 두 장으로 Stage 2를 나눠 돌릴 때).
> - 파일 이름 태그는 `v12h6_8b`입니다. 노트북을 만든 스크립트는 `analysis_v12/H6_qwen8b_lora/make_v12_H6.py`입니다.

아래는 v12-H4 노트북의 머리말입니다.

""" + get(0))

# ---------------------------------------------------------------- 셀 17: 4장 설명
sub(17, "### v12-H4: Stage 2 시드\n", """### v12-H6: Qwen3-8B-Base

백본을 Qwen3-8B-Base로 바꿉니다. 8B도 36층이라 앞 18층이 4B와 같은 상대 깊이입니다.

| 설정 | 뜻 | 값 |
|---|---|---|
| `base_preference` | 읽을 백본. 읽은 config가 hidden 4096, 36층인지 확인합니다 | `["8b-base"]` |
| `lora_pool_mode`, `lora_pool_per_label` | Stage 1 데이터 | `"sample"`, 2,500 |
| `lora_mem_probe` | Stage 1 전에 마이크로 배치 설정 세 개를 재 보고 하나를 고릅니다(최대 메모리 14.0GiB 이하 중 가장 빠른 것, 5% 안 동률이면 P1 → P2 → P3) | True |
| `lora_grad_ckpt` | gradient checkpointing(`use_reentrant=False`). 탐침이 P3를 고르면 켜집니다 | False |
| `stage1_budget_h`, `stage1_ckpt_min` | Stage 1 시간 예산과 체크포인트 간격. 예산에 닿으면 체크포인트만 남깁니다 | 10.5시간, 60분 |
| `lora_stage1_eval_points` | Stage 1 스텝의 몇 등분마다 train fold 0으로 검증 손실·BA를 잴지 | 10 |
| `lora_fold_subset` | Stage 2에서 학습할 fold(예 `[0, 1, 2]`, `[3, 4, "full"]`). `[]`면 Stage 1만 합니다 | None (전부) |

- 탐침이 바꾼 LoRA·헤드 가중치와 옵티마이저는 버리고, Stage 1은 처음 상태에서 시작합니다.
- fold마다 OOF 조각 `ntl_lora_v12h6_8b_oof_fold{k}.npz`를 저장합니다. 부분 실행 뒤에는 `merge_lora_pieces()`로 OOF 파일 하나를 만듭니다.

### v12-H4: Stage 2 시드
""")

# ---------------------------------------------------------------- 셀 8: CFG (변경 1)
sub(8, 'base_preference=["4b-base", "8b-base", "1.7b-base", "0.6b-base"],',
    'base_preference=["8b-base"],  # v12-H6: Qwen3-8B-Base만 (build_classifier가 hidden 4096, 36층인지 확인)')
sub(8, 'lora_pool_mode="full",       # v9:', 'lora_pool_mode="sample",     # v12-H6: 라벨당 lora_pool_per_label개 표본. v9:')
sub(8, "lora_pool_per_label=2500,    # lora_pool_mode=\"sample\"일 때만 씀",
    "lora_pool_per_label=2500,    # lora_pool_mode=\"sample\"일 때만 씀 (v12-H6: 2500, 약 45,000행)")
sub(8, "stage1_epochs=1, stage1_lr=2e-4, stage1_budget_h=14.0,  # v9:",
    "stage1_epochs=1, stage1_lr=2e-4, stage1_budget_h=10.5,  # v12-H6: 10.5 (예산에 닿으면 체크포인트만 남김). v9:")
sub(8, "stage1_ckpt_min=10,          # v9:", "stage1_ckpt_min=60,          # v12-H6: 60분 (S1 조건). v9:")
sub(8, '    lora_file_tag="v9",          # v12-H4: fold·full·OOF 파일 이름 ntl_lora_{tag}_*. Stage 1 파일 이름은 v9 그대로\n',
    '    lora_file_tag="v12h6_8b",    # v12-H6: 모든 LoRA 파일 이름 ntl_lora_{tag}_* (Stage 1·체크포인트 포함). v12-H4: fold·full·OOF 파일 이름\n'
    '    lora_grad_ckpt=False,        # v12-H6: gradient checkpointing (use_reentrant=False). 탐침이 P3를 고르면 True가 됨\n'
    '    lora_mem_probe=True,         # v12-H6: Stage 1 전에 마이크로 배치 설정 P1·P2·P3를 재고 하나를 고름 (probe.json)\n'
    '    lora_fold_subset=None,       # v12-H6: Stage 2에서 학습할 fold (예 [0, 1, 2], [3, 4, "full"]). None = 전부, [] = Stage 1만\n'
    '    lora_stage1_eval_points=10,  # v12-H6: Stage 1 스텝의 10%마다 train fold 0으로 검증 손실·BA (0이면 끔)\n')

# ---------------------------------------------------------------- 셀 18 (변경 2~5)
# 2. config assert, gradient checkpointing
sub(18, """    mc = AutoConfig.from_pretrained(base_dir)
    keep = min(CFG["keep_layers"], mc.num_hidden_layers)
""", """    mc = AutoConfig.from_pretrained(base_dir)
    check_backbone_config(mc)  # v12-H6: 8B인지 확인 (4B를 잘못 읽지 않게)
    n_layers_orig = mc.num_hidden_layers
    keep = min(CFG["keep_layers"], mc.num_hidden_layers)
""")
sub(18, """    print(f"LoRA 층 {n_lora}개, 학습 파라미터 {trainable:,}개, 깊이 {depths}")
    return model, tok
""", """    print(f"LoRA 층 {n_lora}개, 학습 파라미터 {trainable:,}개, 깊이 {depths}")
    print(f"T2 백본 config: hidden_size {mc.hidden_size} / num_hidden_layers {n_layers_orig} / 남긴 층 {keep} / LoRA 층 {n_lora}")
    set_grad_ckpt(model, CFG["lora_grad_ckpt"])
    return model, tok


def check_backbone_config(mc):
    \"\"\"v12-H6: 읽은 백본이 Qwen3-8B-Base(hidden 4096, 36층)인지 확인합니다. CPU 점검(작은 가짜 모델)에서만 이 함수를 바꿔 끕니다.\"\"\"
    assert mc.hidden_size == 4096 and mc.num_hidden_layers == 36, (
        f"8B가 아닙니다: hidden_size {mc.hidden_size}, num_hidden_layers {mc.num_hidden_layers}")


def set_grad_ckpt(model, on):
    \"\"\"v12-H6: gradient checkpointing 켜기/끄기 (P3).\"\"\"
    if on:
        model.trunk.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    elif getattr(model.trunk, "is_gradient_checkpointing", False):
        model.trunk.gradient_checkpointing_disable()
    CFG["lora_grad_ckpt"] = bool(on)


def lora_b_grad_norm(model):
    \"\"\"v12-H6: LoRA B 행렬 기울기의 전체 L2 노름. 0보다 커야 LoRA까지 기울기가 흐르는 것입니다.\"\"\"
    sq = [m.B.weight.grad.float().norm() ** 2 for m in model.modules()
          if isinstance(m, LoRALinear) and m.B.weight.grad is not None]
    return float(torch.stack(sq).sum().sqrt()) if sq else 0.0
""")

# 3. train_stage: 예산 → 체크포인트만, 검증 점, 첫 갱신 grad norm, 반환값
sub(18, """def train_stage(model, tok, device, texts, labels, epochs, lr, budget_h, name, weights=None, ckpt_path=None):
    \"\"\"weights: 행마다 손실 가중치(None이면 모두 1). ckpt_path: 주면 CFG["stage1_ckpt_min"]분마다 저장하고, 파일이 있으면 이어 합니다(v9).\"\"\"
""", """def train_stage(model, tok, device, texts, labels, epochs, lr, budget_h, name, weights=None, ckpt_path=None, eval_fn=None):
    \"\"\"weights: 행마다 손실 가중치(None이면 모두 1). ckpt_path: 주면 CFG["stage1_ckpt_min"]분마다 저장하고, 파일이 있으면 이어 합니다(v9).
    v12-H6: 끝까지 돌면 True, 시간 예산에 닿으면 False. 체크포인트를 쓰면 예산에 닿을 때 갱신 경계에서 그 자리를 저장합니다.
    eval_fn(step, n_steps): 전체 스텝의 1/CFG["lora_stage1_eval_points"]마다 부릅니다.\"\"\"
""")
sub(18, """        assert ck["n_rows"] == len(texts) and ck["n_steps"] == n_steps, (
            f"{ckpt_path}는 행 {ck['n_rows']:,}개 / {ck['n_steps']}스텝 학습의 체크포인트인데 지금은 {len(texts):,}개 / {n_steps}스텝입니다.")
""", """        assert ck["n_rows"] == len(texts) and ck["n_steps"] == n_steps, (
            f"{ckpt_path}는 행 {ck['n_rows']:,}개 / {ck['n_steps']}스텝 학습의 체크포인트인데 지금은 {len(texts):,}개 / {n_steps}스텝입니다.")
        assert (ck.get("batch_size", CFG["batch_size"]), ck.get("grad_accum", accum)) == (CFG["batch_size"], accum), (
            f"체크포인트의 배치 설정 {ck.get('batch_size')} x {ck.get('grad_accum')}이 지금 {CFG['batch_size']} x {accum}과 다릅니다.")  # v12-H6
""")
sub(18, """    last_ck = time.time()
    log_every = max(1, n_steps // (50 if use_ckpt else 10))
""", """    last_ck = time.time()
    log_every = max(1, n_steps // (50 if use_ckpt else 10))
    eval_every = n_steps // CFG["lora_stage1_eval_points"] if eval_fn is not None and CFG["lora_stage1_eval_points"] > 0 else 0  # v12-H6
    grad_printed = False  # v12-H6: 첫 갱신의 LoRA B grad norm을 한 번 출력

    def save_ckpt(epoch, next_bi):  # v12-H6: 주기 저장과 예산 도달 저장이 함께 씀 (v9 코드와 같은 내용 + 배치 설정)
        torch.save({"state": trainable_state(model), "optim": optim.state_dict(), "sched": sched.state_dict(),
                    "scaler": scaler.state_dict(), "epoch": epoch, "bi": next_bi, "step": step, "skipped": skipped,
                    "running": float(running), "n_rows": len(texts), "n_steps": n_steps,
                    "batch_size": CFG["batch_size"], "grad_accum": accum}, str(ckpt_path) + ".tmp")
        os.replace(str(ckpt_path) + ".tmp", ckpt_path)
        print(f"[{name}] 체크포인트 저장: {step}/{n_steps} 스텝 | {(time.time() - start) / 60:.1f}분", flush=True)
""")
sub(18, """            if time.time() - start > budget_h * 3600:
                print(f"[{name}] 시간 예산 도달, {step}/{n_steps} 스텝에서 중단")
                model.eval()
                return
""", """            if time.time() - start > budget_h * 3600 and (not use_ckpt or bi % accum == 0):
                # v12-H6: 체크포인트를 쓰면 가중치 갱신 경계(누적 시작)에서만 멈추고, 이 자리를 저장해 이어 하기가 여기서 시작하게 함
                print(f"[{name}] 시간 예산 도달, {step}/{n_steps} 스텝에서 중단")
                if use_ckpt:
                    save_ckpt(epoch, bi)
                model.eval()
                return False
""")
sub(18, """            scaler.unscale_(optim)
            torch.nn.utils.clip_grad_norm_(params, 1.0)
""", """            scaler.unscale_(optim)
            if not grad_printed:  # v12-H6
                grad_printed = True
                print(f"[{name}] 첫 갱신 LoRA B grad norm {lora_b_grad_norm(model):.3e} (0보다 커야 함) | "
                      f"gradient checkpointing {bool(getattr(model.trunk, 'is_gradient_checkpointing', False))} | "
                      f"마이크로 배치 {CFG['batch_size']} x 누적 {accum}", flush=True)
            torch.nn.utils.clip_grad_norm_(params, 1.0)
""")
sub(18, """            if step % log_every == 0:
                print(f"[{name}] {step}/{n_steps} loss {running:.3f} | {(time.time() - start) / 60:.1f}분", flush=True)
            if use_ckpt and time.time() - last_ck > CFG["stage1_ckpt_min"] * 60 and bi + 1 < len(batches):
                # 가중치 갱신 직후에만 저장하므로 누적 중간에서 끊기지 않습니다. 다음 실행은 마이크로 배치 bi + 1부터 시작합니다.
                torch.save({"state": trainable_state(model), "optim": optim.state_dict(), "sched": sched.state_dict(),
                            "scaler": scaler.state_dict(), "epoch": epoch, "bi": bi + 1, "step": step, "skipped": skipped,
                            "running": float(running), "n_rows": len(texts), "n_steps": n_steps}, str(ckpt_path) + ".tmp")
                os.replace(str(ckpt_path) + ".tmp", ckpt_path)
                last_ck = time.time()
                print(f"[{name}] 체크포인트 저장: {step}/{n_steps} 스텝 | {(time.time() - start) / 60:.1f}분", flush=True)
    print(f"[{name}] 완료: {step}스텝, 비정상 손실로 건너뜀 {skipped}회, {(time.time() - start) / 60:.1f}분")
    model.eval()
""", """            if step % log_every == 0:
                print(f"[{name}] {step}/{n_steps} loss {running:.3f} | {(time.time() - start) / 60:.1f}분", flush=True)
            if eval_every and step % eval_every == 0 and step // eval_every <= CFG["lora_stage1_eval_points"]:  # v12-H6
                eval_fn(step, n_steps)
                model.train()
            if use_ckpt and time.time() - last_ck > CFG["stage1_ckpt_min"] * 60 and bi + 1 < len(batches):
                # 가중치 갱신 직후에만 저장하므로 누적 중간에서 끊기지 않습니다. 다음 실행은 마이크로 배치 bi + 1부터 시작합니다.
                save_ckpt(epoch, bi + 1)
                last_ck = time.time()
    print(f"[{name}] 완료: {step}스텝, 비정상 손실로 건너뜀 {skipped}회, {(time.time() - start) / 60:.1f}분")
    model.eval()
    return True
""")

# 4. cv_after_stage1: fold 부분 실행과 OOF 조각
sub(18, """def cv_after_stage1(model, tok, device):
    \"\"\"Stage 1 가중치에서 시작해 fold마다 Stage 2를 학습하고, OOF 로짓과 fold 평균 테스트 로짓을 돌려줍니다.\"\"\"
    stage1_state = {k: v.clone() for k, v in trainable_state(model).items()}
    torch.save({"state": stage1_state, "cfg": CFG, "labels": LABELS}, WORK_DIR / STAGE1_FILE)
    s1 = predict_logits(model, tok, device, train.text.values[cv_folds[0][1]])
    print(f"stage1 fold 0 BA: {balanced_accuracy_score(y[cv_folds[0][1]], s1.argmax(1)):.4f} | {elapsed()}")
    oof, tests = np.zeros((len(train), K), dtype=np.float32), []
    for k, (a, b) in enumerate(cv_folds):
""", """def in_subset(k):
    \"\"\"v12-H6: fold k(0~4 또는 "full")를 이 실행에서 학습하는지. lora_fold_subset이 None이면 전부.\"\"\"
    return CFG["lora_fold_subset"] is None or k in CFG["lora_fold_subset"]


def cv_after_stage1(model, tok, device):
    \"\"\"Stage 1 가중치에서 시작해 fold마다 Stage 2를 학습하고, OOF 로짓과 fold 평균 테스트 로짓을 돌려줍니다.
    v12-H6: lora_fold_subset에 든 fold만 학습하고, fold마다 OOF 조각 파일을 저장합니다.\"\"\"
    stage1_state = {k: v.clone() for k, v in trainable_state(model).items()}
    if CFG["lora_fold_subset"] is None:  # v12-H6: 부분 실행은 Stage 1 파일이 입력에 있으므로 다시 쓰지 않음 (프로세스 두 개가 같은 파일을 쓰지 않게)
        torch.save({"state": stage1_state, "cfg": CFG, "labels": LABELS}, WORK_DIR / STAGE1_FILE)
    if CFG["lora_fold_subset"] is None or len(CFG["lora_fold_subset"]) == 0:
        s1 = predict_logits(model, tok, device, train.text.values[cv_folds[0][1]])
        print(f"stage1 fold 0 BA: {balanced_accuracy_score(y[cv_folds[0][1]], s1.argmax(1)):.4f} | {elapsed()}")
    oof, tests = np.zeros((len(train), K), dtype=np.float32), []
    for k, (a, b) in enumerate(cv_folds):
        if not in_subset(k):
            continue
""")
sub(18, """        oof[b] = predict_logits(model, tok, device, train.text.values[b])
        tests.append(predict_logits(model, tok, device, test.text.values))
        print(f"fold {k}: LoRA BA {balanced_accuracy_score(y[b], oof[b].argmax(1)):.4f} | {elapsed()}")
    return oof, np.mean(tests, axis=0)
""", """        oof[b] = predict_logits(model, tok, device, train.text.values[b])
        tests.append(predict_logits(model, tok, device, test.text.values))
        np.savez(WORK_DIR / OOF_PIECE_FILES[k], oof=oof[b], idx=b, fold=k, y=y[b], ids=train.id.astype(str).values[b].astype("U"),
                 test=tests[-1], test_ids=test.id.astype(str).values.astype("U"))  # v12-H6: fold별 OOF 조각
        print(f"fold {k}: LoRA BA {balanced_accuracy_score(y[b], oof[b].argmax(1)):.4f} | 조각 {OOF_PIECE_FILES[k]} | {elapsed()}")
    return oof, (np.mean(tests, axis=0) if tests else None)
""")

# 5. 파일 이름
sub(18, """# v12-H4: fold·full·OOF 파일 이름에 lora_file_tag를 씀(기본 "v9"). Stage 1은 v9 파일 이름 그대로
FOLD_FILES = [f"ntl_lora_{CFG['lora_file_tag']}_fold{k}.pt" for k in range(CFG["n_folds"])]
FULL_FILE = f"ntl_lora_{CFG['lora_file_tag']}_full.pt"
STAGE1_FILE = "ntl_lora_v9_stage1.pt"
STAGE1_CKPT = "ntl_lora_v9_stage1_ckpt.pt"
LORA_OOF_FILE = f"ntl_lora_{CFG['lora_file_tag']}_oof.npz"
""", """# v12-H4: fold·full·OOF 파일 이름에 lora_file_tag를 씀(기본 "v9"). Stage 1은 v9 파일 이름 그대로
# v12-H6: Stage 1·체크포인트 파일 이름에도 태그를 씀. fold별 OOF 조각, 전체 학습 모델의 테스트 로짓, 탐침 결과, Stage 1 검증 점 파일을 더함
FOLD_FILES = [f"ntl_lora_{CFG['lora_file_tag']}_fold{k}.pt" for k in range(CFG["n_folds"])]
FULL_FILE = f"ntl_lora_{CFG['lora_file_tag']}_full.pt"
STAGE1_FILE = f"ntl_lora_{CFG['lora_file_tag']}_stage1.pt"
STAGE1_CKPT = f"ntl_lora_{CFG['lora_file_tag']}_stage1_ckpt.pt"
LORA_OOF_FILE = f"ntl_lora_{CFG['lora_file_tag']}_oof.npz"
OOF_PIECE_FILES = [f"ntl_lora_{CFG['lora_file_tag']}_oof_fold{k}.npz" for k in range(CFG["n_folds"])]
TEST_FULL_FILE = f"ntl_lora_{CFG['lora_file_tag']}_test_full.npz"
PROBE_FILE = "probe.json"
STAGE1_VAL_FILE = f"ntl_lora_{CFG['lora_file_tag']}_stage1_val.jsonl"
""")

# 2~4. 탐침, Stage 1 실행, 합치기 (셀 18 끝에 덧붙임)
put(18, get(18).rstrip("\n") + '''


# ---- v12-H6: 메모리 탐침 (설계 3.3절) ----
PROBE_CANDIDATES = [("P1", 2, 4, False), ("P2", 1, 8, False), ("P3", 4, 2, True)]  # (이름, 마이크로 배치, 누적, checkpointing). 실효 배치 8
PROBE_MAX_GIB, PROBE_TIE, PROBE_MAX_STAGE1_H = 14.0, 0.05, 10.0


def find_saved(name):
    """v12-H6: 입력(이전 커널 출력 포함)이나 실행 폴더에 있는 파일."""
    p = find_optional(name)
    return p if p is not None else (WORK_DIR / name if (WORK_DIR / name).exists() else None)


def stage1_n_steps(n_rows, batch_size, accum):
    return CFG["stage1_epochs"] * math.ceil(math.ceil(n_rows / batch_size) / accum)


def choose_probe_config(results, n_rows):
    """3.3절 규칙: OOM 없고 최대 메모리 14.0GiB 이하인 후보 중 s/스텝이 가장 작은 것. 5% 안 동률이면 P1 → P2 → P3.
    예상 Stage 1 시간(s/스텝 x 스텝 수)이 10.0시간을 넘거나 맞는 후보가 없으면 (None, 사유)."""
    ok = [r for r in results if not r["oom"] and r["peak_gib"] is not None and r["peak_gib"] <= PROBE_MAX_GIB
          and r["s_per_step"] is not None]
    if not ok:
        return None, f"후보 셋 모두 OOM이거나 최대 메모리 {PROBE_MAX_GIB}GiB 초과"
    best = min(r["s_per_step"] for r in ok)
    pick = [r for r in ok if r["s_per_step"] <= best * (1 + PROBE_TIE)][0]  # results는 P1, P2, P3 순서
    est_h = pick["s_per_step"] * stage1_n_steps(n_rows, pick["batch_size"], pick["grad_accum"]) / 3600
    if est_h > PROBE_MAX_STAGE1_H:
        return None, f"{pick['name']}의 예상 Stage 1 {est_h:.2f}시간이 {PROBE_MAX_STAGE1_H}시간을 넘음"
    return pick, f"{pick['name']} (가장 빠른 {best:.3f} s/스텝의 5% 안 후보 중 순서상 처음)"


def probe_reset_peak(device):
    if device.type == "cuda":
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()


def probe_peak_gib(name, device):
    """후보 name의 지금까지 최대 메모리(GiB). CPU 점검에서는 이 함수를 가짜 값으로 바꿉니다."""
    return torch.cuda.max_memory_allocated() / 2**30 if device.type == "cuda" else 0.0


def _probe_sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize()


def _probe_one(model, tok, device, ids_list, starts, lengths, labels_t, w_t, name, bs, accum, r):
    params = [p for p in model.parameters() if p.requires_grad]
    head_params = list(model.head.parameters()) + list(model.norms.parameters())
    head_ids = {id(p) for p in head_params}
    optim = torch.optim.AdamW([{"params": [p for p in params if id(p) not in head_ids], "lr": CFG["stage1_lr"]},
                               {"params": head_params, "lr": CFG["stage1_lr"] * CFG["head_lr_mult"]}], weight_decay=0.01)
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda" and model.amp_dtype == torch.float16)

    def micro(batch):
        ids, mask, pool = collate(ids_list, starts, batch, tok.pad_token_id, device)
        per_row = F.cross_entropy(model(ids, mask, pool), labels_t[batch].to(device), label_smoothing=0.05, reduction="none")
        loss = per_row.mean() if w_t is None else (per_row * w_t[batch].to(device)).mean()
        scaler.scale(loss / accum).backward()

    model.train()
    probe_reset_peak(device)
    longest = np.argsort(-lengths, kind="stable")[:bs]  # (1) 가장 긴 지문으로만 채운 마이크로 배치
    r["longest_tokens"] = int(lengths[longest].min())
    for _ in range(3):
        micro(longest)
    _probe_sync(device)
    r["peak_gib"] = probe_peak_gib(name, device)
    optim.zero_grad(set_to_none=True)
    batches = make_batches(lengths, bs, True, seed=CFG["seed"] + 1000)  # (2) 무작위 배치 순서의 실제 갱신 20번
    times, bi = [], 0
    for _ in range(20):
        _probe_sync(device)
        t = time.time()
        for _ in range(accum):
            micro(batches[bi % len(batches)])
            bi += 1
        scaler.unscale_(optim)
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        scaler.step(optim)
        scaler.update()
        optim.zero_grad(set_to_none=True)
        _probe_sync(device)
        times.append(time.time() - t)
    r["s_per_step"] = float(np.mean(times[3:]))  # 앞 3번은 시간에서 뺌
    r["peak_all_gib"] = probe_peak_gib(name, device)


def mem_probe(model, tok, device, texts, labels, weights):
    """3.3절 탐침. 후보마다 가장 긴 배치 순전파·역전파 3번(최대 메모리)과 갱신 20번(s/스텝)을 재고 규칙대로 고릅니다.
    탐침이 바꾼 LoRA·헤드 가중치, 옵티마이저, torch 난수는 처음 상태로 되돌립니다. 결과는 probe.json. 고른 것이 없으면 None."""
    t0 = time.time()
    init = {k: v.detach().cpu().clone() for k, v in trainable_state(model).items()}
    rng_cpu = torch.get_rng_state()
    rng_cuda = torch.cuda.get_rng_state_all() if device.type == "cuda" else None
    ids_list, starts = tokenize_all(tok, texts)
    lengths = np.array([len(s) for s in ids_list])
    labels_t = torch.tensor(np.asarray(labels), dtype=torch.long)
    w_t = None if weights is None else torch.tensor(np.asarray(weights, dtype=np.float32))
    print(f"[probe] Stage 1 데이터 {len(texts):,}행, echo 뒤 최대 {lengths.max()}토큰. 후보 {[c[0] for c in PROBE_CANDIDATES]}", flush=True)
    results = []
    for name, bs, accum, ckpt in PROBE_CANDIDATES:
        r = dict(name=name, batch_size=bs, grad_accum=accum, grad_ckpt=ckpt, oom=False, error=None,
                 peak_gib=None, peak_all_gib=None, s_per_step=None, longest_tokens=None)
        set_grad_ckpt(model, ckpt)
        try:
            _probe_one(model, tok, device, ids_list, starts, lengths, labels_t, w_t, name, bs, accum, r)
        except torch.cuda.OutOfMemoryError as e:
            r["oom"], r["error"] = True, str(e).splitlines()[0][:200]
        model.zero_grad(set_to_none=True)
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()
        model.load_state_dict(init, strict=False)
        fit = (not r["oom"]) and r["peak_gib"] is not None and r["peak_gib"] <= PROBE_MAX_GIB
        print(f"[probe] {name} 마이크로 배치 {bs} x 누적 {accum}, checkpointing {ckpt} | OOM {r['oom']} | "
              f"최대 메모리(가장 긴 배치 {r['longest_tokens']}토큰) "
              + (f"{r['peak_gib']:.2f}GiB" if r["peak_gib"] is not None else "-")
              + (f" / 갱신 20번 뒤 {r['peak_all_gib']:.2f}GiB" if r["peak_all_gib"] is not None else "")
              + (f" | {r['s_per_step']:.3f} s/스텝" if r["s_per_step"] is not None else "")
              + f" | {PROBE_MAX_GIB}GiB 이하 {fit}", flush=True)
        results.append(r)
    pick, reason = choose_probe_config(results, len(texts))
    torch.set_rng_state(rng_cpu)
    if rng_cuda is not None:
        torch.cuda.set_rng_state_all(rng_cuda)
    model.zero_grad(set_to_none=True)
    out = dict(candidates=results, chosen=pick["name"] if pick else None, reason=reason, n_rows=len(texts),
               rule=f"OOM 없고 최대 메모리 <= {PROBE_MAX_GIB}GiB 중 s/스텝 최소, {PROBE_TIE:.0%} 안 동률이면 P1 > P2 > P3, "
                    f"예상 Stage 1 > {PROBE_MAX_STAGE1_H}시간이면 멈춤", minutes=(time.time() - t0) / 60)
    if pick:
        n = stage1_n_steps(len(texts), pick["batch_size"], pick["grad_accum"])
        out.update(batch_size=pick["batch_size"], grad_accum=pick["grad_accum"], lora_grad_ckpt=pick["grad_ckpt"],
                   n_steps=n, est_stage1_h=pick["s_per_step"] * n / 3600)
        CFG.update(batch_size=pick["batch_size"], grad_accum=pick["grad_accum"])
        set_grad_ckpt(model, pick["grad_ckpt"])
        print(f"[probe] 고른 설정: {reason} | 마이크로 배치 {pick['batch_size']} x 누적 {pick['grad_accum']}, "
              f"checkpointing {pick['grad_ckpt']} | {pick['s_per_step']:.3f} s/스텝 x {n}스텝 = 예상 Stage 1 {out['est_stage1_h']:.2f}시간 "
              f"| 탐침 {out['minutes']:.1f}분", flush=True)
    else:
        set_grad_ckpt(model, False)
        print(f"[probe] 멈춤: {reason}. Stage 1을 시작하지 않습니다.", flush=True)
    json.dump(out, open(WORK_DIR / PROBE_FILE, "w"), ensure_ascii=False, indent=1)
    print("[probe] 저장:", WORK_DIR / PROBE_FILE)
    return pick


def apply_probe(path, model):
    """K1 탐침이 고른 설정(probe.json)을 그대로 씁니다(이어 하기, Stage 2). 파일이 없거나 고른 것이 없으면 False."""
    if path is None:
        print("probe.json이 없습니다. 배치 설정은 CFG 그대로입니다.")
        return False
    d = json.load(open(path))
    if not d.get("chosen"):
        print(f"{path}: 탐침이 고른 설정이 없습니다({d.get('reason')}).")
        return False
    CFG.update(batch_size=d["batch_size"], grad_accum=d["grad_accum"])
    set_grad_ckpt(model, d["lora_grad_ckpt"])
    print(f"탐침 결과를 씁니다({path}): {d['chosen']} 마이크로 배치 {d['batch_size']} x 누적 {d['grad_accum']}, "
          f"checkpointing {d['lora_grad_ckpt']}")
    return True


def run_stage1(model, tok, device, lora_pool, lora_w):
    """v12-H6: (이어 하기면 저장된 탐침 결과, 아니면 탐침) → Stage 1 → 끝까지 돌았을 때만 Stage 1 가중치 저장. 끝까지 돌면 True."""
    texts, labels = lora_pool.text.tolist(), lora_pool.model.map(L2I).values
    if (WORK_DIR / STAGE1_CKPT).exists():
        assert apply_probe(find_saved(PROBE_FILE), model), "이어 하기에는 첫 실행의 probe.json이 필요합니다(같은 배치 설정)."
    elif CFG["lora_mem_probe"]:
        if mem_probe(model, tok, device, texts, labels, lora_w) is None:
            print("STAGE1 시작 안 함: 탐침 멈춤 규칙(설계 3.3절)")
            return False
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    val_idx = cv_folds[0][1]

    def stage1_val(step, n_steps):  # 3.7절: Stage 1 스텝의 10%마다 train fold 0(Stage 1에 쓰지 않은 지문) 검증 손실·BA
        t = time.time()
        logits = predict_logits(model, tok, device, train.text.values[val_idx])
        loss = F.cross_entropy(torch.from_numpy(logits).float(), torch.from_numpy(y[val_idx]).long()).item()
        ba = balanced_accuracy_score(y[val_idx], logits.argmax(1))
        print(f"[stage1-val] {step}/{n_steps} ({step / n_steps:.0%}) | fold 0 검증 손실 {loss:.4f} | BA {ba:.4f} | "
              f"{(time.time() - t) / 60:.1f}분 걸림 | {elapsed()}", flush=True)
        with open(WORK_DIR / STAGE1_VAL_FILE, "a") as f:
            f.write(json.dumps(dict(step=step, n_steps=n_steps, val_loss=loss, val_ba=ba, n_rows=len(val_idx))) + "\\n")

    done = train_stage(model, tok, device, texts, labels, CFG["stage1_epochs"], CFG["stage1_lr"], CFG["stage1_budget_h"], "stage1",
                       weights=lora_w, ckpt_path=WORK_DIR / STAGE1_CKPT, eval_fn=stage1_val)
    if device.type == "cuda":
        print(f"Stage 1 GPU 메모리 최대 사용량: {torch.cuda.max_memory_allocated() / 2**30:.1f}GB")
    if not done:
        print(f"STAGE1 미완료: 시간 예산 {CFG['stage1_budget_h']}시간에 닿았습니다. 체크포인트 {WORK_DIR / STAGE1_CKPT}만 남기고 "
              f"Stage 1 가중치 파일은 쓰지 않습니다(이어 하기 커널로 마저 함).")
        return False
    torch.save({"state": trainable_state(model), "cfg": CFG, "labels": LABELS}, WORK_DIR / STAGE1_FILE)
    (WORK_DIR / STAGE1_CKPT).unlink(missing_ok=True)  # Stage 1 가중치를 저장했으므로 체크포인트는 지움
    return True


def merge_lora_pieces(src_dir=None):
    """v12-H6: fold별 OOF 조각(과 전체 학습 모델의 테스트 로짓)을 합쳐 LORA_OOF_FILE(v9 OOF 파일과 같은 키)을 만듭니다."""
    src = Path(src_dir) if src_dir is not None else WORK_DIR
    oof = np.full((len(train), K), np.nan, dtype=np.float32)
    fold_of = np.full(len(train), -1, dtype=int)
    tests = []
    for k, (_, b) in enumerate(cv_folds):
        z = np.load(src / OOF_PIECE_FILES[k])
        assert int(z["fold"]) == k and (z["idx"] == b).all(), f"조각 {k}의 행이 fold {k}와 다릅니다."
        assert (z["ids"] == train.id.astype(str).values[b]).all() and (z["y"] == y[b]).all()
        assert (fold_of[b] == -1).all()
        oof[b], fold_of[b] = z["oof"], k
        tests.append(z["test"])
    assert (fold_of >= 0).all() and np.isfinite(oof).all()
    if CFG["lora_test"] == "full":
        t = np.load(src / TEST_FULL_FILE)
        assert (t["test_ids"] == test.id.astype(str).values).all()
        lora_test_m = t["test"]
    else:
        lora_test_m = np.mean(tests, axis=0)
    np.savez(WORK_DIR / LORA_OOF_FILE, oof=oof, test=lora_test_m, y=y, fold=fold_of,
             ids=train.id.astype(str).values.astype("U"), test_ids=test.id.astype(str).values.astype("U"))
    print(f"합친 LoRA OOF BA: {balanced_accuracy_score(y, oof.argmax(1)):.4f} | fold별 "
          + " ".join(f"{balanced_accuracy_score(y[b], oof[b].argmax(1)):.4f}" for _, b in cv_folds)
          + f" | 저장: {WORK_DIR / LORA_OOF_FILE}")
    return oof, lora_test_m
''' + "\n")

# ---------------------------------------------------------------- 셀 19: 실행
sub(19, """lora_oof, lora_test = None, None
""", """lora_oof, lora_test = None, None
lora_stage_ok = True  # v12-H6: Stage 1이 끝나지 않았거나(예산) 탐침이 멈추면 False
""")
sub(19, """            print("저장된 Stage 1 가중치를 사용합니다:", stage1_saved)
            load_lora(model, stage1_saved)
        else:
            lora_pool, lora_w = lora_stage1_pool()
            if lora_pool is not None:
                if device.type == "cuda":
                    torch.cuda.reset_peak_memory_stats()
                train_stage(model, tok, device, lora_pool.text.tolist(), lora_pool.model.map(L2I).values,
                            CFG["stage1_epochs"], CFG["stage1_lr"], CFG["stage1_budget_h"], "stage1",
                            weights=lora_w, ckpt_path=WORK_DIR / STAGE1_CKPT)
                torch.save({"state": trainable_state(model), "cfg": CFG, "labels": LABELS}, WORK_DIR / STAGE1_FILE)
                (WORK_DIR / STAGE1_CKPT).unlink(missing_ok=True)  # Stage 1 가중치를 저장했으므로 체크포인트는 지움
                if device.type == "cuda":
                    print(f"Stage 1 GPU 메모리 최대 사용량: {torch.cuda.max_memory_allocated() / 2**30:.1f}GB")
                del lora_pool, lora_w
                gc.collect()
        lora_oof, lora_test = cv_after_stage1(model, tok, device)
    if CFG["lora_test"] == "full":
        lora_test = full_test_logits(model, tok, device)
        print("테스트 로짓: train 전체로 학습한 모델 1개")
    else:
        print(f"테스트 로짓: fold 모델 {CFG['n_folds']}개 평균")
    print(f"LoRA OOF BA: {balanced_accuracy_score(y, lora_oof.argmax(1)):.4f} "
          f"(fold 0: {balanced_accuracy_score(y[holdout_idx], lora_oof[holdout_idx].argmax(1)):.4f}) | {elapsed()}")
    # v9: 블렌드 가중치를 따로 다시 고를 수 있게 LoRA 결과를 바로 저장합니다.
    fold_of = np.zeros(len(train), dtype=int)
    for k, (_, b) in enumerate(cv_folds):
        fold_of[b] = k
    np.savez(WORK_DIR / LORA_OOF_FILE, oof=lora_oof, test=lora_test, y=y, fold=fold_of,
             ids=train.id.astype(str).values.astype("U"), test_ids=test.id.astype(str).values.astype("U"))
    print("저장:", WORK_DIR / LORA_OOF_FILE)
    del model
""", """            print("저장된 Stage 1 가중치를 사용합니다:", stage1_saved)
            load_lora(model, stage1_saved)
            apply_probe(find_saved(PROBE_FILE), model)  # v12-H6: K1 탐침이 고른 배치 설정을 Stage 2에도 씀
        else:
            lora_pool, lora_w = lora_stage1_pool()
            if lora_pool is not None:
                lora_stage_ok = run_stage1(model, tok, device, lora_pool, lora_w)  # v12-H6: 탐침 → Stage 1 → 다 돌았을 때만 저장
                del lora_pool, lora_w
                gc.collect()
        if lora_stage_ok:
            lora_oof, lora_test = cv_after_stage1(model, tok, device)
    if lora_stage_ok and CFG["lora_test"] == "full" and in_subset("full"):
        lora_test = full_test_logits(model, tok, device)
        np.savez(WORK_DIR / TEST_FULL_FILE, test=lora_test, test_ids=test.id.astype(str).values.astype("U"))  # v12-H6: 합치기용
        print("테스트 로짓: train 전체로 학습한 모델 1개")
    elif lora_stage_ok and CFG["lora_test"] != "full":
        print(f"테스트 로짓: fold 모델 {CFG['n_folds']}개 평균")
    if lora_stage_ok and CFG["lora_fold_subset"] is None:
        print(f"LoRA OOF BA: {balanced_accuracy_score(y, lora_oof.argmax(1)):.4f} "
              f"(fold 0: {balanced_accuracy_score(y[holdout_idx], lora_oof[holdout_idx].argmax(1)):.4f}) | {elapsed()}")
        # v9: 블렌드 가중치를 따로 다시 고를 수 있게 LoRA 결과를 바로 저장합니다.
        fold_of = np.zeros(len(train), dtype=int)
        for k, (_, b) in enumerate(cv_folds):
            fold_of[b] = k
        np.savez(WORK_DIR / LORA_OOF_FILE, oof=lora_oof, test=lora_test, y=y, fold=fold_of,
                 ids=train.id.astype(str).values.astype("U"), test_ids=test.id.astype(str).values.astype("U"))
        print("저장:", WORK_DIR / LORA_OOF_FILE)
    elif lora_stage_ok:  # v12-H6: 부분 실행은 조각만 남김. 모두 끝난 뒤 merge_lora_pieces()로 합침
        print(f"fold 부분 실행 {CFG['lora_fold_subset']} 끝. OOF는 fold별 조각으로 저장했습니다. | {elapsed()}")
        lora_oof, lora_test = None, None
    else:
        print(f"LoRA 학습을 마치지 못했습니다(STAGE1 미완료 또는 탐침 멈춤). | {elapsed()}")
    del model
""")

for c in cells:
    if c["cell_type"] == "code":
        ast.parse("".join(c["source"]))
        c["outputs"] = []
        c["execution_count"] = None
with open(DST, "w", encoding="utf-8") as f:
    f.write(json.dumps(nb, indent=1, ensure_ascii=False) + "\n")
assert hashlib.md5(SRC.read_bytes()).hexdigest() == SRC_MD5, "원본 노트북이 바뀌었습니다."
print("저장:", DST.name, "md5", hashlib.md5(DST.read_bytes()).hexdigest())

print("\n== v12-H4 노트북 대비 코드 셀 diff ==")
n_changed = 0
for i, old in old_code.items():
    new = get(i)
    if new == old:
        continue
    n_changed += 1
    print(f"--- 셀 {i}")
    for line in difflib.unified_diff(old.splitlines(), new.splitlines(), "v12_H4", "v12_H6", n=0, lineterm=""):
        print(line)
print(f"바뀐 코드 셀: {n_changed}개 (셀 {[i for i in old_code if get(i) != old_code[i]]})")
