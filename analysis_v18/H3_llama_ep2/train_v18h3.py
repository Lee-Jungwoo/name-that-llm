# 실험 v18-H3 학습 스크립트: Llama-3.1-8B 앞 24층 판독기(v16-H5)의 둘째 epoch — H5 Stage 1 끝 가중치에서 이어 Stage 1 한 epoch 더 + Stage 2 fold 0~4 seed 42.
# analysis_v16/H5_llama8b_l24/train_h5.py(08d7543, md5 b5c8b67dae4c427bec819f38227dbbb1)를 복사해 design.md 2장 "바꾸는 것" 표만 바꿨습니다.
# 원본은 고치지 않습니다. 이번에 바꾼 줄에는 "V18H3:"를 붙였습니다("H5:"·"H3:" 주석은 원본이 바꾼 자리라 그대로).
# 바꾼 것 (design.md 2·4·5장, 레시피는 v17-H1 analysis_v17/H1_14b_ep2/design.md 2장):
#   - 시작 가중치: H5 Stage 1 끝 out/v16/H5/run_main/ntl_lora_v16h5_stage1.pt (LoRA 96·깊이 LayerNorm 8·머리). 첫 실행(체크포인트 없음)에서만 읽음.
#     읽은 뒤 fold 0 540행 시작 점검: H5 곡선 100% 점(검증 손실·BA, H5 stage1_val.jsonl에서 읽음)과 ±0.02 안이어야 함(밖이면 멈춤).
#   - 옵티마이저: 새 AdamW (H5 체크포인트의 옵티마이저는 쓰지 않음, v17-H1과 같은 까닭). 새 warmup·cosine.
#   - Stage 1 lr 1e-4 -> 5e-5 (머리 x 5 = 2.5e-4), warmup 10% -> 5% (int(28,869 x 0.05) = 1,443), 배치 순서 seed 42 -> 43.
#   - 탐침 안 함: H5 probe.json(md5 ff967347…, P3 8 x 1, checkpointing)을 작업 폴더로 복사하고, 시간 규칙(35시간, 실측 비 1.161)으로 stage1_frac·Stage 1 예산을 다시 적음.
#   - 곡선(R17): 기록만. 멈춤은 (a) 손실 NaN·inf(검증·학습 (a')), (b) 검증 손실 두 점 연속 오름 + 학습 손실 구간 평균도 오름(점 4(50%)부터). H5의 (c)는 뺌.
#     R1′(50% BA < 12.5% BA + 0.04)은 값만 기록(v18_r1p_stop False, design.md 5장). 곡선 줄에 H5 같은 점 값을 찍음(H3m 대신).
#   - 실패 기준: Stage 1 끝 fold 0 검증 손실 > H5 Stage 1 끝 값이면 Stage 2 안 함 ("== V18H3 STAGE1 END STOP ==", 종료 코드 6, Stage 1 가중치는 남김).
#   - 이름: tag v18h3, 작업 out/v18/H3/run_main, 산출 out/v18/H3 (oof.npz, v18h3_gpu_main.json). 표시 줄 "== V18H3 ... ==".
# 같은 것: 앞 24층 nf4, attention LoRA r16·α32, echo, 풀링 [2,4,6,8,12,16,20,24], Stage 1 풀 전체 230,950행(T3 행 md5 58d29eed…), 라벨 균형 가중치,
#   Stage 2 fold 0~4 seed 42 (2 epoch, lr 5e-5, warmup 5%), test = fold 5개 평균, 30분 체크포인트.
# 사용 (저장소 루트에서, run_v18h3_gpu.sh가 nohup·로그를 맡음):
#   python -u analysis_v18/H3_llama_ep2/train_v18h3.py --stage main
# 끝 표시 줄: "== V18H3 MAIN GPU DONE ==", 실패 "== V18H3 FAIL ==" (1), 발산 "== V18H3 DIVERGE STOP ==" (6), Stage 1 끝 실패 "== V18H3 STAGE1 END STOP ==" (6).
# ---- 아래는 원본 train_h5.py 머리말 ----
# 실험 16-H5 학습 스크립트: Llama-3.1-8B base 앞 24층 nf4 attention LoRA 판독기, echo, 풀 전체 Stage 1 + Stage 2 5 fold (이 PC RTX 3060).
# analysis_v15/H3_qwen8b_l24/train_h3.py(H3m 풀 전체·5 fold 경로, 087401f 이후판)를 복사해 설계 design.md 3장 표의 차이만 바꿨습니다.
# 원본의 "H3:" 주석은 H3이 H46에서 바꾼 자리라 그대로 두고, 이번에 바꾼 줄에는 "H5:"를 붙였습니다. Llama 부분은 analysis_v14/H46_llama_l24/train_h46.py에서 가져옴.
# 바꾼 것 (설계 3·5·6장):
#   - 몸통: AutoModel(= LlamaModel), config.num_hidden_layers = 24 (32층 중 앞 24층). layer_types는 config에 있을 때만 앞 24개로 자름(Llama는 보통 없음).
#     nf4 double quant, compute bf16, 임베딩 bf16, device_map {"": 0}, sdpa. trunk.norm = Identity. LoRA A·B fp32.
#   - 깊이 [2, 4, 6, 8, 12, 16, 20, 24], 머리 Linear(4,096 x 8 -> 18), LoRA r16·α32·dropout 0.05 q·k·v·o 96개 (T2 학습 파라미터 10,878,994, 남는 키 73).
#   - 입력 echo: BOS 128000 + 지문 + "\n\n" + 지문 (사본당 383토큰, add_special_tokens=False로 토큰화하고 BOS는 직접 붙임), 두 번째 사본만 풀링.
#     pad 128001 <|end_of_text|> (오른쪽, attention_mask로 가림). 토크나이저 확인은 H46 방식(bos_token_id == 128000, 128001 = <|end_of_text|>).
#   - --stage main만 (P0 없음). tag v16h5, 작업 out/v16/H5/run_main, 산출 out/v16/H5 (oof.npz, h5_gpu_main.json).
#   - Stage 1 lr 1e-4 (머리 x 5 = 5e-4), Stage 1 warmup 10% (int(n_steps x 0.10), 최소 1). Stage 2는 H3m 그대로 (lr 5e-5, warmup 5% = n_steps // 20).
#   - T3: Stage 1 행 md5·라벨 배열이 H3m out/v15/H3/run_main/ntl_lora_v15h3_stage1_rows.npz와 같고, 묶음 md5가 58d29eeda2a767fca6fe003c90a3df50인지 (다르면 학습 전에 멈춤).
#   - 40시간 규칙 (설계 5장): 예상 합계 x 실측 비 r (h5_speed_ratio 1.166) <= 40시간이면 stage1_frac 1.0, 넘으면 0.75로 바꿔 다시 셈
#     ("H5 BUDGET 0.75" 줄, probe.json에 기록, 이어 하기도 같은 frac), 0.75로도 넘으면 시작하지 않고 "== H5 FAIL ==".
#     Stage 1 시간 예산 = 40 - (탐침 기준 Stage 2·예측 추정 + 0.5)시간 (H3m 6.1-4(b) 그대로).
#   - 멈춤 R1 (설계 6장): 곡선 점마다 (a) 검증 손실 NaN·inf 또는 검증 로짓 NaN·inf 행, (b) 두 점 연속 오름, (c) 4번째 점 > 2번째 점,
#     학습 중 (a') 비정상 손실 마이크로 배치 연속 20개 또는 Stage 1의 1% 초과 -> "== H5 DIVERGE STOP ==", 종료 코드 6.
#     멈춘 자리는 체크포인트에 쓰지 않음(마지막 정상 30분 체크포인트가 남음), run_main/H5_DIVERGED.json을 남겨 같은 명령으로 이어 하지 않음.
#     곡선 점마다 H3m 같은 점 값과 "멈춤 규칙: 계속/멈춤 (사유)"를 한 줄로 찍음.
#   - Stage-1만 fold 0 로짓: 곡선 마지막 점(Stage 1 끝 스텝)의 로짓을 run_main/ntl_lora_v16h5_stage1only_fold0.npz로 저장 (설계 10장).
#   - CFG 키 이름 h3_* -> h5_* (smoke 전용 키 포함). P0 경로(p0 단계, 예산 A 표본 대조, P0 산출물)는 뺌.
#
# 사용 (저장소 루트에서, run_h5_gpu.sh가 nohup·로그를 맡음):
#   python -u analysis_v16/H5_llama8b_l24/train_h5.py --stage main
# 같은 명령을 다시 돌리면 체크포인트·저장된 가중치에서 이어 합니다(발산 멈춤 뒤에는 이어 하지 않음).
# 끝 표시 줄: "== H5 MAIN GPU DONE ==", 실패 "== H5 FAIL ==" (종료 코드 1), 발산 "== H5 DIVERGE STOP ==" (종료 코드 6).
# 대회 지문 원문은 출력하지 않습니다.
import argparse
import os
import shutil
import sys
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent

ap = argparse.ArgumentParser()
ap.add_argument("--stage", choices=["main"], required=True)  # H5: main만 (P0 없음)
ARGS = ap.parse_args()
ARGS.struct = "L24A-Llama"  # H5: 구조 하나
DONE_MARK = "== V18H3 MAIN GPU DONE =="  # V18H3
FAIL_MARK = "== V18H3 FAIL =="  # V18H3
DIVERGE_MARK = "== V18H3 DIVERGE STOP =="  # V18H3 (design.md 5장)
END_STOP_MARK = "== V18H3 STAGE1 END STOP =="  # V18H3: Stage 1 끝 실패 기준 (design.md 5장)
DIVERGE_RC = 6  # H5


def _excepthook(tp, val, tb):
    """잡지 못한 예외는 Traceback을 찍고 실패 표시 줄을 남긴 뒤 종료 코드 1로 끝냅니다."""
    traceback.print_exception(tp, val, tb)
    print(f"{FAIL_MARK} {tp.__name__}: {val}", flush=True)
    sys.exit(1)


sys.excepthook = _excepthook

# H5: 구조 값 (설계 3장 표). T2 기대값 = 층당 LoRA 425,984 x 24 + LayerNorm 8,192 x 8 + 머리 4,096 x 8 x 18 + 18 = 10,878,994
STRUCTS = {
    "L24A-Llama": dict(keep_layers=24, depths=[2, 4, 6, 8, 12, 16, 20, 24], echo_input=True,
                       lora_targets=["q_proj", "k_proj", "v_proj", "o_proj"],
                       h5_expect=dict(model_type="llama", hidden_size=4096, num_hidden_layers=32, keep=24, n_linear4bit=168, n_lora=96,
                                      n_trainable=10878994, missing=0, unexpected=(32 - 24) * 9 + 1)),  # H5: 층 24~31 x 9 + lm_head = 73
}
# H5: main 기본값 (NTL_CFG가 있으면 그 뒤에 덮어씀). 풀 전체·fold 0~4 시드 42·test = fold 5개 평균 (H3m 그대로)
STAGE_CFG = dict(lora_stage2_seeds=[42], lora_fold_subset=[0, 1, 2, 3, 4], lora_test="folds", lora_pool_mode="full",
                 stage1_budget_h=None, probe_max_stage1_h=None, h5_expect_stage1_rows=230950)
os.environ.setdefault("NTL_INPUT", str(ROOT / "data"))
os.environ.setdefault("NTL_WORK", str(ROOT / "out/v18/H3/run_main"))  # V18H3
os.environ.setdefault("NTL_BASE_MODEL", "/home/linux/jw/models/Llama-3.1-8B")  # H5
os.environ.setdefault("NTL_OUT", str(ROOT / "out/v18/H3"))  # V18H3: oof.npz, v18h3_gpu_main.json
Path(os.environ["NTL_WORK"]).mkdir(parents=True, exist_ok=True)
Path(os.environ["NTL_OUT"]).mkdir(parents=True, exist_ok=True)

# ==== 셀 8 ====
import gc, glob, hashlib, json, math, os, re, time
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score

T0 = time.time()
INPUT_ROOT = Path(os.environ.get("NTL_INPUT", "/kaggle/input"))
WORK_DIR = Path(os.environ["NTL_WORK"])
OUT_DIR = Path(os.environ["NTL_OUT"])

CFG = dict(
    seed=42,
    n_folds=5,
    # LoRA 분류기
    use_lora=True,
    force_lora=False,            # GPU가 없어도 실행(동작 점검용)
    struct=ARGS.struct,          # H5: L24A-Llama
    lora_r=16, lora_alpha=32, lora_dropout=0.05,
    head_lr_mult=5,              # 분류 헤드는 LoRA보다 빠르게 학습
    max_len=384, batch_size=8,   # echo면 사본당 지문 383토큰 (max_len - BOS 1)
    grad_accum=1,                # 마이크로 배치 몇 개마다 가중치를 갱신할지 (실효 배치 = batch_size * grad_accum). 탐침이 정함
    predict_batch_size=16,       # 추론 배치 16
    bos_id=128000,               # H5: Llama BOS <|begin_of_text|>. 직접 붙임, 풀링에서 뺌
    pad_id=128001,               # H5: <|end_of_text|> (Llama base에 pad 없음), 오른쪽 패딩, attention_mask로 가림
    echo_sep="\n\n",             # echo 구분 (H3m과 같음)
    lora_test="none",            # "none" = test 로짓 안 만듦, "folds" = fold 모델 5개 평균
    lora_pool_mode="full",       # H5: 풀 전체 (예산 B)
    lora_pool_per_label=2500,    # (sample 모드용, 쓰지 않음)
    lora_pool_balance=True,      # Stage 1 손실에 라벨 균형 가중치 (풀 행 수 / 라벨 수) / (그 라벨의 풀 행 수). 평균 1
    lora_drop_train_prompt_ids=True,  # 출처의 프롬프트 id가 train prompt_id와 같은 풀 행을 Stage 1에서 뺌
    stage1_epochs=1, stage1_lr=5e-5,  # V18H3: 1e-4 -> 5e-5 (머리 x 5 = 2.5e-4), 둘째 epoch (design.md 2장). H5: lr 1e-4
    stage1_warmup_frac=0.05,     # V18H3: 10% -> 5% (28,869스텝이면 1,443). H5: Stage 1 warmup = max(1, int(n_steps x 0.10)) (Stage 2는 n_steps // 20 그대로)
    stage1_budget_h=None,        # H5: None이면 40 - (탐침 기준 Stage 2·예측 추정 + 0.5)시간 (설계 5장 (d) = H3m 6.1-4(b))
    stage1_frac=1.0,             # H5: 40시간 규칙이 0.75로 바꿀 수 있음 (설계 5장 (b)). 배치 순서(seed 42)의 앞 이 비율 갱신에서 Stage 1을 끝냄
    h5_frac_fallback=0.75,       # H5: 설계 5장 (b)
    main_budget_h=35.0,          # V18H3: 승인 35시간 (H5 40). 본 학습 GPU 승인 범위 (Stage 1 + Stage 2 5 fold + 예측)
    h5_speed_ratio=1.161,        # V18H3: H5 Stage 1 실측 3.8015초/스텝(24,050스텝, 곡선 6점 예측 뺌) ÷ H5 탐침 P3 3.2738 (design.md 4장). 시간 규칙에만 곱함
    probe_max_stage1_h=None,     # (p0용, 쓰지 않음)
    stage1_ckpt_min=30,          # 30분마다 체크포인트
    stage2_epochs=2, stage2_lr=5e-5, stage2_budget_h=1.5,
    lora_stage2_seed=42,         # Stage 2 배치 순서(seed + epoch)와 dropout 난수. 시드마다 바꿔 씀
    lora_stage2_seeds=[42],      # 이 실행에서 Stage 2를 돌릴 시드 (순서대로)
    lora_file_tag="v18h3",       # V18H3: 모든 LoRA 파일 이름 ntl_lora_{tag}_*
    lora_grad_ckpt=True,         # gradient checkpointing 켬 (use_reentrant=False)
    lora_mem_probe=False,        # V18H3: 탐침 안 함 (H5 probe.json 복사). Stage 1 전에 마이크로 배치 설정 P1~P4를 재고 하나를 고름 (probe.json)
    lora_fold_subset=[0],        # Stage 2에서 학습할 fold
    lora_stage1_eval_points=8,   # Stage 1 스텝의 12.5%마다 train fold 0으로 검증 손실·BA (8점)
    pool_path="data/open-pool/ntl_open_pool.parquet",  # data/ 아래에 같은 이름 파일이 둘이라 고정판을 직접 지정
    pool_md5="10d1c13b5a9f9a8c3c2cf64a1d4508b8",
    gpu_mem_cap_gib=10.5,        # set_per_process_memory_fraction 상한 (WSL에서 넘치면 느려지는 대신 OOM이 나게)
    stage1_skip_max=0.01,        # H5 R1 (a'): 비정상 손실 마이크로 배치가 Stage 1의 1%를 넘으면 발산 멈춤
    h5_bad_consec_max=20,        # H5 R1 (a'): 비정상 손실 마이크로 배치가 연속 20개면 발산 멈춤
    quant_4bit=True,             # nf4 (GPU에서만. CPU 점검은 양자화 없이 nn.Linear fp32)
    h5_expect_stage1_rows=230950,  # T3 (설계 4장)
    h5_ref_rows="out/v15/H3/run_main/ntl_lora_v15h3_stage1_rows.npz",  # H5 T3: H3m Stage 1 행 md5·라벨 (읽기만)
    h5_ref_rows_md5="58d29eeda2a767fca6fe003c90a3df50",  # H5 T3: H3m 로그의 묶음 md5 (md5s를 이어 붙인 문자열의 md5)
    # H5: 곡선 점 1~8의 H3m 같은 점 값 (설계 6장, H3m result.md 7.3) - 기록·비교만
    h5_h3m_curve_loss=[2.0426, 1.5186, 1.5505, 1.3625, 1.3381, 1.2325, 1.1847, 1.1614],
    h5_h3m_curve_ba=[0.2833, 0.4537, 0.4444, 0.4741, 0.4815, 0.5333, 0.5426, 0.5630],
    # CPU 점검(smoke_cpu.py) 전용. 실제 실행에서는 모두 None
    h5_smoke_limit=None,         # Stage 1 행 수와 Stage 2 학습 행 수를 이만큼으로 자름
    h5_fake_probe=None,          # {후보 이름: 가짜 최대 메모리 GiB}
    h5_fake_oom=None,            # [가짜 OOM 후보 이름]
    h5_fake_s_per_step=None,     # {후보 이름: 가짜 s/스텝}
    h5_smoke_stop_step=None,     # Stage 1을 이 스텝에서 예산 도달처럼 끊음 (체크포인트·이어 하기 점검)
    h5_fake_val_loss=None,       # H5: {"점 번호 1~8": 가짜 검증 손실 (NaN 가능)} - 멈춤 규칙 점검
    h5_fake_nan_micro=None,      # H5: [시작, 끝) Stage 1 마이크로 배치 번호에서 학습 손실을 NaN으로 - 멈춤 규칙 (a') 점검
    # ---- V18H3 (design.md 2·5장) ----
    v18_h5_dir="out/v16/H5/run_main",  # V18H3: H5 작업 폴더 (ROOT 기준, 읽기만)
    v18_init_file="ntl_lora_v16h5_stage1.pt",  # V18H3: 시작 가중치 = H5 Stage 1 끝
    v18_init_md5=None,           # V18H3: 주면 대조 (H5가 끝나야 생기는 파일이라 기본은 기록만; md5는 로그·json에 남김)
    v18_h5_val_file="ntl_lora_v16h5_stage1_val.jsonl",  # V18H3: H5 곡선 (시작 점검·실패 기준·같은 점 비교)
    v18_init_tol=0.02,           # V18H3: 시작 점검 허용 차 (검증 손실·BA 각각, H5 100% 점과)
    v18_init_expect_override=None,  # V18H3: CPU 점검 전용 {"loss":..,"ba":..} (None이면 H5 100% 점)
    v18_probe_file="probe.json",  # V18H3: H5 probe.json을 복사해 씀
    v18_probe_md5="ff9673479ce0f1ce21e158755bbd3c8a",  # V18H3: H5 probe.json md5 (12-07 22시 확인, H5 첫 실행이 쓴 뒤 바뀌지 않음)
    v18_stage1_batch_seed=43,    # V18H3: Stage 1 배치 순서 seed (H5 42 + epoch 1)
    v18_div_min_j=4,             # V18H3(R17): (b) 두 점 연속 오름은 점 4(50%)부터. NaN·inf는 모든 점
    v18_end_check=True,          # V18H3 실패 기준: Stage 1 끝 fold 0 검증 손실 > H5 끝이면 Stage 2 안 함
    v18_r1p_stop=False,          # V18H3: R1′(50% BA < 12.5% BA + 0.04) 값만 기록 (design.md 5장 4)
    v18_h5_oof="out/v16/H5/oof.npz",  # V18H3: H5 단독 OOF (나란히 적기만, 읽기만)
    v18_fake_train_iv=None,      # V18H3: CPU 점검 전용 {"점 번호": 가짜 학습 손실 구간 평균}
)
CFG.update(STRUCTS[ARGS.struct])
CFG.update(STAGE_CFG)
CFG.update(json.loads(os.environ.get("NTL_CFG", "{}")))  # 로컬 점검용 덮어쓰기
np.random.seed(CFG["seed"])
print(f"== V18H3 시작 (둘째 epoch: 시작 가중치 {CFG['v18_h5_dir']}/{CFG['v18_init_file']}, Stage 1 배치 seed {CFG['v18_stage1_batch_seed']}, "
      f"Stage 1 끝 실패 기준 {CFG['v18_end_check']}) == H5 시작: stage {ARGS.stage} | 구조 {ARGS.struct} | 작업 폴더 {WORK_DIR} | 산출 폴더 {OUT_DIR} | 백본 {os.environ['NTL_BASE_MODEL']} | "
      f"tag {CFG['lora_file_tag']} | Stage 1 {CFG['lora_pool_mode']} (stage1_frac {CFG['stage1_frac']}) | Stage 2 시드 {CFG['lora_stage2_seeds']} | "
      f"fold {CFG['lora_fold_subset']} | lora_test {CFG['lora_test']} | {time.strftime('%F %T')}", flush=True)
print(f"V18H3 설정: Stage 1 lr {CFG['stage1_lr']:g} (머리 {CFG['stage1_lr'] * CFG['head_lr_mult']:g}) | Stage 1 warmup = max(1, int(n_steps x {CFG['stage1_warmup_frac']})) | "
      f"Stage 1 배치 seed {CFG['v18_stage1_batch_seed']} | 새 AdamW | 탐침 안 함 (H5 probe.json) | 시간 규칙 {CFG['main_budget_h']}시간 x 실측 비 {CFG['h5_speed_ratio']} | "
      f"(b) 점 {CFG['v18_div_min_j']}부터 + 학습 구간 평균 | R1′ 멈춤 {CFG['v18_r1p_stop']}", flush=True)  # V18H3
print(f"(원본 H5 줄) H5 설정: Stage 1 lr {CFG['stage1_lr']:g} (머리 {CFG['stage1_lr'] * CFG['head_lr_mult']:g}) | Stage 1 warmup = max(1, int(n_steps x {CFG['stage1_warmup_frac']})) | "
      f"Stage 2 lr {CFG['stage2_lr']:g} warmup n_steps // 20 | 실측 비 r {CFG['h5_speed_ratio']} | 40시간 규칙 frac 1.0 -> {CFG['h5_frac_fallback']}", flush=True)  # H5
print("CFG", json.dumps({k: v for k, v in CFG.items()}, ensure_ascii=False, default=str), flush=True)
if (WORK_DIR / "V18H3_DIVERGED.json").exists():  # V18H3 (H5 설계 6장): 발산 멈춤 뒤에는 이어 하지 않음
    print(f"{DIVERGE_MARK} (앞 실행에서 멈춤, 이어 하지 않음) 표시 파일 {WORK_DIR / 'V18H3_DIVERGED.json'}: "
          f"{(WORK_DIR / 'V18H3_DIVERGED.json').read_text(encoding='utf-8')[:400]}", flush=True)
    sys.exit(DIVERGE_RC)

LABELS = ["gpt-5.5", "gpt-5.6-luna", "gpt-5.6-sol", "gpt-5.6-terra", "gpt-6-astra",
          "gemini-3.1-pro-preview", "gemini-3.6-flash", "gemini-3.7-flash", "gemini-3.8-flash",
          "claude-fable-5", "claude-opus-4-6", "claude-opus-4-8", "claude-opus-5", "claude-sonnet-5",
          "qwen3.8-max", "glm-5.3", "glm-5.3-flash", "kimi-k3"]
L2I = {name: i for i, name in enumerate(LABELS)}
K = len(LABELS)
CHECKS = {}   # T1~T8 값 (h5_gpu_main.json)
RUN_STATS = {}  # 단계별 스텝·시간·건너뜀
PEAKS = []    # Stage 1 검증 예측 직전의 학습 GPU 최대 메모리 (예측 뒤 다시 잼)


def elapsed():
    return f"{(time.time() - T0) / 60:.1f}분"


def locate_competition_dir():
    for cand in (INPUT_ROOT / "competitions/name-that-llm", INPUT_ROOT / "name-that-llm"):
        if (cand / "train.csv").exists():
            return cand
    hits = glob.glob(str(INPUT_ROOT / "**/sample_submission.parquet"), recursive=True)
    if not hits:
        raise FileNotFoundError(f"{INPUT_ROOT} 아래에서 대회 데이터를 찾지 못했습니다.")
    return Path(hits[0]).parent


def find_optional(name):
    hits = sorted(glob.glob(str(INPUT_ROOT / f"**/{name}"), recursive=True))
    return Path(hits[0]) if hits else None


def peak_rss_gb():
    """지금까지 이 프로세스가 쓴 메모리의 최댓값(GB). /proc이 없는 환경(macOS 등)에서는 None."""
    try:
        with open("/proc/self/status") as f:
            for line in f:
                if line.startswith("VmHWM"):
                    return int(line.split()[1]) / 2**20
    except OSError:
        pass
    return None


def md5_file(p):
    h = hashlib.md5()
    with open(p, "rb") as f:
        for blk in iter(lambda: f.read(1 << 24), b""):
            h.update(blk)
    return h.hexdigest()

# ==== 셀 10 ====
COMP = locate_competition_dir()
train = pd.read_csv(COMP / "train.csv")
test = pd.read_csv(COMP / "test.csv")
train["text"] = train["text"].astype(str)
test["text"] = test["text"].fillna("").astype(str)
assert set(train.model) == set(LABELS), "라벨 집합이 대회 안내와 다릅니다."

y = train.model.map(L2I).values
groups = train.prompt_id.values

pool_path = ROOT / CFG["pool_path"]  # find_optional은 data/aug_pairs/의 다른 파일을 먼저 찾으므로 고정판 경로를 씀
pool = None
if not (WORK_DIR / f"ntl_lora_{CFG['lora_file_tag']}_stage1.pt").exists():  # H3: Stage 1 가중치가 없을 때만 풀을 읽음 (p0·main 각자 Stage 1)
    import pyarrow.parquet as pq
    md5 = md5_file(pool_path)
    print(f"Open Pool 파일 {pool_path} md5 {md5}")
    assert md5 == CFG["pool_md5"], "Open Pool 고정판이 아닙니다."
    pool_cols = ["text", "model", "match_weight"] + [c for c in ["prompt_group"] if c in pq.ParquetFile(pool_path).schema_arrow.names]
    pool = pd.read_parquet(pool_path, columns=pool_cols)  # prompt_group은 LoRA Stage 1에서만 씀
    pool = pool[pool.model.isin(LABELS)].reset_index(drop=True)
    # 검증 누수 방지: train과 같은 지문은 풀에서 제외
    norm = lambda s: re.sub(r"\W+", " ", s.lower()).strip()
    pool = pool[~pool.text.map(norm).isin(set(train.text.map(norm)))].reset_index(drop=True)

print(f"train {train.shape}, 프롬프트 {train.prompt_id.nunique()}개, test {test.shape}")
print("Open Pool:", f"{len(pool):,}개 지문" if pool is not None else "읽지 않음 (Stage 1은 저장된 가중치)")

# ==== 셀 14 ====
# 이 PC의 scikit-learn 1.9.1 StratifiedGroupKFold는 Kaggle 분할과 다르므로 analysis_v4/oof_v4.npz의 fold(Kaggle 분할)를 씁니다.
_v4 = np.load(ROOT / "analysis_v4/oof_v4.npz", allow_pickle=True)
_v10 = np.load(ROOT / "analysis_v10/oof_v10.npz", allow_pickle=True)
_t1 = dict(ids_v10=bool((_v10["ids"].astype(str) == train.id.astype(str).values).all()), y_v10=bool((_v10["y"] == y).all()),
           y_v4=bool((_v4["y"] == y).all()), pid_v4=bool((_v4["prompt_id"].astype(str) == train.prompt_id.astype(str).values).all()),
           labels_v4=list(_v4["labels"]) == LABELS)
FOLD_OF = _v4["fold"].astype(int)
cv_folds = [(np.where(FOLD_OF != k)[0], np.where(FOLD_OF == k)[0]) for k in range(CFG["n_folds"])]
_t1["group_ok"] = all(len(set(groups[a]) & set(groups[b])) == 0 for a, b in cv_folds)
_t1["fold0_rows_540"] = len(cv_folds[0][1]) == 540  # T1
print(f"T1 fold = analysis_v4/oof_v4.npz fold (로컬 StratifiedGroupKFold로 만들지 않음), ids·y = analysis_v10/oof_v10.npz | 점검 {_t1} | "
      f"fold별 행 {[len(b) for _, b in cv_folds]} -> {all(_t1.values())}", flush=True)
CHECKS["T1"] = dict(_t1, ok=all(_t1.values()))
assert all(_t1.values()), f"T1 실패: {_t1}"

# ==== 셀 16 sample_pool ====
def sample_pool(n_per_label, seed=0):
    """라벨당 최대 n개를 match_weight에 비례해 비복원 추출합니다."""
    if pool is None:
        return None
    rng = np.random.default_rng(seed)
    picks = []
    for _, g in pool.groupby("model"):
        w = g.match_weight.fillna(0).to_numpy(dtype=float)
        k = min(n_per_label, int((w > 0).sum()))
        picks.append(g.index.to_numpy()[rng.choice(len(g), k, replace=False, p=w / w.sum())])
    return pool.loc[np.concatenate(picks)].reset_index(drop=True)

# ==== 셀 18 ====
import torch
from torch import nn
from torch.nn import functional as F


def pick_device():
    if torch.cuda.is_available():
        return torch.device("cuda:0")
    return torch.device("cpu")


def find_base_model():
    # 백본은 NTL_BASE_MODEL(저장소 밖 폴더)로만 받습니다. safetensors가 나뉘어 있어 config.json으로 확인
    p = os.environ.get("NTL_BASE_MODEL")
    return p if p and Path(p, "config.json").exists() else None


class LoRALinear(nn.Module):
    def __init__(self, base, r, alpha, dropout):
        super().__init__()
        self.base = base
        dv = base.weight.device  # base(4비트)와 같은 장치에 fp32로 만듦
        self.A = nn.Linear(base.in_features, r, bias=False, device=dv, dtype=torch.float32)
        self.B = nn.Linear(r, base.out_features, bias=False, device=dv, dtype=torch.float32)
        nn.init.kaiming_uniform_(self.A.weight, a=math.sqrt(5))
        nn.init.zeros_(self.B.weight)
        self.scale = alpha / r
        self.drop = nn.Dropout(dropout)

    def forward(self, x):
        delta = self.B(self.A(self.drop(x.to(self.A.weight.dtype))))
        return self.base(x) + (delta * self.scale).to(x.dtype)


def add_lora(trunk, targets):  # H3: 대상은 구조별 CFG["lora_targets"]
    for p in trunk.parameters():
        p.requires_grad_(False)
    n = 0
    for module in list(trunk.modules()):
        for name, child in list(module.named_children()):
            if name in targets and isinstance(child, nn.Linear):  # bnb Linear4bit도 nn.Linear의 하위 클래스
                setattr(module, name, LoRALinear(child, CFG["lora_r"], CFG["lora_alpha"], CFG["lora_dropout"]))
                n += 1
    assert n > 0, "LoRA를 붙일 층을 찾지 못했습니다."
    return n


class StyleClassifier(nn.Module):
    def __init__(self, trunk, depths, n_classes, amp_dtype):
        super().__init__()
        self.trunk, self.depths, self.amp_dtype = trunk, depths, amp_dtype
        hidden = trunk.config.hidden_size
        self.norms = nn.ModuleList(nn.LayerNorm(hidden) for _ in depths)
        self.drop = nn.Dropout(0.1)
        self.head = nn.Linear(hidden * len(depths), n_classes)

    def forward(self, input_ids, attention_mask, pool_mask):
        ctx = torch.autocast("cuda", dtype=self.amp_dtype) if self.amp_dtype is not None else nullcontext()  # bf16 autocast
        with ctx:
            out = self.trunk(input_ids=input_ids, attention_mask=attention_mask, output_hidden_states=True, use_cache=False)
        mask = pool_mask.unsqueeze(-1).float()  # H3: echo 없음이면 접두 뒤 지문 전체, echo면 두 번째 사본만
        feats = []
        for depth, norm in zip(self.depths, self.norms):
            pooled = (out.hidden_states[depth].float() * mask).sum(1) / mask.sum(1).clamp(min=1)
            feats.append(norm(pooled))
        return self.head(self.drop(torch.cat(feats, dim=-1)))


def load_trunk(base_dir, device):
    """H5: 앞 keep층만 남긴 config로 AutoModel(= LlamaModel)을 읽음 (layer_types는 config에 있을 때만 앞 keep개).
    GPU면 nf4 4비트(임베딩 bf16), CPU 점검이면 fp32 nn.Linear."""
    from transformers import AutoConfig, AutoModel
    cfg = AutoConfig.from_pretrained(base_dir)
    n_orig = cfg.num_hidden_layers
    keep = min(CFG["keep_layers"], n_orig)
    cfg.num_hidden_layers = keep
    if getattr(cfg, "layer_types", None):  # H5: Llama config에 없으면 건너뜀 (있으면 앞 keep개로)
        cfg.layer_types = cfg.layer_types[:keep]
    kw = dict(config=cfg, attn_implementation="sdpa", output_loading_info=True)
    if device.type == "cuda" and CFG["quant_4bit"]:
        from transformers import BitsAndBytesConfig
        kw.update(quantization_config=BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
                                                         bnb_4bit_compute_dtype=torch.bfloat16),
                  dtype=torch.bfloat16, device_map={"": 0})
    else:
        kw.update(dtype=torch.float32)
    t = time.time()
    trunk, linfo = AutoModel.from_pretrained(base_dir, **kw)
    lt = getattr(trunk.config, "layer_types", None)
    info = dict(model_class=type(trunk).__name__, layer_types_len=None if lt is None else len(lt),
                layer_types_set=None if lt is None else sorted(set(lt)), model_type=cfg.model_type, hidden_size=cfg.hidden_size, num_hidden_layers=n_orig, keep=len(trunk.layers),
                missing=sorted(linfo["missing_keys"]), unexpected=sorted(linfo["unexpected_keys"]), load_sec=round(time.time() - t, 1),
                emb_dtype=str(trunk.embed_tokens.weight.dtype), emb_device=str(trunk.embed_tokens.weight.device))
    try:
        import bitsandbytes as bnb
        info["n_linear4bit"] = sum(1 for m in trunk.modules() if isinstance(m, bnb.nn.Linear4bit))
    except ImportError:
        info["n_linear4bit"] = 0
    return trunk, info


def build_classifier(base_dir, device):
    import transformers
    from transformers import AutoTokenizer
    transformers.logging.set_verbosity_error()
    tok = AutoTokenizer.from_pretrained(base_dir, padding_side="right")
    assert tok.bos_token_id == CFG["bos_id"] and tok.convert_ids_to_tokens(CFG["pad_id"]) == "<|end_of_text|>", (
        tok.bos_token_id, tok.convert_ids_to_tokens(CFG["pad_id"]))  # H5: H46 방식. Llama base에 pad 없음 -> 128001, BOS 128000은 직접 붙임
    TOK_STATS["tokenizer"] = dict(bos_token_id=tok.bos_token_id, bos_token=tok.convert_ids_to_tokens(CFG["bos_id"]),
                                  pad_token=tok.convert_ids_to_tokens(CFG["pad_id"]), cls=type(tok).__name__)  # H5
    if device.type == "cuda":
        assert torch.cuda.get_device_capability(0)[0] >= 8, "H5는 bf16 GPU(3060)를 전제로 합니다."
        amp = torch.bfloat16  # bf16 autocast, GradScaler 없음
    else:
        amp = None
    trunk, info = load_trunk(base_dir, device)
    trunk.norm = nn.Identity()  # 마지막 정규화는 쓰지 않고 은닉 상태를 그대로 사용
    torch.manual_seed(CFG["seed"])  # LoRA A·헤드 초기화 난수 고정 (v9에는 없음, 재현용)
    n_lora = add_lora(trunk, tuple(CFG["lora_targets"]))
    depths = [d for d in CFG["depths"] if d <= info["keep"]]
    model = StyleClassifier(trunk, depths, K, amp)
    model.norms.to(device)  # 머리만 옮김. 모델 전체 .to(device)는 부르지 않음(4비트 가중치)
    model.head.to(device)
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    n_by = {t: sum(1 for n_, m in trunk.named_modules() if isinstance(m, LoRALinear) and n_.endswith("." + t)) for t in CFG["lora_targets"]}
    print(f"LoRA 층 {n_lora}개 (종류별 {n_by}), 학습 파라미터 {trainable:,}개, 깊이 {depths} | 몸통 {info['model_class']} | "
          f"layer_types {info['layer_types_len']}개 {info['layer_types_set']}")
    info.update(n_lora=n_lora, n_trainable=trainable, attn=trunk.config._attn_implementation, depths=depths, n_lora_by_type=n_by)
    check_backbone_config(info)
    lora_dev = {str(m.A.weight.device) + "/" + str(m.A.weight.dtype) for m in trunk.modules() if isinstance(m, LoRALinear)}
    gpu_w = (torch.cuda.memory_allocated() / 2**30) if device.type == "cuda" else sum(p.numel() * p.element_size() for p in model.parameters()) / 2**30
    print(f"가중치: {device} {gpu_w:.2f}GiB (nf4 몸통 + 임베딩 {info['emb_dtype']} + LoRA + 머리) | LoRA A·B 장치/dtype {sorted(lora_dev)} | "
          f"머리 {model.head.weight.device} | 몸통 읽기 {info['load_sec']}초", flush=True)
    info["weights_gib"] = round(gpu_w, 3)
    CHECKS["T2"]["weights_gib"] = round(gpu_w, 3)
    CHECKS["T2"]["lora_device_dtype"] = sorted(lora_dev)
    set_grad_ckpt(model, CFG["lora_grad_ckpt"])
    return model, tok


def check_backbone_config(info):
    """H5 T2: 읽은 백본이 Llama-3.1-8B 앞 keep층(nf4, LlamaModel)인지 확인합니다. CPU 점검은 h5_expect를 작은 모델 값으로 바꿉니다."""
    ex = CFG["h5_expect"]
    got = dict(model_type=info["model_type"], hidden_size=info["hidden_size"], num_hidden_layers=info["num_hidden_layers"],
               keep=info["keep"], n_linear4bit=info["n_linear4bit"], n_lora=info["n_lora"], n_trainable=info["n_trainable"],
               missing=len(info["missing"]), unexpected=len(info["unexpected"]))
    ok = got == ex and info["layer_types_len"] in (None, info["keep"]) and info["model_class"] == "LlamaModel"  # H5: LlamaModel
    print(f"T2 백본 config: 몸통 {info['model_class']} / layer_types {info['layer_types_len']}개 / model_type {got['model_type']} / hidden {got['hidden_size']} / 원래 층 {got['num_hidden_layers']} / "
          f"남긴 층 {got['keep']} / Linear4bit {got['n_linear4bit']} / LoRA 층 {got['n_lora']} / 학습 파라미터 {got['n_trainable']:,} / "
          f"누락 키 {got['missing']} / 남는 키 {got['unexpected']} (예 {info['unexpected'][:2]}) | 어텐션 {info['attn']} | "
          f"임베딩 {info['emb_dtype']} {info['emb_device']} | 기대 {ex} -> {ok}", flush=True)
    CHECKS["T2"] = dict(got, ok=ok, attn=info["attn"], emb_dtype=info["emb_dtype"], depths=info["depths"], load_sec=info["load_sec"],
                        model_class=info["model_class"], layer_types_len=info["layer_types_len"], n_lora_by_type=info["n_lora_by_type"])
    assert ok, f"T2 실패: {got} != {ex}"
    # 남는 키는 남기지 않은 층(keep 이상)과 lm_head뿐이어야 함
    def _left(k):
        m = re.search(r"layers\.(\d+)\.", k)
        return k.startswith("lm_head") or (m is not None and int(m.group(1)) >= info["keep"])
    extra = [k for k in info["unexpected"] if not _left(k)]
    assert not extra, f"T2 실패: 남는 키에 남긴 층이 있음 {extra[:3]}"


def set_grad_ckpt(model, on):
    """gradient checkpointing 켜기/끄기."""
    if on:
        model.trunk.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    elif getattr(model.trunk, "is_gradient_checkpointing", False):
        model.trunk.gradient_checkpointing_disable()
    CFG["lora_grad_ckpt"] = bool(on)


ATTN_T, MLP_T = ("q_proj", "k_proj", "v_proj", "o_proj"), ("gate_proj", "up_proj", "down_proj")


def lora_b_grad_norm(model, kinds=None):
    """LoRA B 행렬 기울기의 L2 노름(kinds가 있으면 그 이름의 LoRA만). 0보다 커야 LoRA까지 기울기가 흐르는 것입니다."""
    sq = [m.B.weight.grad.float().norm() ** 2 for n, m in model.named_modules()
          if isinstance(m, LoRALinear) and m.B.weight.grad is not None and (kinds is None or n.split(".")[-1] in kinds)]
    return float(torch.stack(sq).sum().sqrt()) if sq else 0.0


def batch_order_hash(batches):
    """배치 순서(배치 경계 포함)의 md5 앞 12자리. 시드가 실제로 바뀌었는지 로그로 확인할 때 씁니다."""
    h = hashlib.md5()
    for b in batches:
        h.update(np.asarray(b, dtype=np.int64).tobytes() + b"|")
    return h.hexdigest()[:12]


def make_batches(lengths, batch_size, shuffle, seed=0):
    order = np.arange(len(lengths))
    if not shuffle:
        order = order[np.argsort(lengths)]
        return [order[i:i + batch_size] for i in range(0, len(order), batch_size)]
    rng = np.random.default_rng(seed)
    rng.shuffle(order)
    # 길이가 비슷한 지문끼리 묶어 패딩 낭비를 줄입니다.
    batches = []
    for i in range(0, len(order), batch_size * 50):
        chunk = order[i:i + batch_size * 50]
        chunk = chunk[np.argsort(lengths[chunk])]
        batches += [chunk[j:j + batch_size] for j in range(0, len(chunk), batch_size)]
    rng.shuffle(batches)
    return batches


V18_IV = dict(sum=0.0, n=0, ema=None)  # V18H3: Stage 1 곡선 점 사이 학습 손실 합·개수 (점마다 비움, 체크포인트에 저장)
TOK_STATS = {}  # T5 (잘린 지문 수, BOS 첫 토큰, 지문 안 128000·128001 개수, 구분 토큰 id)
TOK_CACHE = {}  # H3: 같은 지문 목록을 여러 번(T5·탐침·Stage 1) 토큰화하지 않게 (풀 전체 230,950행)


def tokenize_all(tok, texts, chunk=10000, tag=None):
    """토큰 id 배열(int32) 목록과, 풀링을 시작할 위치를 돌려줍니다.
    H5: 맨 앞에 BOS 128000 하나 (Llama, add_special_tokens=False로 지문을 토큰화하고 직접 붙임). H3 설명: echo 없음(L24M): 접두 + 지문(max_len − 1 = 383토큰에서 자름), 풀링은 1부터.
        echo(L18A, v14-H6 tokenize_all의 echo 분기): 접두 + 지문 + "\n\n" + 지문(사본마다 383토큰에서 자름), 풀링은 두 번째 사본 시작부터."""
    texts = list(texts)
    echo = CFG["echo_input"]
    sep = tok(CFG["echo_sep"], add_special_tokens=False)["input_ids"] if echo else []
    bos = [CFG["bos_id"]]
    lim = CFG["max_len"] - len(bos)
    h = hashlib.md5()
    for t in texts:
        h.update(t.encode() + b"\x00")
    key = (h.hexdigest(), echo, lim)
    if key in TOK_CACHE:
        out, starts, n_trunc, n_in_rows, n_in, n_pad_rows, n_pad_in = TOK_CACHE[key]
    else:
        out, starts, n_trunc, n_in_rows, n_in, n_pad_rows, n_pad_in = [], [], 0, 0, 0, 0, 0  # H5: 128001 개수도
        for i in range(0, len(texts), chunk):
            enc = tok(texts[i:i + chunk], add_special_tokens=False)["input_ids"]
            for ids in enc:
                n_trunc += len(ids) > lim
                ids = ids[:lim]
                ids = ids if ids else [CFG["pad_id"]]
                c = sum(1 for t in ids if t == CFG["bos_id"])  # 지문 안 128000 (기록만)
                n_in += c
                n_in_rows += c > 0
                cp = sum(1 for t in ids if t == CFG["pad_id"])  # H5: 지문 안 128001 (기록만)
                n_pad_in += cp
                n_pad_rows += cp > 0
                if echo:
                    out.append(np.asarray(bos + ids + sep + ids, dtype=np.int32))
                    starts.append(len(bos) + len(ids) + len(sep))
                else:
                    out.append(np.asarray(bos + ids, dtype=np.int32))
                    starts.append(len(bos))
        starts = np.array(starts, dtype=int)
        TOK_CACHE.clear()  # 가장 최근 목록 하나만 둠 (메모리)
        TOK_CACHE[key] = (out, starts, n_trunc, n_in_rows, n_in, n_pad_rows, n_pad_in)
    bos_ok = all(s_[0] == CFG["bos_id"] for s_ in out)
    if tag is not None:
        TOK_STATS[tag] = dict(rows=len(texts), truncated=int(n_trunc), bos_first=bool(bos_ok), prefix_inside_rows=int(n_in_rows),
                              prefix_inside_tokens=int(n_in), pad_inside_rows=int(n_pad_rows), pad_inside_tokens=int(n_pad_in),
                              max_tokens=int(max(map(len, out))), echo=bool(echo), sep=list(sep))  # H5: 128001 개수
        print(f"[tok] {tag}: {len(texts):,}행 | {'사본당 ' if echo else '접두 포함 '}{CFG['max_len'] if not echo else lim}토큰 넘어 잘린 지문 "
              f"{n_trunc}개 ({n_trunc / max(1, len(texts)):.4%}) | BOS {CFG['bos_id']}이 모든 입력의 첫 토큰 {bos_ok} | "
              f"지문 안 {CFG['bos_id']} {n_in}개 ({n_in_rows}행) · {CFG['pad_id']} {n_pad_in}개 ({n_pad_rows}행) (기록만) | echo {echo} 구분 {list(sep)} | "
              f"최대 {max(map(len, out))}토큰", flush=True)
    assert bos_ok
    return out, starts


def collate(ids_list, starts, idx, pad_id, device):
    seqs = [ids_list[i] for i in idx]
    width = max(map(len, seqs))
    ids = torch.full((len(seqs), width), pad_id, dtype=torch.long)
    mask = torch.zeros((len(seqs), width), dtype=torch.long)
    pool = torch.zeros((len(seqs), width), dtype=torch.long)
    for row, (i, s) in enumerate(zip(idx, seqs)):
        ids[row, :len(s)] = torch.from_numpy(s)
        mask[row, :len(s)] = 1
        pool[row, starts[i]:len(s)] = 1  # H3: 접두(0번 자리)·패딩은 0, echo면 첫 사본·구분도 0
    return ids.to(device), mask.to(device), pool.to(device)  # 임베딩이 GPU에 있으므로 ids도 GPU로


def pool_mask_check(ids_list, starts, n=64, sep_len=0):
    """H3 T5: 풀링 마스크에 접두·패딩 자리가 없는지 (앞 n개 길이순 배치 몇 개 + 가장 긴 배치 둘로 확인).
    위치로 봅니다(접두 151643은 pad와 같은 id라 id로 가리지 않음). echo면 풀링 자리 = 두 번째 사본 = 첫 사본과 같은 토큰."""
    lengths = np.array([len(s) for s in ids_list])
    ok = True
    for b in make_batches(lengths, 8, False)[:max(1, n // 8)] + make_batches(lengths, 8, False)[-2:]:
        ids, mask, pool = collate(ids_list, starts, b, CFG["pad_id"], torch.device("cpu"))
        ok &= bool((pool[:, 0] == 0).all())                       # 접두 자리
        ok &= bool((pool <= mask).all())                          # 패딩 자리
        for row, i in enumerate(b):
            L, st = len(ids_list[i]), int(starts[i])
            if CFG["echo_input"]:
                cl = L - st                                       # 두 번째 사본 길이
                ok &= st == 1 + cl + sep_len and bool((ids[row, st:L] == ids[row, 1:1 + cl]).all())
                ok &= int(pool[row].sum()) == cl and bool(pool[row, :st].sum() == 0)
            else:
                ok &= st == 1 and int(pool[row].sum()) == L - 1   # 지문 토큰 전체
    return bool(ok)


def diverge_stop(reason, **extra):
    """H5 R1 (설계 6장): 발산 멈춤. 멈춘 자리는 체크포인트에 쓰지 않고(마지막 정상 체크포인트가 남음), 표시 파일을 남겨 이어 하지 않게 한 뒤
    "== H5 DIVERGE STOP ==" 줄을 찍고 종료 코드 6으로 끝냅니다."""
    ck = WORK_DIR / STAGE1_CKPT
    info = dict(reason=reason, time=time.strftime("%F %T"), ckpt_kept=ck.exists(),
                ckpt_step=(torch.load(ck, map_location="cpu", weights_only=False)["step"] if ck.exists() else None), **extra)
    RUN_STATS["diverge"] = info
    (WORK_DIR / DIVERGED_FILE).write_text(json.dumps(info, ensure_ascii=False, indent=1, default=str))
    try:
        save_gpu_json(dict(diverge=info))
    except Exception as e:  # 기록 실패는 멈춤을 막지 않음
        print(f"{GPU_JSON.name} 저장 실패: {e}", flush=True)  # V18H3
    print(f"{DIVERGE_MARK} 사유: {reason} | 남은 체크포인트 {ck} (있음 {info['ckpt_kept']}, 스텝 {info['ckpt_step']}) | "
          f"표시 파일 {WORK_DIR / DIVERGED_FILE} | 종료 코드 {DIVERGE_RC} | {elapsed()}", flush=True)
    sys.exit(DIVERGE_RC)


def train_stage(model, tok, device, texts, labels, epochs, lr, budget_h, name, weights=None, ckpt_path=None, eval_fn=None, epoch_fn=None,
                frac=1.0, warmup_frac=None):
    """weights: 행마다 손실 가중치(None이면 모두 1). ckpt_path: 주면 CFG["stage1_ckpt_min"]분마다 저장하고, 파일이 있으면 이어 합니다.
    끝까지 돌면 True, 시간 예산에 닿으면 False. 체크포인트를 쓰면 예산에 닿을 때 갱신 경계에서 그 자리를 저장합니다.
    eval_fn(step, n_steps): 전체 스텝의 j/CFG["lora_stage1_eval_points"] (j = 1..점 수, 마지막 점 = 끝 스텝)마다 부릅니다.
    H3: epoch_fn(epoch): 마지막이 아닌 epoch이 끝날 때마다 부릅니다(Stage 2 epoch별 fold BA).
    H3: frac < 1이면 배치 순서의 앞 ⌈frac x 전체 갱신 수⌉ 갱신에서 끝내고, warmup·cosine은 줄인 스텝 수로 잡습니다(설계 6.1-4(a))."""
    params = [p for p in model.parameters() if p.requires_grad]
    head_params = list(model.head.parameters()) + list(model.norms.parameters())
    head_ids = {id(p) for p in head_params}
    optim = torch.optim.AdamW([{"params": [p for p in params if id(p) not in head_ids], "lr": lr},
                               {"params": head_params, "lr": lr * CFG["head_lr_mult"]}], weight_decay=0.01)
    ids_list, starts = tokenize_all(tok, texts, tag=name)
    lengths = np.array([len(s) for s in ids_list])
    accum = CFG["grad_accum"]
    n_steps_full = epochs * math.ceil(math.ceil(len(texts) / CFG["batch_size"]) / accum)  # 가중치 갱신 횟수
    n_steps = n_steps_full if frac >= 1 else max(1, math.ceil(frac * n_steps_full))  # H3: stage1_frac
    n_micro = epochs * math.ceil(len(texts) / CFG["batch_size"]) if frac >= 1 else min(n_steps * accum, epochs * math.ceil(len(texts) / CFG["batch_size"]))
    warmup = max(1, n_steps // 20) if warmup_frac is None else max(1, int(n_steps * warmup_frac))  # H5: Stage 1 warmup 10%
    sched = torch.optim.lr_scheduler.LambdaLR(
        optim, lambda s: min(1, (s + 1) / warmup) * 0.5 * (1 + math.cos(math.pi * min(1, s / n_steps))))
    use_scaler = device.type == "cuda" and model.amp_dtype == torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)  # bf16이라 꺼짐 (T6)
    labels = torch.tensor(np.array(labels), dtype=torch.long)
    if weights is not None:
        weights = torch.tensor(np.asarray(weights, dtype=np.float32))
        assert len(weights) == len(labels)
    start, step, skipped, running = time.time(), 0, 0, 0.0
    bad_consec, bad_consec_max = 0, 0  # H5 R1 (a'): 연속 비정상 손실 마이크로 배치 수
    t_prev = 0.0
    resume_epoch, resume_bi, step0 = 0, 0, 0
    use_ckpt = ckpt_path is not None and CFG["stage1_ckpt_min"] > 0
    if use_ckpt and Path(ckpt_path).exists():
        ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        assert ck["n_rows"] == len(texts) and ck["n_steps"] == n_steps, (
            f"{ckpt_path}는 행 {ck['n_rows']:,}개 / {ck['n_steps']}스텝 학습의 체크포인트인데 지금은 {len(texts):,}개 / {n_steps}스텝입니다.")
        assert (ck.get("batch_size", CFG["batch_size"]), ck.get("grad_accum", accum)) == (CFG["batch_size"], accum), (
            f"체크포인트의 배치 설정 {ck.get('batch_size')} x {ck.get('grad_accum')}이 지금 {CFG['batch_size']} x {accum}과 다릅니다.")
        assert ck.get("frac", 1.0) == frac, f"체크포인트의 stage1_frac {ck.get('frac')}이 지금 {frac}과 다릅니다."
        missing = model.load_state_dict(ck["state"], strict=False)
        assert not missing.unexpected_keys, missing.unexpected_keys
        optim.load_state_dict(ck["optim"])
        sched.load_state_dict(ck["sched"])
        if ck["scaler"] and scaler.is_enabled():  # bf16에서는 스케일러를 쓰지 않아 상태가 비어 있음
            scaler.load_state_dict(ck["scaler"])
        if ck.get("rng_cpu") is not None:  # dropout 난수도 이어 감
            torch.set_rng_state(ck["rng_cpu"])
            if device.type == "cuda" and ck.get("rng_cuda") is not None:
                torch.cuda.set_rng_state_all(ck["rng_cuda"])
        resume_epoch, resume_bi = ck["epoch"], ck["bi"]
        step, skipped, running = ck["step"], ck["skipped"], ck["running"]
        if name == "stage1" and ck.get("v18_iv") is not None:  # V18H3: 학습 손실 구간 합도 이어 감
            V18_IV.update(ck["v18_iv"])
        step0 = step
        t_prev = float(ck.get("train_sec", 0.0))  # H3: 앞 실행들의 학습 시간 (시간 예산·분은 이어서 셈)
        start = time.time() - t_prev
        print(f"[{name}] 체크포인트에서 이어 하기: {step}/{n_steps} 스텝 (epoch {resume_epoch}, 마이크로 배치 {resume_bi}부터), "
              f"loss {running:.3f} | 이어 한 시각 {time.strftime('%F %T')}", flush=True)
    last_ck = time.time()
    log_every = max(1, n_steps // (50 if use_ckpt else 10))
    P_ = CFG["lora_stage1_eval_points"] if eval_fn is not None else 0  # H3: 점 j = ⌈n_steps x j / P⌉ (마지막 점 = 끝 스텝)
    eval_steps = {math.ceil(n_steps * j / P_) for j in range(1, P_ + 1)} if P_ > 0 else set()
    first_gn = None  # 첫 갱신의 LoRA B grad norm (T6)
    eval_sec = 0.0
    PEAKS.clear()
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()

    def save_ckpt(epoch, next_bi):  # 주기 저장과 예산 도달 저장이 함께 씀
        torch.save({"state": trainable_state(model), "optim": optim.state_dict(), "sched": sched.state_dict(),
                    "scaler": scaler.state_dict(), "epoch": epoch, "bi": next_bi, "step": step, "skipped": skipped,
                    "running": float(running), "train_sec": time.time() - start, "n_rows": len(texts), "n_steps": n_steps, "frac": frac, "n_steps_full": n_steps_full,
                    "batch_size": CFG["batch_size"], "grad_accum": accum, "rng_cpu": torch.get_rng_state(), "v18_iv": dict(V18_IV) if name == "stage1" else None,  # V18H3
                    "rng_cuda": torch.cuda.get_rng_state_all() if device.type == "cuda" else None}, str(ckpt_path) + ".tmp")
        os.replace(str(ckpt_path) + ".tmp", ckpt_path)
        print(f"[{name}] 체크포인트 저장: {step}/{n_steps} 스텝 | {(time.time() - start) / 60:.1f}분", flush=True)

    batch_seed = CFG["seed"]
    hashes = {}
    if name == "stage1" and CFG.get("v18_stage1_batch_seed") is not None:  # V18H3: 둘째 epoch 배치 순서 (H5 seed 42 + 1)
        batch_seed = CFG["v18_stage1_batch_seed"]
        hashes = dict(seed42=batch_order_hash(make_batches(lengths, CFG["batch_size"], True, seed=CFG["seed"])),
                      run=batch_order_hash(make_batches(lengths, CFG["batch_size"], True, seed=batch_seed)))
        print(f"[{name}] V18H3 배치 순서 해시: H5 seed {CFG['seed']} {hashes['seed42']} / 이번 seed {batch_seed} {hashes['run']} "
              f"-> 다름 {hashes['seed42'] != hashes['run']}", flush=True)
    if name.startswith("stage2"):  # Stage 2의 배치 순서와 dropout 난수는 lora_stage2_seed로 정함
        batch_seed = CFG["lora_stage2_seed"]
        torch.manual_seed(batch_seed)
        torch.cuda.manual_seed_all(batch_seed)
        hashes = dict(seed42=batch_order_hash(make_batches(lengths, CFG["batch_size"], True, seed=CFG["seed"])),
                      run=batch_order_hash(make_batches(lengths, CFG["batch_size"], True, seed=batch_seed)))
        print(f"[{name}] 첫 epoch 배치 순서 해시: seed {CFG['seed']} {hashes['seed42']} / 실행 seed {batch_seed} {hashes['run']}", flush=True)

    def record(done):
        RUN_STATS[name] = dict(step=step, n_steps=n_steps, n_steps_full=n_steps_full, frac=frac, warmup=warmup, rows=len(texts), skipped=skipped, n_micro=n_micro, done=done,
                               bad_consec_max=bad_consec_max,  # H5
                               minutes=round((time.time() - start) / 60, 2), eval_minutes=round(eval_sec / 60, 2), resumed_from=step0,
                               batch_size=CFG["batch_size"], grad_accum=accum, grad_ckpt=CFG["lora_grad_ckpt"],
                               grad_ckpt_active=bool(getattr(model.trunk, "is_gradient_checkpointing", False)),
                               s_per_step=round((time.time() - start - t_prev - eval_sec) / max(1, step - step0), 4), prev_minutes=round(t_prev / 60, 2), lr=lr, epochs=epochs,
                               batch_seed=batch_seed, batch_hash=hashes, first_grad_norm=first_gn, scaler=bool(scaler.is_enabled()),
                               amp=str(model.amp_dtype), weights_sum=None if weights is None else round(float(weights.sum()), 2),
                               gpu_peak_gib=round(max([torch.cuda.max_memory_allocated()] + PEAKS) / 2**30, 3) if device.type == "cuda" else None,
                               final_loss=float(running))
    model.train()
    optim.zero_grad(set_to_none=True)
    for epoch in range(resume_epoch, epochs):
        batches = make_batches(lengths, CFG["batch_size"], True, seed=batch_seed + epoch)
        for bi, batch in enumerate(batches):
            if epoch == resume_epoch and bi < resume_bi:
                continue
            if step >= n_steps:  # H3: stage1_frac < 1이면 앞 n_steps 갱신에서 끝 (frac 1이면 마지막 마이크로 배치 뒤라 여기 오지 않음)
                break
            smoke_cut = name == "stage1" and CFG["h5_smoke_stop_step"] is not None and step >= CFG["h5_smoke_stop_step"]  # CPU 점검 전용
            if (time.time() - start > budget_h * 3600 or smoke_cut) and (not use_ckpt or bi % accum == 0):
                # 체크포인트를 쓰면 가중치 갱신 경계(누적 시작)에서만 멈추고, 이 자리를 저장해 이어 하기가 여기서 시작하게 함
                print(f"[{name}] 시간 예산 도달, {step}/{n_steps} 스텝에서 중단")
                if use_ckpt:
                    save_ckpt(epoch, bi)
                record(False)
                model.eval()
                return False
            ids, mask, pool = collate(ids_list, starts, batch, CFG["pad_id"], device)
            if weights is None:
                loss = F.cross_entropy(model(ids, mask, pool), labels[batch].to(device), label_smoothing=0.05)
            else:  # 가중치 평균이 1이므로 배치 크기로만 나눕니다(가중치 합으로 다시 나누지 않음).
                per_row = F.cross_entropy(model(ids, mask, pool), labels[batch].to(device), label_smoothing=0.05, reduction="none")
                loss = (per_row * weights[batch].to(device)).mean()
            fk = CFG["h5_fake_nan_micro"]  # H5: CPU 점검 전용 (가짜 NaN 학습 손실)
            if name == "stage1" and fk is not None and fk[0] <= epoch * len(batches) + bi < fk[1]:
                loss = loss * float("nan")
            if torch.isfinite(loss):
                scaler.scale(loss / accum).backward()
                running = 0.98 * running + 0.02 * loss.item() if running else loss.item()
                bad_consec = 0  # H5
                if name == "stage1":  # V18H3: 곡선 점 사이 학습 손실 평균 (발산 규칙 (b)의 '학습 손실도 오름')
                    V18_IV["sum"] += loss.item()
                    V18_IV["n"] += 1
            else:
                skipped += 1  # 이 마이크로 배치만 빼고 누적을 이어갑니다.
                bad_consec += 1  # H5
                bad_consec_max = max(bad_consec_max, bad_consec)
                if name == "stage1":  # H5 R1 (a'): 연속 20개 또는 Stage 1 전체의 1% 초과 -> 발산 멈춤 (멈춘 자리는 체크포인트에 쓰지 않음)
                    why = None
                    if bad_consec >= CFG["h5_bad_consec_max"]:
                        why = f"(a') 학습 손실 비정상(NaN·inf) 마이크로 배치 연속 {bad_consec}개 (기준 {CFG['h5_bad_consec_max']})"
                    elif skipped > CFG["stage1_skip_max"] * n_micro:
                        why = f"(a') 학습 손실 비정상 마이크로 배치 {skipped}개가 Stage 1 전체 {n_micro}개의 {CFG['stage1_skip_max']:.0%} 초과"
                    if why is not None:
                        record(False)
                        diverge_stop(why, step=step, n_steps=n_steps, micro=epoch * len(batches) + bi, skipped=skipped, bad_consec=bad_consec)
            if (bi + 1) % accum and bi + 1 < len(batches):
                continue
            scaler.unscale_(optim)
            if first_gn is None:
                first_gn = lora_b_grad_norm(model)
                gn_attn = lora_b_grad_norm(model, ATTN_T)  # H3: attention·MLP 따로
                gn_mlp = lora_b_grad_norm(model, MLP_T) if any(t in MLP_T for t in CFG["lora_targets"]) else None
                gc_on = bool(getattr(model.trunk, "is_gradient_checkpointing", False))
                t6 = dict(bf16_autocast=model.amp_dtype == torch.bfloat16 if device.type == "cuda" else True,  # CPU 점검은 autocast 없음
                          no_scaler=not scaler.is_enabled(), grad_ckpt=gc_on, grad_norm_pos=first_gn > 0, attn_pos=gn_attn > 0,
                          mlp_pos=gn_mlp is None or gn_mlp > 0)
                print(f"[{name}] T6 autocast {model.amp_dtype} | GradScaler {scaler.is_enabled()} | gradient checkpointing {gc_on} | "
                      f"첫 갱신 LoRA B grad norm {first_gn:.3e} (> 0; attention {gn_attn:.3e}, MLP "
                      f"{'없음' if gn_mlp is None else f'{gn_mlp:.3e}'}) | 마이크로 배치 {CFG['batch_size']} x 누적 {accum} | "
                      f"어텐션 {model.trunk.config._attn_implementation} | 패딩 id {CFG['pad_id']} -> {all(t6.values())}", flush=True)
                CHECKS.setdefault("T6", {})[name] = dict(t6, first_grad_norm=first_gn, grad_norm_attn=gn_attn, grad_norm_mlp=gn_mlp,
                                                         ok=all(t6.values()))
                assert all(t6.values()), f"T6 실패: {t6}"
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            scaler.step(optim)
            scaler.update()
            sched.step()
            optim.zero_grad(set_to_none=True)
            step += 1
            if step % log_every == 0:
                print(f"[{name}] {step}/{n_steps} loss {running:.3f} | 건너뜀 {skipped} | {(time.time() - start) / 60:.1f}분"
                      + (f" | GPU 최대 {torch.cuda.max_memory_allocated() / 2**30:.2f}GiB" if device.type == "cuda" else ""), flush=True)
            if step in eval_steps:
                te = time.time()
                V18_IV["ema"] = float(running)  # V18H3
                eval_fn(step, n_steps)
                eval_sec += time.time() - te
                model.train()
            if use_ckpt and time.time() - last_ck > CFG["stage1_ckpt_min"] * 60 and bi + 1 < len(batches) and step < n_steps and bad_consec == 0:  # H5: 비정상 손실 중에는 저장 안 함
                # 가중치 갱신 직후에만 저장하므로 누적 중간에서 끊기지 않습니다. 다음 실행은 마이크로 배치 bi + 1부터 시작합니다.
                save_ckpt(epoch, bi + 1)
                last_ck = time.time()
        if epoch_fn is not None and epoch + 1 < epochs and step < n_steps:  # H3: Stage 2 epoch별 fold BA (마지막 epoch은 최종 예측이 냄)
            te = time.time()
            epoch_fn(epoch)
            eval_sec += time.time() - te
            model.train()
        if step >= n_steps:
            break
    print(f"[{name}] 완료: {step}스텝{f' (전체 {n_steps_full}스텝의 앞 {frac:.0%})' if frac < 1 else ''}, 비정상 손실로 건너뜀 {skipped}회, "
          f"{(time.time() - start) / 60:.1f}분")
    record(True)
    model.eval()
    return True


BAD_LOGITS = {}  # T8: 예측마다 NaN/inf 행 수 (0으로 바꾸기 전)


@torch.no_grad()
def predict_logits(model, tok, device, texts, tag="predict"):
    model.eval()
    ids_list, starts = tokenize_all(tok, texts)
    lengths = np.array([len(s) for s in ids_list])
    out = np.zeros((len(texts), K), dtype=np.float32)
    for batch in make_batches(lengths, CFG["predict_batch_size"], False):
        ids, mask, pool = collate(ids_list, starts, batch, CFG["pad_id"], device)
        out[batch] = model(ids, mask, pool).float().cpu().numpy()
    bad = ~np.isfinite(out).all(1)
    BAD_LOGITS[tag] = BAD_LOGITS.get(tag, 0) + int(bad.sum())
    if bad.any():
        print(f"경고: [{tag}] 비정상 로짓 {bad.sum()}개는 0으로 대체합니다(T8에서 멈춤).")
        out[bad] = 0
    return out


def trainable_state(model):
    keep = {n for n, p in model.named_parameters() if p.requires_grad}
    return {k: v.cpu() for k, v in model.state_dict().items() if k in keep}


TAG = CFG["lora_file_tag"]
STAGE1_FILE = f"ntl_lora_{TAG}_stage1.pt"
STAGE1_CKPT = f"ntl_lora_{TAG}_stage1_ckpt.pt"
PROBE_FILE = "probe.json"
STAGE1_VAL_FILE = f"ntl_lora_{TAG}_stage1_val.jsonl"
STAGE1_ROWS_FILE = f"ntl_lora_{TAG}_stage1_rows.npz"
S1_LOGITS_FILE = f"ntl_lora_{TAG}_stage1only_fold0.npz"  # H5: Stage-1만 fold 0 로짓 (곡선 마지막 점, 설계 10장)
DIVERGED_FILE = "V18H3_DIVERGED.json"  # V18H3: 발산 멈춤 표시 (있으면 이어 하지 않음)
MAIN_OOF = OUT_DIR / "oof.npz"  # 설계 7장 4 (이름 고정, H3m과 같은 키)
GPU_JSON = OUT_DIR / "v18h3_gpu_main.json"  # V18H3


def fold_file(k, s):
    return f"ntl_lora_{TAG}_fold{k}_s{s}.pt"


def piece_file(k, s):
    return f"ntl_lora_{TAG}_oof_fold{k}_s{s}.npz"


def load_lora(model, path):
    ckpt = torch.load(path, map_location="cpu", weights_only=True)
    saved_echo = ckpt["cfg"].get("echo_input", False)
    assert saved_echo == CFG["echo_input"], (
        f"{path}는 echo_input={saved_echo}로 학습된 가중치인데 지금 설정은 {CFG['echo_input']}입니다.")
    saved_struct = ckpt["cfg"].get("struct")  # H3
    assert saved_struct == CFG["struct"], f"{path}는 구조 {saved_struct}로 학습된 가중치인데 지금 구조는 {CFG['struct']}입니다."
    saved_mode = ckpt["cfg"].get("lora_pool_mode", "sample")
    assert saved_mode == CFG["lora_pool_mode"], (
        f"{path}는 lora_pool_mode={saved_mode!r}로 학습된 가중치인데 지금 설정은 {CFG['lora_pool_mode']!r}입니다.")
    missing = model.load_state_dict(ckpt["state"], strict=False)
    assert not missing.unexpected_keys, missing.unexpected_keys
    n_tr = sum(1 for _, p in model.named_parameters() if p.requires_grad)
    assert len(ckpt["state"]) == n_tr, f"{path}: 학습 파라미터 {len(ckpt['state'])}개 != 모델 {n_tr}개"


def stage2_rows(a):
    """CPU 점검에서만 Stage 2 학습 행을 앞 h5_smoke_limit개로 자름."""
    return a if CFG["h5_smoke_limit"] is None else a[:CFG["h5_smoke_limit"]]


def stage2_fold(model, tok, device, k, seed, stage1_state, want_test):
    """H3: fold k(0~4)의 Stage 2를 시드 seed로 학습(저장된 가중치가 있으면 읽기만)하고,
    fold k 행 로짓과 test 로짓(want_test일 때)을 돌려줍니다. fold별 조각 파일을 저장합니다(조각이 있으면 그것을 읽음)."""
    wf = WORK_DIR / fold_file(k, seed)
    name = f"stage2-fold{k}-s{seed}"
    a, b = cv_folds[k]
    pf = WORK_DIR / piece_file(k, seed)
    if wf.exists() and pf.exists():  # H3: 이어 하기 (가중치·조각 모두 있으면 다시 예측하지 않음)
        z = np.load(pf)
        if (not want_test) or "test" in z.files:
            assert (z["idx"] == b).all() and int(z["seed"]) == seed
            print(f"{name}: 저장된 가중치·조각 {pf.name}를 씁니다. fold {k} 단독 BA {balanced_accuracy_score(y[b], z['oof'].argmax(1)):.4f}", flush=True)
            RUN_STATS.setdefault("ba", {})[name] = balanced_accuracy_score(y[b], z["oof"].argmax(1))
            return z["oof"], (z["test"] if want_test else None)
    if wf.exists():  # 이어 하기
        print(f"{name}: 저장된 가중치 {wf}를 사용합니다.", flush=True)
        load_lora(model, wf)
    else:
        model.load_state_dict(stage1_state, strict=False)
        a = stage2_rows(a)
        if b is not None:  # fold k 학습 행에 fold k 지문 0개 (행 번호, 지문 원문 md5)
            hb = {hashlib.md5(t.encode()).hexdigest() for t in train.text.values[b]}
            n_same = sum(hashlib.md5(t.encode()).hexdigest() in hb for t in train.text.values[a])
            inter = len(set(a) & set(b))
            print(f"[{name}] 학습 행 {len(a):,}개 | fold {k} 행과 겹치는 행 번호 {inter}개 | fold {k} 지문(md5)과 같은 학습 지문 {n_same}개 -> "
                  f"{inter == 0 and n_same == 0}", flush=True)
            CHECKS.setdefault("T1_stage2", {})[name] = dict(rows=len(a), overlap_rows=inter, same_text=n_same)
            assert inter == 0 and n_same == 0, f"{name}: 학습 행에 fold {k} 지문이 있음"
        CFG["lora_stage2_seed"] = seed
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats()
        def ep_ba(epoch):  # H3: Stage 2 epoch마다 fold k BA (학습 중간 점검, 기록만)
            lg = predict_logits(model, tok, device, train.text.values[b], tag=f"epoch_{name}")
            ba_ = balanced_accuracy_score(y[b], lg.argmax(1))
            RUN_STATS.setdefault("epoch_ba", {}).setdefault(name, {})[str(epoch + 1)] = ba_
            print(f"[{name}] epoch {epoch + 1}/{CFG['stage2_epochs']} 끝: fold {k} BA {ba_:.4f} | {elapsed()}", flush=True)

        ok = train_stage(model, tok, device, train.text.values[a].tolist(), y[a],
                         CFG["stage2_epochs"], CFG["stage2_lr"], CFG["stage2_budget_h"], name, epoch_fn=ep_ba)
        assert ok, f"{name}가 시간 예산 {CFG['stage2_budget_h']}시간 안에 끝나지 않았습니다."
        st = RUN_STATS[name]
        exp_steps = CFG["stage2_epochs"] * math.ceil(math.ceil(len(a) / CFG["batch_size"]) / CFG["grad_accum"])
        t4 = dict(steps=st["step"] == st["n_steps"] == exp_steps, warmup=st["warmup"] == max(1, exp_steps // 20), done=st["done"])
        if k == 0 and CFG["h5_smoke_limit"] is None:
            t4.update(rows_2159=len(a) == 2159, steps_540=st["n_steps"] == 540, warmup_27=st["warmup"] == 27)
        print(f"T4 {name}: 행 {len(a):,} | 스텝 {st['step']}/{st['n_steps']} (식 {exp_steps}) | warmup {st['warmup']} | 건너뜀 {st['skipped']} | "
              f"{st['minutes']}분, {st['s_per_step']}초/스텝 | GPU 최대 {st['gpu_peak_gib']}GiB -> {all(t4.values())}", flush=True)
        CHECKS.setdefault("T4", {})[name] = dict(t4, ok=all(t4.values()))
        assert all(t4.values()), f"T4 실패: {t4}"
        torch.save({"state": trainable_state(model), "cfg": CFG, "labels": LABELS, "seed": seed, "fold": k}, wf)
    t = time.time()
    oof = predict_logits(model, tok, device, train.text.values[b], tag=f"L{seed}_fold{k}") if b is not None else None
    tst = predict_logits(model, tok, device, test.text.values, tag=f"test{seed}_fold{k}") if want_test else None
    RUN_STATS.setdefault("predict", {})[name] = round((time.time() - t) / 60, 2)
    if b is not None:
        RUN_STATS.setdefault("epoch_ba", {}).setdefault(name, {})[str(CFG["stage2_epochs"])] = balanced_accuracy_score(y[b], oof.argmax(1))
        np.savez(WORK_DIR / piece_file(k, seed), oof=oof, idx=b, fold=k, y=y[b], ids=train.id.astype(str).values[b].astype("U"),
                 seed=seed, **({} if tst is None else dict(test=tst, test_ids=test.id.astype(str).values.astype("U"))))
        ba = balanced_accuracy_score(y[b], oof.argmax(1))
        RUN_STATS.setdefault("ba", {})[name] = ba
        print(f"{name}: fold {k} 단독 BA {ba:.4f} (epoch {CFG['stage2_epochs']}) | 예측 {(time.time() - t) / 60:.2f}분 | 조각 {piece_file(k, seed)} | {elapsed()}", flush=True)
    return oof, tst


def lora_stage1_pool():
    """Stage 1 데이터와 행 가중치. lora_pool_mode="full"이면 풀 전체, "sample"이면 v8까지와 같은 추출."""
    if pool is None:
        return None, None
    if CFG["lora_pool_mode"] == "full":
        lp = pool
    else:
        assert CFG["lora_pool_mode"] == "sample", CFG["lora_pool_mode"]
        lp = sample_pool(CFG["lora_pool_per_label"], seed=CFG["seed"])
    if CFG["lora_drop_train_prompt_ids"] and "prompt_group" in lp.columns:
        tail = lp.prompt_group.fillna("").astype(str).str.split(":").str[-1]
        drop = tail.isin(set(train.prompt_id.astype(str)))
        print(f"Stage 1: 출처의 프롬프트 id가 train prompt_id와 같은 풀 행 {int(drop.sum())}개를 뺍니다.")
        lp = lp[~drop.values]
    lp = lp.reset_index(drop=True)
    yl = lp.model.map(L2I).values
    counts = np.bincount(yl, minlength=K)
    md5s = np.array([hashlib.md5(t.encode()).hexdigest() for t in lp.text], dtype="U32")
    np.savez(WORK_DIR / STAGE1_ROWS_FILE, md5=md5s, label=yl)
    assert CFG["lora_pool_mode"] == "full", "H5는 풀 전체만 씁니다."  # H5
    # H5 T3 (설계 4장): 행 md5·라벨 배열(순서 포함)이 H3m 것과 같고, 묶음 md5가 H3m 로그 값과 같아야 함. 다르면 학습 전에 멈춤
    bundle = hashlib.md5("".join(md5s).encode()).hexdigest()
    refp = ROOT / CFG["h5_ref_rows"]
    same_ref = None
    if refp.exists():
        ref = np.load(refp)
        same_ref = bool(len(ref["md5"]) == len(md5s) and (ref["md5"] == md5s).all() and (ref["label"] == yl).all())
    t3 = dict(rows=len(lp) == CFG["h5_expect_stage1_rows"], all_labels=bool((counts > 0).all()),
              rows_same_as_h3m=same_ref is True, bundle_md5=bundle == CFG["h5_ref_rows_md5"])
    want = (f"18라벨 모두 있음 | 행 md5·라벨·순서가 H3m {CFG['h5_ref_rows']}와 같음 {same_ref} | 묶음 md5 {bundle} = "
            f"{CFG['h5_ref_rows_md5']} {t3['bundle_md5']}")
    print(f"T3 Stage 1 데이터 ({CFG['lora_pool_mode']}): {len(lp):,}행 (기대 {CFG['h5_expect_stage1_rows']:,}) | 라벨별 최소 {counts.min():,} / "
          f"최대 {counts.max():,} | {want} -> {all(t3.values())} | "
          + ", ".join(f"{LABELS[k]} {c:,}" for k, c in enumerate(counts)), flush=True)
    CHECKS["T3"] = dict(t3, n=len(lp), min=int(counts.min()), max=int(counts.max()), per_label={LABELS[k]: int(c) for k, c in enumerate(counts)},
                        bundle=bundle, ref=CFG["h5_ref_rows"], ok=all(t3.values()))
    assert all(t3.values()), f"T3 실패: {t3}"
    if CFG["h5_smoke_limit"] is not None:  # CPU 점검 전용
        lp = lp.sample(n=min(len(lp), CFG["h5_smoke_limit"]), random_state=0).reset_index(drop=True)
        yl = lp.model.map(L2I).values
        counts = np.bincount(yl, minlength=K)
        print(f"(smoke) Stage 1 데이터를 {len(lp)}행으로 자름")
    w = None
    if CFG["lora_pool_balance"]:
        w = (len(yl) / (counts > 0).sum() / np.maximum(counts, 1))[yl]
        sums = np.bincount(yl, weights=w, minlength=K)
        print(f"Stage 1 행 가중치(라벨 균형): 최소 {w.min():.3f} / 최대 {w.max():.3f} / 평균 {w.mean():.3f} | "
              f"라벨별 가중치 합 {sums.min():,.1f} ~ {sums.max():,.1f}")
    return lp, w


# ---- 메모리 탐침 (설계 3장) ----
# H3: 후보 네 개(실효 배치 8, 모두 checkpointing 켬), 최대 메모리 10.0GiB 이하, 5% 안 동률이면 P2 → P3 → P1 → P4.
# H5: 예상 본 학습(Stage 1 x stage1_frac + Stage 2 5 fold + 예측) x r이 40시간을 넘으면 frac 0.75, 그래도 넘으면 멈춤 (설계 5장).
PROBE_CANDIDATES = [("P1", 2, 4, True), ("P2", 4, 2, True), ("P3", 8, 1, True), ("P4", 1, 8, True)]  # (이름, 마이크로 배치, 누적, checkpointing)
PROBE_TIE_ORDER = ["P2", "P3", "P1", "P4"]
PROBE_MAX_GIB, PROBE_TIE = 10.0, 0.05
STAGE2_ROWS_EST = 2160  # fold마다 Stage 2 학습 행 (2,699 x 4/5, 시간 추정용)
PREDICT_ROWS_EST = dict(main=540 + 8 * 540 + 5 * (540 + 540 + 3))  # V18H3: 시작 점검 540행 더함.  # 곡선 8점 + fold마다 epoch 1 + 최종 (+ test)  (H5: main만)


def infer_rows_per_s(s_per_step, bs, accum):
    """예측 행/초 추정: H5는 S2 탐침 파일이 없으므로 학습 속도의 3배(추정). (out/v16/H5/s2_feas.json이 있으면 그것)"""
    p = ROOT / "out/v16/H5/s2_feas.json"  # H5
    try:
        return float(json.load(open(p))["infer_rows_per_s"][CFG["struct"]]["rand"]), "s2_feas.json"
    except Exception:
        return 3.0 * bs * accum / max(s_per_step, 1e-9), "학습 속도 x 3 (추정)"


def time_estimate(pick, n_rows, frac=None):
    """H3: 고른 후보의 s/스텝으로 Stage 1·Stage 2·예측 시간을 셉니다(시간). H5: frac을 주면 CFG["stage1_frac"] 대신 씀."""
    bs, ac, sps = pick["batch_size"], pick["grad_accum"], pick["s_per_step"]
    frac = CFG["stage1_frac"] if frac is None else frac  # H5
    n1 = stage1_n_steps(n_rows, bs, ac)
    n1f = n1 if frac >= 1 else max(1, math.ceil(frac * n1))
    n_folds = len(CFG["lora_fold_subset"])  # H5: main만
    n2 = CFG["stage2_epochs"] * math.ceil(math.ceil(STAGE2_ROWS_EST / bs) / ac)
    rps, src = infer_rows_per_s(sps, bs, ac)
    e = dict(stage1_steps=n1, stage1_steps_run=n1f, stage1_frac=frac, stage1_h=sps * n1f / 3600, stage2_runs=n_folds, stage2_steps=n2,
             stage2_h=n_folds * n2 * sps / 3600, predict_rows=PREDICT_ROWS_EST[ARGS.stage], infer_rows_per_s=rps, infer_src=src)
    e["predict_h"] = e["predict_rows"] / rps / 3600
    e["total_h"] = e["stage1_h"] + e["stage2_h"] + e["predict_h"]
    return e


def find_saved(name):
    """입력이나 실행 폴더에 있는 파일."""
    return WORK_DIR / name if (WORK_DIR / name).exists() else None


def stage1_source():
    return WORK_DIR / STAGE1_FILE if (WORK_DIR / STAGE1_FILE).exists() else None


def probe_source():
    return WORK_DIR / PROBE_FILE if (WORK_DIR / PROBE_FILE).exists() else None


def stage1_n_steps(n_rows, batch_size, accum):
    return CFG["stage1_epochs"] * math.ceil(math.ceil(n_rows / batch_size) / accum)


def choose_probe_config(results, n_rows):
    """설계 3장 규칙: OOM 없고 최대 메모리 10.0GiB 이하인 후보 중 s/스텝이 가장 작은 것. 5% 안 동률이면 P2 → P3 → P1 → P4.
    H5: 고른 후보로 40시간 규칙(설계 5장)을 적용합니다. 예상 합계 x r이 넘으면 CFG["stage1_frac"]를 0.75로 바꾸고("H5 BUDGET 0.75"),
    그래도 넘거나 맞는 후보가 없으면 (None, 사유)."""
    ok = [r for r in results if not r["oom"] and r["peak_gib"] is not None and r["peak_gib"] <= PROBE_MAX_GIB
          and r["s_per_step"] is not None]
    if not ok:
        return None, f"후보 모두 OOM이거나 최대 메모리 {PROBE_MAX_GIB}GiB 초과"
    best = min(r["s_per_step"] for r in ok)
    near = [r for r in ok if r["s_per_step"] <= best * (1 + PROBE_TIE)]
    pick = sorted(near, key=lambda r: PROBE_TIE_ORDER.index(r["name"]))[0]
    # H5 40시간 규칙 (설계 5장): (a) 예상 합계 x r <= 40이면 stage1_frac 그대로(1.0), (b) 넘으면 0.75로 바꿔 다시 셈, (c) 0.75로도 넘으면 멈춤
    r_ = CFG.get("h5_speed_ratio", 1.0)
    e = time_estimate(pick, n_rows)
    desc = lambda e_: (f"예상 본 학습 {e_['total_h']:.2f}시간 (Stage 1 {e_['stage1_h']:.2f} (stage1_frac {CFG['stage1_frac']}) + Stage 2 {e_['stage2_h']:.2f} + "
                       f"예측 {e_['predict_h']:.2f}) x 실측 비 {r_} = {e_['total_h'] * r_:.2f}시간")
    rule = "(a)"
    if e["total_h"] * r_ > CFG["main_budget_h"]:
        first = desc(e)
        if CFG["stage1_frac"] > CFG["h5_frac_fallback"]:
            CFG["stage1_frac"] = CFG["h5_frac_fallback"]
            e = time_estimate(pick, n_rows)
            print(f"H5 BUDGET {CFG['h5_frac_fallback']} | {pick['name']}: frac 1.0의 {first} > {CFG['main_budget_h']}시간 -> stage1_frac "
                  f"{CFG['h5_frac_fallback']}로 다시 셈: {desc(e)} (설계 5장 (b))", flush=True)
            rule = "(b)"
        if e["total_h"] * r_ > CFG["main_budget_h"]:
            return None, f"{pick['name']}의 {desc(e)}이 {CFG['main_budget_h']}시간을 넘음 (설계 5장 (c), frac {CFG['h5_frac_fallback']}로도 넘음)"
    CFG["h5_budget_rule"] = rule
    return pick, (f"{pick['name']} (가장 빠른 {best:.3f} s/스텝의 5% 안 후보 {[r['name'] for r in near]} 중 P2 → P3 → P1 → P4 순서상 처음) | "
                  f"40시간 규칙 {rule}: {desc(e)} <= {CFG['main_budget_h']}시간")


def probe_reset_peak(device):
    if device.type == "cuda":
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()


def probe_peak_gib(name, device):
    """후보 name의 지금까지 최대 메모리(GiB). CPU 점검에서는 h5_fake_probe의 가짜 값을 씁니다."""
    if CFG["h5_fake_probe"] is not None:
        return float(CFG["h5_fake_probe"][name])
    return torch.cuda.max_memory_allocated() / 2**30 if device.type == "cuda" else 0.0


def _probe_sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize()


def _probe_one(model, tok, device, ids_list, starts, lengths, labels_t, w_t, name, bs, accum, r):
    if CFG["h5_fake_oom"] and name in CFG["h5_fake_oom"]:  # CPU 점검 전용
        raise torch.cuda.OutOfMemoryError(f"(가짜) {name} OOM")
    params = [p for p in model.parameters() if p.requires_grad]
    head_params = list(model.head.parameters()) + list(model.norms.parameters())
    head_ids = {id(p) for p in head_params}
    optim = torch.optim.AdamW([{"params": [p for p in params if id(p) not in head_ids], "lr": CFG["stage1_lr"]},
                               {"params": head_params, "lr": CFG["stage1_lr"] * CFG["head_lr_mult"]}], weight_decay=0.01)
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda" and model.amp_dtype == torch.float16)

    def micro(batch):
        ids, mask, pool = collate(ids_list, starts, batch, CFG["pad_id"], device)
        per_row = F.cross_entropy(model(ids, mask, pool), labels_t[batch].to(device), label_smoothing=0.05, reduction="none")
        loss = per_row.mean() if w_t is None else (per_row * w_t[batch].to(device)).mean()
        scaler.scale(loss / accum).backward()

    model.train()
    probe_reset_peak(device)
    longest = np.argsort(-lengths, kind="stable")[:bs]  # (1) 가장 긴 지문으로만 채운 마이크로 배치 (BOS 포함 384토큰)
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
    if CFG["h5_fake_s_per_step"] is not None and name in CFG["h5_fake_s_per_step"]:  # CPU 점검 전용
        r["s_per_step"] = float(CFG["h5_fake_s_per_step"][name])
    r["peak_all_gib"] = probe_peak_gib(name, device)


def mem_probe(model, tok, device, texts, labels, weights):
    """설계 3장 탐침. 후보마다 가장 긴 배치 순전파·역전파 3번(최대 메모리)과 갱신 20번(s/스텝)을 재고 규칙대로 고릅니다.
    탐침이 바꾼 LoRA·헤드 가중치, 옵티마이저, torch 난수는 처음 상태로 되돌립니다. 결과는 probe.json. 고른 것이 없으면 None."""
    t0 = time.time()
    init = {k: v.detach().cpu().clone() for k, v in trainable_state(model).items()}
    rng_cpu = torch.get_rng_state()
    rng_cuda = torch.cuda.get_rng_state_all() if device.type == "cuda" else None
    ids_list, starts = tokenize_all(tok, texts, tag="probe")
    lengths = np.array([len(s) for s in ids_list])
    labels_t = torch.tensor(np.asarray(labels), dtype=torch.long)
    w_t = None if weights is None else torch.tensor(np.asarray(weights, dtype=np.float32))
    print(f"[probe] Stage 1 데이터 {len(texts):,}행, 최대 {lengths.max()}토큰(BOS 포함). 후보 {[c[0] for c in PROBE_CANDIDATES]}", flush=True)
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
               rule=f"OOM 없고 최대 메모리 <= {PROBE_MAX_GIB}GiB 중 s/스텝 최소, {PROBE_TIE:.0%} 안 동률이면 P2 > P3 > P1 > P4, "
                    f"예상 본 학습 x r {CFG['h5_speed_ratio']} > {CFG['main_budget_h']}시간이면 stage1_frac {CFG['h5_frac_fallback']}, 그래도 넘으면 멈춤 (H5 설계 5장)",
               minutes=(time.time() - t0) / 60, stage=ARGS.stage, struct=CFG["struct"], stage1_frac=CFG["stage1_frac"],
               gpu=torch.cuda.get_device_name(0) if device.type == "cuda" else str(device), mem_cap_gib=CFG["gpu_mem_cap_gib"],
               fake=bool(CFG["h5_fake_probe"] or CFG["h5_fake_oom"] or CFG["h5_fake_s_per_step"]))
    if pick:
        n = stage1_n_steps(len(texts), pick["batch_size"], pick["grad_accum"])
        est = time_estimate(pick, len(texts))
        if CFG["stage1_budget_h"] is None:  # H5 설계 5장 (d) = H3m 6.1-4(b): Stage 1 예산 = 40 - (Stage 2·예측 추정 + 0.5)
            CFG["stage1_budget_h"] = round(CFG["main_budget_h"] - (est["stage2_h"] + est["predict_h"] + 0.5), 3)
        out.update(batch_size=pick["batch_size"], grad_accum=pick["grad_accum"], lora_grad_ckpt=pick["grad_ckpt"],
                   n_steps=n, est_stage1_h=pick["s_per_step"] * n / 3600, s_per_step=pick["s_per_step"], peak_gib=pick["peak_gib"],
                   estimate=est, stage1_budget_h=CFG["stage1_budget_h"], stage1_frac=CFG["stage1_frac"], h5_budget_rule=CFG.get("h5_budget_rule"),
                   h5_speed_ratio=CFG.get("h5_speed_ratio", 1.0), est_total_h_x_ratio=est["total_h"] * CFG.get("h5_speed_ratio", 1.0),
                   est_total_h_frac1=time_estimate(pick, len(texts), frac=1.0)["total_h"])  # H5: frac 1.0일 때 예상 합계(탐침 그대로)
        CFG.update(batch_size=pick["batch_size"], grad_accum=pick["grad_accum"])
        set_grad_ckpt(model, pick["grad_ckpt"])
        t7 = dict(cap_set=CHECKS.get("T7", {}).get("cap_set", device.type != "cuda"), peak_le_10=pick["peak_gib"] <= PROBE_MAX_GIB)
        CHECKS["T7"] = dict(CHECKS.get("T7", {}), **t7, chosen=pick["name"], chosen_peak_gib=pick["peak_gib"], ok=all(t7.values()))
        print(f"[probe] 고른 설정: {reason} | 마이크로 배치 {pick['batch_size']} x 누적 {pick['grad_accum']}, "
              f"checkpointing {pick['grad_ckpt']} | {pick['s_per_step']:.3f} s/스텝 x {n}스텝 = 예상 Stage 1 {out['est_stage1_h']:.2f}시간 "
              f"(stage1_frac {CFG['stage1_frac']}이면 {est['stage1_h']:.2f}시간) + Stage 2 {est['stage2_runs']}번 x {est['stage2_steps']}스텝 "
              f"{est['stage2_h']:.2f}시간 + 예측 {est['predict_rows']:,}행 {est['predict_h']:.2f}시간 ({est['infer_rows_per_s']:.1f}행/초, {est['infer_src']}) "
              f"= 전체 {est['total_h']:.2f}시간 (x 실측 비 {CFG.get('h5_speed_ratio', 1.0)} = {out['est_total_h_x_ratio']:.2f}시간) | 40시간 규칙 {CFG.get('h5_budget_rule')} "
              f"stage1_frac {CFG['stage1_frac']} | Stage 1 시간 예산 {CFG['stage1_budget_h']}시간 | T7 메모리 상한 설정 {t7['cap_set']}, 고른 후보 최대 메모리 {pick['peak_gib']:.2f}GiB "
              f"(≤ {PROBE_MAX_GIB}) -> {all(t7.values())} | 탐침 {out['minutes']:.1f}분", flush=True)
    else:
        print(f"[probe] 멈춤: {reason}. Stage 1을 시작하지 않습니다.", flush=True)
    json.dump(out, open(WORK_DIR / PROBE_FILE, "w"), ensure_ascii=False, indent=1)
    print("[probe] 저장:", WORK_DIR / PROBE_FILE)
    return pick


def apply_probe(path, model):
    """탐침이 고른 설정(probe.json)을 그대로 씁니다(이어 하기, Stage 2). 파일이 없거나 고른 것이 없으면 False."""
    if path is None:
        print("probe.json이 없습니다. 배치 설정은 CFG 그대로입니다.")
        return False
    d = json.load(open(path))
    if not d.get("chosen"):
        print(f"{path}: 탐침이 고른 설정이 없습니다({d.get('reason')}).")
        return False
    CFG.update(batch_size=d["batch_size"], grad_accum=d["grad_accum"])
    if d.get("stage1_budget_h") is not None and CFG["stage1_budget_h"] is None:  # H3 main: 첫 실행이 정한 Stage 1 예산
        CFG["stage1_budget_h"] = d["stage1_budget_h"]
    if d.get("stage1_frac") is not None:  # H5: 첫 실행의 40시간 규칙이 정한 frac을 이어 하기에도 씀 (설계 5장 (b))
        CFG["stage1_frac"] = d["stage1_frac"]
        CFG["h5_budget_rule"] = d.get("h5_budget_rule")
    set_grad_ckpt(model, d["lora_grad_ckpt"])
    print(f"탐침 결과를 씁니다({path}): {d['chosen']} 마이크로 배치 {d['batch_size']} x 누적 {d['grad_accum']}, "
          f"checkpointing {d['lora_grad_ckpt']} | stage1_frac {CFG['stage1_frac']} (40시간 규칙 {CFG.get('h5_budget_rule')}) | "
          f"Stage 1 시간 예산 {CFG['stage1_budget_h']}시간", flush=True)
    return True


def stage1_val_points():
    """곡선 점 (이어 하기로 같은 스텝이 두 번 적혔으면 마지막 것)."""
    p = WORK_DIR / STAGE1_VAL_FILE
    pts = {}
    for l in (open(p) if p.exists() else []):
        d = json.loads(l)
        pts[(d["n_steps"], d["step"])] = d
    return [pts[k] for k in sorted(pts)]


V18_H5_PTS = {}  # V18H3: H5 곡선 점 (점 번호 -> dict)


def v18_h5_path(name):
    return ROOT / CFG["v18_h5_dir"] / name


def v18_h5_points():
    """V18H3: H5 곡선 점 {점 번호: dict} (같은 n_steps에서 마지막 기록). H5가 끝나지 않았으면 100% 점이 없음."""
    p = v18_h5_path(CFG["v18_h5_val_file"])
    pts = {}
    for l in (open(p) if p.exists() else []):
        d = json.loads(l)
        pts[(d["n_steps"], d["step"])] = d
    out = {}
    for d in [pts[k] for k in sorted(pts)]:
        out[int(d["point"])] = d
    return out


def v18_h5_end():
    """V18H3: H5 Stage 1 끝(100% 점) 검증 손실·BA. 없으면 AssertionError (H5가 끝나기 전에 시작하지 않음)."""
    e = [d for d in v18_h5_points().values() if d["step"] == d["n_steps"]]
    assert e, f"V18H3: H5 곡선 {v18_h5_path(CFG['v18_h5_val_file'])}에 100% 점이 없습니다(H5 Stage 1이 끝나지 않음)."
    return e[-1]


def v18_budget(pick, n_rows):
    """V18H3 시간 규칙 (design.md 4장): 예상 합계(H5 탐침 s/스텝) x 실측 비 r <= 35시간이면 frac 1.0 (a), 넘으면 0.75로 다시 셈 (b), 그래도 넘으면 None (c).
    Stage 1 시간 예산 = 35 - (탐침 기준 Stage 2·예측 추정 + 0.5)시간 (H5 5장 (d) 식)."""
    r_ = CFG["h5_speed_ratio"]
    e = time_estimate(pick, n_rows, frac=1.0)
    rule, frac = "(a)", 1.0
    msg = f"frac 1.0 예상 {e['total_h']:.2f}시간 x r {r_} = {e['total_h'] * r_:.2f}시간"
    if e["total_h"] * r_ > CFG["main_budget_h"]:
        rule, frac = "(b)", CFG["h5_frac_fallback"]
        e = time_estimate(pick, n_rows, frac=frac)
        msg += f" > {CFG['main_budget_h']} -> frac {frac} 예상 {e['total_h']:.2f} x r = {e['total_h'] * r_:.2f}시간"
        if e["total_h"] * r_ > CFG["main_budget_h"]:
            return None, "(c)", msg + f" > {CFG['main_budget_h']} (c) 시작 안 함", e
    return dict(stage1_frac=frac, stage1_budget_h=round(CFG["main_budget_h"] - (e["stage2_h"] + e["predict_h"] + 0.5), 3)), rule, msg, e


def v18_copy_probe_and_budget(n_rows):
    """V18H3: H5 probe.json(md5 대조)을 작업 폴더로 복사하고, 시간 규칙의 stage1_frac·Stage 1 예산·규칙을 그 사본에 적음(원본은 그대로).
    이어 하기는 이 사본을 apply_probe로 읽으므로 같은 frac·예산을 씀."""
    src = v18_h5_path(CFG["v18_probe_file"])
    m = md5_file(src)
    assert CFG.get("v18_probe_md5") in (None, m), f"V18H3: {src} md5 {m} != {CFG['v18_probe_md5']}"
    d = json.load(open(src))
    assert d.get("chosen"), f"V18H3: {src}에 고른 설정이 없습니다."
    pick = dict(name=d["chosen"], batch_size=d["batch_size"], grad_accum=d["grad_accum"], s_per_step=d["s_per_step"])
    res, rule, msg, e = v18_budget(pick, n_rows)
    d.update(v18_src=str(src), v18_src_md5=m, v18_rule=rule, v18_msg=msg, v18_estimate=e, h5_speed_ratio=CFG["h5_speed_ratio"],
             main_budget_h=CFG["main_budget_h"], h5_budget_rule=f"V18H3 {rule}")
    if res is None:
        d.update(chosen=None, reason=f"V18H3 시간 규칙 {msg}")
    else:
        d.update(res)
    json.dump(d, open(WORK_DIR / PROBE_FILE, "w"), ensure_ascii=False, indent=1)
    CHECKS["V18_budget"] = dict(rule=rule, msg=msg, ok=res is not None, **(res or {}))
    print(f"V18H3 BUDGET {rule} | 탐침 안 함: {src} (md5 {m}) {pick['name']} {pick['batch_size']} x {pick['grad_accum']}, {pick['s_per_step']:.4f} s/스텝 | "
          f"Stage 1 {e['stage1_steps_run']}스텝 {e['stage1_h']:.2f} + Stage 2 {e['stage2_h']:.2f} + 예측 {e['predict_rows']:,}행 {e['predict_h']:.2f} | {msg} | "
          + (f"stage1_frac {res['stage1_frac']}, Stage 1 시간 예산 {res['stage1_budget_h']}시간" if res else "시작 안 함")
          + f" | 사본 {WORK_DIR / PROBE_FILE}", flush=True)
    return res is not None


def v18_load_init(model, tok, device):
    """V18H3: H5 Stage 1 끝 가중치를 읽고(load_lora가 echo·구조·풀 모드·파라미터 수 확인) fold 0 540행으로 시작 점검(H5 100% 점과 ±tol)."""
    p = v18_h5_path(CFG["v18_init_file"])
    m = md5_file(p)
    assert CFG.get("v18_init_md5") in (None, m), f"V18H3: 시작 가중치 {p} md5 {m} != {CFG['v18_init_md5']}"
    load_lora(model, p)
    h5e = v18_h5_end()
    ex = CFG.get("v18_init_expect_override") or dict(loss=h5e["val_loss"], ba=h5e["val_ba"])
    vi = cv_folds[0][1]
    t = time.time()
    lg = predict_logits(model, tok, device, train.text.values[vi], tag="v18_init")
    loss = F.cross_entropy(torch.from_numpy(lg).float(), torch.from_numpy(y[vi]).long()).item()
    ba = balanced_accuracy_score(y[vi], lg.argmax(1))
    tol = CFG["v18_init_tol"]
    ok = abs(loss - ex["loss"]) <= tol and abs(ba - ex["ba"]) <= tol
    print(f"V18H3 시작 가중치 {p} (md5 {m}): fold 0 {len(vi)}행 검증 손실 {loss:.4f} | BA {ba:.4f} | 기대(H5 100% 점) 손실 {ex['loss']:.4f} / BA {ex['ba']:.4f} "
          f"± {tol} -> {ok} | {(time.time() - t) / 60:.1f}분 | {elapsed()}", flush=True)
    CHECKS["V18_init"] = dict(path=str(p), md5=m, loss=float(loss), ba=float(ba), expect=ex, tol=tol, ok=bool(ok))
    if not ok:
        save_gpu_json()
    assert ok, f"V18H3 시작 점검 실패: 손실 {loss:.4f} BA {ba:.4f}, 기대 {ex} ± {tol}"


def run_stage1(model, tok, device, lora_pool, lora_w):
    """(이어 하기면 저장된 탐침 결과, 아니면 탐침) → Stage 1 → 끝까지 돌았을 때만 Stage 1 가중치 저장. 끝까지 돌면 True."""
    texts, labels = lora_pool.text.tolist(), lora_pool.model.map(L2I).values
    if (WORK_DIR / STAGE1_CKPT).exists():
        assert apply_probe(find_saved(PROBE_FILE), model), "이어 하기에는 첫 실행의 probe.json이 필요합니다(같은 배치 설정)."
    elif CFG["lora_mem_probe"]:
        if mem_probe(model, tok, device, texts, labels, lora_w) is None:
            print("STAGE1 시작 안 함: 탐침 멈춤 규칙(설계 3장 / 5장 (c))", flush=True)  # H5
            return False
    else:  # V18H3: 탐침 안 함. H5 probe.json을 복사하고 35시간 규칙으로 stage1_frac·Stage 1 예산을 다시 적음 (design.md 4장)
        if not v18_copy_probe_and_budget(len(texts)):
            print("STAGE1 시작 안 함: V18H3 시간 규칙 (c) (design.md 4장)", flush=True)
            return False
        assert apply_probe(find_saved(PROBE_FILE), model), "V18H3: 복사한 probe.json에 고른 설정이 없습니다."
    V18_H5_PTS.update(v18_h5_points())  # V18H3: 곡선 줄의 H5 같은 점 값
    if not (WORK_DIR / STAGE1_CKPT).exists():  # V18H3: 첫 실행(체크포인트 없음)에서만 시작 가중치를 읽고 점검
        v18_load_init(model, tok, device)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    val_idx = cv_folds[0][1]

    def stage1_val(step, n_steps):  # H3: Stage 1 스텝의 12.5%마다 train fold 0(Stage 1에 쓰지 않은 지문) 검증 손실·BA
        t = time.time()
        peak = torch.cuda.max_memory_allocated() if device.type == "cuda" else None
        if peak is not None:
            PEAKS.append(peak)
        bad0 = BAD_LOGITS.get("stage1_val", 0)
        logits = predict_logits(model, tok, device, train.text.values[val_idx], tag="stage1_val")
        bad_rows = BAD_LOGITS.get("stage1_val", 0) - bad0  # H5 R1 (a): 이 점의 검증 로짓 NaN·inf 행 (0으로 바꾸기 전 개수)
        loss = F.cross_entropy(torch.from_numpy(logits).float(), torch.from_numpy(y[val_idx]).long()).item()
        ba = balanced_accuracy_score(y[val_idx], logits.argmax(1))
        P_ = CFG["lora_stage1_eval_points"]
        pts_steps = [math.ceil(n_steps * j_ / P_) for j_ in range(1, P_ + 1)]
        j = pts_steps.index(step) + 1  # H5: 곡선 점 번호 1~8
        fv = CFG["h5_fake_val_loss"]  # H5: CPU 점검 전용 (가짜 검증 손실)
        if fv is not None and str(j) in fv:
            loss = float(fv[str(j)])
        iv = V18_IV["sum"] / V18_IV["n"] if V18_IV["n"] else None  # V18H3: 앞 점 뒤 학습 손실 평균 (이어 하기면 체크포인트에서 이어 받은 합)
        ftv = CFG["v18_fake_train_iv"]  # V18H3: CPU 점검 전용
        if ftv is not None and str(j) in ftv:
            iv = float(ftv[str(j)])
        iv_n, ema = V18_IV["n"], V18_IV.get("ema")
        V18_IV.update(sum=0.0, n=0)
        print(f"[stage1-val] {step}/{n_steps} ({step / n_steps:.0%}) | fold 0 검증 손실 {loss:.4f} | BA {ba:.4f} | "
              f"{(time.time() - t) / 60:.1f}분 걸림 | {elapsed()}", flush=True)
        with open(WORK_DIR / STAGE1_VAL_FILE, "a") as f:
            f.write(json.dumps(dict(step=step, n_steps=n_steps, point=j, frac_point=round(step / n_steps, 4), val_loss=loss, val_ba=ba, n_rows=len(val_idx),
                                    train_iv_mean=iv, train_iv_n=iv_n, train_ema=ema,  # V18H3
                                    bad_logit_rows=bad_rows, minutes=round((time.time() - T0) / 60, 2), eval_sec=round(time.time() - t, 1))) + "\n")
        if j == P_:  # H5: 마지막 점 = Stage 1 끝 스텝 -> Stage-1만 fold 0 로짓 저장 (설계 10장)
            np.savez(WORK_DIR / S1_LOGITS_FILE, S1=logits.astype(np.float32), rows=val_idx, y=y[val_idx],
                     ids=train.id.astype(str).values[val_idx].astype("U"), labels=np.array(LABELS, dtype="U"), step=step, n_steps=n_steps)
            RUN_STATS.setdefault("ba", {})["S1"] = ba
        # V18H3 (design.md 5장): (a) 손실 NaN·inf 또는 로짓 NaN·inf 행 (모든 점), (b) 검증 손실 두 점 연속 오름이고 학습 손실 구간 평균도
        # 점 k-2보다 오름 (점 v18_div_min_j = 4(50%)부터; 그 전은 기록만, R17). H5의 (c)(50% > 25%)는 뺌. R1′은 기록만(v18_r1p_stop False).
        hist = [d for d in stage1_val_points() if d["n_steps"] == n_steps and d["step"] <= step]
        ls = [d["val_loss"] for d in hist]
        tis = [d.get("train_iv_mean") for d in hist]
        why, note = None, []
        if not math.isfinite(loss) or bad_rows > 0:
            why = f"(a) 검증 손실 {loss} / 검증 로짓 NaN·inf 행 {bad_rows}개"
        elif len(ls) >= 3 and all(map(math.isfinite, ls[-3:])) and ls[-3] < ls[-2] < ls[-1]:
            w_ = f"검증 손실 두 점 연속 오름 {ls[-3]:.4f} < {ls[-2]:.4f} < {ls[-1]:.4f}"
            tr_up = tis[-1] is not None and tis[-3] is not None and tis[-1] > tis[-3]
            w_ += f", 학습 손실 구간 평균 {tis[-3]} -> {tis[-1]} 오름 {tr_up}"
            if j < CFG["v18_div_min_j"]:
                note.append(f"{w_} (점 {j} < {CFG['v18_div_min_j']}, 50% 전은 기록만 R17)")
            elif not tr_up:
                note.append(f"{w_} (학습 손실은 오르지 않음, 기록만)")
            else:
                why = f"(b) {w_}"
        r1p = None
        if j == 4:  # R1′ 값 (기록만, design.md 5장 4)
            b1 = [d["val_ba"] for d in hist if d["step"] == pts_steps[0]]
            if b1:
                r1p = dict(ba4=ba, ba1=b1[-1], gain=ba - b1[-1], exit=bool(ba < b1[-1] + 0.04))
                note.append(f"R1′ 50% BA {ba:.4f} - 12.5% BA {b1[-1]:.4f} = {ba - b1[-1]:+.4f} (< +0.04 출구 {r1p['exit']}, "
                            f"{'멈춤 규칙' if CFG['v18_r1p_stop'] else '기록만'})")
                if CFG["v18_r1p_stop"] and r1p["exit"] and why is None:
                    why = "R1′ 50% BA < 12.5% BA + 0.04"
        h5p = V18_H5_PTS.get(j)
        h5s = f"H5 같은 점 손실 {h5p['val_loss']:.4f} / BA {h5p['val_ba']:.4f}" if h5p else "H5 같은 점 없음"
        print(f"[V18H3 곡선] 점 {j}/{P_} 스텝 {step}/{n_steps} ({step / n_steps:.1%}) | 검증 손실 {loss:.4f} | BA {ba:.4f} | {h5s} | "
              f"학습 손실 구간 평균 {iv if iv is None else round(iv, 4)} ({iv_n}개) · EMA {ema if ema is None else round(ema, 4)} | "
              f"멈춤 규칙: {'계속' if why is None else '멈춤 (' + why + ')'}" + (f" | 기록: {'; '.join(note)}" if note else ""), flush=True)
        RUN_STATS.setdefault("r1", {})[str(j)] = dict(step=step, val_loss=loss, val_ba=ba, bad_rows=bad_rows, stop=why, train_iv_mean=iv, note=note, r1p=r1p)
        if peak is not None:  # 예측 메모리는 학습 최대 메모리 기록에 넣지 않음
            torch.cuda.reset_peak_memory_stats()
        if why is not None:  # 이 점 뒤의 체크포인트 저장보다 먼저 끝냄 (멈춘 자리는 체크포인트에 쓰지 않음)
            diverge_stop(why, step=step, n_steps=n_steps, point=j)

    done = train_stage(model, tok, device, texts, labels, CFG["stage1_epochs"], CFG["stage1_lr"], CFG["stage1_budget_h"], "stage1",
                       weights=lora_w, ckpt_path=WORK_DIR / STAGE1_CKPT, eval_fn=stage1_val, frac=CFG["stage1_frac"],
                       warmup_frac=CFG["stage1_warmup_frac"])  # H5: warmup 10%
    if not done:
        print(f"STAGE1 미완료: 시간 예산 {CFG['stage1_budget_h']}시간에 닿았습니다. 체크포인트 {WORK_DIR / STAGE1_CKPT}만 남기고 "
              f"Stage 1 가중치 파일은 쓰지 않습니다. 미결(예산 부족), 판정하지 않음(설계 5장 (d)).", flush=True)  # H5
        return False
    st = RUN_STATS["stage1"]
    exp_full = stage1_n_steps(len(texts), CFG["batch_size"], CFG["grad_accum"])
    exp = exp_full if CFG["stage1_frac"] >= 1 else max(1, math.ceil(CFG["stage1_frac"] * exp_full))  # H3: stage1_frac
    t4 = dict(steps=st["step"] == st["n_steps"] == exp, skipped_lt_1pct=st["skipped"] < CFG["stage1_skip_max"] * st["n_micro"], done=st["done"],
              warmup_10pct=st["warmup"] == max(1, int(exp * CFG["stage1_warmup_frac"])))  # H5: warmup = int(n_steps x 0.10)
    if CFG["h5_smoke_limit"] is None and CFG["stage1_frac"] >= 1:
        t4["steps_near_ceil_n_8"] = abs(exp - math.ceil(len(texts) / 8)) <= 1
    print(f"T4 Stage 1 스텝 {st['step']}/{st['n_steps']} (식 ⌈⌈{len(texts):,}/{CFG['batch_size']}⌉/{CFG['grad_accum']}⌉ = {exp_full}"
          + (f", stage1_frac {CFG['stage1_frac']} -> ⌈{CFG['stage1_frac']} x {exp_full}⌉ = {exp}" if CFG["stage1_frac"] < 1 else "") + ", "
          f"⌈{len(texts):,}/8⌉ = {math.ceil(len(texts) / 8)}) | warmup {st['warmup']} (= int({exp} x {CFG['stage1_warmup_frac']})) | 연속 비정상 최대 {st.get('bad_consec_max')} | 비정상 손실로 건너뜀 {st['skipped']}/{st['n_micro']} "
          f"({st['skipped'] / max(1, st['n_micro']):.4%}, 기준 < {CFG['stage1_skip_max']:.0%}) | 예산 미완료 없음 | GPU 최대 {st['gpu_peak_gib']}GiB "
          f"-> {all(t4.values())}", flush=True)
    CHECKS.setdefault("T4", {})["stage1"] = dict(t4, ok=all(t4.values()))
    assert all(t4.values()), f"T4 실패: {t4}"
    torch.save({"state": trainable_state(model), "cfg": CFG, "labels": LABELS}, WORK_DIR / STAGE1_FILE)
    # H3m(설계 10.2): 체크포인트는 지우지 않음. 이어 하기는 stage1_source()가 Stage 1 가중치 파일을 먼저 읽으므로 Stage 1을 다시 돌리지 않음
    print(f"Stage 1 가중치 저장: {WORK_DIR / STAGE1_FILE} | Stage 1 체크포인트를 남김(판정 입력 뒤 삭제, 설계 10장): {WORK_DIR / STAGE1_CKPT} "
          f"(있음 {(WORK_DIR / STAGE1_CKPT).exists()})", flush=True)
    return True


def save_gpu_json(extra=None):
    info = dict(stage=ARGS.stage, cfg=CFG, checks=CHECKS, run=RUN_STATS, tok=TOK_STATS, bad_logits=BAD_LOGITS,
                probe=json.load(open(WORK_DIR / PROBE_FILE)) if (WORK_DIR / PROBE_FILE).exists() else None,
                stage1_curve=stage1_val_points(), total_min=round((time.time() - T0) / 60, 2), peak_rss_gb=peak_rss_gb(),
                versions=VERSIONS, gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
                base=os.environ["NTL_BASE_MODEL"])
    if extra:
        info.update(extra)
    tmp = GPU_JSON.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(info, ensure_ascii=False, indent=1, default=str))
    os.replace(tmp, GPU_JSON)


def check_t8(arrays):
    bad = {k: int((~np.isfinite(v)).sum()) for k, v in arrays.items()}
    rep_ = {k: v for k, v in BAD_LOGITS.items() if k != "stage1_val"}  # Stage 1 곡선 예측은 기록만
    ok = all(v == 0 for v in bad.values()) and all(v == 0 for v in rep_.values())
    print(f"T8 로짓 NaN/inf 개수 {bad} | 예측 중 0으로 바꾼 행 {rep_} (Stage 1 곡선 {BAD_LOGITS.get('stage1_val', 0)}, 기록만) -> {ok}", flush=True)
    CHECKS["T8"] = dict(nonfinite=bad, replaced=dict(BAD_LOGITS), ok=ok)
    assert ok, f"T8 실패: {bad} {rep_}"


def merge_pieces(seed):
    """H3 main: fold 0~4 조각(시드 seed)을 합쳐 v9 OOF와 같은 키로. test = fold 모델 5개 평균."""
    oof = np.full((len(train), K), np.nan, dtype=np.float32)
    fold_of = np.full(len(train), -1, dtype=int)
    tests = {}
    for k in range(CFG["n_folds"]):
        _, b = cv_folds[k]
        z = np.load(WORK_DIR / piece_file(k, seed))
        assert int(z["fold"]) == k and (z["idx"] == b).all() and int(z["seed"]) == seed, f"조각 {k}의 행이 fold {k}와 다릅니다."
        assert (z["ids"] == train.id.astype(str).values[b]).all() and (z["y"] == y[b]).all()
        assert (fold_of[b] == -1).all()
        oof[b], fold_of[b] = z["oof"], k
        assert "test" in z.files and (z["test_ids"] == test.id.astype(str).values).all(), f"조각 {k}에 test 로짓이 없습니다."
        tests[k] = z["test"]
    assert (fold_of >= 0).all() and np.isfinite(oof).all() and (fold_of == FOLD_OF).all()
    return oof, fold_of, tests


# ==== 셀 19 ====
if GPU_JSON.exists():  # 이어 하기면 앞 실행의 T 점검·단계 기록을 이어 받음 (이번 실행 값이 덮어씀)
    _prev = json.loads(GPU_JSON.read_text())
    CHECKS.update(_prev.get("checks", {}))
    RUN_STATS.update(_prev.get("run", {}))
    TOK_STATS.update(_prev.get("tok", {}))
    RUN_STATS.setdefault("resumes", []).append(time.strftime("%F %T"))  # H3: 이어 한 시각
    print(f"앞 실행 기록을 이어 받음: {GPU_JSON} (점검 {sorted(CHECKS)}, 단계 {sorted(RUN_STATS)}) | 이어 한 시각 {time.strftime('%F %T')}", flush=True)
import transformers  # noqa: E402
VERSIONS = dict(torch=torch.__version__, transformers=transformers.__version__, numpy=np.__version__, pandas=pd.__version__)
try:
    import bitsandbytes, accelerate  # noqa: E401
    VERSIONS.update(bitsandbytes=bitsandbytes.__version__, accelerate=accelerate.__version__)
except ImportError:
    pass
base_dir = find_base_model()
device = pick_device()
run_lora = CFG["use_lora"] and base_dir is not None and (device.type == "cuda" or CFG["force_lora"])
print(f"device={device}, base={base_dir}, LoRA 실행={run_lora} | 버전 {VERSIONS}")
assert run_lora, "GPU 또는 백본(NTL_BASE_MODEL)이 없습니다."
if device.type == "cuda":  # T7: WSL은 GPU 메모리를 넘으면 시스템 메모리로 넘쳐 느려지므로 상한을 걸어 진짜 OOM이 나게 함
    total = torch.cuda.get_device_properties(0).total_memory
    torch.cuda.set_per_process_memory_fraction(CFG["gpu_mem_cap_gib"] * 2**30 / total, 0)
    free0, _ = torch.cuda.mem_get_info()
    print(f"T7 GPU {torch.cuda.get_device_name(0)} 전체 {total / 2**30:.2f}GiB, 빈 {free0 / 2**30:.2f}GiB, 메모리 상한 {CFG['gpu_mem_cap_gib']}GiB 설정 "
          f"(fraction {CFG['gpu_mem_cap_gib'] * 2**30 / total:.4f})", flush=True)
    CHECKS["T7"] = dict(CHECKS.get("T7", {}), cap_set=True, cap_gib=CFG["gpu_mem_cap_gib"], total_gib=round(total / 2**30, 2), free_gib=round(free0 / 2**30, 2))

model, tok = build_classifier(base_dir, device)
_sep_len = len(tok(CFG["echo_sep"], add_special_tokens=False)["input_ids"]) if CFG["echo_input"] else 0
_ids, _st = tokenize_all(tok, train.text.values, tag="train")
t5 = dict(train_trunc0=TOK_STATS["train"]["truncated"] == 0, prefix_first=TOK_STATS["train"]["bos_first"],
          pool_mask_ok=pool_mask_check(_ids, _st, sep_len=_sep_len))
print(f"T5 train {len(train):,}행: {'사본당 383' if CFG['echo_input'] else '접두 포함 ' + str(CFG['max_len'])}토큰 넘어 잘린 지문 "
      f"{TOK_STATS['train']['truncated']}개 | 첫 토큰 {CFG['bos_id']} {t5['prefix_first']} | "
      f"풀링 마스크에 접두·패딩 없음{', 두 번째 사본만' if CFG['echo_input'] else ', 지문 토큰 전체'} {t5['pool_mask_ok']} | "
      f"지문 안 {CFG['bos_id']} {TOK_STATS['train']['prefix_inside_tokens']}개 ({TOK_STATS['train']['prefix_inside_rows']}행) · "
      f"{CFG['pad_id']} {TOK_STATS['train']['pad_inside_tokens']}개 ({TOK_STATS['train']['pad_inside_rows']}행) (기록만) | "
      f"\"\\n\\n\" 구분 토큰 id {TOK_STATS['train']['sep']} (기록) -> {all(t5.values())}", flush=True)  # H5: 128001·구분 id
CHECKS["T5"] = dict(t5, prefix_inside_train=TOK_STATS["train"]["prefix_inside_tokens"], pad_inside_train=TOK_STATS["train"]["pad_inside_tokens"],
                    sep_ids=TOK_STATS["train"]["sep"], ok=all(t5.values()))  # H5
assert all(t5.values()), f"T5 실패: {t5}"
del _ids, _st

stage1_saved = stage1_source()
lora_stage_ok = True  # Stage 1이 끝나지 않았거나(예산) 탐침이 멈추면 False
if stage1_saved is not None:
    print("저장된 Stage 1 가중치를 사용합니다:", stage1_saved)
    load_lora(model, stage1_saved)
    assert apply_probe(probe_source(), model), "탐침이 고른 설정(probe.json)이 없습니다."
else:
    lora_pool, lora_w = lora_stage1_pool()
    lp_ids, _ = tokenize_all(tok, lora_pool.text.values, tag="stage1_data")  # T5 Stage 1 데이터 잘림 (기록만)
    CHECKS["T5"]["stage1_truncated"] = TOK_STATS["stage1_data"]["truncated"]
    CHECKS["T5"]["stage1_prefix_first"] = TOK_STATS["stage1_data"]["bos_first"]
    CHECKS["T5"]["stage1_prefix_inside"] = TOK_STATS["stage1_data"]["prefix_inside_tokens"]
    CHECKS["T5"]["stage1_pad_inside"] = TOK_STATS["stage1_data"]["pad_inside_tokens"]  # H5
    print(f"T5 Stage 1 데이터 {len(lora_pool):,}행: 잘린 지문 {TOK_STATS['stage1_data']['truncated']}개 (기록만) | "
          f"첫 토큰 {CFG['bos_id']} {TOK_STATS['stage1_data']['bos_first']} | 지문 안 {CFG['bos_id']} {TOK_STATS['stage1_data']['prefix_inside_tokens']}개 · "
          f"{CFG['pad_id']} {TOK_STATS['stage1_data']['pad_inside_tokens']}개 (기록만)", flush=True)
    del lp_ids
    save_gpu_json()
    lora_stage_ok = run_stage1(model, tok, device, lora_pool, lora_w)  # 탐침 → Stage 1 → 다 돌았을 때만 저장
    del lora_pool, lora_w
    gc.collect()
save_gpu_json()
if not lora_stage_ok:
    print(f"{FAIL_MARK} LoRA 학습을 마치지 못했습니다(STAGE1 미완료 또는 탐침 멈춤). | {elapsed()}", flush=True)
    sys.exit(1)
if CFG["v18_end_check"]:  # V18H3 실패 기준 (design.md 5장 3): 이 실행 곡선의 100% 점 vs H5 100% 점 (이어 하기에서도 다시 봄)
    _h5e = v18_h5_end()
    _p = [d_ for d_ in stage1_val_points() if d_["step"] == d_["n_steps"]]
    _l = _p[-1]["val_loss"] if _p else None
    _ok = _l is not None and math.isfinite(_l) and _l <= _h5e["val_loss"]
    print(f"V18H3 Stage 1 끝 점검: fold 0 검증 손실 {_l} (BA {_p[-1]['val_ba'] if _p else None}) vs H5 끝 {_h5e['val_loss']:.4f} (BA {_h5e['val_ba']:.4f}) "
          f"-> {'Stage 2로 계속' if _ok else '멈춤'}", flush=True)
    CHECKS["V18_end"] = dict(val_loss=_l, h5_val_loss=_h5e["val_loss"], h5_val_ba=_h5e["val_ba"], ba=_p[-1]["val_ba"] if _p else None, ok=bool(_ok))
    if not _ok:
        save_gpu_json()
        print(f"{END_STOP_MARK} Stage 1 끝 fold 0 검증 손실 {_l} > H5 끝 {_h5e['val_loss']:.4f}: Stage 2를 하지 않습니다(design.md 5장 3, "
              f"Stage 1 가중치는 남김) | 종료 코드 {DIVERGE_RC} | {elapsed()}", flush=True)
        sys.exit(DIVERGE_RC)
if device.type == "cuda":
    torch.cuda.empty_cache()
pool = None  # 풀 메모리 풀기
TOK_CACHE.clear()
gc.collect()
stage1_state = {k: v.clone() for k, v in trainable_state(model).items()}
f0 = cv_folds[0][1]
curve = stage1_val_points()
print("Stage 1 곡선 (fold 0 540행): " + " | ".join(f"{d['frac_point']:.1%} BA {d['val_ba']:.4f} 손실 {d['val_loss']:.4f}" for d in curve), flush=True)

if True:  # H5: main만 (P0 경로 뺌)
    if "S1" in RUN_STATS.get("ba", {}):  # H5: Stage-1만 fold 0 (곡선 마지막 점)
        print(f"Stage-1만 fold 0 단독 BA {RUN_STATS['ba']['S1']:.4f} (곡선 마지막 점, {WORK_DIR / S1_LOGITS_FILE} 있음 "
              f"{(WORK_DIR / S1_LOGITS_FILE).exists()}) | H5 {V18_H5_PTS.get(8, v18_h5_points().get(8, {})).get('val_ba')} | H3m 0.5630", flush=True)  # V18H3
    seed = CFG["lora_stage2_seeds"][0]
    for k in CFG["lora_fold_subset"]:
        stage2_fold(model, tok, device, k, seed, stage1_state, want_test=CFG["lora_test"] == "folds")
        save_gpu_json()
    oof, fold_of, piece_tests = merge_pieces(seed)
    test_m = np.mean([piece_tests[k] for k in range(CFG["n_folds"])], axis=0).astype(np.float32)
    print(f"테스트 로짓: fold 모델 {CFG['n_folds']}개 평균 (시드 {seed}), {test_m.shape}")
    check_t8(dict(oof=oof, test=test_m))
    np.savez(MAIN_OOF, oof=oof, test=test_m, y=y, fold=fold_of, ids=train.id.astype(str).values.astype("U"),
             test_ids=test.id.astype(str).values.astype("U"), labels=np.array(LABELS, dtype="U"))
    RUN_STATS.setdefault("ba", {})["oof"] = balanced_accuracy_score(y, oof.argmax(1))
    RUN_STATS["ba"]["oof_folds"] = [balanced_accuracy_score(y[b], oof[b].argmax(1)) for _, b in cv_folds]
    print(f"합친 OOF BA {RUN_STATS['ba']['oof']:.4f} | fold별 " + " ".join(f"{v:.4f}" for v in RUN_STATS["ba"]["oof_folds"])
          + f" | 저장: {MAIN_OOF} md5 {md5_file(MAIN_OOF)} | H3m 단독 OOF 0.6164, fold별 0.6093 0.6148 0.6407 0.6117 0.6056", flush=True)  # H5
    _h5o = ROOT / CFG["v18_h5_oof"]  # V18H3: H5 단독과 나란히 (읽기만)
    if _h5o.exists():
        _z5 = np.load(_h5o)
        _ok5 = bool((_z5["ids"] == train.id.astype(str).values).all())
        _b5 = balanced_accuracy_score(y, _z5["oof"].argmax(1)) if _ok5 else None
        RUN_STATS["ba"]["h5_oof"] = _b5
        RUN_STATS["ba"]["top1_diff_vs_h5"] = float((_z5["oof"].argmax(1) != oof.argmax(1)).mean()) if _ok5 else None
        print(f"V18H3 단독 OOF {RUN_STATS['ba']['oof']:.4f} vs H5 단독 {_b5} ({_h5o}) -> 차 "
              f"{None if _b5 is None else round(RUN_STATS['ba']['oof'] - _b5, 4)} | 1순위가 H5와 다른 비율 {RUN_STATS['ba']['top1_diff_vs_h5']} | "
              f"커널 문턱(design.md 5장 4): 단독 >= H5 단독 {None if _b5 is None else RUN_STATS['ba']['oof'] >= _b5}", flush=True)
    print(f"OOF fold = oof_v4 fold {bool((fold_of == FOLD_OF).all())}, ids = oof_v10 ids "
          f"{bool((train.id.astype(str).values == _v10['ids'].astype(str)).all())}, y = oof_v10 y {bool((y == _v10['y']).all())}, "
          f"labels = oof_v4 labels {list(_v4['labels']) == LABELS}", flush=True)

RUN_STATS["total_min"] = round((time.time() - T0) / 60, 2)
RUN_STATS["peak_rss_gb"] = peak_rss_gb()
save_gpu_json()
print(f"저장: {GPU_JSON} md5 {md5_file(GPU_JSON)}")
print("T 요약: " + " | ".join(f"{k} {v.get('ok', all(x.get('ok', True) for x in v.values() if isinstance(x, dict)))}"
                             for k, v in sorted(CHECKS.items()) if isinstance(v, dict)), flush=True)
del model
gc.collect()
print(f"{DONE_MARK} | {elapsed()}", flush=True)
