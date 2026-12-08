# v18-H9: make_v18h9_run.py가 v17-H1 실행 사본(md5 5139221fcc9449a5afb1a3c74b1f77f1)에서 만듦. V17H1 Stage 1 끝 가중치에서 이어 셋째 epoch, 같은 레시피. 직접 고치지 마세요.
# v17-H1: make_v17h1_run.py가 H11 실행 사본(md5 b50e700c87f06a29bde497f464ecc349)에서 만듦. H11 Stage 1 끝 가중치에서 이어 둘째 epoch, lr 5e-5·warmup 5%. 직접 고치지 마세요.
# H11 2판(학습 EMA 조건): make_h11_run.py가 H8b 실행 사본(md5 76c7cdf22010314fbd25359c717de80f)에서 만듦. 14B 앞 27층(L27A), 곡선은 기록만·발산 멈춤, 예산 9.0시간. 직접 고치지 마세요.
# H8b: make_h8b_run.py가 H8 실행 사본(md5 f2a4da4177f2e144846d6b16df537617)에서 만듦. Stage 1 lr 1e-4·warmup 10%. 직접 고치지 마세요.
# H8: 실험 v15-H8 Colab 실행 사본(Qwen3-14B-Base 앞 18층 bf16, 풀 전체). analysis_v15/H8_14b_bf16/make_h8_run.py가 H6c 실행 사본(md5 faf7c2fcccf6a8b21b4e0f50eaf618f6)에서 만듦. 직접 고치지 마세요.
# H6c: 실험 v15-H6c Colab 실행 사본. analysis_v15/H6c_colab/make_h6c_run.py가 pc_h6/train_h6.py(md5 7c8af11147252cca169f40826e4bffd7)에서 만듦. 직접 고치지 마세요.
# 실험 15-H6 학습 스크립트: Qwen3-14B-Base 앞 18층(L18A) nf4 LoRA 판독기 (이 PC RTX 3060).
# analysis_v15/H3_qwen8b_l24/train_h3.py(H3m에서 돈 코드, 커밋 087401f)를 복사해 백본만 14B로 바꿨습니다(H3 파일은 고치지 않음).
# "H6:" 표시가 이번에 바꾼 줄입니다(design.md 2.2절 표). "H3:" 표시는 H3에서 물려받은 설명입니다. CFG 키 이름(h3_*)은 그대로 둡니다.
#   H6: 구조는 L18A 하나(L24M 없음). P0도 L18A, Stage 2 시드 42 하나. 산출 out/v15/H6/, 파일 tag v15h6, 끝 표시 "== H6 ...".
#   H6: 14B 값: hidden 5,120, 원래 층 40, 남긴 층 18, LoRA 72개, 학습 파라미터 10,154,002, 남는 키 (40 − 18) x 11 + 1 = 243.
#   몸통: AutoModel(= Qwen3Model).from_pretrained(config.num_hidden_layers = keep, config.layer_types도 앞 keep개로 자름,
#         nf4 4비트 double quant, compute bf16, device_map {"": 0}, sdpa). trunk.norm = Identity. LoRA A·B는 base와 같은 장치에 fp32.
#   L24M: 앞 24층, 깊이 [2, 4, 6, 8, 12, 16, 20, 24], LoRA q·k·v·o·gate·up·down (168개), echo 없음,
#         접두 151643(<|endoftext|>) + 지문(접두 포함 최대 384토큰), 풀링은 접두 뒤 지문 토큰 전체.
#   L18A: 앞 18층, 깊이 [2, 4, 6, 9, 12, 15, 18], LoRA q·k·v·o (72개), echo: 접두 + 지문 + "\n\n" + 지문(사본당 383토큰), 두 번째 사본만 풀링.
#   pad 151643(오른쪽, attention_mask로 가림), bf16 autocast(GradScaler 없음), gradient checkpointing 켬.
#   탐침 후보 P1 2x4 / P2 4x2 / P3 8x1 / P4 1x8 (모두 checkpointing 켬), 동률 순서 P2 → P3 → P1 → P4.
#   p0  : 예산 A 표본 44,984행 Stage 1 (H6: 탐침 예상 > 9.0시간이면 멈춤, 예산 10.5시간) → Stage-1만 fold 0 → Stage 2 fold 0 시드 42 (H6 설계 4장).
#   main: 풀 전체 Stage 1(라벨 균형 가중치, 백본에서 새로 시작, stage1_frac로 앞 일부만 가능) → Stage 2 fold 0~4 시드 42 → oof.npz (H6 설계 6장, 승인 45시간).
#
# 사용 (저장소 루트에서, run_h3_gpu.sh가 nohup·로그를 맡음):
#   python -u analysis_v15/H6_qwen14b/train_h6.py --stage p0
#   python -u analysis_v15/H6_qwen14b/train_h6.py --stage main
# 같은 명령을 다시 돌리면 체크포인트·저장된 가중치에서 이어 합니다.
# 끝 표시 줄: "== H6 P0 GPU DONE ==", "== H6 MAIN GPU DONE ==", 실패 "== H6 FAIL ==" (종료 코드 1).
# 대회 지문 원문은 출력하지 않습니다.
import argparse
import os
import shutil
import sys
import traceback
from pathlib import Path

ROOT = Path(os.environ.get("H6C_ROOT") or Path(__file__).resolve().parents[2])  # H6c: VM은 /content/repo
HERE = Path(__file__).resolve().parent

ap = argparse.ArgumentParser()
ap.add_argument("--stage", choices=["p0", "main"], required=True)
ap.add_argument("--struct", choices=["L18A", "L27A"], default="L27A")  # H11: 기본 L27A  # H6: 구조는 L18A 하나 (P0·본 학습 같음)
ARGS = ap.parse_args()
assert ARGS.stage == "main", "H8은 --stage main만 씁니다(P0 없음, design.md 0장)."  # H8
DONE_MARK = "== H8 MAIN GPU DONE =="  # H8
FAIL_MARK = "== H8 FAIL =="  # H8


def _excepthook(tp, val, tb):
    """잡지 못한 예외는 Traceback을 찍고 실패 표시 줄을 남긴 뒤 종료 코드 1로 끝냅니다."""
    traceback.print_exception(tp, val, tb)
    print(f"{FAIL_MARK} {tp.__name__}: {val}", flush=True)
    sys.exit(1)


sys.excepthook = _excepthook

# H6: 구조 값 (design.md 2.2절 표). T2 기대값은 식으로: 층당 LoRA(q 163,840 + k 98,304 + v 98,304 + o 163,840 = 524,288) x 18층
#     + LayerNorm 10,240 x 깊이 7 + 머리 5,120 x 깊이 7 x 18 + 18 = 9,437,184 + 71,680 + 645,138 = 10,154,002
STRUCTS = {
    "L18A": dict(keep_layers=18, depths=[2, 4, 6, 9, 12, 15, 18], echo_input=True,
                 lora_targets=["q_proj", "k_proj", "v_proj", "o_proj"],
                 h3_expect=dict(model_type="qwen3", hidden_size=5120, num_hidden_layers=40, keep=18, n_linear4bit=0, n_lora=72,  # H8: 양자화 없음
                                n_trainable=10154002, missing=0, unexpected=22 * 11 + 1)),
    # H11 (design.md 10장): 층당 LoRA 524,288 x 27층 + LayerNorm 10,240 x 깊이 8 + 머리 5,120 x 8 x 18 + 18
    #     = 14,155,776 + 81,920 + 737,298 = 14,974,994, 남는 키 (40 - 27) x 11 + 1 = 144
    "L27A": dict(keep_layers=27, depths=[2, 4, 6, 8, 12, 16, 20, 27], echo_input=True,
                 lora_targets=["q_proj", "k_proj", "v_proj", "o_proj"],
                 h3_expect=dict(model_type="qwen3", hidden_size=5120, num_hidden_layers=40, keep=27, n_linear4bit=0, n_lora=108,
                                n_trainable=14974994, missing=0, unexpected=13 * 11 + 1)),
}
# 단계별 기본값 (NTL_CFG가 있으면 그 뒤에 덮어씀)
STAGE_CFG = {  # H6: P0는 예산 A 표본·fold 0 시드 42 하나, main은 풀 전체·fold 0~4 시드 42·test = fold 5개 평균
    "p0": dict(lora_stage2_seeds=[42], lora_fold_subset=[0], lora_test="none", lora_pool_mode="sample",
               stage1_budget_h=10.5, probe_max_stage1_h=9.0, h3_expect_stage1_rows=44984),
    "main": dict(lora_stage2_seeds=[42], lora_fold_subset=[0, 1, 2, 3, 4], lora_test="folds", lora_pool_mode="full",
                 stage1_budget_h=8.0, probe_max_stage1_h=None, h3_expect_stage1_rows=230950),  # v17-H1: 탐침을 안 하므로 Stage 1 예산을 직접 줌(H11 실측 7.07h x 1.13)
}[ARGS.stage]
os.environ.setdefault("NTL_INPUT", str(ROOT / "data"))
os.environ.setdefault("NTL_WORK", str(ROOT / "out/v18/H9/run_main"))  # v18-H9
os.environ.setdefault("NTL_BASE_MODEL", "/content/models/Qwen3-14B-Base")  # H6c: VM에서 받은 공식 원본 (revision 0b0bd373)
os.environ.setdefault("NTL_OUT", str(ROOT / "out/v18/H9"))  # v18-H9: h8_gpu_main.json, oof.npz, h8_fp16_check.npz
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
    struct=ARGS.struct,          # H6: L18A
    lora_r=16, lora_alpha=32, lora_dropout=0.05,
    head_lr_mult=5,              # 분류 헤드는 LoRA보다 빠르게 학습
    max_len=384, batch_size=8,   # H3: echo 없음이면 접두 포함 입력 길이(접두 + 지문 최대 383토큰), echo면 사본당 지문 383토큰
    grad_accum=1,                # 마이크로 배치 몇 개마다 가중치를 갱신할지 (실효 배치 = batch_size * grad_accum). 탐침이 정함
    predict_batch_size=16,       # 추론 배치 16
    bos_id=151643,               # H3: 접두 토큰 <|endoftext|> (Qwen3 config bos_token_id). 풀링에서 뺌
    pad_id=151643,               # H3: Qwen3 pad_token과 같음, 오른쪽 패딩, attention_mask로 가림
    echo_sep="\n\n",             # H3: L18A echo 구분 (v12-H6·v14-H6과 같음)
    lora_test="none",            # "none" = test 로짓 안 만듦(P0), "folds" = fold 모델 5개 평균
    lora_pool_mode="sample",     # "sample" = 라벨당 lora_pool_per_label개를 match_weight 비례로 추출(예산 A), "full" = 풀 전체(예산 B)
    lora_pool_per_label=2500,    # 약 45,000행
    lora_pool_balance=True,      # Stage 1 손실에 라벨 균형 가중치 (풀 행 수 / 라벨 수) / (그 라벨의 풀 행 수). 평균 1
    lora_drop_train_prompt_ids=True,  # 출처의 프롬프트 id가 train prompt_id와 같은 풀 행을 Stage 1에서 뺌
    stage1_epochs=1, stage1_lr=5e-5,  # v17-H1: 1e-4 -> 5e-5 (둘째 epoch, design.md 2장). H8b: 2e-4 -> 1e-4 (design.md 10장)
    h8b_stage1_warmup_frac=0.05,  # v17-H1: 10% -> 5%. H8b: Stage 1 warmup 5% -> 10% (Stage 2는 5% 그대로)
    stage1_budget_h=10.5,        # H6: p0 10.5시간. main은 None이면 45 - (탐침 기준 Stage 2·예측 추정 + 0.5)시간 (H6 설계 6.1-4(b))
    stage1_frac=1.0,             # H3: 6.1-4(a) 기본값용. 배치 순서(seed 42)의 앞 이 비율 갱신에서 Stage 1을 끝냄(cosine은 줄인 스텝 수로 다시 잡음)
    main_budget_h=9.0,           # v17-H1: GPU 한도 10시간 - VM 준비 몫 1.0시간(탐침 안 함이라 출력용). H11: GPU 합 10시간 - VM 준비 몫 1.0시간 (H11 design.md 10장). H8: GPU 합 20시간 - VM 준비 몫 1.5시간 (design.md 4장)
    h3_speed_ratio=1.10,         # H8: r 1.10 (H3m 1.0946, H6 PC 1.088에서 큰 쪽 올림, design.md 4장). 원래 주석: H3m(설계 10.1): main 40시간 점검에서 탐침 예상 합계에 곱하는 실측 비 r (P0 실측 ÷ P0 탐침). Stage 1 시간 예산(6.1-4(b))에는 안 씀
    probe_max_stage1_h=9.0,      # H6: p0 탐침 예상 Stage 1 > 9.0시간이면 멈춤. main은 None(대신 main_budget_h로 전체 예상을 봄)
    stage1_ckpt_min=30,          # 30분마다 체크포인트
    stage2_epochs=2, stage2_lr=5e-5, stage2_budget_h=1.5,
    lora_stage2_seed=42,         # Stage 2 배치 순서(seed + epoch)와 dropout 난수. 시드마다 바꿔 씀
    lora_stage2_seeds=[42],      # 이 실행에서 Stage 2를 돌릴 시드 (순서대로)
    lora_file_tag="v18h9",       # v18-H9: 모든 LoRA 파일 이름 ntl_lora_{tag}_*
    lora_grad_ckpt=True,         # gradient checkpointing 켬 (use_reentrant=False)
    lora_mem_probe=True,         # Stage 1 전에 마이크로 배치 설정 P1~P4를 재고 하나를 고름 (probe.json)
    lora_fold_subset=[0],        # Stage 2에서 학습할 fold
    lora_stage1_eval_points=8,   # H3: Stage 1 스텝의 12.5%마다 train fold 0으로 검증 손실·BA (8점)
    pool_path="data/open-pool/ntl_open_pool.parquet",  # data/ 아래에 같은 이름 파일이 둘이라 고정판을 직접 지정
    pool_md5="10d1c13b5a9f9a8c3c2cf64a1d4508b8",
    gpu_mem_cap_gib=None,        # H8: 상한 없음 (design.md 3.2절). 원래: set_per_process_memory_fraction 상한 (WSL에서 넘치면 느려지는 대신 OOM이 나게)
    stage1_skip_max=0.01,        # 4.1-4(c) / 6.1-4(c): 비정상 손실로 건너뛴 마이크로 배치가 Stage 1의 1%를 넘으면 멈춤
    quant_4bit=False,            # H8: bf16 가중치 그대로 (CPU 점검은 nn.Linear fp32)
    h3_expect_stage1_rows=44984,  # T3 (p0 예산 A 44,984, main 풀 전체는 설계 2.3절 행 수)
    h3_h6_rows="out/v12/H6/stage1/ntl_lora_v12h6_8b_stage1_rows.npz",  # H6 T3: 예산 A 표본 지문 md5 대조 (v12-H6 K1 8B 표본 = v14-H6·v15-H3 P0와 같은 파일)
    h6c_infer_rows_per_s=None,   # H6c: 시간 추정의 예측 행/초 (None이면 PC 코드 그대로)
    h6c_stop_margin_min=10,      # H6c: NTL_STOP_AT보다 이만큼 먼저 Stage 1을 체크포인트로 멈춤
    h6c_resume_check=None,       # H8: 처음부터 학습 (PC 체크포인트 안 씀)
    h8_frac_fallback=None,       # H11: 0.7로 줄이지 않음(학습 설정을 H8b와 같게), 넘으면 BUDGET STOP. H8: 예상이 main_budget_h를 넘으면 stage1_frac을 이 값으로 (design.md 4장, S1 기본값)
    h8_curve_stop=None,  # v17-H1: H3m 비교 곡선 점검 끔(R17, 이어 학습이라 기준이 다름). H8: 곡선 점 j의 H3m BA, 그보다 margin 넘게 낮으면 멈춤 (design.md 5장)
    h11_curve_record_only=['2', '4'],  # H11: H3m 대비 BA는 기록만 (멈추지 않음, design.md 10장 R1)
    h11_div_stop=True,           # H11: 발산 멈춤(검증 손실 NaN·inf, 두 점 연속 오름, 50% 손실 > 25% 손실)
    h11_smoke_fake_nan_j=None,   # CPU smoke 전용: 이 곡선 점을 NaN처럼 다룸
    h11_smoke_fake_val_loss=None,  # CPU smoke 전용: {점 j: 검증 손실} 덮어쓰기(발산 규칙 경로 점검)
    h11_div_need_train_rise=True,  # H11 2판: 발산 세 규칙 모두 같은 구간 학습 손실 EMA(구간 평균)도 올랐을 때만 멈춤, 아니면 기록만
    h11_train_ema_given=None,  # v17-H1: 처음부터 2판 코드라 곡선 파일에 학습 EMA가 다 적힘. H11 2판은 {'1': 2.3107, '2': 2.1423}: VM 1(1판 코드)이 곡선 파일에 안 적은 점 1·2의 학습 EMA 구간 평균 = main.log [stage1] 줄 577~3462(6개)·4039~6924(6개) 평균
    h11_smoke_fake_train_ema=None,  # CPU smoke 전용: {점 j: 학습 EMA 구간 평균} 덮어쓰기
    v17_init_path="out/v17/H1/run_main/ntl_lora_v17h1_stage1.pt",  # v18-H9: V17H1 Stage 1 끝(셋째 epoch 시작점). v17-H1: 시작 가중치(ROOT 기준). None이면 H11처럼 처음부터
    v17_init_md5="2870ce631362d9044d1a2746fd5719e4",  # v18-H9: V17H1 stage1.pt md5. v17-H1: H11 Stage 1 끝 가중치 md5 (None이면 안 봄, CPU smoke)
    v17_init_expect={"loss": 1.0191, "ba": 0.6222, "tol": 0.02},  # v18-H9: V17H1 100% 점. v17-H1: 시작 가중치의 fold 0 검증 손실·BA = H11 100% 점 (±tol 밖이면 멈춤, None이면 기록만)
    v17_probe_path="out/v17/H1/run_main/probe.json",  # v18-H9: V17H1 작업 폴더의 probe.json(= H11 것, md5 같음). v17-H1: 탐침 대신 이 probe.json을 작업 폴더로 복사해 씀(md5 아래). None이면 H11처럼 탐침
    v17_probe_md5="a6b4f076b4d1a776f3c314eb58e21993",
    v17_stage1_batch_seed=44,    # v18-H9: H11 42 + epoch 2. v17-H1: Stage 1 배치 순서 seed (H11 42 + epoch 1)
    v17_div_min_j=4,             # v17-H1(R17): '두 점 연속 오름' 발산 규칙은 점 4(50%)부터. NaN·inf는 모든 점
    v17_stage1_end_max_loss=1.0191,  # v18-H9 실패 기준: V17H1 끝 1.0191 (design.md 5장). v17-H1 실패 기준: Stage 1 끝 fold 0 검증 손실이 이보다 크면 Stage 2 안 함 (None이면 안 봄)
    v18_order_bs=8,              # v18-H9 L4 판: 순서 배치(실효 배치) 8행. 배치 순서·스텝 수를 GPU와 무관하게 고정(A100 8 x 1, L4 4 x 2). None이면 원래대로
    v18_l4={"cands": ["P2"], "max_gib": 21.0, "budget_mult": 1.2, "probe_file": "probe_l4.json", "predict_bs": 4},  # v18-H9: L4 VM이면 이 탐침(P2 = 4 x 2 checkpointing, 최대 21GiB 이하), 추론 배치 4(design 12.6: 16이면 학습 중 곡선 점 추론 OOM). None이면 안 씀
    v18_force_gpu=None,          # v18-H9: CPU smoke 전용 GPU 이름(예 "L4"). 본 실행 None = torch가 알려 주는 이름
    h8_rows_md5='58d29eeda2a767fca6fe003c90a3df50',  # H8: T3 Stage 1 행 md5 = H3m
    h8_probe_mem_frac=0.90,      # H8: 탐침 한도 = GPU 전체 메모리 x 이 값
    h8_fp16_check=True,          # H8: 끝에 fold 0 fp16 추론 점검 (design.md 6장)
   #  # H6c: design.md 4장 (이어 하기 점검, 체크포인트 스텝이 step일 때만)
    # CPU 점검(smoke_cpu.py) 전용. 실제 실행에서는 모두 None
    h3_smoke_limit=None,         # Stage 1 행 수와 Stage 2 학습 행 수를 이만큼으로 자름
    h3_fake_probe=None,          # {후보 이름: 가짜 최대 메모리 GiB}
    h3_fake_oom=None,            # [가짜 OOM 후보 이름]
    h3_fake_s_per_step=None,     # {후보 이름: 가짜 s/스텝}
    h3_smoke_stop_step=None,     # Stage 1을 이 스텝에서 예산 도달처럼 끊음 (체크포인트·이어 하기 점검)
)
CFG.update(STRUCTS[ARGS.struct])
CFG.update(STAGE_CFG)
CFG.update(json.loads(os.environ.get("NTL_CFG", "{}")))  # 로컬 점검용 덮어쓰기
H8 = dict(frac_auto=None, budget_stop=False)  # H8: 예산 자동 frac·멈춤 기록
H11_TRAIN_EMA = []  # H11 2판: Stage 1 (스텝, 학습 손실 EMA), log_every 스텝마다
np.random.seed(CFG["seed"])
print(f"== H8 시작 (v18-H9 셋째 epoch) (v17-H1: 시작 가중치 {CFG['v17_init_path']}, Stage 1 배치 seed {CFG['v17_stage1_batch_seed']}, Stage 1 끝 검증 손실 상한 {CFG['v17_stage1_end_max_loss']}) (H11: 14B 앞 {CFG['keep_layers']}층 깊이 {CFG['depths']}, 곡선은 기록만·발산 멈춤, 예산 {CFG['main_budget_h']}시간) (H8b: Stage 1 lr {CFG['stage1_lr']}, warmup {CFG['h8b_stage1_warmup_frac']:.0%}) (Colab 실행 사본, 백본 bf16, NTL_STOP_AT {os.environ.get('NTL_STOP_AT')}): stage {ARGS.stage} | 구조 {ARGS.struct} | 작업 폴더 {WORK_DIR} | 산출 폴더 {OUT_DIR} | 백본 {os.environ['NTL_BASE_MODEL']} | "
      f"tag {CFG['lora_file_tag']} | Stage 1 {CFG['lora_pool_mode']} (stage1_frac {CFG['stage1_frac']}) | Stage 2 시드 {CFG['lora_stage2_seeds']} | "
      f"fold {CFG['lora_fold_subset']} | lora_test {CFG['lora_test']} | {time.strftime('%F %T')}", flush=True)
print("CFG", json.dumps({k: v for k, v in CFG.items()}, ensure_ascii=False, default=str), flush=True)

LABELS = ["gpt-5.5", "gpt-5.6-luna", "gpt-5.6-sol", "gpt-5.6-terra", "gpt-6-astra",
          "gemini-3.1-pro-preview", "gemini-3.6-flash", "gemini-3.7-flash", "gemini-3.8-flash",
          "claude-fable-5", "claude-opus-4-6", "claude-opus-4-8", "claude-opus-5", "claude-sonnet-5",
          "qwen3.8-max", "glm-5.3", "glm-5.3-flash", "kimi-k3"]
L2I = {name: i for i, name in enumerate(LABELS)}
K = len(LABELS)
CHECKS = {}   # H3: T1~T8 값 (h3_gpu_*.json)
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
# H6c: sm >= 8(A100·L4)이면 bf16(PC 그대로), T4(sm 7.5)는 bf16 연산 장치가 없어 fp16 autocast + GradScaler(train_stage의 use_scaler 경로)
H6C_AMP = (torch.bfloat16 if torch.cuda.get_device_capability(0)[0] >= 8 else torch.float16) if torch.cuda.is_available() else None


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
    """H3: s2_feas.py 방식. 앞 keep층만 남긴 config(layer_types도 앞 keep개)로 AutoModel(Qwen3Model)을 읽음.
    GPU면 nf4 4비트(임베딩 bf16), CPU 점검이면 fp32 nn.Linear."""
    from transformers import AutoConfig, AutoModel
    cfg = AutoConfig.from_pretrained(base_dir)
    n_orig = cfg.num_hidden_layers
    keep = min(CFG["keep_layers"], n_orig)
    cfg.num_hidden_layers = keep
    if getattr(cfg, "layer_types", None):  # H3: Qwen3 config의 층별 어텐션 종류도 앞 keep개로
        cfg.layer_types = cfg.layer_types[:keep]
    kw = dict(config=cfg, attn_implementation="sdpa", output_loading_info=True)
    if device.type == "cuda" and CFG["quant_4bit"]:
        from transformers import BitsAndBytesConfig
        kw.update(quantization_config=BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
                                                         bnb_4bit_compute_dtype=H6C_AMP),  # H6c
                  dtype=H6C_AMP, device_map={"": 0})  # H6c
    elif device.type == "cuda":  # H8: 양자화 없이 bf16 가중치 그대로 GPU에 (design.md 3.2절)
        assert H6C_AMP == torch.bfloat16, f"H8은 bf16 GPU(sm >= 8, A100·L4)만 씁니다: {torch.cuda.get_device_name(0)}"
        kw.update(dtype=torch.bfloat16, device_map={"": 0})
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
    assert tok.convert_ids_to_tokens(CFG["bos_id"]) == "<|endoftext|>" and tok.pad_token_id == CFG["pad_id"], (
        tok.convert_ids_to_tokens(CFG["bos_id"]), tok.pad_token_id)  # H3: Qwen3 토크나이저는 BOS를 붙이지 않음 -> 접두 151643을 직접 붙임
    if device.type == "cuda":
        amp = H6C_AMP  # H6c: bf16(sm >= 8) 또는 fp16 + GradScaler(T4)
        print(f"H6c 정밀도: GPU {torch.cuda.get_device_name(0)} capability {torch.cuda.get_device_capability(0)} -> autocast {amp}, "
              f"GradScaler {amp == torch.float16}, 백본 가중치 {amp} (H8: 양자화 없음)", flush=True)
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
    if device.type == "cuda":  # H8: LoRA 붙인 층의 백본 가중치가 bf16 그대로인지
        _wd = sorted({str(m.base.weight.dtype) for m in trunk.modules() if isinstance(m, LoRALinear)})
        print(f"H8 백본 가중치 dtype (LoRA 붙인 층 {n_lora}개) {_wd} | 임베딩 {info['emb_dtype']}", flush=True)
        CHECKS["T2"]["h8_w_dtype"] = _wd
        assert _wd == ["torch.bfloat16"], f"H8: 백본 가중치가 bf16이 아님 {_wd}"
    lora_dev = {str(m.A.weight.device) + "/" + str(m.A.weight.dtype) for m in trunk.modules() if isinstance(m, LoRALinear)}
    gpu_w = (torch.cuda.memory_allocated() / 2**30) if device.type == "cuda" else sum(p.numel() * p.element_size() for p in model.parameters()) / 2**30
    print(f"가중치: {device} {gpu_w:.2f}GiB (bf16 몸통(H8) + 임베딩 {info['emb_dtype']} + LoRA + 머리) | LoRA A·B 장치/dtype {sorted(lora_dev)} | "
          f"머리 {model.head.weight.device} | 몸통 읽기 {info['load_sec']}초", flush=True)
    info["weights_gib"] = round(gpu_w, 3)
    CHECKS["T2"]["weights_gib"] = round(gpu_w, 3)
    CHECKS["T2"]["lora_device_dtype"] = sorted(lora_dev)
    set_grad_ckpt(model, CFG["lora_grad_ckpt"])
    return model, tok


def check_backbone_config(info):
    """H6 T2: 읽은 백본이 Qwen3-14B-Base 앞 keep층(nf4)인지 확인합니다. CPU 점검은 h3_expect를 작은 모델 값으로 바꿉니다."""
    ex = CFG["h3_expect"]
    got = dict(model_type=info["model_type"], hidden_size=info["hidden_size"], num_hidden_layers=info["num_hidden_layers"],
               keep=info["keep"], n_linear4bit=info["n_linear4bit"], n_lora=info["n_lora"], n_trainable=info["n_trainable"],
               missing=len(info["missing"]), unexpected=len(info["unexpected"]))
    ok = got == ex and info["layer_types_len"] in (None, info["keep"])  # H3: layer_types도 keep개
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


TOK_STATS = {}  # T5 (잘린 지문 수, 접두 첫 토큰, 지문 안 151643 개수)
TOK_CACHE = {}  # H3: 같은 지문 목록을 여러 번(T5·탐침·Stage 1) 토큰화하지 않게 (풀 전체 230,950행)


def tokenize_all(tok, texts, chunk=10000, tag=None):
    """토큰 id 배열(int32) 목록과, 풀링을 시작할 위치를 돌려줍니다.
    H3: 맨 앞에 접두 151643 하나. echo 없음(L24M): 접두 + 지문(max_len − 1 = 383토큰에서 자름), 풀링은 1부터.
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
        out, starts, n_trunc, n_in_rows, n_in = TOK_CACHE[key]
    else:
        out, starts, n_trunc, n_in_rows, n_in = [], [], 0, 0, 0
        for i in range(0, len(texts), chunk):
            enc = tok(texts[i:i + chunk], add_special_tokens=False)["input_ids"]
            for ids in enc:
                n_trunc += len(ids) > lim
                ids = ids[:lim]
                ids = ids if ids else [CFG["pad_id"]]
                c = sum(1 for t in ids if t == CFG["bos_id"])  # 지문 안 151643 (기록만)
                n_in += c
                n_in_rows += c > 0
                if echo:
                    out.append(np.asarray(bos + ids + sep + ids, dtype=np.int32))
                    starts.append(len(bos) + len(ids) + len(sep))
                else:
                    out.append(np.asarray(bos + ids, dtype=np.int32))
                    starts.append(len(bos))
        starts = np.array(starts, dtype=int)
        TOK_CACHE.clear()  # 가장 최근 목록 하나만 둠 (메모리)
        TOK_CACHE[key] = (out, starts, n_trunc, n_in_rows, n_in)
    bos_ok = all(s_[0] == CFG["bos_id"] for s_ in out)
    if tag is not None:
        TOK_STATS[tag] = dict(rows=len(texts), truncated=int(n_trunc), bos_first=bool(bos_ok), prefix_inside_rows=int(n_in_rows),
                              prefix_inside_tokens=int(n_in), max_tokens=int(max(map(len, out))), echo=bool(echo), sep=list(sep))
        print(f"[tok] {tag}: {len(texts):,}행 | {'사본당 ' if echo else '접두 포함 '}{CFG['max_len'] if not echo else lim}토큰 넘어 잘린 지문 "
              f"{n_trunc}개 ({n_trunc / max(1, len(texts)):.4%}) | 접두 {CFG['bos_id']}이 모든 입력의 첫 토큰 {bos_ok} | "
              f"지문 안 {CFG['bos_id']} {n_in}개 ({n_in_rows}행, 기록만) | echo {echo} 구분 {list(sep)} | 최대 {max(map(len, out))}토큰", flush=True)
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


def train_stage(model, tok, device, texts, labels, epochs, lr, budget_h, name, weights=None, ckpt_path=None, eval_fn=None, epoch_fn=None,
                frac=1.0):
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
    _obs = CFG.get("v18_order_bs")  # v18-H9: 순서 배치(실효 배치) 크기. 있으면 배치 순서는 늘 이 크기로 만들고 마이크로 배치로 나눔
    _ck_obi = None
    if _obs:
        assert CFG["batch_size"] * accum == _obs, f"v18-H9: 마이크로 배치 {CFG['batch_size']} x 누적 {accum} != 순서 배치 {_obs}"
    n_steps_full = epochs * math.ceil(math.ceil(len(texts) / CFG["batch_size"]) / accum)  # 가중치 갱신 횟수
    n_steps = n_steps_full if frac >= 1 else max(1, math.ceil(frac * n_steps_full))  # H3: stage1_frac
    n_micro = epochs * math.ceil(len(texts) / CFG["batch_size"]) if frac >= 1 else min(n_steps * accum, epochs * math.ceil(len(texts) / CFG["batch_size"]))
    warmup = max(1, int(n_steps * CFG["h8b_stage1_warmup_frac"])) if name == "stage1" and CFG.get("h8b_stage1_warmup_frac") else max(1, n_steps // 20)  # H8b
    sched = torch.optim.lr_scheduler.LambdaLR(
        optim, lambda s: min(1, (s + 1) / warmup) * 0.5 * (1 + math.cos(math.pi * min(1, s / n_steps))))
    use_scaler = device.type == "cuda" and model.amp_dtype == torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)  # bf16이라 꺼짐 (T6)
    labels = torch.tensor(np.array(labels), dtype=torch.long)
    if weights is not None:
        weights = torch.tensor(np.asarray(weights, dtype=np.float32))
        assert len(weights) == len(labels)
    start, step, skipped, running = time.time(), 0, 0, 0.0
    t_prev = 0.0
    resume_epoch, resume_bi, step0 = 0, 0, 0
    use_ckpt = ckpt_path is not None and CFG["stage1_ckpt_min"] > 0
    if use_ckpt and Path(ckpt_path).exists():
        ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        assert ck["n_rows"] == len(texts) and ck["n_steps"] == n_steps, (
            f"{ckpt_path}는 행 {ck['n_rows']:,}개 / {ck['n_steps']}스텝 학습의 체크포인트인데 지금은 {len(texts):,}개 / {n_steps}스텝입니다.")
        if _obs:  # v18-H9: 순서 배치가 같으면 마이크로 배치 설정은 달라도 이어 함(A100 8 x 1 <-> L4 4 x 2)
            assert ck.get("order_bs") == _obs and ck.get("order_bi") is not None, f"v18-H9: 체크포인트의 순서 배치 {ck.get('order_bs')}가 지금 {_obs}와 다릅니다."
        else:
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
        _ck_obi = ck.get("order_bi") if _obs else None  # v18-H9: 순서 배치 번호(이 epoch 안)
        step, skipped, running = ck["step"], ck["skipped"], ck["running"]
        step0 = step
        t_prev = float(ck.get("train_sec", 0.0))  # H3: 앞 실행들의 학습 시간 (시간 예산·분은 이어서 셈)
        start = time.time() - t_prev
        H6C["rc"] = None  # H6c: 이어 하기 점검 (design.md 4장)
        _rc = CFG.get("h6c_resume_check")
        if name == "stage1" and _rc and step == _rc["step"]:
            H6C["rc"] = dict(_rc, step0=step, skipped0=skipped, losses=[], ema0=float(running))
            print(f"[{name}] H6c 이어 하기 점검 켬: 스텝 {step}부터 {_rc['n']}스텝(마이크로 배치 {_rc['n'] * accum}개)의 손실 평균을 띠 [{_rc['lo']}, {_rc['hi']}]와 비교 "
                  f"(PC 로그 1680~2352 {_rc['pc_loss']}) | 되돌린 지수 이동 평균 {running:.3f} | GPU {torch.cuda.get_device_name(0) if device.type == 'cuda' else 'cpu'}", flush=True)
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
                    "batch_size": CFG["batch_size"], "grad_accum": accum, "rng_cpu": torch.get_rng_state(), "order_bs": _obs, "order_bi": ((_om[next_bi] if next_bi < len(_om) else len(_olen)) if _obs else None),  # v18-H9
                   
                    "rng_cuda": torch.cuda.get_rng_state_all() if device.type == "cuda" else None}, str(ckpt_path) + ".tmp")
        os.replace(str(ckpt_path) + ".tmp", ckpt_path)
        print(f"[{name}] 체크포인트 저장: {step}/{n_steps} 스텝 | {(time.time() - start) / 60:.1f}분", flush=True)

    batch_seed = CFG["v17_stage1_batch_seed"] if name == "stage1" and CFG.get("v17_stage1_batch_seed") is not None else CFG["seed"]  # v17-H1
    hashes = {}
    if name == "stage1":  # H6c: Stage 1 epoch 0 배치 순서 해시 (VM마다·PC와 같은 seed·배치 설정이면 같아야 함)
        hashes = dict(stage1_epoch0=batch_order_hash(make_batches(lengths, _obs or CFG["batch_size"], True, seed=batch_seed)))
        print(f"[{name}] H6c 배치 순서 해시: seed {batch_seed} epoch 0, 마이크로 배치 {CFG['batch_size']} x 누적 {accum}, 행 {len(texts):,} -> "
              f"{hashes['stage1_epoch0']} | 길이 md5 {hashlib.md5(lengths.astype(np.int64).tobytes()).hexdigest()[:12]}", flush=True)
    if name.startswith("stage2"):  # Stage 2의 배치 순서와 dropout 난수는 lora_stage2_seed로 정함
        batch_seed = CFG["lora_stage2_seed"]
        torch.manual_seed(batch_seed)
        torch.cuda.manual_seed_all(batch_seed)
        hashes = dict(seed42=batch_order_hash(make_batches(lengths, _obs or CFG["batch_size"], True, seed=CFG["seed"])),
                      run=batch_order_hash(make_batches(lengths, _obs or CFG["batch_size"], True, seed=batch_seed)))
        print(f"[{name}] 첫 epoch 배치 순서 해시: seed {CFG['seed']} {hashes['seed42']} / 실행 seed {batch_seed} {hashes['run']}", flush=True)

    def record(done):
        RUN_STATS[name] = dict(step=step, n_steps=n_steps, n_steps_full=n_steps_full, frac=frac, warmup=warmup, rows=len(texts), skipped=skipped, n_micro=n_micro, done=done,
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
        batches = make_batches(lengths, CFG["batch_size"], True, seed=batch_seed + epoch) if not _obs else None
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
                      f"(마이크로 {CFG['batch_size']} x 누적 {accum})", flush=True)
        for bi, batch in enumerate(batches):
            if epoch == resume_epoch and bi < resume_bi:
                continue
            if step >= n_steps:  # H3: stage1_frac < 1이면 앞 n_steps 갱신에서 끝 (frac 1이면 마지막 마이크로 배치 뒤라 여기 오지 않음)
                break
            _b0 = (_ofirst[_om[bi]] == bi) if _obs else (bi % accum == 0)  # v18-H9: 순서 배치(갱신)의 첫 마이크로 배치
            smoke_cut = name == "stage1" and CFG["h3_smoke_stop_step"] is not None and step >= CFG["h3_smoke_stop_step"]  # CPU 점검 전용
            vm_cut = name == "stage1" and use_ckpt and h6c_left_min() < CFG["h6c_stop_margin_min"]  # H6c: VM 끝나기 전에 멈춤
            if vm_cut and _b0:
                H6C["vm_stop"] = True  # H6c
                print(f"[{name}] H6c VM 멈춤: NTL_STOP_AT까지 {h6c_left_min():.1f}분 < {CFG['h6c_stop_margin_min']}분", flush=True)
            if (time.time() - start > budget_h * 3600 or smoke_cut or (vm_cut and _b0)) and (not use_ckpt or _b0):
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
            if torch.isfinite(loss):
                scaler.scale(loss * len(batch) / _olen[_om[bi]] if _obs else loss / accum).backward()  # v18-H9: 순서 배치 8행 평균과 같게
                if _obs:
                    _oacc[0] += loss.item() * len(batch)
                    _oacc[1] += len(batch)
                else:
                    running = 0.98 * running + 0.02 * loss.item() if running else loss.item()
                if H6C.get("rc") is not None and name == "stage1":  # H6c: 이어 하기 점검 (design.md 4장)
                    H6C["rc"]["losses"].append(loss.item())
            else:
                skipped += 1  # 이 마이크로 배치만 빼고 누적을 이어갑니다.
                if name == "stage1" and skipped > CFG["stage1_skip_max"] * n_micro:  # 4.1-4(c)
                    record(False)
                    raise RuntimeError(f"4.1-4(c): 비정상 손실로 건너뛴 마이크로 배치 {skipped}개가 Stage 1 전체 {n_micro}개의 "
                                       f"{CFG['stage1_skip_max']:.0%}를 넘었습니다.")
            if (((bi + 1) < len(batches) and _om[bi + 1] == _om[bi]) if _obs else ((bi + 1) % accum and bi + 1 < len(batches))):
                continue
            if _obs and _oacc[1]:  # v18-H9: 학습 손실 EMA는 순서 배치(8행)마다 = A100 판과 같음
                _lo = _oacc[0] / _oacc[1]
                running = 0.98 * running + 0.02 * _lo if running else _lo
                _oacc[0], _oacc[1] = 0.0, 0
            scaler.unscale_(optim)
            if first_gn is None:
                first_gn = lora_b_grad_norm(model)
                gn_attn = lora_b_grad_norm(model, ATTN_T)  # H3: attention·MLP 따로
                gn_mlp = lora_b_grad_norm(model, MLP_T) if any(t in MLP_T for t in CFG["lora_targets"]) else None
                gc_on = bool(getattr(model.trunk, "is_gradient_checkpointing", False))
                t6 = dict(amp_ok=model.amp_dtype == H6C_AMP if device.type == "cuda" else True,  # H6c: CPU 점검은 autocast 없음
                          scaler_ok=scaler.is_enabled() == (device.type == "cuda" and model.amp_dtype == torch.float16),  # H6c: fp16이면 켬
                          grad_ckpt=gc_on == CFG["lora_grad_ckpt"], grad_norm_pos=first_gn > 0, attn_pos=gn_attn > 0,  # H8: H6c 치환에서 주석에 묻힌 점검을 되살림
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
            _rc = H6C.get("rc") if name == "stage1" else None
            if _rc is not None:  # H6c: 이어 하기 점검 (design.md 4장)
                k_ = step - _rc["step0"]
                if k_ % 10 == 0:
                    print(f"[{name}] H6c 이어 하기 {k_}스텝째 ({step}/{n_steps}): 마이크로 배치 손실 평균 {np.mean(_rc['losses']):.4f} "
                          f"({len(_rc['losses'])}개) | 지수 이동 평균 {running:.3f} | 건너뜀 {skipped - _rc['skipped0']} | {(time.time() - start) / 60:.1f}분", flush=True)
                if k_ >= _rc["n"]:
                    m_ = float(np.mean(_rc["losses"])) if _rc["losses"] else float("nan")
                    sk_ = skipped - _rc["skipped0"]
                    ok_ = bool(math.isfinite(m_) and _rc["lo"] <= m_ <= _rc["hi"] and sk_ == 0)
                    line_ = (f"H6c 이어 하기 점검: 스텝 {_rc['step0'] + 1}~{step} 마이크로 배치 {len(_rc['losses'])}개 손실 평균 {m_:.4f} | 띠 [{_rc['lo']}, {_rc['hi']}] "
                             f"(PC 로그 1680~2352 최소 {min(_rc['pc_loss'])} / 최대 {max(_rc['pc_loss'])} / 평균 {np.mean(_rc['pc_loss']):.3f}) | 지수 이동 평균 {_rc['ema0']:.3f} -> {running:.3f} | "
                             f"건너뜀 {sk_} -> {'맞음' if ok_ else '어긋남'}")
                    print(line_, flush=True)
                    CHECKS["H6c_resume"] = dict(mean=m_, n_micro=len(_rc["losses"]), lo=_rc["lo"], hi=_rc["hi"], skipped=sk_, ema=float(running), ok=ok_)
                    H6C["rc"] = None
                    if not ok_:
                        record(False)
                        save_gpu_json()
                        print(f"== H6c RESUME MISMATCH == {line_} | 체크포인트를 새로 저장하지 않고 멈춥니다(design.md 4장: 처음부터) | {elapsed()}", flush=True)
                        sys.exit(4)
            if step % log_every == 0:
                if name == "stage1":  # H11 2판
                    H11_TRAIN_EMA.append((step, float(running)))
                print(f"[{name}] {step}/{n_steps} loss {running:.3f} | 건너뜀 {skipped} | {(time.time() - start) / 60:.1f}분"
                      + (f" | GPU 최대 {torch.cuda.max_memory_allocated() / 2**30:.2f}GiB" if device.type == "cuda" else ""), flush=True)
            if step in eval_steps:
                te = time.time()
                eval_fn(step, n_steps)
                eval_sec += time.time() - te
                model.train()
            if use_ckpt and time.time() - last_ck > CFG["stage1_ckpt_min"] * 60 and bi + 1 < len(batches) and step < n_steps:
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
    if device.type == "cuda":  # v18-H9 12.6: 학습 중 곡선 점 추론 전에 캐시를 비움(L4 OOM)
        torch.cuda.empty_cache()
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
S1_LOGITS_FILE = f"ntl_lora_{TAG}_stage1only_fold0.npz"  # Stage-1만 fold 0 로짓 (이어 하기용, p0)
P0_NPZ = OUT_DIR / "h6_p0_fold0_logits.npz"  # H6: 설계 4.1 산출물 표
P0_EVAL_NPZ = {s_: OUT_DIR / f"h6_p0_L{s_}.npz" for s_ in (42, 1042)}  # ntl_eval.py용 (oof, ids, y)
P0_MEAN_NPZ = OUT_DIR / "h6_p0_mean.npz"
MAIN_OOF = OUT_DIR / "oof.npz"  # H6: 설계 6.1-3 (이름 고정, out/v15/H6/oof.npz)
GPU_JSON = OUT_DIR / "v18h9_gpu_main.json"  # v18-H9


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
    """CPU 점검에서만 Stage 2 학습 행을 앞 h3_smoke_limit개로 자름."""
    return a if CFG["h3_smoke_limit"] is None else a[:CFG["h3_smoke_limit"]]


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
        if k == 0 and CFG["h3_smoke_limit"] is None:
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
    same_h6 = None
    if CFG["lora_pool_mode"] == "sample":  # H3: 예산 A는 H6·H46 표본과 같아야 함
        h6p = ROOT / CFG["h3_h6_rows"]
        if h6p.exists():
            h6 = np.load(h6p)
            same_h6 = bool(len(h6["md5"]) == len(md5s) and (h6["md5"] == md5s).all() and (h6["label"] == yl).all())
        t3 = dict(rows=len(lp) == CFG["h3_expect_stage1_rows"], per_label=bool(counts.min() >= 2496 and counts.max() <= 2500),
                  md5_same_as_h6=same_h6 is True)
        want = f"라벨별 기대 2,496 ~ 2,500 | 지문 md5·라벨·순서가 {CFG['h3_h6_rows']}와 같음 {same_h6}"
    else:  # H3: 풀 전체(예산 B) = 설계 2.3절 행 수, 18라벨 모두 있음
        t3 = dict(rows=len(lp) == CFG["h3_expect_stage1_rows"], all_labels=bool((counts > 0).all()),
                  rows_md5_h3m=hashlib.md5(''.join(md5s).encode()).hexdigest() == CFG["h8_rows_md5"])  # H8
        want = f"18라벨 모두 있음 | 행 md5 = H3m {CFG['h8_rows_md5'][:8]}… {t3['rows_md5_h3m']}"
    print(f"T3 Stage 1 데이터 ({CFG['lora_pool_mode']}): {len(lp):,}행 (기대 {CFG['h3_expect_stage1_rows']:,}) | 라벨별 최소 {counts.min():,} / "
          f"최대 {counts.max():,} | {want} -> {all(t3.values())} | 행 md5 {hashlib.md5(''.join(md5s).encode()).hexdigest()} | "
          + ", ".join(f"{LABELS[k]} {c:,}" for k, c in enumerate(counts)), flush=True)
    CHECKS["T3"] = dict(t3, n=len(lp), min=int(counts.min()), max=int(counts.max()), per_label={LABELS[k]: int(c) for k, c in enumerate(counts)},
                        ok=all(t3.values()))
    assert all(t3.values()), f"T3 실패: {t3}"
    if CFG["h3_smoke_limit"] is not None:  # CPU 점검 전용
        lp = lp.sample(n=min(len(lp), CFG["h3_smoke_limit"]), random_state=0).reset_index(drop=True)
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
#     p0: 예상 Stage 1이 CFG["probe_max_stage1_h"](6.0시간)를 넘으면 멈춤 (설계 4.1-4(a)).
#     main: 예상 본 학습(Stage 1 x stage1_frac + Stage 2 5 fold + 예측)이 CFG["main_budget_h"](40시간)를 넘으면 멈춤 (설계 6.1-4(a)).
PROBE_CANDIDATES = [("P1", 2, 4, True), ("P2", 4, 2, True), ("P3", 8, 1, True), ("P4", 1, 8, True),
                    ("P5", 4, 2, False), ("P6", 8, 1, False), ("P7", 2, 4, False)]  # (이름, 마이크로 배치, 누적, checkpointing). H8: P5~P7 추가
PROBE_TIE_ORDER = ["P2", "P3", "P1", "P4", "P5", "P6", "P7"]  # H8
PROBE_MAX_GIB, PROBE_TIE = 10.0, 0.05
STAGE2_ROWS_EST = 2160  # fold마다 Stage 2 학습 행 (2,699 x 4/5, 시간 추정용)
PREDICT_ROWS_EST = dict(p0=8 * 540 + 540 + 1 * (540 + 540),  # H6: P0 시드 하나
                         main=8 * 540 + 5 * (540 + 540 + 3))  # 곡선 8점 + (S1) + fold마다 epoch 1 + 최종 (+ test)


def infer_rows_per_s(s_per_step, bs, accum):
    """예측 행/초 추정: S2 탐침(out/v15/H6/s2_feas.json의 무작위 480행 값)이 있으면 그것, 없으면 학습 속도의 3배(추정)."""
    if CFG.get("h6c_infer_rows_per_s"):  # H6c: A100 실측 (design.md 6.2절)
        return float(CFG["h6c_infer_rows_per_s"]), "h6c_infer_rows_per_s (Colab 실측)"
    p = ROOT / "out/v15/H6/s2_feas.json"  # H6
    try:
        return float(json.load(open(p))["infer_rows_per_s"][CFG["struct"]]["rand"]), "s2_feas.json"
    except Exception:
        return 3.0 * bs * accum / max(s_per_step, 1e-9), "학습 속도 x 3 (추정)"


def time_estimate(pick, n_rows):
    """H3: 고른 후보의 s/스텝으로 Stage 1·Stage 2·예측 시간을 셉니다(시간)."""
    bs, ac, sps = pick["batch_size"], pick["grad_accum"], pick["s_per_step"]
    n1 = stage1_n_steps(n_rows, bs, ac)
    n1f = n1 if CFG["stage1_frac"] >= 1 else max(1, math.ceil(CFG["stage1_frac"] * n1))
    n_folds = len(CFG["lora_stage2_seeds"]) if ARGS.stage == "p0" else len(CFG["lora_fold_subset"])
    n2 = CFG["stage2_epochs"] * math.ceil(math.ceil(STAGE2_ROWS_EST / bs) / ac)
    rps, src = infer_rows_per_s(sps, bs, ac)
    e = dict(stage1_steps=n1, stage1_steps_run=n1f, stage1_h=sps * n1f / 3600, stage2_runs=n_folds, stage2_steps=n2,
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
    H3: p0는 예상 Stage 1 시간(s/스텝 x 스텝 수)이 CFG["probe_max_stage1_h"]를 넘으면, main은 예상 본 학습 전체가
    CFG["main_budget_h"]를 넘으면, 또는 맞는 후보가 없으면 (None, 사유)."""
    ok = [r for r in results if not r["oom"] and r["peak_gib"] is not None and r["peak_gib"] <= PROBE_MAX_GIB
          and r["s_per_step"] is not None]
    if not ok:
        return None, f"후보 모두 OOM이거나 최대 메모리 {PROBE_MAX_GIB}GiB 초과"
    best = min(r["s_per_step"] for r in ok)
    near = [r for r in ok if r["s_per_step"] <= best * (1 + PROBE_TIE)]
    pick = sorted(near, key=lambda r: PROBE_TIE_ORDER.index(r["name"]))[0]
    est_h = pick["s_per_step"] * stage1_n_steps(n_rows, pick["batch_size"], pick["grad_accum"]) / 3600
    if CFG["probe_max_stage1_h"] is not None and est_h > CFG["probe_max_stage1_h"]:
        return None, f"{pick['name']}의 예상 Stage 1 {est_h:.2f}시간이 {CFG['probe_max_stage1_h']}시간을 넘음 (4.1-4(a))"
    if ARGS.stage == "main":
        e = time_estimate(pick, n_rows)
        r_ = CFG.get("h3_speed_ratio", 1.0)  # H3m 설계 10.1: 탐침 예상 합계 x 실측 비 r로 40시간 점검
        if e["total_h"] * r_ > CFG["main_budget_h"] and CFG["stage1_frac"] >= 1 and CFG.get("h8_frac_fallback"):  # H8: design.md 4장
            e_full = e
            CFG["stage1_frac"] = CFG["h8_frac_fallback"]
            e = time_estimate(pick, n_rows)
            H8["frac_auto"] = dict(full_total_h=round(e_full["total_h"], 3), full_x_r=round(e_full["total_h"] * r_, 3), frac=CFG["stage1_frac"],
                                   total_h=round(e["total_h"], 3), x_r=round(e["total_h"] * r_, 3), budget_h=CFG["main_budget_h"], fits=e["total_h"] * r_ <= CFG["main_budget_h"])
            print(f"== H8 BUDGET FRAC {CFG['stage1_frac']} == {pick['name']}: stage1_frac 1.0 예상 {e_full['total_h']:.2f}시간 x r {r_} = {e_full['total_h'] * r_:.2f}시간 > "
                  f"{CFG['main_budget_h']}시간 -> stage1_frac {CFG['stage1_frac']}: {e['total_h']:.2f}시간 x r = {e['total_h'] * r_:.2f}시간 "
                  f"({'맞음, 이 값으로 시작' if H8['frac_auto']['fits'] else '그래도 넘음'}) (design.md 4장)", flush=True)
        if e["total_h"] * r_ > CFG["main_budget_h"]:
            H8["budget_stop"] = True  # H8
            return None, (f"{pick['name']}의 예상 본 학습 {e['total_h']:.2f}시간 (Stage 1 {e['stage1_h']:.2f} (stage1_frac {CFG['stage1_frac']}) + "
                          f"Stage 2 {e['stage2_h']:.2f} + 예측 {e['predict_h']:.2f}) x 실측 비 {r_} = {e['total_h'] * r_:.2f}시간이 "
                          f"{CFG['main_budget_h']}시간을 넘음 (6.1-4(a))")
    return pick, f"{pick['name']} (가장 빠른 {best:.3f} s/스텝의 5% 안 후보 {[r['name'] for r in near]} 중 P2 → P3 → P1 → P4 순서상 처음)"


def probe_reset_peak(device):
    if device.type == "cuda":
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()


def probe_peak_gib(name, device):
    """후보 name의 지금까지 최대 메모리(GiB). CPU 점검에서는 h3_fake_probe의 가짜 값을 씁니다."""
    if CFG["h3_fake_probe"] is not None:
        return float(CFG["h3_fake_probe"][name])
    return torch.cuda.max_memory_allocated() / 2**30 if device.type == "cuda" else 0.0


def _probe_sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize()


def _probe_one(model, tok, device, ids_list, starts, lengths, labels_t, w_t, name, bs, accum, r):
    if CFG["h3_fake_oom"] and name in CFG["h3_fake_oom"]:  # CPU 점검 전용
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
    if CFG["h3_fake_s_per_step"] is not None and name in CFG["h3_fake_s_per_step"]:  # CPU 점검 전용
        r["s_per_step"] = float(CFG["h3_fake_s_per_step"][name])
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
                    + (f"예상 Stage 1 > {CFG['probe_max_stage1_h']}시간이면 멈춤" if ARGS.stage == "p0" else
                       f"예상 본 학습 > {CFG['main_budget_h']}시간이면 멈춤"), minutes=(time.time() - t0) / 60, stage=ARGS.stage, struct=CFG["struct"],
               gpu=torch.cuda.get_device_name(0) if device.type == "cuda" else str(device), mem_cap_gib=CFG["gpu_mem_cap_gib"],
               fake=bool(CFG["h3_fake_probe"] or CFG["h3_fake_oom"] or CFG["h3_fake_s_per_step"]), h8_frac_auto=H8["frac_auto"])  # H8
    if pick:
        n = stage1_n_steps(len(texts), pick["batch_size"], pick["grad_accum"])
        est = time_estimate(pick, len(texts))
        if CFG["stage1_budget_h"] is None:  # H3 main 6.1-4(b): Stage 1 예산 = 40 - (Stage 2·예측 추정 + 0.5)
            CFG["stage1_budget_h"] = round(CFG["main_budget_h"] - (est["stage2_h"] + est["predict_h"] + 0.5), 3)
        out.update(batch_size=pick["batch_size"], grad_accum=pick["grad_accum"], lora_grad_ckpt=pick["grad_ckpt"],
                   n_steps=n, est_stage1_h=pick["s_per_step"] * n / 3600, s_per_step=pick["s_per_step"], peak_gib=pick["peak_gib"],
                   estimate=est, stage1_budget_h=CFG["stage1_budget_h"], stage1_frac=CFG["stage1_frac"],
                   h3_speed_ratio=CFG.get("h3_speed_ratio", 1.0), est_total_h_x_ratio=est["total_h"] * CFG.get("h3_speed_ratio", 1.0))
        CFG.update(batch_size=pick["batch_size"], grad_accum=pick["grad_accum"])
        set_grad_ckpt(model, pick["grad_ckpt"])
        t7 = dict(no_cap=True, peak_le_limit=pick["peak_gib"] <= PROBE_MAX_GIB)  # H8: 상한 없음, 한도 = 전체 x 0.90
        CHECKS["T7"] = dict(CHECKS.get("T7", {}), **t7, chosen=pick["name"], chosen_peak_gib=pick["peak_gib"], ok=all(t7.values()))
        print(f"[probe] 고른 설정: {reason} | 마이크로 배치 {pick['batch_size']} x 누적 {pick['grad_accum']}, "
              f"checkpointing {pick['grad_ckpt']} | {pick['s_per_step']:.3f} s/스텝 x {n}스텝 = 예상 Stage 1 {out['est_stage1_h']:.2f}시간 "
              f"(stage1_frac {CFG['stage1_frac']}이면 {est['stage1_h']:.2f}시간) + Stage 2 {est['stage2_runs']}번 x {est['stage2_steps']}스텝 "
              f"{est['stage2_h']:.2f}시간 + 예측 {est['predict_rows']:,}행 {est['predict_h']:.2f}시간 ({est['infer_rows_per_s']:.1f}행/초, {est['infer_src']}) "
              f"= 전체 {est['total_h']:.2f}시간 (x 실측 비 {CFG.get('h3_speed_ratio', 1.0)} = {out['est_total_h_x_ratio']:.2f}시간) | Stage 1 시간 예산 {CFG['stage1_budget_h']}시간 | T7 메모리 상한 없음(H8), 고른 후보 최대 메모리 {pick['peak_gib']:.2f}GiB "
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
    if d.get("stage1_frac") is not None and d["stage1_frac"] != CFG["stage1_frac"]:  # H8: 첫 VM 탐침이 정한 stage1_frac (design.md 3.2·4장)
        print(f"H8: probe.json의 stage1_frac {d['stage1_frac']}을 씁니다(CFG {CFG['stage1_frac']}).", flush=True)
        CFG["stage1_frac"] = d["stage1_frac"]
    if d.get("stage1_budget_h") is not None and CFG["stage1_budget_h"] is None:  # H3 main: 첫 실행이 정한 Stage 1 예산
        CFG["stage1_budget_h"] = d["stage1_budget_h"]
    set_grad_ckpt(model, d["lora_grad_ckpt"])
    print(f"탐침 결과를 씁니다({path}): {d['chosen']} 마이크로 배치 {d['batch_size']} x 누적 {d['grad_accum']}, "
          f"checkpointing {d['lora_grad_ckpt']}")
    return True


def v18_on_l4(device):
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


def stage1_val_points():
    """곡선 점 (이어 하기로 같은 스텝이 두 번 적혔으면 마지막 것)."""
    p = WORK_DIR / STAGE1_VAL_FILE
    pts = {}
    for l in (open(p) if p.exists() else []):
        d = json.loads(l)
        pts[(d["n_steps"], d["step"])] = d
    return [pts[k] for k in sorted(pts)]


def v17_copy_probe():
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


def run_stage1(model, tok, device, lora_pool, lora_w):
    """(이어 하기면 저장된 탐침 결과, 아니면 탐침) → Stage 1 → 끝까지 돌았을 때만 Stage 1 가중치 저장. 끝까지 돌면 True."""
    texts, labels = lora_pool.text.tolist(), lora_pool.model.map(L2I).values
    if CFG.get("v18_l4") and v18_on_l4(device):  # v18-H9: L4 VM (design.md 12장)
        if CFG.get("v17_probe_path"):
            v17_copy_probe()  # A100 VM이 이어 받을 probe.json(P3)도 둠
        if not v18_apply_gpu_probe(model, tok, device, texts, labels, lora_w):
            print("STAGE1 시작 안 함: v18-H9 L4 탐침에 맞는 설정 없음", flush=True)
            return False
    elif (WORK_DIR / STAGE1_CKPT).exists():
        assert apply_probe(find_saved(PROBE_FILE), model), "이어 하기에는 첫 실행의 probe.json이 필요합니다(같은 배치 설정)."
    elif CFG.get("v17_probe_path"):  # v17-H1: 탐침 안 함, H11 probe.json을 그대로
        v17_copy_probe()
        assert apply_probe(find_saved(PROBE_FILE), model), "v17-H1: H11 probe.json에 고른 설정이 없습니다."
    elif CFG["lora_mem_probe"]:
        if mem_probe(model, tok, device, texts, labels, lora_w) is None:
            print(f"STAGE1 시작 안 함: 탐침 멈춤 규칙(설계 3장, {'4.1-4(a)' if ARGS.stage == 'p0' else '6.1-4(a)'})")
            return False
    if not (WORK_DIR / STAGE1_CKPT).exists() and CFG.get("v17_init_path"):  # v17-H1: 첫 VM(체크포인트 없음)에서만 시작 가중치를 읽음
        v17_load_init(model, tok, device)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    val_idx = cv_folds[0][1]

    def stage1_val(step, n_steps):  # H3: Stage 1 스텝의 12.5%마다 train fold 0(Stage 1에 쓰지 않은 지문) 검증 손실·BA
        t = time.time()
        peak = torch.cuda.max_memory_allocated() if device.type == "cuda" else None
        if peak is not None:
            PEAKS.append(peak)
        logits = predict_logits(model, tok, device, train.text.values[val_idx], tag="stage1_val")
        loss = F.cross_entropy(torch.from_numpy(logits).float(), torch.from_numpy(y[val_idx]).long()).item()
        _fv = CFG.get("h11_smoke_fake_val_loss")  # H11: CPU smoke 전용(발산 규칙 경로 점검), 본 실행은 None
        if _fv and str(round(step / n_steps * CFG["lora_stage1_eval_points"])) in _fv:
            loss = float(_fv[str(round(step / n_steps * CFG["lora_stage1_eval_points"]))])
        ba = balanced_accuracy_score(y[val_idx], logits.argmax(1))
        _jv = round(step / n_steps * CFG["lora_stage1_eval_points"])  # H11 2판: 이 구간(앞 곡선 점 < 스텝 <= 이 점)의 학습 손실 EMA 평균
        _p0 = max([json.loads(l_)["step"] for l_ in open(WORK_DIR / STAGE1_VAL_FILE) if json.loads(l_).get("n_steps") == n_steps and json.loads(l_)["step"] < step]
                  if (WORK_DIR / STAGE1_VAL_FILE).exists() else [], default=0)
        _ev = [r_ for s_, r_ in H11_TRAIN_EMA if _p0 < s_ <= step]
        _tr = float(np.mean(_ev)) if _ev else None
        _fte = CFG.get("h11_smoke_fake_train_ema")
        if _fte and str(_jv) in _fte:
            _tr = float(_fte[str(_jv)])
        print(f"[stage1-val] {step}/{n_steps} ({step / n_steps:.0%}) | fold 0 검증 손실 {loss:.4f} | BA {ba:.4f} | "
              f"{(time.time() - t) / 60:.1f}분 걸림 | {elapsed()}", flush=True)
        with open(WORK_DIR / STAGE1_VAL_FILE, "a") as f:
            f.write(json.dumps(dict(step=step, n_steps=n_steps, frac_point=round(step / n_steps, 4), val_loss=loss, val_ba=ba, n_rows=len(val_idx), train_ema_mean=_tr, train_ema_n=len(_ev), train_ema_from=_p0,
                                    minutes=round((time.time() - T0) / 60, 2), eval_sec=round(time.time() - t, 1))) + "\n")
        if peak is not None:  # 예측 메모리는 학습 최대 메모리 기록에 넣지 않음
            torch.cuda.reset_peak_memory_stats()
        _cs = CFG.get("h8_curve_stop")  # H8: design.md 5장
        _j = round(step / n_steps * CFG["lora_stage1_eval_points"])
        if _cs and str(_j) in _cs:
            _thr = round(_cs[str(_j)] - _cs["margin"], 4)
            _ok = bool(ba >= _thr)
            _rec = str(_j) in (CFG.get("h11_curve_record_only") or [])  # H11
            print(f"H8 곡선 점검 점 {_j}/{CFG['lora_stage1_eval_points']} ({step}/{n_steps}, {step / n_steps:.0%}): BA {ba:.4f} vs H3m {_cs[str(_j)]:.4f} - {_cs['margin']} = {_thr:.4f} "
                  f"-> {'계속' if _ok else ('기준 아래, 기록만 하고 계속 (H11: 이 점에서는 멈추지 않음)' if _rec else '멈춤')}", flush=True)
            CHECKS.setdefault("H8_curve", {})[str(_j)] = dict(step=step, n_steps=n_steps, ba=float(ba), loss=float(loss), h3m=_cs[str(_j)], thr=_thr, ok=_ok, record_only=_rec)
            if not _ok and not _rec:  # H11: 기록만 하는 점에서는 멈추지 않음
                save_gpu_json()
                print(f"== H8 CURVE STOP == 점 {_j} BA {ba:.4f} < {_thr:.4f} (H3m {_cs[str(_j)]:.4f} - {_cs['margin']}). 이어 하지 않습니다(design.md 5장). | {elapsed()}", flush=True)
                sys.exit(6)
        if CFG.get("h11_div_stop"):  # H11: 발산 멈춤 (design.md 10장). 곡선 파일(이어 하는 VM은 bootstrap이 되돌려 놓음)의 점을 스텝별 마지막 값으로
            _pts = {}
            for _l in open(WORK_DIR / STAGE1_VAL_FILE):
                _d = json.loads(_l)
                if _d.get("n_steps") == n_steps:
                    _pts[_d["step"]] = _d
            _hist = [_pts[k_]["val_loss"] for k_ in sorted(_pts)]
            _byj = {round(k_ / n_steps * CFG["lora_stage1_eval_points"]): _pts[k_]["val_loss"] for k_ in _pts}
            _why = []
            _trj = {round(k_ / n_steps * CFG["lora_stage1_eval_points"]): _pts[k_].get("train_ema_mean") for k_ in _pts}  # H11 2판
            for _k, _v in (CFG.get("h11_train_ema_given") or {}).items():
                if _trj.get(int(_k)) is None:
                    _trj[int(_k)] = float(_v)
            _js = sorted(_byj)

            def _trup(a_, b_):  # H11 2판: 학습 EMA가 점 b_ -> a_에서 올랐나(값이 없으면 1판처럼 올랐다고 봄, NaN·inf면 오름)
                if not CFG.get("h11_div_need_train_rise"):
                    return True
                ta_, tb_ = _trj.get(a_), _trj.get(b_)
                if ta_ is None or tb_ is None or not math.isfinite(ta_):
                    return True
                return ta_ > tb_
            _rec2 = []
            if not math.isfinite(loss) or BAD_LOGITS.get("stage1_val", 0) > 0 or CFG.get("h11_smoke_fake_nan_j") == _j:  # 비정상 로짓은 predict_logits가 0으로 바꾸므로 개수로 봄
                _w = f"검증 손실 {loss} 또는 비정상 로짓 {BAD_LOGITS.get('stage1_val', 0)}행 (NaN·inf)"
                (_why if _trup(_j, _j - 1) else _rec2).append(_w + f" | 학습 EMA 점 {_j - 1} {_trj.get(_j - 1)} -> 점 {_j} {_trj.get(_j)}")
            if len(_hist) >= 3 and _hist[-1] > _hist[-2] > _hist[-3]:
                _w = f"검증 손실 두 점 연속 오름 {_hist[-3]:.4f} -> {_hist[-2]:.4f} -> {_hist[-1]:.4f}"
                if _j < (CFG.get("v17_div_min_j") or 0):  # v17-H1(R17): 50% 전 점은 기록만
                    _w += f" (v17-H1 R17: 점 {_j} < {CFG['v17_div_min_j']}, 50% 전은 기록만)"
                    _rec2.append(_w)
                    _w = None
                if _w is not None:
                    (_why if _trup(_js[-1], _js[-3]) else _rec2).append(_w + f" | 학습 EMA 점 {_js[-3]} {_trj.get(_js[-3])} -> 점 {_js[-1]} {_trj.get(_js[-1])}")
            if _j == 4 and 2 in _byj and loss > _byj[2]:
                _w = f"50% 점 검증 손실 {loss:.4f} > 25% 점 {_byj[2]:.4f}"
                (_why if _trup(4, 2) else _rec2).append(_w + f" | 학습 EMA 점 2 {_trj.get(2)} -> 점 4 {_trj.get(4)}")
            if _rec2:
                print(f"H11 발산 점검 점 {_j}: 검증 손실 조건은 맞지만 학습 EMA가 내려가 기록만 하고 계속 (H11 2판): {'; '.join(_rec2)}", flush=True)
            CHECKS.setdefault("H11_div", {})[str(_j)] = dict(step=step, loss=float(loss), hist=[float(x) for x in _hist], why=_why, ok=not _why,
                                                           record_only=_rec2, train_ema={str(k_): v_ for k_, v_ in sorted(_trj.items())})
            print(f"H11 발산 점검 점 {_j}/{CFG['lora_stage1_eval_points']} ({step}/{n_steps}): 검증 손실 {[round(x, 4) for x in _hist]} -> "
                  f"{'계속' if not _why else '멈춤: ' + '; '.join(_why)} | 학습 EMA 구간 평균 {[(k_, None if v_ is None else round(v_, 4)) for k_, v_ in sorted(_trj.items())]}", flush=True)
            if _why:
                save_gpu_json()
                print(f"== H8 CURVE STOP == H11 발산 점 {_j}: {'; '.join(_why)}. 이어 하지 않습니다(H11 design.md 10장). | {elapsed()}", flush=True)
                sys.exit(6)

    done = train_stage(model, tok, device, texts, labels, CFG["stage1_epochs"], CFG["stage1_lr"], CFG["stage1_budget_h"], "stage1",
                       weights=lora_w, ckpt_path=WORK_DIR / STAGE1_CKPT, eval_fn=stage1_val, frac=CFG["stage1_frac"])
    if not done:
        print(f"STAGE1 미완료: 시간 예산 {CFG['stage1_budget_h']}시간에 닿았습니다. 체크포인트 {WORK_DIR / STAGE1_CKPT}만 남기고 "
              f"Stage 1 가중치 파일은 쓰지 않습니다(같은 명령으로 이어 함). 판정하지 않음(설계 {'4.1-4(b)' if ARGS.stage == 'p0' else '6.1-4(b)'}).")
        return False
    st = RUN_STATS["stage1"]
    exp_full = stage1_n_steps(len(texts), CFG["batch_size"], CFG["grad_accum"])
    exp = exp_full if CFG["stage1_frac"] >= 1 else max(1, math.ceil(CFG["stage1_frac"] * exp_full))  # H3: stage1_frac
    t4 = dict(steps=st["step"] == st["n_steps"] == exp, skipped_lt_1pct=st["skipped"] < CFG["stage1_skip_max"] * st["n_micro"], done=st["done"])
    if CFG["h3_smoke_limit"] is None and CFG["stage1_frac"] >= 1:
        t4["steps_near_ceil_n_8"] = abs(exp - math.ceil(len(texts) / 8)) <= 1
    print(f"T4 Stage 1 스텝 {st['step']}/{st['n_steps']} (식 ⌈⌈{len(texts):,}/{CFG['batch_size']}⌉/{CFG['grad_accum']}⌉ = {exp_full}"
          + (f", stage1_frac {CFG['stage1_frac']} -> ⌈{CFG['stage1_frac']} x {exp_full}⌉ = {exp}" if CFG["stage1_frac"] < 1 else "") + ", "
          f"⌈{len(texts):,}/8⌉ = {math.ceil(len(texts) / 8)}) | warmup {st['warmup']} | 비정상 손실로 건너뜀 {st['skipped']}/{st['n_micro']} "
          f"({st['skipped'] / max(1, st['n_micro']):.4%}, 기준 < {CFG['stage1_skip_max']:.0%}) | 예산 미완료 없음 | GPU 최대 {st['gpu_peak_gib']}GiB "
          f"-> {all(t4.values())}", flush=True)
    CHECKS.setdefault("T4", {})["stage1"] = dict(t4, ok=all(t4.values()))
    assert all(t4.values()), f"T4 실패: {t4}"
    torch.save({"state": trainable_state(model), "cfg": CFG, "labels": LABELS}, WORK_DIR / STAGE1_FILE)
    # H3m(설계 10.2): 체크포인트는 지우지 않음. 이어 하기는 stage1_source()가 Stage 1 가중치 파일을 먼저 읽으므로 Stage 1을 다시 돌리지 않음
    print(f"Stage 1 가중치 저장: {WORK_DIR / STAGE1_FILE} | Stage 1 체크포인트를 남김(판정 입력 뒤 삭제, 설계 9장): {WORK_DIR / STAGE1_CKPT} "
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


# ==== H6c: VM 멈춤과 fold 시작 조건 (design.md 3장) ====
H6C = dict(vm_stop=False, rc=None)


def h6c_left_min():
    return (float(os.environ.get("NTL_STOP_AT", "inf")) - time.time()) / 60


def h6c_fold_need_min():
    """fold 하나(540스텝 + 예측)에 필요한 분: 이번 실행에서 잰 초/스텝(Stage 2가 있으면 그것, 없으면 Stage 1) x 540 / 60 x 1.15 + 8. 없으면 45분."""
    sps = [v["s_per_step"] for k, v in RUN_STATS.items() if isinstance(v, dict) and k.startswith("stage2") and v.get("s_per_step")]
    if not sps and isinstance(RUN_STATS.get("stage1"), dict) and RUN_STATS["stage1"].get("s_per_step") and RUN_STATS["stage1"].get("step", 0) > RUN_STATS["stage1"].get("resumed_from", 0):
        sps = [RUN_STATS["stage1"]["s_per_step"]]
    if CFG["h3_smoke_limit"] is not None:  # CPU 점검: 필요 분을 환경 변수로
        return float(os.environ.get("H6C_FOLD_MIN_CPU", "0"))
    return round(sps[-1] * 540 / 60 * 1.15 + 8, 1) if sps else 45.0


def h6c_fold_gate(k, seed):
    """fold k를 시작하기 전에: 이미 끝난 fold면 통과. NTL_STOP_AT까지 남은 분 < 필요 분이면 멈춤(종료 코드 3, 다음 VM에서 이어 함)."""
    wf, pf = WORK_DIR / fold_file(k, seed), WORK_DIR / piece_file(k, seed)
    if wf.exists() and pf.exists():
        return
    need = 8.0 if wf.exists() else h6c_fold_need_min()
    left = h6c_left_min()
    if left < need:
        done_ = [j for j in range(CFG["n_folds"]) if (WORK_DIR / piece_file(j, seed)).exists()]
        print(f"== H8 VM STOP == seed {seed} fold {k} 시작 전: NTL_STOP_AT까지 {left:.0f}분 < 필요 {need}분. 끝난 fold {done_}. "
              f"다음 VM에서 같은 MODE로 이어 합니다. | {elapsed()}", flush=True)
        save_gpu_json()
        sys.exit(3)
    print(f"H6c seed {seed} fold {k} 시작: 남은 {left:.0f}분 >= 필요 {need}분 | {elapsed()}", flush=True)



def h8_fp16_check(seed):
    """H8 design.md 6장: 얼린 백본 가중치를 fp16으로 바꾸고 fold 0 어댑터로 fold 0 행을 autocast fp16으로 다시 예측해 bf16 조각과 비교합니다.
    기록만 합니다(실패해도 학습 결과는 그대로). 남은 시간이 12분 아래면 VM 멈춤(다음 VM에서 이 점검만 다시)."""
    if not CFG.get("h8_fp16_check"):
        return
    out_p = OUT_DIR / "h8_fp16_check.npz"
    if out_p.exists() and CHECKS.get("H8_fp16", {}).get("done"):
        print(f"H8 fp16 추론 점검: 이미 함 ({out_p})", flush=True)
        return
    left = h6c_left_min()
    if left < 12 and CFG["h3_smoke_limit"] is None:
        save_gpu_json()
        print(f"== H8 VM STOP == fp16 점검 전: NTL_STOP_AT까지 {left:.0f}분 < 12분. fold는 모두 끝남. 다음 VM에서 같은 MODE로 이어 합니다. | {elapsed()}", flush=True)
        sys.exit(3)
    tag = "h8_fp16_fold0"
    rec = dict(done=False)
    try:
        f0 = cv_folds[0][1]
        ref = np.load(WORK_DIR / piece_file(0, seed))["oof"]
        n_cast = 0
        for p_ in model.trunk.parameters():  # 얼린 백본(bf16, CPU 점검은 fp32)만 fp16으로. LoRA A·B는 학습 파라미터라 그대로
            if not p_.requires_grad and p_.dtype in (torch.bfloat16, torch.float32):
                p_.data = p_.data.to(torch.float16)
                n_cast += 1
        model.amp_dtype = torch.float16 if device.type == "cuda" else None
        load_lora(model, WORK_DIR / fold_file(0, seed))
        if device.type == "cuda":
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
        t = time.time()
        lg = predict_logits(model, tok, device, train.text.values[f0], tag=tag)
        sec = time.time() - t
        nb = int(BAD_LOGITS.get(tag, 0))
        fin = np.isfinite(lg).all(1) & np.isfinite(ref).all(1)
        agree = float((lg.argmax(1) == ref.argmax(1)).mean())
        ba16, babf = balanced_accuracy_score(y[f0], lg.argmax(1)), balanced_accuracy_score(y[f0], ref.argmax(1))
        md = float(np.abs(lg[fin] - ref[fin]).max()) if fin.any() else float("nan")
        peak = torch.cuda.max_memory_allocated() / 2**30 if device.type == "cuda" else None
        w16 = sum(p_.numel() * p_.element_size() for p_ in model.trunk.parameters() if not p_.requires_grad) / 2**30
        ok = agree >= 0.98 and nb == 0
        np.savez(out_p, fp16=lg.astype(np.float32), bf16=ref.astype(np.float32), rows=f0, ids=train.id.astype(str).values[f0].astype("U"), y=y[f0])
        rec = dict(done=True, rows=int(len(f0)), n_cast=n_cast, agree=agree, ba_fp16=float(ba16), ba_bf16=float(babf), max_abs_diff=md, nonfinite_rows=nb,
                   peak_gib=None if peak is None else round(peak, 3), frozen_fp16_gib=round(w16, 3), rows_per_s=round(len(f0) / max(sec, 1e-9), 2),
                   batch=CFG["predict_batch_size"], gpu=torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu", guide_ok=bool(ok))
        print(f"H8 fp16 추론 점검 (fold 0 {len(f0)}행, 얼린 백본 텐서 {n_cast}개 -> fp16 {w16:.2f}GiB, autocast fp16, 배치 {CFG['predict_batch_size']}): "
              f"argmax 일치 {agree:.4f} | BA fp16 {ba16:.4f} / bf16 {babf:.4f} | 로짓 최대 |차| {md:.4f} | NaN·inf 행 {nb} | "
              f"GPU 최대 {'-' if peak is None else f'{peak:.2f}GiB'} | {len(f0) / max(sec, 1e-9):.1f}행/초 -> 참고 기준(일치 >= 0.98, NaN·inf 0) {ok} | "
              f"저장 {out_p} | {elapsed()}", flush=True)
    except Exception as e_:  # 기록만
        rec = dict(done=True, error=repr(e_)[:300])
        print(f"H8 fp16 추론 점검 실패(기록만, 학습 결과는 그대로): {e_!r}", flush=True)
    CHECKS["H8_fp16"] = rec
    save_gpu_json()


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
    free0, _ = torch.cuda.mem_get_info()
    PROBE_MAX_GIB = round(total / 2**30 * CFG["h8_probe_mem_frac"], 2)  # H8: 상한 없음, 탐침 한도 = 전체 x 0.90
    print(f"T7 GPU {torch.cuda.get_device_name(0)} 전체 {total / 2**30:.2f}GiB, 빈 {free0 / 2**30:.2f}GiB, 메모리 상한 없음(H8), "
          f"탐침 한도 {PROBE_MAX_GIB}GiB (전체 x {CFG['h8_probe_mem_frac']})", flush=True)
    CHECKS["T7"] = dict(CHECKS.get("T7", {}), cap_set=False, no_cap=True, probe_max_gib=PROBE_MAX_GIB, total_gib=round(total / 2**30, 2), free_gib=round(free0 / 2**30, 2))

model, tok = build_classifier(base_dir, device)
_sep_len = len(tok(CFG["echo_sep"], add_special_tokens=False)["input_ids"]) if CFG["echo_input"] else 0
_ids, _st = tokenize_all(tok, train.text.values, tag="train")
t5 = dict(train_trunc0=TOK_STATS["train"]["truncated"] == 0, prefix_first=TOK_STATS["train"]["bos_first"],
          pool_mask_ok=pool_mask_check(_ids, _st, sep_len=_sep_len))
print(f"T5 train {len(train):,}행: {'사본당 383' if CFG['echo_input'] else '접두 포함 ' + str(CFG['max_len'])}토큰 넘어 잘린 지문 "
      f"{TOK_STATS['train']['truncated']}개 | 첫 토큰 {CFG['bos_id']} {t5['prefix_first']} | "
      f"풀링 마스크에 접두·패딩 없음{', 두 번째 사본만' if CFG['echo_input'] else ', 지문 토큰 전체'} {t5['pool_mask_ok']} | "
      f"지문 안 {CFG['bos_id']} {TOK_STATS['train']['prefix_inside_tokens']}개 ({TOK_STATS['train']['prefix_inside_rows']}행, 기록만) "
      f"-> {all(t5.values())}", flush=True)
CHECKS["T5"] = dict(t5, prefix_inside_train=TOK_STATS["train"]["prefix_inside_tokens"], ok=all(t5.values()))
assert all(t5.values()), f"T5 실패: {t5}"
del _ids, _st

stage1_saved = stage1_source()
lora_stage_ok = True  # Stage 1이 끝나지 않았거나(예산) 탐침이 멈추면 False
if stage1_saved is not None:
    print("저장된 Stage 1 가중치를 사용합니다:", stage1_saved)
    load_lora(model, stage1_saved)
    assert v18_apply_gpu_probe(model, tok, device, train.text.values, y, None), "탐침이 고른 설정(probe.json / L4면 probe_l4.json)이 없습니다."  # v18-H9
else:
    lora_pool, lora_w = lora_stage1_pool()
    lp_ids, _ = tokenize_all(tok, lora_pool.text.values, tag="stage1_data")  # T5 Stage 1 데이터 잘림 (기록만)
    CHECKS["T5"]["stage1_truncated"] = TOK_STATS["stage1_data"]["truncated"]
    CHECKS["T5"]["stage1_prefix_first"] = TOK_STATS["stage1_data"]["bos_first"]
    CHECKS["T5"]["stage1_prefix_inside"] = TOK_STATS["stage1_data"]["prefix_inside_tokens"]
    print(f"T5 Stage 1 데이터 {len(lora_pool):,}행: 잘린 지문 {TOK_STATS['stage1_data']['truncated']}개 (기록만) | "
          f"첫 토큰 {CFG['bos_id']} {TOK_STATS['stage1_data']['bos_first']} | 지문 안 {CFG['bos_id']} {TOK_STATS['stage1_data']['prefix_inside_tokens']}개 (기록만)",
          flush=True)
    del lp_ids
    save_gpu_json()
    lora_stage_ok = run_stage1(model, tok, device, lora_pool, lora_w)  # 탐침 → Stage 1 → 다 돌았을 때만 저장
    del lora_pool, lora_w
    gc.collect()
save_gpu_json()
if not lora_stage_ok and H6C["vm_stop"]:  # H6c: VM 끝 -> 체크포인트로 다음 VM에서 이어 함
    print(f"== H8 VM STOP == Stage 1 체크포인트 {WORK_DIR / STAGE1_CKPT} (있음 {(WORK_DIR / STAGE1_CKPT).exists()}). 다음 VM에서 같은 MODE로 이어 합니다. | {elapsed()}", flush=True)
    sys.exit(3)
if not lora_stage_ok and H8["budget_stop"]:  # H8: design.md 4장 3)
    save_gpu_json()
    print(f"== H8 BUDGET STOP == stage1_frac {CFG['stage1_frac']}에서도 예상이 {CFG['main_budget_h']}시간을 넘어 시작하지 않습니다 ({H8['frac_auto']}). | {elapsed()}", flush=True)
    sys.exit(5)
if not lora_stage_ok:
    print(f"{FAIL_MARK} LoRA 학습을 마치지 못했습니다(STAGE1 미완료 또는 탐침 멈춤). | {elapsed()}", flush=True)
    sys.exit(1)
if CFG.get("v17_stage1_end_max_loss") is not None:  # v17-H1 실패 기준(design.md 5장): 곡선 파일의 100% 점
    _v17p = [d_ for d_ in stage1_val_points() if d_["step"] == d_["n_steps"]]
    _v17l = _v17p[-1]["val_loss"] if _v17p else None
    _v17ok = _v17l is not None and math.isfinite(_v17l) and _v17l <= CFG["v17_stage1_end_max_loss"]
    print(f"v17-H1 Stage 1 끝 점검: fold 0 검증 손실 {_v17l} vs 앞 epoch 끝 {CFG['v17_stage1_end_max_loss']} -> {'Stage 2로 계속' if _v17ok else '멈춤'} | "
          f"BA {_v17p[-1]['val_ba'] if _v17p else None}", flush=True)
    CHECKS["V17_end"] = dict(val_loss=_v17l, max_loss=CFG["v17_stage1_end_max_loss"], ok=bool(_v17ok), ba=_v17p[-1]["val_ba"] if _v17p else None)
    if not _v17ok:
        save_gpu_json()
        print(f"== H8 CURVE STOP == v17-H1 Stage 1 끝 검증 손실 {_v17l} > 앞 epoch 끝 {CFG['v17_stage1_end_max_loss']}: Stage 2를 하지 않습니다"
              f"(design.md 5장, Stage 1 가중치는 남김). | {elapsed()}", flush=True)
        sys.exit(6)
if device.type == "cuda":
    torch.cuda.empty_cache()
pool = None  # 풀 메모리 풀기
TOK_CACHE.clear()
gc.collect()
stage1_state = {k: v.clone() for k, v in trainable_state(model).items()}
f0 = cv_folds[0][1]
curve = stage1_val_points()
print("Stage 1 곡선 (fold 0 540행): " + " | ".join(f"{d['frac_point']:.1%} BA {d['val_ba']:.4f} 손실 {d['val_loss']:.4f}" for d in curve), flush=True)

if ARGS.stage == "p0":
    # Stage-1만 fold 0 로짓 (S1)
    s1p = WORK_DIR / S1_LOGITS_FILE
    if s1p.exists():
        S1 = np.load(s1p)["S1"]
        print(f"저장된 Stage-1만 fold 0 로짓을 씁니다: {s1p}")
    else:
        t = time.time()
        S1 = predict_logits(model, tok, device, train.text.values[f0], tag="S1")
        np.savez(s1p, S1=S1, rows=f0)
        RUN_STATS.setdefault("predict", {})["S1"] = round((time.time() - t) / 60, 2)
    RUN_STATS.setdefault("ba", {})["S1"] = balanced_accuracy_score(y[f0], S1.argmax(1))
    print(f"Stage-1만 fold 0 단독 BA {RUN_STATS['ba']['S1']:.4f} | {elapsed()}", flush=True)
    save_gpu_json()
    Ls = {}
    for s in CFG["lora_stage2_seeds"]:
        h6c_fold_gate(0, s)  # H6c
        Ls[s], _ = stage2_fold(model, tok, device, 0, s, stage1_state, want_test=False)
        save_gpu_json()
    arrays = dict(S1=S1.astype(np.float32), **{f"L_{s}": v.astype(np.float32) for s, v in Ls.items()})
    check_t8(arrays)
    ids0 = train.id.astype(str).values[f0].astype("U")
    np.savez(P0_NPZ, ids=ids0, y=y[f0], rows=f0, labels=np.array(LABELS, dtype="U"), **arrays)
    print(f"저장: {P0_NPZ} | 키 {sorted(np.load(P0_NPZ).files)} | md5 {md5_file(P0_NPZ)} | "
          + " | ".join(f"{k} BA {balanced_accuracy_score(y[f0], v.argmax(1)):.4f}" for k, v in arrays.items()), flush=True)
    for s in Ls:  # H3: ntl_eval.py용 (oof [540 x 18], ids, y)
        if s in P0_EVAL_NPZ:
            np.savez(P0_EVAL_NPZ[s], oof=Ls[s].astype(np.float32), ids=ids0, y=y[f0])
            print(f"저장: {P0_EVAL_NPZ[s]} md5 {md5_file(P0_EVAL_NPZ[s])}", flush=True)
    if len(Ls) >= 2:
        a_, b_ = list(Ls)[:2]
        mean = ((Ls[a_] + Ls[b_]) / 2).astype(np.float32)
        np.savez(P0_MEAN_NPZ, oof=mean, ids=ids0, y=y[f0])
        RUN_STATS.setdefault("ba", {})["mean"] = balanced_accuracy_score(y[f0], mean.argmax(1))
        print(f"저장: {P0_MEAN_NPZ} (두 시드 로짓 평균, 참고) BA {RUN_STATS['ba']['mean']:.4f} md5 {md5_file(P0_MEAN_NPZ)}", flush=True)
        print(f"시드 {a_} vs {b_} fold 0 1순위 불일치율 {float((Ls[a_].argmax(1) != Ls[b_].argmax(1)).mean()):.4f}", flush=True)
else:
    seed = CFG["lora_stage2_seeds"][0]
    for k in CFG["lora_fold_subset"]:
        h6c_fold_gate(k, seed)  # H6c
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
          + f" | 저장: {MAIN_OOF} md5 {md5_file(MAIN_OOF)}")
    print(f"OOF fold = oof_v4 fold {bool((fold_of == FOLD_OF).all())}, ids = oof_v10 ids "
          f"{bool((train.id.astype(str).values == _v10['ids'].astype(str)).all())}, y = oof_v10 y {bool((y == _v10['y']).all())}, "
          f"labels = oof_v4 labels {list(_v4['labels']) == LABELS}", flush=True)
    h8_fp16_check(seed)  # H8: design.md 6장 (기록만)

RUN_STATS["total_min"] = round((time.time() - T0) / 60, 2)
RUN_STATS["peak_rss_gb"] = peak_rss_gb()
save_gpu_json()
print(f"저장: {GPU_JSON} md5 {md5_file(GPU_JSON)}")
print("T 요약: " + " | ".join(f"{k} {v.get('ok', all(x.get('ok', True) for x in v.values() if isinstance(x, dict)))}"
                             for k, v in sorted(CHECKS.items()) if isinstance(v, dict)), flush=True)
del model
gc.collect()
print(f"{DONE_MARK} | {elapsed()}", flush=True)
