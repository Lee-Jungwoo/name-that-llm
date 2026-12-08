"""v18-H6b B′·C″: 우리 V17H1 판독기(Qwen3-14B-Base 앞 27층, v17-H1 fold 어댑터 = H11 Stage 1 + 한 epoch) test 추론 — 공개 노트북 안 subprocess.
(analysis_v18/H6b_v17reader/make_v17_reader.py가 h6_h11.py에서 CFG h14의 어댑터·OOF 파일 이름 두 곳만 바꿔 만듦. 아래 설명의 "H11"은 V17H1로 읽음.)
v18-H6 원래 설명: 우리 H11 판독기(Qwen3-14B-Base 앞 27층, v15-H11 fold 어댑터) test 추론 — 공개 노트북 안 subprocess.
생성: analysis_v18/H6_public/make_h11_reader.py (원본 ntl-v16-h7-s.py md5 2d75870af7db5dc6a430dab39144860b). 가운데 함수·클래스·CFG는 그 커널의 원문입니다.
출력 npz: status(ok/skip), ids, labels(우리 순서), logits(fold 평균, 온도 전), T(H11 OOF 온도), folds, 기록 json.
"""
import argparse, gc, glob, hashlib, json, math, os, re, threading, time
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from sklearn.metrics import balanced_accuracy_score

T0 = time.time()
INPUT_ROOT = Path(os.environ.get("NTL_INPUT", "/kaggle/input"))
LABELS = ['gpt-5.5', 'gpt-5.6-luna', 'gpt-5.6-sol', 'gpt-5.6-terra', 'gpt-6-astra', 'gemini-3.1-pro-preview', 'gemini-3.6-flash', 'gemini-3.7-flash', 'gemini-3.8-flash', 'claude-fable-5', 'claude-opus-4-6', 'claude-opus-4-8', 'claude-opus-5', 'claude-sonnet-5', 'qwen3.8-max', 'glm-5.3', 'glm-5.3-flash', 'kimi-k3']
L2I = {name: i for i, name in enumerate(LABELS)}
K = len(LABELS)
H3 = dict(notes=[])
H3S_LOCK = threading.Lock()
TOK_STATS, TOK_CACHE, BAD_LOGITS = {}, {}, {}
H14_STATS, H14_BATCH, H14_TOK = {}, {}, {}
H14_STATS_LOCK, H14_TOK_LOCK = threading.Lock(), threading.Lock()


def h3k_mark(name):
    pass


def h3k_save():
    pass

# ======== 원문: CFG (v16-H7 커널) ========
CFG = dict(
    seed=42,
    n_folds=5,
    # n-gram 모델
    ngram_pool_per_label=5000,   # v8: 라벨당 Open Pool 표본 수 (v7까지 2500). 풀이 이보다 작은 라벨은 있는 만큼만 뽑힘
    ngram_pool_balance=True,     # v8: 풀 행에 라벨 균형 가중치 (풀 행 수 / 라벨 수) / (그 라벨의 풀 행 수)를 줌. 평균은 1. False면 모든 풀 행이 1.0
    ngram_train_weights=[12.0],  # 진짜 train 지문의 샘플 가중치 후보 (OOF로 선택, 풀 행은 평균 1.0). v3부터 매번 12가 뽑혀 12만 둠(blend3도 12 기준). 다시 비교하려면 [1.0, 4.0, 12.0]
    svc_c=0.1,
    stylo_alpha=0.2,             # v5의 문체 블록(v8에서 v7 위에 넣음): 블록의 행 L2 노름(TF-IDF 블록은 약 1.4). 0이면 블록 없음
    # LoRA 분류기
    use_lora=True,
    force_lora=False,            # GPU가 없어도 실행(동작 점검용)
    base_preference=["/4b-base/", "/8b-base/", "/1.7b-base/", "/0.6b-base/"],  # v16-H7: 경로 조각 경계 (14B 입력 …/14b-base/1에도 "4b-base"가 들어 있음)
    keep_layers=18,              # Qwen3 앞쪽 N개 층만 사용
    depths=[2, 4, 6, 9, 12, 15, 18],  # 풀링할 은닉 상태 깊이
    lora_r=16, lora_alpha=32, lora_dropout=0.05,
    head_lr_mult=5,              # 분류 헤드는 LoRA보다 빠르게 학습
    max_len=384, batch_size=16,
    grad_accum=1,                # 마이크로 배치 몇 개마다 가중치를 갱신할지 (실효 배치 = batch_size * grad_accum)
    echo_input=True,             # Qwen에 '지문 + 빈 줄 + 지문'을 넣고 두 번째 사본만 풀링
    lora_test="folds",           # 테스트 로짓: "folds" = fold 모델 5개 평균, "full" = train 전체로 Stage 2를 한 번 더 학습한 모델
                                 # v14-H41: v11의 "full" → "folds". full 로짓도 계산해 h41_test_logits.npz에 저장(비교용, 제출에는 쓰지 않음)
    lora_pool_mode="full",       # v9: "full" = Open Pool 전체로 Stage 1. "sample" = v8까지처럼 라벨당 lora_pool_per_label개를 match_weight 비례로 추출
    lora_pool_per_label=2500,    # lora_pool_mode="sample"일 때만 씀
    lora_pool_balance=True,      # v9: Stage 1 손실에 라벨 균형 가중치 (풀 행 수 / 라벨 수) / (그 라벨의 풀 행 수)를 줌. 평균 1. match_weight는 손실에 쓰지 않음
    lora_drop_train_prompt_ids=True,  # v9: 출처의 프롬프트 id(prompt_group의 마지막 부분)가 train prompt_id와 같은 풀 행을 Stage 1에서 뺌
    stage1_epochs=1, stage1_lr=2e-4, stage1_budget_h=14.0,  # v9: 풀 전체라 예산을 크게 잡음(v8까지 3.0). 예산은 실행 한 번 기준이고 이어 하면 다시 셈
    stage1_ckpt_min=10,          # v9: Stage 1 체크포인트 간격(분). 0이면 저장하지 않음
    stage2_epochs=2, stage2_lr=5e-5, stage2_budget_h=1.0,
    # 블렌딩
    blend_w=0.6,                 # LoRA 쪽 가중치. None이면 OOF BA가 가장 높은 값을 고름
    # 회사 게이트 (v6)
    use_gate=True,
    gate_c=1.0,                  # 회사 전용 LR의 역정규화 강도
    gate_alpha=dict(gpt=0.75, gemini=0.25, claude=0.5, glm=1.0),  # 회사 안 분포를 특화 분류기 쪽으로 옮기는 비율 (v4 OOF에서 선택). None이면 회사마다 OOF 최고값
    # DeBERTa 분류기 (v7, 세 번째 분기)
    use_deberta=True,
    deb_max_len=512,             # [CLS], [SEP] 포함 토큰 수. train 지문의 99%가 약 420토큰 이하
    deb_batch_size=8,
    deb_grad_accum=2,            # 실효 배치 16
    deb_pooling="mean",          # "mean" = 마지막 층 토큰 평균(패딩 제외), "cls" = [CLS] 자리 벡터
    deb_pool_mode="full",        # v10: "full" = Open Pool 전체로 Stage 1 (LoRA v9와 같은 행). "sample" = v9까지처럼 라벨당 deb_pool_per_label개
    deb_pool_per_label=2500,     # deb_pool_mode="sample"일 때만 씀 (LoRA와 같은 seed라 같은 표본)
    deb_pool_balance=True,       # v10: Stage 1 손실에 라벨 균형 가중치 (풀 행 수 / 라벨 수) / (그 라벨의 풀 행 수). 평균 1
    deb_drop_train_prompt_ids=True,  # v10: 출처의 프롬프트 id가 train prompt_id와 같은 풀 행을 Stage 1에서 뺌
    deb_stage1_epochs=1, deb_stage1_lr=2e-5, deb_stage1_budget_h=14.0,  # v10: 풀 전체라 예산을 크게 잡음(v9까지 2.5). 실행 한 번 기준
    deb_stage1_ckpt_min=30,      # v10: Stage 1 체크포인트 간격(분, 약 2.6GB). 0이면 저장하지 않음
    deb_amp="auto",              # v10: "auto" = cc 8 이상 bf16, T4는 fp16 autocast + GradScaler. "fp32" = v9까지의 T4 동작
    deb_val_points=[30, 10],     # v10: 학습 중 검증 손실을 재는 횟수 [Stage 1, Stage 2 fold]. Stage 1은 train 전체, fold는 그 fold의 검증 지문
    deb_stage2_epochs=2, deb_stage2_lr=1e-5, deb_stage2_budget_h=0.5,
    deb_head_lr_mult=20,         # 새로 초기화한 분류 헤드는 본체보다 빠르게 학습
    deb_warmup=0.1,              # 전체 갱신 횟수 중 warmup 비율
    deb_grad_ckpt=False,         # 메모리가 모자라면 True (대신 느려짐)
    deb_test="full",             # "full" = train 전체로 Stage 2를 한 번 더 학습한 모델, "folds" = fold 모델 5개 평균
    deb_save_folds=False,        # fold 가중치 저장 여부 (fold당 약 0.9GB). Kaggle에서 "folds"로 추론하려면 True
    # 3분기 블렌딩 (v7)
    blend3=dict(ng=0.2, lora=0.6, deb=0.2),  # 고정 가중치 (v7에서 Colab 실행의 DeBERTa OOF로 고름. v8, v9, v10도 그대로. v9의 LoRA OOF로 다시 확인: OOF 최고 0.8/0.1/0.1과 0.0026 차이, nested는 더 낮음). None이면 OOF BA가 가장 높은 조합(0.1 간격)
    # 프롬프트 중심화
    use_centering=True,
    center_strength=0.5,         # v11-H6에서는 쓰지 않음 (center_gamma="const"가 이 값 0.5와 같음)
    center_gamma="G2",           # v11-H6: 중심화 강도 γ(n_c). "const" 0.5 (v10) / "G1" 0.5·(n−1)/n / "G2" 0.5 + 0.5·(n−2)/16 (analysis_v11/H6_gamma_nc/design.md)
    cluster_distance=0.9,
    # 클래스 비율 보정 (Sinkhorn)
    use_sinkhorn=True,
    sinkhorn_rho=0.35,           # 목표 비율 = (1 - rho) * 현재 예측 비율 + rho * 균등
    sinkhorn_iters=10,
    sinkhorn_damping=0.5,        # 한 번에 남은 차이의 절반만 보정
    sinkhorn_min_rows=200,       # 지문이 적으면 비율 추정이 불안정하므로 건너뜀
    # v15-H3s: H3m L18A 판독기 (analysis_v15/H3s_kernel/design.md). 구조 값은 train_h3.py STRUCTS["L18A"]·CFG와 같음 (공통 키는 v15 값과 같음)
    struct='L18A',
    echo_sep='\n\n',
    lora_targets=['q_proj', 'k_proj', 'v_proj', 'o_proj'],
    bos_id=151643,
    pad_id=151643,
    predict_batch_size=16,
    h3k_trainable=8241170,
    h3k_n_lora=72,
    h3k_n_linear4bit=126,
    h3k_mode="nf4-bf16",         # PC 학습과 같은 bitsandbytes nf4 double quant, 계산 bf16 (R15 Colab T4 일치 0.9963·0.9926)
    h3k_seeds=[[42, 'ntl_lora_v15h3_fold{k}_s42.pt'], [1042, 'ntl_lora_v15h3_fold{k}_s1042.pt']],  # 실행 셀이 고른 구성으로 바꿈 (h3s_cfgs)
    h3k_folds=[0, 1, 2, 3, 4],
    h3k_oof_file="ntl_lora_v15h3m_s42_oof.npz",  # PC가 저장한 seed 42 OOF 로짓 (온도·게이트·OOF 점검에 씀)
    h3k_piece="ntl_lora_v15h3_oof_fold{k}_s{seed}.npz",  # fold 조각 (커밋 실행의 검증 행 다시 계산과 비교)
    h3k_stop_h=8.0,              # GPU마다: fold 모델 시작 전 '경과 + 그 GPU의 fold 모델 평균 시간'이 넘으면 남은 fold 모델을 건너뜀 (첫 모델은 항상)
    h3k_recheck=True,            # 커밋 실행에서만: GPU마다 첫 fold 모델로 그 fold 검증 행을 다시 계산해 PC 조각과 비교 (기록만)
    h3s_max_gpus=2,              # fold 모델을 나눠 돌릴 GPU 수 (T4 두 장). fold k는 GPU k % 장수
    h3s_devices=None,            # 로컬 점검용 덮어쓰기 (예: ["cpu", "cpu"])
    # v15-H3s(b′): LoRA 자리 = 판독기 앙상블 (E1 ntl_eval --readers, 게이트 입력 mix) + 게이트 뒤 clean3 X (B3k 셀 원문)
    h3s_cfgs={'ii': {'seeds': [[42, 'ntl_lora_v15h3_fold{k}_s42.pt'], [1042, 'ntl_lora_v15h3_fold{k}_s1042.pt']], 'oof_file': 'ntl_lora_v15h3m_mean2_oof.npz', 'mix': {'4B': 0.2, 'H3m': 0.8, 'H9': 0.0, 'H14': 0.0}, 'h9': False, 'h14': False, 'T_full': {'gem': 1.5, 'glm': 2.0, 'fg53': 3.0, 'fgfl': 1.5}, 'expect': {'blend': 0.652023, 'gate': 0.652028, 'sk_nox': 0.653134, 'gate_x': 0.65832, 'sk': 0.659055}, 'desc': '4B 0.200 / H3m 두 시드 fold 10개 평균 0.800 + clean3 X ((b″) 상수 그대로)'}, 'i': {'seeds': [[42, 'ntl_lora_v15h3_fold{k}_s42.pt']], 'oof_file': 'ntl_lora_v15h3m_s42_oof.npz', 'mix': {'4B': 0.2, 'H3m': 0.8, 'H9': 0.0, 'H14': 0.0}, 'h9': False, 'h14': False, 'T_full': {'gem': 1.5, 'glm': 2.0, 'fg53': 8.0, 'fgfl': 2.0}, 'expect': {'blend': 0.647571, 'gate': 0.647944, 'sk_nox': 0.651278, 'gate_x': 0.654604, 'sk': 0.657569}, 'desc': '4B 0.200 / H3m seed 42 fold 5개 평균 0.800 + clean3 X ((b″) 상수 그대로)'}, 'ii_h9': {'seeds': [[42, 'ntl_lora_v15h3_fold{k}_s42.pt'], [1042, 'ntl_lora_v15h3_fold{k}_s1042.pt']], 'oof_file': 'ntl_lora_v15h3m_mean2_oof.npz', 'mix': {'4B': 0.3333333333333333, 'H3m': 0.3333333333333333, 'H9': 0.3333333333333334, 'H14': 0.0}, 'h9': True, 'h14': False, 'T_full': {'gem': 1.5, 'glm': 1.0, 'fg53': 5.0, 'fgfl': 2.0}, 'expect': {'blend': 0.647194, 'gate': 0.652386, 'sk_nox': 0.652759, 'gate_x': 0.660902, 'sk': 0.661646}, 'desc': '4B 0.333 / H3m 두 시드 fold 10개 평균 0.333 / H9 fold 5개 평균 0.333 + clean3 X ((b″) 상수 그대로)'}, 'i_h9': {'seeds': [[42, 'ntl_lora_v15h3_fold{k}_s42.pt']], 'oof_file': 'ntl_lora_v15h3m_s42_oof.npz', 'mix': {'4B': 0.3333333333333333, 'H3m': 0.3333333333333333, 'H9': 0.3333333333333334, 'H14': 0.0}, 'h9': True, 'h14': False, 'T_full': {'gem': 1.5, 'glm': 2.0, 'fg53': 8.0, 'fgfl': 2.0}, 'expect': {'blend': 0.646453, 'gate': 0.652386, 'sk_nox': 0.652386, 'gate_x': 0.659418, 'sk': 0.659421}, 'desc': '4B 0.333 / H3m seed 42 fold 5개 평균 0.333 / H9 fold 5개 평균 0.333 + clean3 X ((b″) 상수 그대로)'}, 'ii_h14': {'seeds': [[42, 'ntl_lora_v15h3_fold{k}_s42.pt'], [1042, 'ntl_lora_v15h3_fold{k}_s1042.pt']], 'oof_file': 'ntl_lora_v15h3m_mean2_oof.npz', 'mix': {'4B': 0.0, 'H3m': 0.0, 'H9': 0.0, 'H14': 1.0}, 'h9': False, 'h14': True, 'T_full': {'gem': 1.5, 'glm': 8.0, 'fg53': 8.0, 'fgfl': 8.0}, 'expect': {'blend': 0.662419, 'gate': 0.660564, 'sk_nox': 0.66093, 'gate_x': 0.667223, 'sk': 0.666851}, 'desc': '4B 0.000 / H3m 두 시드 fold 10개 평균 0.000 / H11(14B) fold 평균 1.000 + clean3 X (E1 nested 가중)'}, 'i_h14': {'seeds': [[42, 'ntl_lora_v15h3_fold{k}_s42.pt']], 'oof_file': 'ntl_lora_v15h3m_s42_oof.npz', 'mix': {'4B': 0.0, 'H3m': 0.0, 'H9': 0.0, 'H14': 1.0}, 'h9': False, 'h14': True, 'T_full': {'gem': 1.5, 'glm': 8.0, 'fg53': 8.0, 'fgfl': 8.0}, 'expect': {'blend': 0.662419, 'gate': 0.660564, 'sk_nox': 0.66093, 'gate_x': 0.667223, 'sk': 0.666851}, 'desc': '4B 0.000 / H3m seed 42 fold 5개 평균 0.000 / H11(14B) fold 평균 1.000 + clean3 X (E1 nested 가중)'}, 'ii_h9_h14': {'seeds': [[42, 'ntl_lora_v15h3_fold{k}_s42.pt'], [1042, 'ntl_lora_v15h3_fold{k}_s1042.pt']], 'oof_file': 'ntl_lora_v15h3m_mean2_oof.npz', 'mix': {'4B': 0.0, 'H3m': 0.0, 'H9': 0.4, 'H14': 0.6}, 'h9': True, 'h14': True, 'T_full': {'gem': 1.5, 'glm': 8.0, 'fg53': 8.0, 'fgfl': 8.0}, 'expect': {'blend': 0.669443, 'gate': 0.669821, 'sk_nox': 0.670562, 'gate_x': 0.675001, 'sk': 0.677594}, 'desc': '4B 0.000 / H3m 두 시드 fold 10개 평균 0.000 / H9 fold 5개 평균 0.400 / H11(14B) fold 평균 0.600 + clean3 X (E1 nested 가중)'}, 'i_h9_h14': {'seeds': [[42, 'ntl_lora_v15h3_fold{k}_s42.pt']], 'oof_file': 'ntl_lora_v15h3m_s42_oof.npz', 'mix': {'4B': 0.0, 'H3m': 0.0, 'H9': 0.4, 'H14': 0.6}, 'h9': True, 'h14': True, 'T_full': {'gem': 1.5, 'glm': 8.0, 'fg53': 8.0, 'fgfl': 8.0}, 'expect': {'blend': 0.669443, 'gate': 0.669821, 'sk_nox': 0.670562, 'gate_x': 0.675001, 'sk': 0.677594}, 'desc': '4B 0.000 / H3m seed 42 fold 5개 평균 0.000 / H9 fold 5개 평균 0.400 / H11(14B) fold 평균 0.600 + clean3 X (E1 nested 가중)'}},
    # v16-H7: 구성 여덟. H3m 실행 셀이 ii/i, H9 실행 셀이 <그 구성>_h9, 14B 실행 셀이 <그 구성>_h14로 바꿈. mix = 판독기 가중 (몫 0은 뺌)
    # v15-H3s(b″): 구성 넷. H3m 실행 셀이 ii/i(계산 dtype)를 고르고, H9 실행 셀이 H9을 쓰면 <그 구성>_h9로 바꿈. mix = 판독기 가중 (몫 0은 뺌)
    h3s_fp16_min_agree=0.98,     # nf4 계산 fp16의 검증 행 1순위 일치(GPU마다) 기준. 못 미치면 bf16 구성 i
    h3s_budget_h=8.0,            # 고른 구성의 예상 끝 시각(H3m 추론 끝 + 나머지)이 이 안이어야 함
    h3s_rest_h=1.0,              # v15-H3s(b″): H3m 추론 뒤 남은 구간 여유 = H9 단계(몸통 올리기 + fold 5개, 추정 0.4 ~ 0.7시간) + 블렌드·게이트·교차 인코더·제출
    h3s_mix={'4B': 0.0, 'H3m': 0.0, 'H9': 0.4, 'H14': 0.6},  # 판독기 가중 (H3m·H9·14B 실행 셀이 고른 구성 값으로 다시 넣음)
    h3s_h9=dict(file="ntl_lora_v15h9_fold{k}_s42.pt", seed=42, oof_file="ntl_lora_v15h9_oof.npz", mode="fp16"),  # v15-H3s(b″): H9 fold 어댑터·OOF(bf16 Colab 계산)·몸통 방식
    h3s_h9_rest_h=0.25,          # H9 추론 뒤 남은 구간 여유 (H9 시간 예상에 더함, 예산은 h3s_budget_h)
    h14={'file': 'ntl_lora_v17h1_fold{k}_s42.pt', 'seed': 42, 'oof_file': 'ntl_lora_v17h1_oof.npz', 'mode': 'fp16-split', 'split_last_gpu0': 12, 'struct': 'L27A', 'keep_layers': 27, 'depths': [2, 4, 6, 8, 12, 16, 20, 27], 'lora_pool_mode': 'full', 'n_lora': 108, 'trainable': 14974994, 'hidden': 5120, 'layers_orig': 40, 'n_linear4bit': 189, 'bs': 16, 'tok_budget': 10240, 'h2_s_per_row': 0.3152, 'tok_files': {'ntl_v15h11_tokenizer.json': ['tokenizer.json', '3f99a313c3754208a7f3acfccadc53cd'], 'ntl_v15h11_tokenizer_config.json': ['tokenizer_config.json', '5a655ca7878bcd7dd398020de8f7df9b']}, 'tok_cmp_rows': 200},  # v16-H7: 14B(H11) fold 어댑터·OOF(bf16 Colab)·구조·몸통 방식 (mode fp16-split = 두 장 나누기, nf4-fp16 = GPU마다 하나)
    h14_rest_h=0.25,             # v16-H7: 14B 추론 뒤 남은 구간(블렌드·게이트·X·제출) 여유. 14B fold 수 = 남은 시간(h3s_budget_h − 경과 − 이 값)에 들어가는 만큼(최대 5)
    h14_min_folds=1,             # v16-H7: 시간 규칙의 fold 수가 이보다 작으면 14B를 쓰지 않음
    b3_x_beta=0.5,
    b3_x_T={'gem': 1.5, 'glm': 8.0, 'fg53': 8.0, 'fgfl': 8.0},  # 실행 셀이 고른 구성의 전체 OOF T_p로 바꿈
    b3_x_seeds=[42, 142, 242], b3_x_file="xenc_clean_seed{seed}.pt",  # R8·R11·R12 clean 교차 인코더, 세 시드 s 평균
    b3_x_max_len=640, h22_infer_batch=32,
    b3_x_pair_cap=20000, b3_x_partner_cap=8,
    b3_x_table="xenc_scores_clean_avg3.parquet",
    h3s_expect={'blend': 0.669443, 'gate': 0.669821, 'sk_nox': 0.670562, 'gate_x': 0.675001, 'sk': 0.677594},  # 실행 셀이 고른 구성 값으로 바꿈
)


# ======== 원문: LoRALinear ========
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


# ======== 원문: add_lora ========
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


# ======== 원문: make_batches ========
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


# ======== 원문: tokenize_all ========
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


# ======== 원문: collate ========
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
    return ids.to(device), mask.to(device), pool.to(device)


# ======== 원문: h3k_sync ========
def h3k_sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize()


# ======== 원문: h3k_install_bnb ========
def h3k_install_bnb():
    """bitsandbytes가 없으면 입력 데이터셋의 PyPI 공식 wheel을 인터넷 없이 설치합니다. 버전을 돌려줍니다(실패하면 예외)."""
    import importlib, importlib.util, subprocess, sys
    if importlib.util.find_spec("bitsandbytes") is None:
        hits = sorted(glob.glob(str(INPUT_ROOT / "**/bitsandbytes-*.whl"), recursive=True))
        assert hits, "bitsandbytes wheel이 입력에 없습니다."
        r = subprocess.run([sys.executable, "-m", "pip", "install", "--no-index", "--no-deps", "--quiet", hits[0]],
                           capture_output=True, text=True)
        print(f"[H3K] pip install {Path(hits[0]).name}: 종료 코드 {r.returncode} {(r.stdout + r.stderr).strip()[-300:]}", flush=True)
        assert r.returncode == 0, "bitsandbytes 설치 실패"
        importlib.invalidate_caches()
    import bitsandbytes as bnb
    return bnb.__version__


# ======== 원문: find_optional ========
def find_optional(name):
    hits = sorted(glob.glob(str(INPUT_ROOT / f"**/{name}"), recursive=True))
    return Path(hits[0]) if hits else None


# ======== 원문: elapsed ========
def elapsed():
    return f"{(time.time() - T0) / 60:.1f}분"


# ======== 원문: StyleClassifier14 ========
class StyleClassifier14(nn.Module):
    """H11(train_h11_run.py) StyleClassifier와 같은 계산·같은 파라미터 이름(trunk·norms·head). 다른 점: 몸통이 두 장에 나뉘면 깊이마다 장치를 맞추고,
    풀링 깊이 은닉 상태의 NaN·inf 수와 최대 |h|를 stats_tag 이름으로 H14_STATS에 더합니다(fp16 넘침 점검)."""

    def __init__(self, trunk, depths, n_classes, amp_dtype):
        super().__init__()
        self.trunk, self.depths, self.amp_dtype = trunk, depths, amp_dtype
        hidden = trunk.config.hidden_size
        self.norms = nn.ModuleList(nn.LayerNorm(hidden) for _ in depths)
        self.drop = nn.Dropout(0.1)
        self.head = nn.Linear(hidden * len(depths), n_classes)
        self.stats_tag = None

    def forward(self, input_ids, attention_mask, pool_mask):
        ctx = torch.autocast("cuda", dtype=self.amp_dtype) if self.amp_dtype is not None else nullcontext()
        with ctx:
            out = self.trunk(input_ids=input_ids, attention_mask=attention_mask, output_hidden_states=True, use_cache=False)
        dev = self.head.weight.device
        feats = []
        nf = torch.zeros((), dtype=torch.long, device=dev)
        mx = torch.zeros((), dtype=torch.float32, device=dev)
        for depth, norm in zip(self.depths, self.norms):
            h = out.hidden_states[depth]
            pm = pool_mask.to(h.device)
            m = pm.unsqueeze(-1).float()
            fin = torch.isfinite(h)
            pb = pm.bool().unsqueeze(-1)
            nf = nf + ((~fin) & pb).sum().to(dev)
            mx = torch.maximum(mx, torch.where(fin & pb, h.abs(), torch.zeros((), dtype=h.dtype, device=h.device)).amax().float().to(dev))
            pooled = (h.float() * m).sum(1) / m.sum(1).clamp(min=1)
            feats.append(norm(pooled.to(dev)))
        if self.stats_tag is not None:
            with H14_STATS_LOCK:
                s_ = H14_STATS.setdefault(self.stats_tag, dict(nonfinite=0, maxabs=0.0))
                s_["nonfinite"] += int(nf)
                s_["maxabs"] = max(s_["maxabs"], float(mx))
        return self.head(self.drop(torch.cat(feats, dim=-1)))


# ======== 원문: h14_find_base ========
def h14_find_base():
    """Qwen3-14B-Base 폴더 (model_type qwen3이고 경로 조각에 14b-base). NTL_H14_BASE가 있으면 그것(로컬 점검)."""
    if os.environ.get("NTL_H14_BASE"):
        return os.environ["NTL_H14_BASE"]
    for cfg_path in sorted(glob.glob(str(INPUT_ROOT / "**/config.json"), recursive=True)):
        try:
            if json.load(open(cfg_path)).get("model_type") == "qwen3" and "/14b-base/" in str(Path(cfg_path).parent) + "/":
                return str(Path(cfg_path).parent)
        except (OSError, ValueError):
            continue
    return None


# ======== 원문: h14_tokenizer ========
def h14_tokenizer(base_dir):
    """S1 msg_e924b28f49f9: Kaggle 14B tokenizer_config.json(md5 064a4c8b…)이 H11 학습 때(5a655ca7…)와 다르므로, 우리 데이터셋의 H11 토크나이저 파일 두 개
    (ntl_v15h11_tokenizer.json·ntl_v15h11_tokenizer_config.json, md5 대조)를 Kaggle 폴더의 토크나이저 쪽 파일 복사본 위에 덮어 씁니다.
    파일이 없거나 md5가 다르면 Kaggle 토크나이저 그대로 + 알림(검증 행 일치 기준이 막음). train 앞 tok_cmp_rows행의 두 토크나이저 id 차이 행 수를 기록합니다."""
    import shutil, tempfile
    from transformers import AutoTokenizer
    if "tok" in H14_TOK:
        return H14_TOK["tok"]
    tok_k = AutoTokenizer.from_pretrained(base_dir, padding_side="right")
    rec = dict(kaggle_cfg_md5=hashlib.md5(Path(f"{base_dir}/tokenizer_config.json").read_bytes()).hexdigest() if Path(f"{base_dir}/tokenizer_config.json").exists() else None)
    srcs = {f: find_optional(f) for f in _c14["tok_files"]}
    bad = {f: (str(p) if p is None else hashlib.md5(p.read_bytes()).hexdigest()) for f, p in srcs.items() if p is None or hashlib.md5(p.read_bytes()).hexdigest() != _c14["tok_files"][f][1]}
    if bad:
        msg = f"H7 14B 토크나이저: 우리 데이터셋 H11 파일 없음·md5 다름 {bad} → Kaggle 14B 토크나이저 그대로 (검증 행 일치가 막음)"
        print(f"[H7] {msg}", flush=True)
        H3.setdefault("notes", []).append(msg)
        rec.update(source="kaggle", bad=bad)
        tok = tok_k
    else:
        tmp = Path(tempfile.mkdtemp(prefix="h14_tok_"))
        for f in os.listdir(base_dir):
            if f.endswith((".json", ".txt")) and not f.startswith("model"):
                shutil.copy2(f"{base_dir}/{f}", tmp / f)
        for f, p in srcs.items():
            shutil.copy2(p, tmp / _c14["tok_files"][f][0])
        tok = AutoTokenizer.from_pretrained(tmp, padding_side="right")
        rec.update(source="dataset", dir=str(tmp), files={f: _c14["tok_files"][f][1] for f in srcs})
    n = min(_c14["tok_cmp_rows"], len(train))
    a = tok_k(list(train.text.values[:n]), add_special_tokens=False)["input_ids"]
    b = tok(list(train.text.values[:n]), add_special_tokens=False)["input_ids"]
    sep_k, sep_h = tok_k(CFG["echo_sep"], add_special_tokens=False)["input_ids"], tok(CFG["echo_sep"], add_special_tokens=False)["input_ids"]
    rec.update(cmp_rows=n, cmp_diff_rows=int(sum(x != y_ for x, y_ in zip(a, b))), sep=dict(kaggle=sep_k, used=sep_h),
               bos_pad=dict(kaggle=[tok_k.bos_token_id, tok_k.pad_token_id], used=[tok.bos_token_id, tok.pad_token_id]))
    print(f"[H7] 14B 토크나이저: {rec['source']} | Kaggle tokenizer_config md5 {rec['kaggle_cfg_md5']} | train 앞 {n}행 id 다른 행 {rec['cmp_diff_rows']} | "
          f"구분 {sep_k} / {sep_h}", flush=True)
    H14_TOK.update(tok=tok, rec=rec)
    return tok


# ======== 원문: _h14_fwd ========
def _h14_fwd(model, ids, mask, pool):
    return model(ids, mask, pool)


# ======== 원문: h14_empty_cache ========
def h14_empty_cache():
    if torch.cuda.is_available():
        for d in range(torch.cuda.device_count()):
            with torch.cuda.device(d):
                torch.cuda.empty_cache()


# ======== 원문: h14_predict_logits ========
@torch.no_grad()
def h14_predict_logits(model, tok, device, texts, tag):
    """14B 전용 예측 (S1 msg_e924b28f49f9, H2 2차 batches_budget를 옮김): 길이순 bs행 배치에서 폭(가장 긴 행) x 행 수 > tok_budget이면 반으로 계속 쪼갬.
    그래도 GPU 메모리가 모자라면(OOM) 그 배치만 반으로 나눠 다시 함(한 행이 OOM이면 예외). 전역 predict_batch_size는 건드리지 않음. 비정상 로짓 행은 0 + BAD_LOGITS."""
    model.eval()
    with H14_TOK_LOCK:
        ids_list, starts = tokenize_all(tok, texts)
    lengths = np.array([len(x) for x in ids_list])
    out = np.zeros((len(texts), K), dtype=np.float32)
    st = dict(batches=0, split_budget=0, split_oom=0, max_tokens=0, max_rows=0, budget=_c14["tok_budget"], bs=_c14["bs"])
    stack = list(make_batches(lengths, _c14["bs"], False))
    while stack:
        b = stack.pop(0)
        width = int(lengths[b].max())
        if len(b) > 1 and width * len(b) > _c14["tok_budget"]:
            h = (len(b) + 1) // 2
            stack[:0] = [b[:h], b[h:]]
            st["split_budget"] += 1
            continue
        oom = None
        try:
            ids, mask, pool = collate(ids_list, starts, b, CFG["pad_id"], device)
            out[b] = _h14_fwd(model, ids, mask, pool).float().cpu().numpy()
        except torch.OutOfMemoryError as e:
            if len(b) == 1:
                raise
            oom = str(e).splitlines()[0][:160]
        ids = mask = pool = None
        if oom is not None:
            h14_empty_cache()
            h = (len(b) + 1) // 2
            stack[:0] = [b[:h], b[h:]]
            st["split_oom"] += 1
            msg = f"H7 14B OOM ({tag}): {len(b)}행 x 폭 {width} 배치를 반으로 나눠 다시 | {oom}"
            print(f"[H7] {msg}", flush=True)
            H3.setdefault("notes", []).append(msg)
            continue
        st["batches"] += 1
        st["max_tokens"] = max(st["max_tokens"], width * len(b))
        st["max_rows"] = max(st["max_rows"], len(b))
    H14_BATCH[tag] = st
    bad = ~np.isfinite(out).all(1)
    BAD_LOGITS[tag] = BAD_LOGITS.get(tag, 0) + int(bad.sum())
    if bad.any():
        print(f"경고: [{tag}] 비정상 로짓 {bad.sum()}개는 0으로 대체합니다.", flush=True)
        out[bad] = 0
    return out


# ======== 원문: h14_timed_predict ========
def h14_timed_predict(model, tok, device, texts, tag):
    """h14_predict_logits와 걸린 초(토큰화 포함, GPU 동기화 뒤)."""
    h3k_sync(device)
    t = time.time()
    out = h14_predict_logits(model, tok, device, texts, tag)
    h3k_sync(device)
    return out, time.time() - t


# ======== 원문: h14_build ========
def h14_build(base_dir, mode, udevs):
    """H11 L27A 판독기를 올립니다. mode: fp16-split / nf4-fp16 / cpu(fp32, 점검). 돌려주는 값: model, tok, info, 입력 장치."""
    import transformers
    from transformers import AutoConfig, AutoModel, AutoTokenizer
    transformers.logging.set_verbosity_error()
    t0 = time.time()
    tok = h14_tokenizer(base_dir)
    assert tok.convert_ids_to_tokens(CFG["bos_id"]) == "<|endoftext|>" and tok.pad_token_id == CFG["pad_id"], (tok.convert_ids_to_tokens(CFG["bos_id"]), tok.pad_token_id)
    cfg = AutoConfig.from_pretrained(base_dir)
    n_orig = cfg.num_hidden_layers
    keep = min(_c14["keep_layers"], n_orig)
    cfg.num_hidden_layers = keep
    if getattr(cfg, "layer_types", None):
        cfg.layer_types = cfg.layer_types[:keep]
    kw = dict(config=cfg, attn_implementation="sdpa", output_loading_info=True)
    bnb_version, dm = None, None
    if mode == "fp16-split":
        assert len(udevs) == 2 and all(d.type == "cuda" for d in udevs), udevs
        amp = torch.float16
        with torch.device("meta"):
            _m = AutoModel.from_config(cfg)
        _names, _nl = [n for n, _ in _m.named_children()], len(_m.layers)
        del _m
        g0, g1 = udevs[0].index, udevs[1].index
        dm = {}
        for n in _names:
            if n == "layers":
                dm.update({f"layers.{i}": (g0 if i <= _c14["split_last_gpu0"] else g1) for i in range(_nl)})
            else:
                dm[n] = g1 if n == "norm" else g0
        kw.update(dtype=torch.float16, device_map=dm)
        in_dev, head_dev = udevs[0], udevs[1]
    elif mode == "nf4-fp16":
        assert len(udevs) == 1 and udevs[0].type == "cuda", udevs
        bnb_version = h3k_install_bnb()
        from transformers import BitsAndBytesConfig
        amp = torch.float16
        kw.update(quantization_config=BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=amp),
                  dtype=amp, device_map={"": udevs[0].index})
        in_dev = head_dev = udevs[0]
    else:
        assert mode == "cpu" and all(d.type == "cpu" for d in udevs), (mode, udevs)
        amp = None
        kw.update(dtype=torch.float32)
        in_dev = head_dev = udevs[0]
    t1 = time.time()
    trunk, linfo = AutoModel.from_pretrained(base_dir, **kw)
    t2 = time.time()
    trunk.norm = nn.Identity()  # 마지막 정규화는 쓰지 않음 (H11과 같음)
    torch.manual_seed(CFG["seed"])
    n_lora = add_lora(trunk, tuple(CFG["lora_targets"]))
    depths = [d for d in _c14["depths"] if d <= keep]
    model = StyleClassifier14(trunk, depths, K, amp)
    model.norms.to(head_dev)
    model.head.to(head_dev)
    model.eval()
    for d in udevs:
        h3k_sync(d)
    n4 = 0
    if mode == "nf4-fp16":
        import bitsandbytes as bnb
        n4 = sum(1 for m in trunk.modules() if isinstance(m, bnb.nn.Linear4bit))
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    unexpected = sorted(linfo["unexpected_keys"])
    left = [k for k in unexpected if not (k.startswith("lm_head") or (re.search(r"layers\.(\d+)\.", k) and int(re.search(r"layers\.(\d+)\.", k).group(1)) >= keep))]
    layer_dev = [str(next(l.parameters()).device) for l in trunk.layers]
    info = dict(mode=mode, units=[str(d) for d in udevs], base=str(base_dir), model_class=type(trunk).__name__, model_type=cfg.model_type, hidden_size=cfg.hidden_size,
                layers_orig=n_orig, keep=len(trunk.layers), n_lora=n_lora, n_linear4bit=n4, trainable=trainable, depths=depths,
                missing=len(linfo["missing_keys"]), unexpected=len(unexpected), unexpected_kept_layers=len(left), attn=trunk.config._attn_implementation,
                emb_dtype=str(trunk.embed_tokens.weight.dtype), emb_device=str(trunk.embed_tokens.weight.device), head_device=str(model.head.weight.device),
                layer_devices={d: [i for i, x in enumerate(layer_dev) if x == d] for d in sorted(set(layer_dev))}, amp=str(amp), bitsandbytes=bnb_version,
                tok_config_s=t1 - t0, read_s=t2 - t1, total_s=time.time() - t0,
                gpu_alloc_gib={str(d): torch.cuda.memory_allocated(d) / 2**30 for d in udevs if d.type == "cuda"})
    print(f"[H7] 14B 판독기 올림 ({mode}, {info['units']}): {info['model_class']} hidden {info['hidden_size']} / 원래 {n_orig}층 / 남긴 층 {info['keep']} / LoRA 층 {n_lora} / "
          f"Linear4bit {n4} / 학습 파라미터 {trainable:,} / 깊이 {depths} / 누락 키 {info['missing']} / 남는 키 {info['unexpected']} (남긴 층 것 {len(left)}) | "
          f"층 장치 { {d: (v[0], v[-1], len(v)) for d, v in info['layer_devices'].items()} } | 임베딩 {info['emb_device']} {info['emb_dtype']} | 머리 {info['head_device']} | "
          f"autocast {amp} | 읽기 {info['read_s']:.1f}초, 합 {info['total_s']:.1f}초 | GPU 할당 { {k: round(v, 2) for k, v in info['gpu_alloc_gib'].items()} }", flush=True)
    assert info["missing"] == 0 and not left, f"몸통 읽기: 누락 키 {info['missing']}, 남긴 층의 남는 키 {left[:3]}"
    if mode == "fp16-split":
        assert info["layer_devices"].get(str(udevs[0]), []) == list(range(_c14["split_last_gpu0"] + 1)) and info["head_device"] == str(udevs[1]), info["layer_devices"]
    if os.environ.get("NTL_H3K_CPU_CHECK") == "1":
        print("CPU 점검: 14B 구조 assert 끔")
    else:
        assert (info["model_type"] == "qwen3" and info["hidden_size"] == _c14["hidden"] and n_orig == _c14["layers_orig"] and info["keep"] == _c14["keep_layers"]
                and n_lora == _c14["n_lora"] and trainable == _c14["trainable"]), f"H11 L27A 구조가 아닙니다: {info}"
        if mode == "nf4-fp16":
            assert n4 == _c14["n_linear4bit"], f"Linear4bit {n4} != {_c14['n_linear4bit']}"
    return model, tok, info, in_dev


# ======== 원문: h14_load_adapter ========
def h14_load_adapter(model, path, fold):
    """H11 fold 어댑터를 얹습니다. 라벨 순서·구조(L27A)·입력 방식이 맞고 학습 파라미터 키 집합이 모델과 같아야 합니다(어긋나면 예외)."""
    ckpt = torch.load(path, map_location="cpu", weights_only=True)
    assert list(ckpt["labels"]) == LABELS, f"{path}의 라벨 순서가 노트북 LABELS와 다릅니다."
    want = {k: CFG[k] for k in ("echo_input", "echo_sep", "lora_targets", "lora_r", "lora_alpha", "max_len", "bos_id", "pad_id")}
    want.update({k: _c14[k] for k in ("struct", "keep_layers", "depths", "lora_pool_mode")})
    for key, v in want.items():
        assert ckpt["cfg"].get(key) == v, f"{path}의 {key}={ckpt['cfg'].get(key)!r}가 14B 설정 {v!r}와 다릅니다."
    assert int(ckpt["seed"]) == int(_c14["seed"]) and int(ckpt["fold"]) == int(fold), f"{path}의 seed {ckpt['seed']}·fold {ckpt['fold']} != {_c14['seed']}·{fold}"
    w_, g_ = {n for n, p in model.named_parameters() if p.requires_grad}, set(ckpt["state"])
    assert w_ == g_, f"{path}의 학습 파라미터 키가 모델과 다릅니다: 없는 것 {len(w_ - g_)}, 남는 것 {len(g_ - w_)}"
    r_ = model.load_state_dict(ckpt["state"], strict=False)
    assert not r_.unexpected_keys, r_.unexpected_keys
    model.eval()


# ======== 원문: log_softmax_np ========
def log_softmax_np(x, temperature=1.0):
    x = x / temperature
    x = x - x.max(1, keepdims=True)
    return x - np.log(np.exp(x).sum(1, keepdims=True))


# ======== 원문: best_temperature ========
def best_temperature(scores, labels, grid=(0.05, 0.1, 0.2, 0.3, 0.5, 0.75, 1, 1.5, 2, 3)):
    nll = [-log_softmax_np(scores, t)[np.arange(len(labels)), labels].mean() for t in grid]
    return grid[int(np.argmin(nll))]


# ======== v18-H6 main (새로 씀) ========
_c14 = CFG["h14"]


def _status(out, status, rec, **arrays):
    rec["status"] = status
    rec["total_s"] = time.time() - T0
    np.savez(out, status=np.array(status), rec=np.array(json.dumps(rec, ensure_ascii=False, default=str)), **arrays)
    print(f"[H6] {status}: {json.dumps(rec, ensure_ascii=False, default=str)[:1500]}", flush=True)
    print(f"== H6 H11 {status.upper()} ==", flush=True)


def main():
    global train, y, test
    ap = argparse.ArgumentParser()
    ap.add_argument("--train-csv", required=True)
    ap.add_argument("--test-csv", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--base", default="")
    ap.add_argument("--deadline", type=float, default=0.0, help="이 epoch 초까지 끝낼 fold만 시작 (0 = 없음)")
    ap.add_argument("--max-folds", type=int, default=3)
    ap.add_argument("--mode", default="fp16-split", choices=["fp16-split", "cpu"])
    ap.add_argument("--min-agree", type=float, default=0.98)
    ap.add_argument("--check-rows", type=int, default=0, help="검증 행 수 상한 (0 = fold 0 검증 행 전체)")
    a = ap.parse_args()
    rec = dict(mode=a.mode, max_folds=a.max_folds, deadline=a.deadline, min_agree=a.min_agree)
    try:
        train = pd.read_csv(a.train_csv)
        test = pd.read_csv(a.test_csv)
        y = train.model.map(L2I).values
        assert not np.isnan(y.astype(float)).any(), "train 라벨이 우리 LABELS 밖입니다."
        rec["test_rows"] = len(test)
        p_oof = find_optional(_c14["oof_file"])
        assert p_oof is not None, f"{_c14['oof_file']} 없음"
        z = np.load(p_oof)
        assert (z["ids"].astype(str) == train.id.astype(str).values).all() and (z["y"] == y).all(), "H11 OOF 순서가 train과 다릅니다."
        assert [str(v) for v in z["labels"]] == LABELS
        oof = z["oof"].astype(np.float64)
        fold_of = z["fold"].astype(int)
        T = best_temperature(oof, y)
        rec.update(oof_md5=hashlib.md5(p_oof.read_bytes()).hexdigest(), oof_ba=float(balanced_accuracy_score(y, oof.argmax(1))), T=T)
        paths = {k: find_optional(_c14["file"].format(k=k)) for k in range(5)}
        assert all(p is not None for p in paths.values()), f"H11 fold 어댑터 없음: {paths}"
        base = a.base or h14_find_base()
        assert base, "Qwen3-14B-Base 입력이 없습니다."
        if a.mode == "fp16-split":
            assert torch.cuda.device_count() >= 2, "GPU 두 장이 필요합니다."
            udevs = [torch.device("cuda:0"), torch.device("cuda:1")]
        else:
            udevs = [torch.device("cpu")]
        model, tok, info, in_dev = h14_build(base, a.mode, udevs)
        rec["build"] = {k: v for k, v in info.items() if not isinstance(v, (list, dict)) or k in ("units", "depths")}
        # 1) 검증: fold 0 어댑터로 fold 0 검증 행 → H11 OOF(bf16)와 1순위 일치
        h14_load_adapter(model, paths[0], fold=0)
        rows = np.where(fold_of == 0)[0]
        if a.check_rows:
            rows = rows[:a.check_rows]
        model.stats_tag = "chk"
        re_, s = h14_timed_predict(model, tok, in_dev, train.text.values[rows], "chk")
        model.stats_tag = None
        agree = float((re_.argmax(1) == oof[rows].argmax(1)).mean())
        st = H14_STATS.get("chk", {})
        s_row = s / max(len(rows), 1)
        rec["check"] = dict(rows=int(len(rows)), s=s, s_per_row=s_row, agree=agree, ba=float(balanced_accuracy_score(y[rows], re_.argmax(1))),
                            zero_rows=int(BAD_LOGITS.get("chk", 0)), h_nonfinite=int(st.get("nonfinite", -1)), h_maxabs=float(st.get("maxabs", float("nan"))))
        print(f"[H6] 검증 {rec['check']}", flush=True)
        if agree < a.min_agree or rec["check"]["zero_rows"] or rec["check"]["h_nonfinite"]:
            return _status(a.out, "skip", rec)
        # 2) 시간 가드 fold 루프 (fold 0은 이미 얹혀 있음)
        est = len(test) * s_row + 40.0
        rec["est_fold_s"] = est
        logits, done, skipped, dropped = {}, [], [], []
        for k in range(min(a.max_folds, 5)):
            if a.deadline and time.time() + est > a.deadline:
                skipped.append(k)
                print(f"[H6] SKIP fold {k}: 지금 + 예상 {est:.0f}초 > 마감", flush=True)
                break
            if k > 0:
                h14_load_adapter(model, paths[k], fold=k)
            tag = f"test{k}"
            model.stats_tag = tag
            out_k, sk = h14_timed_predict(model, tok, in_dev, test.text.values, tag)
            model.stats_tag = None
            st = H14_STATS.get(tag, {})
            bad = int(BAD_LOGITS.get(tag, 0)) + (int(st.get("nonfinite", 0)) != 0)
            print(f"[H6] fold {k}: {len(test)}행 {sk:.1f}초 ({sk / max(len(test), 1):.4f}초/행) 비정상 {bad} 최대 |h| {st.get('maxabs')}", flush=True)
            if bad:
                dropped.append(k)
                continue
            logits[k] = out_k
            done.append(k)
            est = max(est, sk + 40.0)
        rec.update(folds=done, skipped=skipped, dropped=dropped)
        if not done:
            return _status(a.out, "skip", rec)
        mean = np.mean([logits[k] for k in done], axis=0).astype(np.float64)
        return _status(a.out, "ok", rec, ids=test.id.astype(str).values.astype("U"), labels=np.array(LABELS), logits=mean, T=np.array(T),
                       folds=np.array(done))
    except Exception as e:  # noqa: BLE001  우리 쪽이 실패하면 공개 결과 그대로 (A와 같음)
        import traceback
        rec["error"] = f"{type(e).__name__}: {str(e)[:400]}"
        rec["trace"] = traceback.format_exc()[-1500:]
        return _status(a.out, "skip", rec)


if __name__ == "__main__":
    main()
