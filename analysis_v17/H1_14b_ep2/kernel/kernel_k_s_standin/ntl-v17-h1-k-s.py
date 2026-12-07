# ntl-v17-h1-k-s: ntl-v17-h1-k.ipynb(md5 ffd19263e7cfcdcbbcb6e98b28c3f2fa)의 코드 셀 26개를 순서대로 이은 스크립트 커널입니다. 만든 곳: analysis_v17/H1_14b_ep2/kernel/make_k.py

# ======== 노트북 셀 6 ========
# Colab 전용 준비: DeBERTa 받기, 고정판 Open Pool 확인, 경로 지정 (Kaggle에서는 건너뜀)
import os
if os.path.exists("/content") and "KAGGLE_KERNEL_RUN_TYPE" not in os.environ:
    import hashlib
    from huggingface_hub import snapshot_download
    snapshot_download("microsoft/deberta-v3-large", local_dir="/content/models/deberta-v3-large",
                      allow_patterns=["config.json", "spm.model", "tokenizer_config.json", "pytorch_model.bin"])

    # v10: Open Pool은 v9와 같은 고정판(11/25 갱신 전, 231,036행)만 씁니다. 받지 않고, 올려 둔 파일의 md5를 확인합니다.
    pool_file = "/content/data/open-pool/ntl_open_pool.parquet"
    POOL_MD5 = "10d1c13b5a9f9a8c3c2cf64a1d4508b8"
    assert os.path.exists(pool_file), f"고정판 Open Pool을 {pool_file}에 올려 두세요 (Kaggle 비공개 데이터셋 ntl-open-pool-20261118과 같은 파일)."
    with open(pool_file, "rb") as f:
        md5 = hashlib.md5(f.read()).hexdigest()
    assert md5 == POOL_MD5, f"Open Pool md5 {md5}가 고정판({POOL_MD5})과 다릅니다."
    print(f"Open Pool: {os.path.getsize(pool_file) / 1e6:.0f}MB, md5 {md5} (고정판)")

    os.makedirs("/content/out", exist_ok=True)
    os.environ.update(
        NTL_INPUT="/content/data",
        NTL_DEB_MODEL="/content/models/deberta-v3-large",
        NTL_WORK="/content/out",
        # v10: Colab에서는 DeBERTa만 학습합니다. LoRA는 v9 가중치를 제출 커널에서만 붙입니다.
        NTL_CFG='{"use_lora": false, "ngram_train_weights": [12.0]}',
        PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True",  # 메모리 조각화 완화 (torch import 전에 지정해야 함)
    )
    if os.path.exists("/content/out/ntl_deb_v10_stage1_ckpt.pt"):
        print("DeBERTa Stage 1 체크포인트가 있습니다. 그 자리에서 이어 합니다.")
    elif os.path.exists("/content/out/ntl_deb_v10_stage1.pt"):
        print("DeBERTa Stage 1 가중치가 있습니다. Stage 1을 건너뛰고 Stage 2부터 합니다.")
    else:
        print("v10: DeBERTa Stage 1을 Open Pool 전체로 처음부터 학습합니다(Colab 세션은 8시간에서 끊기므로 이어 하기가 필요할 수 있음).")


# ======== 노트북 셀 7 ========
# Colab 전용: Google Drive 연결 (Kaggle에서는 건너뜀)
import os
if os.path.exists("/content") and "KAGGLE_KERNEL_RUN_TYPE" not in os.environ:
    from google.colab import drive
    drive.mount("/content/drive")

# ======== 노트북 셀 8 ========
import gc, glob, json, math, os, re, time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scipy.sparse as sparse
from sklearn.cluster import AgglomerativeClustering
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import balanced_accuracy_score, confusion_matrix
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold
from sklearn.svm import LinearSVC

T0 = time.time()
INPUT_ROOT = Path(os.environ.get("NTL_INPUT", "/kaggle/input"))
WORK_DIR = Path(os.environ.get("NTL_WORK", "."))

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
    h3s_cfgs={'r_h9_h14_h17': {'mix': {'4B': 0.0, 'H3m': 0.0, 'H9': 0.4, 'H14': 0.3, 'H17': 0.3}, 'T_full': {'gem': 1.5, 'glm': 5.0, 'fg53': 8.0, 'fgfl': 3.0}, 'expect': {'blend': 0.667571, 'gate': 0.668688, 'sk_nox': 0.668688, 'gate_x': 0.676836, 'sk': 0.676838}, 'desc': 'H9 fold 5개 평균 0.400 / H11(14B) fold 평균 0.300 / V17H1(14B) fold 평균 0.300 + clean3 X (가중 --w 고정 (틀 점검), add)'}, 'r_h9_h14': {'mix': {'4B': 0.0, 'H3m': 0.0, 'H9': 0.5714285714285715, 'H14': 0.4285714285714286, 'H17': 0.0}, 'T_full': {'gem': 1.5, 'glm': 8.0, 'fg53': 8.0, 'fgfl': 8.0}, 'expect': {'blend': 0.668693, 'gate': 0.666848, 'sk_nox': 0.665727, 'gate_x': 0.673512, 'sk': 0.674248}, 'desc': 'H9 fold 5개 평균 0.571 / H11(14B) fold 평균 0.429 + clean3 X (가중 --w 고정 (틀 점검), add)'}, 'r_h9_h17': {'mix': {'4B': 0.0, 'H3m': 0.0, 'H9': 0.5714285714285715, 'H14': 0.0, 'H17': 0.4285714285714286}, 'T_full': {'gem': 1.5, 'glm': 1.5, 'fg53': 8.0, 'fgfl': 5.0}, 'expect': {'blend': 0.657937, 'gate': 0.661278, 'sk_nox': 0.659794, 'gate_x': 0.670169, 'sk': 0.669796}, 'desc': 'H9 fold 5개 평균 0.571 / V17H1(14B) fold 평균 0.429 + clean3 X (가중 --w 고정 (틀 점검), add)'}, 'r_h14_h17': {'mix': {'4B': 0.0, 'H3m': 0.0, 'H9': 0.0, 'H14': 0.5, 'H17': 0.5}, 'T_full': {'gem': 1.5, 'glm': 8.0, 'fg53': 8.0, 'fgfl': 2.0}, 'expect': {'blend': 0.660897, 'gate': 0.660534, 'sk_nox': 0.659421, 'gate_x': 0.666828, 'sk': 0.66609}, 'desc': 'H11(14B) fold 평균 0.500 / V17H1(14B) fold 평균 0.500 + clean3 X (가중 --w 고정 (틀 점검), add)'}, 'r_h9': {'mix': {'4B': 0.0, 'H3m': 0.0, 'H9': 1.0, 'H14': 0.0, 'H17': 0.0}, 'T_full': {'gem': 1.5, 'glm': 8.0, 'fg53': 8.0, 'fgfl': 8.0}, 'expect': {'blend': 0.644596, 'gate': 0.646078, 'sk_nox': 0.64607, 'gate_x': 0.652374, 'sk': 0.652369}, 'desc': 'H9 fold 5개 평균 1.000 + clean3 X (가중 --w 고정 (틀 점검), add)'}, 'r_h14': {'mix': {'4B': 0.0, 'H3m': 0.0, 'H9': 0.0, 'H14': 1.0, 'H17': 0.0}, 'T_full': {'gem': 1.5, 'glm': 8.0, 'fg53': 8.0, 'fgfl': 8.0}, 'expect': {'blend': 0.662419, 'gate': 0.660564, 'sk_nox': 0.66093, 'gate_x': 0.667223, 'sk': 0.666851}, 'desc': 'H11(14B) fold 평균 1.000 + clean3 X (가중 --w 고정 (틀 점검), add)'}, 'r_h17': {'mix': {'4B': 0.0, 'H3m': 0.0, 'H9': 0.0, 'H14': 0.0, 'H17': 1.0}, 'T_full': {'gem': 1.0, 'glm': 1.5, 'fg53': 8.0, 'fgfl': 2.0}, 'expect': {'blend': 0.644213, 'gate': 0.647919, 'sk_nox': 0.646811, 'gate_x': 0.657174, 'sk': 0.654954}, 'desc': 'V17H1(14B) fold 평균 1.000 + clean3 X (가중 --w 고정 (틀 점검), add)'}},
    # v17-H1: 구성 r_<판독기들>. H3m 준비 셀이 r(판독기 없음), H9·H11·V17H1 실행 셀이 쓰면 _h9·_h14·_h17을 붙임. 못 쓴 판독기는 빼고 다시 정규화한 가중
    # v16-H7: 구성 여덟. H3m 실행 셀이 ii/i, H9 실행 셀이 <그 구성>_h9, 14B 실행 셀이 <그 구성>_h14로 바꿈. mix = 판독기 가중 (몫 0은 뺌)
    # v15-H3s(b″): 구성 넷. H3m 실행 셀이 ii/i(계산 dtype)를 고르고, H9 실행 셀이 H9을 쓰면 <그 구성>_h9로 바꿈. mix = 판독기 가중 (몫 0은 뺌)
    h3s_fp16_min_agree=0.98,     # nf4 계산 fp16의 검증 행 1순위 일치(GPU마다) 기준. 못 미치면 bf16 구성 i
    h3s_budget_h=8.0,            # 고른 구성의 예상 끝 시각(H3m 추론 끝 + 나머지)이 이 안이어야 함
    h3s_rest_h=1.0,              # v15-H3s(b″): H3m 추론 뒤 남은 구간 여유 = H9 단계(몸통 올리기 + fold 5개, 추정 0.4 ~ 0.7시간) + 블렌드·게이트·교차 인코더·제출
    h3s_mix={'4B': 0.0, 'H3m': 0.0, 'H9': 0.4, 'H14': 0.3, 'H17': 0.3},  # 판독기 가중 (H9·H11·V17H1 실행 셀이 고른 구성 값으로 다시 넣음)
    h3s_h9=dict(file="ntl_lora_v15h9_fold{k}_s42.pt", seed=42, oof_file="ntl_lora_v15h9_oof.npz", mode="fp16"),  # v15-H3s(b″): H9 fold 어댑터·OOF(bf16 Colab 계산)·몸통 방식
    h3s_h9_rest_h=0.25,          # H9 추론 뒤 남은 구간 여유 (H9 시간 예상에 더함, 예산은 h3s_budget_h)
    h14={'file': 'ntl_lora_v15h11_fold{k}_s42.pt', 'seed': 42, 'oof_file': 'ntl_lora_v15h11_oof.npz', 'mode': 'fp16-split', 'split_last_gpu0': 12, 'struct': 'L27A', 'keep_layers': 27, 'depths': [2, 4, 6, 8, 12, 16, 20, 27], 'lora_pool_mode': 'full', 'n_lora': 108, 'trainable': 14974994, 'hidden': 5120, 'layers_orig': 40, 'n_linear4bit': 189, 'bs': 16, 'tok_budget': 10240, 'h2_s_per_row': 0.3152, 'tok_files': {'ntl_v15h11_tokenizer.json': ['tokenizer.json', '3f99a313c3754208a7f3acfccadc53cd'], 'ntl_v15h11_tokenizer_config.json': ['tokenizer_config.json', '5a655ca7878bcd7dd398020de8f7df9b']}, 'tok_cmp_rows': 200},  # v16-H7: 14B(H11) fold 어댑터·OOF(bf16 Colab)·구조·몸통 방식 (mode fp16-split = 두 장 나누기, nf4-fp16 = GPU마다 하나)
    h14_rest_h=0.25,             # v16-H7: 14B 추론 뒤 남은 구간(블렌드·게이트·X·제출) 여유. 14B fold 수 = 남은 시간(h3s_budget_h − 경과 − 이 값)에 들어가는 만큼(최대 5)
    h14_min_folds=1,             # v16-H7: 시간 규칙의 fold 수가 이보다 작으면 14B를 쓰지 않음
    h14_run=True,  # v17-H1: H11 셀을 돌릴지 (replace = V17H1만이면 False: 몸통을 올리지 않고 H11 없이)
    h14_next='h17',              # v17-H1: H11 뒤에 돌 14B 판독기. H11 셀의 시간 규칙이 그 fold 몫을 남겨 둠
    h17={'file': 'ntl_lora_v17h1_fold{k}_s42.pt', 'seed': 42, 'oof_file': 'ntl_lora_v17h1_oof.npz', 'mode': 'fp16-split', 'split_last_gpu0': 12, 'struct': 'L27A', 'keep_layers': 27, 'depths': [2, 4, 6, 8, 12, 16, 20, 27], 'lora_pool_mode': 'full', 'n_lora': 108, 'trainable': 14974994, 'hidden': 5120, 'layers_orig': 40, 'n_linear4bit': 189, 'bs': 16, 'tok_budget': 10240, 'h2_s_per_row': 0.3152, 'tok_files': {'ntl_v15h11_tokenizer.json': ['tokenizer.json', '3f99a313c3754208a7f3acfccadc53cd'], 'ntl_v15h11_tokenizer_config.json': ['tokenizer_config.json', '5a655ca7878bcd7dd398020de8f7df9b']}, 'tok_cmp_rows': 200},  # v17-H1: V17H1(H11 Stage 1 + 한 epoch, Colab bf16) fold 어댑터·OOF. 몸통·구조·토크나이저는 H11과 같음
    h17_run=True,
    h17_next=None,
    h17_rest_h=0.25,             # v17-H1: V17H1 추론 뒤 남은 구간 여유 (H11의 h14_rest_h와 같음)
    h17_min_folds=1,
    r22_h14_folds=3,             # v17-H1 R22(결과 전 고정, S8 반성 9회): 12B 이상은 fold 3 (0·1·2), 7~8B(H9)는 fold 5 — 판독기 수를 fold 수보다 먼저 지킴
    r22_h17_folds=3,
    r22_next_fixed_s=300.0,      # 뒤 14B 판독기 몫의 고정 부분(몸통 올리기 + 검증 540행, H7 커밋 실행 39초 + 174초 + 여유). 나머지 = fold 수 x (test 행 x 앞 판독기 검증 초/행 + 읽기)
    b3_x_beta=0.5,
    b3_x_T={'gem': 1.5, 'glm': 5.0, 'fg53': 8.0, 'fgfl': 3.0},  # 실행 셀이 고른 구성의 전체 OOF T_p로 바꿈
    b3_x_seeds=[42, 142, 242], b3_x_file="xenc_clean_seed{seed}.pt",  # R8·R11·R12 clean 교차 인코더, 세 시드 s 평균
    b3_x_max_len=640, h22_infer_batch=32,
    b3_x_pair_cap=20000, b3_x_partner_cap=8,
    b3_x_table="xenc_scores_clean_avg3.parquet",
    h3s_expect={'blend': 0.667571, 'gate': 0.668688, 'sk_nox': 0.668688, 'gate_x': 0.676836, 'sk': 0.676838},  # 실행 셀이 고른 구성 값으로 바꿈
)
CFG.update(json.loads(os.environ.get("NTL_CFG", "{}")))  # 로컬 점검용 덮어쓰기

# v15-H3s: 기록. marks = 노트북 시작부터 구간 끝까지의 초. h3s_report.json으로 저장
import threading
H3 = dict(marks={}, folds=[], skipped=[], notes=[], rerun="KAGGLE_IS_COMPETITION_RERUN" in os.environ)
H3S_LOCK = threading.Lock()


def h3k_mark(name):
    H3["marks"][name] = round(time.time() - T0, 1)
    print(f"[H3S] 구간 끝 {name}: {H3['marks'][name]:.0f}초 ({(time.time() - T0) / 60:.1f}분)", flush=True)


def h3k_save():
    with H3S_LOCK:
        with open(WORK_DIR / "h3s_report.json", "w", encoding="utf-8") as f:
            json.dump(H3, f, ensure_ascii=False, indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o))


# v15-H3s(a): B3k X 슬롯 셀(원문 그대로)이 쓰는 이름. 대리 계산은 하지 않음
B3, b3_mark, b3_save, B3_PX_ON = H3, h3k_mark, h3k_save, False
np.random.seed(CFG["seed"])

LABELS = ["gpt-5.5", "gpt-5.6-luna", "gpt-5.6-sol", "gpt-5.6-terra", "gpt-6-astra",
          "gemini-3.1-pro-preview", "gemini-3.6-flash", "gemini-3.7-flash", "gemini-3.8-flash",
          "claude-fable-5", "claude-opus-4-6", "claude-opus-4-8", "claude-opus-5", "claude-sonnet-5",
          "qwen3.8-max", "glm-5.3", "glm-5.3-flash", "kimi-k3"]
L2I = {name: i for i, name in enumerate(LABELS)}
K = len(LABELS)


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

# ======== 노트북 셀 10 ========
COMP = locate_competition_dir()
train = pd.read_csv(COMP / "train.csv")
test = pd.read_csv(COMP / "test.csv")
train["text"] = train["text"].astype(str)
test["text"] = test["text"].fillna("").astype(str)
assert set(train.model) == set(LABELS), "라벨 집합이 대회 안내와 다릅니다."

y = train.model.map(L2I).values
groups = train.prompt_id.values

pool_path = find_optional("ntl_open_pool.parquet")
pool = None
if pool_path is not None:
    import pyarrow.parquet as pq
    pool_cols = ["text", "model", "match_weight"] + [c for c in ["prompt_group"] if c in pq.ParquetFile(pool_path).schema_arrow.names]
    pool = pd.read_parquet(pool_path, columns=pool_cols)  # v9: prompt_group은 LoRA Stage 1에서만 씀
    pool = pool[pool.model.isin(LABELS)].reset_index(drop=True)
    # 검증 누수 방지: train과 같은 지문은 풀에서 제외
    norm = lambda s: re.sub(r"\W+", " ", s.lower()).strip()
    pool = pool[~pool.text.map(norm).isin(set(train.text.map(norm)))].reset_index(drop=True)

print(f"train {train.shape}, 프롬프트 {train.prompt_id.nunique()}개, test {test.shape}")
print("Open Pool:", f"{len(pool):,}개 지문" if pool is not None else "없음 (train만 사용)")
print("프롬프트당 지문 수:", train.groupby("prompt_id").size().value_counts().to_dict())
print("단어 수 분포:", train.text.str.split().str.len().describe()[["min", "50%", "max"]].to_dict())

# v14-H41: 대리 test 행(라벨 있는 풀 행, 데이터셋 ntl-h41-proxy)의 분기별 로짓을 커밋 실행에서만 계산해 저장합니다.
# 제출 경로에는 쓰지 않습니다. 실패해도 제출 경로는 그대로 가고, 로그에 "H41 PROXY FAILED"를 찍습니다.
H41_PROXY, H41_PX, H41_LORA_FOLDS = None, {}, []
H41_PROXY_ON = "KAGGLE_IS_COMPETITION_RERUN" not in os.environ and len(test) < CFG["sinkhorn_min_rows"]
if H41_PROXY_ON:
    try:
        _h41_path = find_optional("h41_proxy.parquet")
        if _h41_path is None:
            print("H41 대리: 입력에 h41_proxy.parquet이 없어 대리 계산을 건너뜁니다.")
        else:
            H41_PROXY = pd.read_parquet(_h41_path)
            H41_PROXY["text"] = H41_PROXY["text"].fillna("").astype(str)
            print(f"H41 대리: {_h41_path}, {len(H41_PROXY):,}행, 라벨 {H41_PROXY.model.nunique()}개")
    except Exception as e:  # noqa: BLE001
        H41_PROXY = None
        print(f"H41 PROXY FAILED (읽기): {type(e).__name__}: {e}")
else:
    print("H41 대리: 채점 재실행이거나 test가 커서 대리 계산을 하지 않습니다.")


def h41_proxy(key, fn):
    """대리 행 로짓 fn()을 H41_PX[key]에 둡니다(lora_folds는 덧붙임). 실패하면 대리 계산을 끄고 H41 PROXY FAILED를 찍습니다."""
    global H41_PROXY
    if H41_PROXY is None:
        return
    try:
        _t = time.time()
        out = np.asarray(fn(), dtype=np.float32)
        assert out.shape == (len(H41_PROXY), K), out.shape
        if key == "lora_folds":
            H41_PX.setdefault(key, []).append(out)
        else:
            H41_PX[key] = out
        print(f"H41 대리 {key}: {out.shape} ({time.time() - _t:.0f}초)")
    except Exception as e:  # noqa: BLE001
        H41_PROXY = None
        print(f"H41 PROXY FAILED ({key}): {type(e).__name__}: {e}")


# ---- v15-H3s: nf4 사전 점검 (n-gram 전에, GPU마다). wheel 설치 → Linear4bit(nf4, double quant, 계산 bf16) 순전파 한 번. 실패하면 멈춤
if str(CFG["h3k_mode"]).startswith("nf4"):
    import torch as _torch
    if _torch.cuda.is_available() and not CFG.get("h3s_devices"):
        try:
            import importlib, importlib.util, subprocess, sys
            if importlib.util.find_spec("bitsandbytes") is None:
                _whl = sorted(glob.glob(str(INPUT_ROOT / "**/bitsandbytes-*.whl"), recursive=True))
                assert _whl, "bitsandbytes wheel이 입력에 없습니다."
                _pr = subprocess.run([sys.executable, "-m", "pip", "install", "--no-index", "--no-deps", "--quiet", _whl[0]], capture_output=True, text=True)
                print(f"[H3S] pip install {Path(_whl[0]).name}: 종료 코드 {_pr.returncode} {(_pr.stdout + _pr.stderr).strip()[-300:]}", flush=True)
                assert _pr.returncode == 0, "bitsandbytes 설치 실패"
                importlib.invalidate_caches()
            import bitsandbytes as _bnb
            _dt = _torch.bfloat16 if CFG["h3k_mode"] == "nf4-bf16" else _torch.float16
            for _g in range(min(_torch.cuda.device_count(), CFG["h3s_max_gpus"])):
                _t = time.time()
                with _torch.cuda.device(_g):
                    _lin = _bnb.nn.Linear4bit(512, 256, bias=False, compute_dtype=_dt, compress_statistics=True, quant_type="nf4").to(f"cuda:{_g}")
                    _x = _torch.randn(16, 512, device=f"cuda:{_g}", dtype=_dt)
                    with _torch.no_grad(), _torch.autocast("cuda", dtype=_dt):
                        _o = _lin(_x)
                    _torch.cuda.synchronize(_g)
                    assert tuple(_o.shape) == (16, 256) and bool(_torch.isfinite(_o.float()).all()), f"Linear4bit 출력 {tuple(_o.shape)}"
                    _w = _bnb.functional.dequantize_4bit(_lin.weight.data, _lin.weight.quant_state).to(_dt)
                    _md = (_o.float() - (_x @ _w.t()).float()).abs().max().item()
                print(f"[H3S] nf4 사전 점검 통과 cuda:{_g}: bitsandbytes {_bnb.__version__}, torch {_torch.__version__}, {_torch.cuda.get_device_name(_g)} "
                      f"capability {_torch.cuda.get_device_capability(_g)}, 계산 {_dt}, 출력 {_o.dtype}, 풀어 곱한 값과 최대 차이 {_md:.3g}, {time.time() - _t:.1f}초", flush=True)
                del _lin, _x, _o, _w
        except Exception as e:  # noqa: BLE001
            print(f"== H3S FAIL == (nf4 사전 점검) {type(e).__name__}: {e}", flush=True)
            raise
    else:
        print("[H3S] nf4 사전 점검: GPU가 없어 건너뜀")


# ======== 노트북 셀 12 ========
plt.rcParams.update({"figure.facecolor": "#fcfcfb", "axes.facecolor": "#fcfcfb", "font.size": 9,
                     "text.color": "#0b0b0b", "axes.labelcolor": "#52514e",
                     "xtick.color": "#52514e", "ytick.color": "#0b0b0b"})
BLUES = plt.matplotlib.colors.LinearSegmentedColormap.from_list(
    "seq", ["#fcfcfb", "#cde2fb", "#86b6ef", "#3987e5", "#1c5cab", "#0d366b"])

MARKS = {"em dash —": "—", "curly apostrophe ’": "’", "curly quote “": "“", "semicolon ;": ";", "colon :": ":"}
rates = pd.DataFrame({name: train.groupby("model").text.apply(lambda s: s.str.contains(mark, regex=False).mean())
                      for name, mark in MARKS.items()}).loc[LABELS]

fig, ax = plt.subplots(figsize=(6.6, 6.2))
ax.imshow(rates.values, cmap=BLUES, vmin=0, vmax=1, aspect="auto")
ax.set_xticks(range(rates.shape[1]), rates.columns, rotation=25, ha="right")
ax.set_yticks(range(K), LABELS)
for (i, j), v in np.ndenumerate(rates.values):
    ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=8, color="#fcfcfb" if v > 0.55 else "#0b0b0b")
ax.tick_params(length=0)
for s in ax.spines.values():
    s.set_visible(False)
ax.set_title("Gemini almost never uses em dashes; Claude never uses curly quotes", loc="left", fontsize=11)
plt.tight_layout()
plt.show()

# ======== 노트북 셀 14 ========
cv_folds = list(StratifiedGroupKFold(CFG["n_folds"], shuffle=True, random_state=CFG["seed"]).split(train, y, groups))
random_folds = list(StratifiedKFold(CFG["n_folds"], shuffle=True, random_state=CFG["seed"]).split(train, y))


def quick_cv(folds):
    X = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4), sublinear_tf=True, min_df=2,
                        max_features=100_000, lowercase=False).fit_transform(train.text)
    pred = np.zeros(len(train), dtype=int)
    for a, b in folds:
        pred[b] = LinearSVC(C=0.3).fit(X[a], y[a]).predict(X[b])
    return balanced_accuracy_score(y, pred)


print(f"프롬프트 그룹 KFold BA: {quick_cv(cv_folds):.4f}")
print(f"일반 KFold BA        : {quick_cv(random_folds):.4f}")
print(f"무작위 추측 BA       : {1 / K:.4f}")

# ======== 노트북 셀 16 ========
FUNCTION_WORDS = set("""a an the and or but if while although because as so than that which who whom whose this these
those it its they them their he him his she her we us our you your i me my of in on at by for with from to into over
under about between through during not no nor is are was were be been being has have had do does did will would can
could may might must shall should very more most such only own same just also""".split())


def to_shape(s):
    return re.sub(r"[^\W\d_]+", lambda m: "X" if m[0].isupper() else "x", s)


def to_function(s):
    return " ".join(w.lower() if w.lower() in FUNCTION_WORDS or not w.isalnum() else "_"
                    for w in re.findall(r"\w+|[^\w\s]", s))


VIEWS = [
    ("char", None, dict(analyzer="char", ngram_range=(3, 5), max_features=250_000), 1.0),
    ("word", None, dict(analyzer="word", token_pattern=r"\w+|[^\w\s]", ngram_range=(1, 2), max_features=150_000), 0.7),
    ("shape", to_shape, dict(analyzer="char", ngram_range=(2, 6), max_features=60_000), 0.5),
    ("func", to_function, dict(analyzer="word", token_pattern=r"\S+", ngram_range=(1, 3), max_features=50_000), 0.5),
]


# v5: 문체 피처 27개 (analysis_intra_org/features.py의 feats와 같은 정의). v8에서 v7 위에 그대로 넣음
STYLO_FUNC = set("""a an the and or but if while although because as so than that which who whom whose this these those
it its they them their he him his she her we us our you your i me my of in on at by for with from to into over
under about between through during not no nor is are was were be been being have has had do does did will would
can could should may might must""".split())
SENT_RE = re.compile(r"(?<=[.!?])\s+")
WORD_RE = re.compile(r"[A-Za-z’']+")
CONTR_RE = re.compile(r"\b\w+(?:n['’]t|['’](?:s|re|ll|ve|d|m))\b", re.I)
NOT_BUT_RE = re.compile(r"\bnot\b[^.;:!?]{1,60}?\bbut\b", re.I)
LY_RE = re.compile(r"\b\w{3,}ly\b", re.I)


def stylo_feats(text):
    words = WORD_RE.findall(text)
    nw = max(len(words), 1)
    sents = [s for s in SENT_RE.split(text.strip()) if s]
    sl = np.array([len(WORD_RE.findall(s)) for s in sents]) if sents else np.array([nw])
    lw = [w.lower() for w in words]
    per = lambda c: 100.0 * c / nw
    win = 40
    mattr = (np.mean([len(set(lw[i:i + win])) / win for i in range(0, nw - win + 1, 5)])
             if nw > win else len(set(lw)) / nw)
    first_words = {len(WORD_RE.findall(" ".join(sents[:i]))) for i in range(len(sents))}
    caps = sum(1 for i, w in enumerate(words) if w[0].isupper() and i not in first_words and w not in ("I",))
    return [
        nw, len(sents), sl.mean(), sl.std(),                                    # 단어 수, 문장 수, 문장 길이 평균/표준편차
        np.mean([len(w) for w in words]) if words else 0,                       # 평균 단어 길이
        np.mean([len(w) >= 9 for w in words]) if words else 0,                  # 9글자 이상 단어 비율
        mattr,                                                                  # 어휘 다양도(MATTR, 창 40단어)
        np.mean([w in STYLO_FUNC for w in lw]) if lw else 0,                    # 기능어 비율
        per(text.count("—")), per(text.count(" — ")), per(text.count("–")),     # 이하 100단어당 개수
        per(text.count(";")), per(text.count(":")), per(text.count(",")),
        per(text.count("(")), per(text.count("?")),
        per(text.count("’")), per(text.count("'")),
        per(text.count("“") + text.count("”")), per(text.count('"')),
        per(len(CONTR_RE.findall(text))),                                       # 축약형
        per(sum(w in ("i", "me", "my", "we", "us", "our") for w in lw)),        # 1인칭
        per(sum(w in ("you", "your") for w in lw)),                             # 2인칭
        per(len(NOT_BUT_RE.findall(text))),                                     # not ... but
        per(len(LY_RE.findall(text))),                                          # -ly 단어
        np.mean([bool(re.match(r"(And|But|Yet|So)\b", s)) for s in sents]) if sents else 0,
        caps / nw,                                                              # 문장 첫 단어가 아닌 대문자 단어 비율
    ]


def stylo_raw(texts):
    """지문마다 27개 피처 -> log1p. 표준화는 fold마다 fit_svc에서 합니다."""
    return np.log1p(np.clip(np.array([stylo_feats(t) for t in texts], dtype=np.float64), 0, None)).astype(np.float32)


def stylo_block(S, stats):
    mu, sd = stats
    Z = np.clip((S - mu) / sd, -4, 4) * (CFG["stylo_alpha"] / np.sqrt(S.shape[1]))
    return sparse.csr_matrix(Z.astype(np.float32))


def with_stylo(X, S, stats):
    return X if stats is None else sparse.hstack([X, stylo_block(S, stats)]).tocsr()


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


class MultiViewVectorizer:
    def __init__(self):
        self.parts = []

    @staticmethod
    def _prep(fn, texts):
        return [fn(t) for t in texts] if fn else list(texts)

    def fit_transform(self, texts):
        out = []
        for _, fn, opts, weight in VIEWS:
            v = TfidfVectorizer(lowercase=False, sublinear_tf=True, min_df=2, dtype=np.float32, **opts)
            out.append(v.fit_transform(self._prep(fn, texts)) * weight)
            self.parts.append((v, fn, weight))
        return sparse.hstack(out).tocsr()

    def transform(self, texts):
        return sparse.hstack([v.transform(self._prep(fn, texts)) * w for v, fn, w in self.parts]).tocsr()


ng_pool = sample_pool(CFG["ngram_pool_per_label"])
vectorizer = MultiViewVectorizer()
if ng_pool is not None:
    X_pool = vectorizer.fit_transform(ng_pool.text)
    y_pool = ng_pool.model.map(L2I).values
    X_train = vectorizer.transform(train.text)
else:
    X_train = vectorizer.fit_transform(train.text)
    X_pool, y_pool = None, None
X_test = vectorizer.transform(test.text)
print("특성 수:", X_train.shape[1], "|", elapsed())

use_stylo = CFG["stylo_alpha"] > 0
S_train = stylo_raw(train.text) if use_stylo else None
S_test = stylo_raw(test.text) if use_stylo else None
S_pool = stylo_raw(ng_pool.text) if use_stylo and ng_pool is not None else None
if use_stylo:
    print(f"문체 피처 {S_train.shape[1]}개, alpha={CFG['stylo_alpha']} | {elapsed()}")

# v8: 풀 행 가중치. 라벨당 5,000개를 뽑으면 풀이 그보다 작은 라벨(gemini-3.7-flash, qwen3.8-max)은 표본이 적어서
# 라벨마다 풀 가중치 합이 달라집니다. 라벨 L의 풀 행에 (풀 행 수 / 라벨 수) / (L의 풀 행 수)를 줘서 합을 같게 맞춥니다.
# 평균이 1이라 train 행 가중치(12)와의 비율은 그대로입니다.
w_pool = None
if X_pool is not None:
    pool_counts = np.bincount(y_pool, minlength=K)
    if CFG["ngram_pool_balance"]:
        w_pool = (len(y_pool) / (pool_counts > 0).sum() / np.maximum(pool_counts, 1))[y_pool]
    else:
        w_pool = np.ones(len(y_pool))
    short = {LABELS[k]: int(c) for k, c in enumerate(pool_counts) if c < CFG["ngram_pool_per_label"]}
    print(f"풀 표본 {len(y_pool):,}행 (라벨당 최대 {CFG['ngram_pool_per_label']:,}개) | 라벨별 {pool_counts.tolist()}")
    print(f"  {CFG['ngram_pool_per_label']:,}개에 못 미치는 라벨: {short if short else '없음'}")
    print(f"풀 행 가중치 (라벨 균형 {'켬' if CFG['ngram_pool_balance'] else '끔'}): 최소 {w_pool.min():.4f} / 최대 {w_pool.max():.4f} "
          f"/ 평균 {w_pool.mean():.4f} | 라벨별 가중치 합 최소 {np.bincount(y_pool, weights=w_pool, minlength=K).min():,.1f} "
          f"/ 최대 {np.bincount(y_pool, weights=w_pool, minlength=K).max():,.1f}")


def fit_svc(train_idx, train_weight):
    # 문체 블록의 표준화 통계는 이 fold의 train 지문으로만 구합니다(풀은 모델마다 주제가 쏠려 있음).
    stats = None
    if use_stylo:
        St = S_train[train_idx]
        stats = (St.mean(0), St.std(0) + 1e-6)
    Xs = [with_stylo(X_train[train_idx], S_train[train_idx] if use_stylo else None, stats)]
    ys, ws = [y[train_idx]], [np.full(len(train_idx), train_weight)]
    if X_pool is not None:
        Xs.append(with_stylo(X_pool, S_pool, stats)); ys.append(y_pool); ws.append(w_pool)
    X_fit = sparse.vstack(Xs).tocsr()
    del Xs  # v8: 조립에 쓴 사본(풀 5,000개에서 약 1.6GB)을 fit 전에 놓아 줍니다.
    X_fit = X_fit.astype(np.float64)  # LinearSVC가 안에서 하는 변환을 미리 해서 float32 행렬도 놓아 줍니다(값은 같음).
    model = LinearSVC(C=CFG["svc_c"])
    model.fit(X_fit, np.concatenate(ys), sample_weight=np.concatenate(ws))
    del X_fit
    model.stylo_stats = stats
    return model


def svc_scores(model, X, S):
    return model.decision_function(with_stylo(X, S, model.stylo_stats))


def ngram_oof(train_weight):
    oof = np.zeros((len(train), K))
    for a, b in cv_folds:
        oof[b] = svc_scores(fit_svc(a, train_weight), X_train[b], S_train[b] if use_stylo else None)
    return oof


weight_grid = CFG["ngram_train_weights"] if X_pool is not None else [1.0]
oof_by_weight, ba_by_weight = {}, {}
for w in weight_grid:
    oof_by_weight[w] = ngram_oof(w)
    ba_by_weight[w] = balanced_accuracy_score(y, oof_by_weight[w].argmax(1))
    folds_ba = [balanced_accuracy_score(y[b], oof_by_weight[w][b].argmax(1)) for _, b in cv_folds]
    print(f"train 가중치 {w:>4}: OOF BA {ba_by_weight[w]:.4f} (fold별 {np.round(folds_ba, 3).tolist()}) | {elapsed()}")
ngram_w = max(ba_by_weight, key=ba_by_weight.get)
oof_ng = oof_by_weight[ngram_w]
print(f"선택한 train 가중치: {ngram_w} -> n-gram OOF BA: {ba_by_weight[ngram_w]:.4f}")

ng_full_svc = fit_svc(np.arange(len(train)), ngram_w)  # v14-H41: 대리 행 점수에도 쓰려고 변수로 받음 (값은 v11과 같음)
ng_test = svc_scores(ng_full_svc, X_test, S_test)
h41_proxy("ng", lambda: svc_scores(ng_full_svc, vectorizer.transform(H41_PROXY.text),
                                    stylo_raw(H41_PROXY.text) if use_stylo else None))  # v14-H41
del ng_full_svc
del oof_by_weight
del X_pool, ng_pool, S_pool, w_pool  # Qwen과 DeBERTa를 올리기 전에 풀 행렬을 지웁니다.
gc.collect()
if peak_rss_gb() is not None:
    print(f"n-gram 구간까지 프로세스 최대 메모리(RSS): {peak_rss_gb():.1f}GB | {elapsed()}")
h3k_mark("ngram")  # v15-H3s


# ======== 노트북 셀 18 ========
import torch
from torch import nn
from torch.nn import functional as F


def pick_device():
    if torch.cuda.is_available():
        return torch.device("cuda:0")
    if CFG["force_lora"] and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def find_base_model():
    if os.environ.get("NTL_BASE_MODEL"):
        return os.environ["NTL_BASE_MODEL"]
    found = []
    for cfg_path in glob.glob(str(INPUT_ROOT / "**/config.json"), recursive=True):
        try:
            if json.load(open(cfg_path)).get("model_type") == "qwen3":
                found.append(str(Path(cfg_path).parent))
        except (OSError, ValueError):
            continue
    for wanted in CFG["base_preference"]:
        for path in found:
            if wanted in path:
                return path
    return found[0] if found else None


class LoRALinear(nn.Module):
    def __init__(self, base, r, alpha, dropout):
        super().__init__()
        self.base = base
        self.A = nn.Linear(base.in_features, r, bias=False)
        self.B = nn.Linear(r, base.out_features, bias=False)
        nn.init.kaiming_uniform_(self.A.weight, a=math.sqrt(5))
        nn.init.zeros_(self.B.weight)
        self.scale = alpha / r
        self.drop = nn.Dropout(dropout)

    def forward(self, x):
        delta = self.B(self.A(self.drop(x.to(self.A.weight.dtype))))
        return self.base(x) + (delta * self.scale).to(x.dtype)


def add_lora(trunk, targets=("q_proj", "k_proj", "v_proj", "o_proj")):
    for p in trunk.parameters():
        p.requires_grad_(False)
    n = 0
    for module in list(trunk.modules()):
        for name, child in list(module.named_children()):
            if name in targets and isinstance(child, nn.Linear):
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
        with torch.autocast("cuda", dtype=self.amp_dtype, enabled=self.amp_dtype is not None):
            out = self.trunk(input_ids=input_ids, attention_mask=attention_mask,
                             output_hidden_states=True, use_cache=False)
        mask = pool_mask.unsqueeze(-1).float()  # echo면 두 번째 사본만, 아니면 attention_mask와 같음
        feats = []
        for depth, norm in zip(self.depths, self.norms):
            pooled = (out.hidden_states[depth].float() * mask).sum(1) / mask.sum(1).clamp(min=1)
            feats.append(norm(pooled))
        return self.head(self.drop(torch.cat(feats, dim=-1)))


def build_classifier(base_dir, device):
    import transformers
    from transformers import AutoConfig, AutoModel, AutoTokenizer
    transformers.logging.set_verbosity_error()  # 잘라낸 층에 대한 로드 경고를 숨깁니다.
    tok = AutoTokenizer.from_pretrained(base_dir, padding_side="right")
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    mc = AutoConfig.from_pretrained(base_dir)
    keep = min(CFG["keep_layers"], mc.num_hidden_layers)
    mc.num_hidden_layers, mc.use_cache = keep, False
    if getattr(mc, "layer_types", None) is not None:
        mc.layer_types = mc.layer_types[:keep]
    if device.type == "cuda":
        # T4(compute capability 7.5)는 bf16 연산이 에뮬레이션이라 느리므로 fp16을 씁니다.
        weights = torch.bfloat16 if torch.cuda.get_device_capability(0)[0] >= 8 else torch.float16
        amp = weights
    else:
        weights, amp = torch.float32, None
    trunk = AutoModel.from_pretrained(base_dir, config=mc, dtype=weights)
    trunk.norm = nn.Identity()  # 마지막 정규화는 쓰지 않고 은닉 상태를 그대로 사용
    n_lora = add_lora(trunk)
    depths = [d for d in CFG["depths"] if d <= keep]
    model = StyleClassifier(trunk, depths, K, amp).to(device)
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"LoRA 층 {n_lora}개, 학습 파라미터 {trainable:,}개, 깊이 {depths}")
    return model, tok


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


ECHO_SEP = "\n\n"


def tokenize_all(tok, texts, chunk=10000):
    """토큰 id 배열(int32) 목록과, 풀링을 시작할 위치(echo면 두 번째 사본의 시작, 아니면 0)를 돌려줍니다.
    v9: 풀 전체(약 23만 개)를 다루므로 나눠서 토크나이즈하고 int32 배열로 보관합니다(값은 v8과 같음)."""
    texts = list(texts)
    sep = tok(ECHO_SEP, add_special_tokens=False)["input_ids"] if CFG["echo_input"] else []
    out, starts = [], []
    for i in range(0, len(texts), chunk):
        enc = tok(texts[i:i + chunk], truncation=True, max_length=CFG["max_len"], add_special_tokens=False)["input_ids"]
        for ids in enc:
            ids = ids if ids else [tok.pad_token_id]
            if CFG["echo_input"]:
                out.append(np.asarray(ids + sep + ids, dtype=np.int32))
                starts.append(len(ids) + len(sep))
            else:
                out.append(np.asarray(ids, dtype=np.int32))
                starts.append(0)
    return out, np.array(starts, dtype=int)


def collate(ids_list, starts, idx, pad_id, device):
    seqs = [ids_list[i] for i in idx]
    width = max(map(len, seqs))
    ids = torch.full((len(seqs), width), pad_id, dtype=torch.long)
    mask = torch.zeros((len(seqs), width), dtype=torch.long)
    pool = torch.zeros((len(seqs), width), dtype=torch.long)
    for row, (i, s) in enumerate(zip(idx, seqs)):
        ids[row, :len(s)] = torch.from_numpy(s)
        mask[row, :len(s)] = 1
        pool[row, starts[i]:len(s)] = 1
    return ids.to(device), mask.to(device), pool.to(device)


def train_stage(model, tok, device, texts, labels, epochs, lr, budget_h, name, weights=None, ckpt_path=None):
    """weights: 행마다 손실 가중치(None이면 모두 1). ckpt_path: 주면 CFG["stage1_ckpt_min"]분마다 저장하고, 파일이 있으면 이어 합니다(v9)."""
    params = [p for p in model.parameters() if p.requires_grad]
    head_params = list(model.head.parameters()) + list(model.norms.parameters())
    head_ids = {id(p) for p in head_params}
    optim = torch.optim.AdamW([{"params": [p for p in params if id(p) not in head_ids], "lr": lr},
                               {"params": head_params, "lr": lr * CFG["head_lr_mult"]}], weight_decay=0.01)
    ids_list, starts = tokenize_all(tok, texts)
    lengths = np.array([len(s) for s in ids_list])
    accum = CFG["grad_accum"]
    n_steps = epochs * math.ceil(math.ceil(len(texts) / CFG["batch_size"]) / accum)  # 가중치 갱신 횟수
    warmup = max(1, n_steps // 20)
    sched = torch.optim.lr_scheduler.LambdaLR(
        optim, lambda s: min(1, (s + 1) / warmup) * 0.5 * (1 + math.cos(math.pi * min(1, s / n_steps))))
    use_scaler = device.type == "cuda" and model.amp_dtype == torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)
    labels = torch.tensor(np.array(labels), dtype=torch.long)
    if weights is not None:
        weights = torch.tensor(np.asarray(weights, dtype=np.float32))
        assert len(weights) == len(labels)
    start, step, skipped, running = time.time(), 0, 0, 0.0
    resume_epoch, resume_bi = 0, 0
    use_ckpt = ckpt_path is not None and CFG["stage1_ckpt_min"] > 0
    if use_ckpt and Path(ckpt_path).exists():
        ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        assert ck["n_rows"] == len(texts) and ck["n_steps"] == n_steps, (
            f"{ckpt_path}는 행 {ck['n_rows']:,}개 / {ck['n_steps']}스텝 학습의 체크포인트인데 지금은 {len(texts):,}개 / {n_steps}스텝입니다.")
        missing = model.load_state_dict(ck["state"], strict=False)
        assert not missing.unexpected_keys, missing.unexpected_keys
        optim.load_state_dict(ck["optim"])
        sched.load_state_dict(ck["sched"])
        if ck["scaler"] and scaler.is_enabled():  # bf16(L4, A100)에서는 스케일러를 쓰지 않아 상태가 비어 있음. GPU 종류가 바뀌어도 이어 할 수 있게 함
            scaler.load_state_dict(ck["scaler"])
        resume_epoch, resume_bi = ck["epoch"], ck["bi"]
        step, skipped, running = ck["step"], ck["skipped"], ck["running"]
        print(f"[{name}] 체크포인트에서 이어 하기: {step}/{n_steps} 스텝 (epoch {resume_epoch}, 마이크로 배치 {resume_bi}부터), "
              f"loss {running:.3f}", flush=True)
    last_ck = time.time()
    log_every = max(1, n_steps // (50 if use_ckpt else 10))
    model.train()
    optim.zero_grad(set_to_none=True)
    for epoch in range(resume_epoch, epochs):
        batches = make_batches(lengths, CFG["batch_size"], True, seed=CFG["seed"] + epoch)
        for bi, batch in enumerate(batches):
            if epoch == resume_epoch and bi < resume_bi:
                continue
            if time.time() - start > budget_h * 3600:
                print(f"[{name}] 시간 예산 도달, {step}/{n_steps} 스텝에서 중단")
                model.eval()
                return
            ids, mask, pool = collate(ids_list, starts, batch, tok.pad_token_id, device)
            if weights is None:
                loss = F.cross_entropy(model(ids, mask, pool), labels[batch].to(device), label_smoothing=0.05)
            else:  # v9: 가중치 평균이 1이므로 배치 크기로만 나눕니다(가중치 합으로 다시 나누지 않음).
                per_row = F.cross_entropy(model(ids, mask, pool), labels[batch].to(device), label_smoothing=0.05, reduction="none")
                loss = (per_row * weights[batch].to(device)).mean()
            if torch.isfinite(loss):
                scaler.scale(loss / accum).backward()
                running = 0.98 * running + 0.02 * loss.item() if running else loss.item()
            else:
                skipped += 1  # 이 마이크로 배치만 빼고 누적을 이어갑니다.
            if (bi + 1) % accum and bi + 1 < len(batches):
                continue
            scaler.unscale_(optim)
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            scaler.step(optim)
            scaler.update()
            sched.step()
            optim.zero_grad(set_to_none=True)
            step += 1
            if step % log_every == 0:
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


@torch.no_grad()
def predict_logits(model, tok, device, texts):
    model.eval()
    ids_list, starts = tokenize_all(tok, texts)
    lengths = np.array([len(s) for s in ids_list])
    out = np.zeros((len(texts), K), dtype=np.float32)
    for batch in make_batches(lengths, CFG["batch_size"] * 2, False):
        ids, mask, pool = collate(ids_list, starts, batch, tok.pad_token_id, device)
        out[batch] = model(ids, mask, pool).float().cpu().numpy()
    bad = ~np.isfinite(out).all(1)
    if bad.any():
        print(f"경고: 비정상 로짓 {bad.sum()}개는 0으로 대체합니다(이 지문은 n-gram 쪽 예측을 따릅니다).")
        out[bad] = 0
    return out


def trainable_state(model):
    keep = {n for n, p in model.named_parameters() if p.requires_grad}
    return {k: v.cpu() for k, v in model.state_dict().items() if k in keep}


# v9: v4 가중치(ntl_lora_fold*.pt)와 섞이지 않도록 이름을 바꿈
FOLD_FILES = [f"ntl_lora_v9_fold{k}.pt" for k in range(CFG["n_folds"])]
FULL_FILE = "ntl_lora_v9_full.pt"
STAGE1_FILE = "ntl_lora_v9_stage1.pt"
STAGE1_CKPT = "ntl_lora_v9_stage1_ckpt.pt"
LORA_OOF_FILE = "ntl_lora_v9_oof.npz"


def load_lora(model, path):
    ckpt = torch.load(path, map_location="cpu", weights_only=True)
    saved_echo = ckpt["cfg"].get("echo_input", False)
    assert saved_echo == CFG["echo_input"], (
        f"{path}는 echo_input={saved_echo}로 학습된 가중치인데 지금 설정은 {CFG['echo_input']}입니다.")
    saved_mode = ckpt["cfg"].get("lora_pool_mode", "sample")
    assert saved_mode == CFG["lora_pool_mode"], (
        f"{path}는 lora_pool_mode={saved_mode!r}로 학습된 가중치인데 지금 설정은 {CFG['lora_pool_mode']!r}입니다.")
    missing = model.load_state_dict(ckpt["state"], strict=False)
    assert not missing.unexpected_keys, missing.unexpected_keys


def cv_after_stage1(model, tok, device):
    """Stage 1 가중치에서 시작해 fold마다 Stage 2를 학습하고, OOF 로짓과 fold 평균 테스트 로짓을 돌려줍니다."""
    stage1_state = {k: v.clone() for k, v in trainable_state(model).items()}
    torch.save({"state": stage1_state, "cfg": CFG, "labels": LABELS}, WORK_DIR / STAGE1_FILE)
    s1 = predict_logits(model, tok, device, train.text.values[cv_folds[0][1]])
    print(f"stage1 fold 0 BA: {balanced_accuracy_score(y[cv_folds[0][1]], s1.argmax(1)):.4f} | {elapsed()}")
    oof, tests = np.zeros((len(train), K), dtype=np.float32), []
    for k, (a, b) in enumerate(cv_folds):
        if (WORK_DIR / FOLD_FILES[k]).exists():  # v9: 이어 하기. 이 실행 폴더에 이미 저장된 fold는 다시 학습하지 않음
            print(f"fold {k}: 저장된 가중치 {WORK_DIR / FOLD_FILES[k]}를 사용합니다.")
            load_lora(model, WORK_DIR / FOLD_FILES[k])
        else:
            model.load_state_dict(stage1_state, strict=False)
            train_stage(model, tok, device, train.text.values[a].tolist(), y[a],
                        CFG["stage2_epochs"], CFG["stage2_lr"], CFG["stage2_budget_h"], f"stage2-fold{k}")
            torch.save({"state": trainable_state(model), "cfg": CFG, "labels": LABELS}, WORK_DIR / FOLD_FILES[k])
        oof[b] = predict_logits(model, tok, device, train.text.values[b])
        tests.append(predict_logits(model, tok, device, test.text.values))
        print(f"fold {k}: LoRA BA {balanced_accuracy_score(y[b], oof[b].argmax(1)):.4f} | {elapsed()}")
    return oof, np.mean(tests, axis=0)


def cv_from_saved(model, tok, device, paths):
    """저장된 fold 가중치로 OOF와 테스트 로짓만 계산합니다 (재학습 없음)."""
    oof, tests = np.zeros((len(train), K), dtype=np.float32), []
    for k, ((_, b), p) in enumerate(zip(cv_folds, paths)):
        load_lora(model, p)
        oof[b] = predict_logits(model, tok, device, train.text.values[b])
        tests.append(predict_logits(model, tok, device, test.text.values))
        h41_proxy("lora_folds", lambda: predict_logits(model, tok, device, H41_PROXY.text.values))  # v14-H41
    H41_LORA_FOLDS[:] = tests  # v14-H41: fold별 test 로짓 (h41_test_logits.npz의 lora_folds)
    return oof, np.mean(tests, axis=0)


def full_test_logits(model, tok, device):
    """train 전체로 Stage 2를 학습한 모델의 테스트 로짓. 저장된 FULL_FILE이 있으면 불러오기만 합니다."""
    saved = find_optional(FULL_FILE)
    if saved is None and (WORK_DIR / FULL_FILE).exists():  # v9: 이어 하기. 이 실행 폴더에 이미 저장된 전체 학습 가중치도 다시 학습하지 않음
        saved = WORK_DIR / FULL_FILE
    if saved is not None:
        print("저장된 전체 학습 가중치를 사용합니다:", saved)
        load_lora(model, saved)
    else:
        # v9: fold 가중치를 입력 데이터셋에서 읽은 실행(cv_from_saved)에서는 Stage 1 가중치가 실행 폴더가 아니라 입력에 있음
        stage1_path = WORK_DIR / STAGE1_FILE if (WORK_DIR / STAGE1_FILE).exists() else find_optional(STAGE1_FILE)
        assert stage1_path is not None, f"{STAGE1_FILE}가 없어 전체 학습 모델을 만들 수 없습니다."
        load_lora(model, stage1_path)
        train_stage(model, tok, device, train.text.tolist(), y,
                    CFG["stage2_epochs"], CFG["stage2_lr"], CFG["stage2_budget_h"], "stage2-full")
        torch.save({"state": trainable_state(model), "cfg": CFG, "labels": LABELS}, WORK_DIR / FULL_FILE)
    return predict_logits(model, tok, device, test.text.values)


def lora_stage1_pool():
    """v9: Stage 1 데이터와 행 가중치. lora_pool_mode="full"이면 풀 전체, "sample"이면 v8까지와 같은 추출."""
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
    w = None
    if CFG["lora_pool_balance"]:
        w = (len(yl) / (counts > 0).sum() / np.maximum(counts, 1))[yl]
        sums = np.bincount(yl, weights=w, minlength=K)
        print(f"Stage 1 행 가중치(라벨 균형): 최소 {w.min():.3f} / 최대 {w.max():.3f} / 평균 {w.mean():.3f} | "
              f"라벨별 가중치 합 {sums.min():,.1f} ~ {sums.max():,.1f}")
    print(f"Stage 1 데이터 ({CFG['lora_pool_mode']}): {len(lp):,}행 | 라벨별 최소 {counts.min():,} / 최대 {counts.max():,} | "
          + ", ".join(f"{LABELS[k]} {c:,}" for k, c in enumerate(counts)))
    return lp, w


# ======== 노트북 셀 19 ========
# v17-H1: 4B(v9 LoRA) 추론을 뺌 (v16-H7 nested 가중 0). 4B 몸통·어댑터를 읽지 않습니다.
# lora_oof·lora_test는 모양만 같은 0 행렬(자리 표시): 판독기 섞기(5장 셀)에서 몫 0이라 빠지고, 게이트·X 셀의 'LoRA 있음' 조건만 그대로 둡니다.
holdout_idx = cv_folds[0][1]  # v3(fold 0 홀드아웃)과 비교할 때 씁니다.
device = pick_device()
base_dir = None
run_lora = False
lora_oof = np.zeros((len(train), K), dtype=np.float32)
lora_test = np.zeros((len(test), K), dtype=np.float32)
print(f"device={device} | v17-H1: 4B 추론 뺌 (lora_oof·lora_test = 0 자리 표시, 몫 0) | {elapsed()}")


# ======== 노트북 셀 21 ========
# v11-H4 제출: DeBERTa 가중치만 H4로 (v10: ntl_deb_v10_*)
DEB_STAGE1_FILE, DEB_FULL_FILE, DEB_OOF_FILE = "ntl_deb_v11h4_stage1.pt", "ntl_deb_v11h4_full.pt", "ntl_deb_v11h4_oof.npz"
DEB_STAGE1_CKPT, DEB_OOF_PARTIAL, DEB_CURVE_FILE = "ntl_deb_v10_stage1_ckpt.pt", "ntl_deb_v10_oof_partial.npz", "deb_curve.csv"
DEB_FOLD_FILES = [f"ntl_deb_v10_fold{k}.pt" for k in range(CFG["n_folds"])]
DEB_BASE_DIR = "ntl_deb_base"  # 토크나이저와 config만 (가중치 없음)


def has_weights(d):
    d = Path(d)
    return any(d.glob("*.safetensors")) or any(d.glob("pytorch_model*.bin"))


def find_deberta():
    """DeBERTa 폴더를 찾습니다. 사전학습 가중치가 있는 폴더를 먼저, 없으면 구조만 저장한 ntl_deb_base를 씁니다."""
    if os.environ.get("NTL_DEB_MODEL"):
        return os.environ["NTL_DEB_MODEL"]
    found = []
    for cfg_path in glob.glob(str(INPUT_ROOT / "**/config.json"), recursive=True):
        try:
            if json.load(open(cfg_path)).get("model_type") == "deberta-v2":  # DeBERTa-v3도 이 이름을 씁니다.
                found.append(str(Path(cfg_path).parent))
        except (OSError, ValueError):
            continue
    found.sort(key=lambda d: (not has_weights(d), "large" not in d))
    return found[0] if found else None


class DebertaClassifier(nn.Module):
    def __init__(self, backbone, n_classes, pooling, amp_dtype):
        super().__init__()
        self.backbone, self.pooling, self.amp_dtype = backbone, pooling, amp_dtype
        self.drop = nn.Dropout(0.1)
        self.head = nn.Linear(backbone.config.hidden_size, n_classes)

    def forward(self, input_ids, attention_mask):
        with torch.autocast("cuda", dtype=self.amp_dtype, enabled=self.amp_dtype is not None):
            h = self.backbone(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
        h = h.float()
        if self.pooling == "cls":
            z = h[:, 0]
        else:
            m = attention_mask.unsqueeze(-1).float()
            z = (h * m).sum(1) / m.sum(1).clamp(min=1)
        return self.head(self.drop(z))


def build_deberta(base_dir, device):
    import transformers
    from transformers import AutoConfig, AutoModel, AutoTokenizer
    transformers.logging.set_verbosity_error()
    try:
        tok = AutoTokenizer.from_pretrained(base_dir)
    except Exception as e:
        # 학습(Colab)과 추론(Kaggle)의 transformers 버전이 다르면 저장된 tokenizer_config.json을 못 읽을 수 있습니다
        # (5.x에서 저장한 것을 4.x에서 읽으면 AttributeError). tokenizer.json을 직접 읽으면 토큰 id가 학습 때와 같습니다.
        from transformers import PreTrainedTokenizerFast
        print(f"AutoTokenizer 로드 실패({type(e).__name__}): tokenizer.json을 직접 읽습니다.")
        tok = PreTrainedTokenizerFast(tokenizer_file=str(Path(base_dir) / "tokenizer.json"), pad_token="[PAD]",
                                      cls_token="[CLS]", sep_token="[SEP]", unk_token="[UNK]", mask_token="[MASK]")
    if has_weights(base_dir):
        backbone = AutoModel.from_pretrained(base_dir)
    else:
        backbone = AutoModel.from_config(AutoConfig.from_pretrained(base_dir))  # 학습한 가중치로 곧 덮어씁니다.
    backbone = backbone.float()
    if CFG["deb_grad_ckpt"]:
        backbone.gradient_checkpointing_enable()
    # v10: T4(cc 7.5)에서도 fp16 autocast. 가중치는 fp32 그대로이고 학습에서는 GradScaler를 씁니다. "fp32"면 v9까지와 같음
    amp = None
    if device.type == "cuda" and CFG["deb_amp"] != "fp32":
        assert CFG["deb_amp"] == "auto", CFG["deb_amp"]
        amp = torch.bfloat16 if torch.cuda.get_device_capability(0)[0] >= 8 else torch.float16
    model = DebertaClassifier(backbone, K, CFG["deb_pooling"], amp).to(device)
    n = sum(p.numel() for p in model.parameters())
    print(f"DeBERTa: {base_dir} | 파라미터 {n:,}개 (전부 학습) | 연산 정밀도 {amp or torch.float32} | 풀링 {CFG['deb_pooling']}")
    return model, tok


def deb_tokenize(tok, texts, chunk=10000):
    """v10: 풀 전체(약 23만 개)를 다루므로 나눠서 토크나이즈하고 int32 배열로 보관합니다(값은 v9와 같음)."""
    texts, out = list(texts), []
    for i in range(0, len(texts), chunk):
        out += [np.asarray(s, dtype=np.int32) for s in
                tok(texts[i:i + chunk], truncation=True, max_length=CFG["deb_max_len"])["input_ids"]]
    return out


def deb_collate(ids_list, idx, pad_id, device):
    seqs = [ids_list[i] for i in idx]
    width = max(map(len, seqs))
    ids = torch.full((len(seqs), width), pad_id, dtype=torch.long)
    mask = torch.zeros((len(seqs), width), dtype=torch.long)
    for row, s in enumerate(seqs):
        ids[row, :len(s)] = torch.from_numpy(s)
        mask[row, :len(s)] = 1
    return ids.to(device), mask.to(device)


def deb_val_loss(model, tok, device, val_ids, val_y):
    """검증 손실(label smoothing·가중치 없는 평균 cross-entropy, 온도 1)과 BA. 학습 중 기록용(v10)."""
    logits = deb_predict(model, tok, device, None, ids_list=val_ids).astype(np.float64)
    lp = logits - logits.max(1, keepdims=True)
    lp -= np.log(np.exp(lp).sum(1, keepdims=True))
    return float(-lp[np.arange(len(val_y)), val_y].mean()), float(balanced_accuracy_score(val_y, logits.argmax(1)))


def deb_train_stage(model, tok, device, texts, labels, epochs, lr, budget_h, name, weights=None, ckpt_path=None, val=None,
                    val_points=10):
    """한 단계를 학습합니다. 끝까지 학습하면 True, 시간 예산이나 NTL_STOP_AT에 걸려 멈추면 False를 돌려줍니다.
    v10: weights = 행마다 손실 가중치(None이면 모두 1). ckpt_path를 주면 CFG["deb_stage1_ckpt_min"]분마다(그리고 멈출 때) 저장하고,
    파일이 있으면 이어 합니다. val = (지문, 라벨)이면 val_points번 검증 손실을 재서 WORK_DIR/deb_curve.csv에 씁니다."""
    head_params = list(model.head.parameters())
    head_ids = {id(p) for p in head_params}
    body_params = [p for p in model.parameters() if id(p) not in head_ids]
    optim = torch.optim.AdamW([{"params": body_params, "lr": lr},
                               {"params": head_params, "lr": lr * CFG["deb_head_lr_mult"]}], weight_decay=0.01)
    scaler = torch.amp.GradScaler("cuda", enabled=model.amp_dtype == torch.float16)
    ids_list = deb_tokenize(tok, texts)
    lengths = np.array([len(s) for s in ids_list])
    bs, accum = CFG["deb_batch_size"], CFG["deb_grad_accum"]
    n_steps = epochs * math.ceil(math.ceil(len(texts) / bs) / accum)  # 가중치 갱신 횟수
    warmup = max(1, int(n_steps * CFG["deb_warmup"]))
    sched = torch.optim.lr_scheduler.LambdaLR(
        optim, lambda s: min(1, (s + 1) / warmup) * 0.5 * (1 + math.cos(math.pi * min(1, s / n_steps))))
    labels = torch.tensor(np.asarray(labels), dtype=torch.long)
    if weights is not None:
        weights = torch.tensor(np.asarray(weights, dtype=np.float32))
        assert len(weights) == len(labels)
    val_ids, val_y = (deb_tokenize(tok, val[0]), np.asarray(val[1])) if val is not None else (None, None)
    val_every = max(1, n_steps // max(1, val_points))
    curve = WORK_DIR / DEB_CURVE_FILE
    start, step, skipped, overflow, running = time.time(), 0, 0, 0, 0.0
    resume_epoch, resume_bi = 0, 0
    use_ckpt = ckpt_path is not None and CFG["deb_stage1_ckpt_min"] > 0
    stop_at = float(os.environ.get("NTL_STOP_AT", "inf"))

    def save_ckpt(epoch, bi):
        opt_sd = optim.state_dict()
        opt_sd["state"] = {k: {n: (v.to(torch.bfloat16) if n != "step" and v.is_floating_point() else v).cpu()
                               for n, v in st.items()} for k, st in opt_sd["state"].items()}
        torch.save({"state": deb_state(model), "optim": opt_sd, "sched": sched.state_dict(), "scaler": scaler.state_dict(),
                    "epoch": epoch, "bi": bi, "step": step, "skipped": skipped, "overflow": overflow, "running": float(running),
                    "n_rows": len(texts), "n_steps": n_steps}, str(ckpt_path) + ".tmp")
        os.replace(str(ckpt_path) + ".tmp", ckpt_path)
        del opt_sd
        gc.collect()

    def log_curve(val_loss=None, val_ba=None):
        new = not curve.exists()
        with open(curve, "a") as f:
            if new:
                f.write("stage,step,n_steps,train_loss,val_loss,val_ba,minutes,skipped,overflow\n")
            f.write(f"{name},{step},{n_steps},{running:.5f},{'' if val_loss is None else f'{val_loss:.5f}'},"
                    f"{'' if val_ba is None else f'{val_ba:.5f}'},{(time.time() - start) / 60:.2f},{skipped},{overflow}\n")

    def do_val():
        if val is None:
            log_curve()
            return
        vl, vb = deb_val_loss(model, tok, device, val_ids, val_y)
        model.train()
        log_curve(vl, vb)
        print(f"[{name}] val {step}/{n_steps}: loss {vl:.4f}, BA {vb:.4f} (train loss {running:.3f}) | {(time.time() - start) / 60:.1f}분", flush=True)

    if use_ckpt and Path(ckpt_path).exists():
        ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        assert ck["n_rows"] == len(texts) and ck["n_steps"] == n_steps, (
            f"{ckpt_path}는 행 {ck['n_rows']:,}개 / {ck['n_steps']}스텝 학습의 체크포인트인데 지금은 {len(texts):,}개 / {n_steps}스텝입니다.")
        model.load_state_dict(ck["state"])
        optim.load_state_dict(ck["optim"])  # 모멘트는 파라미터 dtype(fp32)으로 되돌아감
        sched.load_state_dict(ck["sched"])
        if ck["scaler"] and scaler.is_enabled():
            scaler.load_state_dict(ck["scaler"])
        resume_epoch, resume_bi = ck["epoch"], ck["bi"]
        step, skipped, overflow, running = ck["step"], ck["skipped"], ck.get("overflow", 0), ck["running"]
        del ck
        gc.collect()
        print(f"[{name}] 체크포인트에서 이어 하기: {step}/{n_steps} 스텝 (epoch {resume_epoch}, 마이크로 배치 {resume_bi}부터), "
              f"loss {running:.3f}", flush=True)
    model.train()
    if step == 0:
        do_val()  # 시작점 (Stage 2는 Stage 1 모델의 검증 손실)
    last_ck = time.time()
    log_every = max(1, n_steps // (50 if use_ckpt else 10))
    optim.zero_grad(set_to_none=True)
    for epoch in range(resume_epoch, epochs):
        batches = make_batches(lengths, bs, True, seed=CFG["seed"] + epoch)
        for bi, batch in enumerate(batches):
            if epoch == resume_epoch and bi < resume_bi:
                continue
            if bi % accum == 0 and (time.time() - start > budget_h * 3600 or time.time() > stop_at):
                # 누적 경계에서만 멈춥니다(gradient가 비어 있을 때). 체크포인트는 마이크로 배치 bi부터 이어 하도록 저장합니다.
                why = "시간 예산" if time.time() - start > budget_h * 3600 else "NTL_STOP_AT"
                if use_ckpt:
                    save_ckpt(epoch, bi)
                    print(f"[{name}] {why} 도달: {step}/{n_steps} 스텝에서 체크포인트를 저장하고 멈춤 | {(time.time() - start) / 60:.1f}분", flush=True)
                else:
                    print(f"[{name}] {why} 도달, {step}/{n_steps} 스텝에서 중단")
                model.eval()
                return False
            ids, mask = deb_collate(ids_list, batch, tok.pad_token_id, device)
            if weights is None:
                loss = F.cross_entropy(model(ids, mask), labels[batch].to(device), label_smoothing=0.05)
            else:  # 가중치 평균이 1이므로 배치 크기로만 나눕니다(LoRA v9와 같음).
                per_row = F.cross_entropy(model(ids, mask), labels[batch].to(device), label_smoothing=0.05, reduction="none")
                loss = (per_row * weights[batch].to(device)).mean()
            if torch.isfinite(loss):
                scaler.scale(loss / accum).backward()
                running = 0.98 * running + 0.02 * loss.item() if running else loss.item()
            else:
                skipped += 1
            if (bi + 1) % accum and bi + 1 < len(batches):
                continue
            scaler.unscale_(optim)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scale_before = scaler.get_scale() if scaler.is_enabled() else None
            scaler.step(optim)  # gradient에 inf/NaN이 있으면 갱신을 건너뛰고 scale을 줄임
            scaler.update()
            if scaler.is_enabled() and scaler.get_scale() < scale_before:
                overflow += 1
            sched.step()
            optim.zero_grad(set_to_none=True)
            step += 1
            if step % log_every == 0:
                print(f"[{name}] {step}/{n_steps} loss {running:.3f} | {(time.time() - start) / 60:.1f}분 | 건너뜀 {skipped}, "
                      f"fp16 overflow {overflow}" + (f", scale {scaler.get_scale():.0f}" if scaler.is_enabled() else ""), flush=True)
            if step % val_every == 0 or step == n_steps:
                do_val()
            if use_ckpt and time.time() - last_ck > CFG["deb_stage1_ckpt_min"] * 60 and bi + 1 < len(batches):
                save_ckpt(epoch, bi + 1)  # 가중치 갱신 직후라 누적 중간이 아님. 다음 실행은 마이크로 배치 bi + 1부터
                last_ck = time.time()
                print(f"[{name}] 체크포인트 저장: {step}/{n_steps} 스텝 | {(time.time() - start) / 60:.1f}분", flush=True)
    print(f"[{name}] 완료: {step}스텝, 비정상 손실로 건너뜀 {skipped}회, fp16 overflow로 건너뛴 갱신 {overflow}회, "
          f"{(time.time() - start) / 60:.1f}분", flush=True)
    model.eval()
    return True


@torch.no_grad()
def deb_predict(model, tok, device, texts, ids_list=None):
    model.eval()
    ids_list = deb_tokenize(tok, texts) if ids_list is None else ids_list
    lengths = np.array([len(s) for s in ids_list])
    out = np.zeros((len(ids_list), K), dtype=np.float32)
    for batch in make_batches(lengths, CFG["deb_batch_size"] * 4, False):
        ids, mask = deb_collate(ids_list, batch, tok.pad_token_id, device)
        out[batch] = model(ids, mask).float().cpu().numpy()
    bad = ~np.isfinite(out).all(1)
    if bad.any():
        print(f"경고: DeBERTa 비정상 로짓 {bad.sum()}개는 0으로 대체합니다.")
        out[bad] = 0
    return out


def deb_state(model, half=True):
    return {k: (v.half() if half and v.is_floating_point() else v).detach().cpu().clone()
            for k, v in model.state_dict().items()}


def save_deb(model, name):
    cfg = {k: v for k, v in CFG.items() if k.startswith("deb_")}
    torch.save({"state": deb_state(model), "cfg": cfg, "labels": LABELS}, WORK_DIR / name)


def load_deb(model, path):
    ckpt = torch.load(path, map_location="cpu", weights_only=True)
    assert ckpt["labels"] == LABELS, f"{path}의 라벨 순서가 다릅니다."
    assert ckpt["cfg"]["deb_pooling"] == CFG["deb_pooling"], (
        f"{path}는 deb_pooling={ckpt['cfg']['deb_pooling']}로 학습됐는데 지금 설정은 {CFG['deb_pooling']}입니다.")
    saved_mode = ckpt["cfg"].get("deb_pool_mode", "sample")  # v7 가중치에는 이 값이 없음
    assert saved_mode == CFG["deb_pool_mode"], (
        f"{path}는 deb_pool_mode={saved_mode!r}로 학습된 가중치인데 지금 설정은 {CFG['deb_pool_mode']!r}입니다.")
    model.load_state_dict(ckpt["state"])  # 전부 학습했으므로 strict


def deb_cv(model, tok, device):
    """현재(Stage 1) 가중치에서 fold마다 Stage 2를 학습해 OOF 로짓을 만들고, 설정에 따라 테스트 로짓을 돌려줍니다."""
    stage1 = deb_state(model, half=False)  # CPU에 fp32로 보관 (약 1.7GB)
    oof, tests, done = np.zeros((len(train), K), dtype=np.float32), [], []
    part = WORK_DIR / DEB_OOF_PARTIAL
    if part.exists() and CFG["deb_test"] == "full":  # v10: 이어 하기. 이 실행 폴더에 저장된 fold OOF는 다시 학습하지 않음
        _p = np.load(part)
        assert (_p["ids"] == train.id.astype(str).values).all()
        oof, done = _p["oof"].astype(np.float32), [int(v) for v in _p["done"]]
        print("이어 하기: 이미 끝난 fold", done)
    fold_of = np.zeros(len(train), dtype=int)
    for k, (_, b) in enumerate(cv_folds):
        fold_of[b] = k
    for k, (a, b) in enumerate(cv_folds):
        if k in done:
            print(f"fold {k}: (저장된 OOF) DeBERTa BA {balanced_accuracy_score(y[b], oof[b].argmax(1)):.4f}")
            continue
        model.load_state_dict(stage1)
        deb_train_stage(model, tok, device, train.text.values[a].tolist(), y[a], CFG["deb_stage2_epochs"],
                        CFG["deb_stage2_lr"], CFG["deb_stage2_budget_h"], f"deb-stage2-fold{k}",
                        val=(train.text.values[b].tolist(), y[b]), val_points=CFG["deb_val_points"][1])
        if CFG["deb_save_folds"]:
            save_deb(model, DEB_FOLD_FILES[k])
        oof[b] = deb_predict(model, tok, device, train.text.values[b])
        if CFG["deb_test"] == "folds":
            tests.append(deb_predict(model, tok, device, test.text.values))
        done.append(k)
        np.savez(str(part) + ".tmp.npz", oof=oof, done=np.array(done), ids=train.id.astype(str).values.astype("U"))
        os.replace(str(part) + ".tmp.npz", part)
        print(f"fold {k}: DeBERTa BA {balanced_accuracy_score(y[b], oof[b].argmax(1)):.4f} | {elapsed()}", flush=True)
    np.savez(WORK_DIR / DEB_OOF_FILE, oof=oof, ids=train.id.astype(str).values.astype("U"), y=y, fold=fold_of)
    if CFG["deb_test"] == "folds":
        return oof, np.mean(tests, axis=0)
    if (WORK_DIR / DEB_FULL_FILE).exists():  # v10: 이어 하기
        print("저장된 전체 학습 모델을 사용합니다:", WORK_DIR / DEB_FULL_FILE)
        load_deb(model, WORK_DIR / DEB_FULL_FILE)
    else:
        model.load_state_dict(stage1)
        deb_train_stage(model, tok, device, train.text.tolist(), y, CFG["deb_stage2_epochs"],
                        CFG["deb_stage2_lr"], CFG["deb_stage2_budget_h"], "deb-stage2-full", val_points=CFG["deb_val_points"][1])
        save_deb(model, DEB_FULL_FILE)
    return oof, deb_predict(model, tok, device, test.text.values)


def deb_from_saved(model, tok, device, oof_path):
    """저장된 OOF와 가중치로 테스트 로짓만 계산합니다 (재학습 없음)."""
    z = np.load(oof_path)
    assert (z["ids"] == train.id.astype(str).values).all(), "저장된 DeBERTa OOF의 지문 순서가 train과 다릅니다."
    if CFG["deb_test"] == "full":
        paths = [find_optional(DEB_FULL_FILE)]
    else:
        paths = [find_optional(f) for f in DEB_FOLD_FILES]
    assert all(p is not None for p in paths), (
        f"deb_test={CFG['deb_test']}에 필요한 DeBERTa 가중치가 입력에 없습니다: "
        f"{DEB_FULL_FILE if CFG['deb_test'] == 'full' else DEB_FOLD_FILES}")
    tests = []
    for p in paths:
        load_deb(model, p)
        tests.append(deb_predict(model, tok, device, test.text.values))
    print("저장된 DeBERTa 결과를 사용합니다:", oof_path, [str(p) for p in paths])
    return z["oof"], np.mean(tests, axis=0)


def deb_stage1_pool():
    """v10: DeBERTa Stage 1 데이터와 행 가중치. LoRA의 lora_stage1_pool(v9)과 같은 규칙이고 deb_* 설정을 씁니다."""
    if pool is None:
        return None, None
    if CFG["deb_pool_mode"] == "full":
        dp = pool
    else:
        assert CFG["deb_pool_mode"] == "sample", CFG["deb_pool_mode"]
        dp = sample_pool(CFG["deb_pool_per_label"], seed=CFG["seed"])
    if CFG["deb_drop_train_prompt_ids"] and "prompt_group" in dp.columns:
        tail = dp.prompt_group.fillna("").astype(str).str.split(":").str[-1]
        drop = tail.isin(set(train.prompt_id.astype(str)))
        print(f"DeBERTa Stage 1: 출처의 프롬프트 id가 train prompt_id와 같은 풀 행 {int(drop.sum())}개를 뺍니다.")
        dp = dp[~drop.values]
    dp = dp.reset_index(drop=True)
    yl = dp.model.map(L2I).values
    counts = np.bincount(yl, minlength=K)
    w = None
    if CFG["deb_pool_balance"]:
        w = (len(yl) / (counts > 0).sum() / np.maximum(counts, 1))[yl]
        print(f"DeBERTa Stage 1 행 가중치(라벨 균형): 최소 {w.min():.3f} / 최대 {w.max():.3f} / 평균 {w.mean():.3f}")
    print(f"DeBERTa Stage 1 데이터 ({CFG['deb_pool_mode']}): {len(dp):,}행 | 라벨별 최소 {counts.min():,} / 최대 {counts.max():,}")
    return dp, w


# ======== 노트북 셀 22 ========
deb_oof, deb_test = None, None
deb_dir = find_deberta()
run_deb = CFG["use_deberta"] and deb_dir is not None and (device.type == "cuda" or CFG["force_lora"])
print(f"DeBERTa 폴더={deb_dir}, 실행={run_deb}")

if run_deb:
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    model, dtok = build_deberta(deb_dir, device)
    saved_oof = find_optional(DEB_OOF_FILE)
    if saved_oof is not None:
        deb_oof, deb_test = deb_from_saved(model, dtok, device, saved_oof)
        h41_proxy("deb", lambda: deb_predict(model, dtok, device, H41_PROXY.text.values))  # v14-H41 (deb_test="full" 가중치)
    else:
        assert has_weights(deb_dir) or (WORK_DIR / DEB_STAGE1_CKPT).exists() or find_optional(DEB_STAGE1_CKPT) is not None, (
            f"{deb_dir}에 사전학습 가중치가 없어 학습할 수 없습니다.")
        base_out = WORK_DIR / DEB_BASE_DIR
        base_out.mkdir(parents=True, exist_ok=True)
        dtok.save_pretrained(base_out)
        model.backbone.config.save_pretrained(base_out)
        stage1_path = find_optional(DEB_STAGE1_FILE)
        if stage1_path is None and (WORK_DIR / DEB_STAGE1_FILE).exists():
            stage1_path = WORK_DIR / DEB_STAGE1_FILE
        if stage1_path is not None:
            print("저장된 DeBERTa Stage 1 가중치를 사용합니다:", stage1_path)
            load_deb(model, stage1_path)
        else:
            deb_pool, deb_w = deb_stage1_pool()
            if deb_pool is not None:
                ck_in = find_optional(DEB_STAGE1_CKPT)  # Kaggle에서 이어 할 때: 입력 데이터셋의 체크포인트를 실행 폴더로 복사
                if ck_in is not None and not (WORK_DIR / DEB_STAGE1_CKPT).exists():
                    import shutil
                    shutil.copy(ck_in, WORK_DIR / DEB_STAGE1_CKPT)
                finished = deb_train_stage(model, dtok, device, deb_pool.text.tolist(), deb_pool.model.map(L2I).values,
                                           CFG["deb_stage1_epochs"], CFG["deb_stage1_lr"], CFG["deb_stage1_budget_h"], "deb-stage1",
                                           weights=deb_w, ckpt_path=WORK_DIR / DEB_STAGE1_CKPT,
                                           val=(train.text.tolist(), y), val_points=CFG["deb_val_points"][0])
                if not finished and CFG["deb_stage1_ckpt_min"] > 0:
                    raise SystemExit("DeBERTa Stage 1이 끝나지 않았습니다. 체크포인트(" + DEB_STAGE1_CKPT + ")에서 이어 하세요.")
                save_deb(model, DEB_STAGE1_FILE)
                load_deb(model, WORK_DIR / DEB_STAGE1_FILE)  # 이어 하기와 같게: 모든 fold가 저장된(fp16) Stage 1 가중치에서 시작
                (WORK_DIR / DEB_STAGE1_CKPT).unlink(missing_ok=True)
                if device.type == "cuda":
                    print(f"DeBERTa Stage 1 GPU 메모리 최대 사용량: {torch.cuda.max_memory_allocated() / 2**30:.1f}GB")
                del deb_pool, deb_w
                gc.collect()
        s1 = deb_predict(model, dtok, device, train.text.values[holdout_idx])
        print(f"DeBERTa Stage 1 fold 0 BA: {balanced_accuracy_score(y[holdout_idx], s1.argmax(1)):.4f} | {elapsed()}")
        deb_oof, deb_test = deb_cv(model, dtok, device)
    print(f"테스트 로짓: {'train 전체로 학습한 모델 1개' if CFG['deb_test'] == 'full' else 'fold 모델 평균'}")
    print(f"DeBERTa OOF BA: {balanced_accuracy_score(y, deb_oof.argmax(1)):.4f} "
          f"(fold 0: {balanced_accuracy_score(y[holdout_idx], deb_oof[holdout_idx].argmax(1)):.4f}) | {elapsed()}")
    if device.type == "cuda":
        print(f"DeBERTa 구간 GPU 메모리 최대 사용량: {torch.cuda.max_memory_allocated() / 2**30:.1f}GB")
    del model
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
else:
    print("DeBERTa를 건너뜁니다. GPU와 DeBERTa 입력(사전학습 모델 또는 ntl_deb_base + 저장 결과)을 확인하세요.")

# v14-H41: 대리 행 로짓 저장 (커밋 실행에서만)
if H41_PROXY is not None:
    try:
        np.savez(WORK_DIR / "h41_proxy_logits.npz", ng=H41_PX["ng"], lora_full=H41_PX["lora_full"],
                 lora_folds=np.stack(H41_PX["lora_folds"]), deb=H41_PX["deb"], ids=H41_PROXY.id.astype(str).values.astype("U"))
        print(f"H41 대리 저장: {WORK_DIR / 'h41_proxy_logits.npz'} | {len(H41_PROXY):,}행, lora_folds "
              f"{np.stack(H41_PX['lora_folds']).shape} | {elapsed()}")
    except Exception as e:  # noqa: BLE001
        print(f"H41 PROXY FAILED (저장): {type(e).__name__}: {e}")
h3k_mark("deberta")  # v15-H3s


# ======== 노트북 셀 24 ========
# v15-H3s(H3k 판독기 셀, device_map만 장치별): H3m(Qwen3-8B-Base 앞 18층 L18A) 판독기. 아래 정의 일곱 개는 analysis_v15/H3_qwen8b_l24/train_h3.py에서 원문 그대로 옮긴 것입니다
# (LoRALinear, add_lora, StyleClassifier, make_batches, tokenize_all, collate, predict_logits). 학습 함수는 없습니다.
import hashlib
from contextlib import nullcontext

import torch
from torch import nn
from torch.nn import functional as F


def pick_device():
    if torch.cuda.is_available():
        return torch.device("cuda:0")
    return torch.device("cpu")


TOK_STATS = {}  # tokenize_all이 tag를 받으면 적는 값 (잘린 지문 수 등)
TOK_CACHE = {}  # 같은 지문 목록을 여러 번 토큰화하지 않게 (가장 최근 목록 하나)
BAD_LOGITS = {}  # 예측마다 NaN/inf 행 수 (0으로 바꾸기 전)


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


# ---- v15-H3k: Kaggle용 몸통 읽기와 어댑터 확인 (train_h3.py load_trunk·build_classifier·load_lora와 같은 순서) ----
H3K_MODES = ("fp16", "nf4-fp16", "nf4-bf16", "cpu")


def h3k_sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize()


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


def h3k_find_base():
    """Qwen3-8B-Base 폴더 (model_type qwen3이고 경로에 8b-base). NTL_BASE_MODEL이 있으면 그것(로컬 점검)."""
    if os.environ.get("NTL_BASE_MODEL"):
        return os.environ["NTL_BASE_MODEL"]
    for cfg_path in sorted(glob.glob(str(INPUT_ROOT / "**/config.json"), recursive=True)):
        try:
            if json.load(open(cfg_path)).get("model_type") == "qwen3" and "8b-base" in str(Path(cfg_path).parent):
                return str(Path(cfg_path).parent)
        except (OSError, ValueError):
            continue
    return None


def h3k_build(base_dir, device, mode):
    """H3m L18A 판독기를 올립니다. mode: fp16(양자화 없음, fp16 autocast) / nf4-fp16·nf4-bf16(bitsandbytes nf4 double quant, 계산 dtype) / cpu(fp32).
    돌려주는 값: model, tok, info."""
    import transformers
    from transformers import AutoConfig, AutoModel, AutoTokenizer
    assert mode in H3K_MODES, mode
    transformers.logging.set_verbosity_error()
    t0 = time.time()
    tok = AutoTokenizer.from_pretrained(base_dir, padding_side="right")
    assert tok.convert_ids_to_tokens(CFG["bos_id"]) == "<|endoftext|>" and tok.pad_token_id == CFG["pad_id"], (
        tok.convert_ids_to_tokens(CFG["bos_id"]), tok.pad_token_id)  # Qwen3 토크나이저는 BOS를 붙이지 않음 -> 접두 151643을 직접 붙임
    cfg = AutoConfig.from_pretrained(base_dir)
    n_orig = cfg.num_hidden_layers
    keep = min(CFG["keep_layers"], n_orig)
    cfg.num_hidden_layers = keep
    if getattr(cfg, "layer_types", None):
        cfg.layer_types = cfg.layer_types[:keep]
    kw = dict(config=cfg, attn_implementation="sdpa", output_loading_info=True)
    bnb_version = None
    if mode.startswith("nf4"):
        assert device.type == "cuda", "nf4는 GPU에서만"
        bnb_version = h3k_install_bnb()
        from transformers import BitsAndBytesConfig
        amp = torch.float16 if mode == "nf4-fp16" else torch.bfloat16
        kw.update(quantization_config=BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
                                                         bnb_4bit_compute_dtype=amp),
                  dtype=amp, device_map={"": device.index if device.index is not None else 0})  # v15-H3s: 그 장치에 (두 번째 T4)
    elif mode == "fp16":
        assert device.type == "cuda", "fp16은 GPU에서만"
        amp = torch.float16
        kw.update(dtype=torch.float16)
    else:
        amp = None
        kw.update(dtype=torch.float32)
    t1 = time.time()
    trunk, linfo = AutoModel.from_pretrained(base_dir, **kw)
    if mode == "fp16":
        trunk.to(device)  # 양자화가 없으므로 몸통을 먼저 옮기고 LoRA를 같은 장치에 만듦
    t2 = time.time()
    trunk.norm = nn.Identity()  # 마지막 정규화는 쓰지 않고 은닉 상태를 그대로 사용
    torch.manual_seed(CFG["seed"])
    n_lora = add_lora(trunk, tuple(CFG["lora_targets"]))
    depths = [d for d in CFG["depths"] if d <= keep]
    model = StyleClassifier(trunk, depths, K, amp)
    model.norms.to(device)  # 머리만 옮김 (4비트 몸통은 통째로 .to()하지 않음)
    model.head.to(device)
    model.eval()
    h3k_sync(device)
    n4 = 0
    if mode.startswith("nf4"):
        import bitsandbytes as bnb
        n4 = sum(1 for m in trunk.modules() if isinstance(m, bnb.nn.Linear4bit))
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    unexpected = sorted(linfo["unexpected_keys"])
    left = [k for k in unexpected if not (k.startswith("lm_head") or (re.search(r"layers\.(\d+)\.", k) and int(re.search(r"layers\.(\d+)\.", k).group(1)) >= keep))]
    info = dict(mode=mode, base=str(base_dir), model_class=type(trunk).__name__, model_type=cfg.model_type, hidden_size=cfg.hidden_size,
                layers_orig=n_orig, keep=len(trunk.layers), n_lora=n_lora, n_linear4bit=n4, trainable=trainable, depths=depths,
                missing=len(linfo["missing_keys"]), unexpected=len(unexpected), unexpected_kept_layers=len(left),
                attn=trunk.config._attn_implementation, emb_dtype=str(trunk.embed_tokens.weight.dtype), amp=str(amp), bitsandbytes=bnb_version,
                tok_config_s=t1 - t0, read_s=t2 - t1, total_s=time.time() - t0,
                gpu_alloc_gib=torch.cuda.memory_allocated(device) / 2**30 if device.type == "cuda" else None)  # v15-H3s: 그 장치
    print(f"[H3K] 판독기 올림 ({mode}): {info['model_class']} hidden {info['hidden_size']} / 원래 {n_orig}층 / 남긴 층 {info['keep']} / LoRA 층 {n_lora} / "
          f"Linear4bit {n4} / 학습 파라미터 {trainable:,} / 누락 키 {info['missing']} / 남는 키 {info['unexpected']} (남긴 층 것 {len(left)}) | "
          f"어텐션 {info['attn']} | 임베딩 {info['emb_dtype']} | autocast {amp} | bitsandbytes {bnb_version} | "
          f"읽기 {info['read_s']:.1f}초, 합 {info['total_s']:.1f}초"
          + (f" | GPU 할당 {info['gpu_alloc_gib']:.2f}GiB" if info["gpu_alloc_gib"] is not None else ""), flush=True)
    assert info["missing"] == 0 and not left, f"몸통 읽기: 누락 키 {info['missing']}, 남긴 층의 남는 키 {left[:3]}"
    if os.environ.get("NTL_H3K_CPU_CHECK") == "1":
        print("CPU 점검: 8B 구조 assert 끔")
    else:
        assert (info["model_type"] == "qwen3" and info["hidden_size"] == 4096 and n_orig == 36 and info["keep"] == CFG["keep_layers"]
                and n_lora == CFG["h3k_n_lora"] and trainable == CFG["h3k_trainable"]), f"H3m L18A 구조가 아닙니다: {info}"
        if mode.startswith("nf4"):
            assert n4 == CFG["h3k_n_linear4bit"], f"Linear4bit {n4} != {CFG['h3k_n_linear4bit']}"
    return model, tok, info


def h3k_load_adapter(model, path, seed=None, fold=None):
    """H3m fold 어댑터를 얹습니다. 라벨 순서·구조·입력 방식이 설정과 같고 학습 파라미터 키 집합이 모델과 같아야 합니다(어긋나면 예외)."""
    ckpt = torch.load(path, map_location="cpu", weights_only=True)
    assert list(ckpt["labels"]) == LABELS, f"{path}의 라벨 순서가 노트북 LABELS와 다릅니다."
    c = ckpt["cfg"]
    for key in ("struct", "echo_input", "echo_sep", "keep_layers", "depths", "lora_targets", "lora_r", "lora_alpha", "max_len", "bos_id", "pad_id",
                "lora_pool_mode"):
        assert c.get(key) == CFG[key], f"{path}의 {key}={c.get(key)!r}가 지금 설정 {CFG[key]!r}와 다릅니다."
    if seed is not None:
        assert int(ckpt["seed"]) == int(seed), f"{path}의 seed {ckpt['seed']} != {seed}"
    if fold is not None:
        assert int(ckpt["fold"]) == int(fold), f"{path}의 fold {ckpt['fold']} != {fold}"
    want, got = {n for n, p in model.named_parameters() if p.requires_grad}, set(ckpt["state"])
    assert want == got, f"{path}의 학습 파라미터 키가 모델과 다릅니다: 없는 것 {len(want - got)}, 남는 것 {len(got - want)}"
    missing = model.load_state_dict(ckpt["state"], strict=False)
    assert not missing.unexpected_keys, missing.unexpected_keys
    model.eval()


def h3k_timed_predict(model, tok, device, texts, tag):
    """predict_logits와 걸린 초(토큰화 포함, GPU 동기화 뒤).

    design.md 3.3 규칙 6: GPU 메모리가 모자라면(OOM) 배치를 8로 내려 그 호출부터 다시 합니다(그 뒤 호출도 8). 알림을 H3["notes"]에 남깁니다."""
    h3k_sync(device)
    t = time.time()
    try:
        out = predict_logits(model, tok, device, texts, tag=tag)
    except torch.OutOfMemoryError as e:
        if CFG["predict_batch_size"] <= 8:
            raise
        msg = f"H3K OOM ({tag}): 배치 {CFG['predict_batch_size']} → 8로 내려 다시 함 | {str(e).splitlines()[0][:160]}"
        del e
        CFG["predict_batch_size"] = 8
        if device.type == "cuda":
            torch.cuda.empty_cache()
        print(f"[H3K] {msg}", flush=True)
        globals().setdefault("H3", {}).setdefault("notes", []).append(msg)
        out = predict_logits(model, tok, device, texts, tag=tag)
    h3k_sync(device)
    return out, time.time() - t


@torch.no_grad()
def h3k_longest_probe(model, tok, device, bs):
    """최대 길이(접두 1 + 383 + 구분 + 383)로 꽉 찬 가짜 배치를 3번 순전파해 최대 메모리와 배치당 초를 잽니다."""
    sep = tok(CFG["echo_sep"], add_special_tokens=False)["input_ids"]
    lim = CFG["max_len"] - 1
    width, start = 1 + lim + len(sep) + lim, 1 + lim + len(sep)
    fill = tok(" the", add_special_tokens=False)["input_ids"][0]
    r = dict(bs=bs, tokens=width, oom=False, error=None, s_per_batch=None, peak_alloc_gib=None, peak_reserved_gib=None)
    ids = mask = pool = logits = None
    try:
        if device.type == "cuda":
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
        ids = torch.full((bs, width), fill, dtype=torch.long, device=device)
        ids[:, 0] = CFG["bos_id"]
        mask, pool = torch.ones_like(ids), torch.zeros_like(ids)
        pool[:, start:] = 1
        ts = []
        for _ in range(3):
            h3k_sync(device)
            t = time.time()
            logits = model(ids, mask, pool)
            h3k_sync(device)
            ts.append(time.time() - t)
        r["s_per_batch"] = float(np.mean(ts[1:]))
        r["finite"] = bool(torch.isfinite(logits).all())
        if device.type == "cuda":
            r["peak_alloc_gib"] = torch.cuda.max_memory_allocated() / 2**30
            r["peak_reserved_gib"] = torch.cuda.max_memory_reserved() / 2**30
    except torch.OutOfMemoryError as e:
        r["oom"], r["error"] = True, str(e).splitlines()[0][:200]
    ids = mask = pool = logits = None
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    print(f"[H3K] 가장 긴 배치 {bs}행 x {width}토큰: OOM {r['oom']}"
          + (f" | {r['s_per_batch']:.3f}초/배치 ({r['s_per_batch'] / bs:.4f}초/행)" if r["s_per_batch"] is not None else "")
          + (f" | 최대 할당 {r['peak_alloc_gib']:.2f}GiB / 예약 {r['peak_reserved_gib']:.2f}GiB" if r["peak_alloc_gib"] is not None else ""), flush=True)
    return r


# ======== 노트북 셀 25 ========
# v17-H1: H3m 실행 부분을 뺌(v16-H7 nested 가중 0). 아래 정의 아홉(토큰화 잠금·장치·나누기·올리기·내리기·검증 등)은 v16-H7 셀 원문 그대로이고 H9·14B 셀이 씁니다.
# v15-H3s(b′): H3m 판독기 test 추론 (학습 없음. OOF는 PC가 저장한 파일). T4 두 장에 fold 모델을 나눠 동시에 돌립니다(GPU마다 모델 하나, 스레드 하나).
# 1) 계산 dtype 고르기: nf4 계산 fp16으로 GPU마다 첫 모델(GPU 0: s42 fold 0, GPU 1: s1042 fold 0)의 fold 0 검증 행 540개를 계산해 PC 조각과 1순위 일치를 잽니다.
#    모두 ≥ h3s_fp16_min_agree면 fp16, 그리고 시간 예상(검증 행 속도 × 그 GPU의 모델 수 × test 행 + 경과 + 나머지)이 h3s_budget_h 안이면 구성 ii(두 시드 10개),
#    안 되면 fp16 구성 i(s42 5개), 일치가 모자라거나 fp16이 실패하면 bf16(PC 학습 설정) 구성 i. 고른 것을 H3["pick"]과 로그에 적습니다.
# 2) 고른 구성의 OOF·판독기 가중·X 슬롯 T·OOF 기대값을 CFG에 넣고, fold 모델 test 추론. 한 GPU 스레드가 실패하면 남은 모델을 다른 GPU에서 이어 돌립니다.
h3k_mark("h3s_start")
H3K_COMMIT = H41_PROXY_ON        # 커밋 실행(공개 test 3행)에서만 bf16일 때 검증 행 다시 계산
H3K_TESTS = {}                   # (시드, fold) -> test 로짓
H3S_TOK_LOCK = threading.Lock()
if "_h3s_tokenize_all_orig" not in globals() or tokenize_all is not globals().get("_h3s_tokenize_all_wrapped"):
    _h3s_tokenize_all_orig = tokenize_all


def tokenize_all(tok, texts, chunk=10000, tag=None):
    """train_h3.py tokenize_all(원문 그대로)을 잠금 안에서 부릅니다. 두 스레드가 TOK_CACHE(가장 최근 목록 하나)를 함께 쓰기 때문입니다."""
    with H3S_TOK_LOCK:
        return _h3s_tokenize_all_orig(tok, texts, chunk=chunk, tag=tag)


_h3s_tokenize_all_wrapped = tokenize_all


def h3s_devices():
    if CFG.get("h3s_devices"):
        return [torch.device(d) for d in CFG["h3s_devices"]]
    if torch.cuda.is_available():
        return [torch.device(f"cuda:{i}") for i in range(min(torch.cuda.device_count(), CFG["h3s_max_gpus"]))]
    return [torch.device("cpu")]


def h3s_plan(seeds, n_dev):
    """(시드, fold) 일 목록을 fold 0(시드들) → fold 1 … 순서로 만들고 GPU에 차례로 나눔: 일 i → GPU i % 장수."""
    jobs = [(int(s), k) for k in CFG["h3k_folds"] for s, _ in seeds]
    return {g: jobs[g::n_dev] for g in range(n_dev) if jobs[g::n_dev]}


def h3s_build_all(mode_cuda):
    out = {}
    for gi, dev in enumerate(devs):
        mode = mode_cuda if dev.type == "cuda" else "cpu"
        if dev.type == "cuda":
            torch.cuda.set_device(dev)
            torch.cuda.reset_peak_memory_stats(dev)
        out[gi] = h3k_build(base_dir8, dev, mode)
        H3.setdefault("build", {})[f"{gi}_{mode}"] = out[gi][2]
    if devs[0].type == "cuda":
        torch.cuda.set_device(devs[0])
    return out


def h3s_free(models):
    for gi in list(models):
        del models[gi]
    gc.collect()
    if torch.cuda.is_available():
        for dev in devs:
            if dev.type == "cuda":
                with torch.cuda.device(dev):
                    torch.cuda.empty_cache()


def h3s_recheck(gi, dev, model, tok, seed, k):
    """fold k 어댑터(이미 얹힘)로 fold k 검증 행을 계산해 PC 조각과 비교한 기록."""
    rows = np.where(_fold_pc == k)[0]
    re, s = h3k_timed_predict(model, tok, dev, train.text.values[rows], f"re_s{seed}_fold{k}")
    rec = dict(re_rows=int(len(rows)), re_s=s, re_ba=float(balanced_accuracy_score(y[rows], re.argmax(1))))
    pp = find_optional(CFG["h3k_piece"].format(k=k, seed=seed))
    assert pp is not None, f"{CFG['h3k_piece'].format(k=k, seed=seed)}가 입력에 없습니다."
    pc = np.load(pp)
    assert (pc["idx"] == rows).all() and int(pc["seed"]) == seed, "fold 조각의 행이 PC OOF의 fold 행과 다릅니다."
    d = np.abs(re - pc["oof"])
    rec.update(re_top1_agree=float((re.argmax(1) == pc["oof"].argmax(1)).mean()), re_n_diff=int((re.argmax(1) != pc["oof"].argmax(1)).sum()),
               re_maxdiff=float(d.max()), re_meandiff=float(d.mean()), re_ba_pc=float(balanced_accuracy_score(y[rows], pc["oof"].argmax(1))))
    return rec


def h3s_fold_job(gi, dev, model, tok, seed, k, recheck):
    p = h3k_paths[(seed, k)]
    md5 = hashlib.md5(Path(p).read_bytes()).hexdigest()
    h3k_sync(dev)
    t0 = time.time()
    h3k_load_adapter(model, p, seed=seed, fold=k)
    h3k_sync(dev)
    load_s = time.time() - t0
    tst, test_s = h3k_timed_predict(model, tok, dev, test.text.values, f"test_s{seed}_fold{k}")
    assert tst.shape == (len(test), K)
    rec = dict(seed=seed, fold=k, gpu=gi, device=str(dev), file=str(p), md5=md5, load_s=load_s, test_rows=len(test), test_s=test_s,
               zero_rows=int(BAD_LOGITS.get(f"test_s{seed}_fold{k}", 0)), re_rows=0, re_s=None)
    if recheck:
        try:
            rec.update(h3s_recheck(gi, dev, model, tok, seed, k))
        except Exception as e:  # noqa: BLE001
            with H3S_LOCK:
                H3["notes"].append(f"H3S CHECK FAILED (검증 행 다시 계산 s{seed} fold {k}, GPU {gi}): {type(e).__name__}: {str(e)[:200]}")
            print(H3["notes"][-1], flush=True)
    h3k_sync(dev)
    rec.update(fold_s=time.time() - t0, elapsed_min=(time.time() - T0) / 60)
    print(f"[H3S] GPU {gi} ({dev}) H3m s{seed} fold {k}: {Path(p).name} md5 {md5} 읽기 {load_s:.1f}초 | test {len(test)}행 {test_s:.1f}초 "
          f"({test_s / max(len(test), 1):.4f}초/행)"
          + (f" | 검증 행 {rec['re_rows']}행 {rec['re_s']:.1f}초 BA {rec['re_ba']:.4f} (PC {rec['re_ba_pc']:.4f}, 1순위 일치 {rec['re_top1_agree']:.4f})" if "re_top1_agree" in rec else "")
          + f" | 모델 합 {rec['fold_s']:.1f}초 | {elapsed()}", flush=True)
    return tst, rec


def h3s_worker(gi, dev, model, tok, jobs, errs, recheck_first):
    try:
        if dev.type == "cuda":
            torch.cuda.set_device(dev)
        for j, (seed, k) in enumerate(jobs):
            el_h = (time.time() - T0) / 3600
            mine = [f["fold_s"] for f in H3["folds"] if f["gpu"] == gi]
            avg_h = float(np.mean(mine)) / 3600 if mine else 0.0
            if j > 0 and el_h + avg_h > CFG["h3k_stop_h"]:
                with H3S_LOCK:
                    H3["skipped"].append(dict(seed=seed, fold=k, gpu=gi, elapsed_h=el_h, avg_fold_h=avg_h))
                print(f"[H3S] SKIP GPU {gi} s{seed} fold {k}: 경과 {el_h:.2f}시간 + 이 GPU의 모델 평균 {avg_h:.2f}시간 > 멈춤 {CFG['h3k_stop_h']}시간", flush=True)
                continue
            tst, rec = h3s_fold_job(gi, dev, model, tok, seed, k, recheck_first and j == 0)
            with H3S_LOCK:
                H3K_TESTS[(seed, k)] = tst
                H3["folds"].append(rec)
            h3k_save()
    except BaseException as e:  # noqa: BLE001
        import traceback
        errs[gi] = (e, traceback.format_exc()[-1500:])
        print(f"[H3S] GPU {gi} 스레드 예외: {type(e).__name__}: {str(e)[:300]}", flush=True)


def h3s_check_worker(gi, dev, model, tok, seed, k, res):
    try:
        if dev.type == "cuda":
            torch.cuda.set_device(dev)
        h3k_load_adapter(model, h3k_paths[(seed, k)], seed=seed, fold=k)
        res[gi] = dict(seed=seed, fold=k, **h3s_recheck(gi, dev, model, tok, seed, k))
    except BaseException as e:  # noqa: BLE001
        res[gi] = dict(seed=seed, fold=k, error=f"{type(e).__name__}: {str(e)[:300]}")


try:   # v17-H1: H9·14B 셀이 쓰는 이름만 만듦 (H3m 몸통·어댑터는 읽지 않음)
    import transformers
    device = pick_device()
    base_dir8 = h3k_find_base()
    assert base_dir8 is not None and (device.type == "cuda" or CFG["force_lora"]), "GPU 또는 Qwen3-8B 베이스 입력이 없습니다."
    devs = h3s_devices()
    C2 = CFG["h3s_cfgs"]
    _fold_pc = np.load(find_optional(CFG["h3k_oof_file"]))["fold"].astype(int)   # H3m OOF의 fold (H9·14B OOF 대조용)
    H3["env"] = dict(torch=torch.__version__, transformers=transformers.__version__, numpy=np.__version__, devices=[str(d) for d in devs],
                     test_rows=len(test), commit=bool(H3K_COMMIT), slot="lora_mix", n_gpu=torch.cuda.device_count() if torch.cuda.is_available() else 0)
    if torch.cuda.is_available():
        H3["env"].update(gpu=[torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())], capability=list(torch.cuda.get_device_capability(0)))
    print("[H3S] 환경:", H3["env"], flush=True)
    h3m_oof = h3m_test = None
    H3["pick"] = dict(mode="none", cfg="r", desc="판독기 없음 (H9·H11·V17H1 실행 셀이 쓰면 더함)")
    CFG["h3s_mix"] = {k_: 0.0 for k_ in ("4B", "H3m", "H9", "H14", "H17")}   # 판독기를 하나도 못 쓰면 몫이 모두 0 → 블렌드 셀에서 실패
    print(f"[H3] v17-H1: H3m 추론 뺌 | 8B 몸통 {base_dir8} | 장치 {[str(d) for d in devs]} | fold 표 {np.bincount(_fold_pc).tolist()} | {elapsed()}", flush=True)
except Exception as e:  # noqa: BLE001
    print(f"== H3S FAIL == (판독기 준비) {type(e).__name__}: {e}", flush=True)
    raise
h3k_mark("prep8")
h3k_save()


# ======== 노트북 셀 27 ========
# v15-H3s(b″): H9 판독기 test 추론 (학습 없음. OOF는 Colab이 bf16으로 저장한 파일). H3m 단계가 모델을 내린 뒤 같은 GPU들에 H9 몸통(fp16, 양자화 없음)을 올립니다.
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


# ======== 노트북 셀 29 ========
# v16-H7: 14B(H11) 판독기 test 추론 (학습 없음. OOF는 Colab이 bf16으로 저장한 파일). H9 단계가 모델을 내린 뒤 14B 몸통을 올립니다.
# 몸통 방식 CFG["h14"]["mode"]: fp16-split = fp16 몸통을 T4 두 장에 나눠 싣는 단위 하나(device_map: GPU 0 = 임베딩 + 층 0~split_last_gpu0, GPU 1 = 나머지 층 + 머리),
#                               nf4-fp16 = bitsandbytes nf4(계산 fp16) 몸통을 GPU마다 하나(단위 둘, fold 둘 동시). CPU 점검에서는 fp32이고 단위 나누기만 같음.
# 1) 단위마다 첫 fold 어댑터로 그 fold 검증 행을 계산해 H11 OOF와 1순위 일치, 비정상 로짓 행, 풀링 깊이 은닉 상태의 NaN·inf 수·최대 |h|를 잽니다.
# 2) 모두 일치 ≥ h3s_fp16_min_agree, 비정상 0이면 시간 규칙: fold 수 k = min(5, 단위마다 남은 시간(h3s_budget_h − 경과 − h14_rest_h)에 들어가는 fold 수의 합).
#    k ≥ h14_min_folds면 fold 0 … k−1 test 추론(단위마다 멈춤 규칙, 실패한 단위의 fold는 다른 단위에서 이어 돌림) → 구성 <그때 구성>_h14.
# 3) 아니면, 또는 이 단계에서 오류가 나면 14B 없이 그때 구성((b″)) 그대로 갑니다(알림 기록, 멈추지 않음). test 로짓에 비정상 행이 있는 fold는 평균에서 뺍니다.
h3k_mark("h14_start")
H14_TESTS = {}
h14_oof = h14_test = None
H3["h14"] = dict(used=False, folds=[], skipped=[], dropped=[], mode=CFG["h14"]["mode"])
_c14 = CFG["h14"]
h14_units = None
H14_STATS = {}                   # 예측 tag -> 풀링 깊이 은닉 상태(풀링 토큰)의 NaN·inf 수, 최대 |h|
H14_STATS_LOCK = threading.Lock()
H14_TOK_LOCK = threading.Lock()  # tokenize_all의 TOK_CACHE를 두 단위 스레드가 함께 쓰므로
H14_BATCH = {}                   # 예측 tag -> 배치 수·예산 쪼갬·OOM 쪼갬·최대 토큰
H14_TOK = {}                     # 토크나이저 출처 기록 (한 번만 만듦)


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


def h14_units_of(mode):
    """단위 = 모델 하나가 쓰는 장치 목록. fp16-split: 두 장(CPU 점검은 장치 하나여도 단위 하나), nf4-fp16: 장치마다 하나."""
    if mode == "fp16-split":
        if devs[0].type == "cuda":
            assert len(devs) >= 2, f"fp16-split은 GPU 두 장이 필요합니다: {devs}"
            return [devs[:2]]
        return [devs[:2]]
    return [[d] for d in devs]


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


def _h14_fwd(model, ids, mask, pool):
    return model(ids, mask, pool)


def h14_empty_cache():
    if torch.cuda.is_available():
        for d in range(torch.cuda.device_count()):
            with torch.cuda.device(d):
                torch.cuda.empty_cache()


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


def h14_timed_predict(model, tok, device, texts, tag):
    """h14_predict_logits와 걸린 초(토큰화 포함, GPU 동기화 뒤)."""
    h3k_sync(device)
    t = time.time()
    out = h14_predict_logits(model, tok, device, texts, tag)
    h3k_sync(device)
    return out, time.time() - t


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


def h14_job(u, unit, k, rows=None):
    """단위 u의 모델에 fold k 어댑터를 얹어 test 로짓을 냅니다. rows를 주면 test 대신 그 train 행(검증 행)을 계산해 H11 OOF와 비교한 기록을 냅니다."""
    model, tok, _, in_dev = unit
    p = h14_paths[k]
    md5 = hashlib.md5(Path(p).read_bytes()).hexdigest()
    h3k_sync(in_dev)
    t0 = time.time()
    h14_load_adapter(model, p, fold=k)
    rec = dict(fold=k, unit=u, device=str(in_dev), file=str(p), md5=md5, load_s=time.time() - t0)
    if rows is not None:
        tag = f"h14_re_fold{k}"
        model.stats_tag = tag
        re_, s = h14_timed_predict(model, tok, in_dev, train.text.values[rows], tag)
        model.stats_tag = None
        ref = _h14_raw[rows]
        st = H14_STATS.get(tag, {})
        rec.update(re_rows=int(len(rows)), re_s=s, re_ba=float(balanced_accuracy_score(y[rows], re_.argmax(1))), re_ba_bf16=float(balanced_accuracy_score(y[rows], ref.argmax(1))),
                   re_top1_agree=float((re_.argmax(1) == ref.argmax(1)).mean()), re_n_diff=int((re_.argmax(1) != ref.argmax(1)).sum()),
                   re_maxdiff=float(np.abs(re_ - ref).max()), re_meandiff=float(np.abs(re_ - ref).mean()), re_zero_rows=int(BAD_LOGITS.get(tag, 0)),
                   re_h_nonfinite=int(st.get("nonfinite", -1)), re_h_maxabs=float(st.get("maxabs", float("nan"))))
        return None, rec
    tag = f"h14_test_fold{k}"
    model.stats_tag = tag
    tst, test_s = h14_timed_predict(model, tok, in_dev, test.text.values, tag)
    model.stats_tag = None
    assert tst.shape == (len(test), K)
    st = H14_STATS.get(tag, {})
    rec.update(test_rows=len(test), test_s=test_s, zero_rows=int(BAD_LOGITS.get(tag, 0)), h_nonfinite=int(st.get("nonfinite", -1)), h_maxabs=float(st.get("maxabs", float("nan"))),
               fold_s=time.time() - t0, elapsed_min=(time.time() - T0) / 60)
    print(f"[H7] 단위 {u} ({in_dev}) 14B fold {k}: {Path(p).name} md5 {md5} 읽기 {rec['load_s']:.1f}초 | test {len(test)}행 {test_s:.1f}초 "
          f"({test_s / max(len(test), 1):.4f}초/행) | 0으로 바꾼 행 {rec['zero_rows']} | 은닉 NaN·inf {rec['h_nonfinite']} 최대 |h| {rec['h_maxabs']:.4g} | "
          f"모델 합 {rec['fold_s']:.1f}초 | {elapsed()}", flush=True)
    return tst, rec


def h14_set_device(unit):
    if unit[3].type == "cuda":
        torch.cuda.set_device(unit[3])


def h14_check_worker(u, unit, k, res):
    try:
        h14_set_device(unit)
        res[u] = h14_job(u, unit, k, rows=np.where(_h14_fold == k)[0])[1]
    except BaseException as e:  # noqa: BLE001
        res[u] = dict(fold=k, error=f"{type(e).__name__}: {str(e)[:300]}")


def h14_worker(u, unit, ks, errs):
    try:
        h14_set_device(unit)
        for j, k in enumerate(ks):
            el_h = (time.time() - T0) / 3600
            mine = [f["fold_s"] for f in H3["h14"]["folds"] if f["unit"] == u]
            avg_h = float(np.mean(mine)) / 3600 if mine else 0.0
            if j > 0 and el_h + avg_h > CFG["h3s_budget_h"] - CFG["h14_rest_h"]:
                with H3S_LOCK:
                    H3["h14"]["skipped"].append(dict(fold=k, unit=u, elapsed_h=el_h, avg_fold_h=avg_h))
                print(f"[H7] SKIP 단위 {u} 14B fold {k}: 경과 {el_h:.2f}시간 + 이 단위의 14B 모델 평균 {avg_h:.2f}시간 > {CFG['h3s_budget_h'] - CFG['h14_rest_h']:.2f}시간", flush=True)
                continue
            tst, rec = h14_job(u, unit, k)
            with H3S_LOCK:
                H14_TESTS[k] = tst
                H3["h14"]["folds"].append(rec)
            h3k_save()
    except BaseException as e:  # noqa: BLE001
        import traceback
        errs[u] = (e, traceback.format_exc()[-1500:])
        print(f"[H7] 단위 {u} 14B 스레드 예외: {type(e).__name__}: {str(e)[:300]}", flush=True)


h14_use = False
try:
    assert CFG["h14_run"], "설정 h14_run False (v17-H1 design.md 11장: 바꾸기 = 이 판독기 가중 0) — 몸통을 올리지 않음"
    h14_paths = {k: find_optional(_c14["file"].format(k=k)) for k in CFG["h3k_folds"]}
    assert all(p is not None for p in h14_paths.values()), f"14B fold 어댑터가 입력에 없습니다: {h14_paths}"
    _p14 = find_optional(_c14["oof_file"])
    assert _p14 is not None, f"{_c14['oof_file']}가 입력에 없습니다."
    _z14 = np.load(_p14)
    assert (_z14["ids"].astype(str) == train.id.astype(str).values).all() and (_z14["y"] == y).all(), "14B OOF의 지문 순서가 train과 다릅니다."
    assert [str(v) for v in _z14["labels"]] == LABELS, "14B OOF의 라벨 순서가 노트북 LABELS와 다릅니다."
    _h14_raw = _z14["oof"].astype(np.float64)  # ntl_eval.py가 판독기 로짓을 float64로 읽으므로 같은 값이 나오게
    assert _h14_raw.shape == (len(train), K) and np.isfinite(_h14_raw).all()
    _h14_fold = _z14["fold"].astype(int)
    assert (_h14_fold == _fold_pc).all(), "14B OOF의 fold가 H3m OOF의 fold와 다릅니다."
    H3["h14"]["oof"] = dict(file=_p14.name, md5=hashlib.md5(_p14.read_bytes()).hexdigest(), ba=float(balanced_accuracy_score(y, _h14_raw.argmax(1))))
    print(f"[H7] 14B OOF {_p14.name} md5 {H3['h14']['oof']['md5']} | 단독 OOF BA {H3['h14']['oof']['ba']:.4f}", flush=True)
    base_dir14 = h14_find_base()
    assert base_dir14 is not None, "Qwen3-14B-Base 입력이 없습니다."
    _units_dev = h14_units_of(_c14["mode"])
    _mode14 = _c14["mode"] if devs[0].type == "cuda" else "cpu"
    _ks = list(CFG["h3k_folds"])
    _nU = len(_units_dev)
    H3["h14"]["units"] = [[str(d) for d in ud] for ud in _units_dev]
    h14_units = {}
    for u, ud in enumerate(_units_dev):
        for d in ud:
            if d.type == "cuda":
                torch.cuda.reset_peak_memory_stats(d)
        h14_units[u] = h14_build(base_dir14, _mode14, ud)
        H3.setdefault("build", {})[f"{u}_h14_{_mode14}"] = h14_units[u][2]
    if devs[0].type == "cuda":
        torch.cuda.set_device(devs[0])
    h3k_mark("h14_ready")
    _res14 = {}
    _th = [threading.Thread(target=h14_check_worker, args=(u, h14_units[u], _ks[u], _res14), name=f"h14_chk{u}") for u in h14_units]
    for t in _th:
        t.start()
    for t in _th:
        t.join()
    H3["h14"]["check"] = {str(u): v for u, v in _res14.items()}
    for u, v in sorted(_res14.items()):
        print(f"[H7] 14B 검증: 단위 {u} fold {v['fold']} " + (f"오류 {v['error']}" if "error" in v else
              f"{v['re_rows']}행 {v['re_s']:.1f}초 ({v['re_s'] / v['re_rows']:.4f}초/행) BA {v['re_ba']:.4f} (bf16 OOF {v['re_ba_bf16']:.4f}) | 1순위 일치 {v['re_top1_agree']:.4f} "
              f"(다른 행 {v['re_n_diff']}), 로짓 최대 차이 {v['re_maxdiff']:.4g}, 0으로 바꾼 행 {v['re_zero_rows']} | 은닉 상태 NaN·inf {v['re_h_nonfinite']}, 최대 |h| {v['re_h_maxabs']:.4g}"), flush=True)
    _ok14 = len(_res14) == len(h14_units) and all("error" not in v and v["re_top1_agree"] >= CFG["h3s_fp16_min_agree"] and v["re_zero_rows"] == 0 and v["re_h_nonfinite"] == 0
                                                  for v in _res14.values())
    _rg14 = {u: v["re_s"] / v["re_rows"] for u, v in _res14.items() if "error" not in v}
    _ld14 = {u: v["load_s"] for u, v in _res14.items() if "error" not in v}
    _nx14 = CFG["h14_next"]   # v17-H1: 뒤에 돌 14B 판독기 몫(그 R22 fold 수 x (test 행 x 이 판독기 검증 초/행 + 읽기) + 고정)을 남김
    _rsv14 = ((CFG["r22_next_fixed_s"] + CFG[f"r22_{_nx14}_folds"] * (len(test) * max(_rg14.values()) + max(_ld14.values()))) / 3600
              if _nx14 and CFG[f"{_nx14}_run"] and _rg14 else 0.0)
    _avail_h = CFG["h3s_budget_h"] - (time.time() - T0) / 3600 - CFG["h14_rest_h"] - _rsv14
    _fit = {u: int(max(0.0, _avail_h) * 3600 // (len(test) * _rg14[u] + _ld14[u] + 1e-9)) for u in _rg14}
    _kfit = min(len(_ks), sum(_fit.values()))
    _k = min(_kfit, CFG["r22_h14_folds"])   # v17-H1 R22(결과 전 고정): 12B 이상은 fold 3 (들어가는 것이 3보다 적으면 그만큼)
    H3["h14"]["k_rule"] = dict(avail_h=_avail_h, k_fit=_kfit, r22_cap=CFG["r22_h14_folds"], reserve_next_h=_rsv14, s_per_row={str(u): v for u, v in _rg14.items()}, fit={str(u): v for u, v in _fit.items()}, k=_k, min_folds=CFG["h14_min_folds"])
    if len(_rg14) == len(h14_units):
        _pl5 = {u: _ks[u::_nU] for u in h14_units}
        H3["h14"]["rerun_est_h"] = {str(N): float(max(len(_pl5[u]) * N * _rg14[u] for u in h14_units) / 3600) for N in (4000, 6000)}
        _pl3 = {u: _ks[:CFG["r22_h14_folds"]][u::_nU] for u in h14_units}   # v17-H1: 숨은 test에서 실제로 돌 fold 3개 예상
        H3["h14"]["rerun_est_h_r22"] = {str(N): float(max(len(_pl3[u]) * (N * _rg14[u] + _ld14[u]) for u in h14_units) / 3600) for N in (4000, 6000)}
    h14_use = _ok14 and _k >= CFG["h14_min_folds"]
    _ks_use = _ks[:_k]
    h14_plan = {u: _ks_use[u::_nU] for u in h14_units if _ks_use[u::_nU]}
    H3["h14"]["plan"] = {str(u): v for u, v in h14_plan.items()}
    print(f"[H7] 14B 일치·넘침 기준(일치 ≥ {CFG['h3s_fp16_min_agree']}, 비정상 0) → {'통과' if _ok14 else '못 미침'} | 남은 시간 {_avail_h:.2f}시간, 단위별 들어가는 fold {_fit} → "
          f"fold 수 k = {_k} (최소 {CFG['h14_min_folds']}) → {'14B 씀, fold ' + str(_ks_use) if h14_use else '14B 안 씀'} | 숨은 test 14B fold 5개 예상 {H3['h14'].get('rerun_est_h')}", flush=True)
    if h14_use:
        _errs14 = {}
        _th = [threading.Thread(target=h14_worker, args=(u, h14_units[u], h14_plan[u], _errs14), name=f"h14_unit{u}") for u in h14_plan]
        for t in _th:
            t.start()
        for t in _th:
            t.join()
        if _errs14:
            for u, (e, tb) in _errs14.items():
                H3["notes"].append(f"H7 14B 단위 {u} 스레드 실패: {type(e).__name__}: {str(e)[:200]}")
                print(f"[H7] 단위 {u} 14B 스레드 추적:\n{tb}", flush=True)
            _oku = [u for u in h14_plan if u not in _errs14]
            _left = [k for u in _errs14 for k in h14_plan[u] if k not in H14_TESTS and not any(s_["fold"] == k for s_ in H3["h14"]["skipped"])]
            if _oku:
                H3["notes"].append(f"H7 14B 이어 돌림: 실패한 단위의 fold {_left}를 단위 {_oku[0]}에서 차례로")
                print(f"[H7] {H3['notes'][-1]}", flush=True)
                h14_set_device(h14_units[_oku[0]])
                for k in _left:
                    if (time.time() - T0) / 3600 + np.mean([f["fold_s"] for f in H3["h14"]["folds"]]) / 3600 > CFG["h3s_budget_h"] - CFG["h14_rest_h"]:
                        H3["h14"]["skipped"].append(dict(fold=k, unit=_oku[0], rescue=True))
                        continue
                    tst, rec = h14_job(_oku[0], h14_units[_oku[0]], k)
                    rec["rescued_from"] = [u for u in _errs14 if k in h14_plan[u]][0]
                    H14_TESTS[k] = tst
                    H3["h14"]["folds"].append(rec)
            else:
                H3["notes"].append(f"H7 14B 모든 단위 실패: 끝낸 fold {sorted(H14_TESTS)}만 씀")
                print(f"[H7] {H3['notes'][-1]}", flush=True)
        for rec in H3["h14"]["folds"]:   # test 로짓·은닉 상태에 비정상이 있는 fold는 뺌
            if rec["zero_rows"] > 0 or rec["h_nonfinite"] != 0:
                H14_TESTS.pop(rec["fold"], None)
                H3["h14"]["dropped"].append(dict(fold=rec["fold"], zero_rows=rec["zero_rows"], h_nonfinite=rec["h_nonfinite"]))
                H3["notes"].append(f"H7 14B fold {rec['fold']} 뺌: test 비정상 로짓 {rec['zero_rows']}행, 은닉 NaN·inf {rec['h_nonfinite']}")
                print(f"[H7] {H3['notes'][-1]}", flush=True)
        assert H14_TESTS, "쓸 수 있는 14B fold 모델이 없습니다."
except Exception as e:  # noqa: BLE001
    h14_use = False
    H3["notes"].append(f"H7 14B 쓰지 못함 → 14B 없이 그때 구성: {type(e).__name__}: {str(e)[:200]}")
    print(f"[H7] {H3['notes'][-1]}", flush=True)
H3["h14"].update(tok=H14_TOK.get("rec"), batch=dict(H14_BATCH))
if H14_BATCH:
    _bt = list(H14_BATCH.values())
    print(f"[H7] 14B 배치: 예측 {len(_bt)}번, 배치 {sum(b['batches'] for b in _bt)}개, 예산 쪼갬 {sum(b['split_budget'] for b in _bt)}번, OOM 쪼갬 {sum(b['split_oom'] for b in _bt)}번, "
          f"최대 {max(b['max_rows'] for b in _bt)}행·{max(b['max_tokens'] for b in _bt)}토큰 (예산 {_c14['tok_budget']})", flush=True)
if "k_rule" in H3["h14"] and H3["h14"]["k_rule"]["s_per_row"]:
    H3["h14"]["k_rule"]["h2_s_per_row"] = _c14["h2_s_per_row"]   # H2 1차 실측(fp16 두 장, 배치 16) 비교용 기록
if h14_units is not None:
    for d in devs:
        if d.type == "cuda":
            H3["h14"].setdefault("peak_alloc_gib", {})[str(d)] = torch.cuda.max_memory_allocated(d) / 2**30
    h3s_free(h14_units)
    del h14_units
if torch.cuda.is_available():
    torch.cuda.set_device(device)
if h14_use:
    _done14 = sorted(H14_TESTS)
    h14_test = np.mean([H14_TESTS[k] for k in _done14], axis=0).astype(np.float32).astype(np.float64)
    h14_oof = _h14_raw
    _ct = H3["pick"]["cfg"] + "_h14"
    _cc = CFG["h3s_cfgs"][_ct]
    CFG.update(h3s_mix=_cc["mix"], b3_x_T=_cc["T_full"], h3s_expect=_cc["expect"])
    H3["pick"].update(cfg=_ct, desc=_cc["desc"])
    H3["h14"].update(used=True, folds_done=_done14)
    np.savez(WORK_DIR / "h7_h14_test_logits.npz", h14_test=h14_test, h14_folds=np.stack([H14_TESTS[k] for k in _done14]), fold_k=np.array(_done14),
             ids=test.id.astype(str).values.astype("U"), labels=np.array(LABELS))
    print(f"[H7] 14B 판독기 test = fold 평균: 끝낸 fold {_done14}, 건너뜀 {len(H3['h14']['skipped'])}개, 뺌 {H3['h14']['dropped']} | NaN {int((~np.isfinite(h14_test)).sum())} | "
          f"구성 {_ct} = {_cc['desc']} | X T {_cc['T_full']} | {elapsed()}", flush=True)
else:
    print(f"[H7] 14B 안 씀: 구성 {H3['pick']['cfg']} = {H3['pick']['desc']} 그대로 | {elapsed()}", flush=True)
h3k_mark("h14")
h3k_save()


# ======== 노트북 셀 31 ========
# v17-H1: 둘째 14B(V17H1) 판독기 test 추론 — v16-H7 14B(H11) 셀(이 노트북 셀 29, v17-H1 바꿈 포함)의 이름 사본(h14 → h17, 만든 곳 make_k.py to17).
# 몸통(Qwen3-14B-Base)·구조(L27A)·토크나이저 파일(H11 데이터셋)·계산 방식(fp16 두 장 나누기)은 H11과 같고, 어댑터·OOF만 ntl-v17-h1-weights의 V17H1 파일입니다.
# H11 셀이 모델을 내린 뒤 몸통을 다시 올립니다(두 번째 읽기). 검증 일치 ≥ 0.98·비정상 0이면 fold 3개(R22) → 구성 <그때 구성>_h17, 아니면 V17H1 없이.
h3k_mark("h17_start")
H17_TESTS = {}
h17_oof = h17_test = None
H3["h17"] = dict(used=False, folds=[], skipped=[], dropped=[], mode=CFG["h17"]["mode"])
_c17 = CFG["h17"]
h17_units = None
H17_STATS = {}                   # 예측 tag -> 풀링 깊이 은닉 상태(풀링 토큰)의 NaN·inf 수, 최대 |h|
H17_STATS_LOCK = threading.Lock()
H17_TOK_LOCK = threading.Lock()  # tokenize_all의 TOK_CACHE를 두 단위 스레드가 함께 쓰므로
H17_BATCH = {}                   # 예측 tag -> 배치 수·예산 쪼갬·OOM 쪼갬·최대 토큰
H17_TOK = {}                     # 토크나이저 출처 기록 (한 번만 만듦)


class StyleClassifier17(nn.Module):
    """H11(train_h11_run.py) StyleClassifier와 같은 계산·같은 파라미터 이름(trunk·norms·head). 다른 점: 몸통이 두 장에 나뉘면 깊이마다 장치를 맞추고,
    풀링 깊이 은닉 상태의 NaN·inf 수와 최대 |h|를 stats_tag 이름으로 H17_STATS에 더합니다(fp16 넘침 점검)."""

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
            with H17_STATS_LOCK:
                s_ = H17_STATS.setdefault(self.stats_tag, dict(nonfinite=0, maxabs=0.0))
                s_["nonfinite"] += int(nf)
                s_["maxabs"] = max(s_["maxabs"], float(mx))
        return self.head(self.drop(torch.cat(feats, dim=-1)))


def h17_find_base():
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


def h17_units_of(mode):
    """단위 = 모델 하나가 쓰는 장치 목록. fp16-split: 두 장(CPU 점검은 장치 하나여도 단위 하나), nf4-fp16: 장치마다 하나."""
    if mode == "fp16-split":
        if devs[0].type == "cuda":
            assert len(devs) >= 2, f"fp16-split은 GPU 두 장이 필요합니다: {devs}"
            return [devs[:2]]
        return [devs[:2]]
    return [[d] for d in devs]


def h17_tokenizer(base_dir):
    """S1 msg_e924b28f49f9: Kaggle 14B(V17H1) tokenizer_config.json(md5 064a4c8b…)이 H11 학습 때(5a655ca7…)와 다르므로, 우리 데이터셋의 H11 토크나이저 파일 두 개
    (ntl_v15h11_tokenizer.json·ntl_v15h11_tokenizer_config.json, md5 대조)를 Kaggle 폴더의 토크나이저 쪽 파일 복사본 위에 덮어 씁니다.
    파일이 없거나 md5가 다르면 Kaggle 토크나이저 그대로 + 알림(검증 행 일치 기준이 막음). train 앞 tok_cmp_rows행의 두 토크나이저 id 차이 행 수를 기록합니다."""
    import shutil, tempfile
    from transformers import AutoTokenizer
    if "tok" in H17_TOK:
        return H17_TOK["tok"]
    tok_k = AutoTokenizer.from_pretrained(base_dir, padding_side="right")
    rec = dict(kaggle_cfg_md5=hashlib.md5(Path(f"{base_dir}/tokenizer_config.json").read_bytes()).hexdigest() if Path(f"{base_dir}/tokenizer_config.json").exists() else None)
    srcs = {f: find_optional(f) for f in _c17["tok_files"]}
    bad = {f: (str(p) if p is None else hashlib.md5(p.read_bytes()).hexdigest()) for f, p in srcs.items() if p is None or hashlib.md5(p.read_bytes()).hexdigest() != _c17["tok_files"][f][1]}
    if bad:
        msg = f"V17 14B(V17H1) 토크나이저: 우리 데이터셋 H11 파일 없음·md5 다름 {bad} → Kaggle 14B(V17H1) 토크나이저 그대로 (검증 행 일치가 막음)"
        print(f"[V17] {msg}", flush=True)
        H3.setdefault("notes", []).append(msg)
        rec.update(source="kaggle", bad=bad)
        tok = tok_k
    else:
        tmp = Path(tempfile.mkdtemp(prefix="h17_tok_"))
        for f in os.listdir(base_dir):
            if f.endswith((".json", ".txt")) and not f.startswith("model"):
                shutil.copy2(f"{base_dir}/{f}", tmp / f)
        for f, p in srcs.items():
            shutil.copy2(p, tmp / _c17["tok_files"][f][0])
        tok = AutoTokenizer.from_pretrained(tmp, padding_side="right")
        rec.update(source="dataset", dir=str(tmp), files={f: _c17["tok_files"][f][1] for f in srcs})
    n = min(_c17["tok_cmp_rows"], len(train))
    a = tok_k(list(train.text.values[:n]), add_special_tokens=False)["input_ids"]
    b = tok(list(train.text.values[:n]), add_special_tokens=False)["input_ids"]
    sep_k, sep_h = tok_k(CFG["echo_sep"], add_special_tokens=False)["input_ids"], tok(CFG["echo_sep"], add_special_tokens=False)["input_ids"]
    rec.update(cmp_rows=n, cmp_diff_rows=int(sum(x != y_ for x, y_ in zip(a, b))), sep=dict(kaggle=sep_k, used=sep_h),
               bos_pad=dict(kaggle=[tok_k.bos_token_id, tok_k.pad_token_id], used=[tok.bos_token_id, tok.pad_token_id]))
    print(f"[V17] 14B(V17H1) 토크나이저: {rec['source']} | Kaggle tokenizer_config md5 {rec['kaggle_cfg_md5']} | train 앞 {n}행 id 다른 행 {rec['cmp_diff_rows']} | "
          f"구분 {sep_k} / {sep_h}", flush=True)
    H17_TOK.update(tok=tok, rec=rec)
    return tok


def _h17_fwd(model, ids, mask, pool):
    return model(ids, mask, pool)


def h17_empty_cache():
    if torch.cuda.is_available():
        for d in range(torch.cuda.device_count()):
            with torch.cuda.device(d):
                torch.cuda.empty_cache()


@torch.no_grad()
def h17_predict_logits(model, tok, device, texts, tag):
    """14B(V17H1) 전용 예측 (S1 msg_e924b28f49f9, H2 2차 batches_budget를 옮김): 길이순 bs행 배치에서 폭(가장 긴 행) x 행 수 > tok_budget이면 반으로 계속 쪼갬.
    그래도 GPU 메모리가 모자라면(OOM) 그 배치만 반으로 나눠 다시 함(한 행이 OOM이면 예외). 전역 predict_batch_size는 건드리지 않음. 비정상 로짓 행은 0 + BAD_LOGITS."""
    model.eval()
    with H17_TOK_LOCK:
        ids_list, starts = tokenize_all(tok, texts)
    lengths = np.array([len(x) for x in ids_list])
    out = np.zeros((len(texts), K), dtype=np.float32)
    st = dict(batches=0, split_budget=0, split_oom=0, max_tokens=0, max_rows=0, budget=_c17["tok_budget"], bs=_c17["bs"])
    stack = list(make_batches(lengths, _c17["bs"], False))
    while stack:
        b = stack.pop(0)
        width = int(lengths[b].max())
        if len(b) > 1 and width * len(b) > _c17["tok_budget"]:
            h = (len(b) + 1) // 2
            stack[:0] = [b[:h], b[h:]]
            st["split_budget"] += 1
            continue
        oom = None
        try:
            ids, mask, pool = collate(ids_list, starts, b, CFG["pad_id"], device)
            out[b] = _h17_fwd(model, ids, mask, pool).float().cpu().numpy()
        except torch.OutOfMemoryError as e:
            if len(b) == 1:
                raise
            oom = str(e).splitlines()[0][:160]
        ids = mask = pool = None
        if oom is not None:
            h17_empty_cache()
            h = (len(b) + 1) // 2
            stack[:0] = [b[:h], b[h:]]
            st["split_oom"] += 1
            msg = f"V17 14B(V17H1) OOM ({tag}): {len(b)}행 x 폭 {width} 배치를 반으로 나눠 다시 | {oom}"
            print(f"[V17] {msg}", flush=True)
            H3.setdefault("notes", []).append(msg)
            continue
        st["batches"] += 1
        st["max_tokens"] = max(st["max_tokens"], width * len(b))
        st["max_rows"] = max(st["max_rows"], len(b))
    H17_BATCH[tag] = st
    bad = ~np.isfinite(out).all(1)
    BAD_LOGITS[tag] = BAD_LOGITS.get(tag, 0) + int(bad.sum())
    if bad.any():
        print(f"경고: [{tag}] 비정상 로짓 {bad.sum()}개는 0으로 대체합니다.", flush=True)
        out[bad] = 0
    return out


def h17_timed_predict(model, tok, device, texts, tag):
    """h17_predict_logits와 걸린 초(토큰화 포함, GPU 동기화 뒤)."""
    h3k_sync(device)
    t = time.time()
    out = h17_predict_logits(model, tok, device, texts, tag)
    h3k_sync(device)
    return out, time.time() - t


def h17_build(base_dir, mode, udevs):
    """H11 L27A 판독기를 올립니다. mode: fp16-split / nf4-fp16 / cpu(fp32, 점검). 돌려주는 값: model, tok, info, 입력 장치."""
    import transformers
    from transformers import AutoConfig, AutoModel, AutoTokenizer
    transformers.logging.set_verbosity_error()
    t0 = time.time()
    tok = h17_tokenizer(base_dir)
    assert tok.convert_ids_to_tokens(CFG["bos_id"]) == "<|endoftext|>" and tok.pad_token_id == CFG["pad_id"], (tok.convert_ids_to_tokens(CFG["bos_id"]), tok.pad_token_id)
    cfg = AutoConfig.from_pretrained(base_dir)
    n_orig = cfg.num_hidden_layers
    keep = min(_c17["keep_layers"], n_orig)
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
                dm.update({f"layers.{i}": (g0 if i <= _c17["split_last_gpu0"] else g1) for i in range(_nl)})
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
    depths = [d for d in _c17["depths"] if d <= keep]
    model = StyleClassifier17(trunk, depths, K, amp)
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
    print(f"[V17] 14B(V17H1) 판독기 올림 ({mode}, {info['units']}): {info['model_class']} hidden {info['hidden_size']} / 원래 {n_orig}층 / 남긴 층 {info['keep']} / LoRA 층 {n_lora} / "
          f"Linear4bit {n4} / 학습 파라미터 {trainable:,} / 깊이 {depths} / 누락 키 {info['missing']} / 남는 키 {info['unexpected']} (남긴 층 것 {len(left)}) | "
          f"층 장치 { {d: (v[0], v[-1], len(v)) for d, v in info['layer_devices'].items()} } | 임베딩 {info['emb_device']} {info['emb_dtype']} | 머리 {info['head_device']} | "
          f"autocast {amp} | 읽기 {info['read_s']:.1f}초, 합 {info['total_s']:.1f}초 | GPU 할당 { {k: round(v, 2) for k, v in info['gpu_alloc_gib'].items()} }", flush=True)
    assert info["missing"] == 0 and not left, f"몸통 읽기: 누락 키 {info['missing']}, 남긴 층의 남는 키 {left[:3]}"
    if mode == "fp16-split":
        assert info["layer_devices"].get(str(udevs[0]), []) == list(range(_c17["split_last_gpu0"] + 1)) and info["head_device"] == str(udevs[1]), info["layer_devices"]
    if os.environ.get("NTL_H3K_CPU_CHECK") == "1":
        print("CPU 점검: 14B(V17H1) 구조 assert 끔")
    else:
        assert (info["model_type"] == "qwen3" and info["hidden_size"] == _c17["hidden"] and n_orig == _c17["layers_orig"] and info["keep"] == _c17["keep_layers"]
                and n_lora == _c17["n_lora"] and trainable == _c17["trainable"]), f"H11 L27A 구조가 아닙니다: {info}"
        if mode == "nf4-fp16":
            assert n4 == _c17["n_linear4bit"], f"Linear4bit {n4} != {_c17['n_linear4bit']}"
    return model, tok, info, in_dev


def h17_load_adapter(model, path, fold):
    """H11 fold 어댑터를 얹습니다. 라벨 순서·구조(L27A)·입력 방식이 맞고 학습 파라미터 키 집합이 모델과 같아야 합니다(어긋나면 예외)."""
    ckpt = torch.load(path, map_location="cpu", weights_only=True)
    assert list(ckpt["labels"]) == LABELS, f"{path}의 라벨 순서가 노트북 LABELS와 다릅니다."
    want = {k: CFG[k] for k in ("echo_input", "echo_sep", "lora_targets", "lora_r", "lora_alpha", "max_len", "bos_id", "pad_id")}
    want.update({k: _c17[k] for k in ("struct", "keep_layers", "depths", "lora_pool_mode")})
    for key, v in want.items():
        assert ckpt["cfg"].get(key) == v, f"{path}의 {key}={ckpt['cfg'].get(key)!r}가 14B(V17H1) 설정 {v!r}와 다릅니다."
    assert int(ckpt["seed"]) == int(_c17["seed"]) and int(ckpt["fold"]) == int(fold), f"{path}의 seed {ckpt['seed']}·fold {ckpt['fold']} != {_c17['seed']}·{fold}"
    w_, g_ = {n for n, p in model.named_parameters() if p.requires_grad}, set(ckpt["state"])
    assert w_ == g_, f"{path}의 학습 파라미터 키가 모델과 다릅니다: 없는 것 {len(w_ - g_)}, 남는 것 {len(g_ - w_)}"
    r_ = model.load_state_dict(ckpt["state"], strict=False)
    assert not r_.unexpected_keys, r_.unexpected_keys
    model.eval()


def h17_job(u, unit, k, rows=None):
    """단위 u의 모델에 fold k 어댑터를 얹어 test 로짓을 냅니다. rows를 주면 test 대신 그 train 행(검증 행)을 계산해 V17H1 OOF와 비교한 기록을 냅니다."""
    model, tok, _, in_dev = unit
    p = h17_paths[k]
    md5 = hashlib.md5(Path(p).read_bytes()).hexdigest()
    h3k_sync(in_dev)
    t0 = time.time()
    h17_load_adapter(model, p, fold=k)
    rec = dict(fold=k, unit=u, device=str(in_dev), file=str(p), md5=md5, load_s=time.time() - t0)
    if rows is not None:
        tag = f"h17_re_fold{k}"
        model.stats_tag = tag
        re_, s = h17_timed_predict(model, tok, in_dev, train.text.values[rows], tag)
        model.stats_tag = None
        ref = _h17_raw[rows]
        st = H17_STATS.get(tag, {})
        rec.update(re_rows=int(len(rows)), re_s=s, re_ba=float(balanced_accuracy_score(y[rows], re_.argmax(1))), re_ba_bf16=float(balanced_accuracy_score(y[rows], ref.argmax(1))),
                   re_top1_agree=float((re_.argmax(1) == ref.argmax(1)).mean()), re_n_diff=int((re_.argmax(1) != ref.argmax(1)).sum()),
                   re_maxdiff=float(np.abs(re_ - ref).max()), re_meandiff=float(np.abs(re_ - ref).mean()), re_zero_rows=int(BAD_LOGITS.get(tag, 0)),
                   re_h_nonfinite=int(st.get("nonfinite", -1)), re_h_maxabs=float(st.get("maxabs", float("nan"))))
        return None, rec
    tag = f"h17_test_fold{k}"
    model.stats_tag = tag
    tst, test_s = h17_timed_predict(model, tok, in_dev, test.text.values, tag)
    model.stats_tag = None
    assert tst.shape == (len(test), K)
    st = H17_STATS.get(tag, {})
    rec.update(test_rows=len(test), test_s=test_s, zero_rows=int(BAD_LOGITS.get(tag, 0)), h_nonfinite=int(st.get("nonfinite", -1)), h_maxabs=float(st.get("maxabs", float("nan"))),
               fold_s=time.time() - t0, elapsed_min=(time.time() - T0) / 60)
    print(f"[V17] 단위 {u} ({in_dev}) 14B(V17H1) fold {k}: {Path(p).name} md5 {md5} 읽기 {rec['load_s']:.1f}초 | test {len(test)}행 {test_s:.1f}초 "
          f"({test_s / max(len(test), 1):.4f}초/행) | 0으로 바꾼 행 {rec['zero_rows']} | 은닉 NaN·inf {rec['h_nonfinite']} 최대 |h| {rec['h_maxabs']:.4g} | "
          f"모델 합 {rec['fold_s']:.1f}초 | {elapsed()}", flush=True)
    return tst, rec


def h17_set_device(unit):
    if unit[3].type == "cuda":
        torch.cuda.set_device(unit[3])


def h17_check_worker(u, unit, k, res):
    try:
        h17_set_device(unit)
        res[u] = h17_job(u, unit, k, rows=np.where(_h17_fold == k)[0])[1]
    except BaseException as e:  # noqa: BLE001
        res[u] = dict(fold=k, error=f"{type(e).__name__}: {str(e)[:300]}")


def h17_worker(u, unit, ks, errs):
    try:
        h17_set_device(unit)
        for j, k in enumerate(ks):
            el_h = (time.time() - T0) / 3600
            mine = [f["fold_s"] for f in H3["h17"]["folds"] if f["unit"] == u]
            avg_h = float(np.mean(mine)) / 3600 if mine else 0.0
            if j > 0 and el_h + avg_h > CFG["h3s_budget_h"] - CFG["h17_rest_h"]:
                with H3S_LOCK:
                    H3["h17"]["skipped"].append(dict(fold=k, unit=u, elapsed_h=el_h, avg_fold_h=avg_h))
                print(f"[V17] SKIP 단위 {u} 14B(V17H1) fold {k}: 경과 {el_h:.2f}시간 + 이 단위의 14B(V17H1) 모델 평균 {avg_h:.2f}시간 > {CFG['h3s_budget_h'] - CFG['h17_rest_h']:.2f}시간", flush=True)
                continue
            tst, rec = h17_job(u, unit, k)
            with H3S_LOCK:
                H17_TESTS[k] = tst
                H3["h17"]["folds"].append(rec)
            h3k_save()
    except BaseException as e:  # noqa: BLE001
        import traceback
        errs[u] = (e, traceback.format_exc()[-1500:])
        print(f"[V17] 단위 {u} 14B(V17H1) 스레드 예외: {type(e).__name__}: {str(e)[:300]}", flush=True)


h17_use = False
try:
    assert CFG["h17_run"], "설정 h17_run False (v17-H1 design.md 11장: 바꾸기 = 이 판독기 가중 0) — 몸통을 올리지 않음"
    h17_paths = {k: find_optional(_c17["file"].format(k=k)) for k in CFG["h3k_folds"]}
    assert all(p is not None for p in h17_paths.values()), f"14B(V17H1) fold 어댑터가 입력에 없습니다: {h17_paths}"
    _p17 = find_optional(_c17["oof_file"])
    assert _p17 is not None, f"{_c17['oof_file']}가 입력에 없습니다."
    _z17 = np.load(_p17)
    assert (_z17["ids"].astype(str) == train.id.astype(str).values).all() and (_z17["y"] == y).all(), "14B(V17H1) OOF의 지문 순서가 train과 다릅니다."
    assert [str(v) for v in _z17["labels"]] == LABELS, "14B(V17H1) OOF의 라벨 순서가 노트북 LABELS와 다릅니다."
    _h17_raw = _z17["oof"].astype(np.float64)  # ntl_eval.py가 판독기 로짓을 float64로 읽으므로 같은 값이 나오게
    assert _h17_raw.shape == (len(train), K) and np.isfinite(_h17_raw).all()
    _h17_fold = _z17["fold"].astype(int)
    assert (_h17_fold == _fold_pc).all(), "14B(V17H1) OOF의 fold가 H3m OOF의 fold와 다릅니다."
    H3["h17"]["oof"] = dict(file=_p17.name, md5=hashlib.md5(_p17.read_bytes()).hexdigest(), ba=float(balanced_accuracy_score(y, _h17_raw.argmax(1))))
    print(f"[V17] 14B(V17H1) OOF {_p17.name} md5 {H3['h17']['oof']['md5']} | 단독 OOF BA {H3['h17']['oof']['ba']:.4f}", flush=True)
    base_dir17 = h17_find_base()
    assert base_dir17 is not None, "Qwen3-14B-Base 입력이 없습니다."
    _units_dev = h17_units_of(_c17["mode"])
    _mode17 = _c17["mode"] if devs[0].type == "cuda" else "cpu"
    _ks = list(CFG["h3k_folds"])
    _nU = len(_units_dev)
    H3["h17"]["units"] = [[str(d) for d in ud] for ud in _units_dev]
    h17_units = {}
    for u, ud in enumerate(_units_dev):
        for d in ud:
            if d.type == "cuda":
                torch.cuda.reset_peak_memory_stats(d)
        h17_units[u] = h17_build(base_dir17, _mode17, ud)
        H3.setdefault("build", {})[f"{u}_h17_{_mode17}"] = h17_units[u][2]
    if devs[0].type == "cuda":
        torch.cuda.set_device(devs[0])
    h3k_mark("h17_ready")
    _res17 = {}
    _th = [threading.Thread(target=h17_check_worker, args=(u, h17_units[u], _ks[u], _res17), name=f"h17_chk{u}") for u in h17_units]
    for t in _th:
        t.start()
    for t in _th:
        t.join()
    H3["h17"]["check"] = {str(u): v for u, v in _res17.items()}
    for u, v in sorted(_res17.items()):
        print(f"[V17] 14B(V17H1) 검증: 단위 {u} fold {v['fold']} " + (f"오류 {v['error']}" if "error" in v else
              f"{v['re_rows']}행 {v['re_s']:.1f}초 ({v['re_s'] / v['re_rows']:.4f}초/행) BA {v['re_ba']:.4f} (bf16 OOF {v['re_ba_bf16']:.4f}) | 1순위 일치 {v['re_top1_agree']:.4f} "
              f"(다른 행 {v['re_n_diff']}), 로짓 최대 차이 {v['re_maxdiff']:.4g}, 0으로 바꾼 행 {v['re_zero_rows']} | 은닉 상태 NaN·inf {v['re_h_nonfinite']}, 최대 |h| {v['re_h_maxabs']:.4g}"), flush=True)
    _ok17 = len(_res17) == len(h17_units) and all("error" not in v and v["re_top1_agree"] >= CFG["h3s_fp16_min_agree"] and v["re_zero_rows"] == 0 and v["re_h_nonfinite"] == 0
                                                  for v in _res17.values())
    _rg17 = {u: v["re_s"] / v["re_rows"] for u, v in _res17.items() if "error" not in v}
    _ld17 = {u: v["load_s"] for u, v in _res17.items() if "error" not in v}
    _nx17 = CFG["h17_next"]   # v17-H1: 뒤에 돌 14B(V17H1) 판독기 몫(그 R22 fold 수 x (test 행 x 이 판독기 검증 초/행 + 읽기) + 고정)을 남김
    _rsv17 = ((CFG["r22_next_fixed_s"] + CFG[f"r22_{_nx17}_folds"] * (len(test) * max(_rg17.values()) + max(_ld17.values()))) / 3600
              if _nx17 and CFG[f"{_nx17}_run"] and _rg17 else 0.0)
    _avail_h = CFG["h3s_budget_h"] - (time.time() - T0) / 3600 - CFG["h17_rest_h"] - _rsv17
    _fit = {u: int(max(0.0, _avail_h) * 3600 // (len(test) * _rg17[u] + _ld17[u] + 1e-9)) for u in _rg17}
    _kfit = min(len(_ks), sum(_fit.values()))
    _k = min(_kfit, CFG["r22_h17_folds"])   # v17-H1 R22(결과 전 고정): 12B 이상은 fold 3 (들어가는 것이 3보다 적으면 그만큼)
    H3["h17"]["k_rule"] = dict(avail_h=_avail_h, k_fit=_kfit, r22_cap=CFG["r22_h17_folds"], reserve_next_h=_rsv17, s_per_row={str(u): v for u, v in _rg17.items()}, fit={str(u): v for u, v in _fit.items()}, k=_k, min_folds=CFG["h17_min_folds"])
    if len(_rg17) == len(h17_units):
        _pl5 = {u: _ks[u::_nU] for u in h17_units}
        H3["h17"]["rerun_est_h"] = {str(N): float(max(len(_pl5[u]) * N * _rg17[u] for u in h17_units) / 3600) for N in (4000, 6000)}
        _pl3 = {u: _ks[:CFG["r22_h17_folds"]][u::_nU] for u in h17_units}   # v17-H1: 숨은 test에서 실제로 돌 fold 3개 예상
        H3["h17"]["rerun_est_h_r22"] = {str(N): float(max(len(_pl3[u]) * (N * _rg17[u] + _ld17[u]) for u in h17_units) / 3600) for N in (4000, 6000)}
    h17_use = _ok17 and _k >= CFG["h17_min_folds"]
    _ks_use = _ks[:_k]
    h17_plan = {u: _ks_use[u::_nU] for u in h17_units if _ks_use[u::_nU]}
    H3["h17"]["plan"] = {str(u): v for u, v in h17_plan.items()}
    print(f"[V17] 14B(V17H1) 일치·넘침 기준(일치 ≥ {CFG['h3s_fp16_min_agree']}, 비정상 0) → {'통과' if _ok17 else '못 미침'} | 남은 시간 {_avail_h:.2f}시간, 단위별 들어가는 fold {_fit} → "
          f"fold 수 k = {_k} (최소 {CFG['h17_min_folds']}) → {'14B(V17H1) 씀, fold ' + str(_ks_use) if h17_use else '14B(V17H1) 안 씀'} | 숨은 test 14B(V17H1) fold 5개 예상 {H3['h17'].get('rerun_est_h')}", flush=True)
    if h17_use:
        _errs17 = {}
        _th = [threading.Thread(target=h17_worker, args=(u, h17_units[u], h17_plan[u], _errs17), name=f"h17_unit{u}") for u in h17_plan]
        for t in _th:
            t.start()
        for t in _th:
            t.join()
        if _errs17:
            for u, (e, tb) in _errs17.items():
                H3["notes"].append(f"V17 14B(V17H1) 단위 {u} 스레드 실패: {type(e).__name__}: {str(e)[:200]}")
                print(f"[V17] 단위 {u} 14B(V17H1) 스레드 추적:\n{tb}", flush=True)
            _oku = [u for u in h17_plan if u not in _errs17]
            _left = [k for u in _errs17 for k in h17_plan[u] if k not in H17_TESTS and not any(s_["fold"] == k for s_ in H3["h17"]["skipped"])]
            if _oku:
                H3["notes"].append(f"V17 14B(V17H1) 이어 돌림: 실패한 단위의 fold {_left}를 단위 {_oku[0]}에서 차례로")
                print(f"[V17] {H3['notes'][-1]}", flush=True)
                h17_set_device(h17_units[_oku[0]])
                for k in _left:
                    if (time.time() - T0) / 3600 + np.mean([f["fold_s"] for f in H3["h17"]["folds"]]) / 3600 > CFG["h3s_budget_h"] - CFG["h17_rest_h"]:
                        H3["h17"]["skipped"].append(dict(fold=k, unit=_oku[0], rescue=True))
                        continue
                    tst, rec = h17_job(_oku[0], h17_units[_oku[0]], k)
                    rec["rescued_from"] = [u for u in _errs17 if k in h17_plan[u]][0]
                    H17_TESTS[k] = tst
                    H3["h17"]["folds"].append(rec)
            else:
                H3["notes"].append(f"V17 14B(V17H1) 모든 단위 실패: 끝낸 fold {sorted(H17_TESTS)}만 씀")
                print(f"[V17] {H3['notes'][-1]}", flush=True)
        for rec in H3["h17"]["folds"]:   # test 로짓·은닉 상태에 비정상이 있는 fold는 뺌
            if rec["zero_rows"] > 0 or rec["h_nonfinite"] != 0:
                H17_TESTS.pop(rec["fold"], None)
                H3["h17"]["dropped"].append(dict(fold=rec["fold"], zero_rows=rec["zero_rows"], h_nonfinite=rec["h_nonfinite"]))
                H3["notes"].append(f"V17 14B(V17H1) fold {rec['fold']} 뺌: test 비정상 로짓 {rec['zero_rows']}행, 은닉 NaN·inf {rec['h_nonfinite']}")
                print(f"[V17] {H3['notes'][-1]}", flush=True)
        assert H17_TESTS, "쓸 수 있는 14B(V17H1) fold 모델이 없습니다."
except Exception as e:  # noqa: BLE001
    h17_use = False
    H3["notes"].append(f"V17 14B(V17H1) 쓰지 못함 → 14B(V17H1) 없이 그때 구성: {type(e).__name__}: {str(e)[:200]}")
    print(f"[V17] {H3['notes'][-1]}", flush=True)
H3["h17"].update(tok=H17_TOK.get("rec"), batch=dict(H17_BATCH))
if H17_BATCH:
    _bt = list(H17_BATCH.values())
    print(f"[V17] 14B(V17H1) 배치: 예측 {len(_bt)}번, 배치 {sum(b['batches'] for b in _bt)}개, 예산 쪼갬 {sum(b['split_budget'] for b in _bt)}번, OOM 쪼갬 {sum(b['split_oom'] for b in _bt)}번, "
          f"최대 {max(b['max_rows'] for b in _bt)}행·{max(b['max_tokens'] for b in _bt)}토큰 (예산 {_c17['tok_budget']})", flush=True)
if "k_rule" in H3["h17"] and H3["h17"]["k_rule"]["s_per_row"]:
    H3["h17"]["k_rule"]["h2_s_per_row"] = _c17["h2_s_per_row"]   # H2 1차 실측(fp16 두 장, 배치 16) 비교용 기록
if h17_units is not None:
    for d in devs:
        if d.type == "cuda":
            H3["h17"].setdefault("peak_alloc_gib", {})[str(d)] = torch.cuda.max_memory_allocated(d) / 2**30
    h3s_free(h17_units)
    del h17_units
if torch.cuda.is_available():
    torch.cuda.set_device(device)
if h17_use:
    _done17 = sorted(H17_TESTS)
    h17_test = np.mean([H17_TESTS[k] for k in _done17], axis=0).astype(np.float32).astype(np.float64)
    h17_oof = _h17_raw
    _ct = H3["pick"]["cfg"] + "_h17"
    _cc = CFG["h3s_cfgs"][_ct]
    CFG.update(h3s_mix=_cc["mix"], b3_x_T=_cc["T_full"], h3s_expect=_cc["expect"])
    H3["pick"].update(cfg=_ct, desc=_cc["desc"])
    H3["h17"].update(used=True, folds_done=_done17)
    np.savez(WORK_DIR / "h7_h17_test_logits.npz", h17_test=h17_test, h17_folds=np.stack([H17_TESTS[k] for k in _done17]), fold_k=np.array(_done17),
             ids=test.id.astype(str).values.astype("U"), labels=np.array(LABELS))
    print(f"[V17] 14B(V17H1) 판독기 test = fold 평균: 끝낸 fold {_done17}, 건너뜀 {len(H3['h17']['skipped'])}개, 뺌 {H3['h17']['dropped']} | NaN {int((~np.isfinite(h17_test)).sum())} | "
          f"구성 {_ct} = {_cc['desc']} | X T {_cc['T_full']} | {elapsed()}", flush=True)
else:
    print(f"[V17] 14B(V17H1) 안 씀: 구성 {H3['pick']['cfg']} = {H3['pick']['desc']} 그대로 | {elapsed()}", flush=True)
h3k_mark("h17")
h3k_save()


# ======== 노트북 셀 33 ========
import itertools


def log_softmax_np(x, temperature=1.0):
    x = x / temperature
    x = x - x.max(1, keepdims=True)
    return x - np.log(np.exp(x).sum(1, keepdims=True))


def best_temperature(scores, labels, grid=(0.05, 0.1, 0.2, 0.3, 0.5, 0.75, 1, 1.5, 2, 3)):
    nll = [-log_softmax_np(scores, t)[np.arange(len(labels)), labels].mean() for t in grid]
    return grid[int(np.argmin(nll))]


def ba(lp, idx=None):
    idx = np.arange(len(y)) if idx is None else idx
    return balanced_accuracy_score(y[idx], lp[idx].argmax(1))


def blend(lps, w):
    return sum(w[k] * lps[k] for k in w if w[k])


T_NG = best_temperature(oof_ng, y)
ng_oof_lp, ng_test_lp = log_softmax_np(oof_ng, T_NG), log_softmax_np(ng_test, T_NG)
oof_lps, test_lps = {"ng": ng_oof_lp}, {"ng": ng_test_lp}
print("n-gram 온도:", T_NG)
lora_lp = lora_test_lp = deb_lp = deb_test_lp = None
if lora_oof is not None:
    T_LORA = best_temperature(lora_oof, y)
    lora_lp, lora_test_lp = log_softmax_np(lora_oof, T_LORA), log_softmax_np(lora_test, T_LORA)
    oof_lps["lora"], test_lps["lora"] = lora_lp, lora_test_lp
    print("LoRA 온도:", T_LORA)
    # v15-H3s(b″): LoRA 자리 = 4B·H3m·H9 판독기 log 확률(각자 OOF 온도)의 가중 평균을 다시 정규화 (E1 ntl_eval --readers config(), 게이트 입력 mix).
    # 몫 0인 판독기는 빼고(H9을 못 쓴 구성은 H9 몫 0), 몫 1 하나면 그 log 확률 그대로
    _mw = CFG["h3s_mix"]
    T_H3M = None if h3m_oof is None else best_temperature(h3m_oof, y)   # v17-H1: H3m 추론 뺌 (몫 0)
    assert h3m_oof is not None or not _mw.get("H3m", 0), "H3m 몫이 있는데 H3m 로짓이 없습니다."
    _rd = [(_mw["4B"], lora_lp, lora_test_lp)] + ([] if h3m_oof is None else [(_mw["H3m"], log_softmax_np(h3m_oof, T_H3M), log_softmax_np(h3m_test, T_H3M))])
    T_H9 = None
    if _mw.get("H9", 0):
        assert h9_oof is not None and h9_test is not None, "H9 몫이 있는데 H9 로짓이 없습니다."
        T_H9 = best_temperature(h9_oof, y)
        _rd.append((_mw["H9"], log_softmax_np(h9_oof, T_H9), log_softmax_np(h9_test, T_H9)))
    T_H14 = None   # v16-H7: 14B(H11) 판독기 (몫 0이면 뺌)
    if _mw.get("H14", 0):
        assert h14_oof is not None and h14_test is not None, "14B 몫이 있는데 14B 로짓이 없습니다."
        T_H14 = best_temperature(h14_oof, y)
        _rd.append((_mw["H14"], log_softmax_np(h14_oof, T_H14), log_softmax_np(h14_test, T_H14)))
    T_H17 = None   # v17-H1: 둘째 14B(V17H1) 판독기 (몫 0이면 뺌)
    if _mw.get("H17", 0):
        assert h17_oof is not None and h17_test is not None, "V17H1 몫이 있는데 V17H1 로짓이 없습니다."
        T_H17 = best_temperature(h17_oof, y)
        _rd.append((_mw["H17"], log_softmax_np(h17_oof, T_H17), log_softmax_np(h17_test, T_H17)))
    _nz = [r_ for r_ in _rd if r_[0]]
    if not _nz:   # v17-H1: H9·H11·V17H1을 모두 못 씀 (4B·H3m은 돌리지 않음)
        print(f"== H3S FAIL == (판독기 없음) 구성 {H3.get('pick')} | 알림 {H3.get('notes')}", flush=True)
        raise RuntimeError("v17-H1: 쓸 수 있는 판독기가 없습니다 (H9·H11·V17H1 모두 못 씀).")
    if len(_nz) == 1 and _nz[0][0] == 1:
        lora_lp, lora_test_lp = _nz[0][1], _nz[0][2]
    else:
        lora_lp = log_softmax_np(sum(w_ * a_ for w_, a_, _ in _nz))
        lora_test_lp = log_softmax_np(sum(w_ * b_ for w_, _, b_ in _nz))
    oof_lps["lora"], test_lps["lora"] = lora_lp, lora_test_lp
    H3["mix"] = dict(w=dict(_mw), T_4B=float(T_LORA), T_H3M=None if T_H3M is None else float(T_H3M), T_H9=None if T_H9 is None else float(T_H9),
                     T_H14=None if T_H14 is None else float(T_H14), T_H17=None if T_H17 is None else float(T_H17))
    print(f"LoRA 자리 = 판독기 앙상블 " + " / ".join(f"{n_} {w_:.3f}" for n_, w_ in _mw.items()) + f" (H9 온도 {T_H9}, H11 온도 {T_H14}, V17H1 온도 {T_H17}, 구성 {H3.get('pick')})")
if deb_oof is not None:
    T_DEB = best_temperature(deb_oof, y)
    deb_lp, deb_test_lp = log_softmax_np(deb_oof, T_DEB), log_softmax_np(deb_test, T_DEB)
    oof_lps["deb"], test_lps["deb"] = deb_lp, deb_test_lp
    print("DeBERTa 온도:", T_DEB)

for name, lp in oof_lps.items():
    print(f"{name:>5} 단독 OOF BA {ba(lp):.4f} (fold 0: {ba(lp, holdout_idx):.4f})")
if lora_lp is not None and deb_lp is not None:
    pl, pdb = lora_lp.argmax(1), deb_lp.argmax(1)
    print(f"LoRA와 DeBERTa의 1순위가 다른 지문 {(pl != pdb).mean():.1%} | 정확도: LoRA {(pl == y).mean():.1%}, "
          f"DeBERTa {(pdb == y).mean():.1%}, 둘 중 하나라도 맞힘 {((pl == y) | (pdb == y)).mean():.1%}")

others = [n for n in oof_lps if n != "ng"]
grid = []
for combo in itertools.product(range(11), repeat=len(others)):
    if sum(combo) <= 10:
        w = {n: c / 10 for n, c in zip(others, combo)}
        w["ng"] = round(1 - sum(w.values()), 1)
        grid.append(w)
scores = np.array([ba(blend(oof_lps, w)) for w in grid])

if "deb" in oof_lps:
    fixed = CFG["blend3"]
elif "lora" in oof_lps:
    fixed = None if CFG["blend_w"] is None else {"lora": CFG["blend_w"], "ng": 1 - CFG["blend_w"]}
else:
    fixed = {"ng": 1.0}

fmt = lambda w: ", ".join(f"{k}={v:.1f}" for k, v in w.items())
for i in np.argsort(-scores)[:5]:
    print(f"  OOF BA {scores[i]:.4f} | {fmt(grid[i])}")
if "lora" in oof_lps and "deb" in oof_lps:
    ref = {"lora": 0.6, "deb": 0.0, "ng": 0.4}
    print(f"  (v6 가중치 {fmt(ref)}: OOF BA {ba(blend(oof_lps, ref)):.4f})")

if fixed is None:
    weights = grid[int(scores.argmax())]
    nested = np.zeros(len(y), dtype=int)
    for a, b in cv_folds:
        w_in = grid[int(np.argmax([ba(blend(oof_lps, w), a) for w in grid]))]
        nested[b] = blend(oof_lps, w_in)[b].argmax(1)
    print(f"선택한 가중치 (OOF 최고): {fmt(weights)} | OOF BA {scores.max():.4f}, "
          f"nested BA {balanced_accuracy_score(y, nested):.4f}")
else:
    weights = fixed
    print(f"고정한 가중치: {fmt(weights)}")
blend_w = weights.get("lora", 0.0)
eval_idx = np.arange(len(train))
eval_lp, test_lp = blend(oof_lps, weights), blend(test_lps, weights)

np.savez(WORK_DIR / "oof_v10.npz", y=y, ids=train.id.astype(str).values.astype("U"),
         **{f"{k}_logits": v for k, v in {"ng": oof_ng, "lora": lora_oof, "deb": deb_oof}.items() if v is not None})
print(f"최종 검증 BA (OOF, n={len(eval_idx)}): {ba(eval_lp):.4f} | fold 0만 (v3과 비교용): {ba(eval_lp, holdout_idx):.4f}")
H3["weights"] = dict(weights)  # v15-H3s


# ======== 노트북 셀 35 ========
from scipy.special import log_softmax, logsumexp
from sklearn.linear_model import LogisticRegression

FAMILIES = {p: [L2I[l] for l in LABELS if l.startswith(p)] for p in ("gpt", "gemini", "claude", "glm")}


def gate_features(cols, lps):
    return np.hstack([lp[:, cols] for lp in lps])


def fit_specialist(cols, rows, lps):
    """회사 cols의 정답 지문(rows 중)만으로, 각 분기의 회사 열 log 확률 -> 회사 안 모델을 맞히는 LR."""
    rows = rows[np.isin(y[rows], cols)]
    target = np.searchsorted(cols, y[rows])
    return LogisticRegression(C=CFG["gate_c"], max_iter=3000).fit(gate_features(cols, lps)[rows], target)


def apply_gate(lp, cols, spec_lp, alpha):
    """1순위가 회사 cols 안인 행만, 회사 확률 질량은 그대로 두고 회사 안 분포를 특화 분류기 쪽으로 alpha만큼 옮깁니다."""
    out = lp.copy()
    sub = lp[:, cols]
    mass = logsumexp(sub, axis=1, keepdims=True)
    new = log_softmax((1 - alpha) * (sub - mass) + alpha * spec_lp, axis=1) + mass
    gated = np.isin(lp.argmax(1), cols)[:, None]
    out[:, cols] = np.where(gated, new, sub)
    return out


def within_acc(lp, cols):
    m = np.isin(y, cols)
    return (lp[m][:, cols].argmax(1) == np.searchsorted(cols, y[m])).mean()


eval_lp_pre, test_lp_pre = eval_lp, test_lp
if CFG["use_gate"] and lora_oof is not None:
    gate_oof_lps = [ng_oof_lp, lora_lp] + ([deb_lp] if deb_lp is not None else [])
    gate_test_lps = [ng_test_lp, lora_test_lp] + ([deb_test_lp] if deb_test_lp is not None else [])
    print("게이트 입력 분기:", "n-gram, LoRA" + (", DeBERTa" if deb_lp is not None else ""))
    gated_oof, gated_test = eval_lp.copy(), test_lp.copy()
    for name, cols in FAMILIES.items():
        # OOF: 특화 분류기도 fold 밖에서 학습해 검증 점수가 새지 않게 합니다.
        spec_oof = np.zeros((len(train), len(cols)))
        for a, b in cv_folds:
            m = fit_specialist(cols, a, gate_oof_lps)
            spec_oof[b] = m.predict_log_proba(gate_features(cols, gate_oof_lps)[b])
        spec_test = fit_specialist(cols, np.arange(len(train)), gate_oof_lps).predict_log_proba(
            gate_features(cols, gate_test_lps))
        grid = {a_: balanced_accuracy_score(y, apply_gate(gated_oof, cols, spec_oof, a_).argmax(1))
                for a_ in (0, 0.25, 0.5, 0.75, 1.0)}
        alpha = CFG["gate_alpha"][name] if CFG["gate_alpha"] else max(grid, key=grid.get)
        inC = np.isin(y, cols)
        spec_acc = (spec_oof[inC].argmax(1) == np.searchsorted(cols, y[inC])).mean()
        print(f"[{name}] 회사 안 정확도 블렌드 {within_acc(eval_lp, cols):.3f}, 특화 분류기 {spec_acc:.3f} | "
              f"alpha {alpha} 사용, alpha별 OOF BA {({k: round(float(v), 4) for k, v in grid.items()})}")
        gated_oof = apply_gate(gated_oof, cols, spec_oof, alpha)
        gated_test = apply_gate(gated_test, cols, spec_test, alpha)
    eval_lp, test_lp = gated_oof, gated_test
    print(f"OOF BA: 블렌드 {balanced_accuracy_score(y, eval_lp_pre.argmax(1)):.4f} -> 게이트 "
          f"{balanced_accuracy_score(y, eval_lp.argmax(1)):.4f} | OOF에서 바뀐 지문 "
          f"{(eval_lp.argmax(1) != eval_lp_pre.argmax(1)).sum()}개, 테스트에서 바뀐 지문 "
          f"{(test_lp.argmax(1) != test_lp_pre.argmax(1)).sum()}개 / {len(test)}개")
else:
    print("회사 게이트를 건너뜁니다 (use_gate=False 또는 LoRA 없음).")


# ======== 노트북 셀 37 ========
# v15-B3k: X 슬롯 재분배 정의 (실행은 다음 셀)
import types
from scipy.special import expit

# ---- analysis_v14/H22_pair_xenc/h22lib.py 원문 그대로 (make_b3k_kernel.py가 잘라 넣음) ----
L = L2I
PAIRS = {"gem": ("gemini-3.7-flash", "gemini-3.8-flash"), "glm": ("glm-5.3", "glm-5.3-flash"),
         "fg53": ("claude-fable-5", "glm-5.3"), "fgfl": ("claude-fable-5", "glm-5.3-flash")}
NAMES = list(PAIRS)
BETA = 0.5
TGRID = (0.05, 0.1, 0.2, 0.3, 0.5, 0.75, 1, 1.5, 2, 3)
TGRID22 = TGRID + (5, 8)


def ab(name):
    a, b = PAIRS[name]
    return L[a], L[b]


def top2(S):
    o = np.argsort(-S, 1)[:, :2]
    return np.sort(o, 1)


def pair_T(z, m, ya, grid=TGRID):
    """이진 log-odds z의 온도: 행 m에서 이진 NLL 최소 (격자)."""
    nll = [-np.mean(np.where(ya[m], np.log(expit(z[m] / t) + 1e-12), np.log(expit(-z[m] / t) + 1e-12))) for t in grid]
    return grid[int(np.argmin(nll))]


def partner_struct(Gs, cl, src):
    """표본 하나의 짝 상대 구조. Gs = 슬롯의 게이트 뒤 G (= G[src]), cl = 슬롯 묶음, src = 슬롯 원본 행.
    돌려주는 값: {쌍: (X 슬롯 번호 배열, 원본 행 배열, [짝 상대 원본 행 목록])}, A 슬롯 수 {쌍: 개수}."""
    t2 = top2(Gs)
    out, nA = {}, {}
    for n in NAMES:
        a, bb = ab(n)
        A = np.where((t2 == np.sort([a, bb])).all(1))[0]
        nA[n] = len(A)
        by = {}
        for i in A:
            by.setdefault(cl[i], []).append(i)
        xs, ss, ps = [], [], []
        for i in A:
            js = [int(src[j]) for j in by[cl[i]] if j != i and src[j] != src[i]]
            if js:
                xs.append(i)
                ss.append(int(src[i]))
                ps.append(js)
        out[n] = (np.array(xs, dtype=int), np.array(ss, dtype=int), ps)
    return out, nA


def zvals(struct, xs):
    """군의 z: {쌍: (X 슬롯, z 배열)}. 필요한 c가 없으면 KeyError(R6)."""
    out = {}
    for n, (slots, srcs, ps) in struct.items():
        cp = xs.c[n]
        out[n] = (slots, np.array([np.mean([cp[(si, sj)] for sj in js]) for si, js in zip(srcs, ps)], dtype=np.float64))
    return out


def need_keys(struct):
    """표본에 필요한 (src_i, src_j, 쌍) 집합 (R5 needed_pairs 재생성)."""
    return {(int(si), int(sj), n) for n, (_, srcs, ps) in struct.items() for si, js in zip(srcs, ps) for sj in js}


def nested_T(zx, src_fold, y_src, grid=TGRID22, nfold=5):
    """T_{p,k} (설계 4.3절): OOF m18 X_p ∩ (정답 쌍 안) ∩ (fold ≠ k) 행에서 z로 이진 NLL 최소. zx = zvals(OOF m18)
    (OOF m18은 슬롯 = 원본 행). src_fold, y_src = 원본 행의 fold, 정답. 돌려주는 값: {쌍: [T_0, ..., T_4]}, {쌍: T 전체}."""
    Tn, Tf = {}, {}
    for n, (slots, z) in zx.items():
        a, bb = ab(n)
        yy, ff = y_src[slots], src_fold[slots]
        inp = np.isin(yy, [a, bb])
        Tn[n] = [pair_T(z, inp & (ff != k), yy == a, grid) for k in range(nfold)]
        Tf[n] = pair_T(z, inp, yy == a, grid)
    return Tn, Tf


def redistribute_slots(Gs, zx, Tsel, beta, slot_fold=None):
    """X 슬롯만 재분배. zx = {쌍: (슬롯, z)}. Tsel = {쌍: [T_k]}(nested, slot_fold = 슬롯 원본 행의 fold 필요) 또는 {쌍: T}.
    돌려주는 값: G′ (슬롯 × 18) 사본."""
    out = Gs.copy()
    for n, (slots, z) in zx.items():
        if not len(slots):
            continue
        a, bb = ab(n)
        T = Tsel[n]
        Tv = np.asarray(T, dtype=np.float64)[slot_fold[slots]] if np.ndim(T) else float(T)
        M = np.logaddexp(Gs[slots, a], Gs[slots, bb])
        d = (1 - beta) * (Gs[slots, a] - Gs[slots, bb]) + beta * z / Tv
        out[slots, a] = M + np.log(expit(d))
        out[slots, bb] = M + np.log(expit(-d))
    return out


# ---- name_that_llm_v14_H22.ipynb 원문 그대로 (교차 인코더) ----
H22_NAMES = NAMES


def h22_fail(msg):
    raise RuntimeError(f"H22 교차 인코더: {msg}")


def h22_tokenize(tok, texts, chunk=10000):
    """지문마다 특수 토큰 없이 토큰 id(int32)."""
    texts, out = list(texts), []
    for i in range(0, len(texts), chunk):
        out += [np.asarray(s, dtype=np.int32) for s in tok(texts[i:i + chunk], add_special_tokens=False)["input_ids"]]
    return out


def h22_trunc(n1, n2, m):
    """tokenizers(Rust) longest_first와 같은 길이 자르기: 두 지문 토큰 수 합이 m(= 최대 길이 − 특수 토큰 3개)을 넘으면
    짧은 쪽을 두고 긴 쪽을 m − 짧은 쪽으로, 짧은 쪽도 m/2를 넘으면 둘 다 m/2(앞 지문 내림, 뒤 지문 올림)로."""
    if n1 + n2 <= m:
        return n1, n2
    swap = n1 > n2
    if swap:
        n1, n2 = n2, n1
    n2 = n1 if n1 > m else max(n1, m - n1)
    if n1 + n2 > m:
        n1 = m // 2
        n2 = n1 + m % 2
    if swap:
        n1, n2 = n2, n1
    return n1, n2


class H22Seqs:
    """지문 토큰 목록 TOK에서 [CLS] X [SEP] Y [SEP] 짝 입력을 만듭니다."""

    def __init__(self, tok_ids, cls_id, sep_id, pad_id, max_len):
        self.T, self.cls, self.sep, self.pad, self.m = tok_ids, cls_id, sep_id, pad_id, max_len - 3

    def build(self, x, yy):
        lx, ly = h22_trunc(len(self.T[x]), len(self.T[yy]), self.m)
        seq = np.concatenate([[self.cls], self.T[x][:lx], [self.sep], self.T[yy][:ly], [self.sep]]).astype(np.int64)
        return seq, lx, ly

    def length(self, x, yy):
        lx, ly = h22_trunc(len(self.T[x]), len(self.T[yy]), self.m)
        return lx + ly + 3

    def collate(self, xs, ys, device):
        built = [self.build(x, yy) for x, yy in zip(xs, ys)]
        width = max(len(s) for s, _, _ in built)
        n = len(built)
        ids = torch.full((n, width), self.pad, dtype=torch.long)
        mask = torch.zeros((n, width), dtype=torch.long)
        xm = torch.zeros((n, width), dtype=torch.float32)
        ym = torch.zeros((n, width), dtype=torch.float32)
        for r, (s, lx, ly) in enumerate(built):
            ids[r, :len(s)] = torch.from_numpy(s)
            mask[r, :len(s)] = 1
            xm[r, 1:1 + lx] = 1        # X 구간: [CLS] 뒤 ~ 첫 [SEP] 앞
            ym[r, 2 + lx:2 + lx + ly] = 1  # Y 구간: 첫 [SEP] 뒤 ~ 끝 [SEP] 앞
        return ids.to(device), mask.to(device), xm.to(device), ym.to(device)


class H22XEnc(nn.Module):
    """쌍 교차 인코더: DeBERTa 백본 + 구간별 평균 풀링 + 쌍마다 머리 한 줄. 출력 s [B, 4] (열 = H22_NAMES 순서)."""

    def __init__(self, backbone, w4, amp_dtype):
        super().__init__()
        self.backbone, self.amp_dtype = backbone, amp_dtype
        self.drop = nn.Dropout(0.1)
        self.head = nn.Linear(w4.shape[1], w4.shape[0], bias=False)
        with torch.no_grad():
            self.head.weight.copy_(w4)

    def forward(self, input_ids, attention_mask, xm, ym):
        with torch.autocast("cuda", dtype=self.amp_dtype, enabled=self.amp_dtype is not None):
            h = self.backbone(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
        h = h.float()
        hx = (h * xm.unsqueeze(-1)).sum(1) / xm.sum(1, keepdim=True).clamp(min=1)
        hy = (h * ym.unsqueeze(-1)).sum(1) / ym.sum(1, keepdim=True).clamp(min=1)
        return self.head(self.drop(hx - hy))


@torch.no_grad()
def h22_score(model, seqs, xs, ys, device):
    """순서쌍 (xs[k], ys[k])의 s [n, 4] (fp32). 길이 정렬 배치."""
    model.eval()
    xs, ys = np.asarray(xs), np.asarray(ys)
    lengths = np.array([seqs.length(x, yy) for x, yy in zip(xs, ys)])
    out = np.zeros((len(xs), len(H22_NAMES)), dtype=np.float32)
    for batch in make_batches(lengths, CFG["h22_infer_batch"], False):
        out[batch] = model(*seqs.collate(xs[batch], ys[batch], device)).float().cpu().numpy()
    if not np.isfinite(out).all():
        h22_fail(f"비정상 s {int((~np.isfinite(out)).any(1).sum())}행")
    return out


# ---- 이 노트북 6장의 topic_clusters 원문 그대로 (중심화 셀보다 먼저 써야 해서 여기에도 둠) ----
def topic_clusters(texts, distance):
    if len(texts) < 2:
        return np.zeros(len(texts), dtype=int)
    X = TfidfVectorizer(stop_words="english", sublinear_tf=True, dtype=np.float32).fit_transform(texts).toarray()
    return AgglomerativeClustering(n_clusters=None, metric="cosine", linkage="average",
                                   distance_threshold=distance).fit_predict(X)


# ---- 커널용 ----
def b3_x_plan(G, cl):
    """표본 하나(슬롯 = 행)의 X 슬롯 구조와 순전파할 순서쌍. 돌려주는 값: 구조, A 슬롯 수, 순서쌍 목록 [(i, j, 쌍)], 짝 상대를 줄였는지."""
    st, nA = partner_struct(G, cl, np.arange(len(G)))
    capped = len(need_keys(st)) > CFG["b3_x_pair_cap"]
    if capped:
        st = {n: (sl, sr, [js[:CFG["b3_x_partner_cap"]] for js in ps]) for n, (sl, sr, ps) in st.items()}
    keys = need_keys(st)
    keys |= {(j, i, n) for i, j, n in keys}  # c(i, j)에는 두 순서가 모두 필요
    return st, nA, sorted(keys, key=lambda t: (NAMES.index(t[2]), t[0], t[1])), capped


def b3_x_cdict(pairs, s):
    """순서쌍 점수 s(자기 쌍 머리, pairs와 같은 순서) -> c[쌍][(i, j)] = (s(i, j) − s(j, i)) / 2."""
    key = {(i, j, n): float(v) for (i, j, n), v in zip(pairs, s)}
    c = {n: {} for n in NAMES}
    for (i, j, n), v in key.items():
        c[n][(i, j)] = (v - key[(j, i, n)]) / 2
    return c


def b3_x_apply(G, st, c, T, beta):
    """X 슬롯만 d′ = (1 − β)·d + β·z / T로 (쌍 질량 보존). T = {쌍: 값}. 돌려주는 값: G′, {쌍: (슬롯, z)}."""
    zx = zvals(st, types.SimpleNamespace(c=c))
    return redistribute_slots(G, zx, T, beta), zx


def b3_x_avail(st, cdict):
    """짝 점수 표에 없는 짝 상대를 뺍니다(tools/eval/ntl_eval.py XSlot.struct의 avail 규칙: 있는 것만 평균, 하나도 없는 슬롯은 그대로)."""
    out, stat = {}, dict(x=0, used=0, part=0, none=0, need=0, got=0)
    for n, (slots, srcs, ps) in st.items():
        cp, ks, kr, kp = cdict[n], [], [], []
        for sl, si, js in zip(slots, srcs, ps):
            have = [sj for sj in js if (si, sj) in cp]
            stat["x"] += 1
            stat["need"] += len(js)
            stat["got"] += len(have)
            if len(have) < len(js):
                stat["none" if not have else "part"] += 1
                if not have:
                    continue
            ks.append(sl)
            kr.append(si)
            kp.append(have)
        stat["used"] += len(ks)
        out[n] = (np.array(ks, dtype=int), np.array(kr, dtype=int), kp)
    return out, stat


def b3_x_score_all(jobs):
    """두 시드 교차 인코더로 일마다 순서쌍을 순전파해 자기 쌍 머리 점수의 시드 평균을 job["s"]에 둡니다.
    jobs: 이름 -> dict(texts, pairs, strict). strict가 아닌 일(대리 행)은 실패하면 job["failed"]만 적고 넘어갑니다."""
    model, dtok = build_deberta(deb_dir, device)
    hidden = model.backbone.config.hidden_size
    xenc = H22XEnc(model.backbone, torch.zeros(len(NAMES), hidden), model.amp_dtype).to(device)
    del model
    info = dict(seeds=[], files=[])
    for job in jobs.values():
        job["seqs"] = H22Seqs(h22_tokenize(dtok, job["texts"]), dtok.cls_token_id, dtok.sep_token_id, dtok.pad_token_id, CFG["b3_x_max_len"])
        job["by_seed"] = []
    for seed in CFG["b3_x_seeds"]:
        path = find_optional(CFG["b3_x_file"].format(seed=seed))
        assert path is not None, f"{CFG['b3_x_file'].format(seed=seed)}가 입력에 없습니다."
        ck = torch.load(path, map_location="cpu", weights_only=True)
        assert ck["pairs"] == {n: list(PAIRS[n]) for n in NAMES} and ck["seed"] == seed, f"{path}의 쌍·seed가 다릅니다."
        assert ck["cfg"]["h22_max_len"] == CFG["b3_x_max_len"], f"{path}의 최대 길이 {ck['cfg']['h22_max_len']} != {CFG['b3_x_max_len']}"
        xenc.load_state_dict(ck["state"])  # strict
        del ck
        info["seeds"].append(seed)
        info["files"].append(str(path))
        for name, job in jobs.items():
            if job.get("failed"):
                continue
            try:
                xs = np.array([p[0] for p in job["pairs"]], dtype=int)
                ys = np.array([p[1] for p in job["pairs"]], dtype=int)
                pidx = np.array([NAMES.index(p[2]) for p in job["pairs"]], dtype=int)
                _t = time.time()
                s4 = h22_score(xenc, job["seqs"], xs, ys, device) if len(xs) else np.zeros((0, len(NAMES)), dtype=np.float32)
                job["by_seed"].append(s4[np.arange(len(xs)), pidx].astype(np.float64))
                print(f"[B3K] 교차 인코더 seed {seed} / {name}: 순서쌍 {len(xs):,}개 {time.time() - _t:.1f}초 | {elapsed()}", flush=True)
            except Exception as e:  # noqa: BLE001
                if job.get("strict"):
                    raise
                job["failed"] = f"{type(e).__name__}: {str(e)[:200]}"
                print(f"B3K PROXY FAILED (교차 인코더 seed {seed} / {name}): {job['failed']}", flush=True)
                gc.collect()
                if device.type == "cuda":
                    torch.cuda.empty_cache()
    for job in jobs.values():
        if not job.get("failed"):
            assert len(job["by_seed"]) == len(CFG["b3_x_seeds"])
            job["s"] = np.mean(job["by_seed"], axis=0)  # 두 시드 s 평균 (h51_avg.py의 s_avg)
        del job["seqs"]
    del xenc
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return info


def b3_gate_path(lps, w):
    """test 경로의 블렌드 → 회사 게이트. 5-1장 셀과 같은 식입니다(특화 분류기는 OOF 전체로 학습, alpha는 CFG 값).
    lps: 분기 이름 -> 온도를 적용한 log 확률. 대리 행과 v15 구성 비교에만 씁니다(제출 경로는 5-1장 셀의 test_lp)."""
    lp = blend(lps, w)
    if not (CFG["use_gate"] and lora_oof is not None):
        return lp
    g_lps = [lps["ng"], lps["lora"]] + ([lps["deb"]] if deb_lp is not None else [])
    for name, cols in FAMILIES.items():
        spec = fit_specialist(cols, np.arange(len(train)), gate_oof_lps).predict_log_proba(gate_features(cols, g_lps))
        lp = apply_gate(lp, cols, spec, CFG["gate_alpha"][name])
    return lp


def b3_x_summary(G, G2, st, nA, pairs, capped):
    return dict(rows=int(len(G)), A={n: int(v) for n, v in nA.items()}, X={n: int(len(st[n][0])) for n in NAMES},
                x_total=int(sum(len(st[n][0]) for n in NAMES)), pairs=len(pairs), capped=bool(capped),
                partners_max=int(max([len(js) for n in NAMES for js in st[n][2]], default=0)),
                changed=int((G.argmax(1) != G2.argmax(1)).sum()))


def b3_oof_check(table_path, sk_fn):
    """커널 안 OOF 점검: B3 구성의 OOF 게이트 뒤(eval_lp) → X 슬롯(OOF 짝 점수 표, nested T, 없는 짝은 있는 것만 평균) → Sinkhorn.
    tools/eval/ntl_eval.py의 '추가 w + X 슬롯' 줄과 같은 계산입니다. 돌려주는 값: 단계별 BA, T, 예측."""
    tab = pd.read_parquet(table_path)
    ids = train.id.astype(str).values
    assert (tab.id_i.values == ids[tab.i.values]).all() and (tab.id_j.values == ids[tab.j.values]).all(), "짝 점수 표의 행 번호가 train 순서와 다릅니다."
    key = {(int(i), int(j), p): float(v) for i, j, p, v in zip(tab.i, tab.j, tab.pair, tab.s)}
    assert all((j, i, p) in key for i, j, p in key), "짝 점수 표에 반대 순서가 없는 순서쌍이 있습니다."
    c = {n: {} for n in NAMES}
    for (i, j, p), v in key.items():
        c[p][(i, j)] = (v - key[(j, i, p)]) / 2
    fold_of = np.zeros(len(train), dtype=int)
    for k, (_, b) in enumerate(cv_folds):
        fold_of[b] = k
    cl = topic_clusters(train.text.tolist(), CFG["cluster_distance"])
    st0, nA = partner_struct(eval_lp, cl, np.arange(len(train)))
    st, stat = b3_x_avail(st0, c)
    zx = zvals(st, types.SimpleNamespace(c=c))
    TN, Tf = nested_T(zx, fold_of, y)
    G2 = redistribute_slots(eval_lp, zx, TN, CFG["b3_x_beta"], fold_of)
    sk = sk_fn(G2).argmax(1)
    return dict(blend=float(balanced_accuracy_score(y, eval_lp_pre.argmax(1))), gate=float(balanced_accuracy_score(y, eval_lp.argmax(1))),
                gate_x=float(balanced_accuracy_score(y, G2.argmax(1))), sk=float(balanced_accuracy_score(y, sk)),
                T_nested={n: [float(v) for v in t] for n, t in TN.items()}, T_full={n: float(v) for n, v in Tf.items()},
                stat=stat, clusters=int(len(np.unique(cl))), pred_sk=sk, pred_gate_x=G2.argmax(1), G2=G2)


# ======== 노트북 셀 38 ========
# v15-B3k: X 슬롯 재분배 실행 (게이트 뒤, 중심화·Sinkhorn 앞). test는 필수(실패하면 멈춤), 대리 행은 커밋 실행에서만(실패해도 계속)
b3_mark("gate")  # 여기까지 = DeBERTa + 블렌드 + 회사 게이트
test_lp_gate = test_lp   # 게이트 뒤, X 슬롯 전
B3_JOBS, B3_PXP = {}, None
try:
    assert deb_dir is not None and run_deb, "교차 인코더에 쓸 DeBERTa 구조(ntl_deb_base)가 입력에 없습니다."
    assert CFG["use_gate"] and lora_oof is not None and CFG["gate_alpha"], "회사 게이트가 꺼져 있습니다."
    x_T = {n: float(CFG["b3_x_T"][n]) for n in NAMES}
    _t = time.time()
    x_clusters = topic_clusters(test.text.tolist(), CFG["cluster_distance"])
    _st, _nA, _pairs, _cap = b3_x_plan(test_lp_gate, x_clusters)
    B3_JOBS["test"] = dict(texts=test.text.tolist(), pairs=_pairs, strict=True, st=_st, nA=_nA, capped=_cap, G=test_lp_gate, cl=x_clusters)
    print(f"[B3K] X 슬롯 test: 묶음 {len(np.unique(x_clusters))}개 | A {_nA} | X {({n: len(_st[n][0]) for n in NAMES})} | "
          f"순서쌍 {len(_pairs):,}개{' (짝 상대를 줄임)' if _cap else ''} | 묶음 계산 {time.time() - _t:.0f}초 | {elapsed()}", flush=True)
except Exception as e:  # noqa: BLE001
    print(f"== B3K FAIL == (X 슬롯 준비) {type(e).__name__}: {e}", flush=True)
    raise

# 대리 행 (커밋 실행에서만): 분기별 대리 로짓 → 블렌드 → 게이트 → X 슬롯 구조
if B3_PX_ON and H41_PROXY is not None and b3_proxy_room():
    try:
        _n, _ix = B3_PX_N, B3_PX_IDX
        _lps3 = {"ng": log_softmax_np(H41_PX["ng"][_ix], T_NG), "lora": log_softmax_np(np.mean(H41_PX["lora_folds"], axis=0)[_ix], T_LORA),
                 "deb": log_softmax_np(H41_PX["deb"][_ix], T_DEB)}
        _b8 = [np.mean(v, axis=0) for v in B3_PX8.values() if v]
        assert _b8 and b8_oof is not None, "8B 대리 로짓이 없습니다."
        _lps4 = dict(_lps3, b8=log_softmax_np(np.mean(_b8, axis=0), T_B8))
        _chk = float(np.abs(b3_gate_path(test_lps, weights) - test_lp_gate).max())  # b3_gate_path가 5-1장 셀과 같은 값을 내는지
        assert _chk < 1e-9, f"b3_gate_path와 5-1장 셀의 test 게이트 뒤 값이 다릅니다: 최대 차이 {_chk:.3g}"
        B3_PXP = dict(n=_n, idx=_ix, lps3=_lps3, texts=H41_PROXY.text.values[_ix].tolist(), G3=b3_gate_path(_lps3, CFG["blend3"]), G4=b3_gate_path(_lps4, weights),
                      folds8={tag: len(v) for tag, v in B3_PX8.items()}, gate_fn_maxdiff=_chk)
        _t = time.time()
        B3_PXP["cl"] = topic_clusters(B3_PXP["texts"], CFG["cluster_distance"])
        _st, _nA, _pairs, _cap = b3_x_plan(B3_PXP["G4"], B3_PXP["cl"])
        B3_JOBS["proxy"] = dict(texts=B3_PXP["texts"], pairs=_pairs, strict=False, st=_st, nA=_nA, capped=_cap, G=B3_PXP["G4"], cl=B3_PXP["cl"])
        print(f"[B3K] X 슬롯 대리 {_n}행: 묶음 {len(np.unique(B3_PXP['cl']))}개 | A {_nA} | X {({n: len(_st[n][0]) for n in NAMES})} | "
              f"순서쌍 {len(_pairs):,}개 | 8B 대리 fold {B3_PXP['folds8']} | b3_gate_path 점검 최대 차이 {_chk:.2g} | 묶음 계산 {time.time() - _t:.0f}초", flush=True)
    except Exception as e:  # noqa: BLE001
        B3_PXP = None
        B3_JOBS.pop("proxy", None)
        B3["notes"].append(f"B3K PROXY FAILED (X 슬롯 준비): {type(e).__name__}: {str(e)[:200]}")
        print(B3["notes"][-1], flush=True)
else:
    print("[B3K] 대리 행 X 슬롯: 하지 않음 (채점 재실행이거나 대리 계산이 꺼짐)")

try:
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    _t = time.time()
    B3["xenc"] = b3_x_score_all(B3_JOBS)
    B3["xenc"]["s"] = time.time() - _t
    if device.type == "cuda":
        B3["xenc"]["peak_alloc_gib"] = torch.cuda.max_memory_allocated() / 2**30
    _job = B3_JOBS["test"]
    _c = b3_x_cdict(_job["pairs"], _job["s"])
    test_lp, _zx = b3_x_apply(test_lp_gate, _job["st"], _c, x_T, CFG["b3_x_beta"])
    assert test_lp.shape == test_lp_gate.shape and np.isfinite(test_lp).all()
    _mass = np.abs(logsumexp(test_lp, axis=1) - logsumexp(test_lp_gate, axis=1)).max()
    assert _mass < 1e-8, f"X 슬롯 재분배 뒤 행의 확률 질량이 달라졌습니다: {_mass:.3g}"
    B3["x_test"] = b3_x_summary(test_lp_gate, test_lp, _job["st"], _job["nA"], _job["pairs"], _job["capped"])
    B3["x_test"]["T"] = x_T
    print(f"[B3K] X 슬롯 test 적용: X {B3['x_test']['x_total']}개 / {len(test)}행 ({B3['x_test']['X']}), 짝 상대 최대 {B3['x_test']['partners_max']}개, "
          f"1순위가 바뀐 지문 {B3['x_test']['changed']}개 | T {x_T}, β {CFG['b3_x_beta']} | 교차 인코더 {B3['xenc']['s']:.0f}초 | {elapsed()}", flush=True)
except Exception as e:  # noqa: BLE001
    print(f"== B3K FAIL == (X 슬롯) {type(e).__name__}: {e}", flush=True)
    raise

if "proxy" in B3_JOBS and not B3_JOBS["proxy"].get("failed"):
    try:
        _job = B3_JOBS["proxy"]
        B3_PXP["G4x"], _ = b3_x_apply(_job["G"], _job["st"], b3_x_cdict(_job["pairs"], _job["s"]), x_T, CFG["b3_x_beta"])
        B3_PXP["x"] = b3_x_summary(_job["G"], B3_PXP["G4x"], _job["st"], _job["nA"], _job["pairs"], _job["capped"])
        B3_PXP["pairs"], B3_PXP["s_by_seed"] = _job["pairs"], np.stack(_job["by_seed"])
        print(f"[B3K] X 슬롯 대리 적용: X {B3_PXP['x']['x_total']}개 / {B3_PXP['n']}행 ({B3_PXP['x']['X']}), 1순위가 바뀐 지문 {B3_PXP['x']['changed']}개")
    except Exception as e:  # noqa: BLE001
        B3_PXP = None
        B3["notes"].append(f"B3K PROXY FAILED (X 슬롯 적용): {type(e).__name__}: {str(e)[:200]}")
        print(B3["notes"][-1], flush=True)
elif B3_PXP is not None:
    B3["notes"].append(f"B3K PROXY FAILED (교차 인코더): {B3_JOBS.get('proxy', {}).get('failed')}")
    B3_PXP = None
b3_mark("xslot")
b3_save()


# ======== 노트북 셀 40 ========
pred_eval = eval_lp.argmax(1)
cm = confusion_matrix(y[eval_idx], pred_eval, labels=range(K), normalize="true")
recall = pd.Series(np.diag(cm), index=LABELS)
order = recall.sort_values().index

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5.8), width_ratios=[1, 1.5])
ax1.barh(range(K), recall[order], color="#2a78d6", height=0.62)
ax1.set_yticks(range(K), order)
for i, v in enumerate(recall[order]):
    ax1.text(v + 0.01, i, f"{v:.2f}", va="center", fontsize=8, color="#52514e")
ax1.set_xlim(0, 1)
ax1.set_xlabel("Recall")
ax1.set_title("Recall by model", loc="left", fontsize=11)
for s in ("top", "right", "left"):
    ax1.spines[s].set_visible(False)
ax1.tick_params(length=0)

ax2.imshow(cm, cmap=BLUES, vmin=0, vmax=max(0.6, cm.max()))
ax2.set_xticks(range(K), LABELS, rotation=60, ha="right", fontsize=7.5)
ax2.set_yticks(range(K), LABELS, fontsize=7.5)
ax2.set_xlabel("Predicted")
ax2.set_ylabel("Actual")
ax2.tick_params(length=0)
for s in ax2.spines.values():
    s.set_visible(False)
ax2.set_title("Where the errors land", loc="left", fontsize=11)
plt.tight_layout()
plt.show()

same_lab = lambda a, b: a.split("-")[0].rstrip("0123456789.") == b.split("-")[0].rstrip("0123456789.")
wrong = pred_eval != y[eval_idx]
within = np.mean([same_lab(LABELS[t], LABELS[p]) for t, p in zip(y[eval_idx][wrong], pred_eval[wrong])])
print(f"오답 중 같은 연구소 모델로 틀린 비율: {within:.1%}")

# ======== 노트북 셀 42 ========
def topic_clusters(texts, distance):
    if len(texts) < 2:
        return np.zeros(len(texts), dtype=int)
    X = TfidfVectorizer(stop_words="english", sublinear_tf=True, dtype=np.float32).fit_transform(texts).toarray()
    return AgglomerativeClustering(n_clusters=None, metric="cosine", linkage="average",
                                   distance_threshold=distance).fit_predict(X)


# v11-H6: 묶음 크기 n_c에 따른 중심화 강도 γ(n_c) (analysis_v11/H6_gamma_nc/gamma_cell.py 그대로)
GAMMA_FNS = {
    "const": lambda n: 0.5,                          # v10 (CFG center_strength 0.5와 같음)
    "G1": lambda n: 0.5 * (n - 1) / n,               # 리포트 §6.1·§8-5
    "G2": lambda n: 0.5 + 0.5 * (n - 2) / 16,        # n = 2에서 0.5, n = 18에서 1.0
}


def center_by_cluster_gamma(lp, clusters, gamma_fn, min_size=2, max_size=18):
    out = lp.copy()
    for c in np.unique(clusters):
        idx = np.where(clusters == c)[0]
        n = len(idx)
        if min_size <= n <= max_size:
            out[idx] = lp[idx] - gamma_fn(n) * lp[idx].mean(0)
    return out


final_lp = test_lp
if CFG["use_centering"]:
    clusters = topic_clusters(test.text.tolist(), CFG["cluster_distance"])
    sizes = pd.Series(clusters).value_counts()
    print(f"테스트 묶음 {len(sizes)}개, 중심화 대상 지문 {sizes[(sizes >= 2) & (sizes <= 18)].sum()}개 / {len(test)}개"
          f" | 중심화 강도 γ(n_c) = {CFG['center_gamma']}")
    final_lp = center_by_cluster_gamma(test_lp, clusters, GAMMA_FNS[CFG["center_gamma"]])

# ======== 노트북 셀 44 ========
def sinkhorn_balance(lp, rho, n_iter, damping):
    """클래스별 로그 보정값을 더해 예측 비율을 (1-rho)*현재 + rho*균등 쪽으로 옮깁니다."""
    def softmax(z):
        z = z - z.max(1, keepdims=True)
        e = np.exp(z)
        return e / e.sum(1, keepdims=True)

    target = (1 - rho) * softmax(lp).mean(0) + rho / lp.shape[1]
    bias = np.zeros(lp.shape[1])
    for _ in range(n_iter):
        bias += damping * (np.log(target) - np.log(softmax(lp + bias).mean(0)))
    return lp + bias


def pred_spread(lp):
    counts = np.bincount(lp.argmax(1), minlength=K)
    return f"클래스별 예측 수 최소 {counts.min()} / 최대 {counts.max()}"


checks = {"블렌드 OOF": (eval_lp, y[eval_idx]), "n-gram OOF": (ng_oof_lp, y)}
for name, (lp, labels) in checks.items():
    print(f"[{name}] n={len(labels)}, 균등이면 클래스당 {len(labels) / K:.0f}개")
    for rho in (0.0, 0.35, 0.7, 1.0):
        out = lp if rho == 0 else sinkhorn_balance(lp, rho, CFG["sinkhorn_iters"], CFG["sinkhorn_damping"])
        mark = "  <- 사용" if rho == CFG["sinkhorn_rho"] else ""
        print(f"  rho={rho:<4}: BA {balanced_accuracy_score(labels, out.argmax(1)):.4f} | {pred_spread(out)}{mark}")

if CFG["use_sinkhorn"] and len(test) >= CFG["sinkhorn_min_rows"]:
    before = final_lp.argmax(1)
    final_lp = sinkhorn_balance(final_lp, CFG["sinkhorn_rho"], CFG["sinkhorn_iters"], CFG["sinkhorn_damping"])
    print(f"테스트에 적용: 예측이 바뀐 지문 {(final_lp.argmax(1) != before).sum()}개 / {len(test)}개 | {pred_spread(final_lp)}")
else:
    print(f"테스트 지문 {len(test)}개 < {CFG['sinkhorn_min_rows']}개라 테스트에는 적용하지 않습니다.")

# ======== 노트북 셀 46 ========
submission = pd.DataFrame({"id": test["id"].values, "model": [LABELS[i] for i in final_lp.argmax(1)]})
assert submission["id"].is_unique and submission.notna().all().all()
assert set(submission["id"]) == set(test["id"]) and submission.model.isin(LABELS).all()
submission.to_parquet(WORK_DIR / "submission.parquet", index=False)
print(submission.model.value_counts().to_string())
print(f"submission.parquet 저장 완료: {submission.shape} | 총 {elapsed()}")
submission.head()

# ======== 노트북 셀 47 ========
# v15-H3s: 요약 (제출 파일 저장 뒤. 여기서 나는 오류는 제출 파일에 영향을 주지 않습니다)
h3k_mark("submission")


def h3s_final_path(G, cl=None):
    """게이트(·X 슬롯) 뒤 log 확률 → G2 중심화 → (200행 이상이면) Sinkhorn → 1순위. 6·7장 셀과 같은 식."""
    lp = G
    if CFG["use_centering"]:
        lp = center_by_cluster_gamma(lp, cl, GAMMA_FNS[CFG["center_gamma"]])
    if CFG["use_sinkhorn"] and len(lp) >= CFG["sinkhorn_min_rows"]:
        lp = sinkhorn_balance(lp, CFG["sinkhorn_rho"], CFG["sinkhorn_iters"], CFG["sinkhorn_damping"])
    return lp.argmax(1)


def h3s_sk(G):
    return sinkhorn_balance(G, CFG["sinkhorn_rho"], CFG["sinkhorn_iters"], CFG["sinkhorn_damping"])


# 1. 공개 test 행: 제출 경로 1순위 = 함수 경로
try:
    _p = h3s_final_path(test_lp, cl=clusters if CFG["use_centering"] else None)
    assert (_p == final_lp.argmax(1)).all(), "h3s_final_path가 6·7장 셀과 다른 1순위를 냅니다."
    H3["test"] = dict(rows=len(test), pred=[LABELS[i] for i in final_lp.argmax(1)[:20]], weights=dict(weights),
                      T={k: float(v) for k, v in dict(ng=T_NG, lora=T_LORA, deb=T_DEB if deb_oof is not None else float("nan"), b8=globals().get("T_B8", float("nan"))).items()})
    np.savez(WORK_DIR / "h3s_test_path.npz", ids=test.id.astype(str).values.astype("U"), test_lp_gate=globals().get("test_lp_gate", test_lp), test_lp=test_lp,
             pred=final_lp.argmax(1), labels=np.array(LABELS), **{f"lp_{k}": v for k, v in test_lps.items()})
    print(f"[H3S] 공개 test {len(test)}행: 1순위 {H3['test']['pred']} | 블렌드 가중치 {H3['test']['weights']} | 온도 {H3['test']['T']}")
except Exception as e:  # noqa: BLE001
    H3["notes"].append(f"H3S CHECK FAILED (공개 test): {type(e).__name__}: {str(e)[:200]}")
    print(H3["notes"][-1], flush=True)

# 2. 커널 안 OOF 점검: 서버 기대값(select_h3s.py = ntl_eval.py 클래스)과 비교
try:
    _exp = CFG["h3s_expect"]
    _r = dict(blend=float(balanced_accuracy_score(y, eval_lp_pre.argmax(1))), gate=float(balanced_accuracy_score(y, eval_lp.argmax(1))))
    _sk0 = h3s_sk(eval_lp).argmax(1)
    if "gate_x" in _exp:   # (a): 게이트 뒤 → X 슬롯(OOF 짝 점수 표, nested T) → Sinkhorn
        _r["sk_nox"] = float(balanced_accuracy_score(y, _sk0))
        _tp = find_optional(CFG["b3_x_table"])
        assert _tp is not None, f"{CFG['b3_x_table']}가 입력에 없습니다."
        _x = b3_oof_check(_tp, h3s_sk)
        _r.update(gate_x=_x["gate_x"], sk=_x["sk"])
        H3["oof_x"] = dict(T_full=_x["T_full"], T_full_cfg=CFG["b3_x_T"], T_same=bool(all(abs(_x["T_full"][n] - CFG["b3_x_T"][n]) < 1e-9 for n in NAMES)),
                           stat=_x["stat"], clusters=_x["clusters"])
        _pred = _x["pred_sk"]
    else:                  # (b): 게이트 뒤 → Sinkhorn
        _r["sk"] = float(balanced_accuracy_score(y, _sk0))
        _pred = _sk0
    _d = {k: _r[k] - _exp[k] for k in _r}
    H3["oof_check"] = dict(_r, expect={k: _exp[k] for k in _r}, diff=_d, ok=bool(max(abs(v) for v in _d.values()) <= 0.0005))
    np.savez(WORK_DIR / "h3s_oof_check.npz", ids=train.id.astype(str).values.astype("U"), y=y, pred_sk=_pred, gate_lp=eval_lp, blend_lp=eval_lp_pre)
    print(f"[H3S] OOF 점검: " + " / ".join(f"{k} {v:.6f} (기대 {_exp[k]:.6f})" for k, v in _r.items())
          + f" | 차이 최대 {max(abs(v) for v in _d.values()):.6f} ({'맞음' if H3['oof_check']['ok'] else '어긋남'}, 허용 0.0005)"
          + (f" | X 전체 OOF T {H3['oof_x']['T_full']} = 설정 {H3['oof_x']['T_same']}" if "oof_x" in H3 else ""))
except Exception as e:  # noqa: BLE001
    H3["notes"].append(f"H3S CHECK FAILED (OOF 점검): {type(e).__name__}: {str(e)[:200]}")
    print(H3["notes"][-1], flush=True)

# 3. 검증 행 다시 계산(GPU마다 첫 fold 모델)과 숨은 test 시간 예상, 시간 표
try:
    h3k_mark("end")
    _m, _f = H3["marks"], H3["folds"]
    _re = [f for f in _f if "re_top1_agree" in f]
    if _re:
        _n = sum(f["re_rows"] for f in _re)
        H3["recheck"] = dict(models=len(_re), rows=int(_n), top1_agree=float(sum(f["re_top1_agree"] * f["re_rows"] for f in _re) / _n),
                             n_diff=int(sum(f["re_n_diff"] for f in _re)), maxdiff=float(max(f["re_maxdiff"] for f in _re)),
                             by_gpu={str(f["gpu"]): dict(fold=f["fold"], agree=f["re_top1_agree"], s_per_row=f["re_s"] / f["re_rows"]) for f in _re})
        print(f"[H3S] 검증 행 다시 계산: fold 모델 {len(_re)}개 {_n:,}행, PC 조각과 1순위 일치 {H3['recheck']['top1_agree']:.4f} (다른 행 {H3['recheck']['n_diff']}), "
              f"로짓 최대 차이 {H3['recheck']['maxdiff']:.4g} | GPU별 {H3['recheck']['by_gpu']}")
        _plan = H3["env"]["plan"]
        _r_g = {int(g): v["s_per_row"] for g, v in H3["recheck"]["by_gpu"].items()}
        if set(_r_g) == {int(g) for g in _plan}:
            H3["rerun_est_h"] = {str(N): float(max(len(_plan[g]) * N * _r_g[int(g)] for g in _plan) / 3600) for N in (4000, 6000)}
            print(f"[H3S] 숨은 test H3m 추론 예상(GPU별 검증 행 속도 × fold 수, 동시): " + ", ".join(f"{N}행 {v:.2f}시간" for N, v in H3["rerun_est_h"].items()))
    _seg = [(k, _m[k] - _p) for _p, k in zip([0.0] + [_m[x] for x in list(_m)[:-1]], list(_m))]
    H3["segments_s"] = {k: round(v, 1) for k, v in _seg}
    H3["submission"] = dict(shape=list(submission.shape), columns=list(submission.columns), counts=submission.model.value_counts().to_dict())
    print("[H3S] 시간(분, 구간 끝 이름): " + " + ".join(f"{k} {v / 60:.1f}" for k, v in _seg) + f" = {_m['end'] / 60:.1f}")
    print(f"[H3S] H3m fold 모델 {len(_f)}개 끝냄 / {len(H3['skipped'])}개 건너뜀 | 어댑터 읽기 평균 {np.mean([f['load_s'] for f in _f]) if _f else float('nan'):.1f}초 | "
          f"알림 {len(H3['notes'])}개 {H3['notes']}")
except Exception as e:  # noqa: BLE001
    H3["notes"].append(f"H3S CHECK FAILED (시간 표): {type(e).__name__}: {str(e)[:200]}")
    print(H3["notes"][-1], flush=True)
try:   # v15-H3s(b″): H9 기록
    _h9 = H3.get("h9", {})
    print(f"[H3S] H9: 씀 {_h9.get('used')} | 구성 {H3.get('pick')} | 검증 " + str({g: (v.get("re_top1_agree"), v.get("re_s", 0) / max(v.get("re_rows", 1), 1)) for g, v in _h9.get("check", {}).items()})
          + f" | fold {_h9.get('folds_done')} 건너뜀 {len(_h9.get('skipped', []))} | 숨은 test H9 추론 예상 {_h9.get('rerun_est_h')} | GPU 최대 할당 {H3.get('peak_alloc_gib_h9')}")
except Exception as e:  # noqa: BLE001
    H3["notes"].append(f"H3S CHECK FAILED (H9 기록): {type(e).__name__}: {str(e)[:200]}")
    print(H3["notes"][-1], flush=True)
try:   # v16-H7: 14B 기록
    _h14 = H3.get("h14", {})
    print(f"[H7] 14B: 씀 {_h14.get('used')} | 방식 {CFG['h14']['mode']} | 구성 {H3.get('pick')} | 검증 " + str({u: (v.get("re_top1_agree"), v.get("re_s", 0) / max(v.get("re_rows", 1), 1), v.get("re_zero_rows"), v.get("re_h_nonfinite"), v.get("re_h_maxabs")) for u, v in _h14.get("check", {}).items()})
          + f" | fold 수 규칙 {_h14.get('k_rule')} | 끝낸 fold {_h14.get('folds_done')} 건너뜀 {len(_h14.get('skipped', []))} 뺌 {_h14.get('dropped')} | 숨은 test 14B fold 5개 예상 {_h14.get('rerun_est_h')} | GPU 최대 할당 {_h14.get('peak_alloc_gib')}")
    if _h14.get("rerun_est_h"):
        print(f"[H7] H11 숨은 test fold 3개(R22) 예상 {_h14.get('rerun_est_h_r22')}")
except Exception as e:  # noqa: BLE001
    H3["notes"].append(f"H3S CHECK FAILED (14B 기록): {type(e).__name__}: {str(e)[:200]}")
    print(H3["notes"][-1], flush=True)
try:   # v17-H1: V17H1 기록, 숨은 test 판독기 합 예상
    _h17 = H3.get("h17", {})
    print(f"[V17] 14B(V17H1): 씀 {_h17.get('used')} | 방식 {CFG['h17']['mode']} | 구성 {H3.get('pick')} | 검증 " + str({u: (v.get("re_top1_agree"), v.get("re_s", 0) / max(v.get("re_rows", 1), 1), v.get("re_zero_rows"), v.get("re_h_nonfinite"), v.get("re_h_maxabs")) for u, v in _h17.get("check", {}).items()})
          + f" | fold 수 규칙 {_h17.get('k_rule')} | 끝낸 fold {_h17.get('folds_done')} 건너뜀 {len(_h17.get('skipped', []))} 뺌 {_h17.get('dropped')} | 숨은 test fold 3개(R22) 예상 {_h17.get('rerun_est_h_r22')} | GPU 최대 할당 {_h17.get('peak_alloc_gib')}")
    _e = [H3.get("h9", {}).get("rerun_est_h", {})] + [H3.get(k_, {}).get("rerun_est_h_r22", {}) for k_ in ("h14", "h17") if H3.get(k_, {}).get("used")]
    print("[V17] 숨은 test 판독기 추론 합 예상(H9 fold 5 + 쓴 14B 판독기 fold 3씩, 검증 행 속도): " + str({N: round(sum(float(d_.get(N, float("nan"))) for d_ in _e), 2) for N in ("4000", "6000")})
          + f" 시간 (n-gram·DeBERTa·X 약 0.8시간, 14B 몸통 읽기·검증은 따로) | 이 실행 경과 {elapsed()}")
except Exception as e:  # noqa: BLE001
    H3["notes"].append(f"H3S CHECK FAILED (V17H1 기록): {type(e).__name__}: {str(e)[:200]}")
    print(H3["notes"][-1], flush=True)
h3k_save()
print("== H3S DONE ==", flush=True)


# ======== 노트북 셀 48 ========
# Colab 전용: 결과 파일을 Google Drive로 복사 (Kaggle에서는 건너뜀)
import shutil
if os.path.exists("/content/drive/MyDrive") and "KAGGLE_KERNEL_RUN_TYPE" not in os.environ:
    dest = Path("/content/drive/MyDrive/ntl")
    dest.mkdir(parents=True, exist_ok=True)
    for f in sorted(WORK_DIR.glob("*")):
        if f.is_file():
            shutil.copy2(f, dest / f.name)
            print(f"복사: {f.name} ({f.stat().st_size / 1e6:.1f}MB) -> {dest}")
        elif f.is_dir():
            shutil.copytree(f, dest / f.name, dirs_exist_ok=True)
            print(f"복사: {f.name}/ -> {dest}")
