# v21-H66 결과: K1 cardia abs-only 정직 OOF — PC P0b GATE-FAIL(단독 0.3015, Cq 위 −0.0007) → 기각 제안, K2 닫음 · P0a 대리 BUNDLE +0.0015

- T1 v21-H66 (task task_7d06ef1d9235, dispatch ctx_be2688cf7343), 12-13 14:3x ~ 15:0x KST. design **c2124a6**(결과 전). 덧붙임(P0b 결과 전, 이 커밋): 풀링 후보 6 → 4(PC df 73 % — feats_all 2.0 → 1.33 GB), measure_h66 라벨 순서 이름으로 맞춤(probe = 알파벳 순, cq_base = A 순; 셀프 시험으로 잡음).
- 비교 기준: v21 = Av734p20(LB 0.734). 대리 바탕 **Cq 0.7302**, 가드 **Cql 0.7283**(lora24 몫 0 · 0 · 0.05 · 0 · 0.1), Bn 0.7109 — H63와 같은 값 재현.
- 자원: 서버 CPU 약 3분(dry-run 30 s × 3 · P0a 55 s · measure 셀프 시험 약 1분, nice 10, 2스레드), 받기 970 MB(Kaggle `fcscardia/cardia-qwen3-lora-v1`, Apache-2.0, 2026-12-05 판, `out/v21/H66/pc_in/SHA256SUMS` 26줄), GPU 0(P0b는 S1이 띄움), 제출 0.
- 외부 가중치: cardia 5-fold LoRA(r 16 · α 32, 36층 × 7모듈 = 504 키, modules_to_save 없음; `lora_fold0/adapter_model.safetensors` sha256 앞 16 `ccefae0830be1dfb`) + head_fold{k}.pt. 베이스 = adapter_config `/kaggle/input/models/qwen-lm/qwen-3/transformers/8b-base/1` = **Qwen3-8B-Base**(PC에 있음, 받기 0). 받은 코드 0(README는 빈 PEFT 틀 — 풀링 설명 없음).

## 0. 최종 판정 입력 (P0b PC, `logs/measure_h66.log` · `measure_h66.json`)

판정 입력: pc_oof_abs **GATE-FAIL** | 단독 0.3015 · G1 1.0 (mean_all_post, fold cos, disjoint True) | Cq 위 Δ **−0.0007 [−0.0022, +0.0004]** 고침 1 / 망침 3 (2SD 0.0015) | Cql +0.0026 | low25 −0.0007 | Gemini 열 +0.0007

- **판정 제안: 기각** — G0 아래 끝 0.40 못 넘음(0.3015) · 관문을 빼고 봐도 Cq 위 Δ ≤ 0(design 문턱 그대로). 참고 줄 `pc_feat_lr`(PC 특징 → 우리 LR) 단독 0.3897 · Cq 위 +0.0015 [−0.0015, +0.0044] 11/7 = P0a와 같은 값(BUNDLE 크기, 판정 안 씀).
- PC 실행(S1 자동 띄움, H65 뒤): 15:13 시작 · 15:40 끝, **probe 27분**(단위 79 ~ 82 s, 0.117 ~ 0.122 s/행, GPU 정점 5.63 GiB, 4-bit 베이스 4.51 GiB), 20/20, 시간 가드 안 걸림, df 70 → 71 %. 중간 점검 20줄 `logs/probe_pc.log`(쿼터 전체 행 코사인 0.987 ~ 0.991).
- **G1 = 1.0**: 풀링 = BOS 포함 마스크 평균 · 깊이 36 final norm 뒤(mean_all_post 1.0 · mean_nobos_post 0.9933 · last_post 0.858 · pre-norm 0.594). fold = 코사인 최대 어댑터 → 539 · 540 · 540 · 540 · 540행, **prompt-disjoint**. judge 규칙(정답 확률 최저)과 일치 0.287뿐 — abs 머리가 약해 judge 규칙은 이 판독기에 안 맞음. OOF abs 정확도 0.3016, in-bag 평균 0.3764.
- **읽기**: 공개 oof_features = 우리가 fold 어댑터로 다시 낸 특징(코사인 1.0, fold 분할까지 되찾음). 그 특징 위 abs 머리는 단독 0.30, 묶음 정보 없는 우리 LR도 0.39. 공개 oof_probs 0.529와 H55 Bq 위 +0.0137의 몫은 **rel 머리(참 prompt 묶음 중심화)** 쪽에서 나옴 — H55 R76 걱정이 맞음. test로 옮길 수 있는 몫은 Cq 위 ≤ +0.0015(잡음 안). → **cardia 갈래 닫음**, K2(L24 깊은 층, 'K1 PASS일 때만')도 닫음.
- 자원 합계: PC GPU 27분(승인 1.5h 안) · 서버 CPU 약 5분 · 받기 970 MB(지움) · 제출 0.

## 판정 입력(P0a, 이 T1 몫)

판정 입력: P0a `pubfeat_lr`(공개 oof_features → 표준화 · PCA 512 · LR, B0 5 fold, 묶음 정보 0) 단독 0.3901 · Cq 위 **+0.0015 [−0.0015, +0.0044]** 고침 11 / 망침 7 (2SD 0.0031) · Cql 위 +0.0026 [−0.0008, +0.0063] · Bn 위 −0.0033 → **BUNDLE**, 띄우기 관문(Δ > 0) 통과 → K1 P0b 띄움 권함(문턱 그대로) | 참고: 공개 abs 머리 5개 평균 단독 0.3619 · Cq 위 −0.0007, 행마다 맞는 abs 머리 단독 0.3108 · −0.0007, **공개 oof_probs(abs + 참 묶음 rel) Cq 위 +0.0033 [−0.0052, +0.0115] (2SD 0.0089)** · Bn 위 +0.0133 | P0b(PC) 미실행 — 판정 `measure_h66.py`(결과 전 문턱, 셀프 시험 = P0a 숫자 그대로 재현)

## 1. P0a 표 (`logs/p0a_h66.log`, `p0a_h66.json`)

| 줄 | 단독 BA | Cq 일치 | 오류 φ | Cq 틀린 행 정확도 | Cq 위 Δ [95 %] 고침/망침 (2SD) | Cql 위 | Bn 위 | low25 | Gemini 열 | 판정 |
|---|---|---|---|---|---|---|---|---|---|---|
| **pubfeat_lr** | 0.3901 | 0.422 | 0.259 | 0.183 | **+0.0015 [−0.0015, +0.0044] 11/7 (0.0031)** | +0.0026 | −0.0033 | −0.0007 | −0.0011 | **BUNDLE** |
| pubabs_mean5(참고) | 0.3619 | 0.368 | 0.149 | 0.245 | −0.0007 [−0.0022, +0.0007] 1/3 | +0.0004 | +0.0018 | −0.0007 | +0.0007 | REF:FAIL |
| pubabs_fold(참고) | 0.3108 | 0.319 | 0.138 | 0.206 | −0.0007 [−0.0030, +0.0011] 4/6 | +0.0007 | +0.0004 | −0.0007 | +0.0011 | REF:FAIL |
| 공개 oof_probs(H55 줄) | 0.5293 | 0.527 | 0.287 | 0.294 | +0.0033 [−0.0052, +0.0115] 76/67 (0.0089) | +0.0041 | **+0.0133** | +0.0100 [+0.0026, +0.0174] | +0.0044 | REF:FAIL(참 묶음 의심) |

- low25 · Gemini 열 = Cq 위 nested(그 행 · 그 열에만 더함). 공개 oof_probs의 low25 +0.0100은 rel 참 묶음 몫 의심 줄이라 판정에 안 씀(H55 R76).
- LR fold별: C 0.01 다섯 번, 안쪽 BA 0.415 ~ 0.445, 바깥 BA 0.370 ~ 0.415.
- **읽기**: (1) H55의 Bq 위 +0.0137은 Cq 위에서 +0.0033(2SD 안)으로 줄어듦 — q38r4 칸이 몫 대부분을 이미 가져감(H63 q14_seth와 같은 꼴). (2) 공개 특징에 abs 머리를 대면 단독 0.31 ~ 0.36으로 공개 확률 0.53보다 크게 낮음 → 공개 정확도의 대부분이 rel 머리(참 prompt 묶음 중심화) 쪽(H55 재현 관문 읽기와 같은 쪽). (3) 묶음 정보 없는 우리 LR도 0.39.
- **R50 다시 적음**: K1 P0b는 공개 특징을 PC로 다시 만드는 일이라, G1이 맞으면(코사인 ≥ 0.99) `pc_oof_abs` ≈ pubabs_fold(단독 0.31 → G0 아래 끝 0.40 못 넘음 → GATE-FAIL 쪽) · `pc_feat_lr` ≈ +0.0015(BUNDLE)일 가능성이 큼(추정). PASS 길은 "공개 oof_features가 머리 입력과 다른 무엇"(G1 < 0.99이면서 abs 단독이 0.5 근처)일 때뿐. **기대 LB +0.0002 × p 0.15 → +0.0006 × p 0.05 ≈ +0.00003**, 성공 확률 0.15 → **0.05**. 띄우기 관문은 design 문턱대로 통과했지만, PC가 다른 카드로 찰 수 있으면 K1은 뒤로(R53). 쓰는 것은 PC 3060 약 30 ~ 45분뿐(Kaggle · 제출 0).

## 2. K1 P0b — 띄우기(S1)

1. **H65(pool_h65.py, 27B 토막, `--df-max 75`)가 끝난 뒤** 서버: `tools/workflow/wsl_sync.sh push out/v21/H66/pc_in/cardia out/v21/H66/pc_in/SHA256SUMS`(970 MB). 14:5x PC df 73 %, GPU 8,957 MiB · 100 %(H65) — H65 도는 중에 넣으면 그쪽 df 가드에 걸릴 수 있어 이 T1은 안 넣음.
2. `ssh linux@6p-wsl 'cd /home/linux/jw/name-that-llm && git pull -q --ff-only --rebase=false && nohup bash analysis_v21/H66_cardiaabs/run_pc66.sh > /dev/null 2>&1 &'`
3. 끝 표시 `out/v21/H66/pc/run.log`: `== H66 PC DONE <units>/20 G1 … rule … oof_abs_acc …` / `== H66 PC FAIL: <까닭>`. 중간 점검 20줄(단위마다 s/행 · 공개 특징 코사인 · GPU 정점) `out/v21/H66/pc/probe.log`.
4. 받기: `tools/workflow/wsl_sync.sh pull out/v21/H66/pc/cardia_oof_lp.npz out/v21/H66/pc/cardia_oof_feat.npy out/v21/H66/pc/cardia_stats.json out/v21/H66/pc/probe.log out/v21/H66/pc/run.log`(약 70 MB) → `OMP_NUM_THREADS=2 nice -n 10 out/venv_torch/venv/bin/python -I analysis_v21/H66_cardiaabs/measure_h66.py > analysis_v21/H66_cardiaabs/logs/measure_h66.log 2>&1`(약 1분) → 마지막 줄 "판정 입력".
5. 그 뒤 지움: PC `out/v21/H66/pc/feats_all.npy`(약 1.33 GB) · PC/서버 `out/v21/H66/pc_in/cardia`(970 MB).
- 한도: df < 75 % 매 단계, GPU 기다림(< 1.5 GB 쓰임, 최대 2h, 10분마다 한 줄 — 명령줄 밖 nohup 안), probe 시간 가드 1.0h + 하드 1.25h. 베이스가 instruct로 바뀌는 경우(지금은 아님)만 16.4 GB 받기 + df 예상 < 75 % 확인.

## 3. 검사

- **R80 CPU dry-run PASS**(`logs/dryrun_h66.log`, 작은 무작위 Qwen3 36층 + PEFT 이름 가짜 어댑터 5 · 머리 · 섞은 label_classes, 공개 특징 = **병합 가중치** 참조 길): T1 exit 0 + 20/20 · T2 G1이 mean_nobos_post 고름, 코사인 1.0 · T3 fold 100 % 되찾음 · prompt-disjoint · T4 훅 길 abs = 병합 참조(최대 |d| 8.1e-3 / 척도 57.5 = 1.4e-4, fp16 특징 저장 ulp; argmax 전부 같음) · T5 라벨 순서.
- 실제 파일 대조(서버): 504 LoRA 키 이름 `base_model.model.layers.N.{self_attn,mlp}.*` → AutoModel(Qwen3Model) 모듈 이름과 같은 꼴(auto_mapping base_model_class Qwen3Model), 비 LoRA 키 0, dtype F32. oof_targets = train 라벨 2,699/2,699.
- measure_h66 셀프 시험(`logs/measure_h66_selftest.log`): 가짜 P0b 입력(= pubabs_fold · 공개 특징)으로 P0a 숫자 그대로(−0.0007 · +0.0015, 단독 0.3904 vs 0.3901은 fp16) → 라벨 순서 · 행 · nested 길 맞음.

## 4. K2 · K3 (안 지음, design 그대로)
- K2 A L24 깊은 층: q8v5는 keep 24 밖 LoRA 0 → 28 · 32 · 36 = 베이스 층, 같은 꼴(H54 K2 27B 베이스 중간층) FAIL. K1 훅 길 재사용 가능. **K1이 PASS일 때만 1h 판**, 아니면 닫음 제안.
- K3 q38r4 eos TTA: 시드 평균은 27B 학습 · q14_seth 코드 비공개로 불가, TTA는 판 섞임(공개 fold OOF vs 우리 stage1) → 안 지음.

## 삭제함
- 삭제함: PC `out/v21/H66/pc/feats_all.npy`(1.3 GB) · PC `out/v21/H66/pc_in/cardia`(970 MB) · 서버 `out/v21/H66/pc_in/cardia`(970 MB) — 15:4x, 판정 입력 뒤. scratchpad 가짜 모델 · 셀프 시험 파일도 지움. 남김: 서버 `out/v21/H66/pc/`(cardia_oof_lp.npz 2.3 MB · cardia_oof_feat.npy 66 MB · stats · 로그), `out/v21/H66/p0a_lp.npz`, PC `out/v21/H66/pc/`의 같은 작은 파일들.
