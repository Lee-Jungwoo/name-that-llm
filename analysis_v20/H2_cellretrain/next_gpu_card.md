# v20-H2 다음 GPU 카드 초안: native Q8 warm-start 다시 학습 (K0 → P0 fold 0 → 5 fold) — 빌드만, push 없음

작성: T1 "실험 v20-H2", 2026-12-10. 근거: `survey.md`(8a0becf), design 80c9a38. 비교 기준 줄: v20 = Av20c(`ntl-v19-h3-av20c` v1, LB 0.729).
외부 가중치: 베이스 `qwen-lm/qwen-3-embedding/Transformers/8b/1`(Qwen/Qwen3-Embedding-8B rev 1d8ad4ca…, Apache 2.0), 시작 가중치 `lightningv08/ntl-olmo2-native24-final-inference-assets`(판: 12-08 조회 판, 1,076파일) 안 `ntl-native-q8-multidepth-fivefold-0679/fold{k}/trainables.safetensors`(sha256 manifest `file_hashes`, 예: fold0 cf6c8061…), 원 작성자 CHEN Han(concyclics), 원 노트북 `concyclics/0-679` v1, 라이선스 lightningv08 표기 "other"(구성 요소별)·원 노트북 Apache 2.0 계열(추정).

## 1. 가설·바꾸는 것
- A의 native Q8 칸(몫 0.40)을 같은 구조(`native_q8.py` 셀 14 상수·창·풀링·키 524개)로 두고, **공개 fold k 가중치에서 이어 학습**: (1) 판 20 중 nlm_pool_v2·v5·train에 없고 kb_proxy 아닌 행을 closest-first로 라벨당 278행 = 5,004행 1 epoch(`rows_nq8.py`, 로그 `logs/rows_nq8.log`), (2) 공식 fold k 학습 행 2,159행 1 epoch. lr LoRA 5e-5 / 머리·norm 5e-4(공개 signature의 official lr), AdamW wd 0.01, warmup 0.1 + 코사인, label smoothing 0.05, class weight 상한 5, clip 1.0, micro 3(같은 프롬프트) × accum 6, 손실 CE(plain) + CE(centered(z − 묶음 평균)), fp16 몸통 + fp32 LoRA·머리 + GradScaler(256).
- 바꾸는 요소 하나: native 칸 fold 가중치(calibration json은 공개 값 그대로 — 4장).
- 대조(같은 예산): 공개 fold k 가중치 그대로 = 공개 OOF(`oof_reference.npz`, fold 0 plain BA **0.6259**, 전체 0.6516). fold가 공식 fold와 행 단위로 같아 정직 비교(R47).

## 2. 판정 기준 (결과 전 고정)
- **K0 탐침 PASS**(`probe.json` verdict): 공개 fold0 가중치로 numeric_probes 24행 특징 cos 최소 > 0.999, plain argmax 일치 24/24, 4 업데이트에서 GradScaler 건너뜀 ≤ 1, LoRA B 변화 > 0, 저장·다시 읽기 키/shape/fp32 OK. 하나라도 FAIL이면 P0 안 냄(고쳐 탐침 한 번 더, ≤ 0.2h).
  - 특징 cos가 0.99 ~ 0.999면 원인(창 꼴 vs 학습 쪽 `native_tokens`)을 적고 argmax 일치 ≥ 23/24면 PASS로 봄(결과 전 고정).
- **P0(fold 0) 채택**: 다시 학습한 fold 0 plain BA − 0.6259 ≥ **+0.010**, 그리고 `ntl_eval.py`(fold 0 행만 후보로, 기준 = 공개 native OOF) 교체 Δ의 bootstrap 95% 구간 아래 끝 > 0 → 나머지 fold 1 ~ 4.
- **묶음**: 0 < Δ < +0.010 → 다시 돌리지 않음. **기각**: Δ ≤ 0, 또는 GradScaler 건너뜀 > 2%(754657 위험) 로 멈춤.
- **미결**: 공식 단계 곡선의 마지막 1/4 오름 > 문턱과의 차이(예산 부족) → 사용자·S1 결정.
- 학습 중간 점검: 추가 단계 2번 + 공식 단계 3번 + 시작·끝 = 단독 BA 7점(`CURVE` 줄).
- 5 fold 뒤 LB 판(A의 native 폴더만 우리 것으로) 판정은 spec_v20 띠: ≥ +0.005 채택 후보, ≤ −0.004 닫음. 최종 2개 중 하나 후보(R47: 정직한 OOF 이득 판독기 판).

## 3. 시간 장부 (T4×2, 추정; 근거 survey 3장, 0.71 ~ 1.05 s/행 학습, 0.18 ~ 0.26 s/행 추론)

| 단계 | 커널 | 셈 | 시간 | 상한(stop / hard) |
|---|---|---|---|---|
| K0 탐침 | `kernel_nq8probe` (`ntl-v20-h2-nq8probe`) | 로드 약 5분 + 24행 + 4 업데이트 × 18행 + 64행 추론 | **≤ 0.2h** | hard 0.25h |
| P0 fold 0 | `kernel_nq8f0` (`ntl-v20-h2-nq8f0`) | 학습 (5,004 + 2,159) × 0.71 ~ 1.05 = 1.41 ~ 2.09h + 점검 7번 × 540행 × 약 1.1창 × 0.18 ~ 0.26 = 0.21 ~ 0.30h + 로드 0.1h | **1.7 ~ 2.5h** | stop 3.0h, hard 3.3h |
| fold 1 ~ 4 | P0 PASS 뒤 같은 커널 FOLD 바꿈(둘씩 나란히 못 함: 한 커널이 T4 2장을 씀) | 4 × (1.41 ~ 2.09 + 0.3) | **6.8 ~ 9.6h** | fold마다 stop 3.0h |
| 합 | | | **8.7 ~ 12.3h** | |

- 다음 주 쿼터: K2 P0 PASS(남는 약 6h) → K0 + P0만(1.9 ~ 2.7h), fold 1 ~ 4는 그 다음 주. K2 FAIL(약 22h) → 셋 다(8.7 ~ 12.3h), 남는 9.7 ~ 13.3h는 B안 (나) A′-full. 다음 주 쿼터의 50%를 넘지 않음(22h 기준 40 ~ 56% — 위 끝이 넘으면 fold 1 ~ 4를 두 주로 나눔, R50).
- **R43 A 쪽 추론 장부**: 칸 **바꾸기**라 구조·창·fold 수가 A와 같음 → S10·native·V1 시간 차 0(추정), V1 덮개 A와 같음(40% 상한, H39 실측 합 ≤ 7시간 31분). 바꾼 판 커널에서 `native: fold k done, … s` 줄로 다시 확인.
- 바꿔 끼우기 판(5 fold 뒤 빌드): 우리 비공개 `blkbeansoymilk/ntl-native-q8-v20h2`(폴더 `ntl-native-q8-v20h2/`: manifest.json·base/ 작은 파일 = 공개 것 복사, fold0..4/trainables.safetensors, calibration/fold0..4.json = 공개 것 복사) + A 셀 8 문자열 한 곳 + kernel-metadata 한 줄, 입력 47 ≤ 50, docker 고정 없음. `fix_glm_names.py` 그대로, Open Pool 판 20 그대로.

## 4. 남은 위험·결정
- **calibration**: 공개 json(plain_scale 1.05 ~ 1.11, centered_scale 1.16 ~ 1.23, centered 가중 0.35 / 0.5)을 그대로 둠. 우리 가중치의 온도가 달라도 단독 행(시험 대부분) argmax는 안 바뀌고, 묶음 행만 영향. P0 뒤 fold 0 inner 판(약 +1.3 ~ 2.0h)을 돌릴지는 P0 결과의 centered BA 차이를 보고 S1이 정함.
- 빠진 원 코드(`stage27_embedding_worker_v1.py`): 우리 손실·묶음 꼴은 lucasboesen LoRA24 식이라 원 학습과 다를 수 있음(`fresh_lora true`의 뜻도 모름). warm-start라 영향은 작다고 봄(추정).
- 추가 행 출처 쏠림: drjcfmd/ntl-generated-v2가 5,004행 중 2,028행(41%). P0 FAIL이면 출처 상한(라벨·출처당 ≤ 20%) 판을 한 번만 고려.
- fp16 넘침(754657): GradScaler 건너뜀 2% 넘으면 멈춤(코드에 있음).
- 데이터셋 `blkbeansoymilk/ntl-v20h2-data`(rows_nq8_p0.parquet 5,004행)는 아직 안 올림 — P0 내기 직전 올림.
- CPU 점검: `nq8train.py smoke`(작은 무작위 Qwen3 36층) OK — 524 텐서(= `NativeQ8.expected` 수), 6 업데이트, 곡선 2점, 저장·다시 읽기(`logs/smoke.log`). 커널 노트북 셀 1 = A 셀 14 바이트 그대로(빌더가 assert).
