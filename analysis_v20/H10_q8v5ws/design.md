# v20-H10 설계: #4 q8v5 warm-start(B0 fold) — P0 커널 빌드 + K0 탐침

작성: T1 "실험 v20-H10"(task_2772d3f202cb, 자기 dispatch ctx_ba93a31c7be3). 상위 S1 "가설 제안"(ctx_e33261833b1a).
근거: S8 반성 21회 3.1, R46 고침 2, budget_5w 2장 #4 줄, v20-H7 PASS(44237f2), v20-H9 카드표.
이 파일은 결과(커널 출력) 보기 전에 커밋합니다(R55). K0 기준 (d)만 결과 뒤에 고칠 수 있습니다(K0류). 성능 문턱(P0)은 결과 뒤 고치지 않습니다.
비교 기준 줄(R18): 판정 시점 v 기준 구성 = v20(Av20c, LB 0.729). 이 카드의 P0는 칸 단독 비교이고, 기준은 같은 칸의 공개 정직 OOF입니다.

## 1. 가설 한 줄
A의 q8v5 칸(L24 LoRA, Qwen3-8B-Base 앞 24층) fold 0 어댑터를 공개 q8v5_f0에서 이어 학습(warm-start)하면, 그 어댑터가 안 본 B0 fold 0 행에서 단독 BA가 공개 OOF보다 +0.010 이상 오른다. 학습 데이터는 B0 fold 1~4 대회 행과 Open Pool 판 20 추가 행이다. 출력은 같은 구조·같은 꼴이다(R51).
- **바꾸는 요소 하나**: q8v5_f0의 학습 가중치(LoRA A·B 336개 + heads.pt 20개). 구조·키·shape·dtype·토큰화·풀링·머리·A의 가중(w 2.0, twin 0.35, gauss 0.44)은 그대로입니다.
- 누수: q8v5_f**k**는 B0 fold k를 뺐습니다(H7: 차이 ≥ 0.19, 순도 150/150). 그래서 f0에서 시작해 B0 fold 1~4만 더 학습하면 fold 0 행은 어디서도 학습에 들어가지 않습니다.

## 2. 외부 자료 칸

| 자산 | slug | 올린 이 | 라이선스 | 판 |
|---|---|---|---|---|
| 시작 가중치 q8v5_f0 (`adapter_config.json` 1,271 B sha256 `a513fe6a…`, `adapter_model.safetensors` 116,434,760 B `7d589702…`, `heads.pt` 4,986,739 B `d7d7be8e…`) | `dhruvtibarewal/nlm-l24-adapters-v5` | Dhruv Tibarewal | MIT | 최신 판, 파일 날짜 2026-10-25 04:46 UTC(A가 이미 붙이는 판). PEFT 0.21.2, r 16, α 32, dropout 0.05, 7 모듈, base `Qwen/Qwen3-8B-Base` |
| 베이스 | `qwen-lm/qwen-3/Transformers/8b-base/1` (Qwen/Qwen3-8B-Base) | Qwen | Apache 2.0 | 1(A와 같음) |
| 추가 행 5,004 | 우리 `blkbeansoymilk/ntl-v20h2-data` v1 `rows_nq8_p0.parquet`(native P0와 같은 파일) ← Open Pool 판 20 `crtproduction` | crtproduction(원), 우리(고름) | CC BY-SA 4.0 | 판 20 |
| 기준 OOF | 우리 `out/v20/H7/judge/q8v5_oof_B0.npz`(공개 q8v5_f0..f4 출력, H7 커널) = `amanatar/ntl-pb115-depth512-and-multifamily-oof-bank` `stage1_10model_oof_bank.npz` `m_q8v5` | amanatar | CC BY-SA 4.0 | 12-09 05:54 UTC, sha256 `b966a2f0…` |

- 받은 것: q8v5_f0 세 파일(약 121 MB, `out/v20/H10/dl/q8v5_f0/`)을 키·dtype 확인과 CPU smoke 용도로만 받았습니다. 판정 뒤 지웁니다.
- 기준 일치(결과 전, CPU): H7 OOF와 bank `m_q8v5`의 행별 argmax 일치 0.9993. **B0 fold 0(540행, 30 프롬프트) 단독 BA = 0.6241**(둘 다 같음). 전체 0.6142.

## 3. 학습 레시피 (P0 = K0와 같은 코드)
- 망: A 셀 23 `l24_predict`와 같은 계산.
  - 몸통: `AutoModel`, `num_hidden_layers` 24, fp16.
  - 토큰화: `tok(text, truncation, max_length 384)`, EOS 없음(A의 q8v5 spec에 `eos_id` 없음). 오른쪽 채움(pad = tok.pad_token).
  - 풀링: 층 [2,4,6,8,12,16,20,24]에서 첫 토큰을 가린 평균.
  - 머리: 깊이마다 LayerNorm, 이어 붙인 뒤 plain·centered Linear(32768, 18).
  - LoRA: 우리 래퍼(PEFT 안 씀), 7 모듈 × 24층, fp32, scale α/r = 2, dropout 0.05.
  - 학습 때 몸통은 fp16 autocast + gradient checkpointing.
- 학습 순서: 공개 f0 적재 → **추가 행 1 epoch** → **B0 fold 1~4 대회 행(2,159행, 120 프롬프트) 1 epoch**. native P0와 같은 꼴입니다.
- 손실: L24 레시피(lucasboesen `name-that-llm-train-lora24-s7`, 753177과 같음)를 따릅니다.
  - CE(plain(drop z)) + CE(centered(drop(z − 묶음 평균))). 묶음 크기가 1이면 centered 항은 뺍니다.
  - 머리 dropout 0.1. 같은 프롬프트 3개 묶음, accum 6.
  - AdamW: LoRA 5e-5, 머리·norm 5e-4(레시피 stage 2 값), wd 0.01. 단계마다 warmup 0.1 + 코사인, clip 1.0.
  - GradScaler(256). 건너뜀 비율이 2%를 넘으면 멈춥니다.
- **R52 차이와 예상 손실**: 추가 행 고르기 규칙은 native와 같습니다. 판 20 중 nlm_pool_v2·v5·train에 없고 kb_proxy·train_prompt_regen이 아닌 행을 closest-first(`max_sim_train_prompt`)로 라벨당 278행 고릅니다. ystsuji·판 22 행은 없습니다. 원 레시피와 다른 점은 셋입니다(손실은 추정).
  - (i) 원 stage 1은 풀 2 epoch, lr 1e-4/1e-3, class weight. 우리는 warm-start라 1 epoch, lr 5e-5/5e-4, class weight 없음(라벨당 같은 수라 거의 같음).
  - (ii) 원 stage 2는 대회 행 2 epoch. 우리는 1 epoch.
  - (iii) 원 학습 토큰화는 384 + EOS로 보입니다(753177 글). A 추론과 우리 학습은 EOS가 없습니다. 우리 쪽이 A 추론과 맞습니다.
  - 합쳐 단독 −0.005 ~ 0 손실 가능(추정). P0 판정이 그대로 잽니다.
- 추가 행과 B0 fold 0 근접(결과 전 CPU, `logs/extra_near_b0.log`):
  - 최근접 train 글이 B0 fold 0 행인 추가 행 1,193 / 5,004(23.8%, 다섯 fold 14.7 ~ 24.5%).
  - TF-IDF cos 최대 0.323, ≥ 0.3 3행, ≥ 0.5 0행. 같은 글이나 같은 주제 복제는 없다고 봅니다.
  - B0 규칙(정렬 → RandomState(0) 섞기 → i % 5)을 train.csv로 다시 셈한 결과 = `fold_B0.csv`(True). 커널도 이 규칙으로 셉니다.

## 4. K0 탐침 (≤ 0.2h, 사라질 쿼터) — 판정 기준
같은 코드(`q8ws.py probe`)로 공개 f0 적재 → 검사 → 4업데이트(18행 × 4 = 72행, B0 fold 1~4 행) → 저장 → 다시 읽기.
- **(a) 코드 일치**: 업데이트 전 우리 망(학습 꼴: LoRA 안 합침, fp16 autocast)의 B0 fold 0 행 128개(`RandomState(0)`로 고름) plain 로그 확률을 `q8v5_oof_B0.npz` 같은 행과 비교합니다(라벨 순서는 문자열로 맞춤).
  - 행마다 평균을 뺀 벡터의 cos를 셉니다. **cos 최소 > 0.999**.
  - argmax 일치·확률 최대 차는 함께 적고, 판정에는 쓰지 않습니다.
- **(b)** 4업데이트 동안 GradScaler 건너뜀 **0**, 손실 유한.
- **(c)** LoRA B 변화 노름 > 0, 머리 변화 > 0. 저장 → 다시 읽기 왕복은 둘 다 맞아야 합니다.
  - 파일: 키 집합·shape·dtype이 공개 f0 파일과 같고, 텐서가 메모리 값과 비트 단위로 같습니다.
  - A식 추론: 저장한 어댑터 폴더를 A `l24_predict`와 같은 길(LoRA를 fp16 가중치에 합침 → fp16 forward → heads.pt)로 같은 32행에 돌립니다. 우리 학습 꼴 출력과의 행별 중심 cos 최소 > 0.999.
- **(d)** s/행 실측(학습·추론)으로 P0 stop을 고쳐 적습니다(5장 식). K0류라 결과 뒤 고침이 허용되고, 커밋에 "결과 뒤 고침(K0 s/행)"이라고 적습니다.
- 판정: (a)·(b)·(c) 모두 맞으면 **K0 PASS** → P0 요청서를 S1에 넘깁니다(12-12 09:04 cron 뒤 S1이 칸을 줌). 하나라도 틀리면 **FAIL** → 원인을 고쳐 K0를 한 번 더 냅니다(다음 주 쿼터, ≤ 0.2h, S1 결정).
- 탐침이 시간에 잘려 (a)·(b)·(c) 중 하나라도 못 재면 **미결**(쿼터 부족). 잰 값만 적습니다.

## 5. P0 (fold 0) — 판정 기준 (결과 전 고정, 결과 뒤 고치지 않음)
- 후보: P0 끝 어댑터의 B0 fold 0(540행) plain 로그 확률. 기준: `q8v5_oof_B0.npz` 같은 540행(단독 BA 0.6241).
- 잼: `ntl_eval.Base.delta`(프롬프트 paired bootstrap 1,000회, 같은 행 mask)로 argmax BA Δ와 95% 구간. 스크립트는 `judge_p0.py`입니다(블렌드·bootstrap 새로 안 씀).
- **PASS(채택 후보)**: Δ ≥ **+0.010**이고 95% 구간 아래 끝 > 0 → 나머지 5어댑터(f1~f4 + full)로 갑니다.
- **묶음 띠**: 0 < Δ < +0.010 → 다시 돌리지 않음.
- **FAIL**: Δ ≤ 0 또는 건너뜀 > 2%로 멈춤.
- **P0 FAIL이면 ll8v5(#5)도 멈춥니다**(budget_5w B안). 그 몫은 #9 deb를 앞당깁니다.
- **미결(예산 부족)**: 공식 단계 곡선의 마지막 1/4 오름 > (+0.010 − Δ), 또는 stop에 걸려 공식 단계를 못 끝냄.
- 학습 중간 점검(B0 fold 0 단독 BA): 시작 1 + 추가 단계 2 + 공식 단계 3 = **6점**(`CURVE` 줄).
- 참고(판정 밖): fold 0 nested — native 단독 대비 q8v5 칸 더하기를 공개 출력과 우리 출력으로 각각 잼(H9 `k3_paired` 방식). ll8v5·q14v5는 손대지 않습니다.
- R54 분포 가드(뒤 A 칸 바꾸기 판의 문턱, 지금 고정): B0 fold 0에서 우리 vs 공개 plain 확률을 셋으로 봅니다.
  - (i) 최대 확률 평균 차 |Δ| ≤ 0.05
  - (ii) top1 − top2 중앙값 차 |Δ| ≤ 0.08
  - (iii) 클래스 평균 확률 차 최대 ≤ 0.02
  - 넘으면 온도 하나만 맞추고, 그래도 넘으면 바꾼 판을 내지 않습니다. P0 결과에 값을 함께 적습니다(P0 판정에는 안 씀).

## 6. 시간·쿼터 장부 (T4×2, 학습은 GPU 0 하나)
- s/행 근거: H3 survey 3행 학습 0.47 ~ 0.69 s/행(추정). H7 실측 추론 0.045 ~ 0.056 s/행(GPU 두 장 합) → 한 장 약 0.1 s/행.
- **K0**: 남은 GPU 0.46h(12-11 04:2x `kaggle quota`, 12-12 09:00 KST 사라짐). stop = min(0.2h, 0.46 − 0.1) = **0.2h**(세션).
  - 스크립트 안 stop은 첫 셀 기준 **0.16h**, 감시 스레드가 그때 저장 뒤 강제 종료. 컨테이너 시작·끝 약 2 ~ 3분을 더합니다.
  - 셈: 베이스 필요한 샤드만 로컬 복사 약 2분 + 적재 약 1.5분 + (a) 128행 약 15초 + 4업데이트 72행 약 40초 + 저장·다시 읽기·A식 32행 약 30초 ≈ 6 ~ 7분(추정).
- **P0**: 적재 0.1h + 학습 (5,004 + 2,159) × s/행 + 점검 6 × 540 × 추론 s/행 + 저장 0.02h.
  - 추정 s/행 0.47 ~ 0.69 → 0.94 ~ 1.37 + 0.09 ~ 0.13 + 0.12 = **1.15 ~ 1.62h**(budget_5w 1.1 ~ 1.6h와 같음).
  - 빌드 때 stop **1.9h**(첫 셀 기준), hard 2.0h, expq timeout 2.6h(대기 포함).
  - **K0 뒤 고침 식(d)**: stop = 0.12 + 7,163 × (K0 학습 s/행) × 1.15 + 6 × 540 × (K0 추론 s/행) × 1.2 + 0.1(여유)h. 소수 둘째 자리에서 올림합니다. 2.5h를 넘으면 S1에 결정 요청(장부 1.6h보다 큼).
- CPU 약 2 ~ 3h(빌드·smoke·판정). 내려받기: q8v5_f0 121 MB, K0 출력 < 5 MB.

## 7. R43 시간 장부·V1 덮개
- 이 카드는 A의 q8v5 칸을 **바꾸는** 판(AQ8)으로 갑니다. 구조·max_len 384·어댑터 6개·bs 16·dp는 A와 같습니다. 그래서 S10·L24·V1 시간 차는 0(추정)이고, V1 덮개도 A와 같습니다(H39 실측 합 ≤ 7시간 31분, 덮개 40% 상한, 20% 아래로 안 감).
- 바꾼 판 커널에서 `l24 q8v5` 시간 줄로 다시 확인합니다(5 fold 뒤 일, 이 카드 밖).

## 8. 기대값 (budget_5w #4 그대로, R50)
- 몫 2.0/10.5 ≈ 0.19, native 몫 비례 **+0.0007**(native PASS 갈래 +0.0012, FAIL 갈래 +0.00035).
- 반대 근거: 753177(다시 학습한 칸 교체 LB −0.004). NQ8 위 q8v5 칸 nested +0.0022 [−0.0022, +0.0067](v20-H9).
- 다음 주 장부: P0 1.1 ~ 1.6h(12-12 주), 나머지 5어댑터·커밋 5.0 ~ 7.1h(12-19 주).

## 9. 삭제
판정 입력이 나오면 아래를 지우고 result.md "삭제함" 줄에 적습니다.
- 받은 공개 q8v5_f0 사본(`out/v20/H10/dl/`, 121 MB)
- CPU smoke 산출물(작은 무작위 Qwen3·가짜 어댑터, scratchpad)
- K0 커널 출력 중 탐침 어댑터 사본(`probe_adapter/`)

남기는 것: K0 `probe.json`·로그·128행 lp npz. P0 뒤에는 어댑터(5 fold로 이어 감)·OOF npz·로그를 남깁니다.
