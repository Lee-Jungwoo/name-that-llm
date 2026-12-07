# 실험 v18-H3: Llama-3.1-8B 앞 24층 판독기(v16-H5) 둘째 epoch — H5 Stage 1 끝 가중치에서 이어 Stage 1 한 epoch 더 + Stage 2 5 fold (이 PC RTX 3060)

작성: S2 "실험 설계 v18-H3 (WSL)" (task task_0fb0610ae253, dispatch ctx_51cc9aaf81b6, 상위 W팀장 = 이 PC Orca 코디네이터, 그 위 서버 S1), 2026-12-07 22시.
위임: `out/orchestration/wsl/inbox/H3v18_llama_ep2.md`(S1, 12-07 22시, S8 반성 8회 R20′) + W팀장 추가 안내. 카드 `analysis_v18/hypotheses_v18.md` "v18-H3".
레시피 바탕: v17-H1(14B 둘째 epoch) `analysis_v17/H1_14b_ep2/design.md` 2장. 코드 바탕: v16-H5 `analysis_v16/H5_llama8b_l24/train_h5.py`(08d7543, md5 `b5c8b67d…`)를 **복사**.
**결과 전에 쓴 문서입니다(H5 결과도 아직 없음). 4장(시간 규칙)·5장(멈춤·실패 기준)·6장(판정 재료)의 숫자와 규칙은 결과를 본 뒤 바꾸지 않습니다.**
**조건부 카드**: v16-H5 단독 5 fold OOF ≥ 0.6276일 때만 GPU를 씁니다. W팀장이 H5 단독을 보고 "v18-H3 시작" 또는 "취소"를 보냅니다(메시지 없이는 시작하지 않음).

## 1. 가설

Llama-3.1-8B L24A 판독기(v16-H5)를 한 epoch 더 학습하면 단독 OOF가 오르고, 커널에서 H5를 이 판으로 **바꿔 끼우면** 앙상블도 오릅니다.

- 근거: 8B L18A에서 Stage 1 2 epoch(v15-H9)은 단독 OOF +0.0063(0.6164 → 0.6227), LB 전이 약 0.8(S8 반성 8회 3.4). 계열만 다른 7B(OLMo, v17-H2)는 기대 0(v16-H6 Mistral −0.0037, R20′).
- H5 곡선은 75% 점 BA 0.5574(검증 손실 1.1909)로 H11 같은 점 0.5593 수준이고, 검증 손실이 50% → 75%에서 계속 내려갔습니다(1.3500 → 1.2743 → 1.1909). 한 epoch로는 덜 맞춘 신호(추정).
- 기대(추정): 단독 +0.004 ~ +0.008. 이 판은 H5를 **대신**하는 판입니다(평균해야 몫이 나는 둘째 시드와 다름).

## 2. 바꾸는 것 (H5 대비; 시작 가중치와 lr, 그에 딸린 것만)

| 항목 | v16-H5 | **v18-H3** | 까닭 |
|---|---|---|---|
| Stage 1 시작 LoRA·깊이 LayerNorm·머리 | 무작위(seed 42) | **H5 Stage 1 끝** `out/v16/H5/run_main/ntl_lora_v16h5_stage1.pt` (md5: H5가 끝나야 생김 → 코드가 로그·`v18h3_gpu_main.json` `V18_init.md5`에 남기고 S3가 이 문서 "실행 기록"에 적음) | 둘째 epoch |
| 옵티마이저 상태 | – | **새 AdamW** (H5 체크포인트의 옵티마이저·일정은 쓰지 않음) | v17-H1과 같은 까닭: 1 epoch cosine이 끝난 옵티마이저는 lr 0에 맞춘 상태 |
| Stage 1 lr (머리 × 5) | 1e-4 (머리 5e-4) | **5e-5** (머리 2.5e-4) | 2 epoch cosine(최고 1e-4)의 둘째 epoch는 lr이 5e-5에서 0으로 내려갑니다. 새 cosine 한 epoch를 5e-5에서 시작하면 그 모양과 같습니다(v17-H1 2장) |
| Stage 1 warmup | 10% (2,886스텝) | **5%** (`int(28,869 × 0.05)` = **1,443스텝**) | S1 지시. 빈 AdamW 모멘트를 채우는 몫 |
| Stage 1 배치 순서 seed | 42 | **43** | 한 번에 2 epoch을 돌렸을 때 둘째 epoch 순서(`make_batches(seed + epoch)`). LoRA·머리 초기값은 읽은 가중치라 seed와 무관 |
| 탐침 | 첫 실행에서 함(6.4분) | **안 함**: H5 `run_main/probe.json`(md5 `ff9673479ce0f1ce21e158755bbd3c8a`, P3 8 × 1, checkpointing 켬, 3.2738 s/스텝)을 작업 폴더로 복사 | 같은 PC·같은 3060·같은 배치 설정 |
| 시간 규칙 | 40시간, r 1.166 | **35시간, r 1.161** (4장) | 승인 35시간(W팀장). r은 H5 Stage 1 실측 |
| 곡선 멈춤 | (a) NaN·inf, (b) 두 점 연속 오름, (c) 50% > 25% | **(a) NaN·inf (모든 점), (b) 두 점 연속 오름 + 학습 손실 구간 평균도 오름, 점 4(50%)부터** — (c) 뺌, R1′은 기록만 (5장) | R17(50% 전은 기록만), 이어 학습 |
| 곡선 비교 줄 | H3m 같은 점 | **H5 같은 점**(H5 `stage1_val.jsonl`에서 읽음), H3m 비교 끔 | 이어 학습이라 H3m과 비교할 뜻이 없음 |
| Stage 1 끝 실패 기준 | 없음 | **100% 점 fold 0 검증 손실 > H5 100% 점이면 Stage 2 안 함** (5장 3) | 위임 |
| 시작 점검 | 없음 | 읽은 가중치로 fold 0 540행 예측 → H5 100% 점(검증 손실·BA)과 각각 ±0.02 안 (5장 1) | 가중치를 잘못 읽은 신호 |
| 이름·경로 | tag v16h5, `out/v16/H5/`, `h5_gpu_main.json`, `== H5 … ==` | **tag v18h3**, 작업 `out/v18/H3/run_main/`, 산출 `out/v18/H3/` (`oof.npz`, `v18h3_gpu_main.json`, 로그 `v18h3_gpu_main.log`), 표시 줄 `== V18H3 … ==` | 다른 v18 카드(H1 Nemo, H2 커널, K2 데이터셋)와 구분 |

**같은 것**: 백본 `meta-llama/Llama-3.1-8B` base 공식 원본(rev `d04e592bb4f6aa9cfee91e2e20afa771667e1d4b`, `/home/linux/jw/models/Llama-3.1-8B`, H5 2장 sha256 대조한 사본) 앞 24층 nf4(double quant, compute bf16), attention LoRA q·k·v·o r16·α32·dropout 0.05(96개, 학습 파라미터 10,878,994), echo 입력(BOS 128000 + 지문 + "\n\n" + 지문, 사본당 383토큰, 두 번째 사본만 풀링), pad 128001, 풀링 깊이 [2, 4, 6, 8, 12, 16, 20, 24], 머리 Linear(4,096 × 8 → 18) dropout 0.1, CE label smoothing 0.05, AdamW wd 0.01, clip 1.0, bf16 autocast, gradient checkpointing, GPU 상한 10.5GiB, **Stage 1 데이터 풀 전체 230,950행**(라벨 균형 가중치, T3: 행 md5·라벨·순서 = H3m `out/v15/H3/run_main/ntl_lora_v15h3_stage1_rows.npz`, 묶음 md5 `58d29eeda2a767fca6fe003c90a3df50` — H5와 같은 대조), 1 epoch 28,869스텝(P3 8 × 1), 곡선 8점(12.5%마다, train fold 0 540행), 30분 체크포인트, **Stage 2 fold 0~4 seed 42**(2 epoch, lr 5e-5, warmup 5%, 행 2,159~2,160), test = fold 모델 5개 평균, fold = `analysis_v4/oof_v4.npz`, ids·y = `analysis_v10/oof_v10.npz`, 합친 OOF 키 = H5·H3m `oof.npz`.

코드(`train_v18h3.py`): `train_h5.py`를 복사해 바꾼 줄에 `V18H3:` 주석. 원본 `analysis_v16/H5_llama8b_l24/`와 `out/v16/H5/`는 **읽기만**(시작 가중치·probe.json·곡선·oof.npz). 실행 `run_v18h3_gpu.sh`(H5 `run_h5_gpu.sh` 복사; GPU에 계산 프로세스가 있으면 시작하지 않음). 패키지 새로 설치 없음(venv `/home/linux/jw/venv-ntl`: torch 2.15.0+cu132, transformers 5.24.1, bitsandbytes 0.50.2).

## 3. 외부 가중치

`meta-llama/Llama-3.1-8B` base 공식 원본(rev d04e592b, H5와 같은 PC 사본)과 **우리가 학습한** v16-H5 Stage 1 가중치(우리 데이터·우리 코드로 처음부터 학습, `out/v16/H5/`)만 씁니다. 남이 학습해 공개한 가중치·어댑터·임베딩·모델 조각 없음(사용자 결정 12-03/04/05). 유료 자원 없음.

## 4. 시간 (결과 전 고정)

- **실측 비 r = 1.161** = H5 Stage 1 실측 3.8015초/스텝 ÷ H5 탐침 P3 3.2738초/스텝. 실측 = H5 로그 체크포인트 24,050스텝 1,531.8분(12-07 22:20 무렵)에서 곡선 6점 예측(80.5초 × 6)을 뺀 값: (91,908 − 483)초 / 24,050.
- **시간 규칙 (코드 `v18_budget`, 첫 실행에서 한 번, 사본 probe.json에 적어 이어 하기도 같은 값)**: 예상 합계 = (Stage 1 × frac + Stage 2 5 fold + 예측) 탐침 s/스텝 × r.
  - (a) ≤ 35시간 → `stage1_frac 1.0`.
  - (b) > 35시간 → `stage1_frac 0.75`(배치 순서 앞 75% 갱신, warmup·cosine은 줄인 스텝 수로)로 다시 셈. S2가 `H3v18_need_<시각>.md`(첫 줄 기본값 "**Stage 1 앞 75%에서 멈추고 Stage 2**")를 쓰고 W팀장에게 알림. GPU는 쉬지 않음.
  - (c) 0.75로도 > 35시간 → 시작하지 않음(`== V18H3 FAIL ==`).
  - (d) Stage 1 시간 예산 = 35 − (탐침 기준 Stage 2·예측 추정 + 0.5)시간(H5 5장 (d) 식). 닿으면 체크포인트만 남기고 멈춤 → S2가 `need`(기본값 "**멈춘 채로 둠, GPU 더 안 씀, 미결(예산 부족)**").
- 셈(코드와 같은 식, smoke U2에서 확인): Stage 1 28,869 × 3.2738 = 26.25h + Stage 2 5 × 540스텝 = 2.46h + 예측 10,275행(시작 점검 540 + 곡선 8 × 540 + fold마다 epoch 1·최종·test) ÷ 7.33행/초 = 0.39h → 29.10h × 1.161 = **33.79h ≤ 35h → (a), frac 1.0**. Stage 1 시간 예산 = 35 − (2.46 + 0.39 + 0.5) = **31.66h**.
- 실제 예상(추정): Stage 1 28,869 × 3.80 = 30.48h + 곡선 8점 0.18h + 시작 읽기·풀·토큰화·T3·시작 점검 약 0.25h ≈ 30.9h(Stage 1 예산과 약 1.0h 여유) + Stage 2·예측 약 3.3h(H5 Stage 2 실측이 나오면 S3가 실행 기록에 적음) ≈ **34.2h**. H5가 12-08 07시쯤 끝나고 바로 시작하면 12-09 17시쯤 끝(추정).
- H5 끝 시각 확인(코드): H5 Stage 1은 28,869스텝 중 24,050(22:20) → 남은 4,819 × 3.80초 ≈ 5.1h → 12-08 03:30 무렵 Stage 1 끝, 그 뒤 H5 `--stage main`은 **같은 프로세스에서 Stage 2 fold 0~4와 oof.npz까지** 합니다(`train_h5.py` 1409~1426줄) → 끝 약 06:45 ~ 07:00(추정, W팀장 안내와 같음).

## 5. 멈춤·실패 기준 (결과 전 고정)

곡선 점 j는 Stage 1 스텝의 12.5% × j(3,609 · 7,218 · 10,826 · 14,435 · 18,044 · 21,652 · 25,261 · 28,869), 값은 train fold 0 540행 검증 손실·BA(H5와 같은 행·식). 곡선 파일 `run_main/ntl_lora_v18h3_stage1_val.jsonl`에 **학습 손실 구간 평균**(앞 점 뒤 마이크로 배치 손실 평균, 체크포인트에 합·개수를 저장해 이어 받음)과 EMA도 적습니다. 곡선 줄마다 H5 같은 점 값을 함께 찍습니다.

1. **시작 점검(첫 실행, 학습 전)**: 읽은 H5 Stage 1 끝 가중치로 fold 0 540행을 예측해 H5 100% 점(H5 `stage1_val.jsonl`의 마지막 점; 같은 PC·같은 코드라 거의 같아야 함)과 검증 손실·BA가 각각 **±0.02** 안이어야 합니다. 밖이면 AssertionError로 멈춤(`== V18H3 FAIL ==`, 가중치를 잘못 읽은 신호 → W팀장에게 알림). H5 곡선에 100% 점이 없으면(H5 미완료) 시작하지 않습니다. H5 probe.json md5가 `ff967347…`가 아니면 멈춥니다.
2. **곡선은 기록만(R17)**: BA·손실 값으로 줄 세우기·멈춤·반성을 하지 않습니다. 멈춤은 아래 둘(발산)과 3(실패 기준)뿐입니다.
   - (a) 손실 NaN·inf: 검증 손실 NaN·inf 또는 검증 로짓 NaN·inf 행(**모든 점**), 학습 마이크로 배치 손실 NaN·inf 연속 20개 또는 Stage 1의 1% 초과(H5 (a′) 그대로).
   - (b) **검증 손실 두 점 연속 오름(k−2 < k−1 < k)이고 학습 손실 구간 평균도 점 k가 점 k−2보다 높을 때**, **점 4(50%)부터**. 50% 전이거나 학습 손실이 오르지 않으면 "기록만" 줄.
   - 걸리면 `== V18H3 DIVERGE STOP ==`(종료 코드 6), 멈춘 자리는 체크포인트에 쓰지 않음, `V18H3_DIVERGED.json`으로 이어 하지 않음. S2가 W팀장에게 "결정 요청: v18-H3 발산 멈춤"(기본값 "멈춘 채로 둠, GPU 더 안 씀, 판정 입력 없음('발산')").
   - H5의 (c)(50% 손실 > 25% 손실)는 뺍니다(위임: 멈춤은 NaN·inf, 같이 오름, R1′ 출구뿐).
3. **Stage 1 끝 실패 기준**: 100% 점 fold 0 검증 손실 > **H5 100% 점 검증 손실**(H5 곡선 파일에서 읽음, 지금은 모름)이면 Stage 2를 하지 않습니다(`== V18H3 STAGE1 END STOP ==`, 종료 코드 6, Stage 1 가중치·체크포인트 남김). 같은 명령을 다시 돌려도 같은 판단으로 멈춥니다. → worker_done에 **기각 제안**.
4. **R1′(큰 판독기 자기 곡선 출구: 50% BA < 12.5% BA + 0.04면 멈춤)은 값만 기록합니다**(점 4 줄의 "기록:"). v17-H1 5장 5와 같은 까닭: R1′은 처음부터 학습하는 판의 출구라, 이미 학습된 가중치에서 시작하는 둘째 epoch는 12.5% 점부터 H5 끝 수준(약 0.56)이어서 정상 판도 +0.04를 못 넘습니다. 이 카드의 곡선 출구는 3(Stage 1 끝 검증 손실)입니다. 코드 `v18_r1p_stop`(기본 False)을 True로 주면 멈춤 규칙이 됩니다. 이 문단은 결과 전에 적은 것이고, W팀장(S1)이 달리 정하면 **GPU 시작 전에** 바꿔 이 문서 끝에 적습니다.
5. **커널 문턱(기록)**: 단독 OOF < **H5 단독 OOF**(`out/v16/H5/oof.npz`)이면 커널에 넣지 않습니다(기록, S1에 알림).

## 6. 판정 (판정은 서버 S1; PC가 내는 것은 판정 입력 재료)

- **판정은 서버 S1의 앙상블**(E1 판독기 앙상블·커널 구성에서 H5 자리를 v18-H3로 바꾼 것 − 그 구성, R18 "판정 시점의 v 기준 구성"). 이 PC는 E1을 돌리지 않습니다(clean3 X·H9·H11 OOF가 이 PC에 없음).
- 이 PC에서 내는 것:
  1. **5 fold 단독 OOF** `out/v18/H3/oof.npz`(H5 `oof.npz`와 같은 키·모양·dtype: `oof` (2699, 18) fp32, `test` (3, 18), `y`, `fold`, `ids`, `test_ids`, `labels`), 단독 OOF BA·fold별 BA를 **H5 단독·H3m 0.6164**와 나란히, 1순위가 H5와 다른 비율(코드가 찍음).
  2. Stage 1 끝 검증 손실·BA(H5 100% 점 대비), Stage-1만 fold 0 BA, 곡선 8점(대 H5 같은 점), 시작 점검 값.
  3. 참고(판정에 안 씀): `PY=/home/linux/jw/venv-ntl/bin/python; $PY -I -W ignore tools/eval/ntl_eval.py --allow-mismatch --cand V18H3=out/v18/H3/oof.npz:oof --mode replace --slot lora` → `logs/v18h3_eval_replace.log`. SK Δ, 95% 구간, P(Δ>0), 고침·망침, f, 작은 묶음 경로 Δ, "판정 입력" 줄 원문. 같은 명령의 **H5 값**(`--cand H5=out/v16/H5/oof.npz:oof`, H5 S2가 이미 냈으면 그 로그)과 나란히.
- 제안(worker_done 첫 줄): Stage 1 끝 실패 기준(5장 3)·발산이면 **기각 제안**; 아니면 단독 OOF가 H5 단독 이상이면 "커널에서 H5 대신 넣을 후보(앙상블 판정은 S1)", 미만이면 "커널에 넣지 않음(5장 5), 앙상블 판정은 S1".
- `budget_ladder.md` 예산 B 표 한 줄(S1 몫): `| Llama-3.1-8B base 앞 24층 nf4 LoRA attention, echo, H5 Stage 1에서 이어 둘째 epoch lr 5e-5·warmup 5% (L24A-Llama ep2) | <Stage-1만 fold 0> | <단독 fold 0> | <단독 OOF> | v18-H3 (PC) |`.

## 7. CPU smoke (`smoke_cpu.py`, GPU 전, CPU 4스레드)

작은 무작위 Llama(32층, 은닉 64, smoke 안에서 seed 0으로 새로 만듦, 실제 Llama-3.1-8B 토크나이저) → 앞 24층. 먼저 **원본 `train_h5.py`(읽기만)를 smoke 폴더로 돌려 '작은 H5'**(stage1.pt·곡선·probe.json·oof.npz)를 만들고, 그것을 v18-H3 입력으로 씁니다(실제 H5 산출물과 같은 꼴). 산출은 `out/v18/H3/smoke/`.

| 칸 | 보는 것 |
|---|---|
| U2 | 시간 규칙: 3.2738 s/스텝 → (a) 합계 × 1.161 ≈ 33.8h, Stage 1 예산 식 / 3.6 → (b) 0.75 / 5.0 → (c) / 실제 H5 probe.json(읽기만) md5 `ff967347…` → (a) |
| A | 첫 실행, 스텝 4에서 끊음: 설정 줄(lr 5e-5·머리 2.5e-4, warmup int(n × 0.05), seed 43), T1·T2·T3·T5, 탐침 안 함, probe.json 사본(규칙 (a), 원본 그대로), 시작 가중치 md5·시작 점검 = 작은 H5 100% 점, 배치 해시 seed 43 ≠ 42, 체크포인트(새 AdamW lr 5e-5 / 2.5e-4, warmup 4, 가중치가 움직임) |
| B | 이어 하기: 시작 가중치 다시 안 읽음, Stage 1 80/80 warmup 4, 곡선 8점(H5 같은 점·학습 구간 평균, 구간 합이 체크포인트를 넘어 이어짐), 끝 점검 → Stage 2 fold 0~4, oof.npz 키·모양·dtype = H3m·작은 H5, H5 단독과 나란히 줄, gpu json, DONE / B2 다시 돌려도 다시 학습 안 함 / ntl_eval이 읽음 |
| E1~E4 | 시작 점검 밖 / 시작 가중치 md5 다름 / H5 probe.json md5 다름 / H5 곡선에 100% 점 없음 → 학습 전에 멈춤 |
| F | 끝 손실 > H5 끝 → `== V18H3 STAGE1 END STOP ==` (6), Stage 1 가중치 남음, fold·OOF 없음 / F2 다시 돌려도 같은 멈춤 |
| D1 | 50% 전 두 점 연속 오름 → 기록만, 50% 뒤 오름이지만 학습 손실 내림 → 기록만, R1′ 값 기록만 |
| D2 | 50% 뒤 검증·학습 같이 두 점 연속 오름 → `== V18H3 DIVERGE STOP ==` (6), 멈춘 자리는 체크포인트에 없음, 다시 돌려도 이어 하지 않음 / D3 검증 NaN(50% 전) → 멈춤 / D4 학습 NaN 연속 20개 → 멈춤 |
| W | `run_v18h3_gpu.sh` 종료 코드 처리, GPU에 계산 프로세스(지금 H5)가 있으면 시작 안 함 |

끝 표시 `### V18H3 SMOKE 통과`, 로그 `logs/smoke_cpu.log`. 결과는 9장.

## 8. 순서·산출물·지우기

1. (지금) design·코드·smoke 커밋 → `H3v18_ready_*` → S3 "v18 실험 H3 (WSL)" 띄움. S3는 GPU를 바로 쓰지 않습니다: H5 PID 925600이 끝나기를 기다리고(`while kill -0 925600 …`), 그다음 **W팀장의 "v18-H3 시작" 메시지**(S2가 전함)를 기다립니다. 메시지 없이는 시작하지 않습니다(기본값: 시작 안 함).
2. 시작: `PY=/home/linux/jw/venv-ntl/bin/python nohup bash analysis_v18/H3_llama_ep2/run_v18h3_gpu.sh > /dev/null 2>&1 &`. 끊기면 같은 명령으로 이어 함(끊긴 시간은 GPU 사용 분에 넣지 않음).
3. 보고: 시작(시간 규칙·시작 점검·T1~T7) → W팀장 status(W팀장이 `H3v18_started_*`); 50% 점 → S2가 `H3v18_curve_*`; 끝 → worker_done.
- **서버로 가져갈 것**(`out/v18/H3/`): `oof.npz`, `run_main/ntl_lora_v18h3_fold{0..4}_s42.pt`(어댑터 5개), `run_main/ntl_lora_v18h3_oof_fold{k}_s42.npz`, `run_main/ntl_lora_v18h3_stage1.pt`, `run_main/ntl_lora_v18h3_stage1_val.jsonl`(곡선), `run_main/ntl_lora_v18h3_stage1only_fold0.npz`, `run_main/probe.json`(사본), `v18h3_gpu_main.log`, `v18h3_gpu_main.json`. md5를 result.md와 보고에.
- **삭제(판정 입력 뒤, 승인 없이, 이 가설이 만든 것만)**: `out/v18/H3/run_main/ntl_lora_v18h3_stage1_ckpt.pt`, `out/v18/H3/smoke/`. 발산 멈춤·미결이면 체크포인트를 남깁니다. "삭제함" 줄에 경로·크기.
- **지우지 않음**: H5 산출물 전부(`out/v16/H5/`, 이 실험의 입력), 백본, `out/v15/*`·`out/v16/*`·`out/v17/*`, 다른 가설 파일, `out/orchestration/wsl/inbox_hold/`.
- 문서: `analysis_v18/H3_llama_ep2/result.md`, `EXPERIMENTS.md` "실험 18-H3".

## 9. smoke 결과

- 1차(12-07 22:32, 20.4분): 56개 중 53 PASS. 실패 3개는 **smoke 틀** 탓이고 학습 코드 문제가 아닙니다: D1은 가짜 곡선이 점 7을 비워 둬 실제 값(2.94)이 들어가 (b) 규칙이 맞게 걸림(점 5·6 가짜 1.30·1.35 → 2.94, 학습 구간 평균도 오름); F는 "fold 파일 없음" 점검의 `*fold*`가 `stage1only_fold0.npz`(원래 남는 파일)까지 잡음. 로그 `logs/smoke_cpu_try1.log`.
- 2차(틀만 고침: D1 점 7 가짜 1.0, F `*_fold?_s42*`; 22:54 ~ 23:13, 20.3분, 하위 실행 최대 RSS 1.97GB, CPU 4스레드): **56개 모두 PASS, "### V18H3 SMOKE 통과"**. 로그 `logs/smoke_cpu.log`. md5: `train_v18h3.py` 260f664d0c42211d3b332b3f6bbc4edc, `run_v18h3_gpu.sh` 15694786705de5d84955d5ee832617f0, `smoke_cpu.py` a3b69cff2444c1b50091a8e0ed8e89d9.
  - 작은 H5(원본 `train_h5.py`를 smoke 폴더로 돌림) 끝 가중치를 읽은 시작 점검이 그 100% 점과 같음(손실 2.9352 / BA 0.0722, 차 0), 배치 해시 seed 43 `1d36d564d3f8` ≠ seed 42 `812c8e56bcdf`, 체크포인트의 새 AdamW lr 5e-5 / 2.5e-4, warmup 4 = int(80 × 0.05).
  - 시간 규칙: 실제 H5 probe.json(md5 ff967347…, 읽기만) → (a), 예상 29.10h × 1.161 = 33.78h, Stage 1 예산 31.655h.
  - `run_v18h3_gpu.sh`는 GPU에 H5(PID 925611)가 있는 지금 "GPU에 계산 프로세스 1개가 있어 시작하지 않음"으로 멈춤을 확인.
- smoke 산출 `out/v18/H3/smoke/`(작은 모델·작은 H5 포함)는 판정 입력 뒤 지움(8장).

## 10. 결과 전 덧붙임: R1′ 처리 확인 (12-07 22:3x, W팀장 msg_f14955bbbf1c, GPU 시작 전)

- W팀장 답: 5장 4의 기본값 그대로 — **R1′는 값만 기록**하고 멈춤 규칙으로 쓰지 않음. 곡선 출구는 5장 3(Stage 1 끝 검증 손실 > H5 끝이면 Stage 2 안 함). 멈춤 (a)·(b)는 5장 2대로, H5의 (c)는 뺌.
- S1 확인 요청을 `H3v18_ready_*`에 적음. S1이 R1′를 멈춤으로 쓰라고 하면 W팀장이 GPU 시작 전에 전하고, S3가 `NTL_CFG='{"v18_r1p_stop": true}'`로 시작(코드 변경 없음)하며 이 절에 적습니다.

## 실행 기록 (실행 정보, 판정 기준과 무관)

- 12-08 W팀장 msg_3b3da106c8b7 "v18-H3 시작": H5 단독 OOF 0.6379 ≥ 0.6276 (`out/v16/H5/oof.npz` md5 bbba90bd1313c454fb38273958978971, fold별 0.6167 0.6333 0.6370 0.6733 0.6296), H5 `== H5 MAIN GPU DONE ==` 2032.7분, GPU 끝 06:30:33. (가) H5 Stage 2 진단은 문턱대로 건너뜀. R1′는 S1 답 없음 → 기본값(기록만, 10장).
- 시작 가중치 `out/v16/H5/run_main/ntl_lora_v16h5_stage1.pt`: 43,589,035B, 12-08 03:24, **md5 c19459183e7643f9608e0246315fcdf9**. S3는 `NTL_CFG='{"v18_init_md5": "c19459183e7643f9608e0246315fcdf9"}'`로 시작해 코드가 대조합니다.
- H5 100% 점(시작 점검 기대값·Stage 1 끝 실패 기준): fold 0 검증 손실 **1.1231**(1.1231443881988525), BA **0.5907**(스텝 28,869).
- **취소(12-08, S1 `H4v18_go`, 14B 데이터 축 먼저) — GPU 약 6분, 결과 없음, 14B 뒤 후보로 남음.** W팀장 "시작"(06:35, S1 답보다 먼저 기본값)으로 S3가 06:33:15에 `run_v18h3_gpu.sh`를 띄움(git a72f343, NTL_CFG v18_init_md5). 시간 규칙 (a), 시작 점검 손실 1.1231 / BA 0.5907 → True, T6 True. W팀장이 06:39 SIGTERM(run PID 1265084, train PID 1265098)으로 멈춤(Stage 1 첫 갱신 직후, 체크포인트 없음). 로그 사본 `logs/v18h3_gpu_main_cancelled.log`.
- 삭제함: `out/v18/H3/run_main/` 31,412,813B(30M; `ntl_lora_v18h3_stage1_rows.npz`·`probe.json` 사본), `out/v18/H3/smoke/` 445,759,504B(426M). 남김: `out/v18/H3/v18h3_gpu_main.log`·`v18h3_gpu_main.json`, design·코드(다시 할 때 씀). `out/v16/H5/`는 건드리지 않음.
