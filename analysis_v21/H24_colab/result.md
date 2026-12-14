# v21-H24 결과: Colab 무료 T4 1h 줄 — 카드 a · b (+ 앙상블 참고)

판정 제안: **카드 a 묶음, 카드 b 묶음, 앙상블 "평균 이득 없음"** → GPU 인코더 무리 안 head 길(Colab 쪽 c · d 카드)은 접음. K1(n-gram) 대리를 넘지 못하고, K1에 더하면 오히려 내려감(+0.0119 → +0.0081).

## 세션 (무료 T4만, 거절 없음)
| 세션 | 요청 | 받음 | 닫음 | 쓴 시간 | 카드 |
|---|---|---|---|---|---|
| `ntl-v21h24a` | `colab new -s ntl-v21h24a --gpu T4` 04:14:15 | READY 04:14:19, gpu-t4-s-ft-usc1f2, Tesla T4 15,360 MiB | `colab stop` 04:41:46 → "No active sessions" | 27.5분 | a (첫 띄움 04:16 fp16 GradScaler 실패 → d6e7c2c 고침 → 04:20:36 다시, 19분) |
| `ntl-v21h24b` | `colab new -s ntl-v21h24b --gpu T4` 04:42:00 | READY 04:42:05, gpu-t4-s-ft-usw4a2 | `colab stop` 04:50:15 → "No active sessions" | 8.2분 | b (5분) |
오늘 Colab 합 ≈ 0.6h(승인 8h). 다른 사람 세션([?] · pgv4-*) 없었음. 서버 CPU ≈ 20분(판정 셋).

## 카드 a — deberta-v3-base adisak 무리 안 head (design 09390bc, 고침 d6e7c2c)
- 학습: 2,882 step(1 epoch, 잘림 없음, 0.376 s/step), base sha256 `691d48a2…5e33`. 중간 점검(공식 무리 안 BA 평균): 720 0.4674 → 1441 0.5269 → 2161 0.5170 → 2882 **0.5470**(dev 0.572). 마지막 1/4 오름 +0.030(잘리지 않아 미결 아님).
- head 단독(공식 행): GPT 0.4973 · Claude 0.6049 · GLM 0.54 (H17 n-gram M3 0.5547 · 0.6273 · 0.55보다 셋 다 낮음).
- 코드 일치: selfcheck W=0 Δ 0 OK, `--with_adk` K1 재현 Δ +0.0119 [+0.0037, +0.0204] 고침 97 / 망침 65 **OK**.
- 판정 입력(`logs/measure_a.log` 원문): `판정 입력 H22 g6(rt + GPU head, W 0.5): 묶음 — Δ +0.0041 [-0.0037, +0.0122] (2 SD 0.0086, f 0.0500), 고침 73 / 망침 62; 뒤섞음 Δ -0.0081; K1 대리 +0.0119 대비 -0.0078`
- 참고: g6 W0.25 +0.0056 · W1.0 −0.0004, g3 W0.5 +0.0041 · W0.25 +0.0044, 작은 묶음 m2 · 3 · 6 +0.0026 ~ +0.0048, **rt + GPU + adk 셋 +0.0081**(K1 +0.0119보다 낮음).

## 카드 b — a 가중치에서 B0 fold마다 train 행으로 이어 학습 (design 3660ef1 · f0e3a47 · 8df1bf7)
- fold마다 1,439 ~ 1,440행 × 2 epoch(106 ~ 108 step), 무리 안 BA(fold k 공식 행) 전 → 후: f0 0.5644 → 0.5589, f1 0.5416 → 0.5324, f2 0.5311 → 0.5378, f3 0.5633 → 0.5600, f4 0.5344 → 0.5578. OOF 전체 0.5494(a 0.5474와 같은 급).
- 판정 입력(`logs/measure_b.log` 원문): `판정 입력 H22 g6(rt + GPU head, W 0.5): 묶음 — Δ +0.0015 [-0.0067, +0.0093] (2 SD 0.0088, f 0.0519), 고침 72 / 망침 68; 뒤섞음 Δ -0.0085; K1 대리 +0.0119 대비 -0.0104`
- 문턱 max(Δ_a + 0.003, +0.0149) = +0.0149에 못 미침. train 행 이어 학습이 adisak ↔ train 차이를 메우지 못함.

## 앙상블 참고 — H22 large + a base, 무리마다 log-softmax 평균 (`ens_logits.py`)
- head 단독: GPT 0.4987 · Claude 0.5876 · GLM 0.5433. g6 Δ **+0.0045** [−0.0041, +0.0127], 고침 71 / 망침 59(`logs/measure_ens.log`). g3 W0.5 +0.0067 [+0.0004, +0.0126].
- 미리 적은 기준(PASS ∧ Δ_ens − max(단독) ≥ +0.003): PASS 아님 → **평균 이득 없음**. (H22 large 단독 Δ는 H22 세션 판정을 따름; 공식 무리 안 BA는 large 0.5207 < base 0.547.)

## 삭제함
- 서버 `out/v21/H24/a/enc/final_bf16.safetensors`(352MB, PASS 아님 → design대로 지움). VM 쪽은 세션 종료로 지움. 남김: train_logits · dev_logits · curve · meta · 로그(`out/v21/H24/{a,b,ens}`).

## 카드 R2-03 — ModernBERT-base 2단 SupCon + 공식 train k-NN (design 1e0cb04, 고침 0899bde)
- 세션 `ntl-v21h24c` 05:22:07 ~ 05:57:03(35분). 첫 띄움 smoke OOM(8묶음 ≈ 96글 × 320, 14.3GB) → grad ckpt · 6묶음으로 다시(05:25:41). 05:31 둘째 T4(`ntl-v21h24d`) 동시 요청 거절 원문: `[colab] Allocation refused (precondition failed). This can mean too many active sessions, or a temporary usage or capacity limit for the requested runtime. Run `colab stop` to free up a session, wait and retry, or try a different accelerator.`
- base sha256 `340ac08b…23a9`. T4 1.9 s/step(grad ckpt, FA 없음) → 시간 맞춤 2,877 → **785 step(0.27 of 2 epoch)**.
- 점검(공식 무리 안 k-NN BA 평균 / dev): 학습 전 0.3581 / 0.2899 → 196 0.3936 / 0.3254 → 392 0.3826 / 0.3475 → 588 0.4154 / 0.3569 → 785 **0.4155** / 0.3693. 마지막 1/4 오름 +0.0001(< 0.02 → 미결 아님).
- head 단독(공식 행, B0 교차 k-NN): GPT 0.2973 · Claude 0.3791 · GLM 0.5733 → 평균 0.4166 < 문턱 0.58.
- 판정 입력(`logs/measure_r203.log` 원문): `판정 입력 H22 g6(rt + GPU head, W 0.5): 묶음 — Δ +0.0030 [-0.0048, +0.0107] (2 SD 0.0079, f 0.0422), 고침 61 / 망침 53; 뒤섞음 Δ -0.0078; K1 대리 +0.0119 대비 -0.0089`
- 대조(학습 전 ModernBERT 임베딩 k-NN, 참고): g6 Δ +0.0015 [−0.0048, +0.0085], head 0.3581 — 학습으로 head +0.058 올랐지만 Δ는 잡음 안.
- 조사 카드 문턱(g3 Δ ≥ max(+0.005, 2 SD) ∧ 아래 끝 > 0): g3 W0.5 +0.0007 [−0.0048, +0.0063] → 못 미침.
- **판정 제안: 묶음**(Δ > 0이지만 PASS 셋 모두 못 미침). k-NN head가 n-gram(0.577)보다 훨씬 약함 — T4 1h(0.27 epoch)로는 SupCon 임베딩이 문체 무리 안 구분을 못 배움. 더 긴 학습(PC · 여러 시간)은 이 줄 밖.

## 카드 R2-04 — Qwen3-4B-Base LoRA SPO(같은 prompt 3.7 ↔ 3.8 쌍) + Style-CPC (design 30f3e64)
- 세션 `ntl-v21h24d` 05:57:19 ~ 06:15:44(18.4분). base safetensors sha256 `4c807e25…1241` · `f4707585…7826` · `c7b1aa8f…9b27826`(VM `run_r204.log`).
- 학습: 시간 맞춤이 20 step 시점 2.66 s/step(첫 step들의 적재 지연 포함)으로 재어 1,500 → **688쌍**으로 줄임; 실제는 1.0 s/step이라 deadline 23분 전에 끝남(예산을 다 안 씀 — 시간 맞춤 잰 시점의 흠, 결과 뒤 고치지 않음).
- 점검(dev 120쌍 정답률 / 여유): 0 0.0 / 0 → 172 0.575 / 0.0048 → 344 0.650 / 0.0254 → 516 0.650 / 0.0326 → 688 **0.675** / 0.0340.
- 읽기 335행(정답 3.7 · 3.8 300 + A 답 3.7 · 3.8), ok 335.
- 판정 입력(`logs/judge_r204.log` 원문): `판정 입력 R2-04: 묶음 — fold 0 Δ +0.0037 [-0.0037, +0.0111] (2 SD 0.0074), 고침 3 / 망침 1; head 단독 3.7↔3.8 BA 0.5933 (문턱 0.78) vs A 0.6333; 바뀜 6.9% 적용 True; 참고 5 fold Δ -0.0019 [-0.0048, +0.0011]`
- fold 0 읽은 58행 중 4행 바뀜(C 0.03), 5 fold 교차 고침 5 / 망침 10.
- **판정 제안: 묶음**(fold 0 Δ > 0이지만 2 SD · BA 0.78 · 고침 1.5배 못 미침; 5 fold는 −0.0019). head 단독 0.593 < A 0.633 — 쌍(같은 prompt) 정답률 0.675도 글 하나만 볼 때는 거의 안 남음. 더 긴 SPO(1,500쌍 전부)로도 0.78은 멀어 보임(추정) → 다시 돌리지 않음.

## 세션 장부 (12-13)
| 세션 | 시간 | 카드 |
|---|---|---|
| ntl-v21h24a | 04:14:19 ~ 04:41:46 (27.5분) | a |
| ntl-v21h24b | 04:42:05 ~ 04:50:15 (8.2분) | b |
| ntl-v21h24c | 05:22:07 ~ 05:57:03 (34.9분) | R2-03 |
| (거절) ntl-v21h24d 05:31:29 | 동시 둘째 T4 'Allocation refused (precondition failed)' | — |
| ntl-v21h24d | 05:57:19 ~ 06:15:44 (18.4분) | R2-04 |
합 **89분 ≈ 1.5h / 8h**, 모두 무료 T4, 유료 단위 · A100 · L4 요청 0. [?] · pgv4-* 세션은 없었고 건드리지 않음.

## 삭제함 (덧붙임)
- 없음(서버 산출 r203 임베딩 · r204 특징 < 20MB 남김; VM은 세션 종료로 지움).

## 카드 H40bi — H40 R2B-05 BiScope 특징 T4판 (design b17d2a3)
- 세션 `ntl-v21h24e` 06:52:56 ~ 07:11:43(18.8분). Qwen3-8B-Base NF4 fp16(bitsandbytes 0.51.0 설치), safetensors sha256 `9983f1b9…` · `9aa12339…` · `c7dd5a19…` · `ad8b7087…` · `fbf24915…`(`out/v21/H24/h40bi/run_h40bi.log`).
- smoke 16행 유한 True(16 × 22). 본판 2,699행 **418 s**(최대 메모리 7.5 GiB 근처), `bi_qwen3_8b_train.npz` md5 `509d8a028747da5e15e69f5b2ed257a4`.
- H40 `judge_bi.py`(06:51 판, 결과 전 문턱)를 읽기 전용으로(OUT만 `out/v21/H24/h40bi/judge`로 돌림) 돌린 판정 입력(`logs/judge_h40bi.log` 원문): `판정 입력: R2B-05 BiScope 기각 — B−ctrl Δ -0.0133 [-0.0248, -0.0019] 2SD 0.0127 고침 128 / 망침 164; B−F -0.0059; 섞음−F -0.0060; F(H10 재현) -0.0074; Bo -0.0067`
- 판정은 H40 몫(특징 파일 경로를 S1 · H40에 알림). 참고 판정 = **기각**.

## 카드 R2-03 PC판 — 같은 코드, 2 epoch 전부 (design 8e39faa)
- PC 3060: GPU 빔 06:14:09 → 학습 06:15:56 ~ 07:24:36(70분, 1.41 s/step, 2,877 / 2,877 step, 잘림 없음), df 69 % 그대로, ModernBERT-base sha256 같음.
- 점검(공식 무리 안 k-NN BA 평균 / dev): 0 0.3588 / 0.2883 → 719 0.3852 / 0.3623 → 1438 0.4239 / 0.3972 → 2157 0.4421 / 0.4490 → 2877 **0.4546** / 0.4729(마지막 1/4 +0.0125).
- head 단독(서버 knn_head): GPT 0.3987 · Claude 0.4551 · GLM 0.51 → 0.4546 < 0.58.
- 판정 입력(`logs/measure_r203pc.log` 원문): `판정 입력 H22 g6(rt + GPU head, W 0.5): 묶음 — Δ +0.0007 [-0.0059, +0.0074] (2 SD 0.0076, f 0.0393), 고침 54 / 망침 52; 뒤섞음 Δ -0.0044; K1 대리 +0.0119 대비 -0.0112`
- **판정 제안: 묶음.** 예산을 3.7배(785 → 2,877 step) 늘려 head는 0.4155 → 0.4546으로 올랐지만 대리 Δ는 +0.0030 → +0.0007로 오히려 내려감 — 대조 임베딩 k-NN은 rt head 위에 더할 신호가 거의 없음. 
- 삭제 요청: PC `/home/linux/jw/models/ModernBERT-base`(0.6GB)는 seed 2 · 평균 판정 뒤 지움(W팀장 규칙상 S1이 ssh로; 임베딩 · 로그는 남김).

## 카드 R2-03 seed 2 — 세션 소멸 (design f90aa92)
- `ntl-v21h24f` 07:20:52 READY → 업로드 중 `RuntimeError: Connection was lost.` 두 번 → 07:28:10 띄움 → 07:40:2x `colab exec`에 `Session 'ntl-v21h24f' appears to be lost (404/401). Cleaning up.` 결과 없음(약 20분). 다시 안 함(R2-03 Colab · PC 두 판 다 묶음, 평균 이득 기대 ≈ 0).

## 카드 ATLAS 8B P0 — 관문 FAIL, 멈춤 (design 292c4ca)
- `ntl-v21h24g` 07:40:34 ~ 07:5x. Qwen3-8B-Base int8 적재 98 s, 16행 관문 0.26 s/통과.
- 관문 원문(`logs/run_atlas8_g.log`): `GATE FAIL gpt raw 0.1567 centered 0.1305 claude raw 0.0598 centered 0.0517 → 멈춤`. 본판 0행.
- 진단(결과 뒤, 판정 안 바꿈): source 순서는 맞음(Claude 항등 순열이 최소, GPT 순열 바꿔도 0.113). 차이는 int8 잡음 — source별 차 표준편차 0.015 ~ 0.045, 중심화 상관 GPT 0.869 · Claude 0.946, 행 argmax 일치 0.875 · 0.75. source 사이 차가 0.1 안팎이라 int8 잡음이 신호와 같은 급.
- T4 1장 fp16은 못 올림: Qwen3-8B 16.4GB(임베딩 CPU여도 15.2GB) + source LoRA b(fp32, 약 0.7GB) > T4 14.7GiB. → **Colab 무료 T4 1장으로는 이 카드를 할 수 없음**. H34 설계대로 Kaggle 2×T4 fp16(split) 몫.
- 판정 제안: **관문 FAIL(미결 — 장비 부족)**, ATLAS 자체의 기각 아님.

## 카드 ATLAS 8B P0 fp16 판 — **PASS** (design 7824c6a · fa 러너 고침 · PC d3de147)
- Colab `ntl-v21h24h` 07:52:28 ~ 08:42:18(≈ 50분). 첫 두 시도는 내 실수: (1) `/content/up` 없어 가중치 업로드가 조용히 빠짐 → `FileNotFoundError: atl8_stage1.safetensors`, (2) 러너에 `--emb_cpu` 빠짐 → `torch.OutOfMemoryError … 14.56 GiB`. 고쳐 08:05:27 다시 띄움.
- 관문(로그 원문): Colab `GATE PASS gpt raw 0.0042 centered 0.0035 claude raw 0.0023 centered 0.0026`, PC(3060, 층 두 묶음 번갈아) `GATE PASS gpt raw 0.0034 centered 0.0027 claude raw 0.0022 centered 0.0022`.
- 본판: Colab `claude_a.npy: 1121/1121 rows | 10575 passes, 0.196 s a pass | 36.0 min`(GPT 962 · Claude 1,121 다). PC(08:15 ~, S1 띄움) Claude 1,121 · GPT 256행, 0.19 ~ 0.21 s/통과, peak 8.27GiB. 합침(`logs/merge_atlas.log`): 겹친 행 중심화 max|colab − pc| GPT 0.0028 · Claude 0.0034 → 평균.
- 판정(`logs/judge_atlas.log` 원문): `판정 입력 ATLAS 8B P0: PASS — Δ +0.0089 [+0.0023, +0.0152] (2 SD 0.0065), 고침 50 / 망침 26; Claude 고침 17 / 망침 3; GPT만 Δ +0.0063; w GPT [0.9, 1.2, 1.4, 1.0, 1.0] · Claude [0.4, 0.3, 0.3, 0.7, 0.3]; 바탕 B+q38r4 0.7309 → 0.7398`. Colab 값만으로도 같은 줄(`logs/judge_atlas_colabonly.log`).
- 문턱 대조: Δ +0.0089 ≥ max(+0.006, 2 SD 0.0065) ✓, 95 % 아래 +0.0023 > 0 ✓, Claude 고침 17 > 1.5 × 3 ✓ → **PASS**(proxy, B0 nested). H34 추정(+0.004 ~ +0.006)보다 큼.
- 14B 시간 보고: T4 1장은 fp16 ≈ 28GB라 불가(int8은 8B에서 관문 FAIL). PC는 RAM 23GB < 14B fp16 29.5GB라 두 묶음 번갈아도 RAM에 못 둠(묶음을 디스크에서 다시 읽는 판이면 가능, 교체마다 ≈ 15GB 읽기). Kaggle 2×T4 fp16 split(원본 그대로)이 맞는 자리 — 내 승인 밖.
- 다음 갈래(S1 결정): 시험 행 점수(test 같은 방식, 8B Colab 1 ~ 2 세션 또는 PC) → 제출 후보 B + q38r4 + ATLAS. 산출 out/v21/H24/atlas/merged/{gpt,claude}.npy(train 행 고른 것만, rows_*.npy 순서).

## ATLAS 8B 몫 곡선 — top-k 안 일부(측정, design 4c3075c)
- `logs/curve_atlas_inner.log` 원문(원래 top-k 행 중 낮은 확신 q % 만 점수):
```
inner q 0.1 rows GPT 97 Claude 113 (1050 통과) Δ +0.0037 [-0.0011, +0.0089] 2SD 0.0054 고침 32 / 망침 22
inner q 0.2 rows GPT 193 Claude 225 (2090 통과) Δ +0.0052 [-0.0014, +0.0119] 2SD 0.0065 고침 45 / 망침 31
inner q 0.3 rows GPT 289 Claude 337 (3130 통과) Δ +0.0067 [-0.0004, +0.0138] 2SD 0.0071 고침 55 / 망침 37
inner q 0.4 rows GPT 385 Claude 449 (4170 통과) Δ +0.0067 [+0.0008, +0.0131] 2SD 0.0065 고침 48 / 망침 30
inner q 0.5 rows GPT 481 Claude 561 (5210 통과) Δ +0.0037 [-0.0022, +0.0097] 2SD 0.0068 고침 47 / 망침 37
inner q 0.6 rows GPT 578 Claude 673 (6255 통과) Δ +0.0089 [+0.0018, +0.0159] 2SD 0.0071 고침 58 / 망침 34
inner q 0.7 rows GPT 674 Claude 785 (7295 통과) Δ +0.0067 [+0.0000, +0.0133] 2SD 0.0068 고침 51 / 망침 33
inner q 0.8 rows GPT 770 Claude 897 (8335 통과) Δ +0.0078 [+0.0012, +0.0141] 2SD 0.0066 고침 50 / 망침 29
inner q 0.9 rows GPT 866 Claude 1009 (9375 통과) Δ +0.0071 [+0.0004, +0.0137] 2SD 0.0068 고침 52 / 망침 33
inner q 1.0 rows GPT 962 Claude 1121 (10415 통과) Δ +0.0089 [+0.0023, +0.0152] 2SD 0.0065 고침 50 / 망침 26
```
- 읽기: 10 ~ 20 %(1 ~ 2k 통과)는 +0.004 ~ +0.005(구간 0 걸침), 40 % 부터 아래 > 0, 60 % 이상 +0.007 ~ +0.009 평탄. 비례 시간(T4 1장 fp16 0.19 s/통과): 100 % ≈ 33분, 60 % ≈ 20분. 시험 행은 행 수 비례(H49가 test 행 수로 환산).

## 카드 ATLAS 8B Gemini source P0 — **FAIL** (design 56fab1c)
- `ntl-v21h24i` 08:44:30 ~ 09:03:50(≈ 19분). 관문 `GATE PASS gpt raw 0.0042 centered 0.0035 claude raw 0.0023 centered 0.0026`(적재 확인), `gemini_a.npy: 609/609 rows | 2596 passes, 0.171 s a pass | 9.0 min`.
- 판정(`logs/judge_atlas_gem.log` 원문): `판정 입력 ATLAS 8B Gemini: FAIL — Δ -0.0011 [-0.0041, +0.0019] (2 SD 0.0032), 고침 8 / 망침 11; Gemini 고침 8 / 망침 10; w [1.5, 1.1, 0.0, 2.0, 2.0]; 바탕 0.7398 → 0.7387`.
- 원작자가 Gemini에 14B 특징만 쓴 것과 맞음. H49 제출 갈래엔 8B Gemini 넣지 않음.

## 카드 ATLAS 8B GLM · Kimi · Qwen source P0 — **FAIL** (design 82c73d0)
- `ntl-v21h24j` 09:04:49 ~ 09:33:05(≈ 28분; HF 받기 느려 ≈ 12분). 관문 같은 줄 PASS, `oth scored 992 / 992`, 0.185 s/통과.
- 판정(`logs/judge_atlas_oth.log` 원문): `판정 입력 ATLAS 8B GLM·Kimi·Qwen: FAIL — Δ -0.0037 [-0.0078, +0.0000] (2 SD 0.0044), 고침 13 / 망침 23; Gemini 고침 13 / 망침 1; w [0.2, 1.4, 1.6, 0.2, 0.2]; 바탕 0.7398 → 0.7361` ('Gemini 고침'은 이 가족 고침).
- 읽기(결과 뒤): 이 가족 안에선 13 / 1로 고치지만, 다른 가족 정답 행을 이 넷 쪽으로 끌어 망침 22. H49엔 넣지 않음.
- 참고(결과 뒤 고른 꼴이라 판정 아님, `logs/ref_within_family.log`): 바탕 top-2가 **둘 다** 그 가족인 행만 — Gemini 591행 Δ +0.0000 [−0.0026, +0.0026] 6/6, GLM · Kimi · Qwen 134행 Δ −0.0004 0/1. 가족 안으로 좁혀도 이득 없음 → ATLAS 8B는 GPT · Claude만.

## ATLAS 8B 몫 곡선 — 넓힌 판(top-k 밖 포함, PC run_pc_atlas8w 08:57 ~ 09:51, 관문 PASS 중심화 0.0027 · 0.0022)
- `logs/curve_atlas_wide.log` 원문(가족별 모든 2,699행을 바탕 낮은 확신 순으로 q % 까지):
```
wide q 0.1 rows GPT 270 Claude 270 (2700 통과) Δ +0.0022 [-0.0026, +0.0074] 2SD 0.0052 고침 28 / 망침 22
wide q 0.2 rows GPT 540 Claude 540 (5400 통과) Δ +0.0011 [-0.0052, +0.0070] 2SD 0.0065 고침 40 / 망침 37
wide q 0.3 rows GPT 810 Claude 810 (8100 통과) Δ +0.0078 [+0.0004, +0.0152] 2SD 0.0072 고침 58 / 망침 37
wide q 0.4 rows GPT 1080 Claude 1080 (10800 통과) Δ +0.0071 [+0.0004, +0.0134] 2SD 0.0066 고침 49 / 망침 30
wide q 0.5 rows GPT 1350 Claude 1350 (13500 통과) Δ +0.0059 [-0.0011, +0.0130] 2SD 0.0070 고침 53 / 망침 37
wide q 0.6 rows GPT 1620 Claude 1620 (16200 통과) Δ +0.0056 [-0.0018, +0.0127] 2SD 0.0077 고침 62 / 망침 47
wide q 0.7 rows GPT 1890 Claude 1890 (18900 통과) Δ +0.0071 [+0.0004, +0.0137] 2SD 0.0070 고침 54 / 망침 35
wide q 0.8 rows GPT 2160 Claude 2160 (21600 통과) Δ +0.0052 [-0.0015, +0.0119] 2SD 0.0073 고침 56 / 망침 42
wide q 0.9 rows GPT 2430 Claude 2430 (24300 통과) Δ +0.0052 [-0.0015, +0.0119] 2SD 0.0071 고침 53 / 망침 39
wide q 1.0 rows GPT 2699 Claude 2699 (26990 통과) Δ +0.0085 [+0.0022, +0.0148] 2SD 0.0066 고침 51 / 망침 28
```
- 읽기: 모든 행(26,990 통과) +0.0085로 top-k만(10,415 통과) +0.0089와 같음, 중간 q는 +0.001 ~ +0.008로 들쭉날쭉 → **top-k 고르기가 시간 대비 낫다**, H49는 top-k 그대로(시간 가드는 top-k 안 낮은 확신 순 자르기 = 위 inner 곡선). curve_atlas.py에 LR 클래스 빠진 fold 대비 열 채우기 추가(작은 q wide에서 한 fold에 라벨 4개뿐이던 오류; judge_atlas.py는 안 건드림).

## 카드 H37t: H37 q38r T4 1장 s/행 실측 — 끝 (design 38949b4)
- `ntl-v21h24k` 09:35:33 ~ 10:00:21(≈ 25분). `GPU 0: Tesla T4`, `env 2.14.1+cu130 5.24.1 bnb 0.51.0`. 받기 + sha256 384 s(7 샤드 일치), 토막 160 s(part 0 8.83 GB · part 1 6.28 GB), p0 10분.
- 로그 원문(`logs/h37t_run.log`): `RCP PASS R im_end_248046 1.0 P 0.9688 C PASS 1.0` · `T s1(full) s/row 0.9274 off 0.7607 ratio 1.219 parts load s [295.4, 294.2] peak GiB [8.95, 8.43] est 1000 rows s 1527.4`.
- → S1에 s₁ 0.9274(`make_h37.py --s-row`). est 1000행 1527.4 s ≤ 1,584(H37 덧붙임 3 환산, 판정은 H37 · S1 몫). 원본 `logs/h37t_p0_t4.json`.

## 카드 R2C-03 ATLAS 8B Claude 이어 학습(H46 글, MLE) — **FAIL** (design d06b468)
- `ntl-v21h24l` 10:04:47 ~ 10:51:12(≈ 46분). 관문(학습 전) `GATE PASS gpt raw 0.0042 centered 0.0035 claude raw 0.0023 centered 0.0026`. 학습 778 step · 1,556글(0.16 회), loss 2.1664 → 2.0153, peak 13.86 GiB, 1.46 s/step. **dev 5-way 0.840 → 0.680**(떨어짐). Claude 1,121행 다 점수.
- 판정(`logs/judge_r2c03.log` 원문): `판정 입력 R2C-03 ATLAS Claude 이어 학습: FAIL — Δ -0.0015 [-0.0033, +0.0000] (2 SD 0.0018), 고침 1 / 망침 5; Claude 고침 1 / 망침 0; w [0.0, 0.0, 0.0, 0.5, 0.5]; 바탕 0.7398 → 0.7384 | 참고 바꿔 끼우기 Δ +0.0015 [-0.0019, +0.0048] Claude 10 / 4`.
- 읽기: source별 MLE는 다섯 source를 공통 'Claude 공식 문체'로 함께 끌어 source 사이 차(퓨전 특징)를 흐림 → 더해도 원래 점수 복제(selftest −0.0018)와 같은 급. PC MLE짝은 S1이 멈춤(10:3x). 판별 목적판 R2C-03d(PC, design 3474cb1)는 S1 띄움 대기.

## 카드 R2C-03d PC 판별 목적판 — **FAIL** (design 3474cb1)
- PC 10:37 ~ 11:33(S1 띄움). 관문 PASS(중심화 GPT 0.0027 · Claude 0.0022). A 캐시 1,000글 × 5 source 5.84 GiB, 학습 1,250 step(글 1,250), **loss 0.8553 → 0.9189(안 내려감)**, **dev 0.840 → 0.740**.
- 판정(`logs/judge_r2c03d.log` 원문): `판정 입력 R2C-03 ATLAS Claude 이어 학습: FAIL — Δ -0.0018 [-0.0037, +0.0000] (2 SD 0.0020), 고침 1 / 망침 6; Claude 고침 1 / 망침 1; w [0.0, 0.0, 0.1, 0.4, 0.1]; 바탕 0.7398 → 0.738 | 참고 바꿔 끼우기 Δ -0.0015 [-0.0045, +0.0015] Claude 1 / 9`.
- R2C-03 갈래(MLE · 판별 둘 다) 닫음 제안: H46 공식 글로 atl8 Claude source를 고치면 dev도 판정도 나빠짐. 전 층 Colab판은 안 지음.

## H54 K2 대신 띄움 · 판정 — FAIL (세션 m 11:03:58 ~ 11:30:30, 결과는 analysis_v21/H54_cqerr/result.md)

## 카드 H55g (glm9v3 OOF Colab) — 못 띄움, PC로 넘어감 (design 924a48a)
- `colab new -s ntl-v21h24n --gpu T4` 11:35:53 ~ 12:09:21 아홉 번 모두 원문 `ColabRequestError: Failed to issue request POST https://colab.research.google.com/tun/m/assign?…&variant=GPU&accelerator=T4: Service Unavailable`(logs: out/v21/H24/logs/sessions.log). 세션 생긴 적 없음.
- S1 12:1x: glm9v3는 PC(run_pc55.sh glm9v3)로 띄움, Colab 재시도 멈춤 · 쉼. 판정은 결과 오면 S1 또는 H24(judge.py · measure_h55.py glm9v3).

## 카드 H89 relay (Llama-3.2-3B NF4 LoRA, 요청 7f58938 · design 7092fbe) — Colab 몫 끝
- 12-14 05:10 `ntl-v21h24p` 받음 → `relay_h89.py` 띄움. 08:15:35 `== H89 RELAY LOST chunk 4 (server state = last pulled ckpt) session minutes this relay 185.3, all sessions 185.3`(VM 404, 마지막 ckpt 08:09 s1 step 10630/11025).
- H89 08:1x: PC가 서버 ckpt에서 이어 받음 → Colab relay 다시 안 띄움(곧바로 시도한 새 세션 요청은 받기 전에 멈춤, 세션 0 · relay 프로세스 0 확인). Colab은 다른 카드 대기, 30분마다 다시 시도.

## 줄 멈춤 (12-14 10:3x, S1 · 사용자 결정 '의미없을거 같으면 하지마')
- E×p ≥ +0.001 Colab 카드 없음 → 30분 다시 시도 멈춤. 마지막 시도 10:11 Service Unavailable. Colab 세션 0, relay · probe 프로세스 0 확인.
- 12-13 ~ 12-14 합: 세션 13개(12-13, ≈ 5.6h) + 04:40(3분, 카드 없음) + 05:10 ~ 08:15(H89 relay 185분, LOST → PC). 판정: ATLAS GPT·Claude PASS(+0.0089), Gemini · GLM·Kimi·Qwen · R2C-03 · R2C-03d · H54 K2 FAIL, H37t 측정.
