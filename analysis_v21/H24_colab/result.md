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
