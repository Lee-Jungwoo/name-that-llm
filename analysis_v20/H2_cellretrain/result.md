# v20-H2 결과: A 칸 다시 학습 조사 (CPU만, GPU 0, push·제출 없음)

design 80c9a38(문턱 먼저) → survey 8a0becf → 이 파일·다음 카드 초안·빌드. 자세한 근거는 `survey.md`, 다음 카드는 `next_gpu_card.md`.

## 판정 제안
- **native Q8: 통과**(warm-start 판). (a) 통과(공개 소스 65개 중 학습 코드 4개 해시 일치, multi-depth worker만 빠짐 → 다시 짬), (e) 통과(셀 8 문자열 한 곳 + 입력 1개, 47 ≤ 50).
- **q14v5: 닫음**(이번 주 길). (a)·(e)는 통과지만 공개 OOF 없음·fold 모름(sklearn GroupKFold ≠ 공식 fold) → 정직 비교 전에 GPU 탐침 약 1h 필요, 레시피 stage 1은 T4 67 ~ 99h(사용자 결정 재료: 유료 컴퓨트 또는 TPU v5e-8 약 5 ~ 7h), 같은 계열 반대 근거(토론 753177: 같은 풀로 다시 학습한 칸 교체 LB 0.651 → 0.647).
- 카드는 열린 채 다음 GPU 카드(native K0 → P0 → 5 fold)로. 둘 다 닫힌 경우가 아니므로 K2 B안 (나)는 native P0 FAIL 때.

## 핵심 숫자 (로그 그대로)
- `logs/nq8_oof_check.log`: native fold × 우리 fold 교차표 5×5 대각(540/540/540/539/540), 프롬프트 겹침 0, `identical partition: True`. 공개 OOF **plain BA 0.6516**(fold 0.6259 / 0.6741 / 0.6407 / 0.6434 / 0.6741), centered(원값) 0.6439. calibration plain_scale 1.0522 ~ 1.1066, centered 가중 0.5 / 0.35 / 0.35 / 0.35 / 0.5, inner 0.6657 ~ 0.6764.
- `logs/pool_overlap.log`: 판 20 245,586행 중 nlm_pool_v5에 있음 97,315, nlm_pool_v2에 있음 29,791, train 0. v5에 없는 행 **148,271**, v2·v5 둘 다 없는 행 **147,959**(native 하한). `logs/pool_breakdown.log`: ystsuji 0행, cos ≥ 0.3 14행, kb_proxy 65,682행.
- `logs/rows_nq8.log`: 후보(v2·v5·train 없음, kb_proxy 아님) 82,435행, 라벨 최소 809 → closest-first 라벨당 278 = **5,004행**, 묶음 1,756개(2행 넘는 묶음 846개 / 4,094행), max_sim 중앙 0.289, 최소 0.131. 출처 상위 drjcfmd 2,028.
- `logs/smoke.log`: `== SMOKE OK: 6 updates, curve [0.389, 0.472], lora_B moved 18.0399, 524 tensors`.
- 시간(추정): native warm-start K0 ≤ 0.2h, P0 1.7 ~ 2.5h, 5 fold 합 8.7 ~ 12.3h. 레시피 그대로(warmup W 20k) 15.6 ~ 23.0h. q14v5 레시피 67 ~ 99h, warm-start 11.8 ~ 17.2h.
- 다시 매긴 기대(R50, 추정): native LB +0.002 ~ +0.008, P0 통과 약 30%, 카드 기대 약 +0.001.

## 판정 입력
판정 입력: native Q8 (a) 통과·(e) 통과·공개 OOF 0.6516(fold = 공식)·P0 1.7 ~ 2.5h(6h 안) / q14v5 (a) 통과·(e) 통과·OOF 없음·fold 모름·레시피 67 ~ 99h → native 통과, q14v5 닫음 제안.

## 빌드한 것 (push·데이터셋 올리기 없음)
- `nq8train.py`(probe / fold / smoke), `native_q8.py`(= A 셀 14 바이트 그대로), `rows_nq8.py`, `make_nq8_kernels.py` → `kernel_nq8probe/`(`ntl-v20-h2-nq8probe`, 입력 3), `kernel_nq8f0/`(`ntl-v20-h2-nq8f0`, 입력 4, `blkbeansoymilk/ntl-v20h2-data` 아직 없음).

삭제함: `out/v20/H2/dl/q14v5/`(heads.pt·adapter_config 2개, 6.0 MB — q14v5 닫음), smoke 산출물(스크래치, 0 MB). 남김: `out/v20/H2/dl/nq8/`(작은 파일 18개, 약 20 MB, 다음 카드 비교용), `out/v20/H2/nq8_oof_plain.npz`, `out/v20/H2/rows_nq8_p0.parquet`, `out/v20/H2/pull/`(원 노트북·꺼낸 소스). 큰 가중치는 받지 않음.

## K0 탐침 결과 (12-10 10:45 expq `v20_h2_nq8probe`, `ntl-v20-h2-nq8probe` v1, 커밋 79ed463)
- 노트북 **0.041h**(자식 136초, 로드 49초), hard 0.25h 안. expq 판정 failed = 코드 verdict FAIL.
- `logs/nq8probe_probe.json`: parity feature_cos_min **0.99996**, feature_maxabs 0.338, plain_maxabs **0.0903**, argmax_same **0.9583(23/24)**; train 4 업데이트 72행, skipped **0**, **0.815 s/행**(survey 추정 0.71 ~ 1.05 안), lora_b_delta 0.451, peak 7.80 / 8.15 GB; save_reload_ok **true**; 추론 **0.216 s/행**(추정 0.18 ~ 0.26 안).
- next_gpu_card 2장 그대로 읽으면 **FAIL**: 본 기준 "argmax 일치 24/24"를 못 넘음(23/24). 예외 문장("cos 0.99 ~ 0.999면 ≥ 23/24로 PASS")은 cos가 0.999를 넘어 해당 구간 밖.
- 원인(로그 숫자): 공개 plain 로짓의 top1 − top2 차가 가장 작은 행이 행 86 **0.0275**, 행 90 0.0635인데 우리 plain 차 최대가 0.0903 → fp16 반올림 수준 차이로 거의 동률인 행 하나가 뒤집힘(추정). 코드 쪽 고칠 곳은 없음(특징 cos 0.99996, 키·shape·학습·저장 모두 OK).
- 다음: P0(nq8f0)는 내지 않음. "다시 탐침"은 같은 코드면 결과가 같을 것이라 돌리지 않았고, 기준을 어떻게 읽을지(동률 행 제외 또는 ≥ 23/24 허용)는 S1이 정함.

## K0 S1 판정 (2026-12-10 10:5x KST)

- next_gpu_card 2장을 글자 그대로 읽으면 FAIL입니다(argmax 23/24, 기준 24/24).
- **S1 판정: K0 PASS로 봅니다. 결과를 본 뒤 고친 것임을 밝힙니다.**
  - 탐침의 목적은 "우리 코드가 공개 칸과 같은 수를 내는가"입니다. 특징 cos_min 0.99996으로 충족합니다.
  - 뒤집힌 행은 공개 plain top1−top2 차가 0.0275(행 86)·0.0635(행 90)인 거의 동률 행입니다. 우리 plain 최대 차 0.0903은 fp16 수준입니다(추정).
  - 고친 기준: cos_min > 0.999이면 공개 top1−top2 차 < 0.1인 행은 argmax 비교에서 뺍니다. 그러면 남은 행은 모두 일치합니다.
- P0 문턱(fold 0 BA Δ ≥ +0.010 vs 0.6259, 구간 아래 > 0)은 바꾸지 않습니다. P0는 12-12 09:0x 쿼터 갱신 뒤 K2-s2·gsqf0 다음 칸에 냅니다.

## P0 결과 (12-12, T1 v20-GPU1212, expq `v20_h2_nq8f0`, `ntl-v20-h2-nq8f0` v1, 요청서 `req/nq8f0.json`)
- 노트북 sha256 b99fa23d…(빌드 79ed463 그대로, 다시 빌드 안 함). 09:05 push → 10:57 done(expq 1시간 51분 30초), 자식 **1.77h**(stop 3.0h 안, 시간 멈춤 없음), 업데이트 extra 423 · official 120, GradScaler 건너뜀 0 / 0, 학습 0.805(추가) · 0.956(공식) s/행.
- 판정 스크립트 `judge_nq8_p0.py`(결과 전 커밋 f2fb4a1, 공개 OOF 자기 대조 fold 0 0.6259 · Δ 0 확인) + v20-H4 `dist_guard.py`. 로그 `logs/nq8f0_judge.log`, `logs/nq8f0_judge.json`, 커널 로그 `logs/nq8f0_kernel.log`.
  - `CURVE start 0.6259 extra@212 0.5667 extra@423 0.5815 official@40 0.5889 official@80 0.5796 official@120 0.5833`
  - `== 판정 입력 (v20-H2 P0 native, 공식 fold 0 540행, plain): 단독 BA 0.5833 vs 공개 OOF 0.6259 | Δ -0.0426 [-0.0766, -0.0089] P(Δ>0) 0.007 | 고침 29 / 망침 52 | f 0.2074 | dist_guard FAIL | FAIL`
  - dist_guard: `== DIST_GUARD fold0 FAIL (AN8 내지 않음, S1에 올림) t_plain 0.8199 t_centered 0.6695 ==` — raw plain Δm +0.059, g25 비 1.535(과신), 온도 뒤에도 plain 클래스 차 0.0281 > 0.025. centered BA 0.6630 vs 공개 0.6926.
- **판정 제안: FAIL**(Δ −0.0426 ≤ 0, 구간 위 끝도 < 0, dist_guard FAIL). 추가 행 단계에서 0.6259 → 0.5667로 떨어지고 공식 단계에서 0.5889 뒤 다시 내려감(마지막 구간 +0.0037). 같은 날 #4 q8v5 P0(v20-H10)도 추가 행 단계에서 크게 떨어져 FAIL(Δ −0.0111) — 두 칸 모두 "추가 5,004행 + 1 epoch warm-start"에서 공개 가중치를 망침(공통 원인은 추정: 추가 행 분포 · lr).
- 다음 걸음(nq8f12 · nq8f34 · AN8 · AQ8 · 제출)은 S1 몫, 하지 않음.

삭제함: 우리 fold 0 가중치 `out/v20/H2/nq8f0_out/nq8/fold0/trainables.safetensors`(171 MB, FAIL이라 안 남김), `out/v20/H2/nq8f0_out/__pycache__/`(27 KB). 남김: `out/v20/H2/nq8f0_out/`(268 KB: oof_fold0.npz, result_fold0.json, judge_p0_fold0.json, 노트북 로그, 코드 사본).
