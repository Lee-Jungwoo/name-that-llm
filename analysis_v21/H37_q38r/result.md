# v21-H37 result: Av734q38 = Av734tp + q38r 늦은 칸(낮은 확신 25 % 행) — 관문 PASS(PC), 빌드 PASS, 제출 커밋은 T4×2 자리 날 때(S1)

design: `b9721e0`(결과 전) · 덧붙임 1 `782a401` · 2 `86a0a0e` · 3 `03bdaf5` · 4 `a9a72b5`(빌드 전).

**판정 입력**: q38r P0 관문 **R · C · P PASS**(PC 3060, greghavens = lightningv08 qwen38-27b-nf4 바이트, 두 토막). T(T4×2 시간)는 아직 안 잼(t41 Kaggle QUEUED) → K2 추정으로 빌드. Av734q38 빌드 · 점검 PASS(입력 49). 제출 커밋 · 제출은 S1(T4×2 자리 날 때).

## 1. R76 CPU 관문(앞 세션, `62b645b`)
- q38r__full.pt 815 열쇠 ↔ infer_lora5 Clf: 우리 `Q38R` = 그쪽 PEFT 길, max |dlp| 8.6e-6(`logs/test_q38r.log`, 작은 무작위 Qwen3.5 64층). 이번 고침 뒤 다시 돌림: `== TEST Q38R PASS ==`.

## 2. P0 관문 — PC 판(`out/v21/H37/pc/p0_pc.json`, run_pc37 `28a8a59`, S1 08:00 · 08:1x 띄움)
- 몸: greghavens/Qwen3.8-27B-bnb-4bit rev `26157380225e`(Apache-2.0), 샤드 7개 sha256 = HF lfs oid(`greghavens_shards.sha256`). 설정 = 번들 seq-cls config(fp16 compute). 두 토막(층 0~31 + embed 8.83 GB, 32~63 6.28 GB), 올리기 70.1 s · 65.9 s, 정점 8.87 · 8.43 GiB, 관문 전부 136.4 s.
- **R**(stage1, train 32행 = `sample(32, random_state=1)`, 공개 stage1 OOF 대조):
  - eos 248046 `<|im_end|>`: argmax 일치 **1.0**, 중앙 max|Δlp| 0.0398, 최대 0.0966, 정확도 0.5312 → 고름.
  - eos 248044 `<|endoftext|>`: 일치 0.9688, 중앙 0.7328, 최대 1.4781.
- **C**(check_l63_mean): **PASS**, best_cos 1.0, best_min_over_refs 0.9997. 맞는 칸은 **LoRA 끔 · train 앞 4행 · masked**: [1.0, 0.9998, 0.9997, 1.0] → 저자의 check 값은 베이스(LoRA 없음) 층 63 풀링이고, 이 베이스가 저자 것과 같음. stage1 · full 칸은 0.37 ~ 0.57.
- **P**(full, 같은 32행): 정확도 **0.9688**, 평균 최고 확률 0.8976.
- 토막 판 = 통째 판: CPU 시험 `logs/test_split.log` 15 PASS(작은 무작위 64층, |Δlp| 0.00e+00, 층 63 풀링 1.43e-06, 배치 1 = 4).
- 먼저 실패 한 번: 08:09 `== H37 PC FAIL: base shard sha256` — 제 sha 파일 칸 오류(이름 앞 공백). 받기(19 GB)는 끝나 있었고, 고친 뒤 다시 띄움.

## 3. T(시간) — 미측정, 추정으로 빌드
- t41(`ntl-v21-h37-q38r-t41` v1, machine_shape P100 → T4 1장, 번들 바이트 두 토막 + T 200행)은 07:51 push 뒤 이 글을 쓸 때까지 Kaggle **QUEUED**. 결과가 나오면 s₁을 기록하고 T 문턱(600 + 1,000 × s₁ ≤ 1,584 s)을 판정.
- 빌드 est: s/행 **0.86(K2 T4 27B NF4 상한, 추정)**, 올리기 **600 s(추정, 보수)**.
- **R43 덮개 장부(추정)**: V1은 8.8 − 1.825 = 6.975h까지 시작해야 함. Av734tp의 S10 끝 ≈ 6.7 − 0.167 = 6.533h → q38r 몫 0.442h. 25 % = 숨은 test 약 4,000행 중 1,000행(추정):

| s/행 | 올리기 | est_h(×1.1) | 가드 | 여유 | 들어가는 행(몫) |
|---|---|---|---|---|---|
| 0.645 | 300 s | 0.289 | 돎 | +0.153 | 1,778 (0.444) |
| 0.645 | 600 s | 0.380 | 돎 | +0.062 | 1,312 (0.328) |
| 0.75 | 300 s | 0.321 | 돎 | +0.121 | 1,529 (0.382) |
| 0.75 | 600 s | 0.413 | 돎 | +0.029 | 1,129 (0.282) |
| 0.86 | 300 s | 0.354 | 돎 | +0.088 | 1,333 (0.333) |
| **0.86** | **600 s** | **0.446** | **건너뜀** | **−0.004** | 984 (0.246) |

- **빌드에 넣은 값(0.86 · 600 s)은 표의 가장 보수 칸이라, 보통 노드에서 가드가 0.004h 차로 q38r을 건너뛰어 A와 같은 출력을 낼 수 있음(추정).** t41 s₁ ≤ 0.85거나 실제 올리기가 600 s보다 짧으면 돎. 그래서 **t41 s₁이 나오면 `make_h37.py --s-row <s₁> --s-row-src t41`로 다시 빌드(1분)한 뒤 제출 커밋하기를 권함.** 가드가 건너뛰어도 A 그대로라 위험은 제출 한 번 낭비뿐(LB = Av734tp).

## 4. 빌드(`kernel_Av734q38`, `logs/make_h37.log`, `build_h37.json`)
- 바탕 Av734tp(H15) sha `1a7a4139b77e`. 바뀐 셀 3 · 6 · 7(입력 점검 목록: trpre-ds → q38r-ds, 셀 3에 Q38R commit check), 새 셀 29(셀 28 OUT 점검 뒤, V1 앞). 셀 27 채점 길 그대로.
- 새 셀: FINAL_LOGITS 1 · 2위 차 작은 25 %, w_A 1.2, c_proxy 0.4119(R54 상한 0.6178, 넘으면 w 반으로 한 번), eos 248046, est s/행 0.86 · 올리기 600 s, 시간 가드 · deadline(V1 시작 시각 − 120 s) · 실패 시 A 그대로.
- 베이스(덧붙임 4): A에 붙은 lightningv08 `qwen38-27b-nf4`, language_model 키만 로컬로 바이트 복사(자리 없으면 symlink + visual · mtp · lm_head unexpected 허용). CPU 시험 `logs/test_stage.log` 7 PASS(두 길 모두 통째와 |Δlp| 0).
- 점검 PASS: CPU 셀 실행 4길(25 % 행만 · R54 · 시간 가드 · 판독기 실패), 셀 3 commit check(가짜 /kaggle/input + 실제 ds: full sha ok True, 샤드 7 크기 고정), 입력 **49**, expq.validate 0(둘).
- 데이터셋 `blkbeansoymilk/ntl-v21-h37-q38r-ds`(비공개) 판 5: q38r 파일 6 + reader · split + TRPRE 3 + `bundle_config.json`(설정만) + SOURCES.md.
- 요청서: `req/av734q38.json`(FAST_COMMIT, T4×2, S1이 넣음), `req/submit_av734q38.json`(`s1_decision: true`). **LB 문턱(결과 전): ≥ 0.736 채택 · > 0.734 v22 · 0.733 ~ 0.734 묶음 · ≤ 0.732 닫음.**

## 5. 덧붙임 결과
- **R3b-01** q27b_p2x(halley1812, 라이선스 표기 없음, 비공개 사용만) **FAIL**(`879cea5`): 단독 BA 0.6042, B 위 +0.0022 [−0.0059, +0.0093] (2SD 0.0073), B + q38r4 위 −0.0004 [−0.0037, +0.0030], 낮은 확신 25 % −0.0011.
- **R3b-03**: 베이스로 채택(덧붙임 4). 번들 대 greghavens 바이트 대조(B76)는 T4×2 P0 커널이 지워져 안 잼. LM 크기는 둘 다 15.11 GB(토막 합).
- **R3b-05** SALSA 어댑터: 이번 빌드 밖(낱 파일 받기 불가 1.74 GB, 정직 OOF 없음) → 별도 가설.

## 6. GPU · 자원
- Kaggle: T4×2 P0 시도 셋(p0 · p0b · p0b-2)은 모두 시작 전 취소 · 지움(2세션 한도 · QUEUED). t41 QUEUED. GPU 사용 0h(이 글 쓸 때).
- PC 3060: 관문 136 s(+ 받기 약 8분, 토막 만들기). PC에 greghavens 베이스 19 GB 남김(`/home/linux/jw/models/Qwen3.8-27B-bnb-4bit`, S1 결정), 토막은 스크립트가 지움, df 65 %.
- expq 메모: `kaggle kernels push`가 "Maximum batch GPU session count of 2 reached"에도 종료 코드 0이라 expq가 running으로 표시함(push 실패를 못 잡음).

## 삭제
- 서버: `out/v21/H37/dl/w/*.pt`(ds와 hardlink), `out/v21/H37/dl/halley`(0.4 MB), scratchpad(가짜 입력 · pcin · salsa · lv08cfg · tfpkg 368 MB). 남김: `out/v21/H37/ds`(75 MB, 판 갱신용), `out/v21/H37/pc`(결과), `out/v21/H37/dl/bundle/base`(설정 · 토크나이저, 시험용 13 MB), `out/v21/H34/dl/code`(H34 것).
