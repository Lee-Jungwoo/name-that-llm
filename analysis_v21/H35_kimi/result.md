# v21-H35 result: Kimi-K3 INT3 층 스트림 우도 단계 — R76 PASS · R43 장부 끝, **Kaggle P0 미실행(미결: 주간 GPU 할당량)**

- 2026-12-13 05:2x ~ 07:4x KST. T1 task_6863b9eb70a3, dispatch ctx_9404120280c9. design **`ec0220b`**(결과 전) + 덧붙임 1 `d6ef211` · 2 `cc7dad2` · 외부 자료 줄 `98b50f2` · 3 `8044f5d`(모두 결과 전).
- 비교 기준 줄: v21 = Av734p20(`ntl-v20-h19-av734p20` v1, LB 0.734). P0 대리 바탕 = A_w(BA 0.6428), B안 합친 대리 바탕 = v21-H36 `p0_logits.npz`.
- 쓴 것: 서버 CPU 합 약 3분(`nice -n 10`, 1코어), 받기 73MB(코드 12MB · 저장소 머리 · 작은 파일 23MB · probe 1.2MB 등; 승인 2GB 안), Kaggle GPU **0h**(커널이 한 번도 돌지 않음), 제출 0.

## 1. 판정 제안: **미결(예산 · 자원)** — P0 신호는 아직 없습니다

- Kaggle 커널 `blkbeansoymilk/ntl-v21-h35-p0` **v1이 07:08부터 QUEUED**입니다. 첫 push(expq `v21_h35_p0`, 07:04)는 "Maximum batch GPU session count of 2 reached"로 거부됐습니다(kaggle CLI 종료 코드가 0이라 expq가 running으로 적어 제가 취소함). S1이 H30 · H31 QUEUED 커널을 지우고 같은 요청서를 `v21_h35_p0-2`로 다시 넣었습니다. S1 판단(07:2x): 04:55부터 GPU 커널이 하나도 돌지 않았고 CPU probe는 1분 만에 돎 → **주간 GPU 할당량 소진(다음 갱신 12-19 09:00 KST 추정)**. 커널은 지우지 않고 둡니다.
- 판정 문턱은 design 6장 · 9.2장 그대로입니다(결과 전 고정): 신호 PASS = F1 kimi AUC ≥ 0.90 ∧ nested 18-way Δ ≥ +0.005, FAIL = Δ ≤ 0 ∨ AUC < 0.80; 장부 관문 = kimi_stage ≤ 2,400 s ∧ 읽은 행 ≥ 95 %; B안 PASS_B = int4_at_c + Kimi Δ ≥ max(H36 단독, H35 단독) + 2SD ∧ 아래 > 0.
- 다시 열 때: 커널이 돌면 `.venv/bin/kaggle kernels output blkbeansoymilk/ntl-v21-h35-p0 -p out/v21/H35/kernel_out_p0` → `.venv/bin/python analysis_v21/H35_kimi/judge_h35.py out/v21/H35/kernel_out_p0/h35 out/v21/H35/judge`. expq `v21_h35_p0-2`는 timeout_h 2.0이라 09:08쯤 failed로 적히지만 커널은 Kaggle에 남습니다.

## 2. 끝낸 것 (숫자는 로그 그대로)

### 2.1 R76 — 저장소 머리 ↔ `kimi_reader.py` (`logs/r76_check.log`): **PASS**
- 94조각 모두(p0 14 · p1–p6 13 · p7 2), 색인 열쇠 3,180 = 머리 열쇠 3,180, dtype F32 506 · BF16 2,122 · **I32 368** · F16 184(모두 로더 DT 안), config 열쇠 모두, 이름 34개 모두, INT3 6텐서 92/92 MoE층 꼴 맞음, 특수 토큰 6개 id 같음, 텐서 1.189 TB(1,800 s 패스 = 660 MB/s).
- 첫 실행은 A5 FAIL(`g_a_proj` · `g_b_proj` 없음)이었습니다. 이 둘은 `use_full_rank_gate` False일 때만 읽히고 이 config는 True라 `g_proj`를 읽습니다 → 코드 일치 고침(R55, `logs/r76_check_run1.log` 남김).

### 2.2 v19-H4(닫음)와 다른 점 — design 3장 표
- 가중치 Q1 GGUF 466 GB → INT3 safetensors 1.189 TB, 로더 llama.cpp 빌드 → 순수 PyTorch(빌드 0), 시간 글당 10.8 s + 1,594 s(0글) → 한 패스 1,800 ~ 2,400 s에 약 900글, user prefix 없음 → Kimi 채팅 틀, 기준 Qwen3-8B → GLM-5.3 int4, 입력 51 → (빌드 때) 57 ~ 64.

### 2.3 R43 장부 (`logs/ledger.log`)
- **A 혼자 위: 모든 판이 V1 덮개 20 % 아래.** V1이 20 %를 지키며 낼 수 있는 시간 0.274h = **985 s < Kimi 한 패스 1,800 s**. Kimi 전체 + GLM 기준 따로 0.049 ~ 0.085(−0.024 ~ −0.035), GLM 기준 없음 0.117 ~ 0.135, L69 probe만 0.177(−0.006).
- **B안(H36 GLM INT4 V1, 남는 1,930 s)**: B1 Kimi + GLM 기준은 후보 ≤ 440글 · 패스 1,800 s일 때만 덮개 0.235. B2 probe만 0.327, B3 Kimi만 0.246 ~ 0.284.
- **+③ Flash INT4(남는 5,165 ~ 5,365 s)**: Kimi 모든 판 덮개 0.327 유지(패스 2,400 s여도).
- **B안 최종 꼴 "GLM+Flash INT4 + Kimi + q38r"(V1 0.60h 가정, 남는 5,400 s)**: 패스 1,800 s면 후보 440 · 811글 모두 0.327, 2,400 s면 0.327 · 0.267. 안 되는 것은 "GLM 둘째 패스 + 811글 + 느린 패스 + q38r"(0.181) 하나. 입력 약 60 ~ 64 → 죽은 입력 ≥ 10 ~ 14개를 빼야 합니다.
- ④ Moonlight-16B-A3B 기준(M, 후보만)은 H36만으로도 패스 1,800 s에서 0.209 ~ 0.254.
- 장부의 시간 값은 공개 설정 · 카드 추정이며 우리 노드 실측이 아닙니다. Kimi 한 패스 실측이 이 P0의 장부 관문입니다.

### 2.4 판정 도구 (`judge_h35.py`, selftest `logs/selftest.log`)
- 무작위 Kimi 특징: Δ +0.0004, AUC 0.662(GLM 기준 열만으로 0.66) → FAIL. 라벨 누설 특징: Δ **+0.0089**, AUC 1.000 → PASS. 행 빠짐 → 장부 FAIL. B안 합친: 무작위 +0.0085 < 문턱 0.0145 FAIL, 누설 +0.0260 ≥ 0.0260 PASS.
- 누설 특징 Δ +0.0089가 이 융합 꼴의 사실상 상한입니다. 문턱 +0.005는 그 56 %라 엄격합니다(v19-H4 상한 +0.0059와 같은 크기).

## 3. 남은 일
- 12-19 09:00 갱신 뒤 커널이 돌면 1장 "다시 열 때" 두 줄 → 판정 입력 줄 → S1.
- 카드 ④(Moonlight train 우도, PC 3060 약 15 ~ 25분 + 받기 32 GB)는 Kimi 없이 할 수 있는 유일한 일부입니다. S1 결정에 따릅니다(기본값: 하지 않음).

## 삭제함
- `out/v21/H35/selftest/`(selftest 산출물, 판정 json 세 벌, 52 KB). 체크포인트 · 캐시는 만들지 않았습니다. `out/v21/H35/ext/`(73 MB, R76 근거 · 판정 재료)는 남깁니다.
